//! The context path on the GPU and its ring (notes §3, E6 §5.3): per committed token `enc = hidden_norm(fc(taps))`,
//! then per layer `K = RoPE(k_norm(k_proj(enc)), pos)` and `V = v_proj(enc)`, written to the ring.
//!
//! The ring of one request holds, per layer, BF16 K and V rows of a contiguous run of committed positions
//! `[base, base + len)`, `len ≤ cap = sliding_window − 1` (2,047): a query at the anchor sees all of them, row `t` of
//! the block the newest `2047 − t` (notes §3.5). Position `p` lives at physical row `p % cap`, so an append never moves
//! a row and a crop is only a change of `base`. Layout: one buffer `[layer][K, V][cap][kv_width]`.
//!
//! As the twin's ring (`twin::ring`): an append that does not continue the run starts a new run; [`GpuRing::cut`]
//! keeps the positions below a given one (a rewind); [`GpuRing::snapshot`] and [`GpuRing::restore`] copy the whole
//! ring for a checkpoint. An entry is a function of one token's taps and position, so a ring shorter than the history
//! is never wrong, only less informed.

use gpu_rt::{Backend, BufKind, Elem, View};

use crate::config::DrafterConfig;
use crate::forward::{DrafterMat, GpuDrafter};
use crate::kernels::{self, Kit, Result};

/// Binary host serialization schema for [`GpuRing::to_host`] / [`GpuRing::from_host`].
pub const RING_HOST_SCHEMA: u32 = 1;

const RING_HOST_MAGIC: [u8; 4] = *b"DFRG";
const RING_HOST_HEADER_BYTES: usize = 40;

/// One request's ring on the device.
pub struct GpuRing<B: Backend> {
    buf: View<B>,
    cap: usize,
    layers: usize,
    kv_width: usize,
    base: u64,
    len: usize,
}

/// Bytes the ring keeps per committed token: layers × (K, V) × kv_width × 2 (Inkling 2 Mini: 20,480).
pub fn ring_bytes_per_token(cfg: &DrafterConfig) -> usize {
    cfg.num_layers * 2 * cfg.kv_width() * 2
}

impl<B: Backend> GpuRing<B> {
    /// An empty ring of `cfg.ring_rows()` positions (a `BufKind::Scratch` allocation, zeroed).
    pub fn new(b: &B, cfg: &DrafterConfig) -> Result<Self> {
        let cap = cfg.ring_rows();
        let len = (cfg.num_layers * 2 * cap * cfg.kv_width()) as u64;
        let buf = b.alloc(len * 2, BufKind::Scratch)?;
        Ok(GpuRing {
            buf: View::new(buf, Elem::BF16, len),
            cap,
            layers: cfg.num_layers,
            kv_width: cfg.kv_width(),
            base: 0,
            len: 0,
        })
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The oldest position held.
    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// One past the newest position held.
    pub fn end(&self) -> u64 {
        self.base + self.len as u64
    }

    /// The device bytes of the ring.
    pub fn bytes(&self) -> u64 {
        self.buf.bytes()
    }

    pub(crate) fn raw_buf(&self) -> &View<B> {
        &self.buf
    }

    fn part(&self, layer: usize, which: usize) -> View<B> {
        let n = (self.cap * self.kv_width) as u64;
        self.buf.slice((layer * 2 + which) as u64 * n, n)
    }

    /// Layer `l`'s K rows, `[cap][kv_width]` by physical row.
    pub fn k(&self, layer: usize) -> View<B> {
        assert!(layer < self.layers, "layer {layer}");
        self.part(layer, 0)
    }

    /// Layer `l`'s V rows, `[cap][kv_width]` by physical row.
    pub fn v(&self, layer: usize) -> View<B> {
        assert!(layer < self.layers, "layer {layer}");
        self.part(layer, 1)
    }

    /// The physical row of position `pos`.
    pub fn slot(&self, pos: u64) -> usize {
        (pos % self.cap as u64) as usize
    }

    /// Keep only positions below `pos` (a rewind). Nothing moves on the device.
    pub fn cut(&mut self, pos: u64) {
        if pos <= self.base {
            self.len = 0;
            self.base = pos;
        } else {
            self.len = self.len.min((pos - self.base) as usize);
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// The run after appending `n` rows at `pos` (as the twin's `Ring::push`, row by row).
    fn advance(&mut self, pos: u64, n: usize) {
        if n == 0 {
            return;
        }
        if self.len == 0 || pos != self.end() {
            self.base = pos;
            self.len = 0;
        }
        self.len += n;
        if self.len > self.cap {
            self.base += (self.len - self.cap) as u64;
            self.len = self.cap;
        }
    }

    /// A copy of this ring (device bytes and run), made in `batch`: the checkpoint of a slot.
    pub fn snapshot(&self, kit: &Kit<B>, batch: &mut B::Batch) -> Result<GpuRing<B>> {
        let b = kit.backend();
        let buf = b.alloc(self.buf.bytes(), BufKind::Scratch)?;
        let copy = GpuRing {
            buf: View::new(buf, Elem::BF16, self.buf.len),
            cap: self.cap,
            layers: self.layers,
            kv_width: self.kv_width,
            base: self.base,
            len: self.len,
        };
        kit.ops.copy(batch, &self.buf, &copy.buf)?;
        Ok(copy)
    }

    /// Make this ring equal to `from` (a snapshot of the same shape), in `batch`.
    pub fn restore(&mut self, kit: &Kit<B>, batch: &mut B::Batch, from: &GpuRing<B>) -> Result<()> {
        if from.buf.len != self.buf.len || from.cap != self.cap {
            return Err(ops::OpsError::Shape(
                "ring restore from another shape".into(),
            ));
        }
        kit.ops.copy(batch, &from.buf, &self.buf)?;
        self.base = from.base;
        self.len = from.len;
        Ok(())
    }

    /// Exact byte length of [`GpuRing::to_host`] output for this ring.
    pub fn host_bytes(&self) -> u64 {
        RING_HOST_HEADER_BYTES as u64 + self.buf.bytes()
    }

    /// Serializes this ring's `(base, len)` metadata and full `[layer][K, V][cap][kv_width]` BF16
    /// bytes to a deterministic host buffer.
    pub fn to_host(&self, kit: &Kit<B>) -> Result<Vec<u8>> {
        let payload_len = self.buf.bytes();
        let total = usize::try_from(RING_HOST_HEADER_BYTES as u64 + payload_len)
            .map_err(|_| ops::OpsError::Shape("drafter ring host buffer overflow".into()))?;
        let cap = u32::try_from(self.cap)
            .map_err(|_| ops::OpsError::Shape("drafter ring cap overflow".into()))?;
        let layers = u32::try_from(self.layers)
            .map_err(|_| ops::OpsError::Shape("drafter ring layers overflow".into()))?;
        let kv_width = u32::try_from(self.kv_width)
            .map_err(|_| ops::OpsError::Shape("drafter ring kv_width overflow".into()))?;

        let mut out = vec![0u8; total];
        out[0..4].copy_from_slice(&RING_HOST_MAGIC);
        out[4..8].copy_from_slice(&RING_HOST_SCHEMA.to_le_bytes());
        out[8..16].copy_from_slice(&self.base.to_le_bytes());
        out[16..24].copy_from_slice(&(self.len as u64).to_le_bytes());
        out[24..28].copy_from_slice(&cap.to_le_bytes());
        out[28..32].copy_from_slice(&layers.to_le_bytes());
        out[32..36].copy_from_slice(&kv_width.to_le_bytes());
        out[36..40].copy_from_slice(&0u32.to_le_bytes());

        kit.backend().read(
            &self.buf.buf,
            self.buf.offset,
            &mut out[RING_HOST_HEADER_BYTES..],
        )?;
        Ok(out)
    }

    /// Restores this ring's `(base, len)` metadata and BF16 K/V bytes from host bytes produced by
    /// [`GpuRing::to_host`], validating magic, schema, geometry, length bounds, and exact byte count.
    pub fn from_host(&mut self, kit: &Kit<B>, bytes: &[u8]) -> Result<()> {
        let expected = self.host_bytes();
        if bytes.len() as u64 != expected || bytes.len() < RING_HOST_HEADER_BYTES {
            return Err(ops::OpsError::Shape(format!(
                "drafter ring byte length {} != expected {expected}",
                bytes.len()
            )));
        }
        if bytes[0..4] != RING_HOST_MAGIC {
            return Err(ops::OpsError::Shape("drafter ring bad magic".into()));
        }
        let schema = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if schema != RING_HOST_SCHEMA {
            return Err(ops::OpsError::Shape(format!(
                "drafter ring schema {schema} != {RING_HOST_SCHEMA}"
            )));
        }
        let base = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let len = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let cap = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        let layers = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let kv_width = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
        let reserved = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
        if cap != self.cap
            || layers != self.layers
            || kv_width != self.kv_width
            || len > self.cap as u64
            || reserved != 0
        {
            return Err(ops::OpsError::Shape(format!(
                "drafter ring header mismatch: got (cap={cap}, layers={layers}, kv_width={kv_width}, len={len}, reserved={reserved}), want (cap={}, layers={}, kv_width={})",
                self.cap, self.layers, self.kv_width
            )));
        }
        kit.backend().write(
            &self.buf.buf,
            self.buf.offset,
            &bytes[RING_HOST_HEADER_BYTES..],
        )?;
        self.base = base;
        self.len = len as usize;
        Ok(())
    }
}

/// One slot's inputs to [`GpuDrafter::append_batch`].
pub struct BatchRingAppend<'a, B: Backend> {
    pub ring: &'a mut GpuRing<B>,
    /// Concatenated BF16 taps `[n][tap_row]` in capture order.
    pub taps: &'a View<B>,
    pub n: usize,
    pub pos: u64,
}

impl<B: Backend> GpuDrafter<B> {
    /// Row-invariant batched projection matching sequential [`Self::append`] to 0 ULP.
    ///
    /// On `DrafterMat::Int8` (and on `DrafterMat::Bf16` whenever `in_features % 128 != 0`,
    /// `total_n <= 16`, or `n_small == 0`), executes ONE single `linear_into` launch over all
    /// `total_n` rows. On `DrafterMat::Bf16` with `in_features % 128 == 0` and `total_n > 16`,
    /// tiles the `n_small` rows belonging to `keep_i <= 16` items in `<= 16`-row chunks so they
    /// stay on `ds_matmul_bf16` (matching sequential `append()` byte-for-byte) and runs any
    /// remaining `keep_i > 16` items together in one `ops.matmul` launch.
    fn linear_into_append_batch(
        &self,
        batch: &mut B::Batch,
        w: &DrafterMat<B>,
        x: &View<B>,
        total_n: usize,
        n_small: usize,
        out: &View<B>,
    ) -> Result<()> {
        if let DrafterMat::Bf16(pw) = w
            && pw.groups == 1
            && pw.w.elem == Elem::BF16
            && pw.in_features.is_multiple_of(128)
            && total_n > 16
            && n_small > 0
        {
            let in_f = u64::from(pw.in_features);
            let out_f = u64::from(pw.out_features);
            let mut off = 0usize;
            while off < n_small {
                let chunk = (n_small - off).min(16);
                let xs = x.slice(off as u64 * in_f, chunk as u64 * in_f);
                let ys = out.slice(off as u64 * out_f, chunk as u64 * out_f);
                self.linear_into(batch, w, &xs, chunk, &ys)?;
                off += chunk;
            }
            let n_large = total_n - n_small;
            if n_large > 0 {
                let xs = x.slice(n_small as u64 * in_f, n_large as u64 * in_f);
                let ys = out.slice(n_small as u64 * out_f, n_large as u64 * out_f);
                self.linear_into(batch, w, &xs, n_large, &ys)?;
            }
            return Ok(());
        }
        self.linear_into(batch, w, x, total_n, out)
    }

    /// Append `n` committed tokens at positions `pos..pos + n` to `ring`, in `batch`: `taps` is BF16
    /// `[n][taps × hidden]` (each token's taps concatenated in capture order). Only the last `cap` rows can stay in
    /// the ring; earlier ones are not encoded.
    pub fn append(
        &self,
        batch: &mut B::Batch,
        ring: &mut GpuRing<B>,
        taps: &View<B>,
        n: usize,
        pos: u64,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let tr = cfg.tap_row();
        if taps.elem != Elem::BF16 || taps.len != (n * tr) as u64 {
            return Err(ops::OpsError::ViewMismatch {
                what: "taps",
                detail: format!("{:?} × {}, want BF16 [{n}][{tr}]", taps.elem, taps.len),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let skip = n.saturating_sub(ring.cap);
        let (n, pos) = (n - skip, pos + skip as u64);
        let taps = taps.slice((skip * tr) as u64, (n * tr) as u64);
        let kit = &self.kit;
        let (h, kvw) = (cfg.hidden, cfg.kv_width());
        let rows = n as u32;
        let fc = kit.scratch(batch, Elem::BF16, (n * h) as u64)?;
        self.linear_into(batch, &self.w.fc, &taps, n, &fc)?;
        let enc = kit.scratch(batch, Elem::BF16, (n * h) as u64)?;
        kit.ops.rms_norm(
            batch,
            &fc,
            rows,
            h as u32,
            Some(&self.w.hidden_norm),
            cfg.rms_eps,
            &enc,
        )?;
        let (cs, sn) = kernels::rope_tables(kit, batch, cfg.rope_theta, cfg.head_dim, pos, n)?;
        let slot = ring.slot(pos) as u32;
        let cap = ring.cap as u32;
        // Wave-schedule all layers' K and V projections concurrently (reading `enc` into disjoint scratch buffers),
        // then all K norms concurrently, then ring writes (T21).
        let n_layers = self.w.layers.len();
        let mut ks = Vec::with_capacity(n_layers);
        let mut vs = Vec::with_capacity(n_layers);
        for l in &self.w.layers {
            let k = kit.scratch(batch, Elem::BF16, (n * kvw) as u64)?;
            self.linear_into(batch, &l.k, &enc, n, &k)?;
            let v = kit.scratch(batch, Elem::BF16, (n * kvw) as u64)?;
            self.linear_into(batch, &l.v, &enc, n, &v)?;
            ks.push(k);
            vs.push(v);
        }
        let mut kns = Vec::with_capacity(n_layers);
        for (l, k) in self.w.layers.iter().zip(&ks) {
            let kn = kit.scratch(batch, Elem::BF16, (n * kvw) as u64)?;
            kit.ops.rms_norm(
                batch,
                k,
                rows * cfg.kv_heads as u32,
                cfg.head_dim as u32,
                Some(&l.k_norm),
                cfg.rms_eps,
                &kn,
            )?;
            kns.push(kn);
        }
        for (li, (kn, v)) in kns.iter().zip(&vs).enumerate() {
            kernels::rope(
                kit,
                batch,
                kn,
                rows,
                cfg.kv_heads as u32,
                cfg.head_dim as u32,
                &cs,
                &sn,
                slot,
                cap,
                &ring.k(li),
            )?;
            kernels::ring_store(kit, batch, v, rows, kvw as u32, slot, cap, &ring.v(li))?;
        }
        ring.advance(pos, n);
        Ok(())
    }

    /// Batched [`Self::append`] across multiple independent request rings in `batch`.
    ///
    /// Concatenates every active item's trimmed tap rows (`keep_i = min(n_i, ring_i.cap)`) into
    /// one contiguous scratch buffer, runs `fc`, `hidden_norm`, `rope_tables_batch`, and each
    /// layer's `k_proj`, `v_proj`, and `k_norm` ONCE across all active rows, then scatters each
    /// item's rotated K and V rows into its own ring and advances its `(base, len)`.
    ///
    /// Matches sequential [`Self::append`] byte-for-byte (0 ULP) for both BF16 and INT8 weights.
    pub fn append_batch(
        &self,
        batch: &mut B::Batch,
        items: &mut [BatchRingAppend<'_, B>],
    ) -> Result<()> {
        let cfg = &self.cfg;
        let tr = cfg.tap_row();
        for item in items.iter() {
            if item.taps.elem != Elem::BF16 || item.taps.len != (item.n * tr) as u64 {
                return Err(ops::OpsError::ViewMismatch {
                    what: "taps",
                    detail: format!(
                        "{:?} × {}, want BF16 [{}][{tr}]",
                        item.taps.elem, item.taps.len, item.n
                    ),
                });
            }
        }
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let it = &mut items[0];
            return self.append(batch, it.ring, it.taps, it.n, it.pos);
        }

        struct ActiveItem {
            idx: usize,
            skip: usize,
            keep: usize,
            pos: u64,
            off: usize,
        }

        // Partition active items so `keep <= 16` rows precede `keep > 16` rows (enabling exact
        // 0-ULP parity on BF16 weights with `in_features % 128 == 0` when mixing small & large).
        let mut small_active: Vec<ActiveItem> = Vec::with_capacity(items.len());
        let mut large_active: Vec<ActiveItem> = Vec::new();
        for (idx, item) in items.iter().enumerate() {
            let skip = item.n.saturating_sub(item.ring.cap);
            let keep = item.n - skip;
            if keep == 0 {
                continue;
            }
            let pos = item.pos + skip as u64;
            let entry = ActiveItem {
                idx,
                skip,
                keep,
                pos,
                off: 0,
            };
            if keep <= 16 {
                small_active.push(entry);
            } else {
                large_active.push(entry);
            }
        }

        let active_count = small_active.len() + large_active.len();
        if active_count == 0 {
            return Ok(());
        }
        if active_count == 1 {
            let idx = small_active
                .first()
                .or_else(|| large_active.first())
                .expect("active_count == 1")
                .idx;
            let it = &mut items[idx];
            return self.append(batch, it.ring, it.taps, it.n, it.pos);
        }

        let mut active: Vec<ActiveItem> = Vec::with_capacity(active_count);
        let mut total_n = 0usize;
        for mut a in small_active {
            a.off = total_n;
            total_n += a.keep;
            active.push(a);
        }
        let n_small = total_n;
        for mut a in large_active {
            a.off = total_n;
            total_n += a.keep;
            active.push(a);
        }

        let total_rows = u32::try_from(total_n)
            .map_err(|_| ops::OpsError::Shape(format!("append_batch: {total_n} rows overflow")))?;
        let kn_rows = total_rows.checked_mul(cfg.kv_heads as u32).ok_or_else(|| {
            ops::OpsError::Shape(format!(
                "append_batch: {total_rows} × {} kv_heads overflow",
                cfg.kv_heads
            ))
        })?;

        let kit = &self.kit;
        let (h, kvw) = (cfg.hidden, cfg.kv_width());

        // 1. Concatenate active trimmed tap slices into one contiguous scratch buffer.
        let taps_all = kit.scratch(batch, Elem::BF16, (total_n * tr) as u64)?;
        for a in &active {
            let src = items[a.idx]
                .taps
                .slice((a.skip * tr) as u64, (a.keep * tr) as u64);
            let dst = taps_all.slice((a.off * tr) as u64, (a.keep * tr) as u64);
            kit.ops.copy(batch, &src, &dst)?;
        }

        // 2. Single fc + hidden_norm + batched RoPE tables across all active rows.
        let fc = kit.scratch(batch, Elem::BF16, (total_n * h) as u64)?;
        self.linear_into_append_batch(batch, &self.w.fc, &taps_all, total_n, n_small, &fc)?;
        let enc = kit.scratch(batch, Elem::BF16, (total_n * h) as u64)?;
        kit.ops.rms_norm(
            batch,
            &fc,
            total_rows,
            h as u32,
            Some(&self.w.hidden_norm),
            cfg.rms_eps,
            &enc,
        )?;
        let segs: Vec<(u64, usize)> = active.iter().map(|a| (a.pos, a.keep)).collect();
        let (cs, sn) = kernels::rope_tables_batch(kit, batch, cfg.rope_theta, cfg.head_dim, &segs)?;

        // 3. Wave-schedule all layers' K and V projections once across `total_n` rows, then all K norms.
        let n_layers = self.w.layers.len();
        let mut ks = Vec::with_capacity(n_layers);
        let mut vs = Vec::with_capacity(n_layers);
        for l in &self.w.layers {
            let k = kit.scratch(batch, Elem::BF16, (total_n * kvw) as u64)?;
            self.linear_into_append_batch(batch, &l.k, &enc, total_n, n_small, &k)?;
            let v = kit.scratch(batch, Elem::BF16, (total_n * kvw) as u64)?;
            self.linear_into_append_batch(batch, &l.v, &enc, total_n, n_small, &v)?;
            ks.push(k);
            vs.push(v);
        }
        let mut kns = Vec::with_capacity(n_layers);
        for (l, k) in self.w.layers.iter().zip(&ks) {
            let kn = kit.scratch(batch, Elem::BF16, (total_n * kvw) as u64)?;
            kit.ops.rms_norm(
                batch,
                k,
                kn_rows,
                cfg.head_dim as u32,
                Some(&l.k_norm),
                cfg.rms_eps,
                &kn,
            )?;
            kns.push(kn);
        }

        // 4. Scatter RoPE(K) and V into each active item's ring.
        let half_d = cfg.head_dim / 2;
        for (li, (kn, v)) in kns.iter().zip(&vs).enumerate() {
            for a in &active {
                let ring = &items[a.idx].ring;
                let kn_i = kn.slice((a.off * kvw) as u64, (a.keep * kvw) as u64);
                let v_i = v.slice((a.off * kvw) as u64, (a.keep * kvw) as u64);
                let cs_i = cs.slice((a.off * half_d) as u64, (a.keep * half_d) as u64);
                let sn_i = sn.slice((a.off * half_d) as u64, (a.keep * half_d) as u64);
                let slot_i = ring.slot(a.pos) as u32;
                let cap_i = ring.cap as u32;
                kernels::rope(
                    kit,
                    batch,
                    &kn_i,
                    a.keep as u32,
                    cfg.kv_heads as u32,
                    cfg.head_dim as u32,
                    &cs_i,
                    &sn_i,
                    slot_i,
                    cap_i,
                    &ring.k(li),
                )?;
                kernels::ring_store(
                    kit,
                    batch,
                    &v_i,
                    a.keep as u32,
                    kvw as u32,
                    slot_i,
                    cap_i,
                    &ring.v(li),
                )?;
            }
        }

        // 5. Advance every active item's ring metadata.
        for a in &active {
            items[a.idx].ring.advance(a.pos, a.keep);
        }
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod host_roundtrip_tests {
    use std::sync::Arc;

    use super::*;
    use gpu_rt::{ScratchPool, metal};

    fn test_cfg() -> DrafterConfig {
        DrafterConfig {
            num_layers: 2,
            hidden: 64,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            intermediate: 64,
            sliding_window: 16,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            block_size: 8,
            conv_group: 16,
            selector_rank: 8,
            selector_top_k: 4,
            tap_ids: vec![1, 2],
            vocab_size: 256,
            valid_vocab: 256,
            mask_id: 255,
            softcap: None,
            is_causal: false,
        }
    }

    #[test]
    fn gpu_ring_to_host_and_from_host_roundtrip() {
        let b = Arc::new(metal().expect("Metal backend"));
        let ops = Arc::new(ops::Ops::new(Arc::clone(&b), ScratchPool::fine()).expect("Ops"));
        let kit = Kit::new(ops);
        let cfg = test_cfg();

        let mut src = GpuRing::new(b.as_ref(), &cfg).unwrap();
        let mut raw = vec![0u8; src.bytes() as usize];
        let mut x = 0x517c_c1b7_2722_0a95u64;
        for byte in &mut raw {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *byte = (x & 0xff) as u8;
        }
        b.write(&src.buf.buf, src.buf.offset, &raw).unwrap();
        src.advance(10, 7);
        assert_eq!((src.base(), src.len(), src.end()), (10, 7, 17));

        let host = src.to_host(&kit).unwrap();
        assert_eq!(host.len() as u64, src.host_bytes());

        let mut dst = GpuRing::new(b.as_ref(), &cfg).unwrap();
        dst.from_host(&kit, &host).unwrap();
        assert_eq!((dst.base(), dst.len(), dst.end()), (10, 7, 17));
        assert_eq!(dst.to_host(&kit).unwrap(), host);

        // Exact length and header validation.
        assert!(dst.from_host(&kit, &host[..host.len() - 1]).is_err());
        let mut extra = host.clone();
        extra.push(0);
        assert!(dst.from_host(&kit, &extra).is_err());
        let mut bad_magic = host.clone();
        bad_magic[0] ^= 1;
        assert!(dst.from_host(&kit, &bad_magic).is_err());
        let mut bad_len = host.clone();
        bad_len[16..24].copy_from_slice(&((cfg.ring_rows() + 1) as u64).to_le_bytes());
        assert!(dst.from_host(&kit, &bad_len).is_err());
    }
}
