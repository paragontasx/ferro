//! The drafter's block forward on the GPU (notes §4.1–4.5): block inputs from the target's embedding
//! (`[root, mask × (rows − 1)]`), the layers with their two-tap grouped convs, attention over ring ++ block, the MLP, the
//! final norm. Every step is the twin's (`twin::forward::block`) with the same rounding points; only `block_attend`'s
//! `exp` differs (within an ulp), so whole layers are compared at a tolerance and every other step in bytes.
//!
//! Rows the round cannot use are not computed: the last layer runs its queries, output projection, MLP and the final
//! norm for rows `0..out_rows` only (its keys and values still cover the whole block, which every row attends to).

use std::borrow::Cow;

use gpu_rt::{Backend, BufKind, Elem, View};
use ops::PlainWeight;

use crate::config::DrafterConfig;
use crate::ctx::GpuRing;
use crate::kernels::{self, Heads, Kit, Result, RingKeys};
use crate::load::Loaded;

/// One layer's tensors on the device (BF16 as stored).
pub struct LayerW<B: Backend> {
    pub input_norm: View<B>,
    pub post_norm: View<B>,
    pub q: PlainWeight<B>,
    pub k: PlainWeight<B>,
    pub v: PlainWeight<B>,
    pub o: PlainWeight<B>,
    pub q_norm: View<B>,
    pub k_norm: View<B>,
    pub gate: PlainWeight<B>,
    pub up: PlainWeight<B>,
    pub down: PlainWeight<B>,
    /// `[2 sides][2 taps][hidden]`.
    pub attn_base: View<B>,
    pub attn_proj: PlainWeight<B>,
    pub mlp_base: View<B>,
    pub mlp_proj: PlainWeight<B>,
}

/// The drafter's tensors on the device.
pub struct DeviceWeights<B: Backend> {
    pub fc: PlainWeight<B>,
    pub hidden_norm: View<B>,
    pub norm: View<B>,
    pub layers: Vec<LayerW<B>>,
    pub hidden_projection: PlainWeight<B>,
    /// `[vocab][rank]` BF16.
    pub pred_cb: View<B>,
    pub succ_cb: View<B>,
    /// Bytes uploaded.
    pub bytes: u64,
}

impl<B: Backend> DeviceWeights<B> {
    /// Upload every tensor of `cfg` (as `BufKind::Weights`) from a source of little-endian BF16 bytes by name.
    pub fn upload<'a>(
        b: &B,
        cfg: &DrafterConfig,
        mut get: impl FnMut(&str) -> Cow<'a, [u8]>,
    ) -> Result<Self> {
        let mut bytes = 0u64;
        let mut vec = |name: &str, len: usize| -> Result<View<B>> {
            let data = get(name);
            if data.len() != len * 2 {
                return Err(ops::OpsError::ViewMismatch {
                    what: "drafter tensor",
                    detail: format!("{name}: {} bytes, want {}", data.len(), len * 2),
                });
            }
            let buf = b.alloc(data.len() as u64, BufKind::Weights)?;
            b.write(&buf, 0, &data)?;
            bytes += data.len() as u64;
            Ok(View::new(buf, Elem::BF16, len as u64))
        };
        let mut mat = |name: &str, out: usize, inp: usize| -> Result<PlainWeight<B>> {
            Ok(PlainWeight {
                w: vec(name, out * inp)?,
                groups: 1,
                out_features: out as u32,
                in_features: inp as u32,
            })
        };
        let h = cfg.hidden;
        let crows = cfg.conv_projection_rows();
        let mut layers = Vec::with_capacity(cfg.num_layers);
        // `mat` holds `vec` mutably, so vectors go through `mat` too (one row of `len`).
        for l in 0..cfg.num_layers {
            let n = |t: &str| format!("layers.{l}.{t}");
            let v1 = |m: PlainWeight<B>| m.w;
            layers.push(LayerW {
                input_norm: v1(mat(&n("input_layernorm.weight"), 1, h)?),
                post_norm: v1(mat(&n("post_attention_layernorm.weight"), 1, h)?),
                q: mat(&n("self_attn.q_proj.weight"), cfg.q_width(), h)?,
                k: mat(&n("self_attn.k_proj.weight"), cfg.kv_width(), h)?,
                v: mat(&n("self_attn.v_proj.weight"), cfg.kv_width(), h)?,
                o: mat(&n("self_attn.o_proj.weight"), h, cfg.q_width())?,
                q_norm: v1(mat(&n("self_attn.q_norm.weight"), 1, cfg.head_dim)?),
                k_norm: v1(mat(&n("self_attn.k_norm.weight"), 1, cfg.head_dim)?),
                gate: mat(&n("mlp.gate_proj.weight"), cfg.intermediate, h)?,
                up: mat(&n("mlp.up_proj.weight"), cfg.intermediate, h)?,
                down: mat(&n("mlp.down_proj.weight"), h, cfg.intermediate)?,
                attn_base: v1(mat(&n("attention_conv.base_kernel"), 4, h)?),
                attn_proj: mat(&n("attention_conv.kernel_projection.weight"), crows, h)?,
                mlp_base: v1(mat(&n("mlp_conv.base_kernel"), 4, h)?),
                mlp_proj: mat(&n("mlp_conv.kernel_projection.weight"), crows, h)?,
            });
        }
        let fc = mat("fc.weight", h, cfg.tap_row())?;
        let hidden_norm = mat("hidden_norm.weight", 1, h)?.w;
        let norm = mat("norm.weight", 1, h)?.w;
        let hidden_projection = mat(
            "candidate_selector.hidden_projection.weight",
            cfg.selector_rank,
            h,
        )?;
        let pred_cb = mat(
            "candidate_selector.predecessor_codebook",
            cfg.vocab_size,
            cfg.selector_rank,
        )?
        .w;
        let succ_cb = mat(
            "candidate_selector.successor_codebook",
            cfg.vocab_size,
            cfg.selector_rank,
        )?
        .w;
        Ok(DeviceWeights {
            fc,
            hidden_norm,
            norm,
            layers,
            hidden_projection,
            pred_cb,
            succ_cb,
            bytes,
        })
    }

    /// From an admitted drafter on disk (its mapped bytes, uploaded as they are).
    pub fn from_loaded(b: &B, l: &Loaded) -> Result<Self> {
        Self::upload(b, &l.config, |name| Cow::Borrowed(l.bf16(name)))
    }

    /// From BF16 bits by name (the testkit's seeded tensors).
    pub fn from_bits(
        b: &B,
        cfg: &DrafterConfig,
        mut get: impl FnMut(&str) -> Vec<u16>,
    ) -> Result<Self> {
        Self::upload(b, cfg, |name| {
            Cow::Owned(gpu_rt::elem::host::u16_bytes(&get(name)))
        })
    }
}

/// The GPU drafter: config, weights, kernels. Rings are per request ([`GpuRing`]).
pub struct GpuDrafter<B: Backend> {
    pub cfg: DrafterConfig,
    pub w: DeviceWeights<B>,
    pub kit: Kit<B>,
}

impl<B: Backend> GpuDrafter<B> {
    pub fn new(kit: Kit<B>, cfg: DrafterConfig, w: DeviceWeights<B>) -> Self {
        GpuDrafter { cfg, w, kit }
    }

    /// Pre-compiles every row-specialized BF16 matmul pipeline in the drafter (`ds_matmul_bf16`
    /// across `TR = 1..=8` and `16` for `fc` and all layer linears, plus `ops::matmul` across all
    /// 4 tile buckets for `hidden_projection`) on unrun batches so unseen accept counts `1..=8`
    /// and partial draft lengths never trigger mid-request Metal JIT stalls.
    pub fn warm_decode_pipelines(&self) -> Result<()> {
        use std::collections::HashSet;

        let b = self.kit.backend();
        let mut seen: HashSet<(Elem, u32, u32, u32)> = HashSet::new();
        let mut unique: Vec<&PlainWeight<B>> = Vec::new();
        let mut max_in = u64::from(self.w.hidden_projection.in_features);
        let mut max_out = u64::from(self.w.hidden_projection.out_features);

        let all_weights = std::iter::once(&self.w.fc).chain(self.w.layers.iter().flat_map(|l| {
            [
                &l.attn_proj,
                &l.k,
                &l.v,
                &l.q,
                &l.o,
                &l.mlp_proj,
                &l.gate,
                &l.up,
                &l.down,
            ]
        }));
        for w in all_weights {
            if seen.insert((w.w.elem, w.groups, w.in_features, w.out_features)) {
                max_in = max_in.max(u64::from(w.groups) * u64::from(w.in_features));
                max_out = max_out.max(u64::from(w.groups) * u64::from(w.out_features));
                unique.push(w);
            }
        }

        let x_len = 24 * max_in;
        let y_len = 24 * max_out;
        let x = View::new(
            b.alloc((x_len * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            x_len,
        );
        let y = View::new(
            b.alloc((y_len * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            y_len,
        );

        for r in [1u32, 2, 3, 4, 5, 6, 7, 8, 16, 24] {
            let ru = u64::from(r);
            let mut batch = b.begin();
            for w in &unique {
                let xw = x.slice(0, ru * u64::from(w.groups) * u64::from(w.in_features));
                let yw = y.slice(0, ru * u64::from(w.groups) * u64::from(w.out_features));
                kernels::matmul_bf16(&self.kit, &mut batch, w, &xw, r, &yw)?;
            }
            drop(batch);
        }

        let hp = &self.w.hidden_projection;
        for r in [1u32, 2, 4, 8] {
            let ru = u64::from(r);
            let mut batch = b.begin();
            let xh = x.slice(0, ru * u64::from(hp.groups) * u64::from(hp.in_features));
            let yh = y.slice(0, ru * u64::from(hp.groups) * u64::from(hp.out_features));
            self.kit.ops.matmul(&mut batch, hp, &xh, r, &yh)?;
            drop(batch);
        }

        Ok(())
    }

    /// An empty ring for one request.
    pub fn new_ring(&self) -> Result<GpuRing<B>> {
        GpuRing::new(self.kit.backend(), &self.cfg)
    }

    fn heads(&self) -> Heads {
        Heads {
            heads: self.cfg.heads as u32,
            kv_heads: self.cfg.kv_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            window: self.cfg.sliding_window as u32,
        }
    }

    /// RMS norm with weight over rows of `d`, into a new scratch view.
    fn rms(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: usize,
        d: usize,
        w: &View<B>,
    ) -> Result<View<B>> {
        let out = self.kit.scratch(batch, Elem::BF16, (rows * d) as u64)?;
        self.rms_into(batch, x, rows, d, w, &out)?;
        Ok(out)
    }

    fn rms_into(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: usize,
        d: usize,
        w: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        self.kit.ops.rms_norm(
            batch,
            x,
            rows as u32,
            d as u32,
            Some(w),
            self.cfg.rms_eps,
            out,
        )
    }

    /// `w · x` for `rows` rows, BF16 out, into a new scratch view.
    fn linear(
        &self,
        batch: &mut B::Batch,
        w: &PlainWeight<B>,
        x: &View<B>,
        rows: usize,
    ) -> Result<View<B>> {
        let out = self
            .kit
            .scratch(batch, Elem::BF16, rows as u64 * u64::from(w.out_features))?;
        kernels::matmul_bf16(&self.kit, batch, w, x, rows as u32, &out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: usize,
        delta: &View<B>,
        base: &View<B>,
        side: u32,
        res: Option<&View<B>>,
        into: Option<&View<B>>,
    ) -> Result<View<B>> {
        let h = self.cfg.hidden;
        let out = match into {
            Some(v) => v.clone(),
            None => self.kit.scratch(batch, Elem::BF16, (rows * h) as u64)?,
        };
        kernels::conv2tap(
            &self.kit,
            batch,
            x,
            rows as u32,
            h as u32,
            self.cfg.conv_group as u32,
            delta,
            base,
            side,
            res,
            &out,
        )?;
        Ok(out)
    }

    /// The block forward in `batch`: `x0` BF16 `[rows][hidden]` (the target's embedding of
    /// `[root, mask × (rows − 1)]`), row `t` at position `anchor + t`. The ring is read only when it ends at `anchor`
    /// (else the round drafts blind, as the twin). Returns the final-normed hidden rows `0..out_rows`, BF16
    /// `[out_rows][hidden]`, into `out` (a buffer the caller owns: scratch views return to the pool once the batch has
    /// run, so a result read afterwards must not be one).
    #[allow(clippy::too_many_arguments)]
    pub fn block(
        &self,
        batch: &mut B::Batch,
        ring: &GpuRing<B>,
        x0: &View<B>,
        rows: usize,
        out_rows: usize,
        anchor: u64,
        out: &View<B>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        if rows == 0 || rows > cfg.block_size || out_rows == 0 || out_rows > rows {
            return Err(ops::OpsError::Shape(format!(
                "block of {rows} rows, {out_rows} out (block {})",
                cfg.block_size
            )));
        }
        if x0.elem != Elem::BF16 || x0.len != (rows * h) as u64 {
            return Err(ops::OpsError::ViewMismatch {
                what: "x0",
                detail: format!("{:?} × {}, want BF16 [{rows}][{h}]", x0.elem, x0.len),
            });
        }
        let tables =
            kernels::rope_tables(&self.kit, batch, cfg.rope_theta, cfg.head_dim, anchor, rows)?;
        let last = cfg.num_layers - 1;
        let mut x = x0.clone();
        for li in 0..cfg.num_layers {
            // Rows this layer must produce: all of them, except the last layer's `out_rows`.
            let r = if li == last { out_rows } else { rows };
            x = self.layer_with(batch, ring, li, &x, rows, r, anchor, &tables, None)?;
        }
        self.rms_into(batch, &x, out_rows, h, &self.w.norm, out)
    }

    /// Batched 2-slot block forward in `batch`: delegates to [`Self::block_batch`] (0-ULP bit-exact
    /// per slot, Tier 2).
    #[allow(clippy::too_many_arguments)]
    pub fn block_pair(
        &self,
        batch: &mut B::Batch,
        x0: &View<B>,
        rows: usize,
        ring_a: &GpuRing<B>,
        out_rows_a: usize,
        anchor_a: u64,
        out_a: &View<B>,
        ring_b: &GpuRing<B>,
        out_rows_b: usize,
        anchor_b: u64,
        out_b: &View<B>,
    ) -> Result<()> {
        self.block_batch(
            batch,
            x0,
            rows,
            &[
                (ring_a, out_rows_a, anchor_a, out_a),
                (ring_b, out_rows_b, anchor_b, out_b),
            ],
        )
    }

    /// Batched N-slot block forward in `batch`: `x0` is BF16 `[slots.len() * rows][hidden]`,
    /// sharing every linear projection, RMS norm, and SiLU multiply across all `N` slots in one
    /// pass while keeping 2-tap convs, RoPE, and ring-backed `block_attend` strictly isolated per
    /// slot (0-ULP bit-exact per slot).
    #[allow(clippy::type_complexity)]
    pub fn block_batch(
        &self,
        batch: &mut B::Batch,
        x0: &View<B>,
        rows: usize,
        slots: &[(&GpuRing<B>, usize, u64, &View<B>)],
    ) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let n_slots = slots.len();
        if n_slots == 0 || rows == 0 || rows > cfg.block_size {
            return Err(ops::OpsError::Shape(format!(
                "block_batch of {n_slots} slots × {rows} rows (block {})",
                cfg.block_size
            )));
        }
        for (i, &(_, out_r, _, _)) in slots.iter().enumerate() {
            if out_r == 0 || out_r > rows {
                return Err(ops::OpsError::Shape(format!(
                    "block_batch slot {i} out_rows {out_r} not in 1..={rows}"
                )));
            }
        }
        let tot = n_slots * rows;
        if x0.elem != Elem::BF16 || x0.len != (tot * h) as u64 {
            return Err(ops::OpsError::ViewMismatch {
                what: "x0",
                detail: format!("{:?} × {}, want BF16 [{tot}][{h}]", x0.elem, x0.len),
            });
        }
        let mut tables: Vec<(View<B>, View<B>)> = Vec::with_capacity(n_slots);
        for &(_, _, anchor, _) in slots {
            tables.push(kernels::rope_tables(
                &self.kit,
                batch,
                cfg.rope_theta,
                cfg.head_dim,
                anchor,
                rows,
            )?);
        }
        let last = cfg.num_layers - 1;
        let mut x = x0.clone();
        let mut out_rs: Vec<usize> = vec![rows; n_slots];
        for li in 0..cfg.num_layers {
            if li == last {
                for (i, &(_, out_r, _, _)) in slots.iter().enumerate() {
                    out_rs[i] = out_r;
                }
            }
            x = self.layer_batch(batch, li, &x, rows, slots, &out_rs, &tables)?;
        }
        let r_tot: usize = slots.iter().map(|s| s.1).sum();
        let y_norm = self.rms(batch, &x, r_tot, h, &self.w.norm)?;
        let mut off = 0usize;
        for &(_, out_r, _, out_v) in slots {
            self.kit.ops.copy(
                batch,
                &y_norm.slice((off * h) as u64, (out_r * h) as u64),
                out_v,
            )?;
            off += out_r;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn layer_batch(
        &self,
        batch: &mut B::Batch,
        li: usize,
        x: &View<B>,
        rows: usize,
        slots: &[(&GpuRing<B>, usize, u64, &View<B>)],
        out_rs: &[usize],
        tables: &[(View<B>, View<B>)],
    ) -> Result<View<B>> {
        let cfg = &self.cfg;
        let kit = &self.kit;
        let h = cfg.hidden;
        let (qw, kvw, crows) = (cfg.q_width(), cfg.kv_width(), cfg.conv_projection_rows());
        let l = &self.w.layers[li];
        let n_slots = slots.len();
        let tot = n_slots * rows;
        let r_tot: usize = out_rs.iter().sum();

        let n = self.rms(batch, x, tot, h, &l.input_norm)?;
        let delta = self.linear(batch, &l.attn_proj, &n, tot)?;
        let a = kit.scratch(batch, Elem::BF16, (tot * h) as u64)?;
        for s in 0..n_slots {
            let row_off = s * rows;
            let _ = self.conv(
                batch,
                &n.slice((row_off * h) as u64, (rows * h) as u64),
                rows,
                &delta.slice((row_off * crows) as u64, (rows * crows) as u64),
                &l.attn_base,
                0,
                None,
                Some(&a.slice((row_off * h) as u64, (rows * h) as u64)),
            )?;
        }

        let k = self.linear(batch, &l.k, &a, tot)?;
        let v = self.linear(batch, &l.v, &a, tot)?;
        let all_full = out_rs.iter().all(|&r| r == rows);
        let a_q = if all_full {
            a.slice(0, (r_tot * h) as u64)
        } else {
            let aq = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
            let mut r_off = 0usize;
            for (s, &rs) in out_rs.iter().enumerate() {
                let row_off = s * rows;
                kit.ops.copy(
                    batch,
                    &a.slice((row_off * h) as u64, (rs * h) as u64),
                    &aq.slice((r_off * h) as u64, (rs * h) as u64),
                )?;
                r_off += rs;
            }
            aq
        };
        let q = self.linear(batch, &l.q, &a_q, r_tot)?;

        let kn = self.rms(batch, &k, tot * cfg.kv_heads, cfg.head_dim, &l.k_norm)?;
        let qn = self.rms(batch, &q, r_tot * cfg.heads, cfg.head_dim, &l.q_norm)?;

        let k_rot = kit.scratch(batch, Elem::BF16, (tot * kvw) as u64)?;
        let q_rot = kit.scratch(batch, Elem::BF16, (r_tot * qw) as u64)?;
        let half_k = (rows * cfg.head_dim / 2) as u64;

        let att = kit.scratch(batch, Elem::BF16, (r_tot * qw) as u64)?;
        let mut r_off = 0usize;
        for s in 0..n_slots {
            let rs = out_rs[s];
            let row_off = s * rows;
            let (ring, _, anchor, _) = slots[s];
            let ks = k_rot.slice((row_off * kvw) as u64, (rows * kvw) as u64);
            kernels::rope(
                kit,
                batch,
                &kn.slice((row_off * kvw) as u64, (rows * kvw) as u64),
                rows as u32,
                cfg.kv_heads as u32,
                cfg.head_dim as u32,
                &tables[s].0.slice(0, half_k),
                &tables[s].1.slice(0, half_k),
                0,
                rows as u32,
                &ks,
            )?;
            let half_q = (rs * cfg.head_dim / 2) as u64;
            let qs = q_rot.slice((r_off * qw) as u64, (rs * qw) as u64);
            kernels::rope(
                kit,
                batch,
                &qn.slice((r_off * qw) as u64, (rs * qw) as u64),
                rs as u32,
                cfg.heads as u32,
                cfg.head_dim as u32,
                &tables[s].0.slice(0, half_q),
                &tables[s].1.slice(0, half_q),
                0,
                rs as u32,
                &qs,
            )?;
            let use_ring = !ring.is_empty() && ring.end() == anchor;
            let (rk, rv) = (ring.k(li), ring.v(li));
            let keys = use_ring.then(|| RingKeys {
                k: &rk,
                v: &rv,
                cap: ring.cap() as u32,
                base: ring.base(),
                len: ring.len() as u32,
            });
            let att_s = att.slice((r_off * qw) as u64, (rs * qw) as u64);
            kernels::block_attend(
                kit,
                batch,
                &qs,
                rs as u32,
                &ks,
                &v.slice((row_off * kvw) as u64, (rows * kvw) as u64),
                rows as u32,
                keys,
                anchor,
                self.heads(),
                &att_s,
            )?;
            r_off += rs;
        }

        let o = self.linear(batch, &l.o, &att, r_tot)?;
        let hres = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
        let mut r_off = 0usize;
        for (s, &rs) in out_rs.iter().enumerate() {
            let row_off = s * rows;
            let _ = self.conv(
                batch,
                &o.slice((r_off * h) as u64, (rs * h) as u64),
                rs,
                &delta.slice((row_off * crows) as u64, (rs * crows) as u64),
                &l.attn_base,
                1,
                Some(&x.slice((row_off * h) as u64, (rs * h) as u64)),
                Some(&hres.slice((r_off * h) as u64, (rs * h) as u64)),
            )?;
            r_off += rs;
        }

        let n2 = self.rms(batch, &hres, r_tot, h, &l.post_norm)?;
        let delta2 = self.linear(batch, &l.mlp_proj, &n2, r_tot)?;
        let f = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
        let mut r_off = 0usize;
        for &rs in out_rs {
            let _ = self.conv(
                batch,
                &n2.slice((r_off * h) as u64, (rs * h) as u64),
                rs,
                &delta2.slice((r_off * crows) as u64, (rs * crows) as u64),
                &l.mlp_base,
                0,
                None,
                Some(&f.slice((r_off * h) as u64, (rs * h) as u64)),
            )?;
            r_off += rs;
        }

        let g = self.linear(batch, &l.gate, &f, r_tot)?;
        let u = self.linear(batch, &l.up, &f, r_tot)?;
        let mid = kit.scratch(batch, Elem::BF16, (r_tot * cfg.intermediate) as u64)?;
        kernels::silu_mul(kit, batch, &g, &u, &mid)?;
        let d = self.linear(batch, &l.down, &mid, r_tot)?;
        let out = kit.scratch(batch, Elem::BF16, (r_tot * h) as u64)?;
        let mut r_off = 0usize;
        for &rs in out_rs {
            let _ = self.conv(
                batch,
                &d.slice((r_off * h) as u64, (rs * h) as u64),
                rs,
                &delta2.slice((r_off * crows) as u64, (rs * crows) as u64),
                &l.mlp_base,
                1,
                Some(&hres.slice((r_off * h) as u64, (rs * h) as u64)),
                Some(&out.slice((r_off * h) as u64, (rs * h) as u64)),
            )?;
            r_off += rs;
        }
        Ok(out)
    }

    /// Layer `li` of the block forward in `batch`: `x` BF16 `[rows][hidden]` (row `t` at `anchor + t`); returns its
    /// output rows `0..out_rows` into `out` (BF16 `[out_rows][hidden]`; keys and values still cover all `rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn layer(
        &self,
        batch: &mut B::Batch,
        ring: &GpuRing<B>,
        li: usize,
        x: &View<B>,
        rows: usize,
        out_rows: usize,
        anchor: u64,
        out: &View<B>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if li >= cfg.num_layers || rows == 0 || out_rows == 0 || out_rows > rows {
            return Err(ops::OpsError::Shape(format!(
                "layer {li} of {rows} rows, {out_rows} out"
            )));
        }
        let tables =
            kernels::rope_tables(&self.kit, batch, cfg.rope_theta, cfg.head_dim, anchor, rows)?;
        self.layer_with(
            batch,
            ring,
            li,
            x,
            rows,
            out_rows,
            anchor,
            &tables,
            Some(out),
        )
        .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_with(
        &self,
        batch: &mut B::Batch,
        ring: &GpuRing<B>,
        li: usize,
        x: &View<B>,
        rows: usize,
        r: usize,
        anchor: u64,
        tables: &(View<B>, View<B>),
        into: Option<&View<B>>,
    ) -> Result<View<B>> {
        let cfg = &self.cfg;
        let kit = &self.kit;
        let h = cfg.hidden;
        let (qw, crows) = (cfg.q_width(), cfg.conv_projection_rows());
        let l = &self.w.layers[li];
        let use_ring = !ring.is_empty() && ring.end() == anchor;
        // Attention sublayer (keys and values over every block row). Wave-schedule K, V, Q together before norms/RoPE.
        let n = self.rms(batch, x, rows, h, &l.input_norm)?;
        let delta = self.linear(batch, &l.attn_proj, &n, rows)?;
        let a = self.conv(batch, &n, rows, &delta, &l.attn_base, 0, None, None)?;
        let k = self.linear(batch, &l.k, &a, rows)?;
        let v = self.linear(batch, &l.v, &a, rows)?;
        let q = self.linear(batch, &l.q, &a.slice(0, (r * h) as u64), r)?;
        let kn = self.rms(batch, &k, rows * cfg.kv_heads, cfg.head_dim, &l.k_norm)?;
        let qn = self.rms(batch, &q, r * cfg.heads, cfg.head_dim, &l.q_norm)?;
        let k = kit.scratch(
            batch,
            Elem::BF16,
            (rows * cfg.kv_heads * cfg.head_dim) as u64,
        )?;
        let q = kit.scratch(batch, Elem::BF16, (r * cfg.heads * cfg.head_dim) as u64)?;
        let half_k = (rows * cfg.head_dim / 2) as u64;
        let half_q = (r * cfg.head_dim / 2) as u64;
        kernels::rope(
            kit,
            batch,
            &kn,
            rows as u32,
            cfg.kv_heads as u32,
            cfg.head_dim as u32,
            &tables.0.slice(0, half_k),
            &tables.1.slice(0, half_k),
            0,
            rows as u32,
            &k,
        )?;
        kernels::rope(
            kit,
            batch,
            &qn,
            r as u32,
            cfg.heads as u32,
            cfg.head_dim as u32,
            &tables.0.slice(0, half_q),
            &tables.1.slice(0, half_q),
            0,
            r as u32,
            &q,
        )?;
        let att = kit.scratch(batch, Elem::BF16, (r * qw) as u64)?;
        let (rk, rv) = (ring.k(li), ring.v(li));
        let keys = use_ring.then(|| RingKeys {
            k: &rk,
            v: &rv,
            cap: ring.cap() as u32,
            base: ring.base(),
            len: ring.len() as u32,
        });
        kernels::block_attend(
            kit,
            batch,
            &q,
            r as u32,
            &k,
            &v,
            rows as u32,
            keys,
            anchor,
            self.heads(),
            &att,
        )?;
        let o = self.linear(batch, &l.o, &att, r)?;
        let xr = x.slice(0, (r * h) as u64);
        let delta_r = delta.slice(0, (r * crows) as u64);
        let hres = self.conv(batch, &o, r, &delta_r, &l.attn_base, 1, Some(&xr), None)?;
        // MLP sublayer.
        let n2 = self.rms(batch, &hres, r, h, &l.post_norm)?;
        let delta2 = self.linear(batch, &l.mlp_proj, &n2, r)?;
        let f = self.conv(batch, &n2, r, &delta2, &l.mlp_base, 0, None, None)?;
        let g = self.linear(batch, &l.gate, &f, r)?;
        let u = self.linear(batch, &l.up, &f, r)?;
        let mid = kit.scratch(batch, Elem::BF16, (r * cfg.intermediate) as u64)?;
        kernels::silu_mul(kit, batch, &g, &u, &mid)?;
        let d = self.linear(batch, &l.down, &mid, r)?;
        self.conv(batch, &d, r, &delta2, &l.mlp_base, 1, Some(&hres), into)
    }
}
