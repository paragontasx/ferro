//! Checkpoints and the prefix ledger: in-slot prefix reuse.
//!
//! What a later token reads of a context is the full store's rows (kept in place: [`crate::store::Store::cut`] only
//! moves the length), the 40 sliding rings and the 48 visits' four conv tails. The rings and tails are overwritten as
//! the context grows, so reuse can only start where a copy of them was taken: a **checkpoint** at position `pos` holds
//! every ring and tail as they were with `pos` tokens committed. Keeping them for every token would cost 160 KiB per
//! token (§6.3); `InklingCore` keeps one at the end of each prompt prefill and one every [`CKPT_GRID`] tokens while
//! prefilling, the newest [`CKPT_KEEP`] per slot, in buffers allocated once with the slot.
//!
//! Restoring a checkpoint at `pos` (the full store cut to `pos`, rings and tails copied back) leaves the bytes a cold
//! prefill of the same `pos` tokens leaves, because only prefill-written rows are ever kept (decode rows differ from
//! prefill rows by the phase rule) and prefill bytes do not depend on how the prompt was cut into chunks. So a request
//! answered after a hit returns the ids and logits bytes of the same request cold (E5's rule X1).
//!
//! The [`Ledger`] says which tokens the kept rows hold. Image rows (EI-D15) match only when the image's SHA-256 is
//! the same: a span with no hash never matches. SEAM (T15): spans carry ids only until the media path supplies hashes.
//!
//! SEAM (T20): the drafter's ring (§6.1, 2,063 rows × 5 layers) belongs in a checkpoint too; [`Ckpt::extra`] is
//! where its saved rows go, empty until then.

use gpu_rt::{Backend, BufKind, Elem, View};

use crate::gpu::{Kit, Result, shape};
use crate::store::{Store, StoreSpec, Tail};

/// Binary host serialization schema for [`Ckpt::to_host`] / [`Ckpt::from_host`].
pub const INKLING_CKPT_SCHEMA: u32 = 1;

const CKPT_HOST_MAGIC: [u8; 4] = *b"IKCK";
const CKPT_HOST_HEADER_BYTES: usize = 28;

/// Tokens between the checkpoints taken while prefilling (§6.3, E5's grid).
pub const CKPT_GRID: u32 = 8192;
/// Checkpoints kept per slot for `F32` KV (`kv_bits == 32`) to protect RAM on `2×256K f32`.
pub const CKPT_KEEP: usize = 6;
/// Checkpoints kept per slot for compact KV (`<= 16`-bit: `F16`, `BF16`, `Q8`), cutting `196K`
/// worst-case min-gap spacing in half (`~32K -> ~16K`).
pub const CKPT_KEEP_COMPACT: usize = 12;

/// Checkpoints kept per slot for KV storage element `kv`: `12` for compact stores (`<= 16`-bit:
/// `U8`/`Q8`, `F16`, `BF16`), `6` for `F32` KV.
pub const fn keep_for_kv(kv: Elem) -> usize {
    match kv {
        Elem::F32 => CKPT_KEEP,
        _ => CKPT_KEEP_COMPACT,
    }
}

/// Checkpoints kept per slot for KV width `kv_bits`: `12` when `kv_bits <= 16`, `6` when `> 16`.
pub const fn ckpt_keep_for_bits(kv_bits: u32) -> usize {
    if kv_bits <= 16 {
        CKPT_KEEP_COMPACT
    } else {
        CKPT_KEEP
    }
}

/// When checkpoints are taken and how many are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// A checkpoint every `grid` tokens while prefilling (and one at the end of each prompt).
    pub grid: u32,
    /// Checkpoints kept per slot (0 turns reuse off).
    pub keep: usize,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            grid: CKPT_GRID,
            keep: CKPT_KEEP,
        }
    }
}

impl Policy {
    /// Default checkpoint policy for KV storage element `kv` (`12` for compact `<= 16`-bit KV,
    /// `6` for `F32` KV).
    pub const fn for_kv(kv: Elem) -> Self {
        Policy {
            grid: CKPT_GRID,
            keep: keep_for_kv(kv),
        }
    }
}

/// One checkpoint's buffers: every sliding visit's ring (K, V, whole ring) and every visit's four tails.
pub struct Ckpt<B: Backend> {
    /// The position saved (tokens committed), when live.
    pos: Option<u32>,
    /// True when this checkpoint is pinned as an early anchor (not evicted while a non-pinned slot exists).
    pinned: bool,
    /// Per visit: the ring copies (sliding visits) or `None` (full visits: rows stay in the store).
    rings: Vec<Option<(View<B>, View<B>)>>,
    tails: Vec<[View<B>; 4]>,
    /// SEAM (T20): the drafter ring's saved rows at `pos`. Empty until T20.
    pub extra: Vec<View<B>>,
}

/// Outcome of saving or copying a checkpoint into [`Ckpts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaveOutcome {
    /// True when a checkpoint buffer was written (false if `keep == 0`, `pos == 0`, or `pos` was already live).
    pub saved: bool,
    /// Position evicted to make room, if a live buffer was overwritten (lets parallel drafter rings evict identically).
    pub evicted: Option<u32>,
}

fn alloc_like<B: Backend>(b: &B, v: &View<B>) -> Result<View<B>> {
    let buf = b.alloc(v.bytes().max(4), BufKind::Scratch)?;
    Ok(View::new(buf, v.elem, v.len))
}

impl<B: Backend> Ckpt<B> {
    /// Buffers shaped like `store`'s rings and tails (not live yet).
    pub fn alloc(b: &B, store: &Store<B>) -> Result<Ckpt<B>> {
        let spec = store.spec();
        let mut rings = Vec::with_capacity(spec.full.len());
        let mut tails = Vec::with_capacity(spec.full.len());
        for (v, &full) in spec.full.iter().enumerate() {
            rings.push(if full {
                None
            } else {
                let (k, vv) = store.kv(v);
                Some((alloc_like(b, k)?, alloc_like(b, vv)?))
            });
            let t: Vec<View<B>> = Tail::ALL
                .iter()
                .map(|&t| alloc_like(b, store.tail(v, t)))
                .collect::<Result<_>>()?;
            tails.push(t.try_into().unwrap_or_else(|_| unreachable!()));
        }
        Ok(Ckpt {
            pos: None,
            pinned: false,
            rings,
            tails,
            extra: Vec::new(),
        })
    }

    /// The position held, if live.
    pub fn pos(&self) -> Option<u32> {
        self.pos
    }

    /// True if this checkpoint is pinned as an early anchor.
    pub fn is_pinned(&self) -> bool {
        self.pinned && self.pos.is_some()
    }

    /// Copies `from`'s saved rings and tails into this checkpoint (bit copies, in `batch`),
    /// setting its position and pinned state. Used for cross-slot prefix forks.
    pub fn copy_from(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        from: &Ckpt<B>,
        pinned: bool,
    ) -> Result<()> {
        let pos = from
            .pos
            .ok_or_else(|| shape("copy of an empty checkpoint".into()))?;
        if self.rings.len() != from.rings.len() || self.tails.len() != from.tails.len() {
            return Err(shape("copy between mismatched checkpoint shapes".into()));
        }
        for (v, (dst_ring, src_ring)) in self.rings.iter().zip(&from.rings).enumerate() {
            match (src_ring, dst_ring) {
                (Some((sk, sv)), Some((dk, dv))) => {
                    kit.ops.copy(batch, sk, dk)?;
                    kit.ops.copy(batch, sv, dv)?;
                }
                (None, None) => {}
                _ => {
                    return Err(shape(format!(
                        "copy checkpoint visit {v}: full/sliding mismatch"
                    )));
                }
            }
            for t in Tail::ALL {
                kit.ops.copy(
                    batch,
                    &from.tails[v][t as usize],
                    &self.tails[v][t as usize],
                )?;
            }
        }
        self.pos = Some(pos);
        self.pinned = pinned;
        Ok(())
    }

    /// Copies `store`'s rings and tails into this checkpoint (bit copies, in `batch`); it holds position
    /// `store.len()` once the batch has run. The store must be idle.
    pub fn save(&mut self, kit: &Kit<B>, batch: &mut B::Batch, store: &Store<B>) -> Result<()> {
        if store.open_rows() != 0 {
            return Err(shape("checkpoint of a store with an open step".into()));
        }
        for (v, ring) in self.rings.iter().enumerate() {
            if let Some((ck, cv)) = ring {
                let (k, vv) = store.kv(v);
                kit.ops.copy(batch, k, ck)?;
                kit.ops.copy(batch, vv, cv)?;
            }
            for t in Tail::ALL {
                kit.ops
                    .copy(batch, store.tail(v, t), &self.tails[v][t as usize])?;
            }
        }
        self.pos = Some(store.len());
        Ok(())
    }

    /// Cuts `store` to this checkpoint's position and copies its rings and tails back (in `batch`). The full store's
    /// rows below the position must still be the ones written when the checkpoint was taken (the caller drops the
    /// checkpoints above any position it overwrites).
    pub fn restore(&self, kit: &Kit<B>, batch: &mut B::Batch, store: &mut Store<B>) -> Result<()> {
        let pos = self
            .pos
            .ok_or_else(|| shape("restore of an empty checkpoint".into()))?;
        store.cut(pos)?;
        for (v, ring) in self.rings.iter().enumerate() {
            if let Some((ck, cv)) = ring {
                let (k, vv) = store.kv(v);
                kit.ops.copy(batch, ck, k)?;
                kit.ops.copy(batch, cv, vv)?;
            }
            for t in Tail::ALL {
                kit.ops
                    .copy(batch, &self.tails[v][t as usize], store.tail(v, t))?;
            }
        }
        Ok(())
    }

    /// Exact byte size of this checkpoint's payload (sliding rings + all conv tails).
    pub fn payload_bytes(&self) -> u64 {
        let mut total = 0u64;
        for (v, ring) in self.rings.iter().enumerate() {
            if let Some((rk, rv)) = ring {
                total += rk.bytes() + rv.bytes();
            }
            for t in Tail::ALL {
                total += self.tails[v][t as usize].bytes();
            }
        }
        total
    }

    /// Exact byte size of [`Ckpt::to_host`] output for this checkpoint.
    pub fn host_bytes(&self) -> u64 {
        CKPT_HOST_HEADER_BYTES as u64 + self.payload_bytes()
    }

    /// Serializes this live checkpoint (all sliding rings + all visits' 4 conv tails) to a
    /// deterministic host byte buffer with header + exact byte length.
    pub fn to_host(&self, kit: &Kit<B>) -> Result<Vec<u8>> {
        let pos = self
            .pos
            .ok_or_else(|| shape("to_host of an empty checkpoint".into()))?;
        let payload_len = self.payload_bytes();
        let total = usize::try_from(CKPT_HOST_HEADER_BYTES as u64 + payload_len)
            .map_err(|_| shape("checkpoint host buffer overflow".into()))?;
        let num_visits = u32::try_from(self.rings.len())
            .map_err(|_| shape("checkpoint visit count overflow".into()))?;
        let num_sliding = u32::try_from(self.rings.iter().filter(|r| r.is_some()).count())
            .map_err(|_| shape("checkpoint sliding count overflow".into()))?;

        let mut out = vec![0u8; total];
        out[0..4].copy_from_slice(&CKPT_HOST_MAGIC);
        out[4..8].copy_from_slice(&INKLING_CKPT_SCHEMA.to_le_bytes());
        out[8..12].copy_from_slice(&pos.to_le_bytes());
        out[12..16].copy_from_slice(&num_visits.to_le_bytes());
        out[16..20].copy_from_slice(&num_sliding.to_le_bytes());
        out[20..28].copy_from_slice(&payload_len.to_le_bytes());

        let b = kit.backend();
        let mut cursor = CKPT_HOST_HEADER_BYTES;
        for (v, ring) in self.rings.iter().enumerate() {
            if let Some((rk, rv)) = ring {
                let n = rk.bytes() as usize;
                b.read(&rk.buf, rk.offset, &mut out[cursor..cursor + n])?;
                cursor += n;
                let n = rv.bytes() as usize;
                b.read(&rv.buf, rv.offset, &mut out[cursor..cursor + n])?;
                cursor += n;
            }
            for t in Tail::ALL {
                let tv = &self.tails[v][t as usize];
                let n = tv.bytes() as usize;
                b.read(&tv.buf, tv.offset, &mut out[cursor..cursor + n])?;
                cursor += n;
            }
        }
        debug_assert_eq!(cursor, total);
        Ok(out)
    }

    /// Deserializes host bytes produced by [`Ckpt::to_host`] into this checkpoint buffer,
    /// validating magic, schema, position, visit counts, and exact byte length.
    pub fn from_host(&mut self, kit: &Kit<B>, pos: u32, bytes: &[u8]) -> Result<()> {
        if bytes.len() < CKPT_HOST_HEADER_BYTES {
            return Err(shape(format!(
                "checkpoint buffer too short: {} < {CKPT_HOST_HEADER_BYTES}",
                bytes.len()
            )));
        }
        if bytes[0..4] != CKPT_HOST_MAGIC {
            return Err(shape("checkpoint bad magic".into()));
        }
        let schema = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if schema != INKLING_CKPT_SCHEMA {
            return Err(shape(format!(
                "checkpoint schema {schema} != {INKLING_CKPT_SCHEMA}"
            )));
        }
        let hdr_pos = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if hdr_pos != pos {
            return Err(shape(format!(
                "checkpoint header pos {hdr_pos} != expected {pos}"
            )));
        }
        let num_visits = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let num_sliding = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let payload_len = u64::from_le_bytes(bytes[20..28].try_into().unwrap());
        let expected_sliding = self.rings.iter().filter(|r| r.is_some()).count();
        let expected_payload = self.payload_bytes();
        if num_visits != self.rings.len()
            || num_sliding != expected_sliding
            || payload_len != expected_payload
            || bytes.len() as u64 != CKPT_HOST_HEADER_BYTES as u64 + expected_payload
        {
            return Err(shape(format!(
                "checkpoint shape/length mismatch: got ({num_visits} visits, {num_sliding} sliding, {} bytes), want ({} visits, {expected_sliding} sliding, {} bytes)",
                bytes.len(),
                self.rings.len(),
                CKPT_HOST_HEADER_BYTES as u64 + expected_payload
            )));
        }

        let b = kit.backend();
        let mut cursor = CKPT_HOST_HEADER_BYTES;
        for (v, ring) in self.rings.iter().enumerate() {
            if let Some((rk, rv)) = ring {
                let n = rk.bytes() as usize;
                b.write(&rk.buf, rk.offset, &bytes[cursor..cursor + n])?;
                cursor += n;
                let n = rv.bytes() as usize;
                b.write(&rv.buf, rv.offset, &bytes[cursor..cursor + n])?;
                cursor += n;
            }
            for t in Tail::ALL {
                let tv = &self.tails[v][t as usize];
                let n = tv.bytes() as usize;
                b.write(&tv.buf, tv.offset, &bytes[cursor..cursor + n])?;
                cursor += n;
            }
        }
        debug_assert_eq!(cursor, bytes.len());
        self.pos = Some(pos);
        self.pinned = false;
        Ok(())
    }
}

/// Inspects a serialized [`Ckpt::to_host`] buffer header and returns its checkpoint position if
/// magic, schema, and declared total length are valid.
pub fn host_ckpt_pos(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < CKPT_HOST_HEADER_BYTES || bytes[0..4] != CKPT_HOST_MAGIC {
        return None;
    }
    let schema = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if schema != INKLING_CKPT_SCHEMA {
        return None;
    }
    let pos = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let payload_len = u64::from_le_bytes(bytes[20..28].try_into().ok()?);
    (bytes.len() as u64 == CKPT_HOST_HEADER_BYTES as u64 + payload_len).then_some(pos)
}

/// Exact serialized byte length of [`Ckpt::to_host`] for a store of `spec`.
pub fn host_bytes(spec: &StoreSpec) -> u64 {
    CKPT_HOST_HEADER_BYTES as u64 + bytes(spec)
}

/// Bytes of one checkpoint of a store of `spec` (for the bill, T10): the sliding rings and every tail.
pub fn bytes(spec: &StoreSpec) -> u64 {
    let w = u64::from(spec.kv_width);
    let rings = spec.full.iter().filter(|&&f| !f).count() as u64
        * 2
        * w
        * u64::from(spec.ring_rows())
        * spec.ring_elem().size() as u64;
    let tails: u64 = Tail::ALL
        .iter()
        .map(|&t| 4 * u64::from(spec.tail_width(t)) * u64::from(spec.conv_k - 1))
        .sum();
    rings + tails * spec.full.len() as u64
}

/// A slot's checkpoints: `keep` buffers allocated once; the live ones hold distinct positions.
pub struct Ckpts<B: Backend> {
    policy: Policy,
    bufs: Vec<Ckpt<B>>,
}

impl<B: Backend> Ckpts<B> {
    pub fn new(b: &B, store: &Store<B>, policy: Policy) -> Result<Ckpts<B>> {
        let bufs = (0..policy.keep)
            .map(|_| Ckpt::alloc(b, store))
            .collect::<Result<_>>()?;
        Ok(Ckpts { policy, bufs })
    }

    pub fn policy(&self) -> Policy {
        self.policy
    }

    /// Live positions, ascending.
    pub fn positions(&self) -> Vec<u32> {
        let mut p: Vec<u32> = self.bufs.iter().filter_map(Ckpt::pos).collect();
        p.sort_unstable();
        p
    }

    /// The newest live position (the longest reusable prefix), 0 when none.
    pub fn newest(&self) -> u32 {
        self.positions().last().copied().unwrap_or(0)
    }

    /// The pinned anchor checkpoint position, if any.
    pub fn pinned(&self) -> Option<u32> {
        self.bufs.iter().find(|c| c.is_pinned()).and_then(Ckpt::pos)
    }

    /// Choose a buffer index to write a new checkpoint at `incoming_pos` into:
    /// 1. First any empty buffer.
    /// 2. Otherwise use **min-gap spread eviction**: never evict the pinned anchor (when any
    ///    non-pinned slot exists) and protect the newest live checkpoint (when `>= 2` non-pinned
    ///    slots exist) so the prompt tail stays densely covered; among remaining candidates, evict
    ///    the checkpoint whose removal creates the smallest merged gap `right - left` (tie-break:
    ///    smaller position). Eliminates the 186K blind gap across 256K agentic contexts.
    fn pick_slot(&self, incoming_pos: u32) -> (usize, Option<u32>) {
        if let Some(i) = self.bufs.iter().position(|c| c.pos.is_none()) {
            return (i, None);
        }
        let mut live: Vec<(usize, u32, bool)> = self
            .bufs
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.pos.map(|p| (i, p, c.pinned)))
            .collect();
        live.sort_unstable_by_key(|&(_, p, _)| p);

        let non_pinned: Vec<usize> = (0..live.len()).filter(|&k| !live[k].2).collect();
        if non_pinned.is_empty() {
            let (i, p, _) = live[0];
            return (i, Some(p));
        }
        if non_pinned.len() == 1 {
            let (i, p, _) = live[non_pinned[0]];
            return (i, Some(p));
        }
        // Protect the newest live checkpoint (when it is non-pinned and another non-pinned exists)
        // so normal turn-by-turn appends retain the dense prompt tail alongside spread interior anchors.
        let newest_k = live.len() - 1;
        let candidates: Vec<usize> = if !live[newest_k].2 {
            non_pinned.into_iter().filter(|&k| k != newest_k).collect()
        } else {
            non_pinned
        };

        let pick_k = candidates
            .into_iter()
            .min_by_key(|&k| {
                let left = if k > 0 { live[k - 1].1 } else { 0 };
                let right = if k + 1 < live.len() {
                    live[k + 1].1
                } else {
                    incoming_pos.max(live[k].1)
                };
                (right.saturating_sub(left), live[k].1)
            })
            .expect("candidates non-empty");
        let (i, p, _) = live[pick_k];
        (i, Some(p))
    }

    /// Takes a checkpoint at `store.len()` (in `batch`) unless one is live there: into a free buffer, else over the
    /// oldest non-pinned buffer. Returns whether one was taken.
    pub fn save(&mut self, kit: &Kit<B>, batch: &mut B::Batch, store: &Store<B>) -> Result<bool> {
        Ok(self.save_with_pin(kit, batch, store, false)?.saved)
    }

    /// Like [`Self::save`], optionally pinning the checkpoint as an early anchor (when `keep >= 2`)
    /// and returning any evicted position so parallel drafter rings stay in lockstep.
    pub fn save_with_pin(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        store: &Store<B>,
        pin: bool,
    ) -> Result<SaveOutcome> {
        let pos = store.len();
        let can_pin = pin && self.bufs.len() >= 2;
        if self.bufs.is_empty() || pos == 0 {
            return Ok(SaveOutcome {
                saved: false,
                evicted: None,
            });
        }
        if let Some(existing) = self.bufs.iter().position(|c| c.pos == Some(pos)) {
            if can_pin {
                for c in &mut self.bufs {
                    c.pinned = false;
                }
                self.bufs[existing].pinned = true;
            }
            return Ok(SaveOutcome {
                saved: false,
                evicted: None,
            });
        }
        let (i, evicted) = self.pick_slot(pos);
        if can_pin {
            for c in &mut self.bufs {
                c.pinned = false;
            }
        }
        self.bufs[i].save(kit, batch, store)?;
        self.bufs[i].pinned = can_pin;
        Ok(SaveOutcome {
            saved: true,
            evicted,
        })
    }

    /// Copies a live checkpoint from another slot into this slot's buffer pool (in `batch`),
    /// optionally pinning it as the anchor (when `keep >= 2`).
    pub fn copy_ckpt_from(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        from: &Ckpt<B>,
        pin: bool,
    ) -> Result<SaveOutcome> {
        let Some(pos) = from.pos() else {
            return Err(shape("copy of an empty checkpoint".into()));
        };
        let can_pin = pin && self.bufs.len() >= 2;
        if self.bufs.is_empty() || pos == 0 {
            return Ok(SaveOutcome {
                saved: false,
                evicted: None,
            });
        }
        if let Some(existing) = self.bufs.iter().position(|c| c.pos == Some(pos)) {
            if can_pin {
                for c in &mut self.bufs {
                    c.pinned = false;
                }
                self.bufs[existing].pinned = true;
            }
            return Ok(SaveOutcome {
                saved: false,
                evicted: None,
            });
        }
        let (i, evicted) = self.pick_slot(pos);
        if can_pin {
            for c in &mut self.bufs {
                c.pinned = false;
            }
        }
        self.bufs[i].copy_from(kit, batch, from, can_pin)?;
        Ok(SaveOutcome {
            saved: true,
            evicted,
        })
    }

    /// The live checkpoint at `pos`.
    pub fn at(&self, pos: u32) -> Option<&Ckpt<B>> {
        self.bufs.iter().find(|c| c.pos == Some(pos))
    }

    /// The largest live position `≤ limit`, 0 when none.
    pub fn best(&self, limit: u32) -> u32 {
        self.positions()
            .into_iter()
            .filter(|&p| p <= limit)
            .max()
            .unwrap_or(0)
    }

    /// Forgets every checkpoint above `pos` (their full-store rows are about to be overwritten).
    pub fn drop_above(&mut self, pos: u32) {
        for c in &mut self.bufs {
            if c.pos.is_some_and(|p| p > pos) {
                c.pos = None;
                c.pinned = false;
            }
        }
    }

    /// Loads a serialized host checkpoint (produced by [`Ckpt::to_host`]) at `pos` into this
    /// pool, optionally pinning it as the early anchor (when `keep >= 2`).
    pub fn load_from_host(
        &mut self,
        kit: &Kit<B>,
        pos: u32,
        bytes: &[u8],
        pin: bool,
    ) -> Result<SaveOutcome> {
        let can_pin = pin && self.bufs.len() >= 2;
        if self.bufs.is_empty() || pos == 0 {
            return Ok(SaveOutcome {
                saved: false,
                evicted: None,
            });
        }
        if let Some(existing) = self.bufs.iter().position(|c| c.pos == Some(pos)) {
            self.bufs[existing].from_host(kit, pos, bytes)?;
            if can_pin {
                for c in &mut self.bufs {
                    c.pinned = false;
                }
                self.bufs[existing].pinned = true;
            }
            return Ok(SaveOutcome {
                saved: true,
                evicted: None,
            });
        }
        let (i, evicted) = self.pick_slot(pos);
        self.bufs[i].from_host(kit, pos, bytes)?;
        if can_pin {
            for c in &mut self.bufs {
                c.pinned = false;
            }
        }
        self.bufs[i].pinned = can_pin;
        Ok(SaveOutcome {
            saved: true,
            evicted,
        })
    }

    /// Forgets every checkpoint.
    pub fn clear(&mut self) {
        self.drop_above(0);
    }
}

/// An image's rows in a context (EI-D15): `len` placeholder positions from `first`, and the SHA-256 of its decoded
/// pixels. `hash: None` (ids only, until T15 supplies hashes) never matches another span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub first: u64,
    pub len: u64,
    pub hash: Option<[u8; 32]>,
}

/// What the kept rows of a slot hold: the prompt token ids prefilled (only prefill-written rows are ever reused) and
/// the image spans among them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    ids: Vec<u32>,
    spans: Vec<ImageSpan>,
}

impl Ledger {
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub fn spans(&self) -> &[ImageSpan] {
        &self.spans
    }

    /// Appends prefilled ids (and the image spans that start among them).
    pub fn extend(&mut self, ids: &[u32], spans: &[ImageSpan]) {
        self.ids.extend_from_slice(ids);
        self.spans.extend(spans.iter().cloned());
    }

    /// Keeps the first `len` positions (spans that start at or past `len` go).
    pub fn truncate(&mut self, len: usize) {
        self.ids.truncate(len);
        self.spans.retain(|s| s.first < len as u64);
    }

    pub fn clear(&mut self) {
        self.ids.clear();
        self.spans.clear();
    }

    /// Positions shared with a request of `prompt` whose images are `spans`: the common prefix of the ids, ended at the
    /// first image span (on either side) starting inside it that the other side does not hold with the same position,
    /// length and a known, equal hash (EI-D15).
    pub fn common(&self, prompt: &[u32], spans: &[ImageSpan]) -> usize {
        let mut n = self
            .ids
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let same = |a: &ImageSpan, b: &ImageSpan| a.hash.is_some() && a == b;
        for (mine, theirs) in [(&self.spans, spans), (&spans.to_vec(), &self.spans[..])] {
            for s in mine.iter() {
                if s.first < n as u64 && !theirs.iter().any(|t| same(s, t)) {
                    n = s.first as usize;
                }
            }
        }
        n
    }
}

/// The checkpoint position a request of `prompt` (images `spans`) can start from: the newest live checkpoint inside
/// the common prefix, leaving at least one prompt token to prefill (the first decision needs the last prompt row's
/// logits).
pub fn reusable<B: Backend>(
    ledger: &Ledger,
    ckpts: &Ckpts<B>,
    prompt: &[u32],
    spans: &[ImageSpan],
) -> u32 {
    let limit = ledger
        .common(prompt, spans)
        .min(prompt.len().saturating_sub(1));
    ckpts.best(u32::try_from(limit).unwrap_or(u32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(first: u64, h: Option<u8>) -> ImageSpan {
        ImageSpan {
            first,
            len: 4,
            hash: h.map(|b| [b; 32]),
        }
    }

    #[test]
    fn common_prefix_of_ids() {
        let mut l = Ledger::default();
        l.extend(&[1, 2, 3, 4, 5], &[]);
        assert_eq!(l.common(&[1, 2, 3, 9], &[]), 3);
        assert_eq!(l.common(&[1, 2, 3, 4, 5, 6], &[]), 5);
        assert_eq!(l.common(&[7], &[]), 0);
        l.truncate(2);
        assert_eq!(l.common(&[1, 2, 3], &[]), 2);
    }

    #[test]
    fn image_spans_match_only_by_a_known_equal_hash() {
        let ids = [1u32; 20];
        let mut l = Ledger::default();
        l.extend(&ids, &[span(6, Some(1))]);
        assert_eq!(l.common(&ids, &[span(6, Some(1))]), 20, "same image");
        assert_eq!(
            l.common(&ids, &[span(6, Some(2))]),
            6,
            "another image, same ids"
        );
        assert_eq!(l.common(&ids, &[]), 6, "the request has no image there");
        let mut n = Ledger::default();
        n.extend(&ids, &[span(6, None)]);
        assert_eq!(n.common(&ids, &[span(6, None)]), 6, "ids only never match");
        assert_eq!(Ledger::default().common(&ids, &[span(3, Some(1))]), 0);
        let mut e = Ledger::default();
        e.extend(&ids, &[]);
        assert_eq!(
            e.common(&ids, &[span(3, Some(1))]),
            3,
            "an image only the request has"
        );
        assert_eq!(e.common(&ids, &[span(30, Some(1))]), 20, "past the prefix");
    }

    #[test]
    fn ckpt_bytes_of_inkling2_mini() {
        let spec = StoreSpec::inkling2_mini(262_144);
        // 40 rings of 1,040 rows (1024 + 16 spare) × 1,024 values, K and V, BF16; 48 visits × 3 rows × 6,656 FP32 tails.
        assert_eq!(bytes(&spec), 40 * 2 * 1040 * 1024 * 2 + 48 * 3 * 6656 * 4);
        let q8 = StoreSpec {
            elem: Elem::U8,
            ..spec.clone()
        };
        assert_eq!(bytes(&q8), bytes(&spec), "rings stay BF16 at 8 bits");
        assert_eq!(
            host_bytes(&spec),
            CKPT_HOST_HEADER_BYTES as u64 + bytes(&spec)
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ckpt_to_host_and_from_host_byte_identical_and_validated() {
        use gpu_rt::{ScratchPool, metal};
        use std::sync::Arc;

        let b = Arc::new(metal().expect("Metal backend"));
        let ops = Arc::new(ops::Ops::new(Arc::clone(&b), ScratchPool::fine()).expect("Ops"));
        let kit = Kit::new(ops);
        let spec = StoreSpec {
            full: vec![false, true, false, false, true, false],
            kv_width: 32,
            hidden: 64,
            conv_k: 4,
            window: 8,
            spare: 4,
            capacity: 32,
            elem: Elem::BF16,
        };
        let mut store = Store::new(b.as_ref(), spec.clone()).unwrap();
        // Fill sliding rings and all conv tails with distinct deterministic bytes.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut fill = |v: &View<gpu_rt::MetalBackend>| {
            let mut buf = vec![0u8; v.bytes() as usize];
            for byte in &mut buf {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *byte = (x & 0xff) as u8;
            }
            b.write(&v.buf, v.offset, &buf).unwrap();
        };
        for (v, &full) in spec.full.iter().enumerate() {
            if !full {
                let (k, vv) = store.kv(v);
                fill(k);
                fill(vv);
            }
            for t in Tail::ALL {
                fill(store.tail(v, t));
            }
        }
        store.set_restored_len(11).unwrap();

        let mut ck_src = Ckpt::alloc(b.as_ref(), &store).unwrap();
        assert!(ck_src.to_host(&kit).is_err(), "empty ckpt cannot serialize");
        let mut batch = b.begin();
        ck_src.save(&kit, &mut batch, &store).unwrap();
        b.wait(b.commit(batch)).unwrap();
        assert_eq!(ck_src.pos(), Some(11));

        let serialized = ck_src.to_host(&kit).unwrap();
        assert_eq!(serialized.len() as u64, host_bytes(&spec));
        assert_eq!(host_ckpt_pos(&serialized), Some(11));

        let mut ck_dst = Ckpt::alloc(b.as_ref(), &store).unwrap();
        ck_dst.from_host(&kit, 11, &serialized).unwrap();
        assert_eq!(ck_dst.pos(), Some(11));
        assert_eq!(
            ck_dst.to_host(&kit).unwrap(),
            serialized,
            "Ckpt round-trip must be byte-identical"
        );

        // Restore into a fresh zeroed store and verify every sliding ring + tail matches `store`.
        let mut store2 = Store::new(b.as_ref(), spec.clone()).unwrap();
        store2.set_restored_len(11).unwrap();
        let mut batch2 = b.begin();
        ck_dst.restore(&kit, &mut batch2, &mut store2).unwrap();
        b.wait(b.commit(batch2)).unwrap();

        let mut ck_check = Ckpt::alloc(b.as_ref(), &store2).unwrap();
        let mut batch3 = b.begin();
        ck_check.save(&kit, &mut batch3, &store2).unwrap();
        b.wait(b.commit(batch3)).unwrap();
        assert_eq!(ck_check.to_host(&kit).unwrap(), serialized);

        // Validation errors: wrong pos, truncated, extra byte, bad magic, bad schema.
        assert!(ck_dst.from_host(&kit, 12, &serialized).is_err());
        assert!(
            ck_dst
                .from_host(&kit, 11, &serialized[..serialized.len() - 1])
                .is_err()
        );
        let mut long = serialized.clone();
        long.push(0);
        assert!(ck_dst.from_host(&kit, 11, &long).is_err());
        let mut bad_magic = serialized.clone();
        bad_magic[0] ^= 0xff;
        assert!(ck_dst.from_host(&kit, 11, &bad_magic).is_err());
        assert_eq!(host_ckpt_pos(&bad_magic), None);
        let mut bad_schema = serialized.clone();
        bad_schema[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(ck_dst.from_host(&kit, 11, &bad_schema).is_err());
        assert_eq!(host_ckpt_pos(&bad_schema), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn min_gap_eviction_eliminates_blind_gap_across_256k_with_pinned_anchor() {
        use gpu_rt::{ScratchPool, metal};
        use std::sync::Arc;

        let b = Arc::new(metal().expect("Metal backend"));
        let ops = Arc::new(ops::Ops::new(Arc::clone(&b), ScratchPool::fine()).expect("Ops"));
        let kit = Kit::new(ops);
        let spec = StoreSpec {
            full: vec![true],
            kv_width: 32,
            hidden: 64,
            conv_k: 4,
            window: 8,
            spare: 4,
            capacity: 262_144,
            elem: Elem::BF16,
        };
        let mut store = Store::new(b.as_ref(), spec).unwrap();
        let mut ckpts = Ckpts::new(
            b.as_ref(),
            &store,
            Policy {
                grid: CKPT_GRID,
                keep: CKPT_KEEP,
            },
        )
        .unwrap();

        let save_at = |store: &mut Store<gpu_rt::MetalBackend>,
                       ckpts: &mut Ckpts<gpu_rt::MetalBackend>,
                       pos: u32,
                       pin: bool| {
            store.set_restored_len(pos).unwrap();
            let mut batch = b.begin();
            ckpts.save_with_pin(&kit, &mut batch, store, pin).unwrap();
            b.wait(b.commit(batch)).unwrap();
        };

        // Simulate a 256K agentic session: grid checkpoints every 8192 + pinned system anchor at 9800.
        save_at(&mut store, &mut ckpts, 8_192, false);
        save_at(&mut store, &mut ckpts, 9_800, true);
        for k in 2..=31u32 {
            save_at(&mut store, &mut ckpts, k * CKPT_GRID, false);
        }
        let pos = ckpts.positions();
        assert_eq!(pos.len(), CKPT_KEEP);
        assert_eq!(ckpts.pinned(), Some(9_800));
        assert!(pos.contains(&9_800), "pinned anchor must survive: {pos:?}");
        assert_eq!(pos.last().copied(), Some(31 * CKPT_GRID));
        let max_gap = pos.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        assert!(
            max_gap <= 80_000,
            "min-gap eviction must bound max blind gap across 256K (got {max_gap}, pos={pos:?})"
        );
        // A mid-history edit at 100K must reuse an interior checkpoint >= 48K (not fall back to 9.8K!).
        assert!(
            ckpts.best(100_000) >= 48_000,
            "mid-history edit at 100K must hit interior checkpoint >= 48K: pos={pos:?}"
        );
    }

    #[test]
    fn policy_for_kv_selects_12_for_compact_and_6_for_f32() {
        assert_eq!(Policy::default().keep, CKPT_KEEP);
        assert_eq!(Policy::for_kv(Elem::F32).keep, 6);
        assert_eq!(Policy::for_kv(Elem::F16).keep, 12);
        assert_eq!(Policy::for_kv(Elem::BF16).keep, 12);
        assert_eq!(Policy::for_kv(Elem::U8).keep, 12);
        assert_eq!(ckpt_keep_for_bits(32), 6);
        assert_eq!(ckpt_keep_for_bits(16), 12);
        assert_eq!(ckpt_keep_for_bits(8), 12);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn compact_keep_12_halves_196k_worst_case_gap() {
        use gpu_rt::{ScratchPool, metal};
        use std::sync::Arc;

        let b = Arc::new(metal().expect("Metal backend"));
        let ops = Arc::new(ops::Ops::new(Arc::clone(&b), ScratchPool::fine()).expect("Ops"));
        let kit = Kit::new(ops);
        let spec = StoreSpec {
            full: vec![true],
            kv_width: 32,
            hidden: 64,
            conv_k: 4,
            window: 8,
            spare: 4,
            capacity: 262_144,
            elem: Elem::U8,
        };
        let mut store = Store::new(b.as_ref(), spec).unwrap();
        let mut ckpts = Ckpts::new(b.as_ref(), &store, Policy::for_kv(Elem::U8)).unwrap();
        assert_eq!(ckpts.policy().keep, CKPT_KEEP_COMPACT);

        for k in 1..=24u32 {
            let pos = k * CKPT_GRID;
            store.set_restored_len(pos).unwrap();
            let mut batch = b.begin();
            ckpts
                .save_with_pin(&kit, &mut batch, &store, k == 1)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
        }
        let mut ckpts6 = Ckpts::new(b.as_ref(), &store, Policy::for_kv(Elem::F32)).unwrap();
        assert_eq!(ckpts6.policy().keep, CKPT_KEEP);
        for k in 1..=24u32 {
            let pos = k * CKPT_GRID;
            store.set_restored_len(pos).unwrap();
            let mut batch = b.begin();
            ckpts6
                .save_with_pin(&kit, &mut batch, &store, k == 1)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
        }
        let pos6 = ckpts6.positions();
        let max_gap6 = pos6.windows(2).map(|w| w[1] - w[0]).max().unwrap();

        let pos = ckpts.positions();
        assert_eq!(pos.len(), CKPT_KEEP_COMPACT);
        assert_eq!(ckpts.pinned(), Some(CKPT_GRID));
        let max_gap = pos.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        assert!(
            max_gap <= 32_768 && max_gap * 2 <= max_gap6,
            "12-ckpt min-gap across 196K must cut max gap in half vs 6-ckpt (got {max_gap} vs {max_gap6}, pos={pos:?})"
        );
    }
}
