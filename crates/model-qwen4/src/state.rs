//! Mutable per-slot GPU inference state (`Qwen4State`), recurrent state snapshot
//! (`Qwen4RecurrentSnapshot`) for speculative rollback (DFlash2 / MTP), and deterministic
//! host-RAM / disk serialization of Qwen4 recurrent states and QSA KV + indexer segments
//! (`PL-1f` Hybrid DeltaNet + PLE + QSA prefix caching).

use gpu_rt::{Backend, Elem, View};

use crate::bill::KvDtype;
use crate::config::TextConfig;
use crate::deltanet::DeltaNetGpuState;
use crate::error::{Qwen4Error, Result};
use crate::ple::PleGpuState;
use crate::ple_hash::PleHashState;
use crate::qsa::{QsaGpuState, QsaKvCache};

/// Binary host/disk serialization schema version for Qwen4 prefix checkpoints and KV segments.
pub const QWEN4_CKPT_SCHEMA: u32 = 1;

/// Precomputed GPU vocabulary top-k width per Qwen4 decode/verify row (`64 × 8 B = 512 B`/row +
/// `12 B` tail stats).
pub const QWEN4_DECODE_TOPK: u32 = 64;

/// Full-vocabulary online log-sum-exp statistics computed alongside GPU top-K (`12 B/row`).
///
/// Over all finite logits `x_j` in `0..vocab_size`:
/// - `max_logit = max_j x_j`
/// - `sum_exp_t1 = Σ_j exp(x_j - max_logit)` (`T_0 = 1.0`)
/// - `sum_exp_t2 = Σ_j exp((x_j - max_logit) * 0.5)` (`T_0 = 2.0`)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4VocabTailStats {
    pub max_logit: f32,
    pub sum_exp_t1: f32,
    pub sum_exp_t2: f32,
}

/// GPU readout mode selected at the end of a Qwen4 decode or verify forward pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen4ReadoutMode {
    /// Lightweight single-pass `ops.argmax` (`4 B/row`, zero `exp` overhead). Used on pure greedy
    /// requests without logprobs or confidence tracking.
    #[default]
    Argmax,
    /// Two-stage `ops.topk_vocab_with_stats` (`K = min(vocab_size, 64)`), returning sorted top-K
    /// `(token_id, logit)` pairs and `[max_logit, sum_exp_t1, sum_exp_t2]` in the same command
    /// buffer (`topk[0].0 == argmax`). Used for sampling (`temp > 0`), `logprobs`, or confidence.
    TopkStats,
}

const QWEN4_REC_MAGIC: [u8; 4] = *b"Q4RC";
const QWEN4_REC_HEADER_BYTES: usize = 40;
const QWEN4_KV_MAGIC: [u8; 4] = *b"Q4KV";
const QWEN4_KV_HEADER_BYTES: usize = 48;

fn elem_to_code(elem: Elem) -> u32 {
    match elem {
        Elem::U8 => 1,
        Elem::U16 => 2,
        Elem::U32 => 3,
        Elem::I32 => 4,
        Elem::F16 => 5,
        Elem::BF16 => 6,
        Elem::F32 => 7,
    }
}

fn kv_dtype_to_code(kv: KvDtype) -> u32 {
    match kv {
        KvDtype::Fp16 => 0,
        KvDtype::Q8 => 1,
    }
}

fn read_u32_le(bytes: &[u8], off: &mut usize) -> Result<u32> {
    let end = off
        .checked_add(4)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| Qwen4Error::InvalidInput("truncated Qwen4 checkpoint (u32)".into()))?;
    let val = u32::from_le_bytes(bytes[*off..end].try_into().expect("4 bytes"));
    *off = end;
    Ok(val)
}

fn read_u64_le(bytes: &[u8], off: &mut usize) -> Result<u64> {
    let end = off
        .checked_add(8)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| Qwen4Error::InvalidInput("truncated Qwen4 checkpoint (u64)".into()))?;
    let val = u64::from_le_bytes(bytes[*off..end].try_into().expect("8 bytes"));
    *off = end;
    Ok(val)
}

fn read_i64_le(bytes: &[u8], off: &mut usize) -> Result<i64> {
    let end = off
        .checked_add(8)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| Qwen4Error::InvalidInput("truncated Qwen4 checkpoint (i64)".into()))?;
    let val = i64::from_le_bytes(bytes[*off..end].try_into().expect("8 bytes"));
    *off = end;
    Ok(val)
}

fn read_slice<'a>(bytes: &'a [u8], off: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = off
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| Qwen4Error::InvalidInput("truncated Qwen4 checkpoint payload".into()))?;
    let s = &bytes[*off..end];
    *off = end;
    Ok(s)
}

/// Validates the header of a serialized recurrent checkpoint (`b"Q4RC"`) and returns its `seq_len`.
pub fn host_recurrent_pos(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < QWEN4_REC_HEADER_BYTES || bytes[0..4] != QWEN4_REC_MAGIC {
        return None;
    }
    let schema = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if schema != QWEN4_CKPT_SCHEMA {
        return None;
    }
    let reserved = u32::from_le_bytes(bytes[36..40].try_into().ok()?);
    if reserved != 0 {
        return None;
    }
    Some(u32::from_le_bytes(bytes[8..12].try_into().ok()?))
}

/// Per-slot inference state for [`crate::model::Qwen4Model`].
///
/// Holds:
/// - `30` Gated DeltaNet FP32 state matrices `S` + rolling `3`-frame `conv_state` buffers
/// - PLE rolling `9`-frame dilated `conv_state` + CPU `PleHashState`
/// - `10` QSA KV caches (`KvDtype::Fp16` or `KvDtype::Q8`)
/// - Last-token FP32 logits `[vocab_size]` and GPU 4-byte argmax slot
/// - Reusable CPU PLE gather scratch buffers (zero heap churn per decode step)
pub struct Qwen4State<B: Backend> {
    pub(crate) ple_states: Vec<Option<PleGpuState<B>>>,
    pub(crate) deltanet_states: Vec<Option<DeltaNetGpuState<B>>>,
    pub(crate) qsa_states: Vec<Option<QsaGpuState<B>>>,
    pub(crate) logits: View<B>,
    pub(crate) argmax_out: View<B>,
    pub(crate) topk_ids: View<B>,
    pub(crate) topk_vals: View<B>,
    pub(crate) topk_stats: View<B>,
    pub(crate) seq_len: u32,
    /// Next 1D text mRoPE position (`== seq_len` on text-only prompts; advances by
    /// `max(grid_t, grid_h/merge, grid_w/merge)` across each image/video span).
    pub(crate) rope_pos: u32,
    pub(crate) max_ctx: u32,
    pub(crate) kv_dtype: KvDtype,
    pub(crate) has_logits: bool,
    /// Precomputed greedy argmax for the current `logits` row (eliminates a second GPU roundtrip).
    pub(crate) cached_argmax: Option<u32>,
    /// Precomputed GPU top-K `(id, logit)` pairs and full-vocab tail stats for the current
    /// `logits` row (`None` when computed in [`Qwen4ReadoutMode::Argmax`] mode).
    pub(crate) cached_topk: Option<(Vec<(u32, f32)>, Qwen4VocabTailStats)>,
    pub(crate) ple_id_scratch: Vec<u64>,
    pub(crate) ple_bf16_scratch: Vec<u16>,
}

impl<B: Backend> Qwen4State<B> {
    /// Number of tokens currently committed into this slot's state.
    pub fn seq_len(&self) -> u32 {
        self.seq_len
    }

    /// Current KV/context position (alias for [`Self::seq_len`]).
    pub fn pos(&self) -> u32 {
        self.seq_len
    }

    /// Next 1D text mRoPE position (equals `seq_len` on pure-text prompts).
    pub fn rope_pos(&self) -> u32 {
        self.rope_pos
    }

    /// Maximum KV context capacity allocated for this slot.
    pub fn max_ctx(&self) -> u32 {
        self.max_ctx
    }

    /// KV cache element dtype configured for this slot.
    pub fn kv_dtype(&self) -> KvDtype {
        self.kv_dtype
    }

    /// Whether `logits` currently holds a valid last-token logit vector.
    pub fn has_logits(&self) -> bool {
        self.has_logits
    }

    /// Marks the ephemeral last-token logits slot invalid (used after prefix restore prior to
    /// suffix prefill).
    pub fn clear_logits(&mut self) {
        self.has_logits = false;
        self.cached_argmax = None;
        self.cached_topk = None;
    }

    /// Precomputed GPU top-K `(token_id, logit)` pairs for the current `logits` row, ordered
    /// descending by logit (`None` when computed in [`Qwen4ReadoutMode::Argmax`] mode).
    pub fn topk(&self) -> Option<&[(u32, f32)]> {
        self.cached_topk.as_ref().map(|(pairs, _)| pairs.as_slice())
    }

    /// Precomputed GPU full-vocab tail stats paired with [`Self::topk`] (`None` when computed in
    /// [`Qwen4ReadoutMode::Argmax`] mode).
    pub fn topk_stats(&self) -> Option<Qwen4VocabTailStats> {
        self.cached_topk.as_ref().map(|(_, stats)| *stats)
    }

    /// Returns `true` if any QSA indexer currently holds a partial 3D mRoPE group tail.
    pub fn has_3d_indexer_tail(&self) -> bool {
        self.qsa_states
            .iter()
            .flatten()
            .any(|q| q.indexer.tail_len > 0 && q.indexer.tail_is_3d)
    }

    /// Exact deterministic byte length produced by [`Self::recurrent_to_host`].
    pub fn recurrent_host_bytes(&self) -> u64 {
        let mut total = QWEN4_REC_HEADER_BYTES as u64;
        for ple in self.ple_states.iter().flatten() {
            // layer_idx(4) + hist_len(4) + eos(8) + prev_len(4) + prev(8*k) + elem(4) + len(8) + bytes
            total = total
                .saturating_add(4 + 4 + 8 + 4)
                .saturating_add((ple.hash.prev.len() as u64).saturating_mul(8))
                .saturating_add(4 + 8)
                .saturating_add(ple.conv_state.bytes());
        }
        for dn in self.deltanet_states.iter().flatten() {
            // layer_idx(4) + conv_hist(4) + s_elem(4) + s_len(8) + s_bytes + c_elem(4) + c_len(8) + c_bytes
            total = total
                .saturating_add(4 + 4 + 4 + 8)
                .saturating_add(dn.state_s.bytes())
                .saturating_add(4 + 8)
                .saturating_add(dn.conv_state.bytes());
        }
        for qsa in self.qsa_states.iter().flatten() {
            // layer_idx(4) + num_groups(4) + tail_len(4) + pos3d(12) + is_3d(4) + comp(4) + elem(4) + len(8) + bytes
            total = total
                .saturating_add(4 + 4 + 4 + 12 + 4 + 4 + 4 + 8)
                .saturating_add(qsa.indexer.k_raw_tail.bytes());
        }
        total
    }

    /// Serializes all fixed-size recurrent state (`30L` DeltaNet `S` + `conv_state`, PLE `hash` +
    /// `conv_state`, `10L` QSA indexer `k_raw_tail` + counters, `seq_len`, `rope_pos`, `kv_dtype`)
    /// to a self-describing little-endian host byte buffer (`~63.11 MiB` on `Qwen4-35B-A3B`).
    pub fn recurrent_to_host(&self, backend: &B) -> Result<Vec<u8>> {
        let total = usize::try_from(self.recurrent_host_bytes())
            .map_err(|_| Qwen4Error::InvalidInput("recurrent_to_host size overflow".into()))?;
        let num_layers = u32::try_from(self.ple_states.len())
            .map_err(|_| Qwen4Error::InvalidInput("layer count overflow".into()))?;
        let num_ple = self.ple_states.iter().flatten().count() as u32;
        let num_dn = self.deltanet_states.iter().flatten().count() as u32;
        let num_qsa = self.qsa_states.iter().flatten().count() as u32;

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&QWEN4_REC_MAGIC);
        out.extend_from_slice(&QWEN4_CKPT_SCHEMA.to_le_bytes());
        out.extend_from_slice(&self.seq_len.to_le_bytes());
        out.extend_from_slice(&self.rope_pos.to_le_bytes());
        out.extend_from_slice(&num_layers.to_le_bytes());
        out.extend_from_slice(&kv_dtype_to_code(self.kv_dtype).to_le_bytes());
        out.extend_from_slice(&num_ple.to_le_bytes());
        out.extend_from_slice(&num_dn.to_le_bytes());
        out.extend_from_slice(&num_qsa.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(out.len(), QWEN4_REC_HEADER_BYTES);

        let read_view = |v: &View<B>, dst: &mut Vec<u8>| -> Result<()> {
            let n = usize::try_from(v.bytes()).map_err(|_| {
                Qwen4Error::InvalidInput("recurrent view byte size overflow".into())
            })?;
            let start = dst.len();
            dst.resize(start + n, 0u8);
            if n > 0 {
                backend.read(&v.buf, v.offset, &mut dst[start..start + n])?;
            }
            Ok(())
        };

        for (i, ple_opt) in self.ple_states.iter().enumerate() {
            if let Some(ple) = ple_opt {
                out.extend_from_slice(&(i as u32).to_le_bytes());
                out.extend_from_slice(&ple.hist_len.to_le_bytes());
                out.extend_from_slice(&ple.hash.eos_token_id.to_le_bytes());
                out.extend_from_slice(&(ple.hash.prev.len() as u32).to_le_bytes());
                for &p in &ple.hash.prev {
                    out.extend_from_slice(&p.to_le_bytes());
                }
                out.extend_from_slice(&elem_to_code(ple.conv_state.elem).to_le_bytes());
                out.extend_from_slice(&ple.conv_state.bytes().to_le_bytes());
                read_view(&ple.conv_state, &mut out)?;
            }
        }

        for (i, dn_opt) in self.deltanet_states.iter().enumerate() {
            if let Some(dn) = dn_opt {
                out.extend_from_slice(&(i as u32).to_le_bytes());
                out.extend_from_slice(&dn.conv_hist.to_le_bytes());
                out.extend_from_slice(&elem_to_code(dn.state_s.elem).to_le_bytes());
                out.extend_from_slice(&dn.state_s.bytes().to_le_bytes());
                read_view(&dn.state_s, &mut out)?;
                out.extend_from_slice(&elem_to_code(dn.conv_state.elem).to_le_bytes());
                out.extend_from_slice(&dn.conv_state.bytes().to_le_bytes());
                read_view(&dn.conv_state, &mut out)?;
            }
        }

        for (i, qsa_opt) in self.qsa_states.iter().enumerate() {
            if let Some(qsa) = qsa_opt {
                let idx = &qsa.indexer;
                let comp = idx.compress_ratio.max(1);
                if idx
                    .num_complete_groups
                    .saturating_mul(comp)
                    .saturating_add(idx.tail_len)
                    != self.seq_len
                    || idx.tail_len >= comp
                {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "qsa layer {i}: indexer state ({}*{comp} + {}) != seq_len {}",
                        idx.num_complete_groups, idx.tail_len, self.seq_len
                    )));
                }
                out.extend_from_slice(&(i as u32).to_le_bytes());
                out.extend_from_slice(&idx.num_complete_groups.to_le_bytes());
                out.extend_from_slice(&idx.tail_len.to_le_bytes());
                for &c in &idx.tail_start_pos3d {
                    out.extend_from_slice(&c.to_le_bytes());
                }
                out.extend_from_slice(&u32::from(idx.tail_is_3d).to_le_bytes());
                out.extend_from_slice(&comp.to_le_bytes());
                out.extend_from_slice(&elem_to_code(idx.k_raw_tail.elem).to_le_bytes());
                out.extend_from_slice(&idx.k_raw_tail.bytes().to_le_bytes());
                read_view(&idx.k_raw_tail, &mut out)?;
            }
        }

        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    /// Validates and restores all recurrent state from a host buffer produced by
    /// [`Self::recurrent_to_host`]. Two-pass validated: rejects corrupt or mismatched buffers
    /// before mutating any GPU buffer or CPU counter on `self`.
    pub fn recurrent_from_host(
        &mut self,
        backend: &B,
        expected_pos: u32,
        bytes: &[u8],
    ) -> Result<()> {
        if bytes.len() < QWEN4_REC_HEADER_BYTES || bytes[0..4] != QWEN4_REC_MAGIC {
            return Err(Qwen4Error::InvalidInput(
                "invalid Qwen4 recurrent checkpoint magic".into(),
            ));
        }
        let mut off = 4usize;
        let schema = read_u32_le(bytes, &mut off)?;
        if schema != QWEN4_CKPT_SCHEMA {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4 recurrent checkpoint schema {schema} != {QWEN4_CKPT_SCHEMA}"
            )));
        }
        let seq_len = read_u32_le(bytes, &mut off)?;
        let rope_pos = read_u32_le(bytes, &mut off)?;
        let num_layers = read_u32_le(bytes, &mut off)?;
        let kv_code = read_u32_le(bytes, &mut off)?;
        let num_ple = read_u32_le(bytes, &mut off)?;
        let num_dn = read_u32_le(bytes, &mut off)?;
        let num_qsa = read_u32_le(bytes, &mut off)?;
        let reserved = read_u32_le(bytes, &mut off)?;

        let expected_ple = self.ple_states.iter().flatten().count() as u32;
        let expected_dn = self.deltanet_states.iter().flatten().count() as u32;
        let expected_qsa = self.qsa_states.iter().flatten().count() as u32;
        if seq_len != expected_pos
            || seq_len > self.max_ctx
            || num_layers as usize != self.ple_states.len()
            || kv_code != kv_dtype_to_code(self.kv_dtype)
            || num_ple != expected_ple
            || num_dn != expected_dn
            || num_qsa != expected_qsa
            || reserved != 0
        {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4 recurrent checkpoint header mismatch (seq_len={seq_len}, expected={expected_pos}, max_ctx={}, kv={kv_code})",
                self.max_ctx
            )));
        }

        // Pass 1: parse & validate every layer before mutating `self`.
        struct ParsedPle<'a> {
            layer_idx: usize,
            eos_token_id: i64,
            prev: Vec<i64>,
            conv_bytes: &'a [u8],
        }
        struct ParsedDn<'a> {
            layer_idx: usize,
            state_s_bytes: &'a [u8],
            conv_bytes: &'a [u8],
        }
        struct ParsedQsa<'a> {
            layer_idx: usize,
            num_complete_groups: u32,
            tail_len: u32,
            tail_start_pos3d: [u32; 3],
            tail_is_3d: bool,
            tail_bytes: &'a [u8],
        }

        let mut parsed_ple = Vec::with_capacity(expected_ple as usize);
        for (i, ple_opt) in self.ple_states.iter().enumerate() {
            if let Some(ple) = ple_opt {
                let layer_idx = read_u32_le(bytes, &mut off)? as usize;
                let hist_len = read_u32_le(bytes, &mut off)?;
                let eos_token_id = read_i64_le(bytes, &mut off)?;
                let prev_len = read_u32_le(bytes, &mut off)? as usize;
                if layer_idx != i
                    || hist_len != ple.hist_len
                    || prev_len != ple.hash.prev.len()
                    || eos_token_id != ple.hash.eos_token_id
                {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "PLE layer {i} recurrent metadata mismatch"
                    )));
                }
                let mut prev = Vec::with_capacity(prev_len);
                for _ in 0..prev_len {
                    prev.push(read_i64_le(bytes, &mut off)?);
                }
                let elem_code = read_u32_le(bytes, &mut off)?;
                let byte_len = read_u64_le(bytes, &mut off)?;
                if elem_code != elem_to_code(ple.conv_state.elem)
                    || byte_len != ple.conv_state.bytes()
                {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "PLE layer {i} conv_state shape/dtype mismatch"
                    )));
                }
                let conv_bytes = read_slice(bytes, &mut off, byte_len as usize)?;
                parsed_ple.push(ParsedPle {
                    layer_idx,
                    eos_token_id,
                    prev,
                    conv_bytes,
                });
            }
        }

        let mut parsed_dn = Vec::with_capacity(expected_dn as usize);
        for (i, dn_opt) in self.deltanet_states.iter().enumerate() {
            if let Some(dn) = dn_opt {
                let layer_idx = read_u32_le(bytes, &mut off)? as usize;
                let conv_hist = read_u32_le(bytes, &mut off)?;
                let s_elem = read_u32_le(bytes, &mut off)?;
                let s_len = read_u64_le(bytes, &mut off)?;
                if layer_idx != i
                    || conv_hist != dn.conv_hist
                    || s_elem != elem_to_code(dn.state_s.elem)
                    || s_len != dn.state_s.bytes()
                {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "DeltaNet layer {i} state_s metadata mismatch"
                    )));
                }
                let state_s_bytes = read_slice(bytes, &mut off, s_len as usize)?;
                let c_elem = read_u32_le(bytes, &mut off)?;
                let c_len = read_u64_le(bytes, &mut off)?;
                if c_elem != elem_to_code(dn.conv_state.elem) || c_len != dn.conv_state.bytes() {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "DeltaNet layer {i} conv_state metadata mismatch"
                    )));
                }
                let conv_bytes = read_slice(bytes, &mut off, c_len as usize)?;
                parsed_dn.push(ParsedDn {
                    layer_idx,
                    state_s_bytes,
                    conv_bytes,
                });
            }
        }

        let mut parsed_qsa = Vec::with_capacity(expected_qsa as usize);
        for (i, qsa_opt) in self.qsa_states.iter().enumerate() {
            if let Some(qsa) = qsa_opt {
                let idx = &qsa.indexer;
                let comp = idx.compress_ratio.max(1);
                let layer_idx = read_u32_le(bytes, &mut off)? as usize;
                let num_complete_groups = read_u32_le(bytes, &mut off)?;
                let tail_len = read_u32_le(bytes, &mut off)?;
                let p0 = read_u32_le(bytes, &mut off)?;
                let p1 = read_u32_le(bytes, &mut off)?;
                let p2 = read_u32_le(bytes, &mut off)?;
                let is_3d_u32 = read_u32_le(bytes, &mut off)?;
                let file_comp = read_u32_le(bytes, &mut off)?;
                let t_elem = read_u32_le(bytes, &mut off)?;
                let t_len = read_u64_le(bytes, &mut off)?;
                if layer_idx != i
                    || file_comp != comp
                    || is_3d_u32 > 1
                    || tail_len >= comp
                    || num_complete_groups
                        .saturating_mul(comp)
                        .saturating_add(tail_len)
                        != expected_pos
                    || num_complete_groups > idx.max_groups
                    || t_elem != elem_to_code(idx.k_raw_tail.elem)
                    || t_len != idx.k_raw_tail.bytes()
                {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "QSA layer {i} indexer recurrent metadata mismatch"
                    )));
                }
                let tail_bytes = read_slice(bytes, &mut off, t_len as usize)?;
                parsed_qsa.push(ParsedQsa {
                    layer_idx,
                    num_complete_groups,
                    tail_len,
                    tail_start_pos3d: [p0, p1, p2],
                    tail_is_3d: is_3d_u32 != 0,
                    tail_bytes,
                });
            }
        }

        if off != bytes.len() {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4 recurrent checkpoint has {} trailing bytes",
                bytes.len() - off
            )));
        }

        // Pass 2: write all validated GPU buffers and update CPU metadata.
        for p in parsed_ple {
            let ple = self.ple_states[p.layer_idx]
                .as_mut()
                .expect("validated PLE layer");
            if !p.conv_bytes.is_empty() {
                backend.write(&ple.conv_state.buf, ple.conv_state.offset, p.conv_bytes)?;
            }
            ple.hash.eos_token_id = p.eos_token_id;
            ple.hash.prev = p.prev;
        }
        for d in parsed_dn {
            let dn = self.deltanet_states[d.layer_idx]
                .as_ref()
                .expect("validated DeltaNet layer");
            if !d.state_s_bytes.is_empty() {
                backend.write(&dn.state_s.buf, dn.state_s.offset, d.state_s_bytes)?;
            }
            if !d.conv_bytes.is_empty() {
                backend.write(&dn.conv_state.buf, dn.conv_state.offset, d.conv_bytes)?;
            }
        }
        for q in parsed_qsa {
            let qsa = self.qsa_states[q.layer_idx]
                .as_mut()
                .expect("validated QSA layer");
            if !q.tail_bytes.is_empty() {
                backend.write(
                    &qsa.indexer.k_raw_tail.buf,
                    qsa.indexer.k_raw_tail.offset,
                    q.tail_bytes,
                )?;
            }
            qsa.indexer.num_complete_groups = q.num_complete_groups;
            qsa.indexer.tail_len = q.tail_len;
            qsa.indexer.tail_start_pos3d = q.tail_start_pos3d;
            qsa.indexer.tail_is_3d = q.tail_is_3d;
        }

        self.seq_len = seq_len;
        self.rope_pos = rope_pos;
        self.has_logits = false;
        self.cached_argmax = None;
        self.cached_topk = None;
        Ok(())
    }

    /// Exact deterministic byte length of [`Self::qsa_kv_segment_to_host`] for `[start..end)`.
    pub fn qsa_kv_segment_bytes(&self, tc: &TextConfig, start: u32, end: u32) -> Result<u64> {
        if start > end {
            return Err(Qwen4Error::InvalidInput(format!(
                "qsa_kv_segment_bytes: start {start} > end {end}"
            )));
        }
        let rows = u64::from(end - start);
        let nkv = u64::from(tc.num_key_value_heads);
        let head_dim = u64::from(tc.head_dim);
        let comp = tc.indexer_compress_ratio.max(1);
        let g_cnt = u64::from((end / comp).saturating_sub(start / comp));
        let idx_k_bytes = g_cnt
            .saturating_mul(u64::from(tc.indexer_kv_heads))
            .saturating_mul(u64::from(tc.indexer_head_dim))
            .saturating_mul(Elem::F16.size() as u64);
        let per_layer_kv = match self.kv_dtype {
            KvDtype::Fp16 => rows
                .saturating_mul(nkv)
                .saturating_mul(head_dim)
                .saturating_mul(Elem::F16.size() as u64)
                .saturating_mul(2),
            KvDtype::Q8 => {
                let codes = rows
                    .saturating_mul(nkv)
                    .saturating_mul(head_dim)
                    .saturating_mul(2);
                let scales = rows
                    .saturating_mul(nkv)
                    .saturating_mul(Elem::F32.size() as u64)
                    .saturating_mul(2);
                codes.saturating_add(scales)
            }
        };
        let n_qsa = self.qsa_states.iter().flatten().count() as u64;
        Ok((QWEN4_KV_HEADER_BYTES as u64)
            .saturating_add(n_qsa.saturating_mul(per_layer_kv.saturating_add(idx_k_bytes))))
    }

    /// Serializes all QSA KV rows in `[start..end)` and compressed MQA indexer groups in
    /// `[start/comp .. end/comp)` across every QSA layer (`~10.78 KiB/tok` for `Q8` on
    /// `Qwen4-35B-A3B`).
    pub fn qsa_kv_segment_to_host(
        &self,
        backend: &B,
        tc: &TextConfig,
        start: u32,
        end: u32,
    ) -> Result<Vec<u8>> {
        if start > end || end > self.seq_len {
            return Err(Qwen4Error::InvalidInput(format!(
                "qsa_kv_segment_to_host: range {start}..{end} out of seq_len {}",
                self.seq_len
            )));
        }
        let total = usize::try_from(self.qsa_kv_segment_bytes(tc, start, end)?)
            .map_err(|_| Qwen4Error::InvalidInput("qsa_kv_segment_to_host overflow".into()))?;
        let n_qsa = self.qsa_states.iter().flatten().count() as u32;
        let comp = tc.indexer_compress_ratio.max(1);

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&QWEN4_KV_MAGIC);
        out.extend_from_slice(&QWEN4_CKPT_SCHEMA.to_le_bytes());
        out.extend_from_slice(&start.to_le_bytes());
        out.extend_from_slice(&end.to_le_bytes());
        out.extend_from_slice(&kv_dtype_to_code(self.kv_dtype).to_le_bytes());
        out.extend_from_slice(&n_qsa.to_le_bytes());
        out.extend_from_slice(&tc.num_key_value_heads.to_le_bytes());
        out.extend_from_slice(&tc.head_dim.to_le_bytes());
        out.extend_from_slice(&tc.indexer_kv_heads.to_le_bytes());
        out.extend_from_slice(&tc.indexer_head_dim.to_le_bytes());
        out.extend_from_slice(&comp.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(out.len(), QWEN4_KV_HEADER_BYTES);

        let rows = u64::from(end - start);
        let row_kv_elems = u64::from(tc.num_key_value_heads) * u64::from(tc.head_dim);
        let row_sc_elems = u64::from(tc.num_key_value_heads);
        let kv_off = u64::from(start) * row_kv_elems;
        let kv_len = rows * row_kv_elems;
        let sc_off = u64::from(start) * row_sc_elems;
        let sc_len = rows * row_sc_elems;

        let g0 = u64::from(start / comp);
        let g1 = u64::from(end / comp);
        let g_elems_per = u64::from(tc.indexer_kv_heads) * u64::from(tc.indexer_head_dim);
        let g_off = g0 * g_elems_per;
        let g_len = (g1 - g0) * g_elems_per;

        let read_sub =
            |v: &View<B>, elem_off: u64, elem_len: u64, dst: &mut Vec<u8>| -> Result<()> {
                if elem_len == 0 {
                    return Ok(());
                }
                let sub = v.slice(elem_off, elem_len);
                let n = usize::try_from(sub.bytes())
                    .map_err(|_| Qwen4Error::InvalidInput("kv slice size overflow".into()))?;
                let pos = dst.len();
                dst.resize(pos + n, 0u8);
                backend.read(&sub.buf, sub.offset, &mut dst[pos..pos + n])?;
                Ok(())
            };

        for qsa in self.qsa_states.iter().flatten() {
            match &qsa.kv {
                QsaKvCache::Fp16 { k, v } => {
                    read_sub(k, kv_off, kv_len, &mut out)?;
                    read_sub(v, kv_off, kv_len, &mut out)?;
                }
                QsaKvCache::Q8 {
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                } => {
                    read_sub(k_codes, kv_off, kv_len, &mut out)?;
                    read_sub(v_codes, kv_off, kv_len, &mut out)?;
                    read_sub(k_scales, sc_off, sc_len, &mut out)?;
                    read_sub(v_scales, sc_off, sc_len, &mut out)?;
                }
            }
            read_sub(&qsa.indexer.k_groups, g_off, g_len, &mut out)?;
        }

        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    /// Validates and restores the leading `[expected_start..upto)` prefix of a serialized QSA KV +
    /// indexer segment covering `[expected_start..expected_end)` directly into GPU KV memory.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_kv_segment_from_host_prefix(
        &mut self,
        backend: &B,
        tc: &TextConfig,
        expected_start: u32,
        expected_end: u32,
        upto: u32,
        bytes: &[u8],
    ) -> Result<()> {
        if expected_start > expected_end || upto < expected_start || upto > expected_end {
            return Err(Qwen4Error::InvalidInput(format!(
                "qsa_kv_segment_from_host_prefix: invalid range start={expected_start} upto={upto} end={expected_end}"
            )));
        }
        if upto > self.max_ctx {
            return Err(Qwen4Error::InvalidInput(format!(
                "qsa_kv_segment_from_host_prefix: upto {upto} > max_ctx {}",
                self.max_ctx
            )));
        }
        if bytes.len() < QWEN4_KV_HEADER_BYTES || bytes[0..4] != QWEN4_KV_MAGIC {
            return Err(Qwen4Error::InvalidInput(
                "invalid Qwen4 KV segment magic".into(),
            ));
        }
        let mut off = 4usize;
        let schema = read_u32_le(bytes, &mut off)?;
        let start = read_u32_le(bytes, &mut off)?;
        let end = read_u32_le(bytes, &mut off)?;
        let kv_code = read_u32_le(bytes, &mut off)?;
        let n_qsa = read_u32_le(bytes, &mut off)?;
        let nkv = read_u32_le(bytes, &mut off)?;
        let head_dim = read_u32_le(bytes, &mut off)?;
        let idx_nkv = read_u32_le(bytes, &mut off)?;
        let idx_hd = read_u32_le(bytes, &mut off)?;
        let comp = read_u32_le(bytes, &mut off)?;
        let reserved = read_u32_le(bytes, &mut off)?;

        let expected_qsa = self.qsa_states.iter().flatten().count() as u32;
        let expected_comp = tc.indexer_compress_ratio.max(1);
        if schema != QWEN4_CKPT_SCHEMA
            || start != expected_start
            || end != expected_end
            || kv_code != kv_dtype_to_code(self.kv_dtype)
            || n_qsa != expected_qsa
            || nkv != tc.num_key_value_heads
            || head_dim != tc.head_dim
            || idx_nkv != tc.indexer_kv_heads
            || idx_hd != tc.indexer_head_dim
            || comp != expected_comp
            || reserved != 0
        {
            return Err(Qwen4Error::InvalidInput(
                "Qwen4 KV segment header mismatch".into(),
            ));
        }

        let expected_len = self.qsa_kv_segment_bytes(tc, start, end)?;
        if bytes.len() as u64 != expected_len {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4 KV segment byte len {} != expected {expected_len}",
                bytes.len()
            )));
        }

        let seg_rows = u64::from(end - start);
        let write_rows = u64::from(upto - start);
        let row_kv_elems = u64::from(nkv) * u64::from(head_dim);
        let row_sc_elems = u64::from(nkv);
        let kv_off = u64::from(start) * row_kv_elems;
        let sc_off = u64::from(start) * row_sc_elems;

        let g0 = u64::from(start / comp);
        let seg_g = u64::from(end / comp) - g0;
        let write_g = u64::from(upto / comp) - g0;
        let g_elems_per = u64::from(idx_nkv) * u64::from(idx_hd);
        let g_off = g0 * g_elems_per;

        let write_sub = |v: &View<B>,
                         elem_off: u64,
                         seg_elems: u64,
                         write_elems: u64,
                         cur: &mut usize|
         -> Result<()> {
            let seg_bytes = (seg_elems as usize) * v.elem.size();
            let write_bytes = (write_elems as usize) * v.elem.size();
            let src = read_slice(bytes, cur, seg_bytes)?;
            if write_bytes > 0 {
                let sub = v.slice(elem_off, write_elems);
                backend.write(&sub.buf, sub.offset, &src[..write_bytes])?;
            }
            Ok(())
        };

        for qsa in self.qsa_states.iter().flatten() {
            match &qsa.kv {
                QsaKvCache::Fp16 { k, v } => {
                    write_sub(
                        k,
                        kv_off,
                        seg_rows * row_kv_elems,
                        write_rows * row_kv_elems,
                        &mut off,
                    )?;
                    write_sub(
                        v,
                        kv_off,
                        seg_rows * row_kv_elems,
                        write_rows * row_kv_elems,
                        &mut off,
                    )?;
                }
                QsaKvCache::Q8 {
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                } => {
                    write_sub(
                        k_codes,
                        kv_off,
                        seg_rows * row_kv_elems,
                        write_rows * row_kv_elems,
                        &mut off,
                    )?;
                    write_sub(
                        v_codes,
                        kv_off,
                        seg_rows * row_kv_elems,
                        write_rows * row_kv_elems,
                        &mut off,
                    )?;
                    write_sub(
                        k_scales,
                        sc_off,
                        seg_rows * row_sc_elems,
                        write_rows * row_sc_elems,
                        &mut off,
                    )?;
                    write_sub(
                        v_scales,
                        sc_off,
                        seg_rows * row_sc_elems,
                        write_rows * row_sc_elems,
                        &mut off,
                    )?;
                }
            }
            write_sub(
                &qsa.indexer.k_groups,
                g_off,
                seg_g * g_elems_per,
                write_g * g_elems_per,
                &mut off,
            )?;
        }

        debug_assert_eq!(off, bytes.len());
        Ok(())
    }
}

pub(crate) struct DeltaNetSnapshot<B: Backend> {
    pub state_s: View<B>,
    pub conv_state: View<B>,
}

pub(crate) struct PleSnapshot<B: Backend> {
    pub hash: PleHashState,
    pub conv_state: View<B>,
}

pub(crate) struct QsaIndexerSnapshot<B: Backend> {
    pub k_raw_tail: View<B>,
    pub num_complete_groups: u32,
    pub tail_len: u32,
    pub tail_start_pos3d: [u32; 3],
    pub tail_is_3d: bool,
}

/// Per-layer cached DeltaNet recurrent inputs captured during `verify_chain_into` (`<= 8` rows)
/// so partial-accept `commit_accepted` replays ONLY the tiny recurrent state update (0 matmuls!).
pub(crate) struct DeltaNetReplay<B: Backend> {
    pub qkv_raw: View<B>,
    pub qkv_act: View<B>,
    pub q_norm: View<B>,
    pub k_norm: View<B>,
    pub decay: View<B>,
    pub beta: View<B>,
}

/// Per-layer cached PLE conv input captured during `verify_chain_into` (`<= 8` rows).
pub(crate) struct PleReplay<B: Backend> {
    pub normed: View<B>,
}

/// Per-layer cached QSA indexer `iqk` projection captured during `verify_chain_into` (`<= 8` rows).
pub(crate) struct QsaIndexerReplay<B: Backend> {
    pub iqk: View<B>,
}

/// GPU + CPU snapshot of all fixed-size recurrent states (`~63.11 MiB` on `Qwen4-35B-A3B`) plus
/// reusable verify-chain replay buffers (`~26.8 MiB`) enabling zero-matmul exact partial-accept
/// rollback (`commit_accepted` in `< 1.5 ms` instead of a second 40-layer forward pass).
pub struct Qwen4RecurrentSnapshot<B: Backend> {
    pub(crate) ple_snaps: Vec<Option<PleSnapshot<B>>>,
    pub(crate) deltanet_snaps: Vec<Option<DeltaNetSnapshot<B>>>,
    pub(crate) qsa_idx_snaps: Vec<Option<QsaIndexerSnapshot<B>>>,
    pub(crate) ple_replays: Vec<Option<PleReplay<B>>>,
    pub(crate) deltanet_replays: Vec<Option<DeltaNetReplay<B>>>,
    pub(crate) qsa_idx_replays: Vec<Option<QsaIndexerReplay<B>>>,
    pub(crate) verify_logits: View<B>,
    pub(crate) verify_argmax: View<B>,
    pub(crate) verify_topk_ids: View<B>,
    pub(crate) verify_topk_vals: View<B>,
    pub(crate) verify_topk_stats: View<B>,
    pub(crate) rope_pos: u32,
    pub(crate) verified_tokens: Vec<u32>,
    pub(crate) verified_argmax: Vec<u32>,
    pub(crate) verified_topk: Vec<(u32, f32)>,
    pub(crate) verified_topk_k: u32,
    pub(crate) verified_topk_stats: Vec<Qwen4VocabTailStats>,
    pub(crate) verified_kv_pos_before: u32,
    pub(crate) verified_rope_pos_before: u32,
    pub(crate) replay_valid: bool,
    pub(crate) verified_tree: bool,
}

impl<B: Backend> Qwen4RecurrentSnapshot<B> {
    pub(crate) fn verified_topk_row(
        &self,
        idx: usize,
    ) -> Option<(Vec<(u32, f32)>, Qwen4VocabTailStats)> {
        let k = self.verified_topk_k as usize;
        if k == 0 {
            return None;
        }
        let stats = *self.verified_topk_stats.get(idx)?;
        let start = idx.checked_mul(k)?;
        let pairs = self.verified_topk.get(start..start + k)?;
        Some((pairs.to_vec(), stats))
    }
}

#[cfg(all(test, target_os = "macos"))]
mod host_serialization_tests {
    use std::sync::Arc;

    use gpu_rt::metal;

    use super::*;
    use crate::bill::PleMode;
    use crate::config::Qwen4Config;
    use crate::model::{Qwen4LoadOpts, Qwen4Model};
    use crate::toypack::{ToyPackKind, generate_toy_pack};

    #[test]
    fn host_roundtrip_zero_ulp_q8_and_fp16_including_sparse_and_partial_segment() {
        let mut cfg = Qwen4Config::tiny_toy();
        cfg.text_config.indexer_budget = 8;
        cfg.text_config.indexer_compress_ratio = 4;
        cfg.text_config.max_position_embeddings = 128;
        cfg.validate().unwrap();
        let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, 0x57A7_E001).unwrap();

        // Prefix length 13 (non-multiple of compress_ratio=4, > indexer_budget=8) + suffix 7.
        let prefix: Vec<u32> = (0..13u32)
            .map(|i| (i * 7 + 3) % cfg.text_config.vocab_size)
            .collect();
        let suffix: Vec<u32> = (0..7u32)
            .map(|i| (i * 11 + 5) % cfg.text_config.vocab_size)
            .collect();

        for kv_dtype in [KvDtype::Q8, KvDtype::Fp16] {
            let bk = Arc::new(metal().expect("metal"));
            let opts = Qwen4LoadOpts {
                ple_mode: PleMode::Mmap,
                kv_dtype,
                max_ctx: 64,
                max_chunk: 64,
                ..Qwen4LoadOpts::default()
            };
            let model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();

            // Cold baseline: prefill(prefix) -> prefill(suffix) -> decode 3 tokens.
            let mut st_cold = model.new_state(64).unwrap();
            model.prefill_slice(&mut st_cold, &prefix, false).unwrap();

            // Serialize recurrent state at pos=13 AND two disjoint KV segments [0..6) and [6..13)
            // (deliberately not aligned to compress_ratio=4!) plus an oversized segment [0..16)
            // tested via partial restore `upto = 13`.
            let rec_bytes = model.recurrent_to_host(&st_cold).unwrap();
            assert_eq!(rec_bytes.len() as u64, model.recurrent_host_bytes(&st_cold));
            assert_eq!(host_recurrent_pos(&rec_bytes), Some(13));
            let seg0 = model.qsa_kv_segment_to_host(&st_cold, 0, 6).unwrap();
            let seg1 = model.qsa_kv_segment_to_host(&st_cold, 6, 13).unwrap();

            // Continue cold baseline through suffix + 3 decode steps.
            model.prefill_slice(&mut st_cold, &suffix, true).unwrap();
            let seg_over = model.qsa_kv_segment_to_host(&st_cold, 0, 16).unwrap();
            let cold_logits0 = model.logits_f32(&st_cold).unwrap();
            let mut cold_toks = Vec::new();
            for _ in 0..3 {
                let tok = model.argmax(&st_cold).unwrap();
                cold_toks.push(tok);
                model.decode_step(&mut st_cold, tok).unwrap();
            }
            let cold_logits_end = model.logits_f32(&st_cold).unwrap();

            // Path 1: Restore disjoint segments [0..6) + [6..13) + recurrent(13) into fresh state.
            let mut st_rest = model.new_state(64).unwrap();
            model
                .qsa_kv_segment_from_host_prefix(&mut st_rest, 0, 6, 6, &seg0)
                .unwrap();
            model
                .qsa_kv_segment_from_host_prefix(&mut st_rest, 6, 13, 13, &seg1)
                .unwrap();
            model
                .recurrent_from_host(&mut st_rest, 13, &rec_bytes)
                .unwrap();
            assert_eq!(st_rest.seq_len(), 13);
            assert_eq!(st_rest.rope_pos(), 13);
            assert!(!st_rest.has_logits());

            model.prefill_slice(&mut st_rest, &suffix, true).unwrap();
            let rest_logits0 = model.logits_f32(&st_rest).unwrap();
            let cold_bits0: Vec<u32> = cold_logits0.iter().map(|x| x.to_bits()).collect();
            let rest_bits0: Vec<u32> = rest_logits0.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                cold_bits0, rest_bits0,
                "{kv_dtype:?}: 0-ULP logits after disjoint restore"
            );

            let mut rest_toks = Vec::new();
            for _ in 0..3 {
                let tok = model.argmax(&st_rest).unwrap();
                rest_toks.push(tok);
                model.decode_step(&mut st_rest, tok).unwrap();
            }
            assert_eq!(cold_toks, rest_toks);
            let rest_bits_end: Vec<u32> = model
                .logits_f32(&st_rest)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            let cold_bits_end: Vec<u32> = cold_logits_end.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                cold_bits_end, rest_bits_end,
                "{kv_dtype:?}: 0-ULP logits after 3 decode steps"
            );

            // Path 2: Partial-prefix restore from oversized [0..16) segment using `upto = 13`.
            let mut st_part = model.new_state(64).unwrap();
            model
                .qsa_kv_segment_from_host_prefix(&mut st_part, 0, 16, 13, &seg_over)
                .unwrap();
            model
                .recurrent_from_host(&mut st_part, 13, &rec_bytes)
                .unwrap();
            model.prefill_slice(&mut st_part, &suffix, true).unwrap();
            let part_bits0: Vec<u32> = model
                .logits_f32(&st_part)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            assert_eq!(
                cold_bits0, part_bits0,
                "{kv_dtype:?}: 0-ULP logits after partial segment restore"
            );

            // Corruption & mismatch checks must reject without mutating seq_len.
            let mut st_bad = model.new_state(64).unwrap();
            assert!(
                model
                    .recurrent_from_host(&mut st_bad, 12, &rec_bytes)
                    .is_err()
            );
            assert!(
                model
                    .recurrent_from_host(&mut st_bad, 13, &rec_bytes[..rec_bytes.len() - 1])
                    .is_err()
            );
            let mut bad_magic = rec_bytes.clone();
            bad_magic[0] ^= 1;
            assert!(
                model
                    .recurrent_from_host(&mut st_bad, 13, &bad_magic)
                    .is_err()
            );
            assert_eq!(st_bad.seq_len(), 0);
            assert!(
                model
                    .qsa_kv_segment_from_host_prefix(&mut st_bad, 0, 6, 6, &seg0[..seg0.len() - 1])
                    .is_err()
            );
        }
    }
}
