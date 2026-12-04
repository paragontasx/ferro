//! Mutable per-slot GPU inference state (`Qwen4State`) and recurrent state snapshot
//! (`Qwen4RecurrentSnapshot`) for speculative rollback (DFlash2 / MTP).

use gpu_rt::{Backend, View};

use crate::bill::KvDtype;
use crate::deltanet::DeltaNetGpuState;
use crate::ple::PleGpuState;
use crate::ple_hash::PleHashState;
use crate::qsa::QsaGpuState;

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
    pub(crate) seq_len: u32,
    /// Next 1D text mRoPE position (`== seq_len` on text-only prompts; advances by
    /// `max(grid_t, grid_h/merge, grid_w/merge)` across each image/video span).
    pub(crate) rope_pos: u32,
    pub(crate) max_ctx: u32,
    pub(crate) kv_dtype: KvDtype,
    pub(crate) has_logits: bool,
    /// Precomputed greedy argmax for the current `logits` row (eliminates a second GPU roundtrip).
    pub(crate) cached_argmax: Option<u32>,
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
    pub(crate) rope_pos: u32,
    pub(crate) verified_tokens: Vec<u32>,
    pub(crate) verified_argmax: Vec<u32>,
    pub(crate) verified_kv_pos_before: u32,
    pub(crate) verified_rope_pos_before: u32,
    pub(crate) replay_valid: bool,
}
