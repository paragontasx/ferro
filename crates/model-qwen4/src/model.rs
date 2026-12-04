//! `serve`-ready Metal GPU text engine for Qwen4 (`Qwen4-35B-A3B`), supporting BOTH full-fat
//! BF16 (`Milestone M1a`) and MLX affine (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64, 128}`)
//! weights with lossless `mmap` or `resident` PLE tables and FP16 / Q8 QSA KV caches.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, View};
use safetensors_mmap::Pack;

use crate::admit::{AdmissionReport, AdmitOpts, admit_pack};
use crate::bill::{KvDtype, PleMode};
use crate::config::Qwen4Config;
use crate::error::{Qwen4Error, Result};
use crate::gpu::Kit;
use crate::gpu_weights::{GpuEmbed, GpuLinear, GpuPackLoader};
use crate::hc::{HcGpuWeights, embed_repeat_hc};
use crate::layer::{AttnGpuLayer, Qwen4Layer};
use crate::state::{
    DeltaNetSnapshot, PleSnapshot, QsaIndexerSnapshot, Qwen4RecurrentSnapshot, Qwen4State,
};
use crate::taps::{Qwen4TapMode, TapCapture};

/// Which rows' logits to compute in [`Qwen4Model::run_chunk_with_mode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogitsMode {
    None,
    Last,
    All,
}

/// Load-time options for [`Qwen4Model`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4LoadOpts {
    /// PLE n-gram table residency (`PleMode::Mmap` = 0 GiB GPU wired, `PleMode::Resident` = host RAM).
    pub ple_mode: PleMode,
    /// Optional standalone lossless Q8/BF16 PLE path (`--ple-path <file|dir>`).
    pub ple_path: Option<PathBuf>,
    /// Allow lossy `< 8`-bit PLE tables (default `false`: Owner decision #2 refuses `< 8`-bit PLE).
    pub allow_lossy_ple: bool,
    /// QSA KV cache dtype (`KvDtype::Q8` or `KvDtype::Fp16`).
    pub kv_dtype: KvDtype,
    /// Default maximum context length per slot.
    pub max_ctx: u32,
    /// Maximum tokens processed in a single prefill GPU batch.
    pub max_chunk: u32,
}

impl Default for Qwen4LoadOpts {
    fn default() -> Self {
        Self {
            ple_mode: PleMode::Mmap,
            ple_path: None,
            allow_lossy_ple: false,
            kv_dtype: KvDtype::Q8,
            max_ctx: 2048,
            max_chunk: 64,
        }
    }
}

/// Complete GPU text inference engine for Qwen4 (`Qwen4-35B-A3B`).
pub struct Qwen4Model<B: Backend> {
    kit: Kit<B>,
    config: Qwen4Config,
    admission: AdmissionReport,
    opts: Qwen4LoadOpts,
    embed_tokens: GpuEmbed<B>,
    layers: Vec<Qwen4Layer<B>>,
    final_hc_mixer: HcGpuWeights<B>,
    lm_head: GpuLinear<B>,
}

impl<B: Backend> Qwen4Model<B> {
    /// Admits and loads a Qwen4 pack directory onto `backend` using streamed per-tensor upload.
    pub fn load(backend: B, dir: &Path, opts: &Qwen4LoadOpts) -> Result<Self> {
        Self::load_arc(Arc::new(backend), dir, opts)
    }

    /// Admits and loads a Qwen4 pack directory onto a shared `Arc<B>` backend.
    pub fn load_arc(backend: Arc<B>, dir: &Path, opts: &Qwen4LoadOpts) -> Result<Self> {
        let config = Qwen4Config::from_dir(dir)?;
        let pack = Arc::new(Pack::open(dir)?);
        let admit_opts = AdmitOpts {
            ple_path: opts.ple_path.clone(),
            allow_lossy_ple: opts.allow_lossy_ple,
            disable_vision: true,
            disable_mtp: true,
        };
        let admission = admit_pack(&config, &pack, &admit_opts)?;
        let kit = Kit::new(backend)?;
        let loader = GpuPackLoader::new(&pack, &admission, &kit);

        let tc = &config.text_config;
        let embed_tokens = loader.load_embed(tc.vocab_size, tc.hidden_size)?;
        let final_hc_mixer = HcGpuWeights::load(&loader, "hyper_connection_mixer", tc, false)?;
        let lm_head = if config.tie_word_embeddings
            && !admission.canonical_to_raw.contains_key("lm_head.weight")
        {
            embed_tokens.as_tied_lm_head()
        } else {
            loader.load_linear_2d("lm_head", tc.vocab_size, tc.hidden_size)?
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            layers.push(Qwen4Layer::load(
                Arc::clone(&pack),
                &loader,
                i,
                tc,
                opts.ple_mode,
            )?);
        }

        Ok(Self {
            kit,
            config,
            admission,
            opts: opts.clone(),
            embed_tokens,
            layers,
            final_hc_mixer,
            lm_head,
        })
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn admission(&self) -> &AdmissionReport {
        &self.admission
    }

    pub fn opts(&self) -> &Qwen4LoadOpts {
        &self.opts
    }

    pub fn backend(&self) -> &Arc<B> {
        self.kit.backend()
    }

    pub fn ops(&self) -> &Arc<ops::Ops<B>> {
        &self.kit.ops
    }

    pub(crate) fn kit(&self) -> &Kit<B> {
        &self.kit
    }

    pub fn embed_tokens(&self) -> &GpuEmbed<B> {
        &self.embed_tokens
    }

    pub fn lm_head(&self) -> &GpuLinear<B> {
        &self.lm_head
    }

    /// Allocates a fresh zero-initialized inference state supporting up to `max_ctx` tokens.
    pub fn new_state(&self, max_ctx: u32) -> Result<Qwen4State<B>> {
        if max_ctx == 0 {
            return Err(Qwen4Error::InvalidInput(
                "new_state requires max_ctx > 0".into(),
            ));
        }
        let tc = &self.config.text_config;
        let mut ple_states = Vec::with_capacity(self.layers.len());
        let mut deltanet_states = Vec::with_capacity(self.layers.len());
        let mut qsa_states = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            let ple_st = match &layer.ple {
                Some(p) => Some(p.new_state(&self.kit)?),
                None => None,
            };
            ple_states.push(ple_st);

            match &layer.attn {
                AttnGpuLayer::DeltaNet(dn) => {
                    deltanet_states.push(Some(dn.new_state(&self.kit)?));
                    qsa_states.push(None);
                }
                AttnGpuLayer::Qsa(qsa) => {
                    deltanet_states.push(None);
                    qsa_states.push(Some(qsa.new_state(
                        &self.kit,
                        max_ctx,
                        self.opts.kv_dtype,
                    )?));
                }
            }
        }

        let logits = self.kit.alloc_state(Elem::F32, u64::from(tc.vocab_size))?;
        let argmax_out = self.kit.alloc_state(Elem::U32, 1)?;
        let ple_heads = tc.ple_total_heads() as usize;
        let ple_dim = tc.ple_embed_dim as usize;

        Ok(Qwen4State {
            ple_states,
            deltanet_states,
            qsa_states,
            logits,
            argmax_out,
            seq_len: 0,
            max_ctx,
            kv_dtype: self.opts.kv_dtype,
            has_logits: false,
            ple_id_scratch: Vec::with_capacity(ple_heads),
            ple_bf16_scratch: Vec::with_capacity(ple_dim),
        })
    }

    /// Resets all recurrent states, PLE hash histories, and KV position counters to zero.
    pub fn reset_state(&self, state: &mut Qwen4State<B>) -> Result<()> {
        let mut batch = self.kit.backend().begin();
        for ple_st in state.ple_states.iter_mut().flatten() {
            ple_st.hash.reset();
            self.kit.zero_view(&mut batch, &ple_st.conv_state)?;
        }
        for dn_st in state.deltanet_states.iter().flatten() {
            self.kit.zero_view(&mut batch, &dn_st.state_s)?;
            self.kit.zero_view(&mut batch, &dn_st.conv_state)?;
        }
        for qsa_st in state.qsa_states.iter_mut().flatten() {
            self.kit.zero_view(&mut batch, &qsa_st.indexer.k_raw_tail)?;
            qsa_st.indexer.num_complete_groups = 0;
            qsa_st.indexer.tail_len = 0;
        }
        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;
        state.seq_len = 0;
        state.has_logits = false;
        Ok(())
    }

    /// Pre-allocates a reusable GPU + CPU recurrent snapshot matching `state`'s exact geometry
    /// (`~61.55 MiB` on `Qwen4-35B-A3B`) so speculative decode rounds avoid per-round allocations.
    pub fn alloc_recurrent_snapshot(
        &self,
        state: &Qwen4State<B>,
    ) -> Result<Qwen4RecurrentSnapshot<B>> {
        let mut ple_snaps = Vec::with_capacity(state.ple_states.len());
        let mut deltanet_snaps = Vec::with_capacity(state.deltanet_states.len());
        let mut qsa_idx_snaps = Vec::with_capacity(state.qsa_states.len());

        for ple_opt in &state.ple_states {
            match ple_opt {
                Some(p) => {
                    let dst = self.kit.alloc_state(p.conv_state.elem, p.conv_state.len)?;
                    ple_snaps.push(Some(PleSnapshot {
                        hash: p.hash.clone(),
                        conv_state: dst,
                    }));
                }
                None => ple_snaps.push(None),
            }
        }

        for dn_opt in &state.deltanet_states {
            match dn_opt {
                Some(dn) => {
                    let dst_s = self.kit.alloc_state(dn.state_s.elem, dn.state_s.len)?;
                    let dst_c = self
                        .kit
                        .alloc_state(dn.conv_state.elem, dn.conv_state.len)?;
                    deltanet_snaps.push(Some(DeltaNetSnapshot {
                        state_s: dst_s,
                        conv_state: dst_c,
                    }));
                }
                None => deltanet_snaps.push(None),
            }
        }

        for qsa_opt in &state.qsa_states {
            match qsa_opt {
                Some(qsa) => {
                    let dst_tail = self
                        .kit
                        .alloc_state(qsa.indexer.k_raw_tail.elem, qsa.indexer.k_raw_tail.len)?;
                    qsa_idx_snaps.push(Some(QsaIndexerSnapshot {
                        k_raw_tail: dst_tail,
                        num_complete_groups: qsa.indexer.num_complete_groups,
                        tail_len: qsa.indexer.tail_len,
                    }));
                }
                None => qsa_idx_snaps.push(None),
            }
        }

        Ok(Qwen4RecurrentSnapshot {
            ple_snaps,
            deltanet_snaps,
            qsa_idx_snaps,
        })
    }

    /// Copies all fixed-size recurrent states (`DeltaNet S + conv`, `PLE conv + hash`, and QSA
    /// compressed MQA indexer rolling `k_raw_tail` + group count) into a pre-allocated `dst`.
    pub fn snapshot_recurrent_into(
        &self,
        state: &Qwen4State<B>,
        dst: &mut Qwen4RecurrentSnapshot<B>,
    ) -> Result<()> {
        if dst.ple_snaps.len() != state.ple_states.len()
            || dst.deltanet_snaps.len() != state.deltanet_states.len()
            || dst.qsa_idx_snaps.len() != state.qsa_states.len()
        {
            return Err(Qwen4Error::InvalidInput(
                "snapshot_recurrent_into layer count does not match state".into(),
            ));
        }

        let mut batch = self.kit.backend().begin();
        for (src_opt, dst_opt) in state.ple_states.iter().zip(&mut dst.ple_snaps) {
            if let (Some(src), Some(d)) = (src_opt, dst_opt) {
                d.hash = src.hash.clone();
                self.kit
                    .ops
                    .copy(&mut batch, &src.conv_state, &d.conv_state)?;
            }
        }
        for (src_opt, dst_opt) in state.deltanet_states.iter().zip(&mut dst.deltanet_snaps) {
            if let (Some(src), Some(d)) = (src_opt, dst_opt) {
                self.kit.ops.copy(&mut batch, &src.state_s, &d.state_s)?;
                self.kit
                    .ops
                    .copy(&mut batch, &src.conv_state, &d.conv_state)?;
            }
        }
        for (src_opt, dst_opt) in state.qsa_states.iter().zip(&mut dst.qsa_idx_snaps) {
            if let (Some(src), Some(d)) = (src_opt, dst_opt) {
                self.kit
                    .ops
                    .copy(&mut batch, &src.indexer.k_raw_tail, &d.k_raw_tail)?;
                d.num_complete_groups = src.indexer.num_complete_groups;
                d.tail_len = src.indexer.tail_len;
            }
        }

        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;
        Ok(())
    }

    /// Captures a GPU copy of all fixed-size recurrent states (`DeltaNet S + conv`, `PLE conv + hash`,
    /// and QSA compressed MQA indexer rolling `k_raw_tail` + group count).
    pub fn snapshot_recurrent(&self, state: &Qwen4State<B>) -> Result<Qwen4RecurrentSnapshot<B>> {
        let mut snap = self.alloc_recurrent_snapshot(state)?;
        self.snapshot_recurrent_into(state, &mut snap)?;
        Ok(snap)
    }

    /// Restores recurrent states from `snap` and rewinds KV cache position to `kv_pos`.
    pub fn restore_recurrent(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos: u32,
    ) -> Result<()> {
        if kv_pos > state.max_ctx {
            return Err(Qwen4Error::InvalidInput(format!(
                "restore_recurrent kv_pos {kv_pos} > max_ctx {}",
                state.max_ctx
            )));
        }
        if snap.ple_snaps.len() != state.ple_states.len()
            || snap.deltanet_snaps.len() != state.deltanet_states.len()
            || snap.qsa_idx_snaps.len() != state.qsa_states.len()
        {
            return Err(Qwen4Error::InvalidInput(
                "snapshot layer count does not match state".into(),
            ));
        }

        let mut batch = self.kit.backend().begin();
        for (dst_opt, src_opt) in state.ple_states.iter_mut().zip(&snap.ple_snaps) {
            if let (Some(dst), Some(src)) = (dst_opt, src_opt) {
                dst.hash = src.hash.clone();
                self.kit
                    .ops
                    .copy(&mut batch, &src.conv_state, &dst.conv_state)?;
            }
        }
        for (dst_opt, src_opt) in state.deltanet_states.iter().zip(&snap.deltanet_snaps) {
            if let (Some(dst), Some(src)) = (dst_opt, src_opt) {
                self.kit.ops.copy(&mut batch, &src.state_s, &dst.state_s)?;
                self.kit
                    .ops
                    .copy(&mut batch, &src.conv_state, &dst.conv_state)?;
            }
        }
        for (dst_opt, src_opt) in state.qsa_states.iter_mut().zip(&snap.qsa_idx_snaps) {
            if let (Some(dst), Some(src)) = (dst_opt, src_opt) {
                self.kit
                    .ops
                    .copy(&mut batch, &src.k_raw_tail, &dst.indexer.k_raw_tail)?;
                let comp = dst.indexer.compress_ratio.max(1);
                if src.num_complete_groups * comp + src.tail_len == kv_pos {
                    dst.indexer.num_complete_groups = src.num_complete_groups;
                    dst.indexer.tail_len = src.tail_len;
                } else {
                    dst.indexer.num_complete_groups = kv_pos / comp;
                    dst.indexer.tail_len = kv_pos % comp;
                }
            }
        }

        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;
        state.seq_len = kv_pos;
        state.has_logits = false;
        Ok(())
    }

    /// Prefills a slice of prompt token IDs (chunked by `opts.max_chunk`), leaving the final
    /// token's FP32 logits resident on the GPU in `state`.
    pub fn prefill(&self, state: &mut Qwen4State<B>, token_ids: &[u32]) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let vocab = self.config.text_config.vocab_size;
        for &tok in token_ids {
            if tok >= vocab {
                return Err(Qwen4Error::InvalidInput(format!(
                    "token_id {tok} >= vocab_size {vocab}"
                )));
            }
        }
        let add = u32::try_from(token_ids.len())
            .map_err(|_| Qwen4Error::InvalidInput("prefill token_ids length overflow".into()))?;
        if state.seq_len.saturating_add(add) > state.max_ctx {
            return Err(Qwen4Error::InvalidInput(format!(
                "context exceeded: seq_len {} + {} > max_ctx {}",
                state.seq_len, add, state.max_ctx
            )));
        }

        let chunk_cap = self.opts.max_chunk.max(1) as usize;
        let total_chunks = token_ids.len().div_ceil(chunk_cap);
        for (idx, chunk) in token_ids.chunks(chunk_cap).enumerate() {
            let is_last = idx + 1 == total_chunks;
            self.run_chunk(state, chunk, is_last)?;
        }
        Ok(())
    }

    /// Advances the model by one incremental decode token and populates last-token logits on GPU.
    pub fn decode_step(&self, state: &mut Qwen4State<B>, token_id: u32) -> Result<()> {
        let vocab = self.config.text_config.vocab_size;
        if token_id >= vocab {
            return Err(Qwen4Error::InvalidInput(format!(
                "token_id {token_id} >= vocab_size {vocab}"
            )));
        }
        if state.seq_len >= state.max_ctx {
            return Err(Qwen4Error::InvalidInput(format!(
                "context exceeded: seq_len {} >= max_ctx {}",
                state.seq_len, state.max_ctx
            )));
        }
        self.run_chunk(state, &[token_id], true)
    }

    /// Computes greedy argmax over the current GPU logits row with a 4-byte device-to-host readback.
    pub fn argmax(&self, state: &Qwen4State<B>) -> Result<u32> {
        if !state.has_logits {
            return Err(Qwen4Error::InvalidInput(
                "argmax called before prefill or decode_step".into(),
            ));
        }
        let vocab = self.config.text_config.vocab_size;
        let mut batch = self.kit.backend().begin();
        self.kit
            .ops
            .argmax(&mut batch, &state.logits, 1, vocab, &state.argmax_out)?;
        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;

        let mut bytes = [0u8; 4];
        self.kit
            .backend()
            .read(&state.argmax_out.buf, state.argmax_out.offset, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Reads the full FP32 last-token logits vector `[vocab_size]` back to the host.
    pub fn logits_f32(&self, state: &Qwen4State<B>) -> Result<Vec<f32>> {
        if !state.has_logits {
            return Err(Qwen4Error::InvalidInput(
                "logits_f32 called before prefill or decode_step".into(),
            ));
        }
        let byte_len = state.logits.bytes() as usize;
        let mut bytes = vec![0u8; byte_len];
        self.kit
            .backend()
            .read(&state.logits.buf, state.logits.offset, &mut bytes)?;
        Ok(host::decode_f32(Elem::F32, &bytes))
    }

    /// Reads back `(num_complete_groups, tail_len, k_groups_f32)` from a QSA layer's compressed
    /// MQA indexer cache for parity verification and diagnostics.
    pub fn qsa_indexer_k_groups_f32(
        &self,
        state: &Qwen4State<B>,
        layer_idx: usize,
    ) -> Result<(u32, u32, Vec<f32>)> {
        let qsa_st = state
            .qsa_states
            .get(layer_idx)
            .and_then(|opt| opt.as_ref())
            .ok_or_else(|| {
                Qwen4Error::InvalidInput(format!("layer {layer_idx} is not a QSA layer"))
            })?;
        let idx = &qsa_st.indexer;
        let elems = usize::try_from(
            u64::from(idx.num_complete_groups)
                * u64::from(idx.idx_kv_heads)
                * u64::from(idx.idx_head_dim),
        )
        .map_err(|_| Qwen4Error::InvalidInput("k_groups readback length overflow".into()))?;
        let mut bytes = vec![0u8; elems * idx.k_groups.elem.size()];
        if !bytes.is_empty() {
            self.kit
                .backend()
                .read(&idx.k_groups.buf, idx.k_groups.offset, &mut bytes)?;
        }
        Ok((
            idx.num_complete_groups,
            idx.tail_len,
            host::decode_f32(idx.k_groups.elem, &bytes),
        ))
    }

    /// Runs the GPU QSA sparse indexer on a single hidden vector `x_hidden` at absolute position
    /// `pos` against `state`'s compressed group cache and returns the exact selected KV positions.
    pub fn qsa_probe_selected_positions(
        &self,
        state: &Qwen4State<B>,
        layer_idx: usize,
        x_hidden: &[f32],
        pos: u32,
    ) -> Result<Vec<u32>> {
        let layer = self
            .layers
            .get(layer_idx)
            .ok_or_else(|| Qwen4Error::InvalidInput(format!("layer {layer_idx} out of range")))?;
        let qsa_w = match &layer.attn {
            AttnGpuLayer::Qsa(q) => q,
            AttnGpuLayer::DeltaNet(_) => {
                return Err(Qwen4Error::InvalidInput(format!(
                    "layer {layer_idx} is not a QSA layer"
                )));
            }
        };
        let qsa_st = state.qsa_states[layer_idx].as_ref().ok_or_else(|| {
            Qwen4Error::InvalidInput(format!("layer {layer_idx} missing QSA state"))
        })?;
        qsa_w
            .indexer
            .probe_selected_positions(&self.kit, &qsa_st.indexer, x_hidden, pos)
    }

    fn run_chunk(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        compute_logits: bool,
    ) -> Result<()> {
        let mode = if compute_logits {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        let _ = self.run_chunk_with_mode(state, token_ids, mode, None)?;
        Ok(())
    }

    pub(crate) fn run_chunk_with_mode(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        logits_mode: LogitsMode,
        tap_capture: Option<&TapCapture<'_, B>>,
    ) -> Result<Option<(View<B>, Vec<u32>)>> {
        let rows = token_ids.len() as u32;
        let tc = &self.config.text_config;
        let hc_w = tc.hc_width();
        let pos0 = state.seq_len;
        let n_layers = self.layers.len() as u32;

        if let Some(cap) = tap_capture {
            for &tid in cap.tap_ids {
                if tid > n_layers {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "tap_id {tid} exceeds num_hidden_layers {n_layers}"
                    )));
                }
            }
        }

        let mut batch = self.kit.backend().begin();

        // 1. Upload token IDs and gather/stage host/mmap PLE rows for any PLE layer.
        let ids_view = self.kit.scratch(&mut batch, Elem::U32, u64::from(rows))?;
        self.kit
            .backend()
            .write(&ids_view.buf, ids_view.offset, &host::u32_bytes(token_ids))?;

        let mut ple_staged: Vec<Option<View<B>>> = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ref ple_w) = layer.ple {
                let ple_st = state.ple_states[i].as_mut().expect("ple state");
                let staged = ple_w.gather_and_stage(
                    &self.kit,
                    &mut batch,
                    ple_st,
                    token_ids,
                    &mut state.ple_id_scratch,
                    &mut state.ple_bf16_scratch,
                )?;
                ple_staged.push(Some(staged));
            } else {
                ple_staged.push(None);
            }
        }

        // 2. Embed tokens and replicate across `hc_count` Hyper-Connection streams -> `H [rows, hc_width]` (F32).
        let h_elems = u64::from(rows) * u64::from(hc_w);
        let h = self.kit.scratch(&mut batch, Elem::F32, h_elems)?;
        match &self.embed_tokens {
            GpuEmbed::Bf16 {
                table, hidden_size, ..
            } => {
                if table.elem == Elem::F32 {
                    self.kit.ops.gather_rows(
                        &mut batch,
                        table,
                        *hidden_size,
                        &ids_view,
                        tc.hc_count,
                        &h,
                    )?;
                } else {
                    let h_raw = self.kit.scratch(&mut batch, table.elem, h_elems)?;
                    self.kit.ops.gather_rows(
                        &mut batch,
                        table,
                        *hidden_size,
                        &ids_view,
                        tc.hc_count,
                        &h_raw,
                    )?;
                    self.kit.ops.cast(&mut batch, &h_raw, &h)?;
                }
            }
            GpuEmbed::MlxAffine(qw) => {
                let emb = self.kit.scratch(
                    &mut batch,
                    Elem::F32,
                    u64::from(rows) * u64::from(tc.hidden_size),
                )?;
                self.kit
                    .ops
                    .embed_q_affine(&mut batch, qw, &ids_view, &emb)?;
                embed_repeat_hc(
                    &self.kit,
                    &mut batch,
                    &emb,
                    rows,
                    tc.hc_count,
                    tc.hidden_size,
                    &h,
                )?;
            }
        }

        // 3. Execute all transformer layers (capturing read-only DFlash2 taps when requested).
        for (i, layer) in self.layers.iter().enumerate() {
            layer.forward(
                &self.kit,
                &mut batch,
                &h,
                ple_staged[i].as_ref(),
                state.ple_states[i].as_ref(),
                state.deltanet_states[i].as_ref(),
                state.qsa_states[i].as_mut(),
                i,
                rows,
                pos0,
                tap_capture,
            )?;
        }

        // 4. Optional final-mixer tap capture (`tid == n_layers`, or `NextAttnHcMixed` at `n_layers - 1`).
        let needs_final_all_for_taps = tap_capture.is_some_and(|cap| {
            cap.tap_ids.iter().any(|&tid| {
                tid == n_layers
                    || (cap.mode == Qwen4TapMode::NextAttnHcMixed && tid + 1 == n_layers)
            })
        });

        let x_final_all = if logits_mode == LogitsMode::All || needs_final_all_for_taps {
            let (xf, _) = self
                .final_hc_mixer
                .pre_block(&self.kit, &mut batch, &h, rows)?;
            if let Some(cap) = tap_capture {
                for (slot, &tid) in cap.tap_ids.iter().enumerate() {
                    if tid == n_layers
                        || (cap.mode == Qwen4TapMode::NextAttnHcMixed && tid + 1 == n_layers)
                    {
                        cap.record_hidden(
                            &self.kit,
                            &mut batch,
                            &xf,
                            rows,
                            tc.hidden_size,
                            slot as u32,
                        )?;
                    }
                }
            }
            Some(xf)
        } else {
            None
        };

        // 5. Final `hyper_connection_mixer` collapse -> `lm_head`.
        let all_out = match logits_mode {
            LogitsMode::None => None,
            LogitsMode::Last => {
                if let Some(ref xf_all) = x_final_all {
                    let last_x = xf_all.slice(
                        u64::from(rows - 1) * u64::from(tc.hidden_size),
                        u64::from(tc.hidden_size),
                    );
                    self.lm_head
                        .forward(&self.kit, &mut batch, &last_x, 1, &state.logits)?;
                } else {
                    let last_start = u64::from(rows - 1) * u64::from(hc_w);
                    let h_last = h.slice(last_start, u64::from(hc_w));
                    let (x_final, _) = self
                        .final_hc_mixer
                        .pre_block(&self.kit, &mut batch, &h_last, 1)?;
                    self.lm_head
                        .forward(&self.kit, &mut batch, &x_final, 1, &state.logits)?;
                }
                None
            }
            LogitsMode::All => {
                let xf_all = x_final_all.as_ref().expect("computed above");
                let v = tc.vocab_size;
                let logits_all = self
                    .kit
                    .alloc_state(Elem::F32, u64::from(rows) * u64::from(v))?;
                self.lm_head
                    .forward(&self.kit, &mut batch, xf_all, rows, &logits_all)?;
                let last_off = u64::from(rows - 1) * u64::from(v);
                self.kit.ops.copy(
                    &mut batch,
                    &logits_all.slice(last_off, u64::from(v)),
                    &state.logits,
                )?;
                let argmax_buf = self.kit.alloc_state(Elem::U32, u64::from(rows))?;
                self.kit
                    .ops
                    .argmax(&mut batch, &logits_all, rows, v, &argmax_buf)?;
                Some((logits_all, argmax_buf))
            }
        };

        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;

        state.seq_len = pos0 + rows;
        state.has_logits = logits_mode != LogitsMode::None;

        if let Some((logits_all, argmax_buf)) = all_out {
            let mut raw = vec![0u8; (rows as usize) * 4];
            self.kit
                .backend()
                .read(&argmax_buf.buf, argmax_buf.offset, &mut raw)?;
            let argmax_vec: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            Ok(Some((logits_all, argmax_vec)))
        } else {
            Ok(None)
        }
    }
}
