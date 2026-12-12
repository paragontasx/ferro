//! `serve`-ready Metal GPU text engine for Qwen4 (`Qwen4-35B-A3B`), supporting BOTH full-fat
//! BF16 (`Milestone M1a`) and MLX affine (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64, 128}`)
//! weights with lossless `mmap` or `resident` PLE tables and FP16 / Q8 QSA KV caches.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, View};
use safetensors_mmap::Pack;

use crate::admit::{AdmissionReport, AdmitOpts, admit_pack, auto_attach_sidecar_ple};
use crate::bill::{Exl3TrunkMode, KvDtype, PleMode};
use crate::config::{Qwen4Config, VisionConfig};
use crate::deltanet::DeltaNetBatchSlot;
use crate::error::{Qwen4Error, Result};
use crate::gpu::Kit;
use crate::gpu_weights::{GpuEmbed, GpuLinear, GpuPackLoader};
use crate::hc::{HcGpuWeights, embed_repeat_hc};
use crate::layer::{AttnGpuLayer, Qwen4Layer};
use crate::ple::PleBatchSlot;
use crate::qsa::QsaBatchSlot;
use crate::state::{
    DeltaNetReplay, DeltaNetSnapshot, PleReplay, PleSnapshot, QWEN4_DECODE_TOPK, QsaIndexerReplay,
    QsaIndexerSnapshot, Qwen4ReadoutMode, Qwen4RecurrentSnapshot, Qwen4State, Qwen4VocabTailStats,
};
use crate::taps::{Qwen4TapMode, TapCapture};
use crate::tentative::{GpuTreeCtx, MAX_VERIFY_CHAIN_ROWS, MAX_VERIFY_TREE_ROWS, Qwen4TreeSpec};
use crate::vision::preprocess::{RgbImage, VisionPatches, preprocess_rgb};
use crate::vision::rope::compute_3d_position_ids;
use crate::vision::tower::Qwen4VisionTower;
use crate::weights_hrnax::embed_int8_block128;

/// GPU-encoded visual embeddings for one image or video clip ready for scattering into prefill.
pub struct EncodedImage<B: Backend> {
    /// `[grid_t, grid_h, grid_w]` in raw ViT patch units.
    pub grid_thw: [u32; 3],
    /// Number of merged LLM tokens (`grid_t * (grid_h / merge) * (grid_w / merge)`).
    pub num_tokens: u32,
    /// GPU F32 visual embeddings `[num_tokens, hidden_size]`.
    pub embeddings: View<B>,
}

/// Placement of an [`EncodedImage`] inside a multimodal prompt slice.
pub struct MediaPlacement<'a, B: Backend> {
    /// First token index of the image's `<|image_pad|>` span within the prompt slice.
    pub first_pos: u32,
    /// Pre-encoded GPU visual embeddings.
    pub image: &'a EncodedImage<B>,
}

/// Internal per-chunk multimodal overlay + 3D mRoPE positions.
pub(crate) struct ChunkMedia<'a, B: Backend> {
    /// `(chunk_row_offset, num_rows, src_embeddings_slice)` pairs to scatter into `emb`.
    pub overlays: Vec<(u32, u32, View<B>)>,
    /// Per-token `[t, h, w]` 3D mRoPE positions for the `rows` tokens in this chunk.
    pub pos3d: &'a [[u32; 3]],
    /// Exact `state.rope_pos` after this chunk finishes.
    pub next_rope_pos: u32,
}

/// Which rows' logits to compute in [`Qwen4Model::run_chunk_with_mode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogitsMode {
    None,
    Last,
    All,
}

/// Per-slot readout output from [`Qwen4Model::run_chunk_inner`] (`LogitsMode::All`) and
/// [`Qwen4Model::run_batch_inner`].
pub(crate) struct VerifyReadoutOut<B: Backend> {
    pub logits: View<B>,
    pub argmax: Vec<u32>,
    pub topk: Vec<(u32, f32)>,
    pub topk_k: u32,
    pub topk_stats: Vec<Qwen4VocabTailStats>,
    pub kv_pos_before: u32,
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
    /// Policy for EXL3/EXLR8 dense trunk projections + `lm_head` at load time.
    pub exl3_trunk_mode: Exl3TrunkMode,
}

impl Default for Qwen4LoadOpts {
    fn default() -> Self {
        Self {
            ple_mode: PleMode::Mmap,
            ple_path: None,
            allow_lossy_ple: false,
            kv_dtype: KvDtype::Q8,
            max_ctx: 2048,
            max_chunk: 2048,
            exl3_trunk_mode: Exl3TrunkMode::Auto,
        }
    }
}

/// Complete GPU multimodal/text inference engine for Qwen4 (`Qwen4-35B-A3B`).
pub struct Qwen4Model<B: Backend> {
    kit: Kit<B>,
    config: Qwen4Config,
    admission: AdmissionReport,
    opts: Qwen4LoadOpts,
    act_dtype: Elem,
    embed_tokens: GpuEmbed<B>,
    layers: Vec<Qwen4Layer<B>>,
    final_hc_mixer: HcGpuWeights<B>,
    lm_head: GpuLinear<B>,
    vision: Option<Qwen4VisionTower<B>>,
}

impl<B: Backend> Qwen4Model<B> {
    /// Admits and loads a Qwen4 pack directory onto `backend` using streamed per-tensor upload.
    /// Automatically loads the 27L ViT vision tower when present in the pack.
    pub fn load(backend: B, dir: &Path, opts: &Qwen4LoadOpts) -> Result<Self> {
        Self::load_arc_with_vision(Arc::new(backend), dir, opts, false)
    }

    /// Admits and loads a Qwen4 pack directory onto a shared `Arc<B>` backend.
    /// Automatically loads the 27L ViT vision tower when present in the pack.
    pub fn load_arc(backend: Arc<B>, dir: &Path, opts: &Qwen4LoadOpts) -> Result<Self> {
        Self::load_arc_with_vision(backend, dir, opts, false)
    }

    /// Admits and loads a Qwen4 pack directory onto a shared `Arc<B>` backend with explicit
    /// `disable_vision` control (`--disable-vision` skips validating and uploading vision weights),
    /// using the default `Elem::BF16` hot activation stream.
    pub fn load_arc_with_vision(
        backend: Arc<B>,
        dir: &Path,
        opts: &Qwen4LoadOpts,
        disable_vision: bool,
    ) -> Result<Self> {
        Self::load_with_act_dtype(backend, dir, opts, disable_vision, Elem::BF16)
    }

    /// Admits and loads a Qwen4 pack directory onto a shared `Arc<B>` backend with explicit
    /// `disable_vision` and hot activation stream dtype (`Elem::BF16` default, or `Elem::F32`).
    pub fn load_with_act_dtype(
        backend: Arc<B>,
        dir: &Path,
        opts: &Qwen4LoadOpts,
        disable_vision: bool,
        act_dtype: Elem,
    ) -> Result<Self> {
        if !matches!(act_dtype, Elem::BF16 | Elem::F32) {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4 act_dtype must be BF16 or F32, got {act_dtype:?}"
            )));
        }
        let config = Qwen4Config::from_dir(dir)?;
        let pack = Arc::new(Pack::open(dir)?);
        let mut admit_opts = AdmitOpts {
            ple_path: opts.ple_path.clone(),
            allow_lossy_ple: opts.allow_lossy_ple,
            disable_vision,
            disable_mtp: true,
        };
        auto_attach_sidecar_ple(dir, &config, &pack, &mut admit_opts);
        let admission = admit_pack(&config, &pack, &admit_opts)?;
        let kit = Kit::new(backend)?;
        let loader = GpuPackLoader::open_with_opts(&pack, &admission, &kit, opts.exl3_trunk_mode)?;

        let tc = &config.text_config;
        let embed_tokens = loader.load_embed(tc.vocab_size, tc.hidden_size)?;
        let final_hc_mixer = HcGpuWeights::load(&loader, "hyper_connection_mixer", tc, false)?;
        let lm_head = if config.tie_word_embeddings
            && !admission.canonical_to_raw.contains_key("lm_head.weight")
            && !admission.canonical_to_raw.contains_key("lm_head.hrq_w")
            && !admission.canonical_to_raw.contains_key("lm_head.hrq_w_t8")
            && !admission.canonical_to_raw.contains_key("lm_head.trellis")
        {
            embed_tokens.as_tied_lm_head()?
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

        let vision = if admission.has_vision {
            Some(Qwen4VisionTower::load(&kit, &pack, &admission)?)
        } else {
            None
        };

        Ok(Self {
            kit,
            config,
            admission,
            opts: opts.clone(),
            act_dtype,
            embed_tokens,
            layers,
            final_hc_mixer,
            lm_head,
            vision,
        })
    }

    /// True when the vision tower weights were loaded (false for text-only packs or `--disable-vision`).
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Loaded vision configuration, if the vision tower is active.
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.as_ref().map(Qwen4VisionTower::config)
    }

    /// Encodes already-preprocessed [`VisionPatches`] through the Metal vision tower.
    pub fn encode_patches(&self, patches: &VisionPatches) -> Result<EncodedImage<B>> {
        let tower = self.vision.as_ref().ok_or_else(|| {
            Qwen4Error::InvalidInput("vision tower is not loaded on this model".into())
        })?;
        let num_tokens = patches.num_merged_tokens(tower.config().spatial_merge_size);
        let embeddings = tower.encode_patches(&self.kit, patches)?;
        Ok(EncodedImage {
            grid_thw: patches.grid_thw,
            num_tokens,
            embeddings,
        })
    }

    /// Preprocesses and encodes a single RGB image through the Metal vision tower.
    pub fn encode_image(&self, rgb: &RgbImage) -> Result<EncodedImage<B>> {
        let tower = self.vision.as_ref().ok_or_else(|| {
            Qwen4Error::InvalidInput("vision tower is not loaded on this model".into())
        })?;
        let patches = preprocess_rgb(rgb, tower.config())?;
        self.encode_patches(&patches)
    }

    /// Reads a GPU [`EncodedImage`]'s FP32 embeddings `[num_tokens, hidden_size]` back to host.
    pub fn read_encoded_image_f32(&self, encoded: &EncodedImage<B>) -> Result<Vec<f32>> {
        let byte_len = encoded.embeddings.bytes() as usize;
        let mut bytes = vec![0u8; byte_len];
        if !bytes.is_empty() {
            self.kit.backend().read(
                &encoded.embeddings.buf,
                encoded.embeddings.offset,
                &mut bytes,
            )?;
        }
        Ok(host::decode_f32(Elem::F32, &bytes))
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

    pub fn act_dtype(&self) -> Elem {
        self.act_dtype
    }

    /// Sets the Tier-2 block-scaled MoE-only INT8-activation NAX prefill mode (routed MoE only;
    /// leaves the dense BF16/float trunk 100% untouched).
    pub fn set_prefill_moe_i8(&self, mode: hrnax_kernels::PrefillMoeI8Mode) {
        self.kit.hrnax.set_prefill_moe_i8(mode);
    }

    /// Returns the active Tier-2 block-scaled MoE-only INT8-activation NAX prefill mode.
    pub fn prefill_moe_i8(&self) -> hrnax_kernels::PrefillMoeI8Mode {
        self.kit.hrnax.prefill_moe_i8()
    }

    /// Takes and resets per-kernel launch counters across `(qwen4_pipes, hrnax_pipes, ops_pipes)`.
    #[allow(clippy::type_complexity)]
    pub fn take_launch_counts(
        &self,
    ) -> (
        std::collections::BTreeMap<&'static str, u64>,
        std::collections::BTreeMap<&'static str, u64>,
        std::collections::BTreeMap<&'static str, u64>,
    ) {
        (
            self.kit.pipes.take_launches(),
            self.kit.hrnax.take_launches(),
            self.kit.ops.take_launches(),
        )
    }

    /// Returns current GPU scratch pool allocation statistics (`ScratchStats`).
    pub fn scratch_stats(&self) -> gpu_rt::ScratchStats {
        self.kit.hrnax.scratch_stats()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_synthetic_parts(
        kit: Kit<B>,
        config: Qwen4Config,
        admission: AdmissionReport,
        opts: Qwen4LoadOpts,
        act_dtype: Elem,
        embed_tokens: GpuEmbed<B>,
        layers: Vec<Qwen4Layer<B>>,
        final_hc_mixer: HcGpuWeights<B>,
        lm_head: GpuLinear<B>,
    ) -> Self {
        Self {
            kit,
            config,
            admission,
            opts,
            act_dtype,
            embed_tokens,
            layers,
            final_hc_mixer,
            lm_head,
            vision: None,
        }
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

    pub(crate) fn layers(&self) -> &[Qwen4Layer<B>] {
        &self.layers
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
        let topk_k = u64::from(tc.vocab_size.clamp(1, QWEN4_DECODE_TOPK));
        let topk_ids = self.kit.alloc_state(Elem::U32, topk_k)?;
        let topk_vals = self.kit.alloc_state(Elem::F32, topk_k)?;
        let topk_stats = self
            .kit
            .alloc_state(Elem::F32, u64::from(ops::topk::TOPK_VOCAB_STATS_LEN))?;
        let ple_heads = tc.ple_total_heads() as usize;
        let ple_dim = tc.ple_embed_dim as usize;

        Ok(Qwen4State {
            ple_states,
            deltanet_states,
            qsa_states,
            logits,
            argmax_out,
            topk_ids,
            topk_vals,
            topk_stats,
            seq_len: 0,
            rope_pos: 0,
            max_ctx,
            kv_dtype: self.opts.kv_dtype,
            has_logits: false,
            cached_argmax: None,
            cached_topk: None,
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
            qsa_st.indexer.tail_start_pos3d = [0, 0, 0];
            qsa_st.indexer.tail_is_3d = false;
        }
        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;
        state.seq_len = 0;
        state.rope_pos = 0;
        state.has_logits = false;
        state.cached_argmax = None;
        state.cached_topk = None;
        Ok(())
    }

    /// Pre-allocates a reusable GPU + CPU recurrent snapshot matching `state`'s exact geometry
    /// (`~63.11 MiB` on `Qwen4-35B-A3B`) plus lightweight verify-chain replay buffers (`~26.8 MiB`)
    /// so speculative partial-accept rollback replays only recurrent state updates (0 matmuls).
    pub fn alloc_recurrent_snapshot(
        &self,
        state: &Qwen4State<B>,
    ) -> Result<Qwen4RecurrentSnapshot<B>> {
        let tc = &self.config.text_config;
        let max_r = MAX_VERIFY_TREE_ROWS as u64;
        let hc_w = u64::from(tc.hc_width());
        let mut ple_snaps = Vec::with_capacity(state.ple_states.len());
        let mut deltanet_snaps = Vec::with_capacity(state.deltanet_states.len());
        let mut qsa_idx_snaps = Vec::with_capacity(state.qsa_states.len());
        let mut ple_replays = Vec::with_capacity(state.ple_states.len());
        let mut deltanet_replays = Vec::with_capacity(state.deltanet_states.len());
        let mut qsa_idx_replays = Vec::with_capacity(state.qsa_states.len());

        for ple_opt in &state.ple_states {
            match ple_opt {
                Some(p) => {
                    let dst = self.kit.alloc_state(p.conv_state.elem, p.conv_state.len)?;
                    ple_snaps.push(Some(PleSnapshot {
                        hash: p.hash.clone(),
                        conv_state: dst,
                    }));
                    ple_replays.push(Some(PleReplay {
                        normed: self.kit.alloc_state(self.act_dtype, max_r * hc_w)?,
                    }));
                }
                None => {
                    ple_snaps.push(None);
                    ple_replays.push(None);
                }
            }
        }

        for (i, dn_opt) in state.deltanet_states.iter().enumerate() {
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
                    let AttnGpuLayer::DeltaNet(dn_w) = &self.layers[i].attn else {
                        unreachable!("deltanet state matches deltanet layer");
                    };
                    let conv_elems = max_r * u64::from(dn_w.conv_dim);
                    let qk_elems = max_r * u64::from(dn_w.k_heads) * u64::from(dn_w.k_dim);
                    let ab_elems = max_r * u64::from(dn_w.v_heads);
                    deltanet_replays.push(Some(DeltaNetReplay {
                        qkv_raw: self.kit.alloc_state(self.act_dtype, conv_elems)?,
                        qkv_act: self.kit.alloc_state(self.act_dtype, conv_elems)?,
                        q_norm: self.kit.alloc_state(Elem::F32, qk_elems)?,
                        k_norm: self.kit.alloc_state(Elem::F32, qk_elems)?,
                        decay: self.kit.alloc_state(Elem::F32, ab_elems)?,
                        beta: self.kit.alloc_state(Elem::F32, ab_elems)?,
                    }));
                }
                None => {
                    deltanet_snaps.push(None);
                    deltanet_replays.push(None);
                }
            }
        }

        for (i, qsa_opt) in state.qsa_states.iter().enumerate() {
            match qsa_opt {
                Some(qsa) => {
                    let dst_tail = self
                        .kit
                        .alloc_state(qsa.indexer.k_raw_tail.elem, qsa.indexer.k_raw_tail.len)?;
                    qsa_idx_snaps.push(Some(QsaIndexerSnapshot {
                        k_raw_tail: dst_tail,
                        num_complete_groups: qsa.indexer.num_complete_groups,
                        tail_len: qsa.indexer.tail_len,
                        tail_start_pos3d: qsa.indexer.tail_start_pos3d,
                        tail_is_3d: qsa.indexer.tail_is_3d,
                    }));
                    let AttnGpuLayer::Qsa(qsa_w) = &self.layers[i].attn else {
                        unreachable!("qsa state matches qsa layer");
                    };
                    let iqk_elems = max_r * u64::from(qsa_w.indexer.idx_out_dim());
                    qsa_idx_replays.push(Some(QsaIndexerReplay {
                        iqk: self.kit.alloc_state(Elem::F32, iqk_elems)?,
                    }));
                }
                None => {
                    qsa_idx_snaps.push(None);
                    qsa_idx_replays.push(None);
                }
            }
        }

        let verify_logits = self
            .kit
            .alloc_state(Elem::F32, max_r * u64::from(tc.vocab_size))?;
        let verify_argmax = self.kit.alloc_state(Elem::U32, max_r)?;
        let topk_k = u64::from(tc.vocab_size.clamp(1, QWEN4_DECODE_TOPK));
        let verify_topk_ids = self.kit.alloc_state(Elem::U32, max_r * topk_k)?;
        let verify_topk_vals = self.kit.alloc_state(Elem::F32, max_r * topk_k)?;
        let verify_topk_stats = self.kit.alloc_state(
            Elem::F32,
            max_r * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN),
        )?;

        Ok(Qwen4RecurrentSnapshot {
            ple_snaps,
            deltanet_snaps,
            qsa_idx_snaps,
            ple_replays,
            deltanet_replays,
            qsa_idx_replays,
            verify_logits,
            verify_argmax,
            verify_topk_ids,
            verify_topk_vals,
            verify_topk_stats,
            rope_pos: state.rope_pos,
            verified_tokens: Vec::with_capacity(MAX_VERIFY_TREE_ROWS),
            verified_argmax: Vec::with_capacity(MAX_VERIFY_TREE_ROWS),
            verified_topk: Vec::new(),
            verified_topk_k: 0,
            verified_topk_stats: Vec::new(),
            verified_kv_pos_before: state.seq_len,
            verified_rope_pos_before: state.rope_pos,
            replay_valid: false,
            verified_tree: false,
        })
    }

    /// Encodes all recurrent-state snapshot copies into an existing `batch` without committing.
    pub(crate) fn encode_snapshot_recurrent(
        &self,
        batch: &mut B::Batch,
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

        for (src_opt, dst_opt) in state.ple_states.iter().zip(&mut dst.ple_snaps) {
            if let (Some(src), Some(d)) = (src_opt, dst_opt) {
                d.hash = src.hash.clone();
                self.kit.ops.copy(batch, &src.conv_state, &d.conv_state)?;
            }
        }
        for (src_opt, dst_opt) in state.deltanet_states.iter().zip(&mut dst.deltanet_snaps) {
            if let (Some(src), Some(d)) = (src_opt, dst_opt) {
                self.kit.ops.copy(batch, &src.state_s, &d.state_s)?;
                self.kit.ops.copy(batch, &src.conv_state, &d.conv_state)?;
            }
        }
        for (src_opt, dst_opt) in state.qsa_states.iter().zip(&mut dst.qsa_idx_snaps) {
            if let (Some(src), Some(d)) = (src_opt, dst_opt) {
                self.kit
                    .ops
                    .copy(batch, &src.indexer.k_raw_tail, &d.k_raw_tail)?;
                d.num_complete_groups = src.indexer.num_complete_groups;
                d.tail_len = src.indexer.tail_len;
                d.tail_start_pos3d = src.indexer.tail_start_pos3d;
                d.tail_is_3d = src.indexer.tail_is_3d;
            }
        }
        dst.rope_pos = state.rope_pos;
        Ok(())
    }

    /// Copies all fixed-size recurrent states (`DeltaNet S + conv`, `PLE conv + hash`, and QSA
    /// compressed MQA indexer rolling `k_raw_tail` + group count) into a pre-allocated `dst`.
    pub fn snapshot_recurrent_into(
        &self,
        state: &Qwen4State<B>,
        dst: &mut Qwen4RecurrentSnapshot<B>,
    ) -> Result<()> {
        let mut batch = self.kit.backend().begin();
        self.encode_snapshot_recurrent(&mut batch, state, dst)?;
        dst.replay_valid = false;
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

    /// Encodes all recurrent-state restore copies and CPU metadata updates into `batch`.
    pub(crate) fn encode_restore_recurrent(
        &self,
        batch: &mut B::Batch,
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

        for (dst_opt, src_opt) in state.ple_states.iter_mut().zip(&snap.ple_snaps) {
            if let (Some(dst), Some(src)) = (dst_opt, src_opt) {
                dst.hash = src.hash.clone();
                self.kit.ops.copy(batch, &src.conv_state, &dst.conv_state)?;
            }
        }
        for (dst_opt, src_opt) in state.deltanet_states.iter().zip(&snap.deltanet_snaps) {
            if let (Some(dst), Some(src)) = (dst_opt, src_opt) {
                self.kit.ops.copy(batch, &src.state_s, &dst.state_s)?;
                self.kit.ops.copy(batch, &src.conv_state, &dst.conv_state)?;
            }
        }
        for (dst_opt, src_opt) in state.qsa_states.iter_mut().zip(&snap.qsa_idx_snaps) {
            if let (Some(dst), Some(src)) = (dst_opt, src_opt) {
                self.kit
                    .ops
                    .copy(batch, &src.k_raw_tail, &dst.indexer.k_raw_tail)?;
                let comp = dst.indexer.compress_ratio.max(1);
                if src.num_complete_groups * comp + src.tail_len == kv_pos {
                    dst.indexer.num_complete_groups = src.num_complete_groups;
                    dst.indexer.tail_len = src.tail_len;
                    dst.indexer.tail_start_pos3d = src.tail_start_pos3d;
                    dst.indexer.tail_is_3d = src.tail_is_3d;
                } else {
                    dst.indexer.num_complete_groups = kv_pos / comp;
                    dst.indexer.tail_len = kv_pos % comp;
                    dst.indexer.tail_start_pos3d = [0, 0, 0];
                    dst.indexer.tail_is_3d = false;
                }
            }
        }
        Ok(())
    }

    /// Restores recurrent states from `snap` and rewinds KV cache position to `kv_pos`.
    pub fn restore_recurrent(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos: u32,
    ) -> Result<()> {
        let mut batch = self.kit.backend().begin();
        self.encode_restore_recurrent(&mut batch, state, snap, kv_pos)?;
        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;
        state.seq_len = kv_pos;
        state.rope_pos = snap.rope_pos;
        state.has_logits = false;
        state.cached_argmax = None;
        state.cached_topk = None;
        Ok(())
    }

    /// Prefills a slice of prompt token IDs (chunked by `opts.max_chunk`), leaving the final
    /// token's FP32 logits resident on the GPU in `state`.
    pub fn prefill(&self, state: &mut Qwen4State<B>, token_ids: &[u32]) -> Result<()> {
        self.prefill_slice(state, token_ids, true)
    }

    /// Prefills a slice of prompt token IDs (chunked by `opts.max_chunk`), computing last-token
    /// FP32 logits on the final chunk only when `compute_logits` is true.
    pub fn prefill_slice(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        compute_logits: bool,
    ) -> Result<()> {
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
            let is_last = compute_logits && idx + 1 == total_chunks;
            self.run_chunk(state, chunk, is_last)?;
        }
        Ok(())
    }

    /// Exact byte size of [`Self::recurrent_to_host`] for `state`.
    pub fn recurrent_host_bytes(&self, state: &Qwen4State<B>) -> u64 {
        state.recurrent_host_bytes()
    }

    /// Serializes all fixed-size recurrent state on `state` (`DeltaNet S + conv`, `PLE hash +
    /// conv`, `QSA indexer tail`, `seq_len`, `rope_pos`) to host bytes.
    pub fn recurrent_to_host(&self, state: &Qwen4State<B>) -> Result<Vec<u8>> {
        state.recurrent_to_host(self.kit.backend().as_ref())
    }

    /// Restores all fixed-size recurrent state on `state` from host bytes produced by
    /// [`Self::recurrent_to_host`].
    pub fn recurrent_from_host(
        &self,
        state: &mut Qwen4State<B>,
        expected_pos: u32,
        bytes: &[u8],
    ) -> Result<()> {
        state.recurrent_from_host(self.kit.backend().as_ref(), expected_pos, bytes)
    }

    /// Exact byte size of [`Self::qsa_kv_segment_to_host`] for `[start..end)`.
    pub fn qsa_kv_segment_bytes(&self, state: &Qwen4State<B>, start: u32, end: u32) -> Result<u64> {
        state.qsa_kv_segment_bytes(&self.config.text_config, start, end)
    }

    /// Serializes QSA KV rows `[start..end)` and compressed indexer `k_groups` `[start/comp ..
    /// end/comp)` from `state` to host bytes.
    pub fn qsa_kv_segment_to_host(
        &self,
        state: &Qwen4State<B>,
        start: u32,
        end: u32,
    ) -> Result<Vec<u8>> {
        state.qsa_kv_segment_to_host(
            self.kit.backend().as_ref(),
            &self.config.text_config,
            start,
            end,
        )
    }

    /// Restores the leading `[expected_start..upto)` prefix of a serialized QSA KV + indexer
    /// segment covering `[expected_start..expected_end)` into `state`.
    pub fn qsa_kv_segment_from_host_prefix(
        &self,
        state: &mut Qwen4State<B>,
        expected_start: u32,
        expected_end: u32,
        upto: u32,
        bytes: &[u8],
    ) -> Result<()> {
        state.qsa_kv_segment_from_host_prefix(
            self.kit.backend().as_ref(),
            &self.config.text_config,
            expected_start,
            expected_end,
            upto,
            bytes,
        )
    }

    /// Prefills a multimodal prompt containing zero or more [`MediaPlacement`]s (scattering
    /// encoded image embeddings into `embed_tokens` before `embed_repeat_hc` and applying
    /// interleaved 3D mRoPE across image/text tokens).
    ///
    /// When `placements` is empty, delegates directly to [`Self::prefill`].
    pub fn prefill_with_media(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        placements: &[MediaPlacement<'_, B>],
    ) -> Result<()> {
        if placements.is_empty() {
            return self.prefill(state, token_ids);
        }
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
        let vc = self
            .vision
            .as_ref()
            .map(Qwen4VisionTower::config)
            .or(self.config.vision_config.as_ref())
            .ok_or_else(|| {
                Qwen4Error::InvalidInput("prefill_with_media requires vision_config".into())
            })?;

        let grids: Vec<[u32; 3]> = placements.iter().map(|p| p.image.grid_thw).collect();
        let ([pos_t, pos_h, pos_w], final_rope_pos) = compute_3d_position_ids(
            token_ids,
            self.config.image_token_id,
            self.config.video_token_id,
            &grids,
            vc.spatial_merge_size,
            state.rope_pos,
        )?;
        let pos3d_all: Vec<[u32; 3]> = (0..token_ids.len())
            .map(|i| [pos_t[i], pos_h[i], pos_w[i]])
            .collect();

        let base_pos = state.seq_len;
        let abs_placements: Vec<(u32, &EncodedImage<B>)> = placements
            .iter()
            .map(|p| (base_pos + p.first_pos, p.image))
            .collect();

        self.prefill_slice_with_pos3d(
            state,
            token_ids,
            &pos3d_all,
            final_rope_pos,
            &abs_placements,
            true,
        )
    }

    /// Low-level chunked multimodal prefill used by both [`Self::prefill_with_media`] and
    /// `Qwen4Core::prefill` (supports external scheduler chunking).
    ///
    /// `abs_placements` carries `(abs_first_pos, &EncodedImage)` in absolute prompt coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_slice_with_pos3d(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        pos3d: &[[u32; 3]],
        final_rope_pos: u32,
        abs_placements: &[(u32, &EncodedImage<B>)],
        compute_last_logits: bool,
    ) -> Result<()> {
        self.prefill_slice_with_pos3d_inner(
            state,
            token_ids,
            pos3d,
            final_rope_pos,
            abs_placements,
            compute_last_logits,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_slice_with_pos3d_inner(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        pos3d: &[[u32; 3]],
        final_rope_pos: u32,
        abs_placements: &[(u32, &EncodedImage<B>)],
        compute_last_logits: bool,
        tap_capture: Option<&TapCapture<'_, B>>,
    ) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        if pos3d.len() != token_ids.len() {
            return Err(Qwen4Error::InvalidInput(format!(
                "pos3d len {} != token_ids len {}",
                pos3d.len(),
                token_ids.len()
            )));
        }
        let hidden = u64::from(self.config.text_config.hidden_size);
        let chunk_cap = self.opts.max_chunk.max(1) as usize;
        let total_chunks = token_ids.len().div_ceil(chunk_cap);
        let mut offset = 0usize;

        for idx in 0..total_chunks {
            let end = (offset + chunk_cap).min(token_ids.len());
            let chunk = &token_ids[offset..end];
            let chunk_pos3d = &pos3d[offset..end];
            let is_last = idx + 1 == total_chunks;
            let chunk_abs0 = state.seq_len;
            let chunk_abs1 = chunk_abs0 + chunk.len() as u32;

            let mut overlays = Vec::new();
            for &(img_start, img) in abs_placements {
                let img_end = img_start + img.num_tokens;
                if img_end <= chunk_abs0 || img_start >= chunk_abs1 {
                    continue;
                }
                let ov_start = img_start.max(chunk_abs0);
                let ov_end = img_end.min(chunk_abs1);
                let ov_len = ov_end - ov_start;
                let src_row0 = ov_start - img_start;
                let dst_row0 = ov_start - chunk_abs0;
                let src_slice = img
                    .embeddings
                    .slice(u64::from(src_row0) * hidden, u64::from(ov_len) * hidden);
                overlays.push((dst_row0, ov_len, src_slice));
            }

            let next_rope = if is_last {
                final_rope_pos
            } else {
                // Next chunk starts at `pos3d[end]`; advance rope_pos monotonically for intermediate chunks.
                pos3d[end][0]
            };

            let mode = if is_last && compute_last_logits {
                LogitsMode::Last
            } else {
                LogitsMode::None
            };
            let cm = ChunkMedia {
                overlays,
                pos3d: chunk_pos3d,
                next_rope_pos: next_rope,
            };
            let _ = self.run_chunk_inner(
                state,
                chunk,
                mode,
                tap_capture,
                Some(&cm),
                None,
                Qwen4ReadoutMode::Argmax,
                None,
            )?;
            offset = end;
        }
        Ok(())
    }

    /// Multimodal prefill that also feeds a live GPU DFlash2 drafter ring (mirrors
    /// [`Self::prefill_with_ring`] when images are attached).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_slice_with_pos3d_and_ring(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        pos3d: &[[u32; 3]],
        final_rope_pos: u32,
        abs_placements: &[(u32, &EncodedImage<B>)],
        compute_last_logits: bool,
        drafter: &dflash::GpuDrafter<B>,
        ring: &mut dflash::GpuRing<B>,
        taps: &crate::taps::Qwen4TapBufs<B>,
    ) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let ring_cap = drafter.cfg.ring_rows();
        let hidden = u64::from(self.config.text_config.hidden_size);
        let chunk_cap = self.opts.max_chunk.max(1).min(taps.max_rows().max(1)) as usize;
        let total = token_ids.len();
        let tail_start = if compute_last_logits {
            total.saturating_sub(ring_cap)
        } else {
            total
        };
        let mut offset = 0usize;
        while offset < total {
            let mut end = (offset + chunk_cap).min(total);
            if offset < tail_start && end > tail_start {
                end = tail_start;
            }
            let chunk = &token_ids[offset..end];
            let chunk_pos3d = &pos3d[offset..end];
            let is_last = end == total;
            let capture_here = offset >= tail_start;
            let chunk_abs0 = state.seq_len;
            let chunk_abs1 = chunk_abs0 + chunk.len() as u32;

            let mut overlays = Vec::new();
            for &(img_start, img) in abs_placements {
                let img_end = img_start + img.num_tokens;
                if img_end <= chunk_abs0 || img_start >= chunk_abs1 {
                    continue;
                }
                let ov_start = img_start.max(chunk_abs0);
                let ov_end = img_end.min(chunk_abs1);
                let ov_len = ov_end - ov_start;
                let src_row0 = ov_start - img_start;
                let dst_row0 = ov_start - chunk_abs0;
                let src_slice = img
                    .embeddings
                    .slice(u64::from(src_row0) * hidden, u64::from(ov_len) * hidden);
                overlays.push((dst_row0, ov_len, src_slice));
            }

            let next_rope = if is_last {
                final_rope_pos
            } else {
                pos3d[end][0]
            };
            let mode = if is_last && compute_last_logits {
                LogitsMode::Last
            } else {
                LogitsMode::None
            };
            let cm = ChunkMedia {
                overlays,
                pos3d: chunk_pos3d,
                next_rope_pos: next_rope,
            };
            if capture_here {
                let cap_rows = chunk.len() as u32;
                let dst = taps.view_for(cap_rows)?;
                let cap = TapCapture {
                    tap_ids: taps.tap_ids(),
                    mode: taps.mode(),
                    dst: &dst,
                    dst_row_offset: 0,
                    chunk_row_start: 0,
                };
                let _ = self.run_chunk_inner(
                    state,
                    chunk,
                    mode,
                    Some(&cap),
                    Some(&cm),
                    None,
                    Qwen4ReadoutMode::Argmax,
                    None,
                )?;
                self.append_taps_to_ring(drafter, ring, taps, cap_rows, u64::from(chunk_abs0))?;
            } else {
                let _ = self.run_chunk_inner(
                    state,
                    chunk,
                    mode,
                    None,
                    Some(&cm),
                    None,
                    Qwen4ReadoutMode::Argmax,
                    None,
                )?;
            }
            offset = end;
        }
        Ok(())
    }

    /// Advances the model by one incremental decode token and populates last-token logits on GPU
    /// using the lightweight [`Qwen4ReadoutMode::Argmax`] readout.
    pub fn decode_step(&self, state: &mut Qwen4State<B>, token_id: u32) -> Result<()> {
        self.decode_step_with_readout(state, token_id, Qwen4ReadoutMode::Argmax)
    }

    /// Advances the model by one incremental decode token with an explicit [`Qwen4ReadoutMode`]
    /// (`Argmax` on pure greedy, `TopkStats` when sampling, logprobs, or confidence is active).
    pub fn decode_step_with_readout(
        &self,
        state: &mut Qwen4State<B>,
        token_id: u32,
        readout: Qwen4ReadoutMode,
    ) -> Result<()> {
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
        let _ = self.run_chunk_inner(
            state,
            &[token_id],
            LogitsMode::Last,
            None,
            None,
            None,
            readout,
            None,
        )?;
        Ok(())
    }

    /// Computes GPU top-K `(id, logit)` pairs + full-vocab tail stats over `state`'s already-
    /// resident `logits` row and caches them on `state` (no-op if already populated).
    ///
    /// Used on the single post-prefill token when sampling/logprobs/confidence is active so the
    /// first generated token also avoids a full-vocab FP32 host readback.
    pub fn compute_topk_stats(&self, state: &mut Qwen4State<B>) -> Result<()> {
        if !state.has_logits {
            return Err(Qwen4Error::InvalidInput(
                "compute_topk_stats called before prefill or decode_step".into(),
            ));
        }
        if state.cached_topk.is_some() {
            return Ok(());
        }
        let vocab = self.config.text_config.vocab_size;
        let topk_k = vocab.min(QWEN4_DECODE_TOPK);
        if vocab > ops::topk::TOPK_VOCAB_MAX_N || topk_k == 0 {
            return Ok(());
        }
        let tk_ids = state.topk_ids.slice(0, u64::from(topk_k));
        let tk_vals = state.topk_vals.slice(0, u64::from(topk_k));
        let tk_stats = state
            .topk_stats
            .slice(0, u64::from(ops::topk::TOPK_VOCAB_STATS_LEN));
        let mut batch = self.kit.backend().begin();
        self.kit.ops.topk_vocab_with_stats(
            &mut batch,
            &state.logits,
            1,
            vocab,
            vocab,
            topk_k,
            &tk_ids,
            &tk_vals,
            &tk_stats,
        )?;
        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;
        let (am, pairs, stats) = self.read_topk_stats(1, topk_k, &tk_ids, &tk_vals, &tk_stats)?;
        state.cached_argmax = am.first().copied();
        state.cached_topk = stats.first().copied().map(|st| (pairs, st));
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn read_topk_stats(
        &self,
        rows: u32,
        topk_k: u32,
        tk_ids: &View<B>,
        tk_vals: &View<B>,
        tk_stats: &View<B>,
    ) -> Result<(Vec<u32>, Vec<(u32, f32)>, Vec<Qwen4VocabTailStats>)> {
        let elems = (rows * topk_k) as usize;
        let st_elems = (rows * ops::topk::TOPK_VOCAB_STATS_LEN) as usize;
        let mut raw_ids = vec![0u8; elems * 4];
        let mut raw_vals = vec![0u8; elems * 4];
        let mut raw_stats = vec![0u8; st_elems * 4];
        let bk = self.kit.backend();
        bk.read(&tk_ids.buf, tk_ids.offset, &mut raw_ids)?;
        bk.read(&tk_vals.buf, tk_vals.offset, &mut raw_vals)?;
        bk.read(&tk_stats.buf, tk_stats.offset, &mut raw_stats)?;
        let ids = host::bytes_u32(&raw_ids);
        let vals = host::decode_f32(Elem::F32, &raw_vals);
        let st_f32 = host::decode_f32(Elem::F32, &raw_stats);
        let k_usz = topk_k as usize;
        let mut argmax = Vec::with_capacity(rows as usize);
        let mut stats = Vec::with_capacity(rows as usize);
        for r in 0..rows as usize {
            let id0 = ids[r * k_usz];
            argmax.push(if id0 == u32::MAX { 0 } else { id0 });
            stats.push(Qwen4VocabTailStats {
                max_logit: st_f32[r * 3],
                sum_exp_t1: st_f32[r * 3 + 1],
                sum_exp_t2: st_f32[r * 3 + 2],
            });
        }
        let pairs: Vec<(u32, f32)> = ids.into_iter().zip(vals).collect();
        Ok((argmax, pairs, stats))
    }

    /// Returns greedy argmax over the current GPU logits row (zero GPU work when precomputed
    /// inside the preceding `decode_step` / `prefill` / `commit_accepted` batch).
    pub fn argmax(&self, state: &Qwen4State<B>) -> Result<u32> {
        if !state.has_logits {
            return Err(Qwen4Error::InvalidInput(
                "argmax called before prefill or decode_step".into(),
            ));
        }
        if let Some(tok) = state.cached_argmax {
            return Ok(tok);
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

    /// Reads the full FP32 last-token logits vector `[vocab_size]` directly into `out`, reusing
    /// its allocation across decode steps.
    pub fn read_logits_f32(&self, state: &Qwen4State<B>, out: &mut Vec<f32>) -> Result<()> {
        if !state.has_logits {
            return Err(Qwen4Error::InvalidInput(
                "logits_f32 called before prefill or decode_step".into(),
            ));
        }
        let n = state.logits.len as usize;
        out.resize(n, 0.0);
        self.kit
            .backend()
            .read_f32(&state.logits.buf, state.logits.offset, out)?;
        Ok(())
    }

    /// Reads the full FP32 last-token logits vector `[vocab_size]` back to the host.
    pub fn logits_f32(&self, state: &Qwen4State<B>) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.read_logits_f32(state, &mut out)?;
        Ok(out)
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
    ) -> Result<Option<VerifyReadoutOut<B>>> {
        self.run_chunk_inner(
            state,
            token_ids,
            logits_mode,
            tap_capture,
            None,
            None,
            Qwen4ReadoutMode::Argmax,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_chunk_inner(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        logits_mode: LogitsMode,
        tap_capture: Option<&TapCapture<'_, B>>,
        media: Option<&ChunkMedia<'_, B>>,
        mut verify_snap: Option<&mut Qwen4RecurrentSnapshot<B>>,
        readout: Qwen4ReadoutMode,
        tree: Option<&Qwen4TreeSpec>,
    ) -> Result<Option<VerifyReadoutOut<B>>> {
        let rows = token_ids.len() as u32;
        let tc = &self.config.text_config;
        let hc_w = tc.hc_width();
        let pos0 = state.seq_len;
        let rope_pos0 = state.rope_pos;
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
        let max_verify_rows = if tree.is_some() {
            MAX_VERIFY_TREE_ROWS
        } else {
            MAX_VERIFY_CHAIN_ROWS
        };
        if let Some(ref snap) = verify_snap
            && token_ids.len() > max_verify_rows
        {
            let _ = snap;
            return Err(Qwen4Error::InvalidInput(format!(
                "verify_snap requires <= {max_verify_rows} rows, got {}",
                token_ids.len()
            )));
        }

        // Bounded `ScratchPool` flushing on large prefill chunks: `hrnax-kernels` routed MoE
        // prefill intermediates (`x_sorted`, `mid_pre` F16, `mid_sorted` F16, `dn_sorted` F16) live
        // inside the reusable per-layer `LayerArena` slab, and deferred `mlp_out` reuses ONE single
        // `mlp_persist_buf` across all 40 layers -> ZERO mid-prefill synchronous CPU-GPU drains for
        // compact HR-NAX packs even at `chunk = 4096 / 8192`!
        let compact_moe_scratch = self.act_dtype != Elem::F32
            && self
                .kit
                .hrnax
                .split_prefill_uses_gumid(rows.saturating_mul(tc.num_experts_per_tok))
            && !self.layers.is_empty()
            && self.layers.iter().all(|l| l.moe.uses_hrnax_split());
        let flush_interval: Option<usize> = if !compact_moe_scratch && rows >= 2048 {
            Some(20)
        } else {
            None
        };

        let mut batch = self.kit.backend().begin();

        // 0. If this is a fused speculative chain verify step, encode the pre-verify recurrent
        //    snapshot at the start of THIS command buffer. Tree verify is read-only on recurrent
        //    state, so it skips the 63.11 MiB snapshot copy completely!
        if let Some(ref mut snap) = verify_snap {
            if tree.is_none() {
                self.encode_snapshot_recurrent(&mut batch, state, snap)?;
            }
            snap.replay_valid = false;
            snap.verified_tree = false;
        }

        let gpu_tree = if let Some(spec) = tree {
            let parents_v = self.kit.scratch(&mut batch, Elem::U32, u64::from(rows))?;
            let depths_v = self.kit.scratch(&mut batch, Elem::U32, u64::from(rows))?;
            let anc_len = u64::from(rows) * (MAX_VERIFY_TREE_ROWS as u64);
            let anc_v = self.kit.scratch(&mut batch, Elem::U32, anc_len)?;
            let fork_v = self.kit.scratch(&mut batch, Elem::U32, u64::from(rows))?;
            let lens_v = self.kit.scratch(&mut batch, Elem::U32, u64::from(rows))?;
            let bk = self.kit.backend();
            bk.write(
                &parents_v.buf,
                parents_v.offset,
                &host::u32_bytes(&spec.parents),
            )?;
            bk.write(
                &depths_v.buf,
                depths_v.offset,
                &host::u32_bytes(&spec.depths[..rows as usize]),
            )?;
            bk.write(
                &anc_v.buf,
                anc_v.offset,
                &host::u32_bytes(&spec.anc[..anc_len as usize]),
            )?;
            bk.write(
                &fork_v.buf,
                fork_v.offset,
                &host::u32_bytes(&spec.fork_slot[..rows as usize]),
            )?;
            let mut tree_lens = Vec::with_capacity(rows as usize);
            for &d in &spec.depths[..rows as usize] {
                tree_lens.push(pos0 + d + 1);
            }
            bk.write(&lens_v.buf, lens_v.offset, &host::u32_bytes(&tree_lens))?;
            Some(GpuTreeCtx {
                parents_host: &spec.parents,
                num_forks: spec.num_forks,
                max_depth: spec.max_depth,
                parents: parents_v,
                depths: depths_v,
                anc: anc_v,
                fork_slot: fork_v,
                tree_lens: lens_v,
            })
        } else {
            None
        };

        // 1. Upload token IDs and optional 3D mRoPE positions.
        let ids_view = self.kit.scratch(&mut batch, Elem::U32, u64::from(rows))?;
        self.kit
            .backend()
            .write(&ids_view.buf, ids_view.offset, &host::u32_bytes(token_ids))?;

        let pos3d_gpu = if let Some(cm) = media {
            let r = rows as usize;
            let mut flat = Vec::with_capacity(3 * r);
            for p in cm.pos3d {
                flat.push(p[0]);
            }
            for p in cm.pos3d {
                flat.push(p[1]);
            }
            for p in cm.pos3d {
                flat.push(p[2]);
            }
            let v = if flush_interval.is_some() {
                self.kit.alloc_state(Elem::U32, (3 * r) as u64)?
            } else {
                self.kit.scratch(&mut batch, Elem::U32, (3 * r) as u64)?
            };
            self.kit
                .backend()
                .write(&v.buf, v.offset, &host::u32_bytes(&flat))?;
            Some(v)
        } else {
            None
        };

        // 2. Embed tokens, optionally scatter visual embeddings at image spans, and replicate
        //    across `hc_count` Hyper-Connection streams -> `H [rows, hc_width]` (`act_dtype`).
        let act = self.act_dtype;
        let h_elems = u64::from(rows) * u64::from(hc_w);
        let h = if flush_interval.is_some() {
            self.kit.alloc_state(act, h_elems)?
        } else {
            self.kit.scratch(&mut batch, act, h_elems)?
        };
        let has_overlays = media.is_some_and(|cm| !cm.overlays.is_empty());
        if has_overlays {
            let emb_elems = u64::from(rows) * u64::from(tc.hidden_size);
            let emb = self.kit.scratch(&mut batch, act, emb_elems)?;
            match &self.embed_tokens {
                GpuEmbed::Bf16 {
                    table, hidden_size, ..
                } => {
                    if table.elem == act {
                        self.kit.ops.gather_rows(
                            &mut batch,
                            table,
                            *hidden_size,
                            &ids_view,
                            1,
                            &emb,
                        )?;
                    } else {
                        let emb_raw = self.kit.scratch(&mut batch, table.elem, emb_elems)?;
                        self.kit.ops.gather_rows(
                            &mut batch,
                            table,
                            *hidden_size,
                            &ids_view,
                            1,
                            &emb_raw,
                        )?;
                        self.kit.ops.cast(&mut batch, &emb_raw, &emb)?;
                    }
                }
                GpuEmbed::MlxAffine(qw) => {
                    self.kit
                        .ops
                        .embed_q_affine(&mut batch, qw, &ids_view, &emb)?;
                }
                GpuEmbed::Int8Block128 {
                    weight_i8,
                    scales_f16,
                    hidden_size,
                    ..
                } => {
                    embed_int8_block128(
                        &self.kit,
                        &mut batch,
                        weight_i8,
                        scales_f16,
                        &ids_view,
                        rows,
                        1,
                        *hidden_size,
                        &emb,
                    )?;
                }
            }
            let hidden = u64::from(tc.hidden_size);
            for &(dst_row0, ov_len, ref src_slice) in &media.expect("checked").overlays {
                let dst_slice = emb.slice(u64::from(dst_row0) * hidden, u64::from(ov_len) * hidden);
                if src_slice.elem == dst_slice.elem {
                    self.kit.ops.copy(&mut batch, src_slice, &dst_slice)?;
                } else {
                    self.kit.ops.cast(&mut batch, src_slice, &dst_slice)?;
                }
            }
            embed_repeat_hc(
                &self.kit,
                &mut batch,
                &emb,
                rows,
                tc.hc_count,
                tc.hidden_size,
                &h,
            )?;
        } else {
            match &self.embed_tokens {
                GpuEmbed::Bf16 {
                    table, hidden_size, ..
                } => {
                    if table.elem == act {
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
                        act,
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
                GpuEmbed::Int8Block128 {
                    weight_i8,
                    scales_f16,
                    hidden_size,
                    ..
                } => {
                    embed_int8_block128(
                        &self.kit,
                        &mut batch,
                        weight_i8,
                        scales_f16,
                        &ids_view,
                        rows,
                        tc.hc_count,
                        *hidden_size,
                        &h,
                    )?;
                }
            }
        }

        // 3. Lease one reusable per-layer scratch slab (reset before every layer) so 40-layer
        //    prefill chunks stay cleanly bounded in peak scratch. For decode/verify (`rows <= 16`),
        //    also allocate a second ping-pong `H` buffer so 2-kernel fused Hyper-Connections can
        //    fuse deferred residual writebacks race-free with zero extra dispatches!
        let h_alt = if rows <= 16 {
            self.kit.ops.scratch(&mut batch, act, h_elems)?
        } else {
            h.clone()
        };
        let h_bufs = [h, h_alt];
        let mut h_cur = 0usize;
        let mut pending_resid: Option<(View<B>, View<B>)> = None;

        let tree_num_forks = gpu_tree.as_ref().map_or(0, |t| t.num_forks);
        let mid_layer_reset = rows > 64
            && !self.layers.is_empty()
            && self
                .layers
                .iter()
                .all(|l| l.mlp_hc.can_fuse_prefill_nax(&self.kit, rows, act));
        let slab_bytes = layer_scratch_slab_bytes(
            tc,
            rows,
            act,
            self.config.is_exl3,
            tree_num_forks,
            compact_moe_scratch,
            mid_layer_reset,
        );
        let mut slab = self.kit.ops.scratch(&mut batch, Elem::U8, slab_bytes)?;
        let mut mlp_persist_buf =
            self.kit
                .ops
                .scratch(&mut batch, act, u64::from(rows) * u64::from(tc.hidden_size))?;
        let mut x_mlp_persist_buf = if mid_layer_reset {
            Some(self.kit.ops.scratch(
                &mut batch,
                act,
                u64::from(rows) * u64::from(tc.hidden_size),
            )?)
        } else {
            None
        };
        let mut chunk_kit = self.kit.with_layer_arena(slab);

        let needs_final_all_for_taps = tap_capture.is_some_and(|cap| {
            cap.tap_ids.iter().any(|&tid| {
                tid == n_layers
                    || (cap.mode == Qwen4TapMode::NextAttnHcMixed && tid + 1 == n_layers)
            })
        });
        let fuse_final_all = logits_mode == LogitsMode::All
            || needs_final_all_for_taps
            || (logits_mode == LogitsMode::Last && rows == 1);

        let pos3d_host = media.map(|cm| cm.pos3d);
        let num_layers_usize = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            chunk_kit.reset_layer_arena();
            let ple_staged_i = if let Some(ref ple_w) = layer.ple {
                let ple_st = state.ple_states[i].as_mut().expect("ple state");
                if let Some(ref tr) = gpu_tree {
                    Some(ple_w.gather_and_stage_tree(
                        &self.kit,
                        &mut batch,
                        ple_st,
                        token_ids,
                        tr.parents_host,
                        &mut state.ple_id_scratch,
                        &mut state.ple_bf16_scratch,
                    )?)
                } else {
                    Some(ple_w.gather_and_stage(
                        &self.kit,
                        &mut batch,
                        ple_st,
                        token_ids,
                        &mut state.ple_id_scratch,
                        &mut state.ple_bf16_scratch,
                    )?)
                }
            } else {
                None
            };
            let ple_replay = verify_snap
                .as_deref()
                .and_then(|s| s.ple_replays[i].as_ref());
            let dn_replay = verify_snap
                .as_deref()
                .and_then(|s| s.deltanet_replays[i].as_ref());
            let qsa_replay = verify_snap
                .as_deref()
                .and_then(|s| s.qsa_idx_replays[i].as_ref());
            let will_flush = flush_interval
                .is_some_and(|iv| (i + 1).is_multiple_of(iv) && i + 1 < num_layers_usize);
            let can_defer_post_mlp = if will_flush {
                false
            } else if i + 1 < num_layers_usize {
                self.layers[i + 1].ple.is_none()
                    && (self.layers[i + 1].attn_hc.can_fuse_decode2(rows)
                        || self.layers[i + 1]
                            .attn_hc
                            .can_fuse_prefill_nax(&chunk_kit, rows, act))
            } else {
                fuse_final_all
                    && (self.final_hc_mixer.can_fuse_decode2(rows)
                        || self
                            .final_hc_mixer
                            .can_fuse_prefill_nax(&chunk_kit, rows, act))
            };
            layer.forward(
                &chunk_kit,
                &mut batch,
                &h_bufs,
                &mut h_cur,
                &mut pending_resid,
                ple_staged_i.as_ref(),
                state.ple_states[i].as_ref(),
                state.deltanet_states[i].as_ref(),
                state.qsa_states[i].as_mut(),
                ple_replay,
                dn_replay,
                qsa_replay,
                i,
                rows,
                pos0,
                rope_pos0,
                pos3d_gpu.as_ref(),
                pos3d_host,
                tap_capture,
                can_defer_post_mlp,
                Some(&mlp_persist_buf),
                x_mlp_persist_buf.as_ref(),
                gpu_tree.as_ref(),
            )?;

            if let Some(interval) = flush_interval
                && (i + 1).is_multiple_of(interval)
                && i + 1 < num_layers_usize
            {
                debug_assert!(pending_resid.is_none());
                let ticket = self.kit.backend().commit(batch);
                self.kit.backend().wait(ticket)?;
                batch = self.kit.backend().begin();
                slab = self.kit.ops.scratch(&mut batch, Elem::U8, slab_bytes)?;
                mlp_persist_buf = self.kit.ops.scratch(
                    &mut batch,
                    act,
                    u64::from(rows) * u64::from(tc.hidden_size),
                )?;
                if mid_layer_reset {
                    x_mlp_persist_buf = Some(self.kit.ops.scratch(
                        &mut batch,
                        act,
                        u64::from(rows) * u64::from(tc.hidden_size),
                    )?);
                }
                chunk_kit = self.kit.with_layer_arena(slab);
            }
        }

        // 4. Optional final-mixer tap capture (`tid == n_layers`, or `NextAttnHcMixed` at `n_layers - 1`),
        //    plus fused final mixer on `rows == 1` `LogitsMode::Last` or `LogitsMode::All`.
        chunk_kit.reset_layer_arena();
        let x_final_all = if fuse_final_all {
            let prev_ref = pending_resid.as_ref().map(|(o, i)| (o, i));
            let (xf, _, swapped_f) = self.final_hc_mixer.pre_block_fused(
                &chunk_kit,
                &mut batch,
                &h_bufs[h_cur],
                &h_bufs[1 - h_cur],
                prev_ref,
                rows,
            )?;
            let _ = pending_resid.take();
            if swapped_f {
                h_cur ^= 1;
            }
            if let Some(cap) = tap_capture {
                for (slot, &tid) in cap.tap_ids.iter().enumerate() {
                    if tid == n_layers
                        || (cap.mode == Qwen4TapMode::NextAttnHcMixed && tid + 1 == n_layers)
                    {
                        cap.record_hidden(
                            &chunk_kit,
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
            if let Some((po, pi)) = pending_resid.take() {
                self.final_hc_mixer.writeback(
                    &chunk_kit,
                    &mut batch,
                    &h_bufs[h_cur],
                    &po,
                    &pi,
                    rows,
                )?;
            }
            None
        };

        // 5. Final `hyper_connection_mixer` collapse -> `lm_head` (+ fused `ops.argmax` on pure
        //    greedy or `ops.topk_vocab_with_stats` when sampling / logprobs / confidence is active).
        let topk_k = tc.vocab_size.min(QWEN4_DECODE_TOPK);
        let use_topk_stats = readout == Qwen4ReadoutMode::TopkStats
            && tc.vocab_size <= ops::topk::TOPK_VOCAB_MAX_N
            && topk_k > 0;
        enum ChunkReadout<B: Backend> {
            None,
            LastArgmax,
            LastTopk {
                tk_ids: View<B>,
                tk_vals: View<B>,
                tk_stats: View<B>,
            },
            AllArgmax {
                logits_all: View<B>,
                argmax_buf: View<B>,
            },
            AllTopk {
                logits_all: View<B>,
                tk_ids: View<B>,
                tk_vals: View<B>,
                tk_stats: View<B>,
            },
        }
        let chunk_out = match logits_mode {
            LogitsMode::None => ChunkReadout::None,
            LogitsMode::Last => {
                if let Some(ref xf_all) = x_final_all {
                    let last_x = if rows == 1 {
                        xf_all.clone()
                    } else {
                        xf_all.slice(
                            u64::from(rows - 1) * u64::from(tc.hidden_size),
                            u64::from(tc.hidden_size),
                        )
                    };
                    self.lm_head
                        .forward(&chunk_kit, &mut batch, &last_x, 1, &state.logits)?;
                } else {
                    let last_start = u64::from(rows - 1) * u64::from(hc_w);
                    let h_last = h_bufs[h_cur].slice(last_start, u64::from(hc_w));
                    let (x_final, _) = self
                        .final_hc_mixer
                        .pre_block(&chunk_kit, &mut batch, &h_last, 1)?;
                    self.lm_head
                        .forward(&chunk_kit, &mut batch, &x_final, 1, &state.logits)?;
                }
                if use_topk_stats {
                    let tk_ids = state.topk_ids.slice(0, u64::from(topk_k));
                    let tk_vals = state.topk_vals.slice(0, u64::from(topk_k));
                    let tk_stats = state
                        .topk_stats
                        .slice(0, u64::from(ops::topk::TOPK_VOCAB_STATS_LEN));
                    self.kit.ops.topk_vocab_with_stats(
                        &mut batch,
                        &state.logits,
                        1,
                        tc.vocab_size,
                        tc.vocab_size,
                        topk_k,
                        &tk_ids,
                        &tk_vals,
                        &tk_stats,
                    )?;
                    ChunkReadout::LastTopk {
                        tk_ids,
                        tk_vals,
                        tk_stats,
                    }
                } else {
                    self.kit.ops.argmax(
                        &mut batch,
                        &state.logits,
                        1,
                        tc.vocab_size,
                        &state.argmax_out,
                    )?;
                    ChunkReadout::LastArgmax
                }
            }
            LogitsMode::All => {
                let xf_all = x_final_all.as_ref().expect("computed above");
                let v = tc.vocab_size;
                let total_logits = u64::from(rows) * u64::from(v);
                let logits_all = if let Some(ref snap) = verify_snap {
                    snap.verify_logits.slice(0, total_logits)
                } else {
                    self.kit.alloc_state(Elem::F32, total_logits)?
                };
                self.lm_head
                    .forward(&chunk_kit, &mut batch, xf_all, rows, &logits_all)?;
                if tree.is_none() {
                    let last_off = u64::from(rows - 1) * u64::from(v);
                    self.kit.ops.copy(
                        &mut batch,
                        &logits_all.slice(last_off, u64::from(v)),
                        &state.logits,
                    )?;
                }
                if use_topk_stats {
                    let tk_elems = u64::from(rows) * u64::from(topk_k);
                    let st_elems = u64::from(rows) * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN);
                    let (tk_ids, tk_vals, tk_stats) = if let Some(ref snap) = verify_snap {
                        (
                            snap.verify_topk_ids.slice(0, tk_elems),
                            snap.verify_topk_vals.slice(0, tk_elems),
                            snap.verify_topk_stats.slice(0, st_elems),
                        )
                    } else {
                        (
                            self.kit.alloc_state(Elem::U32, tk_elems)?,
                            self.kit.alloc_state(Elem::F32, tk_elems)?,
                            self.kit.alloc_state(Elem::F32, st_elems)?,
                        )
                    };
                    self.kit.ops.topk_vocab_with_stats(
                        &mut batch,
                        &logits_all,
                        rows,
                        v,
                        v,
                        topk_k,
                        &tk_ids,
                        &tk_vals,
                        &tk_stats,
                    )?;
                    ChunkReadout::AllTopk {
                        logits_all,
                        tk_ids,
                        tk_vals,
                        tk_stats,
                    }
                } else {
                    let argmax_buf = if let Some(ref snap) = verify_snap {
                        snap.verify_argmax.slice(0, u64::from(rows))
                    } else {
                        self.kit.alloc_state(Elem::U32, u64::from(rows))?
                    };
                    self.kit
                        .ops
                        .argmax(&mut batch, &logits_all, rows, v, &argmax_buf)?;
                    ChunkReadout::AllArgmax {
                        logits_all,
                        argmax_buf,
                    }
                }
            }
        };

        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;

        if tree.is_none() {
            state.seq_len = pos0 + rows;
            state.rope_pos = match media {
                Some(cm) => cm.next_rope_pos,
                None => rope_pos0 + rows,
            };
            state.has_logits = logits_mode != LogitsMode::None;
        }

        match chunk_out {
            ChunkReadout::None => {
                if tree.is_none() {
                    state.cached_argmax = None;
                    state.cached_topk = None;
                }
                Ok(None)
            }
            ChunkReadout::LastArgmax => {
                let mut bytes = [0u8; 4];
                self.kit.backend().read(
                    &state.argmax_out.buf,
                    state.argmax_out.offset,
                    &mut bytes,
                )?;
                state.cached_argmax = Some(u32::from_le_bytes(bytes));
                state.cached_topk = None;
                Ok(None)
            }
            ChunkReadout::LastTopk {
                tk_ids,
                tk_vals,
                tk_stats,
            } => {
                let (am, pairs, stats) =
                    self.read_topk_stats(1, topk_k, &tk_ids, &tk_vals, &tk_stats)?;
                state.cached_argmax = am.first().copied();
                state.cached_topk = stats.first().copied().map(|st| (pairs, st));
                Ok(None)
            }
            ChunkReadout::AllArgmax {
                logits_all,
                argmax_buf,
            } => {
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
                if tree.is_none() {
                    state.cached_argmax = argmax_vec.last().copied();
                    state.cached_topk = None;
                }
                if let Some(snap) = verify_snap {
                    snap.verified_tokens.clear();
                    snap.verified_tokens.extend_from_slice(token_ids);
                    snap.verified_argmax.clear();
                    snap.verified_argmax.extend_from_slice(&argmax_vec);
                    snap.verified_topk.clear();
                    snap.verified_topk_k = 0;
                    snap.verified_topk_stats.clear();
                    snap.verified_kv_pos_before = pos0;
                    snap.verified_rope_pos_before = rope_pos0;
                    snap.replay_valid = media.is_none();
                    snap.verified_tree = tree.is_some();
                }
                Ok(Some(VerifyReadoutOut {
                    logits: logits_all,
                    argmax: argmax_vec,
                    topk: Vec::new(),
                    topk_k: 0,
                    topk_stats: Vec::new(),
                    kv_pos_before: pos0,
                }))
            }
            ChunkReadout::AllTopk {
                logits_all,
                tk_ids,
                tk_vals,
                tk_stats,
            } => {
                let (argmax_vec, pairs, stats_vec) =
                    self.read_topk_stats(rows, topk_k, &tk_ids, &tk_vals, &tk_stats)?;
                if tree.is_none() {
                    state.cached_argmax = argmax_vec.last().copied();
                    let last_row = (rows as usize) - 1;
                    let k_usz = topk_k as usize;
                    state.cached_topk = stats_vec.get(last_row).copied().map(|st| {
                        let row_pairs = pairs[last_row * k_usz..(last_row + 1) * k_usz].to_vec();
                        (row_pairs, st)
                    });
                }
                if let Some(snap) = verify_snap {
                    snap.verified_tokens.clear();
                    snap.verified_tokens.extend_from_slice(token_ids);
                    snap.verified_argmax.clear();
                    snap.verified_argmax.extend_from_slice(&argmax_vec);
                    snap.verified_topk.clear();
                    snap.verified_topk.extend_from_slice(&pairs);
                    snap.verified_topk_k = topk_k;
                    snap.verified_topk_stats.clear();
                    snap.verified_topk_stats.extend_from_slice(&stats_vec);
                    snap.verified_kv_pos_before = pos0;
                    snap.verified_rope_pos_before = rope_pos0;
                    snap.replay_valid = media.is_none();
                    snap.verified_tree = tree.is_some();
                }
                Ok(Some(VerifyReadoutOut {
                    logits: logits_all,
                    argmax: argmax_vec,
                    topk: pairs,
                    topk_k,
                    topk_stats: stats_vec,
                    kv_pos_before: pos0,
                }))
            }
        }
    }

    /// Multi-slot batched forward pass sharing ONE weight read per dense/HC/MoE/`lm_head` layer
    /// across all independent slots in `slots`, while updating each slot's recurrent/KV/indexer/
    /// tap state independently inside ONE Metal command buffer.
    ///
    /// Returns per-slot `(logits_view, argmax_vec, kv_pos_before)` where `logits_view` is
    /// `snap.verify_logits[0..m_b]` for slots with `verify_snap.is_some()` or `state.logits` for
    /// 1-row plain decode slots.
    pub(crate) fn run_batch_inner<'a>(
        &self,
        slots: &mut [BatchRunSlot<'a, B>],
    ) -> Result<Vec<VerifyReadoutOut<B>>> {
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let tc = &self.config.text_config;
        let hc_w = tc.hc_width();
        let n_layers = self.layers.len() as u32;
        let vocab = tc.vocab_size;

        // 1. Validate every slot up front (zero partial GPU mutation on invalid input).
        let mut row_offs: Vec<u32> = Vec::with_capacity(slots.len());
        let mut row_lens: Vec<u32> = Vec::with_capacity(slots.len());
        let mut pos0s: Vec<u32> = Vec::with_capacity(slots.len());
        let mut rope_pos0s: Vec<u32> = Vec::with_capacity(slots.len());
        let mut all_tokens: Vec<u32> = Vec::new();

        let mut total_rows: u32 = 0;
        for s in slots.iter() {
            if s.tokens.is_empty() {
                return Err(Qwen4Error::InvalidInput(
                    "run_batch_inner: slot token slice must be non-empty".into(),
                ));
            }
            if s.verify_snap.is_some() && s.tokens.len() > MAX_VERIFY_CHAIN_ROWS {
                return Err(Qwen4Error::InvalidInput(format!(
                    "verify_snap requires <= {MAX_VERIFY_CHAIN_ROWS} rows, got {}",
                    s.tokens.len()
                )));
            }
            if s.verify_snap.is_none() && s.tokens.len() != 1 {
                return Err(Qwen4Error::InvalidInput(format!(
                    "plain batch decode requires 1 token per slot, got {}",
                    s.tokens.len()
                )));
            }
            for &tok in s.tokens {
                if tok >= vocab {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "token_id {tok} >= vocab_size {vocab}"
                    )));
                }
            }
            let add = s.tokens.len() as u32;
            if s.state.seq_len.saturating_add(add) > s.state.max_ctx {
                return Err(Qwen4Error::InvalidInput(format!(
                    "context exceeded: seq_len {} + {} > max_ctx {}",
                    s.state.seq_len, add, s.state.max_ctx
                )));
            }
            if let Some(cap) = s.tap_capture.as_ref() {
                for &tid in cap.tap_ids {
                    if tid > n_layers {
                        return Err(Qwen4Error::InvalidInput(format!(
                            "tap_id {tid} exceeds num_hidden_layers {n_layers}"
                        )));
                    }
                }
            }
            row_offs.push(total_rows);
            row_lens.push(add);
            pos0s.push(s.state.seq_len);
            rope_pos0s.push(s.state.rope_pos);
            all_tokens.extend_from_slice(s.tokens);
            total_rows = total_rows
                .checked_add(add)
                .ok_or_else(|| Qwen4Error::InvalidInput("batch total_rows overflow".into()))?;
        }

        let mut batch = self.kit.backend().begin();

        // 2. Encode pre-verify recurrent snapshots for all speculative slots in this command buffer.
        for s in slots.iter_mut() {
            if let Some(ref mut snap) = s.verify_snap {
                self.encode_snapshot_recurrent(&mut batch, s.state, snap)?;
                snap.replay_valid = false;
            }
        }

        // 3. Upload concatenated token IDs and embed + replicate across HC streams ONCE.
        let ids_view = self
            .kit
            .scratch(&mut batch, Elem::U32, u64::from(total_rows))?;
        self.kit.backend().write(
            &ids_view.buf,
            ids_view.offset,
            &host::u32_bytes(&all_tokens),
        )?;

        let act = self.act_dtype;
        let h_elems = u64::from(total_rows) * u64::from(hc_w);
        let h = self.kit.scratch(&mut batch, act, h_elems)?;
        match &self.embed_tokens {
            GpuEmbed::Bf16 {
                table, hidden_size, ..
            } => {
                if table.elem == act {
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
                    act,
                    u64::from(total_rows) * u64::from(tc.hidden_size),
                )?;
                self.kit
                    .ops
                    .embed_q_affine(&mut batch, qw, &ids_view, &emb)?;
                embed_repeat_hc(
                    &self.kit,
                    &mut batch,
                    &emb,
                    total_rows,
                    tc.hc_count,
                    tc.hidden_size,
                    &h,
                )?;
            }
            GpuEmbed::Int8Block128 {
                weight_i8,
                scales_f16,
                hidden_size,
                ..
            } => {
                embed_int8_block128(
                    &self.kit,
                    &mut batch,
                    weight_i8,
                    scales_f16,
                    &ids_view,
                    total_rows,
                    tc.hc_count,
                    *hidden_size,
                    &h,
                )?;
            }
        }

        // 4. Per-layer scratch slab (with small per-slot alignment headroom) + ping-pong H.
        let h_alt = if total_rows <= 16 {
            self.kit.ops.scratch(&mut batch, act, h_elems)?
        } else {
            h.clone()
        };
        let h_bufs = [h, h_alt];
        let mut h_cur = 0usize;
        let mut pending_resid: Option<(View<B>, View<B>)> = None;

        let slab_bytes =
            layer_scratch_slab_bytes(tc, total_rows, act, self.config.is_exl3, 0, false, false)
                + (slots.len() as u64) * 512 * 1024;
        let slab = self.kit.ops.scratch(&mut batch, Elem::U8, slab_bytes)?;
        let chunk_kit = self.kit.with_layer_arena(slab);

        let mut ple_id_scratch: Vec<u64> = Vec::new();
        let mut ple_bf16_scratch: Vec<u16> = Vec::new();
        let num_layers_usize = self.layers.len();

        for (i, layer) in self.layers.iter().enumerate() {
            chunk_kit.reset_layer_arena();

            let ple_staged_i = if let Some(ref ple_w) = layer.ple {
                let mut gather_args: Vec<(&mut crate::ple::PleGpuState<B>, &[u32])> =
                    Vec::with_capacity(slots.len());
                for s in slots.iter_mut() {
                    let ple_st = s.state.ple_states[i].as_mut().expect("ple state");
                    gather_args.push((ple_st, s.tokens));
                }
                Some(ple_w.gather_and_stage_batch(
                    &self.kit,
                    &mut batch,
                    &mut gather_args,
                    &mut ple_id_scratch,
                    &mut ple_bf16_scratch,
                )?)
            } else {
                None
            };

            let can_defer_post_mlp = if i + 1 < num_layers_usize {
                self.layers[i + 1].ple.is_none()
                    && (self.layers[i + 1].attn_hc.can_fuse_decode2(total_rows)
                        || self.layers[i + 1]
                            .attn_hc
                            .can_fuse_prefill_nax(&chunk_kit, total_rows, act))
            } else {
                self.final_hc_mixer.can_fuse_decode2(total_rows)
                    || self
                        .final_hc_mixer
                        .can_fuse_prefill_nax(&chunk_kit, total_rows, act)
            };

            let mut ple_slots: Vec<PleBatchSlot<'_, B>> = Vec::new();
            let mut dn_slots: Vec<DeltaNetBatchSlot<'_, B>> = Vec::new();
            let mut qsa_slots: Vec<QsaBatchSlot<'_, B>> = Vec::new();
            let mut tap_slots: Vec<(u32, u32, Option<&TapCapture<'_, B>>)> =
                Vec::with_capacity(slots.len());

            for (idx, s) in slots.iter_mut().enumerate() {
                let row_off = row_offs[idx];
                let rows = row_lens[idx];
                if layer.ple.is_some() {
                    ple_slots.push(PleBatchSlot {
                        state: s.state.ple_states[i].as_ref().expect("ple state"),
                        replay: s
                            .verify_snap
                            .as_deref()
                            .and_then(|sn| sn.ple_replays[i].as_ref()),
                        row_off,
                        rows,
                    });
                }
                match &layer.attn {
                    AttnGpuLayer::DeltaNet(_) => {
                        dn_slots.push(DeltaNetBatchSlot {
                            state: s.state.deltanet_states[i].as_ref().expect("deltanet state"),
                            replay: s
                                .verify_snap
                                .as_deref()
                                .and_then(|sn| sn.deltanet_replays[i].as_ref()),
                            row_off,
                            rows,
                        });
                    }
                    AttnGpuLayer::Qsa(_) => {
                        qsa_slots.push(QsaBatchSlot {
                            state: s.state.qsa_states[i].as_mut().expect("qsa state"),
                            replay: s
                                .verify_snap
                                .as_deref()
                                .and_then(|sn| sn.qsa_idx_replays[i].as_ref()),
                            row_off,
                            rows,
                            pos0: pos0s[idx],
                            rope_pos0: rope_pos0s[idx],
                        });
                    }
                }
                tap_slots.push((row_off, rows, s.tap_capture.as_ref()));
            }

            layer.forward_batch(
                &chunk_kit,
                &mut batch,
                &h_bufs,
                &mut h_cur,
                &mut pending_resid,
                ple_staged_i.as_ref(),
                &ple_slots,
                &dn_slots,
                &mut qsa_slots,
                &tap_slots,
                i,
                total_rows,
                can_defer_post_mlp,
            )?;
        }

        // 5. Final `hyper_connection_mixer` collapse + optional final-layer taps across all rows.
        chunk_kit.reset_layer_arena();
        let prev_ref = pending_resid.as_ref().map(|(o, i)| (o, i));
        let (x_final_all, _, swapped_f) = self.final_hc_mixer.pre_block_fused(
            &chunk_kit,
            &mut batch,
            &h_bufs[h_cur],
            &h_bufs[1 - h_cur],
            prev_ref,
            total_rows,
        )?;
        let _ = pending_resid.take();
        if swapped_f {
            h_cur ^= 1;
        }
        let _ = h_cur;
        for (idx, s) in slots.iter().enumerate() {
            if let Some(cap) = s.tap_capture.as_ref() {
                for (slot, &tid) in cap.tap_ids.iter().enumerate() {
                    if tid == n_layers
                        || (cap.mode == Qwen4TapMode::NextAttnHcMixed && tid + 1 == n_layers)
                    {
                        cap.record_hidden_range(
                            &chunk_kit,
                            &mut batch,
                            &x_final_all,
                            row_offs[idx],
                            row_lens[idx],
                            tc.hidden_size,
                            slot as u32,
                        )?;
                    }
                }
            }
        }

        // 6. ONE shared `lm_head` + batched readout (`ops.argmax` on pure greedy slots,
        //    `ops.topk_vocab_with_stats` on sampled/logprob/confidence slots), then slice-copy
        //    per-slot verify/state logits into each slot's persistent GPU views.
        let v_u64 = u64::from(vocab);
        let topk_k = vocab.min(QWEN4_DECODE_TOPK);
        let can_topk = vocab <= ops::topk::TOPK_VOCAB_MAX_N && topk_k > 0;
        let use_topk: Vec<bool> = slots
            .iter()
            .map(|s| can_topk && s.readout == Qwen4ReadoutMode::TopkStats)
            .collect();
        let any_topk = use_topk.iter().any(|&f| f);
        let all_topk = use_topk.iter().all(|&f| f);

        let logits_all =
            self.kit
                .ops
                .scratch(&mut batch, Elem::F32, u64::from(total_rows) * v_u64)?;
        self.lm_head.forward(
            &chunk_kit,
            &mut batch,
            &x_final_all,
            total_rows,
            &logits_all,
        )?;

        type TopkTriple<B> = (View<B>, View<B>, View<B>);
        type SlotReadoutOut = (Vec<u32>, Vec<(u32, f32)>, u32, Vec<Qwen4VocabTailStats>);
        enum BatchReadoutBufs<B: Backend> {
            AllArgmax {
                argmax_all: View<B>,
            },
            AllTopk {
                tk_ids: View<B>,
                tk_vals: View<B>,
                tk_stats: View<B>,
            },
            Mixed {
                argmax_all: View<B>,
                slot_topk: Vec<Option<TopkTriple<B>>>,
            },
        }
        let readout_bufs = if !any_topk {
            let argmax_all = self
                .kit
                .ops
                .scratch(&mut batch, Elem::U32, u64::from(total_rows))?;
            self.kit
                .ops
                .argmax(&mut batch, &logits_all, total_rows, vocab, &argmax_all)?;
            BatchReadoutBufs::AllArgmax { argmax_all }
        } else if all_topk {
            let tk_elems = u64::from(total_rows) * u64::from(topk_k);
            let st_elems = u64::from(total_rows) * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN);
            let tk_ids = self.kit.ops.scratch(&mut batch, Elem::U32, tk_elems)?;
            let tk_vals = self.kit.ops.scratch(&mut batch, Elem::F32, tk_elems)?;
            let tk_stats = self.kit.ops.scratch(&mut batch, Elem::F32, st_elems)?;
            self.kit.ops.topk_vocab_with_stats(
                &mut batch,
                &logits_all,
                total_rows,
                vocab,
                vocab,
                topk_k,
                &tk_ids,
                &tk_vals,
                &tk_stats,
            )?;
            BatchReadoutBufs::AllTopk {
                tk_ids,
                tk_vals,
                tk_stats,
            }
        } else {
            let argmax_all = self
                .kit
                .ops
                .scratch(&mut batch, Elem::U32, u64::from(total_rows))?;
            let mut slot_topk = Vec::with_capacity(slots.len());
            for idx in 0..slots.len() {
                let off = u64::from(row_offs[idx]) * v_u64;
                let r = row_lens[idx];
                let slice = logits_all.slice(off, u64::from(r) * v_u64);
                if use_topk[idx] {
                    let tk_elems = u64::from(r) * u64::from(topk_k);
                    let st_elems = u64::from(r) * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN);
                    let tk_ids = self.kit.ops.scratch(&mut batch, Elem::U32, tk_elems)?;
                    let tk_vals = self.kit.ops.scratch(&mut batch, Elem::F32, tk_elems)?;
                    let tk_stats = self.kit.ops.scratch(&mut batch, Elem::F32, st_elems)?;
                    self.kit.ops.topk_vocab_with_stats(
                        &mut batch, &slice, r, vocab, vocab, topk_k, &tk_ids, &tk_vals, &tk_stats,
                    )?;
                    slot_topk.push(Some((tk_ids, tk_vals, tk_stats)));
                } else {
                    let am_slice = argmax_all.slice(u64::from(row_offs[idx]), u64::from(r));
                    self.kit
                        .ops
                        .argmax(&mut batch, &slice, r, vocab, &am_slice)?;
                    slot_topk.push(None);
                }
            }
            BatchReadoutBufs::Mixed {
                argmax_all,
                slot_topk,
            }
        };

        for (idx, s) in slots.iter_mut().enumerate() {
            let off = u64::from(row_offs[idx]) * v_u64;
            let len = u64::from(row_lens[idx]) * v_u64;
            let last_off = u64::from(row_offs[idx] + row_lens[idx] - 1) * v_u64;
            if let Some(ref snap) = s.verify_snap {
                self.kit.ops.copy(
                    &mut batch,
                    &logits_all.slice(off, len),
                    &snap.verify_logits.slice(0, len),
                )?;
            }
            self.kit.ops.copy(
                &mut batch,
                &logits_all.slice(last_off, v_u64),
                &s.state.logits,
            )?;
        }

        let ticket = self.kit.backend().commit(batch);
        self.kit.backend().wait(ticket)?;

        // 7. Read back readout outputs and advance host state per slot.
        let mut per_slot_readout: Vec<SlotReadoutOut> = Vec::with_capacity(slots.len());
        match readout_bufs {
            BatchReadoutBufs::AllArgmax { argmax_all } => {
                let mut raw = vec![0u8; (total_rows as usize) * 4];
                self.kit
                    .backend()
                    .read(&argmax_all.buf, argmax_all.offset, &mut raw)?;
                let argmax_flat: Vec<u32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect();
                for idx in 0..slots.len() {
                    let off = row_offs[idx] as usize;
                    let r = row_lens[idx] as usize;
                    per_slot_readout.push((
                        argmax_flat[off..off + r].to_vec(),
                        Vec::new(),
                        0,
                        Vec::new(),
                    ));
                }
            }
            BatchReadoutBufs::AllTopk {
                tk_ids,
                tk_vals,
                tk_stats,
            } => {
                let (am_flat, pairs_flat, stats_flat) =
                    self.read_topk_stats(total_rows, topk_k, &tk_ids, &tk_vals, &tk_stats)?;
                let k_usz = topk_k as usize;
                for idx in 0..slots.len() {
                    let off = row_offs[idx] as usize;
                    let r = row_lens[idx] as usize;
                    per_slot_readout.push((
                        am_flat[off..off + r].to_vec(),
                        pairs_flat[off * k_usz..(off + r) * k_usz].to_vec(),
                        topk_k,
                        stats_flat[off..off + r].to_vec(),
                    ));
                }
            }
            BatchReadoutBufs::Mixed {
                argmax_all,
                slot_topk,
            } => {
                for (idx, tk_opt) in slot_topk.into_iter().enumerate() {
                    let r = row_lens[idx];
                    if let Some((tk_ids, tk_vals, tk_stats)) = tk_opt {
                        let (am_vec, pairs, stats_vec) =
                            self.read_topk_stats(r, topk_k, &tk_ids, &tk_vals, &tk_stats)?;
                        per_slot_readout.push((am_vec, pairs, topk_k, stats_vec));
                    } else {
                        let am_slice = argmax_all.slice(u64::from(row_offs[idx]), u64::from(r));
                        let mut raw = vec![0u8; (r as usize) * 4];
                        self.kit
                            .backend()
                            .read(&am_slice.buf, am_slice.offset, &mut raw)?;
                        let am_vec: Vec<u32> = raw
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&c| u32::from_le_bytes(c))
                            .collect();
                        per_slot_readout.push((am_vec, Vec::new(), 0, Vec::new()));
                    }
                }
            }
        }

        let mut outs = Vec::with_capacity(slots.len());
        for ((idx, s), (argmax_vec, topk_vec, slot_k, stats_vec)) in
            slots.iter_mut().enumerate().zip(per_slot_readout)
        {
            s.state.seq_len = pos0s[idx] + row_lens[idx];
            s.state.rope_pos = rope_pos0s[idx] + row_lens[idx];
            s.state.has_logits = true;
            s.state.cached_argmax = argmax_vec.last().copied();
            s.state.cached_topk = if slot_k > 0 {
                let last_row = (row_lens[idx] as usize) - 1;
                let k_usz = slot_k as usize;
                stats_vec.get(last_row).copied().map(|st| {
                    (
                        topk_vec[last_row * k_usz..(last_row + 1) * k_usz].to_vec(),
                        st,
                    )
                })
            } else {
                None
            };
            let logits_view = if let Some(ref mut snap) = s.verify_snap {
                snap.verified_tokens.clear();
                snap.verified_tokens.extend_from_slice(s.tokens);
                snap.verified_argmax.clear();
                snap.verified_argmax.extend_from_slice(&argmax_vec);
                snap.verified_topk.clear();
                snap.verified_topk.extend_from_slice(&topk_vec);
                snap.verified_topk_k = slot_k;
                snap.verified_topk_stats.clear();
                snap.verified_topk_stats.extend_from_slice(&stats_vec);
                snap.verified_kv_pos_before = pos0s[idx];
                snap.verified_rope_pos_before = rope_pos0s[idx];
                snap.replay_valid = true;
                snap.verified_tree = false;
                snap.verify_logits
                    .slice(0, u64::from(row_lens[idx]) * v_u64)
            } else {
                s.state.logits.clone()
            };
            outs.push(VerifyReadoutOut {
                logits: logits_view,
                argmax: argmax_vec,
                topk: topk_vec,
                topk_k: slot_k,
                topk_stats: stats_vec,
                kv_pos_before: pos0s[idx],
            });
        }

        Ok(outs)
    }
}

/// Internal per-slot descriptor for [`Qwen4Model::run_batch_inner`].
pub(crate) struct BatchRunSlot<'a, B: Backend> {
    pub state: &'a mut Qwen4State<B>,
    pub tokens: &'a [u32],
    pub tap_capture: Option<TapCapture<'a, B>>,
    pub verify_snap: Option<&'a mut Qwen4RecurrentSnapshot<B>>,
    pub readout: Qwen4ReadoutMode,
}

/// Computes the byte size of one reusable per-layer GPU scratch slab for `rows` tokens.
fn layer_scratch_slab_bytes(
    tc: &crate::config::TextConfig,
    rows: u32,
    act_dtype: Elem,
    is_exl3: bool,
    tree_num_forks: u32,
    compact_moe_scratch: bool,
    mid_layer_reset: bool,
) -> u64 {
    let elem_b = match act_dtype {
        Elem::BF16 | Elem::F16 => 2u64,
        _ => 4u64,
    };
    let r = u64::from(rows.max(1));
    let hc_w = u64::from(tc.hc_width());
    let h = u64::from(tc.hidden_size);
    let conv_dim = u64::from(tc.linear_conv_dim());
    let qk_total = u64::from(tc.linear_num_key_heads) * u64::from(tc.linear_key_head_dim);
    let v_total = u64::from(tc.linear_num_value_heads) * u64::from(tc.linear_value_head_dim);
    let q_total = u64::from(tc.num_attention_heads) * u64::from(tc.head_dim);
    let slots = r * u64::from(tc.num_experts_per_tok);
    let inter = u64::from(tc.moe_intermediate_size);
    let shared_inter = u64::from(tc.shared_expert_intermediate_size);

    let hc_bytes = if mid_layer_reset {
        // NAX prefill HC allocates only `h_n (hc_w)` + `down_act (lowrank)` + `x_in (h)` in arena.
        r * (hc_w + h + u64::from(tc.hc_lowrank)) * elem_b
    } else {
        r * (2 * hc_w + h + u64::from(tc.hc_lowrank) * 2) * elem_b + r * 16 * 4
    };
    let tree_fork_bytes =
        u64::from(tree_num_forks) * v_total * u64::from(tc.linear_key_head_dim) * 4;
    let dn_bytes = if mid_layer_reset && rows > 64 {
        // Split C=64 WY DeltaNet prefill (`qkv_raw`, `z`, `qkv_act`, `y_gated`, 5 WY F16 slabs,
        // `out`, plus `x_rot` for T8 `in_proj`/`out_proj` and optional `y_f32` for WY-single).
        r * (2 * conv_dim + 9 * v_total + 2 * h) * elem_b
            + r * (2 * qk_total + v_total + 6 * u64::from(tc.linear_num_value_heads)) * 4
            + tree_fork_bytes
    } else {
        r * (2 * conv_dim + 7 * v_total + h) * elem_b
            + r * (conv_dim + 2 * v_total + 2 * h) * 4
            + tree_fork_bytes
    };
    let qsa_bytes =
        r * (6 * q_total + 4 * h) * elem_b + r * (u64::from(tc.indexer_budget) + 2 * h) * 4;
    let moe_sorted_bytes = if compact_moe_scratch && rows > 64 {
        // Register-fused gumid (`F16 mid_pre`) + `F16 dn_sorted`:
        // x_sorted (2B*H) + mid_pre (2B*I) + mid_sorted (2B*I) + dn_sorted (2B*H).
        slots * (h * 4 + inter * 4)
    } else {
        slots * (h * 6 + inter * 10)
    };
    let moe_bytes = moe_sorted_bytes
        + r * (3 * shared_inter + 4 * h) * elem_b
        + r * (u64::from(tc.num_experts) * 2 + 8) * 4;
    let exl3_bytes = if is_exl3 && rows > 16 {
        slots * h * 2 + 128 * 1024 * 1024
    } else if is_exl3 {
        let r_c = r.min(8);
        let s_c = r_c * u64::from(tc.num_experts_per_tok);
        r_c * (16 * conv_dim.max(q_total) + 8 * h) * 4 + s_c * (h + 8 * inter + 4 * h) * 4
    } else {
        0
    };

    let core_bytes = if mid_layer_reset {
        // Mid-layer `reset_layer_arena()` reclaims `attn_hc + attn + mlp_hc` before MoE runs.
        (2 * hc_bytes + dn_bytes.max(qsa_bytes)).max(moe_bytes + exl3_bytes)
    } else {
        2 * hc_bytes + dn_bytes.max(qsa_bytes) + moe_bytes + exl3_bytes
    };

    // Add 8 MiB alignment headroom; any single oversized buffer falls back safely to `ops.scratch`.
    (core_bytes + 8 * 1024 * 1024).next_multiple_of(4096)
}
