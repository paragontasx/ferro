//! 28-layer Qwen3 Talker (`d=1024, inter=3072, 16Q/8KV, head_dim=128`, QK-norm direct `w`,
//! 1D split-half RoPE `theta=1e6`, 8-bit g64 affine linears) + token suppression, repetition
//! penalty, greedy & top-k/top-p sampling, and exact CustomVoice prefill embedding assembly.

use std::collections::BTreeMap;

use gpu_rt::{Backend, Elem, View};
use ops::Q8G64Weight;
use safetensors_mmap::{Shard, TensorEntry};

use crate::config::{Qwen3TtsConfig, TalkerConfig};
use crate::error::{Qwen3TtsError, Result};
use crate::kernels::{Qwen3Gpu, load_bf16_view, load_fused_q8_g64, load_q8_g64};
use crate::prompt::{MmapTextEmbedding, PreparedPromptTokens};

/// Maximum sequence length for Talker KV cache (`1024` steps ≈ `80+` seconds of speech).
pub const TALKER_MAX_SEQ: usize = 1024;

/// Sampling configuration for Talker & CodePredictor generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingConfig {
    /// Temperature (`0.0` = deterministic greedy argmax for exact oracle parity; `0.9` default for natural speech).
    pub temperature: f32,
    /// Top-k truncation (`50` default; `0` disables).
    pub top_k: u32,
    /// Nucleus top-p truncation (`1.0` disables).
    pub top_p: f32,
    /// Talker repetition penalty over the last `repetition_window` unique `code_0` tokens (`1.05` default).
    pub repetition_penalty: f32,
    /// Recent token window size for repetition penalty (`64` default).
    pub repetition_window: usize,
    /// CodePredictor temperature (`0.0` = greedy; `0.9` default for natural speech).
    pub subtalker_temperature: f32,
    /// CodePredictor top-k (`50` default).
    pub subtalker_top_k: u32,
    /// CodePredictor top-p (`1.0` default).
    pub subtalker_top_p: f32,
    /// PRNG seed for deterministic reproducible sampling.
    pub seed: u64,
}

impl SamplingConfig {
    /// Deterministic greedy preset (`temperature = 0.0`, `repetition_penalty = 1.05`) matching the
    /// pinned parity oracle (`SUMMARY.md` §5).
    pub fn greedy() -> Self {
        SamplingConfig {
            temperature: 0.0,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            repetition_window: 64,
            subtalker_temperature: 0.0,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
            seed: 42,
        }
    }

    /// Natural live-speech sampling preset (`temperature = 0.9, top_k = 50, top_p = 1.0, rep = 1.05`).
    pub fn natural(seed: u64) -> Self {
        SamplingConfig {
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            repetition_window: 64,
            subtalker_temperature: 0.9,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
            seed,
        }
    }
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self::natural(42)
    }
}

/// Deterministic SplitMix64 PRNG (zero external crate deps, reproducible across runs).
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0f32 / (1u32 << 24) as f32)
    }
}

/// Shared Qwen3 transformer layer weights (used by both 28L Talker and 5L CodePredictor).
pub struct Qwen3LayerWeights<B: Backend> {
    pub input_layernorm: View<B>,
    pub qkv_proj: Q8G64Weight<B>,
    pub q_norm: View<B>,
    pub k_norm: View<B>,
    pub o_proj: Q8G64Weight<B>,
    pub post_attention_layernorm: View<B>,
    pub gate_up_proj: Q8G64Weight<B>,
    pub down_proj: Q8G64Weight<B>,
}

impl<B: Backend> Qwen3LayerWeights<B> {
    pub fn load(
        gpu: &Qwen3Gpu<B>,
        shard: &Shard,
        index: &BTreeMap<&str, &TensorEntry>,
        prefix: &str,
    ) -> Result<Self> {
        let input_layernorm = load_bf16_view(
            gpu,
            shard,
            index,
            &format!("{prefix}.input_layernorm.weight"),
        )?;
        let qkv_proj = load_fused_q8_g64(
            gpu,
            shard,
            index,
            &[
                format!("{prefix}.self_attn.q_proj"),
                format!("{prefix}.self_attn.k_proj"),
                format!("{prefix}.self_attn.v_proj"),
            ],
        )?;
        let q_norm = load_bf16_view(
            gpu,
            shard,
            index,
            &format!("{prefix}.self_attn.q_norm.weight"),
        )?;
        let k_norm = load_bf16_view(
            gpu,
            shard,
            index,
            &format!("{prefix}.self_attn.k_norm.weight"),
        )?;
        let o_proj = load_q8_g64(gpu, shard, index, &format!("{prefix}.self_attn.o_proj"))?;
        let post_attention_layernorm = load_bf16_view(
            gpu,
            shard,
            index,
            &format!("{prefix}.post_attention_layernorm.weight"),
        )?;
        let gate_up_proj = load_fused_q8_g64(
            gpu,
            shard,
            index,
            &[
                format!("{prefix}.mlp.gate_proj"),
                format!("{prefix}.mlp.up_proj"),
            ],
        )?;
        let down_proj = load_q8_g64(gpu, shard, index, &format!("{prefix}.mlp.down_proj"))?;
        Ok(Qwen3LayerWeights {
            input_layernorm,
            qkv_proj,
            q_norm,
            k_norm,
            o_proj,
            post_attention_layernorm,
            gate_up_proj,
            down_proj,
        })
    }
}

/// GPU weights for the 28-layer Talker (excluding `text_embedding`, which stays host-mmap'd).
pub struct TalkerWeights<B: Backend> {
    pub cfg: TalkerConfig,
    pub text_fc1: Q8G64Weight<B>,
    pub text_fc1_bias: View<B>,
    pub text_fc2: Q8G64Weight<B>,
    pub text_fc2_bias: View<B>,
    pub codec_embedding: View<B>,
    pub layers: Vec<Qwen3LayerWeights<B>>,
    pub norm: View<B>,
    pub codec_head: Q8G64Weight<B>,
}

impl<B: Backend> TalkerWeights<B> {
    pub fn load(
        gpu: &Qwen3Gpu<B>,
        shard: &Shard,
        index: &BTreeMap<&str, &TensorEntry>,
        cfg: &TalkerConfig,
    ) -> Result<Self> {
        let text_fc1 = load_q8_g64(gpu, shard, index, "talker.text_projection.linear_fc1")?;
        let text_fc1_bias =
            load_bf16_view(gpu, shard, index, "talker.text_projection.linear_fc1.bias")?;
        let text_fc2 = load_q8_g64(gpu, shard, index, "talker.text_projection.linear_fc2")?;
        let text_fc2_bias =
            load_bf16_view(gpu, shard, index, "talker.text_projection.linear_fc2.bias")?;
        let codec_embedding =
            load_bf16_view(gpu, shard, index, "talker.model.codec_embedding.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen3LayerWeights::load(
                gpu,
                shard,
                index,
                &format!("talker.model.layers.{i}"),
            )?);
        }
        let norm = load_bf16_view(gpu, shard, index, "talker.model.norm.weight")?;
        let codec_head = load_q8_g64(gpu, shard, index, "talker.codec_head")?;

        Ok(TalkerWeights {
            cfg: cfg.clone(),
            text_fc1,
            text_fc1_bias,
            text_fc2,
            text_fc2_bias,
            codec_embedding,
            layers,
            norm,
            codec_head,
        })
    }

    /// Projects host-mmap'd text token IDs via `linear_fc2(silu(linear_fc1(emb) + b1)) + b2`
    /// returning `[token_ids.len(), 1024]` BF16 on GPU.
    pub fn project_text_tokens(
        &self,
        gpu: &Qwen3Gpu<B>,
        text_emb: &MmapTextEmbedding,
        token_ids: &[u32],
    ) -> Result<View<B>> {
        let rows = token_ids.len();
        if rows == 0 {
            return Err(Qwen3TtsError::InvalidInput("empty text tokens".into()));
        }
        let raw_bf16 = text_emb.lookup_bf16_bytes(token_ids)?;
        let x = gpu.upload_scratch_bf16_bytes(&raw_bf16)?;
        let out = gpu.alloc_scratch(Elem::BF16, (rows * self.cfg.hidden_size) as u64)?;

        let mut batch = gpu.backend.begin();
        let h1 = gpu.scratch(
            &mut batch,
            Elem::BF16,
            (rows * self.cfg.text_hidden_size) as u64,
        )?;
        let h1_b = gpu.scratch(
            &mut batch,
            Elem::BF16,
            (rows * self.cfg.text_hidden_size) as u64,
        )?;
        let h1_act = gpu.scratch(
            &mut batch,
            Elem::BF16,
            (rows * self.cfg.text_hidden_size) as u64,
        )?;
        let h2 = gpu.scratch(&mut batch, Elem::BF16, (rows * self.cfg.hidden_size) as u64)?;

        gpu.ops
            .linear_q8_g64(&mut batch, &self.text_fc1, &x, rows as u32, &h1)?;
        gpu.add_bias(
            &mut batch,
            &h1,
            &self.text_fc1_bias,
            rows,
            self.cfg.text_hidden_size,
            &h1_b,
        )?;
        gpu.ops.silu_bf16(&mut batch, &h1_b, &h1_act)?;
        gpu.ops
            .linear_q8_g64(&mut batch, &self.text_fc2, &h1_act, rows as u32, &h2)?;
        gpu.add_bias(
            &mut batch,
            &h2,
            &self.text_fc2_bias,
            rows,
            self.cfg.hidden_size,
            &out,
        )?;

        let ticket = gpu.backend.commit(batch);
        gpu.backend.wait(ticket)?;
        Ok(out)
    }

    /// Assembles the exact prefill embedding matrix `[L_prefill, hidden_size]` (BF16) and
    /// `tts_pad_embed [hidden_size]` (BF16) for CustomVoice checkpoints.
    pub fn build_prefill_embeds(
        &self,
        gpu: &Qwen3Gpu<B>,
        cfg: &Qwen3TtsConfig,
        text_emb: &MmapTextEmbedding,
        prompt: &PreparedPromptTokens,
    ) -> Result<(View<B>, View<B>)> {
        self.build_prefill_embeds_with_speaker(gpu, cfg, text_emb, prompt, None)
    }

    /// Assembles the prefill embedding matrix `[L_prefill, hidden_size]` (BF16) and
    /// `tts_pad_embed [hidden_size]` (BF16), optionally inserting a continuous ECAPA-TDNN
    /// `speaker_embed` (`[hidden_size]` F32) at the speaker slot for `1.7B-Base` / `0.6B-Base`.
    pub fn build_prefill_embeds_with_speaker(
        &self,
        gpu: &Qwen3Gpu<B>,
        cfg: &Qwen3TtsConfig,
        text_emb: &MmapTextEmbedding,
        prompt: &PreparedPromptTokens,
        speaker_embed: Option<&[f32]>,
    ) -> Result<(View<B>, View<B>)> {
        let d = self.cfg.hidden_size;
        let tc = &self.cfg;

        let spk_view = if prompt.uses_speaker_embed {
            let emb = speaker_embed.ok_or_else(|| {
                Qwen3TtsError::InvalidInput(
                    "Base prompt requires a speaker embedding from reference audio".into(),
                )
            })?;
            if emb.len() != d {
                return Err(Qwen3TtsError::Shape(format!(
                    "speaker_embed len {} != talker hidden_size {d}",
                    emb.len()
                )));
            }
            let mut raw = Vec::with_capacity(d * 2);
            for &v in emb {
                raw.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
            }
            Some(gpu.upload_scratch_bf16_bytes(&raw)?)
        } else {
            None
        };

        // Batch all needed text token IDs into ONE single text_projection GPU pass!
        // Order: [tts_pad, tts_bos, tts_eos, ...instruct_ids, ...role_ids, ...body_ids]
        let mut all_text_ids = Vec::with_capacity(
            3 + prompt.instruct_token_ids.as_ref().map_or(0, Vec::len)
                + prompt.role_ids.len()
                + prompt.body_text_ids.len(),
        );
        all_text_ids.push(cfg.tts_pad_token_id);
        all_text_ids.push(cfg.tts_bos_token_id);
        all_text_ids.push(cfg.tts_eos_token_id);
        let inst_start = all_text_ids.len();
        if let Some(inst) = &prompt.instruct_token_ids {
            all_text_ids.extend_from_slice(inst);
        }
        let role_start = all_text_ids.len();
        all_text_ids.extend_from_slice(&prompt.role_ids);
        let body_start = all_text_ids.len();
        all_text_ids.extend_from_slice(&prompt.body_text_ids);

        let proj_all = self.project_text_tokens(gpu, text_emb, &all_text_ids)?;
        let pad_proj = proj_all.slice(0, d as u64);
        let bos_proj = proj_all.slice(d as u64, d as u64);
        let eos_proj = proj_all.slice((2 * d) as u64, d as u64);

        // Keep dedicated copy of tts_pad_embed [d] BF16 for decode steps.
        let tts_pad_embed = gpu.alloc_scratch(Elem::BF16, d as u64)?;

        let l_prefill = prompt.prefill_len();
        let prefill = gpu.alloc_scratch(Elem::BF16, (l_prefill * d) as u64)?;

        let mut batch = gpu.backend.begin();
        gpu.ops.copy(&mut batch, &pad_proj, &tts_pad_embed)?;

        let mut cursor = 0usize;

        // Optional 1b7 instruct embeddings (text-only, NO codec embedding added)
        if let Some(inst) = &prompt.instruct_token_ids {
            let n = inst.len();
            let src = proj_all.slice((inst_start * d) as u64, (n * d) as u64);
            let dst = prefill.slice((cursor * d) as u64, (n * d) as u64);
            gpu.ops.copy(&mut batch, &src, &dst)?;
            cursor += n;
        }

        // 1. role_embed [0..3) (text-only, NO codec embedding added)
        let n_role = prompt.role_ids.len();
        let role_src = proj_all.slice((role_start * d) as u64, (n_role * d) as u64);
        let role_dst = prefill.slice((cursor * d) as u64, (n_role * d) as u64);
        gpu.ops.copy(&mut batch, &role_src, &role_dst)?;
        cursor += n_role;

        // 2. codec prefix positions: tts_pad + codec_emb(codec_prefix_ids[i])
        for &cid in &prompt.codec_prefix_ids {
            let c_row = self
                .codec_embedding
                .slice((cid as usize * d) as u64, d as u64);
            let dst = prefill.slice((cursor * d) as u64, d as u64);
            gpu.ops.add(&mut batch, &pad_proj, &c_row, &dst)?;
            cursor += 1;
        }

        // 2b. Optional continuous Base speaker embedding slot: tts_pad + speaker_embed
        if let Some(ref sv) = spk_view {
            let dst = prefill.slice((cursor * d) as u64, d as u64);
            gpu.ops.add(&mut batch, &pad_proj, sv, &dst)?;
            cursor += 1;
        }

        let codec_pad_row = self
            .codec_embedding
            .slice((tc.codec_pad_id as usize * d) as u64, d as u64);
        let codec_bos_row = self
            .codec_embedding
            .slice((tc.codec_bos_id as usize * d) as u64, d as u64);

        // 3. tts_bos + codec_emb(codec_pad)
        let bos_dst = prefill.slice((cursor * d) as u64, d as u64);
        gpu.ops
            .add(&mut batch, &bos_proj, &codec_pad_row, &bos_dst)?;
        cursor += 1;

        // 4. body text tokens: text_proj(body[i]) + codec_emb(codec_pad)
        for i in 0..prompt.body_text_ids.len() {
            let t_row = proj_all.slice(((body_start + i) * d) as u64, d as u64);
            let dst = prefill.slice((cursor * d) as u64, d as u64);
            gpu.ops.add(&mut batch, &t_row, &codec_pad_row, &dst)?;
            cursor += 1;
        }

        // 5. tts_eos + codec_emb(codec_pad)
        let eos_dst = prefill.slice((cursor * d) as u64, d as u64);
        gpu.ops
            .add(&mut batch, &eos_proj, &codec_pad_row, &eos_dst)?;
        cursor += 1;

        // 6. tts_pad + codec_emb(codec_bos)
        let last_dst = prefill.slice((cursor * d) as u64, d as u64);
        gpu.ops
            .add(&mut batch, &pad_proj, &codec_bos_row, &last_dst)?;
        cursor += 1;
        debug_assert_eq!(cursor, l_prefill);

        let ticket = gpu.backend.commit(batch);
        gpu.backend.wait(ticket)?;
        Ok((prefill, tts_pad_embed))
    }
}

/// Persistent KV cache + decode scratch buffers for the 28-layer Talker.
pub struct TalkerState<B: Backend> {
    pub k_caches: Vec<View<B>>,
    pub v_caches: Vec<View<B>>,
    pub max_seq: usize,
    pub pos: usize,
    /// Last-position hidden state `[1024]` BF16 (after final RMSNorm), ready for CodePredictor.
    pub last_hidden: View<B>,
    /// Last-position codec logits `[3072]` F32.
    pub logits_out: View<B>,
}

impl<B: Backend> TalkerState<B> {
    pub fn new(gpu: &Qwen3Gpu<B>, cfg: &TalkerConfig, max_seq: usize) -> Result<Self> {
        let kv_elems = (cfg.num_key_value_heads * max_seq * cfg.head_dim) as u64;
        let mut k_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_caches.push(gpu.alloc_scratch(Elem::BF16, kv_elems)?);
            v_caches.push(gpu.alloc_scratch(Elem::BF16, kv_elems)?);
        }
        let last_hidden = gpu.alloc_scratch(Elem::BF16, cfg.hidden_size as u64)?;
        let logits_out = gpu.alloc_scratch(Elem::F32, cfg.vocab_size as u64)?;
        Ok(TalkerState {
            k_caches,
            v_caches,
            max_seq,
            pos: 0,
            last_hidden,
            logits_out,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

/// Runs a single Qwen3 transformer stack (`layers`, shared by Talker & CodePredictor) inside an
/// existing Metal command `batch`, returning the unnormalized final residual `[seq_len, d]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn encode_qwen3_layers<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    batch: &mut B::Batch,
    layers: &[Qwen3LayerWeights<B>],
    k_caches: &[View<B>],
    v_caches: &[View<B>],
    x_in: &View<B>,
    seq_len: usize,
    pos_offset: usize,
    kv_max_seq: usize,
    hidden_size: usize,
    intermediate_size: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<View<B>> {
    let q_dim = n_q_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;

    let cur = gpu.scratch(batch, Elem::BF16, (seq_len * hidden_size) as u64)?;
    gpu.ops.copy(batch, x_in, &cur)?;

    let norm_buf = gpu.scratch(batch, Elem::BF16, (seq_len * hidden_size) as u64)?;
    let qkv_buf = gpu.scratch(batch, Elem::BF16, (seq_len * qkv_dim) as u64)?;
    let q_buf = gpu.scratch(batch, Elem::BF16, (seq_len * q_dim) as u64)?;
    let attn_buf = gpu.scratch(batch, Elem::BF16, (seq_len * q_dim) as u64)?;
    let o_buf = gpu.scratch(batch, Elem::BF16, (seq_len * hidden_size) as u64)?;
    let res_buf = gpu.scratch(batch, Elem::BF16, (seq_len * hidden_size) as u64)?;
    let gate_up_buf = gpu.scratch(batch, Elem::BF16, (seq_len * 2 * intermediate_size) as u64)?;
    let swiglu_buf = gpu.scratch(batch, Elem::BF16, (seq_len * intermediate_size) as u64)?;
    let down_buf = gpu.scratch(batch, Elem::BF16, (seq_len * hidden_size) as u64)?;

    for (li, layer) in layers.iter().enumerate() {
        // 1. input_layernorm
        gpu.add_rms_norm(
            batch,
            &cur,
            None,
            &layer.input_layernorm,
            seq_len as u32,
            hidden_size as u32,
            rms_eps,
            None,
            &norm_buf,
        )?;

        // 2. fused QKV projection
        gpu.ops
            .linear_q8_g64(batch, &layer.qkv_proj, &norm_buf, seq_len as u32, &qkv_buf)?;

        // 3. QK-norm + 1D split-half RoPE + KV cache append
        gpu.qk_norm_rope_kv(
            batch,
            &qkv_buf,
            Some(&layer.q_norm),
            Some(&layer.k_norm),
            pos_offset as u32,
            seq_len as u32,
            n_q_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            rms_eps,
            rope_theta,
            kv_max_seq as u32,
            &q_buf,
            &k_caches[li],
            &v_caches[li],
        )?;

        // 4. Causal GQA attention
        gpu.causal_gqa_attn(
            batch,
            &q_buf,
            &k_caches[li],
            &v_caches[li],
            pos_offset as u32,
            seq_len as u32,
            n_q_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            kv_max_seq as u32,
            0,
            &attn_buf,
        )?;

        // 5. O projection
        gpu.ops
            .linear_q8_g64(batch, &layer.o_proj, &attn_buf, seq_len as u32, &o_buf)?;

        // 6. Fused residual add + post_attention_layernorm
        gpu.add_rms_norm(
            batch,
            &cur,
            Some(&o_buf),
            &layer.post_attention_layernorm,
            seq_len as u32,
            hidden_size as u32,
            rms_eps,
            Some(&res_buf),
            &norm_buf,
        )?;

        // 7. Fused Gate+Up projection
        gpu.ops.linear_q8_g64(
            batch,
            &layer.gate_up_proj,
            &norm_buf,
            seq_len as u32,
            &gate_up_buf,
        )?;

        // 8. SwiGLU
        gpu.swiglu(
            batch,
            &gate_up_buf,
            seq_len as u32,
            intermediate_size as u32,
            &swiglu_buf,
        )?;

        // 9. Down projection
        gpu.ops.linear_q8_g64(
            batch,
            &layer.down_proj,
            &swiglu_buf,
            seq_len as u32,
            &down_buf,
        )?;

        // 10. Residual add: cur = res_buf + down_buf
        gpu.ops.add(batch, &res_buf, &down_buf, &cur)?;
    }

    Ok(cur)
}

/// Runs one Talker forward pass (`seq_len >= 1`, single Metal command buffer), updates
/// `state.pos`, `state.last_hidden`, and `state.logits_out`, and returns host `Vec<f32>` logits
/// (`[3072]`).
pub fn talker_forward<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    weights: &TalkerWeights<B>,
    state: &mut TalkerState<B>,
    embeds: &View<B>,
    seq_len: usize,
) -> Result<Vec<f32>> {
    let tc = &weights.cfg;
    if state.pos + seq_len > state.max_seq {
        return Err(Qwen3TtsError::InvalidInput(format!(
            "talker sequence length {} exceeds max_seq {}",
            state.pos + seq_len,
            state.max_seq
        )));
    }

    let mut batch = gpu.backend.begin();
    let hidden_all = encode_qwen3_layers(
        gpu,
        &mut batch,
        &weights.layers,
        &state.k_caches,
        &state.v_caches,
        embeds,
        seq_len,
        state.pos,
        state.max_seq,
        tc.hidden_size,
        tc.intermediate_size,
        tc.num_attention_heads,
        tc.num_key_value_heads,
        tc.head_dim,
        tc.rms_norm_eps,
        tc.rope_theta,
    )?;

    // Only normalize and project the last token position (`seq_len - 1`) for next-token prediction!
    let last_raw = hidden_all.slice(
        ((seq_len - 1) * tc.hidden_size) as u64,
        tc.hidden_size as u64,
    );
    gpu.add_rms_norm(
        &mut batch,
        &last_raw,
        None,
        &weights.norm,
        1,
        tc.hidden_size as u32,
        tc.rms_norm_eps,
        None,
        &state.last_hidden,
    )?;
    gpu.ops.linear_q8_g64(
        &mut batch,
        &weights.codec_head,
        &state.last_hidden,
        1,
        &state.logits_out,
    )?;

    let ticket = gpu.backend.commit(batch);
    gpu.backend.wait(ticket)?;
    state.pos += seq_len;

    gpu.read_f32(&state.logits_out)
}

/// Applies Talker token suppression (`[2048, vocab_size)` except `codec_eos_token_id`),
/// repetition penalty over recent unique `code_0` tokens, and greedy or top-k/top-p sampling.
pub fn sample_talker_token(
    logits: &[f32],
    eos_token_id: u32,
    recent_tokens: &[u32],
    sampling: &SamplingConfig,
    rng: &mut SplitMix64,
) -> u32 {
    let vocab = logits.len();
    let mut scores = logits.to_vec();

    // 1. Suppress non-audio special codec tokens `[vocab - 1024, vocab)` except EOS (2150).
    let suppress_start = vocab.saturating_sub(1024);
    for (i, s) in scores.iter_mut().enumerate().skip(suppress_start) {
        if i as u32 != eos_token_id {
            *s = f32::NEG_INFINITY;
        }
    }

    // 2. Repetition penalty over unique tokens in the trailing window.
    if sampling.repetition_penalty != 1.0 && !recent_tokens.is_empty() {
        let rep = sampling.repetition_penalty;
        let win_start = recent_tokens
            .len()
            .saturating_sub(sampling.repetition_window);
        let mut seen = vec![false; vocab];
        for &tok in &recent_tokens[win_start..] {
            let idx = tok as usize;
            if idx < vocab && !seen[idx] {
                seen[idx] = true;
                let v = scores[idx];
                if v.is_finite() {
                    scores[idx] = if v < 0.0 { v * rep } else { v / rep };
                }
            }
        }
    }

    // 3. Deterministic greedy argmax (lowest index breaks ties).
    if sampling.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in scores.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    // 4. Temperature + top-k + top-p sampling.
    let inv_t = 1.0 / sampling.temperature;
    let mut indexed: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v))
        .collect();
    if indexed.is_empty() {
        return eos_token_id;
    }
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if sampling.top_k > 0 && (sampling.top_k as usize) < indexed.len() {
        indexed.truncate(sampling.top_k as usize);
    }

    let max_l = indexed[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(indexed.len());
    let mut sum_p = 0.0f32;
    for &(idx, v) in &indexed {
        let p = ((v - max_l) * inv_t).exp();
        sum_p += p;
        probs.push((idx, p));
    }

    let mut cut_sum = sum_p;
    let mut keep = probs.len();
    if sampling.top_p > 0.0 && sampling.top_p < 1.0 && sum_p > 0.0 {
        let thresh = sampling.top_p * sum_p;
        let mut cum = 0.0f32;
        for (j, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= thresh {
                keep = j + 1;
                cut_sum = cum;
                break;
            }
        }
    }

    let target = rng.next_f32() * cut_sum;
    let mut cdf = 0.0f32;
    for &(idx, p) in &probs[..keep] {
        cdf += p;
        if cdf >= target {
            return idx as u32;
        }
    }
    probs[0].0 as u32
}
