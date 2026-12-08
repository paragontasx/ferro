//! 5-layer Qwen3 Code Predictor (`d=1024, inter=3072, 16Q/8KV, head_dim=128`, KV cache reset
//! every frame, 15 sequential acoustic codebook steps executed in a **single Metal command buffer**).

use std::collections::BTreeMap;

use gpu_rt::{Backend, Elem, View};
use ops::Q8G64Weight;
use safetensors_mmap::{Shard, TensorEntry};

use crate::config::CodePredictorConfig;
use crate::error::Result;
use crate::kernels::{Qwen3Gpu, load_bf16_view, load_q8_g64};
use crate::talker::{Qwen3LayerWeights, SamplingConfig, SplitMix64, encode_qwen3_layers};

/// Maximum sequence length for CodePredictor per frame (`2` tokens step 0 + `14` tokens = `16`,
/// rounded up to `32`).
pub const CP_MAX_SEQ: usize = 32;

/// GPU weights for the 5-layer Code Predictor.
pub struct CodePredictorWeights<B: Backend> {
    pub cfg: CodePredictorConfig,
    /// Talker hidden dimension (`1024` for `0.6B`, `2048` for `1.7B`).
    pub talker_hidden_size: usize,
    /// Optional projection `talker_hidden -> cp_hidden` (`[1024, 2048]` + optional bias) for `1.7B`.
    pub small_to_mtp_projection: Option<(Q8G64Weight<B>, Option<View<B>>)>,
    /// `15` BF16 codec embedding tables `[2048, talker_hidden_size]` for codebooks `1..=15`.
    pub codec_embeddings: Vec<View<B>>,
    /// `5` Qwen3 transformer layers.
    pub layers: Vec<Qwen3LayerWeights<B>>,
    pub norm: View<B>,
    /// `15` Q8G64 language-model heads `[2048, cp_hidden]` for codebooks `1..=15`.
    pub lm_heads: Vec<Q8G64Weight<B>>,
}

impl<B: Backend> CodePredictorWeights<B> {
    pub fn load(
        gpu: &Qwen3Gpu<B>,
        shard: &Shard,
        index: &BTreeMap<&str, &TensorEntry>,
        cfg: &CodePredictorConfig,
        talker_hidden_size: usize,
    ) -> Result<Self> {
        let small_to_mtp_projection = if talker_hidden_size != cfg.hidden_size {
            let proj = load_q8_g64(
                gpu,
                shard,
                index,
                "talker.code_predictor.small_to_mtp_projection",
            )?;
            let bias_key = "talker.code_predictor.small_to_mtp_projection.bias";
            let bias = if index.contains_key(bias_key) {
                Some(load_bf16_view(gpu, shard, index, bias_key)?)
            } else {
                None
            };
            Some((proj, bias))
        } else {
            None
        };
        let n_steps = cfg.num_steps();
        let mut codec_embeddings = Vec::with_capacity(n_steps);
        let mut lm_heads = Vec::with_capacity(n_steps);
        for i in 0..n_steps {
            codec_embeddings.push(load_bf16_view(
                gpu,
                shard,
                index,
                &format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
            )?);
            lm_heads.push(load_q8_g64(
                gpu,
                shard,
                index,
                &format!("talker.code_predictor.lm_head.{i}"),
            )?);
        }
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen3LayerWeights::load(
                gpu,
                shard,
                index,
                &format!("talker.code_predictor.model.layers.{i}"),
            )?);
        }
        let norm = load_bf16_view(gpu, shard, index, "talker.code_predictor.model.norm.weight")?;

        Ok(CodePredictorWeights {
            cfg: cfg.clone(),
            talker_hidden_size,
            small_to_mtp_projection,
            codec_embeddings,
            layers,
            norm,
            lm_heads,
        })
    }
}

/// Reusable per-frame GPU scratch & KV cache for the 5-layer Code Predictor.
pub struct CodePredictorState<B: Backend> {
    pub k_caches: Vec<View<B>>,
    pub v_caches: Vec<View<B>>,
    pub max_seq: usize,
    /// `[2, talker_hidden]` BF16 unprojected step 0 buffer (`[talker_hidden, talker_codec_emb(c0)]`).
    pub step0_raw: View<B>,
    /// `[2, cp_hidden]` BF16 projected input buffer for step 0.
    pub step0_in: View<B>,
    /// `[1, talker_hidden]` BF16 unprojected input buffer for steps `1..15`.
    pub step_raw: View<B>,
    /// `[1, cp_hidden]` BF16 projected input buffer for steps `1..15`.
    pub step_in: View<B>,
    /// `[1, cp_hidden]` BF16 normalized hidden state before `lm_head`.
    pub norm_hidden: View<B>,
    /// `[2048]` F32 logits for the current step.
    pub step_logits: View<B>,
    /// `[16]` U32 output codes for the frame (`codes[0] = code_0`, `codes[1..16]` from CP).
    pub codes_out: View<B>,
    /// `[1, talker_hidden]` BF16 accumulated next Talker decode step embedding:
    /// `tts_pad_embed + talker_codec_emb(c0) + sum_{i=0..15} cp_codec_emb[i](c_{i+1})`.
    pub next_talker_embed: View<B>,
}

impl<B: Backend> CodePredictorState<B> {
    pub fn new(
        gpu: &Qwen3Gpu<B>,
        cfg: &CodePredictorConfig,
        talker_hidden_size: usize,
    ) -> Result<Self> {
        let kv_elems = (cfg.num_key_value_heads * CP_MAX_SEQ * cfg.head_dim) as u64;
        let mut k_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_caches.push(gpu.alloc_scratch(Elem::BF16, kv_elems)?);
            v_caches.push(gpu.alloc_scratch(Elem::BF16, kv_elems)?);
        }
        let cp_d = cfg.hidden_size as u64;
        let t_d = talker_hidden_size as u64;
        let step0_raw = gpu.alloc_scratch(Elem::BF16, 2 * t_d)?;
        let step0_in = gpu.alloc_scratch(Elem::BF16, 2 * cp_d)?;
        let step_raw = gpu.alloc_scratch(Elem::BF16, t_d)?;
        let step_in = gpu.alloc_scratch(Elem::BF16, cp_d)?;
        let norm_hidden = gpu.alloc_scratch(Elem::BF16, cp_d)?;
        let step_logits = gpu.alloc_scratch(Elem::F32, cfg.vocab_size as u64)?;
        let codes_out = gpu.alloc_scratch(Elem::U32, cfg.num_code_groups as u64)?;
        let next_talker_embed = gpu.alloc_scratch(Elem::BF16, t_d)?;
        Ok(CodePredictorState {
            k_caches,
            v_caches,
            max_seq: CP_MAX_SEQ,
            step0_raw,
            step0_in,
            step_raw,
            step_in,
            norm_hidden,
            step_logits,
            codes_out,
            next_talker_embed,
        })
    }
}

/// Runs all 15 CodePredictor steps for one audio frame in a **single Metal command buffer**,
/// populating `state.codes_out` (`[16]` U32) and `state.next_talker_embed` (`[1, 1024]` BF16).
///
/// When `capture_logits` is `true`, also returns the `[15, 2048]` F32 logits for oracle parity verification.
#[allow(clippy::too_many_arguments)]
pub fn code_predictor_frame<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    cp_weights: &CodePredictorWeights<B>,
    state: &mut CodePredictorState<B>,
    talker_last_hidden: &View<B>,
    tts_pad_embed: &View<B>,
    talker_codec_emb: &View<B>,
    code_0: u32,
    sampling: &SamplingConfig,
    rng: &mut SplitMix64,
    capture_logits: bool,
) -> Result<([u32; 16], Option<Vec<f32>>)> {
    let cp = &cp_weights.cfg;
    let n_steps = cp.num_steps();
    debug_assert_eq!(n_steps, 15);

    let trace_buf = if capture_logits {
        Some(gpu.alloc_scratch(Elem::F32, (n_steps * cp.vocab_size) as u64)?)
    } else {
        None
    };

    let mut batch = gpu.backend.begin();

    // Initialize step 0 input `[talker_hidden, talker_codec_emb(code_0)]` + `next_talker_embed = tts_pad + emb(code_0)`.
    let t_d = cp_weights.talker_hidden_size as u32;
    if let Some((ref proj_w, ref proj_b)) = cp_weights.small_to_mtp_projection {
        gpu.cp_init_step0(
            &mut batch,
            talker_last_hidden,
            tts_pad_embed,
            talker_codec_emb,
            code_0,
            t_d,
            &state.step0_raw,
            &state.next_talker_embed,
            &state.codes_out,
        )?;
        let tmp = gpu.scratch(&mut batch, Elem::BF16, (2 * cp.hidden_size) as u64)?;
        gpu.ops
            .linear_q8_g64(&mut batch, proj_w, &state.step0_raw, 2, &tmp)?;
        if let Some(bias) = proj_b {
            gpu.add_bias(&mut batch, &tmp, bias, 2, cp.hidden_size, &state.step0_in)?;
        } else {
            gpu.ops.copy(&mut batch, &tmp, &state.step0_in)?;
        }
    } else {
        gpu.cp_init_step0(
            &mut batch,
            talker_last_hidden,
            tts_pad_embed,
            talker_codec_emb,
            code_0,
            t_d,
            &state.step0_in,
            &state.next_talker_embed,
            &state.codes_out,
        )?;
    }

    for step in 0..n_steps {
        let (x_in, seq_len, pos_offset) = if step == 0 {
            (&state.step0_in, 2usize, 0usize)
        } else {
            (&state.step_in, 1usize, step + 1)
        };

        let hidden_all = encode_qwen3_layers(
            gpu,
            &mut batch,
            &cp_weights.layers,
            &state.k_caches,
            &state.v_caches,
            x_in,
            seq_len,
            pos_offset,
            state.max_seq,
            cp.hidden_size,
            cp.intermediate_size,
            cp.num_attention_heads,
            cp.num_key_value_heads,
            cp.head_dim,
            cp.rms_norm_eps,
            cp.rope_theta,
        )?;

        let last_raw = hidden_all.slice(
            ((seq_len - 1) * cp.hidden_size) as u64,
            cp.hidden_size as u64,
        );
        gpu.add_rms_norm(
            &mut batch,
            &last_raw,
            None,
            &cp_weights.norm,
            1,
            cp.hidden_size as u32,
            cp.rms_norm_eps,
            None,
            &state.norm_hidden,
        )?;
        gpu.ops.linear_q8_g64(
            &mut batch,
            &cp_weights.lm_heads[step],
            &state.norm_hidden,
            1,
            &state.step_logits,
        )?;

        if let Some(ref tb) = trace_buf {
            let dst = tb.slice((step * cp.vocab_size) as u64, cp.vocab_size as u64);
            gpu.ops.copy(&mut batch, &state.step_logits, &dst)?;
        }

        let rand_u = rng.next_f32();
        if let Some((ref proj_w, ref proj_b)) = cp_weights.small_to_mtp_projection {
            gpu.cp_sample_and_embed(
                &mut batch,
                &state.step_logits,
                &cp_weights.codec_embeddings[step],
                cp.vocab_size as u32,
                t_d,
                step as u32,
                sampling.subtalker_temperature,
                sampling.subtalker_top_k,
                sampling.subtalker_top_p,
                rand_u,
                &state.codes_out,
                &state.step_raw,
                &state.next_talker_embed,
            )?;
            let tmp = gpu.scratch(&mut batch, Elem::BF16, cp.hidden_size as u64)?;
            gpu.ops
                .linear_q8_g64(&mut batch, proj_w, &state.step_raw, 1, &tmp)?;
            if let Some(bias) = proj_b {
                gpu.add_bias(&mut batch, &tmp, bias, 1, cp.hidden_size, &state.step_in)?;
            } else {
                gpu.ops.copy(&mut batch, &tmp, &state.step_in)?;
            }
        } else {
            gpu.cp_sample_and_embed(
                &mut batch,
                &state.step_logits,
                &cp_weights.codec_embeddings[step],
                cp.vocab_size as u32,
                t_d,
                step as u32,
                sampling.subtalker_temperature,
                sampling.subtalker_top_k,
                sampling.subtalker_top_p,
                rand_u,
                &state.codes_out,
                &state.step_in,
                &state.next_talker_embed,
            )?;
        }
    }

    let ticket = gpu.backend.commit(batch);
    gpu.backend.wait(ticket)?;

    let codes_vec = gpu.read_u32(&state.codes_out)?;
    let mut codes = [0u32; 16];
    codes.copy_from_slice(&codes_vec[..16]);

    let captured = match trace_buf {
        Some(tb) => Some(gpu.read_f32(&tb)?),
        None => None,
    };

    Ok((codes, captured))
}
