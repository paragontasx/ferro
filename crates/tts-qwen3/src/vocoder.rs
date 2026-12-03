//! 12Hz Speech Tokenizer Decoder (SplitRVQ -> `pre_conv` -> `8L` sliding-window `pre_transformer`
//! -> `2×` ConvNeXt upsample -> `4×` BigVGAN SnakeBeta upsample -> `24 kHz` PCM, `1,920` samples/frame).
//!
//! Executes an entire decode (or left-context streaming chunk) in a **single Metal command buffer**.

use std::collections::BTreeMap;

use gpu_rt::{Backend, Elem, View};
use ops::PlainWeight;
use safetensors_mmap::{Shard, TensorEntry};

use crate::bill::VocoderPrecision;
use crate::config::{SAMPLES_PER_FRAME, SpeechTokenizerConfig, VocoderDecoderConfig};
use crate::error::{Qwen3TtsError, Result};
use crate::kernels::{Qwen3Gpu, load_f32_vec, repack_conv_transpose1d_poly, repack_conv1d_koc};

struct PreTransformerLayer<B: Backend> {
    input_ln: View<B>,
    qkv_proj: PlainWeight<B>,
    o_proj: PlainWeight<B>,
    attn_scale: View<B>,
    post_attn_ln: View<B>,
    gate_up_proj: PlainWeight<B>,
    down_proj: PlainWeight<B>,
    mlp_scale: View<B>,
}

struct UpsampleStage<B: Backend> {
    stride: usize,
    tconv_w_poly: View<B>,
    tconv_b: View<B>,
    dw_w: View<B>,
    dw_b: View<B>,
    ln_w: View<B>,
    ln_b: View<B>,
    pw1_w: PlainWeight<B>,
    pw1_b: View<B>,
    pw2_w: PlainWeight<B>,
    pw2_b: View<B>,
    gamma: View<B>,
}

struct SnakeBetaParams<B: Backend> {
    alpha: View<B>,
    beta: View<B>,
}

struct ResidualUnit<B: Backend> {
    dilation: usize,
    act1: SnakeBetaParams<B>,
    conv1_w_koc: View<B>,
    conv1_b: View<B>,
    act2: SnakeBetaParams<B>,
    conv2_w_koc: View<B>,
    conv2_b: View<B>,
}

struct DecoderBlock<B: Backend> {
    c_in: usize,
    c_out: usize,
    rate: usize,
    act: SnakeBetaParams<B>,
    tconv_w_poly: View<B>,
    tconv_b: View<B>,
    res_units: Vec<ResidualUnit<B>>,
}

/// Optional intermediate vocoder tensors captured for oracle parity verification.
#[derive(Clone, Debug)]
pub struct VocoderTrace {
    /// `[T, 512]` SplitRVQ sum output.
    pub rvq_nlc: Vec<f32>,
    /// `[T, 1024]` `pre_conv` output.
    pub pre_conv: Vec<f32>,
    /// `[T, 1024]` `pre_transformer` output.
    pub pre_transformer: Vec<f32>,
    /// `[4*T, 1024]` `upsample` output.
    pub upsample: Vec<f32>,
    /// `[1920*T]` `24 kHz` PCM waveform.
    pub wav: Vec<f32>,
}

/// Loaded GPU weights for the 12Hz Speech Tokenizer Decoder (`decoder.*` tensors only).
pub struct VocoderDecoder<B: Backend> {
    pub cfg: VocoderDecoderConfig,
    pub precision: VocoderPrecision,
    // SplitRVQ
    cb0: View<B>,
    cb_rest: View<B>,
    rvq_first_out_proj: PlainWeight<B>,
    rvq_rest_out_proj: PlainWeight<B>,
    // pre_conv
    pre_conv_w_koc: View<B>,
    pre_conv_b: View<B>,
    // pre_transformer
    pt_in_w: PlainWeight<B>,
    pt_in_b: View<B>,
    pt_layers: Vec<PreTransformerLayer<B>>,
    pt_norm: View<B>,
    pt_out_w: PlainWeight<B>,
    pt_out_b: View<B>,
    // upsample stages (2x, 2x)
    upsample_stages: Vec<UpsampleStage<B>>,
    // BigVGAN decoder
    dec0_w_koc: View<B>,
    dec0_b: View<B>,
    dec_blocks: Vec<DecoderBlock<B>>,
    dec5_act: SnakeBetaParams<B>,
    dec6_w: View<B>,
    dec6_b: View<B>,
}

fn compute_codebook(
    embedding_sum: &[f32],
    cluster_usage: &[f32],
    cb_size: usize,
    cb_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; cb_size * cb_dim];
    for c in 0..cb_size {
        let denom = cluster_usage[c].max(1e-5f32);
        let inv = 1.0f32 / denom;
        for d in 0..cb_dim {
            out[c * cb_dim + d] = embedding_sum[c * cb_dim + d] * inv;
        }
    }
    out
}

fn load_plain_weight<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    name: &str,
    out_features: usize,
    in_features: usize,
    elem: Elem,
) -> Result<PlainWeight<B>> {
    let vals = load_f32_vec(shard, index, name)?;
    let w = gpu.upload_f32_weights(elem, &vals)?;
    Ok(PlainWeight {
        w,
        out_features: out_features as u32,
        in_features: in_features as u32,
        groups: 1,
    })
}

fn load_fused_plain_weight<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    names: &[String],
    total_out: usize,
    in_features: usize,
    elem: Elem,
) -> Result<PlainWeight<B>> {
    let mut all = Vec::with_capacity(total_out * in_features);
    for n in names {
        all.extend_from_slice(&load_f32_vec(shard, index, n)?);
    }
    let w = gpu.upload_f32_weights(elem, &all)?;
    Ok(PlainWeight {
        w,
        out_features: total_out as u32,
        in_features: in_features as u32,
        groups: 1,
    })
}

fn load_f32_view<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    name: &str,
) -> Result<View<B>> {
    let vals = load_f32_vec(shard, index, name)?;
    gpu.upload_f32_weights(Elem::F32, &vals)
}

fn load_snake<B: Backend>(
    gpu: &Qwen3Gpu<B>,
    shard: &Shard,
    index: &BTreeMap<&str, &TensorEntry>,
    prefix: &str,
) -> Result<SnakeBetaParams<B>> {
    Ok(SnakeBetaParams {
        alpha: load_f32_view(gpu, shard, index, &format!("{prefix}.alpha"))?,
        beta: load_f32_view(gpu, shard, index, &format!("{prefix}.beta"))?,
    })
}

impl<B: Backend> VocoderDecoder<B> {
    /// Loads ONLY `decoder.*` weights from `speech_tokenizer/model.safetensors`, skipping all
    /// `225` `encoder.*` tensors and the 2 unused `rvq_*.input_proj` tensors.
    pub fn load(
        gpu: &Qwen3Gpu<B>,
        shard: &Shard,
        index: &BTreeMap<&str, &TensorEntry>,
        st_cfg: &SpeechTokenizerConfig,
        precision: VocoderPrecision,
    ) -> Result<Self> {
        let dc = &st_cfg.decoder_config;
        let heavy_elem = precision.weight_elem();
        let cb_size = dc.codebook_size;
        let cb_dim = dc.codebook_embed_dim(); // 256
        let vq_dim = dc.vector_quantization_hidden_dimension; // 512
        let lat = dc.latent_dim; // 1024

        // 1. SplitRVQ codebooks & output projections
        let u0 = load_f32_vec(
            shard,
            index,
            "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage",
        )?;
        let s0 = load_f32_vec(
            shard,
            index,
            "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
        )?;
        let cb0_vals = compute_codebook(&s0, &u0, cb_size, cb_dim);
        let cb0 = gpu.upload_f32_weights(heavy_elem, &cb0_vals)?;

        let n_ac = dc.num_quantizers - dc.num_semantic_quantizers;
        let mut cb_rest_vals = Vec::with_capacity(n_ac * cb_size * cb_dim);
        for i in 0..n_ac {
            let ui = load_f32_vec(
                shard,
                index,
                &format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"),
            )?;
            let si = load_f32_vec(
                shard,
                index,
                &format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"),
            )?;
            cb_rest_vals.extend_from_slice(&compute_codebook(&si, &ui, cb_size, cb_dim));
        }
        let cb_rest = gpu.upload_f32_weights(heavy_elem, &cb_rest_vals)?;

        let rvq_first_out_proj = load_plain_weight(
            gpu,
            shard,
            index,
            "decoder.quantizer.rvq_first.output_proj.weight",
            vq_dim,
            cb_dim,
            heavy_elem,
        )?;
        let rvq_rest_out_proj = load_plain_weight(
            gpu,
            shard,
            index,
            "decoder.quantizer.rvq_rest.output_proj.weight",
            vq_dim,
            cb_dim,
            heavy_elem,
        )?;

        // 2. pre_conv [1024, 512, 3] -> [3, 1024, 512]
        let pc_w_raw = load_f32_vec(shard, index, "decoder.pre_conv.conv.weight")?;
        let pc_w_koc = repack_conv1d_koc(&pc_w_raw, lat, vq_dim, 3);
        let pre_conv_w_koc = gpu.upload_f32_weights(heavy_elem, &pc_w_koc)?;
        let pre_conv_b = load_f32_view(gpu, shard, index, "decoder.pre_conv.conv.bias")?;

        // 3. pre_transformer (8L, d=512, 16Q/16KV * 64 = 1024, inter=1024)
        let pt_d = dc.hidden_size;
        let pt_inter = dc.intermediate_size;
        let pt_q = dc.num_attention_heads * dc.head_dim;
        let pt_kv = dc.num_key_value_heads * dc.head_dim;

        let pt_in_w = load_plain_weight(
            gpu,
            shard,
            index,
            "decoder.pre_transformer.input_proj.weight",
            pt_d,
            lat,
            heavy_elem,
        )?;
        let pt_in_b = load_f32_view(gpu, shard, index, "decoder.pre_transformer.input_proj.bias")?;

        let mut pt_layers = Vec::with_capacity(dc.num_hidden_layers);
        for i in 0..dc.num_hidden_layers {
            let p = format!("decoder.pre_transformer.layers.{i}");
            let input_ln =
                load_f32_view(gpu, shard, index, &format!("{p}.input_layernorm.weight"))?;
            let qkv_proj = load_fused_plain_weight(
                gpu,
                shard,
                index,
                &[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ],
                pt_q + 2 * pt_kv,
                pt_d,
                heavy_elem,
            )?;
            let o_proj = load_plain_weight(
                gpu,
                shard,
                index,
                &format!("{p}.self_attn.o_proj.weight"),
                pt_d,
                pt_q,
                heavy_elem,
            )?;
            let attn_scale = load_f32_view(
                gpu,
                shard,
                index,
                &format!("{p}.self_attn_layer_scale.scale"),
            )?;
            let post_attn_ln = load_f32_view(
                gpu,
                shard,
                index,
                &format!("{p}.post_attention_layernorm.weight"),
            )?;
            let gate_up_proj = load_fused_plain_weight(
                gpu,
                shard,
                index,
                &[
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                ],
                2 * pt_inter,
                pt_d,
                heavy_elem,
            )?;
            let down_proj = load_plain_weight(
                gpu,
                shard,
                index,
                &format!("{p}.mlp.down_proj.weight"),
                pt_d,
                pt_inter,
                heavy_elem,
            )?;
            let mlp_scale =
                load_f32_view(gpu, shard, index, &format!("{p}.mlp_layer_scale.scale"))?;
            pt_layers.push(PreTransformerLayer {
                input_ln,
                qkv_proj,
                o_proj,
                attn_scale,
                post_attn_ln,
                gate_up_proj,
                down_proj,
                mlp_scale,
            });
        }
        let pt_norm = load_f32_view(gpu, shard, index, "decoder.pre_transformer.norm.weight")?;
        let pt_out_w = load_plain_weight(
            gpu,
            shard,
            index,
            "decoder.pre_transformer.output_proj.weight",
            lat,
            pt_d,
            heavy_elem,
        )?;
        let pt_out_b = load_f32_view(
            gpu,
            shard,
            index,
            "decoder.pre_transformer.output_proj.bias",
        )?;

        // 4. upsample stages (2x, 2x)
        let mut upsample_stages = Vec::with_capacity(dc.upsampling_ratios.len());
        for (i, &r) in dc.upsampling_ratios.iter().enumerate() {
            let p = format!("decoder.upsample.{i}");
            let tc_raw = load_f32_vec(shard, index, &format!("{p}.0.conv.weight"))?;
            let tc_poly = repack_conv_transpose1d_poly(&tc_raw, lat, lat, r, r);
            let tconv_w_poly = gpu.upload_f32_weights(heavy_elem, &tc_poly)?;
            let tconv_b = load_f32_view(gpu, shard, index, &format!("{p}.0.conv.bias"))?;

            let dw_w = load_f32_view(gpu, shard, index, &format!("{p}.1.dwconv.conv.weight"))?;
            let dw_b = load_f32_view(gpu, shard, index, &format!("{p}.1.dwconv.conv.bias"))?;
            let ln_w = load_f32_view(gpu, shard, index, &format!("{p}.1.norm.weight"))?;
            let ln_b = load_f32_view(gpu, shard, index, &format!("{p}.1.norm.bias"))?;
            let pw1_w = load_plain_weight(
                gpu,
                shard,
                index,
                &format!("{p}.1.pwconv1.weight"),
                4 * lat,
                lat,
                heavy_elem,
            )?;
            let pw1_b = load_f32_view(gpu, shard, index, &format!("{p}.1.pwconv1.bias"))?;
            let pw2_w = load_plain_weight(
                gpu,
                shard,
                index,
                &format!("{p}.1.pwconv2.weight"),
                lat,
                4 * lat,
                heavy_elem,
            )?;
            let pw2_b = load_f32_view(gpu, shard, index, &format!("{p}.1.pwconv2.bias"))?;
            let gamma = load_f32_view(gpu, shard, index, &format!("{p}.1.gamma"))?;

            upsample_stages.push(UpsampleStage {
                stride: r,
                tconv_w_poly,
                tconv_b,
                dw_w,
                dw_b,
                ln_w,
                ln_b,
                pw1_w,
                pw1_b,
                pw2_w,
                pw2_b,
                gamma,
            });
        }

        // 5. BigVGAN / SnakeBeta decoder
        let dec_dim = dc.decoder_dim; // 1536
        let d0_raw = load_f32_vec(shard, index, "decoder.decoder.0.conv.weight")?;
        let d0_koc = repack_conv1d_koc(&d0_raw, dec_dim, lat, 7);
        let dec0_w_koc = gpu.upload_f32_weights(heavy_elem, &d0_koc)?;
        let dec0_b = load_f32_view(gpu, shard, index, "decoder.decoder.0.conv.bias")?;

        let mut dec_blocks = Vec::with_capacity(dc.upsample_rates.len());
        let mut cur_c = dec_dim;
        let dilations = [1usize, 3, 9];
        for (idx, &rate) in dc.upsample_rates.iter().enumerate() {
            let next_c = cur_c / 2;
            let b = format!("decoder.decoder.{}.block", idx + 1);
            let act = load_snake(gpu, shard, index, &format!("{b}.0"))?;
            let tc_raw = load_f32_vec(shard, index, &format!("{b}.1.conv.weight"))?;
            let tc_poly = repack_conv_transpose1d_poly(&tc_raw, cur_c, next_c, 2 * rate, rate);
            let tconv_w_poly = gpu.upload_f32_weights(heavy_elem, &tc_poly)?;
            let tconv_b = load_f32_view(gpu, shard, index, &format!("{b}.1.conv.bias"))?;

            let mut res_units = Vec::with_capacity(3);
            for (u_idx, &dil) in dilations.iter().enumerate() {
                let u = u_idx + 2;
                let act1 = load_snake(gpu, shard, index, &format!("{b}.{u}.act1"))?;
                let c1_raw = load_f32_vec(shard, index, &format!("{b}.{u}.conv1.conv.weight"))?;
                let c1_koc = repack_conv1d_koc(&c1_raw, next_c, next_c, 7);
                let conv1_w_koc = gpu.upload_f32_weights(heavy_elem, &c1_koc)?;
                let conv1_b =
                    load_f32_view(gpu, shard, index, &format!("{b}.{u}.conv1.conv.bias"))?;

                let act2 = load_snake(gpu, shard, index, &format!("{b}.{u}.act2"))?;
                let c2_raw = load_f32_vec(shard, index, &format!("{b}.{u}.conv2.conv.weight"))?;
                let c2_koc = repack_conv1d_koc(&c2_raw, next_c, next_c, 1);
                let conv2_w_koc = gpu.upload_f32_weights(heavy_elem, &c2_koc)?;
                let conv2_b =
                    load_f32_view(gpu, shard, index, &format!("{b}.{u}.conv2.conv.bias"))?;

                res_units.push(ResidualUnit {
                    dilation: dil,
                    act1,
                    conv1_w_koc,
                    conv1_b,
                    act2,
                    conv2_w_koc,
                    conv2_b,
                });
            }

            dec_blocks.push(DecoderBlock {
                c_in: cur_c,
                c_out: next_c,
                rate,
                act,
                tconv_w_poly,
                tconv_b,
                res_units,
            });
            cur_c = next_c;
        }

        let dec5_act = load_snake(gpu, shard, index, "decoder.decoder.5")?;
        // Final conv weight [1, 96, 7] is already [96, 7] in memory! Always F32.
        let dec6_w = load_f32_view(gpu, shard, index, "decoder.decoder.6.conv.weight")?;
        let dec6_b = load_f32_view(gpu, shard, index, "decoder.decoder.6.conv.bias")?;

        Ok(VocoderDecoder {
            cfg: dc.clone(),
            precision,
            cb0,
            cb_rest,
            rvq_first_out_proj,
            rvq_rest_out_proj,
            pre_conv_w_koc,
            pre_conv_b,
            pt_in_w,
            pt_in_b,
            pt_layers,
            pt_norm,
            pt_out_w,
            pt_out_b,
            upsample_stages,
            dec0_w_koc,
            dec0_b,
            dec_blocks,
            dec5_act,
            dec6_w,
            dec6_b,
        })
    }

    /// Decodes a sequence of `T` codec frames (`[T, 16]`) to `T * 1,920` `f32` PCM samples at
    /// `24 kHz` in a single Metal command buffer.
    pub fn decode(&self, gpu: &Qwen3Gpu<B>, frames: &[[u32; 16]]) -> Result<Vec<f32>> {
        let trace = self.decode_inner(gpu, frames, false)?;
        Ok(trace.wav)
    }

    /// Decodes `frames` and also captures intermediate tensors (`dec_rvq_nlc`, `dec_pre_conv`,
    /// `dec_pre_transformer`, `dec_upsample`) for stage-by-stage oracle parity verification.
    pub fn decode_with_trace(
        &self,
        gpu: &Qwen3Gpu<B>,
        frames: &[[u32; 16]],
    ) -> Result<VocoderTrace> {
        self.decode_inner(gpu, frames, true)
    }

    /// Stateless left-context streaming decode: prepends up to `left_context_frames` prior frames
    /// from `all_frames[..start_frame]`, runs the full decoder on `[ctx_start .. start_frame + new_frames]`,
    /// and returns ONLY the trailing `new_frames * 1,920` samples.
    pub fn decode_chunk_left_context(
        &self,
        gpu: &Qwen3Gpu<B>,
        all_frames: &[[u32; 16]],
        start_frame: usize,
        new_frames: usize,
        left_context_frames: usize,
    ) -> Result<Vec<f32>> {
        if new_frames == 0 {
            return Ok(Vec::new());
        }
        let end_frame = start_frame + new_frames;
        if end_frame > all_frames.len() {
            return Err(Qwen3TtsError::InvalidInput(format!(
                "chunk range {start_frame}..{end_frame} out of bounds ({})",
                all_frames.len()
            )));
        }
        let ctx_start = start_frame.saturating_sub(left_context_frames);
        let ctx_frames = start_frame - ctx_start;
        let window = &all_frames[ctx_start..end_frame];
        let wav = self.decode(gpu, window)?;
        let skip = ctx_frames * SAMPLES_PER_FRAME;
        Ok(wav[skip..].to_vec())
    }

    fn decode_inner(
        &self,
        gpu: &Qwen3Gpu<B>,
        frames: &[[u32; 16]],
        capture_trace: bool,
    ) -> Result<VocoderTrace> {
        let t_frames = frames.len();
        if t_frames == 0 {
            return Ok(VocoderTrace {
                rvq_nlc: Vec::new(),
                pre_conv: Vec::new(),
                pre_transformer: Vec::new(),
                upsample: Vec::new(),
                wav: Vec::new(),
            });
        }

        let dc = &self.cfg;
        let cb_dim = dc.codebook_embed_dim(); // 256
        let vq_dim = dc.vector_quantization_hidden_dimension; // 512
        let lat = dc.latent_dim; // 1024
        let pt_d = dc.hidden_size; // 512
        let pt_inter = dc.intermediate_size; // 1024
        let pt_q = dc.num_attention_heads * dc.head_dim; // 1024
        let pt_kv = dc.num_key_value_heads * dc.head_dim; // 1024

        let mut flat_codes = Vec::with_capacity(t_frames * 16);
        for f in frames {
            flat_codes.extend_from_slice(f);
        }
        let codes_gpu = gpu.upload_scratch_u32(&flat_codes)?;

        let wav_len = t_frames * SAMPLES_PER_FRAME;
        let wav_out = gpu.alloc_scratch(Elem::F32, wav_len as u64)?;

        let tr_rvq = if capture_trace {
            Some(gpu.alloc_scratch(Elem::F32, (t_frames * vq_dim) as u64)?)
        } else {
            None
        };
        let tr_pre_conv = if capture_trace {
            Some(gpu.alloc_scratch(Elem::F32, (t_frames * lat) as u64)?)
        } else {
            None
        };
        let tr_pre_tf = if capture_trace {
            Some(gpu.alloc_scratch(Elem::F32, (t_frames * lat) as u64)?)
        } else {
            None
        };
        let tr_upsample = if capture_trace {
            Some(gpu.alloc_scratch(Elem::F32, (4 * t_frames * lat) as u64)?)
        } else {
            None
        };

        let mut batch = gpu.backend.begin();

        // 1. SplitRVQ
        let sem = gpu.scratch(&mut batch, Elem::F32, (t_frames * cb_dim) as u64)?;
        let ac = gpu.scratch(&mut batch, Elem::F32, (t_frames * cb_dim) as u64)?;
        gpu.rvq_lookup_sum(
            &mut batch,
            &codes_gpu,
            &self.cb0,
            &self.cb_rest,
            dc.codebook_size,
            cb_dim,
            t_frames,
            &sem,
            &ac,
        )?;
        let sem_512 = gpu.scratch(&mut batch, Elem::F32, (t_frames * vq_dim) as u64)?;
        let ac_512 = gpu.scratch(&mut batch, Elem::F32, (t_frames * vq_dim) as u64)?;
        gpu.ops.matmul(
            &mut batch,
            &self.rvq_first_out_proj,
            &sem,
            t_frames as u32,
            &sem_512,
        )?;
        gpu.ops.matmul(
            &mut batch,
            &self.rvq_rest_out_proj,
            &ac,
            t_frames as u32,
            &ac_512,
        )?;
        let rvq_tc = gpu.scratch(&mut batch, Elem::F32, (t_frames * vq_dim) as u64)?;
        gpu.ops.add(&mut batch, &sem_512, &ac_512, &rvq_tc)?;
        if let Some(ref dst) = tr_rvq {
            gpu.ops.copy(&mut batch, &rvq_tc, dst)?;
        }

        // Transpose [T, 512] -> [512, T] for pre_conv
        let rvq_ct = gpu.scratch(&mut batch, Elem::F32, (vq_dim * t_frames) as u64)?;
        gpu.transpose_2d(&mut batch, &rvq_tc, t_frames, vq_dim, &rvq_ct)?;

        // 2. pre_conv: CausalConv1d(512 -> 1024, k=3, left_pad=2)
        let pre_conv_ct = gpu.scratch(&mut batch, Elem::F32, (lat * t_frames) as u64)?;
        gpu.conv1d_koc(
            &mut batch,
            &rvq_ct,
            &self.pre_conv_w_koc,
            Some(&self.pre_conv_b),
            None,
            vq_dim,
            lat,
            t_frames,
            t_frames,
            3,
            1,
            1,
            2,
            &pre_conv_ct,
        )?;
        // Transpose [1024, T] -> [T, 1024] for pre_transformer
        let pre_conv_tc = gpu.scratch(&mut batch, Elem::F32, (t_frames * lat) as u64)?;
        gpu.transpose_2d(&mut batch, &pre_conv_ct, lat, t_frames, &pre_conv_tc)?;
        if let Some(ref dst) = tr_pre_conv {
            gpu.ops.copy(&mut batch, &pre_conv_tc, dst)?;
        }

        // 3. pre_transformer (8L sliding-window=72, d=512, 16H*64=1024, RoPE theta=10000, eps=1e-5, LayerScale)
        let pt_in_lin = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_d) as u64)?;
        let pt_x = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_d) as u64)?;
        gpu.ops.matmul(
            &mut batch,
            &self.pt_in_w,
            &pre_conv_tc,
            t_frames as u32,
            &pt_in_lin,
        )?;
        gpu.add_bias(&mut batch, &pt_in_lin, &self.pt_in_b, t_frames, pt_d, &pt_x)?;

        let pt_norm_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_d) as u64)?;
        let pt_qkv_buf = gpu.scratch(
            &mut batch,
            Elem::F32,
            (t_frames * (pt_q + 2 * pt_kv)) as u64,
        )?;
        let pt_q_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_q) as u64)?;
        let pt_k_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_kv) as u64)?;
        let pt_v_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_kv) as u64)?;
        let pt_attn_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_q) as u64)?;
        let pt_o_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_d) as u64)?;
        let pt_res_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_d) as u64)?;
        let pt_gu_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * 2 * pt_inter) as u64)?;
        let pt_sw_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_inter) as u64)?;
        let pt_dn_buf = gpu.scratch(&mut batch, Elem::F32, (t_frames * pt_d) as u64)?;

        for layer in &self.pt_layers {
            gpu.add_rms_norm(
                &mut batch,
                &pt_x,
                None,
                &layer.input_ln,
                t_frames as u32,
                pt_d as u32,
                dc.rms_norm_eps,
                None,
                &pt_norm_buf,
            )?;
            gpu.ops.matmul(
                &mut batch,
                &layer.qkv_proj,
                &pt_norm_buf,
                t_frames as u32,
                &pt_qkv_buf,
            )?;
            gpu.qk_norm_rope_kv(
                &mut batch,
                &pt_qkv_buf,
                None,
                None,
                0,
                t_frames as u32,
                dc.num_attention_heads as u32,
                dc.num_key_value_heads as u32,
                dc.head_dim as u32,
                dc.rms_norm_eps,
                dc.rope_theta,
                t_frames as u32,
                &pt_q_buf,
                &pt_k_buf,
                &pt_v_buf,
            )?;
            gpu.causal_gqa_attn(
                &mut batch,
                &pt_q_buf,
                &pt_k_buf,
                &pt_v_buf,
                0,
                t_frames as u32,
                dc.num_attention_heads as u32,
                dc.num_key_value_heads as u32,
                dc.head_dim as u32,
                t_frames as u32,
                dc.sliding_window as u32,
                &pt_attn_buf,
            )?;
            gpu.ops.matmul(
                &mut batch,
                &layer.o_proj,
                &pt_attn_buf,
                t_frames as u32,
                &pt_o_buf,
            )?;
            gpu.layerscale_add(
                &mut batch,
                &pt_x,
                &pt_o_buf,
                &layer.attn_scale,
                t_frames,
                pt_d,
                &pt_res_buf,
            )?;

            gpu.add_rms_norm(
                &mut batch,
                &pt_res_buf,
                None,
                &layer.post_attn_ln,
                t_frames as u32,
                pt_d as u32,
                dc.rms_norm_eps,
                None,
                &pt_norm_buf,
            )?;
            gpu.ops.matmul(
                &mut batch,
                &layer.gate_up_proj,
                &pt_norm_buf,
                t_frames as u32,
                &pt_gu_buf,
            )?;
            gpu.swiglu(
                &mut batch,
                &pt_gu_buf,
                t_frames as u32,
                pt_inter as u32,
                &pt_sw_buf,
            )?;
            gpu.ops.matmul(
                &mut batch,
                &layer.down_proj,
                &pt_sw_buf,
                t_frames as u32,
                &pt_dn_buf,
            )?;
            gpu.layerscale_add(
                &mut batch,
                &pt_res_buf,
                &pt_dn_buf,
                &layer.mlp_scale,
                t_frames,
                pt_d,
                &pt_x,
            )?;
        }

        gpu.add_rms_norm(
            &mut batch,
            &pt_x,
            None,
            &self.pt_norm,
            t_frames as u32,
            pt_d as u32,
            dc.rms_norm_eps,
            None,
            &pt_norm_buf,
        )?;
        let pt_out_lin = gpu.scratch(&mut batch, Elem::F32, (t_frames * lat) as u64)?;
        let pt_out_tc = gpu.scratch(&mut batch, Elem::F32, (t_frames * lat) as u64)?;
        gpu.ops.matmul(
            &mut batch,
            &self.pt_out_w,
            &pt_norm_buf,
            t_frames as u32,
            &pt_out_lin,
        )?;
        gpu.add_bias(
            &mut batch,
            &pt_out_lin,
            &self.pt_out_b,
            t_frames,
            lat,
            &pt_out_tc,
        )?;
        if let Some(ref dst) = tr_pre_tf {
            gpu.ops.copy(&mut batch, &pt_out_tc, dst)?;
        }

        // Transpose [T, 1024] -> [1024, T] for upsample
        let mut cur_ct = gpu.scratch(&mut batch, Elem::F32, (lat * t_frames) as u64)?;
        gpu.transpose_2d(&mut batch, &pt_out_tc, t_frames, lat, &cur_ct)?;
        let mut cur_t = t_frames;

        // 4. upsample stages (2x ConvTranspose1d + ConvNeXtBlock)
        for stage in &self.upsample_stages {
            let next_t = cur_t * stage.stride;
            let up_ct = gpu.scratch(&mut batch, Elem::F32, (lat * next_t) as u64)?;
            gpu.conv_transpose1d_poly(
                &mut batch,
                &cur_ct,
                &stage.tconv_w_poly,
                Some(&stage.tconv_b),
                lat,
                lat,
                cur_t,
                stage.stride,
                1,
                &up_ct,
            )?;
            cur_t = next_t;

            // ConvNeXtBlock: dwconv(CT->TC) -> LN(1e-6) -> pw1+bias+GELU -> pw2 -> +gamma*res (TC->CT)
            let dw_tc = gpu.scratch(&mut batch, Elem::F32, (cur_t * lat) as u64)?;
            gpu.conv1d_dw_to_tc(
                &mut batch,
                &up_ct,
                &stage.dw_w,
                &stage.dw_b,
                lat,
                cur_t,
                7,
                &dw_tc,
            )?;
            let ln_tc = gpu.scratch(&mut batch, Elem::F32, (cur_t * lat) as u64)?;
            gpu.ops.layer_norm(
                &mut batch,
                &dw_tc,
                cur_t as u32,
                lat as u32,
                &stage.ln_w,
                &stage.ln_b,
                1e-6,
                &ln_tc,
            )?;
            let pw1_lin = gpu.scratch(&mut batch, Elem::F32, (cur_t * 4 * lat) as u64)?;
            let pw1_act = gpu.scratch(&mut batch, Elem::F32, (cur_t * 4 * lat) as u64)?;
            gpu.ops
                .matmul(&mut batch, &stage.pw1_w, &ln_tc, cur_t as u32, &pw1_lin)?;
            gpu.add_bias_gelu(&mut batch, &pw1_lin, &stage.pw1_b, cur_t, 4 * lat, &pw1_act)?;
            let pw2_tc = gpu.scratch(&mut batch, Elem::F32, (cur_t * lat) as u64)?;
            gpu.ops
                .matmul(&mut batch, &stage.pw2_w, &pw1_act, cur_t as u32, &pw2_tc)?;

            let next_ct = gpu.scratch(&mut batch, Elem::F32, (lat * cur_t) as u64)?;
            gpu.convnext_post_ct(
                &mut batch,
                &up_ct,
                &pw2_tc,
                &stage.pw2_b,
                &stage.gamma,
                lat,
                cur_t,
                &next_ct,
            )?;
            cur_ct = next_ct;
        }

        if let Some(ref dst) = tr_upsample {
            gpu.transpose_2d(&mut batch, &cur_ct, lat, cur_t, dst)?;
        }

        // 5. BigVGAN / SnakeBeta decoder
        let dec_dim = dc.decoder_dim; // 1536
        let mut x = gpu.scratch(&mut batch, Elem::F32, (dec_dim * cur_t) as u64)?;
        gpu.conv1d_koc(
            &mut batch,
            &cur_ct,
            &self.dec0_w_koc,
            Some(&self.dec0_b),
            None,
            lat,
            dec_dim,
            cur_t,
            cur_t,
            7,
            1,
            1,
            6,
            &x,
        )?;

        for block in &self.dec_blocks {
            let act_out = gpu.scratch(&mut batch, Elem::F32, (block.c_in * cur_t) as u64)?;
            gpu.snake_beta(
                &mut batch,
                &x,
                &block.act.alpha,
                &block.act.beta,
                block.c_in,
                cur_t,
                &act_out,
            )?;

            let next_t = cur_t * block.rate;
            let mut y = gpu.scratch(&mut batch, Elem::F32, (block.c_out * next_t) as u64)?;
            gpu.conv_transpose1d_poly(
                &mut batch,
                &act_out,
                &block.tconv_w_poly,
                Some(&block.tconv_b),
                block.c_in,
                block.c_out,
                cur_t,
                block.rate,
                2,
                &y,
            )?;
            cur_t = next_t;

            let tmp_a = gpu.scratch(&mut batch, Elem::F32, (block.c_out * cur_t) as u64)?;
            let tmp_b = gpu.scratch(&mut batch, Elem::F32, (block.c_out * cur_t) as u64)?;
            let mut y_alt = gpu.scratch(&mut batch, Elem::F32, (block.c_out * cur_t) as u64)?;

            for unit in &block.res_units {
                gpu.snake_beta(
                    &mut batch,
                    &y,
                    &unit.act1.alpha,
                    &unit.act1.beta,
                    block.c_out,
                    cur_t,
                    &tmp_a,
                )?;
                gpu.conv1d_koc(
                    &mut batch,
                    &tmp_a,
                    &unit.conv1_w_koc,
                    Some(&unit.conv1_b),
                    None,
                    block.c_out,
                    block.c_out,
                    cur_t,
                    cur_t,
                    7,
                    1,
                    unit.dilation,
                    6 * unit.dilation,
                    &tmp_b,
                )?;
                gpu.snake_beta(
                    &mut batch,
                    &tmp_b,
                    &unit.act2.alpha,
                    &unit.act2.beta,
                    block.c_out,
                    cur_t,
                    &tmp_a,
                )?;
                gpu.conv1d_koc(
                    &mut batch,
                    &tmp_a,
                    &unit.conv2_w_koc,
                    Some(&unit.conv2_b),
                    Some(&y),
                    block.c_out,
                    block.c_out,
                    cur_t,
                    cur_t,
                    1,
                    1,
                    1,
                    0,
                    &y_alt,
                )?;
                std::mem::swap(&mut y, &mut y_alt);
            }
            x = y;
        }

        let final_c = self.dec_blocks.last().map_or(96, |b| b.c_out);
        let final_act = gpu.scratch(&mut batch, Elem::F32, (final_c * cur_t) as u64)?;
        gpu.snake_beta(
            &mut batch,
            &x,
            &self.dec5_act.alpha,
            &self.dec5_act.beta,
            final_c,
            cur_t,
            &final_act,
        )?;
        gpu.conv1d_final_clip(
            &mut batch,
            &final_act,
            &self.dec6_w,
            &self.dec6_b,
            final_c,
            cur_t,
            7,
            &wav_out,
        )?;

        let ticket = gpu.backend.commit(batch);
        gpu.backend.wait(ticket)?;

        let wav = gpu.read_f32(&wav_out)?;
        let rvq_nlc = match tr_rvq {
            Some(v) => gpu.read_f32(&v)?,
            None => Vec::new(),
        };
        let pre_conv = match tr_pre_conv {
            Some(v) => gpu.read_f32(&v)?,
            None => Vec::new(),
        };
        let pre_transformer = match tr_pre_tf {
            Some(v) => gpu.read_f32(&v)?,
            None => Vec::new(),
        };
        let upsample = match tr_upsample {
            Some(v) => gpu.read_f32(&v)?,
            None => Vec::new(),
        };

        Ok(VocoderTrace {
            rvq_nlc,
            pre_conv,
            pre_transformer,
            upsample,
            wav,
        })
    }
}
