//! `2L` LSTM (`640`) TDT prediction network, Joint (`1030`), greedy TDT decoder, SentencePiece
//! text reconstruction, and end-to-end [`ParakeetTdtEngine`].

use std::path::Path;
use std::sync::Arc;

use audio_dsp::lstm::LstmStateCpu;
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, PipeCache, ScratchPool, View};
use half::{bf16, f16};
use ops::{Ops, PlainWeight};
use safetensors_mmap::{Dtype, Pack, TensorId};

use crate::admit::{AdmitReport, admit_pack, fold_batch_norm_1d};
use crate::bill::{ParakeetBill, ParakeetBillParams, compute_bill};
use crate::config::{DEFAULT_LAYER_NORM_EPS, ParakeetConfig};
use crate::conformer::{
    ConformerLayerWeights, ConformerScratch, conformer_layer_metal, rel_pos_encoding,
};
use crate::error::{ConformerError, Result};
use crate::mel::{MelFeatures, ParakeetMelExtractor};
use crate::subsampling::{SubsamplingWeights, launch_bias_add, subsampling_metal};

/// Single decoded token with start timestamp and TDT duration in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptToken {
    pub id: usize,
    pub text: String,
    pub start_sec: f64,
    pub duration_sec: f64,
}

/// Transcription result returned by [`ParakeetTdtEngine::transcribe_16k`].
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptResult {
    pub text: String,
    pub token_ids: Vec<usize>,
    pub timestamps_sec: Vec<f64>,
    pub tokens: Vec<TranscriptToken>,
    pub enc_frames: usize,
}

/// One LSTM layer's host weights (`i, f, g, o` gate order, BF16 raw bits for compact cache-friendly decode).
#[derive(Clone, Debug)]
pub struct LstmLayerHost {
    pub hidden_size: usize,
    /// `[4 * H, H]` BF16 bits
    pub w_ih_bf16: Vec<u16>,
    /// `[4 * H, H]` BF16 bits
    pub w_hh_bf16: Vec<u16>,
    /// `[4 * H]`
    pub bias: Vec<f32>,
}

impl LstmLayerHost {
    /// Builds an LSTM layer from `f32` weights (rounded to BF16).
    pub fn from_f32(hidden_size: usize, w_ih: &[f32], w_hh: &[f32], bias: Vec<f32>) -> Self {
        LstmLayerHost {
            hidden_size,
            w_ih_bf16: w_ih.iter().map(|&v| bf16::from_f32(v).to_bits()).collect(),
            w_hh_bf16: w_hh.iter().map(|&v| bf16::from_f32(v).to_bits()).collect(),
            bias,
        }
    }
}

/// Host weights for the TDT `2L` LSTM prediction network (`decoder.prediction.*`).
#[derive(Clone, Debug)]
pub struct TdtPredictorWeights {
    pub vocab_plus_blank: usize,
    pub pred_hidden: usize,
    /// `[vocab_size + 1, pred_hidden]` (row `blank_id` is never read; blank maps to all zeros).
    pub embed: Vec<f32>,
    pub lstm_layers: Vec<LstmLayerHost>,
}

/// Host weights for the TDT Joint head (`joint.pred.*` and `joint.joint_net.2.*`).
#[derive(Clone, Debug)]
pub struct TdtJointHostWeights {
    pub joint_hidden: usize,
    pub pred_hidden: usize,
    pub joint_out: usize,
    /// `[joint_hidden, pred_hidden]` BF16 bits
    pub pred_w_bf16: Vec<u16>,
    /// `[joint_hidden]`
    pub pred_b: Vec<f32>,
    /// `[joint_out, joint_hidden]` BF16 bits
    pub out_w_bf16: Vec<u16>,
    /// `[joint_out]`
    pub out_b: Vec<f32>,
}

impl TdtJointHostWeights {
    /// Builds joint host weights from `f32` slices (matrices rounded to BF16).
    pub fn from_f32(
        joint_hidden: usize,
        pred_hidden: usize,
        joint_out: usize,
        pred_w: &[f32],
        pred_b: Vec<f32>,
        out_w: &[f32],
        out_b: Vec<f32>,
    ) -> Self {
        TdtJointHostWeights {
            joint_hidden,
            pred_hidden,
            joint_out,
            pred_w_bf16: pred_w
                .iter()
                .map(|&v| bf16::from_f32(v).to_bits())
                .collect(),
            pred_b,
            out_w_bf16: out_w.iter().map(|&v| bf16::from_f32(v).to_bits()).collect(),
            out_b,
        }
    }
}

/// Device weights for `joint.enc` (`[joint_hidden, d_model]` + bias `[joint_hidden]`).
pub struct JointEncDevice<B: Backend> {
    pub weight: PlainWeight<B>,
    pub bias: View<B>,
    pub joint_hidden: u32,
}

#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn dot_f32_bf16_unrolled(a: &[f32], b: &[u16]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        s0 += x[0] * bf16_bits_to_f32(y[0]);
        s1 += x[1] * bf16_bits_to_f32(y[1]);
        s2 += x[2] * bf16_bits_to_f32(y[2]);
        s3 += x[3] * bf16_bits_to_f32(y[3]);
    }
    let mut tail = 0.0_f32;
    for (&x, &y) in ar.iter().zip(br.iter()) {
        tail += x * bf16_bits_to_f32(y);
    }
    (s0 + s1) + (s2 + s3) + tail
}

fn linear_bias_into(x: &[f32], w: &[u16], b: &[f32], out: &mut [f32]) {
    let in_dim = x.len();
    let out_dim = out.len();
    debug_assert_eq!(w.len(), out_dim * in_dim);
    debug_assert_eq!(b.len(), out_dim);
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        out[o] = b[o] + dot_f32_bf16_unrolled(x, row);
    }
}

#[inline]
fn safe_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn safe_tanh(x: f32) -> f32 {
    if x >= 20.0 {
        1.0
    } else if x <= -20.0 {
        -1.0
    } else {
        x.tanh()
    }
}

fn lstm_layer_step_fast(
    layer: &LstmLayerHost,
    x: &[f32],
    state: &mut LstmStateCpu,
    gates: &mut [f32],
) {
    let h_dim = layer.hidden_size;
    let gates_dim = 4 * h_dim;
    debug_assert_eq!(gates.len(), gates_dim);
    for (k, g_slot) in gates.iter_mut().enumerate() {
        let wx_row = &layer.w_ih_bf16[k * h_dim..(k + 1) * h_dim];
        let wh_row = &layer.w_hh_bf16[k * h_dim..(k + 1) * h_dim];
        *g_slot = layer.bias[k]
            + dot_f32_bf16_unrolled(x, wx_row)
            + dot_f32_bf16_unrolled(&state.h, wh_row);
    }
    for j in 0..h_dim {
        let i_g = safe_sigmoid(gates[j]);
        let f_g = safe_sigmoid(gates[h_dim + j]);
        let g_g = safe_tanh(gates[2 * h_dim + j]);
        let o_g = safe_sigmoid(gates[3 * h_dim + j]);
        let c_new = f_g * state.c[j] + i_g * g_g;
        state.c[j] = c_new;
        state.h[j] = o_g * safe_tanh(c_new);
    }
}

fn argmax_slice(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Decodes a sequence of SentencePiece token IDs into normalized UTF-8 text.
///
/// Replaces `"▁"` (`\u{2581}`) with `" "`, skips `<|...|>`, `<unk>`, `<pad>`, collapses
/// whitespace, and trims leading/trailing spaces.
pub fn decode_tokens_to_text(token_ids: &[usize], vocab: &[String]) -> String {
    let mut raw = String::new();
    for &id in token_ids {
        let Some(piece) = vocab.get(id) else {
            continue;
        };
        if is_special_piece(piece) {
            continue;
        }
        raw.push_str(&piece.replace('▁', " "));
    }
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_special_piece(piece: &str) -> bool {
    piece == "<unk>"
        || piece == "<pad>"
        || (piece.starts_with("<|") && piece.ends_with("|>") && piece.len() >= 4)
}

fn piece_display(vocab: &[String], id: usize) -> String {
    match vocab.get(id) {
        Some(p) if !is_special_piece(p) => p.replace('▁', " "),
        _ => String::new(),
    }
}

/// Runs one predictor step `(token_id, states) -> (dec_out, next_states)`.
///
/// Crucially, when `token_id == blank_id`, the input embedding is replaced with **all zeros**
/// rather than reading row `blank_id` of `embed`.
pub fn predictor_step(
    pred: &TdtPredictorWeights,
    token_id: usize,
    blank_id: usize,
    states: &[LstmStateCpu],
) -> Result<(Vec<f32>, Vec<LstmStateCpu>)> {
    let ph = pred.pred_hidden;
    let embed_vec: Vec<f32> = if token_id == blank_id {
        vec![0.0_f32; ph]
    } else {
        if token_id >= pred.vocab_plus_blank {
            return Err(ConformerError::Shape(format!(
                "token_id {token_id} out of range {}",
                pred.vocab_plus_blank
            )));
        }
        pred.embed[token_id * ph..(token_id + 1) * ph].to_vec()
    };

    let mut next_states = states.to_vec();
    let mut gates = vec![0.0_f32; 4 * ph];
    let mut cur_x = embed_vec;
    for (l, layer) in pred.lstm_layers.iter().enumerate() {
        lstm_layer_step_fast(layer, &cur_x, &mut next_states[l], &mut gates);
        cur_x.copy_from_slice(&next_states[l].h);
    }
    Ok((cur_x, next_states))
}

/// Greedy TDT decoding loop over pre-projected encoder outputs `enc_proj [t_enc, joint_hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn tdt_greedy_decode(
    enc_proj: &[f32],
    t_enc: usize,
    pred: &TdtPredictorWeights,
    joint: &TdtJointHostWeights,
    vocab: &[String],
    blank_id: usize,
    durations: &[usize],
    max_symbols: usize,
    frame_sec: f64,
) -> Result<TranscriptResult> {
    let jh = joint.joint_hidden;
    if enc_proj.len() != t_enc * jh {
        return Err(ConformerError::Shape(format!(
            "enc_proj len {} != t_enc({t_enc}) * joint_hidden({jh})",
            enc_proj.len()
        )));
    }
    if durations.is_empty() || joint.joint_out != blank_id + 1 + durations.len() {
        return Err(ConformerError::Shape(format!(
            "joint_out ({}) != blank_id+1 ({}) + durations ({})",
            joint.joint_out,
            blank_id + 1,
            durations.len()
        )));
    }

    let mut lstm_states: Vec<LstmStateCpu> = pred
        .lstm_layers
        .iter()
        .map(|l| LstmStateCpu::zeros(l.hidden_size))
        .collect();
    let mut last_token = blank_id;
    let mut cached_pred: Option<(Vec<f32>, Vec<LstmStateCpu>)> = None;

    let mut tokens = Vec::new();
    let mut token_ids = Vec::new();
    let mut timestamps_sec = Vec::new();
    let mut h_buf = vec![0.0_f32; jh];
    let mut logits = vec![0.0_f32; joint.joint_out];

    let mut time = 0usize;
    let mut new_symbols = 0usize;

    while time < t_enc {
        if cached_pred.is_none() {
            let (dec_out, next_states) = predictor_step(pred, last_token, blank_id, &lstm_states)?;
            let mut pred_proj = vec![0.0_f32; jh];
            linear_bias_into(&dec_out, &joint.pred_w_bf16, &joint.pred_b, &mut pred_proj);
            cached_pred = Some((pred_proj, next_states));
        }

        let (pred_proj, _) = cached_pred.as_ref().expect("cached");
        let enc_t = &enc_proj[time * jh..(time + 1) * jh];
        for j in 0..jh {
            let s = enc_t[j] + pred_proj[j];
            h_buf[j] = if s > 0.0 { s } else { 0.0 };
        }
        linear_bias_into(&h_buf, &joint.out_w_bf16, &joint.out_b, &mut logits);
        let pred_token = argmax_slice(&logits[..=blank_id]);
        let dur_idx = argmax_slice(&logits[blank_id + 1..]);
        let dur = durations[dur_idx];

        if pred_token != blank_id {
            let start_sec = (time as f64) * frame_sec;
            let duration_sec = (dur as f64) * frame_sec;
            tokens.push(TranscriptToken {
                id: pred_token,
                text: piece_display(vocab, pred_token),
                start_sec,
                duration_sec,
            });
            token_ids.push(pred_token);
            timestamps_sec.push(start_sec);

            let (_, next_states) = cached_pred.take().expect("commit states");
            lstm_states = next_states;
            last_token = pred_token;
        }

        time += dur;
        new_symbols += 1;
        if dur != 0 {
            new_symbols = 0;
        } else if new_symbols >= max_symbols {
            time += 1;
            new_symbols = 0;
        }
    }

    let text = decode_tokens_to_text(&token_ids, vocab);
    Ok(TranscriptResult {
        text,
        token_ids,
        timestamps_sec,
        tokens,
        enc_frames: t_enc,
    })
}

// ---------------------------------------------------------------------------
// Weight streaming helpers (disk F32 -> BF16 Metal buffers without full F32 RAM copy)
// ---------------------------------------------------------------------------

fn read_tensor_f32(pack: &Pack, id: TensorId) -> Result<Vec<f32>> {
    let entry = pack.entry(id);
    let raw = pack.bytes(id);
    match entry.dtype {
        Some(Dtype::F32) => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        Some(Dtype::BF16) => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        Some(Dtype::F16) => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()),
        _ => Err(ConformerError::Rejected(format!(
            "unsupported dtype `{}` for `{}`",
            entry.dtype_raw, entry.name
        ))),
    }
}

/// Reads a tensor directly into host BF16 raw `u16` bits (compact cache-friendly storage).
fn read_tensor_bf16_bits(pack: &Pack, id: TensorId) -> Result<Vec<u16>> {
    let entry = pack.entry(id);
    let raw = pack.bytes(id);
    match entry.dtype {
        Some(Dtype::F32) => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| bf16::from_f32(f32::from_le_bytes(*c)).to_bits())
            .collect()),
        Some(Dtype::BF16) => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()),
        Some(Dtype::F16) => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_f32(f16::from_le_bytes(*c).to_f32()).to_bits())
            .collect()),
        _ => Err(ConformerError::Rejected(format!(
            "unsupported dtype `{}` for `{}`",
            entry.dtype_raw, entry.name
        ))),
    }
}

/// Reads a tensor rounded through BF16 into host `Vec<f32>` (for small 1D biases/embeddings).
fn read_tensor_bf16_rounded_f32(pack: &Pack, id: TensorId) -> Result<Vec<f32>> {
    let entry = pack.entry(id);
    let raw = pack.bytes(id);
    match entry.dtype {
        Some(Dtype::F32) => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| bf16::from_f32(f32::from_le_bytes(*c)).to_f32())
            .collect()),
        Some(Dtype::BF16) => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        Some(Dtype::F16) => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_f32(f16::from_le_bytes(*c).to_f32()).to_f32())
            .collect()),
        _ => Err(ConformerError::Rejected(format!(
            "unsupported dtype `{}` for `{}`",
            entry.dtype_raw, entry.name
        ))),
    }
}

/// Streams a safetensors payload directly into a `BufKind::Weights` BF16 Metal buffer.
fn upload_pack_tensor_bf16<B: Backend>(pack: &Pack, id: TensorId, device: &B) -> Result<View<B>> {
    let entry = pack.entry(id);
    let elems = entry
        .elements()
        .ok_or_else(|| ConformerError::Shape(format!("element overflow in `{}`", entry.name)))?;
    let raw = pack.bytes(id);
    let bf16_bytes: Vec<u8> = match entry.dtype {
        Some(Dtype::BF16) => raw.to_vec(),
        Some(Dtype::F32) => {
            let mut out = Vec::with_capacity((elems as usize) * 2);
            for chunk in raw.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*chunk);
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        }
        Some(Dtype::F16) => {
            let mut out = Vec::with_capacity((elems as usize) * 2);
            for chunk in raw.as_chunks::<2>().0 {
                let v = f16::from_le_bytes(*chunk).to_f32();
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        }
        _ => {
            return Err(ConformerError::Rejected(format!(
                "unsupported dtype `{}` for `{}`",
                entry.dtype_raw, entry.name
            )));
        }
    };
    let buf = device.alloc(bf16_bytes.len() as u64, BufKind::Weights)?;
    device.write(&buf, 0, &bf16_bytes)?;
    Ok(View::new(buf, Elem::BF16, elems))
}

fn upload_f32_as_bf16<B: Backend>(vals: &[f32], device: &B) -> Result<View<B>> {
    let bytes = host::encode_f32(Elem::BF16, vals);
    let buf = device.alloc(bytes.len() as u64, BufKind::Weights)?;
    device.write(&buf, 0, &bytes)?;
    Ok(View::new(buf, Elem::BF16, vals.len() as u64))
}

fn plain_weight<B: Backend>(w: View<B>, out_features: usize, in_features: usize) -> PlainWeight<B> {
    PlainWeight {
        w,
        groups: 1,
        out_features: out_features as u32,
        in_features: in_features as u32,
    }
}

/// Complete Parakeet-TDT-0.6B-v2 BF16 ASR engine (Metal FastConformer encoder + 2L LSTM TDT decoder).
pub struct ParakeetTdtEngine<B: Backend> {
    config: ParakeetConfig,
    admit: AdmitReport,
    bill: ParakeetBill,
    mel_extractor: ParakeetMelExtractor,
    ops: Ops<B>,
    pipes: PipeCache<B>,
    subsampling: SubsamplingWeights<B>,
    layers: Vec<ConformerLayerWeights<B>>,
    joint_enc: JointEncDevice<B>,
    predictor: TdtPredictorWeights,
    joint_host: TdtJointHostWeights,
}

struct EncoderRun {
    enc_out: Option<Vec<f32>>,
    joint_enc: Option<Vec<f32>>,
    t_enc: usize,
}

impl<B: Backend> ParakeetTdtEngine<B> {
    /// Streams a Parakeet-TDT-0.6B-v2 snapshot directly into BF16 Metal weight buffers,
    /// folding every layer's `conv.batch_norm` into `depthwise_conv` at load time.
    pub fn load_bf16(dir: &Path, device: Arc<B>) -> Result<Self> {
        let config = ParakeetConfig::from_dir(dir)?;
        let pack = Pack::open(dir)?;
        let admit = admit_pack(&config, &pack)?;
        admit.require_admitted()?;
        let bill = compute_bill(&admit, &pack, ParakeetBillParams::default());
        let mel_extractor = ParakeetMelExtractor::from_config(&config.preprocessor)?;

        let id_of = |name: &str| -> Result<TensorId> {
            admit
                .by_name
                .get(name)
                .copied()
                .ok_or_else(|| ConformerError::Rejected(format!("missing tensor `{name}`")))
        };
        let load_bf16_view = |name: &str| -> Result<View<B>> {
            let id = id_of(name)?;
            upload_pack_tensor_bf16(&pack, id, device.as_ref())
        };

        let c_sub = config.encoder.subsampling_conv_channels;
        let out_in = config.encoder.subsampling_out_in_features();
        let d = config.encoder.d_model;
        let ff = config.encoder.ff_dim();
        let k = config.encoder.conv_kernel_size;

        // 1. Subsampling weights
        let subsampling = SubsamplingWeights {
            c_sub: c_sub as u32,
            feat_in: config.encoder.feat_in as u32,
            d_model: d as u32,
            conv0_w: load_bf16_view("encoder.pre_encode.conv.0.weight")?,
            conv0_b: load_bf16_view("encoder.pre_encode.conv.0.bias")?,
            conv2_w: load_bf16_view("encoder.pre_encode.conv.2.weight")?,
            conv2_b: load_bf16_view("encoder.pre_encode.conv.2.bias")?,
            conv3_w: plain_weight(
                load_bf16_view("encoder.pre_encode.conv.3.weight")?,
                c_sub,
                c_sub,
            ),
            conv3_b: load_bf16_view("encoder.pre_encode.conv.3.bias")?,
            conv5_w: load_bf16_view("encoder.pre_encode.conv.5.weight")?,
            conv5_b: load_bf16_view("encoder.pre_encode.conv.5.bias")?,
            conv6_w: plain_weight(
                load_bf16_view("encoder.pre_encode.conv.6.weight")?,
                c_sub,
                c_sub,
            ),
            conv6_b: load_bf16_view("encoder.pre_encode.conv.6.bias")?,
            out_w: plain_weight(load_bf16_view("encoder.pre_encode.out.weight")?, d, out_in),
            out_b: load_bf16_view("encoder.pre_encode.out.bias")?,
        };

        // 2. 24L FastConformer weights (streaming tensor-by-tensor to BF16 + folding BatchNorm)
        let mut layers = Vec::with_capacity(config.encoder.n_layers);
        for l in 0..config.encoder.n_layers {
            let p = format!("encoder.layers.{l}");

            let dw_raw =
                read_tensor_f32(&pack, id_of(&format!("{p}.conv.depthwise_conv.weight"))?)?;
            let bn_w = read_tensor_f32(&pack, id_of(&format!("{p}.conv.batch_norm.weight"))?)?;
            let bn_b = read_tensor_f32(&pack, id_of(&format!("{p}.conv.batch_norm.bias"))?)?;
            let bn_mean =
                read_tensor_f32(&pack, id_of(&format!("{p}.conv.batch_norm.running_mean"))?)?;
            let bn_var =
                read_tensor_f32(&pack, id_of(&format!("{p}.conv.batch_norm.running_var"))?)?;
            let (dw_folded_w, dw_folded_b) = fold_batch_norm_1d(
                &dw_raw,
                d,
                k,
                &bn_w,
                &bn_b,
                &bn_mean,
                &bn_var,
                DEFAULT_LAYER_NORM_EPS,
            )?;

            layers.push(ConformerLayerWeights {
                norm_ff1_w: load_bf16_view(&format!("{p}.norm_feed_forward1.weight"))?,
                norm_ff1_b: load_bf16_view(&format!("{p}.norm_feed_forward1.bias"))?,
                ff1_l1: plain_weight(
                    load_bf16_view(&format!("{p}.feed_forward1.linear1.weight"))?,
                    ff,
                    d,
                ),
                ff1_l2: plain_weight(
                    load_bf16_view(&format!("{p}.feed_forward1.linear2.weight"))?,
                    d,
                    ff,
                ),
                norm_attn_w: load_bf16_view(&format!("{p}.norm_self_att.weight"))?,
                norm_attn_b: load_bf16_view(&format!("{p}.norm_self_att.bias"))?,
                attn_q: plain_weight(
                    load_bf16_view(&format!("{p}.self_attn.linear_q.weight"))?,
                    d,
                    d,
                ),
                attn_k: plain_weight(
                    load_bf16_view(&format!("{p}.self_attn.linear_k.weight"))?,
                    d,
                    d,
                ),
                attn_v: plain_weight(
                    load_bf16_view(&format!("{p}.self_attn.linear_v.weight"))?,
                    d,
                    d,
                ),
                attn_pos: plain_weight(
                    load_bf16_view(&format!("{p}.self_attn.linear_pos.weight"))?,
                    d,
                    d,
                ),
                attn_out: plain_weight(
                    load_bf16_view(&format!("{p}.self_attn.linear_out.weight"))?,
                    d,
                    d,
                ),
                pos_bias_u: load_bf16_view(&format!("{p}.self_attn.pos_bias_u"))?,
                pos_bias_v: load_bf16_view(&format!("{p}.self_attn.pos_bias_v"))?,
                norm_conv_w: load_bf16_view(&format!("{p}.norm_conv.weight"))?,
                norm_conv_b: load_bf16_view(&format!("{p}.norm_conv.bias"))?,
                conv_pw1: plain_weight(
                    load_bf16_view(&format!("{p}.conv.pointwise_conv1.weight"))?,
                    2 * d,
                    d,
                ),
                conv_dw_w: upload_f32_as_bf16(&dw_folded_w, device.as_ref())?,
                conv_dw_b: upload_f32_as_bf16(&dw_folded_b, device.as_ref())?,
                conv_pw2: plain_weight(
                    load_bf16_view(&format!("{p}.conv.pointwise_conv2.weight"))?,
                    d,
                    d,
                ),
                norm_ff2_w: load_bf16_view(&format!("{p}.norm_feed_forward2.weight"))?,
                norm_ff2_b: load_bf16_view(&format!("{p}.norm_feed_forward2.bias"))?,
                ff2_l1: plain_weight(
                    load_bf16_view(&format!("{p}.feed_forward2.linear1.weight"))?,
                    ff,
                    d,
                ),
                ff2_l2: plain_weight(
                    load_bf16_view(&format!("{p}.feed_forward2.linear2.weight"))?,
                    d,
                    ff,
                ),
                norm_out_w: load_bf16_view(&format!("{p}.norm_out.weight"))?,
                norm_out_b: load_bf16_view(&format!("{p}.norm_out.bias"))?,
            });
        }

        // 3. Joint encoder projection on device
        let jh = config.joint.jointnet.joint_hidden;
        let joint_enc = JointEncDevice {
            weight: plain_weight(load_bf16_view("joint.enc.weight")?, jh, d),
            bias: load_bf16_view("joint.enc.bias")?,
            joint_hidden: jh as u32,
        };

        // 4. Predictor & Joint host weights (BF16-packed)
        let ph = config.decoder.prednet.pred_hidden;
        let embed = read_tensor_bf16_rounded_f32(&pack, id_of("decoder.prediction.embed.weight")?)?;
        let mut lstm_layers = Vec::with_capacity(config.decoder.prednet.pred_rnn_layers);
        for l in 0..config.decoder.prednet.pred_rnn_layers {
            let p = format!("decoder.prediction.dec_rnn.lstm.{l}");
            lstm_layers.push(LstmLayerHost {
                hidden_size: ph,
                w_ih_bf16: read_tensor_bf16_bits(&pack, id_of(&format!("{p}.Wx"))?)?,
                w_hh_bf16: read_tensor_bf16_bits(&pack, id_of(&format!("{p}.Wh"))?)?,
                bias: read_tensor_bf16_rounded_f32(&pack, id_of(&format!("{p}.bias"))?)?,
            });
        }
        let predictor = TdtPredictorWeights {
            vocab_plus_blank: config.decoder.vocab_size + 1,
            pred_hidden: ph,
            embed,
            lstm_layers,
        };

        let joint_host = TdtJointHostWeights {
            joint_hidden: jh,
            pred_hidden: ph,
            joint_out: config.joint_output_dim(),
            pred_w_bf16: read_tensor_bf16_bits(&pack, id_of("joint.pred.weight")?)?,
            pred_b: read_tensor_bf16_rounded_f32(&pack, id_of("joint.pred.bias")?)?,
            out_w_bf16: read_tensor_bf16_bits(&pack, id_of("joint.joint_net.2.weight")?)?,
            out_b: read_tensor_bf16_rounded_f32(&pack, id_of("joint.joint_net.2.bias")?)?,
        };

        pack.release_pages();

        let pool = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&device), pool)?;
        let pipes = PipeCache::new(Arc::clone(&device));

        Ok(ParakeetTdtEngine {
            config,
            admit,
            bill,
            mel_extractor,
            ops,
            pipes,
            subsampling,
            layers,
            joint_enc,
            predictor,
            joint_host,
        })
    }

    pub fn config(&self) -> &ParakeetConfig {
        &self.config
    }

    pub fn admit_report(&self) -> &AdmitReport {
        &self.admit
    }

    pub fn bill(&self) -> ParakeetBill {
        self.bill
    }

    /// Runs the 128-mel feature extractor on mono 16 kHz `f32` audio.
    pub fn extract_mel(&self, audio_16k: &[f32]) -> Result<MelFeatures> {
        self.mel_extractor.extract(audio_16k)
    }

    /// Executes subsampling + 24L FastConformer + optional `joint.enc` in a single Metal batch.
    fn run_encoder_internal(
        &self,
        mel: &MelFeatures,
        want_enc_out: bool,
        want_joint_enc: bool,
    ) -> Result<EncoderRun> {
        if mel.n_mels != self.config.encoder.feat_in || mel.n_frames == 0 {
            return Err(ConformerError::Shape(format!(
                "invalid mel shape [{}, {}], expected [>=1, {}]",
                mel.n_frames, mel.n_mels, self.config.encoder.feat_in
            )));
        }

        let dev = self.ops.backend();
        let mut batch = dev.begin();

        // Upload mel [T0, 128] as F32 scratch.
        let mel_view = self
            .ops
            .scratch(&mut batch, Elem::F32, mel.data.len() as u64)?;
        dev.write(
            &mel_view.buf,
            mel_view.offset,
            &host::encode_f32(Elem::F32, &mel.data),
        )?;

        // 1. 8x DwStridingSubsampling -> [T_enc, d_model]
        let (sub_out, t_enc) = subsampling_metal(
            &self.ops,
            &self.pipes,
            &mut batch,
            &self.subsampling,
            &mel_view,
            mel.n_frames as u32,
        )?;

        let d = self.config.encoder.d_model as u32;
        let n_heads = self.config.encoder.n_heads as u32;
        let ff_dim = self.config.encoder.ff_dim() as u32;
        let conv_k = self.config.encoder.conv_kernel_size as u32;

        // 2. RelPositionalEncoding [2*T_enc - 1, d_model] uploaded once for all 24 layers.
        let pos_host = rel_pos_encoding(t_enc as usize, d as usize);
        let pos_view = self
            .ops
            .scratch(&mut batch, Elem::F32, pos_host.len() as u64)?;
        dev.write(
            &pos_view.buf,
            pos_view.offset,
            &host::encode_f32(Elem::F32, &pos_host),
        )?;

        // 3. Allocate layer scratch and seed x_a = sub_out.
        let sc = ConformerScratch::alloc(&self.ops, &mut batch, t_enc, d, ff_dim)?;
        self.ops.copy(&mut batch, &sub_out, &sc.x_a)?;

        // 4. 24L FastConformer
        for layer in &self.layers {
            conformer_layer_metal(
                &self.ops,
                &self.pipes,
                &mut batch,
                layer,
                &pos_view,
                t_enc,
                d,
                n_heads,
                ff_dim,
                conv_k,
                &sc,
            )?;
        }

        // 5. Optional joint.enc projection on GPU: [T_enc, d] -> [T_enc, joint_hidden]
        let jh = self.joint_enc.joint_hidden;
        let joint_enc_view = if want_joint_enc {
            let lin = self
                .ops
                .scratch(&mut batch, Elem::F32, u64::from(t_enc) * u64::from(jh))?;
            self.ops
                .matmul(&mut batch, &self.joint_enc.weight, &sc.x_a, t_enc, &lin)?;
            let out = self
                .ops
                .scratch(&mut batch, Elem::F32, u64::from(t_enc) * u64::from(jh))?;
            launch_bias_add(
                &self.pipes,
                &mut batch,
                &lin,
                &self.joint_enc.bias,
                t_enc,
                jh,
                false,
                &out,
            )?;
            Some(out)
        } else {
            None
        };

        let ticket = dev.commit(batch);
        dev.wait(ticket)?;

        let enc_out_host = if want_enc_out {
            let mut raw = vec![0u8; (t_enc as usize) * (d as usize) * 4];
            dev.read(&sc.x_a.buf, sc.x_a.offset, &mut raw)?;
            Some(host::decode_f32(Elem::F32, &raw))
        } else {
            None
        };

        let joint_enc_host = if let Some(jv) = joint_enc_view {
            let mut raw = vec![0u8; (t_enc as usize) * (jh as usize) * 4];
            dev.read(&jv.buf, jv.offset, &mut raw)?;
            Some(host::decode_f32(Elem::F32, &raw))
        } else {
            None
        };

        Ok(EncoderRun {
            enc_out: enc_out_host,
            joint_enc: joint_enc_host,
            t_enc: t_enc as usize,
        })
    }

    /// Runs only the FastConformer encoder (`subsampling + 24L Conformer`) and returns
    /// `(encoder_output [T_enc, d_model], T_enc)`.
    pub fn encode_mel(&self, mel: &MelFeatures) -> Result<(Vec<f32>, usize)> {
        let run = self.run_encoder_internal(mel, true, false)?;
        Ok((run.enc_out.expect("enc_out requested"), run.t_enc))
    }

    /// Runs the encoder + TDT greedy decoder starting from precomputed 128-mel features.
    pub fn transcribe_mel(&self, mel: &MelFeatures) -> Result<TranscriptResult> {
        let run = self.run_encoder_internal(mel, false, true)?;
        let enc_proj = run.joint_enc.expect("joint_enc requested");
        tdt_greedy_decode(
            &enc_proj,
            run.t_enc,
            &self.predictor,
            &self.joint_host,
            &self.config.joint.vocabulary,
            self.config.blank_id(),
            &self.config.durations(),
            self.config.max_symbols(),
            self.config.encoder_frame_sec(),
        )
    }

    /// End-to-end ASR: extracts 128-mel features from mono 16 kHz `f32` audio, runs the BF16
    /// FastConformer on Metal, and runs the 2L LSTM TDT greedy decoder.
    pub fn transcribe_16k(&self, audio_16k: &[f32]) -> Result<TranscriptResult> {
        let mel = self.extract_mel(audio_16k)?;
        self.transcribe_mel(&mel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentencepiece_decode_rules() {
        let vocab = vec![
            "<unk>".to_string(),
            "<pad>".to_string(),
            "<|en|>".to_string(),
            "▁Hello".to_string(),
            ",".to_string(),
            "▁Ph".to_string(),
            "araoh".to_string(),
            "▁is".to_string(),
            "▁ready".to_string(),
            ".".to_string(),
        ];
        let text = decode_tokens_to_text(&[2, 3, 4, 0, 5, 6, 1, 7, 8, 9], &vocab);
        assert_eq!(text, "Hello, Pharaoh is ready.");
    }

    #[test]
    fn tdt_greedy_loop_blank_zeros_and_durations() {
        // Synthetic 2-layer LSTM (H=2), vocab=3 (blank_id=3), durations=[0,1,2].
        let ph = 2;
        let jh = 2;
        let blank_id = 3;
        let durations = vec![0usize, 1, 2];
        let joint_out = blank_id + 1 + durations.len(); // 7
        let vocab = vec!["▁hi".to_string(), "▁there".to_string(), "!".to_string()];

        // Put HUGE values in embed row 3 (blank) to prove blank_id uses ALL ZEROS instead of row 3!
        let mut embed = vec![0.0_f32; (blank_id + 1) * ph];
        embed[3 * ph] = 1000.0;
        embed[3 * ph + 1] = -1000.0;
        // Distinct non-zero embed for token 0 so after emitting token 0, predictor state changes.
        embed[0] = 1.0;
        embed[1] = 0.0;

        // Layer 0 & 1: simple identity-ish weights so zero input produces zero h, positive embed produces positive h.
        let make_lstm = || {
            let mut w_ih = vec![0.0_f32; 4 * ph * ph];
            // g gate (block 2: rows 2*ph..3*ph) copies input
            for j in 0..ph {
                w_ih[(2 * ph + j) * ph + j] = 2.0;
            }
            LstmLayerHost::from_f32(
                ph,
                &w_ih,
                &vec![0.0_f32; 4 * ph * ph],
                vec![0.0_f32; 4 * ph],
            )
        };
        let pred = TdtPredictorWeights {
            vocab_plus_blank: blank_id + 1,
            pred_hidden: ph,
            embed,
            lstm_layers: vec![make_lstm(), make_lstm()],
        };

        // Joint:
        // enc_proj[t] = [e0, e1]:
        //   t=0: [2.0, 0.0] -> with zero pred_proj, h = [2, 0] -> token 0, dur=0 (stay on t=0!)
        //   next step on t=0: pred_proj becomes [0.0, 5.0] -> h = [2, 5] -> token 1, dur=2 (jump to t=2!)
        //   t=2: [0.0, 0.0] -> with pred_proj=[0, 0], emit blank (token 3), dur=1 (finish!)
        // Let's wire pred_w so positive dec_out[0] activates h[1].
        let pred_w = vec![
            0.0, 0.0, // jh 0
            10.0, 0.0, // jh 1
        ];
        let pred_b = vec![0.0, 0.0];

        // out_w [7, 2]:
        // token 0: +1 * h0 - 2 * h1
        // token 1: +0 * h0 + 3 * h1
        // token 2: -10
        // blank 3: +0.5 bias (wins when h=[0,0])
        // dur 0 (idx 4): +1 * h0 - 2 * h1 (wins on first step h=[2,0])
        // dur 1 (idx 5): +0.5 bias (wins on blank h=[0,0])
        // dur 2 (idx 6): +0 * h0 + 3 * h1 (wins on second step h=[2, >0])
        let out_w = vec![
            1.0, -2.0, // tok 0
            0.0, 3.0, // tok 1
            0.0, 0.0, // tok 2
            0.0, 0.0, // blank 3
            1.0, -2.0, // dur 0
            0.0, 0.0, // dur 1
            0.0, 3.0, // dur 2
        ];
        let out_b = vec![0.0, 0.0, -10.0, 0.5, 0.0, 0.5, 0.0];

        let joint =
            TdtJointHostWeights::from_f32(jh, ph, joint_out, &pred_w, pred_b, &out_w, out_b);

        // 3 encoder frames: t=0 has [2,0], t=1 skipped by dur=2, t=2 has [-10,-10] so relu(enc+pred)=[0,0] -> blank
        let enc_proj = vec![2.0, 0.0, 99.0, 99.0, -10.0, -10.0];

        let res = tdt_greedy_decode(
            &enc_proj, 3, &pred, &joint, &vocab, blank_id, &durations, 10, 0.08,
        )
        .expect("tdt decode");

        assert_eq!(res.token_ids, vec![0, 1]);
        assert_eq!(res.text, "hi there");
        assert_eq!(res.tokens.len(), 2);
        assert!((res.tokens[0].start_sec - 0.0).abs() < 1e-9);
        assert!((res.tokens[0].duration_sec - 0.0).abs() < 1e-9);
        assert!((res.tokens[1].start_sec - 0.0).abs() < 1e-9);
        assert!((res.tokens[1].duration_sec - 0.16).abs() < 1e-9);
    }

    #[test]
    fn tdt_greedy_loop_max_symbols_guard() {
        // Force dur=0 forever and confirm max_symbols advances time and terminates cleanly.
        let ph = 2;
        let jh = 2;
        let blank_id = 2;
        let durations = vec![0usize, 1];
        let joint_out = 5;
        let vocab = vec!["▁a".to_string(), "▁b".to_string()];

        let pred = TdtPredictorWeights {
            vocab_plus_blank: 3,
            pred_hidden: ph,
            embed: vec![0.0; 3 * ph],
            lstm_layers: vec![LstmLayerHost::from_f32(
                ph,
                &vec![0.0; 4 * ph * ph],
                &vec![0.0; 4 * ph * ph],
                vec![0.0; 4 * ph],
            )],
        };
        let joint = TdtJointHostWeights::from_f32(
            jh,
            ph,
            joint_out,
            &vec![0.0; jh * ph],
            vec![0.0; jh],
            &vec![0.0; joint_out * jh],
            // Always emit token 0 with dur=0
            vec![5.0, 0.0, 0.0, 5.0, 0.0],
        );
        let enc_proj = vec![0.0; 2 * jh]; // 2 frames
        let res = tdt_greedy_decode(
            &enc_proj, 2, &pred, &joint, &vocab, blank_id, &durations, 3, 0.08,
        )
        .expect("decode");
        // 3 symbols per frame * 2 frames = 6 tokens
        assert_eq!(res.token_ids, vec![0, 0, 0, 0, 0, 0]);
        assert_eq!(res.text, "a a a a a a");
    }
}
