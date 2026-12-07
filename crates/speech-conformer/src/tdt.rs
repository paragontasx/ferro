//! `2L` LSTM (`640`) TDT prediction network, Joint (`vocab_size + 1 + durations.len()`, e.g.,
//! `1030` for v2 / `8198` for v3), greedy TDT decoder, SentencePiece text reconstruction, and
//! end-to-end [`ParakeetTdtEngine`].

use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use audio_dsp::lstm::LstmStateCpu;
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, PipeCache, ScratchPool, View};
use half::{bf16, f16};
use ops::{Ops, PlainWeight};
use safetensors_mmap::{Dtype, Pack, TensorId};

use crate::admit::{AdmitReport, admit_pack, fold_batch_norm_1d};
use crate::bill::{ParakeetBill, ParakeetBillParams, compute_bill};
use crate::config::{DEFAULT_LAYER_NORM_EPS, ParakeetConfig, subsampling_out_len};
use crate::conformer::{
    ConformerLayerWeights, ConformerScratch, conformer_layer_metal, conformer_layer_metal_nax,
    launch_nax_matmul_bias, rel_pos_encoding, supports_nax,
};
use crate::error::{ConformerError, Result};
use crate::mel::{MelFeatures, ParakeetMelExtractor};
use crate::script_mask::TokenScriptMask;
use crate::subsampling::{
    SubsamplingWeights, launch_bias_add, subsampling_metal, subsampling_metal_nax,
};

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

/// One LSTM layer's host weights (`i, f, g, o` gate order, compact BF16 raw `u16` bits for
/// L2-cache-resident SIMD-autovectorized 4-row matvec on CPU).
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

#[inline(always)]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn dot_f32_bf16_1row(x: &[f32], row: &[u16]) -> f32 {
    debug_assert_eq!(x.len(), row.len());
    let (xc, xr) = x.as_chunks::<8>();
    let (rc, rr) = row.as_chunks::<8>();
    let mut acc = [0.0_f32; 8];
    for (xv, wv) in xc.iter().zip(rc.iter()) {
        for i in 0..8 {
            acc[i] += xv[i] * bf16_to_f32(wv[i]);
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&xv, &wv) in xr.iter().zip(rr.iter()) {
        sum += xv * bf16_to_f32(wv);
    }
    sum
}

#[inline]
fn dot_f32_bf16_4rows(x: &[f32], r0: &[u16], r1: &[u16], r2: &[u16], r3: &[u16]) -> [f32; 4] {
    let (xc, xr) = x.as_chunks::<8>();
    let (c0, t0) = r0.as_chunks::<8>();
    let (c1, t1) = r1.as_chunks::<8>();
    let (c2, t2) = r2.as_chunks::<8>();
    let (c3, t3) = r3.as_chunks::<8>();
    let mut a0 = [0.0_f32; 8];
    let mut a1 = [0.0_f32; 8];
    let mut a2 = [0.0_f32; 8];
    let mut a3 = [0.0_f32; 8];
    for ((((xv, w0), w1), w2), w3) in xc
        .iter()
        .zip(c0.iter())
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
    {
        for i in 0..8 {
            let xi = xv[i];
            a0[i] += xi * bf16_to_f32(w0[i]);
            a1[i] += xi * bf16_to_f32(w1[i]);
            a2[i] += xi * bf16_to_f32(w2[i]);
            a3[i] += xi * bf16_to_f32(w3[i]);
        }
    }
    let mut s0 = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + ((a0[4] + a0[5]) + (a0[6] + a0[7]));
    let mut s1 = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + ((a1[4] + a1[5]) + (a1[6] + a1[7]));
    let mut s2 = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + ((a2[4] + a2[5]) + (a2[6] + a2[7]));
    let mut s3 = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + ((a3[4] + a3[5]) + (a3[6] + a3[7]));
    for i in 0..xr.len() {
        let xi = xr[i];
        s0 += xi * bf16_to_f32(t0[i]);
        s1 += xi * bf16_to_f32(t1[i]);
        s2 += xi * bf16_to_f32(t2[i]);
        s3 += xi * bf16_to_f32(t3[i]);
    }
    [s0, s1, s2, s3]
}

fn linear_bias_range(
    x: &[f32],
    w: &[u16],
    b: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let in_dim = x.len();
    let mut o = row_start;
    while o + 4 <= row_end {
        let base = o * in_dim;
        let r0 = &w[base..base + in_dim];
        let r1 = &w[base + in_dim..base + 2 * in_dim];
        let r2 = &w[base + 2 * in_dim..base + 3 * in_dim];
        let r3 = &w[base + 3 * in_dim..base + 4 * in_dim];
        let d = dot_f32_bf16_4rows(x, r0, r1, r2, r3);
        let dst = o - row_start;
        out[dst] = b[o] + d[0];
        out[dst + 1] = b[o + 1] + d[1];
        out[dst + 2] = b[o + 2] + d[2];
        out[dst + 3] = b[o + 3] + d[3];
        o += 4;
    }
    while o < row_end {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        out[o - row_start] = b[o] + dot_f32_bf16_1row(x, row);
        o += 1;
    }
}

fn linear_accum_range(x: &[f32], w: &[u16], out: &mut [f32], row_start: usize, row_end: usize) {
    let in_dim = x.len();
    let mut o = row_start;
    while o + 4 <= row_end {
        let base = o * in_dim;
        let r0 = &w[base..base + in_dim];
        let r1 = &w[base + in_dim..base + 2 * in_dim];
        let r2 = &w[base + 2 * in_dim..base + 3 * in_dim];
        let r3 = &w[base + 3 * in_dim..base + 4 * in_dim];
        let d = dot_f32_bf16_4rows(x, r0, r1, r2, r3);
        let dst = o - row_start;
        out[dst] += d[0];
        out[dst + 1] += d[1];
        out[dst + 2] += d[2];
        out[dst + 3] += d[3];
        o += 4;
    }
    while o < row_end {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        out[o - row_start] += dot_f32_bf16_1row(x, row);
        o += 1;
    }
}

fn linear_bias_into(x: &[f32], w: &[u16], b: &[f32], out: &mut [f32]) {
    let out_dim = out.len();
    debug_assert_eq!(w.len(), out_dim * x.len());
    debug_assert_eq!(b.len(), out_dim);
    linear_bias_range(x, w, b, out, 0, out_dim);
}

fn linear_accum_into(x: &[f32], w: &[u16], out: &mut [f32]) {
    let out_dim = out.len();
    debug_assert_eq!(w.len(), out_dim * x.len());
    linear_accum_range(x, w, out, 0, out_dim);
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
    x_is_zero: bool,
    state: &mut LstmStateCpu,
    h_is_zero: bool,
    gates: &mut [f32],
) {
    let h_dim = layer.hidden_size;
    let gates_dim = 4 * h_dim;
    debug_assert_eq!(gates.len(), gates_dim);
    if x_is_zero {
        gates.copy_from_slice(&layer.bias);
    } else {
        linear_bias_into(x, &layer.w_ih_bf16, &layer.bias, gates);
    }
    if !h_is_zero {
        linear_accum_into(&state.h, &layer.w_hh_bf16, gates);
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

#[inline]
fn argmax_slice_masked(vals: &[f32], allowed: &[bool], fallback: usize) -> usize {
    debug_assert_eq!(vals.len(), allowed.len());
    let mut best_i = fallback;
    let mut best_v = f32::NEG_INFINITY;
    for (i, (&v, &ok)) in vals.iter().zip(allowed.iter()).enumerate() {
        let masked = if ok { v } else { f32::NEG_INFINITY };
        if masked > best_v {
            best_v = masked;
            best_i = i;
        }
    }
    best_i
}

#[inline]
fn select_pred_token(
    token_logits: &[f32],
    blank_id: usize,
    token_mask: Option<&TokenScriptMask>,
) -> usize {
    match token_mask {
        Some(mask) => argmax_slice_masked(token_logits, mask.allowed(), blank_id),
        None => argmax_slice(token_logits),
    }
}

fn validate_token_mask(token_mask: Option<&TokenScriptMask>, blank_id: usize) -> Result<()> {
    if let Some(mask) = token_mask {
        if mask.allowed().len() != blank_id + 1 {
            return Err(ConformerError::Shape(format!(
                "token_mask len {} != blank_id + 1 ({})",
                mask.allowed().len(),
                blank_id + 1
            )));
        }
        if !mask.is_allowed(blank_id) {
            return Err(ConformerError::Shape(format!(
                "token_mask must never mask blank_id ({blank_id})"
            )));
        }
    }
    Ok(())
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

pub(crate) fn is_special_piece(piece: &str) -> bool {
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

#[allow(clippy::too_many_arguments)]
fn predictor_step_into(
    pred: &TdtPredictorWeights,
    token_id: usize,
    blank_id: usize,
    states: &[LstmStateCpu],
    states_are_zero: bool,
    next_states: &mut [LstmStateCpu],
    gates: &mut [f32],
    dec_out: &mut [f32],
) -> Result<()> {
    let ph = pred.pred_hidden;
    let mut x_is_zero = token_id == blank_id;
    if !x_is_zero {
        if token_id >= pred.vocab_plus_blank {
            return Err(ConformerError::Shape(format!(
                "token_id {token_id} out of range {}",
                pred.vocab_plus_blank
            )));
        }
        dec_out.copy_from_slice(&pred.embed[token_id * ph..(token_id + 1) * ph]);
    }

    for (l, layer) in pred.lstm_layers.iter().enumerate() {
        next_states[l].h.copy_from_slice(&states[l].h);
        next_states[l].c.copy_from_slice(&states[l].c);
        lstm_layer_step_fast(
            layer,
            dec_out,
            x_is_zero,
            &mut next_states[l],
            states_are_zero,
            gates,
        );
        dec_out.copy_from_slice(&next_states[l].h);
        x_is_zero = false;
    }
    Ok(())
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
    let mut next_states = states.to_vec();
    let mut gates = vec![0.0_f32; 4 * ph];
    let mut dec_out = vec![0.0_f32; ph];
    predictor_step_into(
        pred,
        token_id,
        blank_id,
        states,
        false,
        &mut next_states,
        &mut gates,
        &mut dec_out,
    )?;
    Ok((dec_out, next_states))
}

const TDT_OP_LSTM: usize = 0;
const TDT_OP_PRED_PROJ: usize = 1;
const TDT_OP_JOINT_OUT: usize = 2;
const TDT_OP_PARK: usize = 3;
const TDT_OP_SHUTDOWN: usize = 4;

struct PoolGate {
    session: u64,
    shutdown: bool,
}

struct TdtPoolShared {
    gate: Mutex<PoolGate>,
    cv: Condvar,
    epoch: AtomicUsize,
    done: AtomicUsize,
    op: AtomicUsize,
    layer_idx: AtomicUsize,
    flags: AtomicUsize,
    in_x: Vec<AtomicU32>,
    in_h: Vec<AtomicU32>,
    out_buf: Vec<AtomicU32>,
}

/// Persistent worker pool owned by [`ParakeetTdtEngine`] for zero-spawn-overhead TDT decoding.
/// Workers sleep on a `Condvar` when idle (0% CPU) and spin-barrier during an active utterance.
struct TdtWorkerPool {
    n_threads: usize,
    shared: Arc<TdtPoolShared>,
    run_lock: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
}

impl TdtWorkerPool {
    fn new(
        pred: Arc<TdtPredictorWeights>,
        joint: Arc<TdtJointHostWeights>,
        n_threads: usize,
    ) -> Self {
        let ph = pred.pred_hidden;
        let jh = joint.joint_hidden;
        let max_in = ph.max(jh);
        let max_out = (4 * ph).max(joint.joint_out).max(jh);
        let shared = Arc::new(TdtPoolShared {
            gate: Mutex::new(PoolGate {
                session: 0,
                shutdown: false,
            }),
            cv: Condvar::new(),
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            op: AtomicUsize::new(0),
            layer_idx: AtomicUsize::new(0),
            flags: AtomicUsize::new(0),
            in_x: (0..max_in).map(|_| AtomicU32::new(0)).collect(),
            in_h: (0..ph).map(|_| AtomicU32::new(0)).collect(),
            out_buf: (0..max_out).map(|_| AtomicU32::new(0)).collect(),
        });

        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let sh = Arc::clone(&shared);
            let pred_w = Arc::clone(&pred);
            let joint_w = Arc::clone(&joint);
            handles.push(std::thread::spawn(move || {
                let mut lx = vec![0.0_f32; max_in];
                let mut lh = vec![0.0_f32; ph];
                let mut lout = vec![0.0_f32; max_out];
                let mut my_session = 0u64;
                let mut seen_epoch = 0usize;

                loop {
                    {
                        let mut g = sh.gate.lock().expect("tdt pool gate");
                        while g.session == my_session && !g.shutdown {
                            g = sh.cv.wait(g).expect("tdt pool cv");
                        }
                        if g.shutdown {
                            return;
                        }
                        my_session = g.session;
                    }

                    loop {
                        let e = loop {
                            let cur = sh.epoch.load(Ordering::Acquire);
                            if cur != seen_epoch {
                                break cur;
                            }
                            std::hint::spin_loop();
                        };
                        seen_epoch = e;
                        let op = sh.op.load(Ordering::Relaxed);
                        if op == TDT_OP_SHUTDOWN {
                            return;
                        }
                        if op == TDT_OP_PARK {
                            sh.done.fetch_add(1, Ordering::Release);
                            break;
                        }
                        match op {
                            TDT_OP_LSTM => {
                                let l = sh.layer_idx.load(Ordering::Relaxed);
                                let flags = sh.flags.load(Ordering::Relaxed);
                                let x_is_zero = (flags & 1) != 0;
                                let h_is_zero = (flags & 2) != 0;
                                let layer = &pred_w.lstm_layers[l];
                                let (s, end) = row_slice(4 * ph, tid, n_threads);
                                if s < end {
                                    let len = end - s;
                                    if x_is_zero {
                                        lout[..len].copy_from_slice(&layer.bias[s..end]);
                                    } else {
                                        for (dst, src) in lx[..ph].iter_mut().zip(&sh.in_x[..ph]) {
                                            *dst = f32::from_bits(src.load(Ordering::Relaxed));
                                        }
                                        linear_bias_range(
                                            &lx[..ph],
                                            &layer.w_ih_bf16,
                                            &layer.bias,
                                            &mut lout[..len],
                                            s,
                                            end,
                                        );
                                    }
                                    if !h_is_zero {
                                        for (dst, src) in lh[..ph].iter_mut().zip(&sh.in_h[..ph]) {
                                            *dst = f32::from_bits(src.load(Ordering::Relaxed));
                                        }
                                        linear_accum_range(
                                            &lh[..ph],
                                            &layer.w_hh_bf16,
                                            &mut lout[..len],
                                            s,
                                            end,
                                        );
                                    }
                                    for (dst, &val) in sh.out_buf[s..end].iter().zip(&lout[..len]) {
                                        dst.store(val.to_bits(), Ordering::Relaxed);
                                    }
                                }
                            }
                            TDT_OP_PRED_PROJ => {
                                let (s, end) = row_slice(jh, tid, n_threads);
                                if s < end {
                                    let len = end - s;
                                    for (dst, src) in lx[..ph].iter_mut().zip(&sh.in_x[..ph]) {
                                        *dst = f32::from_bits(src.load(Ordering::Relaxed));
                                    }
                                    linear_bias_range(
                                        &lx[..ph],
                                        &joint_w.pred_w_bf16,
                                        &joint_w.pred_b,
                                        &mut lout[..len],
                                        s,
                                        end,
                                    );
                                    for (dst, &val) in sh.out_buf[s..end].iter().zip(&lout[..len]) {
                                        dst.store(val.to_bits(), Ordering::Relaxed);
                                    }
                                }
                            }
                            _ => {
                                let (s, end) = row_slice(joint_w.joint_out, tid, n_threads);
                                if s < end {
                                    let len = end - s;
                                    for (dst, src) in lx[..jh].iter_mut().zip(&sh.in_x[..jh]) {
                                        *dst = f32::from_bits(src.load(Ordering::Relaxed));
                                    }
                                    linear_bias_range(
                                        &lx[..jh],
                                        &joint_w.out_w_bf16,
                                        &joint_w.out_b,
                                        &mut lout[..len],
                                        s,
                                        end,
                                    );
                                    for (dst, &val) in sh.out_buf[s..end].iter().zip(&lout[..len]) {
                                        dst.store(val.to_bits(), Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                        sh.done.fetch_add(1, Ordering::Release);
                    }
                }
            }));
        }

        TdtWorkerPool {
            n_threads,
            shared,
            run_lock: Mutex::new(()),
            handles,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode(
        &self,
        enc_proj: &[f32],
        t_enc: usize,
        pred: &TdtPredictorWeights,
        joint: &TdtJointHostWeights,
        vocab: &[String],
        blank_id: usize,
        durations: &[usize],
        max_symbols: usize,
        frame_sec: f64,
        token_mask: Option<&TokenScriptMask>,
    ) -> Result<TranscriptResult> {
        let jh = joint.joint_hidden;
        let ph = pred.pred_hidden;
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
        validate_token_mask(token_mask, blank_id)?;
        if self.n_threads <= 1 {
            return tdt_greedy_decode_single(
                enc_proj,
                t_enc,
                pred,
                joint,
                vocab,
                blank_id,
                durations,
                max_symbols,
                frame_sec,
                token_mask,
            );
        }

        let _run_guard = self.run_lock.lock().expect("tdt pool run_lock");
        let n_helpers = self.n_threads - 1;
        let sh = &self.shared;

        // Wake parked workers once for this utterance.
        {
            let mut g = sh.gate.lock().expect("tdt pool gate");
            g.session += 1;
        }
        sh.cv.notify_all();

        struct ParkGuard<'a> {
            sh: &'a TdtPoolShared,
            n_helpers: usize,
        }
        impl Drop for ParkGuard<'_> {
            fn drop(&mut self) {
                self.sh.op.store(TDT_OP_PARK, Ordering::Relaxed);
                self.sh.done.store(0, Ordering::Relaxed);
                self.sh.epoch.fetch_add(1, Ordering::Release);
                while self.sh.done.load(Ordering::Acquire) < self.n_helpers {
                    std::hint::spin_loop();
                }
            }
        }
        let _park_guard = ParkGuard { sh, n_helpers };

        let dispatch_and_join = |op: usize,
                                 layer_idx: usize,
                                 flags: usize,
                                 x: &[f32],
                                 h: Option<&[f32]>,
                                 out: &mut [f32]| {
            for (dst, &v) in sh.in_x.iter().zip(x.iter()) {
                dst.store(v.to_bits(), Ordering::Relaxed);
            }
            if let Some(hv) = h {
                for (dst, &v) in sh.in_h.iter().zip(hv.iter()) {
                    dst.store(v.to_bits(), Ordering::Relaxed);
                }
            }
            sh.op.store(op, Ordering::Relaxed);
            sh.layer_idx.store(layer_idx, Ordering::Relaxed);
            sh.flags.store(flags, Ordering::Relaxed);
            sh.done.store(0, Ordering::Relaxed);
            sh.epoch.fetch_add(1, Ordering::Release);

            let out_dim = out.len();
            let (s0, e0) = row_slice(out_dim, 0, self.n_threads);
            if s0 < e0 {
                match op {
                    TDT_OP_LSTM => {
                        let layer = &pred.lstm_layers[layer_idx];
                        let x_is_zero = (flags & 1) != 0;
                        let h_is_zero = (flags & 2) != 0;
                        if x_is_zero {
                            out[s0..e0].copy_from_slice(&layer.bias[s0..e0]);
                        } else {
                            linear_bias_range(
                                x,
                                &layer.w_ih_bf16,
                                &layer.bias,
                                &mut out[s0..e0],
                                s0,
                                e0,
                            );
                        }
                        if !h_is_zero {
                            linear_accum_range(
                                h.expect("h slice"),
                                &layer.w_hh_bf16,
                                &mut out[s0..e0],
                                s0,
                                e0,
                            );
                        }
                    }
                    TDT_OP_PRED_PROJ => {
                        linear_bias_range(
                            x,
                            &joint.pred_w_bf16,
                            &joint.pred_b,
                            &mut out[s0..e0],
                            s0,
                            e0,
                        );
                    }
                    _ => {
                        linear_bias_range(
                            x,
                            &joint.out_w_bf16,
                            &joint.out_b,
                            &mut out[s0..e0],
                            s0,
                            e0,
                        );
                    }
                }
            }
            while sh.done.load(Ordering::Acquire) < n_helpers {
                std::hint::spin_loop();
            }
            for (dst, src) in out[e0..out_dim].iter_mut().zip(&sh.out_buf[e0..out_dim]) {
                *dst = f32::from_bits(src.load(Ordering::Relaxed));
            }
        };

        let mut lstm_states: Vec<LstmStateCpu> = pred
            .lstm_layers
            .iter()
            .map(|l| LstmStateCpu::zeros(l.hidden_size))
            .collect();
        let mut next_states: Vec<LstmStateCpu> = pred
            .lstm_layers
            .iter()
            .map(|l| LstmStateCpu::zeros(l.hidden_size))
            .collect();
        let mut gates = vec![0.0_f32; 4 * ph];
        let mut dec_out = vec![0.0_f32; ph];
        let mut pred_proj = vec![0.0_f32; jh];
        let mut last_token = blank_id;
        let mut states_are_zero = true;
        let mut pred_valid = false;

        let mut tokens = Vec::new();
        let mut token_ids = Vec::new();
        let mut timestamps_sec = Vec::new();
        let mut h_buf = vec![0.0_f32; jh];
        let mut logits = vec![0.0_f32; joint.joint_out];

        let mut time = 0usize;
        let mut new_symbols = 0usize;

        while time < t_enc {
            if !pred_valid {
                let mut x_is_zero = last_token == blank_id;
                if !x_is_zero {
                    if last_token >= pred.vocab_plus_blank {
                        return Err(ConformerError::Shape(format!(
                            "token_id {last_token} out of range {}",
                            pred.vocab_plus_blank
                        )));
                    }
                    dec_out.copy_from_slice(&pred.embed[last_token * ph..(last_token + 1) * ph]);
                }
                for l in 0..pred.lstm_layers.len() {
                    next_states[l].h.copy_from_slice(&lstm_states[l].h);
                    next_states[l].c.copy_from_slice(&lstm_states[l].c);
                    let flags = usize::from(x_is_zero) | (usize::from(states_are_zero) << 1);
                    if x_is_zero && states_are_zero {
                        gates.copy_from_slice(&pred.lstm_layers[l].bias);
                    } else {
                        dispatch_and_join(
                            TDT_OP_LSTM,
                            l,
                            flags,
                            &dec_out,
                            Some(&next_states[l].h),
                            &mut gates,
                        );
                    }
                    let ns = &mut next_states[l];
                    for j in 0..ph {
                        let i_g = safe_sigmoid(gates[j]);
                        let f_g = safe_sigmoid(gates[ph + j]);
                        let g_g = safe_tanh(gates[2 * ph + j]);
                        let o_g = safe_sigmoid(gates[3 * ph + j]);
                        let c_new = f_g * ns.c[j] + i_g * g_g;
                        ns.c[j] = c_new;
                        ns.h[j] = o_g * safe_tanh(c_new);
                    }
                    dec_out.copy_from_slice(&ns.h);
                    x_is_zero = false;
                }
                dispatch_and_join(TDT_OP_PRED_PROJ, 0, 0, &dec_out, None, &mut pred_proj);
                pred_valid = true;
            }

            let enc_t = &enc_proj[time * jh..(time + 1) * jh];
            for j in 0..jh {
                let s = enc_t[j] + pred_proj[j];
                h_buf[j] = if s > 0.0 { s } else { 0.0 };
            }
            dispatch_and_join(TDT_OP_JOINT_OUT, 0, 0, &h_buf, None, &mut logits);
            let pred_token = select_pred_token(&logits[..=blank_id], blank_id, token_mask);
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

                std::mem::swap(&mut lstm_states, &mut next_states);
                states_are_zero = false;
                last_token = pred_token;
                pred_valid = false;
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
}

impl Drop for TdtWorkerPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        let _run_guard = self.run_lock.lock().expect("tdt pool run_lock");
        {
            let mut g = self.shared.gate.lock().expect("tdt pool gate");
            g.shutdown = true;
        }
        self.shared.op.store(TDT_OP_SHUTDOWN, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        self.shared.cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline]
fn row_slice(total_rows: usize, tid: usize, n_threads: usize) -> (usize, usize) {
    // Align chunks to 32 floats (128 bytes = 1 Apple Silicon cache line) to avoid false sharing.
    let chunk = total_rows.div_ceil(n_threads).div_ceil(32) * 32;
    let start = (tid * chunk).min(total_rows);
    let end = ((tid + 1) * chunk).min(total_rows);
    (start, end)
}

#[allow(clippy::too_many_arguments)]
fn tdt_greedy_decode_single(
    enc_proj: &[f32],
    t_enc: usize,
    pred: &TdtPredictorWeights,
    joint: &TdtJointHostWeights,
    vocab: &[String],
    blank_id: usize,
    durations: &[usize],
    max_symbols: usize,
    frame_sec: f64,
    token_mask: Option<&TokenScriptMask>,
) -> Result<TranscriptResult> {
    let jh = joint.joint_hidden;
    let ph = pred.pred_hidden;
    let mut lstm_states: Vec<LstmStateCpu> = pred
        .lstm_layers
        .iter()
        .map(|l| LstmStateCpu::zeros(l.hidden_size))
        .collect();
    let mut next_states: Vec<LstmStateCpu> = pred
        .lstm_layers
        .iter()
        .map(|l| LstmStateCpu::zeros(l.hidden_size))
        .collect();
    let mut gates = vec![0.0_f32; 4 * ph];
    let mut dec_out = vec![0.0_f32; ph];
    let mut pred_proj = vec![0.0_f32; jh];
    let mut last_token = blank_id;
    let mut states_are_zero = true;
    let mut pred_valid = false;

    let mut tokens = Vec::new();
    let mut token_ids = Vec::new();
    let mut timestamps_sec = Vec::new();
    let mut h_buf = vec![0.0_f32; jh];
    let mut logits = vec![0.0_f32; joint.joint_out];

    let mut time = 0usize;
    let mut new_symbols = 0usize;

    while time < t_enc {
        if !pred_valid {
            predictor_step_into(
                pred,
                last_token,
                blank_id,
                &lstm_states,
                states_are_zero,
                &mut next_states,
                &mut gates,
                &mut dec_out,
            )?;
            linear_bias_into(&dec_out, &joint.pred_w_bf16, &joint.pred_b, &mut pred_proj);
            pred_valid = true;
        }

        let enc_t = &enc_proj[time * jh..(time + 1) * jh];
        for j in 0..jh {
            let s = enc_t[j] + pred_proj[j];
            h_buf[j] = if s > 0.0 { s } else { 0.0 };
        }
        linear_bias_into(&h_buf, &joint.out_w_bf16, &joint.out_b, &mut logits);
        let pred_token = select_pred_token(&logits[..=blank_id], blank_id, token_mask);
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

            std::mem::swap(&mut lstm_states, &mut next_states);
            states_are_zero = false;
            last_token = pred_token;
            pred_valid = false;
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
    tdt_greedy_decode_with_mask(
        enc_proj,
        t_enc,
        pred,
        joint,
        vocab,
        blank_id,
        durations,
        max_symbols,
        frame_sec,
        None,
    )
}

/// Greedy TDT decoding loop with an optional precomputed [`TokenScriptMask`] applied to the token
/// logits before the arg-max. Passing `None` is identical to [`tdt_greedy_decode`].
#[allow(clippy::too_many_arguments)]
pub fn tdt_greedy_decode_with_mask(
    enc_proj: &[f32],
    t_enc: usize,
    pred: &TdtPredictorWeights,
    joint: &TdtJointHostWeights,
    vocab: &[String],
    blank_id: usize,
    durations: &[usize],
    max_symbols: usize,
    frame_sec: f64,
    token_mask: Option<&TokenScriptMask>,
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
    validate_token_mask(token_mask, blank_id)?;
    tdt_greedy_decode_single(
        enc_proj,
        t_enc,
        pred,
        joint,
        vocab,
        blank_id,
        durations,
        max_symbols,
        frame_sec,
        token_mask,
    )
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

/// Reads a tensor directly into host BF16 raw `u16` bits (compact L2-cache-friendly storage).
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

/// Reads a tensor rounded through BF16 into host `Vec<f32>`.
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

fn pack_tensor_bf16_bytes(pack: &Pack, id: TensorId) -> Result<(Vec<u8>, u64)> {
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
    Ok((bf16_bytes, elems))
}

/// Streams a safetensors payload directly into a `BufKind::Weights` BF16 Metal buffer.
fn upload_pack_tensor_bf16<B: Backend>(pack: &Pack, id: TensorId, device: &B) -> Result<View<B>> {
    let (bf16_bytes, elems) = pack_tensor_bf16_bytes(pack, id)?;
    let buf = device.alloc(bf16_bytes.len() as u64, BufKind::Weights)?;
    device.write(&buf, 0, &bf16_bytes)?;
    Ok(View::new(buf, Elem::BF16, elems))
}

struct QkvViews<B: Backend> {
    full: View<B>,
    q: View<B>,
    k: View<B>,
    v: View<B>,
}

/// Streams `[Q; K; V]` into one contiguous `BufKind::Weights` BF16 Metal buffer, returning
/// views sharing the same buffer with zero weight duplication.
fn upload_qkv_bf16<B: Backend>(
    pack: &Pack,
    q_id: TensorId,
    k_id: TensorId,
    v_id: TensorId,
    device: &B,
) -> Result<QkvViews<B>> {
    let (qb, qe) = pack_tensor_bf16_bytes(pack, q_id)?;
    let (kb, ke) = pack_tensor_bf16_bytes(pack, k_id)?;
    let (vb, ve) = pack_tensor_bf16_bytes(pack, v_id)?;
    let total_bytes = (qb.len() + kb.len() + vb.len()) as u64;
    let buf = device.alloc(total_bytes, BufKind::Weights)?;
    device.write(&buf, 0, &qb)?;
    device.write(&buf, qb.len() as u64, &kb)?;
    device.write(&buf, (qb.len() + kb.len()) as u64, &vb)?;
    let full = View::new(buf, Elem::BF16, qe + ke + ve);
    let q = full.slice(0, qe);
    let k = full.slice(qe, ke);
    let v = full.slice(qe + ke, ve);
    Ok(QkvViews { full, q, k, v })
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

/// Default maximum cached encoder frame count for precomputed `RelPositionalEncoding` on GPU
/// (`512` frames = `~41 s` audio; longer utterances fall back to on-the-fly upload).
const POS_EMB_CACHE_MAX_LEN: usize = 512;

/// Complete Parakeet-TDT-0.6B (v2 & v3) BF16 ASR engine (Metal FastConformer encoder + 2L LSTM TDT decoder).
pub struct ParakeetTdtEngine<B: Backend> {
    config: ParakeetConfig,
    admit: AdmitReport,
    bill: ParakeetBill,
    mel_extractor: ParakeetMelExtractor,
    ops: Ops<B>,
    pipes: PipeCache<B>,
    use_nax: bool,
    nax_act_elem: Elem,
    pos_emb_cache_max_len: usize,
    pos_emb_cache: View<B>,
    subsampling: SubsamplingWeights<B>,
    layers: Vec<ConformerLayerWeights<B>>,
    /// Contiguous `[3*d, d]` `[Q; K; V]` weight views sharing the exact same Metal buffers as
    /// `layers[l].attn_{q,k,v}` (zero extra device memory).
    layers_qkv: Vec<PlainWeight<B>>,
    joint_enc: JointEncDevice<B>,
    predictor: Arc<TdtPredictorWeights>,
    joint_host: Arc<TdtJointHostWeights>,
    tdt_pool: TdtWorkerPool,
}

struct EncoderRun {
    enc_out: Option<Vec<f32>>,
    joint_enc: Option<Vec<f32>>,
    t_enc: usize,
}

impl<B: Backend> ParakeetTdtEngine<B> {
    /// Streams a Parakeet-TDT-0.6B (v2 or v3) snapshot directly into BF16 Metal weight buffers,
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
        let mut layers_qkv = Vec::with_capacity(config.encoder.n_layers);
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

            let qkv = upload_qkv_bf16(
                &pack,
                id_of(&format!("{p}.self_attn.linear_q.weight"))?,
                id_of(&format!("{p}.self_attn.linear_k.weight"))?,
                id_of(&format!("{p}.self_attn.linear_v.weight"))?,
                device.as_ref(),
            )?;
            layers_qkv.push(plain_weight(qkv.full, 3 * d, d));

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
                attn_q: plain_weight(qkv.q, d, d),
                attn_k: plain_weight(qkv.k, d, d),
                attn_v: plain_weight(qkv.v, d, d),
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

        // 4. Predictor & Joint host weights (compact BF16 bits for L2-resident SIMD matvec)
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
        let predictor = Arc::new(TdtPredictorWeights {
            vocab_plus_blank: config.embed_rows(),
            pred_hidden: ph,
            embed,
            lstm_layers,
        });

        let joint_host = Arc::new(TdtJointHostWeights {
            joint_hidden: jh,
            pred_hidden: ph,
            joint_out: config.joint_output_dim(),
            pred_w_bf16: read_tensor_bf16_bits(&pack, id_of("joint.pred.weight")?)?,
            pred_b: read_tensor_bf16_rounded_f32(&pack, id_of("joint.pred.bias")?)?,
            out_w_bf16: read_tensor_bf16_bits(&pack, id_of("joint.joint_net.2.weight")?)?,
            out_b: read_tensor_bf16_rounded_f32(&pack, id_of("joint.joint_net.2.bias")?)?,
        });

        pack.release_pages();

        let n_tdt_threads = if ph >= 128 && jh >= 128 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 10)
        } else {
            1
        };
        let tdt_pool = TdtWorkerPool::new(
            Arc::clone(&predictor),
            Arc::clone(&joint_host),
            n_tdt_threads,
        );

        let pool = ScratchPool::fine();
        let ops = Ops::new(Arc::clone(&device), pool)?;
        let pipes = PipeCache::new(Arc::clone(&device));

        let use_nax = supports_nax(device.caps()) && d >= 64 && c_sub >= 64;
        let nax_act_elem = Elem::BF16;
        let pos_emb_cache_max_len = POS_EMB_CACHE_MAX_LEN;
        let pos_host = rel_pos_encoding(pos_emb_cache_max_len, d);
        let pos_elem = if use_nax { nax_act_elem } else { Elem::F32 };
        let pos_bytes = host::encode_f32(pos_elem, &pos_host);
        let pos_buf = device.alloc(pos_bytes.len() as u64, BufKind::Weights)?;
        device.write(&pos_buf, 0, &pos_bytes)?;
        let pos_emb_cache = View::new(pos_buf, pos_elem, pos_host.len() as u64);

        Ok(ParakeetTdtEngine {
            config,
            admit,
            bill,
            mel_extractor,
            ops,
            pipes,
            use_nax,
            nax_act_elem,
            pos_emb_cache_max_len,
            pos_emb_cache,
            subsampling,
            layers,
            layers_qkv,
            joint_enc,
            predictor,
            joint_host,
            tdt_pool,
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

        let d = self.config.encoder.d_model as u32;
        let n_heads = self.config.encoder.n_heads as u32;
        let ff_dim = self.config.encoder.ff_dim() as u32;
        let conv_k = self.config.encoder.conv_kernel_size as u32;
        let jh = self.joint_enc.joint_hidden;

        // Upload mel [T0, 128] as F32 scratch.
        let mel_view = self
            .ops
            .scratch(&mut batch, Elem::F32, mel.data.len() as u64)?;
        dev.write(
            &mel_view.buf,
            mel_view.offset,
            &host::encode_f32(Elem::F32, &mel.data),
        )?;

        if self.use_nax {
            let t_enc = subsampling_out_len(mel.n_frames, 3) as u32;
            let sc = ConformerScratch::alloc_nax(
                &self.ops,
                &mut batch,
                t_enc,
                d,
                ff_dim,
                self.nax_act_elem,
            )?;

            // 1. 8x DwStridingSubsampling -> sc.x_a [T_enc, d_model] (F32)
            let got_t_enc = subsampling_metal_nax(
                &self.ops,
                &self.pipes,
                &mut batch,
                &self.subsampling,
                &mel_view,
                mel.n_frames as u32,
                self.nax_act_elem,
                &sc.x_a,
            )?;
            debug_assert_eq!(got_t_enc, t_enc);

            // 2. RelPositionalEncoding [2*T_enc - 1, d_model] (zero-copy GPU slice when <= 512)
            let pos_view = if (t_enc as usize) <= self.pos_emb_cache_max_len {
                let start_row = (self.pos_emb_cache_max_len - (t_enc as usize)) as u64;
                let rows = (2 * (t_enc as usize) - 1) as u64;
                self.pos_emb_cache
                    .slice(start_row * u64::from(d), rows * u64::from(d))
            } else {
                let pos_host = rel_pos_encoding(t_enc as usize, d as usize);
                let pv = self
                    .ops
                    .scratch(&mut batch, self.nax_act_elem, pos_host.len() as u64)?;
                dev.write(
                    &pv.buf,
                    pv.offset,
                    &host::encode_f32(self.nax_act_elem, &pos_host),
                )?;
                pv
            };

            // 3. 24L FastConformer (ping-pong x_a <-> x_b, fused norm_out+norm_ff1, zero ops.copy!)
            let n_layers = self.layers.len();
            let last_direct_joint = want_joint_enc && !want_enc_out;
            for (l, layer) in self.layers.iter().enumerate() {
                let is_last = l + 1 == n_layers;
                let (x_in, x_tmp) = if l % 2 == 0 {
                    (&sc.x_a, &sc.x_b)
                } else {
                    (&sc.x_b, &sc.x_a)
                };
                let x_out = if is_last && last_direct_joint {
                    &sc.norm
                } else {
                    x_tmp
                };
                let next_ff1_norm = if !is_last {
                    let nl = &self.layers[l + 1];
                    Some((&nl.norm_ff1_w, &nl.norm_ff1_b))
                } else {
                    None
                };
                conformer_layer_metal_nax(
                    &self.ops,
                    &self.pipes,
                    &mut batch,
                    layer,
                    &self.layers_qkv[l],
                    &pos_view,
                    t_enc,
                    d,
                    n_heads,
                    ff_dim,
                    conv_k,
                    x_in,
                    x_tmp,
                    x_out,
                    l > 0,
                    next_ff1_norm,
                    &sc,
                )?;
            }

            // Final F32 encoder output view (valid whenever !last_direct_joint).
            let enc_final_view = if n_layers == 0 || n_layers.is_multiple_of(2) {
                &sc.x_a
            } else {
                &sc.x_b
            };

            // 4. Optional joint.enc projection on GPU: [T_enc, d] -> [T_enc, joint_hidden]
            let joint_enc_view = if want_joint_enc {
                let out =
                    self.ops
                        .scratch(&mut batch, Elem::F32, u64::from(t_enc) * u64::from(jh))?;
                if last_direct_joint {
                    launch_nax_matmul_bias(
                        &self.pipes,
                        &mut batch,
                        &self.joint_enc.weight,
                        &sc.norm,
                        &self.joint_enc.bias,
                        t_enc,
                        false,
                        &out,
                    )?;
                } else {
                    let lin = self.ops.scratch(
                        &mut batch,
                        Elem::F32,
                        u64::from(t_enc) * u64::from(jh),
                    )?;
                    self.ops.matmul(
                        &mut batch,
                        &self.joint_enc.weight,
                        enc_final_view,
                        t_enc,
                        &lin,
                    )?;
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
                }
                Some(out)
            } else {
                None
            };

            let ticket = dev.commit(batch);
            dev.wait(ticket)?;

            let enc_out_host = if want_enc_out {
                let mut raw = vec![0u8; (t_enc as usize) * (d as usize) * 4];
                dev.read(&enc_final_view.buf, enc_final_view.offset, &mut raw)?;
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

            return Ok(EncoderRun {
                enc_out: enc_out_host,
                joint_enc: joint_enc_host,
                t_enc: t_enc as usize,
            });
        }

        // SIMD fallback path (non-NAX GPUs / tiny synthetic configs)
        // 1. 8x DwStridingSubsampling -> [T_enc, d_model]
        let (sub_out, t_enc) = subsampling_metal(
            &self.ops,
            &self.pipes,
            &mut batch,
            &self.subsampling,
            &mel_view,
            mel.n_frames as u32,
        )?;

        // 2. RelPositionalEncoding [2*T_enc - 1, d_model] (zero-copy slice when <= 512)
        let pos_view = if (t_enc as usize) <= self.pos_emb_cache_max_len {
            let start_row = (self.pos_emb_cache_max_len - (t_enc as usize)) as u64;
            let rows = (2 * (t_enc as usize) - 1) as u64;
            self.pos_emb_cache
                .slice(start_row * u64::from(d), rows * u64::from(d))
        } else {
            let pos_host = rel_pos_encoding(t_enc as usize, d as usize);
            let pv = self
                .ops
                .scratch(&mut batch, Elem::F32, pos_host.len() as u64)?;
            dev.write(&pv.buf, pv.offset, &host::encode_f32(Elem::F32, &pos_host))?;
            pv
        };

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

    /// Precomputes a [`TokenScriptMask`] for this engine's vocabulary from a list of BCP-47
    /// language tags (e.g. `["en", "el"]`). Returns `None` when no tokens would be masked.
    pub fn build_language_mask<S: AsRef<str>>(&self, languages: &[S]) -> Option<TokenScriptMask> {
        TokenScriptMask::from_languages(
            &self.config.joint.vocabulary,
            self.config.blank_id(),
            languages,
        )
    }

    /// Runs the encoder + TDT greedy decoder starting from precomputed 128-mel features.
    pub fn transcribe_mel(&self, mel: &MelFeatures) -> Result<TranscriptResult> {
        self.transcribe_mel_with_mask(mel, None)
    }

    /// Runs the encoder + TDT greedy decoder starting from precomputed 128-mel features,
    /// applying an optional precomputed [`TokenScriptMask`] to token logits before arg-max.
    pub fn transcribe_mel_with_mask(
        &self,
        mel: &MelFeatures,
        token_mask: Option<&TokenScriptMask>,
    ) -> Result<TranscriptResult> {
        let run = self.run_encoder_internal(mel, false, true)?;
        let enc_proj = run.joint_enc.expect("joint_enc requested");
        self.tdt_pool.decode(
            &enc_proj,
            run.t_enc,
            &self.predictor,
            &self.joint_host,
            &self.config.joint.vocabulary,
            self.config.blank_id(),
            &self.config.durations(),
            self.config.max_symbols(),
            self.config.encoder_frame_sec(),
            token_mask,
        )
    }

    /// End-to-end ASR: extracts 128-mel features from mono 16 kHz `f32` audio, runs the BF16
    /// FastConformer on Metal, and runs the 2L LSTM TDT greedy decoder.
    pub fn transcribe_16k(&self, audio_16k: &[f32]) -> Result<TranscriptResult> {
        self.transcribe_16k_with_mask(audio_16k, None)
    }

    /// End-to-end ASR with an optional precomputed [`TokenScriptMask`] restricting decoded tokens
    /// to the scripts of the user's languages.
    pub fn transcribe_16k_with_mask(
        &self,
        audio_16k: &[f32],
        token_mask: Option<&TokenScriptMask>,
    ) -> Result<TranscriptResult> {
        let mel = self.extract_mel(audio_16k)?;
        self.transcribe_mel_with_mask(&mel, token_mask)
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

    #[test]
    fn tdt_worker_pool_matches_single_thread_exactly() {
        let ph = 128;
        let jh = 128;
        let vocab_size = 16;
        let blank_id = vocab_size;
        let durations = vec![0usize, 1, 2, 3, 4];
        let joint_out = blank_id + 1 + durations.len();
        let vocab: Vec<String> = (0..vocab_size).map(|i| format!("▁t{i}")).collect();

        let det = |len: usize, seed: u32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let x = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 16) as f32
                        / 65535.0;
                    (x * 2.0 - 1.0) * 0.15
                })
                .collect()
        };
        let pred = Arc::new(TdtPredictorWeights {
            vocab_plus_blank: vocab_size + 1,
            pred_hidden: ph,
            embed: det((vocab_size + 1) * ph, 1),
            lstm_layers: vec![
                LstmLayerHost::from_f32(
                    ph,
                    &det(4 * ph * ph, 2),
                    &det(4 * ph * ph, 3),
                    det(4 * ph, 4),
                ),
                LstmLayerHost::from_f32(
                    ph,
                    &det(4 * ph * ph, 5),
                    &det(4 * ph * ph, 6),
                    det(4 * ph, 7),
                ),
            ],
        });
        let joint = Arc::new(TdtJointHostWeights::from_f32(
            jh,
            ph,
            joint_out,
            &det(jh * ph, 8),
            det(jh, 9),
            &det(joint_out * jh, 10),
            det(joint_out, 11),
        ));
        let enc_proj = det(12 * jh, 12);

        let single = tdt_greedy_decode(
            &enc_proj, 12, &pred, &joint, &vocab, blank_id, &durations, 10, 0.08,
        )
        .expect("single");
        let pool = TdtWorkerPool::new(Arc::clone(&pred), Arc::clone(&joint), 4);
        let parallel = pool
            .decode(
                &enc_proj, 12, &pred, &joint, &vocab, blank_id, &durations, 10, 0.08, None,
            )
            .expect("parallel");
        assert_eq!(single, parallel);
    }

    #[test]
    fn sentencepiece_decode_rules_v3_multilingual_specials() {
        let vocab = vec![
            "<unk>".to_string(),
            "<|nospeech|>".to_string(),
            "<pad>".to_string(),
            "<|endoftext|>".to_string(),
            "<|startoftranscript|>".to_string(),
            "<|pnc|>".to_string(),
            "<|emo:happy|>".to_string(),
            "<|de|>".to_string(),
            "<|spltoken29|>".to_string(),
            "▁Grüß".to_string(),
            "▁Gott".to_string(),
            ",".to_string(),
            "▁привет".to_string(),
            "▁καλημέρα".to_string(),
            "!".to_string(),
        ];
        let ids: Vec<usize> = (0..vocab.len()).collect();
        let text = decode_tokens_to_text(&ids, &vocab);
        assert_eq!(text, "Grüß Gott, привет καλημέρα!");
    }

    #[test]
    fn tdt_worker_pool_matches_single_thread_v3_8192_vocab() {
        let ph = 128;
        let jh = 128;
        let vocab_size = 8192;
        let blank_id = vocab_size;
        let durations = vec![0usize, 1, 2, 3, 4];
        let joint_out = blank_id + 1 + durations.len(); // 8198
        let vocab: Vec<String> = (0..vocab_size).map(|i| format!("▁t{i}")).collect();

        let det = |len: usize, seed: u32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let x = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 16) as f32
                        / 65535.0;
                    (x * 2.0 - 1.0) * 0.15
                })
                .collect()
        };
        let pred = Arc::new(TdtPredictorWeights {
            vocab_plus_blank: vocab_size + 1,
            pred_hidden: ph,
            embed: det((vocab_size + 1) * ph, 21),
            lstm_layers: vec![
                LstmLayerHost::from_f32(
                    ph,
                    &det(4 * ph * ph, 22),
                    &det(4 * ph * ph, 23),
                    det(4 * ph, 24),
                ),
                LstmLayerHost::from_f32(
                    ph,
                    &det(4 * ph * ph, 25),
                    &det(4 * ph * ph, 26),
                    det(4 * ph, 27),
                ),
            ],
        });
        let joint = Arc::new(TdtJointHostWeights::from_f32(
            jh,
            ph,
            joint_out,
            &det(jh * ph, 28),
            det(jh, 29),
            &det(joint_out * jh, 30),
            det(joint_out, 31),
        ));
        let enc_proj = det(8 * jh, 32);

        let single = tdt_greedy_decode(
            &enc_proj, 8, &pred, &joint, &vocab, blank_id, &durations, 10, 0.08,
        )
        .expect("single");
        let pool = TdtWorkerPool::new(Arc::clone(&pred), Arc::clone(&joint), 10);
        let parallel = pool
            .decode(
                &enc_proj, 8, &pred, &joint, &vocab, blank_id, &durations, 10, 0.08, None,
            )
            .expect("parallel");
        assert_eq!(single, parallel);
    }

    #[test]
    fn tdt_script_mask_blocks_cyrillic_allows_latin_greek_digits_punct_blank() {
        // Synthetic 1-layer LSTM (H=2), vocab=8, blank_id=8, durations=[0, 1].
        let ph = 2;
        let jh = 4;
        let vocab = vec![
            "▁Стоп".to_string(),  // 0: Cyrillic (highest logit on frame 0)
            "▁Stop".to_string(),  // 1: Latin (2nd highest logit on frame 0)
            ".".to_string(),      // 2: punct (highest on frame 1)
            "▁ναι".to_string(),   // 3: Greek (highest on frame 2)
            "▁Старт".to_string(), // 4: Cyrillic (highest on frame 3)
            "5".to_string(),      // 5: digit (2nd highest on frame 3)
            "▁Вотс".to_string(),  // 6: Cyrillic
            "?".to_string(),      // 7: punct
        ];
        let blank_id = vocab.len(); // 8
        let durations = vec![0usize, 1];
        let joint_out = blank_id + 1 + durations.len(); // 11

        let pred = Arc::new(TdtPredictorWeights {
            vocab_plus_blank: blank_id + 1,
            pred_hidden: ph,
            embed: vec![0.0; (blank_id + 1) * ph],
            lstm_layers: vec![LstmLayerHost::from_f32(
                ph,
                &vec![0.0; 4 * ph * ph],
                &vec![0.0; 4 * ph * ph],
                vec![0.0; 4 * ph],
            )],
        });

        // out_w [11, 4]: each encoder dimension selects logits for one frame!
        // Frame 0 (h=[1,0,0,0]): Cyrillic ▁Стоп = 10.0, Latin ▁Stop = 8.0, blank = 0.0
        // Frame 1 (h=[0,1,0,0]): punct '.' = 9.0
        // Frame 2 (h=[0,0,1,0]): Greek ▁ναι = 9.0, Latin = 1.0
        // Frame 3 (h=[0,0,0,1]): Cyrillic ▁Старт = 10.0, digit '5' = 7.0
        // Frame 4 (h=[0,0,0,0]): blank bias = 2.0 wins
        let mut out_w = vec![0.0_f32; joint_out * jh];
        out_w[0] = 10.0; // ▁Стоп
        out_w[jh] = 8.0; // ▁Stop
        out_w[2 * jh + 1] = 9.0; // .
        out_w[3 * jh + 2] = 9.0; // ▁ναι
        out_w[jh + 2] = 1.0; // ▁Stop
        out_w[4 * jh + 3] = 10.0; // ▁Старт
        out_w[5 * jh + 3] = 7.0; // 5

        let mut out_b = vec![0.0_f32; joint_out];
        out_b[blank_id] = 2.0; // blank wins when h == 0
        out_b[blank_id + 2] = 5.0; // dur = 1 always wins

        let joint = Arc::new(TdtJointHostWeights::from_f32(
            jh,
            ph,
            joint_out,
            &vec![0.0; jh * ph],
            vec![0.0; jh],
            &out_w,
            out_b,
        ));

        let enc_proj = vec![
            1.0, 0.0, 0.0, 0.0, // frame 0
            0.0, 1.0, 0.0, 0.0, // frame 1
            0.0, 0.0, 1.0, 0.0, // frame 2
            0.0, 0.0, 0.0, 1.0, // frame 3
            0.0, 0.0, 0.0, 0.0, // frame 4 -> blank
        ];

        // 1. Unmasked: Cyrillic wins frames 0 and 3.
        let unmasked = tdt_greedy_decode(
            &enc_proj, 5, &pred, &joint, &vocab, blank_id, &durations, 10, 0.08,
        )
        .expect("unmasked");
        assert_eq!(unmasked.token_ids, vec![0, 2, 3, 4]);
        assert_eq!(unmasked.text, "Стоп. ναι Старт");

        // 2. Masked ["en", "el"]: Cyrillic blocked -> frame 0 picks Latin "Stop", frame 1 picks ".",
        //    frame 2 still picks Greek "ναι", frame 3 picks digit "5", frame 4 picks blank.
        let mask_en_el =
            TokenScriptMask::from_languages(&vocab, blank_id, &["en", "el"]).expect("en+el mask");
        let masked_single = tdt_greedy_decode_with_mask(
            &enc_proj,
            5,
            &pred,
            &joint,
            &vocab,
            blank_id,
            &durations,
            10,
            0.08,
            Some(&mask_en_el),
        )
        .expect("masked single");
        assert_eq!(masked_single.token_ids, vec![1, 2, 3, 5]);
        assert_eq!(masked_single.text, "Stop. ναι5");

        // Multi-threaded pool matches single-threaded decode identically with mask.
        let pool = TdtWorkerPool::new(Arc::clone(&pred), Arc::clone(&joint), 4);
        let masked_parallel = pool
            .decode(
                &enc_proj,
                5,
                &pred,
                &joint,
                &vocab,
                blank_id,
                &durations,
                10,
                0.08,
                Some(&mask_en_el),
            )
            .expect("masked parallel");
        assert_eq!(masked_single, masked_parallel);

        // 3. Masked ["en"] only: both Cyrillic and Greek blocked -> frame 2 falls back to blank (bias 2.0 > Latin 1.0).
        let mask_en = TokenScriptMask::from_languages(&vocab, blank_id, &["en"]).expect("en mask");
        let masked_en = tdt_greedy_decode_with_mask(
            &enc_proj,
            5,
            &pred,
            &joint,
            &vocab,
            blank_id,
            &durations,
            10,
            0.08,
            Some(&mask_en),
        )
        .expect("masked en");
        assert_eq!(masked_en.token_ids, vec![1, 2, 5]);
        assert_eq!(masked_en.text, "Stop.5");

        // 4. Pathological all -inf logits never select a masked token (falls back to blank_id).
        let neg_inf = vec![f32::NEG_INFINITY; blank_id + 1];
        assert_eq!(
            select_pred_token(&neg_inf, blank_id, Some(&mask_en_el)),
            blank_id
        );

        // 5. Wrong-sized mask is rejected cleanly.
        let wrong_vocab = vec!["▁Стоп".to_string(), "▁Stop".to_string()];
        let wrong_mask =
            TokenScriptMask::from_languages(&wrong_vocab, 2, &["en"]).expect("wrong mask");
        let err = tdt_greedy_decode_with_mask(
            &enc_proj,
            5,
            &pred,
            &joint,
            &vocab,
            blank_id,
            &durations,
            10,
            0.08,
            Some(&wrong_mask),
        )
        .unwrap_err();
        assert!(matches!(err, ConformerError::Shape(_)));
    }
}
