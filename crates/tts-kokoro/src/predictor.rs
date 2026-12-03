//! Stage 3: `predictor` (`ProsodyPredictor` — `DurationEncoder`, duration projection,
//! monotonic alignment, `shared` BiLSTM, and parallel `F0`/`N` `AdainResBlk1d` branches).

use gpu_rt::{Backend, Elem, View};

use crate::config::{KokoroConfig, MAX_FRAMES_PER_PHONEME};
use crate::error::{KokoroError, Result};
use crate::kernels::{
    AdainResBlk1dGpu, BiLstmGpu, Conv1dGpu, KokoroGpu, LinearGpu, NORM_EPS, TensorLoader,
};

struct DurationStageGpu<B: Backend> {
    bilstm: BiLstmGpu<B>,
    norm_fc: LinearGpu<B>,
}

/// GPU weights for `ProsodyPredictor`.
pub struct PredictorGpu<B: Backend> {
    hidden_dim: usize,
    style_dim: usize,
    max_dur: usize,
    dur_stages: Vec<DurationStageGpu<B>>,
    pred_lstm: BiLstmGpu<B>,
    duration_proj: LinearGpu<B>,
    shared_lstm: BiLstmGpu<B>,
    f0_blocks: [AdainResBlk1dGpu<B>; 3],
    f0_proj: Conv1dGpu<B>,
    n_blocks: [AdainResBlk1dGpu<B>; 3],
    n_proj: Conv1dGpu<B>,
}

impl<B: Backend> PredictorGpu<B> {
    pub fn load(cfg: &KokoroConfig, loader: &TensorLoader<'_>, gpu: &KokoroGpu<B>) -> Result<Self> {
        let h = cfg.hidden_dim;
        let half_h = h / 2;

        let mut dur_stages = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let bilstm =
                loader.load_bilstm(gpu, &format!("predictor.text_encoder.lstms.{}", 2 * i))?;
            let norm_fc = loader.load_linear(
                gpu,
                &format!("predictor.text_encoder.lstms.{}.fc", 2 * i + 1),
                true,
            )?;
            dur_stages.push(DurationStageGpu { bilstm, norm_fc });
        }

        let pred_lstm = loader.load_bilstm(gpu, "predictor.lstm")?;
        let duration_proj =
            loader.load_linear(gpu, "predictor.duration_proj.linear_layer", true)?;
        let shared_lstm = loader.load_bilstm(gpu, "predictor.shared")?;

        let f0_blocks = [
            loader.load_adain_resblk1d(gpu, "predictor.F0.0", h, h, false)?,
            loader.load_adain_resblk1d(gpu, "predictor.F0.1", h, half_h, true)?,
            loader.load_adain_resblk1d(gpu, "predictor.F0.2", half_h, half_h, false)?,
        ];
        let f0_proj = loader.load_plain_conv1d(gpu, "predictor.F0_proj", 1, 1, 0, true)?;

        let n_blocks = [
            loader.load_adain_resblk1d(gpu, "predictor.N.0", h, h, false)?,
            loader.load_adain_resblk1d(gpu, "predictor.N.1", h, half_h, true)?,
            loader.load_adain_resblk1d(gpu, "predictor.N.2", half_h, half_h, false)?,
        ];
        let n_proj = loader.load_plain_conv1d(gpu, "predictor.N_proj", 1, 1, 0, true)?;

        Ok(PredictorGpu {
            hidden_dim: h,
            style_dim: cfg.style_dim,
            max_dur: cfg.max_dur,
            dur_stages,
            pred_lstm,
            duration_proj,
            shared_lstm,
            f0_blocks,
            f0_proj,
            n_blocks,
            n_proj,
        })
    }

    /// Runs `DurationEncoder` + `predictor.lstm` + `duration_proj`, returning
    /// `(d [L, hidden_dim + style_dim], duration_logits [L, max_dur])`.
    pub fn forward_duration(
        &self,
        gpu: &KokoroGpu<B>,
        batch: &mut B::Batch,
        d_en_lt: &View<B>,
        s_dur: &View<B>,
        seq_len: usize,
    ) -> Result<(View<B>, View<B>)> {
        let h = self.hidden_dim;
        let s = self.style_dim;
        let hs = h + s;

        let mut x = gpu.scratch(batch, Elem::F32, (seq_len * hs) as u64)?;
        gpu.concat_style_rows(batch, d_en_lt, s_dur, seq_len, h, s, &x)?;

        for stage in &self.dur_stages {
            let lstm_out = gpu.scratch(batch, Elem::F32, (seq_len * h) as u64)?;
            gpu.bilstm(batch, &stage.bilstm, &x, seq_len, &lstm_out)?;

            let gb = gpu.scratch(batch, Elem::F32, (2 * h) as u64)?;
            gpu.linear(batch, &stage.norm_fc, s_dur, 1, &gb)?;

            let next_x = gpu.scratch(batch, Elem::F32, (seq_len * hs) as u64)?;
            gpu.adalayernorm(
                batch,
                &lstm_out,
                &gb,
                Some(s_dur),
                seq_len,
                h,
                s,
                NORM_EPS,
                &next_x,
            )?;
            x = next_x;
        }

        let x_dur = gpu.scratch(batch, Elem::F32, (seq_len * h) as u64)?;
        gpu.bilstm(batch, &self.pred_lstm, &x, seq_len, &x_dur)?;

        let logits = gpu.scratch(batch, Elem::F32, (seq_len * self.max_dur) as u64)?;
        gpu.linear(batch, &self.duration_proj, &x_dur, seq_len, &logits)?;

        Ok((x, logits))
    }

    /// Runs `F0Ntrain(en [640, T], s_dur [128])`, returning `(F0 [1, 2T], N [1, 2T])`.
    pub fn forward_f0_n(
        &self,
        gpu: &KokoroGpu<B>,
        batch: &mut B::Batch,
        en: &View<B>,
        s_dur: &View<B>,
        t_frames: usize,
    ) -> Result<(View<B>, View<B>)> {
        let h = self.hidden_dim;
        let hs = h + self.style_dim;

        // [640, T] -> [T, 640] -> shared BiLSTM -> [T, 512] -> [512, T]
        let en_lt = gpu.scratch(batch, Elem::F32, (t_frames * hs) as u64)?;
        gpu.transpose_2d(batch, en, hs, t_frames, &en_lt)?;
        let shared_lt = gpu.scratch(batch, Elem::F32, (t_frames * h) as u64)?;
        gpu.bilstm(batch, &self.shared_lstm, &en_lt, t_frames, &shared_lt)?;
        let shared = gpu.scratch(batch, Elem::F32, (h * t_frames) as u64)?;
        gpu.transpose_2d(batch, &shared_lt, t_frames, h, &shared)?;

        // F0 branch
        let (mut f0_x, mut f0_t) = (shared.clone(), t_frames);
        for blk in &self.f0_blocks {
            let (next_x, next_t) = gpu.adain_resblk1d(batch, blk, &f0_x, f0_t, s_dur)?;
            f0_x = next_x;
            f0_t = next_t;
        }
        let f0 = gpu.scratch(batch, Elem::F32, f0_t as u64)?;
        gpu.conv1d(batch, &self.f0_proj, &f0_x, f0_t, &f0)?;

        // N branch
        let (mut n_x, mut n_t) = (shared, t_frames);
        for blk in &self.n_blocks {
            let (next_x, next_t) = gpu.adain_resblk1d(batch, blk, &n_x, n_t, s_dur)?;
            n_x = next_x;
            n_t = next_t;
        }
        let n_out = gpu.scratch(batch, Elem::F32, n_t as u64)?;
        gpu.conv1d(batch, &self.n_proj, &n_x, n_t, &n_out)?;

        Ok((f0, n_out))
    }
}

/// Converts raw `duration_logits [L, max_dur]` into `(pred_dur_raw, pred_dur, alignment_indices)`.
///
/// Matches `SUMMARY.md`:
/// - `dur_raw[i] = sum(sigmoid(logits[i, :])) / speed`
/// - `nan -> 1.0`, `+inf -> 100.0`, `-inf -> 1.0`
/// - `pred_dur[i] = clip(round_ties_even(dur_raw[i]), 1, 100)`
pub fn compute_durations_and_alignment(
    logits: &[f32],
    seq_len: usize,
    max_dur: usize,
    speed: f32,
) -> Result<(Vec<f32>, Vec<u32>, Vec<u32>)> {
    if !speed.is_finite() || speed <= 0.0 {
        return Err(KokoroError::Input(format!(
            "speed must be finite and > 0, got {speed}"
        )));
    }
    if logits.len() != seq_len * max_dur {
        return Err(KokoroError::Shape(format!(
            "duration logits len {} != seq_len({seq_len}) * max_dur({max_dur})",
            logits.len()
        )));
    }

    let mut raw_vec = Vec::with_capacity(seq_len);
    let mut pred_dur = Vec::with_capacity(seq_len);
    let mut total_frames = 0usize;

    for i in 0..seq_len {
        let row = &logits[i * max_dur..(i + 1) * max_dur];
        let mut s = 0.0_f32;
        for &v in row {
            s += if v >= 0.0 {
                1.0 / (1.0 + (-v).exp())
            } else {
                let z = v.exp();
                z / (1.0 + z)
            };
        }
        let mut d = s / speed;
        if d.is_nan() {
            d = 1.0;
        } else if d.is_infinite() {
            d = if d.is_sign_positive() {
                MAX_FRAMES_PER_PHONEME as f32
            } else {
                1.0
            };
        }
        raw_vec.push(d);
        let frames = d
            .round_ties_even()
            .clamp(1.0, MAX_FRAMES_PER_PHONEME as f32) as u32;
        pred_dur.push(frames);
        total_frames += frames as usize;
    }

    let mut indices = Vec::with_capacity(total_frames);
    for (tok_idx, &count) in pred_dur.iter().enumerate() {
        for _ in 0..count {
            indices.push(tok_idx as u32);
        }
    }

    Ok((raw_vec, pred_dur, indices))
}
