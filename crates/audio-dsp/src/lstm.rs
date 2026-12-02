//! Clean-room unidirectional and bidirectional LSTM with PyTorch-layout gates (`i, f, g, o`),
//! stateful single-step + full-sequence execution, CPU twins, and Metal kernels.
//!
//! Gate layout:
//! - `W_ih`: `[4 * H, I]` with rows `[0..H]` = `i`, `[H..2H]` = `f`, `[2H..3H]` = `g`, `[3H..4H]` = `o`.
//! - `W_hh`: `[4 * H, H]` in the same `(i, f, g, o)` block order.
//! - `b_ih`, `b_hh`: optional `[4 * H]`.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::ctx::{AudioDsp, Kdef, check, check_float, count_u32, ty};
use crate::error::{DspError, Result};

const LSTM_INPUT_PROJ_KERNEL: Kdef = Kdef {
    name: "audio_dsp_lstm_input_proj",
    header: "",
    body: include_str!("../msl/lstm_input_proj.metal"),
    inputs: &[
        "x",
        "w_ih",
        "b_ih",
        "b_hh",
        "input_size",
        "gates_dim",
        "seq_len",
    ],
    outputs: &["x_proj"],
};

const LSTM_ACTIVATIONS_HEADER: &str = "\
inline float lstm_safe_sigmoid(float x) {\n\
  if (x >= 0.0f) {\n\
    float z = exp(-x);\n\
    return 1.0f / (1.0f + z);\n\
  } else {\n\
    float z = exp(x);\n\
    return z / (1.0f + z);\n\
  }\n\
}\n\
inline float lstm_safe_tanh(float x) {\n\
  if (x >= 20.0f) return 1.0f;\n\
  if (x <= -20.0f) return -1.0f;\n\
  return tanh(x);\n\
}\n";

const LSTM_RECUR_STEP_KERNEL: Kdef = Kdef {
    name: "audio_dsp_lstm_recur_step",
    header: LSTM_ACTIVATIONS_HEADER,
    body: include_str!("../msl/lstm_recur_step.metal"),
    inputs: &[
        "x_proj",
        "w_hh",
        "h_in",
        "c_in",
        "hidden_size",
        "x_row",
        "y_offset",
    ],
    outputs: &["h_out", "c_out", "y"],
};

/// CPU LSTM parameter bundle (`i, f, g, o` gate order).
#[derive(Clone, Copy, Debug)]
pub struct LstmWeightsCpu<'a> {
    pub input_size: usize,
    pub hidden_size: usize,
    /// `[4 * hidden_size, input_size]` row-major.
    pub w_ih: &'a [f32],
    /// `[4 * hidden_size, hidden_size]` row-major.
    pub w_hh: &'a [f32],
    /// Optional `[4 * hidden_size]`.
    pub b_ih: Option<&'a [f32]>,
    /// Optional `[4 * hidden_size]`.
    pub b_hh: Option<&'a [f32]>,
}

impl LstmWeightsCpu<'_> {
    fn validate(&self) -> Result<()> {
        if self.input_size == 0 || self.hidden_size == 0 {
            return Err(DspError::Shape(format!(
                "lstm input_size ({}) and hidden_size ({}) must be >= 1",
                self.input_size, self.hidden_size
            )));
        }
        let gates = 4 * self.hidden_size;
        if self.w_ih.len() != gates * self.input_size {
            return Err(DspError::Shape(format!(
                "w_ih len {} != 4H*I ({})",
                self.w_ih.len(),
                gates * self.input_size
            )));
        }
        if self.w_hh.len() != gates * self.hidden_size {
            return Err(DspError::Shape(format!(
                "w_hh len {} != 4H*H ({})",
                self.w_hh.len(),
                gates * self.hidden_size
            )));
        }
        if let Some(b) = self.b_ih
            && b.len() != gates
        {
            return Err(DspError::Shape(format!(
                "b_ih len {} != 4H ({gates})",
                b.len()
            )));
        }
        if let Some(b) = self.b_hh
            && b.len() != gates
        {
            return Err(DspError::Shape(format!(
                "b_hh len {} != 4H ({gates})",
                b.len()
            )));
        }
        Ok(())
    }
}

/// CPU LSTM recurrent state `(h, c)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LstmStateCpu {
    pub h: Vec<f32>,
    pub c: Vec<f32>,
}

impl LstmStateCpu {
    pub fn zeros(hidden_size: usize) -> Self {
        LstmStateCpu {
            h: vec![0.0_f32; hidden_size],
            c: vec![0.0_f32; hidden_size],
        }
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

/// CPU twin for a single stateful LSTM step (`x: [I]`), updating `state` `(h, c)` in place.
pub fn lstm_step_cpu(w: &LstmWeightsCpu<'_>, x: &[f32], state: &mut LstmStateCpu) -> Result<()> {
    w.validate()?;
    let inp = w.input_size;
    let h_dim = w.hidden_size;
    if x.len() != inp {
        return Err(DspError::Shape(format!(
            "lstm_step x len {} != input_size ({inp})",
            x.len()
        )));
    }
    if state.h.len() != h_dim || state.c.len() != h_dim {
        return Err(DspError::Shape(format!(
            "lstm state len ({}, {}) != hidden_size ({h_dim})",
            state.h.len(),
            state.c.len()
        )));
    }

    let gates_dim = 4 * h_dim;
    let mut gates = vec![0.0_f32; gates_dim];
    for (k, g_slot) in gates.iter_mut().enumerate() {
        let w_ih_row = &w.w_ih[k * inp..(k + 1) * inp];
        let mut s = 0.0_f32;
        for i in 0..inp {
            s += x[i] * w_ih_row[i];
        }
        if let Some(b) = w.b_ih {
            s += b[k];
        }
        if let Some(b) = w.b_hh {
            s += b[k];
        }
        let w_hh_row = &w.w_hh[k * h_dim..(k + 1) * h_dim];
        let mut rh = 0.0_f32;
        for (&hj, &wj) in state.h.iter().zip(w_hh_row.iter()) {
            rh += hj * wj;
        }
        *g_slot = s + rh;
    }

    for j in 0..h_dim {
        let i_g = safe_sigmoid(gates[j]);
        let f_g = safe_sigmoid(gates[h_dim + j]);
        let g_g = safe_tanh(gates[2 * h_dim + j]);
        let o_g = safe_sigmoid(gates[3 * h_dim + j]);
        let c_new = f_g * state.c[j] + i_g * g_g;
        let h_new = o_g * safe_tanh(c_new);
        state.c[j] = c_new;
        state.h[j] = h_new;
    }
    Ok(())
}

/// CPU twin for a unidirectional LSTM sequence `x [seq_len, I]` -> `y [seq_len, H]`.
/// When `reverse` is true, processes `t = seq_len - 1` down to `0` and writes output into `y[t]`.
pub fn lstm_forward_cpu(
    w: &LstmWeightsCpu<'_>,
    x: &[f32],
    seq_len: usize,
    state: &mut LstmStateCpu,
    reverse: bool,
) -> Result<Vec<f32>> {
    w.validate()?;
    if seq_len == 0 {
        return Err(DspError::Shape("lstm seq_len must be >= 1".into()));
    }
    if x.len() != seq_len * w.input_size {
        return Err(DspError::Shape(format!(
            "lstm x len {} != seq_len({seq_len}) * input_size({})",
            x.len(),
            w.input_size
        )));
    }
    let h_dim = w.hidden_size;
    let mut y = vec![0.0_f32; seq_len * h_dim];
    for step in 0..seq_len {
        let t = if reverse { seq_len - 1 - step } else { step };
        let x_t = &x[t * w.input_size..(t + 1) * w.input_size];
        lstm_step_cpu(w, x_t, state)?;
        y[t * h_dim..(t + 1) * h_dim].copy_from_slice(&state.h);
    }
    Ok(y)
}

/// CPU twin for a bidirectional LSTM sequence `x [seq_len, I]` -> `y [seq_len, 2 * H]`.
/// Output matches PyTorch `nn.LSTM(..., bidirectional=True, batch_first=True)`:
/// `y[t, 0..H] = fwd[t]`, `y[t, H..2H] = bwd[t]`.
pub fn bilstm_forward_cpu(
    fwd: &LstmWeightsCpu<'_>,
    bwd: &LstmWeightsCpu<'_>,
    x: &[f32],
    seq_len: usize,
    fwd_state: &mut LstmStateCpu,
    bwd_state: &mut LstmStateCpu,
) -> Result<Vec<f32>> {
    if fwd.input_size != bwd.input_size || fwd.hidden_size != bwd.hidden_size {
        return Err(DspError::Shape(format!(
            "bilstm fwd ({}->{}) and bwd ({}->{}) dimensions mismatch",
            fwd.input_size, fwd.hidden_size, bwd.input_size, bwd.hidden_size
        )));
    }
    let y_fwd = lstm_forward_cpu(fwd, x, seq_len, fwd_state, false)?;
    let y_bwd = lstm_forward_cpu(bwd, x, seq_len, bwd_state, true)?;
    let h = fwd.hidden_size;
    let mut out = vec![0.0_f32; seq_len * 2 * h];
    for t in 0..seq_len {
        out[t * 2 * h..t * 2 * h + h].copy_from_slice(&y_fwd[t * h..(t + 1) * h]);
        out[t * 2 * h + h..(t + 1) * 2 * h].copy_from_slice(&y_bwd[t * h..(t + 1) * h]);
    }
    Ok(out)
}

/// GPU LSTM weights on device (`i, f, g, o` gate order).
pub struct LstmWeights<'a, B: Backend> {
    pub input_size: usize,
    pub hidden_size: usize,
    /// `[4 * hidden_size, input_size]`.
    pub w_ih: &'a View<B>,
    /// `[4 * hidden_size, hidden_size]`.
    pub w_hh: &'a View<B>,
    /// Optional `[4 * hidden_size]`.
    pub b_ih: Option<&'a View<B>>,
    /// Optional `[4 * hidden_size]`.
    pub b_hh: Option<&'a View<B>>,
}

impl<B: Backend> AudioDsp<B> {
    /// Metal single-step stateful LSTM: `x [I]` + `(h_in, c_in)` (or zero state if `None`)
    /// -> `(h_out, c_out)`. `h_out`/`c_out` must not alias `h_in`/`c_in`.
    #[allow(clippy::too_many_arguments)]
    pub fn lstm_step(
        &self,
        batch: &mut B::Batch,
        w: &LstmWeights<'_, B>,
        x: &View<B>,
        h_in: Option<&View<B>>,
        c_in: Option<&View<B>>,
        h_out: &View<B>,
        c_out: &View<B>,
    ) -> Result<()> {
        let state_e = check_float("h_out", h_out, w.hidden_size as u64)?;
        let dummy_y = self.scratch(batch, state_e, 1)?;
        self.lstm_run_internal(
            batch, w, x, 1, h_in, c_in, h_out, c_out, &dummy_y, false, false, 0, 0,
        )
    }

    /// Metal unidirectional LSTM sequence: `x [seq_len, I]` -> `y [seq_len, H]` + final `(h_out, c_out)`.
    /// If `h_in` and `c_in` are `None`, starts from zero state without reading state buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn lstm_forward(
        &self,
        batch: &mut B::Batch,
        w: &LstmWeights<'_, B>,
        x: &View<B>,
        seq_len: usize,
        h_in: Option<&View<B>>,
        c_in: Option<&View<B>>,
        y: &View<B>,
        h_out: &View<B>,
        c_out: &View<B>,
        reverse: bool,
    ) -> Result<()> {
        if seq_len == 0 {
            return Err(DspError::Shape("lstm seq_len must be >= 1".into()));
        }
        check_float("y", y, (seq_len * w.hidden_size) as u64)?;
        self.lstm_run_internal(
            batch,
            w,
            x,
            seq_len,
            h_in,
            c_in,
            h_out,
            c_out,
            y,
            true,
            reverse,
            w.hidden_size,
            0,
        )
    }

    /// Metal bidirectional LSTM sequence: `x [seq_len, I]` -> `y [seq_len, 2 * H]`
    /// (interleaved `[fwd[t], bwd[t]]` per timestep) + final forward/backward states.
    #[allow(clippy::too_many_arguments)]
    pub fn bilstm_forward(
        &self,
        batch: &mut B::Batch,
        fwd: &LstmWeights<'_, B>,
        bwd: &LstmWeights<'_, B>,
        x: &View<B>,
        seq_len: usize,
        fwd_h_in: Option<&View<B>>,
        fwd_c_in: Option<&View<B>>,
        bwd_h_in: Option<&View<B>>,
        bwd_c_in: Option<&View<B>>,
        y: &View<B>,
        fwd_h_out: &View<B>,
        fwd_c_out: &View<B>,
        bwd_h_out: &View<B>,
        bwd_c_out: &View<B>,
    ) -> Result<()> {
        if fwd.input_size != bwd.input_size || fwd.hidden_size != bwd.hidden_size {
            return Err(DspError::Shape(format!(
                "bilstm fwd ({}->{}) and bwd ({}->{}) dimensions mismatch",
                fwd.input_size, fwd.hidden_size, bwd.input_size, bwd.hidden_size
            )));
        }
        if seq_len == 0 {
            return Err(DspError::Shape("bilstm seq_len must be >= 1".into()));
        }
        let h = fwd.hidden_size;
        check_float("y", y, (seq_len * 2 * h) as u64)?;

        self.lstm_run_internal(
            batch,
            fwd,
            x,
            seq_len,
            fwd_h_in,
            fwd_c_in,
            fwd_h_out,
            fwd_c_out,
            y,
            true,
            false,
            2 * h,
            0,
        )?;
        self.lstm_run_internal(
            batch,
            bwd,
            x,
            seq_len,
            bwd_h_in,
            bwd_c_in,
            bwd_h_out,
            bwd_c_out,
            y,
            true,
            true,
            2 * h,
            h,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lstm_run_internal(
        &self,
        batch: &mut B::Batch,
        w: &LstmWeights<'_, B>,
        x: &View<B>,
        seq_len: usize,
        h_in: Option<&View<B>>,
        c_in: Option<&View<B>>,
        h_out: &View<B>,
        c_out: &View<B>,
        y: &View<B>,
        write_y: bool,
        reverse: bool,
        y_stride: usize,
        y_col_offset: usize,
    ) -> Result<()> {
        if w.input_size == 0 || w.hidden_size == 0 || seq_len == 0 {
            return Err(DspError::Shape(format!(
                "lstm zero dim: T={seq_len}, I={}, H={}",
                w.input_size, w.hidden_size
            )));
        }
        if h_in.is_some() != c_in.is_some() {
            return Err(DspError::InvalidParam(
                "lstm h_in and c_in must either both be Some or both be None".into(),
            ));
        }

        let inp = w.input_size;
        let h_dim = w.hidden_size;
        let gates = 4 * h_dim;

        let xe = check_float("x", x, (seq_len * inp) as u64)?;
        let wih_e = check_float("w_ih", w.w_ih, (gates * inp) as u64)?;
        let whh_e = check_float("w_hh", w.w_hh, (gates * h_dim) as u64)?;
        let state_e = check_float("h_out", h_out, h_dim as u64)?;
        check("c_out", c_out, state_e, h_dim as u64)?;
        let ye = y.elem;
        if !ye.is_float() {
            return Err(DspError::BadType {
                what: "y",
                elem: ye,
            });
        }

        if let (Some(hi), Some(ci)) = (h_in, c_in) {
            check("h_in", hi, state_e, h_dim as u64)?;
            check("c_in", ci, state_e, h_dim as u64)?;
        }

        let (has_bih, bih_view, bih_e) = match w.b_ih {
            Some(b) => (true, b, check_float("b_ih", b, gates as u64)?),
            None => (false, x, xe),
        };
        let (has_bhh, bhh_view, bhh_e) = match w.b_hh {
            Some(b) => (true, b, check_float("b_hh", b, gates as u64)?),
            None => (false, x, xe),
        };

        let inp_u = count_u32("lstm input_size", inp as u64)?;
        let h_u = count_u32("lstm hidden_size", h_dim as u64)?;
        let gates_u = count_u32("lstm 4*H", gates as u64)?;
        let seq_u = count_u32("lstm seq_len", seq_len as u64)?;

        // Stage 1: pre-project W_ih * x[t] + b_ih + b_hh for all t in parallel.
        let x_proj = self.scratch(batch, Elem::F32, (seq_len * gates) as u64)?;
        let proj_pipe = self.pipe(
            &LSTM_INPUT_PROJ_KERNEL,
            &[
                ("HAS_BIH", TemplateValue::Bool(has_bih)),
                ("HAS_BHH", TemplateValue::Bool(has_bhh)),
            ],
            &[
                (xe, false),
                (wih_e, false),
                (bih_e, false),
                (bhh_e, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::F32],
        )?;
        let proj_grid_x = count_u32("lstm proj grid_x", (gates as u64) * 32)?;
        self.launch(
            batch,
            &LSTM_INPUT_PROJ_KERNEL,
            &proj_pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(w.w_ih),
                Arg::Buf(bih_view),
                Arg::Buf(bhh_view),
                Arg::scalar_u32(inp_u),
                Arg::scalar_u32(gates_u),
                Arg::scalar_u32(seq_u),
            ],
            &[&x_proj],
            [proj_grid_x, seq_u, 1],
            [proj_grid_x.min(256), 1, 1],
        )?;

        // Stage 2: recurrent steps over t = 0..seq_len using ping-pong scratch state buffers.
        let step_grid_x = count_u32("lstm step grid_x", (h_dim as u64) * 32)?;
        let step_group = [step_grid_x.min(256), 1, 1];
        let step_ins = [
            (Elem::F32, false),
            (whh_e, false),
            (state_e, false),
            (state_e, false),
            (Elem::U32, true),
            (Elem::U32, true),
            (Elem::U32, true),
        ];
        let step_outs = [state_e, state_e, ye];

        let pipe_nonzero = if h_in.is_some() || seq_len > 1 {
            Some(self.pipe(
                &LSTM_RECUR_STEP_KERNEL,
                &[
                    ("StateT", ty(state_e)),
                    ("OutT", ty(ye)),
                    ("ZERO_STATE", TemplateValue::Bool(false)),
                    ("WRITE_Y", TemplateValue::Bool(write_y)),
                ],
                &step_ins,
                &step_outs,
            )?)
        } else {
            None
        };
        let pipe_zero = if h_in.is_none() {
            Some(self.pipe(
                &LSTM_RECUR_STEP_KERNEL,
                &[
                    ("StateT", ty(state_e)),
                    ("OutT", ty(ye)),
                    ("ZERO_STATE", TemplateValue::Bool(true)),
                    ("WRITE_Y", TemplateValue::Bool(write_y)),
                ],
                &step_ins,
                &step_outs,
            )?)
        } else {
            None
        };

        let ping_pong = if seq_len > 1 {
            let h_a = self.scratch(batch, state_e, h_dim as u64)?;
            let c_a = self.scratch(batch, state_e, h_dim as u64)?;
            let h_b = self.scratch(batch, state_e, h_dim as u64)?;
            let c_b = self.scratch(batch, state_e, h_dim as u64)?;
            Some((h_a, c_a, h_b, c_b))
        } else {
            None
        };
        // Dummy non-aliased state view when step 0 uses ZERO_STATE (never read by kernel).
        let zero_dummy = if h_in.is_none() {
            Some(self.scratch(batch, state_e, 1)?)
        } else {
            None
        };

        for step in 0..seq_len {
            let row = if reverse { seq_len - 1 - step } else { step };
            let y_off = if write_y {
                u32::try_from(row * y_stride + y_col_offset)
                    .map_err(|_| DspError::Shape("lstm y_offset overflow".into()))?
            } else {
                0
            };

            let (cur_h_in, cur_c_in, is_zero): (&View<B>, &View<B>, bool) = if step == 0 {
                match (h_in, c_in) {
                    (Some(hi), Some(ci)) => (hi, ci, false),
                    _ => {
                        let d = zero_dummy.as_ref().expect("zero_dummy");
                        (d, d, true)
                    }
                }
            } else {
                let (h_a, c_a, h_b, c_b) = ping_pong.as_ref().expect("ping_pong");
                if step % 2 == 1 {
                    (h_a, c_a, false)
                } else {
                    (h_b, c_b, false)
                }
            };

            let (cur_h_out, cur_c_out): (&View<B>, &View<B>) = if step == seq_len - 1 {
                (h_out, c_out)
            } else {
                let (h_a, c_a, h_b, c_b) = ping_pong.as_ref().expect("ping_pong");
                if step % 2 == 0 {
                    (h_a, c_a)
                } else {
                    (h_b, c_b)
                }
            };

            let pipe = if is_zero {
                pipe_zero.as_ref().expect("pipe_zero")
            } else {
                pipe_nonzero.as_ref().expect("pipe_nonzero")
            };

            self.launch(
                batch,
                &LSTM_RECUR_STEP_KERNEL,
                pipe,
                &[
                    Arg::Buf(&x_proj),
                    Arg::Buf(w.w_hh),
                    Arg::Buf(cur_h_in),
                    Arg::Buf(cur_c_in),
                    Arg::scalar_u32(h_u),
                    Arg::scalar_u32(row as u32),
                    Arg::scalar_u32(y_off),
                ],
                &[cur_h_out, cur_c_out, y],
                [step_grid_x, 1, 1],
                step_group,
            )?;
        }

        Ok(())
    }
}
