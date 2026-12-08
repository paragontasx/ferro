//! Clean-room Metal Fish S1 DAC 44.1 kHz neural audio codec (causal streaming decoder +
//! lazy on-demand reference encoder + WAV loader).
//!
//! Hop length: `2048` samples @ `44,100 Hz` (`46.44 ms/frame`, `21.533 Hz`):
//! - Decoder: 10-codebook VQ (`c0` semantic 4096 + `c1..c9` residual 1024) -> 8L windowed
//!   transformer (`window=128`) -> 2× (`ConvTranspose1d(s=2, k=2)` + `ConvNeXt`) ->
//!   `Conv1d(1024->1536, k=7)` -> 4× (`Snake1d` + `ConvTranspose1d(s=[8,8,4,2])` + 3×
//!   `ResidualUnit(d=[1,3,9])`) -> `Snake1d(96)` -> `Conv1d(96->1, k=7)` -> `tanh`.
//! - Encoder (loaded lazily on voice-cache miss and dropped immediately after encoding):
//!   `Conv1d(1->64, k=7)` -> 4× (3× `ResidualUnit(d=[1,3,9])` + `Snake1d` +
//!   `Conv1d(s=[2,4,8,8])`, with 4L windowed transformer `window=512` at stage 4) ->
//!   `Snake1d(1024)` -> `Conv1d(1024->1024, k=3)` -> 2× (`Conv1d(s=2, k=2)` + `ConvNeXt`) ->
//!   8L windowed transformer (`window=128`) -> L2-normalized semantic + 9-stage residual VQ.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use audio_dsp::resample::RationalResampler;
use gpu_rt::{Backend, Elem, View};
use ops::PlainWeight;
use safetensors_mmap::{Shard, TensorEntry};

use crate::config::{
    MAX_REFERENCE_AUDIO_SECS, NATIVE_SAMPLE_RATE, NUM_CODEBOOKS, SAMPLES_PER_FRAME,
};
use crate::error::{Drama3Error, Result};
use crate::kernels::{Drama3Gpu, read_entry_f32};

const DAC_DIM: usize = 1024;
const DAC_HEADS: usize = 16;
const DAC_FFN_INTER: usize = 3072;
const DAC_PRE_POST_LAYERS: usize = 8;
const DAC_PRE_POST_WINDOW: usize = 128;
const DAC_ENC_TRANS_LAYERS: usize = 4;
const DAC_ENC_TRANS_WINDOW: usize = 512;
const DAC_TRANS_EPS: f32 = 1e-5;
const DAC_CNX_EPS: f32 = 1e-6;
const DAC_DILATIONS: [u32; 3] = [1, 3, 9];
const DECODER_RATES: [u32; 4] = [8, 8, 4, 2];
const ENCODER_RATES: [u32; 4] = [2, 4, 8, 8];

/// Helper index over a single opened `codec.safetensors` shard.
struct CodecReader<'a> {
    shard: &'a Shard,
    map: HashMap<&'a str, &'a TensorEntry>,
}

impl<'a> CodecReader<'a> {
    fn new(shard: &'a Shard) -> Self {
        let mut map = HashMap::with_capacity(shard.tensors().len());
        for entry in shard.tensors() {
            map.insert(entry.name.as_str(), entry);
        }
        Self { shard, map }
    }

    fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let entry = self
            .map
            .get(name)
            .ok_or_else(|| Drama3Error::Codec(format!("codec.safetensors missing `{name}`")))?;
        read_entry_f32(self.shard, entry)
    }

    fn upload_f32<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        name: &str,
    ) -> Result<(View<B>, Vec<usize>)> {
        let (vals, shape) = self.read_f32(name)?;
        Ok((gpu.upload_f32(&vals)?, shape))
    }

    /// Reads weight-normed tensor (`g` over dim 0, `v` `[d0, d1, k]`) and returns folded `[d0, d1, k]` F32.
    fn read_wn_folded(&self, g_name: &str, v_name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (g, g_shape) = self.read_f32(g_name)?;
        let (v, v_shape) = self.read_f32(v_name)?;
        let d0 = v_shape
            .first()
            .copied()
            .ok_or_else(|| Drama3Error::Codec(format!("empty shape on `{v_name}`")))?;
        if g.len() != d0 {
            return Err(Drama3Error::Codec(format!(
                "weight_norm dim0 mismatch: `{g_name}` {:?} vs `{v_name}` {:?}",
                g_shape, v_shape
            )));
        }
        let inner = v.len() / d0;
        let mut out = vec![0.0f32; v.len()];
        for i in 0..d0 {
            let src = &v[i * inner..(i + 1) * inner];
            let dst = &mut out[i * inner..(i + 1) * inner];
            let norm = src
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt();
            let scale = (f64::from(g[i]) / norm.max(1e-12)) as f32;
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s * scale;
            }
        }
        Ok((out, v_shape))
    }

    fn load_wn_conv<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        prefix: &str,
        stride: u32,
        dilation: u32,
        groups: u32,
    ) -> Result<DacConv1d<B>> {
        let (w, shape) = self.read_wn_folded(
            &format!("{prefix}.parametrizations.weight.original0"),
            &format!("{prefix}.parametrizations.weight.original1"),
        )?;
        let (bias, _) = self.read_f32(&format!("{prefix}.bias"))?;
        if shape.len() != 3 {
            return Err(Drama3Error::Codec(format!(
                "`{prefix}` expected 3D conv weight, got {shape:?}"
            )));
        }
        let c_out = shape[0] as u32;
        let c_in = (shape[1] as u32) * groups;
        let k_size = shape[2] as u32;
        DacConv1d::from_f32(
            gpu, &w, &bias, c_in, c_out, k_size, stride, dilation, groups,
        )
    }

    fn load_plain_conv<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        prefix: &str,
        stride: u32,
        dilation: u32,
        groups: u32,
    ) -> Result<DacConv1d<B>> {
        let (w, shape) = self.read_f32(&format!("{prefix}.weight"))?;
        let (bias, _) = self.read_f32(&format!("{prefix}.bias"))?;
        if shape.len() != 3 {
            return Err(Drama3Error::Codec(format!(
                "`{prefix}` expected 3D conv weight, got {shape:?}"
            )));
        }
        let c_out = shape[0] as u32;
        let c_in = (shape[1] as u32) * groups;
        let k_size = shape[2] as u32;
        DacConv1d::from_f32(
            gpu, &w, &bias, c_in, c_out, k_size, stride, dilation, groups,
        )
    }

    fn load_wn_conv_t<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        prefix: &str,
        stride: u32,
    ) -> Result<DacConvTranspose1d<B>> {
        let (w, shape) = self.read_wn_folded(
            &format!("{prefix}.parametrizations.weight.original0"),
            &format!("{prefix}.parametrizations.weight.original1"),
        )?;
        let (bias, _) = self.read_f32(&format!("{prefix}.bias"))?;
        if shape.len() != 3 {
            return Err(Drama3Error::Codec(format!(
                "`{prefix}` expected 3D convT weight, got {shape:?}"
            )));
        }
        DacConvTranspose1d::from_f32(
            gpu,
            &w,
            &bias,
            shape[0] as u32,
            shape[1] as u32,
            shape[2] as u32,
            stride,
        )
    }

    fn load_plain_conv_t<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        prefix: &str,
        stride: u32,
    ) -> Result<DacConvTranspose1d<B>> {
        let (w, shape) = self.read_f32(&format!("{prefix}.weight"))?;
        let (bias, _) = self.read_f32(&format!("{prefix}.bias"))?;
        if shape.len() != 3 {
            return Err(Drama3Error::Codec(format!(
                "`{prefix}` expected 3D convT weight, got {shape:?}"
            )));
        }
        DacConvTranspose1d::from_f32(
            gpu,
            &w,
            &bias,
            shape[0] as u32,
            shape[1] as u32,
            shape[2] as u32,
            stride,
        )
    }

    fn load_plain_linear<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        prefix: &str,
        out_f: u32,
        in_f: u32,
    ) -> Result<PlainWeight<B>> {
        let (w, shape) = self.upload_f32(gpu, &format!("{prefix}.weight"))?;
        if shape != [out_f as usize, in_f as usize] {
            return Err(Drama3Error::Codec(format!(
                "`{prefix}.weight` shape {shape:?} != [{out_f}, {in_f}]"
            )));
        }
        let pw = PlainWeight {
            w,
            groups: 1,
            out_features: out_f,
            in_features: in_f,
        };
        pw.check()?;
        Ok(pw)
    }

    fn load_residual_unit<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        prefix: &str,
        dilation: u32,
    ) -> Result<DacResidualUnit<B>> {
        let (alpha1, _) = self.upload_f32(gpu, &format!("{prefix}.block.0.alpha"))?;
        let conv1 = self.load_wn_conv(gpu, &format!("{prefix}.block.1.conv"), 1, dilation, 1)?;
        let (alpha2, _) = self.upload_f32(gpu, &format!("{prefix}.block.2.alpha"))?;
        let conv2 = self.load_wn_conv(gpu, &format!("{prefix}.block.3.conv"), 1, 1, 1)?;
        Ok(DacResidualUnit {
            alpha1,
            conv1,
            alpha2,
            conv2,
        })
    }

    fn load_convnext<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        prefix: &str,
    ) -> Result<DacConvNeXt<B>> {
        let dwconv =
            self.load_plain_conv(gpu, &format!("{prefix}.dwconv.conv"), 1, 1, DAC_DIM as u32)?;
        let (norm_w, _) = self.upload_f32(gpu, &format!("{prefix}.norm.weight"))?;
        let (norm_b, _) = self.upload_f32(gpu, &format!("{prefix}.norm.bias"))?;
        let pwconv1 =
            self.load_plain_linear(gpu, &format!("{prefix}.pwconv1"), 4096, DAC_DIM as u32)?;
        let (pwconv1_b, _) = self.upload_f32(gpu, &format!("{prefix}.pwconv1.bias"))?;
        let pwconv2 =
            self.load_plain_linear(gpu, &format!("{prefix}.pwconv2"), DAC_DIM as u32, 4096)?;
        let (pwconv2_b, _) = self.upload_f32(gpu, &format!("{prefix}.pwconv2.bias"))?;
        let (gamma, _) = self.upload_f32(gpu, &format!("{prefix}.gamma"))?;
        Ok(DacConvNeXt {
            dwconv,
            norm_w,
            norm_b,
            pwconv1,
            pwconv1_b,
            pwconv2,
            pwconv2_b,
            gamma,
        })
    }

    fn load_windowed_transformer<B: Backend>(
        &self,
        gpu: &Drama3Gpu<B>,
        prefix: &str,
        num_layers: usize,
        window_size: usize,
    ) -> Result<WindowedTransformer<B>> {
        let (freqs_cis, fc_shape) = self.upload_f32(gpu, &format!("{prefix}.freqs_cis"))?;
        let max_pos = fc_shape
            .first()
            .copied()
            .ok_or_else(|| Drama3Error::Codec(format!("bad freqs_cis on `{prefix}`")))?;
        let (norm_w, _) = self.upload_f32(gpu, &format!("{prefix}.norm.weight"))?;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let lp = format!("{prefix}.layers.{i}");
            let (attn_norm, _) = self.upload_f32(gpu, &format!("{lp}.attention_norm.weight"))?;
            let wqkv = self.load_plain_linear(
                gpu,
                &format!("{lp}.attention.wqkv"),
                (3 * DAC_DIM) as u32,
                DAC_DIM as u32,
            )?;
            let wo = self.load_plain_linear(
                gpu,
                &format!("{lp}.attention.wo"),
                DAC_DIM as u32,
                DAC_DIM as u32,
            )?;
            let (attn_gamma, _) =
                self.upload_f32(gpu, &format!("{lp}.attention_layer_scale.gamma"))?;
            let (ffn_norm, _) = self.upload_f32(gpu, &format!("{lp}.ffn_norm.weight"))?;
            let w1 = self.load_plain_linear(
                gpu,
                &format!("{lp}.feed_forward.w1"),
                DAC_FFN_INTER as u32,
                DAC_DIM as u32,
            )?;
            let w2 = self.load_plain_linear(
                gpu,
                &format!("{lp}.feed_forward.w2"),
                DAC_DIM as u32,
                DAC_FFN_INTER as u32,
            )?;
            let w3 = self.load_plain_linear(
                gpu,
                &format!("{lp}.feed_forward.w3"),
                DAC_FFN_INTER as u32,
                DAC_DIM as u32,
            )?;
            let (ffn_gamma, _) = self.upload_f32(gpu, &format!("{lp}.ffn_layer_scale.gamma"))?;
            layers.push(WinTransLayer {
                attn_norm,
                wqkv,
                wo,
                attn_gamma,
                ffn_norm,
                w1,
                w2,
                w3,
                ffn_gamma,
            });
        }
        Ok(WindowedTransformer {
            layers,
            norm_w,
            freqs_cis,
            max_pos,
            window_size,
        })
    }

    fn load_vq_decode_table(&self, prefix: &str) -> Result<VqDecodeTable> {
        let (codebook, cb_shape) = self.read_f32(&format!("{prefix}.codebook.weight"))?;
        if cb_shape.len() != 2 {
            return Err(Drama3Error::Codec(format!(
                "`{prefix}.codebook.weight` expected 2D, got {cb_shape:?}"
            )));
        }
        let (out_w, out_shape) = self.read_wn_folded(
            &format!("{prefix}.out_proj.weight_g"),
            &format!("{prefix}.out_proj.weight_v"),
        )?;
        let (out_b, _) = self.read_f32(&format!("{prefix}.out_proj.bias"))?;
        if out_shape.len() != 3
            || out_shape[0] != DAC_DIM
            || out_shape[1] != cb_shape[1]
            || out_shape[2] != 1
        {
            return Err(Drama3Error::Codec(format!(
                "`{prefix}.out_proj` unexpected shape {out_shape:?}"
            )));
        }
        Ok(VqDecodeTable {
            vocab_size: cb_shape[0],
            codebook_dim: cb_shape[1],
            codebook,
            out_proj_w: out_w,
            out_proj_b: out_b,
        })
    }

    fn load_vq_encode_table(&self, prefix: &str) -> Result<VqEncodeTable> {
        let dec = self.load_vq_decode_table(prefix)?;
        let (in_w, in_shape) = self.read_wn_folded(
            &format!("{prefix}.in_proj.weight_g"),
            &format!("{prefix}.in_proj.weight_v"),
        )?;
        let (in_b, _) = self.read_f32(&format!("{prefix}.in_proj.bias"))?;
        if in_shape.len() != 3
            || in_shape[0] != dec.codebook_dim
            || in_shape[1] != DAC_DIM
            || in_shape[2] != 1
        {
            return Err(Drama3Error::Codec(format!(
                "`{prefix}.in_proj` unexpected shape {in_shape:?}"
            )));
        }
        // Precompute L2-normalized codebook rows for fast nearest-neighbor cosine search.
        let d = dec.codebook_dim;
        let mut cb_norm = vec![0.0f32; dec.codebook.len()];
        for r in 0..dec.vocab_size {
            let src = &dec.codebook[r * d..(r + 1) * d];
            let dst = &mut cb_norm[r * d..(r + 1) * d];
            let inv = (src.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12)).recip();
            for (o, &s) in dst.iter_mut().zip(src.iter()) {
                *o = s * inv;
            }
        }
        Ok(VqEncodeTable {
            dec,
            cb_norm,
            in_proj_w: in_w,
            in_proj_b: in_b,
        })
    }
}

/// Host-resident codebook + `out_proj` table (`~75 KB` per codebook; decoding 16 frames takes `< 20 us`).
#[derive(Clone)]
pub(crate) struct VqDecodeTable {
    vocab_size: usize,
    codebook_dim: usize,
    codebook: Vec<f32>,
    out_proj_w: Vec<f32>, // [1024, 8]
    out_proj_b: Vec<f32>, // [1024]
}

impl VqDecodeTable {
    /// Accumulates `out_proj(codebook[code]) + bias` into `z_ncl [1024, n_frames]` at frame `f`.
    fn accumulate_frame(&self, code: u32, z_ncl: &mut [f32], f: usize, n_frames: usize) {
        let idx = (code as usize).min(self.vocab_size - 1);
        let d = self.codebook_dim;
        let emb = &self.codebook[idx * d..(idx + 1) * d];
        for c in 0..DAC_DIM {
            let w_row = &self.out_proj_w[c * d..(c + 1) * d];
            let mut acc = self.out_proj_b[c];
            for k in 0..d {
                acc += w_row[k] * emb[k];
            }
            z_ncl[c * n_frames + f] += acc;
        }
    }
}

struct VqEncodeTable {
    dec: VqDecodeTable,
    cb_norm: Vec<f32>,
    in_proj_w: Vec<f32>, // [8, 1024]
    in_proj_b: Vec<f32>, // [8]
}

impl VqEncodeTable {
    /// Encodes one residual frame `z_frame [1024]` -> `(best_code, reconstructed_z_q [1024])`.
    fn encode_frame(&self, z_frame: &[f32], z_q_out: &mut [f32]) -> u32 {
        let d = self.dec.codebook_dim;
        let mut z_e = [0.0f32; 8];
        for (k, ze_k) in z_e.iter_mut().enumerate().take(d) {
            let w_row = &self.in_proj_w[k * DAC_DIM..(k + 1) * DAC_DIM];
            let mut acc = self.in_proj_b[k];
            for c in 0..DAC_DIM {
                acc += w_row[c] * z_frame[c];
            }
            *ze_k = acc;
        }
        let inv = (z_e.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12)).recip();
        for v in &mut z_e {
            *v *= inv;
        }
        // Maximize dot product between unit-norm `z_e` and unit-norm `cb_norm` (= minimize L2 dist).
        let mut best_code = 0usize;
        let mut best_dot = f32::NEG_INFINITY;
        for r in 0..self.dec.vocab_size {
            let row = &self.cb_norm[r * d..(r + 1) * d];
            let mut dot = 0.0f32;
            for k in 0..d {
                dot += z_e[k] * row[k];
            }
            if dot > best_dot {
                best_dot = dot;
                best_code = r;
            }
        }
        // Reconstruct unnormalized `out_proj(codebook[best_code]) + bias` to subtract from residual.
        let emb = &self.dec.codebook[best_code * d..(best_code + 1) * d];
        for (c, out_c) in z_q_out.iter_mut().enumerate().take(DAC_DIM) {
            let w_row = &self.dec.out_proj_w[c * d..(c + 1) * d];
            let mut acc = self.dec.out_proj_b[c];
            for k in 0..d {
                acc += w_row[k] * emb[k];
            }
            *out_c = acc;
        }
        best_code as u32
    }
}

pub(crate) struct DacConv1d<B: Backend> {
    pub weight: View<B>,
    pub bias: View<B>,
    pub c_in: u32,
    pub c_out: u32,
    pub k_size: u32,
    pub stride: u32,
    pub dilation: u32,
    pub groups: u32,
}

impl<B: Backend> DacConv1d<B> {
    /// Uploads `w` (`[c_out, c_in / groups, k_size]`), repacking `groups == 1` weights into
    /// `[k_size, c_out, c_in]` for the tiled `simdgroup_matrix` kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32(
        gpu: &Drama3Gpu<B>,
        w: &[f32],
        bias: &[f32],
        c_in: u32,
        c_out: u32,
        k_size: u32,
        stride: u32,
        dilation: u32,
        groups: u32,
    ) -> Result<Self> {
        let weight = if groups == 1 {
            let co_u = c_out as usize;
            let ci_u = c_in as usize;
            let k_u = k_size as usize;
            let mut repacked = vec![0.0f32; k_u * co_u * ci_u];
            for co in 0..co_u {
                for ci in 0..ci_u {
                    let src_base = (co * ci_u + ci) * k_u;
                    for kt in 0..k_u {
                        repacked[(kt * co_u + co) * ci_u + ci] = w[src_base + kt];
                    }
                }
            }
            gpu.upload_f32(&repacked)?
        } else {
            gpu.upload_f32(w)?
        };
        Ok(Self {
            weight,
            bias: gpu.upload_f32(bias)?,
            c_in,
            c_out,
            k_size,
            stride,
            dilation,
            groups,
        })
    }

    pub fn pad_left(&self) -> u32 {
        let k_eff = (self.k_size - 1) * self.dilation + 1;
        k_eff.saturating_sub(self.stride)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_conv(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        hist: &View<B>,
        out: &View<B>,
        in_len: u32,
        hist_len: u32,
        out_len: u32,
        pad_left: u32,
    ) -> Result<()> {
        if self.groups == 1 {
            gpu.dac_conv1d_tiled(
                batch,
                x,
                hist,
                &self.weight,
                &self.bias,
                out,
                self.c_in,
                self.c_out,
                in_len,
                hist_len,
                out_len,
                self.k_size,
                self.stride,
                self.dilation,
                pad_left,
            )
        } else {
            gpu.dac_conv1d(
                batch,
                x,
                hist,
                &self.weight,
                &self.bias,
                out,
                self.c_in,
                self.c_out,
                in_len,
                hist_len,
                out_len,
                self.k_size,
                self.stride,
                self.dilation,
                self.groups,
                pad_left,
            )
        }
    }

    /// Runs streaming causal conv1d reading/updating `hist_slot` (`[c_in, pad_left]`).
    pub fn forward_streaming(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        in_len: u32,
        hist_slot: Option<&mut View<B>>,
    ) -> Result<View<B>> {
        let pl = self.pad_left();
        let out_len = in_len / self.stride;
        let out = gpu.lease(batch, Elem::F32, u64::from(self.c_out) * u64::from(out_len))?;
        if let Some(hist) = hist_slot {
            if pl > 0 {
                self.dispatch_conv(gpu, batch, x, hist, &out, in_len, pl, out_len, pl)?;
                let hist_next =
                    gpu.lease(batch, Elem::F32, u64::from(self.c_in) * u64::from(pl))?;
                gpu.dac_update_hist(batch, hist, x, &hist_next, self.c_in, pl, in_len)?;
                gpu.copy_view(batch, &hist_next, hist)?;
            } else {
                self.dispatch_conv(gpu, batch, x, x, &out, in_len, 0, out_len, 0)?;
            }
        } else {
            // Offline (zero left padding)
            self.dispatch_conv(gpu, batch, x, x, &out, in_len, 0, out_len, pl)?;
        }
        Ok(out)
    }
}

pub(crate) struct DacConvTranspose1d<B: Backend> {
    pub weight: View<B>,
    pub bias: View<B>,
    pub c_in: u32,
    pub c_out: u32,
    pub k_size: u32,
    pub stride: u32,
    pub max_taps: u32,
}

impl<B: Backend> DacConvTranspose1d<B> {
    /// Uploads `w` (`[c_in, c_out, k_size]`) repacked into polyphase `[stride, max_taps, c_out, c_in]`.
    pub fn from_f32(
        gpu: &Drama3Gpu<B>,
        w: &[f32],
        bias: &[f32],
        c_in: u32,
        c_out: u32,
        k_size: u32,
        stride: u32,
    ) -> Result<Self> {
        let max_taps = k_size.div_ceil(stride);
        let st_u = stride as usize;
        let mt_u = max_taps as usize;
        let co_u = c_out as usize;
        let ci_u = c_in as usize;
        let k_u = k_size as usize;
        let mut poly = vec![0.0f32; st_u * mt_u * co_u * ci_u];
        for phase in 0..st_u {
            for j in 0..mt_u {
                let ki = phase + j * st_u;
                if ki < k_u {
                    let dst_tap = (phase * mt_u + j) * co_u * ci_u;
                    for co in 0..co_u {
                        for ci in 0..ci_u {
                            poly[dst_tap + co * ci_u + ci] = w[(ci * co_u + co) * k_u + ki];
                        }
                    }
                }
            }
        }
        Ok(Self {
            weight: gpu.upload_f32(&poly)?,
            bias: gpu.upload_f32(bias)?,
            c_in,
            c_out,
            k_size,
            stride,
            max_taps,
        })
    }

    pub fn overlap_len(&self) -> u32 {
        self.k_size.saturating_sub(self.stride)
    }

    /// Runs causal streaming transposed conv1d emitting `in_len * stride` samples and updating `ov_slot`.
    pub fn forward_streaming(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        in_len: u32,
        ov_slot: Option<&mut View<B>>,
    ) -> Result<View<B>> {
        let out_len = in_len * self.stride;
        let ov_len = self.overlap_len();
        let full_len = out_len + ov_len;
        let full = gpu.lease(
            batch,
            Elem::F32,
            u64::from(self.c_out) * u64::from(full_len),
        )?;
        gpu.dac_conv_transpose1d_poly(
            batch,
            x,
            &self.weight,
            &self.bias,
            &full,
            self.c_in,
            self.c_out,
            in_len,
            full_len,
            self.stride,
            self.max_taps,
        )?;
        if ov_len == 0 {
            return Ok(full);
        }
        let y_out = gpu.lease(batch, Elem::F32, u64::from(self.c_out) * u64::from(out_len))?;
        if let Some(ov) = ov_slot {
            let next_ov = gpu.lease(batch, Elem::F32, u64::from(self.c_out) * u64::from(ov_len))?;
            gpu.dac_overlap_step(
                batch, &full, ov, &self.bias, &y_out, &next_ov, self.c_out, out_len, ov_len,
            )?;
            gpu.copy_view(batch, &next_ov, ov)?;
        } else {
            let dummy_ov =
                gpu.lease(batch, Elem::F32, u64::from(self.c_out) * u64::from(ov_len))?;
            gpu.zero_f32(batch, &dummy_ov)?;
            let next_ov = gpu.lease(batch, Elem::F32, u64::from(self.c_out) * u64::from(ov_len))?;
            gpu.dac_overlap_step(
                batch, &full, &dummy_ov, &self.bias, &y_out, &next_ov, self.c_out, out_len, ov_len,
            )?;
        }
        Ok(y_out)
    }
}

pub(crate) struct DacResidualUnit<B: Backend> {
    pub alpha1: View<B>,
    pub conv1: DacConv1d<B>,
    pub alpha2: View<B>,
    pub conv2: DacConv1d<B>,
}

impl<B: Backend> DacResidualUnit<B> {
    pub fn forward_streaming(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        t_len: u32,
        hist_conv1: Option<&mut View<B>>,
    ) -> Result<View<B>> {
        let ch = self.conv1.c_in;
        let n = u64::from(ch) * u64::from(t_len);
        let s1 = gpu.lease(batch, Elem::F32, n)?;
        gpu.dac_snake1d(batch, x, &self.alpha1, &s1, ch, t_len)?;
        let c1 = self
            .conv1
            .forward_streaming(gpu, batch, &s1, t_len, hist_conv1)?;
        let s2 = gpu.lease(batch, Elem::F32, n)?;
        gpu.dac_snake1d(batch, &c1, &self.alpha2, &s2, ch, t_len)?;
        // conv2 has k=1, stride=1, dilation=1 -> pad_left = 0 (stateless!)
        let c2 = self.conv2.forward_streaming(gpu, batch, &s2, t_len, None)?;
        let out = gpu.lease(batch, Elem::F32, n)?;
        gpu.add_res(batch, x, &c2, &out, n as u32)?;
        Ok(out)
    }
}

pub(crate) struct DacConvNeXt<B: Backend> {
    pub dwconv: DacConv1d<B>,
    pub norm_w: View<B>,
    pub norm_b: View<B>,
    pub pwconv1: PlainWeight<B>,
    pub pwconv1_b: View<B>,
    pub pwconv2: PlainWeight<B>,
    pub pwconv2_b: View<B>,
    pub gamma: View<B>,
}

impl<B: Backend> DacConvNeXt<B> {
    /// Input & output are NCL `[1024, t_len]`.
    pub fn forward_streaming(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        t_len: u32,
        hist_dw: Option<&mut View<B>>,
    ) -> Result<View<B>> {
        let dim = DAC_DIM as u32;
        let n = u64::from(dim) * u64::from(t_len);
        let h_ncl = self
            .dwconv
            .forward_streaming(gpu, batch, x, t_len, hist_dw)?;
        // NCL [1024, T] -> NLC [T, 1024]
        let h_nlc = gpu.lease(batch, Elem::F32, n)?;
        gpu.transpose_2d(batch, &h_ncl, &h_nlc, dim, t_len)?;
        let x_nlc = gpu.lease(batch, Elem::F32, n)?;
        gpu.transpose_2d(batch, x, &x_nlc, dim, t_len)?;

        let ln_out = gpu.lease(batch, Elem::F32, n)?;
        gpu.layernorm(
            batch,
            &h_nlc,
            &self.norm_w,
            &self.norm_b,
            &ln_out,
            t_len,
            dim,
            DAC_CNX_EPS,
        )?;

        let pw1 = gpu.lease(batch, Elem::F32, u64::from(t_len) * 4096)?;
        gpu.ops.matmul(batch, &self.pwconv1, &ln_out, t_len, &pw1)?;
        let act = gpu.lease(batch, Elem::F32, u64::from(t_len) * 4096)?;
        gpu.bias_gelu(batch, &pw1, &self.pwconv1_b, &act, t_len, 4096)?;

        let pw2 = gpu.lease(batch, Elem::F32, n)?;
        gpu.ops.matmul(batch, &self.pwconv2, &act, t_len, &pw2)?;
        let res_nlc = gpu.lease(batch, Elem::F32, n)?;
        gpu.bias_layer_scale_add(
            batch,
            &x_nlc,
            &pw2,
            &self.pwconv2_b,
            &self.gamma,
            &res_nlc,
            t_len,
            dim,
        )?;
        let out_ncl = gpu.lease(batch, Elem::F32, n)?;
        gpu.transpose_2d(batch, &res_nlc, &out_ncl, t_len, dim)?;
        Ok(out_ncl)
    }
}

struct WinTransLayer<B: Backend> {
    attn_norm: View<B>,
    wqkv: PlainWeight<B>,
    wo: PlainWeight<B>,
    attn_gamma: View<B>,
    ffn_norm: View<B>,
    w1: PlainWeight<B>,
    w2: PlainWeight<B>,
    w3: PlainWeight<B>,
    ffn_gamma: View<B>,
}

struct WindowedTransformer<B: Backend> {
    layers: Vec<WinTransLayer<B>>,
    norm_w: View<B>,
    freqs_cis: View<B>, // [max_pos, 32, 2] F32
    max_pos: usize,
    window_size: usize,
}

/// Persistent pre-RoPE sliding-window KV cache for a [`WindowedTransformer`].
pub struct WinTransCache<B: Backend> {
    k_caches: Vec<View<B>>,
    v_caches: Vec<View<B>>,
    cap_frames: usize,
    t_cached: usize,
    total_pos: usize,
}

impl<B: Backend> WinTransCache<B> {
    fn new(gpu: &Drama3Gpu<B>, num_layers: usize, cap_frames: usize) -> Result<Self> {
        let mut k_caches = Vec::with_capacity(num_layers);
        let mut v_caches = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_caches.push(gpu.alloc(Elem::F32, cap_frames * DAC_DIM)?);
            v_caches.push(gpu.alloc(Elem::F32, cap_frames * DAC_DIM)?);
        }
        Ok(Self {
            k_caches,
            v_caches,
            cap_frames,
            t_cached: 0,
            total_pos: 0,
        })
    }

    fn reset(&mut self, gpu: &Drama3Gpu<B>, batch: &mut B::Batch) -> Result<()> {
        for (k, v) in self.k_caches.iter().zip(self.v_caches.iter()) {
            gpu.zero_f32(batch, k)?;
            gpu.zero_f32(batch, v)?;
        }
        self.t_cached = 0;
        self.total_pos = 0;
        Ok(())
    }
}

impl<B: Backend> WindowedTransformer<B> {
    /// Forward pass taking NCL `[1024, t_new]` -> NCL `[1024, t_new]`.
    fn forward_ncl(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        x_ncl: &View<B>,
        t_new: usize,
        mut cache: Option<&mut WinTransCache<B>>,
    ) -> Result<View<B>> {
        let dim = DAC_DIM as u32;
        let tn = t_new as u32;
        let n_elems = (t_new * DAC_DIM) as u64;

        let mut x = gpu.lease(batch, Elem::F32, n_elems)?;
        gpu.transpose_2d(batch, x_ncl, &x, dim, tn)?;

        let (t_cached, total_pos) = match cache.as_ref() {
            Some(c) => (c.t_cached, c.total_pos),
            None => (0, 0),
        };
        let total = t_cached + t_new;
        if let Some(c) = cache.as_ref()
            && total > c.cap_frames
        {
            return Err(Drama3Error::Codec(format!(
                "DAC streaming chunk too large: cached={t_cached} + new={t_new} > cap={}",
                c.cap_frames
            )));
        }
        if total > self.max_pos {
            return Err(Drama3Error::Codec(format!(
                "DAC sequence length {total} exceeds freqs_cis max_pos {}",
                self.max_pos
            )));
        }
        let fc_start = total_pos
            .saturating_sub(t_cached)
            .min(self.max_pos.saturating_sub(total));
        let freqs_slice = self
            .freqs_cis
            .slice((fc_start * 64) as u64, (total * 64) as u64);

        let keep_max = self.window_size.saturating_sub(1);
        for (li, layer) in self.layers.iter().enumerate() {
            let xn = gpu.lease(batch, Elem::F32, n_elems)?;
            gpu.rms_norm(batch, &x, &layer.attn_norm, tn, dim, DAC_TRANS_EPS, &xn)?;
            let qkv = gpu.lease(batch, Elem::F32, (t_new * 3 * DAC_DIM) as u64)?;
            gpu.ops.matmul(batch, &layer.wqkv, &xn, tn, &qkv)?;

            let (k_buf, v_buf) = match cache.as_deref_mut() {
                Some(c) => (c.k_caches[li].clone(), c.v_caches[li].clone()),
                None => (
                    gpu.lease(batch, Elem::F32, (total * DAC_DIM) as u64)?,
                    gpu.lease(batch, Elem::F32, (total * DAC_DIM) as u64)?,
                ),
            };
            gpu.dac_append_kv(batch, &qkv, &k_buf, &v_buf, dim, tn, t_cached as u32)?;

            let attn_out = gpu.lease(batch, Elem::F32, n_elems)?;
            gpu.dac_win_attn(
                batch,
                &qkv,
                &k_buf,
                &v_buf,
                &freqs_slice,
                &attn_out,
                DAC_HEADS as u32,
                tn,
                t_cached as u32,
                self.window_size as u32,
            )?;

            // Slide KV window in-place for streaming cache so next chunk only keeps `window_size - 1` frames.
            if let Some(c) = cache.as_deref_mut()
                && total > keep_max
                && keep_max > 0
            {
                let drop_n = total - keep_max;
                let keep_elems = (keep_max * DAC_DIM) as u64;
                let k_tmp = gpu.lease(batch, Elem::F32, keep_elems)?;
                let v_tmp = gpu.lease(batch, Elem::F32, keep_elems)?;
                gpu.copy_view(
                    batch,
                    &c.k_caches[li].slice((drop_n * DAC_DIM) as u64, keep_elems),
                    &k_tmp,
                )?;
                gpu.copy_view(
                    batch,
                    &c.v_caches[li].slice((drop_n * DAC_DIM) as u64, keep_elems),
                    &v_tmp,
                )?;
                gpu.copy_view(batch, &k_tmp, &c.k_caches[li].slice(0, keep_elems))?;
                gpu.copy_view(batch, &v_tmp, &c.v_caches[li].slice(0, keep_elems))?;
            }

            let wo_out = gpu.lease(batch, Elem::F32, n_elems)?;
            gpu.ops.matmul(batch, &layer.wo, &attn_out, tn, &wo_out)?;
            let x_mid = gpu.lease(batch, Elem::F32, n_elems)?;
            gpu.layer_scale_add(batch, &x, &wo_out, &layer.attn_gamma, &x_mid, tn, dim)?;

            let fn_in = gpu.lease(batch, Elem::F32, n_elems)?;
            gpu.rms_norm(
                batch,
                &x_mid,
                &layer.ffn_norm,
                tn,
                dim,
                DAC_TRANS_EPS,
                &fn_in,
            )?;
            let g_out = gpu.lease(batch, Elem::F32, (t_new * DAC_FFN_INTER) as u64)?;
            let u_out = gpu.lease(batch, Elem::F32, (t_new * DAC_FFN_INTER) as u64)?;
            gpu.ops.matmul(batch, &layer.w1, &fn_in, tn, &g_out)?;
            gpu.ops.matmul(batch, &layer.w3, &fn_in, tn, &u_out)?;
            let sw = gpu.lease(batch, Elem::F32, (t_new * DAC_FFN_INTER) as u64)?;
            gpu.swiglu_2in(batch, &g_out, &u_out, &sw, (t_new * DAC_FFN_INTER) as u32)?;
            let ffn_out = gpu.lease(batch, Elem::F32, n_elems)?;
            gpu.ops.matmul(batch, &layer.w2, &sw, tn, &ffn_out)?;
            let x_next = gpu.lease(batch, Elem::F32, n_elems)?;
            gpu.layer_scale_add(batch, &x_mid, &ffn_out, &layer.ffn_gamma, &x_next, tn, dim)?;
            x = x_next;
        }

        if let Some(c) = cache {
            c.t_cached = total.min(keep_max);
            c.total_pos = total_pos + t_new;
        }

        let x_norm = gpu.lease(batch, Elem::F32, n_elems)?;
        gpu.rms_norm(batch, &x, &self.norm_w, tn, dim, DAC_TRANS_EPS, &x_norm)?;
        let out_ncl = gpu.lease(batch, Elem::F32, n_elems)?;
        gpu.transpose_2d(batch, &x_norm, &out_ncl, tn, dim)?;
        Ok(out_ncl)
    }
}

struct DecoderStage<B: Backend> {
    snake_alpha: View<B>,
    upsample: DacConvTranspose1d<B>,
    res_units: [DacResidualUnit<B>; 3],
}

/// Resident Metal Fish S1 DAC Decoder (`~274 MB` GPU F32).
pub struct FishDacDecoder<B: Backend> {
    semantic_vq: VqDecodeTable,
    residual_vqs: Vec<VqDecodeTable>,
    post_module: WindowedTransformer<B>,
    upsample_stages: [(DacConvTranspose1d<B>, DacConvNeXt<B>); 2],
    dec_conv_in: DacConv1d<B>,
    dec_stages: [DecoderStage<B>; 4],
    dec_final_alpha: View<B>,
    dec_conv_out: DacConv1d<B>,
}

/// Causal streaming state for [`FishDacDecoder`] (guarantees zero seam clicks between chunks).
pub struct FishDacDecoderState<B: Backend> {
    post_cache: WinTransCache<B>,
    upsample_dw_hists: [View<B>; 2],
    dec_in_hist: View<B>,
    stage_ovs: [View<B>; 4],
    stage_res_hists: [[View<B>; 3]; 4],
    dec_out_hist: View<B>,
}

impl<B: Backend> FishDacDecoder<B> {
    /// Loads the decoder weights from `codec.safetensors` onto GPU (skips encoder weights).
    pub fn load(gpu: &Drama3Gpu<B>, codec_path: &Path) -> Result<Self> {
        let shard = Shard::open(codec_path)?;
        let r = CodecReader::new(&shard);

        let semantic_vq = r.load_vq_decode_table("quantizer.semantic_quantizer.quantizers.0")?;
        let mut residual_vqs = Vec::with_capacity(9);
        for i in 0..9 {
            residual_vqs
                .push(r.load_vq_decode_table(&format!("quantizer.quantizer.quantizers.{i}"))?);
        }

        let post_module = r.load_windowed_transformer(
            gpu,
            "quantizer.post_module",
            DAC_PRE_POST_LAYERS,
            DAC_PRE_POST_WINDOW,
        )?;

        let up0 = (
            r.load_plain_conv_t(gpu, "quantizer.upsample.0.0.conv", 2)?,
            r.load_convnext(gpu, "quantizer.upsample.0.1")?,
        );
        let up1 = (
            r.load_plain_conv_t(gpu, "quantizer.upsample.1.0.conv", 2)?,
            r.load_convnext(gpu, "quantizer.upsample.1.1")?,
        );

        let dec_conv_in = r.load_wn_conv(gpu, "decoder.model.0.conv", 1, 1, 1)?;
        let mut stages_vec = Vec::with_capacity(4);
        for (si, &rate) in DECODER_RATES.iter().enumerate() {
            let p = format!("decoder.model.{}", si + 1);
            let (snake_alpha, _) = r.upload_f32(gpu, &format!("{p}.block.0.alpha"))?;
            let upsample = r.load_wn_conv_t(gpu, &format!("{p}.block.1.conv"), rate)?;
            let r0 = r.load_residual_unit(gpu, &format!("{p}.block.2"), DAC_DILATIONS[0])?;
            let r1 = r.load_residual_unit(gpu, &format!("{p}.block.3"), DAC_DILATIONS[1])?;
            let r2 = r.load_residual_unit(gpu, &format!("{p}.block.4"), DAC_DILATIONS[2])?;
            stages_vec.push(DecoderStage {
                snake_alpha,
                upsample,
                res_units: [r0, r1, r2],
            });
        }
        let [s0, s1, s2, s3]: [DecoderStage<B>; 4] = stages_vec
            .try_into()
            .map_err(|_| Drama3Error::Codec("expected 4 decoder stages".into()))?;

        let (dec_final_alpha, _) = r.upload_f32(gpu, "decoder.model.5.alpha")?;
        let dec_conv_out = r.load_wn_conv(gpu, "decoder.model.6.conv", 1, 1, 1)?;

        shard.release_pages();
        Ok(Self {
            semantic_vq,
            residual_vqs,
            post_module,
            upsample_stages: [up0, up1],
            dec_conv_in,
            dec_stages: [s0, s1, s2, s3],
            dec_final_alpha,
            dec_conv_out,
        })
    }

    /// Allocates a fresh zero-initialized causal streaming state (`max_chunk_frames` up to 256).
    pub fn new_state(
        &self,
        gpu: &Drama3Gpu<B>,
        max_chunk_frames: usize,
    ) -> Result<FishDacDecoderState<B>> {
        let cap = (DAC_PRE_POST_WINDOW - 1) + max_chunk_frames.max(64);
        let post_cache = WinTransCache::new(gpu, DAC_PRE_POST_LAYERS, cap)?;
        let upsample_dw_hists = [
            gpu.alloc(
                Elem::F32,
                self.upsample_stages[0].1.dwconv.c_in as usize
                    * self.upsample_stages[0].1.dwconv.pad_left() as usize,
            )?,
            gpu.alloc(
                Elem::F32,
                self.upsample_stages[1].1.dwconv.c_in as usize
                    * self.upsample_stages[1].1.dwconv.pad_left() as usize,
            )?,
        ];
        let dec_in_hist = gpu.alloc(
            Elem::F32,
            self.dec_conv_in.c_in as usize * self.dec_conv_in.pad_left() as usize,
        )?;
        let mut ovs = Vec::with_capacity(4);
        let mut rhists = Vec::with_capacity(4);
        for st in &self.dec_stages {
            ovs.push(gpu.alloc(
                Elem::F32,
                (st.upsample.c_out as usize * st.upsample.overlap_len() as usize).max(1),
            )?);
            let h0 = gpu.alloc(
                Elem::F32,
                st.res_units[0].conv1.c_in as usize * st.res_units[0].conv1.pad_left() as usize,
            )?;
            let h1 = gpu.alloc(
                Elem::F32,
                st.res_units[1].conv1.c_in as usize * st.res_units[1].conv1.pad_left() as usize,
            )?;
            let h2 = gpu.alloc(
                Elem::F32,
                st.res_units[2].conv1.c_in as usize * st.res_units[2].conv1.pad_left() as usize,
            )?;
            rhists.push([h0, h1, h2]);
        }
        let stage_ovs: [View<B>; 4] = ovs
            .try_into()
            .map_err(|_| Drama3Error::Codec("stage_ovs init".into()))?;
        let stage_res_hists: [[View<B>; 3]; 4] = rhists
            .try_into()
            .map_err(|_| Drama3Error::Codec("stage_res_hists init".into()))?;
        let dec_out_hist = gpu.alloc(
            Elem::F32,
            self.dec_conv_out.c_in as usize * self.dec_conv_out.pad_left() as usize,
        )?;
        Ok(FishDacDecoderState {
            post_cache,
            upsample_dw_hists,
            dec_in_hist,
            stage_ovs,
            stage_res_hists,
            dec_out_hist,
        })
    }

    /// Encodes causal streaming state reset to silence into `batch`.
    pub fn encode_reset_state(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        state: &mut FishDacDecoderState<B>,
    ) -> Result<()> {
        state.post_cache.reset(gpu, batch)?;
        for h in &state.upsample_dw_hists {
            gpu.zero_f32(batch, h)?;
        }
        gpu.zero_f32(batch, &state.dec_in_hist)?;
        for ov in &state.stage_ovs {
            gpu.zero_f32(batch, ov)?;
        }
        for sh in &state.stage_res_hists {
            for h in sh {
                gpu.zero_f32(batch, h)?;
            }
        }
        gpu.zero_f32(batch, &state.dec_out_hist)?;
        Ok(())
    }

    /// Resets causal streaming state to silence before a new utterance.
    pub fn reset_state(
        &self,
        gpu: &Drama3Gpu<B>,
        state: &mut FishDacDecoderState<B>,
    ) -> Result<()> {
        let mut batch = gpu.backend.begin();
        self.encode_reset_state(gpu, &mut batch, state)?;
        gpu.backend.wait(gpu.backend.commit(batch))?;
        Ok(())
    }

    /// Decodes a chunk of `[c0..c9]` frames causally into `frames.len() * 2048` mono `44.1 kHz` F32 samples.
    ///
    /// Chunked calls produce audio bit-equivalent (to float rounding) to decoding the full
    /// concatenated sequence in one call, with zero clicks at chunk boundaries.
    pub fn streaming_step(
        &self,
        gpu: &Drama3Gpu<B>,
        state: &mut FishDacDecoderState<B>,
        frames: &[[u32; NUM_CODEBOOKS]],
    ) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let n_frames = frames.len();
        // 1. Reconstruct VQ latent `z_ncl [1024, n_frames]` on CPU (~20 us for 4-8 frames).
        let mut z_host = vec![0.0f32; DAC_DIM * n_frames];
        for (f, codes) in frames.iter().enumerate() {
            self.semantic_vq
                .accumulate_frame(codes[0], &mut z_host, f, n_frames);
            for (qi, vq) in self.residual_vqs.iter().enumerate() {
                vq.accumulate_frame(codes[qi + 1], &mut z_host, f, n_frames);
            }
        }

        let z_gpu = gpu.upload_f32(&z_host)?;
        let mut batch = gpu.backend.begin();

        // 2. 8-layer windowed causal transformer (`post_module`).
        let mut h = self.post_module.forward_ncl(
            gpu,
            &mut batch,
            &z_gpu,
            n_frames,
            Some(&mut state.post_cache),
        )?;
        let mut t_len = n_frames as u32;

        // 3. 2× upsample (`stride=2, k=2` + `ConvNeXtBlock`).
        for i in 0..2 {
            let (ref up_t, ref cnx) = self.upsample_stages[i];
            h = up_t.forward_streaming(gpu, &mut batch, &h, t_len, None)?;
            t_len *= up_t.stride;
            h = cnx.forward_streaming(
                gpu,
                &mut batch,
                &h,
                t_len,
                Some(&mut state.upsample_dw_hists[i]),
            )?;
        }

        // 4. HiFi-GAN/DAC causal convolutional decoder (`1024 -> 1536 -> 768 -> 384 -> 192 -> 96 -> 1`).
        h = self.dec_conv_in.forward_streaming(
            gpu,
            &mut batch,
            &h,
            t_len,
            Some(&mut state.dec_in_hist),
        )?;

        for (si, st) in self.dec_stages.iter().enumerate() {
            let s_in = gpu.lease(
                &mut batch,
                Elem::F32,
                u64::from(st.upsample.c_in) * u64::from(t_len),
            )?;
            gpu.dac_snake1d(
                &mut batch,
                &h,
                &st.snake_alpha,
                &s_in,
                st.upsample.c_in,
                t_len,
            )?;
            h = st.upsample.forward_streaming(
                gpu,
                &mut batch,
                &s_in,
                t_len,
                Some(&mut state.stage_ovs[si]),
            )?;
            t_len *= st.upsample.stride;
            for ri in 0..3 {
                h = st.res_units[ri].forward_streaming(
                    gpu,
                    &mut batch,
                    &h,
                    t_len,
                    Some(&mut state.stage_res_hists[si][ri]),
                )?;
            }
        }

        let s_fin = gpu.lease(
            &mut batch,
            Elem::F32,
            u64::from(self.dec_conv_out.c_in) * u64::from(t_len),
        )?;
        gpu.dac_snake1d(
            &mut batch,
            &h,
            &self.dec_final_alpha,
            &s_fin,
            self.dec_conv_out.c_in,
            t_len,
        )?;
        let pre_tanh = self.dec_conv_out.forward_streaming(
            gpu,
            &mut batch,
            &s_fin,
            t_len,
            Some(&mut state.dec_out_hist),
        )?;
        let out_audio = gpu.alloc_kind(Elem::F32, t_len as usize, gpu_rt::BufKind::Scratch)?;
        gpu.tanh_f32(&mut batch, &pre_tanh, &out_audio, t_len)?;

        gpu.backend.wait(gpu.backend.commit(batch))?;
        gpu.read_f32(&out_audio)
    }

    /// Convenience non-streaming decode (uses a fresh state; chunks automatically if `> 64` frames).
    pub fn decode_all(
        &self,
        gpu: &Drama3Gpu<B>,
        frames: &[[u32; NUM_CODEBOOKS]],
    ) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let chunk_sz = 32usize;
        let mut state = self.new_state(gpu, chunk_sz)?;
        let mut pcm = Vec::with_capacity(frames.len() * SAMPLES_PER_FRAME);
        for ch in frames.chunks(chunk_sz) {
            let seg = self.streaming_step(gpu, &mut state, ch)?;
            pcm.extend_from_slice(&seg);
        }
        Ok(pcm)
    }
}

struct EncoderStage<B: Backend> {
    res_units: [DacResidualUnit<B>; 3],
    snake_alpha: View<B>,
    downsample: DacConv1d<B>,
}

/// Lazy on-demand Fish S1 DAC encoder (`~324 MB` GPU F32 while encoding; dropped immediately after).
pub struct FishDacEncoder<B: Backend> {
    enc_conv_in: DacConv1d<B>,
    enc_stages: [EncoderStage<B>; 4],
    enc_trans: WindowedTransformer<B>,
    enc_final_alpha: View<B>,
    enc_conv_out: DacConv1d<B>,
    downsample_stages: [(DacConv1d<B>, DacConvNeXt<B>); 2],
    pre_module: WindowedTransformer<B>,
    semantic_vq: VqEncodeTable,
    residual_vqs: Vec<VqEncodeTable>,
}

impl<B: Backend> FishDacEncoder<B> {
    /// Loads encoder weights from `codec.safetensors` temporarily for reference voice encoding.
    pub fn load(gpu: &Drama3Gpu<B>, codec_path: &Path) -> Result<Self> {
        let shard = Shard::open(codec_path)?;
        let r = CodecReader::new(&shard);

        let enc_conv_in = r.load_wn_conv(gpu, "encoder.block.0.conv", 1, 1, 1)?;
        let mut stages_vec = Vec::with_capacity(4);
        for (si, &rate) in ENCODER_RATES.iter().enumerate() {
            let p = format!("encoder.block.{}", si + 1);
            let r0 = r.load_residual_unit(gpu, &format!("{p}.block.0"), DAC_DILATIONS[0])?;
            let r1 = r.load_residual_unit(gpu, &format!("{p}.block.1"), DAC_DILATIONS[1])?;
            let r2 = r.load_residual_unit(gpu, &format!("{p}.block.2"), DAC_DILATIONS[2])?;
            let (snake_alpha, _) = r.upload_f32(gpu, &format!("{p}.block.3.alpha"))?;
            let downsample = r.load_wn_conv(gpu, &format!("{p}.block.4.conv"), rate, 1, 1)?;
            stages_vec.push(EncoderStage {
                res_units: [r0, r1, r2],
                snake_alpha,
                downsample,
            });
        }
        let [s0, s1, s2, s3]: [EncoderStage<B>; 4] = stages_vec
            .try_into()
            .map_err(|_| Drama3Error::Codec("expected 4 encoder stages".into()))?;

        let enc_trans = r.load_windowed_transformer(
            gpu,
            "encoder.block.4.block.5",
            DAC_ENC_TRANS_LAYERS,
            DAC_ENC_TRANS_WINDOW,
        )?;
        let (enc_final_alpha, _) = r.upload_f32(gpu, "encoder.block.5.alpha")?;
        let enc_conv_out = r.load_wn_conv(gpu, "encoder.block.6.conv", 1, 1, 1)?;

        let dn0 = (
            r.load_plain_conv(gpu, "quantizer.downsample.0.0.conv", 2, 1, 1)?,
            r.load_convnext(gpu, "quantizer.downsample.0.1")?,
        );
        let dn1 = (
            r.load_plain_conv(gpu, "quantizer.downsample.1.0.conv", 2, 1, 1)?,
            r.load_convnext(gpu, "quantizer.downsample.1.1")?,
        );
        let pre_module = r.load_windowed_transformer(
            gpu,
            "quantizer.pre_module",
            DAC_PRE_POST_LAYERS,
            DAC_PRE_POST_WINDOW,
        )?;

        let semantic_vq = r.load_vq_encode_table("quantizer.semantic_quantizer.quantizers.0")?;
        let mut residual_vqs = Vec::with_capacity(9);
        for i in 0..9 {
            residual_vqs
                .push(r.load_vq_encode_table(&format!("quantizer.quantizer.quantizers.{i}"))?);
        }

        shard.release_pages();
        Ok(Self {
            enc_conv_in,
            enc_stages: [s0, s1, s2, s3],
            enc_trans,
            enc_final_alpha,
            enc_conv_out,
            downsample_stages: [dn0, dn1],
            pre_module,
            semantic_vq,
            residual_vqs,
        })
    }

    /// Encodes mono `44.1 kHz` PCM samples into `[F][10]` Fish S1 DAC codebook indices.
    pub fn encode_audio_44k(
        &self,
        gpu: &Drama3Gpu<B>,
        audio: &[f32],
    ) -> Result<Vec<[u32; NUM_CODEBOOKS]>> {
        if audio.is_empty() {
            return Err(Drama3Error::InvalidInput(
                "cannot encode empty reference audio".into(),
            ));
        }
        let max_samples = (MAX_REFERENCE_AUDIO_SECS * NATIVE_SAMPLE_RATE as f32) as usize;
        let clipped = if audio.len() > max_samples {
            &audio[..max_samples]
        } else {
            audio
        };
        let n_frames = clipped.len().div_ceil(SAMPLES_PER_FRAME);
        let padded_len = n_frames * SAMPLES_PER_FRAME;
        let mut padded = vec![0.0f32; padded_len];
        padded[..clipped.len()].copy_from_slice(clipped);

        let x_gpu = gpu.upload_f32(&padded)?;
        let mut batch = gpu.backend.begin();
        let mut t_len = padded_len as u32;

        let mut h = self
            .enc_conv_in
            .forward_streaming(gpu, &mut batch, &x_gpu, t_len, None)?;
        for st in &self.enc_stages {
            for ru in &st.res_units {
                h = ru.forward_streaming(gpu, &mut batch, &h, t_len, None)?;
            }
            let s_in = gpu.lease(
                &mut batch,
                Elem::F32,
                u64::from(st.downsample.c_in) * u64::from(t_len),
            )?;
            gpu.dac_snake1d(
                &mut batch,
                &h,
                &st.snake_alpha,
                &s_in,
                st.downsample.c_in,
                t_len,
            )?;
            h = st
                .downsample
                .forward_streaming(gpu, &mut batch, &s_in, t_len, None)?;
            t_len /= st.downsample.stride;
        }

        h = self
            .enc_trans
            .forward_ncl(gpu, &mut batch, &h, t_len as usize, None)?;
        let s_fin = gpu.lease(
            &mut batch,
            Elem::F32,
            u64::from(self.enc_conv_out.c_in) * u64::from(t_len),
        )?;
        gpu.dac_snake1d(
            &mut batch,
            &h,
            &self.enc_final_alpha,
            &s_fin,
            self.enc_conv_out.c_in,
            t_len,
        )?;
        h = self
            .enc_conv_out
            .forward_streaming(gpu, &mut batch, &s_fin, t_len, None)?;

        for (dn_conv, cnx) in &self.downsample_stages {
            h = dn_conv.forward_streaming(gpu, &mut batch, &h, t_len, None)?;
            t_len /= dn_conv.stride;
            h = cnx.forward_streaming(gpu, &mut batch, &h, t_len, None)?;
        }

        let z_pre = self
            .pre_module
            .forward_ncl(gpu, &mut batch, &h, t_len as usize, None)?;
        let z_out = gpu.alloc_kind(
            Elem::F32,
            DAC_DIM * (t_len as usize),
            gpu_rt::BufKind::Scratch,
        )?;
        gpu.copy_view(&mut batch, &z_pre, &z_out)?;
        gpu.backend.wait(gpu.backend.commit(batch))?;

        let z_ncl = gpu.read_f32(&z_out)?;
        let nf = t_len as usize;
        let mut codes = Vec::with_capacity(nf);
        let mut z_frame = vec![0.0f32; DAC_DIM];
        let mut z_q = vec![0.0f32; DAC_DIM];
        for f in 0..nf {
            for c in 0..DAC_DIM {
                z_frame[c] = z_ncl[c * nf + f];
            }
            let mut row = [0u32; NUM_CODEBOOKS];
            row[0] = self.semantic_vq.encode_frame(&z_frame, &mut z_q);
            for c in 0..DAC_DIM {
                z_frame[c] -= z_q[c];
            }
            for (qi, vq) in self.residual_vqs.iter().enumerate() {
                row[qi + 1] = vq.encode_frame(&z_frame, &mut z_q);
                for c in 0..DAC_DIM {
                    z_frame[c] -= z_q[c];
                }
            }
            codes.push(row);
        }
        Ok(codes)
    }
}

/// Clean-room RIFF/WAVE reader returning mono F32 samples resampled to `44,100 Hz` (clamped <= 30 s).
pub fn read_wav_mono_44k(path: &Path) -> Result<(Vec<f32>, Vec<u8>)> {
    let raw = fs::read(path)?;
    let pcm = decode_wav_bytes_mono_44k(&raw)?;
    Ok((pcm, raw))
}

/// Decodes raw RIFF/WAVE bytes (PCM16 / PCM24 / PCM32 / IEEE Float32, 1..N channels) to mono `44.1 kHz` F32.
pub fn decode_wav_bytes_mono_44k(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Drama3Error::InvalidInput(
            "reference audio is not a valid RIFF/WAVE file".into(),
        ));
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = (pos + size).min(bytes.len());
        if id == b"fmt " && end >= pos + 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            // Handle WAVE_FORMAT_EXTENSIBLE sub-format GUID.
            if audio_format == 0xFFFE && end >= pos + 40 {
                audio_format = u16::from_le_bytes([bytes[pos + 24], bytes[pos + 25]]);
            }
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..end]);
        }
        pos = end + (size & 1);
    }

    let data = data_slice
        .ok_or_else(|| Drama3Error::InvalidInput("WAV file missing `data` chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(Drama3Error::InvalidInput(
            "WAV file missing valid `fmt ` chunk".into(),
        ));
    }
    let ch = channels as usize;
    let bytes_per_sample = (bits_per_sample as usize) / 8;
    let frame_bytes = ch * bytes_per_sample;
    if frame_bytes == 0 {
        return Err(Drama3Error::InvalidInput(format!(
            "unsupported WAV bits_per_sample={bits_per_sample}"
        )));
    }
    let n_frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(n_frames);
    let inv_ch = 1.0f32 / (ch as f32);

    for f in 0..n_frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = f * frame_bytes + c * bytes_per_sample;
            let s = match (audio_format, bits_per_sample) {
                (1, 16) => f32::from(i16::from_le_bytes([data[off], data[off + 1]])) / 32768.0,
                (1, 24) => {
                    let sign = if (data[off + 2] & 0x80) != 0 {
                        0xFF
                    } else {
                        0x00
                    };
                    let v = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], sign]);
                    (v as f32) / 8_388_608.0
                }
                (1, 32) => {
                    let v = i32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
                    (v as f32) / 2_147_483_648.0
                }
                (3, 32) => {
                    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                }
                other => {
                    return Err(Drama3Error::InvalidInput(format!(
                        "unsupported WAV format/bits: {other:?}"
                    )));
                }
            };
            sum += s;
        }
        mono.push(sum * inv_ch);
    }

    let mut pcm_44k = if sample_rate == NATIVE_SAMPLE_RATE {
        mono
    } else {
        let resampler = RationalResampler::from_rates(sample_rate, NATIVE_SAMPLE_RATE)?;
        resampler.resample_offline(&mono)
    };
    let max_samples = (MAX_REFERENCE_AUDIO_SECS * NATIVE_SAMPLE_RATE as f32) as usize;
    if pcm_44k.len() > max_samples {
        pcm_44k.truncate(max_samples);
    }
    Ok(pcm_44k)
}

#[cfg(test)]
struct SyntheticRng(u64);

#[cfg(test)]
impl SyntheticRng {
    fn next_f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 0.08
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f()).collect()
    }

    fn pos(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f().abs() + 0.5).collect()
    }

    fn vq(&mut self, vocab: usize) -> VqDecodeTable {
        VqDecodeTable {
            vocab_size: vocab,
            codebook_dim: 8,
            codebook: self.vec(vocab * 8),
            out_proj_w: self.vec(DAC_DIM * 8),
            out_proj_b: self.vec(DAC_DIM),
        }
    }

    fn pw<B: Backend>(
        &mut self,
        gpu: &Drama3Gpu<B>,
        out_f: u32,
        in_f: u32,
    ) -> Result<PlainWeight<B>> {
        let w = gpu.upload_f32(&self.vec((out_f as usize) * (in_f as usize)))?;
        Ok(PlainWeight {
            w,
            groups: 1,
            out_features: out_f,
            in_features: in_f,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv<B: Backend>(
        &mut self,
        gpu: &Drama3Gpu<B>,
        c_in: u32,
        c_out: u32,
        k: u32,
        stride: u32,
        dil: u32,
        groups: u32,
    ) -> Result<DacConv1d<B>> {
        let w = self.vec((c_out as usize) * ((c_in / groups) as usize) * (k as usize));
        let bias = self.vec(c_out as usize);
        DacConv1d::from_f32(gpu, &w, &bias, c_in, c_out, k, stride, dil, groups)
    }

    fn conv_t<B: Backend>(
        &mut self,
        gpu: &Drama3Gpu<B>,
        c_in: u32,
        c_out: u32,
        k: u32,
        stride: u32,
    ) -> Result<DacConvTranspose1d<B>> {
        let w = self.vec((c_in as usize) * (c_out as usize) * (k as usize));
        let bias = self.vec(c_out as usize);
        DacConvTranspose1d::from_f32(gpu, &w, &bias, c_in, c_out, k, stride)
    }

    fn res<B: Backend>(
        &mut self,
        gpu: &Drama3Gpu<B>,
        ch: u32,
        dil: u32,
    ) -> Result<DacResidualUnit<B>> {
        Ok(DacResidualUnit {
            alpha1: gpu.upload_f32(&self.pos(ch as usize))?,
            conv1: self.conv(gpu, ch, ch, 7, 1, dil, 1)?,
            alpha2: gpu.upload_f32(&self.pos(ch as usize))?,
            conv2: self.conv(gpu, ch, ch, 1, 1, 1, 1)?,
        })
    }

    fn cnx<B: Backend>(&mut self, gpu: &Drama3Gpu<B>) -> Result<DacConvNeXt<B>> {
        Ok(DacConvNeXt {
            dwconv: self.conv(gpu, DAC_DIM as u32, DAC_DIM as u32, 7, 1, 1, DAC_DIM as u32)?,
            norm_w: gpu.upload_f32(&self.pos(DAC_DIM))?,
            norm_b: gpu.upload_f32(&self.vec(DAC_DIM))?,
            pwconv1: self.pw(gpu, 4096, DAC_DIM as u32)?,
            pwconv1_b: gpu.upload_f32(&self.vec(4096))?,
            pwconv2: self.pw(gpu, DAC_DIM as u32, 4096)?,
            pwconv2_b: gpu.upload_f32(&self.vec(DAC_DIM))?,
            gamma: gpu.upload_f32(&self.vec(DAC_DIM))?,
        })
    }
}

#[cfg(test)]
impl<B: Backend> FishDacDecoder<B> {
    /// Test helper: builds a small synthetic Fish S1 DAC decoder on Metal to test streaming-vs-full parity.
    pub(crate) fn synthetic_for_test(gpu: &Drama3Gpu<B>, seed: u64) -> Result<Self> {
        let mut rng = SyntheticRng(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let semantic_vq = rng.vq(32);
        let residual_vqs = (0..9).map(|_| rng.vq(32)).collect();

        let max_pos = 256usize;
        let mut fc = Vec::with_capacity(max_pos * 64);
        for p in 0..max_pos {
            for i in 0..32 {
                let theta = (p as f32) / 10000.0f32.powf((2 * i) as f32 / 64.0);
                fc.push(theta.cos());
                fc.push(theta.sin());
            }
        }
        let mut post_layers = Vec::with_capacity(DAC_PRE_POST_LAYERS);
        for _ in 0..DAC_PRE_POST_LAYERS {
            post_layers.push(WinTransLayer {
                attn_norm: gpu.upload_f32(&rng.pos(DAC_DIM))?,
                wqkv: rng.pw(gpu, (3 * DAC_DIM) as u32, DAC_DIM as u32)?,
                wo: rng.pw(gpu, DAC_DIM as u32, DAC_DIM as u32)?,
                attn_gamma: gpu.upload_f32(&rng.vec(DAC_DIM))?,
                ffn_norm: gpu.upload_f32(&rng.pos(DAC_DIM))?,
                w1: rng.pw(gpu, DAC_FFN_INTER as u32, DAC_DIM as u32)?,
                w2: rng.pw(gpu, DAC_DIM as u32, DAC_FFN_INTER as u32)?,
                w3: rng.pw(gpu, DAC_FFN_INTER as u32, DAC_DIM as u32)?,
                ffn_gamma: gpu.upload_f32(&rng.vec(DAC_DIM))?,
            });
        }
        let post_module = WindowedTransformer {
            layers: post_layers,
            norm_w: gpu.upload_f32(&rng.pos(DAC_DIM))?,
            freqs_cis: gpu.upload_f32(&fc)?,
            max_pos,
            window_size: DAC_PRE_POST_WINDOW,
        };

        let upsample_stages = [
            (
                rng.conv_t(gpu, DAC_DIM as u32, DAC_DIM as u32, 2, 2)?,
                rng.cnx(gpu)?,
            ),
            (
                rng.conv_t(gpu, DAC_DIM as u32, DAC_DIM as u32, 2, 2)?,
                rng.cnx(gpu)?,
            ),
        ];
        let dec_conv_in = rng.conv(gpu, DAC_DIM as u32, 1536, 7, 1, 1, 1)?;
        let stage_specs = [
            (1536u32, 768u32, 16u32, 8u32),
            (768, 384, 16, 8),
            (384, 192, 8, 4),
            (192, 96, 4, 2),
        ];
        let mut stages = Vec::with_capacity(4);
        for (cin, cout, k, st) in stage_specs {
            stages.push(DecoderStage {
                snake_alpha: gpu.upload_f32(&rng.pos(cin as usize))?,
                upsample: rng.conv_t(gpu, cin, cout, k, st)?,
                res_units: [
                    rng.res(gpu, cout, DAC_DILATIONS[0])?,
                    rng.res(gpu, cout, DAC_DILATIONS[1])?,
                    rng.res(gpu, cout, DAC_DILATIONS[2])?,
                ],
            });
        }
        let [s0, s1, s2, s3]: [DecoderStage<B>; 4] = stages
            .try_into()
            .map_err(|_| Drama3Error::Codec("synthetic stages".into()))?;
        Ok(Self {
            semantic_vq,
            residual_vqs,
            post_module,
            upsample_stages,
            dec_conv_in,
            dec_stages: [s0, s1, s2, s3],
            dec_final_alpha: gpu.upload_f32(&rng.pos(96))?,
            dec_conv_out: rng.conv(gpu, 96, 1, 7, 1, 1, 1)?,
        })
    }
}
