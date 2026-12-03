//! Stage 2: `text_encoder` (Embedding -> 3× Conv1d+LayerNorm+LeakyReLU(0.2) -> BiLSTM).

use gpu_rt::{Backend, Elem, View};

use crate::config::KokoroConfig;
use crate::error::{KokoroError, Result};
use crate::kernels::{BiLstmGpu, Conv1dGpu, KokoroGpu, LEAKY_SLOPE_RESBLK, NORM_EPS, TensorLoader};

struct TextEncBlockGpu<B: Backend> {
    conv: Conv1dGpu<B>,
    gamma: View<B>,
    beta: View<B>,
}

/// GPU weights for `text_encoder`.
pub struct TextEncoderGpu<B: Backend> {
    vocab_size: usize,
    hidden_dim: usize,
    embedding: Vec<f32>,
    cnn_blocks: Vec<TextEncBlockGpu<B>>,
    lstm: BiLstmGpu<B>,
}

impl<B: Backend> TextEncoderGpu<B> {
    pub fn load(cfg: &KokoroConfig, loader: &TensorLoader<'_>, gpu: &KokoroGpu<B>) -> Result<Self> {
        let (_, embedding) = loader.read_f32("text_encoder.embedding.weight")?;
        let pad = (cfg.text_encoder_kernel_size - 1) / 2;

        let mut cnn_blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let conv = loader.load_wn_conv1d(
                gpu,
                &format!("text_encoder.cnn.{i}.0"),
                1,
                1,
                pad,
                true,
                false,
            )?;
            let gamma = loader.upload_f32(gpu, &format!("text_encoder.cnn.{i}.1.gamma"))?;
            let beta = loader.upload_f32(gpu, &format!("text_encoder.cnn.{i}.1.beta"))?;
            cnn_blocks.push(TextEncBlockGpu { conv, gamma, beta });
        }

        let lstm = loader.load_bilstm(gpu, "text_encoder.lstm")?;

        Ok(TextEncoderGpu {
            vocab_size: cfg.n_token,
            hidden_dim: cfg.hidden_dim,
            embedding,
            cnn_blocks,
            lstm,
        })
    }

    /// Runs `text_encoder`, returning `t_en` in channel-first `[hidden_dim, L]` layout.
    pub fn forward(
        &self,
        gpu: &KokoroGpu<B>,
        batch: &mut B::Batch,
        input_ids: &[u32],
    ) -> Result<View<B>> {
        let seq_len = input_ids.len();
        let h = self.hidden_dim;

        // Lookup embedding directly into channel-first [H, L] layout on host and upload.
        let mut x_host = vec![0.0_f32; h * seq_len];
        for (t, &id) in input_ids.iter().enumerate() {
            let tok = id as usize;
            if tok >= self.vocab_size {
                return Err(KokoroError::Input(format!(
                    "text_encoder token id {tok} >= vocab_size ({})",
                    self.vocab_size
                )));
            }
            let base = tok * h;
            for c in 0..h {
                x_host[c * seq_len + t] = self.embedding[base + c];
            }
        }
        let mut x = gpu.upload_scratch_f32(&x_host)?;

        // 3× (Conv1d(k=5, pad=2) -> LayerNorm(.gamma/.beta, eps=1e-5) -> LeakyReLU(0.2))
        for blk in &self.cnn_blocks {
            let c_out = gpu.scratch(batch, Elem::F32, (h * seq_len) as u64)?;
            gpu.conv1d(batch, &blk.conv, &x, seq_len, &c_out)?;
            let ln_out = gpu.scratch(batch, Elem::F32, (h * seq_len) as u64)?;
            gpu.layer_norm_ct_leaky(
                batch,
                &c_out,
                &blk.gamma,
                &blk.beta,
                h,
                seq_len,
                NORM_EPS,
                LEAKY_SLOPE_RESBLK,
                &ln_out,
            )?;
            x = ln_out;
        }

        // [H, L] -> [L, H] -> BiLSTM -> [L, H] -> [H, L]
        let x_lt = gpu.scratch(batch, Elem::F32, (seq_len * h) as u64)?;
        gpu.transpose_2d(batch, &x, h, seq_len, &x_lt)?;
        let y_lt = gpu.scratch(batch, Elem::F32, (seq_len * h) as u64)?;
        gpu.bilstm(batch, &self.lstm, &x_lt, seq_len, &y_lt)?;
        let t_en = gpu.scratch(batch, Elem::F32, (h * seq_len) as u64)?;
        gpu.transpose_2d(batch, &y_lt, seq_len, h, &t_en)?;

        Ok(t_en)
    }
}
