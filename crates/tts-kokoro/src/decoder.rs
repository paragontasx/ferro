//! Stage 4a: `Decoder` (`F0_conv`, `N_conv`, `asr_res`, `encode`, and `4× decode` `AdainResBlk1d`).

use gpu_rt::{Backend, Elem, View};

use crate::config::KokoroConfig;
use crate::error::Result;
use crate::kernels::{AdainResBlk1dGpu, Conv1dGpu, KokoroGpu, TensorLoader};

/// GPU weights for Kokoro's acoustic `Decoder` (prior to ISTFTNet `Generator`).
pub struct DecoderGpu<B: Backend> {
    hidden_dim: usize,
    dim_in: usize,
    dec_channels: usize,
    f0_conv: Conv1dGpu<B>,
    n_conv: Conv1dGpu<B>,
    asr_res: Conv1dGpu<B>,
    encode: AdainResBlk1dGpu<B>,
    decode: [AdainResBlk1dGpu<B>; 4],
}

impl<B: Backend> DecoderGpu<B> {
    pub fn load(cfg: &KokoroConfig, loader: &TensorLoader<'_>, gpu: &KokoroGpu<B>) -> Result<Self> {
        let h = cfg.hidden_dim; // 512
        let dim_in = cfg.dim_in; // 64
        let dec_c = cfg.max_conv_dim * 2; // 1024
        let gen_c0 = cfg.istftnet.upsample_initial_channel; // 512
        let decode_in = dec_c + dim_in + 2; // 1090

        let f0_conv = loader.load_wn_conv1d(gpu, "decoder.F0_conv", 2, 1, 1, true, true)?;
        let n_conv = loader.load_wn_conv1d(gpu, "decoder.N_conv", 2, 1, 1, true, true)?;
        let asr_res = loader.load_wn_conv1d(gpu, "decoder.asr_res.0", 1, 1, 0, true, false)?;
        let encode = loader.load_adain_resblk1d(gpu, "decoder.encode", h + 2, dec_c, false)?;

        let decode = [
            loader.load_adain_resblk1d(gpu, "decoder.decode.0", decode_in, dec_c, false)?,
            loader.load_adain_resblk1d(gpu, "decoder.decode.1", decode_in, dec_c, false)?,
            loader.load_adain_resblk1d(gpu, "decoder.decode.2", decode_in, dec_c, false)?,
            loader.load_adain_resblk1d(gpu, "decoder.decode.3", decode_in, gen_c0, true)?,
        ];

        Ok(DecoderGpu {
            hidden_dim: h,
            dim_in,
            dec_channels: dec_c,
            f0_conv,
            n_conv,
            asr_res,
            encode,
            decode,
        })
    }

    /// Runs `Decoder(asr [512, T], F0 [1, 2T], N [1, 2T], s_ref [128])` -> `(x [512, 2T], 2T)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        gpu: &KokoroGpu<B>,
        batch: &mut B::Batch,
        asr: &View<B>,
        f0: &View<B>,
        n_feat: &View<B>,
        s_ref: &View<B>,
        t_frames: usize,
    ) -> Result<(View<B>, usize)> {
        let t2 = t_frames * 2;
        let f0_d = gpu.scratch(batch, Elem::F32, t_frames as u64)?;
        gpu.conv1d(batch, &self.f0_conv, f0, t2, &f0_d)?;
        let n_d = gpu.scratch(batch, Elem::F32, t_frames as u64)?;
        gpu.conv1d(batch, &self.n_conv, n_feat, t2, &n_d)?;

        // encode(concat([asr, F0_d, N_d]), s_ref)
        let enc_in = gpu.scratch(batch, Elem::F32, ((self.hidden_dim + 2) * t_frames) as u64)?;
        gpu.concat_channels(batch, &[asr, &f0_d, &n_d], &enc_in)?;
        let (mut x, mut cur_t) =
            gpu.adain_resblk1d(batch, &self.encode, &enc_in, t_frames, s_ref)?;

        // asr_res = asr_res[0](asr)
        let asr_r = gpu.scratch(batch, Elem::F32, (self.dim_in * t_frames) as u64)?;
        gpu.conv1d(batch, &self.asr_res, asr, t_frames, &asr_r)?;

        // 4× decode blocks (concat [x, asr_res, F0_d, N_d] before each; decode[3] upsamples 2×)
        let decode_in_c = self.dec_channels + self.dim_in + 2;
        for blk in &self.decode {
            let dec_in = gpu.scratch(batch, Elem::F32, (decode_in_c * cur_t) as u64)?;
            gpu.concat_channels(batch, &[&x, &asr_r, &f0_d, &n_d], &dec_in)?;
            let (next_x, next_t) = gpu.adain_resblk1d(batch, blk, &dec_in, cur_t, s_ref)?;
            x = next_x;
            cur_t = next_t;
        }

        Ok((x, cur_t))
    }
}
