//! Public [`KokoroEngine`] API tying together admission, voices, ALBERT, text encoder,
//! prosody predictor, decoder, and ISTFTNet vocoder.

use std::path::Path;
use std::sync::Arc;

use gpu_rt::{Backend, Elem};
use safetensors_mmap::Shard;

use crate::admit::{KokoroAdmission, admit_kokoro_dir};
use crate::albert::AlbertGpu;
use crate::bill::{KokoroBill, KokoroPrecision};
use crate::config::{KokoroConfig, SAMPLE_RATE};
use crate::decoder::DecoderGpu;
use crate::error::{KokoroError, Result};
use crate::istftnet::{GeneratorGpu, GeneratorStageTimings, SourceMode};
use crate::kernels::{KokoroGpu, TensorLoader};
use crate::predictor::{PredictorGpu, compute_durations_and_alignment};
use crate::text_enc::TextEncoderGpu;
use crate::voices::VoiceStore;

/// Synthesized `24 kHz` mono PCM output and metadata from [`KokoroEngine::synthesize_phonemes`].
#[derive(Clone, Debug)]
pub struct KokoroAudio {
    /// Mono `24 kHz` floating-point PCM waveform.
    pub samples: Vec<f32>,
    /// Sample rate in Hz (`24_000`).
    pub sample_rate: u32,
    /// Phoneme token IDs `[0, *ids, 0]` fed to the neural network.
    pub input_ids: Vec<u32>,
    /// Predicted integer frame duration for each input token (`sum = total_dur_frames`).
    pub pred_dur: Vec<u32>,
    /// Unrounded floating-point durations prior to banker's rounding.
    pub pred_dur_raw: Vec<f32>,
}

/// Stage-by-stage timing breakdown (ms) for profiling Kokoro-82M synthesis.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct KokoroStageTimings {
    pub b1_ms: f64,
    pub b1_albert_ms: f64,
    pub b1_text_enc_ms: f64,
    pub b1_pred_dur_ms: f64,
    pub b2_ms: f64,
    pub b2_f0n_ms: f64,
    pub b2_decoder_ms: f64,
    pub cpu_source_stft_ms: f64,
    pub b3_ms: f64,
    pub generator: GeneratorStageTimings,
    pub cpu_post_istft_ms: f64,
    pub total_ms: f64,
    pub t_frames: usize,
    pub dec_t: usize,
    pub har_frames: usize,
}

/// Optional intermediate tensors captured during [`KokoroEngine::synthesize_phonemes_with_trace`]
/// for stage-by-stage oracle verification.
#[derive(Clone, Debug)]
pub struct KokoroTrace {
    pub audio: KokoroAudio,
    pub bert_dur: Vec<f32>,
    pub d_en: Vec<f32>,
    pub f0: Vec<f32>,
    pub n_feat: Vec<f32>,
    pub asr: Vec<f32>,
    pub har_source: Vec<f32>,
    pub spec_mag: Vec<f32>,
    pub spec_phase: Vec<f32>,
    pub spec_frames: usize,
}

/// Loaded Kokoro-82M neural TTS engine on a `gpu_rt::Backend`.
pub struct KokoroEngine<B: Backend> {
    config: KokoroConfig,
    precision: KokoroPrecision,
    bill: KokoroBill,
    voices: VoiceStore,
    gpu: KokoroGpu<B>,
    albert: AlbertGpu<B>,
    text_enc: TextEncoderGpu<B>,
    predictor: PredictorGpu<B>,
    decoder: DecoderGpu<B>,
    generator: GeneratorGpu<B>,
}

impl<B: Backend> KokoroEngine<B> {
    /// Admits, pre-folds weight-norm parameters, and loads Kokoro-82M from `dir` onto `device`.
    pub fn load(dir: &Path, precision: KokoroPrecision, device: Arc<B>) -> Result<Self> {
        let admission = admit_kokoro_dir(dir)?;
        Self::load_from_admission(&admission, precision, device)
    }

    /// Loads Kokoro-82M from a pre-validated [`KokoroAdmission`].
    pub fn load_from_admission(
        admission: &KokoroAdmission,
        precision: KokoroPrecision,
        device: Arc<B>,
    ) -> Result<Self> {
        let bill = admission.bill(precision);
        let shard = Shard::open(&admission.model_path)?;
        let gpu = KokoroGpu::new(device)?;
        let loader = TensorLoader::new(&shard, precision);

        let albert = AlbertGpu::load(&admission.config, &loader, &gpu)?;
        let text_enc = TextEncoderGpu::load(&admission.config, &loader, &gpu)?;
        let predictor = PredictorGpu::load(&admission.config, &loader, &gpu)?;
        let decoder = DecoderGpu::load(&admission.config, &loader, &gpu)?;
        let generator = GeneratorGpu::load(&admission.config, &loader, &gpu)?;

        // Detach mmap pages once weights are resident on device.
        shard.release_pages();

        let voices = VoiceStore::new(
            admission.voices_dir.clone(),
            admission.config.style_dim,
            admission.voice_names.clone(),
        );

        Ok(KokoroEngine {
            config: admission.config.clone(),
            precision,
            bill,
            voices,
            gpu,
            albert,
            text_enc,
            predictor,
            decoder,
            generator,
        })
    }

    pub fn config(&self) -> &KokoroConfig {
        &self.config
    }

    pub fn precision(&self) -> KokoroPrecision {
        self.precision
    }

    pub fn bill(&self) -> KokoroBill {
        self.bill
    }

    pub fn voices(&self) -> &VoiceStore {
        &self.voices
    }

    /// Synthesizes `24 kHz` mono PCM audio directly from an IPA phoneme string `phonemes`,
    /// voice specification (`"af_heart"` or `"af_heart:0.7,af_bella:0.3"`), `speed`, and
    /// `source_mode`.
    pub fn synthesize_phonemes(
        &self,
        phonemes: &str,
        voice_spec: &str,
        speed: f32,
        source_mode: SourceMode,
    ) -> Result<KokoroAudio> {
        let trace = self.synthesize_internal(phonemes, voice_spec, speed, source_mode, false)?;
        Ok(trace.audio)
    }

    /// Same as [`Self::synthesize_phonemes`], additionally returning intermediate neural tensors
    /// (`bert_dur`, `d_en`, `F0`, `N`, `asr`, `har_source`, `spec_mag`, `spec_phase`).
    pub fn synthesize_phonemes_with_trace(
        &self,
        phonemes: &str,
        voice_spec: &str,
        speed: f32,
        source_mode: SourceMode,
    ) -> Result<KokoroTrace> {
        self.synthesize_internal(phonemes, voice_spec, speed, source_mode, true)
    }

    /// Runs `Decoder + Generator` directly from `(asr, F0, N)` and a precomputed source STFT
    /// `har [2 * n_freq, har_frames]` (used by K0 oracle parity tests).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn run_decoder_generator_from_har_stft(
        &self,
        asr_host: &[f32],
        f0_host: &[f32],
        n_host: &[f32],
        har_host: &[f32],
        har_frames: usize,
        t_frames: usize,
        voice_spec: &str,
        phoneme_len: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let pack = self.voices.resolve_voice_pack(voice_spec)?;
        let (s_ref_slice, _) = pack.split_for_phoneme_len(phoneme_len);
        let s_ref = self.gpu.upload_scratch_f32(s_ref_slice)?;
        let asr_v = self.gpu.upload_scratch_f32(asr_host)?;
        let f0_v = self.gpu.upload_scratch_f32(f0_host)?;
        let n_v = self.gpu.upload_scratch_f32(n_host)?;
        let har_v = self.gpu.upload_scratch_f32(har_host)?;

        let mut b = self.gpu.backend.begin();
        let (dec_x, dec_t) = self
            .decoder
            .forward(&self.gpu, &mut b, &asr_v, &f0_v, &n_v, &s_ref, t_frames)?;
        let (post_v, post_frames) = self
            .generator
            .forward_neural(&self.gpu, &mut b, &dec_x, dec_t, &har_v, har_frames, &s_ref)?;
        let post_keep = alloc_scratch_f32(
            &self.gpu,
            (2 * self.generator.n_freq() * post_frames) as u64,
        )?;
        self.gpu.ops.copy(&mut b, &post_v, &post_keep)?;
        let tk = self.gpu.backend.commit(b);
        self.gpu.backend.wait(tk)?;

        let post_host = self.gpu.read_f32(&post_keep)?;
        let target_samples = dec_t * self.generator.upsample_factor();
        self.generator
            .post_istft(&post_host, post_frames, target_samples)
    }

    /// Runs `Decoder + Generator` directly from `(asr, F0, N, har_source)` using `audio_dsp` STFT
    /// (used by K0 oracle F32-vs-BF16 parity tests).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn run_decoder_generator_from_tensors(
        &self,
        asr_host: &[f32],
        f0_host: &[f32],
        n_host: &[f32],
        har_source: &[f32],
        t_frames: usize,
        voice_spec: &str,
        phoneme_len: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let (har_host, har_frames) = self.generator.stft_of_source(har_source)?;
        self.run_decoder_generator_from_har_stft(
            asr_host,
            f0_host,
            n_host,
            &har_host,
            har_frames,
            t_frames,
            voice_spec,
            phoneme_len,
        )
    }

    /// Profiles a single utterance stage-by-stage (warm end-to-end batch timings + fine-grained
    /// sub-stage GPU timings).
    #[doc(hidden)]
    pub fn profile_utterance(
        &self,
        phonemes: &str,
        voice_spec: &str,
        speed: f32,
        source_mode: SourceMode,
    ) -> Result<KokoroStageTimings> {
        use std::time::Instant;
        let phoneme_len = phonemes.chars().count();
        let input_ids = self.config.tokenize_phonemes(phonemes)?;
        let seq_len = input_ids.len();
        let pack = self.voices.resolve_voice_pack(voice_spec)?;
        let (s_ref_slice, s_dur_slice) = pack.split_for_phoneme_len(phoneme_len);
        let s_ref = self.gpu.upload_scratch_f32(s_ref_slice)?;
        let s_dur = self.gpu.upload_scratch_f32(s_dur_slice)?;
        let h = self.config.hidden_dim;
        let hs = h + self.config.style_dim;

        // First: real batched stage timings (b1, b2, cpu_source, b3, cpu_istft)
        let t_total = Instant::now();

        let t_b1 = Instant::now();
        let mut b1 = self.gpu.backend.begin();
        let (_bert_dur_v, d_en_lt_v) = self.albert.forward(&self.gpu, &mut b1, &input_ids)?;
        let t_en_v = self.text_enc.forward(&self.gpu, &mut b1, &input_ids)?;
        let (d_v, dur_logits_v) = self
            .predictor
            .forward_duration(&self.gpu, &mut b1, &d_en_lt_v, &s_dur, seq_len)?;
        let d_keep = alloc_scratch_f32(&self.gpu, (seq_len * hs) as u64)?;
        let t_en_keep = alloc_scratch_f32(&self.gpu, (h * seq_len) as u64)?;
        let dur_logits_keep = alloc_scratch_f32(&self.gpu, (seq_len * self.config.max_dur) as u64)?;
        self.gpu.ops.copy(&mut b1, &d_v, &d_keep)?;
        self.gpu.ops.copy(&mut b1, &t_en_v, &t_en_keep)?;
        self.gpu
            .ops
            .copy(&mut b1, &dur_logits_v, &dur_logits_keep)?;
        let tk1 = self.gpu.backend.commit(b1);
        self.gpu.backend.wait(tk1)?;
        let b1_ms = t_b1.elapsed().as_secs_f64() * 1000.0;

        let dur_logits_host = self.gpu.read_f32(&dur_logits_keep)?;
        let (_raw, _dur, align_indices) =
            compute_durations_and_alignment(&dur_logits_host, seq_len, self.config.max_dur, speed)?;
        let t_frames = align_indices.len();
        let align_view = self.gpu.upload_scratch_u32(&align_indices)?;

        let t_b2 = Instant::now();
        let mut b2 = self.gpu.backend.begin();
        let d_ct = self
            .gpu
            .scratch(&mut b2, Elem::F32, (hs * seq_len) as u64)?;
        self.gpu
            .transpose_2d(&mut b2, &d_keep, seq_len, hs, &d_ct)?;
        let en = self
            .gpu
            .scratch(&mut b2, Elem::F32, (hs * t_frames) as u64)?;
        self.gpu
            .gather_align(&mut b2, &d_ct, &align_view, hs, seq_len, t_frames, &en)?;
        let asr = self
            .gpu
            .scratch(&mut b2, Elem::F32, (h * t_frames) as u64)?;
        self.gpu
            .gather_align(&mut b2, &t_en_keep, &align_view, h, seq_len, t_frames, &asr)?;
        let (f0_v, n_v) = self
            .predictor
            .forward_f0_n(&self.gpu, &mut b2, &en, &s_dur, t_frames)?;
        let (dec_x_v, dec_t) = self
            .decoder
            .forward(&self.gpu, &mut b2, &asr, &f0_v, &n_v, &s_ref, t_frames)?;
        let f0_keep = alloc_scratch_f32(&self.gpu, (2 * t_frames) as u64)?;
        let dec_x_keep = alloc_scratch_f32(
            &self.gpu,
            (self.config.istftnet.upsample_initial_channel * dec_t) as u64,
        )?;
        let en_keep = alloc_scratch_f32(&self.gpu, (hs * t_frames) as u64)?;
        let asr_keep = alloc_scratch_f32(&self.gpu, (h * t_frames) as u64)?;
        let n_keep = alloc_scratch_f32(&self.gpu, (2 * t_frames) as u64)?;
        self.gpu.ops.copy(&mut b2, &f0_v, &f0_keep)?;
        self.gpu.ops.copy(&mut b2, &dec_x_v, &dec_x_keep)?;
        self.gpu.ops.copy(&mut b2, &en, &en_keep)?;
        self.gpu.ops.copy(&mut b2, &asr, &asr_keep)?;
        self.gpu.ops.copy(&mut b2, &n_v, &n_keep)?;
        let tk2 = self.gpu.backend.commit(b2);
        self.gpu.backend.wait(tk2)?;
        let b2_ms = t_b2.elapsed().as_secs_f64() * 1000.0;

        let t_src = Instant::now();
        let f0_host = self.gpu.read_f32(&f0_keep)?;
        let (_har_source, har_host, har_frames) = self
            .generator
            .build_source_and_stft(&f0_host, source_mode)?;
        let har_view = self.gpu.upload_scratch_f32(&har_host)?;
        let cpu_source_stft_ms = t_src.elapsed().as_secs_f64() * 1000.0;

        let t_b3 = Instant::now();
        let mut b3 = self.gpu.backend.begin();
        let (post_v, post_frames) = self.generator.forward_neural(
            &self.gpu,
            &mut b3,
            &dec_x_keep,
            dec_t,
            &har_view,
            har_frames,
            &s_ref,
        )?;
        let post_keep = alloc_scratch_f32(
            &self.gpu,
            (2 * self.generator.n_freq() * post_frames) as u64,
        )?;
        self.gpu.ops.copy(&mut b3, &post_v, &post_keep)?;
        let tk3 = self.gpu.backend.commit(b3);
        self.gpu.backend.wait(tk3)?;
        let b3_ms = t_b3.elapsed().as_secs_f64() * 1000.0;

        let t_istft = Instant::now();
        let post_host = self.gpu.read_f32(&post_keep)?;
        let target_samples = dec_t * self.generator.upsample_factor();
        let _ = self
            .generator
            .post_istft_opt(&post_host, post_frames, target_samples, false)?;
        let cpu_post_istft_ms = t_istft.elapsed().as_secs_f64() * 1000.0;

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        // Sub-stage breakdowns for b1, b2, b3:
        let ta = Instant::now();
        let mut b = self.gpu.backend.begin();
        let (_, d_en_lt) = self.albert.forward(&self.gpu, &mut b, &input_ids)?;
        let d_en_keep = alloc_scratch_f32(&self.gpu, (seq_len * h) as u64)?;
        self.gpu.ops.copy(&mut b, &d_en_lt, &d_en_keep)?;
        let tk = self.gpu.backend.commit(b);
        self.gpu.backend.wait(tk)?;
        let b1_albert_ms = ta.elapsed().as_secs_f64() * 1000.0;

        let tt = Instant::now();
        let mut b = self.gpu.backend.begin();
        let _ = self.text_enc.forward(&self.gpu, &mut b, &input_ids)?;
        let tk = self.gpu.backend.commit(b);
        self.gpu.backend.wait(tk)?;
        let b1_text_enc_ms = tt.elapsed().as_secs_f64() * 1000.0;

        let tp = Instant::now();
        let mut b = self.gpu.backend.begin();
        let _ = self
            .predictor
            .forward_duration(&self.gpu, &mut b, &d_en_keep, &s_dur, seq_len)?;
        let tk = self.gpu.backend.commit(b);
        self.gpu.backend.wait(tk)?;
        let b1_pred_dur_ms = tp.elapsed().as_secs_f64() * 1000.0;

        let tf = Instant::now();
        let mut b = self.gpu.backend.begin();
        let _ = self
            .predictor
            .forward_f0_n(&self.gpu, &mut b, &en_keep, &s_dur, t_frames)?;
        let tk = self.gpu.backend.commit(b);
        self.gpu.backend.wait(tk)?;
        let b2_f0n_ms = tf.elapsed().as_secs_f64() * 1000.0;

        let td = Instant::now();
        let mut b = self.gpu.backend.begin();
        let _ = self.decoder.forward(
            &self.gpu, &mut b, &asr_keep, &f0_keep, &n_keep, &s_ref, t_frames,
        )?;
        let tk = self.gpu.backend.commit(b);
        self.gpu.backend.wait(tk)?;
        let b2_decoder_ms = td.elapsed().as_secs_f64() * 1000.0;

        let generator = self.generator.forward_neural_profiled(
            &self.gpu,
            &dec_x_keep,
            dec_t,
            &har_view,
            har_frames,
            &s_ref,
        )?;

        Ok(KokoroStageTimings {
            b1_ms,
            b1_albert_ms,
            b1_text_enc_ms,
            b1_pred_dur_ms,
            b2_ms,
            b2_f0n_ms,
            b2_decoder_ms,
            cpu_source_stft_ms,
            b3_ms,
            generator,
            cpu_post_istft_ms,
            total_ms,
            t_frames,
            dec_t,
            har_frames,
        })
    }

    fn synthesize_internal(
        &self,
        phonemes: &str,
        voice_spec: &str,
        speed: f32,
        source_mode: SourceMode,
        capture_trace: bool,
    ) -> Result<KokoroTrace> {
        let phoneme_len = phonemes.chars().count();
        if phoneme_len == 0 {
            return Err(KokoroError::Input(
                "phoneme string must not be empty".into(),
            ));
        }

        let input_ids = self.config.tokenize_phonemes(phonemes)?;
        let seq_len = input_ids.len();
        let pack = self.voices.resolve_voice_pack(voice_spec)?;
        let (s_ref_slice, s_dur_slice) = pack.split_for_phoneme_len(phoneme_len);
        let s_ref = self.gpu.upload_scratch_f32(s_ref_slice)?;
        let s_dur = self.gpu.upload_scratch_f32(s_dur_slice)?;

        // --- Batch 1: PLBERT + bert_encoder + text_encoder + DurationEncoder + duration_proj ---
        let mut b1 = self.gpu.backend.begin();
        let (bert_dur_v, d_en_lt_v) = self.albert.forward(&self.gpu, &mut b1, &input_ids)?;
        let t_en_v = self.text_enc.forward(&self.gpu, &mut b1, &input_ids)?;
        let (d_v, dur_logits_v) = self
            .predictor
            .forward_duration(&self.gpu, &mut b1, &d_en_lt_v, &s_dur, seq_len)?;

        // Persist views needed across batches into dedicated scratch allocations via copy, OR keep
        // them by committing b1 and reading dur_logits after copying d_v/t_en_v?
        // NOTE: ScratchPool recycles batch leases on commit/wait! So views that cross batches must
        // be allocated directly via `backend.alloc(..., BufKind::Scratch)` (not pool-leased to b1).
        let h = self.config.hidden_dim;
        let hs = h + self.config.style_dim;
        let d_keep = alloc_scratch_f32(&self.gpu, (seq_len * hs) as u64)?;
        let t_en_keep = alloc_scratch_f32(&self.gpu, (h * seq_len) as u64)?;
        let dur_logits_keep = alloc_scratch_f32(&self.gpu, (seq_len * self.config.max_dur) as u64)?;
        self.gpu.ops.copy(&mut b1, &d_v, &d_keep)?;
        self.gpu.ops.copy(&mut b1, &t_en_v, &t_en_keep)?;
        self.gpu
            .ops
            .copy(&mut b1, &dur_logits_v, &dur_logits_keep)?;

        let trace_b1 = if capture_trace {
            let bd =
                alloc_scratch_f32(&self.gpu, (seq_len * self.config.plbert.hidden_size) as u64)?;
            let de = alloc_scratch_f32(&self.gpu, (h * seq_len) as u64)?;
            self.gpu.ops.copy(&mut b1, &bert_dur_v, &bd)?;
            self.gpu
                .transpose_2d(&mut b1, &d_en_lt_v, seq_len, h, &de)?;
            Some((bd, de))
        } else {
            None
        };

        let t1 = self.gpu.backend.commit(b1);
        self.gpu.backend.wait(t1)?;

        let dur_logits_host = self.gpu.read_f32(&dur_logits_keep)?;
        let (pred_dur_raw, pred_dur, align_indices) =
            compute_durations_and_alignment(&dur_logits_host, seq_len, self.config.max_dur, speed)?;
        let t_frames = align_indices.len();
        let align_view = self.gpu.upload_scratch_u32(&align_indices)?;

        // --- Batch 2: Monotonic align + F0Ntrain + Decoder ---
        let mut b2 = self.gpu.backend.begin();
        let d_ct = self
            .gpu
            .scratch(&mut b2, Elem::F32, (hs * seq_len) as u64)?;
        self.gpu
            .transpose_2d(&mut b2, &d_keep, seq_len, hs, &d_ct)?;
        let en = self
            .gpu
            .scratch(&mut b2, Elem::F32, (hs * t_frames) as u64)?;
        self.gpu
            .gather_align(&mut b2, &d_ct, &align_view, hs, seq_len, t_frames, &en)?;
        let asr = self
            .gpu
            .scratch(&mut b2, Elem::F32, (h * t_frames) as u64)?;
        self.gpu
            .gather_align(&mut b2, &t_en_keep, &align_view, h, seq_len, t_frames, &asr)?;

        let (f0_v, n_v) = self
            .predictor
            .forward_f0_n(&self.gpu, &mut b2, &en, &s_dur, t_frames)?;
        let (dec_x_v, dec_t) = self
            .decoder
            .forward(&self.gpu, &mut b2, &asr, &f0_v, &n_v, &s_ref, t_frames)?;

        let f0_keep = alloc_scratch_f32(&self.gpu, (2 * t_frames) as u64)?;
        let dec_x_keep = alloc_scratch_f32(
            &self.gpu,
            (self.config.istftnet.upsample_initial_channel * dec_t) as u64,
        )?;
        self.gpu.ops.copy(&mut b2, &f0_v, &f0_keep)?;
        self.gpu.ops.copy(&mut b2, &dec_x_v, &dec_x_keep)?;

        let trace_b2 = if capture_trace {
            let n_keep = alloc_scratch_f32(&self.gpu, (2 * t_frames) as u64)?;
            let asr_keep = alloc_scratch_f32(&self.gpu, (h * t_frames) as u64)?;
            self.gpu.ops.copy(&mut b2, &n_v, &n_keep)?;
            self.gpu.ops.copy(&mut b2, &asr, &asr_keep)?;
            Some((n_keep, asr_keep))
        } else {
            None
        };

        let t2 = self.gpu.backend.commit(b2);
        self.gpu.backend.wait(t2)?;

        let f0_host = self.gpu.read_f32(&f0_keep)?;
        let (har_source, har_host, har_frames) = self
            .generator
            .build_source_and_stft(&f0_host, source_mode)?;
        let har_view = self.gpu.upload_scratch_f32(&har_host)?;

        // --- Batch 3: ISTFTNet neural vocoder ---
        let mut b3 = self.gpu.backend.begin();
        let (post_v, post_frames) = self.generator.forward_neural(
            &self.gpu,
            &mut b3,
            &dec_x_keep,
            dec_t,
            &har_view,
            har_frames,
            &s_ref,
        )?;
        let post_keep = alloc_scratch_f32(
            &self.gpu,
            (2 * self.generator.n_freq() * post_frames) as u64,
        )?;
        self.gpu.ops.copy(&mut b3, &post_v, &post_keep)?;

        let t3 = self.gpu.backend.commit(b3);
        self.gpu.backend.wait(t3)?;

        let post_host = self.gpu.read_f32(&post_keep)?;
        let target_samples = dec_t * self.generator.upsample_factor();
        let (spec_mag, spec_phase, samples) = self.generator.post_istft_opt(
            &post_host,
            post_frames,
            target_samples,
            capture_trace,
        )?;

        let (bert_dur, d_en) = if let Some((bd, de)) = trace_b1 {
            (self.gpu.read_f32(&bd)?, self.gpu.read_f32(&de)?)
        } else {
            (Vec::new(), Vec::new())
        };
        let (n_feat, asr_host) = if let Some((nk, ak)) = trace_b2 {
            (self.gpu.read_f32(&nk)?, self.gpu.read_f32(&ak)?)
        } else {
            (Vec::new(), Vec::new())
        };

        let audio = KokoroAudio {
            samples,
            sample_rate: SAMPLE_RATE,
            input_ids,
            pred_dur,
            pred_dur_raw,
        };

        Ok(KokoroTrace {
            audio,
            bert_dur,
            d_en,
            f0: if capture_trace { f0_host } else { Vec::new() },
            n_feat,
            asr: asr_host,
            har_source: if capture_trace {
                har_source
            } else {
                Vec::new()
            },
            spec_mag: if capture_trace { spec_mag } else { Vec::new() },
            spec_phase: if capture_trace {
                spec_phase
            } else {
                Vec::new()
            },
            spec_frames: post_frames,
        })
    }
}

fn alloc_scratch_f32<B: Backend>(gpu: &KokoroGpu<B>, len: u64) -> Result<gpu_rt::View<B>> {
    let buf = gpu.backend.alloc(len * 4, gpu_rt::BufKind::Scratch)?;
    Ok(gpu_rt::View::new(buf, Elem::F32, len))
}
