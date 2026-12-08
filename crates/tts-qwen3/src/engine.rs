//! End-to-end streaming `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` engine.
//!
//! Supports:
//! - True incremental chunk streaming (`synthesize_streaming`) checking `cancel_check()` on
//!   **every** 12.5 Hz codec frame for instant barge-in cancellation.
//! - Left-context chunked vocoder decode (`left_context_frames = 25` default).
//! - Automatic `5 ms` (`120`-sample) linear fade-in on the first emitted chunk of each span.
//! - Deterministic greedy (`temperature = 0.0`) and natural (`temperature = 0.9`) sampling.
//! - Diagnostic trace generation (`synthesize_with_trace`) for oracle parity verification.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use gpu_rt::Backend;
use safetensors_mmap::Shard;

use crate::admit::{Qwen3TtsAdmission, admit_qwen3_tts_dir};
use crate::bill::{Qwen3TtsBill, VocoderPrecision};
use crate::code_predictor::{CodePredictorState, CodePredictorWeights, code_predictor_frame};
use crate::config::{
    DEFAULT_LANGUAGE, DEFAULT_LEFT_CONTEXT_FRAMES, DEFAULT_SPEAKER,
    DEFAULT_STREAMING_INTERVAL_SECS, FADE_IN_SAMPLES, FRAME_RATE_HZ, Qwen3TtsConfig, SAMPLE_RATE,
    SpeakerEncoderConfig, SpeechTokenizerConfig,
};
use crate::error::Result;
use crate::kernels::{Qwen3Gpu, build_shard_index};
use crate::prompt::{MmapTextEmbedding, PreparedPromptTokens, Qwen2Tokenizer};
use crate::speaker_encoder::{
    SpeakerEmbedCache, SpeakerEncoder, read_wav_file, resolve_base_voice_wav,
};
use crate::talker::{
    SamplingConfig, SplitMix64, TALKER_MAX_SEQ, TalkerState, TalkerWeights, sample_talker_token,
    talker_forward,
};
use crate::vocoder::VocoderDecoder;

/// Parameters for one streaming or full synthesis call.
#[derive(Clone, Debug)]
pub struct Qwen3SynthParams {
    pub text: String,
    /// CustomVoice speaker name (`"serena"` default).
    pub speaker: String,
    /// Language name (`"English"` default, or `"auto"`).
    pub language: String,
    /// Optional persona tag (`"warm"`, `"clear"`, `"neutral"`, `"urgent"`, `"calm"`).
    pub persona: Option<String>,
    /// Optional explicit style instruction override (dropped to `None` on `0b6`).
    pub instruct: Option<String>,
    /// Optional reference WAV path for `1.7B-Base` / `0.6B-Base` voice cloning (cached by SHA-256).
    pub ref_audio_path: Option<PathBuf>,
    /// Streaming chunk interval in seconds (`0.4` default -> `5` frames = `9,600` samples).
    pub streaming_interval_secs: f32,
    /// Left-context frames prepended to each streamed vocoder chunk (`25` default).
    pub left_context_frames: usize,
    /// Maximum generated codec frames (`512` default ≈ `41 s` max).
    pub max_frames: usize,
    /// Sampling configuration (default: `SamplingConfig::natural(42)`).
    pub sampling: SamplingConfig,
    /// Apply `5 ms` (`120`-sample) linear fade-in to the first emitted chunk of the span (`true` default).
    pub apply_fade_in: bool,
}

impl Qwen3SynthParams {
    pub fn new(text: impl Into<String>) -> Self {
        Qwen3SynthParams {
            text: text.into(),
            speaker: DEFAULT_SPEAKER.to_string(),
            language: DEFAULT_LANGUAGE.to_string(),
            persona: None,
            instruct: None,
            ref_audio_path: None,
            streaming_interval_secs: DEFAULT_STREAMING_INTERVAL_SECS,
            left_context_frames: DEFAULT_LEFT_CONTEXT_FRAMES,
            max_frames: 512,
            sampling: SamplingConfig::default(),
            apply_fade_in: true,
        }
    }

    /// Computes chunk size in 12.5 Hz codec frames (`(streaming_interval_secs * 12.5).round().max(1)`).
    pub fn chunk_frames(&self) -> usize {
        (self.streaming_interval_secs * FRAME_RATE_HZ)
            .round()
            .max(1.0) as usize
    }
}

/// Summary statistics returned by [`Qwen3TtsEngine::synthesize_streaming`].
#[derive(Clone, Debug)]
pub struct StreamingStats {
    pub sample_rate: u32,
    pub frames_generated: usize,
    pub chunks_emitted: usize,
    pub samples_emitted: usize,
    pub cancelled: bool,
    pub hit_eos: bool,
    pub ttfa_ms: Option<f64>,
    pub total_ms: f64,
}

impl StreamingStats {
    pub fn audio_duration_secs(&self) -> f64 {
        self.samples_emitted as f64 / SAMPLE_RATE as f64
    }

    pub fn rtf(&self) -> f64 {
        let dur = self.audio_duration_secs();
        if dur <= 0.0 {
            0.0
        } else {
            (self.total_ms / 1000.0) / dur
        }
    }
}

/// Full diagnostic synthesis trace for oracle parity verification.
#[derive(Clone, Debug)]
pub struct Qwen3SynthTrace {
    pub prompt_tokens: PreparedPromptTokens,
    pub prefill_embeds: Vec<f32>,
    pub tts_pad_embed: Vec<f32>,
    pub step0_talker_logits: Vec<f32>,
    pub step0_talker_hidden: Vec<f32>,
    pub step0_cp_logits: Vec<f32>,
    pub codes: Vec<[u32; 16]>,
    pub wav_full: Vec<f32>,
}

/// Applies an in-place linear fade-in over `min(fade_samples, pcm.len())` samples (`0.0 -> 1.0`).
pub fn apply_linear_fade_in(pcm: &mut [f32], fade_samples: usize) {
    let n = fade_samples.min(pcm.len());
    if n == 0 {
        return;
    }
    let denom = n as f32;
    for (i, sample) in pcm.iter_mut().take(n).enumerate() {
        *sample *= i as f32 / denom;
    }
}

/// Clean-room streaming `Qwen3-TTS-12Hz` engine (`0.6B-CustomVoice` and `1.7B-Base` voice clone).
pub struct Qwen3TtsEngine<B: Backend> {
    pub gpu: Qwen3Gpu<B>,
    pub admission: Qwen3TtsAdmission,
    pub bill: Qwen3TtsBill,
    pub tokenizer: Qwen2Tokenizer,
    pub text_embedding: MmapTextEmbedding,
    pub talker: TalkerWeights<B>,
    pub talker_state: TalkerState<B>,
    pub code_predictor: CodePredictorWeights<B>,
    pub cp_state: CodePredictorState<B>,
    pub vocoder: VocoderDecoder<B>,
    pub speaker_encoder: Option<SpeakerEncoder>,
    pub speaker_cache: SpeakerEmbedCache,
}

impl<B: Backend> Qwen3TtsEngine<B> {
    /// Admits and loads a `Qwen3-TTS-12Hz` (`0.6B-CustomVoice` or `1.7B-Base`) snapshot onto `backend`.
    ///
    /// Keeps `talker.model.text_embedding` (`593.5 MiB`) host-mmap'd and loads only `decoder.*`
    /// weights from `speech_tokenizer/model.safetensors`.
    pub fn load(
        backend: Arc<B>,
        snapshot_dir: &Path,
        vocoder_precision: VocoderPrecision,
    ) -> Result<Self> {
        let admission = admit_qwen3_tts_dir(snapshot_dir)?;
        let bill = admission.bill(vocoder_precision);
        let gpu = Qwen3Gpu::new(backend)?;

        let tokenizer = Qwen2Tokenizer::from_dir(&admission.root_dir)?;
        let text_embedding = MmapTextEmbedding::open(&admission.main_model_path)?;

        // Upload Talker + CodePredictor GPU weights (excluding text_embedding), plus optional
        // ECAPA-TDNN speaker encoder for `Base` voice cloning, then release mmap pages.
        let (talker, code_predictor, speaker_encoder) = {
            let main_shard = Shard::open(&admission.main_model_path)?;
            let main_idx = build_shard_index(&main_shard);
            let talker = TalkerWeights::load(
                &gpu,
                &main_shard,
                &main_idx,
                &admission.config.talker_config,
            )?;
            let code_predictor = CodePredictorWeights::load(
                &gpu,
                &main_shard,
                &main_idx,
                &admission.config.talker_config.code_predictor_config,
                admission.config.talker_config.hidden_size,
            )?;
            let speaker_encoder = if admission.has_speaker_encoder {
                let se_cfg = admission
                    .config
                    .speaker_encoder_config
                    .clone()
                    .unwrap_or_else(|| SpeakerEncoderConfig {
                        mel_dim: 128,
                        enc_dim: admission.config.talker_config.hidden_size,
                        enc_channels: vec![512, 512, 512, 512, 1536],
                        enc_kernel_sizes: vec![5, 3, 3, 3, 1],
                        enc_dilations: vec![1, 2, 3, 4, 1],
                        enc_attention_channels: 128,
                        enc_res2net_scale: 8,
                        enc_se_channels: 128,
                        sample_rate: SAMPLE_RATE,
                    });
                Some(SpeakerEncoder::load(&main_shard, &main_idx, &se_cfg)?)
            } else {
                None
            };
            main_shard.release_pages();
            (talker, code_predictor, speaker_encoder)
        };

        // Upload 12Hz Vocoder decoder.* weights (skipping all encoder.*), then drop shard.
        let vocoder = {
            let st_shard = Shard::open(&admission.speech_tokenizer_model_path)?;
            let st_idx = build_shard_index(&st_shard);
            let voc = VocoderDecoder::load(
                &gpu,
                &st_shard,
                &st_idx,
                &admission.speech_tokenizer_config,
                vocoder_precision,
            )?;
            st_shard.release_pages();
            voc
        };

        let talker_state = TalkerState::new(&gpu, &admission.config.talker_config, TALKER_MAX_SEQ)?;
        let cp_state = CodePredictorState::new(
            &gpu,
            &admission.config.talker_config.code_predictor_config,
            admission.config.talker_config.hidden_size,
        )?;

        Ok(Qwen3TtsEngine {
            gpu,
            admission,
            bill,
            tokenizer,
            text_embedding,
            talker,
            talker_state,
            code_predictor,
            cp_state,
            vocoder,
            speaker_encoder,
            speaker_cache: SpeakerEmbedCache::with_default_capacity(),
        })
    }

    /// Pre-computes and caches the ECAPA-TDNN speaker embedding for `wav_path` on `Base` models.
    /// Returns `Ok(true)` on cache hit, `Ok(false)` when newly encoded.
    pub fn warm_voice_clone(&mut self, wav_path: &Path) -> Result<bool> {
        let Some(ref enc) = self.speaker_encoder else {
            return Ok(true);
        };
        let bytes = read_wav_file(wav_path)?;
        let key = SpeakerEmbedCache::hash_bytes(&bytes);
        if self.speaker_cache.get_mut(&key).is_some() {
            return Ok(true);
        }
        let emb = enc.encode_wav_bytes(&bytes)?;
        self.speaker_cache.insert(key, emb);
        Ok(false)
    }

    fn resolve_prompt_and_speaker(
        &mut self,
        params: &Qwen3SynthParams,
    ) -> Result<(PreparedPromptTokens, Option<Vec<f32>>)> {
        if self.admission.config.is_base() {
            let wav_opt = resolve_base_voice_wav(&params.speaker, params.ref_audio_path.as_deref());
            let spk_emb = if let (Some(enc), Some(wav_path)) =
                (self.speaker_encoder.as_ref(), wav_opt.as_deref())
            {
                let bytes = read_wav_file(wav_path)?;
                let key = SpeakerEmbedCache::hash_bytes(&bytes);
                if let Some(hit) = self.speaker_cache.get_mut(&key) {
                    Some(hit.to_vec())
                } else {
                    let emb = enc.encode_wav_bytes(&bytes)?;
                    self.speaker_cache.insert(key, emb.clone());
                    Some(emb)
                }
            } else {
                None
            };
            let prompt = PreparedPromptTokens::build_base(
                &self.admission.config,
                &self.tokenizer,
                &params.text,
                &params.language,
                spk_emb.is_some(),
            )?;
            Ok((prompt, spk_emb))
        } else {
            let prompt = PreparedPromptTokens::build(
                &self.admission.config,
                &self.tokenizer,
                &params.text,
                &params.speaker,
                &params.language,
                params.persona.as_deref(),
                params.instruct.as_deref(),
            )?;
            Ok((prompt, None))
        }
    }

    pub fn config(&self) -> &Qwen3TtsConfig {
        &self.admission.config
    }

    pub fn speech_tokenizer_config(&self) -> &SpeechTokenizerConfig {
        &self.admission.speech_tokenizer_config
    }

    /// Streams `24 kHz` `f32` PCM chunks incrementally as codec frames are generated.
    ///
    /// - Calls `cancel_check()` before **every** codec frame so barge-in aborts immediately.
    /// - Every `chunk_frames = (streaming_interval_secs * 12.5).round().max(1)` frames (and on EOS
    ///   flush), decodes with `left_context_frames` (`25` default), applies a `5 ms` (`120`-sample)
    ///   linear fade-in on the first emitted chunk, and invokes `on_chunk(&pcm)`.
    /// - If `on_chunk` returns `false`, streaming stops immediately (`cancelled = true`).
    pub fn synthesize_streaming<C, F>(
        &mut self,
        params: &Qwen3SynthParams,
        mut cancel_check: C,
        mut on_chunk: F,
    ) -> Result<StreamingStats>
    where
        C: FnMut() -> bool,
        F: FnMut(&[f32]) -> bool,
    {
        let t0 = Instant::now();
        if cancel_check() {
            return Ok(StreamingStats {
                sample_rate: SAMPLE_RATE,
                frames_generated: 0,
                chunks_emitted: 0,
                samples_emitted: 0,
                cancelled: true,
                hit_eos: false,
                ttfa_ms: None,
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let (prompt, spk_emb) = self.resolve_prompt_and_speaker(params)?;
        let (prefill_embeds, tts_pad_embed) = self.talker.build_prefill_embeds_with_speaker(
            &self.gpu,
            &self.admission.config,
            &self.text_embedding,
            &prompt,
            spk_emb.as_deref(),
        )?;

        self.talker_state.reset();
        let eos_id = self.admission.config.talker_config.codec_eos_token_id;
        let max_steps = params.max_frames.min(
            self.talker_state
                .max_seq
                .saturating_sub(prompt.prefill_len()),
        );
        let chunk_frames = params.chunk_frames();

        let mut rng = SplitMix64::new(params.sampling.seed);
        let mut generated_c0: Vec<u32> = Vec::with_capacity(max_steps);
        let mut all_frames: Vec<[u32; 16]> = Vec::with_capacity(max_steps);
        let mut emitted_frames = 0usize;
        let mut chunks_emitted = 0usize;
        let mut samples_emitted = 0usize;
        let mut ttfa_ms: Option<f64> = None;
        let mut cancelled = false;
        let mut hit_eos = false;

        for step in 0..max_steps {
            if cancel_check() {
                cancelled = true;
                break;
            }

            let logits = if step == 0 {
                talker_forward(
                    &self.gpu,
                    &self.talker,
                    &mut self.talker_state,
                    &prefill_embeds,
                    prompt.prefill_len(),
                )?
            } else {
                talker_forward(
                    &self.gpu,
                    &self.talker,
                    &mut self.talker_state,
                    &self.cp_state.next_talker_embed,
                    1,
                )?
            };

            let code_0 =
                sample_talker_token(&logits, eos_id, &generated_c0, &params.sampling, &mut rng);

            if code_0 == eos_id {
                hit_eos = true;
                break;
            }

            let (frame_codes, _) = code_predictor_frame(
                &self.gpu,
                &self.code_predictor,
                &mut self.cp_state,
                &self.talker_state.last_hidden,
                &tts_pad_embed,
                &self.talker.codec_embedding,
                code_0,
                &params.sampling,
                &mut rng,
                false,
            )?;

            generated_c0.push(code_0);
            all_frames.push(frame_codes);

            let pending = all_frames.len() - emitted_frames;
            if pending >= chunk_frames {
                let mut pcm = self.vocoder.decode_chunk_left_context(
                    &self.gpu,
                    &all_frames,
                    emitted_frames,
                    pending,
                    params.left_context_frames,
                )?;
                if chunks_emitted == 0 && params.apply_fade_in {
                    apply_linear_fade_in(&mut pcm, FADE_IN_SAMPLES);
                }
                if ttfa_ms.is_none() {
                    ttfa_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
                emitted_frames += pending;
                chunks_emitted += 1;
                samples_emitted += pcm.len();
                if !on_chunk(&pcm) {
                    cancelled = true;
                    break;
                }
            }
        }

        // Flush any remaining frames when not cancelled.
        if !cancelled && emitted_frames < all_frames.len() {
            let pending = all_frames.len() - emitted_frames;
            let mut pcm = self.vocoder.decode_chunk_left_context(
                &self.gpu,
                &all_frames,
                emitted_frames,
                pending,
                params.left_context_frames,
            )?;
            if chunks_emitted == 0 && params.apply_fade_in {
                apply_linear_fade_in(&mut pcm, FADE_IN_SAMPLES);
            }
            if ttfa_ms.is_none() {
                ttfa_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
            }
            chunks_emitted += 1;
            samples_emitted += pcm.len();
            let _ = on_chunk(&pcm);
        }

        Ok(StreamingStats {
            sample_rate: SAMPLE_RATE,
            frames_generated: all_frames.len(),
            chunks_emitted,
            samples_emitted,
            cancelled,
            hit_eos,
            ttfa_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Runs full synthesis and returns step-0 diagnostic tensors + generated codec matrix + full
    /// decoded waveform for oracle parity tests.
    pub fn synthesize_with_trace(&mut self, params: &Qwen3SynthParams) -> Result<Qwen3SynthTrace> {
        let (prompt, spk_emb) = self.resolve_prompt_and_speaker(params)?;
        let (prefill_view, tts_pad_view) = self.talker.build_prefill_embeds_with_speaker(
            &self.gpu,
            &self.admission.config,
            &self.text_embedding,
            &prompt,
            spk_emb.as_deref(),
        )?;
        let prefill_embeds = self.gpu.read_f32(&prefill_view)?;
        let tts_pad_embed = self.gpu.read_f32(&tts_pad_view)?;

        self.talker_state.reset();
        let eos_id = self.admission.config.talker_config.codec_eos_token_id;
        let max_steps = params.max_frames.min(
            self.talker_state
                .max_seq
                .saturating_sub(prompt.prefill_len()),
        );

        let mut rng = SplitMix64::new(params.sampling.seed);
        let mut generated_c0: Vec<u32> = Vec::with_capacity(max_steps);
        let mut codes: Vec<[u32; 16]> = Vec::with_capacity(max_steps);
        let mut step0_talker_logits = Vec::new();
        let mut step0_talker_hidden = Vec::new();
        let mut step0_cp_logits = Vec::new();

        for step in 0..max_steps {
            let logits = if step == 0 {
                talker_forward(
                    &self.gpu,
                    &self.talker,
                    &mut self.talker_state,
                    &prefill_view,
                    prompt.prefill_len(),
                )?
            } else {
                talker_forward(
                    &self.gpu,
                    &self.talker,
                    &mut self.talker_state,
                    &self.cp_state.next_talker_embed,
                    1,
                )?
            };

            if step == 0 {
                step0_talker_logits = logits.clone();
                step0_talker_hidden = self.gpu.read_f32(&self.talker_state.last_hidden)?;
            }

            let code_0 =
                sample_talker_token(&logits, eos_id, &generated_c0, &params.sampling, &mut rng);
            if code_0 == eos_id {
                break;
            }

            let (frame_codes, maybe_cp_logits) = code_predictor_frame(
                &self.gpu,
                &self.code_predictor,
                &mut self.cp_state,
                &self.talker_state.last_hidden,
                &tts_pad_view,
                &self.talker.codec_embedding,
                code_0,
                &params.sampling,
                &mut rng,
                step == 0,
            )?;
            if let Some(cp_l) = maybe_cp_logits {
                step0_cp_logits = cp_l;
            }
            generated_c0.push(code_0);
            codes.push(frame_codes);
        }

        let wav_full = self.vocoder.decode(&self.gpu, &codes)?;

        Ok(Qwen3SynthTrace {
            prompt_tokens: prompt,
            prefill_embeds,
            tts_pad_embed,
            step0_talker_logits,
            step0_talker_hidden,
            step0_cp_logits,
            codes,
            wav_full,
        })
    }
}
