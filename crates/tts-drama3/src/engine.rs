//! End-to-end streaming Fish Audio Drama 3 TTS engine (`Drama3Engine`).
//!
//! Combines:
//! - 40-layer Qwen3.5-MoE backbone (`EXL3` mixed-K OR `MLX QAffine` routed experts + 8-bit dense)
//! - 13-block Audio MTP Tower (`>= 8-bit` linears + 9 codebook heads)
//! - Causal streaming 44.1 kHz Fish S1 DAC decoder + lazy on-demand reference encoder
//! - GPU-resident LRU voice-prefix cache (`(audio_sha256, ref_text)` -> Fish DAC codes +
//!   post-reference `(Backbone, Tower)` KV/SSM snapshots) for `<= 150 ms` warm cloned TTFA
//! - Causal polyphase resampling `44.1 kHz -> 24 kHz` (`80 / 147`) and per-frame barge-in cancel

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use audio_dsp::resample::RationalResampler;
use gpu_rt::{Backend, Elem};
use safetensors_mmap::Shard;

use crate::admit::{Drama3Admission, admit_drama3_dir};
use crate::backbone::{BackboneState, BackboneWeights};
use crate::config::{
    DEFAULT_FIRST_CHUNK_FRAMES, DEFAULT_STREAMING_INTERVAL_SECS, DEFAULT_VOICE_NAME,
    FADE_IN_SAMPLES_44K, FRAME_RATE_HZ, LIVE_SAMPLE_RATE, NATIVE_SAMPLE_RATE, NUM_CODEBOOKS,
    SAMPLES_PER_FRAME,
};
use crate::dac::{FishDacDecoder, FishDacDecoderState, FishDacEncoder, read_wav_mono_44k};
use crate::error::{Drama3Error, Result};
use crate::kernels::Drama3Gpu;
use crate::prompt::{Drama3Sampler, Drama3Sampling, Drama3Tokenizer};
use crate::tower::{TowerState, TowerWeights};
use crate::voice_cache::{
    CachedVoicePrefix, ResolvedVoice, VoiceCacheKey, VoicePrefixCache, VoiceSpec,
    default_voices_dir, resolve_voice_in_dir,
};

const DEFAULT_MAX_SEQ: usize = 2048;

/// Synthesis request parameters for [`Drama3Engine`].
#[derive(Clone, Debug)]
pub struct Drama3Request {
    pub text: String,
    pub voice: VoiceSpec,
    pub sample_rate: u32,
    pub max_frames: usize,
    pub first_chunk_frames: usize,
    pub streaming_interval_secs: f32,
    pub sampling: Drama3Sampling,
}

impl Drama3Request {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: VoiceSpec::Named(DEFAULT_VOICE_NAME.to_string()),
            sample_rate: LIVE_SAMPLE_RATE,
            max_frames: 600,
            first_chunk_frames: DEFAULT_FIRST_CHUNK_FRAMES,
            streaming_interval_secs: DEFAULT_STREAMING_INTERVAL_SECS,
            sampling: Drama3Sampling::default(),
        }
    }
}

/// Statistics returned by [`Drama3Engine::warm_voice`].
#[derive(Clone, Debug)]
pub struct VoiceWarmStats {
    pub voice_label: String,
    pub cache_hit: bool,
    pub ref_frames: usize,
    pub prefix_tokens: usize,
    pub dac_encode_ms: f64,
    pub prefill_ms: f64,
}

/// Per-utterance timing and output metrics returned by [`Drama3Engine::synthesize_streaming`].
#[derive(Clone, Debug)]
pub struct Drama3SynthStats {
    pub voice_label: String,
    pub voice_cache_hit: bool,
    pub sample_rate: u32,
    pub generated_frames: usize,
    pub emitted_samples: usize,
    pub cancelled: bool,
    pub voice_warm_ms: f64,
    pub suffix_prefill_ms: f64,
    pub bb_decode_ms: f64,
    pub sem_head_ms: f64,
    pub tower_decode_ms: f64,
    pub dac_decode_ms: f64,
    pub ttfa_ms: f64,
    pub total_ms: f64,
    pub audio_secs: f64,
    pub rtf: f64,
}

/// Full diagnostic trace for step-0 parity & Fish DAC SNR verification.
#[derive(Clone, Debug)]
pub struct Drama3Trace {
    pub step0_semantic_logits: Vec<f32>,
    pub generated_codes: Vec<[u32; NUM_CODEBOOKS]>,
    pub pcm_44k: Vec<f32>,
    pub stats: Drama3SynthStats,
}

/// Native Metal Fish Audio Drama 3 streaming TTS engine.
pub struct Drama3Engine<B: Backend> {
    gpu: Drama3Gpu<B>,
    admission: Drama3Admission,
    backbone: BackboneWeights<B>,
    tower: TowerWeights<B>,
    dac_decoder: FishDacDecoder<B>,
    tokenizer: Drama3Tokenizer,
    bb_state: BackboneState<B>,
    tw_state: TowerState<B>,
    dac_state: FishDacDecoderState<B>,
    voice_cache: VoicePrefixCache<B>,
    voices_dir: PathBuf,
    default_voice: String,
}

impl<B: Backend> Drama3Engine<B> {
    /// Admits and loads a Fish Audio Drama 3 pack (`EXL3` or `MLX QAffine`) onto Metal.
    pub fn load(backend: Arc<B>, dir: &Path) -> Result<Self> {
        let admission = admit_drama3_dir(dir)?;
        let gpu = Drama3Gpu::new(backend)?;
        let tokenizer = Drama3Tokenizer::from_file(&admission.tokenizer_path)?;

        let shards: Vec<Shard> = admission
            .model_shards
            .iter()
            .map(|p| Shard::open(p))
            .collect::<std::result::Result<_, _>>()?;

        let backbone = BackboneWeights::load(&gpu, &admission, &shards)?;
        let tower = TowerWeights::load(&gpu, &admission, &shards)?;
        // Drop temporary model shard mappings immediately so OS page tables detach promptly.
        for s in &shards {
            s.release_pages();
        }
        drop(shards);

        let dac_decoder = FishDacDecoder::load(&gpu, &admission.codec_path)?;
        let bb_state = BackboneState::new(&gpu, &admission.config, DEFAULT_MAX_SEQ)?;
        let tw_state = TowerState::new(&gpu, &admission.config, DEFAULT_MAX_SEQ)?;
        let dac_state = dac_decoder.new_state(&gpu, 64)?;

        let mut engine = Self {
            gpu,
            admission,
            backbone,
            tower,
            dac_decoder,
            tokenizer,
            bb_state,
            tw_state,
            dac_state,
            voice_cache: VoicePrefixCache::with_default_capacity(),
            voices_dir: default_voices_dir(),
            default_voice: DEFAULT_VOICE_NAME.to_string(),
        };
        engine.prewarm_pipelines()?;
        Ok(engine)
    }

    /// Precompiles all Metal prefill, single-step decode, tower sampling, and Fish DAC pipelines
    /// once at model load so the very first user utterance has zero JIT compilation latency.
    fn prewarm_pipelines(&mut self) -> Result<()> {
        let dummy_frame = [0u32; 11];
        // 1. Prefill path (rows = 2) -> compiles tiled Q8 matmul + prefill recurrence/attention.
        let h2 = self.backbone.forward_frames(
            &self.gpu,
            &mut self.bb_state,
            &[dummy_frame, dummy_frame],
            &self.tower.codebook_embeddings_host,
        )?;
        let d = self.admission.config.text_config.hidden_size;
        let h1 = h2.slice(0, d as u64);
        self.tower.prefill_teacher_force(
            &self.gpu,
            &mut self.tw_state,
            &h1,
            &[dummy_frame],
            &[dummy_frame],
        )?;
        // 2. Single-step decode path (rows = 1) -> compiles Q8 matvec/SwiGLU, EXL3/MLX MoE, GPU sampler.
        let (h_step, _sem) = self.backbone.forward_step_with_semantic_logits(
            &self.gpu,
            &mut self.bb_state,
            &dummy_frame,
            &self.tower.codebook_embeddings_host,
        )?;
        let _ = self.tower.decode_frame_residuals_gpu(
            &self.gpu,
            &mut self.tw_state,
            &h_step,
            &dummy_frame,
            0,
            true,
            &Drama3Sampling::default(),
            &[0.5; crate::config::NUM_RESIDUAL_CODEBOOKS],
        )?;
        // 3. Causal Fish DAC streaming path (1 frame compiles all tiled DAC kernels with minimal scratch).
        let _ = self.dac_decoder.streaming_step(
            &self.gpu,
            &mut self.dac_state,
            &[[0u32; NUM_CODEBOOKS]; 1],
        )?;
        // Reset live states cleanly and drain temporary prewarm scratch before serving.
        self.bb_state.reset(&self.gpu)?;
        self.tw_state.reset();
        self.dac_decoder
            .reset_state(&self.gpu, &mut self.dac_state)?;
        self.gpu.scratch.set_cap(Some(0));
        self.gpu.scratch.set_cap(None);
        Ok(())
    }

    pub fn admission(&self) -> &Drama3Admission {
        &self.admission
    }

    pub fn set_voices_dir(&mut self, dir: impl Into<PathBuf>) {
        self.voices_dir = dir.into();
    }

    pub fn set_default_voice(&mut self, name: impl Into<String>) {
        self.default_voice = name.into();
    }

    pub fn cached_voices_len(&self) -> usize {
        self.voice_cache.len()
    }

    /// Ensures `spec` is encoded (if reference audio) and prefilled in the GPU voice-prefix LRU cache.
    pub fn warm_voice(&mut self, spec: &VoiceSpec) -> Result<VoiceWarmStats> {
        let (key, stats) = self.ensure_voice_cached(spec)?;
        let _ = key;
        Ok(stats)
    }

    fn ensure_voice_cached(&mut self, spec: &VoiceSpec) -> Result<(VoiceCacheKey, VoiceWarmStats)> {
        let resolved = resolve_voice_in_dir(spec, &self.voices_dir, &self.default_voice)?;
        let (key, label, wav_pcm_opt, ref_text_opt) = match resolved {
            ResolvedVoice::ZeroShot => (
                VoiceCacheKey::zero_shot(),
                "zero-shot".to_string(),
                None,
                None,
            ),
            ResolvedVoice::Reference {
                label,
                wav_path,
                ref_text,
            } => {
                let (pcm_44k, raw_bytes) = read_wav_mono_44k(&wav_path)?;
                let key = VoiceCacheKey::from_reference(&raw_bytes, &ref_text);
                (key, label, Some(pcm_44k), Some(ref_text))
            }
        };

        if let Some(hit) = self.voice_cache.get_mut(&key) {
            return Ok((
                key,
                VoiceWarmStats {
                    voice_label: hit.label.clone(),
                    cache_hit: true,
                    ref_frames: hit.ref_codes.len(),
                    prefix_tokens: hit.prefix_len,
                    dac_encode_ms: 0.0,
                    prefill_ms: 0.0,
                },
            ));
        }

        // Cache miss: lazily load Fish DAC encoder, encode reference WAV, and drop encoder immediately.
        let t_enc = Instant::now();
        let ref_codes = if let Some(pcm_44k) = wav_pcm_opt.as_deref() {
            let encoder = FishDacEncoder::load(&self.gpu, &self.admission.codec_path)?;
            let codes = encoder.encode_audio_44k(&self.gpu, pcm_44k)?;
            drop(encoder);
            codes
        } else {
            Vec::new()
        };
        let dac_encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        // Prefill backbone + teacher-force tower over the cacheable reference prefix [0..P).
        let t_pf = Instant::now();
        let prefix_frames = match ref_text_opt.as_deref() {
            Some(rt) => self
                .tokenizer
                .build_reference_prefix(&self.admission.config, Some((rt, &ref_codes)))?,
            None => self
                .tokenizer
                .build_reference_prefix(&self.admission.config, None)?,
        };
        let p_len = prefix_frames.len();
        if p_len == 0 {
            return Err(Drama3Error::InvalidInput("empty reference prefix".into()));
        }

        self.bb_state.reset(&self.gpu)?;
        self.tw_state.reset();

        let hidden_all = self.backbone.forward_frames(
            &self.gpu,
            &mut self.bb_state,
            &prefix_frames,
            &self.tower.codebook_embeddings_host,
        )?;
        let d = self.admission.config.text_config.hidden_size;
        if p_len > 1 {
            let h_prefix = hidden_all.slice(0, ((p_len - 1) * d) as u64);
            self.tower.prefill_teacher_force(
                &self.gpu,
                &mut self.tw_state,
                &h_prefix,
                &prefix_frames[..p_len - 1],
                &prefix_frames[1..],
            )?;
        }

        let last_hidden = hidden_all.slice(((p_len - 1) * d) as u64, d as u64);
        let last_frame = prefix_frames[p_len - 1];
        let bb_snapshot =
            self.bb_state
                .snapshot(&self.gpu, &self.admission.config, &last_hidden, last_frame)?;
        let tw_snapshot = self.tw_state.snapshot(&self.gpu, &self.admission.config)?;
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let tail_start = p_len.saturating_sub(16);
        let tail_history: Vec<u32> = prefix_frames[tail_start..].iter().map(|r| r[0]).collect();

        let stats = VoiceWarmStats {
            voice_label: label.clone(),
            cache_hit: false,
            ref_frames: ref_codes.len(),
            prefix_tokens: p_len,
            dac_encode_ms,
            prefill_ms,
        };
        self.voice_cache.insert(CachedVoicePrefix {
            key: key.clone(),
            label,
            ref_codes,
            prefix_len: p_len,
            bb_snapshot,
            tw_snapshot,
            tail_history,
        });
        Ok((key, stats))
    }

    /// Streams synthesized mono F32 audio chunks (`req.sample_rate` = `24000` or `44100` Hz)
    /// into `on_chunk`, polling `is_cancelled()` between frames for `<= 60 ms` barge-in cancel
    /// while preserving the cached voice prefix.
    pub fn synthesize_streaming<F, C>(
        &mut self,
        req: &Drama3Request,
        mut on_chunk: F,
        mut is_cancelled: C,
    ) -> Result<Drama3SynthStats>
    where
        F: FnMut(&[f32]) -> bool,
        C: FnMut() -> bool,
    {
        self.synthesize_internal(req, &mut on_chunk, &mut is_cancelled, None)
    }

    /// Non-streaming convenience wrapper returning full PCM samples + stats.
    pub fn synthesize(&mut self, req: &Drama3Request) -> Result<(Vec<f32>, Drama3SynthStats)> {
        let mut pcm = Vec::new();
        let stats = self.synthesize_streaming(
            req,
            |chunk| {
                pcm.extend_from_slice(chunk);
                true
            },
            || false,
        )?;
        Ok((pcm, stats))
    }

    /// Full trace helper (captures step-0 semantic logits + exact generated `[F][10]` codes + 44.1 kHz PCM).
    pub fn synthesize_with_trace(&mut self, req: &Drama3Request) -> Result<Drama3Trace> {
        let mut req44 = req.clone();
        req44.sample_rate = NATIVE_SAMPLE_RATE;
        let mut pcm_44k = Vec::new();
        let mut step0_logits = Vec::new();
        let mut codes_out = Vec::new();
        let stats = self.synthesize_internal(
            &req44,
            &mut |chunk| {
                pcm_44k.extend_from_slice(chunk);
                true
            },
            &mut || false,
            Some((&mut step0_logits, &mut codes_out)),
        )?;
        Ok(Drama3Trace {
            step0_semantic_logits: step0_logits,
            generated_codes: codes_out,
            pcm_44k,
            stats,
        })
    }

    /// Decodes a sequence of 10-codebook Fish DAC frames in causal chunks of `chunk_frames` at 44.1 kHz.
    pub fn decode_dac_codes_chunked(
        &mut self,
        codes: &[[u32; NUM_CODEBOOKS]],
        chunk_frames: usize,
    ) -> Result<Vec<f32>> {
        self.dac_state = self.dac_decoder.new_state(&self.gpu, codes.len().max(64))?;
        let step = chunk_frames.max(1);
        let mut out = Vec::with_capacity(codes.len() * SAMPLES_PER_FRAME);
        for chunk in codes.chunks(step) {
            let pcm = self
                .dac_decoder
                .streaming_step(&self.gpu, &mut self.dac_state, chunk)?;
            out.extend_from_slice(&pcm);
        }
        Ok(out)
    }

    fn synthesize_internal(
        &mut self,
        req: &Drama3Request,
        on_chunk: &mut dyn FnMut(&[f32]) -> bool,
        is_cancelled: &mut dyn FnMut() -> bool,
        mut trace: Option<(&mut Vec<f32>, &mut Vec<[u32; NUM_CODEBOOKS]>)>,
    ) -> Result<Drama3SynthStats> {
        if req.sample_rate != NATIVE_SAMPLE_RATE && req.sample_rate != LIVE_SAMPLE_RATE {
            return Err(Drama3Error::InvalidInput(format!(
                "unsupported sample_rate {} (expected {} or {})",
                req.sample_rate, LIVE_SAMPLE_RATE, NATIVE_SAMPLE_RATE
            )));
        }

        let t_total = Instant::now();
        let t_warm = Instant::now();
        let (voice_key, warm_stats) = self.ensure_voice_cached(&req.voice)?;
        let voice_warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

        if is_cancelled() {
            return Ok(Drama3SynthStats {
                voice_label: warm_stats.voice_label,
                voice_cache_hit: warm_stats.cache_hit,
                sample_rate: req.sample_rate,
                generated_frames: 0,
                emitted_samples: 0,
                cancelled: true,
                voice_warm_ms,
                suffix_prefill_ms: 0.0,
                bb_decode_ms: 0.0,
                sem_head_ms: 0.0,
                tower_decode_ms: 0.0,
                dac_decode_ms: 0.0,
                ttfa_ms: 0.0,
                total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                audio_secs: 0.0,
                rtf: 0.0,
            });
        }

        // Build per-utterance user + assistant suffix frames & prefill from cached boundary,
        // fusing voice snapshot restore + DAC reset + Backbone prefill + Tower prefill + step-0
        // semantic head into ONE SINGLE Metal command buffer (eliminating 6 CPU-GPU round-trips!).
        let t_suffix = Instant::now();
        let suffix_frames = self.tokenizer.build_turn_suffix(&req.text)?;
        let s_len = suffix_frames.len();
        if s_len == 0 {
            return Err(Drama3Error::InvalidInput("empty target suffix".into()));
        }
        let d = self.admission.config.text_config.hidden_size;

        let mut batch = self.gpu.backend.begin();
        let (last_ref_hidden, last_ref_frame, mut history) = {
            let cached = self
                .voice_cache
                .get_mut(&voice_key)
                .expect("voice just inserted");
            self.bb_state.encode_restore_from(
                &self.gpu,
                &mut batch,
                &self.admission.config,
                &cached.bb_snapshot,
            )?;
            self.tw_state.encode_restore_from(
                &self.gpu,
                &mut batch,
                &self.admission.config,
                &cached.tw_snapshot,
            )?;
            (
                cached.bb_snapshot.last_hidden.clone(),
                cached.bb_snapshot.last_frame,
                cached.tail_history.clone(),
            )
        };
        self.dac_decoder
            .encode_reset_state(&self.gpu, &mut batch, &mut self.dac_state)?;

        let hidden_s = self.gpu.lease(&mut batch, Elem::BF16, (s_len * d) as u64)?;
        self.backbone.encode_forward_frames(
            &self.gpu,
            &mut batch,
            &mut self.bb_state,
            &suffix_frames,
            &self.tower.codebook_embeddings_host,
            &hidden_s,
        )?;

        // Copy final hidden row into persistent `h_step_buf` and compute step-0 semantic logits
        // concurrently with the tower teacher-forced prefill!
        self.gpu.copy_view(
            &mut batch,
            &hidden_s.slice(((s_len - 1) * d) as u64, d as u64),
            self.bb_state.h_step_buf(),
        )?;
        self.gpu.linear(
            &mut batch,
            &self.backbone.semantic_head,
            self.bb_state.h_step_buf(),
            1,
            self.bb_state.sem_logits_buf(),
        )?;

        // Exact split-boundary tower teacher-forcing:
        // tw_hidden = [last_ref_hidden, hidden_s[0..s_len-1]]
        // tw_curr   = [last_ref_frame,  suffix_frames[0..s_len-1]]
        // tw_next   = suffix_frames[0..s_len]
        let tw_hidden = self.gpu.lease(&mut batch, Elem::BF16, (s_len * d) as u64)?;
        self.gpu
            .copy_view(&mut batch, &last_ref_hidden, &tw_hidden.slice(0, d as u64))?;
        if s_len > 1 {
            let tail_elems = ((s_len - 1) * d) as u64;
            self.gpu.copy_view(
                &mut batch,
                &hidden_s.slice(0, tail_elems),
                &tw_hidden.slice(d as u64, tail_elems),
            )?;
        }
        let mut tw_curr = Vec::with_capacity(s_len);
        tw_curr.push(last_ref_frame);
        tw_curr.extend_from_slice(&suffix_frames[..s_len - 1]);
        self.tower.encode_prefill_teacher_force(
            &self.gpu,
            &mut batch,
            &mut self.tw_state,
            &tw_hidden,
            &tw_curr,
            &suffix_frames,
        )?;
        self.gpu.backend.wait(self.gpu.backend.commit(batch))?;
        let step0_sem_logits = self.gpu.read_f32(self.bb_state.sem_logits_buf())?;

        for f in &suffix_frames {
            history.push(f[0]);
        }
        let rep_win = req.sampling.repetition_window.max(1);
        if history.len() > rep_win {
            history.drain(0..history.len() - rep_win);
        }

        let mut last_hidden = self.bb_state.h_step_buf().clone();
        let mut last_frame = suffix_frames[s_len - 1];
        let suffix_prefill_ms = t_suffix.elapsed().as_secs_f64() * 1000.0;

        // Streaming chunk cadence + optional causal polyphase resampler (`44.1 kHz -> 24 kHz`).
        let first_chunk = req.first_chunk_frames.max(1);
        let next_chunk = ((req.streaming_interval_secs * FRAME_RATE_HZ).round() as usize).max(1);
        let mut resampler = if req.sample_rate == LIVE_SAMPLE_RATE {
            Some(RationalResampler::from_rates(
                NATIVE_SAMPLE_RATE,
                LIVE_SAMPLE_RATE,
            )?)
        } else {
            None
        };

        let mut sampler = Drama3Sampler::new(req.sampling.clone());
        let mut pending_codes: Vec<[u32; NUM_CODEBOOKS]> =
            Vec::with_capacity(next_chunk.max(first_chunk));
        let mut first_emitted = false;
        let mut ttfa_ms = 0.0f64;
        let mut generated_frames = 0usize;
        let mut emitted_samples = 0usize;
        let mut cancelled = false;
        let mut bb_decode_ms = 0.0f64;
        let mut sem_head_ms = 0.0f64;
        let mut tower_decode_ms = 0.0f64;
        let mut dac_decode_ms = 0.0f64;

        let cfg = self.admission.config.clone();
        let cb_vocab = cfg.audio_decoder_config.vocab_size as u32;

        // Helper closure to decode pending codes through causal Fish DAC, apply 5ms fade-in on chunk 0,
        // optionally resample 44.1 -> 24 kHz, and hand off to caller.
        let flush_dac_chunk = |dac: &FishDacDecoder<B>,
                               gpu: &Drama3Gpu<B>,
                               dac_state: &mut FishDacDecoderState<B>,
                               codes: &mut Vec<[u32; NUM_CODEBOOKS]>,
                               resampler: &mut Option<RationalResampler>,
                               first_emitted: &mut bool,
                               ttfa_ms: &mut f64,
                               dac_decode_ms: &mut f64,
                               emitted_samples: &mut usize,
                               on_chunk: &mut dyn FnMut(&[f32]) -> bool|
         -> Result<bool> {
            if codes.is_empty() {
                return Ok(true);
            }
            let t_dac = Instant::now();
            let mut pcm_44k = dac.streaming_step(gpu, dac_state, codes)?;
            *dac_decode_ms += t_dac.elapsed().as_secs_f64() * 1000.0;
            codes.clear();
            if !*first_emitted {
                let fade = FADE_IN_SAMPLES_44K.min(pcm_44k.len());
                for (i, s) in pcm_44k.iter_mut().take(fade).enumerate() {
                    *s *= (i as f32) / (fade as f32);
                }
                *first_emitted = true;
                *ttfa_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            }
            let out_slice = if let Some(rs) = resampler.as_mut() {
                let res = rs.process_chunk(&pcm_44k);
                *emitted_samples += res.len();
                if !res.is_empty() && !on_chunk(&res) {
                    return Ok(false);
                }
                return Ok(true);
            } else {
                &pcm_44k
            };
            *emitted_samples += out_slice.len();
            Ok(on_chunk(out_slice))
        };

        // Autoregressive generation loop (checks barge-in cancellation on every frame!).
        let mut next_sem_logits: Option<Vec<f32>> = Some(step0_sem_logits);
        for step in 0..req.max_frames {
            if is_cancelled() {
                cancelled = true;
                break;
            }
            if self.bb_state.pos + 1 > self.bb_state.max_seq
                || self.tw_state.pos + 1 > self.tw_state.max_seq
            {
                break;
            }

            let sem_logits = if let Some(cached) = next_sem_logits.take() {
                cached
            } else {
                let t_sem = Instant::now();
                let lg = self
                    .backbone
                    .semantic_logits(&self.gpu, &self.bb_state, &last_hidden)?;
                sem_head_ms += t_sem.elapsed().as_secs_f64() * 1000.0;
                lg
            };
            if step == 0
                && let Some((ref mut s0, _)) = trace
            {
                s0.extend_from_slice(&sem_logits);
            }
            let main_tok = sampler.sample_semantic(&sem_logits, &cfg, &history);
            if main_tok == cfg.eos_token_id {
                break;
            }
            if is_cancelled() {
                cancelled = true;
                break;
            }

            let is_sem =
                main_tok >= cfg.semantic_start_token_id && main_tok <= cfg.semantic_end_token_id;
            let c0 = if is_sem {
                (main_tok - cfg.semantic_start_token_id).min(cb_vocab - 1)
            } else {
                0
            };

            let t_tw = Instant::now();
            let rand_u = sampler.next_residual_uniforms();
            let codes = self.tower.decode_frame_residuals_gpu(
                &self.gpu,
                &mut self.tw_state,
                &last_hidden,
                &last_frame,
                c0,
                is_sem,
                &req.sampling,
                &rand_u,
            )?;
            tower_decode_ms += t_tw.elapsed().as_secs_f64() * 1000.0;

            if let Some((_, ref mut trace_codes)) = trace {
                trace_codes.push(codes);
            }

            let mut next_frame = [0u32; 11];
            next_frame[0] = main_tok;
            next_frame[1..11].copy_from_slice(&codes);
            pending_codes.push(codes);
            generated_frames += 1;

            history.push(main_tok);
            if history.len() > rep_win {
                history.remove(0);
            }
            last_frame = next_frame;

            let target_chunk = if first_emitted {
                next_chunk
            } else {
                first_chunk
            };
            if pending_codes.len() >= target_chunk {
                if is_cancelled() {
                    cancelled = true;
                    break;
                }
                let keep_going = flush_dac_chunk(
                    &self.dac_decoder,
                    &self.gpu,
                    &mut self.dac_state,
                    &mut pending_codes,
                    &mut resampler,
                    &mut first_emitted,
                    &mut ttfa_ms,
                    &mut dac_decode_ms,
                    &mut emitted_samples,
                    on_chunk,
                )?;
                if !keep_going {
                    cancelled = true;
                    break;
                }
            }

            if step + 1 < req.max_frames {
                if is_cancelled() {
                    cancelled = true;
                    break;
                }
                let t_bb = Instant::now();
                let (h_next, lg_next) = self.backbone.forward_step_with_semantic_logits(
                    &self.gpu,
                    &mut self.bb_state,
                    &last_frame,
                    &self.tower.codebook_embeddings_host,
                )?;
                bb_decode_ms += t_bb.elapsed().as_secs_f64() * 1000.0;
                last_hidden = h_next;
                next_sem_logits = Some(lg_next);
            }
        }

        // Flush any remaining generated frames + resampler tail if not cancelled.
        if !cancelled && !pending_codes.is_empty() {
            let _ = flush_dac_chunk(
                &self.dac_decoder,
                &self.gpu,
                &mut self.dac_state,
                &mut pending_codes,
                &mut resampler,
                &mut first_emitted,
                &mut ttfa_ms,
                &mut dac_decode_ms,
                &mut emitted_samples,
                on_chunk,
            )?;
        }
        if !cancelled && let Some(rs) = resampler.as_mut() {
            let tail = rs.flush();
            if !tail.is_empty() {
                emitted_samples += tail.len();
                let _ = on_chunk(&tail);
            }
        }

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let audio_secs =
            (generated_frames * SAMPLES_PER_FRAME) as f64 / f64::from(NATIVE_SAMPLE_RATE);
        let rtf = if audio_secs > 1e-6 {
            (total_ms / 1000.0) / audio_secs
        } else {
            0.0
        };

        Ok(Drama3SynthStats {
            voice_label: warm_stats.voice_label,
            voice_cache_hit: warm_stats.cache_hit,
            sample_rate: req.sample_rate,
            generated_frames,
            emitted_samples,
            cancelled,
            voice_warm_ms,
            suffix_prefill_ms,
            bb_decode_ms,
            sem_head_ms,
            tower_decode_ms,
            dac_decode_ms,
            ttfa_ms,
            total_ms,
            audio_secs,
            rtf,
        })
    }
}
