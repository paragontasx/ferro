//! Drama 3 tokenizer, split-prefix prompt builder, and reference-aligned top-k/top-p sampler.

use std::path::Path;

use tokenizers::Tokenizer;

use crate::config::{Drama3Config, NUM_CODEBOOKS};
use crate::error::{Drama3Error, Result};

/// Sampling parameters for Drama 3 semantic & residual codebook generation.
#[derive(Clone, Debug)]
pub struct Drama3Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_window: usize,
    pub repetition_retry_temperature: f32,
    pub repetition_retry_top_p: f32,
    pub greedy: bool,
    pub seed: u64,
}

impl Default for Drama3Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.85,
            top_k: 30,
            top_p: 0.90,
            repetition_window: 16,
            repetition_retry_temperature: 1.0,
            repetition_retry_top_p: 0.95,
            greedy: false,
            seed: 42,
        }
    }
}

/// Thin wrapper around Drama 3's HuggingFace `tokenizer.json`.
pub struct Drama3Tokenizer {
    inner: Tokenizer,
}

impl Drama3Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = Tokenizer::from_file(path)
            .map_err(|e| Drama3Error::Tokenizer(format!("load {}: {e}", path.display())))?;
        Ok(Self { inner })
    }

    pub fn encode_ids(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| Drama3Error::Tokenizer(format!("encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Formats `text` with `<|speaker:0|> ` unless it already starts with an explicit `<|speaker:` tag.
    pub fn tag_speaker(text: &str) -> String {
        let trimmed = text.trim_start();
        if trimmed.starts_with("<|speaker:") {
            text.to_string()
        } else {
            format!("<|speaker:0|> {text}")
        }
    }

    /// Builds the cacheable system/reference prefix frames (`[T_ref, 11]`).
    ///
    /// Splitting here lets us cache the exact post-reference `(BackboneState, TowerState)` per
    /// `(audio_sha256, ref_text)` and reuse it bit-for-bit across turns!
    pub fn build_reference_prefix(
        &self,
        cfg: &Drama3Config,
        reference: Option<(&str, &[[u32; NUM_CODEBOOKS]])>,
    ) -> Result<Vec<[u32; 11]>> {
        let mut frames = Vec::new();
        let push_text = |out: &mut Vec<[u32; 11]>, s: &str| -> Result<()> {
            for id in self.encode_ids(s)? {
                let mut row = [0u32; 11];
                row[0] = id;
                out.push(row);
            }
            Ok(())
        };

        push_text(&mut frames, "<|im_start|>system\n")?;
        if let Some((ref_text, ref_codes)) = reference {
            let tagged_ref = Self::tag_speaker(ref_text.trim());
            push_text(
                &mut frames,
                "convert the provided text to speech reference to the following:",
            )?;
            push_text(
                &mut frames,
                &format!("\n\n[Reference 1]\nText: {tagged_ref}\nSpeech: "),
            )?;
            for codes in ref_codes {
                let mut row = [0u32; 11];
                row[0] = cfg.semantic_start_token_id + codes[0];
                row[1..11].copy_from_slice(codes);
                frames.push(row);
            }
        } else {
            push_text(&mut frames, "convert the provided text to speech")?;
        }
        push_text(&mut frames, "<|im_end|>\n")?;
        Ok(frames)
    }

    /// Builds the per-utterance turn suffix frames (`[T_turn, 11]`):
    /// `<|im_start|>user\n<|speaker:0|> {target_text}<|im_end|>\n<|im_start|>assistant\n<|voice|>`
    pub fn build_turn_suffix(&self, target_text: &str) -> Result<Vec<[u32; 11]>> {
        let tagged = Self::tag_speaker(target_text);
        let mut frames = Vec::new();
        for seg in [
            "<|im_start|>user\n",
            tagged.as_str(),
            "<|im_end|>\n",
            "<|im_start|>assistant\n<|voice|>",
        ] {
            for id in self.encode_ids(seg)? {
                let mut row = [0u32; 11];
                row[0] = id;
                frames.push(row);
            }
        }
        Ok(frames)
    }
}

/// Deterministic SplitMix64 sampler implementing Drama 3's keep-crossing / repetition-retry policy.
pub struct Drama3Sampler {
    cfg: Drama3Sampling,
    rng: u64,
}

impl Drama3Sampler {
    pub fn new(cfg: Drama3Sampling) -> Self {
        let seed = if cfg.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            cfg.seed
        };
        Self { cfg, rng: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1).
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    fn argmax(logits: &[f32]) -> usize {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    }

    fn sample_top_k_top_p(
        &mut self,
        logits: &[f32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
        keep_crossing: bool,
    ) -> usize {
        if logits.is_empty() {
            return 0;
        }
        if self.cfg.greedy || temperature <= 1e-5 {
            return Self::argmax(logits);
        }
        let inv_t = 1.0f32 / temperature.max(1e-5);
        let mut max_v = f32::NEG_INFINITY;
        for &v in logits {
            let s = v * inv_t;
            if s.is_finite() && s > max_v {
                max_v = s;
            }
        }
        if !max_v.is_finite() {
            return 0;
        }

        // Full log-sum-exp for exact nucleus probability cutoffs.
        let mut total_exp = 0.0f64;
        let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(logits.len());
        for (i, &v) in logits.iter().enumerate() {
            let s = v * inv_t - max_v;
            let e = if s.is_finite() {
                f64::from(s).exp()
            } else {
                0.0
            };
            total_exp += e;
            pairs.push((i, s));
        }

        let k = if top_k == 0 {
            pairs.len()
        } else {
            top_k.min(pairs.len())
        };
        if k < pairs.len() {
            pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            pairs.truncate(k);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let inv_total = if total_exp > 0.0 {
            1.0 / total_exp
        } else {
            1.0
        };
        let mut kept: Vec<(usize, f64)> = Vec::with_capacity(k);
        let mut cum = 0.0f64;
        let top_p_f64 = f64::from(top_p);
        for (rank, &(idx, scaled)) in pairs.iter().enumerate() {
            let p = f64::from(scaled).exp() * inv_total;
            let drop = if rank == 0 {
                false
            } else if keep_crossing {
                cum > top_p_f64
            } else {
                cum + p > top_p_f64
            };
            cum += p;
            if drop {
                break;
            }
            kept.push((idx, p));
        }
        if kept.is_empty() {
            return pairs[0].0;
        }
        let sum_p: f64 = kept.iter().map(|(_, p)| *p).sum();
        let mut r = f64::from(self.next_f32()) * sum_p;
        for &(idx, p) in &kept {
            r -= p;
            if r <= 0.0 {
                return idx;
            }
        }
        kept.last().map_or(pairs[0].0, |&(idx, _)| idx)
    }

    /// Samples the semantic token (or EOS) from `semantic_head` logits `[4097]`, applying the
    /// 16-token repetition-window retry policy.
    pub fn sample_semantic(&mut self, logits: &[f32], cfg: &Drama3Config, history: &[u32]) -> u32 {
        let sem_vocab = cfg.semantic_vocab_size();
        let idx_to_tok = |idx: usize| -> u32 {
            if idx >= sem_vocab {
                cfg.eos_token_id
            } else {
                cfg.semantic_start_token_id + idx as u32
            }
        };

        let first_idx = self.sample_top_k_top_p(
            logits,
            self.cfg.temperature,
            self.cfg.top_k,
            self.cfg.top_p,
            true,
        );
        let first_tok = idx_to_tok(first_idx);
        if !self.cfg.greedy
            && first_tok >= cfg.semantic_start_token_id
            && first_tok <= cfg.semantic_end_token_id
            && history.contains(&first_tok)
        {
            let retry_idx = self.sample_top_k_top_p(
                logits,
                self.cfg.repetition_retry_temperature,
                self.cfg.top_k,
                self.cfg.repetition_retry_top_p,
                true,
            );
            return idx_to_tok(retry_idx);
        }
        first_tok
    }

    /// Draws 9 deterministic uniform floats in `[0, 1)` for single-batch GPU residual codebook sampling.
    pub fn next_residual_uniforms(&mut self) -> [f32; crate::config::NUM_RESIDUAL_CODEBOOKS] {
        std::array::from_fn(|_| self.next_f32())
    }

    /// Samples one residual codebook (`c1..c9`) from its `4096`-way logits.
    pub fn sample_residual(&mut self, logits: &[f32]) -> u32 {
        self.sample_top_k_top_p(
            logits,
            self.cfg.temperature,
            self.cfg.top_k,
            self.cfg.top_p,
            false,
        ) as u32
    }
}
