//! Full FP32 CPU reference twin for Qwen4 (`PLAN-qwen4-35b-a3b.md §3.2–§3.5`).
//!
//! Supports both batch prefill (`prefill`), incremental cached decode (`decode_step`),
//! and exact state snapshot/restore (`TwinState::clone`) for DFlash2 speculative rollback.

pub mod deltanet;
pub mod hc;
pub mod moe;
pub mod ops;
pub mod ple;
pub mod qsa;

use std::path::Path;

use safetensors_mmap::Pack;

use crate::admit::{AdmissionReport, AdmitOpts, admit_pack, auto_attach_sidecar_ple};
use crate::config::{LayerType, Qwen4Config};
use crate::error::{Qwen4Error, Result};
use crate::twin::deltanet::{DeltaNetState, DeltaNetWeights};
use crate::twin::hc::HyperConnectionWeights;
use crate::twin::moe::SparseMoeWeights;
use crate::twin::ple::{PleLayerState, PleLayerWeights};
use crate::twin::qsa::{QsaState, QsaWeights};
use crate::vision::preprocess::{RgbImage, preprocess_rgb};
use crate::vision::rope::compute_3d_position_ids;
use crate::vision::twin::VisionTwin;
use crate::weights::{Linear2d, PackReader};

/// Per-layer attention block weights.
#[derive(Clone, Debug)]
pub enum AttnBlockWeights {
    DeltaNet(DeltaNetWeights),
    Qsa(QsaWeights),
}

/// Complete weights for one Qwen4 transformer layer.
#[derive(Clone, Debug)]
pub struct TwinLayerWeights {
    pub ple: Option<PleLayerWeights>,
    pub attn_hc: HyperConnectionWeights,
    pub attn: AttnBlockWeights,
    pub mlp_hc: HyperConnectionWeights,
    pub moe: SparseMoeWeights,
}

/// Complete FP32 CPU reference model for Qwen4.
#[derive(Clone, Debug)]
pub struct TwinModel {
    pub config: Qwen4Config,
    pub embed_tokens: Linear2d,
    pub layers: Vec<TwinLayerWeights>,
    pub final_hc_mixer: HyperConnectionWeights,
    pub lm_head: Linear2d,
    pub vision: Option<VisionTwin>,
}

/// Mutable inference state for [`TwinModel`]. Cloneable for exact speculative rollback snapshots.
#[derive(Clone, Debug, PartialEq)]
pub struct TwinState {
    pub ple_states: Vec<Option<PleLayerState>>,
    pub deltanet_states: Vec<Option<DeltaNetState>>,
    pub qsa_states: Vec<Option<QsaState>>,
    pub seq_len: usize,
    pub rope_pos: usize,
}

impl TwinState {
    /// Creates a zero-initialized state matching `model`.
    pub fn new(model: &TwinModel) -> Self {
        let mut ple_states = Vec::with_capacity(model.layers.len());
        let mut deltanet_states = Vec::with_capacity(model.layers.len());
        let mut qsa_states = Vec::with_capacity(model.layers.len());

        for layer in &model.layers {
            ple_states.push(layer.ple.as_ref().map(PleLayerState::new));
            match &layer.attn {
                AttnBlockWeights::DeltaNet(dn) => {
                    deltanet_states.push(Some(DeltaNetState::new(dn)));
                    qsa_states.push(None);
                }
                AttnBlockWeights::Qsa(_) => {
                    deltanet_states.push(None);
                    qsa_states.push(Some(QsaState::new()));
                }
            }
        }

        Self {
            ple_states,
            deltanet_states,
            qsa_states,
            seq_len: 0,
            rope_pos: 0,
        }
    }

    /// Captures an exact deep copy of all recurrent + KV + PLE states (for DFlash2 rollback).
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    /// Restores all recurrent + KV + PLE states from a previously captured snapshot.
    pub fn restore(&mut self, snap: &Self) {
        *self = snap.clone();
    }
}

impl TwinModel {
    /// Admits and loads a Qwen4 pack directory into the FP32 CPU twin.
    pub fn load_dir(dir: &Path, opts: &AdmitOpts) -> Result<(AdmissionReport, Self)> {
        let config = Qwen4Config::from_dir(dir)?;
        let pack = Pack::open(dir)?;
        let mut eff_opts = opts.clone();
        auto_attach_sidecar_ple(dir, &config, &pack, &mut eff_opts);
        let report = admit_pack(&config, &pack, &eff_opts)?;
        let model = Self::load_pack(&pack, &report)?;
        Ok((report, model))
    }

    /// Loads an already-admitted [`Pack`] into the FP32 CPU twin.
    pub fn load_pack(pack: &Pack, report: &AdmissionReport) -> Result<Self> {
        let cfg = &report.config;
        let tc = &cfg.text_config;
        let reader = PackReader::open(pack, report)?;

        let vocab = tc.vocab_size as usize;
        let h = tc.hidden_size as usize;

        let embed_tokens = reader.load_linear_2d("embed_tokens", vocab, h)?;
        let final_hc_mixer =
            HyperConnectionWeights::load(&reader, "hyper_connection_mixer", tc, false)?;
        let lm_head = if cfg.tie_word_embeddings
            && !report.canonical_to_raw.contains_key("lm_head.weight")
            && !report.canonical_to_raw.contains_key("lm_head.trellis")
        {
            embed_tokens.clone()
        } else {
            reader.load_linear_2d("lm_head", vocab, h)?
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
        for i in 0..tc.num_hidden_layers as usize {
            let ple = match tc.ple_ordinal_at(i) {
                Some(ord) => Some(PleLayerWeights::load(&reader, i, ord, tc)?),
                None => None,
            };
            let base = format!("layers.{i}");
            let attn_hc = HyperConnectionWeights::load(
                &reader,
                &format!("{base}.attn_hyper_connection"),
                tc,
                true,
            )?;
            let attn = match tc.layer_types[i] {
                LayerType::LinearAttention => {
                    AttnBlockWeights::DeltaNet(DeltaNetWeights::load(&reader, i, tc)?)
                }
                LayerType::FullAttention => {
                    AttnBlockWeights::Qsa(QsaWeights::load(&reader, i, tc)?)
                }
            };
            let mlp_hc = HyperConnectionWeights::load(
                &reader,
                &format!("{base}.mlp_hyper_connection"),
                tc,
                true,
            )?;
            let moe = SparseMoeWeights::load(&reader, i, tc)?;
            layers.push(TwinLayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                moe,
            });
        }

        let vision = if report.has_vision {
            Some(VisionTwin::load_pack(pack, report)?)
        } else {
            None
        };

        Ok(Self {
            config: cfg.clone(),
            embed_tokens,
            layers,
            final_hc_mixer,
            lm_head,
            vision,
        })
    }

    fn init_hc_streams_from_emb(&self, emb: &[f32]) -> Vec<f32> {
        let hc_count = self.config.text_config.hc_count as usize;
        let mut h = Vec::with_capacity(hc_count * emb.len());
        for _ in 0..hc_count {
            h.extend_from_slice(emb);
        }
        h
    }

    /// Creates a fresh inference state for this model.
    pub fn new_state(&self) -> TwinState {
        TwinState::new(self)
    }

    fn init_hc_streams(&self, token_id: u32) -> Result<Vec<f32>> {
        let vocab = self.config.text_config.vocab_size;
        if token_id >= vocab {
            return Err(Qwen4Error::InvalidInput(format!(
                "token_id {token_id} >= vocab_size {vocab}"
            )));
        }
        let hc_count = self.config.text_config.hc_count as usize;
        let emb = self.embed_tokens.row(token_id as usize);
        let mut h = Vec::with_capacity(hc_count * emb.len());
        for _ in 0..hc_count {
            h.extend_from_slice(emb);
        }
        Ok(h)
    }

    /// Incremental cached decode for a single token, returning FP32 logits `[vocab_size]`.
    pub fn decode_step(&self, state: &mut TwinState, token_id: u32) -> Result<Vec<f32>> {
        let mut h = self.init_hc_streams(token_id)?;

        for (i, layer) in self.layers.iter().enumerate() {
            // 1. Optional PLE layer (before attn_hyper_connection).
            if let Some(ref ple_w) = layer.ple {
                let ple_st = state.ple_states[i].as_mut().expect("ple state");
                ple_w.step(ple_st, token_id, &mut h);
            }

            // 2. Pre-attention Hyper-Connection -> attention -> writeback.
            let (x_attn, inj_attn) = layer.attn_hc.pre_block(&h);
            let attn_out = match &layer.attn {
                AttnBlockWeights::DeltaNet(dn) => {
                    let st = state.deltanet_states[i].as_mut().expect("deltanet state");
                    dn.step(st, &x_attn)
                }
                AttnBlockWeights::Qsa(qsa) => {
                    let st = state.qsa_states[i].as_mut().expect("qsa state");
                    let rp = state.rope_pos;
                    qsa.step_at_pos3(st, &x_attn, [rp, rp, rp])
                }
            };
            layer.attn_hc.writeback(&mut h, &attn_out, &inj_attn);

            // 3. Pre-MLP Hyper-Connection -> Sparse MoE + shared expert -> writeback.
            let (x_mlp, inj_mlp) = layer.mlp_hc.pre_block(&h);
            let mlp_out = layer.moe.forward_token(&x_mlp);
            layer.mlp_hc.writeback(&mut h, &mlp_out, &inj_mlp);
        }

        // 4. Final `hyper_connection_mixer` collapse -> `lm_head`.
        let (x_final, _) = self.final_hc_mixer.pre_block(&h);
        let mut logits = vec![0.0f32; self.lm_head.out_features];
        self.lm_head.matvec(&x_final, &mut logits);
        state.seq_len += 1;
        state.rope_pos += 1;
        Ok(logits)
    }

    /// Batch prefill over `token_ids`, returning `[T][vocab_size]` FP32 logits and updating `state`
    /// identically to calling [`Self::decode_step`] sequentially.
    pub fn prefill(&self, state: &mut TwinState, token_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.prefill_with_media(state, token_ids, &[])
    }

    /// Multimodal batch prefill over `token_ids` with attached RGB images `(first_pos, &RgbImage)`,
    /// scattering encoded vision embeddings before `embed_repeat_hc` and applying interleaved 3D mRoPE.
    pub fn prefill_with_media(
        &self,
        state: &mut TwinState,
        token_ids: &[u32],
        images: &[(usize, &RgbImage)],
    ) -> Result<Vec<Vec<f32>>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        let t_len = token_ids.len();
        let h_dim = self.config.text_config.hidden_size as usize;

        let mut hs: Vec<Vec<f32>> = Vec::with_capacity(t_len);
        for &tok in token_ids {
            hs.push(self.init_hc_streams(tok)?);
        }

        let (pos3s, next_rope_pos) = if images.is_empty() {
            let rp0 = state.rope_pos;
            let p3 = (0..t_len).map(|i| [rp0 + i; 3]).collect::<Vec<_>>();
            (p3, rp0 + t_len)
        } else {
            let vt = self.vision.as_ref().ok_or_else(|| {
                Qwen4Error::InvalidInput("TwinModel has no loaded vision tower".into())
            })?;
            let mut grids = Vec::with_capacity(images.len());
            for &(first_pos, rgb) in images {
                let patches = preprocess_rgb(rgb, &vt.config)?;
                let n_merged = patches.num_merged_tokens(vt.config.spatial_merge_size) as usize;
                let vis_emb = vt.forward(&patches)?;
                if first_pos + n_merged > t_len {
                    return Err(Qwen4Error::InvalidInput(format!(
                        "image span {}..{} exceeds prompt len {t_len}",
                        first_pos,
                        first_pos + n_merged
                    )));
                }
                for m in 0..n_merged {
                    let row = &vis_emb[m * h_dim..(m + 1) * h_dim];
                    hs[first_pos + m] = self.init_hc_streams_from_emb(row);
                }
                grids.push(patches.grid_thw);
            }
            let ([pt, ph, pw], nrp) = compute_3d_position_ids(
                token_ids,
                self.config.image_token_id,
                self.config.video_token_id,
                &grids,
                vt.config.spatial_merge_size,
                state.rope_pos as u32,
            )?;
            let p3 = (0..t_len)
                .map(|i| [pt[i] as usize, ph[i] as usize, pw[i] as usize])
                .collect::<Vec<_>>();
            (p3, nrp as usize)
        };

        for (i, layer) in self.layers.iter().enumerate() {
            // 1. Optional PLE layer across all `T` tokens (batch dilated conv1d).
            if let Some(ref ple_w) = layer.ple {
                let ple_st = state.ple_states[i].as_mut().expect("ple state");
                ple_w.prefill(ple_st, token_ids, &mut hs);
            }

            // 2. Pre-attention Hyper-Connection across all `T` tokens.
            let mut x_attns = Vec::with_capacity(t_len);
            let mut inj_attns = Vec::with_capacity(t_len);
            for h in &hs {
                let (x_in, inj) = layer.attn_hc.pre_block(h);
                x_attns.push(x_in);
                inj_attns.push(inj);
            }

            // 3. Batch attention (DeltaNet batch conv+recurrence, or QSA full-batch KV+indexer).
            let attn_outs = match &layer.attn {
                AttnBlockWeights::DeltaNet(dn) => {
                    let st = state.deltanet_states[i].as_mut().expect("deltanet state");
                    dn.prefill(st, &x_attns)
                }
                AttnBlockWeights::Qsa(qsa) => {
                    let st = state.qsa_states[i].as_mut().expect("qsa state");
                    qsa.prefill_with_pos3(st, &x_attns, &pos3s)
                }
            };
            for t in 0..t_len {
                layer
                    .attn_hc
                    .writeback(&mut hs[t], &attn_outs[t], &inj_attns[t]);
            }

            // 4. Pre-MLP Hyper-Connection -> Sparse MoE -> writeback across all `T` tokens.
            for h in &mut hs {
                let (x_mlp, inj_mlp) = layer.mlp_hc.pre_block(h);
                let mlp_out = layer.moe.forward_token(&x_mlp);
                layer.mlp_hc.writeback(h, &mlp_out, &inj_mlp);
            }
        }

        // 5. Final `hyper_connection_mixer` -> `lm_head` for all `T` tokens.
        let mut all_logits = Vec::with_capacity(t_len);
        for h in &hs {
            let (x_final, _) = self.final_hc_mixer.pre_block(h);
            let mut logits = vec![0.0f32; self.lm_head.out_features];
            self.lm_head.matvec(&x_final, &mut logits);
            all_logits.push(logits);
        }

        state.seq_len += t_len;
        state.rope_pos = next_rope_pos;
        Ok(all_logits)
    }
}

/// Returns the argmax index of a non-empty logit slice (tie-breaking by smallest index).
pub fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(best_i, best_v), (i, &v)| {
            if v > best_v { (i, v) } else { (best_i, best_v) }
        })
        .0
}

/// Returns the maximum absolute difference between two equal-length slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}
