//! 40-layer Qwen3.5-MoE hybrid backbone for Fish Audio Drama 3 (30 Gated DeltaNet + 10 Full GQA).
//!
//! Supports BOTH:
//! - Clean-room Ferro EXL3 routed expert banks (`Exl3ExpertProjBank`, uniform or mixed `K in {2,3,4}`).
//! - MLX `switch_mlp` affine routed expert banks (`QAffineMoeWeight`, `bits in {3,4,6,8}`).
//!
//! Keeps `embed_tokens` (`[252288, 2048]` BF16, `~1.03 GB`) host-mmap'd (with the `4096` semantic
//! rows copied into a tiny `16 MB` hot RAM slice) to preserve GPU memory headroom.

use std::collections::BTreeMap;

use exl3_kernels::Exl3ExpertProjBank;
use exl3_ref::Codebook;
use gpu_rt::{Backend, Elem, View};
use half::{bf16, f16};
use ops::q_affine::{QAffineMoeInput, QAffineMoeWeight};
use safetensors_mmap::{Dtype, Shard, TensorEntry};

use crate::admit::{Drama3Admission, TensorLoc};
use crate::config::{Drama3Config, Drama3ExpertFormat};
use crate::error::{Drama3Error, Result};
use crate::kernels::{
    Drama3Gpu, Drama3Linear, load_f32_from_shards, load_linear_from_shards, read_entry_f32,
    shard_entry,
};

const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Routed MoE expert storage for one backbone layer.
pub enum Drama3Experts<B: Backend> {
    Exl3 {
        gate: Exl3ExpertProjBank<B>,
        up: Exl3ExpertProjBank<B>,
        down: Exl3ExpertProjBank<B>,
    },
    MlxQAffine {
        gate: QAffineMoeWeight<B>,
        up: QAffineMoeWeight<B>,
        down: QAffineMoeWeight<B>,
    },
}

enum BackboneAttn<B: Backend> {
    Linear {
        in_proj_qkv: Drama3Linear<B>,
        in_proj_z: Drama3Linear<B>,
        in_proj_a: Drama3Linear<B>,
        in_proj_b: Drama3Linear<B>,
        out_proj: Drama3Linear<B>,
        conv_w: View<B>,  // [conv_dim * 4] F32
        a_log: View<B>,   // [v_heads] F32
        dt_bias: View<B>, // [v_heads] F32
        norm_w: View<B>,  // [v_dim] F32
    },
    Full {
        q_proj: Drama3Linear<B>,
        k_proj: Drama3Linear<B>,
        v_proj: Drama3Linear<B>,
        o_proj: Drama3Linear<B>,
        q_norm: View<B>, // [head_dim] F32
        k_norm: View<B>, // [head_dim] F32
    },
}

struct BackboneLayer<B: Backend> {
    input_norm: View<B>,
    post_attn_norm: View<B>,
    attn: BackboneAttn<B>,
    router: Drama3Linear<B>,
    shared_expert_gate: Drama3Linear<B>,
    shared_gate: Drama3Linear<B>,
    shared_up: Drama3Linear<B>,
    shared_down: Drama3Linear<B>,
    experts: Drama3Experts<B>,
}

/// Host-mmap'd text embedding table + hot in-RAM semantic token slice (`16 MB`).
pub struct BackboneEmbeds {
    shard: Shard,
    entry: TensorEntry,
    vocab_size: usize,
    hidden_size: usize,
    sem_begin: u32,
    sem_end: u32,
    /// Hot `[sem_vocab, hidden_size]` BF16 slice so decode never page-faults the 1 GB mmap.
    sem_rows: Vec<bf16>,
}

impl BackboneEmbeds {
    fn load(shard: Shard, entry: TensorEntry, cfg: &Drama3Config) -> Result<Self> {
        let hidden_size = cfg.text_config.hidden_size;
        let vocab_size = entry.shape[0] as usize;
        let sem_begin = cfg.semantic_start_token_id;
        let sem_end = cfg.semantic_end_token_id;
        let sem_count = (sem_end - sem_begin + 1) as usize;
        let mut sem_rows = Vec::with_capacity(sem_count * hidden_size);
        let raw = shard.bytes(&entry);
        match entry.dtype {
            Some(Dtype::BF16) => {
                let start_off = (sem_begin as usize) * hidden_size * 2;
                let byte_len = sem_count * hidden_size * 2;
                for &c in raw[start_off..start_off + byte_len].as_chunks::<2>().0 {
                    sem_rows.push(bf16::from_bits(u16::from_le_bytes(c)));
                }
            }
            Some(Dtype::F32) => {
                let start_off = (sem_begin as usize) * hidden_size * 4;
                let byte_len = sem_count * hidden_size * 4;
                for &c in raw[start_off..start_off + byte_len].as_chunks::<4>().0 {
                    sem_rows.push(bf16::from_f32(f32::from_le_bytes(c)));
                }
            }
            Some(Dtype::F16) => {
                let start_off = (sem_begin as usize) * hidden_size * 2;
                let byte_len = sem_count * hidden_size * 2;
                for &c in raw[start_off..start_off + byte_len].as_chunks::<2>().0 {
                    sem_rows.push(bf16::from_f32(
                        f16::from_bits(u16::from_le_bytes(c)).to_f32(),
                    ));
                }
            }
            other => {
                return Err(Drama3Error::Admit(format!(
                    "unsupported embed_tokens dtype {other:?}"
                )));
            }
        }
        Ok(Self {
            shard,
            entry,
            vocab_size,
            hidden_size,
            sem_begin,
            sem_end,
            sem_rows,
        })
    }

    fn read_row_into(&self, tok_id: u32, dst: &mut [bf16]) {
        let d = self.hidden_size;
        if tok_id >= self.sem_begin && tok_id <= self.sem_end {
            let s = (tok_id - self.sem_begin) as usize;
            dst.copy_from_slice(&self.sem_rows[s * d..(s + 1) * d]);
            return;
        }
        let idx = (tok_id as usize).min(self.vocab_size - 1);
        let raw = self.shard.bytes(&self.entry);
        match self.entry.dtype {
            Some(Dtype::BF16) => {
                let off = idx * d * 2;
                for (o, &c) in dst.iter_mut().zip(raw[off..off + d * 2].as_chunks::<2>().0) {
                    *o = bf16::from_bits(u16::from_le_bytes(c));
                }
            }
            Some(Dtype::F32) => {
                let off = idx * d * 4;
                for (o, &c) in dst.iter_mut().zip(raw[off..off + d * 4].as_chunks::<4>().0) {
                    *o = bf16::from_f32(f32::from_le_bytes(c));
                }
            }
            Some(Dtype::F16) => {
                let off = idx * d * 2;
                for (o, &c) in dst.iter_mut().zip(raw[off..off + d * 2].as_chunks::<2>().0) {
                    *o = bf16::from_f32(f16::from_bits(u16::from_le_bytes(c)).to_f32());
                }
            }
            _ => dst.fill(bf16::ZERO),
        }
    }

    /// Computes backbone input embeddings `[frames.len(), hidden_size]` BF16:
    /// - Text tokens: `embed_tokens[tok]`
    /// - Semantic audio tokens: `(embed_tokens[tok] + cb1_embed[c1]) * sqrt(0.5)`
    pub fn embed_frames(
        &self,
        frames: &[[u32; 11]],
        codebook_embeddings_host: &[bf16],
        cb_vocab: usize,
    ) -> Vec<bf16> {
        let d = self.hidden_size;
        let mut out = vec![bf16::ZERO; frames.len() * d];
        for (i, frame) in frames.iter().enumerate() {
            let tok = frame[0];
            let row = &mut out[i * d..(i + 1) * d];
            self.read_row_into(tok, row);
            if tok >= self.sem_begin && tok <= self.sem_end {
                let c1 = (frame[2] as usize).min(cb_vocab - 1);
                let cb1_off = (cb_vocab + c1) * d;
                let cb1_row = &codebook_embeddings_host[cb1_off..cb1_off + d];
                for (o, &cbv) in row.iter_mut().zip(cb1_row.iter()) {
                    let mixed = (o.to_f32() + cbv.to_f32()) * INV_SQRT_2;
                    *o = bf16::from_f32(mixed);
                }
            }
        }
        out
    }
}

/// Complete 40-layer Fish Audio Drama 3 backbone weights + `semantic_head`.
pub struct BackboneWeights<B: Backend> {
    pub config: Drama3Config,
    pub embeds: BackboneEmbeds,
    layers: Vec<BackboneLayer<B>>,
    final_norm: View<B>,
    pub semantic_head: Drama3Linear<B>,
    conv_dim: u32,
    v_dim_total: u32,
    q_dim: u32,
    kv_dim: u32,
    rotary_dim: u32,
    rope_theta: f32,
}

/// Pre-allocated single-step (`rows == 1`) activation scratch shared across all 40 backbone layers.
struct BackboneDecodeScratch<B: Backend> {
    x_alt: View<B>,
    x_norm: View<B>,
    x_mid: View<B>,
    m_norm: View<B>,
    attn_out: View<B>,
    qkv_raw: View<B>,
    z_buf: View<B>,
    a_buf: View<B>,
    b_buf: View<B>,
    y_gated: View<B>,
    q_gate: View<B>,
    k_in: View<B>,
    v_in: View<B>,
    gqa_out: View<B>,
    r_logits: View<B>,
    sh_g_logit: View<B>,
    sh_sw: View<B>,
    sh_out: View<B>,
    exp_ids: View<B>,
    exp_ws: View<B>,
    r_g: View<B>,
    r_u: View<B>,
    r_sw: View<B>,
    r_out: View<B>,
    exl3_xrot_g: View<B>,
    exl3_xrot_u: View<B>,
    exl3_part_g: View<B>,
    exl3_part_u: View<B>,
    exl3_part_d: View<B>,
}

/// Mutable live GPU recurrent + KV state for the 40-layer backbone.
pub struct BackboneState<B: Backend> {
    conv_states: Vec<Option<View<B>>>,
    conv_states_alt: Vec<Option<View<B>>>,
    ssm_states: Vec<Option<View<B>>>,
    k_caches: Vec<Option<View<B>>>,
    v_caches: Vec<Option<View<B>>>,
    x_step_buf: View<B>,
    h_step_buf: View<B>,
    sem_logits_buf: View<B>,
    dec_scratch: BackboneDecodeScratch<B>,
    pub max_seq: usize,
    pub pos: usize,
}

/// Compact GPU-resident post-reference prefix checkpoint for `<= 150 ms` warm voice-cloned TTFA.
pub struct BackboneStateSnapshot<B: Backend> {
    conv_states: Vec<Option<View<B>>>,
    ssm_states: Vec<Option<View<B>>>,
    k_caches: Vec<Option<View<B>>>,
    v_caches: Vec<Option<View<B>>>,
    pub pos: usize,
    /// Last backbone hidden state (`[hidden_size]` BF16) at `pos - 1`, needed to seed the tower at split boundary.
    pub last_hidden: View<B>,
    /// Last prompt frame row (`[u32; 11]`) at `pos - 1`.
    pub last_frame: [u32; 11],
}

impl<B: Backend> BackboneState<B> {
    pub fn new(gpu: &Drama3Gpu<B>, cfg: &Drama3Config, max_seq: usize) -> Result<Self> {
        let tc = &cfg.text_config;
        let conv_dim = tc.linear_num_key_heads * tc.linear_key_head_dim * 2
            + tc.linear_num_value_heads * tc.linear_value_head_dim;
        let ssm_elems =
            tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim;
        let kv_stride = tc.num_key_value_heads * tc.head_dim;
        let mut conv_states = Vec::with_capacity(tc.num_hidden_layers);
        let mut conv_states_alt = Vec::with_capacity(tc.num_hidden_layers);
        let mut ssm_states = Vec::with_capacity(tc.num_hidden_layers);
        let mut k_caches = Vec::with_capacity(tc.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(tc.num_hidden_layers);
        for li in 0..tc.num_hidden_layers {
            if cfg.is_linear_layer(li) {
                conv_states.push(Some(gpu.alloc(Elem::F32, 3 * conv_dim)?));
                conv_states_alt.push(Some(gpu.alloc(Elem::F32, 3 * conv_dim)?));
                ssm_states.push(Some(gpu.alloc(Elem::F32, ssm_elems)?));
                k_caches.push(None);
                v_caches.push(None);
            } else {
                conv_states.push(None);
                conv_states_alt.push(None);
                ssm_states.push(None);
                k_caches.push(Some(gpu.alloc(Elem::BF16, max_seq * kv_stride)?));
                v_caches.push(Some(gpu.alloc(Elem::BF16, max_seq * kv_stride)?));
            }
        }
        let x_step_buf = gpu.alloc_kind(Elem::BF16, tc.hidden_size, gpu_rt::BufKind::Scratch)?;
        let h_step_buf = gpu.alloc_kind(Elem::BF16, tc.hidden_size, gpu_rt::BufKind::Scratch)?;
        let sem_logits_buf = gpu.alloc_kind(
            Elem::F32,
            cfg.semantic_head_rows(),
            gpu_rt::BufKind::Scratch,
        )?;
        let d = tc.hidden_size;
        let v_dim_total = tc.linear_num_value_heads * tc.linear_value_head_dim;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let top_k = tc.num_experts_per_tok;
        let moe_inter = tc.moe_intermediate_size;
        let sh_inter = tc.shared_expert_intermediate_size;
        let k_splits_gu = exl3_kernels::choose_moe_k_splits(d as u32) as usize;
        let k_splits_d = exl3_kernels::choose_moe_k_splits(moe_inter as u32) as usize;
        let dec_scratch = BackboneDecodeScratch {
            x_alt: gpu.alloc_kind(Elem::BF16, d, gpu_rt::BufKind::Scratch)?,
            x_norm: gpu.alloc_kind(Elem::BF16, d, gpu_rt::BufKind::Scratch)?,
            x_mid: gpu.alloc_kind(Elem::BF16, d, gpu_rt::BufKind::Scratch)?,
            m_norm: gpu.alloc_kind(Elem::BF16, d, gpu_rt::BufKind::Scratch)?,
            attn_out: gpu.alloc_kind(Elem::BF16, d, gpu_rt::BufKind::Scratch)?,
            qkv_raw: gpu.alloc_kind(Elem::BF16, conv_dim, gpu_rt::BufKind::Scratch)?,
            z_buf: gpu.alloc_kind(Elem::BF16, v_dim_total, gpu_rt::BufKind::Scratch)?,
            a_buf: gpu.alloc_kind(
                Elem::BF16,
                tc.linear_num_value_heads,
                gpu_rt::BufKind::Scratch,
            )?,
            b_buf: gpu.alloc_kind(
                Elem::BF16,
                tc.linear_num_value_heads,
                gpu_rt::BufKind::Scratch,
            )?,
            y_gated: gpu.alloc_kind(Elem::BF16, v_dim_total, gpu_rt::BufKind::Scratch)?,
            q_gate: gpu.alloc_kind(Elem::BF16, 2 * q_dim, gpu_rt::BufKind::Scratch)?,
            k_in: gpu.alloc_kind(Elem::BF16, kv_stride, gpu_rt::BufKind::Scratch)?,
            v_in: gpu.alloc_kind(Elem::BF16, kv_stride, gpu_rt::BufKind::Scratch)?,
            gqa_out: gpu.alloc_kind(Elem::BF16, q_dim, gpu_rt::BufKind::Scratch)?,
            r_logits: gpu.alloc_kind(Elem::F32, tc.num_experts, gpu_rt::BufKind::Scratch)?,
            sh_g_logit: gpu.alloc_kind(Elem::F32, 1, gpu_rt::BufKind::Scratch)?,
            sh_sw: gpu.alloc_kind(Elem::BF16, sh_inter, gpu_rt::BufKind::Scratch)?,
            sh_out: gpu.alloc_kind(Elem::BF16, d, gpu_rt::BufKind::Scratch)?,
            exp_ids: gpu.alloc_kind(Elem::U32, top_k, gpu_rt::BufKind::Scratch)?,
            exp_ws: gpu.alloc_kind(Elem::F32, top_k, gpu_rt::BufKind::Scratch)?,
            r_g: gpu.alloc_kind(Elem::BF16, top_k * moe_inter, gpu_rt::BufKind::Scratch)?,
            r_u: gpu.alloc_kind(Elem::BF16, top_k * moe_inter, gpu_rt::BufKind::Scratch)?,
            r_sw: gpu.alloc_kind(Elem::BF16, top_k * moe_inter, gpu_rt::BufKind::Scratch)?,
            r_out: gpu.alloc_kind(Elem::BF16, top_k * d, gpu_rt::BufKind::Scratch)?,
            exl3_xrot_g: gpu.alloc_kind(Elem::F32, top_k * d, gpu_rt::BufKind::Scratch)?,
            exl3_xrot_u: gpu.alloc_kind(Elem::F32, top_k * d, gpu_rt::BufKind::Scratch)?,
            exl3_part_g: gpu.alloc_kind(
                Elem::F32,
                k_splits_gu * top_k * moe_inter,
                gpu_rt::BufKind::Scratch,
            )?,
            exl3_part_u: gpu.alloc_kind(
                Elem::F32,
                k_splits_gu * top_k * moe_inter,
                gpu_rt::BufKind::Scratch,
            )?,
            exl3_part_d: gpu.alloc_kind(
                Elem::F32,
                k_splits_d * top_k * d,
                gpu_rt::BufKind::Scratch,
            )?,
        };
        Ok(Self {
            conv_states,
            conv_states_alt,
            ssm_states,
            k_caches,
            v_caches,
            x_step_buf,
            h_step_buf,
            sem_logits_buf,
            dec_scratch,
            max_seq,
            pos: 0,
        })
    }

    /// Zeroes all DeltaNet recurrent/conv states and resets `pos = 0`.
    pub fn reset(&mut self, gpu: &Drama3Gpu<B>) -> Result<()> {
        let mut batch = gpu.backend.begin();
        for c in self.conv_states.iter().flatten() {
            gpu.zero_f32(&mut batch, c)?;
        }
        for s in self.ssm_states.iter().flatten() {
            gpu.zero_f32(&mut batch, s)?;
        }
        gpu.backend.wait(gpu.backend.commit(batch))?;
        self.pos = 0;
        Ok(())
    }

    /// Snapshots the current state (`0..self.pos`) plus `(last_hidden, last_frame)` into compact GPU buffers.
    pub fn snapshot(
        &self,
        gpu: &Drama3Gpu<B>,
        cfg: &Drama3Config,
        last_hidden: &View<B>,
        last_frame: [u32; 11],
    ) -> Result<BackboneStateSnapshot<B>> {
        let tc = &cfg.text_config;
        let kv_elems = (self.pos * tc.num_key_value_heads * tc.head_dim) as u64;
        let mut conv_out = Vec::with_capacity(self.conv_states.len());
        let mut ssm_out = Vec::with_capacity(self.ssm_states.len());
        let mut k_out = Vec::with_capacity(self.k_caches.len());
        let mut v_out = Vec::with_capacity(self.v_caches.len());
        let last_h_copy = gpu.alloc(last_hidden.elem, last_hidden.len as usize)?;

        let mut batch = gpu.backend.begin();
        gpu.copy_view(&mut batch, last_hidden, &last_h_copy)?;
        for li in 0..tc.num_hidden_layers {
            if let (Some(c), Some(s)) = (&self.conv_states[li], &self.ssm_states[li]) {
                let cc = gpu.alloc(Elem::F32, c.len as usize)?;
                let sc = gpu.alloc(Elem::F32, s.len as usize)?;
                gpu.copy_view(&mut batch, c, &cc)?;
                gpu.copy_view(&mut batch, s, &sc)?;
                conv_out.push(Some(cc));
                ssm_out.push(Some(sc));
                k_out.push(None);
                v_out.push(None);
            } else if let (Some(k), Some(v)) = (&self.k_caches[li], &self.v_caches[li]) {
                let kc = gpu.alloc(Elem::BF16, kv_elems as usize)?;
                let vc = gpu.alloc(Elem::BF16, kv_elems as usize)?;
                if kv_elems > 0 {
                    gpu.copy_view(&mut batch, &k.slice(0, kv_elems), &kc)?;
                    gpu.copy_view(&mut batch, &v.slice(0, kv_elems), &vc)?;
                }
                conv_out.push(None);
                ssm_out.push(None);
                k_out.push(Some(kc));
                v_out.push(Some(vc));
            }
        }
        gpu.backend.wait(gpu.backend.commit(batch))?;

        Ok(BackboneStateSnapshot {
            conv_states: conv_out,
            ssm_states: ssm_out,
            k_caches: k_out,
            v_caches: v_out,
            pos: self.pos,
            last_hidden: last_h_copy,
            last_frame,
        })
    }

    /// Encodes live backbone state restore from a cached GPU voice snapshot into `batch`.
    pub fn encode_restore_from(
        &mut self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        cfg: &Drama3Config,
        snap: &BackboneStateSnapshot<B>,
    ) -> Result<()> {
        if snap.pos > self.max_seq {
            return Err(Drama3Error::InvalidInput(format!(
                "snapshot pos {} exceeds backbone max_seq {}",
                snap.pos, self.max_seq
            )));
        }
        let tc = &cfg.text_config;
        let kv_elems = (snap.pos * tc.num_key_value_heads * tc.head_dim) as u64;
        for li in 0..tc.num_hidden_layers {
            if let (Some(src_c), Some(dst_c)) = (&snap.conv_states[li], &self.conv_states[li]) {
                gpu.copy_view(batch, src_c, dst_c)?;
            }
            if let (Some(src_s), Some(dst_s)) = (&snap.ssm_states[li], &self.ssm_states[li]) {
                gpu.copy_view(batch, src_s, dst_s)?;
            }
            if kv_elems > 0
                && let (Some(src_k), Some(dst_k)) = (&snap.k_caches[li], &self.k_caches[li])
            {
                gpu.copy_view(batch, src_k, &dst_k.slice(0, kv_elems))?;
            }
            if kv_elems > 0
                && let (Some(src_v), Some(dst_v)) = (&snap.v_caches[li], &self.v_caches[li])
            {
                gpu.copy_view(batch, src_v, &dst_v.slice(0, kv_elems))?;
            }
        }
        self.pos = snap.pos;
        Ok(())
    }

    /// Restores live backbone state from a cached GPU voice snapshot in one Metal blit batch (`< 0.5 ms`).
    pub fn restore_from(
        &mut self,
        gpu: &Drama3Gpu<B>,
        cfg: &Drama3Config,
        snap: &BackboneStateSnapshot<B>,
    ) -> Result<()> {
        let mut batch = gpu.backend.begin();
        self.encode_restore_from(gpu, &mut batch, cfg, snap)?;
        gpu.backend.wait(gpu.backend.commit(batch))?;
        Ok(())
    }

    pub(crate) fn h_step_buf(&self) -> &View<B> {
        &self.h_step_buf
    }

    pub(crate) fn sem_logits_buf(&self) -> &View<B> {
        &self.sem_logits_buf
    }
}

#[allow(clippy::too_many_arguments)]
fn load_exl3_expert_bank<B: Backend>(
    gpu: &Drama3Gpu<B>,
    shards: &[Shard],
    tensor_map: &BTreeMap<String, TensorLoc>,
    lp: &str,
    num_experts: usize,
    role: &str,
    out_features: usize,
    in_features: usize,
) -> Result<Exl3ExpertProjBank<B>> {
    let mut tr_bytes = Vec::<u8>::new();
    let mut su_bytes = Vec::<u8>::new();
    let mut sv_bytes = Vec::<u8>::new();
    let mut meta_u32 = Vec::<u32>::with_capacity(num_experts * 8);
    let mut uniform_k_bpw: Option<Option<u32>> = None;
    let mut uniform_cb: Option<Option<Codebook>> = None;

    for e in 0..num_experts {
        let base = format!("{lp}.mlp.experts.{e}.{role}_proj");
        let tr_loc = tensor_map
            .get(&format!("{base}.trellis"))
            .ok_or_else(|| Drama3Error::Admit(format!("missing `{base}.trellis`")))?;
        let su_loc = tensor_map
            .get(&format!("{base}.suh"))
            .ok_or_else(|| Drama3Error::Admit(format!("missing `{base}.suh`")))?;
        let sv_loc = tensor_map
            .get(&format!("{base}.svh"))
            .ok_or_else(|| Drama3Error::Admit(format!("missing `{base}.svh`")))?;

        let (tr_s, tr_e) = shard_entry(shards, tr_loc);
        let (su_s, su_e) = shard_entry(shards, su_loc);
        let (sv_s, sv_e) = shard_entry(shards, sv_loc);

        let k_bpw = (tr_loc.shape[2] / 16) as u32;
        let cb = if tensor_map.contains_key(&format!("{base}.mcg")) {
            Codebook::Mcg
        } else {
            Codebook::Mul1
        };

        uniform_k_bpw = Some(match uniform_k_bpw {
            None => Some(k_bpw),
            Some(Some(prev)) if prev == k_bpw => Some(prev),
            _ => None,
        });
        uniform_cb = Some(match uniform_cb {
            None => Some(cb),
            Some(Some(prev)) if prev == cb => Some(prev),
            _ => None,
        });

        let t_off_words = (tr_bytes.len() / 4) as u64;
        let su_off = (su_bytes.len() / 2) as u64;
        let sv_off = (sv_bytes.len() / 2) as u64;
        meta_u32.extend_from_slice(&[
            t_off_words as u32,
            (t_off_words >> 32) as u32,
            su_off as u32,
            (su_off >> 32) as u32,
            sv_off as u32,
            (sv_off >> 32) as u32,
            k_bpw,
            cb.as_i32() as u32,
        ]);

        tr_bytes.extend_from_slice(tr_s.bytes(tr_e));
        su_bytes.extend_from_slice(su_s.bytes(su_e));
        sv_bytes.extend_from_slice(sv_s.bytes(sv_e));
    }

    let meta_bytes: Vec<u8> = meta_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(Exl3ExpertProjBank {
        trellis_bank: gpu.upload_raw(Elem::U32, tr_bytes.len() / 4, &tr_bytes)?,
        suh_bank: gpu.upload_raw(Elem::F16, su_bytes.len() / 2, &su_bytes)?,
        svh_bank: gpu.upload_raw(Elem::F16, sv_bytes.len() / 2, &sv_bytes)?,
        expert_meta: gpu.upload_raw(Elem::U32, meta_u32.len(), &meta_bytes)?,
        num_experts: num_experts as u32,
        in_features: in_features as u32,
        out_features: out_features as u32,
        uniform_k_bpw: uniform_k_bpw.flatten(),
        uniform_cb: uniform_cb.flatten(),
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mlx_expert_proj<B: Backend>(
    gpu: &Drama3Gpu<B>,
    shards: &[Shard],
    tensor_map: &BTreeMap<String, TensorLoc>,
    prefix: &str,
    num_experts: usize,
    out_features: usize,
    in_features: usize,
    spec: crate::config::QAffineSpec,
) -> Result<QAffineMoeWeight<B>> {
    let w_loc = tensor_map
        .get(&format!("{prefix}.weight"))
        .ok_or_else(|| Drama3Error::Admit(format!("missing `{prefix}.weight`")))?;
    let s_loc = tensor_map
        .get(&format!("{prefix}.scales"))
        .ok_or_else(|| Drama3Error::Admit(format!("missing `{prefix}.scales`")))?;
    let b_loc = tensor_map
        .get(&format!("{prefix}.biases"))
        .ok_or_else(|| Drama3Error::Admit(format!("missing `{prefix}.biases`")))?;
    let (ws, we) = shard_entry(shards, w_loc);
    let (ss, se) = shard_entry(shards, s_loc);
    let (bs, be) = shard_entry(shards, b_loc);
    let param_elem = match s_loc.dtype {
        Dtype::BF16 => Elem::BF16,
        Dtype::F32 => Elem::F32,
        other => {
            return Err(Drama3Error::Admit(format!(
                "`{prefix}.scales` unsupported dtype {other:?}"
            )));
        }
    };
    let qw = QAffineMoeWeight {
        weight: gpu.upload_raw(Elem::U32, w_loc.shape.iter().product(), ws.bytes(we))?,
        scales: gpu.upload_raw(param_elem, s_loc.shape.iter().product(), ss.bytes(se))?,
        biases: gpu.upload_raw(param_elem, b_loc.shape.iter().product(), bs.bytes(be))?,
        num_experts: num_experts as u32,
        out_features: out_features as u32,
        in_features: in_features as u32,
        bits: spec.bits,
        group_size: spec.group_size,
    };
    qw.check()?;
    Ok(qw)
}

impl<B: Backend> BackboneWeights<B> {
    /// Loads the 40-layer backbone and `semantic_head` onto GPU (keeping `embed_tokens` host-mmap'd).
    pub fn load(gpu: &Drama3Gpu<B>, admit: &Drama3Admission, shards: &[Shard]) -> Result<Self> {
        let cfg = &admit.config;
        let tc = &cfg.text_config;
        let map = &admit.tensor_map;
        let d = tc.hidden_size;
        let n_experts = tc.num_experts;
        let moe_inter = tc.moe_intermediate_size;
        let sh_inter = tc.shared_expert_intermediate_size;

        let conv_dim = tc.linear_num_key_heads * tc.linear_key_head_dim * 2
            + tc.linear_num_value_heads * tc.linear_value_head_dim;
        let v_dim_total = tc.linear_num_value_heads * tc.linear_value_head_dim;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;

        // Open a dedicated shard handle for host-mmap `embed_tokens` so all other shards can be dropped.
        let emb_loc = map
            .get("backbone.model.embed_tokens.weight")
            .ok_or_else(|| Drama3Error::Admit("missing embed_tokens".into()))?;
        let emb_shard = Shard::open(&admit.model_shards[emb_loc.shard_idx])?;
        let emb_entry = emb_shard.tensors()[emb_loc.tensor_idx].clone();
        let embeds = BackboneEmbeds::load(emb_shard, emb_entry, cfg)?;

        let final_norm = load_f32_from_shards(gpu, shards, map, "backbone.model.norm.weight")?;
        let semantic_head = load_linear_from_shards(
            gpu,
            shards,
            map,
            "semantic_head",
            cfg.semantic_head_rows(),
            d,
        )?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for li in 0..tc.num_hidden_layers {
            let lp = format!("backbone.model.layers.{li}");
            let input_norm =
                load_f32_from_shards(gpu, shards, map, &format!("{lp}.input_layernorm.weight"))?;
            let post_attn_norm = load_f32_from_shards(
                gpu,
                shards,
                map,
                &format!("{lp}.post_attention_layernorm.weight"),
            )?;

            let attn = if cfg.is_linear_layer(li) {
                let in_proj_qkv = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.linear_attn.in_proj_qkv"),
                    conv_dim,
                    d,
                )?;
                let in_proj_z = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.linear_attn.in_proj_z"),
                    v_dim_total,
                    d,
                )?;
                let in_proj_a = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.linear_attn.in_proj_a"),
                    tc.linear_num_value_heads,
                    d,
                )?;
                let in_proj_b = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.linear_attn.in_proj_b"),
                    tc.linear_num_value_heads,
                    d,
                )?;
                let out_proj = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.linear_attn.out_proj"),
                    d,
                    v_dim_total,
                )?;
                let conv_loc = map
                    .get(&format!("{lp}.linear_attn.conv1d.weight"))
                    .ok_or_else(|| {
                        Drama3Error::Admit(format!("missing `{lp}.linear_attn.conv1d.weight`"))
                    })?;
                let (cs, ce) = shard_entry(shards, conv_loc);
                let (conv_vals, _) = read_entry_f32(cs, ce)?;
                let conv_w = gpu.upload_f32(&conv_vals)?;
                let a_log =
                    load_f32_from_shards(gpu, shards, map, &format!("{lp}.linear_attn.A_log"))?;
                let dt_bias =
                    load_f32_from_shards(gpu, shards, map, &format!("{lp}.linear_attn.dt_bias"))?;
                let norm_w = load_f32_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.linear_attn.norm.weight"),
                )?;
                BackboneAttn::Linear {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    out_proj,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                }
            } else {
                let q_proj = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.self_attn.q_proj"),
                    2 * q_dim,
                    d,
                )?;
                let k_proj = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.self_attn.k_proj"),
                    kv_dim,
                    d,
                )?;
                let v_proj = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.self_attn.v_proj"),
                    kv_dim,
                    d,
                )?;
                let o_proj = load_linear_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.self_attn.o_proj"),
                    d,
                    q_dim,
                )?;
                let q_norm = load_f32_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.self_attn.q_norm.weight"),
                )?;
                let k_norm = load_f32_from_shards(
                    gpu,
                    shards,
                    map,
                    &format!("{lp}.self_attn.k_norm.weight"),
                )?;
                BackboneAttn::Full {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                }
            };

            let router =
                load_linear_from_shards(gpu, shards, map, &format!("{lp}.mlp.gate"), n_experts, d)?;
            let shared_expert_gate = load_linear_from_shards(
                gpu,
                shards,
                map,
                &format!("{lp}.mlp.shared_expert_gate"),
                1,
                d,
            )?;
            let shared_gate = load_linear_from_shards(
                gpu,
                shards,
                map,
                &format!("{lp}.mlp.shared_expert.gate_proj"),
                sh_inter,
                d,
            )?;
            let shared_up = load_linear_from_shards(
                gpu,
                shards,
                map,
                &format!("{lp}.mlp.shared_expert.up_proj"),
                sh_inter,
                d,
            )?;
            let shared_down = load_linear_from_shards(
                gpu,
                shards,
                map,
                &format!("{lp}.mlp.shared_expert.down_proj"),
                d,
                sh_inter,
            )?;

            let experts = match admit.expert_format {
                Drama3ExpertFormat::Exl3 => Drama3Experts::Exl3 {
                    gate: load_exl3_expert_bank(
                        gpu, shards, map, &lp, n_experts, "gate", moe_inter, d,
                    )?,
                    up: load_exl3_expert_bank(
                        gpu, shards, map, &lp, n_experts, "up", moe_inter, d,
                    )?,
                    down: load_exl3_expert_bank(
                        gpu, shards, map, &lp, n_experts, "down", d, moe_inter,
                    )?,
                },
                Drama3ExpertFormat::MlxQAffine(spec) => Drama3Experts::MlxQAffine {
                    gate: load_mlx_expert_proj(
                        gpu,
                        shards,
                        map,
                        &format!("{lp}.mlp.switch_mlp.gate_proj"),
                        n_experts,
                        moe_inter,
                        d,
                        spec,
                    )?,
                    up: load_mlx_expert_proj(
                        gpu,
                        shards,
                        map,
                        &format!("{lp}.mlp.switch_mlp.up_proj"),
                        n_experts,
                        moe_inter,
                        d,
                        spec,
                    )?,
                    down: load_mlx_expert_proj(
                        gpu,
                        shards,
                        map,
                        &format!("{lp}.mlp.switch_mlp.down_proj"),
                        n_experts,
                        d,
                        moe_inter,
                        spec,
                    )?,
                },
            };

            layers.push(BackboneLayer {
                input_norm,
                post_attn_norm,
                attn,
                router,
                shared_expert_gate,
                shared_gate,
                shared_up,
                shared_down,
                experts,
            });
        }

        Ok(Self {
            config: cfg.clone(),
            embeds,
            layers,
            final_norm,
            semantic_head,
            conv_dim: conv_dim as u32,
            v_dim_total: v_dim_total as u32,
            q_dim: q_dim as u32,
            kv_dim: kv_dim as u32,
            rotary_dim: cfg.backbone_rotary_dim() as u32,
            rope_theta: cfg.backbone_rope_theta(),
        })
    }

    /// Encodes all 40 backbone layers + `final_norm` into `batch` without committing.
    fn encode_layers(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        state: &BackboneState<B>,
        x_in: View<B>,
        rows: usize,
        out_final: &View<B>,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let d = tc.hidden_size as u32;
        let eps = tc.rms_norm_eps;
        let r_u32 = rows as u32;
        let n_hidden = (rows * tc.hidden_size) as u64;
        let top_k = tc.num_experts_per_tok as u32;
        let n_experts = tc.num_experts as u32;
        let moe_inter = tc.moe_intermediate_size as u32;
        let sh_inter = tc.shared_expert_intermediate_size as u32;
        let slots = (rows * tc.num_experts_per_tok) as u64;

        let mut x = x_in;
        let mut x_norm = gpu.lease(batch, Elem::BF16, n_hidden)?;
        gpu.rms_norm(
            batch,
            &x,
            &self.layers[0].input_norm,
            r_u32,
            d,
            eps,
            &x_norm,
        )?;

        let n_layers = self.layers.len();
        for (li, layer) in self.layers.iter().enumerate() {
            let attn_out = gpu.lease(batch, Elem::BF16, n_hidden)?;
            match &layer.attn {
                BackboneAttn::Linear {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    out_proj,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                } => {
                    let qkv_raw = gpu.lease(
                        batch,
                        Elem::BF16,
                        u64::from(r_u32) * u64::from(self.conv_dim),
                    )?;
                    let z_buf = gpu.lease(
                        batch,
                        Elem::BF16,
                        u64::from(r_u32) * u64::from(self.v_dim_total),
                    )?;
                    let a_buf = gpu.lease(
                        batch,
                        Elem::F32,
                        u64::from(r_u32) * (tc.linear_num_value_heads as u64),
                    )?;
                    let b_buf = gpu.lease(
                        batch,
                        Elem::F32,
                        u64::from(r_u32) * (tc.linear_num_value_heads as u64),
                    )?;
                    gpu.linear(batch, in_proj_qkv, &x_norm, r_u32, &qkv_raw)?;
                    gpu.linear(batch, in_proj_z, &x_norm, r_u32, &z_buf)?;
                    gpu.linear(batch, in_proj_a, &x_norm, r_u32, &a_buf)?;
                    gpu.linear(batch, in_proj_b, &x_norm, r_u32, &b_buf)?;

                    let qkv_act = gpu.lease(
                        batch,
                        Elem::F32,
                        u64::from(r_u32) * u64::from(self.conv_dim),
                    )?;
                    let conv_st = state.conv_states[li].as_ref().expect("linear conv state");
                    gpu.dn_conv_silu(
                        batch,
                        &qkv_raw,
                        conv_w,
                        conv_st,
                        &qkv_act,
                        r_u32,
                        self.conv_dim,
                    )?;

                    let y_raw = gpu.lease(
                        batch,
                        Elem::F32,
                        u64::from(r_u32) * u64::from(self.v_dim_total),
                    )?;
                    let ssm_st = state.ssm_states[li].as_ref().expect("linear ssm state");
                    gpu.dn_recurrence(
                        batch,
                        &qkv_act,
                        &a_buf,
                        &b_buf,
                        a_log,
                        dt_bias,
                        ssm_st,
                        &y_raw,
                        r_u32,
                        tc.linear_num_key_heads as u32,
                        tc.linear_num_value_heads as u32,
                        self.conv_dim,
                    )?;

                    let y_gated = gpu.lease(
                        batch,
                        Elem::BF16,
                        u64::from(r_u32) * u64::from(self.v_dim_total),
                    )?;
                    gpu.dn_norm_gate(
                        batch,
                        &y_raw,
                        &z_buf,
                        norm_w,
                        &y_gated,
                        r_u32,
                        tc.linear_num_value_heads as u32,
                        tc.linear_value_head_dim as u32,
                        eps,
                    )?;
                    gpu.linear(batch, out_proj, &y_gated, r_u32, &attn_out)?;
                }
                BackboneAttn::Full {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                } => {
                    let q_gate = gpu.lease(
                        batch,
                        Elem::BF16,
                        u64::from(r_u32) * u64::from(2 * self.q_dim),
                    )?;
                    let k_in =
                        gpu.lease(batch, Elem::BF16, u64::from(r_u32) * u64::from(self.kv_dim))?;
                    let v_in =
                        gpu.lease(batch, Elem::BF16, u64::from(r_u32) * u64::from(self.kv_dim))?;
                    gpu.linear(batch, q_proj, &x_norm, r_u32, &q_gate)?;
                    gpu.linear(batch, k_proj, &x_norm, r_u32, &k_in)?;
                    gpu.linear(batch, v_proj, &x_norm, r_u32, &v_in)?;

                    let q_f32 =
                        gpu.lease(batch, Elem::F32, u64::from(r_u32) * u64::from(self.q_dim))?;
                    let gate_bf =
                        gpu.lease(batch, Elem::BF16, u64::from(r_u32) * u64::from(self.q_dim))?;
                    let k_cache = state.k_caches[li].as_ref().expect("full k_cache");
                    let v_cache = state.v_caches[li].as_ref().expect("full v_cache");
                    gpu.bb_qk_rope_kv(
                        batch,
                        &q_gate,
                        &k_in,
                        &v_in,
                        q_norm,
                        k_norm,
                        &q_f32,
                        &gate_bf,
                        k_cache,
                        v_cache,
                        state.pos as u32,
                        r_u32,
                        tc.num_attention_heads as u32,
                        tc.num_key_value_heads as u32,
                        tc.head_dim as u32,
                        self.rotary_dim,
                        eps,
                        self.rope_theta,
                    )?;
                    let gqa_out =
                        gpu.lease(batch, Elem::BF16, u64::from(r_u32) * u64::from(self.q_dim))?;
                    gpu.gqa_attn_gate(
                        batch,
                        &q_f32,
                        &gate_bf,
                        k_cache,
                        v_cache,
                        &gqa_out,
                        state.pos as u32,
                        r_u32,
                        tc.num_attention_heads as u32,
                        tc.num_key_value_heads as u32,
                        tc.head_dim as u32,
                    )?;
                    gpu.linear(batch, o_proj, &gqa_out, r_u32, &attn_out)?;
                }
            }

            let x_mid = gpu.lease(batch, Elem::BF16, n_hidden)?;
            let m_norm = gpu.lease(batch, Elem::BF16, n_hidden)?;
            gpu.add_rms_norm(
                batch,
                &x,
                &attn_out,
                &layer.post_attn_norm,
                r_u32,
                d,
                eps,
                &x_mid,
                &m_norm,
            )?;

            // Concurrent wave 1: router + shared_expert_gate + fused shared gate/up SwiGLU all read `m_norm`.
            let r_logits = gpu.lease(batch, Elem::F32, u64::from(r_u32) * u64::from(n_experts))?;
            let sh_g_logit = gpu.lease(batch, Elem::F32, u64::from(r_u32))?;
            let sh_sw = gpu.lease(batch, Elem::BF16, u64::from(r_u32) * u64::from(sh_inter))?;
            gpu.linear(batch, &layer.router, &m_norm, r_u32, &r_logits)?;
            gpu.linear(
                batch,
                &layer.shared_expert_gate,
                &m_norm,
                r_u32,
                &sh_g_logit,
            )?;
            gpu.linear_swiglu(
                batch,
                &layer.shared_gate,
                &layer.shared_up,
                &m_norm,
                r_u32,
                sh_inter,
                &sh_sw,
            )?;

            // Concurrent wave 2: router top-K and shared_down have disjoint inputs/outputs.
            let exp_ids = gpu.lease(batch, Elem::U32, slots)?;
            let exp_ws = gpu.lease(batch, Elem::F32, slots)?;
            let sh_out = gpu.lease(batch, Elem::BF16, n_hidden)?;
            gpu.moe_topk(
                batch,
                &r_logits,
                &exp_ids,
                &exp_ws,
                r_u32,
                n_experts,
                top_k,
                tc.norm_topk_prob,
            )?;
            gpu.linear(batch, &layer.shared_down, &sh_sw, r_u32, &sh_out)?;

            // Concurrent wave 3: routed experts (single-dispatch EXL3 fused decode for rows <= 16).
            let r_g = gpu.lease(batch, Elem::BF16, slots * u64::from(moe_inter))?;
            let r_u = gpu.lease(batch, Elem::BF16, slots * u64::from(moe_inter))?;
            let r_sw = gpu.lease(batch, Elem::BF16, slots * u64::from(moe_inter))?;
            let r_out = gpu.lease(batch, Elem::BF16, slots * u64::from(d))?;
            match &layer.experts {
                Drama3Experts::Exl3 { gate, up, down } => {
                    gpu.exl3.forward_moe_proj(
                        batch, gate, &m_norm, &exp_ids, r_u32, top_k, false, &r_g,
                    )?;
                    gpu.exl3.forward_moe_proj(
                        batch, up, &m_norm, &exp_ids, r_u32, top_k, false, &r_u,
                    )?;
                    gpu.swiglu_2in(batch, &r_g, &r_u, &r_sw, (slots as u32) * moe_inter)?;
                    gpu.exl3.forward_moe_proj(
                        batch, down, &r_sw, &exp_ids, r_u32, top_k, true, &r_out,
                    )?;
                }
                Drama3Experts::MlxQAffine { gate, up, down } => {
                    gpu.ops.moe_linear_q_affine(
                        batch,
                        gate,
                        QAffineMoeInput::Shared(&m_norm),
                        &exp_ids,
                        r_u32,
                        top_k,
                        &r_g,
                    )?;
                    gpu.ops.moe_linear_q_affine(
                        batch,
                        up,
                        QAffineMoeInput::Shared(&m_norm),
                        &exp_ids,
                        r_u32,
                        top_k,
                        &r_u,
                    )?;
                    gpu.swiglu_2in(batch, &r_g, &r_u, &r_sw, (slots as u32) * moe_inter)?;
                    gpu.ops.moe_linear_q_affine(
                        batch,
                        down,
                        QAffineMoeInput::Slotted(&r_sw),
                        &exp_ids,
                        r_u32,
                        top_k,
                        &r_out,
                    )?;
                }
            }

            let x_next = gpu.lease(batch, Elem::BF16, n_hidden)?;
            if li + 1 < n_layers {
                let x_norm_next = gpu.lease(batch, Elem::BF16, n_hidden)?;
                gpu.moe_combine_rms_norm(
                    batch,
                    &x_mid,
                    &sh_out,
                    &sh_g_logit,
                    &r_out,
                    &exp_ws,
                    &self.layers[li + 1].input_norm,
                    &x_next,
                    &x_norm_next,
                    r_u32,
                    d,
                    top_k,
                    eps,
                )?;
                x = x_next;
                x_norm = x_norm_next;
            } else {
                gpu.moe_combine_rms_norm(
                    batch,
                    &x_mid,
                    &sh_out,
                    &sh_g_logit,
                    &r_out,
                    &exp_ws,
                    &self.final_norm,
                    &x_next,
                    out_final,
                    r_u32,
                    d,
                    top_k,
                    eps,
                )?;
                x = x_next;
            }
        }
        let _ = x;
        Ok(())
    }

    /// Runs `rows` frames through all 40 backbone layers, updating `state` in place, and returns
    /// the post-`final_norm` hidden states `[rows, hidden_size]` BF16 on GPU.
    /// Encodes `rows` frames through all 40 backbone layers into `batch`, writing `[rows, hidden]`
    /// BF16 into `out_final` and advancing `state.pos`.
    pub fn encode_forward_frames(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        state: &mut BackboneState<B>,
        frames: &[[u32; 11]],
        codebook_embeddings_host: &[bf16],
        out_final: &View<B>,
    ) -> Result<()> {
        let rows = frames.len();
        if rows == 0 {
            return Ok(());
        }
        if state.pos + rows > state.max_seq {
            return Err(Drama3Error::InvalidInput(format!(
                "backbone sequence length {} + {} exceeds max_seq {}",
                state.pos, rows, state.max_seq
            )));
        }

        let n_hidden = rows * self.config.text_config.hidden_size;
        let x_host = self.embeds.embed_frames(
            frames,
            codebook_embeddings_host,
            self.config.audio_decoder_config.vocab_size,
        );
        let x = gpu.lease(batch, Elem::BF16, n_hidden as u64)?;
        gpu.write_bf16(&x, &x_host)?;
        self.encode_layers(gpu, batch, state, x, rows, out_final)?;
        state.pos += rows;
        Ok(())
    }

    pub fn forward_frames(
        &self,
        gpu: &Drama3Gpu<B>,
        state: &mut BackboneState<B>,
        frames: &[[u32; 11]],
        codebook_embeddings_host: &[bf16],
    ) -> Result<View<B>> {
        let rows = frames.len();
        if rows == 0 {
            return Err(Drama3Error::InvalidInput(
                "backbone forward of 0 frames".into(),
            ));
        }
        let n_hidden = rows * self.config.text_config.hidden_size;
        let mut batch = gpu.backend.begin();
        let out_final = gpu.alloc_kind(Elem::BF16, n_hidden, gpu_rt::BufKind::Scratch)?;
        self.encode_forward_frames(
            gpu,
            &mut batch,
            state,
            frames,
            codebook_embeddings_host,
            &out_final,
        )?;
        gpu.backend.wait(gpu.backend.commit(batch))?;
        Ok(out_final)
    }

    /// Fused single-frame decode: writes `frame` into pre-allocated scratch, runs all 40 backbone
    /// layers + `final_norm` + `semantic_head` in ONE Metal command buffer with zero allocations,
    /// returning `(hidden_1, sem_logits_4097)`.
    pub fn forward_step_with_semantic_logits(
        &self,
        gpu: &Drama3Gpu<B>,
        state: &mut BackboneState<B>,
        frame: &[u32; 11],
        codebook_embeddings_host: &[bf16],
    ) -> Result<(View<B>, Vec<f32>)> {
        if state.pos + 1 > state.max_seq {
            return Err(Drama3Error::InvalidInput(format!(
                "backbone decode pos {} exceeds max_seq {}",
                state.pos, state.max_seq
            )));
        }
        let x_host = self.embeds.embed_frames(
            &[*frame],
            codebook_embeddings_host,
            self.config.audio_decoder_config.vocab_size,
        );
        gpu.write_bf16(&state.x_step_buf, &x_host)?;

        let mut batch = gpu.backend.begin();
        self.encode_decode_step(gpu, &mut batch, state)?;
        gpu.linear(
            &mut batch,
            &self.semantic_head,
            &state.h_step_buf,
            1,
            &state.sem_logits_buf,
        )?;
        gpu.backend.wait(gpu.backend.commit(batch))?;
        state.pos += 1;
        let logits = gpu.read_f32(&state.sem_logits_buf)?;
        Ok((state.h_step_buf.clone(), logits))
    }

    /// Zero-allocation, maximally fused single-step (`rows == 1`) backbone pass over all 40 layers:
    /// - Pre-allocated `BackboneDecodeScratch` (0 `ScratchPool` calls)
    /// - Fused `dn_fused_step` (conv+silu+recurrence+norm_gate in 1 kernel per linear layer)
    /// - Fused `bb_rope_gqa_decode` (qk_norm+rope+kv_write+gqa_gate in 1 kernel per full layer)
    /// - Interleaved concurrent EXL3 Split-K `gate` + `up`
    /// - Fused `moe_combine_rms_norm` feeding the next layer's `input_layernorm` (and `final_norm`)
    fn encode_decode_step(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        state: &mut BackboneState<B>,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let d = tc.hidden_size as u32;
        let eps = tc.rms_norm_eps;
        let top_k = tc.num_experts_per_tok as u32;
        let n_experts = tc.num_experts as u32;
        let moe_inter = tc.moe_intermediate_size as u32;
        let sh_inter = tc.shared_expert_intermediate_size as u32;
        let n_layers = self.layers.len();
        let pos_u32 = state.pos as u32;

        let sc = &state.dec_scratch;
        let mut x_cur = state.x_step_buf.clone();
        let mut x_nxt = sc.x_alt.clone();

        // Layer 0 input RMSNorm (layers 1..39 + final_norm are fused into the preceding moe_combine_rms_norm!).
        gpu.rms_norm(
            batch,
            &x_cur,
            &self.layers[0].input_norm,
            1,
            d,
            eps,
            &sc.x_norm,
        )?;

        for li in 0..n_layers {
            let layer = &self.layers[li];
            match &layer.attn {
                BackboneAttn::Linear {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    out_proj,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                } => {
                    gpu.linear(batch, in_proj_qkv, &sc.x_norm, 1, &sc.qkv_raw)?;
                    gpu.linear(batch, in_proj_z, &sc.x_norm, 1, &sc.z_buf)?;
                    gpu.linear(batch, in_proj_a, &sc.x_norm, 1, &sc.a_buf)?;
                    gpu.linear(batch, in_proj_b, &sc.x_norm, 1, &sc.b_buf)?;

                    let conv_in = state.conv_states[li].as_ref().expect("linear conv_in");
                    let conv_out = state.conv_states_alt[li].as_ref().expect("linear conv_out");
                    let ssm_st = state.ssm_states[li].as_ref().expect("linear ssm_st");
                    gpu.dn_fused_step(
                        batch,
                        &sc.qkv_raw,
                        &sc.z_buf,
                        &sc.a_buf,
                        &sc.b_buf,
                        conv_w,
                        conv_in,
                        a_log,
                        dt_bias,
                        norm_w,
                        conv_out,
                        ssm_st,
                        &sc.y_gated,
                        tc.linear_num_key_heads as u32,
                        tc.linear_num_value_heads as u32,
                        self.conv_dim,
                        eps,
                    )?;
                    std::mem::swap(&mut state.conv_states[li], &mut state.conv_states_alt[li]);
                    gpu.linear(batch, out_proj, &sc.y_gated, 1, &sc.attn_out)?;
                }
                BackboneAttn::Full {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                } => {
                    gpu.linear(batch, q_proj, &sc.x_norm, 1, &sc.q_gate)?;
                    gpu.linear(batch, k_proj, &sc.x_norm, 1, &sc.k_in)?;
                    gpu.linear(batch, v_proj, &sc.x_norm, 1, &sc.v_in)?;

                    let k_cache = state.k_caches[li].as_ref().expect("full k_cache");
                    let v_cache = state.v_caches[li].as_ref().expect("full v_cache");
                    gpu.bb_rope_gqa_decode(
                        batch,
                        &sc.q_gate,
                        &sc.k_in,
                        &sc.v_in,
                        q_norm,
                        k_norm,
                        k_cache,
                        v_cache,
                        &sc.gqa_out,
                        pos_u32,
                        tc.num_attention_heads as u32,
                        tc.num_key_value_heads as u32,
                        self.rotary_dim,
                        eps,
                        self.rope_theta,
                    )?;
                    gpu.linear(batch, o_proj, &sc.gqa_out, 1, &sc.attn_out)?;
                }
            }

            gpu.add_rms_norm(
                batch,
                &x_cur,
                &sc.attn_out,
                &layer.post_attn_norm,
                1,
                d,
                eps,
                &sc.x_mid,
                &sc.m_norm,
            )?;

            // Concurrent wave 1: router + shared_expert_gate + fused shared gate/up SwiGLU.
            gpu.linear(batch, &layer.router, &sc.m_norm, 1, &sc.r_logits)?;
            gpu.linear(
                batch,
                &layer.shared_expert_gate,
                &sc.m_norm,
                1,
                &sc.sh_g_logit,
            )?;
            gpu.linear_swiglu(
                batch,
                &layer.shared_gate,
                &layer.shared_up,
                &sc.m_norm,
                1,
                sh_inter,
                &sc.sh_sw,
            )?;

            // Concurrent wave 2: router top-K and shared_down.
            gpu.moe_topk(
                batch,
                &sc.r_logits,
                &sc.exp_ids,
                &sc.exp_ws,
                1,
                n_experts,
                top_k,
                tc.norm_topk_prob,
            )?;
            gpu.linear(batch, &layer.shared_down, &sc.sh_sw, 1, &sc.sh_out)?;

            // Wave 3: routed experts (interleaved concurrent EXL3 Split-K gate+up, zero scratch allocs).
            match &layer.experts {
                Drama3Experts::Exl3 { gate, up, down } => {
                    let k_splits_gu = exl3_kernels::choose_moe_k_splits(gate.in_features);
                    let g_k = gate.uniform_k_bpw.unwrap_or(0);
                    let g_cb = gate.uniform_cb.map_or(-1, |c| c.as_i32());
                    let u_k = up.uniform_k_bpw.unwrap_or(0);
                    let u_cb = up.uniform_cb.map_or(-1, |c| c.as_i32());
                    // Interleaved wave A: both h128_in_f32 concurrently.
                    gpu.exl3.h128_in_f32(
                        batch,
                        &sc.m_norm,
                        &gate.suh_bank,
                        &gate.expert_meta,
                        &sc.exp_ids,
                        gate.in_features,
                        top_k,
                        top_k,
                        true,
                        false,
                        &sc.exl3_xrot_g,
                    )?;
                    gpu.exl3.h128_in_f32(
                        batch,
                        &sc.m_norm,
                        &up.suh_bank,
                        &up.expert_meta,
                        &sc.exp_ids,
                        up.in_features,
                        top_k,
                        top_k,
                        true,
                        false,
                        &sc.exl3_xrot_u,
                    )?;
                    // Interleaved wave B: both moe_gemv_split concurrently.
                    gpu.exl3.moe_gemv_split(
                        batch,
                        &sc.exl3_xrot_g,
                        &gate.trellis_bank,
                        &gate.expert_meta,
                        &sc.exp_ids,
                        gate.in_features,
                        gate.out_features,
                        top_k,
                        k_splits_gu,
                        g_k,
                        g_cb,
                        &sc.exl3_part_g,
                    )?;
                    gpu.exl3.moe_gemv_split(
                        batch,
                        &sc.exl3_xrot_u,
                        &up.trellis_bank,
                        &up.expert_meta,
                        &sc.exp_ids,
                        up.in_features,
                        up.out_features,
                        top_k,
                        k_splits_gu,
                        u_k,
                        u_cb,
                        &sc.exl3_part_u,
                    )?;
                    // Interleaved wave C: both reduce_h128_out concurrently.
                    gpu.exl3.reduce_h128_out(
                        batch,
                        &sc.exl3_part_g,
                        &gate.svh_bank,
                        &gate.expert_meta,
                        &sc.exp_ids,
                        top_k,
                        gate.out_features,
                        k_splits_gu,
                        true,
                        &sc.r_g,
                    )?;
                    gpu.exl3.reduce_h128_out(
                        batch,
                        &sc.exl3_part_u,
                        &up.svh_bank,
                        &up.expert_meta,
                        &sc.exp_ids,
                        top_k,
                        up.out_features,
                        k_splits_gu,
                        true,
                        &sc.r_u,
                    )?;
                    gpu.swiglu_2in(batch, &sc.r_g, &sc.r_u, &sc.r_sw, top_k * moe_inter)?;
                    gpu.exl3.forward_moe_proj_with_scratch(
                        batch,
                        down,
                        &sc.r_sw,
                        &sc.exp_ids,
                        1,
                        top_k,
                        true,
                        Some(&sc.exl3_xrot_g),
                        Some(&sc.exl3_part_d),
                        &sc.r_out,
                    )?;
                }
                Drama3Experts::MlxQAffine { gate, up, down } => {
                    gpu.ops.moe_linear_q_affine(
                        batch,
                        gate,
                        QAffineMoeInput::Shared(&sc.m_norm),
                        &sc.exp_ids,
                        1,
                        top_k,
                        &sc.r_g,
                    )?;
                    gpu.ops.moe_linear_q_affine(
                        batch,
                        up,
                        QAffineMoeInput::Shared(&sc.m_norm),
                        &sc.exp_ids,
                        1,
                        top_k,
                        &sc.r_u,
                    )?;
                    gpu.swiglu_2in(batch, &sc.r_g, &sc.r_u, &sc.r_sw, top_k * moe_inter)?;
                    gpu.ops.moe_linear_q_affine(
                        batch,
                        down,
                        QAffineMoeInput::Slotted(&sc.r_sw),
                        &sc.exp_ids,
                        1,
                        top_k,
                        &sc.r_out,
                    )?;
                }
            }

            let next_norm_w = if li + 1 < n_layers {
                &self.layers[li + 1].input_norm
            } else {
                &self.final_norm
            };
            let next_norm_out = if li + 1 < n_layers {
                &sc.x_norm
            } else {
                &state.h_step_buf
            };
            gpu.moe_combine_rms_norm(
                batch,
                &sc.x_mid,
                &sc.sh_out,
                &sc.sh_g_logit,
                &sc.r_out,
                &sc.exp_ws,
                next_norm_w,
                &x_nxt,
                next_norm_out,
                1,
                d,
                top_k,
                eps,
            )?;
            std::mem::swap(&mut x_cur, &mut x_nxt);
        }
        Ok(())
    }

    /// Computes semantic head logits `[4097]` F32 for a single hidden vector `[1, hidden_size]`.
    pub fn semantic_logits(
        &self,
        gpu: &Drama3Gpu<B>,
        state: &BackboneState<B>,
        hidden_1: &View<B>,
    ) -> Result<Vec<f32>> {
        let mut batch = gpu.backend.begin();
        gpu.linear(
            &mut batch,
            &self.semantic_head,
            hidden_1,
            1,
            &state.sem_logits_buf,
        )?;
        gpu.backend.wait(gpu.backend.commit(batch))?;
        gpu.read_f32(&state.sem_logits_buf)
    }
}
