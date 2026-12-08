//! 13-block Audio MTP Tower for Fish Audio Drama 3 (4 shared enrichment + 9 residual codebook
//! predictor blocks + 9 codebook heads + 10-codebook embedding table).
//!
//! All tower projections stay at `>= 8-bit` (MLX 8-bit g64 affine or BF16 dense). Supports exact
//! split-prefix KV caching so warm voice-cloned utterances skip re-prefilling the reference audio!

use std::collections::BTreeMap;

use gpu_rt::{Backend, Elem, View};
use half::{bf16, f16};
use safetensors_mmap::{Dtype, Shard};

use crate::admit::{Drama3Admission, TensorLoc};
use crate::config::{Drama3Config, NUM_CODEBOOKS, NUM_RESIDUAL_CODEBOOKS};
use crate::error::{Drama3Error, Result};
use crate::kernels::{
    Drama3Gpu, Drama3Linear, load_f32_from_shards, load_linear_from_shards, shard_entry,
};

struct TowerBlock<B: Backend> {
    /// Host BF16 `[cb_vocab, dim]` embedding table (`semantic_embedding` or `codebook_embedding`).
    embed_host: Vec<bf16>,
    /// Optional GPU BF16 `[cb_vocab, dim]` copy for `residual_layers[1..9]` single-batch decode.
    embed_gpu: Option<View<B>>,
    enorm: View<B>,
    hnorm: View<B>,
    eh_proj: Drama3Linear<B>,
    attn_norm: View<B>,
    wqkv: Drama3Linear<B>,
    q_norm: View<B>,
    k_norm: View<B>,
    wo: Drama3Linear<B>,
    ffn_norm: View<B>,
    w1: Drama3Linear<B>,
    w2: Drama3Linear<B>,
    w3: Drama3Linear<B>,
    final_norm: View<B>,
}

/// Complete 13-block Audio MTP Tower weights.
pub struct TowerWeights<B: Backend> {
    pub config: Drama3Config,
    /// Host BF16 `[10 * cb_vocab, dim]` codebook embeddings (shared by backbone `cb1` mixing & `shared_layers.0` `unseen`).
    pub codebook_embeddings_host: Vec<bf16>,
    shared_layers: Vec<TowerBlock<B>>,
    residual_layers: Vec<TowerBlock<B>>,
    codebook_heads: Vec<Drama3Linear<B>>,
    q_dim: u32,
    qkv_out: u32,
    rotary_dim: u32,
}

/// Pre-allocated single-step (`rows == 1`) activation scratch shared across all 13 tower blocks.
struct TowerDecodeScratch<B: Backend> {
    eh_cat: View<B>,
    x0: View<B>,
    xn: View<B>,
    wqkv: View<B>,
    gqa_out: View<B>,
    wo_out: View<B>,
    x1: View<B>,
    fn_in: View<B>,
    sw: View<B>,
    ffn_out: View<B>,
}

/// Mutable GPU KV state + pre-allocated decode scratch for all 13 tower blocks.
pub struct TowerState<B: Backend> {
    k_caches: Vec<View<B>>,
    v_caches: Vec<View<B>>,
    e_shared_bufs: Vec<View<B>>,
    e_cur_buf: View<B>,
    e_next_buf: View<B>,
    h_cur_buf: View<B>,
    h_next_buf: View<B>,
    logits_buf: View<B>,
    codes_buf: View<B>,
    zero_prefill_buf: View<B>,
    dec_scratch: TowerDecodeScratch<B>,
    pub max_seq: usize,
    pub pos: usize,
}

/// Compact GPU-resident post-reference tower KV checkpoint.
pub struct TowerStateSnapshot<B: Backend> {
    k_caches: Vec<View<B>>,
    v_caches: Vec<View<B>>,
    pub pos: usize,
}

impl<B: Backend> TowerState<B> {
    pub fn new(gpu: &Drama3Gpu<B>, cfg: &Drama3Config, max_seq: usize) -> Result<Self> {
        let ac = &cfg.audio_decoder_config;
        let total_layers = ac.num_shared_layers + NUM_RESIDUAL_CODEBOOKS;
        let kv_stride = ac.n_local_heads * ac.head_dim;
        let mut k_caches = Vec::with_capacity(total_layers);
        let mut v_caches = Vec::with_capacity(total_layers);
        for _ in 0..total_layers {
            k_caches.push(gpu.alloc(Elem::BF16, max_seq * kv_stride)?);
            v_caches.push(gpu.alloc(Elem::BF16, max_seq * kv_stride)?);
        }
        let mut e_shared_bufs = Vec::with_capacity(ac.num_shared_layers);
        for _ in 0..ac.num_shared_layers {
            e_shared_bufs.push(gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?);
        }
        let e_cur_buf = gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?;
        let e_next_buf = gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?;
        let h_cur_buf = gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?;
        let h_next_buf = gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?;
        let logits_buf = gpu.alloc_kind(Elem::F32, ac.vocab_size, gpu_rt::BufKind::Scratch)?;
        let codes_buf =
            gpu.alloc_kind(Elem::U32, NUM_RESIDUAL_CODEBOOKS, gpu_rt::BufKind::Scratch)?;
        let zero_prefill_buf =
            gpu.alloc_kind(Elem::BF16, 256 * ac.dim, gpu_rt::BufKind::Scratch)?;
        let q_dim = ac.n_head * ac.head_dim;
        let qkv_out = 2 * q_dim + 2 * ac.n_local_heads * ac.head_dim;
        let dec_scratch = TowerDecodeScratch {
            eh_cat: gpu.alloc_kind(Elem::BF16, 2 * ac.dim, gpu_rt::BufKind::Scratch)?,
            x0: gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?,
            xn: gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?,
            wqkv: gpu.alloc_kind(Elem::BF16, qkv_out, gpu_rt::BufKind::Scratch)?,
            gqa_out: gpu.alloc_kind(Elem::BF16, q_dim, gpu_rt::BufKind::Scratch)?,
            wo_out: gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?,
            x1: gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?,
            fn_in: gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?,
            sw: gpu.alloc_kind(Elem::BF16, ac.intermediate_size, gpu_rt::BufKind::Scratch)?,
            ffn_out: gpu.alloc_kind(Elem::BF16, ac.dim, gpu_rt::BufKind::Scratch)?,
        };
        Ok(Self {
            k_caches,
            v_caches,
            e_shared_bufs,
            e_cur_buf,
            e_next_buf,
            h_cur_buf,
            h_next_buf,
            logits_buf,
            codes_buf,
            zero_prefill_buf,
            dec_scratch,
            max_seq,
            pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Snapshots `0..self.pos` of all 13 tower KV caches onto compact GPU buffers.
    pub fn snapshot(
        &self,
        gpu: &Drama3Gpu<B>,
        cfg: &Drama3Config,
    ) -> Result<TowerStateSnapshot<B>> {
        let ac = &cfg.audio_decoder_config;
        let kv_elems = (self.pos * ac.n_local_heads * ac.head_dim) as u64;
        let mut k_out = Vec::with_capacity(self.k_caches.len());
        let mut v_out = Vec::with_capacity(self.v_caches.len());
        let mut batch = gpu.backend.begin();
        for (k, v) in self.k_caches.iter().zip(self.v_caches.iter()) {
            let kc = gpu.alloc(Elem::BF16, kv_elems as usize)?;
            let vc = gpu.alloc(Elem::BF16, kv_elems as usize)?;
            if kv_elems > 0 {
                gpu.copy_view(&mut batch, &k.slice(0, kv_elems), &kc)?;
                gpu.copy_view(&mut batch, &v.slice(0, kv_elems), &vc)?;
            }
            k_out.push(kc);
            v_out.push(vc);
        }
        gpu.backend.wait(gpu.backend.commit(batch))?;
        Ok(TowerStateSnapshot {
            k_caches: k_out,
            v_caches: v_out,
            pos: self.pos,
        })
    }

    /// Encodes restoration of all 13 tower KV caches from a cached voice snapshot into `batch`.
    pub fn encode_restore_from(
        &mut self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        cfg: &Drama3Config,
        snap: &TowerStateSnapshot<B>,
    ) -> Result<()> {
        if snap.pos > self.max_seq {
            return Err(Drama3Error::InvalidInput(format!(
                "tower snapshot pos {} exceeds max_seq {}",
                snap.pos, self.max_seq
            )));
        }
        let ac = &cfg.audio_decoder_config;
        let kv_elems = (snap.pos * ac.n_local_heads * ac.head_dim) as u64;
        if kv_elems > 0 {
            for ((sk, dk), (sv, dv)) in snap
                .k_caches
                .iter()
                .zip(self.k_caches.iter())
                .zip(snap.v_caches.iter().zip(self.v_caches.iter()))
            {
                gpu.copy_view(batch, sk, &dk.slice(0, kv_elems))?;
                gpu.copy_view(batch, sv, &dv.slice(0, kv_elems))?;
            }
        }
        self.pos = snap.pos;
        Ok(())
    }

    /// Restores all 13 tower KV caches from a cached voice snapshot in one Metal blit batch.
    pub fn restore_from(
        &mut self,
        gpu: &Drama3Gpu<B>,
        cfg: &Drama3Config,
        snap: &TowerStateSnapshot<B>,
    ) -> Result<()> {
        let mut batch = gpu.backend.begin();
        self.encode_restore_from(gpu, &mut batch, cfg, snap)?;
        gpu.backend.wait(gpu.backend.commit(batch))?;
        Ok(())
    }
}

fn read_host_bf16(
    shards: &[Shard],
    tensor_map: &BTreeMap<String, TensorLoc>,
    name: &str,
) -> Result<Vec<bf16>> {
    let loc = tensor_map
        .get(name)
        .ok_or_else(|| Drama3Error::Admit(format!("missing `{name}`")))?;
    let (shard, entry) = shard_entry(shards, loc);
    let raw = shard.bytes(entry);
    let elems: usize = loc.shape.iter().product();
    let mut out = Vec::with_capacity(elems);
    match loc.dtype {
        Dtype::BF16 => {
            for &c in raw.as_chunks::<2>().0 {
                out.push(bf16::from_bits(u16::from_le_bytes(c)));
            }
        }
        Dtype::F32 => {
            for &c in raw.as_chunks::<4>().0 {
                out.push(bf16::from_f32(f32::from_le_bytes(c)));
            }
        }
        Dtype::F16 => {
            for &c in raw.as_chunks::<2>().0 {
                out.push(bf16::from_f32(
                    f16::from_bits(u16::from_le_bytes(c)).to_f32(),
                ));
            }
        }
        other => {
            return Err(Drama3Error::Admit(format!(
                "`{name}` unsupported embed dtype {other:?}"
            )));
        }
    }
    Ok(out)
}

fn load_tower_block<B: Backend>(
    gpu: &Drama3Gpu<B>,
    shards: &[Shard],
    map: &BTreeMap<String, TensorLoc>,
    cfg: &Drama3Config,
    prefix: &str,
    emb_sub: &str,
    upload_embed_gpu: bool,
) -> Result<TowerBlock<B>> {
    let ac = &cfg.audio_decoder_config;
    let d = ac.dim;
    let q_dim = ac.n_head * ac.head_dim;
    let qkv_out = 2 * q_dim + 2 * ac.n_local_heads * ac.head_dim;
    let inter = ac.intermediate_size;

    let embed_host = read_host_bf16(shards, map, &format!("{prefix}.{emb_sub}.weight"))?;
    let embed_gpu = if upload_embed_gpu {
        Some(gpu.upload_bf16(&embed_host)?)
    } else {
        None
    };
    let enorm = load_f32_from_shards(gpu, shards, map, &format!("{prefix}.enorm.weight"))?;
    let hnorm = load_f32_from_shards(gpu, shards, map, &format!("{prefix}.hnorm.weight"))?;
    let eh_proj =
        load_linear_from_shards(gpu, shards, map, &format!("{prefix}.eh_proj"), d, 2 * d)?;
    let tb = format!("{prefix}.transformer_layer");
    let attn_norm = load_f32_from_shards(gpu, shards, map, &format!("{tb}.attention_norm.weight"))?;
    let wqkv = load_linear_from_shards(
        gpu,
        shards,
        map,
        &format!("{tb}.attention.wqkv"),
        qkv_out,
        d,
    )?;
    let q_norm = load_f32_from_shards(gpu, shards, map, &format!("{tb}.attention.q_norm.weight"))?;
    let k_norm = load_f32_from_shards(gpu, shards, map, &format!("{tb}.attention.k_norm.weight"))?;
    let wo = load_linear_from_shards(gpu, shards, map, &format!("{tb}.attention.wo"), d, q_dim)?;
    let ffn_norm = load_f32_from_shards(gpu, shards, map, &format!("{tb}.ffn_norm.weight"))?;
    let w1 = load_linear_from_shards(gpu, shards, map, &format!("{tb}.feed_forward.w1"), inter, d)?;
    let w2 = load_linear_from_shards(gpu, shards, map, &format!("{tb}.feed_forward.w2"), d, inter)?;
    let w3 = load_linear_from_shards(gpu, shards, map, &format!("{tb}.feed_forward.w3"), inter, d)?;
    let final_norm = load_f32_from_shards(
        gpu,
        shards,
        map,
        &format!("{prefix}.final_layernorm.weight"),
    )?;

    Ok(TowerBlock {
        embed_host,
        embed_gpu,
        enorm,
        hnorm,
        eh_proj,
        attn_norm,
        wqkv,
        q_norm,
        k_norm,
        wo,
        ffn_norm,
        w1,
        w2,
        w3,
        final_norm,
    })
}

impl<B: Backend> TowerWeights<B> {
    pub fn load(gpu: &Drama3Gpu<B>, admit: &Drama3Admission, shards: &[Shard]) -> Result<Self> {
        let cfg = &admit.config;
        let ac = &cfg.audio_decoder_config;
        let map = &admit.tensor_map;

        let codebook_embeddings_host =
            read_host_bf16(shards, map, "tower.codebook_embeddings.weight")?;

        let mut shared_layers = Vec::with_capacity(ac.num_shared_layers);
        for i in 0..ac.num_shared_layers {
            shared_layers.push(load_tower_block(
                gpu,
                shards,
                map,
                cfg,
                &format!("tower.shared_layers.{i}"),
                "semantic_embedding",
                false,
            )?);
        }

        let mut residual_layers = Vec::with_capacity(NUM_RESIDUAL_CODEBOOKS);
        for ri in 0..NUM_RESIDUAL_CODEBOOKS {
            residual_layers.push(load_tower_block(
                gpu,
                shards,
                map,
                cfg,
                &format!("tower.residual_layers.{ri}"),
                "codebook_embedding",
                ri > 0,
            )?);
        }

        let mut codebook_heads = Vec::with_capacity(NUM_RESIDUAL_CODEBOOKS);
        for ri in 0..NUM_RESIDUAL_CODEBOOKS {
            codebook_heads.push(load_linear_from_shards(
                gpu,
                shards,
                map,
                &format!("tower.codebook_heads.{ri}"),
                ac.vocab_size,
                ac.dim,
            )?);
        }

        let q_dim = (ac.n_head * ac.head_dim) as u32;
        let qkv_out = 2 * q_dim + 2 * (ac.n_local_heads * ac.head_dim) as u32;
        Ok(Self {
            config: cfg.clone(),
            codebook_embeddings_host,
            shared_layers,
            residual_layers,
            codebook_heads,
            q_dim,
            qkv_out,
            rotary_dim: cfg.tower_rotary_dim() as u32,
        })
    }

    /// Computes `[rows, dim]` BF16 sum of `codebook_embeddings[cb * cb_vocab + frame[1 + cb]]`
    /// for `cb in 2..NUM_CODEBOOKS` on semantic `curr_frames` (zero on non-semantic frames).
    fn compute_unseen_host(&self, curr_frames: &[[u32; 11]]) -> Vec<bf16> {
        let d = self.config.audio_decoder_config.dim;
        let cb_vocab = self.config.audio_decoder_config.vocab_size;
        let sem_b = self.config.semantic_start_token_id;
        let sem_e = self.config.semantic_end_token_id;
        let mut out = vec![bf16::ZERO; curr_frames.len() * d];
        let mut acc = vec![0.0f32; d];

        for (i, frame) in curr_frames.iter().enumerate() {
            if frame[0] >= sem_b && frame[0] <= sem_e {
                acc.fill(0.0);
                for cb in 2..NUM_CODEBOOKS {
                    let c = (frame[1 + cb] as usize).min(cb_vocab - 1);
                    let off = (cb * cb_vocab + c) * d;
                    let row = &self.codebook_embeddings_host[off..off + d];
                    for (a, &v) in acc.iter_mut().zip(row.iter()) {
                        *a += v.to_f32();
                    }
                }
                let dst = &mut out[i * d..(i + 1) * d];
                for (o, &a) in dst.iter_mut().zip(acc.iter()) {
                    *o = bf16::from_f32(a);
                }
            }
        }
        out
    }

    /// Builds `[rows, dim]` BF16 embedding input for one tower layer (optionally adding `extra`).
    fn build_layer_embed_host(
        &self,
        block: &TowerBlock<B>,
        codes: &[u32],
        is_sem: &[bool],
        extra: Option<&[bf16]>,
    ) -> Vec<bf16> {
        let d = self.config.audio_decoder_config.dim;
        let cb_vocab = self.config.audio_decoder_config.vocab_size;
        let mut out = vec![bf16::ZERO; codes.len() * d];
        for (i, (&code, &sem)) in codes.iter().zip(is_sem.iter()).enumerate() {
            let dst = &mut out[i * d..(i + 1) * d];
            if sem {
                let c = (code as usize).min(cb_vocab - 1);
                dst.copy_from_slice(&block.embed_host[c * d..(c + 1) * d]);
            }
            if let Some(ex) = extra {
                let ex_row = &ex[i * d..(i + 1) * d];
                for (o, &ev) in dst.iter_mut().zip(ex_row.iter()) {
                    *o = bf16::from_f32(o.to_f32() + ev.to_f32());
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        block: &TowerBlock<B>,
        e_in: &View<B>,
        h_in: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        pos_offset: u32,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        let ac = &self.config.audio_decoder_config;
        let d = ac.dim as u32;
        let eps = ac.norm_eps;
        let inter = ac.intermediate_size as u32;
        let n_elems = u64::from(rows) * u64::from(d);

        let eh_cat = gpu.lease(batch, Elem::BF16, u64::from(rows) * u64::from(2 * d))?;
        gpu.tower_eh_cat(
            batch,
            e_in,
            h_in,
            &block.enorm,
            &block.hnorm,
            &eh_cat,
            rows,
            d,
            eps,
        )?;
        let x0 = gpu.lease(batch, Elem::BF16, n_elems)?;
        gpu.linear(batch, &block.eh_proj, &eh_cat, rows, &x0)?;

        let xn = gpu.lease(batch, Elem::BF16, n_elems)?;
        gpu.rms_norm(batch, &x0, &block.attn_norm, rows, d, eps, &xn)?;
        let wqkv = gpu.lease(batch, Elem::BF16, u64::from(rows) * u64::from(self.qkv_out))?;
        gpu.linear(batch, &block.wqkv, &xn, rows, &wqkv)?;

        let q_f32 = gpu.lease(batch, Elem::F32, u64::from(rows) * u64::from(self.q_dim))?;
        let gate_bf = gpu.lease(batch, Elem::BF16, u64::from(rows) * u64::from(self.q_dim))?;
        gpu.tw_qk_rope_kv(
            batch,
            &wqkv,
            &block.q_norm,
            &block.k_norm,
            &q_f32,
            &gate_bf,
            k_cache,
            v_cache,
            pos_offset,
            rows,
            ac.n_head as u32,
            ac.n_local_heads as u32,
            ac.head_dim as u32,
            self.rotary_dim,
            eps,
            ac.rope_base,
        )?;
        let gqa_out = gpu.lease(batch, Elem::BF16, u64::from(rows) * u64::from(self.q_dim))?;
        gpu.gqa_attn_gate(
            batch,
            &q_f32,
            &gate_bf,
            k_cache,
            v_cache,
            &gqa_out,
            pos_offset,
            rows,
            ac.n_head as u32,
            ac.n_local_heads as u32,
            ac.head_dim as u32,
        )?;
        let wo_out = gpu.lease(batch, Elem::BF16, n_elems)?;
        gpu.linear(batch, &block.wo, &gqa_out, rows, &wo_out)?;
        let x1 = gpu.lease(batch, Elem::BF16, n_elems)?;
        let fn_in = gpu.lease(batch, Elem::BF16, n_elems)?;
        gpu.add_rms_norm(
            batch,
            &x0,
            &wo_out,
            &block.ffn_norm,
            rows,
            d,
            eps,
            &x1,
            &fn_in,
        )?;

        let sw = gpu.lease(batch, Elem::BF16, u64::from(rows) * u64::from(inter))?;
        gpu.linear_swiglu(batch, &block.w1, &block.w3, &fn_in, rows, inter, &sw)?;
        let ffn_out = gpu.lease(batch, Elem::BF16, n_elems)?;
        gpu.linear(batch, &block.w2, &sw, rows, &ffn_out)?;
        gpu.add_rms_norm_only(batch, &x1, &ffn_out, &block.final_norm, rows, d, eps, out)?;
        Ok(())
    }

    /// Zero-allocation fused single-step (`rows == 1`) tower block using pre-allocated scratch
    /// and fused `tw_rope_gqa_decode`.
    #[allow(clippy::too_many_arguments)]
    fn run_block_decode(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        sc: &TowerDecodeScratch<B>,
        block: &TowerBlock<B>,
        e_in: &View<B>,
        h_in: &View<B>,
        k_cache: &View<B>,
        v_cache: &View<B>,
        pos_offset: u32,
        out: &View<B>,
    ) -> Result<()> {
        let ac = &self.config.audio_decoder_config;
        let d = ac.dim as u32;
        let eps = ac.norm_eps;
        let inter = ac.intermediate_size as u32;

        gpu.tower_eh_cat(
            batch,
            e_in,
            h_in,
            &block.enorm,
            &block.hnorm,
            &sc.eh_cat,
            1,
            d,
            eps,
        )?;
        gpu.linear(batch, &block.eh_proj, &sc.eh_cat, 1, &sc.x0)?;
        gpu.rms_norm(batch, &sc.x0, &block.attn_norm, 1, d, eps, &sc.xn)?;
        gpu.linear(batch, &block.wqkv, &sc.xn, 1, &sc.wqkv)?;
        gpu.tw_rope_gqa_decode(
            batch,
            &sc.wqkv,
            &block.q_norm,
            &block.k_norm,
            k_cache,
            v_cache,
            &sc.gqa_out,
            pos_offset,
            ac.n_head as u32,
            ac.n_local_heads as u32,
            self.rotary_dim,
            eps,
            ac.rope_base,
        )?;
        gpu.linear(batch, &block.wo, &sc.gqa_out, 1, &sc.wo_out)?;
        gpu.add_rms_norm(
            batch,
            &sc.x0,
            &sc.wo_out,
            &block.ffn_norm,
            1,
            d,
            eps,
            &sc.x1,
            &sc.fn_in,
        )?;
        gpu.linear_swiglu(batch, &block.w1, &block.w3, &sc.fn_in, 1, inter, &sc.sw)?;
        gpu.linear(batch, &block.w2, &sc.sw, 1, &sc.ffn_out)?;
        gpu.add_rms_norm_only(
            batch,
            &sc.x1,
            &sc.ffn_out,
            &block.final_norm,
            1,
            d,
            eps,
            out,
        )?;
        Ok(())
    }

    /// Encodes teacher-forced prefill of all 13 tower blocks into `batch`, advancing `state.pos`.
    pub fn encode_prefill_teacher_force(
        &self,
        gpu: &Drama3Gpu<B>,
        batch: &mut B::Batch,
        state: &mut TowerState<B>,
        hidden: &View<B>,
        curr_frames: &[[u32; 11]],
        next_frames: &[[u32; 11]],
    ) -> Result<()> {
        let rows = next_frames.len();
        if rows == 0 {
            return Ok(());
        }
        if curr_frames.len() != rows {
            return Err(Drama3Error::InvalidInput(format!(
                "tower prefill mismatch: curr={} != next={rows}",
                curr_frames.len()
            )));
        }
        if state.pos + rows > state.max_seq {
            return Err(Drama3Error::InvalidInput(format!(
                "tower sequence {} + {} exceeds max_seq {}",
                state.pos, rows, state.max_seq
            )));
        }

        let sem_b = self.config.semantic_start_token_id;
        let sem_e = self.config.semantic_end_token_id;
        let d = self.config.audio_decoder_config.dim;
        let n_elems = (rows * d) as u64;
        let n_shared = self.shared_layers.len();
        let total_layers = n_shared + NUM_RESIDUAL_CODEBOOKS;

        let any_next_sem = next_frames.iter().any(|f| f[0] >= sem_b && f[0] <= sem_e);
        let any_curr_sem = curr_frames.iter().any(|f| f[0] >= sem_b && f[0] <= sem_e);

        let e_views: Vec<View<B>> = if !any_next_sem
            && !any_curr_sem
            && n_elems <= state.zero_prefill_buf.len
        {
            let z = state.zero_prefill_buf.slice(0, n_elems);
            vec![z; total_layers]
        } else {
            let is_sem: Vec<bool> = next_frames
                .iter()
                .map(|f| f[0] >= sem_b && f[0] <= sem_e)
                .collect();
            let c0s: Vec<u32> = next_frames.iter().map(|f| f[1]).collect();
            let unseen = self.compute_unseen_host(curr_frames);
            let mut packed = Vec::with_capacity(total_layers * rows * d);
            for (i, blk) in self.shared_layers.iter().enumerate() {
                let extra = if i == 0 {
                    Some(unseen.as_slice())
                } else {
                    None
                };
                packed.extend_from_slice(&self.build_layer_embed_host(blk, &c0s, &is_sem, extra));
            }
            for (ri, blk) in self.residual_layers.iter().enumerate() {
                let prev_cs: Vec<u32> = next_frames.iter().map(|f| f[1 + ri]).collect();
                packed
                    .extend_from_slice(&self.build_layer_embed_host(blk, &prev_cs, &is_sem, None));
            }
            let packed_gpu = gpu.lease(batch, Elem::BF16, packed.len() as u64)?;
            gpu.write_bf16(&packed_gpu, &packed)?;
            (0..total_layers)
                .map(|li| packed_gpu.slice((li as u64) * n_elems, n_elems))
                .collect()
        };

        let pos_off = state.pos as u32;
        let r_u32 = rows as u32;

        let mut h = hidden.clone();
        for (i, blk) in self.shared_layers.iter().enumerate() {
            let h_next = gpu.lease(batch, Elem::BF16, n_elems)?;
            self.run_block(
                gpu,
                batch,
                blk,
                &e_views[i],
                &h,
                &state.k_caches[i],
                &state.v_caches[i],
                pos_off,
                r_u32,
                &h_next,
            )?;
            h = h_next;
        }
        for (ri, blk) in self.residual_layers.iter().enumerate() {
            let li = n_shared + ri;
            let h_next = gpu.lease(batch, Elem::BF16, n_elems)?;
            self.run_block(
                gpu,
                batch,
                blk,
                &e_views[li],
                &h,
                &state.k_caches[li],
                &state.v_caches[li],
                pos_off,
                r_u32,
                &h_next,
            )?;
            h = h_next;
        }
        state.pos += rows;
        Ok(())
    }

    /// Teacher-forces all 13 tower blocks over `rows` consecutive positions during prefill.
    pub fn prefill_teacher_force(
        &self,
        gpu: &Drama3Gpu<B>,
        state: &mut TowerState<B>,
        hidden: &View<B>,
        curr_frames: &[[u32; 11]],
        next_frames: &[[u32; 11]],
    ) -> Result<()> {
        if next_frames.is_empty() {
            return Ok(());
        }
        let mut batch = gpu.backend.begin();
        self.encode_prefill_teacher_force(
            gpu,
            &mut batch,
            state,
            hidden,
            curr_frames,
            next_frames,
        )?;
        gpu.backend.wait(gpu.backend.commit(batch))?;
        Ok(())
    }

    /// Single-command-buffer GPU decoding of all 4 shared enrichment blocks + 9 autoregressive
    /// residual codebook predictors (`c1..c9`) + GPU top-k/top-p sampling + embedding lookup!
    ///
    /// Executes all 13 tower blocks and 9 codebook heads in ONE Metal command buffer with ZERO
    /// per-frame buffer allocations and a single 36-byte readback at the end.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame_residuals_gpu(
        &self,
        gpu: &Drama3Gpu<B>,
        state: &mut TowerState<B>,
        last_hidden: &View<B>,
        last_frame: &[u32; 11],
        c0: u32,
        is_sem: bool,
        sampling: &crate::prompt::Drama3Sampling,
        rand_uniforms: &[f32; NUM_RESIDUAL_CODEBOOKS],
    ) -> Result<[u32; NUM_CODEBOOKS]> {
        if state.pos + 1 > state.max_seq {
            return Err(Drama3Error::InvalidInput(format!(
                "tower decode pos {} exceeds max_seq {}",
                state.pos, state.max_seq
            )));
        }
        let d = self.config.audio_decoder_config.dim;
        let cb_vocab = self.config.audio_decoder_config.vocab_size as u32;
        let pos_off = state.pos as u32;
        let n_shared = self.shared_layers.len();

        // 1. Write the 4 known shared-layer embeds + residual[0] embed into persistent scratch (20 KB, 0 alloc).
        let unseen = self.compute_unseen_host(&[*last_frame]);
        for (i, blk) in self.shared_layers.iter().enumerate() {
            let extra = if i == 0 {
                Some(unseen.as_slice())
            } else {
                None
            };
            let e_host = self.build_layer_embed_host(blk, &[c0], &[is_sem], extra);
            gpu.write_bf16(&state.e_shared_bufs[i], &e_host)?;
        }
        let e_res0 = self.build_layer_embed_host(&self.residual_layers[0], &[c0], &[is_sem], None);
        gpu.write_bf16(&state.e_cur_buf, &e_res0)?;

        // 2. Encode ALL 4 shared blocks + ALL 9 residual blocks + ALL 9 heads + ALL 9 GPU samples
        //    into ONE SINGLE Metal command buffer with ZERO scratch allocations!
        let mut batch = gpu.backend.begin();
        let mut h_cur = last_hidden.clone();
        let mut h_next = if n_shared % 2 == 1 {
            state.h_cur_buf.clone()
        } else {
            state.h_next_buf.clone()
        };
        let mut h_other = if n_shared % 2 == 1 {
            state.h_next_buf.clone()
        } else {
            state.h_cur_buf.clone()
        };
        for (i, blk) in self.shared_layers.iter().enumerate() {
            self.run_block_decode(
                gpu,
                &mut batch,
                &state.dec_scratch,
                blk,
                &state.e_shared_bufs[i],
                &h_cur,
                &state.k_caches[i],
                &state.v_caches[i],
                pos_off,
                &h_next,
            )?;
            h_cur = h_next;
            h_next = h_other;
            h_other = h_cur.clone();
        }
        // After the loop, `h_cur` is `state.h_cur_buf` and `h_next` is `state.h_next_buf`!

        let mut e_cur = state.e_cur_buf.clone();
        let mut e_next = state.e_next_buf.clone();
        let fallback_emb = self.residual_layers[1]
            .embed_gpu
            .as_ref()
            .expect("residual_layers[1].embed_gpu");

        for (ri, &rand_u) in rand_uniforms
            .iter()
            .enumerate()
            .take(NUM_RESIDUAL_CODEBOOKS)
        {
            let blk = &self.residual_layers[ri];
            let li = n_shared + ri;
            self.run_block_decode(
                gpu,
                &mut batch,
                &state.dec_scratch,
                blk,
                &e_cur,
                &h_cur,
                &state.k_caches[li],
                &state.v_caches[li],
                pos_off,
                &h_next,
            )?;
            gpu.linear(
                &mut batch,
                &self.codebook_heads[ri],
                &h_next,
                1,
                &state.logits_buf,
            )?;
            let write_embed = ri + 1 < NUM_RESIDUAL_CODEBOOKS;
            let next_emb = if write_embed {
                self.residual_layers[ri + 1]
                    .embed_gpu
                    .as_ref()
                    .expect("residual embed_gpu")
            } else {
                fallback_emb
            };
            gpu.tower_sample_and_embed(
                &mut batch,
                &state.logits_buf,
                next_emb,
                &state.codes_buf,
                &e_next,
                cb_vocab,
                d as u32,
                ri as u32,
                sampling.greedy,
                sampling.temperature,
                sampling.top_k as u32,
                sampling.top_p,
                rand_u,
                is_sem,
                write_embed,
            )?;
            std::mem::swap(&mut h_cur, &mut h_next);
            std::mem::swap(&mut e_cur, &mut e_next);
        }

        gpu.backend.wait(gpu.backend.commit(batch))?;
        let res_codes = gpu.read_u32(&state.codes_buf)?;
        let mut codes = [0u32; NUM_CODEBOOKS];
        codes[0] = c0;
        for (ri, &c) in res_codes.iter().enumerate().take(NUM_RESIDUAL_CODEBOOKS) {
            codes[ri + 1] = c;
        }
        state.pos += 1;
        Ok(codes)
    }
}
