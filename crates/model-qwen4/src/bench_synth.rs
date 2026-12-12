//! Synthetic real-width 40-layer `Qwen4-35B-A3B` GPU model builder for zero-real-weight
//! performance & dispatch audits (`tests/decode_audit.rs`).
//!
//! Allocates a compact rotating pool of distinct synthetic GPU weight buffers (`~1.8–2.6 GiB`
//! total — `> 14×` larger than M5 Max SLC so every layer misses SLC honestly without exceeding
//! 3 GiB RAM) at exact 40-layer `Qwen4-35B-A3B` geometry (`H=2048, hc_w=8192, 30L DeltaNet,
//! 10L QSA + MQA indexer, E=256, top_k=8, I=512, V=248320`, 0 real model weights!).

use std::collections::BTreeMap;
use std::sync::Arc;

use gpu_rt::{Backend, Elem, View};
use half::{bf16, f16};
use hrnax_format::{BaseExpertCodec, Tier};
use hrnax_kernels::{HrnaxDenseLinear, HrnaxSplitExpertBank, HrnaxSplitProj, HrnaxZipfHead};
use ops::PlainWeight;

use crate::admit::{
    AdmissionReport, Dialect, ExpertLayout, PleFormat, PleSource, PleTableLayout, WeightFormat,
};
use crate::bill::{KvDtype, PleMode};
use crate::config::{LayerType, Qwen4Config, TextConfig};
use crate::deltanet::DeltaNetGpuWeights;
use crate::error::Result;
use crate::gpu::Kit;
use crate::gpu_weights::{GpuEmbed, GpuExperts, GpuLinear};
use crate::hc::HcGpuWeights;
use crate::layer::{AttnGpuLayer, Qwen4Layer};
use crate::model::{Qwen4LoadOpts, Qwen4Model};
use crate::moe::MoeGpuWeights;
use crate::qsa::QsaGpuWeights;
use crate::qsa_indexer::QsaIndexerWeights;
use crate::vision::rope::mrope_axis_map;

/// Synthetic 40-layer `Qwen4-35B-A3B` benchmark profile (zero real weights).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyntheticProfile {
    /// `Qwen4-35B-A3B-HRNAX-S1` (`S1-32G`): `INT8 block_128` embed, `ZipfT8T4(16384/231936)` head,
    /// `T8` DeltaNet + `T8` QSA + `T8` shared, `SplitT8T6T4` `[8, 28, 220]` (L0..37) + `[16, 240, 0]` (L38..39).
    HrnaxS1,
    /// `Qwen4-35B-A3B-HRNAX-Q1` (`Q1-128G`): `BF16` embed, full `T8` head, `T8` DeltaNet + `BF16` QSA
    /// + `T8` shared, `SplitT8T6T4` `[20, 236, 0]` (zero 4-bit experts!).
    HrnaxQ1,
    /// Shipped `Q1-128G-final` exact layout: `BF16` embed, full `T8` head, `BF16` DeltaNet +
    /// `BF16` QSA + `T8` shared, `SplitT8T6T4` `[20, 236, 0]` (zero 4-bit experts!).
    HrnaxQ1Final,
    /// `Q1-DL1` (`dl1_4.5b` + BF16 trunk): `BF16` embed, full `T8` head, `BF16` DeltaNet +
    /// `BF16` QSA + `T8` shared, `SplitT8T6T4` `[20, 16, 220]` (`BaseExpertCodec::Dl1_4p5b`) on
    /// L2..37 + `[20, 236, 0]` floor on L0..1 & L38..39 (~23.5 GiB real pack).
    HrnaxQ1Dl1,
    /// Full-fat `BF16` baseline with Q7 activations & fusions (for direct Q6b -> Q7 comparison).
    Bf16,
}

fn fill_pseudo_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = vec![0u8; n];
    for c in out.chunks_mut(8) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    out
}

fn fill_small_bf16_bytes(seed: u64, elems: usize, scale: f32) -> Vec<u8> {
    // Generate small bounded BF16 weights (`[-scale, +scale]`) so activations stay finite & realistic.
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut lut = [0u16; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = ((i as f32) / 127.5 - 1.0) * scale;
        *slot = bf16::from_f32(v).to_bits();
    }
    let mut out = vec![0u8; elems * 2];
    for chunk in out.as_chunks_mut::<16>().0 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let r = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        for k in 0..8 {
            let b = lut[((r >> (k * 8)) & 0xFF) as usize].to_le_bytes();
            chunk[k * 2] = b[0];
            chunk[k * 2 + 1] = b[1];
        }
    }
    let rem_start = (elems / 8) * 16;
    for pair in out[rem_start..].as_chunks_mut::<2>().0 {
        let b = lut[0].to_le_bytes();
        pair[0] = b[0];
        pair[1] = b[1];
    }
    out
}

fn fill_f16_const_bytes(len: usize, val: f32) -> Vec<u8> {
    let b = f16::from_f32(val).to_bits().to_le_bytes();
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&b);
    }
    out
}

fn make_bf16_linear<B: Backend>(
    kit: &Kit<B>,
    out_f: u32,
    in_f: u32,
    seed: u64,
) -> Result<GpuLinear<B>> {
    let elems = (u64::from(out_f) * u64::from(in_f)) as usize;
    let scale = 0.25 / (in_f as f32).sqrt();
    let bytes = fill_small_bf16_bytes(seed, elems, scale);
    let w = kit.upload_weights(Elem::BF16, elems as u64, &bytes)?;
    Ok(GpuLinear::Bf16(PlainWeight {
        w,
        groups: 1,
        out_features: out_f,
        in_features: in_f,
    }))
}

fn make_hrnax_t8_linear<B: Backend>(
    kit: &Kit<B>,
    out_f: u32,
    in_f: u32,
    su: View<B>,
    su_group: Option<u64>,
    seed: u64,
) -> Result<GpuLinear<B>> {
    let w_bytes = (u64::from(out_f) * u64::from(in_f)) as usize;
    let w = kit.upload_weights(Elem::U8, w_bytes as u64, &fill_pseudo_bytes(seed, w_bytes))?;
    let sc = 0.002 / (in_f as f32).sqrt();
    let s = kit.upload_weights(
        Elem::F16,
        u64::from(out_f),
        &fill_f16_const_bytes(out_f as usize, sc),
    )?;
    Ok(GpuLinear::Hrnax {
        lin: HrnaxDenseLinear {
            w,
            s,
            su,
            in_features: in_f,
            out_features: out_f,
            tier: Tier::T8,
        },
        su_group,
    })
}

fn clone_linear<B: Backend>(lin: &GpuLinear<B>) -> GpuLinear<B> {
    match lin {
        GpuLinear::Bf16(p) => GpuLinear::Bf16(PlainWeight {
            w: p.w.clone(),
            groups: p.groups,
            out_features: p.out_features,
            in_features: p.in_features,
        }),
        GpuLinear::Hrnax { lin: h, su_group } => GpuLinear::Hrnax {
            lin: HrnaxDenseLinear {
                w: h.w.clone(),
                s: h.s.clone(),
                su: h.su.clone(),
                in_features: h.in_features,
                out_features: h.out_features,
                tier: h.tier,
            },
            su_group: *su_group,
        },
        _ => unreachable!("synthetic 40L builder only constructs Bf16 and Hrnax T8 linears"),
    }
}

fn clone_hc<B: Backend>(hc: &HcGpuWeights<B>) -> HcGpuWeights<B> {
    HcGpuWeights {
        hc_count: hc.hc_count,
        hidden_size: hc.hidden_size,
        lowrank: hc.lowrank,
        eps: hc.eps,
        hc_norm: hc.hc_norm.clone(),
        input_mix_weight_down: clone_linear(&hc.input_mix_weight_down),
        input_mix_weight_up: clone_linear(&hc.input_mix_weight_up),
        block_inject_weight: hc.block_inject_weight.as_ref().map(clone_linear),
    }
}

fn clone_dn<B: Backend>(dn: &DeltaNetGpuWeights<B>) -> DeltaNetGpuWeights<B> {
    DeltaNetGpuWeights {
        k_heads: dn.k_heads,
        v_heads: dn.v_heads,
        k_dim: dn.k_dim,
        v_dim: dn.v_dim,
        conv_dim: dn.conv_dim,
        conv_k: dn.conv_k,
        hidden_size: dn.hidden_size,
        eps: dn.eps,
        output_gate_type: dn.output_gate_type,
        in_proj_qkv: clone_linear(&dn.in_proj_qkv),
        in_proj_z: clone_linear(&dn.in_proj_z),
        in_proj_a: clone_linear(&dn.in_proj_a),
        in_proj_b: clone_linear(&dn.in_proj_b),
        conv1d: dn.conv1d.clone(),
        a_log: dn.a_log.clone(),
        dt_bias: dn.dt_bias.clone(),
        norm_weight: dn.norm_weight.clone(),
        out_proj: clone_linear(&dn.out_proj),
    }
}

fn clone_qsa<B: Backend>(q: &QsaGpuWeights<B>) -> QsaGpuWeights<B> {
    QsaGpuWeights {
        num_q_heads: q.num_q_heads,
        num_kv_heads: q.num_kv_heads,
        head_dim: q.head_dim,
        rotary_dim: q.rotary_dim,
        hidden_size: q.hidden_size,
        eps: q.eps,
        q_proj: clone_linear(&q.q_proj),
        k_proj: clone_linear(&q.k_proj),
        v_proj: clone_linear(&q.v_proj),
        o_proj: clone_linear(&q.o_proj),
        q_norm: q.q_norm.clone(),
        k_norm: q.k_norm.clone(),
        inv_freq: q.inv_freq.clone(),
        mrope_axis: q.mrope_axis.clone(),
        indexer: QsaIndexerWeights {
            idx_n_heads: q.indexer.idx_n_heads,
            idx_kv_heads: q.indexer.idx_kv_heads,
            idx_head_dim: q.indexer.idx_head_dim,
            idx_rotary_dim: q.indexer.idx_rotary_dim,
            compress_ratio: q.indexer.compress_ratio,
            budget: q.indexer.budget,
            eps: q.indexer.eps,
            index_qk_proj: clone_linear(&q.indexer.index_qk_proj),
            q_layernorm: q.indexer.q_layernorm.clone(),
            k_layernorm: q.indexer.k_layernorm.clone(),
            inv_freq: q.indexer.inv_freq.clone(),
            mrope_axis: q.indexer.mrope_axis.clone(),
        },
    }
}

fn make_split_proj<B: Backend>(
    kit: &Kit<B>,
    experts: u32,
    in_f: u32,
    out_f: u32,
    counts: [u32; 3],
    t4_codec: BaseExpertCodec,
    seed: u64,
) -> Result<HrnaxSplitProj<B>> {
    let [n8, n6, n4] = counts;
    let w_t8 = if n8 > 0 {
        let len = (u64::from(n8) * u64::from(out_f) * u64::from(in_f)) as usize;
        Some(kit.upload_weights(Elem::U8, len as u64, &fill_pseudo_bytes(seed, len))?)
    } else {
        None
    };
    let (w_t6_hi, w_t6_lo) = if n6 > 0 {
        let hi_len = (u64::from(n6) * u64::from(out_f) * u64::from(in_f / 2)) as usize;
        let lo_len = (u64::from(n6) * u64::from(out_f) * u64::from(in_f / 4)) as usize;
        (
            Some(kit.upload_weights(
                Elem::U8,
                hi_len as u64,
                &fill_pseudo_bytes(seed + 1, hi_len),
            )?),
            Some(kit.upload_weights(
                Elem::U8,
                lo_len as u64,
                &fill_pseudo_bytes(seed + 2, lo_len),
            )?),
        )
    } else {
        (None, None)
    };
    let w_t4 = if n4 > 0 {
        let row_bytes = t4_codec.row_bytes(u64::from(in_f));
        let len = (u64::from(n4) * u64::from(out_f) * row_bytes) as usize;
        Some(kit.upload_weights(Elem::U8, len as u64, &fill_pseudo_bytes(seed + 3, len))?)
    } else {
        None
    };
    let s_len = (u64::from(experts) * u64::from(out_f)) as usize;
    let sc = 0.002 / (in_f as f32).sqrt();
    let s = kit.upload_weights(Elem::F16, s_len as u64, &fill_f16_const_bytes(s_len, sc))?;
    Ok(HrnaxSplitProj {
        counts: [counts[0], counts[1], counts[2], 0],
        w_t8,
        w_t6_hi,
        w_t6_lo,
        w_t4,
        w_t3: None,
        t4_codec,
        t3_codec: None,
        s,
    })
}

fn clone_split_proj<B: Backend>(p: &HrnaxSplitProj<B>) -> HrnaxSplitProj<B> {
    HrnaxSplitProj {
        counts: p.counts,
        w_t8: p.w_t8.clone(),
        w_t6_hi: p.w_t6_hi.clone(),
        w_t6_lo: p.w_t6_lo.clone(),
        w_t4: p.w_t4.clone(),
        w_t3: p.w_t3.clone(),
        t4_codec: p.t4_codec,
        t3_codec: p.t3_codec,
        s: p.s.clone(),
    }
}

fn clone_moe<B: Backend>(m: &MoeGpuWeights<B>) -> MoeGpuWeights<B> {
    let experts = match &m.experts {
        GpuExperts::HrnaxSplit(b) => GpuExperts::HrnaxSplit(HrnaxSplitExpertBank {
            experts: b.experts,
            hidden: b.hidden,
            inter: b.inter,
            gate_up: clone_split_proj(&b.gate_up),
            gate_up_su: b.gate_up_su.clone(),
            down: clone_split_proj(&b.down),
            down_su: b.down_su.clone(),
        }),
        GpuExperts::Bf16Fused {
            gate_up,
            down,
            num_experts,
            inter,
            hidden,
        } => GpuExperts::Bf16Fused {
            gate_up: gate_up.clone(),
            down: down.clone(),
            num_experts: *num_experts,
            inter: *inter,
            hidden: *hidden,
        },
        _ => unreachable!(),
    };
    MoeGpuWeights {
        hidden_size: m.hidden_size,
        num_experts: m.num_experts,
        top_k: m.top_k,
        moe_inter: m.moe_inter,
        shared_inter: m.shared_inter,
        norm_topk_prob: m.norm_topk_prob,
        router: clone_linear(&m.router),
        experts,
        shared_gate: clone_linear(&m.shared_gate),
        shared_up: clone_linear(&m.shared_up),
        shared_down: clone_linear(&m.shared_down),
        shared_expert_gate: clone_linear(&m.shared_expert_gate),
    }
}

fn make_inv_freq<B: Backend>(kit: &Kit<B>, rotary_dim: u32, theta: f64) -> Result<View<B>> {
    let half = (rotary_dim / 2) as usize;
    let vals: Vec<f32> = (0..half)
        .map(|i| (1.0f64 / theta.powf((2 * i) as f64 / f64::from(rotary_dim))) as f32)
        .collect();
    kit.upload_weights_f32(&vals)
}

fn make_mrope_axis<B: Backend>(
    kit: &Kit<B>,
    section: [u32; 3],
    rotary_dim: u32,
) -> Result<View<B>> {
    let map = mrope_axis_map(section, (rotary_dim / 2) as usize);
    let bytes: Vec<u8> = map.iter().flat_map(|&v| v.to_le_bytes()).collect();
    kit.upload_weights(Elem::U32, map.len() as u64, &bytes)
}

fn build_hc<B: Backend>(
    kit: &Kit<B>,
    tc: &TextConfig,
    with_inject: bool,
    seed: u64,
) -> Result<HcGpuWeights<B>> {
    let hc_w = tc.hc_width();
    let hc_norm = kit.upload_weights_f32(&vec![0.0f32; hc_w as usize])?;
    let input_mix_weight_down = make_bf16_linear(kit, tc.hc_lowrank, hc_w, seed)?;
    let input_mix_weight_up = make_bf16_linear(kit, hc_w, tc.hc_lowrank, seed + 1)?;
    let block_inject_weight = if with_inject {
        Some(make_bf16_linear(kit, tc.hc_count, hc_w, seed + 2)?)
    } else {
        None
    };
    Ok(HcGpuWeights {
        hc_count: tc.hc_count,
        hidden_size: tc.hidden_size,
        lowrank: tc.hc_lowrank,
        eps: tc.rms_norm_eps,
        hc_norm,
        input_mix_weight_down,
        input_mix_weight_up,
        block_inject_weight,
    })
}

/// Builds an in-memory real-width 40-layer `Qwen4-35B-A3B` [`Qwen4Model`] using synthetic
/// SLC-cold rotating weight banks (`~1.8–2.6 GiB` GPU RAM, zero real model weights!).
#[doc(hidden)]
pub fn build_synthetic_40l_qwen4<B: Backend>(
    backend: Arc<B>,
    profile: SyntheticProfile,
    kv_dtype: KvDtype,
    act_dtype: Elem,
    max_ctx: u32,
    max_chunk: u32,
) -> Result<Qwen4Model<B>> {
    let mut cfg = Qwen4Config::full_35b_a3b();
    // Skip PLE n-gram table in synthetic 40L GPU timing (PLE is host `pread`/CLOCK-cached,
    // audited independently in `ple.rs` tests; 0 GiB wired GPU!).
    cfg.text_config.ple_layer_ids.clear();
    cfg.vision_config = None;
    let tc = &cfg.text_config;

    let kit = Kit::new(backend)?;
    let h = tc.hidden_size;
    let vocab = tc.vocab_size;

    // 1. Embeddings (`INT8 block_128` for S1; `BF16` for Q1 & Bf16).
    let embed_tokens = match profile {
        SyntheticProfile::HrnaxS1 => {
            let w_len = (u64::from(vocab) * u64::from(h)) as usize;
            let nb = h / 128;
            let s_len = (u64::from(vocab) * u64::from(nb)) as usize;
            GpuEmbed::Int8Block128 {
                weight_i8: kit.upload_weights(
                    Elem::U8,
                    w_len as u64,
                    &fill_pseudo_bytes(0xE001, w_len),
                )?,
                scales_f16: kit.upload_weights(
                    Elem::F16,
                    s_len as u64,
                    &fill_f16_const_bytes(s_len, 0.002),
                )?,
                vocab_size: vocab,
                hidden_size: h,
            }
        }
        SyntheticProfile::HrnaxQ1
        | SyntheticProfile::HrnaxQ1Final
        | SyntheticProfile::HrnaxQ1Dl1
        | SyntheticProfile::Bf16 => {
            let elems = (u64::from(vocab) * u64::from(h)) as usize;
            let table = kit.upload_weights(
                Elem::BF16,
                elems as u64,
                &fill_small_bf16_bytes(0xE002, elems, 0.05),
            )?;
            GpuEmbed::Bf16 {
                table,
                vocab_size: vocab,
                hidden_size: h,
            }
        }
    };

    // 2. Output head (`ZipfT8T4(16K/232K)` for S1, full `T8` for Q1, `BF16` for Bf16).
    let head_su = kit.upload_weights(
        Elem::F16,
        u64::from(h),
        &fill_f16_const_bytes(h as usize, 1.0),
    )?;
    let lm_head = match profile {
        SyntheticProfile::HrnaxS1 => {
            let t8_rows = 16_384u32;
            let t4_rows = vocab - t8_rows;
            let w8_len = (u64::from(t8_rows) * u64::from(h)) as usize;
            let w4_len = (u64::from(t4_rows) * u64::from(h / 2)) as usize;
            let mut perm_b = Vec::with_capacity(vocab as usize * 4);
            for v in 0..vocab {
                perm_b.extend_from_slice(&v.to_le_bytes());
            }
            GpuLinear::HrnaxZipfHead(HrnaxZipfHead {
                w_t8: kit.upload_weights(
                    Elem::U8,
                    w8_len as u64,
                    &fill_pseudo_bytes(0xF001, w8_len),
                )?,
                s_t8: kit.upload_weights(
                    Elem::F16,
                    u64::from(t8_rows),
                    &fill_f16_const_bytes(t8_rows as usize, 0.002),
                )?,
                w_t4: kit.upload_weights(
                    Elem::U8,
                    w4_len as u64,
                    &fill_pseudo_bytes(0xF002, w4_len),
                )?,
                s_t4: kit.upload_weights(
                    Elem::F16,
                    u64::from(t4_rows),
                    &fill_f16_const_bytes(t4_rows as usize, 0.01),
                )?,
                su: head_su,
                vocab_perm: kit.upload_weights(Elem::U32, u64::from(vocab), &perm_b)?,
                in_features: h,
                vocab_size: vocab,
                t8_rows,
                t4_rows,
                tail_codec: hrnax_format::BaseExpertCodec::T4,
            })
        }
        SyntheticProfile::HrnaxQ1
        | SyntheticProfile::HrnaxQ1Final
        | SyntheticProfile::HrnaxQ1Dl1 => {
            make_hrnax_t8_linear(&kit, vocab, h, head_su, Some(9999), 0xF003)?
        }
        SyntheticProfile::Bf16 => make_bf16_linear(&kit, vocab, h, 0xF004)?,
    };

    // 3. Rotating pools of distinct layer weight banks (each pool > M5 Max 128 MiB SLC!).
    const DENSE_POOLS: usize = 4;
    let mut hc_attn_pool = Vec::with_capacity(DENSE_POOLS);
    let mut hc_mlp_pool = Vec::with_capacity(DENSE_POOLS);
    for p in 0..DENSE_POOLS {
        hc_attn_pool.push(build_hc(&kit, tc, true, 0x1000 + p as u64 * 16)?);
        hc_mlp_pool.push(build_hc(&kit, tc, true, 0x2000 + p as u64 * 16)?);
    }
    let final_hc_mixer = build_hc(&kit, tc, false, 0x3000)?;

    // DeltaNet pools (4 distinct banks).
    let dn_use_t8 = matches!(
        profile,
        SyntheticProfile::HrnaxS1 | SyntheticProfile::HrnaxQ1
    );
    let conv_dim = tc.linear_conv_dim();
    let v_total = tc.linear_num_value_heads * tc.linear_value_head_dim;
    let mut dn_pool = Vec::with_capacity(DENSE_POOLS);
    for p in 0..DENSE_POOLS {
        let su_in = kit.upload_weights(
            Elem::F16,
            u64::from(h),
            &fill_f16_const_bytes(h as usize, 1.0),
        )?;
        let su_out = kit.upload_weights(
            Elem::F16,
            u64::from(v_total),
            &fill_f16_const_bytes(v_total as usize, 1.0),
        )?;
        let grp = Some(100 + p as u64);
        let (in_proj_qkv, in_proj_z, out_proj) = if dn_use_t8 {
            (
                make_hrnax_t8_linear(&kit, conv_dim, h, su_in.clone(), grp, 0x4000 + p as u64 * 8)?,
                make_hrnax_t8_linear(&kit, v_total, h, su_in, grp, 0x4001 + p as u64 * 8)?,
                make_hrnax_t8_linear(&kit, h, v_total, su_out, None, 0x4002 + p as u64 * 8)?,
            )
        } else {
            (
                make_bf16_linear(&kit, conv_dim, h, 0x4000 + p as u64 * 8)?,
                make_bf16_linear(&kit, v_total, h, 0x4001 + p as u64 * 8)?,
                make_bf16_linear(&kit, h, v_total, 0x4002 + p as u64 * 8)?,
            )
        };
        dn_pool.push(DeltaNetGpuWeights {
            k_heads: tc.linear_num_key_heads,
            v_heads: tc.linear_num_value_heads,
            k_dim: tc.linear_key_head_dim,
            v_dim: tc.linear_value_head_dim,
            conv_dim,
            conv_k: tc.linear_conv_kernel_dim,
            hidden_size: h,
            eps: tc.rms_norm_eps,
            output_gate_type: tc.output_gate_type,
            in_proj_qkv,
            in_proj_z,
            in_proj_a: make_bf16_linear(&kit, tc.linear_num_value_heads, h, 0x4100 + p as u64)?,
            in_proj_b: make_bf16_linear(&kit, tc.linear_num_value_heads, h, 0x4200 + p as u64)?,
            conv1d: kit.upload_weights_f32(&vec![
                0.25f32;
                (conv_dim * tc.linear_conv_kernel_dim) as usize
            ])?,
            a_log: kit.upload_weights_f32(&vec![-1.0f32; tc.linear_num_value_heads as usize])?,
            dt_bias: kit.upload_weights_f32(&vec![0.0f32; tc.linear_num_value_heads as usize])?,
            norm_weight: kit
                .upload_weights_f32(&vec![1.0f32; tc.linear_value_head_dim as usize])?,
            out_proj,
        });
    }

    // QSA pools (2 distinct banks: T8 for S1, BF16 for Q1 & Bf16).
    let qsa_use_t8 = matches!(profile, SyntheticProfile::HrnaxS1);
    let q_total = tc.num_attention_heads * tc.head_dim;
    let kv_total = tc.num_key_value_heads * tc.head_dim;
    let idx_out = (tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim;
    let idx_rdim = tc.rotary_dim().min(tc.indexer_head_dim);
    let qsa_inv = make_inv_freq(&kit, tc.rotary_dim(), f64::from(tc.rope_theta))?;
    let qsa_axis = make_mrope_axis(&kit, tc.mrope_section, tc.rotary_dim())?;
    let idx_inv = make_inv_freq(&kit, idx_rdim, f64::from(tc.rope_theta))?;
    let idx_axis = make_mrope_axis(&kit, tc.mrope_section, idx_rdim)?;
    let mut qsa_pool = Vec::with_capacity(2);
    for p in 0..2usize {
        let su_in = kit.upload_weights(
            Elem::F16,
            u64::from(h),
            &fill_f16_const_bytes(h as usize, 1.0),
        )?;
        let su_out = kit.upload_weights(
            Elem::F16,
            u64::from(q_total),
            &fill_f16_const_bytes(q_total as usize, 1.0),
        )?;
        let grp = Some(200 + p as u64);
        let (q_proj, k_proj, v_proj, o_proj) = if qsa_use_t8 {
            (
                make_hrnax_t8_linear(
                    &kit,
                    2 * q_total,
                    h,
                    su_in.clone(),
                    grp,
                    0x5000 + p as u64 * 8,
                )?,
                make_hrnax_t8_linear(&kit, kv_total, h, su_in.clone(), grp, 0x5001 + p as u64 * 8)?,
                make_hrnax_t8_linear(&kit, kv_total, h, su_in, grp, 0x5002 + p as u64 * 8)?,
                make_hrnax_t8_linear(&kit, h, q_total, su_out, None, 0x5003 + p as u64 * 8)?,
            )
        } else {
            (
                make_bf16_linear(&kit, 2 * q_total, h, 0x5000 + p as u64 * 8)?,
                make_bf16_linear(&kit, kv_total, h, 0x5001 + p as u64 * 8)?,
                make_bf16_linear(&kit, kv_total, h, 0x5002 + p as u64 * 8)?,
                make_bf16_linear(&kit, h, q_total, 0x5003 + p as u64 * 8)?,
            )
        };
        qsa_pool.push(QsaGpuWeights {
            num_q_heads: tc.num_attention_heads,
            num_kv_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            rotary_dim: tc.rotary_dim(),
            hidden_size: h,
            eps: tc.rms_norm_eps,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: kit.upload_weights_f32(&vec![0.0f32; tc.head_dim as usize])?,
            k_norm: kit.upload_weights_f32(&vec![0.0f32; tc.head_dim as usize])?,
            inv_freq: qsa_inv.clone(),
            mrope_axis: qsa_axis.clone(),
            indexer: QsaIndexerWeights {
                idx_n_heads: tc.indexer_n_heads,
                idx_kv_heads: tc.indexer_kv_heads,
                idx_head_dim: tc.indexer_head_dim,
                idx_rotary_dim: idx_rdim,
                compress_ratio: tc.indexer_compress_ratio,
                budget: tc.indexer_budget,
                eps: tc.rms_norm_eps,
                index_qk_proj: make_bf16_linear(&kit, idx_out, h, 0x5100 + p as u64)?,
                q_layernorm: kit.upload_weights_f32(&vec![0.0f32; tc.indexer_head_dim as usize])?,
                k_layernorm: kit.upload_weights_f32(&vec![0.0f32; tc.indexer_head_dim as usize])?,
                inv_freq: idx_inv.clone(),
                mrope_axis: idx_axis.clone(),
            },
        });
    }

    // MoE pools (distinct cold banks exceeding M5 Max ~128 MiB SLC by >8×!).
    let build_hrnax_moe = |counts: [u32; 3],
                           t4_codec: BaseExpertCodec,
                           seed: u64,
                           su_grp: u64|
     -> Result<MoeGpuWeights<B>> {
        let su_se = kit.upload_weights(
            Elem::F16,
            u64::from(h),
            &fill_f16_const_bytes(h as usize, 1.0),
        )?;
        let su_se_dn = kit.upload_weights(
            Elem::F16,
            u64::from(tc.shared_expert_intermediate_size),
            &fill_f16_const_bytes(tc.shared_expert_intermediate_size as usize, 1.0),
        )?;
        let gu_su = kit.upload_weights(
            Elem::F16,
            u64::from(h),
            &fill_f16_const_bytes(h as usize, 1.0),
        )?;
        let dn_su_len = (u64::from(tc.num_experts) * u64::from(tc.moe_intermediate_size)) as usize;
        let dn_su = kit.upload_weights(
            Elem::F16,
            dn_su_len as u64,
            &fill_f16_const_bytes(dn_su_len, 1.0),
        )?;
        let bank = HrnaxSplitExpertBank {
            experts: tc.num_experts,
            hidden: h,
            inter: tc.moe_intermediate_size,
            gate_up: make_split_proj(
                &kit,
                tc.num_experts,
                h,
                2 * tc.moe_intermediate_size,
                counts,
                t4_codec,
                seed,
            )?,
            gate_up_su: gu_su,
            down: make_split_proj(
                &kit,
                tc.num_experts,
                tc.moe_intermediate_size,
                h,
                counts,
                t4_codec,
                seed + 10,
            )?,
            down_su: dn_su,
        };
        Ok(MoeGpuWeights {
            hidden_size: h,
            num_experts: tc.num_experts,
            top_k: tc.num_experts_per_tok,
            moe_inter: tc.moe_intermediate_size,
            shared_inter: tc.shared_expert_intermediate_size,
            norm_topk_prob: tc.norm_topk_prob,
            router: make_bf16_linear(&kit, tc.num_experts, h, seed + 20)?,
            experts: GpuExperts::HrnaxSplit(bank),
            shared_gate: make_hrnax_t8_linear(
                &kit,
                tc.shared_expert_intermediate_size,
                h,
                su_se.clone(),
                Some(su_grp),
                seed + 21,
            )?,
            shared_up: make_hrnax_t8_linear(
                &kit,
                tc.shared_expert_intermediate_size,
                h,
                su_se,
                Some(su_grp),
                seed + 22,
            )?,
            shared_down: make_hrnax_t8_linear(
                &kit,
                h,
                tc.shared_expert_intermediate_size,
                su_se_dn,
                None,
                seed + 23,
            )?,
            shared_expert_gate: make_bf16_linear(&kit, 1, h, seed + 24)?,
        })
    };

    let (moe_body_pool, moe_tail_pool) = match profile {
        SyntheticProfile::HrnaxS1 => (
            vec![
                build_hrnax_moe([8, 28, 220], BaseExpertCodec::T4, 0x6000, 300)?,
                build_hrnax_moe([8, 28, 220], BaseExpertCodec::T4, 0x6100, 301)?,
            ],
            Some(build_hrnax_moe(
                [16, 240, 0],
                BaseExpertCodec::T4,
                0x6200,
                302,
            )?),
        ),
        SyntheticProfile::HrnaxQ1 | SyntheticProfile::HrnaxQ1Final => (
            vec![
                build_hrnax_moe([20, 236, 0], BaseExpertCodec::T4, 0x7000, 400)?,
                build_hrnax_moe([20, 236, 0], BaseExpertCodec::T4, 0x7100, 401)?,
            ],
            None,
        ),
        SyntheticProfile::HrnaxQ1Dl1 => (
            vec![
                build_hrnax_moe([20, 16, 220], BaseExpertCodec::Dl1_4p5b, 0x7200, 410)?,
                build_hrnax_moe([20, 16, 220], BaseExpertCodec::Dl1_4p5b, 0x7300, 411)?,
            ],
            Some(build_hrnax_moe(
                [20, 236, 0],
                BaseExpertCodec::T4,
                0x7400,
                412,
            )?),
        ),
        SyntheticProfile::Bf16 => {
            let gu_elems = (u64::from(tc.num_experts)
                * u64::from(2 * tc.moe_intermediate_size)
                * u64::from(h)) as usize;
            let dn_elems = (u64::from(tc.num_experts)
                * u64::from(h)
                * u64::from(tc.moe_intermediate_size)) as usize;
            let gate_up = kit.upload_weights(
                Elem::BF16,
                gu_elems as u64,
                &fill_small_bf16_bytes(0x8000, gu_elems, 0.02),
            )?;
            let down = kit.upload_weights(
                Elem::BF16,
                dn_elems as u64,
                &fill_small_bf16_bytes(0x8001, dn_elems, 0.02),
            )?;
            let bf16_moe = MoeGpuWeights {
                hidden_size: h,
                num_experts: tc.num_experts,
                top_k: tc.num_experts_per_tok,
                moe_inter: tc.moe_intermediate_size,
                shared_inter: tc.shared_expert_intermediate_size,
                norm_topk_prob: tc.norm_topk_prob,
                router: make_bf16_linear(&kit, tc.num_experts, h, 0x8002)?,
                experts: GpuExperts::Bf16Fused {
                    gate_up,
                    down,
                    num_experts: tc.num_experts,
                    inter: tc.moe_intermediate_size,
                    hidden: h,
                },
                shared_gate: make_bf16_linear(&kit, tc.shared_expert_intermediate_size, h, 0x8003)?,
                shared_up: make_bf16_linear(&kit, tc.shared_expert_intermediate_size, h, 0x8004)?,
                shared_down: make_bf16_linear(&kit, h, tc.shared_expert_intermediate_size, 0x8005)?,
                shared_expert_gate: make_bf16_linear(&kit, 1, h, 0x8006)?,
            };
            (vec![bf16_moe], None)
        }
    };

    // Assemble all 40 layers (30 DeltaNet + 10 QSA), rotating across the cold banks.
    let mut layers = Vec::with_capacity(tc.num_hidden_layers as usize);
    for i in 0..tc.num_hidden_layers as usize {
        let attn = match tc.layer_types[i] {
            LayerType::LinearAttention => {
                AttnGpuLayer::DeltaNet(clone_dn(&dn_pool[i % DENSE_POOLS]))
            }
            LayerType::FullAttention => AttnGpuLayer::Qsa(clone_qsa(&qsa_pool[(i / 4) % 2])),
        };
        let use_floor = (i >= 38) || (profile == SyntheticProfile::HrnaxQ1Dl1 && i < 2);
        let moe = if use_floor && let Some(ref tail) = moe_tail_pool {
            clone_moe(tail)
        } else {
            clone_moe(&moe_body_pool[i % moe_body_pool.len()])
        };
        layers.push(Qwen4Layer {
            ple: None,
            attn_hc: clone_hc(&hc_attn_pool[i % DENSE_POOLS]),
            attn,
            mlp_hc: clone_hc(&hc_mlp_pool[i % DENSE_POOLS]),
            moe,
        });
    }

    let admission = AdmissionReport {
        config: cfg.clone(),
        dialect: Dialect::OfficialHf,
        expert_layout: match profile {
            SyntheticProfile::Bf16 => ExpertLayout::FusedGateUp,
            SyntheticProfile::HrnaxS1
            | SyntheticProfile::HrnaxQ1
            | SyntheticProfile::HrnaxQ1Final
            | SyntheticProfile::HrnaxQ1Dl1 => ExpertLayout::HrnaxSplit,
        },
        weight_format: match profile {
            SyntheticProfile::Bf16 => WeightFormat::Bf16,
            SyntheticProfile::HrnaxS1
            | SyntheticProfile::HrnaxQ1
            | SyntheticProfile::HrnaxQ1Final
            | SyntheticProfile::HrnaxQ1Dl1 => WeightFormat::HrnaxV6,
        },
        ple_format: PleFormat::None,
        ple_source: PleSource::None,
        ple_layout: PleTableLayout::None,
        total_tensors: 0,
        core_tensors: 0,
        ple_tensors: 0,
        vision_tensors: 0,
        mtp_tensors: 0,
        core_bytes: 0,
        ple_bytes: 0,
        vision_bytes: 0,
        mtp_bytes: 0,
        total_pack_bytes: 0,
        canonical_to_raw: BTreeMap::new(),
        vision_canonical_to_raw: BTreeMap::new(),
        has_vision: false,
        has_stored_ple_hash_buffers: false,
        exl3_dense_unpack_auto_delta_bytes: 0,
        exl3_dense_unpack_all_delta_bytes: 0,
    };
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype,
        max_ctx,
        max_chunk,
        exl3_trunk_mode: crate::bill::Exl3TrunkMode::Auto,
    };
    Ok(Qwen4Model::from_synthetic_parts(
        kit,
        cfg,
        admission,
        opts,
        act_dtype,
        embed_tokens,
        layers,
        final_hc_mixer,
        lm_head,
    ))
}

#[cfg(target_os = "macos")]
fn median_f64(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    let m = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[m - 1] + xs[m])
    } else {
        xs[m]
    }
}

/// Exact per-subsystem Metal GPU timing breakdown across all 40 layers at `rows = 1`, `8`, and `2048`
/// (zero real weights). Measures isolated Metal GPU command-buffer timestamps per subsystem so we
/// know exactly where every millisecond goes before choosing optimization levers.
#[cfg(target_os = "macos")]
pub fn profile_40l_stages(model: &Qwen4Model<gpu_rt::MetalBackend>, label: &str) -> Result<()> {
    let backend = model.backend();
    let kit = model.kit();
    let tc = &model.config().text_config;
    let layers = model.layers();
    let act = model.act_dtype();
    let h_dim = tc.hidden_size;
    let hc_w = tc.hc_width();

    let mut st = model.new_state(4608)?;
    let prompt_128: Vec<u32> = (0..128).map(|i| ((i * 97 + 13) % 248_000) as u32).collect();
    model.prefill(&mut st, &prompt_128)?;

    println!("\n======================================================================");
    println!("STAGE-BY-STAGE GPU PROFILE — {label} (Metal gpu_ms, median of 7)");
    println!("======================================================================");

    for &rows in &[1u32, 8u32, 2048u32] {
        let iters: usize = if rows >= 512 { 3 } else { 7 };
        let warmup: usize = if rows >= 512 { 1 } else { 3 };
        let r64 = u64::from(rows);

        // Pre-allocate clean finite inputs on GPU.
        let h_a = kit.alloc_state(act, r64 * u64::from(hc_w))?;
        let h_b = kit.alloc_state(act, r64 * u64::from(hc_w))?;
        let x_in = kit.alloc_state(act, r64 * u64::from(h_dim))?;
        let prev_out = kit.alloc_state(act, r64 * u64::from(h_dim))?;
        let prev_inj = kit.alloc_state(Elem::F32, r64 * u64::from(tc.hc_count))?;
        let logits_buf = kit.alloc_state(Elem::F32, r64 * u64::from(tc.vocab_size))?;

        let fill_x = fill_small_bf16_bytes(0xAA55, (r64 * u64::from(h_dim)) as usize, 0.5);
        let fill_h = fill_small_bf16_bytes(0xBB66, (r64 * u64::from(hc_w)) as usize, 0.5);
        backend.write(&x_in.buf, x_in.offset, &fill_x)?;
        backend.write(&prev_out.buf, prev_out.offset, &fill_x)?;
        backend.write(&h_a.buf, h_a.offset, &fill_h)?;
        backend.write(&h_b.buf, h_b.offset, &fill_h)?;

        // Helper: time a closure that encodes work into one or more CBs and returns total gpu_ms.
        let mut time_stage = |name: &str,
                              f: &mut dyn FnMut(
            &mut crate::state::Qwen4State<gpu_rt::MetalBackend>,
        ) -> Result<f64>|
         -> Result<f64> {
            for _ in 0..warmup {
                let _ = f(&mut st)?;
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                samples.push(f(&mut st)?);
            }
            let med = median_f64(samples);
            println!("  [M={rows:4}] {name:34}: {med:7.3} ms");
            Ok(med)
        };

        let mut stage_sum = 0.0f64;

        // 1. Hyper-Connections (81 blocks = 40 attn + 40 mlp + 1 final)
        stage_sum += time_stage("1. HC (81 blocks)", &mut |_st| {
            let mut gpu_ms = 0.0;
            let step = if rows >= 512 { 10 } else { 40 };
            for start in (0..layers.len()).step_by(step) {
                let end = (start + step).min(layers.len());
                let mut batch = backend.begin();
                for l in &layers[start..end] {
                    let _ = l.attn_hc.pre_block_fused(
                        kit,
                        &mut batch,
                        &h_a,
                        &h_b,
                        Some((&prev_out, &prev_inj)),
                        rows,
                    )?;
                    let _ = l.mlp_hc.pre_block_fused(
                        kit,
                        &mut batch,
                        if rows <= 16 { &h_b } else { &h_a },
                        &h_a,
                        Some((&prev_out, &prev_inj)),
                        rows,
                    )?;
                }
                let t = backend.commit(batch);
                backend.wait(t)?;
                gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
            }
            // + 1 final_hc (scaled by 81/80)
            Ok(gpu_ms * (81.0 / 80.0))
        })?;

        // 2. DeltaNet (30 layers) — full forward AND split (in_proj / core / out_proj)
        let dn_idxs: Vec<usize> = layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| matches!(l.attn, AttnGpuLayer::DeltaNet(_)).then_some(i))
            .collect();
        let dn_in_ms = time_stage("2a. DeltaNet in_proj (30L)", &mut |_st| {
            let mut gpu_ms = 0.0;
            let step = if rows >= 512 { 6 } else { 30 };
            for chunk in dn_idxs.chunks(step) {
                let mut batch = backend.begin();
                for &i in chunk {
                    let AttnGpuLayer::DeltaNet(ref dn) = layers[i].attn else {
                        unreachable!()
                    };
                    let qkv = kit.scratch(&mut batch, act, r64 * u64::from(dn.conv_dim))?;
                    let z = kit.scratch(&mut batch, act, r64 * u64::from(dn.v_heads * dn.v_dim))?;
                    let a = kit.scratch(&mut batch, Elem::F32, r64 * u64::from(dn.v_heads))?;
                    let b = kit.scratch(&mut batch, Elem::F32, r64 * u64::from(dn.v_heads))?;
                    GpuLinear::forward_multi(
                        kit,
                        &mut batch,
                        &x_in,
                        rows,
                        &[
                            (&dn.in_proj_qkv, &qkv),
                            (&dn.in_proj_z, &z),
                            (&dn.in_proj_a, &a),
                            (&dn.in_proj_b, &b),
                        ],
                    )?;
                }
                let t = backend.commit(batch);
                backend.wait(t)?;
                gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
            }
            Ok(gpu_ms)
        })?;
        let dn_full_ms = time_stage("2. DeltaNet FULL (30L)", &mut |st| {
            let mut gpu_ms = 0.0;
            let step = if rows >= 512 { 3 } else { 30 };
            for chunk in dn_idxs.chunks(step) {
                let mut batch = backend.begin();
                for &i in chunk {
                    let AttnGpuLayer::DeltaNet(ref dn) = layers[i].attn else {
                        unreachable!()
                    };
                    let dn_st = st.deltanet_states[i].as_ref().unwrap();
                    let _ = dn.forward(kit, &mut batch, dn_st, &x_in, rows, None)?;
                }
                let t = backend.commit(batch);
                backend.wait(t)?;
                gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
            }
            Ok(gpu_ms)
        })?;
        let dn_out_ms = time_stage("2c. DeltaNet out_proj (30L)", &mut |_st| {
            let mut gpu_ms = 0.0;
            let v_tot = tc.linear_num_value_heads * tc.linear_value_head_dim;
            let y_in = kit.alloc_state(act, r64 * u64::from(v_tot))?;
            let step = if rows >= 512 { 6 } else { 30 };
            for chunk in dn_idxs.chunks(step) {
                let mut batch = backend.begin();
                for &i in chunk {
                    let AttnGpuLayer::DeltaNet(ref dn) = layers[i].attn else {
                        unreachable!()
                    };
                    let out = kit.scratch(&mut batch, act, r64 * u64::from(h_dim))?;
                    dn.out_proj.forward(kit, &mut batch, &y_in, rows, &out)?;
                }
                let t = backend.commit(batch);
                backend.wait(t)?;
                gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
            }
            Ok(gpu_ms)
        })?;
        println!(
            "    -> [M={rows:4}] 2b. DeltaNet core (est FULL - in - out): {:7.3} ms",
            (dn_full_ms - dn_in_ms - dn_out_ms).max(0.0)
        );
        stage_sum += dn_full_ms;

        // 3. QSA (10 layers) — full forward + in_proj + o_proj
        let qsa_idxs: Vec<usize> = layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| matches!(l.attn, AttnGpuLayer::Qsa(_)).then_some(i))
            .collect();
        let qsa_in_ms = time_stage("3a. QSA in_proj (10L)", &mut |_st| {
            let mut gpu_ms = 0.0;
            let step = if rows >= 512 { 5 } else { 10 };
            for chunk in qsa_idxs.chunks(step) {
                let mut batch = backend.begin();
                for &i in chunk {
                    let AttnGpuLayer::Qsa(ref qsa) = layers[i].attn else {
                        unreachable!()
                    };
                    let qt = qsa.num_q_heads * qsa.head_dim;
                    let kvt = qsa.num_kv_heads * qsa.head_dim;
                    let qg = kit.scratch(&mut batch, act, r64 * u64::from(2 * qt))?;
                    let kr = kit.scratch(&mut batch, act, r64 * u64::from(kvt))?;
                    let vr = kit.scratch(&mut batch, act, r64 * u64::from(kvt))?;
                    let iqk = kit.scratch(
                        &mut batch,
                        Elem::F32,
                        r64 * u64::from(qsa.indexer.idx_out_dim()),
                    )?;
                    GpuLinear::forward_multi(
                        kit,
                        &mut batch,
                        &x_in,
                        rows,
                        &[
                            (&qsa.q_proj, &qg),
                            (&qsa.k_proj, &kr),
                            (&qsa.v_proj, &vr),
                            (&qsa.indexer.index_qk_proj, &iqk),
                        ],
                    )?;
                }
                let t = backend.commit(batch);
                backend.wait(t)?;
                gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
            }
            Ok(gpu_ms)
        })?;
        let qsa_full_ms = time_stage("3. QSA FULL (10L, ctx=128/0)", &mut |st| {
            let mut gpu_ms = 0.0;
            let pos0 = if rows >= 512 { 0 } else { 128 };
            let step = if rows >= 512 { 2 } else { 10 };
            for chunk in qsa_idxs.chunks(step) {
                let mut batch = backend.begin();
                for &i in chunk {
                    let AttnGpuLayer::Qsa(ref qsa) = layers[i].attn else {
                        unreachable!()
                    };
                    let qsa_st = st.qsa_states[i].as_mut().unwrap();
                    qsa_st.indexer.num_complete_groups = pos0 / qsa.indexer.compress_ratio;
                    qsa_st.indexer.tail_len = pos0 % qsa.indexer.compress_ratio;
                    let _ = qsa.forward(
                        kit, &mut batch, qsa_st, &x_in, rows, pos0, pos0, None, None, None,
                    )?;
                }
                let t = backend.commit(batch);
                backend.wait(t)?;
                gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
            }
            Ok(gpu_ms)
        })?;
        let qsa_out_ms = time_stage("3c. QSA o_proj (10L)", &mut |_st| {
            let mut gpu_ms = 0.0;
            let qt = tc.num_attention_heads * tc.head_dim;
            let y_in = kit.alloc_state(act, r64 * u64::from(qt))?;
            let step = if rows >= 512 { 5 } else { 10 };
            for chunk in qsa_idxs.chunks(step) {
                let mut batch = backend.begin();
                for &i in chunk {
                    let AttnGpuLayer::Qsa(ref qsa) = layers[i].attn else {
                        unreachable!()
                    };
                    let out = kit.scratch(&mut batch, act, r64 * u64::from(h_dim))?;
                    qsa.o_proj.forward(kit, &mut batch, &y_in, rows, &out)?;
                }
                let t = backend.commit(batch);
                backend.wait(t)?;
                gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
            }
            Ok(gpu_ms)
        })?;
        println!(
            "    -> [M={rows:4}] 3b. QSA attn core (est FULL - in - out): {:7.3} ms",
            (qsa_full_ms - qsa_in_ms - qsa_out_ms).max(0.0)
        );
        stage_sum += qsa_full_ms;

        // 4. MoE (40 layers) — full forward
        let moe_full_ms = time_stage("4. MoE FULL (40L)", &mut |_st| {
            let mut gpu_ms = 0.0;
            let step = if rows >= 512 { 2 } else { 40 };
            for start in (0..layers.len()).step_by(step) {
                let end = (start + step).min(layers.len());
                let mut batch = backend.begin();
                for l in &layers[start..end] {
                    let _ = l.moe.forward(kit, &mut batch, &x_in, rows)?;
                }
                let t = backend.commit(batch);
                backend.wait(t)?;
                gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
            }
            Ok(gpu_ms)
        })?;
        stage_sum += moe_full_ms;

        // 5. LM Head (M=1 on prefill/decode, M=8 on verify)
        let head_rows = if rows >= 512 { 1 } else { rows };
        let head_x = x_in.slice(0, u64::from(head_rows) * u64::from(h_dim));
        let head_out = logits_buf.slice(0, u64::from(head_rows) * u64::from(tc.vocab_size));
        stage_sum += time_stage("5. LM Head + argmax", &mut |_st| {
            let mut batch = backend.begin();
            let am = kit.scratch(&mut batch, Elem::U32, u64::from(head_rows))?;
            model
                .lm_head()
                .forward(kit, &mut batch, &head_x, head_rows, &head_out)?;
            kit.ops
                .argmax(&mut batch, &head_out, head_rows, tc.vocab_size, &am)?;
            let t = backend.commit(batch);
            backend.wait(t)?;
            Ok(backend.last_batch_timing().gpu_seconds * 1e3)
        })?;

        println!(
            "  ==> [M={rows:4}] SUM OF STAGES (GPU): {stage_sum:7.3} ms ({:.1} tok/s)\n",
            (rows as f64) * 1000.0 / stage_sum
        );
    }

    Ok(())
}

/// Measures isolated 40-layer MoE-only GPU time (`ms`, median of 5 runs after 2 warmups) at `rows`
/// tokens (`M=2048/4096/8192`) using a reusable single-layer `LayerArena` slab (zero OOM).
pub fn profile_40l_moe_only_ms(model: &Qwen4Model<gpu_rt::MetalBackend>, rows: u32) -> Result<f64> {
    let kit = model.kit();
    let backend = kit.backend();
    let tc = &model.config().text_config;
    let act = model.act_dtype();
    let layers = model.layers();
    let r64 = u64::from(rows);
    let h_dim = tc.hidden_size;
    let x_in = kit.alloc_state(act, r64 * u64::from(h_dim))?;
    let fill_x = fill_small_bf16_bytes(0xAA55, (r64 * u64::from(h_dim)) as usize, 0.5);
    backend.write(&x_in.buf, x_in.offset, &fill_x)?;

    let step = if rows >= 4096 { 1 } else { 2 };
    let run_once = || -> Result<f64> {
        let mut gpu_ms = 0.0;
        for start in (0..layers.len()).step_by(step) {
            let end = (start + step).min(layers.len());
            let mut batch = backend.begin();
            for l in &layers[start..end] {
                let _ = l.moe.forward(kit, &mut batch, &x_in, rows)?;
            }
            let t = backend.commit(batch);
            backend.wait(t)?;
            gpu_ms += backend.last_batch_timing().gpu_seconds * 1e3;
        }
        Ok(gpu_ms)
    };
    for _ in 0..2 {
        let _ = run_once()?;
    }
    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        samples.push(run_once()?);
    }
    Ok(median_f64(samples))
}

/// Seeds a synthetic 40L [`crate::state::Qwen4State`] directly to `ctx_len` committed tokens
/// (filling QSA `Q8`/`Fp16` KV cache and compressed `F16` indexer `k_groups` up to `fill_up_to`
/// with non-zero bounded values when `fill_up_to > 0`) so long-context sparse prefill benchmarks
/// at `ctx ∈ {2K, 8K, 32K, 128K}` can time a `M=2048` chunk honestly without running 128K setup
/// tokens and without triggering Apple GPU zero-page memory compression.
pub fn seed_synthetic_qsa_ctx<B: Backend>(
    backend: &B,
    state: &mut crate::state::Qwen4State<B>,
    fill_up_to: u32,
    ctx_len: u32,
) -> Result<()> {
    assert!(
        ctx_len <= state.max_ctx,
        "ctx_len={ctx_len} exceeds state.max_ctx={}",
        state.max_ctx
    );
    assert!(
        fill_up_to <= state.max_ctx,
        "fill_up_to={fill_up_to} exceeds state.max_ctx={}",
        state.max_ctx
    );

    if fill_up_to > 0 {
        let mut s = 0x5EED_C0DE_1234_5678u64;
        let mut next_u64 = || -> u64 {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            s.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        // Pre-build 16K-token reusable non-zero pattern chunks for fast upload into QSA caches.
        let pattern_toks = fill_up_to.min(4096) as usize;
        for (li, qsa_opt) in state.qsa_states.iter_mut().enumerate() {
            let Some(qsa) = qsa_opt.as_mut() else {
                continue;
            };
            let idx = &qsa.indexer;
            let fill_groups = (fill_up_to / idx.compress_ratio).min(idx.max_groups) as usize;
            if fill_groups > 0 {
                let g_elems = (idx.idx_kv_heads * idx.idx_head_dim) as usize;
                let mut g_chunk = vec![0u8; fill_groups.min(4096) * g_elems * 2];
                for pair in g_chunk.as_chunks_mut::<2>().0 {
                    let r = (next_u64() & 0xFF) as f32;
                    let v = (r / 127.5 - 1.0) * 0.25;
                    pair.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                }
                let mut g_off = 0usize;
                while g_off < fill_groups {
                    let take = (fill_groups - g_off).min(4096);
                    let byte_off = (g_off * g_elems * 2) as u64;
                    let byte_len = take * g_elems * 2;
                    backend.write(
                        &idx.k_groups.buf,
                        idx.k_groups.offset + byte_off,
                        &g_chunk[..byte_len],
                    )?;
                    g_off += take;
                }
            }
            match &qsa.kv {
                crate::qsa::QsaKvCache::Q8 {
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                } => {
                    let toks_total = fill_up_to as usize;
                    let kv_per_tok = (k_codes.len as usize) / (state.max_ctx as usize);
                    let sc_per_tok = (k_scales.len as usize) / (state.max_ctx as usize);
                    let mut code_chunk = vec![0u8; pattern_toks * kv_per_tok];
                    for chunk in code_chunk.chunks_mut(8) {
                        let v = (next_u64() | 0x0101_0101_0101_0101u64).to_le_bytes();
                        chunk.copy_from_slice(&v[..chunk.len()]);
                    }
                    let mut sc_chunk = vec![0u8; pattern_toks * sc_per_tok * 4];
                    let sc_bytes = (0.01f32 + 0.0005f32 * (li as f32)).to_le_bytes();
                    for f in sc_chunk.as_chunks_mut::<4>().0 {
                        f.copy_from_slice(&sc_bytes);
                    }
                    let mut t_off = 0usize;
                    while t_off < toks_total {
                        let take = (toks_total - t_off).min(pattern_toks);
                        let c_off = (t_off * kv_per_tok) as u64;
                        let c_len = take * kv_per_tok;
                        backend.write(
                            &k_codes.buf,
                            k_codes.offset + c_off,
                            &code_chunk[..c_len],
                        )?;
                        backend.write(
                            &v_codes.buf,
                            v_codes.offset + c_off,
                            &code_chunk[..c_len],
                        )?;
                        let s_off = (t_off * sc_per_tok * 4) as u64;
                        let s_len = take * sc_per_tok * 4;
                        backend.write(
                            &k_scales.buf,
                            k_scales.offset + s_off,
                            &sc_chunk[..s_len],
                        )?;
                        backend.write(
                            &v_scales.buf,
                            v_scales.offset + s_off,
                            &sc_chunk[..s_len],
                        )?;
                        t_off += take;
                    }
                }
                crate::qsa::QsaKvCache::Fp16 { k, v } => {
                    let toks_total = fill_up_to as usize;
                    let kv_per_tok = (k.len as usize) / (state.max_ctx as usize);
                    let chunk_b = fill_f16_const_bytes(pattern_toks * kv_per_tok, 0.02);
                    let mut t_off = 0usize;
                    while t_off < toks_total {
                        let take = (toks_total - t_off).min(pattern_toks);
                        let off = (t_off * kv_per_tok * 2) as u64;
                        let len = take * kv_per_tok * 2;
                        backend.write(&k.buf, k.offset + off, &chunk_b[..len])?;
                        backend.write(&v.buf, v.offset + off, &chunk_b[..len])?;
                        t_off += take;
                    }
                }
            }
        }
    }

    state.seq_len = ctx_len;
    state.rope_pos = ctx_len;
    state.has_logits = false;
    state.cached_argmax = None;
    state.cached_topk = None;
    for qsa in state.qsa_states.iter_mut().flatten() {
        let cr = qsa.indexer.compress_ratio;
        assert!(
            ctx_len.is_multiple_of(cr),
            "ctx_len={ctx_len} must be a multiple of compress_ratio={cr}"
        );
        qsa.indexer.num_complete_groups = ctx_len / cr;
        qsa.indexer.tail_len = 0;
        qsa.indexer.tail_is_3d = false;
        qsa.indexer.tail_start_pos3d = [ctx_len, ctx_len, ctx_len];
    }
    Ok(())
}
