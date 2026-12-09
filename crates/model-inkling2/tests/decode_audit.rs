//! Synthetic 48-visit real-width Inkling 2 Mini GPU timestamp & dispatch audit (Task S0).
//!
//! Constructs an in-memory real-width Inkling 2 Mini model (`H=2304, I=1152, E=128, topk=8,
//! hq=24, hkv=8, hd=128, dr=16, rel_len=1024, gate_rank=64, V=201088`, 24 layers, 48 visits)
//! by sharing synthetic GPU weight buffers across layers (< 2 GiB weights, zero real model weights).
//!
//! Measures BOTH:
//! - `SpeedV1` (`T8` attn + `T4` experts + `T8` head, `kv=f16`, `act=f16`)
//! - `N1` (`BF16` attn + `NVFP4` experts + `T8` head, `kv=f16` & `kv=f32`, `act=f32`)
//!
//!   at `M=1` and `M=8`, `ctx = 128, 4096, 196608`:
//! 1. Full 48-visit `Model::decode_with_topk` (`wall_ms`, `gpu_ms`, `encode_ms`, `submit+wake_ms`,
//!    `host_rw_ms`, dispatches, barriers, HR-NAX kernel launch counts).
//! 2. Isolated per-stage GPU timestamp breakdown (`LastBatchTiming.gpu_seconds`) summed across
//!    all 48 visits (40 sliding + 8 full; 24 un-gated + 24 message-gated).
//!
//! Run on a quiet machine with:
//! `cargo test -p model-inkling2 --release --test decode_audit -- --ignored --nocapture`

#![cfg(target_os = "macos")]

use std::sync::Arc;
use std::time::Instant;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::Tier;
use hrnax_kernels::{
    Bf16DenseLinear, HrnaxDenseLinear, HrnaxExpertBank, HrnaxKernels, HrnaxZipfHead,
    KernelOpts as HrnaxKernelOpts, MoeConvSlice, NativeExpertMat, NativeFmt, Phase as HrnaxPhase,
    RotatedInput, WaveProj,
};
use model_common::linear::Bf16Linear;
use model_common::{Cx, Linear, Phase, Router};
use model_inkling2::attend::{self, AttnIn, Geometry};
use model_inkling2::layer::{GateW, Gates, KvConvW, Layer, RMS_EPS};
use model_inkling2::moe::{Experts, Moe, ROUTER_EPS};
use model_inkling2::small;
use model_inkling2::store::Tail;
use model_inkling2::twin::TextConfig;
use model_inkling2::{Model, ModelOpts, Slot};
use ops::{Ops, PlainWeight};

const REAL_CONFIG: &str = include_str!("data/inkling2_config.json");

const D: u32 = 2304;
const INTER: u32 = 1152;
const EXPERTS: u32 = 128;
const TOPK: u32 = 8;
const HQ: u32 = 24;
const HKV: u32 = 8;
const HD: u32 = 128;
const DR: u32 = 16;
const REL_LEN: u32 = 1024;
const GATE_RANK: u32 = 64;
const VOCAB: u32 = 201_024;
const UNPADDED_VOCAB: u32 = 201_024;

type B = MetalBackend;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    let m = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[m - 1] + xs[m])
    } else {
        xs[m]
    }
}

fn fill_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = vec![0u8; n];
    for c in out.chunks_mut(8) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    out
}

fn fill_f16_const(len: usize, val: f32) -> Vec<u8> {
    let b2 = half::f16::from_f32(val).to_bits().to_le_bytes();
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&b2);
    }
    out
}

fn fill_bf16_const(len: usize, val: f32) -> Vec<u8> {
    let b2 = half::bf16::from_f32(val).to_bits().to_le_bytes();
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&b2);
    }
    out
}

fn upload_raw(b: &B, elem: Elem, len: u64, bytes: &[u8]) -> View<B> {
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Weights)
        .unwrap();
    b.write(&buf, 0, bytes).unwrap();
    View::new(buf, elem, len)
}

fn upload_f32_vec(b: &B, vals: &[f32]) -> View<B> {
    let bytes = host::encode_f32(Elem::F32, vals);
    upload_raw(b, Elem::F32, vals.len() as u64, &bytes)
}

fn make_hrnax_lin(b: &B, seed: u64, in_f: u32, out_f: u32, tier: Tier, su: View<B>) -> Linear<B> {
    let w_bytes = (u64::from(out_f) * tier.row_bytes(in_f)) as usize;
    let scale = match tier {
        Tier::T8 => 0.01 / (in_f as f32).sqrt(),
        Tier::T4 => 0.12 / (in_f as f32).sqrt(),
    };
    let w = upload_raw(b, Elem::U8, w_bytes as u64, &fill_bytes(seed, w_bytes));
    let s = upload_raw(
        b,
        Elem::F16,
        u64::from(out_f),
        &fill_f16_const(out_f as usize, scale),
    );
    Linear::Hrnax(HrnaxDenseLinear {
        w,
        s,
        su,
        in_features: in_f,
        out_features: out_f,
        tier,
    })
}

fn make_bf16_lin(b: &B, in_f: u32, out_f: u32, act: Elem) -> Linear<B> {
    let len = (u64::from(out_f) * u64::from(in_f)) as usize;
    let w_bf16 = upload_raw(b, Elem::BF16, len as u64, &fill_bf16_const(len, 0.01));
    Linear::Bf16(Bf16Linear {
        lin: Bf16DenseLinear {
            w: View {
                buf: w_bf16.buf,
                offset: 0,
                elem: Elem::U8,
                len: (len * 2) as u64,
            },
            in_features: in_f,
            out_features: out_f,
        },
        act,
    })
}

fn make_zipf_head(
    b: &B,
    seed: u64,
    in_f: u32,
    vocab_size: u32,
    t8_rows: u32,
    su: View<B>,
) -> Linear<B> {
    let t4_rows = vocab_size - t8_rows;
    let w8_bytes = (u64::from(t8_rows) * u64::from(in_f)) as usize;
    let w4_bytes = (u64::from(t4_rows) * u64::from(in_f / 2)) as usize;
    let mut perm_bytes = Vec::with_capacity(vocab_size as usize * 4);
    for v in 0..vocab_size {
        perm_bytes.extend_from_slice(&v.to_le_bytes());
    }
    Linear::Zipf(HrnaxZipfHead {
        w_t8: upload_raw(b, Elem::U8, w8_bytes as u64, &fill_bytes(seed, w8_bytes)),
        s_t8: upload_raw(
            b,
            Elem::F16,
            u64::from(t8_rows),
            &fill_f16_const(t8_rows as usize, 0.01 / (in_f as f32).sqrt()),
        ),
        w_t4: upload_raw(
            b,
            Elem::U8,
            w4_bytes as u64,
            &fill_bytes(seed + 1, w4_bytes),
        ),
        s_t4: upload_raw(
            b,
            Elem::F16,
            u64::from(t4_rows),
            &fill_f16_const(t4_rows as usize, 0.12 / (in_f as f32).sqrt()),
        ),
        su,
        vocab_perm: upload_raw(b, Elem::U32, u64::from(vocab_size), &perm_bytes),
        in_features: in_f,
        vocab_size,
        t8_rows,
        t4_rows,
        tail_codec: hrnax_format::BaseExpertCodec::T4,
    })
}

fn clone_linear(lin: &Linear<B>) -> Linear<B> {
    match lin {
        Linear::Hrnax(h) => Linear::Hrnax(HrnaxDenseLinear {
            w: h.w.clone(),
            s: h.s.clone(),
            su: h.su.clone(),
            in_features: h.in_features,
            out_features: h.out_features,
            tier: h.tier,
        }),
        Linear::Zipf(z) => Linear::Zipf(HrnaxZipfHead {
            w_t8: z.w_t8.clone(),
            s_t8: z.s_t8.clone(),
            w_t4: z.w_t4.clone(),
            s_t4: z.s_t4.clone(),
            su: z.su.clone(),
            vocab_perm: z.vocab_perm.clone(),
            in_features: z.in_features,
            vocab_size: z.vocab_size,
            t8_rows: z.t8_rows,
            t4_rows: z.t4_rows,
            tail_codec: z.tail_codec,
        }),
        Linear::Bf16(b) => Linear::Bf16(Bf16Linear {
            lin: Bf16DenseLinear {
                w: b.lin.w.clone(),
                in_features: b.lin.in_features,
                out_features: b.lin.out_features,
            },
            act: b.act,
        }),
        Linear::Plain(p) => Linear::Plain(clone_plain(p)),
    }
}

fn clone_plain(p: &PlainWeight<B>) -> PlainWeight<B> {
    PlainWeight {
        w: p.w.clone(),
        groups: p.groups,
        out_features: p.out_features,
        in_features: p.in_features,
    }
}

fn clone_gate_w(g: &GateW<B>) -> GateW<B> {
    GateW {
        down: clone_plain(&g.down),
        forget: clone_plain(&g.forget),
        gain: clone_plain(&g.gain),
    }
}

fn clone_gates(g: &Gates<B>) -> Gates<B> {
    Gates {
        qkv: clone_gate_w(&g.qkv),
        mlp: clone_gate_w(&g.mlp),
        q_qkv: g.q_qkv.clone(),
        q_mlp: g.q_mlp.clone(),
        q_all: g.q_all.clone(),
    }
}

fn clone_conv(c: &KvConvW<B>) -> KvConvW<B> {
    match c {
        KvConvW::Static { k, v } => KvConvW::Static {
            k: k.clone(),
            v: v.clone(),
        },
        KvConvW::Dynamic {
            k_w,
            v_w,
            k_proj,
            v_proj,
        } => KvConvW::Dynamic {
            k_w: k_w.clone(),
            v_w: v_w.clone(),
            k_proj: clone_plain(k_proj),
            v_proj: clone_plain(v_proj),
        },
    }
}

fn clone_experts(e: &Experts<B>) -> Experts<B> {
    match e {
        Experts::Hrnax(h) => Experts::Hrnax(HrnaxExpertBank {
            experts: h.experts,
            hidden: h.hidden,
            inter: h.inter,
            tier: h.tier,
            codec: h.codec,
            dl1_lut: h.dl1_lut.clone(),
            gate_up_w: h.gate_up_w.clone(),
            gate_up_s: h.gate_up_s.clone(),
            gate_up_su: h.gate_up_su.clone(),
            down_w: h.down_w.clone(),
            down_s: h.down_s.clone(),
            down_su: h.down_su.clone(),
        }),
        Experts::Native(n) => Experts::Native(NativeExpertBankExt::clone_bank(n)),
        Experts::Plain(_) => unreachable!(),
    }
}

struct NativeExpertBankExt;
impl NativeExpertBankExt {
    fn clone_mat(m: &NativeExpertMat<B>) -> NativeExpertMat<B> {
        NativeExpertMat {
            fmt: m.fmt,
            experts: m.experts,
            n: m.n,
            k: m.k,
            w: m.w.clone(),
            sc: m.sc.clone(),
            g: m.g.clone(),
            rexp: m.rexp.clone(),
        }
    }
    fn clone_bank(n: &hrnax_kernels::NativeExpertBank<B>) -> hrnax_kernels::NativeExpertBank<B> {
        hrnax_kernels::NativeExpertBank {
            experts: n.experts,
            hidden: n.hidden,
            inter: n.inter,
            gate_up: Self::clone_mat(&n.gate_up),
            down: Self::clone_mat(&n.down),
            gate_up_tile: n.gate_up_tile,
            down_tile: n.down_tile,
        }
    }
}

fn build_synth_model(cx: Cx<B>, opts: ModelOpts, n1: bool, v4: bool) -> Model<B> {
    let b = cx.backend();
    let cfg_val: serde_json::Value = serde_json::from_str(REAL_CONFIG).unwrap();
    let cfg = TextConfig::from_json(&cfg_val["text_config"]).unwrap();
    assert_eq!(cfg.hidden as u32, D);
    assert_eq!(cfg.inter as u32, INTER);
    assert_eq!(cfg.experts as u32, EXPERTS);
    assert_eq!(cfg.visits().len(), 48);

    let su_d = upload_raw(b, Elem::F16, u64::from(D), &fill_f16_const(D as usize, 1.0));
    let su_o = upload_raw(
        b,
        Elem::F16,
        u64::from(HQ * HD),
        &fill_f16_const((HQ * HD) as usize, 1.0),
    );
    let su_i = upload_raw(
        b,
        Elem::F16,
        u64::from(EXPERTS * INTER),
        &fill_f16_const((EXPERTS * INTER) as usize, 1.0),
    );

    let embed = upload_raw(
        b,
        Elem::BF16,
        u64::from(VOCAB) * u64::from(D),
        &fill_bf16_const((VOCAB * D) as usize, 0.01),
    );
    let ones_d = upload_raw(
        b,
        Elem::BF16,
        u64::from(D),
        &fill_bf16_const(D as usize, 1.0),
    );
    let output_query = upload_f32_vec(b, &vec![0.05f32; D as usize]);
    let head = if v4 && !n1 {
        make_zipf_head(b, 100, D, VOCAB, 16_384, su_d.clone())
    } else {
        make_hrnax_lin(b, 100, D, VOCAB, Tier::T8, su_d.clone())
    };

    let attn_lin = |seed: u64, i: u32, o: u32, tier: Tier| -> Linear<B> {
        if n1 {
            make_bf16_lin(b, i, o, opts.act)
        } else {
            make_hrnax_lin(b, seed, i, o, tier, su_d.clone())
        }
    };
    let o_lin_t8 = if n1 {
        make_bf16_lin(b, HQ * HD, D, opts.act)
    } else {
        make_hrnax_lin(b, 200, HQ * HD, D, Tier::T8, su_o.clone())
    };
    let o_lin_t4 = if v4 && !n1 {
        Some(make_hrnax_lin(b, 210, HQ * HD, D, Tier::T4, su_o.clone()))
    } else {
        None
    };
    let sink_w = upload_raw(
        b,
        Elem::BF16,
        u64::from(HQ * D),
        &fill_bf16_const((HQ * D) as usize, 0.01),
    );
    let sink = Linear::Plain(PlainWeight {
        w: sink_w,
        groups: 1,
        out_features: HQ,
        in_features: D,
    });
    let q_scale = upload_raw(
        b,
        Elem::BF16,
        u64::from(HQ * HD),
        &fill_bf16_const((HQ * HD) as usize, 1.0),
    );
    let rel_scale = upload_raw(
        b,
        Elem::BF16,
        u64::from(HQ * DR),
        &fill_bf16_const((HQ * DR) as usize, 1.0),
    );
    let relp = upload_raw(
        b,
        Elem::BF16,
        u64::from(DR * REL_LEN),
        &fill_bf16_const((DR * REL_LEN) as usize, 0.01),
    );

    let kvw = HKV * HD;
    let conv_static = KvConvW::Static {
        k: upload_raw(
            b,
            Elem::BF16,
            u64::from(kvw * 4),
            &fill_bf16_const((kvw * 4) as usize, 0.1),
        ),
        v: upload_raw(
            b,
            Elem::BF16,
            u64::from(kvw * 4),
            &fill_bf16_const((kvw * 4) as usize, 0.1),
        ),
    };
    let dyn_proj_w = upload_raw(
        b,
        Elem::BF16,
        u64::from(HKV * 4 * D),
        &fill_bf16_const((HKV * 4 * D) as usize, 0.01),
    );
    let dyn_static_w = upload_raw(
        b,
        Elem::BF16,
        u64::from(4 * kvw),
        &fill_bf16_const((4 * kvw) as usize, 0.1),
    );
    let conv_dynamic = KvConvW::Dynamic {
        k_w: dyn_static_w.clone(),
        v_w: dyn_static_w,
        k_proj: PlainWeight {
            w: dyn_proj_w.clone(),
            groups: 1,
            out_features: HKV * 4,
            in_features: D,
        },
        v_proj: PlainWeight {
            w: dyn_proj_w,
            groups: 1,
            out_features: HKV * 4,
            in_features: D,
        },
    };

    let attn_norms_1 = upload_f32_vec(b, &vec![1.0f32; D as usize]);
    let attn_norms_3 = upload_f32_vec(b, &vec![1.0f32; (3 * D) as usize]);
    let sconv_w = upload_raw(
        b,
        Elem::BF16,
        u64::from(D * 4),
        &fill_bf16_const((D * 4) as usize, 0.1),
    );
    let attn_q1 = upload_f32_vec(b, &vec![0.05f32; D as usize]);
    let attn_q3 = upload_f32_vec(b, &vec![0.05f32; (3 * D) as usize]);
    let mlp_q = upload_f32_vec(b, &vec![0.05f32; D as usize]);

    let q_all = upload_f32_vec(b, &vec![0.05f32; (4 * D) as usize]);
    let gate_down_3 = upload_raw(
        b,
        Elem::BF16,
        u64::from(3 * GATE_RANK * 2 * D),
        &fill_bf16_const((3 * GATE_RANK * 2 * D) as usize, 0.01),
    );
    let gate_fg_3 = upload_raw(
        b,
        Elem::BF16,
        u64::from(3 * D * GATE_RANK),
        &fill_bf16_const((3 * D * GATE_RANK) as usize, 0.02),
    );
    let gate_down_1 = upload_raw(
        b,
        Elem::BF16,
        u64::from(GATE_RANK * 2 * D),
        &fill_bf16_const((GATE_RANK * 2 * D) as usize, 0.01),
    );
    let gate_fg_1 = upload_raw(
        b,
        Elem::BF16,
        u64::from(D * GATE_RANK),
        &fill_bf16_const((D * GATE_RANK) as usize, 0.02),
    );
    let gates_tpl = Gates {
        qkv: GateW {
            down: PlainWeight {
                w: gate_down_3,
                groups: 3,
                out_features: GATE_RANK,
                in_features: 2 * D,
            },
            forget: PlainWeight {
                w: gate_fg_3.clone(),
                groups: 3,
                out_features: D,
                in_features: GATE_RANK,
            },
            gain: PlainWeight {
                w: gate_fg_3,
                groups: 3,
                out_features: D,
                in_features: GATE_RANK,
            },
        },
        mlp: GateW {
            down: PlainWeight {
                w: gate_down_1,
                groups: 1,
                out_features: GATE_RANK,
                in_features: 2 * D,
            },
            forget: PlainWeight {
                w: gate_fg_1.clone(),
                groups: 1,
                out_features: D,
                in_features: GATE_RANK,
            },
            gain: PlainWeight {
                w: gate_fg_1,
                groups: 1,
                out_features: D,
                in_features: GATE_RANK,
            },
        },
        q_qkv: q_all.slice(0, u64::from(3 * D)),
        q_mlp: q_all.slice(u64::from(3 * D), u64::from(D)),
        q_all,
    };

    let router_w = upload_raw(
        b,
        Elem::BF16,
        u64::from(EXPERTS * D),
        &fill_bf16_const((EXPERTS * D) as usize, 0.01),
    );
    // Monotonic bias so every token deterministically picks experts 0..8? Wait: realistic Zipf vs spread!
    // Give small varied bias so different rows pick slightly varied experts without NaN.
    let router_bias_vec: Vec<f32> = (0..EXPERTS).map(|e| -(e as f32) * 0.001).collect();
    let router_bias = upload_f32_vec(b, &router_bias_vec);

    let experts_tpl = if n1 {
        let gu_w_bytes = (u64::from(EXPERTS) * 2 * u64::from(INTER) * u64::from(D) / 2) as usize;
        let gu_s_bytes = (u64::from(EXPERTS) * 2 * u64::from(INTER) * u64::from(D) / 16) as usize;
        let dn_w_bytes = (u64::from(EXPERTS) * u64::from(D) * u64::from(INTER) / 2) as usize;
        let dn_s_bytes = (u64::from(EXPERTS) * u64::from(D) * u64::from(INTER) / 16) as usize;
        // Valid E4M3 scales (0x38 = 1.0)
        let gu_sc = vec![0x38u8; gu_s_bytes];
        let dn_sc = vec![0x38u8; dn_s_bytes];
        let g_vec = upload_f32_vec(b, &vec![0.02f32; EXPERTS as usize]);
        Experts::Native(hrnax_kernels::NativeExpertBank {
            experts: EXPERTS,
            hidden: D,
            inter: INTER,
            gate_up: NativeExpertMat {
                fmt: NativeFmt::NvFp4,
                experts: EXPERTS,
                n: 2 * INTER,
                k: D,
                w: upload_raw(b, Elem::U8, gu_w_bytes as u64, &fill_bytes(301, gu_w_bytes)),
                sc: upload_raw(b, Elem::U8, gu_s_bytes as u64, &gu_sc),
                g: Some(g_vec.clone()),
                rexp: None,
            },
            down: NativeExpertMat {
                fmt: NativeFmt::NvFp4,
                experts: EXPERTS,
                n: D,
                k: INTER,
                w: upload_raw(b, Elem::U8, dn_w_bytes as u64, &fill_bytes(302, dn_w_bytes)),
                sc: upload_raw(b, Elem::U8, dn_s_bytes as u64, &dn_sc),
                g: Some(g_vec),
                rexp: None,
            },
            gate_up_tile: Elem::F16,
            down_tile: Elem::F16,
        })
    } else {
        let gu_rows = (u64::from(EXPERTS) * 2 * u64::from(INTER)) as usize;
        let gu_w_bytes = (gu_rows as u64 * Tier::T4.row_bytes(D)) as usize;
        let dn_rows = (u64::from(EXPERTS) * u64::from(D)) as usize;
        let dn_w_bytes = (dn_rows as u64 * Tier::T4.row_bytes(INTER)) as usize;
        Experts::Hrnax(HrnaxExpertBank {
            experts: EXPERTS,
            hidden: D,
            inter: INTER,
            tier: Tier::T4,
            codec: hrnax_format::BaseExpertCodec::T4,
            dl1_lut: None,
            gate_up_w: upload_raw(b, Elem::U8, gu_w_bytes as u64, &fill_bytes(401, gu_w_bytes)),
            gate_up_s: upload_raw(
                b,
                Elem::F16,
                gu_rows as u64,
                &fill_f16_const(gu_rows, 0.12 / (D as f32).sqrt()),
            ),
            gate_up_su: su_d.clone(),
            down_w: upload_raw(b, Elem::U8, dn_w_bytes as u64, &fill_bytes(402, dn_w_bytes)),
            down_s: upload_raw(
                b,
                Elem::F16,
                dn_rows as u64,
                &fill_f16_const(dn_rows, 0.12 / (INTER as f32).sqrt()),
            ),
            down_su: su_i,
        })
    };

    let q_t8 = attn_lin(201, D, HQ * HD, Tier::T8);
    let k_t8 = attn_lin(202, D, kvw, Tier::T8);
    let v_t8 = attn_lin(203, D, kvw, Tier::T8);
    let r_t8 = attn_lin(204, D, HQ * DR, Tier::T8);
    let gate_t8 = attn_lin(205, D, HQ * HD, Tier::T8);

    let t4_tpl = (v4 && !n1).then(|| {
        (
            attn_lin(211, D, HQ * HD, Tier::T4),
            attn_lin(212, D, kvw, Tier::T4),
            attn_lin(213, D, kvw, Tier::T4),
            attn_lin(214, D, HQ * DR, Tier::T4),
            attn_lin(215, D, HQ * HD, Tier::T4),
        )
    });

    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let sliding = cfg.sliding(l);
        let geo = Geometry::inkling2_mini(sliding);
        let looped = cfg.in_core(l);
        let use_t4 = v4 && !n1 && l >= 18;
        let (ql, kl, vl, rl, gatel, ol) = match (&t4_tpl, &o_lin_t4, use_t4) {
            (Some((qt4, kt4, vt4, rt4, gt4)), Some(ot4), true) => (qt4, kt4, vt4, rt4, gt4, ot4),
            _ => (&q_t8, &k_t8, &v_t8, &r_t8, &gate_t8, &o_lin_t8),
        };
        layers.push(Layer {
            index: l,
            sliding,
            boundary: l.is_multiple_of(cfg.block),
            geo,
            d: D,
            kv_width: kvw,
            conv_k: cfg.conv_k as u32,
            eps: cfg.eps as f32,
            qk_clip: cfg.qk_clip as f32,
            rel_clip: cfg.rel_clip as f32,
            q: clone_linear(ql),
            k: clone_linear(kl),
            v: clone_linear(vl),
            r: clone_linear(rl),
            o: clone_linear(ol),
            gate: clone_linear(gatel),
            sink: clone_linear(&sink),
            q_scale: q_scale.clone(),
            rel_scale: rel_scale.clone(),
            relp: relp.clone(),
            conv: if sliding {
                clone_conv(&conv_static)
            } else {
                clone_conv(&conv_dynamic)
            },
            attn_norms: if sliding {
                attn_norms_1.clone()
            } else {
                attn_norms_3.clone()
            },
            attn_sconv: sconv_w.clone(),
            mlp_sconv: sconv_w.clone(),
            mlp_norm: ones_d.clone(),
            moe: Moe {
                router: Router {
                    w: router_w.clone(),
                    bias: router_bias.clone(),
                    experts: EXPERTS,
                    hidden: D,
                    top: TOPK,
                    factor: cfg.route_scale as f32,
                    norm: true,
                    eps: ROUTER_EPS,
                },
                experts: clone_experts(&experts_tpl),
                hidden: D,
                inter: INTER,
                top: TOPK,
                gate_cap: cfg.gate_cap as f32,
                up_cap: cfg.up_cap as f32,
            },
            native_act: opts.act,
            attn_q: if l == 0 {
                None
            } else if sliding {
                Some(attn_q1.clone())
            } else {
                Some(attn_q3.clone())
            },
            attn_q3: (looped && sliding).then(|| attn_q3.clone()),
            mlp_q: mlp_q.clone(),
            gates: looped.then(|| clone_gates(&gates_tpl)),
        });
    }

    let visits = model_inkling2::looprun::schedule(&cfg);
    let kit = model_inkling2::gpu::Kit::with_mk(Arc::clone(&cx.ops), Arc::clone(&cx.mk));
    Model {
        cfg,
        cx,
        kit,
        opts,
        embed,
        embed_norm: ones_d.clone(),
        norm: ones_d,
        head,
        head_out: VOCAB,
        output_query,
        layers,
        visits,
    }
}

fn advance_store_synth(model: &Model<B>, slot: &mut Slot<B>, mut target_len: u32) {
    let b = model.cx.backend();
    while target_len > 0 {
        let chunk = target_len.min(2048);
        slot.store.begin_prefill(chunk).unwrap();
        let mut empty = b.begin();
        slot.store.commit(&model.kit, &mut empty, chunk).unwrap();
        drop(empty);
        target_len -= chunk;
    }
}

fn time_full_48visit_case(
    model: &Model<B>,
    label: &str,
    ctx_len: u32,
    step_m: usize,
    iters: usize,
) {
    let bk = model.cx.backend();
    let hrnax = model.cx.hrnax().unwrap();
    let mut slot = model
        .new_slot(ctx_len + (iters as u32 + 16) * step_m as u32 + 64)
        .unwrap();
    // Run 1 real 2-token prefill to populate valid tails/norms, then fast-advance KV length.
    model
        .prefill(
            &mut slot,
            &model_inkling2::Input::text(&[11, 22]),
            model_inkling2::Logits::None,
            None,
        )
        .unwrap();
    if ctx_len > 2 {
        advance_store_synth(model, &mut slot, ctx_len - 2);
    }

    let step_toks: Vec<u32> = (0..step_m).map(|i| (100 + i) as u32).collect();
    for _ in 0..5 {
        let _ = model.decode_with_topk(&mut slot, &step_toks).unwrap();
    }
    let _ = hrnax.take_launches();

    let mut wall_ms = Vec::with_capacity(iters);
    let mut enc_ms = Vec::with_capacity(iters);
    let mut c2w_ms = Vec::with_capacity(iters);
    let mut gpu_ms = Vec::with_capacity(iters);
    let mut gap_ms = Vec::with_capacity(iters);
    let mut sub_ms = Vec::with_capacity(iters);
    let mut host_io_ms = Vec::with_capacity(iters);
    let mut last_t = gpu_rt::LastBatchTiming::default();

    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = model.decode_with_topk(&mut slot, &step_toks).unwrap();
        let w = t0.elapsed().as_secs_f64() * 1e3;
        let t = bk.last_batch_timing();
        last_t = t;
        let e = t.encode_seconds * 1e3;
        let c2w = t.commit_to_wait_seconds * 1e3;
        let g = t.gpu_seconds * 1e3;
        wall_ms.push(w);
        enc_ms.push(e);
        c2w_ms.push(c2w);
        gpu_ms.push(g);
        gap_ms.push(w - g);
        sub_ms.push(c2w - g);
        host_io_ms.push(w - e - c2w);
    }
    let launches = hrnax.take_launches();
    let hrnax_cnt: u64 = launches.values().sum::<u64>() / iters as u64;

    println!(
        "\n--- {label} (ctx={ctx_len}, M={step_m}, kv={:?}, act={:?}) ---",
        model.opts.kv, model.opts.act
    );
    let med_enc = median(enc_ms);
    println!(
        "  dispatches={} (hrnax={}, other={}) | barriers={} | wall={:6.3} ms | gpu={:6.3} ms | gap={:5.3} ms (enc={:5.3} ms [{:.2} us/disp], sub+wake={:5.3} ms, host_io={:5.3} ms)",
        last_t.dispatches,
        hrnax_cnt,
        u64::from(last_t.dispatches).saturating_sub(hrnax_cnt),
        last_t.barriers,
        median(wall_ms),
        median(gpu_ms),
        median(gap_ms),
        med_enc,
        med_enc * 1e3 / f64::from(last_t.dispatches.max(1)),
        median(sub_ms),
        median(host_io_ms),
    );
    let _ = c2w_ms;
    let mut items: Vec<(&str, u64)> = launches
        .iter()
        .map(|(&k, &v)| (k, v / iters as u64))
        .collect();
    items.sort_by_key(|a| std::cmp::Reverse(a.1));
    println!("  hrnax launches/step: {items:?}");
}

fn time_gpu_us<F>(bk: &B, warmup: usize, iters: usize, mut f: F) -> (f64, u32, u32)
where
    F: FnMut(&mut <B as Backend>::Batch),
{
    for _ in 0..warmup {
        let mut batch = bk.begin();
        f(&mut batch);
        bk.wait(bk.commit(batch)).unwrap();
    }
    let mut us = Vec::with_capacity(iters);
    let mut dispatches = 0;
    let mut barriers = 0;
    for _ in 0..iters {
        let mut batch = bk.begin();
        f(&mut batch);
        bk.wait(bk.commit(batch)).unwrap();
        let t = bk.last_batch_timing();
        us.push(t.gpu_seconds * 1e6);
        dispatches = t.dispatches;
        barriers = t.barriers;
    }
    (median(us), dispatches, barriers)
}

fn stage_breakdown(model: &Model<B>, label: &str, ctx_len: u32, m: u32, iters: usize) {
    let cx = &model.cx;
    let bk = cx.backend();
    let ops = &cx.ops;
    let kit = &model.kit;
    let scale = (1.0 / f64::from(D).sqrt()) as f32;
    let n1 = model.layers[6].q.is_bf16();

    let mut slot = model.new_slot(ctx_len + m + 32).unwrap();
    model
        .prefill(
            &mut slot,
            &model_inkling2::Input::text(&[11, 22]),
            model_inkling2::Logits::None,
            None,
        )
        .unwrap();
    if ctx_len > 2 {
        advance_store_synth(model, &mut slot, ctx_len - 2);
    }
    let pos0 = slot.store.begin_step(m).unwrap();

    let mk = |elem: Elem, len: u64| -> View<B> {
        let buf = bk
            .alloc((len * elem.size() as u64).max(4), BufKind::Scratch)
            .unwrap();
        View::new(buf, elem, len)
    };
    let un = u64::from(m);
    let nd = un * u64::from(D);
    let idv = upload_raw(bk, Elem::U32, un, &vec![0u8; (un * 4) as usize]);
    let x_f32 = mk(Elem::F32, nd);
    let stack = mk(Elem::F32, 4 * nd);
    let part = mk(Elem::F32, nd);
    let q_all_views: Vec<&View<B>> = (6..18)
        .map(|l| &model.layers[l].gates.as_ref().unwrap().q_all)
        .collect();
    let m3_all = mk(Elem::F32, 12 * 3 * nd);
    let mm_all = mk(Elem::F32, 12 * nd);

    let (t_embed, d_emb, _) = time_gpu_us(bk, 3, iters, |batch| {
        small::embed_rms_norm(
            kit,
            batch,
            &model.embed,
            VOCAB,
            &idv,
            &model.embed_norm,
            m,
            D,
            RMS_EPS,
            &x_f32,
        )
        .unwrap();
    });
    let (t_pass_msg, d_pm, _) = time_gpu_us(bk, 3, iters, |batch| {
        small::pass_messages(
            kit,
            batch,
            &stack,
            2,
            &part,
            &q_all_views,
            m,
            D,
            scale,
            RMS_EPS,
            &m3_all,
            &mm_all,
        )
        .unwrap();
    });

    // Stage 1 (no-msg sliding, no-msg full, msg sliding, msg full)
    let ls = &model.layers[6]; // sliding + gates
    let lf = &model.layers[11]; // full + gates
    let qkv_1 = mk(Elem::F32, nd);
    let qkv_3 = mk(Elem::F32, 3 * nd);
    let xr_3 = mk(Elem::F16, 3 * nd);
    let cr_3 = mk(Elem::F32, 3 * un);
    let (s1_nomsg_s, s1_nomsg_f, s1_msg_s, s1_msg_f) = if !n1 {
        let (Linear::Hrnax(hq_s), Linear::Hrnax(hq_f)) = (&ls.q, &lf.q) else {
            unreachable!()
        };
        let (a, _, _) = time_gpu_us(bk, 3, iters, |batch| {
            small::depth_rms_hfull(
                kit,
                batch,
                &stack,
                2,
                &x_f32,
                RMS_EPS,
                None,
                m,
                D,
                ls.attn_q.as_ref().unwrap(),
                1,
                scale,
                &ls.attn_norms,
                ls.eps,
                [&hq_s.su, &hq_s.su, &hq_s.su],
                &qkv_1,
                &xr_3.slice(0, nd),
                &cr_3.slice(0, un),
            )
            .unwrap();
        });
        let (b, _, _) = time_gpu_us(bk, 3, iters, |batch| {
            small::depth_rms_hfull(
                kit,
                batch,
                &stack,
                2,
                &x_f32,
                RMS_EPS,
                None,
                m,
                D,
                lf.attn_q.as_ref().unwrap(),
                3,
                scale,
                &lf.attn_norms,
                lf.eps,
                [&hq_f.su, &hq_f.su, &hq_f.su],
                &qkv_3,
                &xr_3,
                &cr_3,
            )
            .unwrap();
        });
        let ain3 = mk(Elem::F32, 3 * nd);
        let m3 = mk(Elem::F32, 3 * nd);
        let dd3 = mk(Elem::F32, 3 * un * u64::from(GATE_RANK));
        let gated3 = mk(Elem::F32, 3 * nd);
        let gw = &ls.gates.as_ref().unwrap().qkv;
        let (c, _, _) = time_gpu_us(bk, 3, iters, |batch| {
            small::depth_rms_norm(
                kit,
                batch,
                &stack,
                2,
                &x_f32,
                true,
                RMS_EPS,
                None,
                m,
                D,
                ls.attn_q3.as_ref().unwrap(),
                3,
                scale,
                None,
                &ain3,
                None,
            )
            .unwrap();
            small::msg_gate_down(
                kit, batch, &ain3, &m3, &gw.down.w, m, 3, D, GATE_RANK, RMS_EPS, &dd3,
            )
            .unwrap();
            small::msg_gate_apply(
                kit,
                batch,
                &dd3,
                &gw.forget.w,
                &gw.gain.w,
                &ain3,
                &m3,
                m,
                3,
                D,
                GATE_RANK,
                &gated3,
            )
            .unwrap();
            small::norm_hfull(
                kit,
                batch,
                &gated3,
                &ls.attn_norms,
                [&hq_s.su, &hq_s.su, &hq_s.su],
                m,
                D,
                3,
                RMS_EPS,
                ls.eps,
                None,
                &qkv_3,
                &xr_3,
                &cr_3,
            )
            .unwrap();
        });
        let (d, _, _) = time_gpu_us(bk, 3, iters, |batch| {
            small::depth_rms_norm(
                kit,
                batch,
                &stack,
                2,
                &x_f32,
                true,
                RMS_EPS,
                None,
                m,
                D,
                lf.attn_q.as_ref().unwrap(),
                3,
                scale,
                None,
                &ain3,
                None,
            )
            .unwrap();
            small::msg_gate_down(
                kit, batch, &ain3, &m3, &gw.down.w, m, 3, D, GATE_RANK, RMS_EPS, &dd3,
            )
            .unwrap();
            small::msg_gate_apply(
                kit,
                batch,
                &dd3,
                &gw.forget.w,
                &gw.gain.w,
                &ain3,
                &m3,
                m,
                3,
                D,
                GATE_RANK,
                &gated3,
            )
            .unwrap();
            small::norm_hfull(
                kit,
                batch,
                &gated3,
                &lf.attn_norms,
                [&hq_f.su, &hq_f.su, &hq_f.su],
                m,
                D,
                3,
                RMS_EPS,
                lf.eps,
                None,
                &qkv_3,
                &xr_3,
                &cr_3,
            )
            .unwrap();
        });
        (a, b, c, d)
    } else {
        let ain3 = mk(Elem::F32, 3 * nd);
        let m3 = mk(Elem::F32, 3 * nd);
        let dd3 = mk(Elem::F32, 3 * un * u64::from(GATE_RANK));
        let gated3 = mk(Elem::F32, 3 * nd);
        let gw = &ls.gates.as_ref().unwrap().qkv;
        let (a, _, _) = time_gpu_us(bk, 3, iters, |batch| {
            small::depth_rms_norm(
                kit,
                batch,
                &stack,
                2,
                &x_f32,
                true,
                RMS_EPS,
                None,
                m,
                D,
                ls.attn_q.as_ref().unwrap(),
                1,
                scale,
                Some((&ls.attn_norms, ls.eps)),
                &qkv_1,
                None,
            )
            .unwrap();
        });
        let (b, _, _) = time_gpu_us(bk, 3, iters, |batch| {
            small::depth_rms_norm(
                kit,
                batch,
                &stack,
                2,
                &x_f32,
                true,
                RMS_EPS,
                None,
                m,
                D,
                lf.attn_q.as_ref().unwrap(),
                3,
                scale,
                Some((&lf.attn_norms, lf.eps)),
                &qkv_3,
                None,
            )
            .unwrap();
        });
        let (c, _, _) = time_gpu_us(bk, 3, iters, |batch| {
            small::depth_rms_norm(
                kit,
                batch,
                &stack,
                2,
                &x_f32,
                true,
                RMS_EPS,
                None,
                m,
                D,
                ls.attn_q3.as_ref().unwrap(),
                3,
                scale,
                None,
                &ain3,
                None,
            )
            .unwrap();
            small::msg_gate_down(
                kit, batch, &ain3, &m3, &gw.down.w, m, 3, D, GATE_RANK, RMS_EPS, &dd3,
            )
            .unwrap();
            small::msg_gate_apply(
                kit,
                batch,
                &dd3,
                &gw.forget.w,
                &gw.gain.w,
                &ain3,
                &m3,
                m,
                3,
                D,
                GATE_RANK,
                &gated3,
            )
            .unwrap();
            ops.rms_norm(
                batch,
                &gated3,
                m * 3,
                D,
                Some(&ls.attn_norms),
                ls.eps,
                &qkv_3,
            )
            .unwrap();
        });
        let (d, _, _) = time_gpu_us(bk, 3, iters, |batch| {
            small::depth_rms_norm(
                kit,
                batch,
                &stack,
                2,
                &x_f32,
                true,
                RMS_EPS,
                None,
                m,
                D,
                lf.attn_q.as_ref().unwrap(),
                3,
                scale,
                None,
                &ain3,
                None,
            )
            .unwrap();
            small::msg_gate_down(
                kit, batch, &ain3, &m3, &gw.down.w, m, 3, D, GATE_RANK, RMS_EPS, &dd3,
            )
            .unwrap();
            small::msg_gate_apply(
                kit,
                batch,
                &dd3,
                &gw.forget.w,
                &gw.gain.w,
                &ain3,
                &m3,
                m,
                3,
                D,
                GATE_RANK,
                &gated3,
            )
            .unwrap();
            ops.rms_norm(
                batch,
                &gated3,
                m * 3,
                D,
                Some(&ls.attn_norms),
                lf.eps,
                &qkv_3,
            )
            .unwrap();
        });
        (a, b, c, d)
    };

    // Stage 2: Attn projections
    let qp = mk(Elem::F32, un * u64::from(HQ * HD));
    let rp = mk(Elem::F32, un * u64::from(HQ * DR));
    let gt = mk(Elem::F32, un * u64::from(HQ * HD));
    let kp = mk(Elem::F32, un * u64::from(HKV * HD));
    let vp = mk(Elem::F32, un * u64::from(HKV * HD));
    let sink = mk(Elem::F32, un * u64::from(HQ));
    let kt = mk(Elem::F32, un * u64::from(HKV * 4));
    let vt = mk(Elem::F32, un * u64::from(HKV * 4));
    let (t_attn_proj_s, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        if !n1 {
            let (
                Linear::Hrnax(lq),
                Linear::Hrnax(lr),
                Linear::Hrnax(lg),
                Linear::Hrnax(lk),
                Linear::Hrnax(lv),
            ) = (&ls.q, &ls.r, &ls.gate, &ls.k, &ls.v)
            else {
                unreachable!()
            };
            let r0 = RotatedInput {
                x_rot: &xr_3.slice(0, nd),
                c: &cr_3.slice(0, un),
            };
            let r1 = RotatedInput {
                x_rot: &xr_3.slice(nd, nd),
                c: &cr_3.slice(un, un),
            };
            let r2 = RotatedInput {
                x_rot: &xr_3.slice(2 * nd, nd),
                c: &cr_3.slice(2 * un, un),
            };
            cx.hrnax()
                .unwrap()
                .project_wave_prerotated(
                    batch,
                    &[
                        WaveProj {
                            lin: lq,
                            rot: r0,
                            out: &qp,
                        },
                        WaveProj {
                            lin: lr,
                            rot: r0,
                            out: &rp,
                        },
                        WaveProj {
                            lin: lg,
                            rot: r0,
                            out: &gt,
                        },
                        WaveProj {
                            lin: lk,
                            rot: r1,
                            out: &kp,
                        },
                        WaveProj {
                            lin: lv,
                            rot: r2,
                            out: &vp,
                        },
                    ],
                    m,
                    HrnaxPhase::Decode,
                )
                .unwrap();
            ls.sink
                .apply(cx, batch, &qkv_1, m, Phase::Decode, &sink)
                .unwrap();
        } else {
            Linear::apply_wave(
                cx,
                batch,
                &[
                    (&ls.q, &qkv_1, &qp),
                    (&ls.r, &qkv_1, &rp),
                    (&ls.gate, &qkv_1, &gt),
                    (&ls.k, &qkv_1, &kp),
                    (&ls.v, &qkv_1, &vp),
                    (&ls.sink, &qkv_1, &sink),
                ],
                m,
                Phase::Decode,
            )
            .unwrap();
        }
    });
    let (t_attn_proj_f, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        if let KvConvW::Dynamic { k_proj, v_proj, .. } = &lf.conv {
            if !n1 {
                ops.matmul(batch, k_proj, &qkv_1, m, &kt).unwrap();
                ops.matmul(batch, v_proj, &qkv_1, m, &vt).unwrap();
                let (
                    Linear::Hrnax(lq),
                    Linear::Hrnax(lr),
                    Linear::Hrnax(lg),
                    Linear::Hrnax(lk),
                    Linear::Hrnax(lv),
                ) = (&lf.q, &lf.r, &lf.gate, &lf.k, &lf.v)
                else {
                    unreachable!()
                };
                let r0 = RotatedInput {
                    x_rot: &xr_3.slice(0, nd),
                    c: &cr_3.slice(0, un),
                };
                let r1 = RotatedInput {
                    x_rot: &xr_3.slice(nd, nd),
                    c: &cr_3.slice(un, un),
                };
                let r2 = RotatedInput {
                    x_rot: &xr_3.slice(2 * nd, nd),
                    c: &cr_3.slice(2 * un, un),
                };
                cx.hrnax()
                    .unwrap()
                    .project_wave_prerotated(
                        batch,
                        &[
                            WaveProj {
                                lin: lq,
                                rot: r0,
                                out: &qp,
                            },
                            WaveProj {
                                lin: lr,
                                rot: r0,
                                out: &rp,
                            },
                            WaveProj {
                                lin: lg,
                                rot: r0,
                                out: &gt,
                            },
                            WaveProj {
                                lin: lk,
                                rot: r1,
                                out: &kp,
                            },
                            WaveProj {
                                lin: lv,
                                rot: r2,
                                out: &vp,
                            },
                        ],
                        m,
                        HrnaxPhase::Decode,
                    )
                    .unwrap();
                lf.sink
                    .apply(cx, batch, &qkv_1, m, Phase::Decode, &sink)
                    .unwrap();
            } else {
                let kl = Linear::Plain(clone_plain(k_proj));
                let vl = Linear::Plain(clone_plain(v_proj));
                Linear::apply_wave(
                    cx,
                    batch,
                    &[
                        (&lf.q, &qkv_1, &qp),
                        (&lf.r, &qkv_1, &rp),
                        (&lf.gate, &qkv_1, &gt),
                        (&lf.k, &qkv_1, &kp),
                        (&lf.v, &qkv_1, &vp),
                        (&lf.sink, &qkv_1, &sink),
                        (&kl, &qkv_1, &kt),
                        (&vl, &qkv_1, &vt),
                    ],
                    m,
                    Phase::Decode,
                )
                .unwrap();
            }
        }
    });

    // Stage 3a: qr_clip + conv_put
    let tau = mk(Elem::F32, un);
    let (t_kvput_s, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        small::qr_clip(
            kit,
            batch,
            &qp,
            &rp,
            &ls.q_scale,
            &ls.rel_scale,
            None,
            m,
            HQ,
            HD,
            DR,
            ls.qk_clip,
            ls.rel_clip,
        )
        .unwrap();
        let KvConvW::Static { k, v } = &ls.conv else {
            unreachable!()
        };
        slot.store
            .conv_put_tree(
                kit, batch, 0, &kp, &vp, k, v, None, None, HKV, HD, ls.qk_clip, ls.eps,
            )
            .unwrap();
    });
    let (t_kvput_f, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        small::qr_clip(
            kit,
            batch,
            &qp,
            &rp,
            &lf.q_scale,
            &lf.rel_scale,
            Some(&tau),
            m,
            HQ,
            HD,
            DR,
            lf.qk_clip,
            lf.rel_clip,
        )
        .unwrap();
        let KvConvW::Dynamic { k_w, v_w, .. } = &lf.conv else {
            unreachable!()
        };
        slot.store
            .conv_put_tree(
                kit,
                batch,
                5,
                &kp,
                &vp,
                k_w,
                v_w,
                Some((&kt, &vt)),
                None,
                HKV,
                HD,
                lf.qk_clip,
                lf.eps,
            )
            .unwrap();
    });

    // Stage 3b: attention
    let o_rot = mk(Elem::F16, un * u64::from(HQ * HD));
    let o_c = mk(Elem::F32, un);
    let o_f32 = mk(Elem::F32, un * u64::from(HQ * HD));
    let src_s = slot.store.src(0).unwrap();
    let src_f = slot.store.src(5).unwrap();
    let inp_s = AttnIn {
        q: &qp,
        r: &rp,
        relp: &ls.relp,
        sink: &sink,
        gate: Some(&gt),
    };
    let inp_f = AttnIn {
        q: &qp,
        r: &rp,
        relp: &lf.relp,
        sink: &sink,
        gate: Some(&gt),
    };
    let (t_attn_s, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        if let Linear::Hrnax(ho) = &ls.o {
            if attend::can_combine_hfull(&ls.geo, pos0, m, None) {
                attend::decode_with_hfull(
                    kit, batch, &ls.geo, &src_s, &inp_s, pos0, m, None, &ho.su, &o_rot, &o_c,
                )
                .unwrap();
            } else {
                attend::decode(kit, batch, &ls.geo, &src_s, &inp_s, pos0, m, &o_f32).unwrap();
                cx.hrnax()
                    .unwrap()
                    .hfull_only(batch, &o_f32, &ho.su, m, HQ * HD, &o_rot, &o_c)
                    .unwrap();
            }
        } else {
            attend::decode(kit, batch, &ls.geo, &src_s, &inp_s, pos0, m, &o_f32).unwrap();
        }
    });
    let (t_attn_f, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        if let Linear::Hrnax(ho) = &lf.o {
            if attend::can_combine_hfull(&lf.geo, pos0, m, None) {
                attend::decode_with_hfull(
                    kit, batch, &lf.geo, &src_f, &inp_f, pos0, m, None, &ho.su, &o_rot, &o_c,
                )
                .unwrap();
            } else {
                attend::decode(kit, batch, &lf.geo, &src_f, &inp_f, pos0, m, &o_f32).unwrap();
                cx.hrnax()
                    .unwrap()
                    .hfull_only(batch, &o_f32, &ho.su, m, HQ * HD, &o_rot, &o_c)
                    .unwrap();
            }
        } else {
            attend::decode(kit, batch, &lf.geo, &src_f, &inp_f, pos0, m, &o_f32).unwrap();
        }
    });

    // Stage 3c: o_proj
    let a_out = mk(Elem::F32, nd);
    let (t_oproj, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        if let Linear::Hrnax(ho) = &ls.o {
            cx.hrnax()
                .unwrap()
                .project_prerotated(
                    batch,
                    ho,
                    RotatedInput {
                        x_rot: &o_rot,
                        c: &o_c,
                    },
                    m,
                    HrnaxPhase::Decode,
                    &a_out,
                )
                .unwrap();
        } else {
            ls.o.apply(cx, batch, &o_f32, m, Phase::Decode, &a_out)
                .unwrap();
        }
    });

    // Stage 4: post-attn sconv + depth_rms (+ msg_gate_mlp + norm on looped passes)
    let r_out = mk(Elem::F32, nd);
    let hn = mk(Elem::F32, nd);
    let moe_xr = mk(Elem::F16, nd);
    let moe_c = mk(Elem::F32, un);
    let (tail_v, pend_opt, _) = slot.store.prepare_fused_conv(6, Tail::AttnOut).unwrap();
    let (t_s4_nomsg, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        let su_arg = ls.moe.hrnax_gate_up_su().map(|su| (su, &moe_xr, &moe_c));
        small::attn_sconv_depth_rms(
            kit,
            batch,
            &tail_v,
            &a_out,
            &ls.attn_sconv,
            Some(&x_f32),
            None,
            pend_opt.as_ref(),
            &stack,
            2,
            m,
            m,
            0,
            D,
            ls.conv_k,
            &ls.mlp_q,
            scale,
            RMS_EPS,
            Some((&ls.mlp_norm, ls.eps)),
            su_arg,
            None,
            &r_out,
            &hn,
        )
        .unwrap();
    });
    let h_msg = mk(Elem::F32, nd);
    let mm = mk(Elem::F32, nd);
    let dd1 = mk(Elem::F32, un * u64::from(GATE_RANK));
    let gated1 = mk(Elem::F32, nd);
    let gw_mlp = &ls.gates.as_ref().unwrap().mlp;
    let (t_s4_msg, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        small::attn_sconv_depth_rms(
            kit,
            batch,
            &tail_v,
            &a_out,
            &ls.attn_sconv,
            Some(&x_f32),
            None,
            pend_opt.as_ref(),
            &stack,
            2,
            m,
            m,
            0,
            D,
            ls.conv_k,
            &ls.mlp_q,
            scale,
            RMS_EPS,
            None,
            None,
            None,
            &r_out,
            &h_msg,
        )
        .unwrap();
        small::msg_gate_down(
            kit,
            batch,
            &h_msg,
            &mm,
            &gw_mlp.down.w,
            m,
            1,
            D,
            GATE_RANK,
            RMS_EPS,
            &dd1,
        )
        .unwrap();
        small::msg_gate_apply(
            kit,
            batch,
            &dd1,
            &gw_mlp.forget.w,
            &gw_mlp.gain.w,
            &h_msg,
            &mm,
            m,
            1,
            D,
            GATE_RANK,
            &gated1,
        )
        .unwrap();
        if let Some(su) = ls.moe.hrnax_gate_up_su() {
            small::norm_hfull(
                kit,
                batch,
                &gated1,
                &ls.mlp_norm,
                [su, su, su],
                m,
                D,
                1,
                RMS_EPS,
                ls.eps,
                None,
                &hn,
                &moe_xr,
                &moe_c,
            )
            .unwrap();
        } else {
            ops.rms_norm(batch, &gated1, m, D, Some(&ls.mlp_norm), ls.eps, &hn)
                .unwrap();
        }
    });

    // Stage 5: router + MoE + conv_resid
    let x_out = mk(Elem::F32, nd);
    let (mlp_tail, mlp_pend, _) = slot.store.prepare_fused_conv(6, Tail::MlpOut).unwrap();
    let (t_moe, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        let slice = MoeConvSlice {
            row_off: 0,
            rows: m,
            tail: &mlp_tail,
            conv_w: &ls.mlp_sconv,
            resid: &r_out,
            pending: mlp_pend.as_ref(),
            conv_src: None,
            out: &x_out,
            conv_k: ls.conv_k,
            conv_div: small::conv_div(false, ls.conv_k),
        };
        if ls.moe.is_hrnax() {
            ls.moe
                .forward_hrnax_decode_fused(
                    cx,
                    batch,
                    &hn,
                    RotatedInput {
                        x_rot: &moe_xr,
                        c: &moe_c,
                    },
                    m,
                    &[slice],
                )
                .unwrap();
        } else {
            ls.moe
                .forward_native_decode_fused(cx, batch, &hn, &hn, m, &[slice])
                .unwrap();
        }
    });

    // Final norm + head + topk
    let logits = mk(Elem::F32, un * u64::from(UNPADDED_VOCAB));
    let tk_ids = mk(Elem::U32, un * 32);
    let tk_vals = mk(Elem::F32, un * 32);
    let (t_final, _, _) = time_gpu_us(bk, 3, iters, |batch| {
        let su = match &model.head {
            Linear::Hrnax(hh) => &hh.su,
            Linear::Zipf(zh) => &zh.su,
            _ => unreachable!(),
        };
        small::depth_rms_hfull(
            kit,
            batch,
            &stack,
            4,
            &x_f32,
            RMS_EPS,
            None,
            m,
            D,
            &model.output_query,
            1,
            scale,
            &model.norm,
            model.cfg.eps as f32,
            [su, su, su],
            &hn,
            &moe_xr,
            &moe_c,
        )
        .unwrap();
        match &model.head {
            Linear::Hrnax(hh) => cx
                .hrnax()
                .unwrap()
                .project_prerotated_softcap(
                    batch,
                    hh,
                    RotatedInput {
                        x_rot: &moe_xr,
                        c: &moe_c,
                    },
                    m,
                    UNPADDED_VOCAB,
                    model.cfg.logit_cap as f32,
                    &logits,
                )
                .unwrap(),
            Linear::Zipf(zh) => cx
                .hrnax()
                .unwrap()
                .project_zipf_head_prerotated(
                    batch,
                    zh,
                    RotatedInput {
                        x_rot: &moe_xr,
                        c: &moe_c,
                    },
                    m,
                    HrnaxPhase::Decode,
                    UNPADDED_VOCAB,
                    model.cfg.logit_cap as f32,
                    &logits,
                )
                .unwrap(),
            _ => unreachable!(),
        }
        ops.topk_vocab(
            batch,
            &logits,
            m,
            UNPADDED_VOCAB,
            UNPADDED_VOCAB,
            32,
            &tk_ids,
            &tk_vals,
        )
        .unwrap();
    });
    let _ = (d_emb, d_pm);

    let sum_us = t_embed
        + 2.0 * t_pass_msg
        + 15.0 * s1_nomsg_s
        + 4.0 * s1_nomsg_f
        + 20.0 * s1_msg_s
        + 4.0 * s1_msg_f
        + 40.0 * t_attn_proj_s
        + 8.0 * t_attn_proj_f
        + 40.0 * t_kvput_s
        + 8.0 * t_kvput_f
        + 40.0 * t_attn_s
        + 8.0 * t_attn_f
        + 48.0 * t_oproj
        + 24.0 * t_s4_nomsg
        + 24.0 * t_s4_msg
        + 48.0 * t_moe
        + t_final;

    println!("\n=== Stage-by-Stage GPU Breakdown: {label} (ctx={ctx_len}, M={m}) ===");
    println!(
        "  embed_rms_norm        x1 : {:7.1} us  ({:6.2} ms)",
        t_embed,
        t_embed / 1e3
    );
    println!(
        "  pass_messages         x2 : {:7.1} us  ({:6.2} ms)",
        t_pass_msg,
        2.0 * t_pass_msg / 1e3
    );
    println!(
        "  stage1 no-msg (S/F) 15/4 : {:6.1}/{:6.1} us  ({:5.2} ms)",
        s1_nomsg_s,
        s1_nomsg_f,
        (15.0 * s1_nomsg_s + 4.0 * s1_nomsg_f) / 1e3
    );
    println!(
        "  stage1 msg    (S/F) 20/4 : {:6.1}/{:6.1} us  ({:5.2} ms)",
        s1_msg_s,
        s1_msg_f,
        (20.0 * s1_msg_s + 4.0 * s1_msg_f) / 1e3
    );
    println!(
        "  stage2 attn_proj(S/F)40/8: {:6.1}/{:6.1} us  ({:5.2} ms)",
        t_attn_proj_s,
        t_attn_proj_f,
        (40.0 * t_attn_proj_s + 8.0 * t_attn_proj_f) / 1e3
    );
    println!(
        "  stage3a qr+kvput(S/F)40/8: {:6.1}/{:6.1} us  ({:5.2} ms)",
        t_kvput_s,
        t_kvput_f,
        (40.0 * t_kvput_s + 8.0 * t_kvput_f) / 1e3
    );
    println!(
        "  stage3b attend  (S/F)40/8: {:6.1}/{:6.1} us  ({:5.2} ms)",
        t_attn_s,
        t_attn_f,
        (40.0 * t_attn_s + 8.0 * t_attn_f) / 1e3
    );
    println!(
        "  stage3c o_proj       x48 : {:7.1} us  ({:6.2} ms)",
        t_oproj,
        48.0 * t_oproj / 1e3
    );
    println!(
        "  stage4 no-msg        x24 : {:7.1} us  ({:6.2} ms)",
        t_s4_nomsg,
        24.0 * t_s4_nomsg / 1e3
    );
    println!(
        "  stage4 msg+gate+norm x24 : {:7.1} us  ({:6.2} ms)",
        t_s4_msg,
        24.0 * t_s4_msg / 1e3
    );
    println!(
        "  stage5 router+moe+cv x48 : {:7.1} us  ({:6.2} ms)",
        t_moe,
        48.0 * t_moe / 1e3
    );
    println!(
        "  final norm+head+topk  x1 : {:7.1} us  ({:6.2} ms)",
        t_final,
        t_final / 1e3
    );
    println!(
        "  SUM (isolated stages)    : {:6.2} ms (includes per-batch submit overhead on isolated stages)",
        sum_us / 1e3
    );
}

#[test]
#[ignore = "synthetic real-width 48-visit Inkling 2 Mini audit (run on quiet machine with --release -- --ignored --nocapture)"]
fn audit_48visit_real_width_speed_and_n1() {
    let bk = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&bk), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&bk), pool).unwrap());
    let cx = Cx::new(ops).with_hrnax(hrnax);

    println!(
        "\n========================================================================\nSynthetic Real-Width 48-Visit Inkling 2 Audit (device={})\nNote: weights are shared across layers (<2 GiB) so weight DRAM traffic is SLC-warm,\nisolating dispatch/barrier/CPU-encode/attention/KV-DRAM costs cleanly.\n========================================================================",
        bk.caps().device_name
    );

    // 1. SpeedV1 baseline (T8 attn + T4 experts + T8 head, kv=f16, act=f16)
    {
        let model_v1 = build_synth_model(
            cx.clone(),
            ModelOpts {
                kv: Elem::F16,
                act: Elem::F16,
            },
            false,
            false,
        );
        model_v1.warm_decode_rows_pipelines().unwrap();
        let mem = bk.memory();
        println!(
            "\n[SpeedV1Synth] weights={:.2} GiB (shared), buffers={}",
            mem.weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.buffers
        );
        time_full_48visit_case(&model_v1, "SpeedV1 M=1 ctx=128", 128, 1, 20);
        time_full_48visit_case(&model_v1, "SpeedV1 M=8 ctx=128", 128, 8, 20);
        time_full_48visit_case(&model_v1, "SpeedV1 M=1 ctx=4096", 4096, 1, 15);
        time_full_48visit_case(&model_v1, "SpeedV1 M=8 ctx=4096", 4096, 8, 15);
        time_full_48visit_case(&model_v1, "SpeedV1 M=1 ctx=196608", 196_608, 1, 10);
        time_full_48visit_case(&model_v1, "SpeedV1 M=8 ctx=196608", 196_608, 8, 10);

        stage_breakdown(&model_v1, "SpeedV1", 128, 1, 15);
        stage_breakdown(&model_v1, "SpeedV1", 128, 8, 15);
        stage_breakdown(&model_v1, "SpeedV1", 196_608, 1, 8);
        stage_breakdown(&model_v1, "SpeedV1", 196_608, 8, 8);
    }

    // 2. SpeedV1-v4 (L0..17 T8 / L18..23 T4 attn + T4 experts + Zipf 16K/185K head, kv=f16, act=f16)
    {
        let model_v4 = build_synth_model(
            cx.clone(),
            ModelOpts {
                kv: Elem::F16,
                act: Elem::F16,
            },
            false,
            true,
        );
        model_v4.warm_decode_rows_pipelines().unwrap();
        let mem = bk.memory();
        println!(
            "\n[SpeedV1-v4Synth] weights={:.2} GiB (shared), buffers={}",
            mem.weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.buffers
        );
        time_full_48visit_case(&model_v4, "SpeedV1-v4 M=1 ctx=128", 128, 1, 20);
        time_full_48visit_case(&model_v4, "SpeedV1-v4 M=8 ctx=128", 128, 8, 20);
        time_full_48visit_case(&model_v4, "SpeedV1-v4 M=16 ctx=128", 128, 16, 15);
        time_full_48visit_case(&model_v4, "SpeedV1-v4 M=1 ctx=4096", 4096, 1, 15);
        time_full_48visit_case(&model_v4, "SpeedV1-v4 M=8 ctx=4096", 4096, 8, 15);
        time_full_48visit_case(&model_v4, "SpeedV1-v4 M=1 ctx=196608", 196_608, 1, 10);
        time_full_48visit_case(&model_v4, "SpeedV1-v4 M=8 ctx=196608", 196_608, 8, 10);
        time_full_48visit_case(&model_v4, "SpeedV1-v4 M=16 ctx=196608", 196_608, 16, 8);

        stage_breakdown(&model_v4, "SpeedV1-v4", 128, 1, 15);
        stage_breakdown(&model_v4, "SpeedV1-v4", 128, 8, 15);
        stage_breakdown(&model_v4, "SpeedV1-v4", 196_608, 1, 8);
        stage_breakdown(&model_v4, "SpeedV1-v4", 196_608, 8, 8);
    }

    // 3. N1 (BF16 attn + NVFP4 experts + T8 head, act=f32, kv=f16 & kv=f32)
    {
        let model_n1_f16 = build_synth_model(
            cx.clone(),
            ModelOpts {
                kv: Elem::F16,
                act: Elem::F32,
            },
            true,
            false,
        );
        model_n1_f16.warm_decode_rows_pipelines().unwrap();
        time_full_48visit_case(&model_n1_f16, "N1(kv=f16) M=1 ctx=128", 128, 1, 20);
        time_full_48visit_case(&model_n1_f16, "N1(kv=f16) M=8 ctx=128", 128, 8, 20);
        time_full_48visit_case(&model_n1_f16, "N1(kv=f16) M=1 ctx=196608", 196_608, 1, 10);
        time_full_48visit_case(&model_n1_f16, "N1(kv=f16) M=8 ctx=196608", 196_608, 8, 10);

        stage_breakdown(&model_n1_f16, "N1(kv=f16)", 128, 1, 15);
        stage_breakdown(&model_n1_f16, "N1(kv=f16)", 128, 8, 15);
        stage_breakdown(&model_n1_f16, "N1(kv=f16)", 196_608, 1, 8);
        stage_breakdown(&model_n1_f16, "N1(kv=f16)", 196_608, 8, 8);
    }
    {
        let model_n1_f32 = build_synth_model(
            cx,
            ModelOpts {
                kv: Elem::F32,
                act: Elem::F32,
            },
            true,
            false,
        );
        model_n1_f32.warm_decode_rows_pipelines().unwrap();
        time_full_48visit_case(&model_n1_f32, "N1(kv=f32) M=1 ctx=196608", 196_608, 1, 8);
        time_full_48visit_case(&model_n1_f32, "N1(kv=f32) M=8 ctx=196608", 196_608, 8, 8);
    }
}
