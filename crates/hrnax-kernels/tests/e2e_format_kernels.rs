//! End-to-end integration test: builds a synthetic `hrnax-v1` tempdir pack with real quantized
//! `T8` dense linears (with shared `su` vectors) AND BOTH a `T4` expert bank (layer 0, Cand A)
//! AND a `T8` expert bank (layer 20, Cand B), opens & admits it via `hrnax-format`, uploads
//! raw mmap bytes straight to Metal via `hrnax-kernels`, and verifies every output against
//! `hrnax-ref`'s CPU `f64` oracle.

mod common;

use gpu_rt::{Backend, Elem};
use hrnax_format::testkit::{RawTensor, write_pack};
use hrnax_format::{DenseGroup, ExpertBankGroup, HrnaxPack, QuantizationConfig, Tier};
use hrnax_kernels::{HrnaxDenseLinear, HrnaxExpertBank, HrnaxRouted, Phase, RotatedInput};
use hrnax_ref::{
    PackOptions, SplitMix64, encode_f16_le, f16_round_f64, matmul_row_f64, pack_i4_le,
    quantize_row_i4, quantize_row_i8, rms_hfull_f64,
};
use tempfile::TempDir;

fn upload_dense_from_pack(
    b: &gpu_rt::MetalBackend,
    hp: &HrnaxPack,
    g: &DenseGroup,
) -> HrnaxDenseLinear<gpu_rt::MetalBackend> {
    let lin = HrnaxDenseLinear {
        w: common::upload_bytes(b, Elem::U8, hp.bytes(g.w)),
        s: common::upload_bytes(b, Elem::F16, hp.bytes(g.s)),
        su: common::upload_bytes(b, Elem::F16, hp.bytes(g.su)),
        in_features: g.in_features,
        out_features: g.out_features,
        tier: g.tier,
    };
    lin.check().unwrap();
    lin
}

fn upload_bank_from_pack(
    b: &gpu_rt::MetalBackend,
    hp: &HrnaxPack,
    g: &ExpertBankGroup,
) -> HrnaxExpertBank<gpu_rt::MetalBackend> {
    let bank = HrnaxExpertBank {
        experts: g.experts,
        hidden: g.hidden,
        inter: g.inter,
        tier: g.tier,
        codec: g.codec,
        dl1_lut: None,
        gate_up_w: common::upload_bytes(b, Elem::U8, hp.bytes(g.gate_up_w)),
        gate_up_s: common::upload_bytes(b, Elem::F16, hp.bytes(g.gate_up_s)),
        gate_up_su: common::upload_bytes(b, Elem::F16, hp.bytes(g.gate_up_su)),
        down_w: common::upload_bytes(b, Elem::U8, hp.bytes(g.down_w)),
        down_s: common::upload_bytes(b, Elem::F16, hp.bytes(g.down_s)),
        down_su: common::upload_bytes(b, Elem::F16, hp.bytes(g.down_su)),
    };
    bank.check().unwrap();
    bank
}

fn make_bank_tensors(
    rng: &mut SplitMix64,
    prefix: &str,
    tier: Tier,
    experts: usize,
    hidden: usize,
    inter: usize,
) -> (Vec<RawTensor>, common::BankOracle) {
    let gu_w_f64: Vec<f64> = (0..experts * (2 * inter) * hidden)
        .map(|_| rng.normal_f64() * 0.06)
        .collect();
    let dn_w_f64: Vec<f64> = (0..experts * hidden * inter)
        .map(|_| rng.normal_f64() * 0.06)
        .collect();
    let (gu_q, gu_s_f32) = match tier {
        Tier::T8 => quantize_row_i8(&gu_w_f64, experts * 2 * inter, hidden),
        Tier::T4 => quantize_row_i4(&gu_w_f64, experts * 2 * inter, hidden),
    };
    let (dn_q, dn_s_f32) = match tier {
        Tier::T8 => quantize_row_i8(&dn_w_f64, experts * hidden, inter),
        Tier::T4 => quantize_row_i4(&dn_w_f64, experts * hidden, inter),
    };
    let gu_s: Vec<f64> = gu_s_f32.iter().map(|&v| f64::from(v)).collect();
    let dn_s: Vec<f64> = dn_s_f32.iter().map(|&v| f64::from(v)).collect();
    let gu_su = common::rand_su_f64(rng, hidden);
    let dn_su = common::rand_su_f64(rng, experts * inter);

    let (w_dt, gu_k, dn_k, gu_bytes, dn_bytes) = match tier {
        Tier::T8 => (
            "I8",
            hidden as u64,
            inter as u64,
            gu_q.iter().map(|&v| v as u8).collect(),
            dn_q.iter().map(|&v| v as u8).collect(),
        ),
        Tier::T4 => (
            "U8",
            (hidden / 2) as u64,
            (inter / 2) as u64,
            pack_i4_le(&gu_q),
            pack_i4_le(&dn_q),
        ),
    };

    let tensors = vec![
        RawTensor {
            name: format!("{prefix}.gate_up.hrq_w"),
            dtype: w_dt.into(),
            shape: vec![experts as u64, (2 * inter) as u64, gu_k],
            bytes: gu_bytes,
        },
        RawTensor {
            name: format!("{prefix}.gate_up.hrq_s"),
            dtype: "F16".into(),
            shape: vec![experts as u64, (2 * inter) as u64],
            bytes: encode_f16_le(&gu_s),
        },
        RawTensor {
            name: format!("{prefix}.gate_up.hrq_su"),
            dtype: "F16".into(),
            shape: vec![hidden as u64],
            bytes: encode_f16_le(&gu_su),
        },
        RawTensor {
            name: format!("{prefix}.down.hrq_w"),
            dtype: w_dt.into(),
            shape: vec![experts as u64, hidden as u64, dn_k],
            bytes: dn_bytes,
        },
        RawTensor {
            name: format!("{prefix}.down.hrq_s"),
            dtype: "F16".into(),
            shape: vec![experts as u64, hidden as u64],
            bytes: encode_f16_le(&dn_s),
        },
        RawTensor {
            name: format!("{prefix}.down.hrq_su"),
            dtype: "F16".into(),
            shape: vec![experts as u64, inter as u64],
            bytes: encode_f16_le(&dn_su),
        },
    ];

    let oracle = common::BankOracle {
        experts,
        hidden,
        inter,
        gu_q,
        gu_s,
        gu_su,
        dn_q,
        dn_s,
        dn_su,
    };
    (tensors, oracle)
}

#[test]
fn format_to_kernels_end_to_end_dense_and_mixed_t4_t8_banks() {
    let mut rng = SplitMix64::new(0xE2E0_CA5E);
    let (h, inter, experts, topk) = (256usize, 128usize, 8usize, 4usize);

    // Build shared attention input su + wq_du & wk_dv (T8) + norm weight (BF16).
    let norm_w_f32: Vec<f32> = (0..h).map(|i| 0.9 + 0.001 * (i as f32)).collect();
    let norm_w_bytes = gpu_rt::elem::host::encode_f32(Elem::BF16, &norm_w_f32);
    let norm_w_f64 = common::round_elem_f64(Elem::BF16, &norm_w_f32);
    let attn_su = common::rand_su_f64(&mut rng, h);

    let wq_raw: Vec<f64> = (0..384 * h).map(|_| rng.normal_f64() * 0.08).collect();
    let (wq_q, wq_s_f32) = quantize_row_i8(&wq_raw, 384, h);
    let wq_s: Vec<f64> = wq_s_f32.iter().map(|&v| f64::from(v)).collect();

    let wk_raw: Vec<f64> = (0..128 * h).map(|_| rng.normal_f64() * 0.08).collect();
    let (wk_q, wk_s_f32) = quantize_row_i8(&wk_raw, 128, h);
    let wk_s: Vec<f64> = wk_s_f32.iter().map(|&v| f64::from(v)).collect();

    let (bank0_t, oracle0) = make_bank_tensors(
        &mut rng,
        "model.llm.layers.0.mlp.experts",
        Tier::T4,
        experts,
        h,
        inter,
    );
    let (bank20_t, oracle20) = make_bank_tensors(
        &mut rng,
        "model.llm.layers.20.mlp.experts",
        Tier::T8,
        experts,
        h,
        inter,
    );

    let mut tensors = vec![
        RawTensor {
            name: "model.llm.layers.0.attn_norm.weight".into(),
            dtype: "BF16".into(),
            shape: vec![h as u64],
            bytes: norm_w_bytes,
        },
        RawTensor {
            name: "model.llm.layers.0.attn.in.hrq_su".into(),
            dtype: "F16".into(),
            shape: vec![h as u64],
            bytes: encode_f16_le(&attn_su),
        },
        RawTensor {
            name: "model.llm.layers.0.attn.wq_du.hrq_w".into(),
            dtype: "I8".into(),
            shape: vec![384, h as u64],
            bytes: wq_q.iter().map(|&v| v as u8).collect(),
        },
        RawTensor {
            name: "model.llm.layers.0.attn.wq_du.hrq_s".into(),
            dtype: "F16".into(),
            shape: vec![384],
            bytes: encode_f16_le(&wq_s),
        },
        RawTensor {
            name: "model.llm.layers.0.attn.wk_dv.hrq_w".into(),
            dtype: "I8".into(),
            shape: vec![128, h as u64],
            bytes: wk_q.iter().map(|&v| v as u8).collect(),
        },
        RawTensor {
            name: "model.llm.layers.0.attn.wk_dv.hrq_s".into(),
            dtype: "F16".into(),
            shape: vec![128],
            bytes: encode_f16_le(&wk_s),
        },
    ];
    tensors.extend(bank0_t);
    tensors.extend(bank20_t);

    let qcfg = QuantizationConfig::from_options(&PackOptions {
        t8_expert_layers: vec![20],
        ..PackOptions::default()
    });
    let tmp = TempDir::new().unwrap();
    write_pack(tmp.path(), Some(&qcfg), &tensors);

    // 1. Open and admit through `hrnax-format`.
    let hp = HrnaxPack::open(tmp.path()).expect("open synthetic Cand B pack");
    assert!(hp.admission().ok());
    assert_eq!(hp.summary().dense_groups, 2);
    assert_eq!(hp.summary().expert_banks, 2);
    assert_eq!(hp.summary().t4_expert_banks, 1);
    assert_eq!(hp.summary().t8_expert_banks, 1);

    let wq_g = hp.dense("model.llm.layers.0.attn.wq_du").unwrap();
    let wk_g = hp.dense("model.llm.layers.0.attn.wk_dv").unwrap();
    assert_eq!(wq_g.su, wk_g.su);
    let b0_g = hp.expert_bank("model.llm.layers.0.mlp.experts").unwrap();
    let b20_g = hp.expert_bank("model.llm.layers.20.mlp.experts").unwrap();
    assert_eq!(b0_g.tier, Tier::T4);
    assert_eq!(b20_g.tier, Tier::T8);

    // 2. Upload straight from `HrnaxPack::bytes` to Metal.
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let norm_w_dev = common::upload_bytes(
        &b,
        Elem::BF16,
        hp.bytes(hp.plain("model.llm.layers.0.attn_norm.weight").unwrap()),
    );
    let wq = upload_dense_from_pack(&b, &hp, wq_g);
    let wk = upload_dense_from_pack(&b, &hp, wk_g);
    let bank0 = upload_bank_from_pack(&b, &hp, b0_g);
    let bank20 = upload_bank_from_pack(&b, &hp, b20_g);

    // 3. Shared `rms_hfull` -> both `wq_du` and `wk_dv` (`Decode` + `Prefill`) vs `f64` oracle.
    let rows = 8u32;
    let eps = 1e-6f32;
    let x_raw = common::rand_normal_f32(&mut rng, rows as usize * h, 1.0);
    let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
    let (mut x_rot_ref, _) = rms_hfull_f64(
        &x_f64,
        &norm_w_f64,
        &attn_su,
        rows as usize,
        h,
        f64::from(eps),
    );
    for v in &mut x_rot_ref {
        *v = f16_round_f64(*v);
    }
    let want_q = matmul_row_f64(&x_rot_ref, &wq_q, &wq_s, rows as usize, 384, h);
    let want_k = matmul_row_f64(&x_rot_ref, &wk_q, &wk_s, rows as usize, 128, h);

    let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
    for &phase in &[Phase::Decode, Phase::Prefill] {
        let x_rot = common::alloc_out(&b, Elem::F16, rows as usize * h);
        let c = common::alloc_out(&b, Elem::F32, rows as usize);
        let out_q = common::alloc_out(&b, Elem::F32, rows as usize * 384);
        let out_k = common::alloc_out(&b, Elem::F32, rows as usize * 128);

        let mut batch = b.begin();
        runner
            .rms_hfull(
                &mut batch,
                &x_dev,
                &norm_w_dev,
                &wq.su,
                eps,
                rows,
                h as u32,
                &x_rot,
                &c,
            )
            .unwrap();
        let rot = RotatedInput {
            x_rot: &x_rot,
            c: &c,
        };
        runner
            .project_prerotated(&mut batch, &wq, rot, rows, phase, &out_q)
            .unwrap();
        runner
            .project_prerotated(&mut batch, &wk, rot, rows, phase, &out_k)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let err_q = common::rel_rms(&common::read_f32(&b, &out_q), &want_q);
        let err_k = common::rel_rms(&common::read_f32(&b, &out_k), &want_k);
        assert!(err_q < 5e-4, "e2e wq {phase:?}: rel_rms={err_q:.3e}");
        assert!(err_k < 5e-4, "e2e wk {phase:?}: rel_rms={err_k:.3e}");
    }

    // 4. Routed MoE forward through BOTH `T4` (layer 0) and `T8` (layer 20) banks (`Decode` + `Prefill`).
    let mut ids = Vec::with_capacity(rows as usize * topk);
    let mut weights = Vec::with_capacity(rows as usize * topk);
    for r in 0..rows as usize {
        for k in 0..topk {
            ids.push(((r + k * 2) % experts) as u32);
            weights.push(0.25f32);
        }
    }
    let ids_dev = common::upload_u32(&b, &ids);
    let wts_dev = common::upload_f32(&b, Elem::F32, &weights);

    for (name, bank, oracle) in [("L0-T4", &bank0, &oracle0), ("L20-T8", &bank20, &oracle20)] {
        let want = oracle.forward_f64(&x_f64, rows as usize, &ids, &weights, topk, 4.0, 25.0);
        for &phase in &[Phase::Decode, Phase::Prefill] {
            let out = common::alloc_out(&b, Elem::F32, rows as usize * h);
            let call = HrnaxRouted {
                x: &x_dev,
                rows,
                ids: &ids_dev,
                weights: &wts_dev,
                topk: topk as u32,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out,
            };
            let mut batch = b.begin();
            runner.routed(&mut batch, bank, &call, phase).unwrap();
            b.wait(b.commit(batch)).unwrap();
            let err = common::rel_rms(&common::read_f32(&b, &out), &want);
            assert!(err < 2e-3, "e2e {name} {phase:?}: rel_rms={err:.3e}");
        }
    }
}
