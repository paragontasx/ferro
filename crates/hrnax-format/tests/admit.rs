//! Admission, byte-accounting, config validation, and negative refusal tests for `hrnax-format`.

use std::collections::BTreeSet;

use hrnax_format::testkit::{RawTensor, write_config_json, write_pack, write_tiny_inkling_pack};
use hrnax_format::{
    AdmitPolicy, HrnaxFormatError, HrnaxPack, Pack, QuantizationConfig, RefusalCode, Tier, Verdict,
    admit, admit_with_config, read_quantization_config, validate_quantization_config,
};
use hrnax_ref::{PackOptions, resident_budget};
use tempfile::TempDir;

#[test]
fn admits_candidate_a_all_t4_and_matches_resident_budget() {
    let tmp = TempDir::new().unwrap();
    let opts = PackOptions::default();
    let (arch, _qcfg) = write_tiny_inkling_pack(tmp.path(), &opts, |_| {});

    let hp = HrnaxPack::open(tmp.path()).expect("Cand A pack must admit cleanly");
    assert!(hp.admission().ok());
    assert_eq!(hp.summary().unknown, 0);
    assert_eq!(hp.summary().refused_tensors, 0);
    assert_eq!(hp.summary().expert_banks, 24);
    assert_eq!(hp.summary().t4_expert_banks, 24);
    assert_eq!(hp.summary().t8_expert_banks, 0);
    // 24 layers * 6 attn linears + 1 unembed = 145 dense groups
    assert_eq!(hp.summary().dense_groups, 145);

    let cfg = hp.config().unwrap();
    assert!(cfg.t8_expert_layers.is_empty());

    // Exact resident byte parity against `hrnax_ref::resident_budget`!
    let budget = resident_budget(&arch, &opts);
    assert_eq!(hp.summary().tensors, budget.tensor_count as u64);
    assert_eq!(hp.summary().total_bytes, budget.total_bytes);
    assert_eq!(
        hp.summary().t8_weight_bytes
            + hp.summary().t4_weight_bytes
            + hp.summary().scale_bytes
            + hp.summary().su_bytes
            + hp.summary().plain_bytes,
        budget.total_bytes
    );

    // Verify shared `su` resolution on sliding layer 0 and full layer 5.
    let l0_wq = hp.dense("model.llm.layers.0.attn.wq_du").unwrap();
    let l0_wk = hp.dense("model.llm.layers.0.attn.wk_dv").unwrap();
    let l0_wv = hp.dense("model.llm.layers.0.attn.wv_dv").unwrap();
    let l0_wr = hp.dense("model.llm.layers.0.attn.wr_du").unwrap();
    let l0_ga = hp.dense("model.llm.layers.0.attn.gate_attn").unwrap();
    let l0_wo = hp.dense("model.llm.layers.0.attn.wo_ud").unwrap();
    assert!(l0_wq.shared_su);
    assert_eq!(l0_wq.su, l0_wk.su);
    assert_eq!(l0_wq.su, l0_wv.su);
    assert_eq!(l0_wq.su, l0_wr.su);
    assert_eq!(l0_wq.su, l0_ga.su);
    assert_eq!(hp.entry(l0_wq.su).name, "model.llm.layers.0.attn.in.hrq_su");
    assert!(!l0_wo.shared_su);
    assert_eq!(
        hp.entry(l0_wo.su).name,
        "model.llm.layers.0.attn.wo_ud.hrq_su"
    );

    let l5_wq = hp.dense("model.llm.layers.5.attn.wq_du").unwrap();
    let l5_wk = hp.dense("model.llm.layers.5.attn.wk_dv").unwrap();
    let l5_wv = hp.dense("model.llm.layers.5.attn.wv_dv").unwrap();
    let l5_wr = hp.dense("model.llm.layers.5.attn.wr_du").unwrap();
    let l5_ga = hp.dense("model.llm.layers.5.attn.gate_attn").unwrap();
    assert_eq!(
        hp.entry(l5_wq.su).name,
        "model.llm.layers.5.attn.q_in.hrq_su"
    );
    assert_eq!(l5_wq.su, l5_wr.su);
    assert_eq!(l5_wq.su, l5_ga.su);
    assert_eq!(
        hp.entry(l5_wk.su).name,
        "model.llm.layers.5.attn.k_in.hrq_su"
    );
    assert_eq!(
        hp.entry(l5_wv.su).name,
        "model.llm.layers.5.attn.v_in.hrq_su"
    );

    // Unembed + plain + expert bank accessors.
    let head = hp.dense("model.llm.unembed").unwrap();
    assert_eq!(head.tier, Tier::T8);
    assert!(!head.shared_su);
    assert!(hp.plain("model.llm.embed.weight").is_some());
    assert!(hp.plain("model.llm.unembed.hrq_w").is_none());
    let bank0 = hp.expert_bank("model.llm.layers.0.mlp.experts").unwrap();
    assert_eq!(bank0.tier, Tier::T4);
    assert_eq!(bank0.experts, 4);
    assert_eq!(bank0.hidden, 128);
    assert_eq!(bank0.inter, 128);
}

#[test]
fn admits_candidate_b_mixed_t8_layers_and_matches_resident_budget() {
    let tmp = TempDir::new().unwrap();
    let opts = PackOptions {
        block_size: None,
        t8_expert_layers: vec![20, 21, 22, 23],
        int8_embed: false,
    };
    let (arch, _qcfg) = write_tiny_inkling_pack(tmp.path(), &opts, |_| {});

    let hp = HrnaxPack::open(tmp.path()).expect("Cand B pack must admit cleanly");
    assert!(hp.admission().ok());
    assert_eq!(hp.summary().expert_banks, 24);
    assert_eq!(hp.summary().t4_expert_banks, 20);
    assert_eq!(hp.summary().t8_expert_banks, 4);

    let cfg = hp.config().unwrap();
    assert_eq!(cfg.t8_expert_layers, BTreeSet::from([20, 21, 22, 23]));

    for l in 0..24u32 {
        let bank = hp
            .expert_bank(&format!("model.llm.layers.{l}.mlp.experts"))
            .unwrap();
        let want_tier = if (20..=23).contains(&l) {
            Tier::T8
        } else {
            Tier::T4
        };
        assert_eq!(bank.tier, want_tier, "layer {l}");
    }

    let budget = resident_budget(&arch, &opts);
    assert_eq!(hp.summary().tensors, budget.tensor_count as u64);
    assert_eq!(hp.summary().total_bytes, budget.total_bytes);
}

fn minimal_valid_tensors() -> Vec<RawTensor> {
    vec![
        // Dense T8 linear: 128 -> 64
        RawTensor::zeros("lin.hrq_w", "I8", vec![64, 128], 1),
        RawTensor::f16_ones("lin.hrq_s", vec![64]),
        RawTensor::f16_ones("lin.hrq_su", vec![128]),
        // Stacked T4 expert bank: E=2, H=128, I=128
        RawTensor::zeros("m.experts.gate_up.hrq_w", "U8", vec![2, 256, 64], 1),
        RawTensor::f16_ones("m.experts.gate_up.hrq_s", vec![2, 256]),
        RawTensor::f16_ones("m.experts.gate_up.hrq_su", vec![128]),
        RawTensor::zeros("m.experts.down.hrq_w", "U8", vec![2, 128, 64], 1),
        RawTensor::f16_ones("m.experts.down.hrq_s", vec![2, 128]),
        RawTensor::f16_ones("m.experts.down.hrq_su", vec![2, 128]),
        // Plain BF16 tensor
        RawTensor::zeros("norm.weight", "BF16", vec![128], 2),
    ]
}

fn check_refusal(
    tensors: Vec<RawTensor>,
    cfg: Option<&QuantizationConfig>,
    expected_code: RefusalCode,
) {
    let tmp = TempDir::new().unwrap();
    write_pack(tmp.path(), cfg, &tensors);
    let pack = Pack::open(tmp.path()).unwrap();
    let adm = admit_with_config(&pack, cfg, &AdmitPolicy::v1());
    assert!(!adm.ok(), "expected refusal {expected_code}");
    assert!(adm.summary.refused_tensors > 0);
    let codes: Vec<RefusalCode> = adm
        .tensors
        .iter()
        .filter_map(|tv| match tv.verdict {
            Verdict::Refused(c) => Some(c),
            _ => None,
        })
        .collect();
    assert!(
        codes.contains(&expected_code),
        "expected {expected_code}, got {codes:?}"
    );
}

#[test]
fn refuses_every_refusal_code() {
    // Baseline minimal pack admits cleanly.
    {
        let tmp = TempDir::new().unwrap();
        let cfg = QuantizationConfig::default_v1();
        write_pack(tmp.path(), Some(&cfg), &minimal_valid_tensors());
        let hp = HrnaxPack::open(tmp.path()).unwrap();
        assert!(hp.admission().ok());
    }

    // 1. BadWeightDtype (dense F16 weight)
    {
        let mut t = minimal_valid_tensors();
        t[0] = RawTensor::zeros("lin.hrq_w", "F16", vec![64, 128], 2);
        check_refusal(t, None, RefusalCode::BadWeightDtype);
    }

    // 2. BadScaleDtype (dense F32 scale)
    {
        let mut t = minimal_valid_tensors();
        t[1] = RawTensor::zeros("lin.hrq_s", "F32", vec![64], 4);
        check_refusal(t, None, RefusalCode::BadScaleDtype);
    }

    // 3. BadSuDtype (dense BF16 su)
    {
        let mut t = minimal_valid_tensors();
        t[2] = RawTensor::zeros("lin.hrq_su", "BF16", vec![128], 2);
        check_refusal(t, None, RefusalCode::BadSuDtype);
    }

    // 4. BadWeightShape (dense rank 3 weight)
    {
        let mut t = minimal_valid_tensors();
        t[0] = RawTensor::zeros("lin.hrq_w", "I8", vec![1, 64, 128], 1);
        check_refusal(t, None, RefusalCode::BadWeightShape);
    }

    // 5. BadScaleShape (dense scale wrong length)
    {
        let mut t = minimal_valid_tensors();
        t[1] = RawTensor::f16_ones("lin.hrq_s", vec![32]);
        check_refusal(t, None, RefusalCode::BadScaleShape);
    }

    // 6. BadSuShape (bank down.hrq_su wrong shape)
    {
        let mut t = minimal_valid_tensors();
        t[8] = RawTensor::f16_ones("m.experts.down.hrq_su", vec![128]);
        check_refusal(t, None, RefusalCode::BadSuShape);
    }

    // 7. UnalignedK (dense K = 96 not multiple of 128)
    {
        let mut t = minimal_valid_tensors();
        t[0] = RawTensor::zeros("lin.hrq_w", "I8", vec![64, 96], 1);
        t[2] = RawTensor::f16_ones("lin.hrq_su", vec![96]);
        check_refusal(t, None, RefusalCode::UnalignedK);
    }

    // 8. MissingSibling (missing lin.hrq_s)
    {
        let mut t = minimal_valid_tensors();
        t.remove(1);
        check_refusal(t, None, RefusalCode::MissingSibling);
    }

    // 9. OrphanSu (unreferenced .hrq_su)
    {
        let mut t = minimal_valid_tensors();
        t.push(RawTensor::f16_ones("stray.hrq_su", vec![128]));
        check_refusal(t, None, RefusalCode::OrphanSu);
    }

    // 10. MixedBankTier (gate_up is T4 U8, down is T8 I8)
    {
        let mut t = minimal_valid_tensors();
        t[6] = RawTensor::zeros("m.experts.down.hrq_w", "I8", vec![2, 128, 128], 1);
        check_refusal(t, None, RefusalCode::MixedBankTier);
    }

    // 11. UnsupportedPlainDtype (I32 plain tensor)
    {
        let mut t = minimal_valid_tensors();
        t.push(RawTensor::zeros("extra.idx", "I32", vec![4], 4));
        check_refusal(t, None, RefusalCode::UnsupportedPlainDtype);
    }

    // 12. BadConfig (block_size = 128 in quantization_config)
    {
        let bad_cfg = QuantizationConfig::from_options(&PackOptions {
            block_size: Some(128),
            ..PackOptions::default()
        });
        check_refusal(
            minimal_valid_tensors(),
            Some(&bad_cfg),
            RefusalCode::BadConfig,
        );
    }

    // 13. BadConfig (expert bank tier disagrees with t8_expert_layers)
    {
        let tmp = TempDir::new().unwrap();
        let opts_a = PackOptions::default();
        write_tiny_inkling_pack(tmp.path(), &opts_a, |_| {});
        let mismatch_cfg = QuantizationConfig::from_options(&PackOptions {
            t8_expert_layers: vec![20],
            ..PackOptions::default()
        });
        let pack = Pack::open(tmp.path()).unwrap();
        let adm = admit_with_config(&pack, Some(&mismatch_cfg), &AdmitPolicy::v1());
        assert!(!adm.ok());
        assert!(
            adm.tensors
                .iter()
                .any(|tv| tv.verdict == Verdict::Refused(RefusalCode::BadConfig))
        );
    }

    // 14. Bank-specific MissingSibling, BadWeightDtype, BadScaleShape, UnalignedK, BadSuDtype
    {
        let mut t = minimal_valid_tensors();
        t.remove(7); // drop down.hrq_s
        check_refusal(t, None, RefusalCode::MissingSibling);
    }
    {
        let mut t = minimal_valid_tensors();
        t[3] = RawTensor::zeros("m.experts.gate_up.hrq_w", "F16", vec![2, 256, 128], 2);
        check_refusal(t, None, RefusalCode::BadWeightDtype);
    }
    {
        let mut t = minimal_valid_tensors();
        t[4] = RawTensor::f16_ones("m.experts.gate_up.hrq_s", vec![2, 128]);
        check_refusal(t, None, RefusalCode::BadScaleShape);
    }
    {
        let mut t = minimal_valid_tensors();
        t[3] = RawTensor::zeros("m.experts.gate_up.hrq_w", "U8", vec![2, 256, 32], 1); // H=64 unaligned
        t[5] = RawTensor::f16_ones("m.experts.gate_up.hrq_su", vec![64]);
        t[6] = RawTensor::zeros("m.experts.down.hrq_w", "U8", vec![2, 64, 64], 1);
        t[7] = RawTensor::f16_ones("m.experts.down.hrq_s", vec![2, 64]);
        check_refusal(t, None, RefusalCode::UnalignedK);
    }
    {
        let mut t = minimal_valid_tensors();
        t[5] = RawTensor::zeros("m.experts.gate_up.hrq_su", "BF16", vec![128], 2);
        check_refusal(t, None, RefusalCode::BadSuDtype);
    }

    // 15. Shared su failure refuses every consumer and the shared su itself
    {
        let t = vec![
            RawTensor::zeros("a.wq_du.hrq_w", "I8", vec![64, 128], 1),
            RawTensor::f16_ones("a.wq_du.hrq_s", vec![64]),
            RawTensor::zeros("a.wk_dv.hrq_w", "I8", vec![64, 128], 1),
            RawTensor::f16_ones("a.wk_dv.hrq_s", vec![64]),
            RawTensor::f16_ones("a.in.hrq_su", vec![64]), // wrong K!
        ];
        check_refusal(t, None, RefusalCode::BadSuShape);
    }
}

#[test]
fn config_validation_refuses_int8_embed_and_bad_fields() {
    // Valid default v1
    let ok = validate_quantization_config(&QuantizationConfig::default_v1()).unwrap();
    assert!(ok.t8_expert_layers.is_empty());

    // Valid Cand B
    let cand_b = QuantizationConfig::from_options(&PackOptions {
        t8_expert_layers: vec![23, 20, 21, 22, 20],
        ..PackOptions::default()
    });
    let ok_b = validate_quantization_config(&cand_b).unwrap();
    assert_eq!(ok_b.t8_expert_layers, BTreeSet::from([20, 21, 22, 23]));

    // Explicit UnsupportedInt8Embed refusal
    let int8_emb = QuantizationConfig::from_options(&PackOptions {
        int8_embed: true,
        ..PackOptions::default()
    });
    assert!(matches!(
        validate_quantization_config(&int8_emb),
        Err(HrnaxFormatError::UnsupportedInt8Embed)
    ));

    // Read from disk: int8_embed refuses cleanly via HrnaxPack::open & read_quantization_config
    let tmp = TempDir::new().unwrap();
    write_config_json(tmp.path(), &int8_emb);
    assert!(matches!(
        read_quantization_config(tmp.path()),
        Err(HrnaxFormatError::UnsupportedInt8Embed)
    ));

    // Wrong quant_method, version, rotation, mid_riser, act_dtype
    for mutate in [
        (|c: &mut QuantizationConfig| c.quant_method = "other_quant".into())
            as fn(&mut QuantizationConfig),
        |c| c.format_version = 2,
        |c| c.scale_granularity = "block_128".into(),
        |c| c.block_size = Some(128),
        |c| c.rotation = "h128".into(),
        |c| c.mid_riser = false,
        |c| c.act_dtype = "bfloat16".into(),
    ] {
        let mut c = QuantizationConfig::default_v1();
        mutate(&mut c);
        assert!(matches!(
            validate_quantization_config(&c),
            Err(HrnaxFormatError::UnsupportedConfig { .. })
        ));
    }

    // Storage-only `admit` accepts dense T4 too (not just T8).
    let tmp2 = TempDir::new().unwrap();
    let t4_dense = vec![
        RawTensor::zeros("proj.hrq_w", "U8", vec![64, 64], 1), // K=128
        RawTensor::f16_ones("proj.hrq_s", vec![64]),
        RawTensor::f16_ones("proj.hrq_su", vec![128]),
    ];
    write_pack(tmp2.path(), None, &t4_dense);
    let pack = Pack::open(tmp2.path()).unwrap();
    let adm = admit(&pack, &AdmitPolicy::v1());
    assert!(adm.ok());
    assert_eq!(adm.dense_groups.len(), 1);
    assert_eq!(adm.dense_groups[0].tier, Tier::T4);
    assert_eq!(adm.dense_groups[0].in_features, 128);
    assert_eq!(adm.dense_groups[0].out_features, 64);
}
