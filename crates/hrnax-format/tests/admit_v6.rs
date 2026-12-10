//! Strict admission, byte-budget, and fail-closed negative tests for `hrnax-v6`
//! (`T6` `4*q_hi + q_lo`, contiguous `split_t8_t6_t4`, `int8_embed`, `model_family: "qwen4"`).

use hrnax_format::testkit::{
    RawTensor, tensor_mut, tiny_qwen4_q1_layout, tiny_qwen4_s1_layout, write_pack,
    write_tiny_qwen4_v6_pack,
};
use hrnax_format::{
    AdmitPolicy, AttnTier, BaseExpertCodec, HrnaxPack, ModelFamily, Pack, ProtocolProvenance,
    QuantizationConfig, Qwen4Arch, RefusalCode, TensorClass, Verdict, admit_with_config,
};
use hrnax_ref::resident_budget_qwen4_v6;

fn tempdir(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("hrnax_v6_{label}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn admits_qwen4_q1_v6_zero_t4_pack_and_matches_budget_exact() {
    let dir = tempdir("qwen4_q1");
    let arch = Qwen4Arch::tiny(true);
    let layout = tiny_qwen4_q1_layout();
    let qcfg = write_tiny_qwen4_v6_pack(&dir, &arch, &layout, |_| {});

    let hp = HrnaxPack::open(&dir).expect("Q1 v6 pack opens");
    let cfg = hp.config().expect("has config");
    assert!(cfg.is_v6());
    assert!(cfg.is_qwen4());
    assert!(cfg.has_split_experts());
    assert!(cfg.has_bf16_attn());
    assert!(!cfg.int8_embed);
    assert_eq!(cfg.act_dtype, "bfloat16");
    assert_eq!(cfg.attn_tier(2), Some(AttnTier::T8));
    assert_eq!(cfg.attn_tier(3), Some(AttnTier::Bf16));
    assert_eq!(qcfg.v6_layout(), Some(layout.clone()));

    let b0 = hp
        .split_expert_bank("model.language_model.layers.0.mlp.experts")
        .expect("split bank L0");
    assert_eq!(b0.experts, 8);
    assert_eq!(b0.gate_up.counts, [2, 6, 0, 0]);
    assert!(b0.gate_up.w_t8.is_some());
    assert!(b0.gate_up.w_t6_hi.is_some());
    assert!(b0.gate_up.w_t6_lo.is_some());
    assert!(b0.gate_up.w_t4.is_none());

    assert!(hp.int8_embed().is_none());
    assert!(hp.zipf_head().is_none());
    assert!(hp.dense("lm_head").is_some());
    assert_eq!(hp.summary().split_expert_banks, 4);
    assert_eq!(hp.summary().dense_bf16_groups, 4); // L3 QSA q/k/v/o
    assert_eq!(hp.summary().t4_weight_bytes, 0);
    assert!(hp.summary().t6_weight_bytes > 0);
    assert!(hp.summary().t8_weight_bytes > 0);

    let budget = resident_budget_qwen4_v6(&arch, &layout);
    assert_eq!(hp.summary().total_bytes, budget.total_bytes);

    let hp_hdr = HrnaxPack::open_with_policy(&dir, &AdmitPolicy::headers_only())
        .expect("v6 headers-only opens");
    assert_eq!(hp_hdr.summary().total_bytes, budget.total_bytes);
}

#[test]
fn admits_qwen4_s1_v6_split_zipf_and_int8_embed_exact() {
    let dir = tempdir("qwen4_s1");
    let arch = Qwen4Arch::tiny(false);
    let layout = tiny_qwen4_s1_layout();
    write_tiny_qwen4_v6_pack(&dir, &arch, &layout, |_| {});

    let hp = HrnaxPack::open(&dir).expect("S1 v6 pack opens");
    let cfg = hp.config().expect("has config");
    assert!(cfg.is_v6());
    assert!(cfg.int8_embed);

    let emb = hp.int8_embed().expect("INT8 embed admitted");
    assert_eq!(emb.base, "model.language_model.embed_tokens");
    assert_eq!(emb.vocab_size, 256);
    assert_eq!(emb.hidden_size, 256);
    assert_eq!(emb.block_size, 128);

    let zipf = hp.zipf_head().expect("Zipf head admitted");
    assert_eq!(zipf.base, "lm_head");
    assert_eq!(zipf.t8_rows, 128);
    assert_eq!(zipf.t4_rows, 128);

    let b0 = hp
        .split_expert_bank("model.language_model.layers.0.mlp.experts")
        .expect("L0 split bank");
    assert_eq!(b0.gate_up.counts, [1, 2, 5, 0]);
    assert!(b0.gate_up.w_t4.is_some());
    let b3 = hp
        .split_expert_bank("model.language_model.layers.3.mlp.experts")
        .expect("L3 tail split bank");
    assert_eq!(b3.gate_up.counts, [2, 6, 0, 0]);
    assert!(b3.gate_up.w_t4.is_none());

    let s = hp.summary();
    assert!(s.int8_embed);
    assert_eq!(s.int8_embed_bytes, 256 * 256 + 256 * 2 * 2);
    assert!(s.zipf_head);
    assert_eq!(s.split_expert_banks, 4);

    let budget = resident_budget_qwen4_v6(&arch, &layout);
    assert_eq!(s.total_bytes, budget.total_bytes);
}

#[test]
fn admits_asymmetric_gu_dn_counts_and_standalone_t6_dense() {
    let dir = tempdir("qwen4_asym_t6");
    let arch = Qwen4Arch::tiny(false);
    let mut layout = tiny_qwen4_s1_layout();
    layout.expert_tier_counts.clear();
    layout.expert_gu_tier_counts = vec![[1, 1, 6, 0], [1, 1, 6, 0], [2, 6, 0, 0], [2, 6, 0, 0]];
    layout.expert_dn_tier_counts = vec![[2, 3, 3, 0], [2, 3, 3, 0], [4, 4, 0, 0], [4, 4, 0, 0]];
    write_tiny_qwen4_v6_pack(&dir, &arch, &layout, |ts| {
        // Inject an extra standalone T6 dense linear to verify T6DenseGroup admission.
        ts.push(RawTensor::zeros(
            "model.language_model.extra_t6.hrq_w_hi",
            "U8",
            vec![64, 128],
            1,
        ));
        ts.push(RawTensor::zeros(
            "model.language_model.extra_t6.hrq_w_lo",
            "U8",
            vec![64, 64],
            1,
        ));
        ts.push(RawTensor::f16_ones(
            "model.language_model.extra_t6.hrq_s",
            vec![64],
        ));
        ts.push(RawTensor::f16_ones(
            "model.language_model.extra_t6.hrq_su",
            vec![256],
        ));
    });

    let hp = HrnaxPack::open(&dir).expect("asymmetric + T6 dense v6 pack opens");
    let b0 = hp
        .split_expert_bank("model.language_model.layers.0.mlp.experts")
        .unwrap();
    assert_eq!(b0.gate_up.counts, [1, 1, 6, 0]);
    assert_eq!(b0.down.counts, [2, 3, 3, 0]);
    let t6 = hp
        .t6_dense("model.language_model.extra_t6")
        .expect("T6 dense group admitted");
    assert_eq!(t6.in_features, 256);
    assert_eq!(t6.out_features, 64);
    assert_eq!(hp.summary().t6_dense_groups, 1);
}

#[test]
fn v6_fail_closed_negative_admission_tests() {
    let arch = Qwen4Arch::tiny(false);
    let layout = tiny_qwen4_s1_layout();

    // 1. Missing hrq_w_t6_lo when n6 > 0 -> MissingSibling.
    let dir_lo = tempdir("missing_t6_lo");
    let qcfg = write_tiny_qwen4_v6_pack(&dir_lo, &arch, &layout, |ts| {
        ts.retain(|t| t.name != "model.language_model.layers.0.mlp.experts.gate_up.hrq_w_t6_lo");
    });
    let adm = admit_with_config(
        &Pack::open(&dir_lo).unwrap(),
        Some(&qcfg),
        &AdmitPolicy::v1(),
    );
    assert!(!adm.ok());
    assert!(
        adm.tensors
            .iter()
            .any(|t| t.verdict == Verdict::Refused(RefusalCode::MissingSibling))
    );

    // 2. Stray hrq_w_t4 on a zero-4-bit layer (L3 has n4 == 0) -> UnexpectedTensor.
    let dir_stray = tempdir("stray_t4");
    let qcfg = write_tiny_qwen4_v6_pack(&dir_stray, &arch, &layout, |ts| {
        ts.push(RawTensor::zeros(
            "model.language_model.layers.3.mlp.experts.gate_up.hrq_w_t4",
            "U8",
            vec![1, 256, 128],
            1,
        ));
    });
    let adm = admit_with_config(
        &Pack::open(&dir_stray).unwrap(),
        Some(&qcfg),
        &AdmitPolicy::v1(),
    );
    assert!(!adm.ok());
    assert!(
        adm.tensors
            .iter()
            .any(|t| t.verdict == Verdict::Refused(RefusalCode::UnexpectedTensor))
    );

    // 3. Bad F16 scale (0.0) in INT8 embed scales_f16 -> BadScaleValue.
    let dir_emb = tempdir("bad_embed_scale");
    let qcfg = write_tiny_qwen4_v6_pack(&dir_emb, &arch, &layout, |ts| {
        let s = tensor_mut(ts, "model.language_model.embed_tokens.scales_f16");
        s.bytes[0] = 0;
        s.bytes[1] = 0;
    });
    let adm = admit_with_config(
        &Pack::open(&dir_emb).unwrap(),
        Some(&qcfg),
        &AdmitPolicy::v1(),
    );
    assert!(!adm.ok());
    assert!(adm.tensors.iter().any(|t| {
        t.class == TensorClass::Int8EmbedScale
            && t.verdict == Verdict::Refused(RefusalCode::BadScaleValue)
    }));

    // 4. Mismatched total expert counts across layers -> BadConfig.
    let mut bad_cfg = qcfg.clone();
    bad_cfg.expert_tier_counts[1] = [1, 1, 5, 0]; // sums to 7 != 8
    let adm = admit_with_config(
        &Pack::open(&dir_emb).unwrap(),
        Some(&bad_cfg),
        &AdmitPolicy::v1(),
    );
    assert!(!adm.ok());
    assert!(adm.config_error.is_some());

    // 5. Legacy v1/v4 still strictly refuse int8_embed: true and v6 fields.
    let mut bad_v1 = QuantizationConfig::default_v1();
    bad_v1.int8_embed = true;
    assert!(hrnax_format::validate_quantization_config(&bad_v1).is_err());

    let mut bad_v4 = QuantizationConfig::default_v1();
    bad_v4.format_version = 4;
    bad_v4.model_family = Some(ModelFamily::Qwen4);
    assert!(hrnax_format::validate_quantization_config(&bad_v4).is_err());

    // 6. T6 dense linear rejected under v1 config.
    let dir_t6_v1 = tempdir("t6_on_v1");
    let ts = vec![
        RawTensor::zeros("x.hrq_w_hi", "U8", vec![16, 64], 1),
        RawTensor::zeros("x.hrq_w_lo", "U8", vec![16, 32], 1),
        RawTensor::f16_ones("x.hrq_s", vec![16]),
        RawTensor::f16_ones("x.hrq_su", vec![128]),
    ];
    write_pack(&dir_t6_v1, Some(&QuantizationConfig::default_v1()), &ts);
    assert!(HrnaxPack::open(&dir_t6_v1).is_err());
}

#[test]
fn v6_admits_dl1_codecs_and_refuses_bad_shape_or_unaligned_k() {
    let mut arch_256 = Qwen4Arch::tiny(false);
    arch_256.moe_intermediate_size = 256;
    arch_256.shared_expert_intermediate_size = 256;

    for codec in [
        BaseExpertCodec::Dl1_4b,
        BaseExpertCodec::Dl1_3b,
        BaseExpertCodec::Dl1_2b,
        BaseExpertCodec::Dl1_2p5b,
        BaseExpertCodec::Dl1_3bFast,
        BaseExpertCodec::Dl1_3p5b,
        BaseExpertCodec::Dl1_4bT12,
        BaseExpertCodec::Dl1_4bL13,
        BaseExpertCodec::Dl1_4p5b,
    ] {
        let dir = tempdir(&format!("admit_{}", codec.name()));
        let mut layout = tiny_qwen4_s1_layout();
        layout.t4_codec = codec;
        let qcfg = write_tiny_qwen4_v6_pack(&dir, &arch_256, &layout, |_| {});
        let hp = HrnaxPack::open(&dir).expect("dl1 v6 pack opens");
        let hc = hp.config().expect("config");
        assert_eq!(hc.t4_codec, codec);
        assert_eq!(qcfg.v6_layout(), Some(layout));
        let b0 = hp
            .split_expert_bank("model.language_model.layers.0.mlp.experts")
            .expect("L0 split bank");
        assert_eq!(b0.gate_up.t4_codec, codec);
        assert_eq!(b0.down.t4_codec, codec);
    }

    // Wrong w_t4 shape for dl1_3b (give T4's K/2 instead of K*3/8) -> BadWeightShape.
    let dir_bad_shape = tempdir("dl1_bad_shape");
    let mut layout = tiny_qwen4_s1_layout();
    layout.t4_codec = BaseExpertCodec::Dl1_3b;
    let qcfg = write_tiny_qwen4_v6_pack(&dir_bad_shape, &arch_256, &layout, |ts| {
        let wt4 = tensor_mut(
            ts,
            "model.language_model.layers.0.mlp.experts.down.hrq_w_t4",
        );
        *wt4 = RawTensor::zeros(&wt4.name, "U8", vec![5, 256, 128], 1);
    });
    let adm = admit_with_config(
        &Pack::open(&dir_bad_shape).unwrap(),
        Some(&qcfg),
        &AdmitPolicy::v1(),
    );
    assert!(!adm.ok());
    assert!(
        adm.tensors
            .iter()
            .any(|t| t.verdict == Verdict::Refused(RefusalCode::BadWeightShape))
    );

    // K=128 not aligned to 256 for Direct-L1 -> UnalignedK.
    let arch_128 = Qwen4Arch::tiny(false); // inter=128!
    let mut dir_unaligned_tensors =
        hrnax_format::testkit::manifest_tensors_qwen4_v6(&arch_128, &tiny_qwen4_s1_layout());
    // down.hrq_w_t4 for inter=128 under dl1_2b (32 bytes/row)
    let dn = tensor_mut(
        &mut dir_unaligned_tensors,
        "model.language_model.layers.0.mlp.experts.down.hrq_w_t4",
    );
    *dn = RawTensor::zeros(&dn.name, "U8", vec![5, 256, 32], 1);
    let dir_unaligned = tempdir("dl1_unaligned_k");
    let mut u_layout = tiny_qwen4_s1_layout();
    u_layout.t4_codec = BaseExpertCodec::Dl1_2b;
    let u_qcfg = QuantizationConfig::v6(&u_layout);
    write_pack(&dir_unaligned, Some(&u_qcfg), &dir_unaligned_tensors);
    let adm_u = admit_with_config(
        &Pack::open(&dir_unaligned).unwrap(),
        Some(&u_qcfg),
        &AdmitPolicy::v1(),
    );
    assert!(!adm_u.ok());
    assert!(
        adm_u
            .tensors
            .iter()
            .any(|t| t.verdict == Verdict::Refused(RefusalCode::UnalignedK)),
        "config_error={:?}, refused={:?}",
        adm_u.config_error,
        adm_u
            .tensors
            .iter()
            .filter(|t| matches!(t.verdict, Verdict::Refused(_)))
            .map(|t| (t.verdict, &t.detail))
            .collect::<Vec<_>>()
    );

    // 4-tier Direct-L1 (`T8 + T6 + dl1_4b + dl1_3b`) admission and refusal checks.
    let dir_4tier = tempdir("admit_4tier_dl1");
    let mut layout4 = tiny_qwen4_s1_layout();
    layout4.t4_codec = BaseExpertCodec::Dl1_4b;
    layout4.t3_codec = Some(BaseExpertCodec::Dl1_3b);
    layout4.expert_tier_counts = vec![[1, 2, 2, 3], [1, 2, 3, 2], [2, 6, 0, 0], [2, 6, 0, 0]];
    let qcfg4 = write_tiny_qwen4_v6_pack(&dir_4tier, &arch_256, &layout4, |_| {});
    let hp4 = HrnaxPack::open(&dir_4tier).expect("4-tier dl1 v6 pack opens");
    assert_eq!(
        hp4.config().unwrap().t3_codec,
        Some(BaseExpertCodec::Dl1_3b)
    );
    assert_eq!(qcfg4.v6_layout(), Some(layout4.clone()));
    let b0_4 = hp4
        .split_expert_bank("model.language_model.layers.0.mlp.experts")
        .expect("L0 4-tier split bank");
    assert_eq!(b0_4.gate_up.counts, [1, 2, 2, 3]);
    assert!(b0_4.gate_up.w_t3.is_some());
    assert_eq!(b0_4.gate_up.t3_codec, Some(BaseExpertCodec::Dl1_3b));

    // Missing hrq_w_t3 when n3 > 0 -> MissingSibling.
    let dir_miss_t3 = tempdir("dl1_miss_t3");
    let qcfg_m = write_tiny_qwen4_v6_pack(&dir_miss_t3, &arch_256, &layout4, |ts| {
        ts.retain(|t| t.name != "model.language_model.layers.0.mlp.experts.down.hrq_w_t3");
    });
    let adm_m = admit_with_config(
        &Pack::open(&dir_miss_t3).unwrap(),
        Some(&qcfg_m),
        &AdmitPolicy::v1(),
    );
    assert!(!adm_m.ok());
    assert!(
        adm_m
            .tensors
            .iter()
            .any(|t| t.verdict == Verdict::Refused(RefusalCode::MissingSibling))
    );

    // n3 > 0 without t3_codec -> BadConfig.
    let mut no_t3_cfg = qcfg4.clone();
    no_t3_cfg.t3_codec = None;
    let adm_no_t3 = admit_with_config(
        &Pack::open(&dir_4tier).unwrap(),
        Some(&no_t3_cfg),
        &AdmitPolicy::v1(),
    );
    assert!(!adm_no_t3.ok());
    assert!(adm_no_t3.config_error.is_some());
}

#[test]
fn admits_protocol_provenance_and_dl1_4b_t12_zipf_head_tail() {
    let dir = tempdir("fqp_prov_zipf");
    let arch = Qwen4Arch::tiny(false);
    let layout = tiny_qwen4_s1_layout();

    let mut qcfg = write_tiny_qwen4_v6_pack(&dir, &arch, &layout, |_| {});
    qcfg.head_tail_codec = Some(BaseExpertCodec::Dl1_4bT12);
    let prov = ProtocolProvenance {
        name: "fqp".into(),
        version: "1.0.0".into(),
        profile: "speed".into(),
        corpus_spec: "fqp-corpus-v1".into(),
        model_spec: Some("qwen4_35b_a3b@1".into()),
    };
    qcfg.protocol = Some(prov.clone());

    let adm = admit_with_config(&Pack::open(&dir).unwrap(), Some(&qcfg), &AdmitPolicy::v1());
    assert!(
        adm.ok(),
        "layout={:?} cfg={:?}",
        adm.layout_errors,
        adm.config_error
    );
    let zipf = adm.zipf_head.as_ref().expect("Zipf head admitted");
    assert_eq!(zipf.tail_codec, BaseExpertCodec::Dl1_4bT12);

    let hc = hrnax_format::validate_quantization_config(&qcfg).unwrap();
    assert_eq!(hc.protocol, Some(prov.clone()));
    assert_eq!(
        prov.short_label(),
        "fqp@1.0.0 (speed, corpus=fqp-corpus-v1, spec=qwen4_35b_a3b@1)"
    );

    // Negative test: empty protocol.version must be refused.
    let mut bad_cfg = qcfg.clone();
    bad_cfg.protocol.as_mut().unwrap().version = "  ".into();
    let bad_adm = admit_with_config(
        &Pack::open(&dir).unwrap(),
        Some(&bad_cfg),
        &AdmitPolicy::v1(),
    );
    assert!(!bad_adm.ok());
    assert!(bad_adm.config_error.is_some());

    // Exact JSON parity with Python `tools.fqp.receipt.stamp_protocol_provenance`:
    let py_json = serde_json::json!({
        "quant_method": "hrnax",
        "format_version": 6,
        "scale_granularity": "per_row",
        "rotation": "h128_p_h128",
        "mid_riser": true,
        "act_dtype": "bfloat16",
        "model_family": "qwen4",
        "expert_tier_counts": [[1, 2, 5], [1, 2, 5], [2, 6, 0], [2, 6, 0]],
        "attn_tiers": ["t8", "t8", "t8", "t8"],
        "head_tier": "zipf_t8_t4",
        "head_t8_rows": 128,
        "int8_embed": true,
        "t4_codec": "dl1_4.5b",
        "head_tail_codec": "dl1_4b_t12",
        "protocol": {
            "name": "fqp",
            "version": "1.0.0",
            "profile": "speed",
            "corpus_spec": "fqp-corpus-v1",
            "model_spec": "qwen4_35b_a3b@1.0"
        }
    });
    let parsed: QuantizationConfig =
        serde_json::from_value(py_json).expect("deserializes FQP JSON");
    let validated =
        hrnax_format::validate_quantization_config(&parsed).expect("validates FQP JSON");
    assert_eq!(validated.head_tail_codec, BaseExpertCodec::Dl1_4bT12);
    assert_eq!(
        validated.protocol.as_ref().unwrap().short_label(),
        "fqp@1.0.0 (speed, corpus=fqp-corpus-v1, spec=qwen4_35b_a3b@1.0)"
    );
}
