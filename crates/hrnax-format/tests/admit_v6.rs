//! Strict admission, byte-budget, and fail-closed negative tests for `hrnax-v6`
//! (`T6` `4*q_hi + q_lo`, contiguous `split_t8_t6_t4`, `int8_embed`, `model_family: "qwen4"`).

use hrnax_format::testkit::{
    RawTensor, tensor_mut, tiny_qwen4_q1_layout, tiny_qwen4_s1_layout, write_pack,
    write_tiny_qwen4_v6_pack,
};
use hrnax_format::{
    AdmitPolicy, AttnTier, HrnaxPack, ModelFamily, Pack, QuantizationConfig, Qwen4Arch,
    RefusalCode, TensorClass, Verdict, admit_with_config,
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
    assert_eq!(b0.gate_up.counts, [2, 6, 0]);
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
    assert_eq!(b0.gate_up.counts, [1, 2, 5]);
    assert!(b0.gate_up.w_t4.is_some());
    let b3 = hp
        .split_expert_bank("model.language_model.layers.3.mlp.experts")
        .expect("L3 tail split bank");
    assert_eq!(b3.gate_up.counts, [2, 6, 0]);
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
    layout.expert_gu_tier_counts = vec![[1, 1, 6], [1, 1, 6], [2, 6, 0], [2, 6, 0]];
    layout.expert_dn_tier_counts = vec![[2, 3, 3], [2, 3, 3], [4, 4, 0], [4, 4, 0]];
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
    assert_eq!(b0.gate_up.counts, [1, 1, 6]);
    assert_eq!(b0.down.counts, [2, 3, 3]);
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
    bad_cfg.expert_tier_counts[1] = [1, 1, 5]; // sums to 7 != 8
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
