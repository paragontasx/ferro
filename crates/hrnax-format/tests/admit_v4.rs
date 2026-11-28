//! Strict admission and negative schema tests for `hrnax-v4` (`SpeedV1`: `AttnTier::T4` +
//! `HeadTier::ZipfT8T4` + mixed `N1-Zipf` superset) vs `hrnax-v1` / `hrnax-v3`.

use std::collections::BTreeMap;

use hrnax_format::testkit::{
    RawTensor, tensor_mut, tiny_inkling2_arch_v4, tiny_speed_v1_layout, write_tiny_inkling_v3_pack,
    write_tiny_inkling_v4_pack,
};
use hrnax_format::{
    AdmitPolicy, AttnTier, HrnaxPack, Pack, QuantizationConfig, RefusalCode, TensorClass, V3Layout,
    V4Layout, Verdict, admit_with_config,
};
use hrnax_ref::{PackOptions, resident_budget_v4};

fn tempdir(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("hrnax_v4_{label}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn admits_speed_v1_v4_pack_and_matches_resident_budget_exact() {
    let dir = tempdir("admit_speed_v1");
    let arch = tiny_inkling2_arch_v4();
    let layout = tiny_speed_v1_layout();
    let qcfg = write_tiny_inkling_v4_pack(&dir, &arch, &layout, |_| {});

    let hp = HrnaxPack::open(&dir).expect("v4 SpeedV1 opens");
    let cfg = hp.config().expect("has config");
    assert!(cfg.is_v4());
    assert!(!cfg.is_v3());
    assert!(cfg.has_layer_tiers());
    assert!(!cfg.has_bf16_attn());
    assert_eq!(cfg.attn_tier(17), Some(AttnTier::T8));
    assert_eq!(cfg.attn_tier(18), Some(AttnTier::T4));
    assert_eq!(qcfg.v4_layout(), Some(layout.clone()));

    let zipf = hp.zipf_head().expect("has zipf head");
    assert_eq!(zipf.base, "model.llm.unembed");
    assert_eq!(zipf.t8_rows, 128);
    assert_eq!(zipf.t4_rows, 128);
    assert_eq!(zipf.vocab_size, 256);
    assert_eq!(zipf.in_features, arch.hidden_size as u32);

    let s = hp.summary();
    assert!(s.zipf_head);
    assert_eq!(s.zipf_head_t8_rows, 128);
    // Layers 18..24 = 6 layers x 6 attention projections = 36 T4 attention dense groups.
    assert_eq!(s.t4_attn_groups, 36);
    assert_eq!(s.t4_expert_banks, 24);

    let budget = resident_budget_v4(&arch, &PackOptions::default(), &layout);
    assert_eq!(s.total_bytes, budget.total_bytes);

    // Headers-only admission succeeds on valid v4 pack too.
    let hp_hdr = HrnaxPack::open_with_policy(&dir, &AdmitPolicy::headers_only())
        .expect("v4 headers-only opens");
    assert_eq!(hp_hdr.summary().total_bytes, budget.total_bytes);
}

#[test]
fn v4_admits_n1_zipf_superset_with_bf16_attn_and_native_experts() {
    let dir = tempdir("n1_zipf");
    let arch = tiny_inkling2_arch_v4();
    let mut base = V3Layout::n0(24, 20);
    base.attn_tiers[0] = AttnTier::Bf16;
    base.attn_tiers[5] = AttnTier::Bf16;
    let layout = V4Layout::with_zipf_head(base, 128);
    write_tiny_inkling_v4_pack(&dir, &arch, &layout, |_| {});

    let hp = HrnaxPack::open(&dir).expect("N1-Zipf v4 pack opens");
    assert!(hp.config().unwrap().has_bf16_attn());
    assert!(hp.zipf_head().is_some());
    assert_eq!(hp.summary().nvfp4_expert_banks, 20);
    assert_eq!(hp.summary().mxfp8_expert_banks, 4);
    assert_eq!(hp.summary().dense_bf16_groups, 12);
    let budget = resident_budget_v4(&arch, &PackOptions::default(), &layout);
    assert_eq!(hp.summary().total_bytes, budget.total_bytes);
}

#[test]
fn v1_and_v3_reject_v4_only_features() {
    let dir = tempdir("reject_cross_ver");
    let arch = tiny_inkling2_arch_v4();
    let layout = tiny_speed_v1_layout();
    write_tiny_inkling_v4_pack(&dir, &arch, &layout, |_| {});
    let pack = Pack::open(&dir).unwrap();

    // v3 config claiming AttnTier::T4 or HeadTier::ZipfT8T4 must refuse.
    let mut bad_v3 = QuantizationConfig::v3(layout.expert_tiers.clone(), layout.attn_tiers.clone());
    let adm = admit_with_config(&pack, Some(&bad_v3), &AdmitPolicy::v1());
    assert!(!adm.ok());
    assert!(adm.config_error.is_some());

    bad_v3.attn_tiers = vec![AttnTier::T8; 24];
    bad_v3.head_tier = Some(hrnax_format::HeadTier::ZipfT8T4);
    bad_v3.head_t8_rows = Some(128);
    let adm = admit_with_config(&pack, Some(&bad_v3), &AdmitPolicy::v1());
    assert!(!adm.ok());

    // v1 config rejects Zipf head / T4 attn too.
    let v1 = QuantizationConfig::default_v1();
    let adm = admit_with_config(&pack, Some(&v1), &AdmitPolicy::v1());
    assert!(!adm.ok());
    assert!(
        adm.tensors
            .iter()
            .any(|t| matches!(t.verdict, Verdict::Refused(RefusalCode::BadConfig)))
    );

    // v3 pack with T4 attention tensor injected fails against its T8 attn_tiers.
    let dir3 = tempdir("v3_t4_inject");
    write_tiny_inkling_v3_pack(&dir3, &V3Layout::n0(24, 20), |ts| {
        let w = tensor_mut(ts, "model.llm.layers.18.attn.wq_du.hrq_w");
        w.dtype = "U8".into();
        let new_k = w.shape[1] / 2;
        w.shape[1] = new_k;
        w.bytes.truncate((w.shape[0] * new_k) as usize);
    });
    assert!(HrnaxPack::open(&dir3).is_err());
}

#[test]
fn negative_zipf_perm_n8_and_missing_member_refusals() {
    // 1. Duplicate in vocab_perm -> BadPermValue
    let dir_dup = tempdir("perm_dup");
    let arch = tiny_inkling2_arch_v4();
    let layout = tiny_speed_v1_layout();
    write_tiny_inkling_v4_pack(&dir_dup, &arch, &layout, |ts| {
        let p = tensor_mut(ts, "model.llm.unembed.hrq_vocab_perm");
        // Overwrite entry 1 with entry 0's value -> duplicate!
        let v0 = p.bytes[0..4].to_vec();
        p.bytes[4..8].copy_from_slice(&v0);
    });
    let err = HrnaxPack::open(&dir_dup).unwrap_err().to_string();
    assert!(
        err.contains("bijection") || err.contains("hrq_vocab_perm"),
        "{err}"
    );

    // 2. Out-of-range in vocab_perm -> BadPermValue
    let dir_oob = tempdir("perm_oob");
    write_tiny_inkling_v4_pack(&dir_oob, &arch, &layout, |ts| {
        let p = tensor_mut(ts, "model.llm.unembed.hrq_vocab_perm");
        p.bytes[0..4].copy_from_slice(&256u32.to_le_bytes());
    });
    let pack_oob = Pack::open(&dir_oob).unwrap();
    let qcfg = QuantizationConfig::v4(
        layout.expert_tiers.clone(),
        layout.attn_tiers.clone(),
        layout.head_tier,
        layout.head_t8_rows,
    );
    let adm = admit_with_config(&pack_oob, Some(&qcfg), &AdmitPolicy::v1());
    assert!(!adm.ok());
    assert!(adm.tensors.iter().any(|t| {
        t.class == TensorClass::VocabPerm
            && t.verdict == Verdict::Refused(RefusalCode::BadPermValue)
    }));

    // 3. Bad head_t8_rows not divisible by 128 -> rejected
    let mut bad_cfg = qcfg.clone();
    bad_cfg.head_t8_rows = Some(96);
    let adm = admit_with_config(&pack_oob, Some(&bad_cfg), &AdmitPolicy::v1());
    assert!(!adm.ok());
    assert!(adm.config_error.is_some());

    // 4. Missing sibling (`hrq_s_t4` dropped) -> MissingSibling
    let dir_miss = tempdir("zipf_miss");
    write_tiny_inkling_v4_pack(&dir_miss, &arch, &layout, |ts| {
        ts.retain(|t| t.name != "model.llm.unembed.hrq_s_t4");
    });
    let pack_miss = Pack::open(&dir_miss).unwrap();
    let adm = admit_with_config(&pack_miss, Some(&qcfg), &AdmitPolicy::v1());
    assert!(!adm.ok());
    assert!(
        adm.tensors
            .iter()
            .any(|t| t.verdict == Verdict::Refused(RefusalCode::MissingSibling))
    );

    // 5. Mixing Zipf head with dense `hrq_w` under the same base -> MixedBankTier
    let dir_mix = tempdir("zipf_mix");
    write_tiny_inkling_v4_pack(&dir_mix, &arch, &layout, |ts| {
        ts.push(RawTensor::zeros(
            "model.llm.unembed.hrq_w",
            "I8",
            vec![256, arch.hidden_size],
            1,
        ));
    });
    let err_mix = HrnaxPack::open(&dir_mix).unwrap_err().to_string();
    assert!(!err_mix.is_empty());
    let _ = BTreeMap::<String, ()>::new();
}
