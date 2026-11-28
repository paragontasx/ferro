//! `hrnax-v3` admission: native NVFP4 / MXFP8 expert banks, BF16 attention, the version gate
//! (including headers-only / storage-only admission), and value checks (fail closed).

use hrnax_format::testkit::{
    RawTensor, tensor_mut, tiny_n0_layout, write_config_json, write_pack, write_tiny_inkling_pack,
    write_tiny_inkling_v3_pack,
};
use hrnax_format::{
    AdmitPolicy, AttnTier, ExpertTier, HrnaxFormatError, HrnaxPack, NativeFormat, Pack,
    QuantizationConfig, RefusalCode, TensorClass, V3Layout, Verdict, admit, admit_with_config,
    read_quantization_config, validate_quantization_config,
};
use hrnax_ref::PackOptions;
use tempfile::TempDir;

const NV0: &str = "model.llm.layers.0.mlp.experts";
const MX20: &str = "model.llm.layers.20.mlp.experts";

fn refusal_codes(dir: &std::path::Path, policy: &AdmitPolicy) -> (bool, Vec<RefusalCode>) {
    let pack = Pack::open(dir).unwrap();
    let cfg = hrnax_format::read_raw_quantization_config(dir).ok();
    let adm = admit_with_config(&pack, cfg.as_ref(), policy);
    let codes = adm
        .tensors
        .iter()
        .filter_map(|tv| match tv.verdict {
            Verdict::Refused(c) => Some(c),
            _ => None,
        })
        .collect();
    (adm.ok(), codes)
}

/// Write the tiny N0 pack with `mutate` applied and assert it is refused with `code`.
fn expect_refused(code: RefusalCode, mutate: impl FnOnce(&mut Vec<RawTensor>)) {
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), mutate);
    let (ok, codes) = refusal_codes(tmp.path(), &AdmitPolicy::v1());
    assert!(!ok, "expected {code}");
    assert!(codes.contains(&code), "expected {code}, got {codes:?}");
    assert!(HrnaxPack::open(tmp.path()).is_err());
}

fn set_f32(t: &mut RawTensor, i: usize, v: f32) {
    t.bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn tiny_n0_pack_admits_with_native_banks() {
    let tmp = TempDir::new().unwrap();
    let (_arch, qcfg) = write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |_| {});
    assert_eq!(qcfg.format_version, 3);
    let hp = HrnaxPack::open(tmp.path()).expect("tiny N0 pack admits");
    let s = hp.summary();
    assert_eq!(s.nvfp4_expert_banks, 20);
    assert_eq!(s.mxfp8_expert_banks, 4);
    assert_eq!(s.expert_banks, 0);
    assert_eq!(s.dense_groups, 1 + 6 * 24);
    assert_eq!(s.mxfp8_wide_rows, 0);
    assert!(hp.admission().layout_errors.is_empty());

    let cfg = hp.config().unwrap();
    assert!(cfg.is_v3());
    assert_eq!(cfg.expert_tier(0), Some(ExpertTier::Nvfp4));
    assert_eq!(cfg.expert_tier(23), Some(ExpertTier::Mxfp8));
    assert_eq!(cfg.expert_tier(24), None);
    assert_eq!(cfg.attn_tier(7), Some(AttnTier::T8));

    // Tiny arch: E=4, H=128, I=128.
    let nv = hp.native_bank(NV0).unwrap();
    assert_eq!(nv.format, NativeFormat::Nvfp4);
    assert_eq!((nv.experts, nv.hidden, nv.inter), (4, 128, 128));
    assert!(nv.values_checked);
    assert_eq!(hp.entry(nv.w13).name, format!("{NV0}.w13_weight"));
    assert_eq!(hp.entry(nv.w13).shape, [4, 256, 64]);
    assert_eq!(hp.entry(nv.w2_scale).shape, [4, 128, 8]);
    let (g13, g2) = nv.global_scales(hp.pack()).unwrap();
    assert_eq!(g13, vec![1.0f32 / 2688.0; 4]);
    assert_eq!(g2.len(), 4);

    let mx = hp.native_bank(MX20).unwrap();
    assert_eq!(mx.format, NativeFormat::Mxfp8);
    assert!(mx.w13_amax.is_none() && mx.global_scales(hp.pack()).is_none());
    assert_eq!(mx.w13_wide_rows.rows(), 4 * 256);
    assert_eq!(mx.w2_wide_rows.rows(), 4 * 128);

    // Exact bytes, per bank (E=4): NVFP4 codes 4*(256*64 + 128*64), scales 4*(256*8 + 128*8),
    // globals 2*(4+1)*4; MXFP8 codes 4*(256*128 + 128*128), scales 4*(256*4 + 128*4).
    assert_eq!(
        s.native_code_bytes,
        20 * 4 * (256 * 64 + 128 * 64) + 4 * 4 * (256 * 128 + 128 * 128)
    );
    assert_eq!(
        s.native_scale_bytes,
        20 * 4 * (256 * 8 + 128 * 8) + 4 * 4 * (256 * 4 + 128 * 4)
    );
    assert_eq!(s.native_global_bytes, 20 * 2 * 5 * 4);
    let classes = hp
        .admission()
        .tensors
        .iter()
        .filter(|t| matches!(t.class, TensorClass::Native(..)))
        .count();
    assert_eq!(classes, 20 * 8 + 4 * 4);
}

#[test]
fn every_tier_mix_admits_and_bf16_attention_is_listed() {
    let mut layout = tiny_n0_layout();
    layout.expert_tiers[1] = ExpertTier::T4;
    layout.expert_tiers[2] = ExpertTier::T8;
    layout.attn_tiers[0] = AttnTier::Bf16;
    layout.attn_tiers[5] = AttnTier::Bf16; // a full-attention layer (q_in/k_in/v_in groups)
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &layout, |_| {});
    let hp = HrnaxPack::open(tmp.path()).expect("mixed v3 pack admits");
    let s = hp.summary();
    assert_eq!(s.nvfp4_expert_banks, 18);
    assert_eq!(s.mxfp8_expert_banks, 4);
    assert_eq!((s.t4_expert_banks, s.t8_expert_banks), (1, 1));
    assert_eq!(s.dense_bf16_groups, 12);
    assert_eq!(s.dense_groups, 1 + 6 * 22);
    let g = hp.dense_bf16("model.llm.layers.0.attn.wo_ud").unwrap();
    // Tiny arch: q width 2 heads * 64 = 128, hidden 128.
    assert_eq!((g.in_features, g.out_features), (128, 128));
    assert!(hp.dense("model.llm.layers.0.attn.wo_ud").is_none());
    assert!(hp.dense("model.llm.layers.1.attn.wo_ud").is_some());
    assert_eq!(hp.config().unwrap().t8_expert_layers.len(), 1);
}

#[test]
fn version_gate_refuses_native_tensors_without_v3_config() {
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |_| {});
    let pack = Pack::open(tmp.path()).unwrap();

    // Storage-only (no config) admission: what `admit --headers-only` used to do.
    for policy in [AdmitPolicy::v1(), AdmitPolicy::headers_only()] {
        let adm = admit(&pack, &policy);
        assert!(!adm.ok());
        let native_refused = adm
            .tensors
            .iter()
            .filter(|t| t.verdict == Verdict::Refused(RefusalCode::BadConfig))
            .count();
        assert_eq!(native_refused, 20 * 8 + 4 * 4);
    }
    assert!(matches!(
        HrnaxPack::open_storage_only(tmp.path(), &AdmitPolicy::v1()),
        Err(HrnaxFormatError::AdmissionRefused { .. })
    ));

    // A v1 config over v3 tensors.
    let adm = admit_with_config(
        &pack,
        Some(&QuantizationConfig::default_v1()),
        &AdmitPolicy::v1(),
    );
    assert!(!adm.ok());

    // BF16 attention without v3: refused, not admitted as plain.
    let tmp2 = TempDir::new().unwrap();
    let mut layout = tiny_n0_layout();
    layout.attn_tiers[3] = AttnTier::Bf16;
    write_tiny_inkling_v3_pack(tmp2.path(), &layout, |_| {});
    let pack2 = Pack::open(tmp2.path()).unwrap();
    let adm2 = admit(&pack2, &AdmitPolicy::headers_only());
    let bf = adm2
        .tensors
        .iter()
        .filter(|t| {
            pack2
                .entry(t.id)
                .name
                .starts_with("model.llm.layers.3.attn.w")
        })
        .filter(|t| t.verdict == Verdict::Refused(RefusalCode::BadConfig))
        .count();
    assert_eq!(bf, 5); // wq_du, wk_dv, wv_dv, wr_du, wo_ud (+ gate_attn below)
    assert!(
        adm2.tensors
            .iter()
            .filter(|t| pack2
                .entry(t.id)
                .name
                .starts_with("model.llm.layers.3.attn.gate_attn"))
            .all(|t| t.verdict == Verdict::Refused(RefusalCode::BadConfig))
    );
}

#[test]
fn headers_only_policy_reads_config_but_no_values() {
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |t| {
        set_f32(
            tensor_mut(t, &format!("{NV0}.w13_weight_amax")),
            0,
            f32::NAN,
        );
    });
    let (ok_h, _) = refusal_codes(tmp.path(), &AdmitPolicy::headers_only());
    assert!(ok_h, "headers-only reads no values");
    let (ok_v, codes) = refusal_codes(tmp.path(), &AdmitPolicy::v1());
    assert!(!ok_v);
    assert!(codes.contains(&RefusalCode::BadNativeValue));
}

#[test]
fn native_value_checks_fail_closed() {
    use RefusalCode::BadNativeValue;
    let denom = format!("{NV0}.w2_weight_outer_scale_denominator");
    for v in [0.0f32, -2688.0, f32::INFINITY, f32::NAN] {
        let d = denom.clone();
        expect_refused(BadNativeValue, move |t| set_f32(tensor_mut(t, &d), 0, v));
    }
    let amax = format!("{NV0}.w13_weight_amax");
    for v in [0.0f32, -1.0, f32::INFINITY, f32::NAN] {
        let a = amax.clone();
        expect_refused(BadNativeValue, move |t| set_f32(tensor_mut(t, &a), 3, v));
    }
    // g = amax / denom overflows to +Inf.
    expect_refused(BadNativeValue, |t| {
        set_f32(
            tensor_mut(t, &format!("{NV0}.w13_weight_outer_scale_denominator")),
            0,
            1e-30,
        );
        set_f32(tensor_mut(t, &format!("{NV0}.w13_weight_amax")), 0, 1e30);
    });
    // E4M3 NaN bytes in NVFP4 block scales and MXFP8 codes.
    for b in [0x7Fu8, 0xFF] {
        expect_refused(BadNativeValue, move |t| {
            let s = tensor_mut(t, &format!("{NV0}.w2_weight_scale"));
            let last = s.bytes.len() - 1;
            s.bytes[last] = b;
        });
        expect_refused(BadNativeValue, move |t| {
            tensor_mut(t, &format!("{MX20}.w13_weight")).bytes[5000] = b;
        });
    }
    // E8M0 outside 10..=246.
    for b in [0u8, 9, 247, 255] {
        expect_refused(BadNativeValue, move |t| {
            tensor_mut(t, &format!("{MX20}.w2_weight_scale")).bytes[17] = b;
        });
    }
    // Edges are fine: 10, 246, and the non-NaN E4M3 extremes 0x7E / 0xFE.
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |t| {
        let s = tensor_mut(t, &format!("{MX20}.w2_weight_scale"));
        s.bytes[0] = 10;
        s.bytes[4] = 246;
        let c = tensor_mut(t, &format!("{MX20}.w13_weight"));
        c.bytes[0] = 0x7E;
        c.bytes[1] = 0xFE;
        tensor_mut(t, &format!("{NV0}.w13_weight_scale")).bytes[0] = 0xFE;
    });
    let hp = HrnaxPack::open(tmp.path()).expect("edge values admit");
    // Row 0 of w2 spans 10..127 and row 1 spans 127..246: both wide (> 15).
    let mx = hp.native_bank(MX20).unwrap();
    assert_eq!(mx.w2_wide_rows.count(), 2);
    assert!(mx.w2_wide_rows.contains(0) && mx.w2_wide_rows.contains(1));
    assert!(!mx.w2_wide_rows.contains(2));
    assert_eq!(mx.w2_wide_rows.iter().collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!(hp.summary().mxfp8_wide_rows, 2);
}

#[test]
fn mxfp8_span_boundary_is_15() {
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |t| {
        // w13 scale rows have K/32 = 4 bytes. Row 7: span exactly 15 (not wide). Row 9: 16 (wide).
        let s = tensor_mut(t, &format!("{MX20}.w13_weight_scale"));
        s.bytes[7 * 4] = 112;
        s.bytes[9 * 4] = 111;
    });
    let hp = HrnaxPack::open(tmp.path()).unwrap();
    let mx = hp.native_bank(MX20).unwrap();
    assert_eq!(mx.w13_wide_rows.iter().collect::<Vec<_>>(), vec![9]);
}

#[test]
fn hrq_scale_and_su_value_checks() {
    let s = "model.llm.layers.4.attn.wq_du.hrq_s";
    for bits in [0x0000u16, 0x8000, 0xBC00, 0x7C00, 0x7E00, 0xFC00] {
        expect_refused(RefusalCode::BadScaleValue, move |t| {
            tensor_mut(t, s).bytes[2..4].copy_from_slice(&bits.to_le_bytes());
        });
    }
    let su = "model.llm.layers.4.attn.in.hrq_su";
    for bits in [0x0000u16, 0x8000, 0x7C00, 0xFE00] {
        expect_refused(RefusalCode::BadSuValue, move |t| {
            tensor_mut(t, su).bytes[0..2].copy_from_slice(&bits.to_le_bytes());
        });
    }
    // Negative su (a sign) and subnormal positive scales are fine.
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |t| {
        tensor_mut(t, su).bytes[0..2].copy_from_slice(&0xBC00u16.to_le_bytes());
        tensor_mut(t, s).bytes[0..2].copy_from_slice(&0x0001u16.to_le_bytes());
    });
    HrnaxPack::open(tmp.path()).expect("negative su and subnormal scale admit");

    // v1 bank scales are checked too.
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_pack(tmp.path(), &PackOptions::default(), |t| {
        let x = tensor_mut(t, "model.llm.layers.3.mlp.experts.down.hrq_s");
        x.bytes[10..12].copy_from_slice(&0x7E00u16.to_le_bytes());
    });
    let (ok, codes) = refusal_codes(tmp.path(), &AdmitPolicy::v1());
    assert!(!ok && codes.contains(&RefusalCode::BadScaleValue));
    let (ok_h, _) = refusal_codes(tmp.path(), &AdmitPolicy::headers_only());
    assert!(ok_h);
}

#[test]
fn tier_and_layout_mismatches_refuse() {
    // Config says MXFP8 for layer 0 but storage is NVFP4.
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |_| {});
    let mut cfg =
        QuantizationConfig::v3(tiny_n0_layout().expert_tiers, tiny_n0_layout().attn_tiers);
    cfg.expert_tiers[0] = ExpertTier::Mxfp8;
    write_config_json(tmp.path(), &cfg);
    let (ok, codes) = refusal_codes(tmp.path(), &AdmitPolicy::v1());
    assert!(!ok && codes.contains(&RefusalCode::BadConfig));
    let err = HrnaxPack::open(tmp.path()).unwrap_err().to_string();
    assert!(err.contains("expert_tiers expects mxfp8"), "{err}");

    // Config says T8 attention but layer 2 ships BF16 attention.
    let mut layout = tiny_n0_layout();
    layout.attn_tiers[2] = AttnTier::Bf16;
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &layout, |_| {});
    write_config_json(
        tmp.path(),
        &QuantizationConfig::v3(layout.expert_tiers.clone(), tiny_n0_layout().attn_tiers),
    );
    let (ok, codes) = refusal_codes(tmp.path(), &AdmitPolicy::v1());
    assert!(!ok && codes.contains(&RefusalCode::BadConfig));

    // Config says BF16 attention but layer 2 ships T8 hrq linears.
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |_| {});
    write_config_json(
        tmp.path(),
        &QuantizationConfig::v3(layout.expert_tiers.clone(), layout.attn_tiers.clone()),
    );
    let (ok, codes) = refusal_codes(tmp.path(), &AdmitPolicy::v1());
    assert!(!ok && codes.contains(&RefusalCode::BadConfig));

    // A missing bank is a layout error, not silent.
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |t| {
        t.retain(|x| !x.name.starts_with("model.llm.layers.7.mlp.experts."));
    });
    let pack = Pack::open(tmp.path()).unwrap();
    let raw = hrnax_format::read_raw_quantization_config(tmp.path()).unwrap();
    let adm = admit_with_config(&pack, Some(&raw), &AdmitPolicy::v1());
    assert_eq!(adm.summary.refused_tensors, 0);
    assert!(!adm.ok());
    assert_eq!(adm.layout_errors.len(), 1, "{:?}", adm.layout_errors);
    assert!(adm.layout_errors[0].starts_with("layer 7: expert_tiers says nvfp4"));
    let err = HrnaxPack::open(tmp.path()).unwrap_err().to_string();
    assert!(err.contains("layer 7"), "{err}");

    // Fewer declared layers than the pack has: layer 23's bank is past expert_tiers.
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &tiny_n0_layout(), |_| {});
    let mut short = tiny_n0_layout();
    short.expert_tiers.pop();
    short.attn_tiers.pop();
    write_config_json(
        tmp.path(),
        &QuantizationConfig::v3(short.expert_tiers, short.attn_tiers),
    );
    let (ok, codes) = refusal_codes(tmp.path(), &AdmitPolicy::v1());
    assert!(!ok && codes.contains(&RefusalCode::BadConfig));
}

#[test]
fn native_bank_shape_and_member_errors() {
    use RefusalCode::*;
    // A `*_scale_2` style leaf the format does not define.
    expect_refused(UnexpectedTensor, |t| {
        t.push(RawTensor::zeros(
            format!("{NV0}.w13_weight_scale_2"),
            "F32",
            vec![4],
            4,
        ));
    });
    // Missing NVFP4 denominator.
    expect_refused(MissingSibling, |t| {
        t.retain(|x| x.name != format!("{NV0}.w2_weight_outer_scale_denominator"));
    });
    // Missing codes.
    expect_refused(MissingSibling, |t| {
        t.retain(|x| x.name != format!("{MX20}.w2_weight"));
    });
    // MXFP8 bank with NVFP4 globals.
    expect_refused(UnexpectedTensor, |t| {
        t.push(RawTensor::filled(
            format!("{MX20}.w13_weight_amax"),
            "F32",
            vec![4],
            &1.0f32.to_le_bytes(),
        ));
    });
    // Codes dtype neither U8 nor F8_E4M3.
    expect_refused(BadWeightDtype, |t| {
        tensor_mut(t, &format!("{NV0}.w13_weight")).dtype = "I8".into();
    });
    // w13 NVFP4 but w2 MXFP8.
    expect_refused(MixedBankTier, |t| {
        tensor_mut(t, &format!("{NV0}.w2_weight")).dtype = "F8_E4M3".into();
    });
    // NVFP4 block scale stored as U8 (E8M0) instead of E4M3.
    expect_refused(BadScaleDtype, |t| {
        tensor_mut(t, &format!("{NV0}.w13_weight_scale")).dtype = "U8".into();
    });
    // MXFP8 block scale with an NVFP4 block (K/16) shape.
    expect_refused(BadScaleShape, |t| {
        let s = tensor_mut(t, &format!("{MX20}.w2_weight_scale"));
        s.shape = vec![4, 128, 8];
        s.bytes = vec![127; 4 * 128 * 8];
    });
    // amax with the wrong length.
    expect_refused(BadScaleShape, |t| {
        let s = tensor_mut(t, &format!("{NV0}.w2_weight_amax"));
        s.shape = vec![3];
        s.bytes.truncate(12);
    });
    // w2 rows != hidden.
    expect_refused(BadWeightShape, |t| {
        let s = tensor_mut(t, &format!("{NV0}.w2_weight"));
        s.shape = vec![4, 64, 64];
        s.bytes.truncate(4 * 64 * 64);
    });
    // BF16 attention weight stored as F16.
    let mut layout = tiny_n0_layout();
    layout.attn_tiers[1] = AttnTier::Bf16;
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_v3_pack(tmp.path(), &layout, |t| {
        tensor_mut(t, "model.llm.layers.1.attn.wr_du.weight").dtype = "F16".into();
    });
    let (ok, codes) = refusal_codes(tmp.path(), &AdmitPolicy::v1());
    assert!(!ok && codes.contains(&BadWeightDtype));
}

#[test]
fn v3_config_rules() {
    let n0 = tiny_n0_layout();
    let ok = validate_quantization_config(&QuantizationConfig::v3(
        n0.expert_tiers.clone(),
        n0.attn_tiers.clone(),
    ))
    .unwrap();
    assert_eq!(ok.layers(), Some(24));
    assert!(ok.t8_expert_layers.is_empty());

    let bad = |f: fn(&mut QuantizationConfig)| {
        let mut c = QuantizationConfig::v3(n0.expert_tiers.clone(), n0.attn_tiers.clone());
        f(&mut c);
        validate_quantization_config(&c).unwrap_err()
    };
    for f in [
        (|c: &mut QuantizationConfig| c.format_version = 2) as fn(&mut QuantizationConfig),
        |c| c.format_version = 5,
        |c| c.expert_tiers.clear(),
        |c| {
            c.attn_tiers.pop();
        },
        |c| c.t8_expert_layers = vec![20],
        |c| c.rotation = "none".into(),
        |c| c.act_dtype = "bfloat16".into(),
    ] {
        assert!(matches!(bad(f), HrnaxFormatError::UnsupportedConfig { .. }));
    }
    assert!(matches!(
        bad(|c| c.int8_embed = true),
        HrnaxFormatError::UnsupportedInt8Embed
    ));
    // v1 must not carry v3 keys.
    let mut v1 = QuantizationConfig::default_v1();
    v1.attn_tiers = vec![AttnTier::T8];
    assert!(validate_quantization_config(&v1).is_err());

    // From disk, with the raw JSON the Python packer writes (explicit int8_embed, source).
    let tmp = TempDir::new().unwrap();
    let json = serde_json::json!({
        "model_type": "inkling2_loop",
        "quantization_config": {
            "quant_method": "hrnax", "format_version": 3, "scale_granularity": "per_row",
            "rotation": "h128_p_h128", "mid_riser": true, "act_dtype": "float16",
            "int8_embed": false,
            "expert_tiers": ["t4", "t8", "nvfp4", "mxfp8"],
            "attn_tiers": ["t8", "bf16", "t8", "t8"],
            "source": {"repo": "org/model", "files": {"model.safetensors": "ab12"}}
        }
    });
    std::fs::write(tmp.path().join("config.json"), json.to_string()).unwrap();
    let c = read_quantization_config(tmp.path()).unwrap();
    assert_eq!(
        c.expert_tiers,
        [
            ExpertTier::T4,
            ExpertTier::T8,
            ExpertTier::Nvfp4,
            ExpertTier::Mxfp8
        ]
    );
    assert_eq!(c.attn_tier(1), Some(AttnTier::Bf16));
    assert_eq!(c.raw.source.as_ref().unwrap().repo, "org/model");
    assert_eq!(c.raw.v3_layout().unwrap().attn_tiers.len(), 4);

    // An unknown tier string is a parse error, not a silent default.
    let bad_json = json.to_string().replace("\"mxfp8\"", "\"fp4\"");
    std::fs::write(tmp.path().join("config.json"), bad_json).unwrap();
    assert!(matches!(
        read_quantization_config(tmp.path()),
        Err(HrnaxFormatError::ConfigJson { .. })
    ));
}

#[test]
fn v1_packs_are_unchanged() {
    // Cand B under v1 still admits exactly as before (no native, no BF16 attention).
    let tmp = TempDir::new().unwrap();
    write_tiny_inkling_pack(
        tmp.path(),
        &PackOptions {
            t8_expert_layers: vec![20, 21, 22, 23],
            ..PackOptions::default()
        },
        |_| {},
    );
    let hp = HrnaxPack::open(tmp.path()).unwrap();
    let s = hp.summary();
    assert_eq!((s.t4_expert_banks, s.t8_expert_banks), (20, 4));
    assert_eq!(s.nvfp4_expert_banks + s.mxfp8_expert_banks, 0);
    assert_eq!(s.dense_bf16_groups, 0);
    let c = hp.config().unwrap();
    assert!(!c.is_v3());
    assert_eq!(c.expert_tier(21), Some(ExpertTier::T8));
    assert_eq!(c.expert_tier(99), Some(ExpertTier::T4));
    assert_eq!(c.attn_tier(3), Some(AttnTier::T8));

    // The minimal storage-only v1 pack still admits without config.
    let tmp = TempDir::new().unwrap();
    write_pack(
        tmp.path(),
        None,
        &[
            RawTensor::zeros("proj.hrq_w", "I8", vec![64, 128], 1),
            RawTensor::f16_ones("proj.hrq_s", vec![64]),
            RawTensor::f16_ones("proj.hrq_su", vec![128]),
        ],
    );
    assert!(admit(&Pack::open(tmp.path()).unwrap(), &AdmitPolicy::v1()).ok());
    let _ = V3Layout::n0(24, 20);
}
