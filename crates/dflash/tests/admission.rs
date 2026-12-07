//! Admission of the drafter: the published config and its 81 tensors are accepted; every other
//! config or header is refused by the key's or the tensor's name.

use dflash::config::{Pin, admit_config};
use dflash::manifest::{Found, admit_tensors, expected};
use dflash::testkit::tiny::{
    config_json, inkling_like_facts, inkling2_mini_facts, qwen4_35b_a3b_facts, random_tensors,
    raw_uncapped_facts, tiny_config, write_drafter,
};
use dflash::testkit::{TINY_PIN, TinyTarget};
use dflash::twin::TwinDrafter;
use dflash::twin::weights::Weights;
use dflash::{Discovery, Refusal, SoftcapMode, discover, load};
use serde_json::{Value, json};

const REAL_CONFIG: &str = include_str!("fixtures/inkling2-mini-dflash2.config.json");
const REAL_HEADER: &str = include_str!("fixtures/inkling2-mini-dflash2.header.tsv");

fn real_header() -> Vec<(String, String, Vec<u64>)> {
    REAL_HEADER
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (
                f[0].to_string(),
                f[1].to_string(),
                f[2].split(',').map(|d| d.parse().unwrap()).collect(),
            )
        })
        .collect()
}

fn found(h: &[(String, String, Vec<u64>)]) -> Vec<Found<'_>> {
    h.iter()
        .map(|(n, d, s)| Found {
            name: n,
            dtype: d,
            shape: s,
        })
        .collect()
}

#[test]
fn published_config_and_header_are_admitted() {
    let facts = inkling2_mini_facts();
    let cfg = admit_config(REAL_CONFIG.as_bytes(), &Pin::INKLING2_MINI, &facts).expect("admitted");
    assert_eq!(
        (
            cfg.num_layers,
            cfg.hidden,
            cfg.heads,
            cfg.kv_heads,
            cfg.head_dim
        ),
        (5, 2304, 32, 8, 128)
    );
    assert_eq!(
        (cfg.intermediate, cfg.sliding_window, cfg.block_size),
        (6912, 2048, 8)
    );
    assert_eq!(
        (cfg.conv_groups(), cfg.conv_projection_rows(), cfg.tap_row()),
        (144, 576, 9216)
    );
    assert_eq!(
        (cfg.selector_rank, cfg.selector_top_k, cfg.mask_id),
        (256, 16, 200_056)
    );
    assert_eq!(cfg.tap_ids, vec![5, 23, 41, 48]);
    assert_eq!(
        cfg.softcap.map(|s| (s.cap, s.mode)),
        Some((30.0, SoftcapMode::AfterCorrection))
    );
    assert_eq!(
        (cfg.vocab_size, cfg.valid_vocab, cfg.ring_rows()),
        (201_024, 200_058, 2047)
    );

    let header = real_header();
    assert_eq!(header.len(), 81);
    let m = admit_tensors(&cfg, &found(&header)).expect("the published header");
    assert_eq!(m.tensors.len(), 81);
    assert_eq!(m.bytes, 989_966_848);
    let want: Vec<(String, Vec<u64>)> = expected(&cfg)
        .into_iter()
        .map(|e| (e.name, e.shape))
        .collect();
    let have: Vec<(String, Vec<u64>)> = header.into_iter().map(|(n, _, s)| (n, s)).collect();
    assert_eq!(want, have, "manifest = header, names and shapes");
}

fn refuse_real(mutate: impl FnOnce(&mut Value)) -> Refusal {
    let mut v: Value = serde_json::from_str(REAL_CONFIG).unwrap();
    mutate(&mut v);
    admit_config(
        &serde_json::to_vec(&v).unwrap(),
        &Pin::INKLING2_MINI,
        &inkling2_mini_facts(),
    )
    .expect_err("refused")
}

#[test]
fn config_refusals_name_the_key() {
    type Case = (&'static str, Box<dyn FnOnce(&mut Value)>);
    let cases: Vec<Case> = vec![
        (
            "architectures",
            Box::new(|v| v["architectures"] = json!(["DFlashDraftModel"])),
        ),
        ("is_causal", Box::new(|v| v["is_causal"] = json!(true))),
        (
            "layer_types",
            Box::new(|v| v["layer_types"][2] = json!("full_attention")),
        ),
        ("hidden_act", Box::new(|v| v["hidden_act"] = json!("gelu"))),
        (
            "quantization_config",
            Box::new(|v| v["quantization_config"] = json!({"bits": 4})),
        ),
        (
            "rope_theta",
            Box::new(|v| v["rope_parameters"]["rope_theta"] = json!(1_000_000.0)),
        ),
        (
            "rope_parameters.rope_type",
            Box::new(|v| v["rope_parameters"]["rope_type"] = json!("yarn")),
        ),
        (
            "num_attention_heads",
            Box::new(|v| v["num_attention_heads"] = json!(16)),
        ),
        (
            "sliding_window",
            Box::new(|v| v["sliding_window"] = json!(4096)),
        ),
        ("vocab_size", Box::new(|v| v["vocab_size"] = json!(200_058))),
        ("hidden_size", Box::new(|v| v["hidden_size"] = json!(4096))),
        (
            "dflash_config.block_size",
            Box::new(|v| v["dflash_config"]["block_size"] = json!(16)),
        ),
        (
            "dflash_config.conv_kernel_size",
            Box::new(|v| v["dflash_config"]["conv_kernel_size"] = json!(3)),
        ),
        (
            "dflash_config.selector_top_k",
            Box::new(|v| v["dflash_config"]["selector_top_k"] = json!(8)),
        ),
        (
            "dflash_config.mask_token_id",
            Box::new(|v| v["dflash_config"]["mask_token_id"] = json!(200_058)),
        ),
        (
            "dflash_config.target_layer_ids",
            Box::new(|v| v["dflash_config"]["target_layer_ids"] = json!([5, 23, 41, 47])),
        ),
        (
            "dflash_config.selector_softcap_mode",
            Box::new(|v| v["dflash_config"]["selector_softcap_mode"] = json!("before_correction")),
        ),
        (
            "dflash_config.selector_softcap_mode",
            Box::new(|v| {
                v["dflash_config"]
                    .as_object_mut()
                    .unwrap()
                    .remove("selector_softcap_mode");
            }),
        ),
        (
            "dflash_config.final_logit_softcapping",
            Box::new(|v| v["dflash_config"]["final_logit_softcapping"] = json!(20.0)),
        ),
        (
            "dflash_config.final_logit_softcapping",
            Box::new(|v| {
                v["dflash_config"]
                    .as_object_mut()
                    .unwrap()
                    .remove("final_logit_softcapping");
            }),
        ),
        (
            "dflash_config.output_multiplier",
            Box::new(|v| v["dflash_config"]["output_multiplier"] = json!(2.0)),
        ),
        (
            "dflash_config.domino",
            Box::new(|v| v["dflash_config"]["domino"] = json!(true)),
        ),
    ];
    for (key, mutate) in cases {
        let r = refuse_real(mutate);
        assert_eq!(r.subject(), Some(key), "{r}");
        assert!(r.to_string().contains(key), "{r}");
    }
    // Five layers stated as four: the pin refuses it by name.
    let r = refuse_real(|v| {
        v["num_hidden_layers"] = json!(4);
        v["layer_types"] = json!(vec!["sliding_attention"; 4]);
    });
    assert_eq!(r.subject(), Some("num_hidden_layers"));
    assert_eq!(Refusal::EXIT, 78);
}

#[test]
fn a_cap_is_refused_for_a_target_without_one() {
    // An uncapped target takes no cap: a config that declares one is refused, and one without is admitted.
    let uncapped = raw_uncapped_facts();
    let mut v = config_json(&TINY_PIN, &uncapped);
    admit_config(&serde_json::to_vec(&v).unwrap(), &TINY_PIN, &uncapped).expect("no cap: admitted");
    v["dflash_config"]["final_logit_softcapping"] = json!(30.0);
    let r =
        admit_config(&serde_json::to_vec(&v).unwrap(), &TINY_PIN, &uncapped).expect_err("refused");
    assert_eq!(r.subject(), Some("dflash_config.final_logit_softcapping"));
}

#[test]
fn tensor_refusals_name_the_tensor() {
    let cfg = tiny_config(&inkling_like_facts());
    let ok = random_tensors(&cfg, 1);
    let as_found = |t: &[(String, Vec<u64>, Vec<u16>)],
                    dtype: &'static str|
     -> Vec<(String, String, Vec<u64>)> {
        t.iter()
            .map(|(n, s, _)| (n.clone(), dtype.to_string(), s.clone()))
            .collect()
    };
    admit_tensors(&cfg, &found(&as_found(&ok, "BF16"))).expect("complete");

    let mut missing = as_found(&ok, "BF16");
    missing.retain(|t| t.0 != "layers.1.mlp_conv.base_kernel");
    let r = admit_tensors(&cfg, &found(&missing)).unwrap_err();
    assert_eq!(r.subject(), Some("layers.1.mlp_conv.base_kernel"));
    assert!(r.to_string().contains("missing"), "{r}");

    let mut extra = as_found(&ok, "BF16");
    extra.push(("mtp.fc.weight".into(), "BF16".into(), vec![1]));
    let r = admit_tensors(&cfg, &found(&extra)).unwrap_err();
    assert_eq!(r.subject(), Some("mtp.fc.weight"));

    let mut shape = as_found(&ok, "BF16");
    shape.iter_mut().find(|t| t.0 == "fc.weight").unwrap().2 = vec![64, 320];
    let r = admit_tensors(&cfg, &found(&shape)).unwrap_err();
    assert_eq!(r.subject(), Some("fc.weight"));
    assert!(r.to_string().contains("shape"), "{r}");

    let r = admit_tensors(&cfg, &found(&as_found(&ok, "U32"))).unwrap_err();
    assert!(
        r.to_string()
            .contains("is U32, the BF16 originals are required"),
        "{r}"
    );
}

#[test]
fn discovery_follows_ei_d6() {
    let tmp = tempfile::tempdir().unwrap();
    assert_eq!(discover(tmp.path(), true), Discovery::Off);
    assert_eq!(discover(tmp.path(), false), Discovery::Absent);
    assert!(
        Discovery::Absent
            .log_line()
            .unwrap()
            .contains("none (no dflash2/ in the pack)")
    );
    std::fs::create_dir(tmp.path().join("dflash2")).unwrap();
    assert_eq!(
        discover(tmp.path(), false),
        Discovery::Present(tmp.path().join("dflash2"))
    );
    // Present but empty: refused, naming the file.
    let r = load(
        &tmp.path().join("dflash2"),
        &TINY_PIN,
        &inkling_like_facts(),
    )
    .unwrap_err();
    assert!(
        matches!(&r, Refusal::Unreadable { file, .. } if file.ends_with("config.json")),
        "{r}"
    );
}

#[test]
fn tiny_drafter_loads_from_disk_and_matches_memory() {
    let facts = inkling_like_facts();
    let cfg = tiny_config(&facts);
    let tensors = random_tensors(&cfg, 7);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("dflash2");
    write_drafter(&dir, &config_json(&TINY_PIN, &facts), &tensors, "BF16");
    let loaded = load(&dir, &TINY_PIN, &facts).expect("loads");
    assert_eq!(loaded.id.len(), 8);
    assert!(loaded.id.chars().all(|c| c.is_ascii_hexdigit()));
    assert!(
        loaded.log_line().contains("dflash2 2 layers"),
        "{}",
        loaded.log_line()
    );
    assert!(
        loaded.log_line().contains("taps 1,3,5,6"),
        "{}",
        loaded.log_line()
    );

    // The same bytes on disk and in memory give the same twin, to the bit.
    let target = TinyTarget::new(facts.clone(), 7);
    let mut a = TwinDrafter::new(loaded.config.clone(), Weights::from_loaded(&loaded));
    let (mut b, _) = dflash::testkit::tiny::tiny_twin(facts, 7);
    for p in 0..5 {
        a.commit_taps(p, &target.taps(p));
        b.commit_taps(p, &target.taps(p));
    }
    let (da, db) = (a.draft(&target, 11, 5, 7), b.draft(&target, 11, 5, 7));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&da.hidden), bits(&db.hidden));
    assert_eq!(da.chain, db.chain);

    // A different config byte changes the id.
    let mut v = config_json(&TINY_PIN, &inkling_like_facts());
    v["use_cache"] = json!(true);
    let dir2 = tmp.path().join("other");
    write_drafter(&dir2, &v, &tensors, "BF16");
    assert_ne!(
        load(&dir2, &TINY_PIN, &inkling_like_facts()).unwrap().id,
        loaded.id
    );

    // A quantised (non-BF16) file on disk is refused by tensor name.
    let dir3 = tmp.path().join("q");
    write_drafter(
        &dir3,
        &config_json(&TINY_PIN, &inkling_like_facts()),
        &tensors,
        "F16",
    );
    let r = load(&dir3, &TINY_PIN, &inkling_like_facts()).unwrap_err();
    assert!(
        r.to_string().contains("the BF16 originals are required"),
        "{r}"
    );
}

#[test]
fn qwen4_35b_a3b_dflash2_config_and_manifest_are_admitted() {
    let qwen4_cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": null,
        "dflash_config": {
            "attention_mode": "gqa",
            "attention_sink_bias": false,
            "attention_value_scale": null,
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": null,
            "mask_token": "<|MASK|>",
            "mask_token_id": 248_077,
            "num_target_layers": null,
            "output_multiplier": 1.0,
            "projector_type": null,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [19, 23, 27, 31, 35]
        },
        "dtype": "bfloat16",
        "eos_token_id": null,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "is_causal": true,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention"
        ],
        "max_position_embeddings": 1_048_576,
        "max_window_layers": 5,
        "model_type": "qwen3",
        "num_attention_heads": 16,
        "num_hidden_layers": 5,
        "num_key_value_heads": 2,
        "num_target_layers": null,
        "pad_token_id": null,
        "partial_rotary_factor": 1.0,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "partial_rotary_factor": 1.0,
            "rope_theta": 10_000_000.0,
            "rope_type": "default",
            "use_fope": false
        },
        "rope_scaling": {
            "partial_rotary_factor": 1.0,
            "rope_theta": 10_000_000.0,
            "rope_type": "default",
            "use_fope": false
        },
        "sliding_window": 2048,
        "tie_word_embeddings": false,
        "use_cache": false,
        "use_sliding_window": true,
        "vocab_size": 248_320
    });

    let facts = qwen4_35b_a3b_facts();
    let cfg = admit_config(
        &serde_json::to_vec(&qwen4_cfg).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .expect("RadixArk/Qwen4-35B-A3B-Dflash2 config admitted");

    // Cyber-Frost-35B-DFlash2 differs only by an explicit `"quantization_config": null`: admitted; a real
    // quantization object stays refused by name.
    let mut null_quant = qwen4_cfg.clone();
    null_quant["quantization_config"] = Value::Null;
    admit_config(
        &serde_json::to_vec(&null_quant).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .expect("quantization_config: null is admitted as absent");
    let mut real_quant = qwen4_cfg.clone();
    real_quant["quantization_config"] = json!({"bits": 4});
    let r = admit_config(
        &serde_json::to_vec(&real_quant).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .expect_err("a quantization object is refused");
    assert_eq!(r.subject(), Some("quantization_config"), "{r}");

    assert!(cfg.is_causal, "Qwen4-35B-A3B-Dflash2 is causal");
    assert_eq!(
        (
            cfg.num_layers,
            cfg.hidden,
            cfg.heads,
            cfg.kv_heads,
            cfg.head_dim
        ),
        (5, 2048, 16, 2, 128)
    );
    assert_eq!(
        (cfg.intermediate, cfg.sliding_window, cfg.block_size),
        (6144, 2048, 8)
    );
    assert_eq!(
        (cfg.conv_groups(), cfg.conv_projection_rows(), cfg.tap_row()),
        (128, 512, 10_240)
    );
    assert_eq!(
        (cfg.selector_rank, cfg.selector_top_k, cfg.mask_id),
        (256, 16, 248_077)
    );
    assert_eq!(cfg.tap_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(cfg.softcap, None);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(
        (cfg.vocab_size, cfg.valid_vocab, cfg.ring_rows()),
        (248_320, 248_320, 2047)
    );

    let want = expected(&cfg);
    assert_eq!(want.len(), 81);
    let header: Vec<(String, String, Vec<u64>)> = want
        .iter()
        .map(|e| (e.name.clone(), "BF16".to_string(), e.shape.clone()))
        .collect();
    let m = admit_tensors(&cfg, &found(&header)).expect("81 BF16 tensors admitted");
    assert_eq!(m.tensors.len(), 81);
    // Exact verified BF16 payload: 790,317,568 bytes (~790.33 MB with header / 0.74 GiB).
    assert_eq!(m.bytes, 790_317_568);

    // Top-level rope_theta with null rope_parameters / rope_scaling also works cleanly.
    let mut flat_rope = qwen4_cfg.clone();
    flat_rope["rope_parameters"] = Value::Null;
    flat_rope["rope_scaling"] = Value::Null;
    flat_rope["rope_theta"] = json!(10_000_000.0);
    admit_config(
        &serde_json::to_vec(&flat_rope).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .expect("top-level rope_theta admitted");

    // Non-causal config is refused for Pin::QWEN4_35B_A3B.
    let mut non_causal = qwen4_cfg.clone();
    non_causal["is_causal"] = json!(false);
    let err = admit_config(
        &serde_json::to_vec(&non_causal).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .unwrap_err();
    assert_eq!(err.subject(), Some("is_causal"));

    // Non-default rope_scaling is refused by name.
    let mut bad_rope = qwen4_cfg.clone();
    bad_rope["rope_scaling"]["rope_type"] = json!("yarn");
    let err = admit_config(
        &serde_json::to_vec(&bad_rope).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .unwrap_err();
    assert_eq!(err.subject(), Some("rope_scaling.rope_type"));

    // Non-gqa attention_mode is refused by name.
    let mut bad_attn = qwen4_cfg.clone();
    bad_attn["dflash_config"]["attention_mode"] = json!("mla");
    let err = admit_config(
        &serde_json::to_vec(&bad_attn).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .unwrap_err();
    assert_eq!(err.subject(), Some("dflash_config.attention_mode"));

    // Softcap must be refused for uncapped Qwen4 target.
    let mut capped = qwen4_cfg;
    capped["dflash_config"]["final_logit_softcapping"] = json!(30.0);
    let err = admit_config(
        &serde_json::to_vec(&capped).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .unwrap_err();
    assert_eq!(err.subject(), Some("dflash_config.final_logit_softcapping"));
}
