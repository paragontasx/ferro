//! `config.json` parsing and pinned field refusals, each by field name.

use model_inkling2::config::{Config, ConfigError, PINNED, Pin};
use serde_json::{Value, json};

const PUBLISHED: &str = include_str!("data/inkling2_config.json");

fn published() -> Value {
    serde_json::from_str(PUBLISHED).unwrap()
}

/// The value at a dotted path, mutable.
fn at<'a>(v: &'a mut Value, path: &str) -> &'a mut Value {
    path.split('.').fold(v, |v, p| v.get_mut(p).expect(path))
}

fn with(path: &str, value: Value) -> String {
    let mut v = published();
    *at(&mut v, path) = value;
    v.to_string()
}

fn refused(path: &str, value: Value) {
    let err = Config::from_json(&with(path, value.clone())).expect_err(path);
    match &err {
        ConfigError::Refused { field, .. } => assert_eq!(field, path, "{err}"),
        other => panic!("{path} = {value}: want Refused naming it, got {other}"),
    }
    assert!(err.to_string().contains(path), "{err}");
}

#[test]
fn published_config_admits() {
    let c = Config::from_json(PUBLISHED).unwrap();
    let t = &c.text;
    assert_eq!(c.eos_token_id, 200_006);
    assert_eq!(t.hidden_size, 2304);
    assert_eq!(t.full_layers(), vec![5, 11, 17, 23]);
    assert_eq!(t.visits(), 48);
    assert_eq!(t.looped_layers(), 12);
    assert!(t.is_looped(6) && t.is_looped(17) && !t.is_looped(5) && !t.is_looped(18));
    assert_eq!((t.q_width(), t.kv_width()), (3072, 1024));
    assert_eq!(t.padded_vocab(), 201_088);
    assert_eq!(t.unpadded_vocab_size, 200_058);
    assert_eq!(
        (
            t.mlp_gate_softcap,
            t.mlp_up_softcap,
            t.final_logit_softcapping
        ),
        (4.0, 25.0, 30.0)
    );
    assert_eq!(t.qk_l2_clip_threshold, 22.627_417_f32);
    assert_eq!(t.model_max_length, 1_048_576);
    let v = &c.vision;
    assert_eq!(
        (v.hidden_size, v.num_hidden_layers, v.num_attention_heads),
        (1024, 23, 16)
    );
    assert_eq!(
        (v.merged_width(), v.mlp_width(), v.patch_inputs()),
        (4096, 4096, 1200)
    );
}

/// Every pinned value, changed, is refused by its own name.
#[test]
fn every_pinned_value_is_refused_by_name() {
    for (path, pin) in PINNED {
        let other = match pin {
            Pin::U(v) => json!(v + 1),
            Pin::F(v) => json!(v * 2.0 + 1.0),
            Pin::B(v) => json!(!v),
            Pin::S(_) => json!("something_else"),
            Pin::List(v) => json!(&v[..v.len() - 1]),
        };
        let err = Config::from_json(&with(path, other.clone())).expect_err(path);
        assert_eq!(err.field(), *path, "{path} = {other}: {err}");
    }
}

// One test per refusal named in §4.1.
macro_rules! refuses {
    ($($name:ident: $path:literal = $value:expr;)*) => {$(
        #[test]
        fn $name() {
            refused($path, json!($value));
        }
    )*};
}

refuses! {
    refuses_hidden: "text_config.hidden_size" = 4096;
    refuses_query_heads: "text_config.num_attention_heads" = 32;
    refuses_kv_heads: "text_config.num_key_value_heads" = 4;
    refuses_head_dim: "text_config.head_dim" = 64;
    refuses_swa_head_dim: "text_config.swa_head_dim" = 64;
    refuses_swa_heads: "text_config.swa_num_attention_heads" = 16;
    refuses_d_rel: "text_config.d_rel" = 32;
    refuses_rel_extent: "text_config.rel_extent" = 2048;
    refuses_window: "text_config.sliding_window_size" = 4096;
    refuses_local_layers: "text_config.local_layer_ids" = [0, 1, 2, 3];
    refuses_conv_kernel: "text_config.sconv_kernel_size" = 3;
    refuses_attn_res_block: "text_config.n_layers_per_attn_res_block" = 4;
    refuses_experts: "text_config.n_routed_experts" = 256;
    refuses_experts_per_token: "text_config.num_experts_per_tok" = 6;
    refuses_expert_width: "text_config.intermediate_size" = 2048;
    refuses_shared_expert: "text_config.n_shared_experts" = 1;
    refuses_loop_start: "text_config.loop_config.core_start" = 5;
    refuses_loop_end: "text_config.loop_config.core_end" = 20;
    refuses_loop_passes: "text_config.loop_config.num_passes" = 2;
    refuses_loop_rank: "text_config.loop_config.gate_rank" = 128;
    refuses_varloop: "text_config.loop_config.is_varloop" = true;
    refuses_gate_softcap: "text_config.mlp_gate_softcap" = 5.0;
    refuses_up_softcap: "text_config.mlp_up_softcap" = 20.0;
    refuses_logit_softcap: "text_config.final_logit_softcapping" = 50.0;
    refuses_route_scale: "text_config.route_scale" = 2.5;
    refuses_qk_clip: "text_config.qk_l2_clip_threshold" = 16.0;
    refuses_rel_clip: "text_config.rel_l2_clip_threshold" = 4.0;
    refuses_vocab: "text_config.vocab_size" = 151_936;
    refuses_unpadded_vocab: "text_config.unpadded_vocab_size" = 200_000;
    refuses_eos: "eos_token_id" = 2;
    refuses_quant_method: "quantization_config.quant_method" = "gptq";
    refuses_vision_hidden: "vision_config.hidden_size" = 1152;
    refuses_vision_layers: "vision_config.num_hidden_layers" = 27;
    refuses_vision_heads: "vision_config.num_attention_heads" = 8;
    refuses_vision_patch: "vision_config.native_patch_size" = 14;
    refuses_vision_merge: "vision_config.adapter_merge_size" = 4;
    refuses_vision_projector: "vision_config.projection_hidden_dim" = 2304;
    refuses_vision_projector_bias: "vision_config.projector_bias" = true;
    refuses_vision_grid: "vision_config.posemb_grid_size" = 16;
    refuses_vision_mlp_ratio: "vision_config.mlp_ratio" = 2.0;
    refuses_vision_eps: "vision_config.layer_norm_eps" = 1e-6;
}

#[test]
fn refuses_other_model_type_even_unpinned() {
    let text = with("model_type", json!("other_model"));
    for r in [Config::parse(&text), Config::from_json(&text)] {
        assert_eq!(r.unwrap_err().field(), "model_type");
    }
}

#[test]
fn refuses_unknown_keys_by_name() {
    for (obj, key) in [
        ("text_config", "text_config.rope_theta"),
        (
            "text_config.loop_config",
            "text_config.loop_config.max_passes",
        ),
        ("vision_config", "vision_config.use_rope"),
        ("", "tie_word_embeddings"),
    ] {
        let mut v = published();
        let target = if obj.is_empty() {
            &mut v
        } else {
            at(&mut v, obj)
        };
        let leaf = key.rsplit('.').next().unwrap();
        target
            .as_object_mut()
            .unwrap()
            .insert(leaf.into(), json!(1));
        let err = Config::from_json(&v.to_string()).unwrap_err();
        assert_eq!(err, ConfigError::UnknownKey(key.into()), "{err}");
    }
    // Harmless root keys are ignored.
    let mut v = published();
    v.as_object_mut()
        .unwrap()
        .insert("transformers_version".into(), json!("4.57.0"));
    Config::from_json(&v.to_string()).unwrap();
}

#[test]
fn refuses_missing_and_malformed_by_name() {
    for path in [
        "text_config.hidden_size",
        "text_config.loop_config.core_start",
        "vision_config.hidden_size",
    ] {
        let mut v = published();
        let (parent, leaf) = path.rsplit_once('.').unwrap();
        at(&mut v, parent).as_object_mut().unwrap().remove(leaf);
        let err = Config::from_json(&v.to_string()).unwrap_err();
        assert_eq!(err, ConfigError::Missing(path.into()));
    }
    let mut v = published();
    v.as_object_mut().unwrap().remove("vision_config");
    assert_eq!(
        Config::from_json(&v.to_string()).unwrap_err(),
        ConfigError::Missing("vision_config".into())
    );
    let err = Config::from_json(&with("text_config.hidden_size", json!("2304"))).unwrap_err();
    assert!(
        matches!(&err, ConfigError::Malformed { field, .. } if field == "text_config.hidden_size"),
        "{err}"
    );
}

#[test]
fn mtp_config_is_read_and_ignored() {
    Config::from_json(&with("mtp_config", json!({"anything": [1, 2, 3]}))).unwrap();
    let mut v = published();
    v.as_object_mut().unwrap().remove("mtp_config");
    Config::from_json(&v.to_string()).unwrap();
    let err = Config::from_json(&with("mtp_config", json!(7))).unwrap_err();
    assert_eq!(err.field(), "mtp_config");
}

/// `parse` (toy packs) skips the pins but still refuses a geometry the forward cannot compute.
#[test]
fn unpinned_parse_takes_toy_sizes_and_refuses_bad_geometry() {
    let mut v = published();
    *at(&mut v, "text_config.hidden_size") = json!(256);
    *at(&mut v, "vision_config.text_hidden_size") = json!(256);
    *at(&mut v, "text_config.num_hidden_layers") = json!(8);
    *at(&mut v, "text_config.local_layer_ids") = json!([0, 1, 2, 4, 5, 6]);
    *at(&mut v, "text_config.loop_config") = json!({"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 16, "is_varloop": false});
    let c = Config::parse(&v.to_string()).unwrap();
    assert_eq!(c.text.full_layers(), vec![3, 7]);
    assert_eq!(c.text.visits(), 16);
    assert_eq!(
        Config::from_json(&v.to_string()).unwrap_err().field(),
        "text_config.hidden_size"
    );

    *at(&mut v, "text_config.num_key_value_heads") = json!(5);
    *at(&mut v, "text_config.swa_num_key_value_heads") = json!(5);
    assert_eq!(
        Config::parse(&v.to_string()).unwrap_err().field(),
        "text_config.num_key_value_heads"
    );
    *at(&mut v, "text_config.num_key_value_heads") = json!(8);
    *at(&mut v, "text_config.swa_num_key_value_heads") = json!(8);
    *at(&mut v, "text_config.loop_config.core_end") = json!(9);
    assert_eq!(
        Config::parse(&v.to_string()).unwrap_err().field(),
        "text_config.loop_config.core_end"
    );
}
