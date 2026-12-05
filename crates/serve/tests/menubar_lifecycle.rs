//! Unit and HTTP-lifecycle tests for the embedded macOS Ferro menu bar controller,
//! model catalog, family-safe model switching, and in-process Pause / Reload state machine.

use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::channel;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt as _;
use serde_json::{Value, json};
use serve::cli::{ActDtype, CliError, GIB, KvDtype, PleMode, ServeArgs, parse_serve_with_env};
use serve::http::{AppState, ServeState, router};
use serve::menubar::{
    MenuCommand, MenubarBridge, ModelFamily, ModelSwitchError, RememberedInklingPrefs,
    discover_catalog_in, inspect_model, is_toy_pack, parse_context_tokens, parse_resident_mem_gb,
    plan_model_switch,
};
use serve::metrics::Metrics;
use tempfile::TempDir;
use tower::ServiceExt as _;

fn empty_env(_: &str) -> Option<String> {
    None
}

fn write_safetensors(path: &Path, tensors: &[(&str, u64)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    for &(name, sz) in tensors {
        header.insert(
            name.to_owned(),
            json!({
                "dtype": "U8",
                "shape": [sz],
                "data_offsets": [offset, offset + sz],
            }),
        );
        offset += sz;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let len_le = (header_bytes.len() as u64).to_le_bytes();
    let mut buf = Vec::with_capacity(8 + header_bytes.len() + offset as usize);
    buf.extend_from_slice(&len_le);
    buf.extend_from_slice(&header_bytes);
    buf.resize(8 + header_bytes.len() + offset as usize, 0);
    std::fs::write(path, buf).unwrap();
}

fn qwen4_config_json(has_vision_config: bool, layers: u64, hidden: u64) -> String {
    let vis = if has_vision_config {
        r#""vision_config": {"depth": 27},"#
    } else {
        ""
    };
    format!(
        r#"{{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "language_model_only": false,
          {vis}
          "text_config": {{
            "model_type": "qwen4_moe_text",
            "hidden_size": {hidden},
            "vocab_size": 248320,
            "num_hidden_layers": {layers},
            "full_attention_interval": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "ple_layer_ids": [2]
          }}
        }}"#
    )
}

#[test]
fn cli_parses_menubar_flags_and_rejects_conflicts() {
    let plain = parse_serve_with_env(&["--serve", "--model", "/m", "--port", "18661"], empty_env)
        .expect("plain parse");
    assert_eq!(plain.menubar, None);

    let on = parse_serve_with_env(
        &["--serve", "--model", "/m", "--port", "18661", "--menubar"],
        empty_env,
    )
    .expect("--menubar");
    assert_eq!(on.menubar, Some(true));

    let off = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "18661",
            "--no-menubar",
        ],
        empty_env,
    )
    .expect("--no-menubar");
    assert_eq!(off.menubar, Some(false));

    let conflict = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "18661",
            "--menubar",
            "--no-menubar",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(conflict, CliError::BadValue("--no-menubar".to_owned()));

    let dup = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "18661",
            "--menubar",
            "--menubar",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(dup, CliError::BadValue("--menubar".to_owned()));
}

#[test]
fn catalog_discovery_and_family_safe_switching_round_trip() {
    let tmp = TempDir::new().unwrap();
    let packs = tmp.path().join("packs");
    std::fs::create_dir_all(&packs).unwrap();

    // 1. Inkling 2 pack with local dflash2/
    let ink_dir = packs.join("inkling2-hrnax-speed-v1");
    std::fs::create_dir_all(ink_dir.join("dflash2")).unwrap();
    std::fs::write(
        ink_dir.join("config.json"),
        r#"{"model_type":"inkling2_loop","text_config":{"hidden_size":2304,"vocab_size":201024,"num_hidden_layers":24}}"#,
    )
    .unwrap();
    write_safetensors(&ink_dir.join("model.safetensors"), &[("layer.0.w", 4096)]);
    std::fs::write(
        ink_dir.join("dflash2/config.json"),
        r#"{"architectures":["DFlash2DraftModel"],"hidden_size":2304,"vocab_size":201024}"#,
    )
    .unwrap();
    assert!(!is_toy_pack(&ink_dir));

    // 2. Qwen4 HR-NAX text-only pack (vision_config in JSON, 0 vision tensors, no bundled PLE)
    let q4_s1 = packs.join("qwen4-35b-a3b-hrnax-s1-final");
    std::fs::create_dir_all(&q4_s1).unwrap();
    std::fs::write(q4_s1.join("config.json"), qwen4_config_json(true, 40, 2048)).unwrap();
    write_safetensors(
        &q4_s1.join("model.safetensors"),
        &[("model.language_model.layers.0.w", 8192)],
    );

    // 3. Qwen4 HR-NAX VL pack (has vision tensor, still needs external PLE)
    let q4_vl = packs.join("qwen4-35b-a3b-hrnax-s1-final-vl");
    std::fs::create_dir_all(&q4_vl).unwrap();
    std::fs::write(q4_vl.join("config.json"), qwen4_config_json(true, 40, 2048)).unwrap();
    write_safetensors(
        &q4_vl.join("model.safetensors"),
        &[
            ("model.language_model.layers.0.w", 8192),
            ("model.visual.blocks.0.w", 1024),
        ],
    );

    // 4. Qwen4 BF16 pack (bundled PLE + vision + MTP)
    let q4_bf16 = packs.join("qwen4-35b-a3b-bf16");
    std::fs::create_dir_all(&q4_bf16).unwrap();
    std::fs::write(
        q4_bf16.join("config.json"),
        qwen4_config_json(true, 40, 2048),
    )
    .unwrap();
    write_safetensors(
        &q4_bf16.join("model.safetensors"),
        &[
            ("model.language_model.layers.0.w", 16384),
            ("model.visual.blocks.0.w", 2048),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                4096,
            ),
            ("mtp.fc_embedding.weight", 512),
        ],
    );

    // 5. Sibling Qwen4 DFlash2 drafter + non-model adapter dir
    let drafter_dir = packs.join("qwen4-35b-a3b-dflash2");
    std::fs::create_dir_all(&drafter_dir).unwrap();
    std::fs::write(
        drafter_dir.join("config.json"),
        r#"{"model_type":"qwen3","architectures":["DFlash2DraftModel"],"hidden_size":2048,"vocab_size":248320}"#,
    )
    .unwrap();
    write_safetensors(&drafter_dir.join("model.safetensors"), &[("d.w", 1024)]);

    std::fs::create_dir_all(packs.join("qwen4-35b-loop-adapter")).unwrap();

    // 6. External PLE files (BF16 + Q8)
    let ple_bf16 = packs.join("ple_ngram_bf16.safetensors");
    let ple_q8 = packs.join("ple_ngram_q8.safetensors");
    write_safetensors(&ple_bf16, &[("ple.w", 2048)]);
    write_safetensors(&ple_q8, &[("ple.w", 1024)]);

    // 7. Toy pack check
    let toy_dir = tmp.path().join("toy-q4");
    std::fs::create_dir_all(&toy_dir).unwrap();
    std::fs::write(toy_dir.join("config.json"), qwen4_config_json(false, 2, 64)).unwrap();
    assert!(is_toy_pack(&toy_dir));

    let catalog = discover_catalog_in(std::slice::from_ref(&packs), &[], None, None);
    let ids: Vec<&str> = catalog.models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "qwen4-35b-a3b-bf16",
            "qwen4-35b-a3b-hrnax-s1-final",
            "qwen4-35b-a3b-hrnax-s1-final-vl",
            "inkling2-hrnax-speed-v1",
        ]
    );
    assert_eq!(
        catalog
            .ple_tables
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        vec!["ple_ngram_bf16.safetensors", "ple_ngram_q8.safetensors"]
    );
    assert_eq!(catalog.drafters.len(), 1);
    assert_eq!(catalog.drafters[0].name, "qwen4-35b-a3b-dflash2");

    let m_bf16 = inspect_model(&q4_bf16).unwrap();
    assert_eq!(m_bf16.family, ModelFamily::Qwen4);
    assert!(m_bf16.has_vision);
    assert!(!m_bf16.needs_disable_vision);
    assert!(!m_bf16.needs_external_ple);
    assert_eq!(m_bf16.bundled_ple_bytes, 4096);
    assert_eq!(m_bf16.vision_bytes, 2048);

    let m_s1 = inspect_model(&q4_s1).unwrap();
    assert!(!m_s1.has_vision);
    assert!(m_s1.needs_disable_vision);
    assert!(m_s1.needs_external_ple);

    let m_vl = inspect_model(&q4_vl).unwrap();
    assert!(m_vl.has_vision);
    assert!(!m_vl.needs_disable_vision);
    assert!(m_vl.needs_external_ple);

    let m_ink = inspect_model(&ink_dir).unwrap();
    assert_eq!(m_ink.family, ModelFamily::Inkling2);
    assert!(m_ink.has_local_drafter);
    assert!(catalog.compatible_drafter(&m_ink).is_none());
    assert_eq!(
        catalog.compatible_drafter(&m_s1).map(|d| d.name.as_str()),
        Some("qwen4-35b-a3b-dflash2")
    );

    // Start from Inkling args (with prefix-cache-disk 16GB, bf16 kv, f16 act)
    let ink_args = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            ink_dir.to_str().unwrap(),
            "--port",
            "18661",
            "--max-concurrent",
            "4",
            "--ctx-size",
            "262144",
            "--kv-dtype",
            "bf16",
            "--act-dtype",
            "f16",
            "--prefix-cache-disk",
            "16GB",
            "--max-resident-mem",
            "72GB",
        ],
        empty_env,
    )
    .unwrap();

    let mut remembered = RememberedInklingPrefs::default();
    remembered.record_from(&ink_args);

    // Switch Inkling -> Qwen4 S1 text-only (preserves --prefix-cache-disk across families!)
    let s1_args = plan_model_switch(&ink_args, &m_s1, &catalog, &remembered, None).unwrap();
    assert_eq!(s1_args.served_id, "qwen4-35b-a3b-hrnax-s1-final");
    assert_eq!(s1_args.prefix_cache_disk_bytes, Some(16 * GIB));
    assert_eq!(s1_args.prefix_cache_disk_dir, None);
    assert_eq!(s1_args.act_dtype, None);
    assert_eq!(s1_args.kv_dtype, Some(KvDtype::Q8));
    assert!(s1_args.disable_vision_explicit);
    assert_eq!(s1_args.ple_mode, PleMode::Mmap);
    assert_eq!(s1_args.ple_path.as_deref(), Some(ple_bf16.as_path()));
    assert_eq!(s1_args.drafter_path.as_deref(), Some(drafter_dir.as_path()));

    // Switch Qwen4 S1 -> Qwen4 S1 VL (vision enabled, preserves --prefix-cache-disk!)
    let vl_args = plan_model_switch(&s1_args, &m_vl, &catalog, &remembered, None).unwrap();
    assert_eq!(vl_args.prefix_cache_disk_bytes, Some(16 * GIB));
    assert_eq!(vl_args.prefix_cache_disk_dir, None);
    assert!(!vl_args.disable_vision_explicit);
    assert_eq!(vl_args.ple_path.as_deref(), Some(ple_bf16.as_path()));
    assert_eq!(vl_args.drafter_path.as_deref(), Some(drafter_dir.as_path()));

    // Switch Qwen4 S1 VL -> Qwen4 BF16 (bundled PLE -> clears ple_path, preserves --prefix-cache-disk!)
    let bf16_args = plan_model_switch(&vl_args, &m_bf16, &catalog, &remembered, None).unwrap();
    assert_eq!(bf16_args.prefix_cache_disk_bytes, Some(16 * GIB));
    assert_eq!(bf16_args.prefix_cache_disk_dir, None);
    assert!(!bf16_args.disable_vision_explicit);
    assert_eq!(bf16_args.ple_path, None);
    assert_eq!(
        bf16_args.drafter_path.as_deref(),
        Some(drafter_dir.as_path())
    );

    // Switch Qwen4 -> back to Inkling 2 (preserves prefix-cache-disk 16GB & restores act-dtype f16!)
    let back_ink = plan_model_switch(&bf16_args, &m_ink, &catalog, &remembered, None).unwrap();
    assert_eq!(back_ink.served_id, "inkling2-hrnax-speed-v1");
    assert_eq!(back_ink.prefix_cache_disk_bytes, Some(16 * GIB));
    assert_eq!(back_ink.prefix_cache_disk_dir, None);
    assert_eq!(back_ink.act_dtype, Some(ActDtype::F16));
    assert_eq!(back_ink.ple_path, None);
    assert_eq!(back_ink.drafter_path, None);
    assert!(!back_ink.disable_vision_explicit);

    // Missing external PLE returns MissingExternalPle error
    let empty_ple_catalog = serve::menubar::CatalogSnapshot {
        models: catalog.models.clone(),
        ple_tables: Vec::new(),
        drafters: catalog.drafters.clone(),
    };
    let err =
        plan_model_switch(&ink_args, &m_s1, &empty_ple_catalog, &remembered, None).unwrap_err();
    assert_eq!(
        err,
        ModelSwitchError::MissingExternalPle("qwen4-35b-a3b-hrnax-s1-final".to_owned())
    );
}

#[test]
fn bridge_actions_and_parsing_helpers() {
    assert_eq!(parse_context_tokens("128K"), Some(131_072));
    assert_eq!(parse_context_tokens("1M"), Some(1_048_576));
    assert_eq!(parse_context_tokens("200,000"), Some(200_000));
    assert_eq!(parse_context_tokens("0"), None);
    assert_eq!(parse_resident_mem_gb("72GB"), Some(72));
    assert_eq!(parse_resident_mem_gb("96 GiB"), Some(96));
    assert_eq!(parse_resident_mem_gb("0"), None);

    let tmp = TempDir::new().unwrap();
    let m1 = tmp.path().join("model-a");
    let m2 = tmp.path().join("model-b");
    std::fs::create_dir_all(&m1).unwrap();
    std::fs::create_dir_all(&m2).unwrap();
    std::fs::write(
        m1.join("config.json"),
        r#"{"model_type":"inkling2_loop","text_config":{"hidden_size":2304,"num_hidden_layers":24}}"#,
    )
    .unwrap();
    write_safetensors(&m1.join("model.safetensors"), &[("w", 1024)]);
    std::fs::write(
        m2.join("config.json"),
        r#"{"model_type":"inkling2_loop","text_config":{"hidden_size":2304,"num_hidden_layers":24}}"#,
    )
    .unwrap();
    write_safetensors(&m2.join("model.safetensors"), &[("w", 1024)]);

    let args: ServeArgs = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            m1.to_str().unwrap(),
            "--port",
            "18661",
            "--max-concurrent",
            "2",
            "--ctx-size",
            "131072",
        ],
        empty_env,
    )
    .unwrap();

    let metrics = Arc::new(Metrics::with_footprint_fn(
        args.ctx_size,
        args.max_concurrent,
        || Some(24 * GIB),
    ));
    let state = Arc::new(AppState::new(args.served_id.clone(), None, metrics));
    let (tx, rx) = channel();
    let bridge = MenubarBridge::new(args, Arc::clone(&state), tx);

    let snap = bridge.snapshot_json();
    assert_eq!(snap["phase"], "loading");
    assert_eq!(snap["staged"]["model_id"], "model-a");
    assert_eq!(snap["staged"]["slots"], 2);

    // Stage-only model select does not emit MenuCommand::Load.
    let stage_reply = bridge.handle_action_json(
        &json!({
            "action": "select_model",
            "path": m2.to_string_lossy(),
            "stage_only": true
        })
        .to_string(),
    );
    assert_eq!(stage_reply["ok"], true);
    assert_eq!(stage_reply["loaded"], false);
    assert!(rx.try_recv().is_err());

    let snap2 = bridge.snapshot_json();
    assert_eq!(snap2["staged"]["model_id"], "model-b");

    // Pause action emits MenuCommand::Pause.
    let pause_reply = bridge.handle_action_json(r#"{"action":"pause"}"#);
    assert_eq!(pause_reply["ok"], true);
    assert!(matches!(rx.try_recv().unwrap(), MenuCommand::Pause));
    bridge.set_transition(None);

    // Configure launch with mode=start updates slots/ctx/budget and emits Load.
    let cfg_reply = bridge.handle_action_json(
        r#"{"action":"configure_launch","slots_str":"4","ctx_str":"256K","mem_str":"96GB","mode":"start"}"#,
    );
    assert_eq!(cfg_reply["ok"], true);
    match rx.try_recv().unwrap() {
        MenuCommand::Load(next) => {
            assert_eq!(next.served_id, "model-b");
            assert_eq!(next.max_concurrent, 4);
            assert_eq!(next.ctx_size, 262_144);
            assert_eq!(next.max_resident_mem_bytes, Some(96 * GIB));
        }
        other => panic!("expected Load, got {other:?}"),
    }

    // Quit action emits MenuCommand::Quit.
    let quit_reply = bridge.handle_action_json(r#"{"action":"quit"}"#);
    assert_eq!(quit_reply["ok"], true);
    assert!(matches!(rx.try_recv().unwrap(), MenuCommand::Quit));
}

#[tokio::test]
async fn http_state_transitions_through_paused_and_reload() {
    let args1 = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/tmp/inkling2-hrnax-speed-v1",
            "--port",
            "18661",
            "--max-concurrent",
            "4",
            "--ctx-size",
            "262144",
        ],
        empty_env,
    )
    .unwrap();
    let args2 = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/tmp/qwen4-35b-a3b-hrnax-s1-final-vl",
            "--port",
            "18661",
            "--max-concurrent",
            "2",
            "--ctx-size",
            "131072",
            "--max-resident-mem",
            "48GB",
        ],
        empty_env,
    )
    .unwrap();

    let metrics = Arc::new(Metrics::with_footprint_fn(
        args1.ctx_size,
        args1.max_concurrent,
        || Some(1024),
    ));
    let state = Arc::new(AppState::new(args1.served_id.clone(), None, metrics));
    let app = router(Arc::clone(&state));

    // Pause -> /health is 503 paused, /v1/models shows state=paused, /v1/chat/completions returns 503 model_paused.
    state.set_paused(None);
    assert_eq!(state.state(), ServeState::Paused);

    let resp = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["status"], "paused");

    let chat_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"inkling2-hrnax-speed-v1","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let chat_body = chat_resp.into_body().collect().await.unwrap().to_bytes();
    let cv: Value = serde_json::from_slice(&chat_body).unwrap();
    assert_eq!(cv["error"]["code"], "model_paused");

    // Reload to Qwen4 S1 VL -> /v1/models and /stats immediately reflect new model, slots, ctx, budget.
    state.begin_reload(&args2);
    assert_eq!(state.state(), ServeState::Loading);
    assert_eq!(state.served_id(), "qwen4-35b-a3b-hrnax-s1-final-vl");

    let stats_resp = app
        .clone()
        .oneshot(Request::get("/stats").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(stats_resp.status(), StatusCode::OK);
    let sb = stats_resp.into_body().collect().await.unwrap().to_bytes();
    let sv: Value = serde_json::from_slice(&sb).unwrap();
    assert_eq!(sv["state"], "loading");
    assert_eq!(sv["model"], "qwen4-35b-a3b-hrnax-s1-final-vl");
    assert_eq!(sv["config"]["slots"], 2);
    assert_eq!(sv["config"]["ctx_size"], 131_072);
    assert_eq!(sv["config"]["mem_budget_bytes"], 48 * GIB);
}
