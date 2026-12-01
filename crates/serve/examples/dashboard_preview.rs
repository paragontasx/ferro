//! Preview `/dashboard` with no model: the scripted test core (`fixtures/packs/script`) behind the
//! real router, on loopback, with a small built-in load so the numbers move.
//!
//! ```text
//! cargo run --profile test -p serve --features script-engine --example dashboard_preview -- [--port 18655]
//!     [--slots 2] [--no-load] [--no-info] [--key-env VAR]
//! ```
//!
//! then open `http://127.0.0.1:18655/dashboard`. The answers are scripted text and the token
//! rates are set by the script's delays, not by any model. The memory bill, the budget and the
//! dtypes are fixed fake values (the pack name says so); `--no-info` leaves them out, as for a
//! run whose load reports none. Prompt reuse is fake too: the script core is told to report the
//! common prefix with the prompt each slot last began with as cached (`fake_prefix_reuse`), so the
//! KV cache hit rate and the "with cache" prefill speed move; nothing is really kept. Needs the
//! `script-engine` feature, so it is never part of the release binary. Always binds 127.0.0.1.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serve::cli::ApiKey;
use serve::engine_thread::EngineHandle;
use serve::http::stats::{BootInfo, MemBill, RunInfo, run_sampler};
use serve::http::{AppState, PromptKit, router};
use serve::metrics::Metrics;
use serve::script_core::{ScriptCore, ScriptRule, ScriptSpec};
use serve::tokenizer::stop_ids_from_dir;
use tokenizers::Tokenizer;
use tower::ServiceExt;

const SERVED: &str = "dashboard-preview-script";
const CTX: u64 = 32_768;
const GIB: u64 = 1 << 30;

struct Opts {
    port: u16,
    slots: usize,
    load: bool,
    info: bool,
    key_env: Option<String>,
}

fn opts() -> Result<Opts, String> {
    let mut o = Opts {
        port: 18655,
        slots: 2,
        load: true,
        info: true,
        key_env: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--port" => o.port = next(&mut it, "--port")?,
            "--slots" => o.slots = next(&mut it, "--slots")?,
            "--no-load" => o.load = false,
            "--no-info" => o.info = false,
            "--key-env" => o.key_env = Some(next(&mut it, "--key-env")?),
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    if !(1..=8).contains(&o.slots) {
        return Err("--slots must be 1..=8".into());
    }
    Ok(o)
}

fn next<T: std::str::FromStr>(
    it: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<T, String> {
    it.next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn pack() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script")
}

/// The fixture script plus one slow, long rule the load uses (at most 50 tok/s per slot), with
/// fake prefix reuse on.
fn spec() -> ScriptSpec {
    let text = std::fs::read_to_string(pack().join("script.json")).expect("read script.json");
    let mut spec: ScriptSpec = serde_json::from_str(&text).expect("parse script.json");
    let emit = format!(
        "<|message_model|><|content_thinking|>{}<|end_message|><|message_model|><|content_text|>{}<|end_message|><|content_model_end_sampling|>",
        "weighing the options carefully ".repeat(2),
        "here is a scripted answer for the preview ".repeat(3),
    );
    spec.rules.insert(
        0,
        ScriptRule {
            when: "@@preview@@".into(),
            emit: Some(emit),
            rows: None,
            ms_per_token: Some(20),
            fail_at: None,
            panic_at: None,
        },
    );
    spec.prefill_ms_per_chunk = 25;
    spec.queue_depth = Some(8);
    spec.queue_wait_ms = Some(120_000);
    spec.fake_prefix_reuse = true;
    spec
}

/// A tiny xorshift: the load only needs variety, not quality.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n.max(1)
    }
}

/// One request every 4–9 s: mostly the slow rule with a prompt of varied length, sometimes
/// streamed, now and then a scripted engine failure so the table shows an error row.
async fn load(app: Router, bearer: Option<String>) {
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x9e37_79b9, |d| d.as_nanos() as u64)
        | 1;
    let mut rng = Rng(seed);
    loop {
        tokio::time::sleep(Duration::from_millis(4000 + rng.below(5000))).await;
        let words = 20 + rng.below(600) as usize;
        let tag = if rng.below(15) == 0 {
            "@@boom@@"
        } else {
            "@@preview@@"
        };
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": format!("{tag} {}", "lorem ".repeat(words))}],
            "stream": rng.below(2) == 0,
        });
        let mut req =
            Request::post("/v1/chat/completions").header("content-type", "application/json");
        if let Some(b) = &bearer {
            req = req.header("authorization", b.as_str());
        }
        let req = req.body(Body::from(body.to_string())).expect("request");
        let app = app.clone();
        tokio::spawn(async move {
            let resp = app.oneshot(req).await.unwrap_or_else(|e| match e {});
            let _ = resp.into_body().collect().await;
        });
    }
}

fn main() {
    let o = match opts() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("dashboard_preview: {e}");
            std::process::exit(2);
        }
    };
    let key = match &o.key_env {
        Some(var) => match std::env::var(var) {
            Ok(v) if !v.is_empty() => Some(v),
            _ => {
                eprintln!("dashboard_preview: ${var} is not set");
                std::process::exit(2);
            }
        },
        None => None,
    };
    let spec = spec();
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).expect("tokenizer");
    let stops = stop_ids_from_dir(&pack()).expect("stop ids");
    let sched = spec.sched_config();
    let core = ScriptCore::from_spec(spec, tok, stops, CTX, o.slots).with_chunk_size(256);
    let metrics = Arc::new(Metrics::new(CTX, o.slots));
    let engine = EngineHandle::spawn_with_core(core, sched, Arc::clone(&metrics));
    let kit = PromptKit::from_pack_dir(&pack(), CTX, None).expect("prompt kit");
    let has_key = key.is_some();
    let bearer = key.as_ref().map(|k| format!("Bearer {k}"));
    let state = Arc::new(
        AppState::new(
            SERVED.to_owned(),
            key.map(ApiKey::new),
            Arc::clone(&metrics),
        )
        .with_run_info(RunInfo {
            pack: if o.info {
                "script (preview, no model; fake bill, dtypes and cache reuse)".into()
            } else {
                "script (preview, no model; fake cache reuse)".into()
            },
            kv_dtype: None,
            act_dtype: None,
            drafter_dtype: None,
            drafter: false,
            prefill_chunk: 256,
            prefix_disk: false,
            mem_budget_bytes: o.info.then_some(48 * GIB),
        }),
    );
    if o.info {
        // Fake: shaped like a real Inkling bill so every part of the memory card shows.
        state.set_boot_info(BootInfo {
            kv_dtype: Some("q8"),
            act_dtype: Some("f16"),
            drafter_dtype: Some("i8"),
            drafter: true,
            bill: Some(MemBill::from_terms([
                ("weights.text", 15 * GIB),
                ("kv.full", 18 * GIB),
                ("checkpoints", GIB),
                ("scratch.text", 3 * GIB),
                ("safety", GIB),
            ])),
        });
    }
    state.set_ready(kit.into_serving(engine.scheduler()));
    let app = router(Arc::clone(&state));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    rt.block_on(async move {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, o.port));
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .unwrap_or_else(|e| {
                eprintln!("dashboard_preview: cannot listen on {addr}: {e}");
                std::process::exit(1);
            });
        eprintln!(
            "dashboard_preview: open http://{addr}/dashboard  (scripted core, {} slot(s), load {}, fake info {}, fake cache reuse on, key {})",
            o.slots,
            if o.load { "on" } else { "off" },
            if o.info { "on" } else { "off" },
            if has_key { "required" } else { "none" },
        );
        tokio::spawn(run_sampler(Arc::clone(&state)));
        if o.load {
            tokio::spawn(load(app.clone(), bearer));
        }
        let _ = axum::serve(listener, app).await;
    });
    drop(engine);
}
