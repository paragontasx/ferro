//! HTTP image parts, placeholder expansion, `Core::media`, and hash
//! prefix isolation over `/v1/chat/completions`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use chat::family::Inkling2;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use serve::engine_thread::EngineHandle;
use serve::http::{AppState, PromptKit, router};
use serve::metrics::Metrics;
use serve::sched::SchedConfig;
use serve::seam::{Core, CoreError, CoreInfo, Keep, MediaItem, Row, Run, Step};
use tower::ServiceExt;

const SERVED: &str = "inkling2-mini-hrnax";
const PLACEHOLDER_ID: u32 = 200_054;
const END_SAMPLING_ID: u32 = 200_006;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn inkling_pack(dir: &Path) {
    for (from, to) in [
        ("fixtures/tok/inkling2-toy/tokenizer.json", "tokenizer.json"),
        (
            "fixtures/tok/inkling2-toy/generation_config.json",
            "generation_config.json",
        ),
        (
            "fixtures/chat/inkling2_chat_template.jinja",
            "chat_template.jinja",
        ),
    ] {
        std::fs::copy(repo().join(from), dir.join(to)).unwrap();
    }
}

fn encode_b64(bytes: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
        let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            T[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn fixture_data_url(file: &str, mime: &str) -> String {
    let bytes = std::fs::read(repo().join("fixtures/inkling2/vision/images").join(file)).unwrap();
    format!("data:{mime};base64,{}", encode_b64(&bytes))
}

/// Minimal valid PNG header with arbitrary `(width, height)` to test the 4096 px size refusal
/// without allocating gigabytes of pixels.
fn png_header_only(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    let crc = crc32(&ihdr);
    out.extend_from_slice(&13u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc.to_be_bytes());
    // Empty IDAT so `png::Decoder::read_info()` stops at IDAT and hands the header to `check_size`.
    let idat_crc = crc32(b"IDAT");
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&idat_crc.to_be_bytes());
    // Minimal IEND chunk.
    let iend_crc = crc32(b"IEND");
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(b"IEND");
    out.extend_from_slice(&iend_crc.to_be_bytes());
    out
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[derive(Clone, Debug)]
struct RecordedCall {
    prompt: Vec<u32>,
    media: Vec<MediaItem>,
}

struct DummyRow(u32);
impl Row for DummyRow {
    fn argmax(&self) -> Result<u32, CoreError> {
        Ok(self.0)
    }
    fn logits(&self) -> Result<&[f32], CoreError> {
        Err(CoreError::NoLogits(0))
    }
}

/// Recording core that captures `(prompt, media)` handed to `begin_with_media` and immediately
/// emits `<|content_model_end_sampling|>` so HTTP requests finish cleanly with zero GPU work.
struct MediaSpyCore {
    info: CoreInfo,
    recorded: Arc<Mutex<Vec<RecordedCall>>>,
    held: u64,
}

impl Core for MediaSpyCore {
    fn info(&self) -> CoreInfo {
        self.info.clone()
    }

    fn begin(&mut self, _slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        self.held = 0;
        self.recorded.lock().unwrap().push(RecordedCall {
            prompt: prompt.to_vec(),
            media: Vec::new(),
        });
        Ok(0)
    }

    fn media(&mut self, _slot: usize, items: &[MediaItem]) -> Result<(), CoreError> {
        if let Some(last) = self.recorded.lock().unwrap().last_mut() {
            last.media = items.to_vec();
        }
        Ok(())
    }

    fn prefill(&mut self, _slot: usize, ids: &[u32], _last: bool) -> Result<(), CoreError> {
        self.held += ids.len() as u64;
        Ok(())
    }

    fn decode(&mut self, _slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        match step {
            Step::Force(ids) => Ok(ids.to_vec()),
            Step::Choose {
                chooser,
                prior,
                pos,
            } => {
                let row = DummyRow(END_SAMPLING_ID);
                let tok = chooser.choose(pos, prior, &row)?;
                Ok(vec![tok])
            }
        }
    }

    fn end(&mut self, _slot: usize, _keep: Keep) -> Result<(), CoreError> {
        self.held = 0;
        Ok(())
    }

    fn held(&self, _slot: usize) -> u64 {
        self.held
    }
}

struct SpyApp {
    router: Router,
    recorded: Arc<Mutex<Vec<RecordedCall>>>,
    _engine: EngineHandle,
    _dir: tempfile::TempDir,
}

fn spy_app(ctx_size: u64) -> SpyApp {
    let dir = tempfile::tempdir().unwrap();
    inkling_pack(dir.path());
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let core = MediaSpyCore {
        info: CoreInfo {
            vocab_rows: 200_058,
            defined_vocab: 200_058,
            ctx_size,
            slots: 1,
            chunk: 2048,
            stop_ids: vec![END_SAMPLING_ID],
        },
        recorded: Arc::clone(&recorded),
        held: 0,
    };
    let metrics = Arc::new(Metrics::new(ctx_size, 1));
    let engine = EngineHandle::spawn_with_core(core, SchedConfig::default(), Arc::clone(&metrics));
    let kit = PromptKit::from_pack_dir_for(dir.path(), ctx_size, None, &Inkling2).unwrap();
    let state = Arc::new(AppState::new(SERVED.to_owned(), None, metrics));
    state.set_ready(kit.into_serving(engine.scheduler()));
    SpyApp {
        router: router(state),
        recorded,
        _engine: engine,
        _dir: dir,
    }
}

async fn post(router: &Router, body: Value) -> (StatusCode, Value) {
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    (status, v)
}

#[tokio::test]
async fn http_image_refusals_are_400_by_name_and_never_echo_bytes() {
    let app = spy_app(4096);
    let oversized_png = format!(
        "data:image/png;base64,{}",
        encode_b64(&png_header_only(4097, 1))
    );
    let gif_bytes_as_png = format!("data:image/png;base64,{}", encode_b64(b"GIF89a......"));
    let secret = "DO_NOT_ECHO_THESE_SECRET_BYTES";
    let bad_b64 = format!("data:image/png;base64,{secret}@@@");

    let cases: &[(Value, &str, &str, &str)] = &[
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}}
            ]}]}),
            "invalid_value",
            "messages[0].content[1].image_url.url",
            "http(s)",
        ),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://127.0.0.1/pic.png"}}
            ]}]}),
            "invalid_value",
            "messages[0].content[0].image_url.url",
            "http(s)",
        ),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/gif;base64,R0lGODlh"}}
            ]}]}),
            "invalid_value",
            "messages[0].content[0].image_url.url",
            "image/gif",
        ),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png,notbase64"}}
            ]}]}),
            "invalid_value",
            "messages[0].content[0].image_url.url",
            "base64",
        ),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": bad_b64}}
            ]}]}),
            "invalid_value",
            "messages[0].content[0].image_url.url",
            "base64",
        ),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": gif_bytes_as_png}}
            ]}]}),
            "invalid_value",
            "messages[0].content[0].image_url.url",
            "not PNG, JPEG or WebP",
        ),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": oversized_png}}
            ]}]}),
            "invalid_value",
            "messages[0].content[0].image_url.url",
            "4096",
        ),
        (
            json!({"messages": [{"role": "assistant", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}]}),
            "invalid_value",
            "messages[0].content[0]",
            "user and tool",
        ),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "image"}
            ]}]}),
            "unsupported_content",
            "messages[0].content",
            "image",
        ),
    ];

    for (body, code, param, needle) in cases {
        let (status, v) = post(&app.router, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {v}");
        assert_eq!(v["error"]["code"], *code, "{body} -> {v}");
        assert_eq!(v["error"]["param"], *param, "{body} -> {v}");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains(needle), "{body}: `{msg}` lacks `{needle}`");
        assert!(!msg.contains(secret), "leaked payload in error: {msg}");
    }
    assert!(
        app.recorded.lock().unwrap().is_empty(),
        "rejected before core"
    );
}

#[tokio::test]
async fn http_decodes_png_jpeg_webp_and_expands_placeholders() {
    let app = spy_app(4096);
    let png_url = fixture_data_url("tower_odd.png", "image/png"); // 41x79 -> 4 tokens
    let jpg_url = fixture_data_url("jpeg_420_97x53.jpeg", "image/jpeg"); // 97x53 -> 6 tokens
    let webp_url = fixture_data_url("webp_lossless_17x3.webp", "image/webp"); // 17x3 -> 1 token

    let (status, v) = post(
        &app.router,
        json!({
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "literal <|unused_200054|> text"},
                    {"type": "image_url", "image_url": {"url": png_url}},
                    {"type": "image_url", "image_url": {"url": jpg_url}}
                ]},
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "crop", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "image_url", "image_url": {"url": webp_url}}
                ]}
            ],
            "temperature": 0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");

    let calls = app.recorded.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let call = &calls[0];
    assert_eq!(call.media.len(), 3);
    assert_eq!(
        v["usage"]["prompt_tokens"].as_u64(),
        Some(call.prompt.len() as u64)
    );

    // Every MediaItem matches its decoded dimensions and sits on exact consecutive placeholder ids.
    let expected = [(41u32, 79u32, 4usize), (97, 53, 6), (17, 3, 1)];
    let mut total_ph = 0usize;
    for (item, &(h, w, toks)) in call.media.iter().zip(&expected) {
        assert_eq!((item.rows, item.cols), (h, w));
        assert_eq!(item.pixels.len(), h as usize * w as usize * 3);
        let p0 = item.first_pos as usize;
        assert!(
            call.prompt[p0..p0 + toks]
                .iter()
                .all(|&id| id == PLACEHOLDER_ID),
            "span {p0}..{} must be placeholder ids",
            p0 + toks
        );
        total_ph += toks;
    }
    // Caller's literal "<|unused_200054|>" must NOT have produced any extra placeholder id.
    let actual_ph = call
        .prompt
        .iter()
        .filter(|&&id| id == PLACEHOLDER_ID)
        .count();
    assert_eq!(actual_ph, total_ph);
}

#[tokio::test]
async fn http_rejects_images_exceeding_context_size() {
    // 97x53 = 6 image tokens; with ctx_size = 5 it must fail with 400 context_length_exceeded.
    let app = spy_app(5);
    let jpg_url = fixture_data_url("jpeg_420_97x53.jpeg", "image/jpeg");
    let (status, v) = post(
        &app.router,
        json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": jpg_url}}
            ]}],
            "temperature": 0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["code"], "context_length_exceeded");
}

#[test]
fn media_default_takes_no_images_and_refuses_any() {
    struct Plain;
    impl Core for Plain {
        fn info(&self) -> CoreInfo {
            unimplemented!()
        }
        fn begin(&mut self, _: usize, _: &[u32]) -> Result<usize, CoreError> {
            Ok(0)
        }
        fn prefill(&mut self, _: usize, _: &[u32], _: bool) -> Result<(), CoreError> {
            Ok(())
        }
        fn decode(&mut self, _: usize, _: Step<'_>) -> Result<Run, CoreError> {
            Ok(vec![0])
        }
        fn end(&mut self, _: usize, _: Keep) -> Result<(), CoreError> {
            Ok(())
        }
        fn held(&self, _: usize) -> u64 {
            0
        }
    }

    let mut core = Plain;
    core.media(0, &[]).unwrap();
    let img = MediaItem {
        first_pos: 3,
        rows: 1,
        cols: 1,
        pixels: vec![0, 0, 0, 255],
        sha256: [7u8; 32],
    };
    let e = core.media(1, &[img.clone(), img]).unwrap_err();
    assert!(matches!(
        e,
        CoreError::MediaUnsupported { slot: 1, count: 2 }
    ));
    assert_eq!(
        e.to_string(),
        "slot 1: this model takes no images (2 given)"
    );
}
