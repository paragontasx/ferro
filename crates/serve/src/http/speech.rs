#![forbid(unsafe_code)]
//! OpenAI-compatible & Lowatt drop-in HTTP router for Kokoro-82M TTS (`/v1/audio/speech`).
//!
//! Endpoints:
//! - `GET /health`
//! - `GET /v1/models` and `GET /v1/models/{id}`
//! - `POST /v1/audio/speech`
//! - `GET /metrics`

use std::sync::Arc;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderName, HeaderValue, Method, Response, StatusCode, header};
use chat::types::ApiError;
use serde_json::{Value, json};

use crate::cli::{ApiKey, MAX_LIVE_SPEED, MIN_LIVE_SPEED};
use crate::http::{BODY_LIMIT, auth, body_read_error, error, json_response};
use crate::metrics::PROMETHEUS_CONTENT_TYPE;
use crate::tts_core::{
    SpeechInputFormat, SpeechOutput, SpeechRequest, SpeechResponseFormat, TtsCore, TtsError,
};

/// Shared HTTP state for the standalone Kokoro TTS server.
pub struct SpeechAppState {
    pub core: Arc<TtsCore>,
    pub key: Option<ApiKey>,
    pub max_body_bytes: usize,
}

impl SpeechAppState {
    pub fn new(core: Arc<TtsCore>, key: Option<ApiKey>) -> Self {
        Self {
            core,
            key,
            max_body_bytes: BODY_LIMIT,
        }
    }

    pub fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = max_body_bytes;
        self
    }
}

/// Build the Axum router serving standalone Kokoro-82M endpoints.
pub fn speech_router(state: Arc<SpeechAppState>) -> Router {
    Router::new().fallback(dispatch).with_state(state)
}

enum SpeechRoute {
    Health,
    Models,
    Model(String),
    Speech,
    Metrics,
}

async fn dispatch(State(state): State<Arc<SpeechAppState>>, req: Request) -> Response<Body> {
    if !auth::authorized(state.key.as_ref(), req.headers()) {
        let mut resp = error::response(&ApiError::invalid_api_key());
        if *req.method() == Method::HEAD {
            *resp.body_mut() = Body::empty();
        }
        return resp;
    }

    let path = req.uri().path().to_owned();
    let method = req.method().clone();
    let (allow, route) = match path.as_str() {
        "/health" => ("GET", SpeechRoute::Health),
        "/v1/models" => ("GET", SpeechRoute::Models),
        "/v1/audio/speech" => ("POST", SpeechRoute::Speech),
        "/metrics" => ("GET", SpeechRoute::Metrics),
        p if p.starts_with("/v1/models/") && p.len() > "/v1/models/".len() => (
            "GET",
            SpeechRoute::Model(p["/v1/models/".len()..].to_owned()),
        ),
        _ => return error::response(&ApiError::not_found(&path)),
    };

    if method.as_str() != allow {
        return error::method_not_allowed(method.as_str(), allow);
    }

    match route {
        SpeechRoute::Health => handle_health(&state),
        SpeechRoute::Models => handle_models(&state),
        SpeechRoute::Model(id) => {
            if id == state.core.served_id() {
                json_response(200, &model_row(state.core.served_id()))
            } else {
                error::response(&ApiError::model_not_found(&id))
            }
        }
        SpeechRoute::Metrics => {
            let page = state.core.render_prometheus();
            let mut resp = Response::new(Body::from(page));
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
            );
            resp
        }
        SpeechRoute::Speech => {
            let limit = state.max_body_bytes;
            let body = match axum::body::to_bytes(req.into_body(), limit).await {
                Ok(b) => b,
                Err(e) => return error::response(&body_read_error(&e, limit)),
            };
            handle_speech_request(&state.core, &body).await
        }
    }
}

fn handle_health(state: &SpeechAppState) -> Response<Body> {
    let st = state.core.status();
    let body = json!({
        "ok": st.last_error.is_none(),
        "mode": "tts",
        "ttsEngine": state.core.tts_engine_str(),
        "model": state.core.served_id(),
        "voice": state.core.default_voice(),
        "speed": state.core.default_speed(),
        "ttsDtype": state.core.precision_str(),
        "loaded": st.loaded,
        "lazy": st.lazy,
        "idleUnloadSecs": st.idle_unload_secs.unwrap_or(0),
        "activeLeases": st.active_leases,
        "loadCount": st.load_count,
        "unloadCount": st.unload_count,
        "error": st.last_error,
    });
    json_response(200, &body)
}

pub(crate) fn model_row(id: &str) -> Value {
    json!({
        "id": id,
        "object": "model",
        "owned_by": "ferro",
    })
}

fn handle_models(state: &SpeechAppState) -> Response<Body> {
    let body = json!({
        "object": "list",
        "data": [model_row(state.core.served_id())],
    });
    json_response(200, &body)
}

/// Parsed request payload for `POST /v1/audio/speech` (shared by standalone Kokoro and `--voice-live`).
pub struct ParsedSpeechBody {
    pub req: SpeechRequest,
    pub model: Option<String>,
}

/// Validate and parse a `POST /v1/audio/speech` JSON body.
pub fn parse_speech_body(body: &Bytes) -> Result<ParsedSpeechBody, ApiError> {
    let v: Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::invalid_json(format!("invalid JSON body: {e}")))?;
    let Some(obj) = v.as_object() else {
        return Err(ApiError::invalid_json("request body must be a JSON object"));
    };

    let input = match obj.get("input") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(Value::String(_)) => {
            return Err(ApiError::invalid_value(
                "input",
                "`input` must not be empty",
            ));
        }
        None => {
            return Err(ApiError::invalid_value(
                "input",
                "missing required field `input`",
            ));
        }
        Some(_) => {
            return Err(ApiError::invalid_value("input", "`input` must be a string"));
        }
    };

    let model = match obj.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(_) => {
            return Err(ApiError::invalid_value(
                "model",
                "`model` must be a non-empty string",
            ));
        }
    };

    let voice = match obj.get("voice") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Some(_) => {
            return Err(ApiError::invalid_value(
                "voice",
                "`voice` must be a non-empty string",
            ));
        }
    };

    let speed = match obj.get("speed") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let f = v
                .as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| {
                    ApiError::invalid_value("speed", "`speed` must be a finite positive number")
                })?;
            Some(f.clamp(MIN_LIVE_SPEED, MAX_LIVE_SPEED))
        }
    };

    let response_format = match obj.get("response_format") {
        None | Some(Value::Null) => SpeechResponseFormat::Wav,
        Some(Value::String(s)) if s.eq_ignore_ascii_case("wav") => SpeechResponseFormat::Wav,
        Some(Value::String(s))
            if s.eq_ignore_ascii_case("pcm") || s.eq_ignore_ascii_case("pcm16") =>
        {
            SpeechResponseFormat::Pcm
        }
        Some(_) => {
            return Err(ApiError::invalid_value(
                "response_format",
                "`response_format` must be \"wav\", \"pcm\", or \"pcm16\"",
            ));
        }
    };

    let input_format = match obj.get("input_format") {
        None | Some(Value::Null) => SpeechInputFormat::Text,
        Some(Value::String(s)) if s.eq_ignore_ascii_case("text") => SpeechInputFormat::Text,
        Some(Value::String(s)) if s.eq_ignore_ascii_case("phonemes") => SpeechInputFormat::Phonemes,
        Some(_) => {
            return Err(ApiError::invalid_value(
                "input_format",
                "`input_format` must be \"text\" or \"phonemes\"",
            ));
        }
    };

    let normalize = match obj.get("normalize") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(ApiError::invalid_value(
                "normalize",
                "`normalize` must be a boolean",
            ));
        }
    };

    let persona = match obj.get("persona") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Some(Value::String(_)) => None,
        Some(_) => {
            return Err(ApiError::invalid_value(
                "persona",
                "`persona` must be a string",
            ));
        }
    };

    let instruct = match obj.get("instruct") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Some(Value::String(_)) => None,
        Some(_) => {
            return Err(ApiError::invalid_value(
                "instruct",
                "`instruct` must be a string",
            ));
        }
    };

    let seed = match obj.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let s = v.as_u64().ok_or_else(|| {
                ApiError::invalid_value("seed", "`seed` must be a non-negative integer")
            })?;
            Some(s)
        }
    };

    let sample_rate = match obj.get("sample_rate") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let sr = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&sr| {
                    sr == tts_drama3::LIVE_SAMPLE_RATE || sr == tts_drama3::NATIVE_SAMPLE_RATE
                })
                .ok_or_else(|| {
                    ApiError::invalid_value("sample_rate", "`sample_rate` must be 24000 or 44100")
                })?;
            Some(sr)
        }
    };

    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(ApiError::invalid_value(
                "stream",
                "`stream` must be a boolean",
            ));
        }
    };

    Ok(ParsedSpeechBody {
        req: SpeechRequest {
            input,
            voice,
            speed,
            persona,
            instruct,
            seed,
            response_format,
            input_format,
            normalize,
            sample_rate,
            stream,
        },
        model,
    })
}

/// Convert a [`SpeechOutput`] into an HTTP 200 binary audio response (`audio/wav` or `audio/pcm`).
pub fn speech_audio_response(out: SpeechOutput) -> Response<Body> {
    let mut resp = Response::new(Body::from(out.audio_bytes));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(out.content_type),
    );
    if let Ok(sr) = HeaderValue::from_str(&out.sample_rate.to_string()) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-audio-sample-rate"), sr);
    }
    if let Ok(cnt) = HeaderValue::from_str(&out.samples_count.to_string()) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-audio-samples"), cnt);
    }
    resp
}

/// Convert a streaming PCM chunk receiver into an HTTP 200 chunked `audio/pcm` response.
pub fn speech_stream_response(
    rx: tokio::sync::mpsc::UnboundedReceiver<Result<Vec<u8>, std::io::Error>>,
    sample_rate: u32,
) -> Response<Body> {
    let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(SpeechResponseFormat::Pcm.content_type()),
    );
    if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-audio-sample-rate"), sr);
    }
    resp
}

/// Convert a [`TtsError`] into a structured OpenAI-compatible HTTP error response.
pub fn tts_error_response(err: TtsError) -> Response<Body> {
    match err {
        TtsError::InvalidInput(msg) => error::response(&ApiError::invalid_value("input", msg)),
        TtsError::ShuttingDown => error::response(&ApiError::shutting_down()),
        TtsError::Engine(msg) => error::response(&ApiError::engine_error(msg)),
    }
}

async fn handle_speech_request(core: &TtsCore, body: &Bytes) -> Response<Body> {
    let parsed = match parse_speech_body(body) {
        Ok(p) => p,
        Err(e) => return error::response(&e),
    };
    if parsed.req.stream && parsed.req.response_format == SpeechResponseFormat::Pcm {
        return match core.synthesize_pcm_stream(parsed.req).await {
            Ok((rx, sr)) => speech_stream_response(rx, sr),
            Err(e) => tts_error_response(e),
        };
    }
    match core.synthesize(parsed.req).await {
        Ok(out) => speech_audio_response(out),
        Err(e) => tts_error_response(e),
    }
}
