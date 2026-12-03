#![forbid(unsafe_code)]
//! OpenAI-compatible & Lowatt drop-in HTTP router for EmbeddingGemma 2 (`:18663`).
//!
//! Endpoints:
//! - `GET /health`
//! - `GET /v1/models` and `GET /v1/models/{id}`
//! - `POST /v1/embeddings` and `POST /embeddings`
//! - `GET /metrics`

use std::sync::Arc;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, Response, header};
use chat::types::ApiError;
use serde::Serialize;
use serde_json::{Value, json};

use crate::cli::ApiKey;
use crate::embed_core::{EmbedCore, EmbedError, EmbedInput, EmbedRequest, encode_f32_le_base64};
use crate::http::{BODY_LIMIT, auth, body_read_error, error, json_response};
use crate::metrics::PROMETHEUS_CONTENT_TYPE;

/// Shared HTTP state for the embeddings server.
pub struct EmbedAppState {
    pub core: Arc<EmbedCore>,
    pub key: Option<ApiKey>,
    pub max_body_bytes: usize,
}

impl EmbedAppState {
    pub fn new(core: Arc<EmbedCore>, key: Option<ApiKey>) -> Self {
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

/// Build the Axum router serving EmbeddingGemma 2 endpoints.
pub fn embeddings_router(state: Arc<EmbedAppState>) -> Router {
    Router::new().fallback(dispatch).with_state(state)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EncodingFormat {
    Float,
    Base64,
}

enum EmbedRoute {
    Health,
    Models,
    Model(String),
    Embeddings,
    Metrics,
}

async fn dispatch(State(state): State<Arc<EmbedAppState>>, req: Request) -> Response<Body> {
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
        "/health" => ("GET", EmbedRoute::Health),
        "/v1/models" => ("GET", EmbedRoute::Models),
        "/v1/embeddings" | "/embeddings" => ("POST", EmbedRoute::Embeddings),
        "/metrics" => ("GET", EmbedRoute::Metrics),
        p if p.starts_with("/v1/models/") && p.len() > "/v1/models/".len() => (
            "GET",
            EmbedRoute::Model(p["/v1/models/".len()..].to_owned()),
        ),
        _ => return error::response(&ApiError::not_found(&path)),
    };

    if method.as_str() != allow {
        return error::method_not_allowed(method.as_str(), allow);
    }

    match route {
        EmbedRoute::Health => handle_health(&state),
        EmbedRoute::Models => handle_models(&state),
        EmbedRoute::Model(id) => {
            if id == state.core.served_id() {
                json_response(200, &model_row(state.core.served_id()))
            } else {
                error::response(&ApiError::model_not_found(&id))
            }
        }
        EmbedRoute::Metrics => {
            let page = state.core.render_prometheus();
            let mut resp = Response::new(Body::from(page));
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
            );
            resp
        }
        EmbedRoute::Embeddings => {
            let limit = state.max_body_bytes;
            let body = match axum::body::to_bytes(req.into_body(), limit).await {
                Ok(b) => b,
                Err(e) => return error::response(&body_read_error(&e, limit)),
            };
            handle_embeddings(&state, &body).await
        }
    }
}

fn handle_health(state: &EmbedAppState) -> Response<Body> {
    let st = state.core.status();
    let body = json!({
        "ok": st.last_error.is_none(),
        "mode": "live",
        "model": state.core.served_id(),
        "dimensions": state.core.default_dimensions(),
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

fn model_row(id: &str) -> Value {
    json!({
        "id": id,
        "object": "model",
        "owned_by": "ferro",
    })
}

fn handle_models(state: &EmbedAppState) -> Response<Body> {
    let body = json!({
        "object": "list",
        "data": [model_row(state.core.served_id())],
    });
    json_response(200, &body)
}

struct ParsedEmbedBody {
    req: EmbedRequest,
    model: Option<String>,
    encoding_format: EncodingFormat,
}

fn parse_embeddings_body(body: &Bytes) -> Result<ParsedEmbedBody, ApiError> {
    let v: Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::invalid_json(format!("invalid JSON body: {e}")))?;
    let Some(obj) = v.as_object() else {
        return Err(ApiError::invalid_json("request body must be a JSON object"));
    };

    let input_val = obj
        .get("input")
        .ok_or_else(|| ApiError::invalid_value("input", "missing required field `input`"))?;
    let input = parse_input(input_val)?;

    let model = match obj.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => {
            return Err(ApiError::invalid_value(
                "model",
                "`model` must be a non-empty string",
            ));
        }
    };

    let dimensions = match obj.get("dimensions") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| {
                    ApiError::invalid_value("dimensions", "`dimensions` must be a positive integer")
                })?;
            Some(n)
        }
    };

    let encoding_format = match obj.get("encoding_format") {
        None | Some(Value::Null) => EncodingFormat::Float,
        Some(Value::String(s)) if s == "float" => EncodingFormat::Float,
        Some(Value::String(s)) if s == "base64" => EncodingFormat::Base64,
        Some(_) => {
            return Err(ApiError::invalid_value(
                "encoding_format",
                "`encoding_format` must be \"float\" or \"base64\"",
            ));
        }
    };

    let prompt_name = match obj.get("prompt_name") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => {
            return Err(ApiError::invalid_value(
                "prompt_name",
                "`prompt_name` must be a non-empty string",
            ));
        }
    };

    let title = match obj.get("title") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(ApiError::invalid_value("title", "`title` must be a string"));
        }
    };

    Ok(ParsedEmbedBody {
        req: EmbedRequest {
            input,
            dimensions,
            prompt_name,
            title,
        },
        model,
        encoding_format,
    })
}

fn parse_u32_strict(v: &Value) -> Result<u32, ApiError> {
    v.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            ApiError::invalid_value("input", "token ids must be unsigned 32-bit integers")
        })
}

fn parse_input(v: &Value) -> Result<EmbedInput, ApiError> {
    match v {
        Value::String(s) => {
            if s.is_empty() {
                return Err(ApiError::invalid_value(
                    "input",
                    "`input` string must not be empty",
                ));
            }
            Ok(EmbedInput::Texts(vec![s.clone()]))
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err(ApiError::invalid_value(
                    "input",
                    "`input` array must not be empty",
                ));
            }
            match &items[0] {
                Value::String(_) => {
                    let mut texts = Vec::with_capacity(items.len());
                    for item in items {
                        let Some(s) = item.as_str() else {
                            return Err(ApiError::invalid_value(
                                "input",
                                "`input` string array must contain only strings",
                            ));
                        };
                        if s.is_empty() {
                            return Err(ApiError::invalid_value(
                                "input",
                                "`input` strings must not be empty",
                            ));
                        }
                        texts.push(s.to_owned());
                    }
                    Ok(EmbedInput::Texts(texts))
                }
                Value::Number(_) => {
                    let mut ids = Vec::with_capacity(items.len());
                    for item in items {
                        ids.push(parse_u32_strict(item)?);
                    }
                    Ok(EmbedInput::TokenBatches(vec![ids]))
                }
                Value::Array(_) => {
                    let mut batches = Vec::with_capacity(items.len());
                    for item in items {
                        let Some(inner) = item.as_array() else {
                            return Err(ApiError::invalid_value(
                                "input",
                                "`input` token batch array must contain only integer arrays",
                            ));
                        };
                        if inner.is_empty() {
                            return Err(ApiError::invalid_value(
                                "input",
                                "`input` token sequences must not be empty",
                            ));
                        }
                        let mut ids = Vec::with_capacity(inner.len());
                        for tok in inner {
                            ids.push(parse_u32_strict(tok)?);
                        }
                        batches.push(ids);
                    }
                    Ok(EmbedInput::TokenBatches(batches))
                }
                _ => Err(ApiError::invalid_value(
                    "input",
                    "`input` must be a string, string[], u32[], or u32[][]",
                )),
            }
        }
        _ => Err(ApiError::invalid_value(
            "input",
            "`input` must be a string, string[], u32[], or u32[][]",
        )),
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbedVec<'a> {
    Float(&'a [f32]),
    Base64(String),
}

#[derive(Serialize)]
struct EmbedDataRow<'a> {
    object: &'static str,
    index: usize,
    embedding: EmbedVec<'a>,
}

#[derive(Serialize)]
struct EmbedUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct EmbedResponse<'a> {
    object: &'static str,
    data: Vec<EmbedDataRow<'a>>,
    model: &'a str,
    usage: EmbedUsage,
}

async fn handle_embeddings(state: &EmbedAppState, body: &Bytes) -> Response<Body> {
    let parsed = match parse_embeddings_body(body) {
        Ok(p) => p,
        Err(e) => return error::response(&e),
    };

    let echoed_model = parsed
        .model
        .unwrap_or_else(|| state.core.served_id().to_owned());
    let encoding_format = parsed.encoding_format;

    let out = match state.core.embed(parsed.req).await {
        Ok(out) => out,
        Err(EmbedError::InvalidInput(msg)) => {
            return error::response(&ApiError::invalid_value("input", msg));
        }
        Err(EmbedError::ShuttingDown) => {
            return error::response(&ApiError::shutting_down());
        }
        Err(EmbedError::Engine(msg)) => {
            return error::response(&ApiError::engine_error(msg));
        }
    };

    let data: Vec<EmbedDataRow<'_>> = out
        .embeddings
        .iter()
        .enumerate()
        .map(|(index, vec)| {
            let embedding = match encoding_format {
                EncodingFormat::Float => EmbedVec::Float(vec.as_slice()),
                EncodingFormat::Base64 => EmbedVec::Base64(encode_f32_le_base64(vec)),
            };
            EmbedDataRow {
                object: "embedding",
                index,
                embedding,
            }
        })
        .collect();

    let resp_body = EmbedResponse {
        object: "list",
        data,
        model: &echoed_model,
        usage: EmbedUsage {
            prompt_tokens: out.prompt_tokens,
            total_tokens: out.prompt_tokens,
        },
    };
    let mut buf = Vec::with_capacity(out.embeddings.len() * out.dimensions * 14 + 256);
    if let Err(e) = serde_json::to_writer(&mut buf, &resp_body) {
        return error::response(&ApiError::engine_error(format!(
            "failed to serialize embeddings response: {e}"
        )));
    }
    let mut resp = Response::new(Body::from(buf));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}
