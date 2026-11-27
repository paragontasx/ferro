//! OpenAI-shaped error responses.

use axum::body::Body;
use axum::http::{HeaderValue, Response, StatusCode, header};
use chat::types::ApiError;

/// The response for `err`: its status, the body of §6.6, and `Retry-After` when it carries one.
pub fn response(err: &ApiError) -> Response<Body> {
    let body = serde_json::to_vec(&err.body()).expect("an error body serializes");
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() =
        StatusCode::from_u16(err.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    if let Some(secs) = err.retry_after {
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from(secs));
    }
    resp
}

/// 405 with the `Allow` header naming the one method the path takes.
pub fn method_not_allowed(method: &str, allow: &'static str) -> Response<Body> {
    let mut resp = response(&ApiError::method_not_allowed(method));
    resp.headers_mut()
        .insert(header::ALLOW, HeaderValue::from_static(allow));
    resp
}

/// The body of an error event inside a stream (§5.6, §6.2).
pub fn sse_event(err: &ApiError) -> String {
    format!("data: {}\n\n", err.body())
}
