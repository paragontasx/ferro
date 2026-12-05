//! `/v1/models`, `/v1/models/{id}` and `/health`.

use serde_json::{Value, json};

use super::ServeState;

/// The one row of `/v1/models`: `state` is `loading`, `ready` or `stopping`.
pub fn row(served_id: &str, state: ServeState) -> Value {
    json!({
        "id": served_id,
        "object": "model",
        "owned_by": "hivengine",
        "state": state.as_str(),
    })
}

/// C4's body: exactly one row.
pub fn list(served_id: &str, state: ServeState) -> Value {
    json!({"object": "list", "data": [row(served_id, state)]})
}

/// `/health`: 503 `loading`, 200 `ok`, 503 `stopping`, 503 `paused` (S15).
pub fn health(state: ServeState) -> (u16, Value) {
    match state {
        ServeState::Loading => (503, json!({"status": "loading"})),
        ServeState::Ready => (200, json!({"status": "ok"})),
        ServeState::Stopping => (503, json!({"status": "stopping"})),
        ServeState::Paused => (503, json!({"status": "paused"})),
    }
}
