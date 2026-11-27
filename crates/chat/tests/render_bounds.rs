//! Template rendering bounds: renders run under minijinja's fuel ([`RENDER_FUEL`] steps)
//! and [`MAX_RENDER_BYTES`], and a render past either returns 400 `context_length_exceeded`.

use std::time::{Duration, Instant};

use chat::api::check_chat;
use chat::family::{ChatFamily, Inkling2};
use chat::template::{ChatTemplate, MAX_RENDER_BYTES, RENDER_FUEL};
use chat::types::{ChatRequest, Limits};
use serde_json::{Value, json};

fn agent_session(rounds: usize) -> Value {
    let text =
        |tag: &str, i: usize| format!("{tag} {i}: {}", "lorem ipsum dolor sit amet ".repeat(36));
    let tools: Vec<Value> = (0..40)
        .map(|t| {
            json!({"type": "function", "function": {
                "name": format!("tool_{t}"),
                "description": text("tool", t),
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}
            }})
        })
        .collect();
    let mut msgs = vec![json!({"role": "system", "content": text("system", 0)})];
    for i in 0..rounds {
        msgs.push(json!({"role": "user", "content": text("user", i)}));
        let k = 1 + i % 3;
        let calls: Vec<Value> = (0..k)
            .map(|j| {
                json!({"id": format!("call_{i}_{j}"), "type": "function", "function": {
                    "name": format!("tool_{}", (i + j) % 40),
                    "arguments": format!("{{\"path\": \"src/file_{i}_{j}.rs\", \"n\": {j}}}")
                }})
            })
            .collect();
        msgs.push(json!({"role": "assistant", "content": text("answer", i),
                         "reasoning_content": text("thought", i), "tool_calls": calls}));
        for j in 0..k {
            msgs.push(
                json!({"role": "tool", "tool_call_id": format!("call_{i}_{j}"),
                             "content": text("result", i * 10 + j)}),
            );
        }
    }
    json!({"messages": msgs, "tools": tools})
}

fn checked(body: &Value) -> ChatRequest {
    let limits = Limits {
        ctx_size: 1 << 20,
        ..Limits::default()
    };
    check_chat(body, &limits).expect("a valid request")
}

#[test]
fn large_legitimate_conversation_renders_with_a_wide_margin() {
    let req = checked(&agent_session(300));
    assert!(req.messages.len() > 1_000);
    let tmpl = ChatTemplate::builtin();
    let t0 = Instant::now();
    let r = Inkling2.render(&tmpl, &req).expect("renders");
    assert!(r.text.len() > 1_000_000, "{}", r.text.len());
    assert!(t0.elapsed() < Duration::from_secs(20));

    // Also renders cleanly at a tenth of the fuel bound.
    let tenth = ChatTemplate::builtin().with_fuel(Some(RENDER_FUEL / 10));
    assert!(Inkling2.render(&tenth, &req).is_ok());
}

#[test]
fn fuel_limit_stops_runaway_template() {
    let req = checked(&agent_session(50));
    let tiny_fuel = ChatTemplate::builtin().with_fuel(Some(100));
    let err = Inkling2
        .render(&tiny_fuel, &req)
        .expect_err("past tiny fuel bound");
    assert_eq!(err.status, 400);
    assert_eq!(err.code, "context_length_exceeded", "{err:?}");
    assert!(
        err.message.contains("too large to render"),
        "{}",
        err.message
    );
}

#[test]
fn output_past_byte_bound_is_refused() {
    let big = "d".repeat(1 << 20);
    let tools: Vec<Value> = (0..130)
        .map(|i| {
            json!({"type": "function", "function": {"name": format!("f{i}"), "description": big}})
        })
        .collect();
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools
    });
    let req = checked(&body);
    let err = Inkling2
        .render(&ChatTemplate::builtin(), &req)
        .expect_err("past byte bound");
    assert_eq!(err.code, "context_length_exceeded", "{err:?}");
    assert!(
        err.message
            .contains(&format!("{} MiB", MAX_RENDER_BYTES >> 20)),
        "{}",
        err.message
    );
}
