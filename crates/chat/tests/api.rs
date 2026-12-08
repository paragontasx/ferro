//! Request validation and error shape tests for `/v1/chat/completions` and `/v1/completions`.

use chat::api::{check_chat, check_completion};
use chat::types::{ApiError, Limits, PromptInput, ToolChoice};
use serde_json::{Value, json};

fn default_limits() -> Limits {
    Limits::default()
}

fn minimal_chat() -> Value {
    json!({
        "messages": [
            { "role": "user", "content": "Hello" }
        ]
    })
}

fn minimal_completion() -> Value {
    json!({
        "prompt": "Hello"
    })
}

fn assert_error(err: &ApiError, status: u16, error_type: &str, code: &str, param: Option<&str>) {
    assert_eq!(err.status, status, "unexpected status for {err:?}");
    assert_eq!(err.error_type, error_type, "unexpected type for {err:?}");
    assert_eq!(err.code, code, "unexpected code for {err:?}");
    assert_eq!(err.param.as_deref(), param, "unexpected param for {err:?}");
    let body = err.body();
    let e = body["error"].as_object().expect("error object");
    assert_eq!(e["type"], error_type);
    assert_eq!(e["code"], code);
    assert!(e["message"].is_string() && !e["message"].as_str().unwrap().is_empty());
    match param {
        Some(p) => assert_eq!(e.get("param").and_then(Value::as_str), Some(p)),
        None => assert!(!e.contains_key("param")),
    }
}

#[test]
fn non_object_body_returns_invalid_json() {
    for bad in [json!(null), json!([]), json!("hi"), json!(42), json!(true)] {
        let e1 = check_chat(&bad, &default_limits()).unwrap_err();
        assert_error(&e1, 400, "invalid_request_error", "invalid_json", None);
        let e2 = check_completion(&bad, &default_limits()).unwrap_err();
        assert_error(&e2, 400, "invalid_request_error", "invalid_json", None);
    }
}

#[test]
fn model_field_chat_and_completions() {
    // Absent -> None
    let c = check_chat(&minimal_chat(), &default_limits()).unwrap();
    assert_eq!(c.model, None);
    let p = check_completion(&minimal_completion(), &default_limits()).unwrap();
    assert_eq!(p.model, None);

    // String -> Some
    let mut b = minimal_chat();
    b["model"] = json!("inkling2-mini-hrnax");
    let c = check_chat(&b, &default_limits()).unwrap();
    assert_eq!(c.model.as_deref(), Some("inkling2-mini-hrnax"));

    let mut b = minimal_completion();
    b["model"] = json!("inkling2-mini-hrnax");
    let p = check_completion(&b, &default_limits()).unwrap();
    assert_eq!(p.model.as_deref(), Some("inkling2-mini-hrnax"));

    // Non-string -> 400 invalid_value
    for bad in [json!(123), json!(true), json!([]), json!({}), json!(null)] {
        let mut b = minimal_chat();
        b["model"] = bad.clone();
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("model"),
        );

        let mut b = minimal_completion();
        b["model"] = bad;
        let err = check_completion(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("model"),
        );
    }
}

#[test]
fn messages_roles_and_shapes() {
    let body = json!({
        "messages": [
            { "role": "system", "content": "sys" },
            { "role": "developer", "content": "dev" },
            { "role": "user", "content": [
                "plain string part",
                { "type": "text", "text": "structured text" }
            ]},
            { "role": "assistant", "content": null, "tool_calls": [] },
            { "role": "tool", "content": "result", "tool_call_id": "call_1" },
            { "role": "function", "content": "ok", "name": "f" }
        ]
    });
    let req = check_chat(&body, &default_limits()).unwrap();
    assert_eq!(req.messages.len(), 6);
    assert!(req.ignored_warnings.is_empty());

    // Missing messages -> 400
    let err = check_chat(&json!({}), &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("messages"),
    );

    // Empty messages -> 400
    let err = check_chat(&json!({"messages": []}), &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("messages"),
    );

    // Unknown role -> 400
    let err = check_chat(
        &json!({"messages": [{"role": "narrator", "content": "hi"}]}),
        &default_limits(),
    )
    .unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("messages[0].role"),
    );

    // Non-object message -> 400
    let err = check_chat(&json!({"messages": ["hi"]}), &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("messages[0]"),
    );

    // Non-string/array/null content -> 400
    let err = check_chat(
        &json!({"messages": [{"role": "user", "content": 123}]}),
        &default_limits(),
    )
    .unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("messages[0].content"),
    );
}

#[test]
fn unsupported_media_parts_are_refused_by_index() {
    for part in [
        json!({"type": "image"}),
        json!({"type": "input_image"}),
        json!({"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}),
        json!({"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}),
        json!({"type": "file", "file": {"file_id": "f1"}}),
    ] {
        let body = json!({
            "messages": [
                { "role": "system", "content": "be helpful" },
                { "role": "user", "content": "first" },
                { "role": "user", "content": [
                    { "type": "text", "text": "describe this" },
                    part
                ]}
            ]
        });
        let err = check_chat(&body, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "unsupported_content",
            Some("messages[2].content"),
        );
        assert!(
            err.message.contains('2'),
            "expected message index 2 in error message: {}",
            err.message
        );
    }
}

#[test]
fn prompt_shapes_in_completions() {
    // Plain string
    let req = check_completion(&json!({"prompt": "hi"}), &default_limits()).unwrap();
    assert_eq!(req.prompt, PromptInput::Text("hi".into()));

    // 1-element string array
    let req = check_completion(&json!({"prompt": ["hi"]}), &default_limits()).unwrap();
    assert_eq!(req.prompt, PromptInput::Text("hi".into()));

    // Token id array
    let req = check_completion(&json!({"prompt": [1, 2, 154822]}), &default_limits()).unwrap();
    assert_eq!(req.prompt, PromptInput::Tokens(vec![1, 2, 154822]));

    // Multiple string prompts -> 400
    let err = check_completion(&json!({"prompt": ["a", "b"]}), &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("prompt"),
    );

    // Multiple token arrays -> 400
    let err =
        check_completion(&json!({"prompt": [[1, 2], [3, 4]]}), &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("prompt"),
    );

    // Empty array -> 400
    let err = check_completion(&json!({"prompt": []}), &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("prompt"),
    );

    // Negative or fractional token id -> 400
    let err = check_completion(&json!({"prompt": [1, -2]}), &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("prompt"),
    );

    let bad_float: Value = serde_json::from_str(r#"{"prompt": [1, 2.5]}"#).unwrap();
    let err = check_completion(&bad_float, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("prompt"),
    );

    // Missing prompt -> 400
    let err = check_completion(&json!({}), &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("prompt"),
    );
}

#[test]
fn stream_and_stream_options() {
    // stream_options without stream -> ignored without warning
    let mut b = minimal_chat();
    b["stream_options"] = json!({"include_usage": true});
    let req = check_chat(&b, &default_limits()).unwrap();
    assert!(!req.stream);
    assert!(!req.include_usage);
    assert!(req.ignored_warnings.is_empty());

    // stream: true + stream_options.include_usage: true
    let mut b = minimal_chat();
    b["stream"] = json!(true);
    b["stream_options"] = json!({"include_usage": true});
    let req = check_chat(&b, &default_limits()).unwrap();
    assert!(req.stream);
    assert!(req.include_usage);

    // Same for completions
    let mut b = minimal_completion();
    b["stream"] = json!(true);
    b["stream_options"] = json!({"include_usage": true});
    let req = check_completion(&b, &default_limits()).unwrap();
    assert!(req.stream);
    assert!(req.include_usage);

    // Invalid types -> 400
    let mut b = minimal_chat();
    b["stream"] = json!("yes");
    let err = check_chat(&b, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("stream"),
    );

    let mut b = minimal_chat();
    b["stream"] = json!(true);
    b["stream_options"] = json!({"include_usage": 1});
    let err = check_chat(&b, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("stream_options.include_usage"),
    );
}

#[test]
fn max_completion_tokens_supersedes_max_tokens() {
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 128,
        "max_completion_tokens": 64
    });
    let req = check_chat(&body, &default_limits()).unwrap();
    assert_eq!(req.max_tokens, Some(64));

    // Whole floats work (under serde_json arbitrary_precision)
    let raw: Value = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":32.0}"#,
    )
    .unwrap();
    let req = check_chat(&raw, &default_limits()).unwrap();
    assert_eq!(req.max_tokens, Some(32));

    // Upper bound u32::MAX works; u32::MAX + 1 fails
    let raw_max: Value = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4294967295}"#,
    )
    .unwrap();
    assert_eq!(
        check_chat(&raw_max, &default_limits()).unwrap().max_tokens,
        Some(u32::MAX)
    );

    let raw_over: Value = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4294967296}"#,
    )
    .unwrap();
    let err = check_chat(&raw_over, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("max_tokens"),
    );

    // Negative or non-whole -> 400
    let err = check_chat(
        &json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":-1}),
        &default_limits(),
    )
    .unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("max_tokens"),
    );

    let raw_frac: Value = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":16.5}"#,
    )
    .unwrap();
    let err = check_chat(&raw_frac, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("max_completion_tokens"),
    );

    // Completions does not treat max_completion_tokens as known -> ignored with warning
    let comp = check_completion(
        &json!({"prompt": "hi", "max_tokens": 50, "max_completion_tokens": 20}),
        &default_limits(),
    )
    .unwrap();
    assert_eq!(comp.max_tokens, Some(50));
    assert_eq!(comp.ignored_warnings, vec!["max_completion_tokens"]);
}

#[test]
fn zero_and_null_max_tokens_are_omitted() {
    for raw in [
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0.0}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":null}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":null}"#,
    ] {
        let v: Value = serde_json::from_str(raw).unwrap();
        let req = check_chat(&v, &default_limits()).unwrap();
        assert_eq!(req.max_tokens, None, "for {raw}");
    }

    // When max_completion_tokens is 0 or null, falls back to max_tokens
    let req = check_chat(
        &json!({
            "messages":[{"role":"user","content":"hi"}],
            "max_tokens": 77,
            "max_completion_tokens": 0
        }),
        &default_limits(),
    )
    .unwrap();
    assert_eq!(req.max_tokens, Some(77));

    // When limits.default_max_tokens is set, omitted/0/null all resolve to default
    let limits = Limits {
        default_max_tokens: Some(512),
        ..default_limits()
    };
    let req = check_completion(&json!({"prompt": "hi", "max_tokens": 0}), &limits).unwrap();
    assert_eq!(req.max_tokens, Some(512));
    let req = check_completion(&json!({"prompt": "hi", "max_tokens": null}), &limits).unwrap();
    assert_eq!(req.max_tokens, Some(512));
}

#[test]
fn sampling_parameters_and_ranges() {
    let limits = Limits {
        default_temperature: 0.7,
        default_top_p: 0.9,
        ..default_limits()
    };
    // Defaults from limits
    let req = check_chat(&minimal_chat(), &limits).unwrap();
    assert_eq!(req.params.temperature, 0.7);
    assert_eq!(req.params.top_p, 0.9);
    assert_eq!(req.params.top_k, 0);
    assert_eq!(req.params.min_p, 0.0);
    assert_eq!(req.params.repetition_penalty, 1.0);
    assert_eq!(req.params.presence_penalty, 0.0);
    assert_eq!(req.params.frequency_penalty, 0.0);
    assert_eq!(req.params.seed, None);

    // Valid edge values
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 2.0,
        "top_p": 0.0,
        "top_k": 1000,
        "min_p": 1.0,
        "repeat_penalty": 10.0,
        "presence_penalty": -2.0,
        "frequency_penalty": 2.0,
        "seed": 0
    });
    let req = check_chat(&body, &limits).unwrap();
    assert_eq!(req.params.temperature, 2.0);
    assert_eq!(req.params.top_p, 0.0);
    assert_eq!(req.params.top_k, 1000);
    assert_eq!(req.params.min_p, 1.0);
    assert_eq!(req.params.repetition_penalty, 10.0);
    assert_eq!(req.params.presence_penalty, -2.0);
    assert_eq!(req.params.frequency_penalty, 2.0);
    assert_eq!(req.params.seed, Some(0));

    // repetition_penalty overrides repeat_penalty
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "repetition_penalty": 1.25,
        "repeat_penalty": 1.5
    });
    let req = check_chat(&body, &limits).unwrap();
    assert_eq!(req.params.repetition_penalty, 1.25);

    // Negative seed or null seed -> None; i64::MAX -> Some
    let body: Value =
        serde_json::from_str(r#"{"prompt":"hi","seed":-9223372036854775808}"#).unwrap();
    assert_eq!(check_completion(&body, &limits).unwrap().params.seed, None);

    let body: Value =
        serde_json::from_str(r#"{"prompt":"hi","seed":9223372036854775807}"#).unwrap();
    assert_eq!(
        check_completion(&body, &limits).unwrap().params.seed,
        Some(i64::MAX as u64)
    );

    // Out-of-range checks
    let bad_cases = [
        ("temperature", json!(-0.01)),
        ("temperature", json!(2.01)),
        ("top_p", json!(-0.1)),
        ("top_p", json!(1.01)),
        ("top_k", json!(-1)),
        ("top_k", json!(1001)),
        ("top_k", json!(10.5)),
        ("min_p", json!(-0.1)),
        ("min_p", json!(1.1)),
        ("repetition_penalty", json!(-0.1)),
        ("repetition_penalty", json!(10.1)),
        ("repeat_penalty", json!(10.5)),
        ("presence_penalty", json!(-2.1)),
        ("presence_penalty", json!(2.1)),
        ("frequency_penalty", json!(-2.1)),
        ("frequency_penalty", json!(2.1)),
        ("seed", json!(1.5)),
        ("seed", json!("42")),
    ];
    for (param, val) in bad_cases {
        let mut b = minimal_chat();
        b[param] = val;
        let err = check_chat(&b, &limits).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some(param),
        );
    }
}

#[test]
fn stop_strings_validation() {
    // Single string
    let mut b = minimal_chat();
    b["stop"] = json!("END");
    assert_eq!(check_chat(&b, &default_limits()).unwrap().stop, vec!["END"]);

    // 16 strings of 256 bytes each
    let s256 = "a".repeat(256);
    let mut b = minimal_chat();
    b["stop"] = Value::Array(vec![Value::String(s256.clone()); 16]);
    assert_eq!(check_chat(&b, &default_limits()).unwrap().stop.len(), 16);

    // Empty string -> 400
    let mut b = minimal_chat();
    b["stop"] = json!("");
    let err = check_chat(&b, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("stop"),
    );

    // 17 strings -> 400
    let mut b = minimal_chat();
    b["stop"] = Value::Array(vec![json!("x"); 17]);
    let err = check_chat(&b, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("stop"),
    );

    // 257 bytes -> 400
    let mut b = minimal_chat();
    b["stop"] = json!("a".repeat(257));
    let err = check_chat(&b, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("stop"),
    );

    // Empty string inside array -> 400
    let mut b = minimal_chat();
    b["stop"] = json!(["ok", ""]);
    let err = check_chat(&b, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("stop"),
    );
}

#[test]
fn logit_bias_validation() {
    let limits = Limits {
        defined_vocab: 1000,
        ..default_limits()
    };

    // null or {} -> empty
    for lb in [json!(null), json!({})] {
        let mut b = minimal_chat();
        b["logit_bias"] = lb;
        assert!(
            check_chat(&b, &limits)
                .unwrap()
                .params
                .logit_bias
                .is_empty()
        );
    }

    // Valid entries at bounds
    let mut b = minimal_chat();
    b["logit_bias"] = json!({"0": -100.0, "999": 100.0, "42": 2.5});
    let req = check_chat(&b, &limits).unwrap();
    assert_eq!(
        req.params.logit_bias,
        vec![(0, -100.0), (999, 100.0), (42, 2.5)]
    );

    // Out-of-vocab id -> 400
    let mut b = minimal_chat();
    b["logit_bias"] = json!({"1000": 1.0});
    let err = check_chat(&b, &limits).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("logit_bias"),
    );

    // Non-digit / signed key -> 400
    for bad_key in ["abc", "-1", "+1", ""] {
        let mut b = minimal_chat();
        let mut m = serde_json::Map::new();
        m.insert(bad_key.into(), json!(1.0));
        b["logit_bias"] = Value::Object(m);
        let err = check_chat(&b, &limits).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("logit_bias"),
        );
    }

    // Bias out of range -> 400
    for bad_bias in [json!(-100.5), json!(100.5), json!("5")] {
        let mut b = minimal_chat();
        b["logit_bias"] = json!({"5": bad_bias});
        let err = check_chat(&b, &limits).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("logit_bias"),
        );
    }
}

#[test]
fn tools_tool_choice_and_parallel_tool_calls() {
    let weather_tool = json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } }
            },
            "strict": true
        }
    });

    let body = json!({
        "messages": [{"role": "user", "content": "Paris?"}],
        "tools": [weather_tool.clone()],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "parallel_tool_calls": false
    });
    let req = check_chat(&body, &default_limits()).unwrap();
    assert_eq!(req.tools.len(), 1);
    assert_eq!(req.tools[0].name, "get_weather");
    assert_eq!(req.tools[0].description.as_deref(), Some("Look up weather"));
    assert_eq!(req.tools[0].strict, Some(true));
    // The template gets the server's tool, built from the validated definition:
    // name, description, parameters; `strict` is left out.
    assert_eq!(
        req.tools[0].template_value(),
        json!({"type": "function", "function": {
            "name": "get_weather",
            "description": "Look up weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }})
    );
    assert_eq!(req.tool_choice, ToolChoice::Named("get_weather".into()));
    assert!(!req.parallel_tool_calls);

    // String tool_choice values
    for (s, expected) in [
        ("auto", ToolChoice::Auto),
        ("none", ToolChoice::None),
        ("required", ToolChoice::Required),
    ] {
        let mut b = minimal_chat();
        b["tool_choice"] = json!(s);
        assert_eq!(
            check_chat(&b, &default_limits()).unwrap().tool_choice,
            expected
        );
    }

    // Default parallel_tool_calls is true
    assert!(
        check_chat(&minimal_chat(), &default_limits())
            .unwrap()
            .parallel_tool_calls
    );

    // Undeclared function in tool_choice -> 400
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [weather_tool.clone()],
        "tool_choice": {"type": "function", "function": {"name": "not_declared"}}
    });
    let err = check_chat(&body, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("tool_choice"),
    );

    // Duplicate tool names -> 400
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [weather_tool.clone(), weather_tool]
    });
    let err = check_chat(&body, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("tools[1].function.name"),
    );

    // Forbidden tool names -> 400
    for bad_name in ["", "a b", "a\tb", "a\nb", "a\"b", "a'b", "a<b", "a>b"] {
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": bad_name}}]
        });
        let err = check_chat(&body, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("tools[0].function.name"),
        );
    }
}

#[test]
fn effort_resolution_table_and_precedence() {
    // Default (nothing) -> 0.9
    let req = check_chat(&minimal_chat(), &default_limits()).unwrap();
    assert_eq!(req.effort_header(), "0.9");
    assert!(req.effort_level.value.is_null());

    let table = [
        ("none", "none (0)"),
        ("minimal", "minimal (0.1)"),
        ("low", "low (0.2)"),
        ("medium", "medium (0.7)"),
        ("high", "high (0.9)"),
        ("xhigh", "xhigh (0.99)"),
        ("max", "max (0.99)"),
    ];
    for (word, header) in table {
        // Top-level
        let mut b = minimal_chat();
        b["reasoning_effort"] = json!(word);
        let req = check_chat(&b, &default_limits()).unwrap();
        assert_eq!(req.effort_header(), header, "top-level {word}");

        // Inside chat_template_kwargs
        let mut b = minimal_chat();
        b["chat_template_kwargs"] = json!({"reasoning_effort": word});
        let req = check_chat(&b, &default_limits()).unwrap();
        assert_eq!(req.effort_header(), header, "kwargs {word}");
        assert!(req.ignored_warnings.is_empty());
    }

    // Precedence: top-level reasoning_effort > chat_template_kwargs.reasoning_effort
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "low",
        "chat_template_kwargs": { "reasoning_effort": "max" }
    });
    assert_eq!(
        check_chat(&body, &default_limits())
            .unwrap()
            .effort_header(),
        "low (0.2)"
    );

    // enable_thinking: false (top-level and kwargs) -> none (0) (asked off)
    for body in [
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": false
        }),
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": { "enable_thinking": false, "reasoning_effort": "high" }
        }),
    ] {
        let req = check_chat(&body, &default_limits()).unwrap();
        assert_eq!(req.effort_header(), "none (0) (asked off)");
    }

    // top-level enable_thinking: true overrides kwargs enable_thinking: false
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": true,
        "chat_template_kwargs": { "enable_thinking": false }
    });
    assert_eq!(
        check_chat(&body, &default_limits())
            .unwrap()
            .effort_header(),
        "0.9"
    );

    // Unknown word or out-of-range number -> 400 invalid_value
    for bad in [json!("turbo"), json!(1.5), json!(true)] {
        let mut b = minimal_chat();
        b["reasoning_effort"] = bad;
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("reasoning_effort"),
        );
    }
}

#[test]
fn chat_template_kwargs_reads_only_its_known_keys() {
    // Inkling 2 reads `reasoning_effort` and `enable_thinking`; any other key is
    // ignored with a warning naming it, and never reaches the template.
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {
            "reasoning_effort": "low",
            "preserve_thinking": true,
            "custom_flag": 123,
            "nested": {"a": [1, 2, 3]}
        }
    });
    let req = check_chat(&body, &default_limits()).unwrap();
    assert_eq!(req.effort_header(), "low (0.2)");
    assert_eq!(
        req.ignored_warnings,
        vec![
            "chat_template_kwargs.preserve_thinking",
            "chat_template_kwargs.custom_flag",
            "chat_template_kwargs.nested"
        ]
    );

    // Non-object (non-null) chat_template_kwargs -> ignored with warning (never 400)
    for non_obj in [json!(42), json!("hello"), json!([1, 2]), json!(false)] {
        let mut b = minimal_chat();
        b["chat_template_kwargs"] = non_obj;
        let req = check_chat(&b, &default_limits()).unwrap();
        assert_eq!(req.ignored_warnings, vec!["chat_template_kwargs"]);
    }
}

#[test]
fn strict_json_schema_is_refused_plain_json_is_warned() {
    // type: text -> honoured, no warning
    let mut b = minimal_chat();
    b["response_format"] = json!({"type": "text"});
    let req = check_chat(&b, &default_limits()).unwrap();
    assert!(req.ignored_warnings.is_empty());

    // type: json_object -> ignored with warning
    let mut b = minimal_chat();
    b["response_format"] = json!({"type": "json_object"});
    let req = check_chat(&b, &default_limits()).unwrap();
    assert_eq!(req.ignored_warnings, vec!["response_format"]);

    // type: json_schema without strict: true -> ignored with warning
    for rf in [
        json!({"type": "json_schema", "json_schema": {"name": "s", "schema": {}}}),
        json!({"type": "json_schema", "json_schema": {"name": "s", "strict": false}}),
    ] {
        let mut b = minimal_chat();
        b["response_format"] = rf;
        let req = check_chat(&b, &default_limits()).unwrap();
        assert_eq!(req.ignored_warnings, vec!["response_format"]);
    }

    // type: json_schema with strict: true -> 400 unsupported_parameter
    for rf in [
        json!({"type": "json_schema", "json_schema": {"name": "s", "strict": true}}),
        json!({"type": "json_schema", "strict": true}),
    ] {
        let mut b = minimal_chat();
        b["response_format"] = rf;
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "unsupported_parameter",
            Some("response_format"),
        );
    }

    // Unknown response_format type -> 400 invalid_value
    let mut b = minimal_chat();
    b["response_format"] = json!({"type": "xml"});
    let err = check_chat(&b, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "invalid_value",
        Some("response_format.type"),
    );
}

#[test]
fn refused_unsupported_parameters() {
    // n != 1 -> 400
    for bad_n in [json!(0), json!(2), json!(-1)] {
        let mut b = minimal_chat();
        b["n"] = bad_n.clone();
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("n"),
        );

        let mut b = minimal_completion();
        b["n"] = bad_n;
        let err = check_completion(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("n"),
        );
    }
    // n == 1 -> ok
    let mut b = minimal_chat();
    b["n"] = json!(1);
    check_chat(&b, &default_limits()).unwrap();

    // Chat logprobs / top_logprobs validation (`T2`):
    // - default: logprobs = false, top_logprobs = 0
    // - logprobs: false/null with top_logprobs: 0/null -> ok
    // - logprobs: true with top_logprobs: 0..=20 (or omitted/null) -> ok
    // - top_logprobs > 0 without logprobs: true -> 400 invalid_value
    // - top_logprobs > 20 / negative / float / bool / string -> 400 invalid_value
    // - non-bool logprobs on chat -> 400 invalid_value
    let base_chat = check_chat(&minimal_chat(), &default_limits()).unwrap();
    assert!(!base_chat.logprobs);
    assert_eq!(base_chat.top_logprobs, 0);

    let mut b = minimal_chat();
    b["logprobs"] = json!(false);
    b["top_logprobs"] = json!(0);
    let r = check_chat(&b, &default_limits()).unwrap();
    assert!(!r.logprobs);
    assert_eq!(r.top_logprobs, 0);

    for top_val in [json!(null), json!(0), json!(5), json!(20)] {
        let mut b = minimal_chat();
        b["logprobs"] = json!(true);
        if !top_val.is_null() {
            b["top_logprobs"] = top_val.clone();
        }
        let r = check_chat(&b, &default_limits()).unwrap();
        assert!(r.logprobs);
        assert_eq!(r.top_logprobs, top_val.as_u64().unwrap_or(0) as u8);
    }

    for (k, v) in [
        ("logprobs", json!(1)),
        ("logprobs", json!("true")),
        ("top_logprobs", json!(1)),
        ("top_logprobs", json!(true)),
        ("top_logprobs", json!(-1)),
        ("top_logprobs", json!(1.5)),
        ("top_logprobs", json!(21)),
    ] {
        let mut b = minimal_chat();
        b[k] = v;
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(&err, 400, "invalid_request_error", "invalid_value", Some(k));
    }

    // Even with `logprobs: true`, `top_logprobs > 20` / negative / float / bool -> 400 invalid_value.
    for v in [json!(21), json!(-1), json!(2.5), json!(true), json!("5")] {
        let mut b = minimal_chat();
        b["logprobs"] = json!(true);
        b["top_logprobs"] = v;
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("top_logprobs"),
        );
    }

    // Completions logprobs validation (`T2`):
    // - omitted / null / false -> None
    // - integer 0..=5 -> Some(k)
    // - > 5, negative, float, boolean true, string -> 400 invalid_value
    // - top_logprobs > 0 or true -> 400 unsupported_parameter
    let base_cmpl = check_completion(&minimal_completion(), &default_limits()).unwrap();
    assert_eq!(base_cmpl.logprobs, None);

    for v in [json!(null), json!(false)] {
        let mut b = minimal_completion();
        b["logprobs"] = v;
        let r = check_completion(&b, &default_limits()).unwrap();
        assert_eq!(r.logprobs, None);
    }
    for k in 0u8..=5 {
        let mut b = minimal_completion();
        b["logprobs"] = json!(k);
        let r = check_completion(&b, &default_limits()).unwrap();
        assert_eq!(r.logprobs, Some(k));
    }
    for v in [json!(true), json!(6), json!(-1), json!(1.5), json!("2")] {
        let mut b = minimal_completion();
        b["logprobs"] = v;
        let err = check_completion(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("logprobs"),
        );
    }
    for v in [json!(1), json!(true)] {
        let mut b = minimal_completion();
        b["top_logprobs"] = v;
        let err = check_completion(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "unsupported_parameter",
            Some("top_logprobs"),
        );
    }

    // Legacy functions / function_call -> 400 unsupported_parameter
    for (k, v) in [
        ("functions", json!([{"name": "f"}])),
        ("function_call", json!("auto")),
    ] {
        let mut b = minimal_chat();
        b[k] = v;
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "unsupported_parameter",
            Some(k),
        );
    }

    // continue_final_message, ignore_eos, echo, suffix, best_of
    let mut ok_chat = minimal_chat();
    ok_chat["continue_final_message"] = json!(false);
    ok_chat["ignore_eos"] = json!(false);
    ok_chat["echo"] = json!(false);
    ok_chat["suffix"] = json!("");
    ok_chat["best_of"] = json!(1);
    check_chat(&ok_chat, &default_limits()).unwrap();

    for (k, v) in [
        ("continue_final_message", json!(true)),
        ("ignore_eos", json!(true)),
        ("echo", json!(true)),
        ("suffix", json!("end")),
        ("best_of", json!(2)),
    ] {
        let mut b = minimal_chat();
        b[k] = v.clone();
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "unsupported_parameter",
            Some(k),
        );

        let mut b = minimal_completion();
        b[k] = v;
        let err = check_completion(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "unsupported_parameter",
            Some(k),
        );
    }
}

#[test]
fn silently_ignored_and_unknown_fields() {
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "user": "u-123",
        "store": false,
        "metadata": {"k": "v"},
        "service_tier": "auto",
        "safety_identifier": "s-1",
        "prompt_cache_key": "pc-1",
        "modalities": ["text"],
        "unknown_one": 1,
        "unknown_two": "two"
    });
    let req = check_chat(&body, &default_limits()).unwrap();
    assert_eq!(req.ignored_warnings, vec!["unknown_one", "unknown_two"]);

    // Same for completions
    let comp_body = json!({
        "prompt": "hi",
        "user": "u-123",
        "store": true,
        "metadata": {},
        "service_tier": "default",
        "safety_identifier": "s-1",
        "prompt_cache_key": "pc-1",
        "modalities": ["text"],
        "extra_field": true
    });
    let comp = check_completion(&comp_body, &default_limits()).unwrap();
    assert_eq!(comp.ignored_warnings, vec!["extra_field"]);

    // Non-text modality is refused
    let mut b = minimal_chat();
    b["modalities"] = json!(["text", "audio"]);
    let err = check_chat(&b, &default_limits()).unwrap_err();
    assert_error(
        &err,
        400,
        "invalid_request_error",
        "unsupported_parameter",
        Some("modalities"),
    );
}

#[test]
fn api_error_shapes_match_section_6_6() {
    struct Case<'a> {
        err: ApiError,
        status: u16,
        etype: &'a str,
        code: &'a str,
        param: Option<&'a str>,
        retry_after: Option<u32>,
    }

    let cases = [
        Case {
            err: ApiError::invalid_json("bad json"),
            status: 400,
            etype: "invalid_request_error",
            code: "invalid_json",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::invalid_value("temperature", "out of range"),
            status: 400,
            etype: "invalid_request_error",
            code: "invalid_value",
            param: Some("temperature"),
            retry_after: None,
        },
        Case {
            err: ApiError::unsupported_parameter("logprobs", "unsupported"),
            status: 400,
            etype: "invalid_request_error",
            code: "unsupported_parameter",
            param: Some("logprobs"),
            retry_after: None,
        },
        Case {
            err: ApiError::unsupported_content("messages[0].content", "no vision"),
            status: 400,
            etype: "invalid_request_error",
            code: "unsupported_content",
            param: Some("messages[0].content"),
            retry_after: None,
        },
        Case {
            err: ApiError::empty_prompt("empty"),
            status: 400,
            etype: "invalid_request_error",
            code: "empty_prompt",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::context_length_exceeded(40000, 32768),
            status: 400,
            etype: "invalid_request_error",
            code: "context_length_exceeded",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::template_error("line 1 col 2"),
            status: 400,
            etype: "invalid_request_error",
            code: "template_error",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::invalid_api_key(),
            status: 401,
            etype: "invalid_request_error",
            code: "invalid_api_key",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::model_not_found("other"),
            status: 404,
            etype: "invalid_request_error",
            code: "model_not_found",
            param: Some("model"),
            retry_after: None,
        },
        Case {
            err: ApiError::not_found("/v1/nope"),
            status: 404,
            etype: "invalid_request_error",
            code: "not_found",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::method_not_allowed("DELETE"),
            status: 405,
            etype: "invalid_request_error",
            code: "method_not_allowed",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::request_too_large(64 * 1024 * 1024),
            status: 413,
            etype: "invalid_request_error",
            code: "request_too_large",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::queue_full(32),
            status: 429,
            etype: "rate_limit_error",
            code: "queue_full",
            param: None,
            retry_after: Some(1),
        },
        Case {
            err: ApiError::engine_error("boom"),
            status: 500,
            etype: "server_error",
            code: "engine_error",
            param: None,
            retry_after: None,
        },
        Case {
            err: ApiError::model_loading(),
            status: 503,
            etype: "server_error",
            code: "model_loading",
            param: None,
            retry_after: Some(2),
        },
        Case {
            err: ApiError::queue_timeout(600),
            status: 503,
            etype: "server_error",
            code: "queue_timeout",
            param: None,
            retry_after: Some(5),
        },
        Case {
            err: ApiError::shutting_down(),
            status: 503,
            etype: "server_error",
            code: "shutting_down",
            param: None,
            retry_after: None,
        },
    ];

    for c in cases {
        assert_error(&c.err, c.status, c.etype, c.code, c.param);
        assert_eq!(
            c.err.retry_after, c.retry_after,
            "retry_after for {}",
            c.code
        );
    }
}

#[test]
fn thinking_budget_validation_and_known_key() {
    use chat::api::check_chat_for;
    use chat::family::Qwen4;

    // Absent / null -> None, no ignored warnings.
    let c = check_chat(&minimal_chat(), &default_limits()).unwrap();
    assert_eq!(c.thinking_budget, None);
    assert!(c.ignored_warnings.is_empty());

    let mut b = minimal_chat();
    b["thinking_budget"] = json!(null);
    let c = check_chat(&b, &default_limits()).unwrap();
    assert_eq!(c.thinking_budget, None);
    assert!(c.ignored_warnings.is_empty());

    // 0 = explicitly disabled, >= 64 = active (both Inkling2 and Qwen4).
    for good in [0u32, 64, 256, 32_768, u32::MAX] {
        let mut b = minimal_chat();
        b["thinking_budget"] = json!(good);
        let c = check_chat(&b, &default_limits()).unwrap();
        assert_eq!(c.thinking_budget, Some(good));
        assert!(c.ignored_warnings.is_empty(), "good={good}");

        let q = check_chat_for(&b, &default_limits(), &Qwen4).unwrap();
        assert_eq!(q.thinking_budget, Some(good));
        assert!(q.ignored_warnings.is_empty(), "qwen4 good={good}");
    }

    // 1..=63 and non-whole/invalid types -> 400 invalid_value.
    for bad in [
        json!(1),
        json!(32),
        json!(63),
        json!(-1),
        json!(64.5),
        json!("256"),
        json!(true),
        json!([]),
        json!({}),
    ] {
        let mut b = minimal_chat();
        b["thinking_budget"] = bad.clone();
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("thinking_budget"),
        );
    }
}

#[test]
fn loop_guard_validation_and_known_key() {
    use chat::api::check_chat_for;
    use chat::family::Qwen4;

    // Absent / null -> None, no ignored warnings.
    let c = check_chat(&minimal_chat(), &default_limits()).unwrap();
    assert_eq!(c.loop_guard, None);
    assert!(c.ignored_warnings.is_empty());

    let mut b = minimal_chat();
    b["loop_guard"] = json!(null);
    let c = check_chat(&b, &default_limits()).unwrap();
    assert_eq!(c.loop_guard, None);
    assert!(c.ignored_warnings.is_empty());

    // true / false accepted on both Inkling2 and Qwen4 without ignored warnings.
    for flag in [true, false] {
        let mut b = minimal_chat();
        b["loop_guard"] = json!(flag);
        let c = check_chat(&b, &default_limits()).unwrap();
        assert_eq!(c.loop_guard, Some(flag));
        assert!(c.ignored_warnings.is_empty(), "flag={flag}");

        let q = check_chat_for(&b, &default_limits(), &Qwen4).unwrap();
        assert_eq!(q.loop_guard, Some(flag));
        assert!(q.ignored_warnings.is_empty(), "qwen4 flag={flag}");
    }

    // Non-bool -> 400 invalid_value.
    for bad in [
        json!(0),
        json!(1),
        json!("true"),
        json!("false"),
        json!([]),
        json!({}),
    ] {
        let mut b = minimal_chat();
        b["loop_guard"] = bad;
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("loop_guard"),
        );
    }
}

#[test]
fn context_compact_validation_and_known_key() {
    use chat::api::check_chat_for;
    use chat::family::Qwen4;

    // Absent / null -> None, no ignored warnings.
    let c = check_chat(&minimal_chat(), &default_limits()).unwrap();
    assert_eq!(c.context_compact, None);
    assert!(c.ignored_warnings.is_empty());

    let mut b = minimal_chat();
    b["context_compact"] = json!(null);
    let c = check_chat(&b, &default_limits()).unwrap();
    assert_eq!(c.context_compact, None);
    assert!(c.ignored_warnings.is_empty());

    // true / false accepted on both Inkling2 and Qwen4 without ignored warnings.
    for flag in [true, false] {
        let mut b = minimal_chat();
        b["context_compact"] = json!(flag);
        let c = check_chat(&b, &default_limits()).unwrap();
        assert_eq!(c.context_compact, Some(flag));
        assert!(c.ignored_warnings.is_empty(), "flag={flag}");

        let q = check_chat_for(&b, &default_limits(), &Qwen4).unwrap();
        assert_eq!(q.context_compact, Some(flag));
        assert!(q.ignored_warnings.is_empty(), "qwen4 flag={flag}");
    }

    // Non-bool -> 400 invalid_value.
    for bad in [
        json!(0),
        json!(1),
        json!("true"),
        json!("false"),
        json!([]),
        json!({}),
    ] {
        let mut b = minimal_chat();
        b["context_compact"] = bad;
        let err = check_chat(&b, &default_limits()).unwrap_err();
        assert_error(
            &err,
            400,
            "invalid_request_error",
            "invalid_value",
            Some("context_compact"),
        );
    }
}
