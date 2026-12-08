//! Inkling 2's output machine on recorded token streams, and its special tokens.
//!
//! A stream is written as model text and encoded by the toy Inkling tokenizer
//! (`fixtures/tok/inkling2-toy`, real ids for the 60 added tokens, one id per byte otherwise), so
//! every tag spelling is that tag's id, as the model generates it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use chat::detok::ByteTable;
use chat::encode::PromptEncoder;
use chat::family::inkling2::GRAMMAR_TOKENS;
use chat::family::inkling2::output::MAX_HEADER_BYTES;
use chat::family::{ChatFamily, FamilyOutput, Inkling2};
use chat::output::OutputConfig;
use chat::types::{Event, Finish, Next, Specials, ToolChoice, ToolDef};
use serde_json::Value;
use tokenizers::Tokenizer;

const MESSAGE_USER: u32 = 200_000;
const MESSAGE_MODEL: u32 = 200_001;
const CONTENT_TEXT: u32 = 200_004;
const END_SAMPLING: u32 = 200_006;
const THINKING: u32 = 200_008;
const END_MESSAGE: u32 = 200_010;
const INVOKE_JSON: u32 = 200_049;
const IMAGE: u32 = 200_054;

fn tok_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tok/inkling2-toy/tokenizer.json")
}

struct Kit {
    specials: Arc<Specials>,
    table: Arc<ByteTable>,
    enc: PromptEncoder,
}

fn kit() -> Kit {
    let tok = Tokenizer::from_file(tok_path()).unwrap();
    Kit {
        specials: Arc::new(Inkling2.specials(&tok, vec![END_SAMPLING]).unwrap()),
        table: Arc::new(ByteTable::from_tokenizer(&tok)),
        enc: PromptEncoder::from_file(&tok_path()).unwrap(),
    }
}

impl Kit {
    fn ids(&self, text: &str) -> Vec<u32> {
        self.enc.encode_plain(text).unwrap()
    }

    fn machine(&self, cfg: OutputConfig) -> Box<dyn FamilyOutput> {
        Inkling2.output(Arc::clone(&self.specials), Arc::clone(&self.table), cfg)
    }
}

fn tool(name: &str) -> ToolDef {
    ToolDef {
        name: name.to_owned(),
        description: None,
        parameters: None,
        strict: None,
    }
}

fn tools_cfg() -> OutputConfig {
    OutputConfig {
        tools: vec![tool("get_weather"), tool("web_search")],
        call_id_seed: 42,
        ..OutputConfig::chat()
    }
}

/// What a client folds from the stream.
#[derive(Debug, Default, PartialEq)]
struct Folded {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
    finish: Option<Finish>,
    events: usize,
}

fn fold(events: &[Event]) -> Folded {
    let mut f = Folded {
        events: events.len(),
        ..Folded::default()
    };
    for e in events {
        match e {
            Event::Reasoning(s) => f.reasoning.push_str(s),
            Event::Content(s) => f.content.push_str(s),
            Event::ToolCallStart { index, name, id } => {
                assert_eq!(*index, f.calls.len());
                assert!(id.starts_with("call_") && id.len() == 29);
                f.calls.push((name.clone(), String::new()));
            }
            Event::ToolCallArgs { index, fragment } => f.calls[*index].1.push_str(fragment),
            Event::End(why) => {
                assert!(f.finish.is_none(), "two ends");
                f.finish = Some(*why);
            }
        }
    }
    f
}

/// Push every id; then `finish(Stop)` as the engine does when the machine has not ended.
fn run(m: &mut dyn FamilyOutput, ids: &[u32]) -> Vec<Event> {
    let mut ev = Vec::new();
    for &id in ids {
        if m.next() == Next::End {
            break;
        }
        ev.extend(m.push(id));
    }
    ev.extend(m.finish(Finish::Stop));
    ev
}

#[test]
fn specials_by_text() {
    let k = kit();
    let s = &k.specials;
    assert_eq!(s.defined_vocab, 200_058);
    assert_eq!(s.eos_ids, [END_SAMPLING]);
    assert_eq!(
        s.chat_stop_ids,
        [END_SAMPLING],
        "only the end of sampling ends a turn"
    );
    for g in GRAMMAR_TOKENS {
        let id = k.enc.full_tokenizer().token_to_id(g).unwrap();
        assert!(!s.is_masked_special(id), "{g} must be generable");
    }
    for id in [
        MESSAGE_USER,
        200_002,
        200_003,
        200_024,
        IMAGE,
        200_056,
        200_057,
        199_999,
    ] {
        assert!(s.is_masked_special(id), "{id} must be masked");
    }
    assert!(!s.is_chat_stop(END_MESSAGE));
    assert_eq!(s.masked_special_ids.len(), 60 - GRAMMAR_TOKENS.len());
    // A tokenizer without the grammar is refused.
    let mut broken: Value =
        serde_json::from_str(&std::fs::read_to_string(tok_path()).unwrap()).unwrap();
    broken["added_tokens"]
        .as_array_mut()
        .unwrap()
        .retain(|t| t["content"].as_str() != Some("<|message_model|>"));
    broken["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("<|message_model|>");
    let broken_tok = Tokenizer::from_bytes(serde_json::to_vec(&broken).unwrap()).unwrap();
    assert!(Inkling2.specials(&broken_tok, vec![]).is_err());
}

#[test]
fn thinking_then_text() {
    let k = kit();
    let ids = k.ids("<|message_model|><|content_thinking|>Let me think.\n<|end_message|><|message_model|><|content_text|>  Hello, world!\n<|end_message|><|content_model_end_sampling|>");
    let mut m = k.machine(OutputConfig::chat());
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!(f.reasoning, "Let me think.\n");
    assert_eq!(f.content, "  Hello, world!\n", "delivered exactly");
    assert_eq!(f.finish, Some(Finish::Stop));
    // Everything but the end of sampling is counted; reasoning = channel token + text + close.
    assert_eq!(m.completion_tokens(), ids.len() as u64 - 1);
    assert_eq!(m.reasoning_tokens(), 1 + "Let me think.\n".len() as u64 + 1);
}

#[test]
fn a_turn_with_no_thinking_channel() {
    let k = kit();
    let ids = k.ids(
        "<|message_model|><|content_text|>Just text.<|end_message|><|content_model_end_sampling|>",
    );
    let mut m = k.machine(OutputConfig::chat());
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!(
        (f.reasoning.as_str(), f.content.as_str()),
        ("", "Just text.")
    );
    assert_eq!(f.finish, Some(Finish::Stop));
    assert_eq!(m.reasoning_tokens(), 0);
}

#[test]
fn end_message_does_not_end_the_turn() {
    let k = kit();
    let mut m = k.machine(OutputConfig::chat());
    for id in k.ids("<|message_model|><|content_text|>a<|end_message|>") {
        m.push(id);
    }
    assert_eq!(m.next(), Next::Free);
    assert_eq!(m.ended(), None);
    let ev = m.push(END_SAMPLING);
    assert_eq!(ev, [Event::End(Finish::Stop)]);
    assert_eq!(m.next(), Next::End);
    assert!(m.push(MESSAGE_MODEL).is_empty(), "nothing after the end");
}

#[test]
fn several_messages_join() {
    let k = kit();
    let ids = k.ids(concat!(
        "<|message_model|><|content_thinking|>one<|end_message|>",
        "<|message_model|><|content_text|>A<|end_message|>",
        "<|message_model|><|content_thinking|>two<|end_message|>",
        "<|message_model|><|content_text|>B<|end_message|>",
        "<|content_model_end_sampling|>"
    ));
    let f = fold(&run(k.machine(OutputConfig::chat()).as_mut(), &ids));
    assert_eq!(f.reasoning, "one\n\ntwo");
    assert_eq!(f.content, "A\n\nB");
}

#[test]
fn two_tool_calls_after_a_thought() {
    let k = kit();
    let ids = k.ids(concat!(
        "<|message_model|><|content_thinking|>Two cities.<|end_message|>",
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris","days":2}}<|end_message|>"#,
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Rome","opts":{"unit":"c","x":[1,2.5,null]}}}<|end_message|>"#,
        "<|content_model_end_sampling|>"
    ));
    let mut m = k.machine(tools_cfg());
    let ev = run(m.as_mut(), &ids);
    let f = fold(&ev);
    assert_eq!(f.reasoning, "Two cities.");
    assert_eq!(f.content, "");
    assert_eq!(
        f.calls,
        [
            (
                "get_weather".to_owned(),
                r#"{"city":"Paris","days":2}"#.to_owned()
            ),
            (
                "get_weather".to_owned(),
                r#"{"city":"Rome","opts":{"unit":"c","x":[1,2.5,null]}}"#.to_owned()
            ),
        ]
    );
    assert_eq!(f.finish, Some(Finish::ToolCalls));
    // Distinct, stable ids.
    let ids_of: Vec<String> = ev
        .iter()
        .filter_map(|e| match e {
            Event::ToolCallStart { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect();
    assert_ne!(ids_of[0], ids_of[1]);
    assert_eq!(ids_of[0], chat::output::call_id(42, 0));
    for (_, args) in &f.calls {
        assert!(serde_json::from_str::<Value>(args).unwrap().is_object());
    }
}

#[test]
fn text_then_a_call_in_one_turn() {
    let k = kit();
    let ids = k.ids(concat!(
        "<|message_model|><|content_text|>Checking.<|end_message|>",
        r#"<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":{}}<|end_message|>"#,
        "<|content_model_end_sampling|>"
    ));
    let f = fold(&run(k.machine(tools_cfg()).as_mut(), &ids));
    assert_eq!(f.content, "Checking.");
    assert_eq!(f.calls, [("web_search".to_owned(), "{}".to_owned())]);
    assert_eq!(f.finish, Some(Finish::ToolCalls));
}

#[test]
fn streaming_deltas_add_up() {
    let k = kit();
    let text = "<|message_model|><|content_thinking|>Ρ think 🌍<|end_message|><|message_model|><|content_text|>héllo 🌍 there<|end_message|><|content_model_end_sampling|>";
    let ids = k.ids(text);
    let mut m = k.machine(OutputConfig::chat());
    let mut pieces = Vec::new();
    let mut all = Vec::new();
    for id in &ids {
        let ev = m.push(*id);
        for e in &ev {
            if let Event::Content(s) = e {
                pieces.push(s.clone());
            }
        }
        all.extend(ev);
    }
    let f = fold(&all);
    assert_eq!(f.reasoning, "Ρ think 🌍");
    assert_eq!(f.content, "héllo 🌍 there");
    assert!(pieces.len() > 5, "content streams token by token");
    assert!(pieces.iter().all(|p| !p.is_empty()));
}

#[test]
fn a_stream_cut_by_max_tokens() {
    let k = kit();
    // In the text channel.
    let ids = k.ids("<|message_model|><|content_thinking|>hm<|end_message|><|message_model|><|content_text|>partial ans");
    let mut m = k.machine(OutputConfig::chat());
    let mut ev = Vec::new();
    for id in &ids {
        ev.extend(m.push(*id));
    }
    ev.extend(m.finish(Finish::Length));
    let f = fold(&ev);
    assert_eq!(
        (f.reasoning.as_str(), f.content.as_str()),
        ("hm", "partial ans")
    );
    assert_eq!(f.finish, Some(Finish::Length));
    assert_eq!(m.completion_tokens(), ids.len() as u64);

    // In the thinking channel.
    let ids = k.ids("<|message_model|><|content_thinking|>still thinking");
    let mut m = k.machine(OutputConfig::chat());
    let mut ev = Vec::new();
    for id in &ids {
        ev.extend(m.push(*id));
    }
    ev.extend(m.finish(Finish::Length));
    let f = fold(&ev);
    assert_eq!(f.reasoning, "still thinking");
    assert_eq!(f.finish, Some(Finish::Length));

    // Inside a call before `"args"` begins (`SeekingArgs`): the unclosed call is dropped; a
    // finished one before it is kept.
    let ids = k.ids(concat!(
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Oslo"}}<|end_message|>"#,
        r#"<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","ar"#
    ));
    let mut m = k.machine(tools_cfg());
    let mut ev = Vec::new();
    for id in &ids {
        ev.extend(m.push(*id));
    }
    ev.extend(m.finish(Finish::Length));
    let f = fold(&ev);
    assert_eq!(
        f.calls,
        [("get_weather".to_owned(), r#"{"city":"Oslo"}"#.to_owned())]
    );
    assert_eq!(f.finish, Some(Finish::Length));

    // Inside a call after `"args"` began streaming: the streamed prefix is preserved and the turn
    // ends with `Finish::Length` (never faking `ToolCalls` or `Stop`).
    let ids = k.ids(concat!(
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Oslo"}}<|end_message|>"#,
        r#"<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":{"q":"cut"#
    ));
    let mut m = k.machine(tools_cfg());
    let mut ev = Vec::new();
    for id in &ids {
        ev.extend(m.push(*id));
    }
    ev.extend(m.finish(Finish::Length));
    let f = fold(&ev);
    assert_eq!(
        f.calls,
        [
            ("get_weather".to_owned(), r#"{"city":"Oslo"}"#.to_owned()),
            ("web_search".to_owned(), r#"{"q":"cut"#.to_owned()),
        ]
    );
    assert_eq!(f.finish, Some(Finish::Length));

    // Inside a header: nothing.
    let ids = k.ids("<|message_model|>get_wea");
    let mut m = k.machine(tools_cfg());
    let mut ev = Vec::new();
    for id in &ids {
        ev.extend(m.push(*id));
    }
    ev.extend(m.finish(Finish::Length));
    assert_eq!(ev, [Event::End(Finish::Length)]);
}

#[test]
fn the_image_placeholder_is_never_delivered() {
    let k = kit();
    let mut ids = k.ids("<|message_model|><|content_text|>a");
    ids.push(IMAGE);
    ids.extend(k.ids("b<|end_message|>"));
    ids.push(IMAGE);
    ids.push(END_SAMPLING);
    let mut m = k.machine(OutputConfig::chat());
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!(f.content, "ab");
    assert!(!f.content.contains("unused"));
    assert_eq!(f.finish, Some(Finish::Stop));
}

#[test]
fn other_specials_and_undefined_ids_end_the_turn() {
    let k = kit();
    let mut ids = k.ids("<|message_model|><|content_text|>x");
    ids.push(MESSAGE_USER);
    ids.extend(k.ids("never"));
    let mut m = k.machine(OutputConfig::chat());
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!((f.content.as_str(), f.finish), ("x", Some(Finish::Stop)));

    let mut ids = k.ids("<|message_model|><|content_text|>y");
    ids.push(200_058);
    let mut m = k.machine(OutputConfig::chat());
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!(f.content, "y");
    assert!(m.undefined_seen());
}

#[test]
fn stop_strings_apply_to_content_only() {
    let k = kit();
    let ids = k.ids("<|message_model|><|content_thinking|>say STOP now<|end_message|><|message_model|><|content_text|>abc STOP def<|end_message|><|content_model_end_sampling|>");
    let cfg = OutputConfig {
        stop: vec!["STOP".to_owned()],
        ..OutputConfig::chat()
    };
    let mut m = k.machine(cfg);
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!(f.reasoning, "say STOP now");
    assert_eq!(f.content, "abc ");
    assert_eq!(f.finish, Some(Finish::Stop));
}

#[test]
fn a_call_without_tools_ends_the_turn() {
    let k = kit();
    let ids = k.ids(r#"<|message_model|><|content_text|>ok<|end_message|><|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{}}<|end_message|>"#);
    let mut m = k.machine(OutputConfig::chat());
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!(f.content, "ok");
    assert!(f.calls.is_empty());
    assert_eq!(f.finish, Some(Finish::Stop));
    assert!(m.cut_tool_markup());
    // tool_choice "none" hides declared tools the same way.
    let cfg = OutputConfig {
        tool_choice: ToolChoice::None,
        ..tools_cfg()
    };
    let mut m = k.machine(cfg);
    let f = fold(&run(m.as_mut(), &ids));
    assert!(f.calls.is_empty() && m.cut_tool_markup());
}

#[test]
fn parallel_tool_calls_false_stops_after_one() {
    let k = kit();
    let ids = k.ids(concat!(
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"A"}}<|end_message|>"#,
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"B"}}<|end_message|>"#,
    ));
    let cfg = OutputConfig {
        parallel_tool_calls: false,
        ..tools_cfg()
    };
    let mut m = k.machine(cfg);
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!(f.calls.len(), 1);
    assert_eq!(f.finish, Some(Finish::ToolCalls));
}

#[test]
fn malformed_call_json_is_passed_through_as_the_arguments() {
    let k = kit();
    let ids = k.ids("<|message_model|>web_search<|content_invoke_tool_json|>not json<|end_message|><|content_model_end_sampling|>");
    let f = fold(&run(k.machine(tools_cfg()).as_mut(), &ids));
    assert_eq!(f.calls, [("web_search".to_owned(), "not json".to_owned())]);
    // No header name: the JSON's name.
    let ids = k.ids(r#"<|message_model|><|content_invoke_tool_json|>{"name":"web_search","args":{"q":1}}<|end_message|>"#);
    let f = fold(&run(k.machine(tools_cfg()).as_mut(), &ids));
    assert_eq!(
        f.calls,
        [("web_search".to_owned(), r#"{"q":1}"#.to_owned())]
    );
}

#[test]
fn a_named_tool_choice_is_forced_after_the_first_message() {
    let k = kit();
    let name_ids = k.enc.encode_text_no_added("web_search").unwrap();
    let cfg = OutputConfig {
        tool_choice: ToolChoice::Named("web_search".to_owned()),
        forced_name_ids: name_ids.clone(),
        ..tools_cfg()
    };
    let mut m = k.machine(cfg);
    // The first message (a thought) is free.
    for id in k.ids("<|message_model|><|content_thinking|>I should search<|end_message|>") {
        assert_eq!(m.next(), Next::Free);
        m.push(id);
    }
    let mut forced = Vec::new();
    while let Next::Force(id) = m.next() {
        forced.push(id);
        m.push(id);
    }
    let mut want = vec![MESSAGE_MODEL];
    want.extend(&name_ids);
    want.push(INVOKE_JSON);
    assert_eq!(forced, want);
    assert_eq!(m.forced_tokens(), want.len() as u64);
    let mut ev = Vec::new();
    for id in k.ids(
        r#"{"name":"web_search","args":{"q":"x"}}<|end_message|><|content_model_end_sampling|>"#,
    ) {
        ev.extend(m.push(id));
    }
    let f = fold(&ev);
    assert_eq!(
        f.calls,
        [("web_search".to_owned(), r#"{"q":"x"}"#.to_owned())]
    );
    assert_eq!(f.finish, Some(Finish::ToolCalls));

    // "required": only the header is forced, and only when no call was made yet.
    let cfg = OutputConfig {
        tool_choice: ToolChoice::Required,
        ..tools_cfg()
    };
    let mut m = k.machine(cfg);
    for id in k.ids("<|message_model|><|content_text|>first<|end_message|>") {
        m.push(id);
    }
    assert_eq!(m.next(), Next::Force(MESSAGE_MODEL));
}

#[test]
fn completions_are_raw_text_to_the_eos() {
    let k = kit();
    let cfg = OutputConfig::completion();
    let mut m = k.machine(cfg);
    let ids = k.ids(
        "<|message_model|><|content_text|>raw<|end_message|><|content_model_end_sampling|>more",
    );
    let f = fold(&run(m.as_mut(), &ids));
    assert_eq!(
        f.content,
        "<|message_model|><|content_text|>raw<|end_message|>"
    );
    assert_eq!(f.finish, Some(Finish::Stop));
    assert_eq!(m.ended(), Some(Finish::Stop));
    let _ = (THINKING, CONTENT_TEXT);
}

#[test]
fn large_tool_call_streams_args_incrementally() {
    let k = kit();
    // Build a >10 KiB JSON args payload with nested objects, arrays, quotes, and backslashes.
    let mut body = String::with_capacity(12_000);
    for i in 0..260 {
        body.push_str(&format!(
            "line {i:03}: fn f() {{ let s = \\\"a\\\\b\\\"; }}\\n"
        ));
    }
    let expected_args =
        format!(r#"{{"path":"src/lib.rs","nested":{{"arr":[1,2,3],"ok":true}},"patch":"{body}"}}"#);
    assert!(expected_args.len() > 10_240);

    let wire = format!(
        r#"<|message_model|>apply_patch<|content_invoke_tool_json|>{{"name":"apply_patch","args":{expected_args}}}<|end_message|><|content_model_end_sampling|>"#
    );
    let ids = k.ids(&wire);
    let mut cfg = tools_cfg();
    cfg.tools.push(tool("apply_patch"));
    let mut m = k.machine(cfg);

    let mut all = Vec::new();
    let mut start_step: Option<usize> = None;
    let mut arg_chunks: Vec<String> = Vec::new();
    let mut events_on_end_message = Vec::new();

    for (step, &id) in ids.iter().enumerate() {
        let ev = m.push(id);
        if id == END_MESSAGE {
            events_on_end_message.extend(ev.clone());
        }
        for e in &ev {
            match e {
                Event::ToolCallStart { index, name, .. } => {
                    assert_eq!(*index, 0);
                    assert_eq!(name, "apply_patch");
                    assert!(start_step.is_none());
                    start_step = Some(step);
                }
                Event::ToolCallArgs { index, fragment } => {
                    assert_eq!(*index, 0);
                    assert!(!fragment.is_empty(), "never emit empty args fragment");
                    arg_chunks.push(fragment.clone());
                }
                _ => {}
            }
        }
        all.extend(ev);
    }

    // Toy tokenizer is 1 token per byte: `ToolCallStart` must arrive as soon as `"args":{`
    // appears, within the first ~50 tokens (far before the 10 KiB body finishes).
    let start_at = start_step.expect("ToolCallStart must be emitted");
    assert!(
        start_at < 60,
        "ToolCallStart arrived too late at token {start_at} of {}",
        ids.len()
    );
    // Every byte of the 10 KiB args value streams incrementally on its own token push.
    assert!(
        arg_chunks.len() > 10_000,
        "expected incremental chunks, got {}",
        arg_chunks.len()
    );
    assert!(
        events_on_end_message.is_empty(),
        "args already finished streaming before <|end_message|>: {events_on_end_message:?}"
    );

    let f = fold(&all);
    assert_eq!(f.finish, Some(Finish::ToolCalls));
    assert_eq!(f.calls.len(), 1);
    assert_eq!(f.calls[0].0, "apply_patch");
    assert_eq!(f.calls[0].1, expected_args);
    let parsed: Value = serde_json::from_str(&f.calls[0].1).unwrap();
    assert_eq!(parsed["path"], "src/lib.rs");
    assert_eq!(parsed["nested"]["ok"], true);
}

#[test]
fn streaming_args_multibyte_utf8_split_across_tokens() {
    let k = kit();
    // Toy tokenizer encodes non-ASCII UTF-8 as 1 token per byte, splitting every 2-, 3-, and
    // 4-byte code point across separate `push()` calls.
    let expected_args =
        r#"{"city":"München 🌧️","note":"café 日本語 🌍 \"brace}\" \\end","arr":["é","中","🚀"]}"#;
    let wire = format!(
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{{"name":"get_weather","args":{expected_args}}}<|end_message|><|content_model_end_sampling|>"#
    );
    let ids = k.ids(&wire);
    let mut m = k.machine(tools_cfg());

    let mut all = Vec::new();
    let mut chunks = Vec::new();
    for &id in &ids {
        let ev = m.push(id);
        for e in &ev {
            if let Event::ToolCallArgs { fragment, .. } = e {
                assert!(!fragment.is_empty());
                assert!(
                    !fragment.contains('\u{FFFD}'),
                    "unexpected replacement char in fragment {fragment:?}"
                );
                chunks.push(fragment.clone());
            }
        }
        all.extend(ev);
    }

    assert!(chunks.len() > 20, "args must stream incrementally");
    let f = fold(&all);
    assert_eq!(f.finish, Some(Finish::ToolCalls));
    assert_eq!(
        f.calls,
        [("get_weather".to_owned(), expected_args.to_owned())]
    );
    let parsed: Value = serde_json::from_str(&f.calls[0].1).unwrap();
    assert_eq!(parsed["city"], "München 🌧️");
    assert_eq!(parsed["arr"][2], "🚀");
}

#[test]
fn header_exceeding_max_header_bytes_exits_silent_buffering() {
    let k = kit();

    // 1. Exact MAX_HEADER_BYTES (256) stays silent in State::Header and works as a tool name.
    let exact_name = "a".repeat(MAX_HEADER_BYTES);
    let exact_wire = format!(
        r#"<|message_model|>{exact_name}<|content_invoke_tool_json|>{{"name":"{exact_name}","args":{{"ok":1}}}}<|end_message|><|content_model_end_sampling|>"#
    );
    let mut cfg = tools_cfg();
    cfg.tools.push(tool(&exact_name));
    let mut m = k.machine(cfg);
    let exact_ids = k.ids(&exact_wire);
    let mut all = Vec::new();
    for &id in &exact_ids {
        let ev = m.push(id);
        // Never leak the 256-byte header as content.
        assert!(
            !ev.iter().any(|e| matches!(e, Event::Content(_))),
            "256-byte header must stay buffered: {ev:?}"
        );
        all.extend(ev);
    }
    let f = fold(&all);
    assert_eq!(f.calls, [(exact_name, r#"{"ok":1}"#.to_owned())]);
    assert_eq!(f.finish, Some(Finish::ToolCalls));

    // 2. Runaway header (> 256 bytes, including a 4-byte emoji straddling byte 256) exits silent
    // buffering at byte 257 and streams all subsequent tokens as Content with zero replacement
    // characters.
    let prefix = "x".repeat(MAX_HEADER_BYTES - 1);
    let tail = "🌍 runaway header text";
    let runaway = format!("{prefix}{tail}");
    let wire = format!("<|message_model|>{runaway}<|end_message|><|content_model_end_sampling|>");
    let ids = k.ids(&wire);
    let mut m = k.machine(OutputConfig::chat());
    let mut first_content_step = None;
    let mut content_chunks = 0usize;
    let mut all = Vec::new();
    for (step, &id) in ids.iter().enumerate() {
        let ev = m.push(id);
        for e in &ev {
            if let Event::Content(s) = e {
                assert!(!s.contains('\u{FFFD}'), "UTF-8 split broke at boundary");
                first_content_step.get_or_insert(step);
                content_chunks += 1;
            }
        }
        all.extend(ev);
    }
    // `<|message_model|>` is step 0; byte 257 is step 257 (first two bytes of emoji after 255 'x').
    assert_eq!(first_content_step, Some(MAX_HEADER_BYTES + 1));
    assert!(
        content_chunks > 10,
        "subsequent tokens must stream live after exiting header"
    );
    let f = fold(&all);
    assert_eq!(f.content, runaway);
    assert_eq!(f.finish, Some(Finish::Stop));

    // 3. Prior content + runaway header inserts the standard "\n\n" message separator.
    let runaway2 = "y".repeat(MAX_HEADER_BYTES + 8);
    let wire2 = format!(
        "<|message_model|><|content_text|>first<|end_message|><|message_model|>{runaway2}<|end_message|><|content_model_end_sampling|>"
    );
    let f2 = fold(&run(
        k.machine(OutputConfig::chat()).as_mut(),
        &k.ids(&wire2),
    ));
    assert_eq!(f2.content, format!("first\n\n{runaway2}"));
    assert_eq!(f2.finish, Some(Finish::Stop));
}

#[test]
fn finish_length_mid_stream_tool_call_and_utf8_cut() {
    let k = kit();

    // 1. Mid-stream cut inside a 4-byte UTF-8 emoji (`🌍` = F0 9F 8C 8D): only first 2 bytes
    // pushed before `finish(Finish::Length)`. Must keep streamed valid UTF-8 prefix, avoid
    // spurious U+FFFD, and end with `Finish::Length` (never ToolCalls/Stop).
    let mut ids = k.ids(r#"<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":{"q":"hi "#);
    ids.extend([0xF0u32, 0x9Fu32]);
    let mut m = k.machine(tools_cfg());
    let mut ev = Vec::new();
    for &id in &ids {
        ev.extend(m.push(id));
    }
    // ToolCallStart and valid prefix must already be emitted before finish().
    assert!(
        ev.iter().any(
            |e| matches!(e, Event::ToolCallStart { index: 0, name, .. } if name == "web_search")
        )
    );
    let end_ev = m.finish(Finish::Length);
    assert_eq!(end_ev, [Event::End(Finish::Length)]);
    ev.extend(end_ev);

    let f = fold(&ev);
    assert_eq!(
        f.calls,
        [("web_search".to_owned(), r#"{"q":"hi "#.to_owned())]
    );
    assert!(!f.calls[0].1.contains('\u{FFFD}'));
    assert_eq!(f.finish, Some(Finish::Length));

    // 2. Cut inside Fallback (`not json` without `<|end_message|>`): unstarted call dropped,
    // finishes with `Finish::Length`.
    let ids = k.ids("<|message_model|>web_search<|content_invoke_tool_json|>not json yet");
    let mut m = k.machine(tools_cfg());
    let mut ev = Vec::new();
    for &id in &ids {
        ev.extend(m.push(id));
    }
    assert!(ev.is_empty());
    ev.extend(m.finish(Finish::Length));
    assert_eq!(ev, [Event::End(Finish::Length)]);
}

#[test]
fn streaming_edge_cases_null_empty_header_parallel_and_fallbacks() {
    let k = kit();

    // 1. `"args": null` (with whitespace, and with empty header) streams `"{}"` before `<|end_message|>`.
    for wire in [
        r#"<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":null}<|end_message|><|content_model_end_sampling|>"#,
        r#"<|message_model|><|content_invoke_tool_json|>{ "name" : "web_search" , "args" : null }<|end_message|><|content_model_end_sampling|>"#,
    ] {
        let ids = k.ids(wire);
        let mut m = k.machine(tools_cfg());
        let mut before_end_msg = Vec::new();
        let mut all = Vec::new();
        let mut seen_end_msg = false;
        for &id in &ids {
            let ev = m.push(id);
            if id == END_MESSAGE {
                seen_end_msg = true;
            }
            if !seen_end_msg {
                before_end_msg.extend(ev.clone());
            }
            all.extend(ev);
        }
        assert!(
            before_end_msg
                .iter()
                .any(|e| matches!(e, Event::ToolCallStart { name, .. } if name == "web_search")),
            "args: null should emit ToolCallStart before <|end_message|>: {wire}"
        );
        assert!(
            before_end_msg
                .iter()
                .any(|e| matches!(e, Event::ToolCallArgs { fragment, .. } if fragment == "{}")),
            "args: null should emit \"{{}}\" before <|end_message|>: {wire}"
        );
        let f = fold(&all);
        assert_eq!(f.calls, [("web_search".to_owned(), "{}".to_owned())]);
        assert_eq!(f.finish, Some(Finish::ToolCalls));
    }

    // 2. `"args"` before `"name"` with empty header falls back cleanly and delivers via deliver_call.
    let ids = k.ids(
        r#"<|message_model|><|content_invoke_tool_json|>{"args":{"q":1},"name":"web_search"}<|end_message|><|content_model_end_sampling|>"#,
    );
    let f = fold(&run(k.machine(tools_cfg()).as_mut(), &ids));
    assert_eq!(
        f.calls,
        [("web_search".to_owned(), r#"{"q":1}"#.to_owned())]
    );
    assert_eq!(f.finish, Some(Finish::ToolCalls));

    // 3. `"args"` before `"name"` WITH non-empty header streams immediately without waiting.
    let ids = k.ids(
        r#"<|message_model|>web_search<|content_invoke_tool_json|>{"args":{"q":1},"name":"web_search"}<|end_message|><|content_model_end_sampling|>"#,
    );
    let mut m = k.machine(tools_cfg());
    let mut started_before_end = false;
    let mut all = Vec::new();
    for &id in &ids {
        let ev = m.push(id);
        if id != END_MESSAGE && ev.iter().any(|e| matches!(e, Event::ToolCallStart { .. })) {
            started_before_end = true;
        }
        all.extend(ev);
    }
    assert!(started_before_end);
    let f = fold(&all);
    assert_eq!(
        f.calls,
        [("web_search".to_owned(), r#"{"q":1}"#.to_owned())]
    );
    assert_eq!(f.finish, Some(Finish::ToolCalls));

    // 4. Escaped `"name"` in JSON with empty header + extra envelope keys before `"args"`.
    let ids = k.ids(
        r#"<|message_model|><|content_invoke_tool_json|>{"meta":{"nested":[1,"}"]},"flag":true,"name":"fn\"a\\b","args":{"k":"v"}}<|end_message|><|content_model_end_sampling|>"#,
    );
    let f = fold(&run(k.machine(tools_cfg()).as_mut(), &ids));
    assert_eq!(
        f.calls,
        [(r#"fn"a\b"#.to_owned(), r#"{"k":"v"}"#.to_owned())]
    );
    assert_eq!(f.finish, Some(Finish::ToolCalls));

    // 5. Missing `"args"` (`{"name":"web_search"}`) falls back to `"{}"`.
    let ids = k.ids(
        r#"<|message_model|><|content_invoke_tool_json|>{"name":"web_search"}<|end_message|><|content_model_end_sampling|>"#,
    );
    let f = fold(&run(k.machine(tools_cfg()).as_mut(), &ids));
    assert_eq!(f.calls, [("web_search".to_owned(), "{}".to_owned())]);
    assert_eq!(f.finish, Some(Finish::ToolCalls));

    // 6. Malformed `"args": nullx` falls back and passes raw text through unchanged.
    let ids = k.ids(
        r#"<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":nullx}<|end_message|><|content_model_end_sampling|>"#,
    );
    let f = fold(&run(k.machine(tools_cfg()).as_mut(), &ids));
    assert_eq!(
        f.calls,
        [(
            "web_search".to_owned(),
            r#"{"name":"web_search","args":nullx}"#.to_owned()
        )]
    );

    // 7. Non-object `"args"` JSON values (array, string, bool, number) stream cleanly without
    // trailing outer `}`.
    for (args_raw, expected) in [
        (r#"[1,2,"a]b"]"#, r#"[1,2,"a]b"]"#),
        (r#""hello \"world\"""#, r#""hello \"world\"""#),
        ("true", "true"),
        ("-42.5", "-42.5"),
    ] {
        let wire = format!(
            r#"<|message_model|>web_search<|content_invoke_tool_json|>{{"name":"web_search","args":{args_raw}}}<|end_message|><|content_model_end_sampling|>"#
        );
        let f = fold(&run(k.machine(tools_cfg()).as_mut(), &k.ids(&wire)));
        assert_eq!(
            f.calls,
            [("web_search".to_owned(), expected.to_owned())],
            "wire={wire}"
        );
        assert_eq!(f.finish, Some(Finish::ToolCalls));
    }

    // 8. Parallel calls mixing object args, `args: null`, and empty header keep sequential
    // indices and distinct IDs.
    let ids = k.ids(concat!(
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>"#,
        r#"<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":null}<|end_message|>"#,
        r#"<|message_model|><|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Tokyo"}}<|end_message|>"#,
        "<|content_model_end_sampling|>"
    ));
    let ev = run(k.machine(tools_cfg()).as_mut(), &ids);
    let f = fold(&ev);
    assert_eq!(
        f.calls,
        [
            ("get_weather".to_owned(), r#"{"city":"Paris"}"#.to_owned()),
            ("web_search".to_owned(), "{}".to_owned()),
            ("get_weather".to_owned(), r#"{"city":"Tokyo"}"#.to_owned()),
        ]
    );
    assert_eq!(f.finish, Some(Finish::ToolCalls));

    // 9. Streamed call ended directly by `<|content_model_end_sampling|>` without `<|end_message|>`
    // finishes with `Finish::ToolCalls` (consistent with already-emitted `ToolCallStart`).
    let ids = k.ids(
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Berlin"}}<|content_model_end_sampling|>"#,
    );
    let f = fold(&run(k.machine(tools_cfg()).as_mut(), &ids));
    assert_eq!(
        f.calls,
        [("get_weather".to_owned(), r#"{"city":"Berlin"}"#.to_owned())]
    );
    assert_eq!(f.finish, Some(Finish::ToolCalls));
}

#[test]
fn soft_think_landing_stages_and_close_without_tools() {
    use chat::output::ThinkBudgetConfig;

    let k = kit();
    let warn1_ids = k.enc.encode_text_no_added("[W1]").unwrap();
    let warn2_ids = k.enc.encode_text_no_added("[W2]").unwrap();
    let cfg = OutputConfig {
        think_budget: Some(ThinkBudgetConfig {
            budget: 256,
            warn1_cap: 32_768,
            warn1_ids: warn1_ids.clone(),
            warn2_ids: warn2_ids.clone(),
            newline_id: None,
        }),
        ..OutputConfig::chat()
    };
    let mut m = k.machine(cfg);
    let mut ev = Vec::new();
    let x_id = k.enc.encode_text_no_added("x").unwrap()[0];

    // Open thinking channel: MESSAGE_MODEL + CONTENT_THINKING (reasoning_tokens = 1).
    ev.extend(m.push(MESSAGE_MODEL));
    ev.extend(m.push(THINKING));
    assert_eq!(m.reasoning_tokens(), 1);
    assert_eq!(m.think_landing_stage(), None);

    // Push free thinking tokens up to 152: warn1 must NOT have fired yet.
    while m.reasoning_tokens() < 152 {
        assert_eq!(m.next(), Next::Free);
        ev.extend(m.push(x_id));
    }
    assert_eq!(m.next(), Next::Free);
    assert_eq!(m.think_landing_stage(), None);

    // Token 153 triggers Stage 1 (`warn1`) with FIFO cue ordering.
    ev.extend(m.push(x_id));
    assert_eq!(m.reasoning_tokens(), 153);
    assert_eq!(m.think_landing_stage(), Some("warn1"));
    let mut forced_w1 = Vec::new();
    while let Next::Force(fid) = m.next() {
        forced_w1.push(fid);
        ev.extend(m.push(fid));
    }
    assert_eq!(forced_w1, warn1_ids);
    assert_eq!(m.think_landing_stage(), Some("warn1"));

    // Continue thinking up to 216; token 217 triggers Stage 2 (`warn2`).
    while m.reasoning_tokens() < 216 {
        assert_eq!(m.next(), Next::Free);
        ev.extend(m.push(x_id));
    }
    assert_eq!(m.next(), Next::Free);
    assert_eq!(m.think_landing_stage(), Some("warn1"));

    ev.extend(m.push(x_id));
    assert_eq!(m.reasoning_tokens(), 217);
    assert_eq!(m.think_landing_stage(), Some("warn2"));
    let mut forced_w2 = Vec::new();
    while let Next::Force(fid) = m.next() {
        forced_w2.push(fid);
        ev.extend(m.push(fid));
    }
    assert_eq!(forced_w2, warn2_ids);
    assert_eq!(m.think_landing_stage(), Some("warn2"));

    // Continue thinking up to 255; token 256 triggers Stage 3 (`close`).
    while m.reasoning_tokens() < 255 {
        assert_eq!(m.next(), Next::Free);
        ev.extend(m.push(x_id));
    }
    assert_eq!(m.next(), Next::Free);
    ev.extend(m.push(x_id));
    assert_eq!(m.reasoning_tokens(), 256);
    assert_eq!(m.think_landing_stage(), Some("closed"));

    // Without tools, Stage 3 forces [END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT] in FIFO order.
    let mut forced_close = Vec::new();
    while let Next::Force(fid) = m.next() {
        forced_close.push(fid);
        ev.extend(m.push(fid));
    }
    assert_eq!(forced_close, vec![END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT]);
    assert_eq!(m.next(), Next::Free);

    // Model now emits final answer cleanly and ends with Finish::Stop.
    for id in k.ids("Final answer.<|end_message|><|content_model_end_sampling|>") {
        ev.extend(m.push(id));
    }
    let f = fold(&ev);
    assert!(
        f.reasoning.contains("[W1]"),
        "warn1 cue must be in reasoning"
    );
    assert!(
        f.reasoning.contains("[W2]"),
        "warn2 cue must be in reasoning"
    );
    assert_eq!(f.content, "Final answer.");
    assert_eq!(f.finish, Some(Finish::Stop));
    assert_eq!(m.think_landing_stage(), Some("closed"));
}

#[test]
fn soft_think_landing_with_tools_allows_tool_call_and_blocks_reentry() {
    use chat::output::ThinkBudgetConfig;

    let k = kit();
    let warn1_ids = k.enc.encode_text_no_added("[W1]").unwrap();
    let warn2_ids = k.enc.encode_text_no_added("[W2]").unwrap();
    let x_id = k.enc.encode_text_no_added("x").unwrap()[0];

    let mk_cfg = || OutputConfig {
        think_budget: Some(ThinkBudgetConfig {
            budget: 100,
            warn1_cap: 32_768,
            warn1_ids: warn1_ids.clone(),
            warn2_ids: warn2_ids.clone(),
            newline_id: None,
        }),
        ..tools_cfg()
    };

    // Case A: Tools active -> Stage 3 forces [END_MESSAGE, MESSAGE_MODEL], allowing a tool call.
    let mut m = k.machine(mk_cfg());
    let mut ev = Vec::new();
    ev.extend(m.push(MESSAGE_MODEL));
    ev.extend(m.push(THINKING));
    while m.think_landing_stage() != Some("closed") {
        match m.next() {
            Next::Force(fid) => ev.extend(m.push(fid)),
            Next::Free => ev.extend(m.push(x_id)),
            Next::End => panic!("unexpected end before close"),
        }
    }
    let mut close_seq = Vec::new();
    while let Next::Force(fid) = m.next() {
        close_seq.push(fid);
        ev.extend(m.push(fid));
    }
    assert_eq!(close_seq, vec![END_MESSAGE, MESSAGE_MODEL]);

    for id in k.ids(
        r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|><|content_model_end_sampling|>"#,
    ) {
        ev.extend(m.push(id));
    }
    let f = fold(&ev);
    assert_eq!(
        f.calls,
        [("get_weather".into(), r#"{"city":"Paris"}"#.into())]
    );
    assert_eq!(f.finish, Some(Finish::ToolCalls));
    assert_eq!(m.think_landing_stage(), Some("closed"));

    // Case B: Model stubbornly attempts to emit CONTENT_THINKING after Stage 3 close ->
    // immediately forced into [END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT] to prevent a loop!
    let mut m2 = k.machine(mk_cfg());
    let mut ev2 = Vec::new();
    ev2.extend(m2.push(MESSAGE_MODEL));
    ev2.extend(m2.push(THINKING));
    while m2.think_landing_stage() != Some("closed") {
        match m2.next() {
            Next::Force(fid) => ev2.extend(m2.push(fid)),
            Next::Free => ev2.extend(m2.push(x_id)),
            Next::End => panic!("unexpected end"),
        }
    }
    while let Next::Force(fid) = m2.next() {
        ev2.extend(m2.push(fid));
    }
    assert_eq!(m2.next(), Next::Free);
    // Stubborn re-entry attempt:
    ev2.extend(m2.push(THINKING));
    let mut reclose_seq = Vec::new();
    while let Next::Force(fid) = m2.next() {
        reclose_seq.push(fid);
        ev2.extend(m2.push(fid));
    }
    assert_eq!(reclose_seq, vec![END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT]);
    for id in k.ids("Recovered answer.<|end_message|><|content_model_end_sampling|>") {
        ev2.extend(m2.push(id));
    }
    let f2 = fold(&ev2);
    assert_eq!(f2.content, "Recovered answer.");
    assert_eq!(f2.finish, Some(Finish::Stop));
}

#[test]
fn soft_think_landing_natural_close_after_warn1_warn1_cap_and_early_close() {
    use chat::output::ThinkBudgetConfig;

    let k = kit();
    let warn1_ids = k.enc.encode_text_no_added("[W1]").unwrap();
    let warn2_ids = k.enc.encode_text_no_added("[W2]").unwrap();
    let x_id = k.enc.encode_text_no_added("x").unwrap()[0];

    // 1. warn1_cap clamps Stage 1 below 60%, and natural close after warn1 reports "warn1".
    let mut m = k.machine(OutputConfig {
        think_budget: Some(ThinkBudgetConfig {
            budget: 1000,
            warn1_cap: 50,
            warn1_ids: warn1_ids.clone(),
            warn2_ids,
            newline_id: None,
        }),
        ..OutputConfig::chat()
    });
    let mut ev = Vec::new();
    ev.extend(m.push(MESSAGE_MODEL));
    ev.extend(m.push(THINKING));
    while m.reasoning_tokens() < 50 {
        assert_eq!(m.next(), Next::Free);
        ev.extend(m.push(x_id));
    }
    assert_eq!(m.think_landing_stage(), Some("warn1"));
    while let Next::Force(fid) = m.next() {
        ev.extend(m.push(fid));
    }
    for id in k.ids("<|end_message|><|message_model|><|content_text|>Early stop<|end_message|><|content_model_end_sampling|>") {
        ev.extend(m.push(id));
    }
    let f = fold(&ev);
    assert_eq!(f.content, "Early stop");
    assert_eq!(f.finish, Some(Finish::Stop));
    assert_eq!(m.think_landing_stage(), Some("warn1"));

    // 2. trigger_early_close works even without think_budget configured (Wave 3a T3 hook).
    let mut m2 = k.machine(OutputConfig::chat());
    let mut ev2 = Vec::new();
    // No-op when idle:
    m2.trigger_early_close();
    assert_eq!(m2.next(), Next::Free);
    assert_eq!(m2.think_landing_stage(), None);

    ev2.extend(m2.push(MESSAGE_MODEL));
    ev2.extend(m2.push(THINKING));
    ev2.extend(m2.push(x_id));
    m2.trigger_early_close();
    assert_eq!(m2.think_landing_stage(), Some("closed"));
    let mut forced = Vec::new();
    while let Next::Force(fid) = m2.next() {
        forced.push(fid);
        ev2.extend(m2.push(fid));
    }
    assert_eq!(forced, vec![END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT]);
    for id in k.ids("Loop broken.<|end_message|><|content_model_end_sampling|>") {
        ev2.extend(m2.push(id));
    }
    let f2 = fold(&ev2);
    assert_eq!(f2.content, "Loop broken.");
    assert_eq!(f2.finish, Some(Finish::Stop));
}
