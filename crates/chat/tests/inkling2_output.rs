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

    // Inside a call: the unclosed call is dropped; a finished one before it is kept.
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
        [("get_weather".to_owned(), r#"{"city":"Oslo"}"#.to_owned())]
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
