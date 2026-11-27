//! Chat family dispatch and Inkling 2 family contract tests.

use std::sync::Arc;

use chat::detok::ByteTable;
use chat::family::{ChatFamily, FamilyOutput, Inkling2, for_model_type};
use chat::output::OutputConfig;
use chat::template::{ChatTemplate, SELF_TEST_EXPECTED, TESTED_INKLING2_SHA256, TemplateError};
use chat::types::{ApiError, ChatRequest, Rendered, RequestEffort, Specials};
use serde_json::{Map, Value};
use tokenizers::Tokenizer;

fn repo() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn toy() -> (Tokenizer, Arc<Specials>, Arc<ByteTable>) {
    let tok =
        Tokenizer::from_file(repo().join("fixtures/tok/inkling2-toy/tokenizer.json")).unwrap();
    let specials = Arc::new(Inkling2.specials(&tok, vec![200_006]).unwrap());
    let table = Arc::new(ByteTable::from_tokenizer(&tok));
    (tok, specials, table)
}

#[test]
fn inkling2_loop_selects_its_family() {
    let ik = for_model_type("inkling2_loop").expect("Inkling 2 is served");
    assert_eq!(ik.model_type(), "inkling2_loop");
    assert_eq!(ik.display_name(), "Inkling 2");
    assert_eq!(ik.tested_template_sha256(), TESTED_INKLING2_SHA256);
    assert!(for_model_type("llama").is_none());
}

#[test]
fn the_family_template_kit_loads_and_self_tests() {
    let builtin = ChatTemplate::builtin();
    assert_eq!(builtin.sha256(), TESTED_INKLING2_SHA256);
    assert!(builtin.is_tested_sha256());
    Inkling2.self_test(&builtin).unwrap();
    builtin.self_test().unwrap();

    let broken = ChatTemplate::compile("{{ messages[0].content }}").unwrap();
    assert!(matches!(
        Inkling2.self_test(&broken),
        Err(TemplateError::SelfTestFailed { .. })
    ));
    assert!(SELF_TEST_EXPECTED.starts_with("<|message_system|>tool_declare"));

    let dir = tempfile::tempdir().unwrap();
    let a = ChatTemplate::load_from_dir(dir.path()).unwrap();
    let b = ChatTemplate::load_for_family(dir.path(), &Inkling2).unwrap();
    assert_eq!(a.sha256(), b.sha256());
    assert_eq!(a.origin(), b.origin());
}

/// A family with no built-in template refuses a pack that carries none.
struct NoBuiltin;

impl ChatFamily for NoBuiltin {
    fn model_type(&self) -> &'static str {
        "no_builtin"
    }
    fn display_name(&self) -> &'static str {
        "none"
    }
    fn builtin_template(&self) -> Option<&'static str> {
        None
    }
    fn tested_template_sha256(&self) -> &'static str {
        ""
    }
    fn self_test(&self, _: &ChatTemplate) -> Result<(), TemplateError> {
        Ok(())
    }
    fn specials(
        &self,
        tok: &Tokenizer,
        eos: Vec<u32>,
    ) -> Result<Specials, chat::vocab::VocabError> {
        Inkling2.specials(tok, eos)
    }
    fn output(
        &self,
        s: Arc<Specials>,
        t: Arc<ByteTable>,
        c: OutputConfig,
    ) -> Box<dyn FamilyOutput> {
        Inkling2.output(s, t, c)
    }
    fn check_messages(&self, messages: &[Value]) -> Result<(), ApiError> {
        Inkling2.check_messages(messages)
    }
    fn request_effort(
        &self,
        obj: &Map<String, Value>,
        ignored: &mut Vec<String>,
    ) -> Result<RequestEffort, ApiError> {
        Inkling2.request_effort(obj, ignored)
    }
    fn render(&self, tmpl: &ChatTemplate, req: &ChatRequest) -> Result<Rendered, ApiError> {
        Inkling2.render(tmpl, req)
    }
}

#[test]
fn a_family_without_a_builtin_refuses_a_pack_without_a_template() {
    let dir = tempfile::tempdir().unwrap();
    let err = ChatTemplate::load_for_family(dir.path(), &NoBuiltin).unwrap_err();
    assert!(
        err.to_string().contains("no_builtin has no built-in one"),
        "{err}"
    );
}

#[test]
fn inkling2_output_machine_handles_chat_turn() {
    let (tok, specials, table) = toy();
    let text = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>437<|end_message|><|content_model_end_sampling|>";
    let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
    let mut out = Inkling2.output(specials, table, OutputConfig::chat());
    let mut ev = Vec::new();
    for &id in &ids {
        ev.extend(out.push(id));
    }
    let folded = chat::fold::fold(&ev);
    assert_eq!(folded.reasoning, "plan");
    assert_eq!(folded.content, "437");
    assert_eq!(out.ended(), Some(chat::types::Finish::Stop));
}
