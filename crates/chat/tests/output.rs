//! Raw completion output machine and `call_id` tests.

use std::path::Path;
use std::sync::Arc;

use chat::detok::ByteTable;
use chat::family::{ChatFamily, Inkling2};
use chat::fold::fold;
use chat::output::{Output, OutputConfig, call_id};
use chat::types::{Event, Finish, Next};
use tokenizers::Tokenizer;

fn kit() -> (Tokenizer, Arc<chat::types::Specials>, Arc<ByteTable>) {
    let tok = Tokenizer::from_file(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tok/inkling2-toy/tokenizer.json"),
    )
    .unwrap();
    let specials = Arc::new(Inkling2.specials(&tok, vec![200_006]).unwrap());
    let table = Arc::new(ByteTable::from_tokenizer(&tok));
    (tok, specials, table)
}

#[test]
fn completion_streams_raw_text_to_eos_or_stop() {
    let (tok, specials, table) = kit();
    let ids = tok
        .encode(
            "Hello 🌍! <|message_model|>STOP ignored<|content_model_end_sampling|>",
            false,
        )
        .unwrap()
        .get_ids()
        .to_vec();
    let mut out = Output::new(
        Arc::clone(&specials),
        Arc::clone(&table),
        OutputConfig {
            stop: vec!["STOP".into()],
            ..OutputConfig::completion()
        },
    );
    let mut ev = Vec::new();
    for id in ids {
        if out.next() == Next::End {
            break;
        }
        ev.extend(out.push(id));
    }
    let f = fold(&ev);
    assert_eq!(f.content, "Hello 🌍! <|message_model|>");
    assert_eq!(f.finish, Some(Finish::Stop));
    assert_eq!(out.ended(), Some(Finish::Stop));
}

#[test]
fn completion_stops_on_undefined_and_length() {
    let (tok, specials, table) = kit();
    let mut out = Output::new(
        Arc::clone(&specials),
        Arc::clone(&table),
        OutputConfig::completion(),
    );
    let mut ev = Vec::new();
    for &id in tok.encode("abc", false).unwrap().get_ids() {
        ev.extend(out.push(id));
    }
    ev.extend(out.push(200_058)); // undefined
    assert!(out.undefined_seen());
    assert_eq!(fold(&ev).content, "abc");
    assert_eq!(fold(&ev).finish, Some(Finish::Stop));

    let mut out2 = Output::new(specials, table, OutputConfig::completion());
    let mut ev2 = Vec::new();
    for &id in tok.encode("partial", false).unwrap().get_ids() {
        ev2.extend(out2.push(id));
    }
    ev2.extend(out2.finish(Finish::Length));
    assert_eq!(ev2.last(), Some(&Event::End(Finish::Length)));
    assert_eq!(fold(&ev2).content, "partial");
}

#[test]
fn call_ids_are_deterministic_and_alphanumeric() {
    let a = call_id(42, 0);
    let b = call_id(42, 0);
    let c = call_id(42, 1);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert!(a.starts_with("call_") && a.len() == 29);
    assert!(a[5..].bytes().all(|x| x.is_ascii_alphanumeric()));
}
