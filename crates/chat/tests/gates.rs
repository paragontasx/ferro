//! ByteTable, Utf8Carry, WhitespaceGate, StopGate, and Inkling 2 specials tests.

use std::path::Path;

use chat::detok::{ByteTable, Utf8Carry};
use chat::family::{ChatFamily, Inkling2};
use chat::gate::{StopGate, StopOutput, WhitespaceGate};
use chat::vocab::VocabError;
use tokenizers::Tokenizer;

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
}

fn load_toy_tokenizer() -> Tokenizer {
    Tokenizer::from_file(repo_root().join("fixtures/tok/inkling2-toy/tokenizer.json"))
        .expect("load inkling2 toy tokenizer")
}

#[test]
fn specials_are_found_by_text() {
    let tok = load_toy_tokenizer();
    let eos_ids = vec![200_006];
    let specials = Inkling2
        .specials(&tok, eos_ids.clone())
        .expect("resolve toy specials");

    assert_eq!(specials.defined_vocab, 200_058);
    assert_eq!(specials.eos_ids, eos_ids);
    assert_eq!(specials.chat_stop_ids, vec![200_006]);
    assert!(specials.is_defined(0));
    assert!(specials.is_defined(200_057));
    assert!(!specials.is_defined(200_058));
    assert!(specials.is_eos(200_006));
    assert!(specials.is_chat_stop(200_006));
    assert!(!specials.is_chat_stop(200_010));

    // All 60 added tokens sorted descending by content length.
    assert_eq!(specials.added_tokens.len(), 60);
    for pair in specials.added_tokens.windows(2) {
        assert!(
            pair[0].0.len() >= pair[1].0.len(),
            "added_tokens must be sorted descending by length: {:?} before {:?}",
            pair[0],
            pair[1]
        );
    }

    // Tokenizer missing a required tag returns VocabError::MissingTag.
    let mut broken: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(repo_root().join("fixtures/tok/inkling2-toy/tokenizer.json"))
            .unwrap(),
    )
    .unwrap();
    broken["added_tokens"]
        .as_array_mut()
        .unwrap()
        .retain(|t| t["content"].as_str() != Some("<|content_model_end_sampling|>"));
    broken["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("<|content_model_end_sampling|>");
    let broken_tok = Tokenizer::from_bytes(serde_json::to_vec(&broken).unwrap()).unwrap();
    let err = Inkling2.specials(&broken_tok, vec![]).unwrap_err();
    assert!(
        matches!(
            err,
            VocabError::MissingTag("<|content_model_end_sampling|>")
        ),
        "expected MissingTag, got {err:?}"
    );
}

#[test]
fn byte_table_equals_the_tokenizers_decode() {
    let tok = load_toy_tokenizer();
    let table = ByteTable::from_tokenizer(&tok);
    assert_eq!(table.defined_vocab(), 200_058);
    assert_eq!(table.get(200_058), None);

    // Every single byte token 0..256 must map to its exact single byte.
    for b in 0u32..256 {
        assert_eq!(table.get(b), Some(&[b as u8][..]), "byte token {b}");
    }

    // Every added token 199_998..200_058 must map to its exact UTF-8 spelling.
    for id in 199_998u32..200_058 {
        let spelling = tok.id_to_token(id).expect("added token spelling");
        assert_eq!(
            table.get(id),
            Some(spelling.as_bytes()),
            "added token {id} ({spelling})"
        );
    }

    let texts = [
        "What is 19 × 23? Answer with the number only.",
        "Café naïve résumé — 19 × 23 = 437 🚀 日本語 한국어 Ελληνικά",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi!<|end_message|>",
        r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"München 🌧️"}}<|end_message|><|content_model_end_sampling|>"#,
    ];

    for text in &texts {
        let enc = tok.encode(*text, false).expect("encode");
        let ids = enc.get_ids();
        let expected = tok.decode(ids, false).expect("decode");

        let mut carry = Utf8Carry::new();
        let mut decoded = String::new();
        for &id in ids {
            let bytes = table.get(id).expect("defined id");
            decoded.push_str(&carry.push(bytes));
        }
        decoded.push_str(&carry.finish());
        assert_eq!(decoded, expected);
        assert_eq!(decoded, *text);
    }
}

#[test]
fn utf8_carry_over_every_split() {
    let text = "Aé中🚀!";
    let raw = text.as_bytes();
    assert_eq!(raw.len(), 1 + 2 + 3 + 4 + 1);

    for split in 0..=raw.len() {
        let mut carry = Utf8Carry::new();
        let mut out = String::new();
        out.push_str(&carry.push(&raw[..split]));
        out.push_str(&carry.push(&raw[split..]));
        out.push_str(&carry.finish());
        assert_eq!(out, text, "2-way split at {split}");
    }

    for a in 0..=raw.len() {
        for b in a..=raw.len() {
            let mut carry = Utf8Carry::new();
            let mut out = String::new();
            out.push_str(&carry.push(&raw[..a]));
            out.push_str(&carry.push(&raw[a..b]));
            out.push_str(&carry.push(&raw[b..]));
            out.push_str(&carry.finish());
            assert_eq!(out, text, "3-way split at ({a}, {b})");
        }
    }

    let truncated_cases: &[(&[u8], &str)] = &[
        (&[b'x', 0xC3], "x\u{FFFD}"),
        (&[b'x', 0xE4], "x\u{FFFD}"),
        (&[b'x', 0xE4, 0xB8], "x\u{FFFD}"),
        (&[b'x', 0xF0], "x\u{FFFD}"),
        (&[b'x', 0xF0, 0x9F], "x\u{FFFD}"),
        (&[b'x', 0xF0, 0x9F, 0x9A], "x\u{FFFD}"),
        (&[0xFF, b'a'], "\u{FFFD}a"),
        (&[0xF0, 0x9F, b'a', 0xF0], "\u{FFFD}a\u{FFFD}"),
    ];
    for &(bytes, expected) in truncated_cases {
        let mut carry = Utf8Carry::new();
        let mut out = String::new();
        for chunk in bytes.chunks(1) {
            out.push_str(&carry.push(chunk));
        }
        out.push_str(&carry.finish());
        assert_eq!(out, expected, "1-byte feed for {bytes:x?}");

        let mut carry2 = Utf8Carry::new();
        let mut out2 = carry2.push(bytes);
        out2.push_str(&carry2.finish());
        assert_eq!(out2, expected, "whole feed for {bytes:x?}");
    }
}

#[test]
fn whitespace_gate_trims_like_strip() {
    let input = "  \n hello \t world  \n ";
    let expected = "hello \t world";
    assert_eq!(input.trim(), expected);

    for a in 0..=input.len() {
        let mut gate = WhitespaceGate::new();
        let mut out = String::new();
        out.push_str(&gate.push(&input[..a]));
        out.push_str(&gate.push(&input[a..]));
        gate.finish();
        assert_eq!(out, expected, "2-way split at {a}");

        for b in a..=input.len() {
            let mut gate3 = WhitespaceGate::new();
            let mut out3 = String::new();
            out3.push_str(&gate3.push(&input[..a]));
            out3.push_str(&gate3.push(&input[a..b]));
            out3.push_str(&gate3.push(&input[b..]));
            gate3.finish();
            assert_eq!(out3, expected, "3-way split at ({a}, {b})");
        }
    }

    for blank in ["", " ", "  \n\t\r\n  "] {
        let mut gate = WhitespaceGate::new();
        let mut out = String::new();
        for ch in blank.chars() {
            let mut buf = [0u8; 4];
            out.push_str(&gate.push(ch.encode_utf8(&mut buf)));
        }
        gate.finish();
        assert_eq!(out, "");
        assert!(!gate.has_emitted());
    }
}

#[test]
fn stop_gate_over_every_split() {
    fn run_partition(stops: &[&str], text: &str, mask: u32) -> (String, bool) {
        let boundaries: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(text.len()))
            .collect();
        let n_chars = boundaries.len() - 1;
        let mut gate = StopGate::new(stops.iter().map(|s| (*s).to_owned()).collect());
        let mut emitted = String::new();
        let mut matched = false;
        let mut seg_start = 0usize;
        for c in 0..n_chars {
            let is_last = c + 1 == n_chars;
            if is_last || (mask & (1u32 << c)) != 0 {
                let piece = &text[boundaries[seg_start]..boundaries[c + 1]];
                let StopOutput { emit, matched: m } = gate.push(piece);
                emitted.push_str(&emit);
                if m {
                    matched = true;
                    break;
                }
                seg_start = c + 1;
            }
        }
        if !matched {
            emitted.push_str(&gate.finish());
        }
        (emitted, matched)
    }

    let ascii = "abcSTOPdef";
    for mask in 0u32..(1u32 << (ascii.chars().count() - 1)) {
        let (emitted, matched) = run_partition(&["STOP"], ascii, mask);
        assert!(matched);
        assert_eq!(emitted, "abc");
    }

    let utf8_text = "αβ🛑停!γδ";
    let utf8_stop = "🛑停!";
    let n_utf8 = utf8_text.chars().count();
    for mask in 0u32..(1u32 << (n_utf8 - 1)) {
        let (emitted, matched) = run_partition(&[utf8_stop], utf8_text, mask);
        assert!(matched);
        assert_eq!(emitted, "αβ");
    }

    let overlap = "STSTOP";
    for mask in 0u32..(1u32 << (overlap.chars().count() - 1)) {
        let (emitted, matched) = run_partition(&["STOP"], overlap, mask);
        assert!(matched);
        assert_eq!(emitted, "ST");
    }
}

#[test]
fn earliest_and_shortest_stop_wins() {
    {
        let mut gate = StopGate::new(vec!["STOP".into(), "cST".into(), "O".into()]);
        let out = gate.push("abcSTOPdef");
        assert!(out.matched);
        assert_eq!(out.emit, "ab");
        assert_eq!(gate.matched_stop(), Some("cST"));
    }

    for stops in [vec!["STOP", "ST", "STO"], vec!["ST", "STOP", "STO"]] {
        let mut gate = StopGate::new(stops.into_iter().map(str::to_owned).collect());
        let out = gate.push("abcSTOPdef");
        assert!(out.matched);
        assert_eq!(out.emit, "abc");
        assert_eq!(gate.matched_stop(), Some("ST"));
    }

    {
        let mut gate = StopGate::new(vec!["STOP".into()]);
        let r1 = gate.push("abcST");
        assert!(!r1.matched);
        assert_eq!(r1.emit, "abc");
        let r2 = gate.push("O");
        assert!(!r2.matched);
        assert_eq!(r2.emit, "");
        assert_eq!(gate.finish(), "STO");
        assert_eq!(gate.finish(), "");
    }
}
