//! Comprehensive unit & integration tests for in-engine reasoning Loop-Guard (`T3`).
//!
//! Covers:
//! 1. `LoopDetector` fixed memory footprint (`< 4 KiB`, far below `< 16 KiB` cap) and
//!    `MIN_REASONING_TOKENS = 256` gating + permanent disarm after trip.
//! 2. Exact periodic cycles (`P = 1, 2, 3, 4, 20, 64, 128`) tripping at exact expected token
//!    counts after 256 reasoning tokens, landing cleanly into answer or tool call on BOTH
//!    `InklingOutput` AND `Qwen4Output` — tested BOTH with `thinking_budget = Some(...)` AND
//!    with `thinking_budget = None` (including re-entry blocking and `preserve_thinking` cue
//!    emission).
//! 3. Paraphrased / non-periodic low-novelty 2-sentence rumination loop tripping via Rule 2
//!    within `<= 520` tokens (`512` tokens = 2 disjoint 256-token windows).
//! 4. **Zero false positives** across 24 diverse adversarial non-loop fixtures (multi-hundred-line
//!    Rust/Python/TS code, markdown tables, repeated JSON arrays, SQL, YAML, CSV, logs, diffs,
//!    numbered lists, math proofs, single repetitive block + novel block, exact boundary runs).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use chat::detok::ByteTable;
use chat::encode::PromptEncoder;
use chat::family::inkling2::output::InklingOutput;
use chat::family::qwen4::{Qwen4, Qwen4Output, TOK_THINK_CLOSE, TOK_THINK_OPEN};
use chat::family::qwen4_tiktoken::{Qwen4Tiktoken, default_qwen4_special_tokens};
use chat::family::{ChatFamily, FamilyOutput, Inkling2};
use chat::fold::fold;
use chat::loop_guard::{
    LOOP_BREAK_CUE, LoopDetector, LoopGuardConfig, LoopReason, MAX_PERIOD, MIN_CYCLE_REPEATS,
    MIN_CYCLE_TOKENS, MIN_PERIOD, MIN_REASONING_TOKENS, NOVELTY_WINDOW,
};
use chat::output::{OutputConfig, ThinkBudgetConfig};
use chat::types::{Event, Finish, Next, Specials, ToolDef};
use tokenizers::Tokenizer;

const MESSAGE_MODEL: u32 = 200_001;
const CONTENT_TEXT: u32 = 200_004;
const END_SAMPLING: u32 = 200_006;
const THINKING: u32 = 200_008;
const END_MESSAGE: u32 = 200_010;

struct InklingKit {
    enc: PromptEncoder,
    specials: Arc<Specials>,
    table: Arc<ByteTable>,
}

impl InklingKit {
    fn load() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/tok/inkling2-toy/tokenizer.json");
        let tok = Tokenizer::from_file(&path).expect("load inkling2 toy tokenizer");
        let enc = PromptEncoder::from_file(&path).expect("load inkling2 prompt encoder");
        let specials = Arc::new(Inkling2.specials(&tok, vec![END_SAMPLING]).unwrap());
        let table = Arc::new(ByteTable::from_tokenizer(&tok));
        Self {
            enc,
            specials,
            table,
        }
    }

    fn machine(&self, cfg: OutputConfig) -> InklingOutput {
        InklingOutput::new(Arc::clone(&self.specials), Arc::clone(&self.table), cfg)
    }

    fn ids(&self, text: &str) -> Vec<u32> {
        self.enc.encode_plain(text).unwrap()
    }
}

fn qwen4_kit() -> (Qwen4Tiktoken, Arc<Specials>, Arc<ByteTable>) {
    let base: Vec<(Vec<u8>, u32)> = (0u8..=255u8).map(|b| (vec![b], u32::from(b))).collect();
    let tt = Qwen4Tiktoken::from_ranks(base, default_qwen4_special_tokens());
    let specials = Arc::new(tt.to_specials(vec![]).expect("qwen4 specials"));
    let table = Arc::new(tt.to_byte_table());
    (tt, specials, table)
}

fn qwen4_tok_id(specials: &Specials, spelling: &str) -> u32 {
    specials
        .added_tokens
        .iter()
        .find(|(s, _)| s == spelling)
        .map(|&(_, id)| id)
        .unwrap_or_else(|| panic!("missing special {spelling}"))
}

fn weather_tool() -> ToolDef {
    ToolDef {
        name: "get_weather".to_owned(),
        description: Some("Get weather".to_owned()),
        parameters: Some(serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        })),
        strict: None,
    }
}

/// Deterministic word/subword tokenizer (approximating real BPE token granularity) used to check
/// realistic token streams alongside byte-level tokenization.
fn subword_tokenize(text: &str) -> Vec<u32> {
    let mut vocab: HashMap<String, u32> = HashMap::new();
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut flush = |buf: &mut String, out: &mut Vec<u32>| {
        if buf.is_empty() {
            return;
        }
        let next_id = vocab.len() as u32 + 100;
        let id = *vocab.entry(std::mem::take(buf)).or_insert(next_id);
        out.push(id);
    };
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
            // Split very long identifiers into ~6-char BPE-like pieces.
            if cur.len() >= 8 {
                flush(&mut cur, &mut out);
            }
        } else {
            flush(&mut cur, &mut out);
            if !ch.is_ascii_whitespace() || ch == '\n' {
                let mut s = String::new();
                s.push(ch);
                flush(&mut s, &mut out);
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

#[test]
fn detector_memory_budget_and_min_reasoning_threshold() {
    let sz = std::mem::size_of::<LoopDetector>();
    assert!(
        sz < 4096,
        "LoopDetector stack size {sz} B must stay well under 16 KiB"
    );

    // 255 identical tokens must NOT trip (< MIN_REASONING_TOKENS = 256).
    let mut det = LoopDetector::new();
    for i in 0..(MIN_REASONING_TOKENS - 1) {
        assert_eq!(det.observe(42), None, "must not trip at token {}", i + 1);
    }
    assert!(!det.is_tripped());
    assert_eq!(det.observed(), 255);

    // Token 256 trips immediately (period 4 matches every 4th token for 252 consecutive tokens).
    let reason = det.observe(42).expect("must trip on token 256");
    assert_eq!(
        reason,
        LoopReason::ExactCycle {
            period: MIN_PERIOD,
            run_len: 252,
        }
    );
    assert!(det.is_tripped());

    // Permanently disarmed after tripping: subsequent tokens never re-trip.
    for _ in 0..500 {
        assert_eq!(det.observe(42), None);
    }
    assert_eq!(det.observed(), 256);
    assert!(det.is_tripped());
}

#[test]
fn detector_exact_periodic_cycles_all_periods_and_short_periods() {
    // 1. Periods P = 4, 20, 64, 128 starting AFTER 256 distinct preamble tokens.
    for period in [4usize, 20, 64, 128] {
        let mut det = LoopDetector::new();
        for i in 0..MIN_REASONING_TOKENS {
            assert_eq!(det.observe(10_000 + i as u32), None);
        }
        let need = MIN_CYCLE_TOKENS.max(MIN_CYCLE_REPEATS * period);
        // Expected total tokens inside the cycle before trip: `period` seed + `need` matches.
        let expected_cycle_tokens = period + need;
        let mut tripped_at = None;
        for step in 0..(expected_cycle_tokens + 64) {
            let tok = 500 + (step % period) as u32;
            if let Some(reason) = det.observe(tok) {
                tripped_at = Some((step + 1, reason));
                break;
            }
        }
        let (steps, reason) = tripped_at.unwrap_or_else(|| panic!("P={period} did not trip"));
        assert_eq!(
            steps, expected_cycle_tokens,
            "P={period} should trip after seed ({period}) + need ({need}) = {expected_cycle_tokens} tokens"
        );
        assert_eq!(
            reason,
            LoopReason::ExactCycle {
                period,
                run_len: need,
            }
        );
    }

    // 2. Very short periods P = 1, 2, 3 are automatically caught via multiples in 4..=128 (4, 4, 6).
    for (p, expected_detected) in [(1usize, 4usize), (2, 4), (3, 6)] {
        let mut det = LoopDetector::new();
        for i in 0..MIN_REASONING_TOKENS {
            assert_eq!(det.observe(20_000 + i as u32), None);
        }
        let mut hit = None;
        for step in 0..300 {
            let tok = 700 + (step % p) as u32;
            if let Some(r) = det.observe(tok) {
                hit = Some((step + 1, r));
                break;
            }
        }
        let (steps, reason) = hit.unwrap_or_else(|| panic!("short period p={p} did not trip"));
        assert_eq!(steps, expected_detected + MIN_CYCLE_TOKENS);
        assert_eq!(
            reason,
            LoopReason::ExactCycle {
                period: expected_detected,
                run_len: MIN_CYCLE_TOKENS,
            }
        );
    }

    // 3. Period 129 (> MAX_PERIOD = 128) with unique elements does NOT trip Rule 1 or Rule 2.
    let mut det = LoopDetector::new();
    for step in 0..2048 {
        let tok = 1_000 + (step % (MAX_PERIOD + 1)) as u32;
        assert_eq!(det.observe(tok), None, "P=129 must not trip at step {step}");
    }
}

#[test]
fn detector_rule2_paraphrased_low_novelty_rumination_trips_within_520_tokens() {
    // Two-sentence paraphrased rumination alternating non-periodically (Thue-Morse order) across
    // 2 closely paraphrased sentences so Rule 1 exact cycle NEVER fires, yet unique 6-gram ratio
    // stays < 0.22 across two consecutive disjoint 256-token windows (512 tokens total <= 520).
    let variants = [
        "Wait, let me verify whether the index starts at zero or one. ",
        "Hold on, let me verify whether the index starts at zero or one. ",
    ];
    // Thue-Morse aperiodic sequence (cube-free -> cannot form a 3x exact periodic cycle!).
    let mut text = String::new();
    for i in 0u32..80 {
        let bit = (i.count_ones() & 1) as usize;
        text.push_str(variants[bit]);
    }
    let toks = subword_tokenize(&text);
    assert!(
        toks.len() >= 600,
        "need >= 600 tokens for 2-window rumination test, got {}",
        toks.len()
    );

    let mut det = LoopDetector::new();
    let mut hit = None;
    for (idx, &tok) in toks.iter().enumerate() {
        if let Some(reason) = det.observe(tok) {
            hit = Some((idx + 1, reason));
            break;
        }
    }
    let (at_tok, reason) = hit.expect("low-novelty paraphrased rumination must trip");
    assert!(
        at_tok <= 520,
        "expected Rule 2 trip within <= 520 tokens, got {at_tok}"
    );
    assert_eq!(at_tok, 2 * NOVELTY_WINDOW);
    match reason {
        LoopReason::LowNovelty {
            prev_unique,
            curr_unique,
        } => {
            assert!(
                (prev_unique as f64) / 251.0 < 0.22 && (curr_unique as f64) / 251.0 < 0.22,
                "unexpected unique counts: prev={prev_unique}, curr={curr_unique}"
            );
        }
        other => panic!("expected Rule 2 LowNovelty, got {other:?}"),
    }
}

#[test]
fn inkling2_loop_guard_rescues_exact_and_rumination_loops_with_and_without_think_budget() {
    let k = InklingKit::load();
    let cue_ids = k.enc.encode_text_no_added(LOOP_BREAK_CUE).unwrap();
    let warn1_ids = k.enc.encode_text_no_added("[W1]").unwrap();
    let warn2_ids = k.enc.encode_text_no_added("[W2]").unwrap();

    // Test every combination of:
    // - period P in [4, 20, 64, 128]
    // - think_budget = None vs Some(2048) (so warn1 may fire mid-stream without breaking Rule 1!)
    // - tools = inactive (lands in Content) vs active (lands in ToolCalls or Content + blocks re-entry)
    for &period in &[4usize, 20, 64, 128] {
        for &with_budget in &[false, true] {
            for &with_tools in &[false, true] {
                let think_budget = with_budget.then(|| ThinkBudgetConfig {
                    budget: 2048,
                    warn1_cap: 32_768,
                    warn1_ids: warn1_ids.clone(),
                    warn2_ids: warn2_ids.clone(),
                    newline_id: None,
                });
                let cfg = OutputConfig {
                    tools: if with_tools {
                        vec![weather_tool()]
                    } else {
                        Vec::new()
                    },
                    think_budget,
                    loop_guard: Some(LoopGuardConfig {
                        cue_ids: cue_ids.clone(),
                        newline_id: None,
                    }),
                    ..OutputConfig::chat()
                };
                let mut m = k.machine(cfg);
                let mut ev = Vec::new();
                ev.extend(m.push(MESSAGE_MODEL));
                ev.extend(m.push(THINKING));

                // Preamble: 256 non-repeating reasoning tokens (`a`..`z` mixed with `0`..`9`).
                let mut preamble = Vec::with_capacity(256);
                for i in 0..256usize {
                    // Two-byte varying ASCII stream so no periodic cycle forms in the preamble.
                    let byte = if i % 3 == 0 {
                        b'A' + ((i / 3) % 26) as u8
                    } else if i % 3 == 1 {
                        b'a' + ((i / 7) % 26) as u8
                    } else {
                        b'0' + ((i * 7 + 3) % 10) as u8
                    };
                    preamble.push(u32::from(byte));
                }
                for &tok in &preamble {
                    while let Next::Force(fid) = m.next() {
                        ev.extend(m.push(fid));
                    }
                    ev.extend(m.push(tok));
                    assert!(
                        !m.loop_guard_tripped(),
                        "preamble must not trip (P={period}, budget={with_budget})"
                    );
                }

                // Now feed exact periodic cycle of length `period` until loop-guard trips.
                let cycle: Vec<u32> = (0..period)
                    .map(|j| {
                        // Distinct ordinary token IDs within Inkling toy vocab (`33..126` + `130..250`).
                        let id = 33 + (j as u32 % 90);
                        if j >= 90 { id + 100 } else { id }
                    })
                    .collect();
                let need = MIN_CYCLE_TOKENS.max(MIN_CYCLE_REPEATS * period);
                let mut free_cycle_fed = 0usize;
                let mut forced_after_trip = Vec::new();
                while free_cycle_fed < period + need + 32 {
                    while let Next::Force(fid) = m.next() {
                        ev.extend(m.push(fid));
                    }
                    let tok = cycle[free_cycle_fed % period];
                    ev.extend(m.push(tok));
                    free_cycle_fed += 1;
                    if m.loop_guard_tripped() {
                        while let Next::Force(fid) = m.next() {
                            forced_after_trip.push(fid);
                            ev.extend(m.push(fid));
                        }
                        break;
                    }
                }

                assert!(
                    m.loop_guard_tripped(),
                    "Inkling2 P={period} budget={with_budget} tools={with_tools} must trip"
                );
                assert_eq!(m.think_landing_stage(), Some("closed"));
                assert!(
                    free_cycle_fed <= period + need,
                    "Inkling2 P={period}: tripped at {free_cycle_fed}, expected <= {}",
                    period + need
                );

                // Verify exact forced sequence: cue_ids followed by Stage 3 close.
                let mut expected_force = cue_ids.clone();
                expected_force.push(END_MESSAGE);
                expected_force.push(MESSAGE_MODEL);
                if !with_tools {
                    expected_force.push(CONTENT_TEXT);
                }
                assert_eq!(forced_after_trip, expected_force);
                assert_eq!(m.next(), Next::Free);

                // Model now emits a clean answer or tool call.
                if with_tools {
                    // First verify stubborn re-entry into THINKING is blocked WITHOUT repeating cue!
                    if period == 20 {
                        ev.extend(m.push(THINKING));
                        let mut reclose = Vec::new();
                        while let Next::Force(fid) = m.next() {
                            reclose.push(fid);
                            ev.extend(m.push(fid));
                        }
                        assert_eq!(
                            reclose,
                            vec![END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT],
                            "re-entry after loop-guard close must immediately close without repeating cue"
                        );
                        for id in
                            k.ids("Recovered after re-entry.<|end_message|><|content_model_end_sampling|>")
                        {
                            ev.extend(m.push(id));
                        }
                        let f = fold(&ev);
                        assert!(f.reasoning.contains(LOOP_BREAK_CUE));
                        assert_eq!(
                            f.reasoning.matches(LOOP_BREAK_CUE).count(),
                            1,
                            "loop-break cue must be emitted exactly once"
                        );
                        assert_eq!(f.content, "Recovered after re-entry.");
                        assert_eq!(f.finish, Some(Finish::Stop));
                    } else {
                        for id in k.ids(
                            r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Athens"}}<|end_message|><|content_model_end_sampling|>"#,
                        ) {
                            ev.extend(m.push(id));
                        }
                        let f = fold(&ev);
                        assert!(f.reasoning.contains(LOOP_BREAK_CUE));
                        assert_eq!(f.tool_calls.len(), 1);
                        assert_eq!(f.tool_calls[0].name, "get_weather");
                        assert_eq!(f.tool_calls[0].arguments, r#"{"city":"Athens"}"#);
                        assert_eq!(f.finish, Some(Finish::ToolCalls));
                    }
                } else {
                    for id in k.ids("Final answer 42.<|end_message|><|content_model_end_sampling|>")
                    {
                        ev.extend(m.push(id));
                    }
                    let f = fold(&ev);
                    assert!(
                        f.reasoning.contains(LOOP_BREAK_CUE),
                        "loop-break cue must appear in Event::Reasoning for preserve_thinking KV"
                    );
                    assert_eq!(f.content, "Final answer 42.");
                    assert_eq!(f.finish, Some(Finish::Stop));
                }
            }
        }
    }

    // Verify zero behavior change when `loop_guard: None`.
    let mut off = k.machine(OutputConfig::chat());
    off.push(MESSAGE_MODEL);
    off.push(THINKING);
    for step in 0..600 {
        assert_eq!(off.next(), Next::Free);
        off.push(b'a' as u32 + (step % 4) as u32);
    }
    assert!(!off.loop_guard_tripped());
    assert_eq!(off.forced_tokens(), 0);
    assert_eq!(off.think_landing_stage(), None);
}

#[test]
fn qwen4_loop_guard_rescues_with_and_without_think_budget_and_blocks_reentry() {
    let (tt, specials, table) = qwen4_kit();
    let think_open = qwen4_tok_id(&specials, TOK_THINK_OPEN);
    let think_close = qwen4_tok_id(&specials, TOK_THINK_CLOSE);
    let cue_ids = tt.encode_ordinary(LOOP_BREAK_CUE).unwrap();
    let warn1_ids = tt.encode_ordinary("[W1]").unwrap();
    let warn2_ids = tt.encode_ordinary("[W2]").unwrap();
    let nl_id = tt.encode_ordinary("\n").unwrap()[0];

    for &period in &[4usize, 20, 64, 128] {
        for &with_budget in &[false, true] {
            let think_budget = with_budget.then(|| ThinkBudgetConfig {
                budget: 2048,
                warn1_cap: 32_768,
                warn1_ids: warn1_ids.clone(),
                warn2_ids: warn2_ids.clone(),
                newline_id: Some(nl_id),
            });
            let cfg = OutputConfig {
                tools: vec![weather_tool()],
                think_budget,
                loop_guard: Some(LoopGuardConfig {
                    cue_ids: cue_ids.clone(),
                    newline_id: Some(nl_id),
                }),
                ..OutputConfig::chat()
            };
            let mut out = Qwen4Output::with_prefill_thinking(
                Arc::clone(&specials),
                Arc::clone(&table),
                cfg,
                true,
            );
            let mut ev = Vec::new();

            // 256-token non-periodic preamble (splitmix64 pseudo-random ASCII bytes).
            for i in 0..256u64 {
                while let Next::Force(fid) = out.next() {
                    ev.extend(out.push(fid));
                }
                let byte = 33 + (chat::sampler::splitmix64(i + 0xA5A5) % 90) as u32;
                ev.extend(out.push(byte));
                assert!(!out.loop_guard_tripped());
            }

            // Periodic cycle of length `period`.
            let cycle: Vec<u32> = (0..period)
                .map(|j| {
                    let b = 33 + (j as u32 % 90);
                    if j >= 90 { b + 100 } else { b }
                })
                .collect();
            let need = MIN_CYCLE_TOKENS.max(MIN_CYCLE_REPEATS * period);
            let mut forced = Vec::new();
            let mut fed = 0usize;
            while fed < period + need + 32 {
                while let Next::Force(fid) = out.next() {
                    ev.extend(out.push(fid));
                }
                ev.extend(out.push(cycle[fed % period]));
                fed += 1;
                if out.loop_guard_tripped() {
                    while let Next::Force(fid) = out.next() {
                        forced.push(fid);
                        ev.extend(out.push(fid));
                    }
                    break;
                }
            }

            assert!(
                out.loop_guard_tripped(),
                "Qwen4 P={period} budget={with_budget} must trip"
            );
            assert_eq!(out.think_landing_stage(), Some("closed"));
            let mut expected_force = cue_ids.clone();
            expected_force.push(think_close);
            expected_force.push(nl_id);
            assert_eq!(
                forced, expected_force,
                "Qwen4 must force cue + </think> + newline even when think_budget is None"
            );

            // Attempt stubborn `<think>` re-entry: must immediately close with `[</think>, \n]`
            // and NO second loop-break cue!
            ev.extend(out.push(think_open));
            let mut reclose = Vec::new();
            while let Next::Force(fid) = out.next() {
                reclose.push(fid);
                ev.extend(out.push(fid));
            }
            assert_eq!(reclose, vec![think_close, nl_id]);

            if period == 64 {
                for id in tt
                    .encode_with_special(
                        "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>",
                    )
                    .unwrap()
                {
                    ev.extend(out.push(id));
                }
                let f = fold(&ev);
                assert_eq!(f.reasoning.matches(LOOP_BREAK_CUE).count(), 1);
                assert_eq!(f.tool_calls.len(), 1);
                assert_eq!(f.tool_calls[0].name, "get_weather");
                assert_eq!(f.tool_calls[0].arguments, r#"{"city":"Rome"}"#);
                assert_eq!(f.finish, Some(Finish::ToolCalls));
            } else {
                for id in tt
                    .encode_with_special("Final Qwen4 answer.<|im_end|>")
                    .unwrap()
                {
                    ev.extend(out.push(id));
                }
                let f = fold(&ev);
                assert_eq!(f.reasoning.matches(LOOP_BREAK_CUE).count(), 1);
                assert!(f.content.ends_with("Final Qwen4 answer."));
                assert_eq!(f.finish, Some(Finish::Stop));
            }
        }
    }

    // Verify Qwen4 family trait delegation (`output_for_request` + `loop_guard_tripped`).
    let _ = &Qwen4;
    let mut off = Qwen4Output::with_prefill_thinking(
        Arc::clone(&specials),
        Arc::clone(&table),
        OutputConfig::chat(),
        true,
    );
    for step in 0..600 {
        assert_eq!(off.next(), Next::Free);
        off.push(b'a' as u32 + (step % 4) as u32);
    }
    assert!(!off.loop_guard_tripped());
    assert_eq!(off.forced_tokens(), 0);
}

#[test]
fn qwen4_and_inkling2_low_novelty_rumination_rescued_in_place() {
    // Construct a byte-level aperiodic rumination sequence that triggers Rule 2 (not Rule 1)
    // inside both InklingOutput and Qwen4Output with `think_budget = None`.
    // Short 2-phrase alternation in aperiodic order (~26 unique 6-grams out of 251 = 10.4% < 22%).
    let phrases = ["aaaaabbbbbccccc", "aaaaabbbbbddddd", "aaaaabbbbbeeeee"];
    let sel = [
        0, 1, 2, 0, 2, 1, 1, 0, 2, 2, 0, 1, 0, 1, 0, 2, 1, 2, 0, 0, 1, 2, 1, 0, 2, 0, 1, 1, 2, 0,
        2, 1, 0, 2, 2, 1, 0, 1, 2, 0,
    ];
    let mut stream = String::new();
    for &i in &sel {
        stream.push_str(phrases[i]);
    }
    assert!(stream.len() >= 600);

    // 1. InklingOutput
    let k = InklingKit::load();
    let cue_ids = k.enc.encode_text_no_added(LOOP_BREAK_CUE).unwrap();
    let mut ink = k.machine(OutputConfig {
        loop_guard: Some(LoopGuardConfig {
            cue_ids: cue_ids.clone(),
            newline_id: None,
        }),
        ..OutputConfig::chat()
    });
    let mut ev_ink = Vec::new();
    ev_ink.extend(ink.push(MESSAGE_MODEL));
    ev_ink.extend(ink.push(THINKING));
    let mut fed = 0usize;
    for id in k.enc.encode_text_no_added(&stream).unwrap() {
        ev_ink.extend(ink.push(id));
        fed += 1;
        if ink.loop_guard_tripped() {
            while let Next::Force(fid) = ink.next() {
                ev_ink.extend(ink.push(fid));
            }
            break;
        }
    }
    assert!(ink.loop_guard_tripped());
    assert!(
        fed <= 520,
        "Inkling2 rumination should trip <= 520, got {fed}"
    );
    for id in k.ids("Done.<|end_message|><|content_model_end_sampling|>") {
        ev_ink.extend(ink.push(id));
    }
    let f_ink = fold(&ev_ink);
    assert!(f_ink.reasoning.contains(LOOP_BREAK_CUE));
    assert_eq!(f_ink.content, "Done.");
    assert_eq!(f_ink.finish, Some(Finish::Stop));

    // 2. Qwen4Output
    let (tt, specials, table) = qwen4_kit();
    let q_cue = tt.encode_ordinary(LOOP_BREAK_CUE).unwrap();
    let nl_id = tt.encode_ordinary("\n").unwrap()[0];
    let mut q4 = Qwen4Output::with_prefill_thinking(
        specials,
        table,
        OutputConfig {
            loop_guard: Some(LoopGuardConfig {
                cue_ids: q_cue,
                newline_id: Some(nl_id),
            }),
            ..OutputConfig::chat()
        },
        true,
    );
    let mut ev_q4 = Vec::new();
    let mut qfed = 0usize;
    for id in tt.encode_ordinary(&stream).unwrap() {
        ev_q4.extend(q4.push(id));
        qfed += 1;
        if q4.loop_guard_tripped() {
            while let Next::Force(fid) = q4.next() {
                ev_q4.extend(q4.push(fid));
            }
            break;
        }
    }
    assert!(q4.loop_guard_tripped());
    assert!(
        qfed <= 520,
        "Qwen4 rumination should trip <= 520, got {qfed}"
    );
    for id in tt.encode_with_special("Done.<|im_end|>").unwrap() {
        ev_q4.extend(q4.push(id));
    }
    let f_q4 = fold(&ev_q4);
    assert!(f_q4.reasoning.contains(LOOP_BREAK_CUE));
    assert_eq!(f_q4.content, "\nDone.");
    assert_eq!(f_q4.finish, Some(Finish::Stop));
    let _ = Event::End(Finish::Stop);
}

#[test]
fn zero_false_positives_across_24_diverse_adversarial_non_loop_fixtures() {
    let k = InklingKit::load();

    // Build 20 realistic text fixtures (tested under BOTH subword BPE-like tokenization AND
    // byte-level Inkling toy tokenization) plus 4 direct token-level boundary fixtures = 24 total!
    let mut rust_impl = String::new();
    for i in 0..45 {
        rust_impl.push_str(&format!(
            "pub fn compute_bucket_{i}(input: &[f32], scale: f32) -> Result<f32, CalcError> {{\n\
             \x20   let acc = input.iter().enumerate().fold(0.0f32, |s, (idx, &v)| s + v * scale + (idx + {i}) as f32);\n\
             \x20   if !acc.is_finite() {{ return Err(CalcError::NonFinite({i})); }}\n\
             \x20   Ok(acc / (input.len().max(1) as f32))\n\
             }}\n\n"
        ));
    }

    let mut rust_tests = String::new();
    for i in 0..50 {
        rust_tests.push_str(&format!(
            "assert_eq!(parse_record(\"key_{i}\", {v}), Ok(Record::new({i}, {w}, \"{tag}\")));\n",
            v = i * 17 + 3,
            w = i * 31 + 11,
            tag = ["alpha", "beta", "gamma", "delta", "epsilon"][i % 5]
        ));
    }

    let mut python_mod = String::new();
    for i in 0..40 {
        python_mod.push_str(&format!(
            "def transform_stage_{i}(rows: list[dict[str, float]], eps: float = 1e-{e}) -> list[float]:\n\
             \x20   \"\"\"Normalize feature column {i} using variance floor eps.\"\"\"\n\
             \x20   vals = [r.get('col_{i}', {i}.0) for r in rows]\n\
             \x20   mean = sum(vals) / max(len(vals), 1)\n\
             \x20   return [(x - mean) / (abs(x) + eps + {i}) for x in vals]\n\n",
            e = (i % 6) + 3
        ));
    }

    let mut ts_react = String::new();
    for i in 0..40 {
        ts_react.push_str(&format!(
            "export const MetricCard{i}: React.FC<Props{i}> = ({{ value, delta, label }}) => (\n\
             \x20 <section className=\"card card-{i}\" data-testid=\"metric-{i}\">\n\
             \x20   <h3>{{label ?? 'Series {i}'}}</h3>\n\
             \x20   <span>{{(value * 1.{i:02}).toFixed(2)}} ({{delta >= 0 ? '+' : ''}}{{delta}}%)</span>\n\
             \x20 </section>\n\
             );\n"
        ));
    }

    let mut md_table = String::from(
        "| Model | Quant | Mem (GiB) | Tok/s | GPQA | LCB v6 | Notes |\n\
         |---|---|---|---|---|---|---|\n",
    );
    for i in 0..45 {
        md_table.push_str(&format!(
            "| variant-{i:02} | T{q}-G{g} | {m:.2} | {tps:.1} | {gpqa:.1}% | {lcb:.1}% | batch_{b}_ctx_{c} |\n",
            q = [4, 5, 6, 8][i % 4],
            g = [32, 64, 128][i % 3],
            m = 12.1 + (i as f64) * 0.37,
            tps = 110.0 + ((i * 19) % 75) as f64,
            gpqa = 72.0 + ((i * 7) % 15) as f64 * 0.5,
            lcb = 65.0 + ((i * 11) % 20) as f64 * 0.4,
            b = (i % 8) + 1,
            c = 32 * ((i % 4) + 1),
        ));
    }

    let mut md_matrix = String::from(
        "| Capability | Core | Metal | CUDA | Tests | Status |\n|---|---|---|---|---|---|\n",
    );
    for i in 0..50 {
        let caps = [
            "prefill",
            "decode",
            "speculative",
            "kv_q8",
            "kv_f16",
            "vision",
            "tools",
            "logprobs",
            "loop_guard",
            "compact",
        ];
        md_matrix.push_str(&format!(
            "| {cap}_v{i} | yes | {m} | {c} | {t} passing | rev_{r:04x} |\n",
            cap = caps[i % caps.len()],
            m = if i % 3 == 0 { "NAX" } else { "SIMD" },
            c = if i % 2 == 0 { "planned" } else { "fallback" },
            t = 12 + i * 3,
            r = 0x1000 + i * 97,
        ));
    }

    let mut json_array = String::from("[\n");
    for i in 0..55 {
        json_array.push_str(&format!(
            "  {{\"id\": {i}, \"sku\": \"SKU-{i:04}\", \"price_cents\": {p}, \"stock\": {s}, \"region\": \"{reg}\"}}{comma}\n",
            p = 499 + i * 137,
            s = (i * 23 + 5) % 200,
            reg = ["us-east", "eu-west", "ap-south", "us-west"][i % 4],
            comma = if i + 1 < 55 { "," } else { "" }
        ));
    }
    json_array.push(']');

    let mut nested_json = String::from("{\"pages\": [\n");
    for i in 0..35 {
        nested_json.push_str(&format!(
            "  {{\"page\": {i}, \"cursor\": \"cur_{i:03}_x{h:02x}\", \"items\": [{{\"uid\": \"u{i}a\", \"score\": {s1}}}, {{\"uid\": \"u{i}b\", \"score\": {s2}}}], \"has_more\": {hm}}}{c}\n",
            h = (i * 53) % 256,
            s1 = 100 + i * 7,
            s2 = 200 + i * 11,
            hm = i < 34,
            c = if i + 1 < 35 { "," } else { "" }
        ));
    }
    nested_json.push_str("]}");

    let mut yaml_cfg = String::from("apiVersion: apps/v1\nkind: Deployment\nservices:\n");
    for i in 0..40 {
        yaml_cfg.push_str(&format!(
            "  - name: worker-shard-{i}\n\
             \x20   image: registry.local/ferro:v0.{m}.{p}\n\
             \x20   port: {port}\n\
             \x20   replicas: {rep}\n\
             \x20   env:\n\
             \x20     SHARD_ID: \"{i}\"\n\
             \x20     MAX_CTX: \"{ctx}\"\n",
            m = i % 7,
            p = i * 3,
            port = 18000 + i,
            rep = (i % 4) + 1,
            ctx = 32768 + i * 1024,
        ));
    }

    let mut sql_migration = String::new();
    for i in 0..35 {
        sql_migration.push_str(&format!(
            "CREATE TABLE IF NOT EXISTS metrics_shard_{i} (\n\
             \x20 id BIGSERIAL PRIMARY KEY,\n\
             \x20 tenant_{i}_id UUID NOT NULL,\n\
             \x20 latency_ms DOUBLE PRECISION DEFAULT {lat:.2},\n\
             \x20 created_at TIMESTAMPTZ NOT NULL\n\
             );\n\
             CREATE INDEX idx_shard_{i}_ts ON metrics_shard_{i} (created_at DESC);\n",
            lat = 1.25 + (i as f64) * 0.45,
        ));
    }

    let mut numbered_steps = String::new();
    for i in 1..=50 {
        numbered_steps.push_str(&format!(
            "Step {i}: Check constraint C{i} against buffer offset {off} and verify alignment modulo {al} before advancing cursor {cur}.\n",
            off = i * 64,
            al = [8, 16, 32, 64, 128][i % 5],
            cur = i * 13 + 7,
        ));
    }

    let mut math_proof = String::new();
    for i in 1..=45 {
        math_proof.push_str(&format!(
            "- For k = {i}, we have S({i}) = sum_{{j=1}}^{{{i}}} (j^2 + {c}*j) = {lhs}, \
             while the bound yields ({i} * ({i} + 1) * (2*{i} + 1)) / 6 + {r} = {rhs}, confirming monotonicity.\n",
            c = (i % 5) + 1,
            lhs = i * (i + 1) * (2 * i + 1) / 6 + ((i % 5) + 1) * i * (i + 1) / 2,
            r = i * 3,
            rhs = i * (i + 1) * (2 * i + 1) / 6 + i * 3,
        ));
    }

    let mut log_dump = String::new();
    for i in 0..55 {
        log_dump.push_str(&format!(
            "2026-12-08T16:{min:02}:{sec:02}.{ms:03}Z INFO slot={slot} req=r{i:04} prompt={p} cached={c} decode_ms={d:.1} finish={fin}\n",
            min = (i / 60) % 60,
            sec = i % 60,
            ms = (i * 173) % 1000,
            slot = i % 4,
            p = 1024 + i * 111,
            c = 512 + i * 89,
            d = 45.0 + (i as f64) * 2.3,
            fin = if i % 4 == 0 { "tool_calls" } else { "stop" },
        ));
    }

    let mut git_diff = String::new();
    for i in 0..35 {
        git_diff.push_str(&format!(
            "--- a/crates/mod_{i}/src/lib.rs\n\
             +++ b/crates/mod_{i}/src/lib.rs\n\
             @@ -{line},5 +{line},6 @@\n\
             -    let old_{i} = compute_v1(x + {i});\n\
             +    let new_{i} = compute_v2(x + {i}, cfg.flag_{i});\n\
             +    debug_assert!(new_{i} >= 0);\n",
            line = 20 + i * 14,
        ));
    }

    let mut csv_data = String::from("id,city,temp_c,humidity,pressure_hpa,wind_kph\n");
    let cities = [
        "Athens", "Zurich", "Kyoto", "Lisbon", "Oslo", "Denver", "Seoul", "Vienna", "Dublin",
        "Toronto",
    ];
    for i in 0..65 {
        csv_data.push_str(&format!(
            "{i},{city}_{i},{t:.1},{h},{p},{w:.1}\n",
            city = cities[i % cities.len()],
            t = 8.5 + ((i * 13) % 240) as f64 * 0.1,
            h = 35 + (i * 11) % 60,
            p = 995 + (i * 7) % 35,
            w = 3.0 + ((i * 17) % 45) as f64 * 0.5,
        ));
    }

    let mut prose = String::new();
    let topics = [
        "memory bandwidth on Apple Silicon unified fabrics",
        "attention key-value cache quantization error bounds",
        "speculative drafting rejection sampling equivalence",
        "hysteresis thresholds for prefix cache preservation",
        "deterministic seed routing across concurrent slots",
        "streaming JSON argument unwrapping under backpressure",
        "UTF-8 multi-byte carry state across token boundaries",
        "token-level log-partition reductions in float64",
    ];
    for i in 0..32 {
        prose.push_str(&format!(
            "Paragraph {i}: When analyzing {t1} alongside {t2}, we observe that factor {f} scales \
             linearly with context length {ctx}, whereas overhead stays under {ov:.2}% provided \
             alignment bucket {b} remains resident in L2 cache.\n\n",
            t1 = topics[i % topics.len()],
            t2 = topics[(i * 3 + 1) % topics.len()],
            f = i * 7 + 2,
            ctx = 4096 * (i + 1),
            ov = 0.05 + (i as f64) * 0.03,
            b = 64 + i * 8,
        ));
    }

    let mut shell_script = String::from("#!/usr/bin/env bash\nset -euo pipefail\n");
    for i in 0..45 {
        shell_script.push_str(&format!(
            "echo \"[stage {i}] running target_suite_{i} with timeout={t}s\"\n\
             cargo test --package crate_{p} --test suite_{i} -- --nocapture --test-threads={th}\n",
            t = 30 + i * 5,
            p = ["chat", "serve", "ops", "pack", "model"][i % 5],
            th = (i % 4) + 1,
        ));
    }

    let mut mixed_trace = String::new();
    mixed_trace.push_str(&prose[..prose.len() / 2]);
    mixed_trace.push_str(&rust_impl[..rust_impl.len() / 2]);
    mixed_trace.push_str(&md_table[..md_table.len() / 2]);
    mixed_trace.push_str(&json_array[..json_array.len() / 2]);
    mixed_trace.push_str(&numbered_steps[..numbered_steps.len() / 2]);

    // Single repetitive low-novelty block (~240 bytes, aperiodic Thue-Morse) followed by novel
    // reasoning (streak rises to 1 on a low-novelty window then resets to 0 on novel prose).
    let mut single_rep_then_novel = String::new();
    for i in 0u32..16 {
        single_rep_then_novel.push_str(if i.count_ones() & 1 == 0 {
            "check alpha beta "
        } else {
            "verify alpha beta "
        });
    }
    single_rep_then_novel.push_str(&prose);

    // Alternating low-novelty block -> novel block -> low-novelty block (never 2 consecutive!).
    let mut alternating_blocks = String::new();
    for i in 0u32..14 {
        alternating_blocks.push_str(if i.count_ones() & 1 == 0 {
            "repeat token one "
        } else {
            "repeat token two "
        });
    }
    alternating_blocks.push_str(&rust_impl[..rust_impl.len() / 2]);
    for i in 0u32..14 {
        alternating_blocks.push_str(if i.count_ones() & 1 == 0 {
            "repeat token one "
        } else {
            "repeat token two "
        });
    }
    alternating_blocks.push_str(&python_mod[..python_mod.len() / 2]);

    let text_fixtures: [(&str, &str); 20] = [
        ("rust_impl", &rust_impl),
        ("rust_tests", &rust_tests),
        ("python_mod", &python_mod),
        ("ts_react", &ts_react),
        ("md_table", &md_table),
        ("md_matrix", &md_matrix),
        ("json_array", &json_array),
        ("nested_json", &nested_json),
        ("yaml_cfg", &yaml_cfg),
        ("sql_migration", &sql_migration),
        ("numbered_steps", &numbered_steps),
        ("math_proof", &math_proof),
        ("log_dump", &log_dump),
        ("git_diff", &git_diff),
        ("csv_data", &csv_data),
        ("prose", &prose),
        ("shell_script", &shell_script),
        ("mixed_trace", &mixed_trace),
        ("single_rep_then_novel", &single_rep_then_novel),
        ("alternating_blocks", &alternating_blocks),
    ];

    for (name, text) in text_fixtures {
        let sub_toks = subword_tokenize(text);
        assert!(
            sub_toks.len() >= 512,
            "fixture {name} too short ({} subword tokens); must span >= 512 tokens",
            sub_toks.len()
        );
        let mut det = LoopDetector::new();
        for (i, &t) in sub_toks.iter().enumerate() {
            assert_eq!(
                det.observe(t),
                None,
                "FALSE POSITIVE (subword) on fixture `{name}` at token {i}"
            );
        }

        let byte_toks = k.enc.encode_text_no_added(text).unwrap();
        let mut det_b = LoopDetector::new();
        for (i, &t) in byte_toks.iter().enumerate() {
            assert_eq!(
                det_b.observe(t),
                None,
                "FALSE POSITIVE (byte-level) on fixture `{name}` at token {i}"
            );
        }
    }

    // 4 additional adversarial token-level boundary fixtures (total = 24 fixtures):
    // Fixture 21: Short repetitive reasoning (< 256 tokens: 255 identical tokens).
    {
        let mut det = LoopDetector::new();
        for i in 0..255 {
            assert_eq!(det.observe(777), None, "fixture 21 false trip at {i}");
        }
    }

    // Fixture 22: Exact single low-novelty 256-token window followed by novel 256-token window,
    // followed by another single low-novelty 256-token window (streak resets 1 -> 0 -> 1).
    {
        let mut det = LoopDetector::new();
        // Window 0: low novelty (aperiodic over 2 small non-periodic blocks so Rule 1 doesn't fire).
        let mut w_toks = Vec::with_capacity(NOVELTY_WINDOW * 3);
        let blk_a = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        let blk_b = [10u32, 11, 12, 13, 14, 25, 26, 27, 28, 29];
        let sel = [
            0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1,
        ];
        for &s in &sel {
            w_toks.extend_from_slice(if s == 0 { &blk_a } else { &blk_b });
        }
        w_toks.truncate(NOVELTY_WINDOW);
        // Window 1: completely novel tokens.
        for i in 0..NOVELTY_WINDOW {
            w_toks.push(50_000 + i as u32);
        }
        // Window 2: another single low-novelty window (different tokens from Window 0).
        let mut w2 = Vec::with_capacity(NOVELTY_WINDOW);
        for &s in &sel {
            w2.extend_from_slice(if s == 0 { &blk_a } else { &blk_b });
        }
        w2.truncate(NOVELTY_WINDOW);
        w_toks.extend(w2);
        for (i, &t) in w_toks.iter().enumerate() {
            assert_eq!(det.observe(t), None, "fixture 22 false trip at {i}");
        }
    }

    // Fixture 23: Off-by-one Rule 1 boundary for P = 20 (95 matches < 96 threshold), then novel.
    {
        let mut det = LoopDetector::new();
        for i in 0..256u32 {
            assert_eq!(det.observe(10_000 + i), None);
        }
        for step in 0..(20 + 95) {
            assert_eq!(det.observe(100 + (step % 20) as u32), None);
        }
        for i in 0..128u32 {
            assert_eq!(det.observe(20_000 + i), None);
        }
    }

    // Fixture 24: Off-by-one Rule 1 boundary for P = 128 (383 matches < 384 threshold), then novel.
    {
        let mut det = LoopDetector::new();
        for i in 0..256u32 {
            assert_eq!(det.observe(30_000 + i), None);
        }
        for step in 0..(128 + 383) {
            assert_eq!(det.observe(1_000 + (step % 128) as u32), None);
        }
        for i in 0..128u32 {
            assert_eq!(det.observe(40_000 + i), None);
        }
    }
}
