//! Soft thinking landing tests for [`Qwen4Output`].

use std::sync::Arc;

use chat::detok::ByteTable;
use chat::family::FamilyOutput;
use chat::family::qwen4::{
    Qwen4Output, TOK_IM_END, TOK_THINK_CLOSE, TOK_THINK_OPEN, TOK_TOOL_CALL_OPEN,
};
use chat::family::qwen4_tiktoken::{Qwen4Tiktoken, default_qwen4_special_tokens};
use chat::fold::fold;
use chat::output::{OutputConfig, ThinkBudgetConfig};
use chat::types::{Event, Finish, Next, Specials, ToolChoice, ToolDef};

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    let mut i = 0usize;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if i + 1 < input.len() {
            out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < input.len() {
            out.push(TABLE[(b2 & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

fn qwen4_kit() -> (Qwen4Tiktoken, Arc<Specials>, Arc<ByteTable>) {
    let mut lines = String::new();
    for b in 0u16..256 {
        lines.push_str(&format!("{} {b}\n", encode_base64(&[b as u8])));
    }
    let tt = Qwen4Tiktoken::from_tiktoken_str(&lines, default_qwen4_special_tokens())
        .expect("build synthetic qwen4 tiktoken");
    let specials = Arc::new(tt.to_specials(vec![]).expect("qwen4 specials"));
    let table = Arc::new(tt.to_byte_table());
    (tt, specials, table)
}

fn tok_id(specials: &Specials, spelling: &str) -> u32 {
    specials
        .added_tokens
        .iter()
        .find(|(s, _)| s == spelling)
        .map(|&(_, id)| id)
        .unwrap_or_else(|| panic!("missing special token {spelling}"))
}

#[test]
fn qwen4_prefill_thinking_stages_close_and_reentry_guard() {
    let (tt, specials, table) = qwen4_kit();
    let think_open = tok_id(&specials, TOK_THINK_OPEN);
    let think_close = tok_id(&specials, TOK_THINK_CLOSE);
    let im_end = tok_id(&specials, TOK_IM_END);
    let nl_id = tt.encode_ordinary("\n").unwrap()[0];
    let x_id = tt.encode_ordinary("x").unwrap()[0];
    let warn1_ids = tt.encode_ordinary("[W1]").unwrap();
    let warn2_ids = tt.encode_ordinary("[W2]").unwrap();

    let cfg = OutputConfig {
        think_budget: Some(ThinkBudgetConfig {
            budget: 256,
            warn1_cap: 32_768,
            warn1_ids: warn1_ids.clone(),
            warn2_ids: warn2_ids.clone(),
            newline_id: Some(nl_id),
        }),
        ..OutputConfig::chat()
    };
    let mut out = Qwen4Output::with_prefill_thinking(specials, table, cfg, true);
    let mut ev: Vec<Event> = Vec::new();

    // Tokens 1..=152 stay in Open stage.
    while out.reasoning_tokens() < 152 {
        assert_eq!(out.next(), Next::Free);
        ev.extend(out.push(x_id));
    }
    assert_eq!(out.think_landing_stage(), None);

    // Token 153 triggers Stage 1 (`warn1`) with exact FIFO cue ordering.
    ev.extend(out.push(x_id));
    assert_eq!(out.reasoning_tokens(), 153);
    assert_eq!(out.think_landing_stage(), Some("warn1"));
    let mut forced_w1 = Vec::new();
    while let Next::Force(fid) = out.next() {
        forced_w1.push(fid);
        ev.extend(out.push(fid));
    }
    assert_eq!(forced_w1, warn1_ids);
    assert_eq!(out.think_landing_stage(), Some("warn1"));

    // Token 217 triggers Stage 2 (`warn2`).
    while out.reasoning_tokens() < 216 {
        assert_eq!(out.next(), Next::Free);
        ev.extend(out.push(x_id));
    }
    ev.extend(out.push(x_id));
    assert_eq!(out.reasoning_tokens(), 217);
    assert_eq!(out.think_landing_stage(), Some("warn2"));
    let mut forced_w2 = Vec::new();
    while let Next::Force(fid) = out.next() {
        forced_w2.push(fid);
        ev.extend(out.push(fid));
    }
    assert_eq!(forced_w2, warn2_ids);

    // Token 256 triggers Stage 3 (`close`) forcing [</think>, newline_id].
    while out.reasoning_tokens() < 255 {
        assert_eq!(out.next(), Next::Free);
        ev.extend(out.push(x_id));
    }
    ev.extend(out.push(x_id));
    assert_eq!(out.reasoning_tokens(), 256);
    assert_eq!(out.think_landing_stage(), Some("closed"));
    let mut forced_close = Vec::new();
    while let Next::Force(fid) = out.next() {
        forced_close.push(fid);
        ev.extend(out.push(fid));
    }
    assert_eq!(forced_close, vec![think_close, nl_id]);
    assert_eq!(out.next(), Next::Free);

    // Model stubbornly attempts to re-open `<think>` -> immediately forced closed again!
    let r_before = out.reasoning_tokens();
    ev.extend(out.push(think_open));
    let mut reclose = Vec::new();
    while let Next::Force(fid) = out.next() {
        reclose.push(fid);
        ev.extend(out.push(fid));
    }
    assert_eq!(reclose, vec![think_close, nl_id]);
    assert_eq!(out.reasoning_tokens(), r_before);

    // Model emits final answer and ends cleanly.
    for id in tt.encode_ordinary("Done.").unwrap() {
        ev.extend(out.push(id));
    }
    ev.extend(out.push(im_end));

    let f = fold(&ev);
    assert!(f.reasoning.contains("[W1]"));
    assert!(f.reasoning.contains("[W2]"));
    assert_eq!(f.content, "\n\nDone.");
    assert_eq!(f.finish, Some(Finish::Stop));
    assert_eq!(out.think_landing_stage(), Some("closed"));
}

#[test]
fn qwen4_model_opened_think_without_newline_and_tool_choice_required() {
    let (tt, specials, table) = qwen4_kit();
    let think_open = tok_id(&specials, TOK_THINK_OPEN);
    let think_close = tok_id(&specials, TOK_THINK_CLOSE);
    let tool_call_open = tok_id(&specials, TOK_TOOL_CALL_OPEN);
    let x_id = tt.encode_ordinary("x").unwrap()[0];
    let warn1_ids = tt.encode_ordinary("[W1]").unwrap();
    let warn2_ids = tt.encode_ordinary("[W2]").unwrap();

    // 1. Model-opened `<think>` (`prefill_thinking = false`), `newline_id = None`:
    //    Stage 3 forces only `[TOK_THINK_CLOSE]`.
    let cfg = OutputConfig {
        think_budget: Some(ThinkBudgetConfig {
            budget: 80,
            warn1_cap: 32_768,
            warn1_ids: warn1_ids.clone(),
            warn2_ids: warn2_ids.clone(),
            newline_id: None,
        }),
        ..OutputConfig::chat()
    };
    let mut out =
        Qwen4Output::with_prefill_thinking(Arc::clone(&specials), Arc::clone(&table), cfg, false);
    let mut ev = Vec::new();
    ev.extend(out.push(think_open));
    while out.think_landing_stage() != Some("closed") {
        match out.next() {
            Next::Force(fid) => ev.extend(out.push(fid)),
            Next::Free => ev.extend(out.push(x_id)),
            Next::End => panic!("unexpected end"),
        }
    }
    let mut forced = Vec::new();
    while let Next::Force(fid) = out.next() {
        forced.push(fid);
        ev.extend(out.push(fid));
    }
    assert_eq!(forced, vec![think_close]);
    for id in tt.encode_with_special("Answer<|im_end|>").unwrap() {
        ev.extend(out.push(id));
    }
    let f = fold(&ev);
    assert_eq!(f.content, "Answer");
    assert_eq!(f.finish, Some(Finish::Stop));

    // 2. Prompt-opened `<think>` with `ToolChoice::Required`:
    //    Stage 3 forces `</think>`, which triggers `maybe_arm_tool_force()` -> `<tool_call>`.
    let nl_id = tt.encode_ordinary("\n").unwrap()[0];
    let cfg_tools = OutputConfig {
        tools: vec![ToolDef {
            name: "ping".into(),
            description: None,
            parameters: None,
            strict: None,
        }],
        tool_choice: ToolChoice::Required,
        think_budget: Some(ThinkBudgetConfig {
            budget: 80,
            warn1_cap: 32_768,
            warn1_ids,
            warn2_ids,
            newline_id: Some(nl_id),
        }),
        ..OutputConfig::chat()
    };
    let mut out_t = Qwen4Output::with_prefill_thinking(
        Arc::clone(&specials),
        Arc::clone(&table),
        cfg_tools,
        true,
    );
    let mut ev_t = Vec::new();
    while out_t.think_landing_stage() != Some("closed") {
        match out_t.next() {
            Next::Force(fid) => ev_t.extend(out_t.push(fid)),
            Next::Free => ev_t.extend(out_t.push(x_id)),
            Next::End => panic!("unexpected end"),
        }
    }
    let mut forced_t = Vec::new();
    while let Next::Force(fid) = out_t.next() {
        forced_t.push(fid);
        ev_t.extend(out_t.push(fid));
    }
    assert_eq!(forced_t, vec![think_close, nl_id, tool_call_open]);
    for id in tt
        .encode_with_special("\n<function=ping>\n</function>\n</tool_call><|im_end|>")
        .unwrap()
    {
        ev_t.extend(out_t.push(id));
    }
    let ft = fold(&ev_t);
    assert_eq!(ft.tool_calls.len(), 1);
    assert_eq!(ft.tool_calls[0].name, "ping");
    assert_eq!(ft.finish, Some(Finish::ToolCalls));
}

#[test]
fn qwen4_trigger_early_close_and_disabled_noop() {
    let (tt, specials, table) = qwen4_kit();
    let think_close = tok_id(&specials, TOK_THINK_CLOSE);
    let x_id = tt.encode_ordinary("x").unwrap()[0];

    // 1. Disabled (`think_budget: None`): 0 forced tokens, stage None.
    let mut off = Qwen4Output::with_prefill_thinking(
        Arc::clone(&specials),
        Arc::clone(&table),
        OutputConfig::chat(),
        true,
    );
    for _ in 0..300 {
        assert_eq!(off.next(), Next::Free);
        off.push(x_id);
    }
    assert_eq!(off.forced_tokens(), 0);
    assert_eq!(off.think_landing_stage(), None);

    // 2. `trigger_early_close()` works without `think_budget` when in Thinking, no-op in Content.
    let mut out = Qwen4Output::with_prefill_thinking(specials, table, OutputConfig::chat(), true);
    out.push(x_id);
    out.trigger_early_close();
    assert_eq!(out.think_landing_stage(), Some("closed"));
    assert_eq!(out.next(), Next::Force(think_close));
    let mut ev = out.push(think_close);
    assert_eq!(out.next(), Next::Free);
    // Calling again in Content is a no-op.
    out.trigger_early_close();
    assert_eq!(out.next(), Next::Free);
    for id in tt.encode_with_special("Recovered<|im_end|>").unwrap() {
        ev.extend(out.push(id));
    }
    let f = fold(&ev);
    assert_eq!(f.content, "Recovered");
    assert_eq!(f.finish, Some(Finish::Stop));
}
