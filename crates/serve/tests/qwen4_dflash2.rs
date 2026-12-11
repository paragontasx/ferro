//! End-to-end Qwen4 DFlash2 speculative decoding tests in `serve`:
//! - Live GPU DFlash2 drafter (`Int8` and `Bf16`) wired into `Qwen4Core::decode_walk`:
//!   proves 100% bit-identical token sequences (`drafter-on == drafter-off`) for BOTH greedy
//!   (`Argmax`) and seeded sampling (`Sampler`), crossing `compress_ratio = 4` boundaries and
//!   sparse QSA (`L > indexer_budget`), with `spec.rounds > 0` and `spec.drafted > 0`.
//! - Adversarial scripted `ChainSource` exercising full accept (zero rollback), partial accept
//!   with embedded EOS across `compress_ratio = 4`, full rejection, and early stop inside an
//!   accepted prefix.
//! - CLI `--drafter-path` / `<pack>/dflash2/` auto-discovery / `--no-drafter` / `--drafter-dtype`
//!   in `preflight`, `load`, and `boot::load`, verifying exact rollback snapshot billing and exit
//!   78 on corrupt drafters.

#![cfg(target_os = "macos")]

use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;

use chat::family::qwen4::{
    TOK_ENDOFTEXT, TOK_IM_END, TOK_IM_START, TOK_IMAGE_PAD, TOK_THINK_CLOSE, TOK_THINK_OPEN,
    TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN, TOK_TOOL_RESP_CLOSE, TOK_TOOL_RESP_OPEN,
    TOK_VIDEO_PAD, TOK_VISION_END, TOK_VISION_START,
};
use chat::sampler::Sampler;
use chat::types::Params;
use dflash::config::admit_config;
use dflash::testkit::tiny::{config_json, random_tensors, write_drafter};
use dflash::{
    ChainSource, DeviceWeights, DrafterWeightDtype, GpuDrafter, Kit as DFlashKit, ScriptedSource,
};
use gpu_rt::metal;
use model_qwen4::{
    AttnTier, HeadTier, KvDtype as Qwen4KvDtype, ModelFamily, PleMode as Qwen4PleMode, Qwen4Config,
    Qwen4HotDraftHead, Qwen4LoadOpts, Qwen4Model, ToyPackKind, V6Layout,
    generate_hrnax_v6_toy_pack, generate_toy_pack,
};
use serde_json::{Map, json};
use serve::boot::{self, PackKind};
use serve::cli::parse_serve_with_env;
use serve::exit::EXIT_PACK_REFUSED;
use serve::metrics::Metrics;
use serve::qwen4::{QWEN4_TOY_PIN, Qwen4Core, drafter_bill_bytes, qwen4_drafter_pin_and_facts};
use serve::seam::{
    Argmax, Chooser, Core, CoreError, Keep, Row, SpecStep, Walk, WalkNext, WalkStep,
};

const BIN: &str = env!("CARGO_BIN_EXE_hivengine");
const SEED: u64 = 0x0000_0000_5157_4DF2;

const ID_ENDOFTEXT: u32 = 256;
const ID_IM_START: u32 = 257;
const ID_IM_END: u32 = 258;
const ID_THINK_OPEN: u32 = 259;
const ID_THINK_CLOSE: u32 = 260;
const ID_TOOL_CALL_OPEN: u32 = 261;
const ID_TOOL_CALL_CLOSE: u32 = 262;
const ID_TOOL_RESP_OPEN: u32 = 263;
const ID_TOOL_RESP_CLOSE: u32 = 264;
const ID_VISION_START: u32 = 265;
const ID_VISION_END: u32 = 266;
const ID_IMAGE_PAD: u32 = 267;
const ID_VIDEO_PAD: u32 = 268;
const TOY_VOCAB_SIZE: u32 = 320;

const SPECIALS: [(&str, u32); 13] = [
    (TOK_ENDOFTEXT, ID_ENDOFTEXT),
    (TOK_IM_START, ID_IM_START),
    (TOK_IM_END, ID_IM_END),
    (TOK_THINK_OPEN, ID_THINK_OPEN),
    (TOK_THINK_CLOSE, ID_THINK_CLOSE),
    (TOK_TOOL_CALL_OPEN, ID_TOOL_CALL_OPEN),
    (TOK_TOOL_CALL_CLOSE, ID_TOOL_CALL_CLOSE),
    (TOK_TOOL_RESP_OPEN, ID_TOOL_RESP_OPEN),
    (TOK_TOOL_RESP_CLOSE, ID_TOOL_RESP_CLOSE),
    (TOK_VISION_START, ID_VISION_START),
    (TOK_VISION_END, ID_VISION_END),
    (TOK_IMAGE_PAD, ID_IMAGE_PAD),
    (TOK_VIDEO_PAD, ID_VIDEO_PAD),
];

fn run_bin(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .output()
        .expect("run hivengine binary")
}

/// Compact 4-layer Qwen4 config with small `indexer_budget = 8` and `compress_ratio = 4` so
/// speculative decode crosses multiple `compress_ratio = 4` boundaries AND enters sparse QSA!
fn toy_qwen4_sparse_config() -> Qwen4Config {
    let mut cfg = Qwen4Config::tiny_toy();
    cfg.bos_token_id = ID_ENDOFTEXT;
    cfg.eos_token_ids = vec![ID_IM_END, ID_ENDOFTEXT];
    cfg.ple_eos_token_id = ID_ENDOFTEXT;
    cfg.vision_start_token_id = Some(ID_VISION_START);
    cfg.vision_end_token_id = Some(ID_VISION_END);
    cfg.image_token_id = Some(ID_IMAGE_PAD);
    cfg.video_token_id = Some(ID_VIDEO_PAD);

    let tc = &mut cfg.text_config;
    tc.vocab_size = TOY_VOCAB_SIZE;
    tc.hidden_size = 64;
    tc.hc_lowrank = 32;
    tc.linear_key_head_dim = 16;
    tc.linear_value_head_dim = 16;
    tc.head_dim = 32;
    tc.mrope_section = [2, 1, 1];
    tc.moe_intermediate_size = 32;
    tc.shared_expert_intermediate_size = 32;
    tc.ple_embed_dim = 64;
    tc.indexer_budget = 8;
    tc.indexer_compress_ratio = 4;
    tc.max_position_embeddings = 256;
    cfg.validate().expect("toy_qwen4_sparse_config valid");
    cfg
}

fn write_toy_dflash2_dir(dir: &Path, cfg: &Qwen4Config, seed: u64) {
    let (pin, facts) = qwen4_drafter_pin_and_facts(cfg);
    assert_eq!(pin, QWEN4_TOY_PIN);
    let cfg_val = config_json(&pin, &facts);
    let df_cfg =
        admit_config(&serde_json::to_vec(&cfg_val).unwrap(), &pin, &facts).expect("admits");
    let tensors = random_tensors(&df_cfg, seed);
    write_drafter(dir, &cfg_val, &tensors, "BF16");
}

fn encode_base64_single_byte(b: u8) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let c0 = TABLE[(b >> 2) as usize] as char;
    let c1 = TABLE[((b & 0x03) << 4) as usize] as char;
    format!("{c0}{c1}==")
}

fn write_toy_tiktoken_files(dir: &Path) {
    let mut tik = String::new();
    for b in 0u8..=255 {
        tik.push_str(&encode_base64_single_byte(b));
        tik.push(' ');
        tik.push_str(&b.to_string());
        tik.push('\n');
    }
    std::fs::write(dir.join("tiktoken.model"), tik).unwrap();

    let mut dec = Map::new();
    for (spelling, id) in SPECIALS {
        dec.insert(
            id.to_string(),
            json!({
                "content": spelling,
                "lstrip": false,
                "normalized": false,
                "rstrip": false,
                "single_word": false,
                "special": true,
            }),
        );
    }
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_string_pretty(&json!({ "added_tokens_decoder": dec })).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        json!({
            "eos_token_id": [ID_IM_END, ID_ENDOFTEXT],
            "temperature": 0.0,
            "top_p": 1.0,
        })
        .to_string(),
    )
    .unwrap();
}

struct SamplerChooser {
    sampler: Sampler,
}

impl Chooser for SamplerChooser {
    fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        let logits = row.logits()?;
        Ok(self.sampler.choose_from_logits(pos, prior, logits))
    }

    fn draft_hint(&self) -> Option<&Sampler> {
        Some(&self.sampler)
    }
}

struct BudgetWalk {
    remaining: u32,
    stop_on: Option<u32>,
    seen: Vec<u32>,
}

impl Walk for BudgetWalk {
    fn decided(&mut self, id: u32) -> WalkNext {
        self.seen.push(id);
        self.remaining = self.remaining.saturating_sub(1);
        if self.remaining == 0 || self.stop_on == Some(id) {
            WalkNext::Stop
        } else {
            WalkNext::Free
        }
    }

    fn remaining_budget(&self) -> u32 {
        self.remaining
    }
}

fn generate_walk(
    core: &mut Qwen4Core,
    prompt: &[u32],
    max_tokens: u32,
    stop_on: Option<u32>,
    chooser: &dyn Chooser,
    draft: bool,
) -> (Vec<u32>, SpecStep, u64) {
    core.begin(0, prompt).unwrap();
    core.set_draft(0, draft);
    core.prefill(0, prompt, true).unwrap();

    let mut prior = Vec::new();
    let mut totals = SpecStep::default();
    let mut remaining = max_tokens;
    let mut stopped = false;

    while remaining > 0 && !stopped {
        let mut walk = BudgetWalk {
            remaining,
            stop_on,
            seen: Vec::new(),
        };
        let out = core
            .decode_walk(
                0,
                WalkStep {
                    chooser,
                    prior: &prior,
                    pos: prior.len() as u64,
                    draft,
                    walk: &mut walk,
                },
            )
            .unwrap();
        assert_eq!(
            out.run, walk.seen,
            "delivered run must equal walk callbacks"
        );
        if out.run.is_empty() {
            break;
        }
        totals.rounds += out.spec.rounds;
        totals.drafted += out.spec.drafted;
        totals.accepted += out.spec.accepted;
        totals.plain_ticks += out.spec.plain_ticks;
        if let Some(st) = stop_on
            && out.run.contains(&st)
        {
            stopped = true;
        }
        remaining = walk.remaining;
        prior.extend(out.run);
    }

    let held = core.held(0);
    core.end(0, Keep::Nothing).unwrap();
    (prior, totals, held)
}

#[test]
fn qwen4_dflash2_gpu_drafter_bit_identical_greedy_and_sampled() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();
    let drafter_dir = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(drafter_dir.path(), &cfg, SEED ^ 0x42);

    let (pin, facts) = qwen4_drafter_pin_and_facts(&cfg);
    let loaded_df = dflash::load(drafter_dir.path(), &pin, &facts).unwrap();

    // Prompt length 6 with embedded PLE EOS (256) so generation crosses compress_ratio=4 (pos 8,
    // 12, 16, 20, 24) and runs deep inside sparse QSA (L > 8)!
    let prompt = [65u32, 66, ID_ENDOFTEXT, 67, 68, 69];
    let max_tokens = 20u32;

    for dtype in [DrafterWeightDtype::Int8, DrafterWeightDtype::Bf16] {
        let bk = Arc::new(metal().unwrap());
        let opts = Qwen4LoadOpts {
            ple_mode: Qwen4PleMode::Mmap,
            kv_dtype: Qwen4KvDtype::Q8,
            max_ctx: 128,
            max_chunk: 64,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
        let dw = DeviceWeights::from_loaded_with_dtype(bk.as_ref(), &loaded_df, dtype).unwrap();
        let drafter = Arc::new(GpuDrafter::new(
            DFlashKit::new(Arc::clone(model.ops())),
            loaded_df.config.clone(),
            dw,
        ));
        let mut core = Qwen4Core::with_gpu_drafter(
            model,
            128,
            1,
            TOY_VOCAB_SIZE,
            vec![ID_IM_END, ID_ENDOFTEXT],
            drafter,
        )
        .unwrap();
        assert!(core.has_drafter());

        // 1. Greedy (`Argmax`): drafter-on == drafter-off token-for-token!
        let (plain_greedy, plain_spec, plain_held) =
            generate_walk(&mut core, &prompt, max_tokens, None, &Argmax, false);
        let (draft_greedy, draft_spec, draft_held) =
            generate_walk(&mut core, &prompt, max_tokens, None, &Argmax, true);
        assert_eq!(plain_spec.rounds, 0);
        assert_eq!(
            draft_greedy, plain_greedy,
            "{dtype:?}: greedy tokens must be 100% bit-identical"
        );
        assert_eq!(
            draft_held, plain_held,
            "{dtype:?}: greedy held pos must match"
        );
        assert!(draft_spec.rounds > 0, "{dtype:?}: expected spec.rounds > 0");
        assert!(
            draft_spec.drafted > 0,
            "{dtype:?}: expected spec.drafted > 0"
        );

        // 2. Seeded sampling (`temperature = 0.8, top_p = 0.9`) across two seeds!
        for seed in [42u64, 1337u64] {
            let params = Params {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 32,
                seed: Some(seed),
                ..Params::default()
            };
            let chooser = SamplerChooser {
                sampler: Sampler::new(params, seed, TOY_VOCAB_SIZE, Vec::new()),
            };
            let (plain_toks, _, plain_h) =
                generate_walk(&mut core, &prompt, max_tokens, None, &chooser, false);
            let (draft_toks, spec, draft_h) =
                generate_walk(&mut core, &prompt, max_tokens, None, &chooser, true);
            assert_eq!(
                draft_toks, plain_toks,
                "{dtype:?} seed={seed}: sampled tokens must be 100% bit-identical"
            );
            assert_eq!(
                draft_h, plain_h,
                "{dtype:?} seed={seed}: held pos must match"
            );
            assert!(spec.rounds > 0, "{dtype:?} seed={seed}: rounds > 0");
            assert!(spec.drafted > 0, "{dtype:?} seed={seed}: drafted > 0");
        }
    }
}

#[test]
fn qwen4_dflash2_scripted_full_accept_partial_reject_and_stop_mid_chain() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 64,
        ..Qwen4LoadOpts::default()
    };

    // First run plain greedy to know the ground-truth token stream for 16 tokens.
    let plain_model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
    let mut plain_core = Qwen4Core::new(
        plain_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap();
    let prompt = [10u32, 20, 30, 40, 50, 60];
    let (truth, _, truth_held_full) =
        generate_walk(&mut plain_core, &prompt, 16, None, &Argmax, false);
    assert_eq!(truth.len(), 16);

    // Craft a scripted sequence of draft chains covering EVERY branch:
    // - Round 1 (root = truth[0], predicts truth[1..=4]): FULL ACCEPT of 3 drafts + bonus truth[4]!
    // - Round 2 (root = truth[4], predicts truth[5..]): PARTIAL ACCEPT of 2 drafts, 3rd wrong with
    //   embedded PLE EOS (256), crossing compress_ratio=4 and sparse QSA -> exact rollback & replay!
    // - Round 3 (root = truth[7], predicts truth[8..]): COMPLETE REJECTION (0 drafts match, 1st is EOS)!
    // - Round 4 (root = truth[8], predicts truth[9..]): FULL ACCEPT of 4 drafts + bonus truth[13]!
    // - Round 5 (root = truth[13], predicts truth[14..]): budget-limited remaining tokens!
    let wrong = |t: u32| (t + 7) % 200;
    let wrong_eos = |t: u32| if t == ID_ENDOFTEXT { 13 } else { ID_ENDOFTEXT };
    let chains = vec![
        vec![truth[1], truth[2], truth[3]],
        vec![truth[5], truth[6], wrong_eos(truth[7]), wrong(truth[8])],
        vec![wrong_eos(truth[8]), wrong(truth[9]), wrong(truth[10])],
        vec![truth[9], truth[10], truth[11], truth[12]],
        vec![truth[14], wrong(truth[15])],
    ];

    let spec_model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
    let mut spec_core = Qwen4Core::with_host_drafter(
        spec_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
        move |_| Box::new(ScriptedSource::new(chains.clone())) as Box<dyn ChainSource>,
    )
    .unwrap();

    let (got, spec, got_held) = generate_walk(&mut spec_core, &prompt, 16, None, &Argmax, true);
    assert_eq!(got, truth, "scripted spec decode must match ground truth");
    assert_eq!(got_held, truth_held_full, "held context length must match");
    assert_eq!(spec.rounds, 5);
    assert_eq!(spec.accepted, 10); // 3 + 2 + 0 + 4 + 1 across all 5 rounds!
    assert_eq!(spec.drafted, 15); // 3 + 4 + 3 + 4 + 1 across all 5 rounds!

    // Also test stopping mid-accepted-chain (stop_on = truth[2] during Round 1's 3-token accept!).
    let stop_tok = truth[2];
    let (plain_stop, _, plain_stop_held) =
        generate_walk(&mut plain_core, &prompt, 16, Some(stop_tok), &Argmax, false);
    let chains_stop = vec![vec![truth[1], truth[2], truth[3]]];
    let stop_model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
    let mut stop_core = Qwen4Core::with_host_drafter(
        stop_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
        move |_| Box::new(ScriptedSource::new(chains_stop.clone())) as Box<dyn ChainSource>,
    )
    .unwrap();
    let (got_stop, stop_spec, stop_held) =
        generate_walk(&mut stop_core, &prompt, 16, Some(stop_tok), &Argmax, true);
    assert_eq!(
        got_stop, plain_stop,
        "mid-chain stop must deliver exact prefix"
    );
    assert_eq!(
        stop_held, plain_stop_held,
        "mid-chain stop held pos must match"
    );
    assert_eq!(stop_spec.rounds, 1);
}

#[test]
fn qwen4_preflight_load_and_boot_wire_drafter_path_and_dflash2_dir() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();
    write_toy_tiktoken_files(pack.path());
    let pack_str = pack.path().to_str().unwrap();

    // Standalone drafter directory (`--drafter-path`).
    let ext_df = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(ext_df.path(), &cfg, SEED ^ 0x77);
    let ext_df_str = ext_df.path().to_str().unwrap();

    // 1. CLI parses `--drafter-path` + `--drafter-dtype bf16`.
    let parsed = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            pack_str,
            "--port",
            "18691",
            "--drafter-path",
            ext_df_str,
            "--drafter-dtype",
            "bf16",
            "--ctx-size",
            "128",
            "--max-resident-mem",
            "4GB",
        ],
        |_| None,
    )
    .expect("serve args parse");
    assert_eq!(parsed.drafter_path.as_deref(), Some(ext_df.path()));

    // 2. `preflight` with `--drafter-path` succeeds and bills rollback_snap > 0 + drafter log.
    let pre = run_bin(&[
        "preflight",
        "--model",
        pack_str,
        "--drafter-path",
        ext_df_str,
        "--drafter-dtype",
        "i8",
        "--ctx-size",
        "128",
        "--max-resident-mem",
        "4GB",
    ]);
    let pre_out = String::from_utf8(pre.stdout).unwrap();
    assert_eq!(
        pre.status.code(),
        Some(0),
        "stdout:\n{pre_out}\nstderr:\n{}",
        String::from_utf8_lossy(&pre.stderr)
    );
    assert!(
        pre_out.contains("hivengine: drafter: dflash2 2 layers"),
        "{pre_out}"
    );
    assert!(pre_out.contains("INT8"), "{pre_out}");
    assert!(pre_out.contains("rollback_snap"), "{pre_out}");
    assert!(pre_out.contains("PREFLIGHT OK"), "{pre_out}");

    // 3. `load` with `--drafter-path` succeeds and prints `drafter=true`.
    let ld = run_bin(&[
        "load",
        "--model",
        pack_str,
        "--drafter-path",
        ext_df_str,
        "--drafter-dtype",
        "i8",
        "--ctx-size",
        "128",
        "--max-resident-mem",
        "4GB",
    ]);
    let ld_err = String::from_utf8_lossy(&ld.stderr);
    assert_eq!(ld.status.code(), Some(0), "load stderr:\n{ld_err}");
    assert!(ld_err.contains("drafter=true"), "{ld_err}");

    // 4. Corrupt `--drafter-path` is refused with exit 78 (`EXIT_PACK_REFUSED`).
    let bad_df = tempfile::tempdir().unwrap();
    std::fs::write(
        bad_df.path().join("config.json"),
        r#"{"model_type":"wrong"}"#,
    )
    .unwrap();
    let bad_pre = run_bin(&[
        "preflight",
        "--model",
        pack_str,
        "--drafter-path",
        bad_df.path().to_str().unwrap(),
        "--ctx-size",
        "128",
        "--max-resident-mem",
        "4GB",
    ]);
    assert_eq!(
        bad_pre.status.code(),
        Some(i32::from(EXIT_PACK_REFUSED)),
        "corrupt drafter must exit 78; stderr: {}",
        String::from_utf8_lossy(&bad_pre.stderr)
    );

    // 5. `boot::load` with `--drafter-path` boots, warms up through `decode_walk`, and reports
    //    `BootInfo.drafter == true` + `drafter_dtype == Some("bf16")`.
    let kind = boot::check_pack(pack.path()).unwrap();
    assert_eq!(kind, PackKind::Qwen4);
    let metrics = Arc::new(Metrics::new(parsed.ctx_size, parsed.max_concurrent));
    let ready = boot::load(&parsed, kind, metrics).expect("boot::load Qwen4 with drafter");
    let info = ready.info.expect("BootInfo present");
    assert!(info.drafter, "BootInfo.drafter must be true");
    assert_eq!(info.drafter_dtype, Some("bf16"));
    assert!(
        ready
            .lines
            .iter()
            .any(|l| l.contains("hivengine: drafter: dflash2 2 layers")),
        "boot lines: {:?}",
        ready.lines
    );

    // 6. Auto-discovery of `<pack>/dflash2/` + `--no-drafter` override.
    write_toy_dflash2_dir(&pack.path().join("dflash2"), &cfg, SEED ^ 0x88);
    let auto_pre = run_bin(&[
        "preflight",
        "--model",
        pack_str,
        "--ctx-size",
        "128",
        "--max-resident-mem",
        "4GB",
    ]);
    let auto_out = String::from_utf8(auto_pre.stdout).unwrap();
    assert_eq!(auto_pre.status.code(), Some(0));
    assert!(
        auto_out.contains("hivengine: drafter: dflash2 2 layers"),
        "{auto_out}"
    );

    let off_pre = run_bin(&[
        "preflight",
        "--model",
        pack_str,
        "--no-drafter",
        "--ctx-size",
        "128",
        "--max-resident-mem",
        "4GB",
    ]);
    let off_out = String::from_utf8(off_pre.stdout).unwrap();
    assert_eq!(off_pre.status.code(), Some(0));
    assert!(
        off_out.contains("hivengine: drafter: off (--no-drafter)"),
        "{off_out}"
    );
    assert!(off_out.contains("rollback_snap 0.00 MiB"), "{off_out}");
}

fn generate_batch_walk(
    core: &mut Qwen4Core,
    prompts: &[&[u32]],
    budgets: &[u32],
    draft_flags: &[bool],
    chooser: &dyn Chooser,
) -> (Vec<Vec<u32>>, Vec<SpecStep>, Vec<u64>) {
    let n = prompts.len();
    for s in 0..n {
        core.begin(s, prompts[s]).unwrap();
        core.set_draft(s, draft_flags[s]);
        core.prefill(s, prompts[s], true).unwrap();
    }

    let mut priors: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut totals: Vec<SpecStep> = vec![SpecStep::default(); n];
    let mut remaining: Vec<u32> = budgets.to_vec();

    while remaining.iter().any(|&r| r > 0) {
        let active: Vec<usize> = (0..n).filter(|&s| remaining[s] > 0).collect();
        let mut walks: Vec<BudgetWalk> = active
            .iter()
            .map(|&s| BudgetWalk {
                remaining: remaining[s],
                stop_on: None,
                seen: Vec::new(),
            })
            .collect();
        let outs: Vec<_> = if active.len() == 2 && active[0] == 0 && active[1] == 1 {
            let (left, right) = walks.split_at_mut(1);
            let (r0, r1) = core.decode_walk_pair(
                0,
                WalkStep {
                    chooser,
                    prior: &priors[0],
                    pos: priors[0].len() as u64,
                    draft: draft_flags[0],
                    walk: &mut left[0],
                },
                1,
                WalkStep {
                    chooser,
                    prior: &priors[1],
                    pos: priors[1].len() as u64,
                    draft: draft_flags[1],
                    walk: &mut right[0],
                },
            );
            vec![r0.unwrap(), r1.unwrap()]
        } else {
            let steps: Vec<(usize, WalkStep<'_>)> = active
                .iter()
                .zip(walks.iter_mut())
                .map(|(&s, w)| {
                    (
                        s,
                        WalkStep {
                            chooser,
                            prior: &priors[s],
                            pos: priors[s].len() as u64,
                            draft: draft_flags[s],
                            walk: w,
                        },
                    )
                })
                .collect();
            core.decode_walk_batch(steps)
                .into_iter()
                .map(Result::unwrap)
                .collect()
        };

        for ((&s, w), out) in active.iter().zip(walks.iter()).zip(outs) {
            assert_eq!(
                out.run, w.seen,
                "slot {s}: delivered run must equal walk callbacks"
            );
            totals[s].rounds += out.spec.rounds;
            totals[s].drafted += out.spec.drafted;
            totals[s].accepted += out.spec.accepted;
            totals[s].plain_ticks += out.spec.plain_ticks;
            remaining[s] = w.remaining;
            priors[s].extend(out.run);
        }
    }

    let held: Vec<u64> = (0..n).map(|s| core.held(s)).collect();
    for s in 0..n {
        core.end(s, Keep::Nothing).unwrap();
    }
    (priors, totals, held)
}

#[test]
fn qwen4_dflash2_multi_slot_batch_walk_matches_solo() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0xB47C).unwrap();
    let drafter_dir = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(drafter_dir.path(), &cfg, SEED ^ 0x1234);

    let (pin, facts) = qwen4_drafter_pin_and_facts(&cfg);
    let loaded_df = dflash::load(drafter_dir.path(), &pin, &facts).unwrap();

    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 64,
        ..Qwen4LoadOpts::default()
    };
    let model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let dw =
        DeviceWeights::from_loaded_with_dtype(bk.as_ref(), &loaded_df, DrafterWeightDtype::Int8)
            .unwrap();
    let drafter = Arc::new(GpuDrafter::new(
        DFlashKit::new(Arc::clone(model.ops())),
        loaded_df.config.clone(),
        dw,
    ));
    let mut core = Qwen4Core::with_gpu_drafter(
        model,
        128,
        4,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
        drafter,
    )
    .unwrap();
    assert!(core.has_drafter());
    assert!(core.supports_pair_walk());

    let prompts: [&[u32]; 4] = [
        &[65, 66, ID_ENDOFTEXT, 67, 68, 69],
        &[10, 20, 30, 40, 50, 60, 70, 80, 90],
        &[5, 15, 25, 35, 45],
        &[100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    ];
    let budgets = [18u32, 14, 10, 16];

    // Solo ground-truth plain greedy per prompt.
    let solo_plain: Vec<(Vec<u32>, u64)> = prompts
        .iter()
        .zip(budgets.iter())
        .map(|(&p, &b)| {
            let (toks, _, held) = generate_walk(&mut core, p, b, None, &Argmax, false);
            (toks, held)
        })
        .collect();

    // 1. 4-slot plain `decode_walk_batch` (staggered budgets) == 100% bit-identical to solo!
    let (plain_bat_toks, plain_bat_spec, plain_bat_held) =
        generate_batch_walk(&mut core, &prompts, &budgets, &[false; 4], &Argmax);
    for s in 0..4 {
        assert_eq!(plain_bat_spec[s].rounds, 0);
        assert_eq!(
            plain_bat_toks[s], solo_plain[s].0,
            "plain 4-slot batch slot {s}: tokens must be 100% bit-identical to solo"
        );
        assert_eq!(plain_bat_held[s], solo_plain[s].1);
    }

    // 2. 2-slot GPU DFlash2 `decode_walk_pair` (M=16 decode path) == 100% bit-identical to solo!
    let (pair_toks, pair_spec, pair_held) = generate_batch_walk(
        &mut core,
        &prompts[..2],
        &budgets[..2],
        &[true, true],
        &Argmax,
    );
    for s in 0..2 {
        assert_eq!(
            pair_toks[s], solo_plain[s].0,
            "DFlash2 2-slot pair slot {s}: tokens must be 100% bit-identical to solo"
        );
        assert_eq!(pair_held[s], solo_plain[s].1);
        assert!(pair_spec[s].rounds > 0, "slot {s}: expected rounds > 0");
        assert!(pair_spec[s].drafted > 0, "slot {s}: expected drafted > 0");
    }

    // 3. 4-slot GPU DFlash2 `decode_walk_batch` (M=32 NAX path + staggered slot retirement)
    //    plus mixed draft/plain batch (`[true, false, true, true]`).
    let (draft4_toks, draft4_spec, draft4_held) =
        generate_batch_walk(&mut core, &prompts, &budgets, &[true; 4], &Argmax);
    for s in 0..4 {
        assert_eq!(draft4_toks[s].len(), budgets[s] as usize);
        assert_eq!(draft4_held[s], solo_plain[s].1);
        assert!(
            draft4_spec[s].rounds > 0,
            "4-slot batch slot {s}: rounds > 0"
        );
        assert!(
            draft4_spec[s].drafted > 0,
            "4-slot batch slot {s}: drafted > 0"
        );
    }

    let (mixed_toks, mixed_spec, mixed_held) = generate_batch_walk(
        &mut core,
        &prompts,
        &budgets,
        &[true, false, true, true],
        &Argmax,
    );
    assert_eq!(
        mixed_toks[1], solo_plain[1].0,
        "mixed batch plain slot 1 must remain 100% bit-identical to solo"
    );
    assert_eq!(mixed_spec[1].rounds, 0);
    for s in [0, 2, 3] {
        assert_eq!(mixed_toks[s].len(), budgets[s] as usize);
        assert_eq!(mixed_held[s], solo_plain[s].1);
        assert!(mixed_spec[s].rounds > 0);
    }
}

#[test]
fn qwen4_dflash2_hot_vocab_boot_bill_and_lossless_parity_bf16_and_hrnax_zipf() {
    let hot_vocab_size = 384u32;
    let mut cfg = toy_qwen4_sparse_config();
    cfg.text_config.vocab_size = hot_vocab_size;
    cfg.text_config.hidden_size = 128;
    cfg.text_config.hc_lowrank = 64;
    cfg.text_config.linear_key_head_dim = 32;
    cfg.text_config.linear_value_head_dim = 32;
    cfg.text_config.head_dim = 32;
    cfg.text_config.mrope_section = [2, 1, 1];
    cfg.text_config.moe_intermediate_size = 128;
    cfg.text_config.shared_expert_intermediate_size = 128;
    cfg.text_config.ple_embed_dim = 128;
    cfg.validate().unwrap();

    let s1_layout = V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: vec![[1, 1, 2, 0]; 4],
        expert_gu_tier_counts: Vec::new(),
        expert_dn_tier_counts: Vec::new(),
        attn_tiers: vec![AttnTier::T8; 4],
        shared_expert_tier: Some(AttnTier::T8),
        head_tier: HeadTier::ZipfT8T4,
        head_t8_rows: Some(128),
        int8_embed: true,
        act_dtype: "bfloat16".to_owned(),
        kv_dtype: Some("q8".to_owned()),
        ple_format: Some("external_q8_mmap".to_owned()),
        t4_codec: model_qwen4::BaseExpertCodec::T4,
        t3_codec: None,
    };

    let bf16_pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0x4071).unwrap();
    let hrnax_pack = generate_hrnax_v6_toy_pack(&cfg, &s1_layout, SEED ^ 0x4072, false).unwrap();
    write_toy_tiktoken_files(bf16_pack.path());
    write_toy_tiktoken_files(hrnax_pack.path());

    // Build two drafter dirs: one without hot_vocab.json and one with a 128-token hot shortlist.
    let df_plain = tempfile::tempdir().unwrap();
    let df_hot = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(df_plain.path(), &cfg, SEED ^ 0x4073);
    write_toy_dflash2_dir(df_hot.path(), &cfg, SEED ^ 0x4073);
    let hot_ids: Vec<u32> = (0..128u32).map(|i| (i * 5 + 1) % hot_vocab_size).collect();
    std::fs::write(
        df_hot.path().join("hot_vocab.json"),
        serde_json::to_string(&hot_ids).unwrap(),
    )
    .unwrap();

    // 1. Exact drafter_bill_bytes delta for hot_vocab.json.
    let (pin, facts) = qwen4_drafter_pin_and_facts(&cfg);
    let loaded_plain = dflash::load(df_plain.path(), &pin, &facts).unwrap();
    let loaded_hot = dflash::load(df_hot.path(), &pin, &facts).unwrap();
    let bill_plain = drafter_bill_bytes(&loaded_plain, DrafterWeightDtype::Int8, 2);
    let bill_hot = drafter_bill_bytes(&loaded_hot, DrafterWeightDtype::Int8, 2);
    let expected_delta = Qwen4HotDraftHead::<gpu_rt::MetalBackend>::device_bytes(
        hot_ids.len(),
        cfg.text_config.hidden_size,
    );
    assert_eq!(
        bill_hot - bill_plain,
        expected_delta,
        "drafter_bill_bytes must account for exact Q4 hot head bytes"
    );

    // 2. End-to-end boot::load + lossless decode_walk parity on BOTH BF16 and hrnax-v6 Zipf packs!
    let df_hot_str = df_hot.path().to_str().unwrap();
    let prompt = [65u32, 66, ID_ENDOFTEXT, 67, 68, 69, 70];
    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 64,
        ..Qwen4LoadOpts::default()
    };

    for (label, pack_dir) in [
        ("bf16", bf16_pack.path()),
        ("hrnax_zipf", hrnax_pack.path()),
    ] {
        let pack_str = pack_dir.to_str().unwrap();
        let parsed = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                pack_str,
                "--port",
                "18692",
                "--drafter-path",
                df_hot_str,
                "--drafter-dtype",
                "i8",
                "--ctx-size",
                "128",
                "--max-concurrent",
                "1",
                "--max-resident-mem",
                "4GB",
            ],
            |_| None,
        )
        .unwrap();
        let kind = boot::check_pack(pack_dir).unwrap();
        assert_eq!(kind, PackKind::Qwen4);
        let metrics = Arc::new(Metrics::new(parsed.ctx_size, parsed.max_concurrent));
        let ready = boot::load(&parsed, kind, metrics)
            .unwrap_or_else(|e| panic!("{label}: boot::load with hot_vocab failed: {}", e.line));
        assert!(
            ready.lines.iter().any(|l| l.contains("hot 128")),
            "{label}: boot lines must log hot 128: {:?}",
            ready.lines
        );

        // Build direct Qwen4Core with attached Qwen4HotDraftHead and prove 100% lossless parity
        // vs plain un-drafted decode for both greedy Argmax and seeded Sampler!
        let model = Qwen4Model::load_arc(Arc::clone(&bk), pack_dir, &opts).unwrap();
        let loaded_df = dflash::load(df_hot.path(), &pin, &facts).unwrap();
        let dw = DeviceWeights::from_loaded_with_dtype(
            bk.as_ref(),
            &loaded_df,
            DrafterWeightDtype::Int8,
        )
        .unwrap();
        let (df_cfg, hv) = loaded_df.into_parts_releasing_pages();
        let hv = hv.expect("hot_vocab admitted");
        let hh = Qwen4HotDraftHead::build(&model, hv.ids()).unwrap();
        let drafter = Arc::new(
            GpuDrafter::new(DFlashKit::new(Arc::clone(model.ops())), df_cfg, dw)
                .with_hot_head(Arc::new(hh)),
        );
        let mut core = Qwen4Core::with_gpu_drafter(
            model,
            128,
            1,
            hot_vocab_size,
            vec![ID_IM_END, ID_ENDOFTEXT],
            drafter,
        )
        .unwrap();

        let (plain_greedy, _, _) = generate_walk(&mut core, &prompt, 16, None, &Argmax, false);
        let (hot_greedy, spec_g, _) = generate_walk(&mut core, &prompt, 16, None, &Argmax, true);
        assert_eq!(
            hot_greedy, plain_greedy,
            "{label}: greedy tokens with Qwen4HotDraftHead must be 100% bit-identical"
        );
        assert!(
            spec_g.rounds > 0 && spec_g.drafted > 0,
            "{label}: spec active"
        );

        let params = Params {
            temperature: 0.9,
            top_p: 0.95,
            top_k: 40,
            seed: Some(SEED ^ 0xBEEF),
            ..Params::default()
        };
        let sampler = SamplerChooser {
            sampler: Sampler::new(params, SEED ^ 0xBEEF, hot_vocab_size, Vec::new()),
        };
        let (plain_samp, _, _) = generate_walk(&mut core, &prompt, 16, None, &sampler, false);
        let (hot_samp, spec_s, _) = generate_walk(&mut core, &prompt, 16, None, &sampler, true);
        assert_eq!(
            hot_samp, plain_samp,
            "{label}: seeded sampled tokens with Qwen4HotDraftHead must be 100% bit-identical"
        );
        assert!(
            spec_s.rounds > 0 && spec_s.drafted > 0,
            "{label}: sampled spec active"
        );
    }
}

#[test]
fn qwen4_dflash2_solo_tree_verify_parity_greedy_and_sampled_logprobs() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0x5452_4545).unwrap();
    let df_dir = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(df_dir.path(), &cfg, SEED ^ 0x5452_4546);

    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Resident,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 64,
        ..Qwen4LoadOpts::default()
    };
    let model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let (pin, facts) = qwen4_drafter_pin_and_facts(&cfg);
    let loaded_df = dflash::load(df_dir.path(), &pin, &facts).unwrap();
    let dw =
        DeviceWeights::from_loaded_with_dtype(bk.as_ref(), &loaded_df, DrafterWeightDtype::Bf16)
            .unwrap();
    let (df_cfg, _) = loaded_df.into_parts_releasing_pages();
    let drafter = Arc::new(GpuDrafter::new(
        DFlashKit::new(Arc::clone(model.ops())),
        df_cfg,
        dw,
    ));

    let mut core = Qwen4Core::with_gpu_drafter(
        model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
        drafter,
    )
    .unwrap();

    let prompt = [65u32, 66, 67, 68, 69, 70, 71, 72, 73, 74];
    let (plain_greedy, _, _) = generate_walk(&mut core, &prompt, 16, None, &Argmax, false);
    let (tree_greedy, spec_g, _) = generate_walk(&mut core, &prompt, 16, None, &Argmax, true);
    assert_eq!(
        tree_greedy, plain_greedy,
        "solo tree verify greedy tokens must be 100% bit-identical to plain"
    );
    assert!(spec_g.rounds > 0 && spec_g.drafted > 0);
    let branched_g = core.spec_branched_rounds(0);

    let params = Params {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 20,
        seed: Some(SEED ^ 0x1234_5678),
        ..Params::default()
    };
    let chooser = serve::turn::SamplerChooser::new(Sampler::new(
        params,
        SEED ^ 0x1234_5678,
        TOY_VOCAB_SIZE,
        Vec::new(),
    ))
    .with_logprobs(true, 5);

    let run_with_logprobs = |core: &mut Qwen4Core, draft: bool| -> (Vec<u32>, Vec<f32>, SpecStep) {
        struct LpWalk {
            rem: u32,
            toks: Vec<u32>,
            lps: Vec<f32>,
        }
        impl Walk for LpWalk {
            fn decided(&mut self, id: u32) -> WalkNext {
                self.toks.push(id);
                self.rem = self.rem.saturating_sub(1);
                if self.rem == 0 {
                    WalkNext::Stop
                } else {
                    WalkNext::Free
                }
            }
            fn decided_with_logprob(
                &mut self,
                id: u32,
                logprob: Option<chat::types::RawTokenLogprob>,
            ) -> WalkNext {
                self.lps.push(logprob.expect("wants_logprobs=true").logprob);
                self.decided(id)
            }
            fn remaining_budget(&self) -> u32 {
                self.rem
            }
        }
        core.begin(0, &prompt).unwrap();
        core.set_draft(0, draft);
        core.prefill(0, &prompt, true).unwrap();
        let mut prior = Vec::new();
        let mut lps = Vec::new();
        let mut spec = SpecStep::default();
        let mut rem = 16u32;
        while rem > 0 {
            let mut w = LpWalk {
                rem,
                toks: Vec::new(),
                lps: Vec::new(),
            };
            let out = core
                .decode_walk(
                    0,
                    WalkStep {
                        chooser: &chooser,
                        prior: &prior,
                        pos: prior.len() as u64,
                        draft,
                        walk: &mut w,
                    },
                )
                .unwrap();
            assert_eq!(out.run, w.toks);
            rem = rem.saturating_sub(out.run.len() as u32);
            prior.extend_from_slice(&out.run);
            lps.extend_from_slice(&w.lps);
            spec.rounds += out.spec.rounds;
            spec.drafted += out.spec.drafted;
            spec.accepted += out.spec.accepted;
            spec.plain_ticks += out.spec.plain_ticks;
        }
        (prior, lps, spec)
    };

    let (plain_samp, plain_lps, _) = run_with_logprobs(&mut core, false);
    let (tree_samp, tree_lps, spec_s) = run_with_logprobs(&mut core, true);
    assert_eq!(
        tree_samp, plain_samp,
        "solo tree verify seeded sampled tokens must be 100% bit-identical"
    );
    assert_eq!(
        tree_lps.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        plain_lps.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "solo tree verify seeded sampled logprobs must be 0-ULP bit-identical"
    );
    assert!(spec_s.rounds > 0 && spec_s.drafted > 0);
    let branched_s = core.spec_branched_rounds(0);
    assert!(
        branched_g > 0 || branched_s > 0,
        "expected branching tree rounds > 0 (got greedy={branched_g}, sampled={branched_s})"
    );
}
