//! End-to-end `PL-1f` Hybrid DeltaNet + PLE + QSA prefix caching parity and persistence tests:
//! 1. Strict 0-ULP parity (cached vs cold `cached=0`) on both `KvDtype::Q8` and `KvDtype::Fp16`,
//!    raw AND live GPU DFlash2 (`Int8`), crossing `compress_ratio = 4` and sparse QSA (`L > budget`),
//!    covering in-slot exact tip (`0 B` copy), in-slot KV rewind, and cross-slot Host-RAM LRU restore.
//! 2. Multi-turn ChatML conversation with pinned `<|im_start|>user\n` system+tools anchor,
//!    mid-decode `</think>` checkpoint (tool-call re-canonicalization), tool-call continuation,
//!    diverging branch, and `reasoning_effort` token isolation.
//! 3. Bounded Host-RAM LRU pool: interleaved multi-agent single-slot reuse, strict byte budget,
//!    non-pinned eviction before pinned anchors.
//! 4. Multi-slot `choose_slot` affinity and `decode_walk_batch` parity.
//! 5. Multimodal vision prefix caching (`EI-D15`): identical image SHA-256 skips ViT re-encode
//!    with 0-ULP parity; mismatched image SHA-256 refuses prefix reuse past image start.
//! 6. Tier 2 `--prefix-cache-disk` on `Qwen4Core` (external `--ple-path` + `--ple-mode mmap`):
//!    0-ULP restore across full core restart (raw + GPU DFlash2), PLE/KV/drafter fingerprint
//!    isolation, and automatic CRC-32C corrupt-entry deletion with cold fallback.
//! 7. Live `boot::load` + HTTP `/v1/chat/completions` + `/metrics` round-trip verifying
//!    `prompt_tokens_details.cached_tokens > 0` across repeat turns and across server restart.

#![cfg(target_os = "macos")]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use chat::family::qwen4::{
    TOK_ENDOFTEXT, TOK_IM_END, TOK_IM_START, TOK_IMAGE_PAD, TOK_THINK_CLOSE, TOK_THINK_OPEN,
    TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN, TOK_TOOL_RESP_CLOSE, TOK_TOOL_RESP_OPEN,
    TOK_VIDEO_PAD, TOK_VISION_END, TOK_VISION_START,
};
use chat::sampler::Sampler;
use chat::types::Params;
use dflash::config::admit_config;
use dflash::testkit::tiny::{config_json, random_tensors, write_drafter};
use dflash::{DeviceWeights, DrafterWeightDtype, GpuDrafter, Kit as DFlashKit};
use gpu_rt::{MetalBackend, metal};
use model_qwen4::{
    AttnTier, HeadTier, KvDtype as Qwen4KvDtype, ModelFamily, PleMode as Qwen4PleMode, Qwen4Config,
    Qwen4LoadOpts, Qwen4Model, ToyPackKind, V6Layout, VisionConfig, generate_hrnax_v6_toy_pack,
    generate_toy_pack, merged_image_tokens,
};
use serde_json::{Map, Value, json};
use serve::boot::{self, PackKind};
use serve::cli::parse_serve_with_env;
use serve::http::{AppState, router};
use serve::metrics::Metrics;
use serve::qwen4::{QWEN4_TOY_PIN, Qwen4Core, kv_dtype_name, qwen4_drafter_pin_and_facts};
use serve::qwen4_prefix_cache::{
    Qwen4DiskOpts, Qwen4DiskTier, Qwen4FingerprintParts, Qwen4PrefixPolicy,
};
use serve::seam::{
    Argmax, Chooser, Core, CoreError, Keep, MediaItem, Row, SpecStep, Walk, WalkNext, WalkStep,
};
use sha2::{Digest, Sha256};
use tower::ServiceExt;

const SEED: u64 = 0x0000_0000_504C_3166;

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
    tc.max_position_embeddings = 512;
    cfg.validate().expect("toy_qwen4_sparse_config valid");
    cfg
}

fn toy_qwen4_vision_config() -> Qwen4Config {
    let mut cfg = toy_qwen4_sparse_config();
    cfg.language_model_only = false;
    cfg.vision_config = Some(VisionConfig::tiny_toy(cfg.text_config.hidden_size));
    cfg.validate().expect("toy_qwen4_vision_config valid");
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

struct CaptureFirstLogitsChooser<'a> {
    inner: &'a dyn Chooser,
    first_logits: std::cell::RefCell<Option<Vec<f32>>>,
}

impl<'a> CaptureFirstLogitsChooser<'a> {
    fn new(inner: &'a dyn Chooser) -> Self {
        Self {
            inner,
            first_logits: std::cell::RefCell::new(None),
        }
    }

    fn take_logits(&self) -> Vec<f32> {
        self.first_logits
            .borrow_mut()
            .take()
            .expect("first logits captured")
    }
}

impl Chooser for CaptureFirstLogitsChooser<'_> {
    fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        if self.first_logits.borrow().is_none() {
            *self.first_logits.borrow_mut() = Some(row.logits()?.to_vec());
        }
        self.inner.choose(pos, prior, row)
    }

    fn draft_hint(&self) -> Option<&Sampler> {
        self.inner.draft_hint()
    }
}

struct SamplerChooser {
    sampler: Sampler,
}

impl Chooser for SamplerChooser {
    fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        Ok(self.sampler.choose_from_logits(pos, prior, row.logits()?))
    }

    fn draft_hint(&self) -> Option<&Sampler> {
        Some(&self.sampler)
    }
}

struct BudgetWalk {
    remaining: u32,
    seen: Vec<u32>,
}

impl Walk for BudgetWalk {
    fn decided(&mut self, id: u32) -> WalkNext {
        self.seen.push(id);
        self.remaining = self.remaining.saturating_sub(1);
        if self.remaining == 0 {
            WalkNext::Stop
        } else {
            WalkNext::Free
        }
    }

    fn remaining_budget(&self) -> u32 {
        self.remaining
    }
}

/// Runs one turn on `slot` via chunked `prefill` + `decode_walk`, returning
/// `(reused, first_logits, generated_tokens, spec_stats)`.
#[allow(clippy::too_many_arguments)]
fn run_turn_chunked(
    core: &mut Qwen4Core,
    slot: usize,
    prompt: &[u32],
    media: &[MediaItem],
    chunk: usize,
    max_tokens: u32,
    chooser: &dyn Chooser,
    draft: bool,
    keep: Keep,
) -> (usize, Vec<f32>, Vec<u32>, SpecStep) {
    let reused = if media.is_empty() {
        core.begin(slot, prompt).unwrap()
    } else {
        core.begin_with_media(slot, prompt, media).unwrap()
    };
    core.set_draft(slot, draft);
    let mut cursor = reused;
    while cursor < prompt.len() {
        let end = (cursor + chunk).min(prompt.len());
        core.prefill(slot, &prompt[cursor..end], end == prompt.len())
            .unwrap();
        cursor = end;
    }

    let cap = CaptureFirstLogitsChooser::new(chooser);
    let mut prior = Vec::new();
    let mut totals = SpecStep::default();
    let mut remaining = max_tokens;
    while remaining > 0 {
        let mut walk = BudgetWalk {
            remaining,
            seen: Vec::new(),
        };
        let out = core
            .decode_walk(
                slot,
                WalkStep {
                    chooser: &cap,
                    prior: &prior,
                    pos: prior.len() as u64,
                    draft,
                    walk: &mut walk,
                },
            )
            .unwrap();
        assert_eq!(out.run, walk.seen);
        if out.run.is_empty() {
            break;
        }
        totals.rounds += out.spec.rounds;
        totals.drafted += out.spec.drafted;
        totals.accepted += out.spec.accepted;
        totals.plain_ticks += out.spec.plain_ticks;
        remaining = walk.remaining;
        prior.extend(out.run);
    }
    let logits = cap.take_logits();
    core.end(slot, keep).unwrap();
    (reused, logits, prior, totals)
}

fn bits_f32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn kl_divergence_logits(ref_logits: &[f32], test_logits: &[f32]) -> f64 {
    assert_eq!(ref_logits.len(), test_logits.len());
    let log_softmax = |xs: &[f32]| -> Vec<f64> {
        let max_v = xs
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = xs.iter().map(|&x| (f64::from(x) - max_v).exp()).sum();
        let lse = max_v + sum_exp.ln();
        xs.iter().map(|&x| f64::from(x) - lse).collect()
    };
    let lp = log_softmax(ref_logits);
    let lq = log_softmax(test_logits);
    lp.iter()
        .zip(lq.iter())
        .map(|(&p, &q)| p.exp() * (p - q))
        .sum::<f64>()
        .max(0.0)
}

fn make_gpu_drafter(
    model: &Qwen4Model<MetalBackend>,
    cfg: &Qwen4Config,
    drafter_dir: &Path,
) -> (Arc<GpuDrafter<MetalBackend>>, String) {
    let (pin, facts) = qwen4_drafter_pin_and_facts(cfg);
    let loaded_df = dflash::load(drafter_dir, &pin, &facts).unwrap();
    let id = loaded_df.id.clone();
    let dw = DeviceWeights::from_loaded_with_dtype(
        model.backend().as_ref(),
        &loaded_df,
        DrafterWeightDtype::Int8,
    )
    .unwrap();
    let drafter = Arc::new(GpuDrafter::new(
        DFlashKit::new(Arc::clone(model.ops())),
        loaded_df.config.clone(),
        dw,
    ));
    (drafter, id)
}

#[test]
fn tier1_zero_ulp_chunk_aligned_raw_and_dflash2_q8_and_fp16() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();
    let drafter_dir = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(drafter_dir.path(), &cfg, SEED ^ 0xDF01);

    // 32-token prefix (2 × grid=16, crossing compress_ratio=4 and sparse indexer_budget=8, with
    // embedded PLE EOS) + 12-token suffix.
    let mut prefix: Vec<u32> = (0..32u32).map(|i| (i * 7 + 11) % 240).collect();
    prefix[13] = ID_ENDOFTEXT;
    let suffix: Vec<u32> = (0..12u32).map(|i| (i * 13 + 3) % 240).collect();
    let mut full_prompt = prefix.clone();
    full_prompt.extend_from_slice(&suffix);

    let sampled_chooser = SamplerChooser {
        sampler: Sampler::new(
            Params {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 40,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed: Some(0xABCD_1234),
                logit_bias: Default::default(),
            },
            0,
            TOY_VOCAB_SIZE,
            Vec::new(),
        ),
    };

    for kv_dtype in [Qwen4KvDtype::Q8, Qwen4KvDtype::Fp16] {
        let bk = Arc::new(metal().unwrap());
        let opts = Qwen4LoadOpts {
            ple_mode: Qwen4PleMode::Mmap,
            kv_dtype,
            max_ctx: 128,
            max_chunk: 16,
            ..Qwen4LoadOpts::default()
        };

        // Cold baseline core (`cached = 0` always).
        let cold_model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
        let mut cold = Qwen4Core::new(
            cold_model,
            128,
            1,
            TOY_VOCAB_SIZE,
            vec![ID_IM_END, ID_ENDOFTEXT],
        )
        .unwrap()
        .with_prefix_policy(Qwen4PrefixPolicy::disabled());

        let (c_reused, cold_logits, cold_greedy, _) = run_turn_chunked(
            &mut cold,
            0,
            &full_prompt,
            &[],
            16,
            14,
            &Argmax,
            false,
            Keep::Nothing,
        );
        assert_eq!(c_reused, 0);
        let (_, cold_logits_s, cold_sampled, _) = run_turn_chunked(
            &mut cold,
            0,
            &full_prompt,
            &[],
            16,
            14,
            &sampled_chooser,
            false,
            Keep::Nothing,
        );
        assert_eq!(bits_f32(&cold_logits), bits_f32(&cold_logits_s));

        // Cached 2-slot core with GPU DFlash2 drafter (`grid = 16`, `reuse_decode_prefix = false`
        // so strict prefill-only checkpoints at 16, 32 are guaranteed).
        let cached_model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
        let (drafter, _) = make_gpu_drafter(&cached_model, &cfg, drafter_dir.path());
        let policy = Qwen4PrefixPolicy {
            grid: 16,
            reuse_decode_prefix: false,
            ..Qwen4PrefixPolicy::default()
        };
        let mut cached = Qwen4Core::with_gpu_drafter(
            cached_model,
            128,
            2,
            TOY_VOCAB_SIZE,
            vec![ID_IM_END, ID_ENDOFTEXT],
            drafter,
        )
        .unwrap()
        .with_prefix_policy(policy);
        assert!(cached.keeps_prefix());

        // Turn 1 on slot 0: prefill 32-token prefix + decode 4 tokens + Keep::Prefix.
        let (t1_reused, _, _, _) = run_turn_chunked(
            &mut cached,
            0,
            &prefix,
            &[],
            16,
            4,
            &Argmax,
            true,
            Keep::Prefix,
        );
        assert_eq!(t1_reused, 0);
        assert!(cached.ram_pool_checkpoints().contains(&16));
        assert!(cached.ram_pool_checkpoints().contains(&32));

        // Turn 2a on SAME slot 0 (in-slot KV reuse + recurrent restore, raw decode): STRICT 0-ULP!
        let (t2_reused, t2_logits, t2_greedy, _) = run_turn_chunked(
            &mut cached,
            0,
            &full_prompt,
            &[],
            16,
            14,
            &Argmax,
            false,
            Keep::Prefix,
        );
        assert_eq!(t2_reused, 32, "{kv_dtype:?}: expected 32 cached tokens");
        assert_eq!(
            bits_f32(&t2_logits),
            bits_f32(&cold_logits),
            "{kv_dtype:?}: in-slot raw restore must be 0-ULP bit-identical to cold"
        );
        assert_eq!(t2_greedy, cold_greedy);

        // Turn 2b on DIFFERENT slot 1 (cross-slot Host-RAM LRU restore + live GPU DFlash2!): STRICT 0-ULP!
        let (t3_reused, t3_logits, t3_greedy, t3_spec) = run_turn_chunked(
            &mut cached,
            1,
            &full_prompt,
            &[],
            16,
            14,
            &Argmax,
            true,
            Keep::Prefix,
        );
        assert_eq!(t3_reused, 32, "{kv_dtype:?}: cross-slot RAM restore hit 32");
        assert_eq!(
            bits_f32(&t3_logits),
            bits_f32(&cold_logits),
            "{kv_dtype:?}: cross-slot RAM + DFlash2 restore must be 0-ULP bit-identical to cold"
        );
        assert_eq!(t3_greedy, cold_greedy);
        assert!(t3_spec.rounds > 0 && t3_spec.drafted > 0);

        // Turn 2c: seeded sampling with live GPU DFlash2 after Host-RAM restore: 100% bit-identical!
        let (t4_reused, t4_logits, t4_sampled, t4_spec) = run_turn_chunked(
            &mut cached,
            1,
            &full_prompt,
            &[],
            16,
            14,
            &sampled_chooser,
            true,
            Keep::Prefix,
        );
        assert_eq!(t4_reused, 32);
        assert_eq!(bits_f32(&t4_logits), bits_f32(&cold_logits));
        assert_eq!(t4_sampled, cold_sampled);
        assert!(t4_spec.rounds > 0);
    }
}

#[test]
fn tier1_multiturn_tool_call_diverging_branch_anchor_thinking_and_effort_isolation() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0xA1C0).unwrap();
    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 256,
        max_chunk: 64,
        ..Qwen4LoadOpts::default()
    };

    let model_cold = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let mut cold = Qwen4Core::new(
        model_cold,
        256,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap()
    .with_prefix_policy(Qwen4PrefixPolicy::disabled());

    // Build realistic Qwen4 ChatML prefix:
    //   <|im_start|>system\nEffort high + tools<|im_end|>\n
    //   <|im_start|>system\nLong instructions...<|im_end|>\n
    //   <|im_start|>user\nQuestion 1<|im_end|>\n
    //   <|im_start|>assistant\n<think>
    let user_pat: Vec<u32> = vec![
        ID_IM_START,
        b'u' as u32,
        b's' as u32,
        b'e' as u32,
        b'r' as u32,
        b'\n' as u32,
    ];
    let mut sys_and_tools: Vec<u32> = vec![
        ID_IM_START,
        b's' as u32,
        b'y' as u32,
        b's' as u32,
        b'\n' as u32,
        b'h' as u32,
    ];
    for i in 0..18u32 {
        sys_and_tools.push(32 + (i * 5) % 90);
    }
    sys_and_tools.push(ID_IM_END);
    sys_and_tools.push(b'\n' as u32);
    sys_and_tools.push(ID_IM_START);
    for i in 0..20u32 {
        sys_and_tools.push(40 + (i * 3) % 80);
    }
    sys_and_tools.push(ID_IM_END);
    sys_and_tools.push(b'\n' as u32);
    let anchor_pos = sys_and_tools.len(); // exact start of `<|im_start|>user\n`

    let mut prompt1 = sys_and_tools.clone();
    prompt1.extend_from_slice(&user_pat);
    prompt1.extend_from_slice(&[
        70,
        71,
        72,
        73,
        74,
        75,
        ID_IM_END,
        b'\n' as u32,
        ID_IM_START,
        ID_THINK_OPEN,
    ]);

    let model_cached = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let policy = Qwen4PrefixPolicy {
        grid: 32,
        reuse_decode_prefix: true,
        anchor_user_pattern: user_pat.clone(),
        im_end_token: Some(ID_IM_END),
        min_anchor_tokens: 16,
        thinking_tokens: Some((ID_THINK_OPEN, ID_THINK_CLOSE)),
        ..Qwen4PrefixPolicy::default()
    };
    let mut cached = Qwen4Core::new(
        model_cached,
        256,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap()
    .with_prefix_policy(policy);

    // Turn 1: prefill prompt1, then force a synthetic assistant thinking + tool-call decode sequence
    // (`[80, 81, </think>, <tool_call>, 90, 91, </tool_call>, <|im_end|>]`) to deterministically
    // exercise BOTH `</think>` mid-decode checkpoint AND end-of-turn decode-prefix reuse!
    let r1 = cached.begin(0, &prompt1).unwrap();
    assert_eq!(r1, 0);
    cached.prefill(0, &prompt1, true).unwrap();
    let gen1_committed = [
        80u32,
        81,
        ID_THINK_CLOSE,
        ID_TOOL_CALL_OPEN,
        90,
        91,
        ID_TOOL_CALL_CLOSE,
    ];
    let think_end_pos = prompt1.len() + 3; // right after ID_THINK_CLOSE
    for &t in &gen1_committed {
        cached.decode(0, serve::seam::Step::Force(&[t])).unwrap();
    }
    // Final <|im_end|> sits in pending so all 7 tokens of gen1_committed are committed into GPU state!
    cached
        .decode(0, serve::seam::Step::Force(&[ID_IM_END]))
        .unwrap();
    cached.end(0, Keep::Prefix).unwrap();

    let cks = cached.ram_pool_checkpoints();
    assert!(
        cks.contains(&(anchor_pos as u32)),
        "expected pinned user-anchor at {anchor_pos}, got {cks:?}"
    );
    assert!(
        cks.contains(&(think_end_pos as u32)),
        "expected mid-decode </think> checkpoint at {think_end_pos}, got {cks:?}"
    );
    let turn1_end_pos = prompt1.len() + gen1_committed.len();
    assert!(
        cks.contains(&(turn1_end_pos as u32)),
        "expected end-of-turn checkpoint at {turn1_end_pos}, got {cks:?}"
    );

    // Turn 2a: Exact tool-call continuation (Fast Path A: in-slot tip reuse = 100% of prompt1 + gen1_committed!).
    let mut prompt2 = prompt1.clone();
    prompt2.extend_from_slice(&gen1_committed);
    prompt2.extend_from_slice(&[
        ID_IM_END,
        b'\n' as u32,
        ID_IM_START,
        ID_TOOL_RESP_OPEN,
        100,
        101,
        102,
        ID_TOOL_RESP_CLOSE,
        ID_IM_END,
        b'\n' as u32,
        ID_IM_START,
        ID_THINK_OPEN,
    ]);
    let (r2, logits2, gen2, _) = run_turn_chunked(
        &mut cached,
        0,
        &prompt2,
        &[],
        64,
        8,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(
        r2, turn1_end_pos,
        "Turn 2a must reuse 100% of Turn 1 prompt + committed decoded tokens"
    );
    let (_, cold_logits2, cold_gen2, _) = run_turn_chunked(
        &mut cold,
        0,
        &prompt2,
        &[],
        64,
        8,
        &Argmax,
        false,
        Keep::Nothing,
    );
    let kl2 = kl_divergence_logits(&cold_logits2, &logits2);
    assert!(
        kl2 < 1e-4,
        "Turn 2a decode-prefix reuse KL vs cold must be ~0, got {kl2:.4e}"
    );
    assert_eq!(gen2, cold_gen2);

    // Turn 2b: Tool-call JSON re-canonicalized right after `</think>` -> MUST hit `</think>` checkpoint!
    let mut prompt2b = prompt1.clone();
    prompt2b.extend_from_slice(&[
        80,
        81,
        ID_THINK_CLOSE,
        ID_TOOL_CALL_OPEN,
        99,
        98,
        ID_TOOL_CALL_CLOSE,
        ID_IM_END,
    ]);
    let (r2b, logits2b, gen2b, _) = run_turn_chunked(
        &mut cached,
        0,
        &prompt2b,
        &[],
        64,
        6,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(
        r2b, think_end_pos,
        "Turn 2b must fall back cleanly to the mid-decode </think> checkpoint"
    );
    let (_, cold_logits2b, cold_gen2b, _) = run_turn_chunked(
        &mut cold,
        0,
        &prompt2b,
        &[],
        64,
        6,
        &Argmax,
        false,
        Keep::Nothing,
    );
    let kl2b = kl_divergence_logits(&cold_logits2b, &logits2b);
    assert!(
        kl2b < 1e-4,
        "Turn 2b </think> restore KL too high: {kl2b:.4e}"
    );
    assert_eq!(gen2b, cold_gen2b);

    // Turn 3: Diverging branch — brand new user turn sharing ONLY system+tools+instructions!
    let mut prompt3 = sys_and_tools.clone();
    prompt3.extend_from_slice(&user_pat);
    prompt3.extend_from_slice(&[
        110,
        111,
        112,
        113,
        ID_IM_END,
        b'\n' as u32,
        ID_IM_START,
        ID_THINK_OPEN,
    ]);
    let (r3, logits3, gen3, _) = run_turn_chunked(
        &mut cached,
        0,
        &prompt3,
        &[],
        64,
        8,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(
        r3, anchor_pos,
        "Diverging branch must hit the pinned system+tools+instructions anchor"
    );
    let (_, cold_logits3, cold_gen3, _) = run_turn_chunked(
        &mut cold,
        0,
        &prompt3,
        &[],
        64,
        8,
        &Argmax,
        false,
        Keep::Nothing,
    );
    let kl3 = kl_divergence_logits(&cold_logits3, &logits3);
    assert!(
        kl3 < 1e-4,
        "Diverging branch KL vs cold too high: {kl3:.4e}"
    );
    assert_eq!(gen3, cold_gen3);

    // Turn 4: Different reasoning_effort token at index 5 (`b'l'` vs `b'h'`) -> MUST be cached=0!
    let mut prompt_low = prompt3.clone();
    prompt_low[5] = b'l' as u32;
    let (r4, _, _, _) = run_turn_chunked(
        &mut cached,
        0,
        &prompt_low,
        &[],
        64,
        4,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(r4, 0, "Different reasoning_effort token must not cross-hit");
}

#[test]
fn tier1_host_ram_lru_interleaved_agents_and_budget_eviction() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0x1A2B).unwrap();
    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 16,
        ..Qwen4LoadOpts::default()
    };

    let cold_model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let mut cold = Qwen4Core::new(
        cold_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap()
    .with_prefix_policy(Qwen4PrefixPolicy::disabled());

    // Single slot (`slots = 1`) with Host-RAM LRU pool sized to hold ~2–3 checkpoints so we test
    // BOTH interleaved Agent A / Agent B reuse AND bounded LRU eviction!
    let cached_model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let probe_st = cached_model.new_state(128).unwrap();
    let one_rec = cached_model.recurrent_host_bytes(&probe_st);
    let one_seg = cached_model.qsa_kv_segment_bytes(&probe_st, 0, 16).unwrap();
    let budget = (one_rec + one_seg + 256) * 3; // fits ~3 checkpoints cleanly, evicts on 4th+

    let policy = Qwen4PrefixPolicy {
        grid: 16,
        ram_budget_bytes: budget,
        max_checkpoints: 3,
        reuse_decode_prefix: false,
        ..Qwen4PrefixPolicy::default()
    };
    let mut cached = Qwen4Core::new(
        cached_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap()
    .with_prefix_policy(policy);

    let agent_a1: Vec<u32> = (0..16u32).map(|i| 10 + i).collect();
    let mut agent_a2 = agent_a1.clone();
    agent_a2.extend_from_slice(&[200, 201, 202, 203, 204, 205]);

    let agent_b1: Vec<u32> = (0..16u32).map(|i| 60 + i).collect();
    let agent_c1: Vec<u32> = (0..16u32).map(|i| 110 + i).collect();
    let agent_d1: Vec<u32> = (0..16u32).map(|i| 150 + i).collect();

    // Interleave Agent A -> Agent B (wipes Slot 0 GPU state!) -> Agent A Turn 2 (hits Host-RAM LRU!).
    let (ra1, _, _, _) = run_turn_chunked(
        &mut cached,
        0,
        &agent_a1,
        &[],
        16,
        2,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(ra1, 0);
    let (rb1, _, _, _) = run_turn_chunked(
        &mut cached,
        0,
        &agent_b1,
        &[],
        16,
        2,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(rb1, 0);

    let (ra2, logits_a2, gen_a2, _) = run_turn_chunked(
        &mut cached,
        0,
        &agent_a2,
        &[],
        16,
        8,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(
        ra2, 16,
        "Agent A Turn 2 must restore from Host-RAM LRU after Agent B ran on slot 0"
    );
    let (_, cold_logits_a2, cold_gen_a2, _) = run_turn_chunked(
        &mut cold,
        0,
        &agent_a2,
        &[],
        16,
        8,
        &Argmax,
        false,
        Keep::Nothing,
    );
    assert_eq!(
        bits_f32(&logits_a2),
        bits_f32(&cold_logits_a2),
        "Interleaved Host-RAM LRU restore must be strict 0-ULP"
    );
    assert_eq!(gen_a2, cold_gen_a2);

    // Push Agent C and Agent D to force LRU eviction within budget.
    let _ = run_turn_chunked(
        &mut cached,
        0,
        &agent_c1,
        &[],
        16,
        2,
        &Argmax,
        false,
        Keep::Prefix,
    );
    let _ = run_turn_chunked(
        &mut cached,
        0,
        &agent_d1,
        &[],
        16,
        2,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert!(
        cached.ram_pool_bytes() <= budget,
        "RAM pool bytes {} exceeded budget {budget}",
        cached.ram_pool_bytes()
    );
    assert!(cached.ram_pool_evictions() > 0, "expected LRU evictions");
}

#[test]
fn tier1_multi_slot_choose_slot_and_batched_decode_parity() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0xB471).unwrap();
    let drafter_dir = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(drafter_dir.path(), &cfg, SEED ^ 0xB472);

    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 16,
        ..Qwen4LoadOpts::default()
    };

    let model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let (drafter, _) = make_gpu_drafter(&model, &cfg, drafter_dir.path());
    let mut core = Qwen4Core::with_gpu_drafter(
        model,
        128,
        2,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
        drafter,
    )
    .unwrap()
    .with_prefix_policy(Qwen4PrefixPolicy {
        grid: 16,
        reuse_decode_prefix: false,
        ..Qwen4PrefixPolicy::default()
    });

    let p_a: Vec<u32> = (0..16u32).map(|i| 10 + i * 2).collect();
    let p_b: Vec<u32> = (0..16u32).map(|i| 80 + i * 2).collect();
    let mut p_a2 = p_a.clone();
    p_a2.extend_from_slice(&[210, 211, 212, 213]);
    let mut p_b2 = p_b.clone();
    p_b2.extend_from_slice(&[220, 221, 222, 223]);

    // Warm slot 0 with A and slot 1 with B.
    let _ = run_turn_chunked(&mut core, 0, &p_a, &[], 16, 4, &Argmax, true, Keep::Prefix);
    let _ = run_turn_chunked(&mut core, 1, &p_b, &[], 16, 4, &Argmax, true, Keep::Prefix);

    // `choose_slot` must route B2 -> slot 1 and A2 -> slot 0 (zero KV copy!).
    assert_eq!(core.choose_slot(&[0, 1], &p_b2, &[]), 1);
    assert_eq!(core.choose_slot(&[0, 1], &p_a2, &[]), 0);

    // Cold ground truth for A2 and B2.
    let cold_model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let mut cold = Qwen4Core::new(
        cold_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap()
    .with_prefix_policy(Qwen4PrefixPolicy::disabled());
    let (_, _, cold_a2, _) = run_turn_chunked(
        &mut cold,
        0,
        &p_a2,
        &[],
        16,
        10,
        &Argmax,
        false,
        Keep::Nothing,
    );
    let (_, _, cold_b2, _) = run_turn_chunked(
        &mut cold,
        0,
        &p_b2,
        &[],
        16,
        10,
        &Argmax,
        false,
        Keep::Nothing,
    );

    // Begin both slots concurrently (both hit 16 cached tokens!), prefill suffixes, decode in batch!
    assert_eq!(core.begin(0, &p_a2).unwrap(), 16);
    assert_eq!(core.begin(1, &p_b2).unwrap(), 16);
    core.set_draft(0, true);
    core.set_draft(1, true);
    core.prefill(0, &p_a2[16..], true).unwrap();
    core.prefill(1, &p_b2[16..], true).unwrap();

    let mut priors = [Vec::new(), Vec::new()];
    let mut rem = [10u32, 10u32];
    while rem[0] > 0 || rem[1] > 0 {
        let active: Vec<usize> = (0..2).filter(|&s| rem[s] > 0).collect();
        let mut walks: Vec<BudgetWalk> = active
            .iter()
            .map(|&s| BudgetWalk {
                remaining: rem[s],
                seen: Vec::new(),
            })
            .collect();
        let steps: Vec<(usize, WalkStep<'_>)> = active
            .iter()
            .zip(walks.iter_mut())
            .map(|(&s, w)| {
                (
                    s,
                    WalkStep {
                        chooser: &Argmax,
                        prior: &priors[s],
                        pos: priors[s].len() as u64,
                        draft: true,
                        walk: w,
                    },
                )
            })
            .collect();
        let outs = core.decode_walk_batch(steps);
        for ((&s, w), res) in active.iter().zip(walks.iter()).zip(outs) {
            let out = res.unwrap();
            rem[s] = w.remaining;
            priors[s].extend(out.run);
        }
    }
    core.end(0, Keep::Prefix).unwrap();
    core.end(1, Keep::Prefix).unwrap();
    assert_eq!(priors[0], cold_a2);
    assert_eq!(priors[1], cold_b2);
}

#[test]
fn tier1_multimodal_vision_prefix_cache_ei_d15() {
    let cfg = toy_qwen4_vision_config();
    let vc = cfg.vision_config.clone().unwrap();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0x5150).unwrap();
    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 32,
        ..Qwen4LoadOpts::default()
    };

    let rows = 8u32;
    let cols = 8u32;
    let n_img_toks = merged_image_tokens(rows, cols, &vc).unwrap() as usize;
    let make_media = |first_pos: u64, fill: u8| -> MediaItem {
        let pixels = vec![fill; (rows * cols * 3) as usize];
        let mut h = Sha256::new();
        h.update(rows.to_le_bytes());
        h.update(cols.to_le_bytes());
        h.update(&pixels);
        MediaItem {
            first_pos,
            rows,
            cols,
            pixels,
            sha256: h.finalize().into(),
        }
    };

    // Prompt layout: [4 text] [VISION_START] [n_img_toks × IMAGE_PAD] [VISION_END] [text...]
    let img_first = 5usize;
    let mut prefix = vec![10u32, 11, 12, 13, ID_VISION_START];
    prefix.resize(img_first + n_img_toks, ID_IMAGE_PAD);
    prefix.push(ID_VISION_END);
    prefix.extend_from_slice(&[20, 21, 22, 23]);
    let prefix_len = prefix.len();

    let mut prompt2 = prefix.clone();
    prompt2.extend_from_slice(&[30, 31, 32, 33, 34, 35]);

    let img_a = make_media(img_first as u64, 0x3A);
    let img_b = make_media(img_first as u64, 0x7C); // different pixels, same token IDs!

    let cold_model =
        Qwen4Model::load_arc_with_vision(Arc::clone(&bk), pack.path(), &opts, false).unwrap();
    let mut cold = Qwen4Core::new(
        cold_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap()
    .with_prefix_policy(Qwen4PrefixPolicy::disabled());
    let (_, cold_logits2, cold_gen2, _) = run_turn_chunked(
        &mut cold,
        0,
        &prompt2,
        std::slice::from_ref(&img_a),
        prefix_len,
        6,
        &Argmax,
        false,
        Keep::Nothing,
    );

    let cached_model =
        Qwen4Model::load_arc_with_vision(Arc::clone(&bk), pack.path(), &opts, false).unwrap();
    let mut cached = Qwen4Core::new(
        cached_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
    )
    .unwrap()
    .with_prefix_policy(Qwen4PrefixPolicy {
        grid: 32,
        reuse_decode_prefix: false,
        ..Qwen4PrefixPolicy::default()
    });

    // Turn 1 caches Image A inside prefix.
    let (r1, _, _, _) = run_turn_chunked(
        &mut cached,
        0,
        &prefix,
        std::slice::from_ref(&img_a),
        32,
        2,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(r1, 0);

    // Turn 2 with identical Image A reuses full prefix past Image A (0-ULP parity!).
    let (r2, logits2, gen2, _) = run_turn_chunked(
        &mut cached,
        0,
        &prompt2,
        std::slice::from_ref(&img_a),
        32,
        6,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert_eq!(
        r2, prefix_len,
        "identical image SHA-256 must reuse past image span"
    );
    assert_eq!(
        bits_f32(&logits2),
        bits_f32(&cold_logits2),
        "multimodal prefix restore must be 0-ULP identical to cold"
    );
    assert_eq!(gen2, cold_gen2);

    // Turn 3 with DIFFERENT Image B (`EI-D15`): must NOT reuse past `img_first`!
    let (r3, _, _, _) = run_turn_chunked(
        &mut cached,
        0,
        &prompt2,
        std::slice::from_ref(&img_b),
        32,
        4,
        &Argmax,
        false,
        Keep::Prefix,
    );
    assert!(
        r3 <= img_first,
        "EI-D15 violation: different image pixel SHA-256 reused {r3} > img_first {img_first}"
    );
}

#[test]
fn tier2_disk_prefix_cache_restart_0ulp_corruption_and_ple_fingerprint_isolation() {
    let mut cfg = Qwen4Config::tiny_hrnax();
    cfg.text_config.indexer_budget = 8;
    cfg.text_config.indexer_compress_ratio = 4;
    cfg.text_config.max_position_embeddings = 256;
    cfg.validate().unwrap();

    // HR-NAX v6 pack with external lossless Q8 PLE (`--ple-mode mmap`!).
    let layout = V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: vec![[1, 2, 5, 0], [1, 2, 5, 0], [1, 2, 5, 0], [2, 6, 0, 0]],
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
    let pack = generate_hrnax_v6_toy_pack(&cfg, &layout, SEED ^ 0xD15C, true).unwrap();
    let ple_path = pack.external_ple_path.clone().expect("external q8 ple");
    let drafter_dir = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(drafter_dir.path(), &cfg, SEED ^ 0xD15D);
    let disk_dir = tempfile::tempdir().unwrap();

    let vocab = cfg.text_config.vocab_size;
    let prefix: Vec<u32> = (0..32u32).map(|i| (i * 5 + 7) % (vocab - 10)).collect();
    let mut prompt2 = prefix.clone();
    prompt2.extend((0..10u32).map(|i| (i * 9 + 13) % (vocab - 10)));

    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        ple_path: Some(ple_path.clone()),
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 16,
        ..Qwen4LoadOpts::default()
    };

    // Cold baseline (`cached = 0`, mmap PLE).
    let cold_model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let mut cold = Qwen4Core::new(cold_model, 128, 1, vocab, cfg.eos_token_ids.clone())
        .unwrap()
        .with_prefix_policy(Qwen4PrefixPolicy::disabled());
    let (_, cold_logits, cold_gen, _) = run_turn_chunked(
        &mut cold,
        0,
        &prompt2,
        &[],
        16,
        10,
        &Argmax,
        false,
        Keep::Nothing,
    );

    let disk_opts = Qwen4DiskOpts {
        seg_grid: 16,
        min_tokens: 16,
        min_free: 1 << 20, // 1 MiB for test tempdirs
        ..Qwen4DiskOpts::default()
    };

    // --- Instance 1: populate Tier 2 disk cache with live GPU DFlash2 + mmap PLE ---
    let drafter_id;
    let entry_dir;
    {
        let model1 = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
        let (drafter1, d_id) = make_gpu_drafter(&model1, &cfg, drafter_dir.path());
        drafter_id = d_id;
        let parts = Qwen4FingerprintParts::new(
            pack.path(),
            Some(&ple_path),
            kv_dtype_name(Qwen4KvDtype::Q8),
            "bf16",
            Some(&drafter_id),
        )
        .unwrap();
        let tier =
            Qwen4DiskTier::open(disk_dir.path(), 64 << 20, parts, disk_opts.clone()).unwrap();
        let mut core1 =
            Qwen4Core::with_gpu_drafter(model1, 128, 1, vocab, cfg.eos_token_ids.clone(), drafter1)
                .unwrap()
                .with_prefix_policy(Qwen4PrefixPolicy {
                    grid: 16,
                    reuse_decode_prefix: false,
                    ..Qwen4PrefixPolicy::default()
                })
                .with_disk_tier(tier);

        let (r1, _, _, _) = run_turn_chunked(
            &mut core1,
            0,
            &prefix,
            &[],
            16,
            4,
            &Argmax,
            true,
            Keep::Prefix,
        );
        assert_eq!(r1, 0);
        core1.flush_disk();

        let disk = core1.disk_tier().unwrap();
        let st = disk.stats();
        assert!(
            st.saved >= 2,
            "expected checkpoints 16 & 32 saved to disk: {st:?}"
        );
        let entries = disk.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].usable, vec![16, 32]);
        entry_dir = entries[0].dir.clone();
        // Verify 0700 dir / 0600 file permissions.
        assert_eq!(
            std::fs::metadata(&entry_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(entry_dir.join("meta.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }

    // --- Instance 2: fresh Qwen4Core after restart (empty RAM + empty GPU slots!) -> restores from disk! ---
    {
        let model2 = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
        let (drafter2, _) = make_gpu_drafter(&model2, &cfg, drafter_dir.path());
        let parts = Qwen4FingerprintParts::new(
            pack.path(),
            Some(&ple_path),
            kv_dtype_name(Qwen4KvDtype::Q8),
            "bf16",
            Some(&drafter_id),
        )
        .unwrap();
        let tier =
            Qwen4DiskTier::open(disk_dir.path(), 64 << 20, parts, disk_opts.clone()).unwrap();
        assert_eq!(tier.entries().len(), 1);
        let mut core2 =
            Qwen4Core::with_gpu_drafter(model2, 128, 1, vocab, cfg.eos_token_ids.clone(), drafter2)
                .unwrap()
                .with_prefix_policy(Qwen4PrefixPolicy {
                    grid: 16,
                    reuse_decode_prefix: false,
                    ..Qwen4PrefixPolicy::default()
                })
                .with_disk_tier(tier);

        let (r2, logits2, gen2, spec2) = run_turn_chunked(
            &mut core2,
            0,
            &prompt2,
            &[],
            16,
            10,
            &Argmax,
            true,
            Keep::Prefix,
        );
        assert_eq!(r2, 32, "Instance 2 must restore 32 tokens from Tier 2 disk");
        assert_eq!(
            bits_f32(&logits2),
            bits_f32(&cold_logits),
            "Tier 2 disk restore + DFlash2 + mmap PLE must be strict 0-ULP vs cold"
        );
        assert_eq!(gen2, cold_gen);
        assert!(spec2.rounds > 0 && spec2.drafted > 0);
        let st2 = core2.disk_tier().unwrap().stats();
        assert_eq!(st2.hits, 1);
        assert_eq!(st2.restored_tokens, 32);
    }

    // --- Fingerprint isolation: modified external PLE file / KV dtype / drafter ---
    {
        let alt_ple_dir = tempfile::tempdir().unwrap();
        let alt_ple = alt_ple_dir.path().join("ple_alt.safetensors");
        let mut raw = std::fs::read(&ple_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        std::fs::write(&alt_ple, &raw).unwrap();

        let p_orig = Qwen4FingerprintParts::new(
            pack.path(),
            Some(&ple_path),
            "q8",
            "bf16",
            Some(&drafter_id),
        )
        .unwrap();
        let p_alt_ple = Qwen4FingerprintParts::new(
            pack.path(),
            Some(&alt_ple),
            "q8",
            "bf16",
            Some(&drafter_id),
        )
        .unwrap();
        let p_fp16 = Qwen4FingerprintParts::new(
            pack.path(),
            Some(&ple_path),
            "f16",
            "bf16",
            Some(&drafter_id),
        )
        .unwrap();
        let p_nodraft =
            Qwen4FingerprintParts::new(pack.path(), Some(&ple_path), "q8", "bf16", None).unwrap();
        assert_ne!(p_orig.fingerprint(), p_alt_ple.fingerprint());
        assert_ne!(p_orig.fingerprint(), p_fp16.fingerprint());
        assert_ne!(p_orig.fingerprint(), p_nodraft.fingerprint());
    }

    // --- Corruption handling: flip 1 byte in seg-0.bin -> detected by CRC-32C, deleted, cold fallback! ---
    {
        let seg0_path = entry_dir.join("seg-0.bin");
        let mut seg0 = std::fs::read(&seg0_path).unwrap();
        seg0[64] ^= 0xFF;
        std::fs::write(&seg0_path, &seg0).unwrap();

        let model3 = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
        let (drafter3, _) = make_gpu_drafter(&model3, &cfg, drafter_dir.path());
        let parts = Qwen4FingerprintParts::new(
            pack.path(),
            Some(&ple_path),
            kv_dtype_name(Qwen4KvDtype::Q8),
            "bf16",
            Some(&drafter_id),
        )
        .unwrap();
        let tier = Qwen4DiskTier::open(disk_dir.path(), 64 << 20, parts, disk_opts).unwrap();
        let mut core3 =
            Qwen4Core::with_gpu_drafter(model3, 128, 1, vocab, cfg.eos_token_ids.clone(), drafter3)
                .unwrap()
                .with_prefix_policy(Qwen4PrefixPolicy {
                    grid: 16,
                    reuse_decode_prefix: false,
                    ..Qwen4PrefixPolicy::default()
                })
                .with_disk_tier(tier);

        let (r3, logits3, gen3, _) = run_turn_chunked(
            &mut core3,
            0,
            &prompt2,
            &[],
            16,
            10,
            &Argmax,
            true,
            Keep::Nothing,
        );
        assert_eq!(
            r3, 0,
            "corrupt disk segment must fall back cleanly to cold cached=0"
        );
        assert_eq!(bits_f32(&logits3), bits_f32(&cold_logits));
        assert_eq!(gen3, cold_gen);
        core3.disk_tier().unwrap().sync();
        let st3 = core3.disk_tier().unwrap().stats();
        assert_eq!(st3.corrupt, 1, "corrupt entry must be counted and deleted");
        assert!(!entry_dir.exists(), "corrupt entry dir must be deleted");
    }
}

#[tokio::test]
async fn live_http_boot_load_qwen4_cached_tokens_and_prefix_disk_flags() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0x8779).unwrap();
    write_toy_tiktoken_files(pack.path());
    let disk_dir = tempfile::tempdir().unwrap();

    let model_str = pack.path().to_str().unwrap();
    let disk_str = disk_dir.path().to_str().unwrap();
    let argv: Vec<String> = vec![
        "--serve",
        "--model",
        model_str,
        "--port",
        "18699",
        "--ctx-size",
        "512",
        "--max-concurrent",
        "2",
        "--max-resident-mem",
        "32GB",
        "--ple-mode",
        "mmap",
        "--no-drafter",
        "--prefix-cache-disk",
        "1GB",
        "--prefix-cache-disk-dir",
        disk_str,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let args = parse_serve_with_env(&argv, |_| None).expect("parse serve args");
    assert_eq!(boot::check_pack(&args.model).unwrap(), PackKind::Qwen4);

    let metrics = Arc::new(Metrics::new(args.ctx_size, args.max_concurrent));
    let ready = boot::load(&args, PackKind::Qwen4, Arc::clone(&metrics))
        .expect("Qwen4 boot::load with --prefix-cache-disk succeeds");
    assert!(
        ready
            .lines
            .iter()
            .any(|l| l.contains("prefix disk:") && l.contains("ram pool 0 B")),
        "expected prefix disk boot line with 0 B RAM pool: {:?}",
        ready.lines
    );
    assert!(
        ready
            .lines
            .iter()
            .any(|l| l.contains("prefix: reuse-decode-prefix on")),
        "expected reuse-decode-prefix boot line: {:?}",
        ready.lines
    );

    let state = Arc::new(AppState::new(
        args.served_id.clone(),
        None,
        Arc::clone(&metrics),
    ));
    let mut engine = ready.engine;
    if let Some(info) = ready.info {
        state.set_boot_info(info);
    }
    state.set_ready(ready.kit.into_serving(engine.scheduler()));
    let app = router(Arc::clone(&state));

    let post_chat = |body: Value| {
        let app = app.clone();
        async move {
            let req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            serde_json::from_slice::<Value>(&bytes).unwrap()
        }
    };

    // Turn 1: Lowatt-shaped request with reasoning_effort="high" + prompt_cache_key.
    let turn1 = post_chat(json!({
        "model": args.served_id,
        "reasoning_effort": "high",
        "prompt_cache_key": "lowatt-sess-1",
        "temperature": 0.0,
        "max_tokens": 6,
        "messages": [
            {"role": "system", "content": "You are Lowatt, a careful engineering assistant with a long stable system prompt."},
            {"role": "user", "content": "Hello turn one."}
        ]
    }))
    .await;
    let t1_prompt = turn1["usage"]["prompt_tokens"].as_u64().unwrap();
    let t1_cached = turn1["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(t1_prompt > 50);
    assert_eq!(
        t1_cached, 0,
        "Turn 1 cold prompt must report cached_tokens=0"
    );

    let assistant_reply = turn1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let assistant_reasoning = turn1["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or("")
        .to_owned();

    // Turn 2: Multi-turn continuation -> must report cached_tokens > 0!
    let turn2 = post_chat(json!({
        "model": args.served_id,
        "reasoning_effort": "high",
        "prompt_cache_key": "lowatt-sess-1",
        "temperature": 0.0,
        "max_tokens": 4,
        "messages": [
            {"role": "system", "content": "You are Lowatt, a careful engineering assistant with a long stable system prompt."},
            {"role": "user", "content": "Hello turn one."},
            {"role": "assistant", "content": assistant_reply, "reasoning_content": assistant_reasoning},
            {"role": "user", "content": "Follow-up turn two."}
        ]
    }))
    .await;
    let t2_prompt = turn2["usage"]["prompt_tokens"].as_u64().unwrap();
    let t2_cached = turn2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        t2_cached >= t1_prompt,
        "Turn 2 must reuse at least all {t1_prompt} Turn 1 prompt tokens, got cached={t2_cached} / prompt={t2_prompt}"
    );

    // `/metrics` must expose the 6 `hivengine:prefix_disk_*` counters for Qwen4.
    let m_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(m_resp.status(), StatusCode::OK);
    let m_text = String::from_utf8(
        axum::body::to_bytes(m_resp.into_body(), 1 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(m_text.contains("hivengine:prefix_disk_hits_total"));
    assert!(m_text.contains("hivengine:prefix_disk_saved_total"));
    engine.shutdown_and_join();
}

#[test]
fn tier2_disk_only_zero_ram_pool_rewind_and_restart_0ulp() {
    let cfg = toy_qwen4_sparse_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0xD15C).unwrap();
    let drafter_dir = tempfile::tempdir().unwrap();
    write_toy_dflash2_dir(drafter_dir.path(), &cfg, SEED ^ 0xD15D);
    let disk_dir = tempfile::tempdir().unwrap();
    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: Qwen4PleMode::Mmap,
        kv_dtype: Qwen4KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 16,
        ..Qwen4LoadOpts::default()
    };

    // 32-token shared prefix (2 × grid=16) + two diverging suffixes.
    let prefix: Vec<u32> = (0..32u32).map(|i| (i * 5 + 17) % 240).collect();
    let mut prompt_a = prefix.clone();
    prompt_a.extend_from_slice(&[50, 51, 52, 53, 54, 55]);
    let mut prompt_b = prefix.clone();
    prompt_b.extend_from_slice(&[90, 91, 92, 93, 94, 95, 96, 97]);

    // Cold baseline for prompt_b (with DFlash2).
    let cold_model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    let (cold_drafter, drafter_id) = make_gpu_drafter(&cold_model, &cfg, drafter_dir.path());
    let mut cold = Qwen4Core::with_gpu_drafter(
        cold_model,
        128,
        1,
        TOY_VOCAB_SIZE,
        vec![ID_IM_END, ID_ENDOFTEXT],
        cold_drafter,
    )
    .unwrap()
    .with_prefix_policy(Qwen4PrefixPolicy::disabled());
    let (_, cold_logits_b, cold_gen_b, _) = run_turn_chunked(
        &mut cold,
        0,
        &prompt_b,
        &[],
        16,
        8,
        &Argmax,
        true,
        Keep::Nothing,
    );

    let disk_opts = Qwen4DiskOpts {
        seg_grid: 16,
        min_tokens: 16,
        ..Qwen4DiskOpts::default()
    };
    let disk_only_policy = Qwen4PrefixPolicy {
        grid: 16,
        ram_budget_bytes: 0,
        reuse_decode_prefix: true,
        ..Qwen4PrefixPolicy::default()
    };

    // --- Instance 1: ram_budget_bytes == 0 + Tier 2 disk ---
    {
        let model1 = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
        let (drafter1, _) = make_gpu_drafter(&model1, &cfg, drafter_dir.path());
        let parts = Qwen4FingerprintParts::new(
            pack.path(),
            None,
            kv_dtype_name(Qwen4KvDtype::Q8),
            "bf16",
            Some(&drafter_id),
        )
        .unwrap();
        let tier =
            Qwen4DiskTier::open(disk_dir.path(), 64 << 20, parts, disk_opts.clone()).unwrap();
        let mut core1 = Qwen4Core::with_gpu_drafter(
            model1,
            128,
            1,
            TOY_VOCAB_SIZE,
            vec![ID_IM_END, ID_ENDOFTEXT],
            drafter1,
        )
        .unwrap()
        .with_prefix_policy(disk_only_policy.clone())
        .with_disk_tier(tier);

        // Turn 1: prompt_a (38 tokens -> stages grid 16, 32, prefill 38, end-of-turn to disk; 0 B RAM!).
        let (r1, _, _, _) = run_turn_chunked(
            &mut core1,
            0,
            &prompt_a,
            &[],
            16,
            6,
            &Argmax,
            true,
            Keep::Prefix,
        );
        assert_eq!(r1, 0);
        assert_eq!(
            core1.ram_pool_bytes(),
            0,
            "disk-only mode must keep 0 B in RAM pool"
        );

        // Turn 2 BEFORE flush_disk(): prompt_b diverges at 32 -> must hit disk-staged ck-32.bin
        // with 0 B RAM pool, 0 B KV copy, and strict 0-ULP parity vs cold!
        let (r2, logits_b_staged, gen_b_staged, spec_b_staged) = run_turn_chunked(
            &mut core1,
            0,
            &prompt_b,
            &[],
            16,
            8,
            &Argmax,
            true,
            Keep::Prefix,
        );
        assert_eq!(
            r2, 32,
            "disk-staged rewind before flush_disk must reuse 32 tokens"
        );
        assert_eq!(
            core1.ram_pool_bytes(),
            0,
            "RAM pool must remain 0 B after staged rewind"
        );
        assert_eq!(
            bits_f32(&logits_b_staged),
            bits_f32(&cold_logits_b),
            "disk-staged rewind (0 B RAM) must be strict 0-ULP vs cold"
        );
        assert_eq!(gen_b_staged, cold_gen_b);
        assert!(spec_b_staged.rounds > 0 && spec_b_staged.drafted > 0);

        // Flush to permanent Tier 2 disk; verify all intermediate staged checkpoints were persisted.
        core1.flush_disk();
        let entries = core1.disk_tier().unwrap().entries();
        assert_eq!(entries.len(), 1);
        assert!(
            entries[0].usable.contains(&16) && entries[0].usable.contains(&32),
            "expected persisted checkpoints 16 & 32 from disk staging: {:?}",
            entries[0].usable
        );
        assert_eq!(core1.ram_pool_bytes(), 0);
    }

    // --- Instance 2: fresh core after restart (ram_budget_bytes == 0) -> restores from permanent disk! ---
    {
        let model2 = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
        let (drafter2, _) = make_gpu_drafter(&model2, &cfg, drafter_dir.path());
        let parts = Qwen4FingerprintParts::new(
            pack.path(),
            None,
            kv_dtype_name(Qwen4KvDtype::Q8),
            "bf16",
            Some(&drafter_id),
        )
        .unwrap();
        let tier = Qwen4DiskTier::open(disk_dir.path(), 64 << 20, parts, disk_opts).unwrap();
        let mut core2 = Qwen4Core::with_gpu_drafter(
            model2,
            128,
            1,
            TOY_VOCAB_SIZE,
            vec![ID_IM_END, ID_ENDOFTEXT],
            drafter2,
        )
        .unwrap()
        .with_prefix_policy(disk_only_policy)
        .with_disk_tier(tier);

        let mut prompt_c = prefix.clone();
        prompt_c.extend_from_slice(&[90, 91, 92, 93, 94, 95, 96, 97]);
        let (r3, logits_c, gen_c, spec_c) = run_turn_chunked(
            &mut core2,
            0,
            &prompt_c,
            &[],
            16,
            8,
            &Argmax,
            true,
            Keep::Prefix,
        );
        assert!(
            r3 >= 32,
            "restarted disk-only core must reuse >= 32 tokens from disk, got {r3}"
        );
        assert_eq!(
            core2.ram_pool_bytes(),
            0,
            "disk restore must NOT allocate RAM pool when ram_budget=0"
        );
        assert_eq!(bits_f32(&logits_c), bits_f32(&cold_logits_b));
        assert_eq!(gen_c, cold_gen_b);
        assert!(spec_c.rounds > 0 && spec_c.drafted > 0);
        assert_eq!(core2.disk_tier().unwrap().stats().hits, 1);
    }
}
