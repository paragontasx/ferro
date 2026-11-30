#![cfg(target_os = "macos")]
//! Wave 3 Task `C-Cache-2` (`cache-shared-prefix`) integration tests for `InklingCore`:
//! - Cross-slot fork at `>= shared_prefix_min` promotes `[0..P)` once into `SharedPrefixBank`
//!   so `C = 4` and `C = 8` slots share the exact same `shared_id` (`live_shared_prefixes() == 1`).
//! - `decode_walk_batch` across `C = 4` / `C = 8` shared-prefix slots preserves `W4` lossless
//!   speculative identity against unshared cold plain greedy decode (`F16` and `Q8`/`U8` KV).
//! - Default `SHARED_PREFIX_MIN_TOKENS = 4096` threshold + `with_shared_prefix_max_bytes` fallback.
//! - Clearing/wiping all slots frees the shared entry (`live_shared_prefixes() == 0`).

use std::sync::Arc;

use dflash::{ChainSource, RandomSource};
use gpu_rt::{Elem, MetalBackend, ScratchPool, metal};
use hrnax_format::HrnaxPack;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::Cx;
use model_inkling2::ckpt::Policy;
use model_inkling2::config::Config;
use model_inkling2::store::SHARED_PREFIX_MIN_TOKENS;
use model_inkling2::toypack::{
    toy_hrnax_v4_config_json, toy_speed_v4_layout, write_toy_hrnax_v4_pack,
};
use model_inkling2::twin::TextConfig;
use model_inkling2::{HrnaxPackSource, Model, ModelOpts};
use ops::Ops;
use serde_json::Value;
use serve::inkling_core::InklingCore;
use serve::seam::{Chooser, Core, CoreError, Keep, Row, Step, Walk, WalkNext, WalkStep};

struct GreedyChooser;

impl Chooser for GreedyChooser {
    fn choose(&self, _pos: u64, _prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        row.argmax()
    }
}

struct BudgetWalk {
    tokens: Vec<u32>,
    budget: usize,
    stop: u32,
}

impl Walk for BudgetWalk {
    fn decided(&mut self, id: u32) -> WalkNext {
        self.tokens.push(id);
        if id == self.stop || self.tokens.len() >= self.budget {
            WalkNext::Stop
        } else {
            WalkNext::Free
        }
    }

    fn remaining_budget(&self) -> u32 {
        self.budget.saturating_sub(self.tokens.len()) as u32
    }
}

fn fresh_hrnax_cx() -> Cx<MetalBackend> {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    Cx::new(ops).with_hrnax(hrnax)
}

fn load_speed_v4_model(kv: Elem) -> (tempfile::TempDir, Model<MetalBackend>) {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_speed_v4_layout();
    write_toy_hrnax_v4_pack(dir.path(), 77, &layout).unwrap();
    let raw = toy_hrnax_v4_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let mut opts = ModelOpts::default_for_pack(&pack);
    opts.kv = kv;
    let model = Model::load(tc, &src, fresh_hrnax_cx(), opts).unwrap();
    model.warm_decode_rows_pipelines().unwrap();
    (dir, model)
}

fn det_tokens(seed: u64, len: usize, vocab: u32) -> Vec<u32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            (((x >> 32) as u32) % (vocab - 2)) + 1
        })
        .collect()
}

fn prefill_prompt(core: &mut InklingCore, slot: usize, prompt: &[u32]) -> usize {
    let reused = core.begin(slot, prompt).unwrap();
    let rest = &prompt[reused..];
    for (i, ch) in rest.chunks(512).enumerate() {
        let is_last = (i + 1) * 512 >= rest.len();
        core.prefill(slot, ch, is_last).unwrap();
    }
    reused
}

fn cold_greedy_reference(
    kv: Elem,
    prompt: &[u32],
    steps: usize,
    ctx: u64,
    policy: Policy,
) -> Vec<u32> {
    let (_dir, model) = load_speed_v4_model(kv);
    let v = model.cfg.unpadded_vocab as u32;
    let mut core = InklingCore::with_policy(model, ctx, 1, v, vec![v - 1], policy).unwrap();
    let reused = prefill_prompt(&mut core, 0, prompt);
    assert_eq!(reused, 0);
    let chooser = GreedyChooser;
    let mut out = Vec::with_capacity(steps);
    for pos in 0..steps {
        let run = core
            .decode(
                0,
                Step::Choose {
                    chooser: &chooser,
                    prior: &out,
                    pos: pos as u64,
                },
            )
            .unwrap();
        out.extend(run);
    }
    core.end(0, Keep::Nothing).unwrap();
    out
}

#[test]
fn inkling_core_cross_slot_fork_shares_prefix_and_w4_lossless_c4_and_c8() {
    let ctx = 1024u64;
    let prefix_len = 512usize;
    let policy = Policy {
        grid: prefix_len as u32,
        keep: 4,
    };

    for kv in [Elem::F16, Elem::U8] {
        for &c_slots in &[4usize, 8] {
            let (_dir, model) = load_speed_v4_model(kv);
            let vocab = model.cfg.unpadded_vocab as u32;
            let stop_id = vocab - 1;
            let sources: Vec<Box<dyn ChainSource>> = (0..c_slots)
                .map(|i| {
                    Box::new(RandomSource::new(900 + i as u64, vocab - 2, 7))
                        as Box<dyn ChainSource>
                })
                .collect();
            let mut core = InklingCore::with_chain_sources(
                model,
                ctx,
                c_slots,
                vocab,
                vec![stop_id],
                policy,
                sources,
            )
            .unwrap()
            .with_always_draft()
            .with_shared_prefix_min(prefix_len as u32);

            let prefix = det_tokens(0xFACE_0001, prefix_len, vocab);
            let mut prompts = Vec::with_capacity(c_slots);
            for s in 0..c_slots {
                let mut p = prefix.clone();
                p.extend(det_tokens(
                    0xCAFE_1000u64.wrapping_add((s as u64 + 1) * 0x9E37_79B9),
                    13 + s * 3,
                    vocab,
                ));
                prompts.push(p);
            }

            // Slot 0 cold prefill -> saves checkpoint at `prefix_len`, ends with Keep::Prefix.
            let r0 = prefill_prompt(&mut core, 0, &prompts[0]);
            assert_eq!(r0, 0);
            assert_eq!(core.slot_shared_prefix(0), None);
            core.end(0, Keep::Prefix).unwrap();

            // Slots 1..C fork from Slot 0 at `prefix_len`, promoting `[0..prefix_len)` into one SharedPrefix.
            // Then Slot 0 re-begins its prompt (reusing `[0..prefix_len)` in-place!) so all C slots are active.
            for (s, prompt_s) in prompts.iter().enumerate().take(c_slots).skip(1) {
                let rs = prefill_prompt(&mut core, s, prompt_s);
                assert_eq!(rs, prefix_len);
            }
            let r0_warm = prefill_prompt(&mut core, 0, &prompts[0]);
            assert_eq!(r0_warm, prefix_len);

            // All C slots must share the exact same `shared_id` and `live_shared_prefixes() == 1`.
            let sp0 = core
                .slot_shared_prefix(0)
                .expect("slot 0 attached to SharedPrefix");
            assert_eq!(sp0.1, prefix_len as u32);
            for s in 1..c_slots {
                assert_eq!(
                    core.slot_shared_prefix(s),
                    Some(sp0),
                    "slot {s} must share exact same SharedPrefix id as slot 0 (kv={kv:?}, C={c_slots})"
                );
            }
            assert_eq!(core.live_shared_prefixes(), 1);
            assert!(core.live_shared_prefix_bytes() > 0);

            // Run batched speculative `decode_walk_batch` across all C slots and check W4 lossless identity!
            let want_steps = 12usize;
            let chooser = GreedyChooser;
            let mut walks: Vec<BudgetWalk> = (0..c_slots)
                .map(|_| BudgetWalk {
                    tokens: Vec::new(),
                    budget: want_steps,
                    stop: stop_id,
                })
                .collect();
            let mut priors: Vec<Vec<u32>> = vec![Vec::new(); c_slots];

            while walks.iter().any(|w| w.tokens.len() < want_steps) {
                let active: Vec<usize> = (0..c_slots)
                    .filter(|&s| walks[s].tokens.len() < want_steps)
                    .collect();
                for &s in &active {
                    priors[s] = walks[s].tokens.clone();
                }
                let mut walk_ptrs: Vec<(usize, WalkStep<'_>)> = Vec::with_capacity(active.len());
                // Split mutable borrows cleanly via `split_at_mut` chain.
                let mut rem = &mut walks[..];
                let mut offset = 0usize;
                for &s in &active {
                    let skip = s - offset;
                    let (_, rest) = rem.split_at_mut(skip);
                    let (cur, next_rem) = rest.split_first_mut().unwrap();
                    rem = next_rem;
                    offset = s + 1;
                    walk_ptrs.push((
                        s,
                        WalkStep {
                            chooser: &chooser,
                            prior: &priors[s],
                            pos: priors[s].len() as u64,
                            draft: true,
                            walk: cur,
                        },
                    ));
                }
                let outcomes = core.decode_walk_batch(walk_ptrs);
                for (res_idx, res) in outcomes.into_iter().enumerate() {
                    let s = active[res_idx];
                    let out = res.unwrap();
                    assert!(!out.run.is_empty(), "slot {s} must advance");
                }
            }

            for s in 0..c_slots {
                core.end(s, Keep::Nothing).unwrap();
                let ref_toks =
                    cold_greedy_reference(kv, &prompts[s], walks[s].tokens.len(), ctx, policy);
                assert_eq!(
                    walks[s].tokens, ref_toks,
                    "W4 lossless identity failed on shared-prefix slot {s} (kv={kv:?}, C={c_slots})"
                );
            }

            // Clearing/wiping all slots releases the SharedPrefix completely.
            assert_eq!(core.live_shared_prefixes(), 0);
            assert_eq!(core.live_shared_prefix_bytes(), 0);
            for s in 0..c_slots {
                assert_eq!(core.slot_shared_prefix(s), None);
            }
        }
    }
}

#[test]
fn inkling_core_shared_prefix_threshold_4096_and_budget_fallback() {
    let (_dir, model) = load_speed_v4_model(Elem::F16);
    let vocab = model.cfg.unpadded_vocab as u32;
    let ctx = 4352u64;
    let policy = Policy {
        grid: 4096,
        keep: 4,
    };
    let mut core = InklingCore::with_policy(model, ctx, 3, vocab, vec![vocab - 1], policy).unwrap();
    assert_eq!(core.shared_prefix_min(), SHARED_PREFIX_MIN_TOKENS);

    // 1. Fork below default threshold (4096) falls back cleanly to copy_prefix_from (no SharedPrefix).
    let short_prompt = det_tokens(0x1111, 200, vocab);
    assert_eq!(prefill_prompt(&mut core, 0, &short_prompt), 0);
    core.end(0, Keep::Prefix).unwrap();
    let mut short_p2 = short_prompt[..199].to_vec();
    short_p2.push(((short_prompt[199] + 1) % (vocab - 2)) + 1);
    let _ = prefill_prompt(&mut core, 1, &short_p2);
    assert_eq!(core.slot_shared_prefix(1), None);
    core.end(0, Keep::Nothing).unwrap();
    core.end(1, Keep::Nothing).unwrap();

    // 2. Fork at `4096 >= SHARED_PREFIX_MIN_TOKENS` promotes `[0..4096)` into one SharedPrefix!
    let long_prefix = det_tokens(0x2222, 4120, vocab);
    assert_eq!(prefill_prompt(&mut core, 0, &long_prefix), 0);
    core.end(0, Keep::Prefix).unwrap();

    let mut forked_prompt = long_prefix[..4096].to_vec();
    forked_prompt.extend(det_tokens(0x3333, 24, vocab));
    let reused = prefill_prompt(&mut core, 1, &forked_prompt);
    assert_eq!(reused, 4096);
    let sp1 = core.slot_shared_prefix(1).expect("promoted at 4096");
    assert_eq!(sp1.1, 4096);
    assert_eq!(core.slot_shared_prefix(0), Some(sp1));
    assert_eq!(core.live_shared_prefixes(), 1);

    // 3. Budget cap exhaustion (`max_bytes = 1`) falls back cleanly to `copy_prefix_from` on a fresh prefix.
    core.end(0, Keep::Nothing).unwrap();
    core.end(1, Keep::Nothing).unwrap();
    assert_eq!(core.live_shared_prefixes(), 0);

    core = core.with_shared_prefix_max_bytes(Some(1));
    assert_eq!(prefill_prompt(&mut core, 0, &long_prefix), 0);
    core.end(0, Keep::Prefix).unwrap();
    let reused_capped = prefill_prompt(&mut core, 2, &forked_prompt);
    assert_eq!(reused_capped, 4096);
    assert_eq!(core.slot_shared_prefix(2), None);
    assert_eq!(core.live_shared_prefixes(), 0);

    core.end(0, Keep::Nothing).unwrap();
    core.end(2, Keep::Nothing).unwrap();
}
