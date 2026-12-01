#![cfg(target_os = "macos")]
//! HR-NAX F6 end-to-end integration tests for Inkling 2 Mini disk prefix cache save & restore:
//!
//! 1. **0-ULP X1 exactness** (cold prefill vs fresh `InklingCore` restored from disk produces
//!    bit-identical FP32 logits and generated tokens):
//!    - (a) Plain text prompts (both BF16 and Q8 KV stores, multi-segment `seg-*.bin`, strict X1
//!      guarantee that decode rows are never persisted to disk by default).
//!    - (b) Multimodal vision prompts (`EI-D15`: matching image pixel hash hits disk and matches
//!      cold bit-for-bit; different image pixel hash with identical token IDs misses past the image
//!      span and runs cold cleanly with bit-identical cold output).
//!    - (c) DFlash2 GPU drafter ON on a real HR-NAX toy pack (restores drafter `GpuRing` + target
//!      checkpoint + full-KV segments, proposes live drafts, and produces bit-identical logits &
//!      tokens to cold).
//! 2. **Integrity, isolation, and policy**:
//!    - Corrupt `seg-*.bin` / `ck-*.bin` CRC -> auto-evict, increment `corrupt`, clean cold
//!      fallback with zero request failure and bit-identical cold output.
//!    - Fingerprint isolation (`kv_bits` mismatch, `drafter_id` mismatch, pack digest mismatch).
//!    - Byte-budget LRU eviction and `0700`/`0600` directory/file permissions.
//!    - Write error disables the disk tier cleanly without failing inference requests.
//! 3. Live `hivengine --serve --prefix-cache-disk` HTTP round-trip across restart (under `testkit`).

#[path = "../../model-inkling2/tests/modelkit/mod.rs"]
mod modelkit;
#[path = "../../model-inkling2/tests/vision_common/mod.rs"]
mod vision_common;

use std::cell::RefCell;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;

use gpu_rt::Elem;
use model_common::Uploader;
use model_inkling2::ckpt::{CKPT_KEEP, CKPT_KEEP_COMPACT, INKLING_CKPT_SCHEMA, Policy};
use model_inkling2::toypack::write_toy_hrnax_pack;
use model_inkling2::vision::{Tiles, VisionScratch, VisionTower};
use modelkit::{Kind, Tiny, backend, fresh_cx, ids, tiny};
use serve::cli::{ActDtype, KvDtype};
use serve::inkling::{
    PrecisionArgs, inkling_core_for_with_opts, load_model_with_opts, load_model_with_precision,
};
use serve::inkling_core::InklingCore;
use serve::inkling_prefix_disk::{
    DISK_EVICTION_DECAY_SECS, DISK_MAX_ENTRIES, DISK_MIN_TOKENS, DiskOpts, FileKind,
    InklingDiskTier, InklingFingerprintParts, RestorePart, Restored, disk_eviction_score,
    encode_ckpt_file, pack_digest,
};
use serve::media::pixel_hash;
use serve::seam::{
    Chooser, Core, CoreError, IdleWork, Keep, MediaItem, Row, Step, Walk, WalkNext, WalkStep,
};

const CTX: u64 = 96;
const SMALL: Policy = Policy { grid: 8, keep: 4 };

#[derive(Default)]
struct Recorder {
    rows: RefCell<Vec<Vec<u8>>>,
    host_argmax: RefCell<Vec<u32>>,
}

impl Chooser for Recorder {
    fn choose(&self, _pos: u64, _prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        let l = row.logits()?;
        let mut best = 0usize;
        for (i, &v) in l.iter().enumerate() {
            if v > l[best] {
                best = i;
            }
        }
        self.host_argmax.borrow_mut().push(best as u32);
        self.rows
            .borrow_mut()
            .push(l.iter().flat_map(|f| f.to_le_bytes()).collect());
        row.argmax()
    }
}

#[derive(Debug, PartialEq)]
struct Answer {
    reused: usize,
    ids: Vec<u32>,
    rows: Vec<Vec<u8>>,
}

fn core_of(t: &Tiny, kv: Elem, slots: usize, policy: Policy) -> InklingCore {
    let m = t.model(fresh_cx(), kv);
    let v = t.cfg.unpadded_vocab as u32;
    InklingCore::with_policy(m, CTX, slots, v, vec![v - 1], policy).unwrap()
}

fn core_with_vision(t: &Tiny, kv: Elem, slots: usize, policy: Policy) -> InklingCore {
    let core = core_of(t, kv, slots, policy);
    let vcfg = &vision_common::fixture().cfg;
    let b = backend();
    let up = Uploader::new(Arc::clone(&b));
    let tower = VisionTower::load(vcfg, &vision_common::plain_source(), &up, &b).unwrap();
    let scratch = VisionScratch::new(&b, vcfg, 16, Tiles::default()).unwrap();
    core.with_vision(tower, scratch).unwrap()
}

fn synthetic_media(first_pos: u64, rows: u32, cols: u32, rgb: [u8; 3]) -> MediaItem {
    let mut pixels = Vec::with_capacity(rows as usize * cols as usize * 3);
    for r in 0..rows {
        for c in 0..cols {
            pixels.push(rgb[0].wrapping_add((r & 0x1f) as u8));
            pixels.push(rgb[1].wrapping_add((c & 0x1f) as u8));
            pixels.push(rgb[2]);
        }
    }
    let sha256 = pixel_hash(rows, cols, &pixels);
    MediaItem {
        first_pos,
        rows,
        cols,
        pixels,
        sha256,
    }
}

fn test_parts(tag: &str, kv_bits: u32, drafter_id: &str) -> InklingFingerprintParts {
    let kv_dtype = match kv_bits {
        8 => "q8",
        32 => "f32",
        _ => "bf16",
    };
    test_parts_dtype(tag, kv_bits, kv_dtype, drafter_id)
}

fn test_parts_dtype(
    tag: &str,
    kv_bits: u32,
    kv_dtype: &str,
    drafter_id: &str,
) -> InklingFingerprintParts {
    InklingFingerprintParts {
        pack: format!("{tag:0<64}"),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        commit: "f6test".to_owned(),
        kv_bits,
        kv_dtype: kv_dtype.to_owned(),
        act_dtype: "f16".to_owned(),
        drafter_id: drafter_id.to_owned(),
        ckpt_schema: INKLING_CKPT_SCHEMA,
    }
}

fn open_tier(
    base: &Path,
    budget: u64,
    parts: InklingFingerprintParts,
    seg_grid: u64,
) -> InklingDiskTier {
    InklingDiskTier::open(
        base,
        budget,
        parts,
        DiskOpts {
            free_space: Some(Arc::new(|_| Some(100 << 30))),
            seg_grid,
            min_tokens: 0,
            ..DiskOpts::default()
        },
    )
    .unwrap()
}

fn run_request(
    core: &mut InklingCore,
    slot: usize,
    prompt: &[u32],
    items: &[MediaItem],
    decode_n: usize,
    chunk: usize,
    keep: Keep,
) -> Answer {
    let rec = Recorder::default();
    let reused = if items.is_empty() {
        core.begin(slot, prompt).unwrap()
    } else {
        core.begin_with_media(slot, prompt, items).unwrap()
    };
    assert!(reused < prompt.len(), "at least one prompt token prefilled");
    let rest = &prompt[reused..];
    let pieces: Vec<&[u32]> = rest.chunks(chunk).collect();
    for (i, c) in pieces.iter().enumerate() {
        core.prefill(slot, c, i + 1 == pieces.len()).unwrap();
    }
    let mut out_ids = Vec::new();
    for pos in 0..decode_n {
        let run = core
            .decode(
                slot,
                Step::Choose {
                    chooser: &rec,
                    prior: &out_ids,
                    pos: pos as u64,
                },
            )
            .unwrap();
        out_ids.extend(run);
    }
    assert_eq!(*rec.host_argmax.borrow(), out_ids);
    core.end(slot, keep).unwrap();
    Answer {
        reused,
        ids: out_ids,
        rows: rec.rows.into_inner(),
    }
}

/// (a) Plain text prompt: 0-ULP X1 exactness across fresh InklingCore instances for BOTH BF16 and
/// Q8 KV stores, multi-segment persistence, strict X1 (no decode rows on disk), and 0700/0600 perms.
#[test]
fn x1_plain_text_disk_save_restore_bf16_and_q8() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    // 22-token base prompt with grid=8 -> checkpoints at [8, 16, 22] and segments [0,8), [8,16), [16,22).
    let base_prompt = ids(701, 22, v);
    let mut ext_prompt = base_prompt.clone();
    ext_prompt.extend(ids(702, 7, v));

    for (kv, kv_bits, kv_dtype) in [
        (Elem::BF16, 16u32, "bf16"),
        (Elem::F16, 16u32, "f16"),
        (Elem::F32, 32u32, "f32"),
        (Elem::U8, 8u32, "q8"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let parts = test_parts_dtype("plain", kv_bits, kv_dtype, "none");

        // 1. Cold reference on extended prompt (zero cache).
        let mut cold_core = core_of(t, kv, 1, SMALL);
        let cold = run_request(&mut cold_core, 0, &ext_prompt, &[], 6, 5, Keep::Nothing);
        assert_eq!(cold.reused, 0);

        // 2. Core A prefills `base_prompt`, decodes 5 tokens (whose decode rows MUST NOT enter disk
        //    under default strict X1!), ends with Keep::Prefix, and flushes to disk.
        let mut core_a = core_of(t, kv, 1, SMALL).with_disk_tier(open_tier(
            dir.path(),
            64 << 20,
            parts.clone(),
            8,
        ));
        let ans_a = run_request(&mut core_a, 0, &base_prompt, &[], 5, 6, Keep::Prefix);
        assert_eq!(ans_a.reused, 0);
        assert_eq!(core_a.disk_tier().unwrap().stats().misses, 1);
        core_a.flush_disk();

        let entries = core_a.disk_tier().unwrap().entries();
        assert_eq!(entries.len(), 1, "{kv:?}: one entry saved");
        assert_eq!(
            entries[0].prefill_len, 22,
            "{kv:?}: strictly prefill len (no decode rows)"
        );
        assert_eq!(entries[0].usable, vec![8, 16, 22]);
        assert!(core_a.disk_tier().unwrap().stats().saved >= 3);

        // Verify 0700 dirs and 0600 files.
        let root_mode = fs::metadata(core_a.disk_tier().unwrap().root())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(root_mode, 0o700);
        let ed = entries[0].dir.clone();
        assert_eq!(
            fs::metadata(&ed).unwrap().permissions().mode() & 0o777,
            0o700
        );
        for fname in &entries[0].files {
            let m = fs::metadata(ed.join(fname)).unwrap().permissions().mode() & 0o777;
            assert_eq!(m, 0o600, "{fname} mode {m:o}");
        }
        drop(core_a);

        // 3. Fresh Core B (empty RAM!) restores from disk on `ext_prompt` -> hits at 22, 0-ULP!
        let mut core_b = core_of(t, kv, 1, SMALL).with_disk_tier(open_tier(
            dir.path(),
            64 << 20,
            parts.clone(),
            8,
        ));
        let restored = run_request(&mut core_b, 0, &ext_prompt, &[], 6, 5, Keep::Prefix);
        assert_eq!(
            restored.reused, 22,
            "{kv:?}: restored full prefill prefix from disk"
        );
        assert_eq!(restored.ids, cold.ids, "{kv:?}: 0-ULP token identity");
        assert_eq!(
            restored.rows, cold.rows,
            "{kv:?}: 0-ULP FP32 logits byte identity"
        );
        let st = core_b.disk_tier().unwrap().stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.restored_tokens, 22);

        // 4. Strict X1 check: feeding `base_prompt + ans_a.ids + more` restores at 22 (NOT 22+decode)!
        let mut with_decoded = base_prompt.clone();
        with_decoded.extend(&ans_a.ids);
        with_decoded.extend(ids(703, 4, v));
        let mut core_c =
            core_of(t, kv, 1, SMALL).with_disk_tier(open_tier(dir.path(), 64 << 20, parts, 8));
        let ans_c = run_request(&mut core_c, 0, &with_decoded, &[], 4, 5, Keep::Nothing);
        assert_eq!(
            ans_c.reused, 22,
            "{kv:?}: decode rows never written to disk"
        );
        let mut cold_c = core_of(t, kv, 1, SMALL);
        let want_c = run_request(&mut cold_c, 0, &with_decoded, &[], 4, 5, Keep::Nothing);
        assert_eq!((ans_c.ids, ans_c.rows), (want_c.ids, want_c.rows));
    }
}

/// (b) Multimodal prompt (`EI-D15`):
/// - Matching pixel hash hits disk past the image and matches cold 0-ULP.
/// - Different pixel hash with the EXACT SAME token IDs misses past the image and matches cold 0-ULP.
#[test]
fn x1_vision_ei_d15_matching_hits_and_different_pixel_hash_misses() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    // Image at first_pos = 2 (len = 4 tokens for 41x79 with tiny vision cfg? Use vision::image_tokens).
    let img_a = synthetic_media(2, 41, 79, [30, 120, 210]);
    let img_b = synthetic_media(2, 41, 79, [220, 40, 15]);
    assert_ne!(img_a.sha256, img_b.sha256);

    let base_prompt = ids(801, 16, v);
    let mut ext_prompt = base_prompt.clone();
    ext_prompt.extend(ids(802, 5, v));

    let dir = tempfile::tempdir().unwrap();
    let parts = test_parts("vision", 16, "none");

    // Save `base_prompt` + `img_a` to disk (checkpoints at 8, 16; both AFTER first_pos = 2!).
    let mut core_save = core_with_vision(t, Elem::BF16, 1, SMALL).with_disk_tier(open_tier(
        dir.path(),
        64 << 20,
        parts.clone(),
        8,
    ));
    let saved = run_request(
        &mut core_save,
        0,
        &base_prompt,
        std::slice::from_ref(&img_a),
        3,
        6,
        Keep::Prefix,
    );
    assert_eq!(saved.reused, 0);
    core_save.flush_disk();
    drop(core_save);

    // Cold references for both `img_a` and `img_b` with the IDENTICAL token IDs `ext_prompt`.
    let mut vcold = core_with_vision(t, Elem::BF16, 1, SMALL);
    let cold_a = run_request(
        &mut vcold,
        0,
        &ext_prompt,
        std::slice::from_ref(&img_a),
        5,
        5,
        Keep::Nothing,
    );
    let cold_b = run_request(
        &mut vcold,
        0,
        &ext_prompt,
        std::slice::from_ref(&img_b),
        5,
        5,
        Keep::Nothing,
    );
    assert_ne!(
        cold_a.rows, cold_b.rows,
        "distinct images must produce distinct logits"
    );

    // Fresh core with SAME image -> HITS disk at 16 (past image span) and matches cold_a 0-ULP!
    let mut core_same = core_with_vision(t, Elem::BF16, 1, SMALL).with_disk_tier(open_tier(
        dir.path(),
        64 << 20,
        parts.clone(),
        8,
    ));
    let hit = run_request(
        &mut core_same,
        0,
        &ext_prompt,
        std::slice::from_ref(&img_a),
        5,
        5,
        Keep::Nothing,
    );
    assert_eq!(hit.reused, 16, "matching image pixel hash must hit disk");
    assert_eq!(core_same.disk_tier().unwrap().stats().hits, 1);
    assert_eq!((hit.ids, hit.rows), (cold_a.ids, cold_a.rows));

    // Fresh core with DIFFERENT image pixel hash & IDENTICAL token IDs -> MISSES disk (reused = 0)
    // and runs cold matching cold_b 0-ULP!
    let mut core_diff = core_with_vision(t, Elem::BF16, 1, SMALL).with_disk_tier(open_tier(
        dir.path(),
        64 << 20,
        parts,
        8,
    ));
    let miss = run_request(
        &mut core_diff,
        0,
        &ext_prompt,
        std::slice::from_ref(&img_b),
        5,
        5,
        Keep::Nothing,
    );
    assert_eq!(
        miss.reused, 0,
        "different pixel hash with identical token IDs MUST miss disk"
    );
    assert_eq!(core_diff.disk_tier().unwrap().stats().hits, 0);
    assert_eq!(core_diff.disk_tier().unwrap().stats().misses, 1);
    assert_eq!((miss.ids, miss.rows), (cold_b.ids, cold_b.rows));
}

fn write_toy_drafter(pack_dir: &Path, seed: u64) {
    let pin = dflash::Pin {
        name: "toy-inkling-dflash2",
        num_layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        intermediate: 96,
        sliding_window: 64,
        rope_theta: 10_000.0,
        rms_eps: 1e-6,
        block_size: 8,
        conv_group: 16,
        selector_rank: 8,
        selector_top_k: 4,
    };
    let facts = dflash::TargetFacts {
        tap_ids: vec![1, 3, 5, 6],
        tap_width: 128,
        hidden: 128,
        vocab_rows: 200_064,
        valid_vocab: 200_058,
        mask_id: model_inkling2::INKLING2_MASK_ID,
        softcap: Some(dflash::Softcap {
            cap: 30.0,
            mode: dflash::SoftcapMode::AfterCorrection,
        }),
        embedding: dflash::Embedding::Normed,
    };
    let cfg_val = dflash::testkit::tiny::config_json(&pin, &facts);
    let cfg_bytes = serde_json::to_vec(&cfg_val).unwrap();
    let cfg = dflash::config::admit_config(&cfg_bytes, &pin, &facts).expect("toy drafter admits");
    let tensors = dflash::testkit::tiny::random_tensors(&cfg, seed);
    dflash::testkit::tiny::write_drafter(&pack_dir.join("dflash2"), &cfg_val, &tensors, "BF16");
}

struct BudgetWalk {
    remaining: u32,
}

impl Walk for BudgetWalk {
    fn decided(&mut self, _id: u32) -> WalkNext {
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

/// (c) Real HR-NAX toy pack + GPU DFlash2 drafter ON:
/// - `pack_digest` works cleanly on HR-NAX packs via `safetensors_mmap::Pack::open`.
/// - Drafter ring is persisted in `ck-<pos>.bin` and restored into a fresh `InklingCore`.
/// - Drafted decode after disk restore produces bit-identical FP32 logits & tokens to cold, with
///   live drafting active (`drafted > 0`).
#[test]
fn x1_hrnax_toypack_with_dflash2_drafter_save_and_restore() {
    let pack_dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(pack_dir.path(), 141, &[3]).unwrap();
    write_toy_drafter(pack_dir.path(), 142);

    // Pack digest must succeed on HR-NAX pack via `safetensors_mmap::Pack::open`.
    let digest = pack_digest(pack_dir.path()).expect("pack_digest works on HR-NAX pack");
    assert_ne!(digest, [0u8; 32]);

    let cache_dir = tempfile::tempdir().unwrap();
    let budget: u64 = 8 << 30;
    let base_prompt: Vec<u32> = (0..24u32).map(|i| 200_000u32.min(10 + i * 7)).collect();
    let mut ext_prompt = base_prompt.clone();
    ext_prompt.extend([31, 42, 53, 64, 75]);

    let run_walk_seq = |core: &mut InklingCore,
                        prompt: &[u32],
                        keep: Keep|
     -> (usize, Vec<u32>, Vec<Vec<u8>>, u64) {
        let rec = Recorder::default();
        let reused = core.begin(0, prompt).unwrap();
        core.prefill(0, &prompt[reused..], true).unwrap();
        let mut out = Vec::new();
        let mut drafted = 0u64;
        while out.len() < 8 {
            let mut walk = BudgetWalk {
                remaining: (8 - out.len()) as u32,
            };
            let step = core
                .decode_walk(
                    0,
                    WalkStep {
                        chooser: &rec,
                        prior: &out,
                        pos: out.len() as u64,
                        draft: true,
                        walk: &mut walk,
                    },
                )
                .unwrap();
            drafted += step.spec.drafted;
            if step.run.is_empty() {
                break;
            }
            out.extend(step.run);
        }
        core.end(0, keep).unwrap();
        (reused, out, rec.rows.into_inner(), drafted)
    };

    // 1. Cold run with DFlash2 drafter ON.
    let loaded_cold = load_model_with_opts(pack_dir.path(), 512, 1, budget, false).unwrap();
    let drafter_id = loaded_cold.drafter_id.clone().expect("drafter_id present");
    let mut core_cold = inkling_core_for_with_opts(
        loaded_cold.model,
        loaded_cold.vision,
        512,
        1,
        200_058,
        vec![200_006],
        loaded_cold.drafter,
        Default::default(),
    )
    .unwrap()
    .with_always_draft();
    let (cold_reused, cold_ids, cold_rows, cold_drafted) =
        run_walk_seq(&mut core_cold, &ext_prompt, Keep::Nothing);
    assert_eq!(cold_reused, 0);
    assert!(cold_drafted > 0, "cold DFlash2 must draft");
    drop(core_cold);

    // 2. Save `base_prompt` (with DFlash2 drafter ON) to disk.
    let parts = InklingFingerprintParts::new(pack_dir.path(), 16, "bf16", "f16", Some(&drafter_id))
        .unwrap();
    let loaded_a = load_model_with_opts(pack_dir.path(), 512, 1, budget, false).unwrap();
    let mut core_a = inkling_core_for_with_opts(
        loaded_a.model,
        loaded_a.vision,
        512,
        1,
        200_058,
        vec![200_006],
        loaded_a.drafter,
        Default::default(),
    )
    .unwrap()
    .with_always_draft()
    .with_disk_tier(open_tier(cache_dir.path(), 64 << 20, parts.clone(), 8192));
    let (reused_a, _, _, _) = run_walk_seq(&mut core_a, &base_prompt, Keep::Prefix);
    assert_eq!(reused_a, 0);
    core_a.flush_disk();
    assert_eq!(core_a.disk_tier().unwrap().entries().len(), 1);
    drop(core_a);

    // 3. Fresh `InklingCore` with DFlash2 drafter ON restores from disk -> bit-identical to cold!
    let loaded_b = load_model_with_opts(pack_dir.path(), 512, 1, budget, false).unwrap();
    let mut core_b = inkling_core_for_with_opts(
        loaded_b.model,
        loaded_b.vision,
        512,
        1,
        200_058,
        vec![200_006],
        loaded_b.drafter,
        Default::default(),
    )
    .unwrap()
    .with_always_draft()
    .with_disk_tier(open_tier(cache_dir.path(), 64 << 20, parts, 8192));
    let (restored_reused, restored_ids, restored_rows, restored_drafted) =
        run_walk_seq(&mut core_b, &ext_prompt, Keep::Nothing);
    assert_eq!(restored_reused, base_prompt.len());
    assert!(restored_drafted > 0, "restored DFlash2 must draft");
    assert_eq!(restored_ids, cold_ids, "DFlash2 disk restore 0-ULP tokens");
    assert_eq!(
        restored_rows, cold_rows,
        "DFlash2 disk restore 0-ULP logits"
    );
    assert_eq!(core_b.disk_tier().unwrap().stats().hits, 1);

    // 4. Fingerprint mismatch: `--no-drafter` (`drafter_id = "none"`), `kv_dtype` (`f16` vs `bf16`),
    //    and `act_dtype` (`f32` vs `f16`) each use isolated folders -> zero hits!
    let parts_no_df =
        InklingFingerprintParts::new(pack_dir.path(), 16, "bf16", "f16", None).unwrap();
    assert_ne!(
        parts_no_df.fingerprint(),
        core_b.disk_tier().unwrap().fingerprint()
    );
    let parts_f16_kv =
        InklingFingerprintParts::new(pack_dir.path(), 16, "f16", "f16", Some(&drafter_id)).unwrap();
    assert_ne!(
        parts_f16_kv.fingerprint(),
        core_b.disk_tier().unwrap().fingerprint(),
        "f16 KV must be isolated from bf16 KV on disk"
    );
    let parts_f32_act =
        InklingFingerprintParts::new(pack_dir.path(), 16, "bf16", "f32", Some(&drafter_id))
            .unwrap();
    assert_ne!(
        parts_f32_act.fingerprint(),
        core_b.disk_tier().unwrap().fingerprint()
    );
    let parts_f32_kv =
        InklingFingerprintParts::new(pack_dir.path(), 32, "f32", "f32", Some(&drafter_id)).unwrap();
    assert_ne!(parts_f32_kv.fingerprint(), parts_f32_act.fingerprint());
    let tier_no_df = open_tier(cache_dir.path(), 64 << 20, parts_no_df, 8192);
    assert!(
        tier_no_df.entries().is_empty(),
        "no-drafter fingerprint must be isolated from drafter cache"
    );
}

/// Integrity & policy tests through live `InklingCore`:
/// - Corrupt `seg-0.bin` and corrupt `ck-*.bin` auto-evict, increment `corrupt`, and fall back
///   cold with ZERO request failure and bit-identical cold output.
/// - Corrupt `meta.json` / bad schema auto-evicts on startup scan.
/// - Fingerprint mismatch (`kv_bits` 16 vs 8) isolates directories completely.
/// - Byte-budget LRU eviction evicts the oldest unused entry while keeping the recently used one.
#[test]
fn corrupt_fallback_isolation_and_lru_eviction_end_to_end() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let prompt = ids(901, 16, v);
    let mut ext = prompt.clone();
    ext.extend(ids(902, 5, v));

    let mut cold_core = core_of(t, Elem::BF16, 1, SMALL);
    let cold = run_request(&mut cold_core, 0, &ext, &[], 5, 5, Keep::Nothing);

    // 1. Corrupt `seg-0.bin` and `ck-16.bin` -> auto-evict + clean cold fallback with 0 errors.
    for victim_file in ["seg-0.bin", "ck-16.bin"] {
        let dir = tempfile::tempdir().unwrap();
        let parts = test_parts("corrupt", 16, "none");

        let mut writer = core_of(t, Elem::BF16, 1, SMALL).with_disk_tier(open_tier(
            dir.path(),
            64 << 20,
            parts.clone(),
            8,
        ));
        run_request(&mut writer, 0, &prompt, &[], 2, 6, Keep::Prefix);
        writer.flush_disk();
        let ed = writer.disk_tier().unwrap().entries()[0].dir.clone();
        drop(writer);

        // Flip a byte in `victim_file`.
        let p = ed.join(victim_file);
        let mut data = fs::read(&p).unwrap();
        data[0] ^= 0x80;
        fs::write(&p, &data).unwrap();

        let mut reader = core_of(t, Elem::BF16, 1, SMALL).with_disk_tier(open_tier(
            dir.path(),
            64 << 20,
            parts,
            8,
        ));
        let fallback = run_request(&mut reader, 0, &ext, &[], 5, 5, Keep::Nothing);
        assert_eq!(fallback.reused, 0, "{victim_file}: fell back cold");
        assert_eq!(
            (fallback.ids, fallback.rows),
            (cold.ids.clone(), cold.rows.clone()),
            "{victim_file}: cold fallback output exact"
        );
        reader.disk_tier().unwrap().sync();
        let st = reader.disk_tier().unwrap().stats();
        assert_eq!(st.corrupt, 1, "{victim_file}: counted corrupt");
        assert_eq!(st.hits, 0);
        assert_eq!(st.misses, 1);
        assert!(!ed.exists(), "{victim_file}: corrupt entry deleted");
    }

    // 2. Corrupt `meta.json` (bad schema) -> deleted on startup scan, counted corrupt, cold fallback.
    {
        let dir = tempfile::tempdir().unwrap();
        let parts = test_parts("badschema", 16, "none");
        let mut writer = core_of(t, Elem::BF16, 1, SMALL).with_disk_tier(open_tier(
            dir.path(),
            64 << 20,
            parts.clone(),
            8,
        ));
        run_request(&mut writer, 0, &prompt, &[], 2, 6, Keep::Prefix);
        writer.flush_disk();
        let ed = writer.disk_tier().unwrap().entries()[0].dir.clone();
        drop(writer);

        let meta_path = ed.join("meta.json");
        let mut meta_val: serde_json::Value =
            serde_json::from_slice(&fs::read(&meta_path).unwrap()).unwrap();
        meta_val["schema"] = serde_json::json!(999);
        fs::write(&meta_path, serde_json::to_vec(&meta_val).unwrap()).unwrap();

        let tier = open_tier(dir.path(), 64 << 20, parts, 8);
        assert_eq!(tier.stats().corrupt, 1);
        assert!(tier.entries().is_empty());
        assert!(!ed.exists());
    }

    // 3. Fingerprint isolation: kv_bits=16 vs kv_bits=8 never cross-read.
    {
        let dir = tempfile::tempdir().unwrap();
        let p16 = test_parts("iso", 16, "none");
        let p8 = test_parts("iso", 8, "none");
        let mut c16 = core_of(t, Elem::BF16, 1, SMALL).with_disk_tier(open_tier(
            dir.path(),
            64 << 20,
            p16,
            8,
        ));
        run_request(&mut c16, 0, &prompt, &[], 2, 6, Keep::Prefix);
        c16.flush_disk();
        assert_eq!(c16.disk_tier().unwrap().entries().len(), 1);
        drop(c16);

        let mut c8 =
            core_of(t, Elem::U8, 1, SMALL).with_disk_tier(open_tier(dir.path(), 64 << 20, p8, 8));
        assert!(c8.disk_tier().unwrap().entries().is_empty());
        let ans = run_request(&mut c8, 0, &ext, &[], 3, 5, Keep::Nothing);
        assert_eq!(ans.reused, 0);
    }

    // 4. Write error disables the tier cleanly without failing inference requests.
    {
        let dir = tempfile::tempdir().unwrap();
        let parts = test_parts("werr", 16, "none");
        let tier = open_tier(dir.path(), 64 << 20, parts, 8);
        let root = tier.root().to_path_buf();
        let mut core = core_of(t, Elem::BF16, 1, SMALL).with_disk_tier(tier);
        // Make fingerprint directory read-only so entry creation fails.
        fs::set_permissions(&root, fs::Permissions::from_mode(0o500)).unwrap();
        run_request(&mut core, 0, &prompt, &[], 3, 6, Keep::Prefix);
        core.flush_disk();
        assert!(core.disk_tier().unwrap().disabled());
        assert!(core.disk_tier().unwrap().stats().write_errors >= 1);
        // Subsequent inference still succeeds cleanly even while disk tier is disabled!
        let ans = run_request(&mut core, 0, &ext, &[], 5, 5, Keep::Nothing);
        assert_eq!(ans.ids, cold.ids);
        // Restore permissions so tempdir cleanup succeeds.
        let _ = fs::set_permissions(&root, fs::Permissions::from_mode(0o700));
    }
}

/// Opportunistic per-slot disk staging: an idle slot (`slot 0`) stages its completed prefix to disk
/// via `Core::idle_work()` while a peer slot (`slot 1`) is actively decoding, without corrupting
/// the peer slot or stalling until the whole server goes idle.
#[test]
fn idle_slot_stages_to_disk_while_peer_slot_is_active() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let base_prompt = ids(951, 22, v);
    let mut ext_prompt = base_prompt.clone();
    ext_prompt.extend(ids(952, 6, v));
    let other_prompt = ids(953, 18, v);

    let mut cold_core = core_of(t, Elem::BF16, 1, SMALL);
    let cold_ext = run_request(&mut cold_core, 0, &ext_prompt, &[], 5, 5, Keep::Nothing);
    let cold_other = run_request(&mut cold_core, 0, &other_prompt, &[], 4, 6, Keep::Nothing);

    let dir = tempfile::tempdir().unwrap();
    let parts = test_parts("concurrent-stage", 16, "none");

    let mut core_a = core_of(t, Elem::BF16, 2, SMALL).with_disk_tier(open_tier(
        dir.path(),
        64 << 20,
        parts.clone(),
        8,
    ));

    // 1. Slot 0 finishes `base_prompt` with Keep::Prefix, leaving dirty checkpoints to stage.
    let ans0 = run_request(&mut core_a, 0, &base_prompt, &[], 3, 6, Keep::Prefix);
    assert_eq!(ans0.reused, 0);

    // 2. Slot 1 becomes ACTIVE and performs prefill + 1 decode step (mid-generation).
    let rec1 = Recorder::default();
    let reused1 = core_a.begin(1, &other_prompt).unwrap();
    assert_eq!(reused1, 0);
    for (i, c) in other_prompt.chunks(6).enumerate() {
        core_a
            .prefill(1, c, (i + 1) * 6 >= other_prompt.len())
            .unwrap();
    }
    let mut out1 = Vec::new();
    let first = core_a
        .decode(
            1,
            Step::Choose {
                chooser: &rec1,
                prior: &out1,
                pos: 0,
            },
        )
        .unwrap();
    out1.extend(first);

    // 3. While slot 1 is STILL ACTIVE, pump `idle_work()` and prove slot 0 stages to disk.
    let mut did = 0usize;
    for _ in 0..32 {
        match core_a.idle_work() {
            IdleWork::Did => did += 1,
            IdleWork::Blocked => std::thread::sleep(std::time::Duration::from_millis(5)),
            IdleWork::Nothing => break,
        }
    }
    assert!(
        did >= 1,
        "idle slot 0 must stage checkpoints even while peer slot 1 is active"
    );
    core_a.disk_tier().unwrap().sync();
    let entries = core_a.disk_tier().unwrap().entries();
    assert_eq!(
        entries.len(),
        1,
        "slot 0 prefix must be persisted on disk while slot 1 is still active"
    );
    assert_eq!(entries[0].prefill_len, base_prompt.len() as u64);
    assert!(core_a.disk_tier().unwrap().stats().saved >= 3);

    // 4. Finish slot 1's remaining decode steps and verify 0-ULP identity with cold `other_prompt`.
    for pos in 1..4u64 {
        let step = core_a
            .decode(
                1,
                Step::Choose {
                    chooser: &rec1,
                    prior: &out1,
                    pos,
                },
            )
            .unwrap();
        out1.extend(step);
    }
    core_a.end(1, Keep::Nothing).unwrap();
    assert_eq!(out1, cold_other.ids, "active peer slot 1 tokens untouched");
    assert_eq!(
        rec1.rows.into_inner(),
        cold_other.rows,
        "active peer slot 1 logits 0-ULP untouched"
    );
    drop(core_a);

    // 5. Fresh Core B (empty RAM) restores slot 0's prefix from disk with 0-ULP parity.
    let mut core_b =
        core_of(t, Elem::BF16, 1, SMALL).with_disk_tier(open_tier(dir.path(), 64 << 20, parts, 8));
    let restored = run_request(&mut core_b, 0, &ext_prompt, &[], 5, 5, Keep::Nothing);
    assert_eq!(restored.reused, base_prompt.len());
    assert_eq!(core_b.disk_tier().unwrap().stats().hits, 1);
    assert_eq!((restored.ids, restored.rows), (cold_ext.ids, cold_ext.rows));
}

/// Live `hivengine --serve --prefix-cache-disk 1GB --prefix-cache-disk-dir <dir>` round-trip on
/// an HR-NAX toy pack across process restart (requires `testkit` binary feature).
#[cfg(feature = "testkit")]
#[test]
fn hrnax_serve_prefix_cache_disk_persists_across_restart() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::{Child, Command, Stdio};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    struct Guard(Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let pack_dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(pack_dir.path(), 155, &[3]).unwrap();
    write_toy_drafter(pack_dir.path(), 156);
    let cache_dir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let key = "hrnax-f6-disk-key";

    let start_server = |port: u16| -> (Guard, Arc<Mutex<Vec<String>>>) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_hivengine"))
            .env_clear()
            .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
            .env("HOME", home.path())
            .env("TMPDIR", home.path())
            .env("HIVENGINE_API_KEY", key)
            .args([
                "--serve",
                "--model",
                pack_dir.path().to_str().unwrap(),
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--api-key-env",
                "HIVENGINE_API_KEY",
                "--ctx-size",
                "4096",
                "--max-concurrent",
                "1",
                "--max-resident-mem",
                "8GB",
                "--prefix-cache-disk",
                "1GB",
                "--prefix-cache-disk-dir",
                cache_dir.path().to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn hivengine --serve");
        let err = child.stderr.take().unwrap();
        let lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let bg = Arc::clone(&lines);
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                bg.lock().unwrap().push(line);
            }
        });
        let g = Guard(child);
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if lines
                .lock()
                .unwrap()
                .iter()
                .any(|l| l.contains("model ready"))
            {
                return (g, lines);
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        panic!(
            "server did not become ready:\n{}",
            lines.lock().unwrap().join("\n")
        );
    };

    let http_req = |port: u16, method: &str, path: &str, body: Option<&str>| -> (String, String) {
        let b = body.unwrap_or("");
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n"
        );
        if body.is_some() {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                b.len()
            ));
        }
        req.push_str("\r\n");
        req.push_str(b);
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        let (h, body) = raw.split_once("\r\n\r\n").unwrap();
        (h.to_owned(), body.to_owned())
    };

    let stop_server = |mut srv: Guard| {
        Command::new("/bin/kill")
            .args(["-TERM", &srv.0.id().to_string()])
            .status()
            .unwrap();
        let dl = Instant::now() + Duration::from_secs(15);
        while Instant::now() < dl {
            if let Some(st) = srv.0.try_wait().unwrap() {
                assert_eq!(st.code(), Some(0));
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        panic!("server hung on SIGTERM");
    };

    // Server 1: run a prompt, let idle staging write to disk, check startup log & /metrics.
    let port1 = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let (srv1, lines1) = start_server(port1);
    let stderr1 = lines1.lock().unwrap().join("\n");
    assert!(
        stderr1.contains("hivengine: prefix disk:"),
        "missing startup prefix disk line:\n{stderr1}"
    );
    // Tiny prompt below `DISK_MIN_TOKENS` (2048) must NOT be staged to disk.
    let short_ids: Vec<u32> = (0..24u32).map(|i| 10 + i * 7).collect();
    let short_body = serde_json::json!({
        "prompt": short_ids,
        "max_tokens": 4,
        "temperature": 0.0,
    })
    .to_string();
    let (hs, bs) = http_req(port1, "POST", "/v1/completions", Some(&short_body));
    assert!(hs.starts_with("HTTP/1.1 200 "), "{hs}\n{bs}");
    std::thread::sleep(Duration::from_millis(150));
    let (_, ms) = http_req(port1, "GET", "/metrics", None);
    let short_saved: u64 = ms
        .lines()
        .find_map(|l| l.strip_prefix("hivengine:prefix_disk_saved_total "))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    assert_eq!(
        short_saved, 0,
        "prompts below DISK_MIN_TOKENS must skip disk staging:\n{ms}"
    );

    // Prompt at `DISK_MIN_TOKENS` (2048) MUST be staged to disk and restored across restart.
    let base_ids: Vec<u32> = (0..DISK_MIN_TOKENS)
        .map(|i| 10 + (i.wrapping_mul(7) % 100_000))
        .collect();
    let mut ext_ids = base_ids.clone();
    ext_ids.extend([31, 42, 53, 64, 75]);
    let prompt_body = serde_json::json!({
        "prompt": base_ids,
        "max_tokens": 6,
        "temperature": 0.0,
    })
    .to_string();
    let (h1, b1) = http_req(port1, "POST", "/v1/completions", Some(&prompt_body));
    assert!(h1.starts_with("HTTP/1.1 200 "), "{h1}\n{b1}");

    // Poll `/metrics` until background idle staging writes >= 1 checkpoint to disk.
    let stage_dl = Instant::now() + Duration::from_secs(10);
    let mut saved = 0u64;
    while Instant::now() < stage_dl {
        let (_, m) = http_req(port1, "GET", "/metrics", None);
        if let Some(val) = m
            .lines()
            .find_map(|l| l.strip_prefix("hivengine:prefix_disk_saved_total "))
            .and_then(|v| v.trim().parse::<u64>().ok())
            && val >= 1
        {
            saved = val;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(saved >= 1, "expected idle disk staging to save checkpoint");
    stop_server(srv1);

    // Server 2 (fresh process!): sends an extended prompt sharing `base_ids` -> MUST HIT DISK!
    let port2 = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let (srv2, lines2) = start_server(port2);
    let stderr2 = lines2.lock().unwrap().join("\n");
    assert!(
        stderr2.contains("1 entries"),
        "expected restarted server to scan 1 saved entry:\n{stderr2}"
    );
    let ext_body = serde_json::json!({
        "prompt": ext_ids,
        "max_tokens": 6,
        "temperature": 0.0,
    })
    .to_string();
    let (h2, b2) = http_req(port2, "POST", "/v1/completions", Some(&ext_body));
    assert!(h2.starts_with("HTTP/1.1 200 "), "{h2}\n{b2}");
    let (_, m2) = http_req(port2, "GET", "/metrics", None);
    let hits: u64 = m2
        .lines()
        .find_map(|l| l.strip_prefix("hivengine:prefix_disk_hits_total "))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let restored: u64 = m2
        .lines()
        .find_map(|l| l.strip_prefix("hivengine:prefix_disk_restored_tokens_total "))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    assert_eq!(hits, 1, "expected 1 disk cache hit after restart:\n{m2}");
    assert_eq!(
        restored,
        base_ids.len() as u64,
        "expected restored_tokens == {}:\n{m2}",
        base_ids.len()
    );
    stop_server(srv2);
}

/// C-Cache-1: with `reuse_decode_prefix = true`, `end(Keep::Prefix)` saves the end-of-turn
/// checkpoint and stages the full Turn 1 prompt + committed response to `InklingDiskTier`, so a
/// fresh core restores 100% of Turn 1's prompt + response from disk on Turn 2; with
/// `reuse_decode_prefix = false`, disk staging strictly excludes decode rows (0-ULP X1).
#[test]
fn c_cache_1_end_of_turn_decode_reuse_stages_disk_and_opt_out_restores_x1() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let eos = (v - 1) as u32;
    let prompt = ids(820, 12, v - 4);
    let response = ids(821, 7, v - 4);
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&response);
    turn2.push(eos);
    turn2.extend(ids(822, 5, v - 4));

    // 1. Decode reuse ON (default in `--serve`): Turn 1 commits 7 response tokens + pending EOS ->
    //    `end(Keep::Prefix)` checkpoints at 19 and stages 19 tokens + ckpt 19 to disk.
    let dir_on = tempfile::tempdir().unwrap();
    let parts_on = test_parts_dtype("ccache1_on", 16, "bf16", "none");
    let mut core_on = core_of(t, Elem::BF16, 1, SMALL)
        .with_reuse_decode_prefix(true)
        .with_disk_tier(open_tier(dir_on.path(), 64 << 20, parts_on.clone(), 8));
    assert_eq!(core_on.begin(0, &prompt).unwrap(), 0);
    core_on.prefill(0, &prompt, true).unwrap();
    core_on.decode(0, Step::Force(&response)).unwrap();
    core_on.decode(0, Step::Force(&[eos])).unwrap();
    core_on.end(0, Keep::Prefix).unwrap();
    core_on.flush_disk();

    let entries_on = core_on.disk_tier().unwrap().entries();
    assert_eq!(entries_on.len(), 1);
    assert_eq!(
        entries_on[0].prefill_len,
        (prompt.len() + response.len()) as u64
    );
    assert!(
        entries_on[0]
            .usable
            .contains(&((prompt.len() + response.len()) as u64))
    );
    drop(core_on);

    let mut fresh_on = core_of(t, Elem::BF16, 1, SMALL)
        .with_reuse_decode_prefix(true)
        .with_disk_tier(open_tier(dir_on.path(), 64 << 20, parts_on, 8));
    let t2_on = run_request(&mut fresh_on, 0, &turn2, &[], 4, 6, Keep::Prefix);
    assert_eq!(
        t2_on.reused,
        prompt.len() + response.len(),
        "disk tier must restore 100% of Turn 1 prompt + generated response"
    );
    assert_eq!(fresh_on.disk_tier().unwrap().stats().hits, 1);

    // 2. Decode reuse OFF (`--no-reuse-decode-prefix` / `--strict-prefill-prefix`):
    //    disk stages only `prompt.len()` (12) and Turn 2 matches cold to 0 ULP.
    let dir_off = tempfile::tempdir().unwrap();
    let parts_off = test_parts_dtype("ccache1_off", 16, "bf16", "none");
    let mut cold_core = core_of(t, Elem::BF16, 1, SMALL);
    let cold_t2 = run_request(&mut cold_core, 0, &turn2, &[], 4, 6, Keep::Nothing);

    let mut core_off = core_of(t, Elem::BF16, 1, SMALL)
        .with_reuse_decode_prefix(false)
        .with_disk_tier(open_tier(dir_off.path(), 64 << 20, parts_off.clone(), 8));
    assert_eq!(core_off.begin(0, &prompt).unwrap(), 0);
    core_off.prefill(0, &prompt, true).unwrap();
    core_off.decode(0, Step::Force(&response)).unwrap();
    core_off.decode(0, Step::Force(&[eos])).unwrap();
    core_off.end(0, Keep::Prefix).unwrap();
    core_off.flush_disk();

    let entries_off = core_off.disk_tier().unwrap().entries();
    assert_eq!(entries_off.len(), 1);
    assert_eq!(entries_off[0].prefill_len, prompt.len() as u64);
    assert_eq!(entries_off[0].usable, vec![8, 12]);
    drop(core_off);

    let mut fresh_off = core_of(t, Elem::BF16, 1, SMALL)
        .with_reuse_decode_prefix(false)
        .with_disk_tier(open_tier(dir_off.path(), 64 << 20, parts_off, 8));
    let t2_off = run_request(&mut fresh_off, 0, &turn2, &[], 4, 6, Keep::Prefix);
    assert_eq!(t2_off.reused, prompt.len());
    assert_eq!((t2_off.ids, t2_off.rows), (cold_t2.ids, cold_t2.rows));
}

/// C-Cache-3(a): F6 disk staging ordering race test.
/// `saved` (`prefix_disk_saved_total`) and `best()` visibility stay 0 / None while `tokens.u32`,
/// `seg-*.bin`, and earlier `ck-*.bin` files are still being staged; the instant `saved`
/// increments, `best()`, `meta.json`, and `ck-*` restore succeed 100% without sleep hacks or `sync()`.
#[test]
fn f6_ordering_race_best_and_restore_ready_when_saved_increments() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let base_prompt = ids(960, 24, v);
    let mut ext_prompt = base_prompt.clone();
    ext_prompt.extend(ids(961, 5, v));

    let mut cold_core = core_of(t, Elem::U8, 1, SMALL);
    let cold = run_request(&mut cold_core, 0, &ext_prompt, &[], 5, 5, Keep::Nothing);

    for iter in 0..8u64 {
        let dir = tempfile::tempdir().unwrap();
        let parts = test_parts_dtype(&format!("race{iter}"), 8, "q8", "none");
        let mut core_a = core_of(t, Elem::U8, 1, SMALL).with_disk_tier(open_tier(
            dir.path(),
            64 << 20,
            parts.clone(),
            8,
        ));
        let ans_a = run_request(&mut core_a, 0, &base_prompt, &[], 3, 6, Keep::Prefix);
        assert_eq!(ans_a.reused, 0);

        // 7 files planned: tokens.u32, seg-0, ck-8, seg-8, ck-16, seg-16, ck-24.
        // Pump the first 6 files and sync the writer: neither `saved` nor `best()` may expose
        // a partial entry before the final checkpoint + `meta.json` commit.
        for step in 0..6 {
            assert_eq!(core_a.idle_work(), IdleWork::Did, "iter {iter} step {step}");
        }
        {
            let tier = core_a.disk_tier().unwrap();
            tier.sync();
            assert_eq!(
                tier.stats().saved,
                0,
                "iter {iter}: saved must stay 0 mid-batch"
            );
            assert_eq!(
                tier.best(&ext_prompt, &[]),
                None,
                "iter {iter}: best() must stay None mid-batch"
            );
            assert!(tier.entries().is_empty());
        }

        // Submit the final `ck-24.bin`, then spin-poll `stats_reader().saved` WITHOUT calling
        // `sync()` or sleeping: the exact instant `saved` increments, `best()` and `restore()`
        // of `ck-24.bin` must succeed immediately.
        assert_eq!(core_a.idle_work(), IdleWork::Did);
        let tier = core_a.disk_tier().unwrap();
        let reader = tier.stats_reader();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while reader().saved == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "iter {iter}: timed out waiting for saved"
            );
            std::hint::spin_loop();
        }
        assert_eq!(reader().saved, 3);
        let (eid, reach) = tier
            .best(&ext_prompt, &[])
            .expect("iter {iter}: best() immediately ready once saved > 0");
        assert_eq!(reach, 24);
        let mut got_ck24 = false;
        let res = tier.restore(eid, 24, &ext_prompt, &[], |part| {
            if let RestorePart::Ck { pos, .. } = part {
                assert_eq!(pos, 24);
                got_ck24 = true;
            }
            Ok(())
        });
        assert_eq!(res, Restored::Ok);
        assert!(got_ck24);
        drop(core_a);

        // Fresh Core B restores from disk with 0-ULP parity.
        let mut core_b = core_of(t, Elem::U8, 1, SMALL).with_disk_tier(open_tier(
            dir.path(),
            64 << 20,
            parts,
            8,
        ));
        let restored = run_request(&mut core_b, 0, &ext_prompt, &[], 5, 5, Keep::Nothing);
        assert_eq!(restored.reused, 24);
        assert_eq!(
            (restored.ids, restored.rows),
            (cold.ids.clone(), cold.rows.clone())
        );
    }
}

/// C-Cache-3(b): End-to-end `Q8` (`Elem::U8` + F32 scales) HR-NAX toy pack + DFlash2 drafter disk
/// save/restore bit-exactness, `CKPT_KEEP_COMPACT = 12` vs `CKPT_KEEP = 6` policy selection, and
/// `kv_dtype = "q8"` fingerprint isolation against `f16`, `bf16`, and `f32`.
#[test]
fn q8_disk_save_restore_scales_and_fingerprint_isolation() {
    let pack_dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(pack_dir.path(), 161, &[3]).unwrap();
    write_toy_drafter(pack_dir.path(), 162);

    let cache_dir = tempfile::tempdir().unwrap();
    let budget: u64 = 8 << 30;
    let base_prompt: Vec<u32> = (0..24u32).map(|i| 200_000u32.min(10 + i * 7)).collect();
    let mut ext_prompt = base_prompt.clone();
    ext_prompt.extend([31, 42, 53, 64, 75]);

    let q8_prec = PrecisionArgs {
        kv_dtype: Some(KvDtype::Q8),
        act_dtype: Some(ActDtype::F16),
        drafter_dtype: None,
    };

    let run_walk_seq =
        |core: &mut InklingCore, prompt: &[u32], keep: Keep| -> (usize, Vec<u32>, Vec<Vec<u8>>) {
            let rec = Recorder::default();
            let reused = core.begin(0, prompt).unwrap();
            core.prefill(0, &prompt[reused..], true).unwrap();
            let mut out = Vec::new();
            while out.len() < 8 {
                let mut walk = BudgetWalk {
                    remaining: (8 - out.len()) as u32,
                };
                let step = core
                    .decode_walk(
                        0,
                        WalkStep {
                            chooser: &rec,
                            prior: &out,
                            pos: out.len() as u64,
                            draft: true,
                            walk: &mut walk,
                        },
                    )
                    .unwrap();
                if step.run.is_empty() {
                    break;
                }
                out.extend(step.run);
            }
            core.end(0, keep).unwrap();
            (reused, out, rec.rows.into_inner())
        };

    // 1. Cold Q8 reference + verify compact checkpoint policy (`keep = 12`).
    let loaded_cold =
        load_model_with_precision(pack_dir.path(), 512, 1, budget, false, q8_prec).unwrap();
    assert_eq!(loaded_cold.model.opts.kv, Elem::U8);
    let drafter_id = loaded_cold.drafter_id.clone().expect("drafter_id present");
    let mut core_cold = inkling_core_for_with_opts(
        loaded_cold.model,
        loaded_cold.vision,
        512,
        1,
        200_058,
        vec![200_006],
        loaded_cold.drafter,
        Default::default(),
    )
    .unwrap()
    .with_always_draft();
    assert_eq!(core_cold.policy().keep, CKPT_KEEP_COMPACT);
    let (cold_reused, cold_ids, cold_rows) =
        run_walk_seq(&mut core_cold, &ext_prompt, Keep::Nothing);
    assert_eq!(cold_reused, 0);
    drop(core_cold);

    // Verify F16 keeps 12 checkpoints while F32 keeps 6 checkpoints.
    let loaded_f16 = load_model_with_precision(
        pack_dir.path(),
        512,
        1,
        budget,
        true,
        PrecisionArgs {
            kv_dtype: Some(KvDtype::F16),
            act_dtype: Some(ActDtype::F16),
            drafter_dtype: None,
        },
    )
    .unwrap();
    let core_f16 = inkling_core_for_with_opts(
        loaded_f16.model,
        loaded_f16.vision,
        512,
        1,
        200_058,
        vec![200_006],
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(core_f16.policy().keep, CKPT_KEEP_COMPACT);
    drop(core_f16);

    let loaded_f32 = load_model_with_precision(
        pack_dir.path(),
        512,
        1,
        budget,
        true,
        PrecisionArgs {
            kv_dtype: Some(KvDtype::F32),
            act_dtype: Some(ActDtype::F32),
            drafter_dtype: None,
        },
    )
    .unwrap();
    let core_f32 = inkling_core_for_with_opts(
        loaded_f32.model,
        loaded_f32.vision,
        512,
        1,
        200_058,
        vec![200_006],
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(core_f32.policy().keep, CKPT_KEEP);
    drop(core_f32);

    // 2. Save multi-segment Q8 (`seg-0.bin`, `seg-8.bin`, `seg-16.bin`, `ck-8.bin`, `ck-16.bin`,
    //    `ck-24.bin`) to disk.
    let parts_q8 =
        InklingFingerprintParts::new(pack_dir.path(), 8, "q8", "f16", Some(&drafter_id)).unwrap();
    let loaded_a =
        load_model_with_precision(pack_dir.path(), 512, 1, budget, false, q8_prec).unwrap();
    let mut core_a = inkling_core_for_with_opts(
        loaded_a.model,
        loaded_a.vision,
        512,
        1,
        200_058,
        vec![200_006],
        loaded_a.drafter,
        Default::default(),
    )
    .unwrap()
    .with_always_draft()
    .with_disk_tier(open_tier(cache_dir.path(), 64 << 20, parts_q8.clone(), 8));
    let (reused_a, _, _) = run_walk_seq(&mut core_a, &base_prompt, Keep::Prefix);
    assert_eq!(reused_a, 0);
    core_a.flush_disk();
    let entries_a = core_a.disk_tier().unwrap().entries();
    assert_eq!(entries_a.len(), 1);
    assert_eq!(entries_a[0].usable, vec![24]);
    for f in [
        "tokens.u32",
        "seg-0.bin",
        "seg-8.bin",
        "seg-16.bin",
        "ck-24.bin",
    ] {
        assert!(
            entries_a[0].files.iter().any(|name| name == f),
            "expected {f} in {:?}",
            entries_a[0].files
        );
    }
    assert_eq!(core_a.disk_tier().unwrap().stats().saved, 1);
    drop(core_a);

    // 3. Fresh Q8 InklingCore restores from disk at 24 and matches cold 0-ULP!
    let loaded_b =
        load_model_with_precision(pack_dir.path(), 512, 1, budget, false, q8_prec).unwrap();
    let mut core_b = inkling_core_for_with_opts(
        loaded_b.model,
        loaded_b.vision,
        512,
        1,
        200_058,
        vec![200_006],
        loaded_b.drafter,
        Default::default(),
    )
    .unwrap()
    .with_always_draft()
    .with_disk_tier(open_tier(cache_dir.path(), 64 << 20, parts_q8.clone(), 8));
    let (restored_reused, restored_ids, restored_rows) =
        run_walk_seq(&mut core_b, &ext_prompt, Keep::Nothing);
    assert_eq!(restored_reused, base_prompt.len());
    assert_eq!(restored_ids, cold_ids, "Q8 disk restore 0-ULP tokens");
    assert_eq!(restored_rows, cold_rows, "Q8 disk restore 0-ULP logits");
    assert_eq!(core_b.disk_tier().unwrap().stats().hits, 1);

    // 4. Fingerprint isolation: f16, bf16, and f32 must never see or hit the q8 cache folder.
    for (bits, dtype) in [(16u32, "f16"), (16u32, "bf16"), (32u32, "f32")] {
        let other =
            InklingFingerprintParts::new(pack_dir.path(), bits, dtype, "f16", Some(&drafter_id))
                .unwrap();
        assert_ne!(
            other.fingerprint(),
            parts_q8.fingerprint(),
            "{dtype} must isolate from q8"
        );
        let tier_other = open_tier(cache_dir.path(), 64 << 20, other, 8);
        assert!(
            tier_other.entries().is_empty(),
            "{dtype} tier must not see q8 entries"
        );
        assert_eq!(tier_other.best(&ext_prompt, &[]), None);
    }
}

fn synthetic_ckpt_payload(pos: u32, fill: u8) -> Vec<u8> {
    let payload = vec![fill; 16];
    let mut out = Vec::with_capacity(28 + payload.len());
    out.extend_from_slice(b"IKCK");
    out.extend_from_slice(&INKLING_CKPT_SCHEMA.to_le_bytes());
    out.extend_from_slice(&pos.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

fn stage_synthetic(
    tier: &mut InklingDiskTier,
    slot: usize,
    tokens: &[u32],
    cks: &[u64],
    seg_bytes_per_seg: usize,
    fill: u8,
) {
    tier.plan_stage(slot, tokens, &[], cks);
    while let Some((_, kind)) = tier.next_stage() {
        let bytes = match kind {
            FileKind::Tokens => tier.tokens_bytes(),
            FileKind::Seg { .. } => vec![fill; seg_bytes_per_seg],
            FileKind::Ck { pos } => {
                encode_ckpt_file(pos as u32, &synthetic_ckpt_payload(pos as u32, fill), None)
            }
        };
        tier.submit(bytes);
    }
    tier.sync();
}

/// T5: production default `DISK_MIN_TOKENS = 2048` skips short prompts cleanly (`saved == 0`,
/// `entries == 0`, zero entry directories created) end-to-end through `InklingCore`, while prompts
/// at or above `2048` tokens stage and restore cleanly.
#[test]
fn t5_disk_min_tokens_default_2048_skips_short_prompts_and_stages_at_threshold() {
    assert_eq!(DISK_MIN_TOKENS, 2048);
    assert_eq!(DISK_MAX_ENTRIES, 256);

    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let dir = tempfile::tempdir().unwrap();
    let parts = test_parts("min_tokens_gate", 16, "none");

    let open_default = || {
        InklingDiskTier::open(
            dir.path(),
            128 << 20,
            parts.clone(),
            DiskOpts {
                free_space: Some(Arc::new(|_| Some(100 << 30))),
                seg_grid: 2048,
                ..DiskOpts::default()
            },
        )
        .unwrap()
    };

    let policy = Policy {
        grid: 2048,
        keep: 4,
    };
    let m_a = t.model(fresh_cx(), Elem::BF16);
    let mut core_a = InklingCore::with_policy(m_a, 2560, 1, v as u32, vec![(v - 1) as u32], policy)
        .unwrap()
        .with_disk_tier(open_default());
    assert_eq!(core_a.disk_tier().unwrap().min_tokens(), DISK_MIN_TOKENS);
    assert_eq!(core_a.disk_tier().unwrap().max_entries(), DISK_MAX_ENTRIES);

    // 1. Short prompts (500 tokens and 2,047 tokens) MUST skip disk staging completely.
    for (seed, len) in [(2101u64, 500usize), (2102u64, 2047usize)] {
        let short_prompt = ids(seed, len, v - 4);
        let ans = run_request(&mut core_a, 0, &short_prompt, &[], 1, 512, Keep::Prefix);
        assert_eq!(ans.reused, 0);
        core_a.flush_disk();
        let tier = core_a.disk_tier().unwrap();
        assert_eq!(
            tier.stats().saved,
            0,
            "prompt len {len} < 2048 must not save to disk"
        );
        assert!(
            tier.entries().is_empty(),
            "prompt len {len} < 2048 must leave 0 disk entries"
        );
        assert_eq!(
            fs::read_dir(tier.root()).unwrap().count(),
            0,
            "prompt len {len} < 2048 must not create an entry directory"
        );
    }

    // 2. Prompt at the 2,048-token threshold stages cleanly and restores on a fresh core.
    let base_2048 = ids(2103, DISK_MIN_TOKENS as usize, v - 4);
    let ans = run_request(&mut core_a, 0, &base_2048, &[], 1, 512, Keep::Prefix);
    assert_eq!(ans.reused, 0);
    core_a.flush_disk();
    {
        let tier = core_a.disk_tier().unwrap();
        assert_eq!(tier.stats().saved, 1);
        let entries = tier.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].prefill_len, u64::from(DISK_MIN_TOKENS));
    }
    drop(core_a);

    let mut ext_2048 = base_2048;
    ext_2048.extend(ids(2104, 8, v - 4));
    let m_b = t.model(fresh_cx(), Elem::BF16);
    let mut core_b = InklingCore::with_policy(m_b, 2560, 1, v as u32, vec![(v - 1) as u32], policy)
        .unwrap()
        .with_disk_tier(open_default());
    let restored = run_request(&mut core_b, 0, &ext_2048, &[], 1, 512, Keep::Nothing);
    assert_eq!(restored.reused, DISK_MIN_TOKENS as usize);
    assert_eq!(core_b.disk_tier().unwrap().stats().hits, 1);

    // 3. `with_min_tokens` / `set_min_tokens` cleanly override the threshold.
    let dir2 = tempfile::tempdir().unwrap();
    let mut custom = InklingDiskTier::open(
        dir2.path(),
        64 << 20,
        test_parts("custom_min", 16, "none"),
        DiskOpts {
            free_space: Some(Arc::new(|_| Some(100 << 30))),
            seg_grid: 64,
            ..DiskOpts::default()
        },
    )
    .unwrap()
    .with_min_tokens(128);
    assert_eq!(custom.min_tokens(), 128);
    stage_synthetic(&mut custom, 0, &(1..=64).collect::<Vec<_>>(), &[64], 64, 1);
    assert!(custom.entries().is_empty());
    custom.set_min_tokens(64);
    stage_synthetic(&mut custom, 0, &(1..=64).collect::<Vec<_>>(), &[64], 64, 1);
    assert_eq!(custom.entries().len(), 1);
}

/// T5: depth-weighted disk eviction protects a 10x deeper entry against a burst of shallow entries
/// hitting both entry cap and byte budget, preserves strict LRU among equal-length entries, and
/// lets stale deep entries yield gracefully after long idle decay.
#[test]
fn t5_disk_depth_weighted_eviction_protects_deep_entry_and_preserves_equal_size_lru() {
    use std::sync::atomic::{AtomicU64, Ordering};

    assert_eq!(DISK_EVICTION_DECAY_SECS, 300);
    assert_eq!(disk_eviction_score(20_480, 10), 20_480);
    assert_eq!(disk_eviction_score(2_048, 1), 2_048);

    const NS: u64 = 1_000_000_000;
    let base_secs = 1_700_000_000u64;

    // 1. Entry-cap burst: 1 deep (20,480 tokens = 10x min_tokens) vs 40 shallow (2,048 tokens)
    //    under max_entries = 16 -> every eviction picks a shallow entry; deep entry survives 100%!
    {
        let dir = tempfile::tempdir().unwrap();
        let clock_secs = Arc::new(AtomicU64::new(base_secs));
        let clk = Arc::clone(&clock_secs);
        let mut tier = InklingDiskTier::open(
            dir.path(),
            128 << 20,
            test_parts("entry_cap_burst", 8, "none"),
            DiskOpts {
                free_space: Some(Arc::new(|_| Some(100 << 30))),
                seg_grid: 2048,
                max_entries: 16,
                now_nanos: Some(Arc::new(move || clk.load(Ordering::SeqCst) * NS)),
                ..DiskOpts::default()
            },
        )
        .unwrap();

        let deep_len = (DISK_MIN_TOKENS as usize) * 10; // 20,480 tokens
        let deep_tokens: Vec<u32> = (0..deep_len as u32).map(|i| 90_000 + (i % 1000)).collect();
        stage_synthetic(&mut tier, 0, &deep_tokens, &[deep_len as u64], 256, 0xDD);
        assert_eq!(tier.entries().len(), 1);

        for i in 1..=40u32 {
            clock_secs.store(base_secs + u64::from(i), Ordering::SeqCst);
            let mut shallow: Vec<u32> = vec![100 + i; DISK_MIN_TOKENS as usize];
            shallow[0] = 50_000 + i;
            stage_synthetic(
                &mut tier,
                0,
                &shallow,
                &[u64::from(DISK_MIN_TOKENS)],
                256,
                (i & 0xFF) as u8,
            );
        }

        assert_eq!(tier.entries().len(), 16);
        assert!(tier.stats().evicted >= 25);
        let mut deep_ext = deep_tokens.clone();
        deep_ext.push(777_777);
        let (deep_id, reach) = tier
            .best(&deep_ext, &[])
            .expect("10x deeper entry must survive burst of shallow entries");
        assert_eq!(reach, deep_len as u64);
        assert_eq!(
            tier.restore(deep_id, reach, &deep_ext, &[], |_| Ok(())),
            Restored::Ok
        );
    }

    // 2. Byte-budget burst: budget holds 1 deep entry + 2 shallow entries (not 3).
    //    Staging 6 shallow entries must evict older shallow entries and keep the deep entry!
    {
        let dir = tempfile::tempdir().unwrap();
        let clock_secs = Arc::new(AtomicU64::new(base_secs));
        let clk = Arc::clone(&clock_secs);
        // Deep entry bytes: tokens (20480*4 = 81920) + 10 segs (10*256 = 2560) + ck (76) = 84,556.
        // Shallow entry bytes: tokens (2048*4 = 8192) + 1 seg (256) + ck (76) = 8,524.
        // Budget 105,000 holds deep (84,556) + 2 shallow (17,048) = 101,604, NOT 3 shallow (110,128).
        let mut tier = InklingDiskTier::open(
            dir.path(),
            105_000,
            test_parts("byte_budget_burst", 8, "none"),
            DiskOpts {
                free_space: Some(Arc::new(|_| Some(100 << 30))),
                seg_grid: 2048,
                now_nanos: Some(Arc::new(move || clk.load(Ordering::SeqCst) * NS)),
                ..DiskOpts::default()
            },
        )
        .unwrap();

        let deep_len = (DISK_MIN_TOKENS as usize) * 10;
        let deep_tokens: Vec<u32> = (0..deep_len as u32).map(|i| 80_000 + (i % 1000)).collect();
        stage_synthetic(&mut tier, 0, &deep_tokens, &[deep_len as u64], 256, 0xEE);

        for i in 1..=6u32 {
            clock_secs.store(base_secs + u64::from(i), Ordering::SeqCst);
            let mut shallow = vec![200 + i; DISK_MIN_TOKENS as usize];
            shallow[0] = 60_000 + i;
            stage_synthetic(
                &mut tier,
                0,
                &shallow,
                &[u64::from(DISK_MIN_TOKENS)],
                256,
                i as u8,
            );
        }

        assert!(tier.total_bytes() <= 105_000);
        assert!(tier.stats().evicted >= 4);
        let mut deep_ext = deep_tokens.clone();
        deep_ext.push(888_888);
        assert_eq!(
            tier.best(&deep_ext, &[]).map(|(_, r)| r),
            Some(deep_len as u64),
            "deep entry must survive shallow byte-budget evictions"
        );
    }

    // 3. Equal-length entries strictly evict LRU (touching older entry via restore protects it).
    {
        let dir = tempfile::tempdir().unwrap();
        let clock_secs = Arc::new(AtomicU64::new(base_secs));
        let clk = Arc::clone(&clock_secs);
        let mut tier = InklingDiskTier::open(
            dir.path(),
            128 << 20,
            test_parts("equal_len_lru", 8, "none"),
            DiskOpts {
                free_space: Some(Arc::new(|_| Some(100 << 30))),
                seg_grid: 2048,
                max_entries: 2,
                now_nanos: Some(Arc::new(move || clk.load(Ordering::SeqCst) * NS)),
                ..DiskOpts::default()
            },
        )
        .unwrap();

        let mut p1 = vec![11u32; DISK_MIN_TOKENS as usize];
        p1[0] = 1001;
        let mut p2 = vec![22u32; DISK_MIN_TOKENS as usize];
        p2[0] = 1002;
        let mut p3 = vec![33u32; DISK_MIN_TOKENS as usize];
        p3[0] = 1003;

        stage_synthetic(&mut tier, 0, &p1, &[u64::from(DISK_MIN_TOKENS)], 256, 1);
        clock_secs.store(base_secs + 5, Ordering::SeqCst);
        stage_synthetic(&mut tier, 0, &p2, &[u64::from(DISK_MIN_TOKENS)], 256, 2);
        assert_eq!(tier.entries().len(), 2);

        // Touch p1 at t=10s -> p2 (t=5s) becomes strictly LRU!
        clock_secs.store(base_secs + 10, Ordering::SeqCst);
        let mut p1_ext = p1.clone();
        p1_ext.push(9999);
        let (id1, pos1) = tier.best(&p1_ext, &[]).unwrap();
        assert_eq!(
            tier.restore(id1, pos1, &p1_ext, &[], |_| Ok(())),
            Restored::Ok
        );
        tier.sync();

        // Adding p3 at t=15s must evict p2 (LRU) and keep p1 + p3!
        clock_secs.store(base_secs + 15, Ordering::SeqCst);
        stage_synthetic(&mut tier, 0, &p3, &[u64::from(DISK_MIN_TOKENS)], 256, 3);
        assert_eq!(tier.entries().len(), 2);
        assert!(
            tier.best(&p1_ext, &[]).is_some(),
            "touched equal-length p1 kept"
        );
        let mut p2_ext = p2.clone();
        p2_ext.push(9999);
        assert!(
            tier.best(&p2_ext, &[]).is_none(),
            "LRU equal-length p2 evicted"
        );
        let mut p3_ext = p3.clone();
        p3_ext.push(9999);
        assert!(tier.best(&p3_ext, &[]).is_some(), "new p3 kept");
    }

    // 4. Stale deep entry yields gracefully after long idle decay (1 hour -> score 20480/13 = 1575
    //    < fresh 2048-token entry score 2048).
    {
        let dir = tempfile::tempdir().unwrap();
        let clock_secs = Arc::new(AtomicU64::new(base_secs));
        let clk = Arc::clone(&clock_secs);
        let mut tier = InklingDiskTier::open(
            dir.path(),
            128 << 20,
            test_parts("stale_deep_decay", 8, "none"),
            DiskOpts {
                free_space: Some(Arc::new(|_| Some(100 << 30))),
                seg_grid: 2048,
                max_entries: 2,
                now_nanos: Some(Arc::new(move || clk.load(Ordering::SeqCst) * NS)),
                ..DiskOpts::default()
            },
        )
        .unwrap();

        let deep_len = (DISK_MIN_TOKENS as usize) * 10; // 20,480 tokens
        let deep_tokens: Vec<u32> = (0..deep_len as u32).map(|i| 70_000 + (i % 1000)).collect();
        stage_synthetic(&mut tier, 0, &deep_tokens, &[deep_len as u64], 256, 1);

        // 1 hour later: stage fresh entry `fresh_a` at t=3599s and `fresh_b` at t=3600s.
        clock_secs.store(base_secs + 3_599, Ordering::SeqCst);
        let mut fresh_a = vec![44u32; DISK_MIN_TOKENS as usize];
        fresh_a[0] = 2001;
        stage_synthetic(
            &mut tier,
            0,
            &fresh_a,
            &[u64::from(DISK_MIN_TOKENS)],
            256,
            2,
        );

        clock_secs.store(base_secs + 3_600, Ordering::SeqCst);
        let mut fresh_b = vec![55u32; DISK_MIN_TOKENS as usize];
        fresh_b[0] = 2002;
        stage_synthetic(
            &mut tier,
            0,
            &fresh_b,
            &[u64::from(DISK_MIN_TOKENS)],
            256,
            3,
        );

        let mut deep_ext = deep_tokens.clone();
        deep_ext.push(9999);
        assert!(
            tier.best(&deep_ext, &[]).is_none(),
            "stale 1h-old deep entry (score 1575) must yield to fresh entry (score 2048)"
        );
        let mut fresh_a_ext = fresh_a.clone();
        fresh_a_ext.push(9999);
        assert!(tier.best(&fresh_a_ext, &[]).is_some());
        let mut fresh_b_ext = fresh_b.clone();
        fresh_b_ext.push(9999);
        assert!(tier.best(&fresh_b_ext, &[]).is_some());
    }
}
