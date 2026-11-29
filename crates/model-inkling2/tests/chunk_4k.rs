//! Strict 0-ULP GPU tests for T5 (`n1-chunk-4k`):
//! 1. Toy `hrnax-v3` N1 pack `4096` vs `256` chunk check (`4,100` tokens, `ctx >= 4200`):
//!    `4096 + 4` vs `16 * 256 + 4` yields `0` state diffs across all KV stores & conv tails,
//!    byte-equal final logits, and byte-equal follow-up decode logits (for both `F32` and `F16`).
//! 2. `attend::prefill` at `hd = 128` (`NAX2_PREFILL` / `NAX2_QPACK` / `NAX2_KVPACK`) for `4,100`
//!    tokens (`4096 + 4` vs `256`-row chunks) on both full and sliding geometries.
//! 3. `bill::bill_hrnax` scratch billing for `prefill_chunk <= 2048` vs `prefill_chunk == 4096`
//!    (`+2.0 GiB` F16 acts, `+2.5 GiB` F32 acts, and `"4096-row"` note).

#![cfg(target_os = "macos")]

mod modelkit;

use std::sync::Arc;

use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::{AttnTier, HrnaxPack, V3Layout};
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::Cx;
use model_inkling2::attend::{self, AttnIn, Geometry, KvSrc, MAX_PREFILL_ROWS};
use model_inkling2::bill::{self, Params as BillParams};
use model_inkling2::config::Config;
use model_inkling2::gpu::Kit;
use model_inkling2::toypack::{toy_hrnax_v3_config_json, toy_n0_layout, write_toy_hrnax_v3_pack};
use model_inkling2::twin::TextConfig;
use model_inkling2::{HrnaxPackSource, Input, Logits, Model, ModelOpts};
use modelkit::{backend, decode_rows, first_diff, ids, read_bytes, snapshot};
use ops::Ops;
use serde_json::Value;

fn n1_layout() -> V3Layout {
    let mut l = toy_n0_layout();
    l.attn_tiers.fill(AttnTier::Bf16);
    l
}

fn fresh_n1_cx() -> Cx<MetalBackend> {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    Cx::new(ops).with_hrnax(hrnax)
}

fn load_toy_n1(
    seed: u64,
    opts: ModelOpts,
) -> (
    tempfile::TempDir,
    Config,
    TextConfig,
    HrnaxPack,
    Model<MetalBackend>,
) {
    let dir = tempfile::tempdir().unwrap();
    let layout = n1_layout();
    write_toy_hrnax_v3_pack(dir.path(), seed, &layout, &[3]).unwrap();
    let raw = toy_hrnax_v3_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let model = Model::load(tc.clone(), &src, fresh_n1_cx(), opts).unwrap();
    (dir, cfg, tc, pack, model)
}

struct PrefillOutcome {
    logits_bytes: Vec<u8>,
    snap: Vec<(String, Vec<u8>)>,
    dec: Vec<Vec<u8>>,
}

fn prefill_chunked(
    m: &Model<MetalBackend>,
    ctx: u32,
    prompt: &[u32],
    chunk: usize,
) -> PrefillOutcome {
    let mut slot = m.new_slot(ctx).unwrap();
    let mut last = None;
    let mut fed = 0usize;
    while fed < prompt.len() {
        let end = (fed + chunk).min(prompt.len());
        let want = if end == prompt.len() {
            Logits::Last
        } else {
            Logits::None
        };
        last = m
            .prefill(&mut slot, &Input::text(&prompt[fed..end]), want, None)
            .unwrap();
        fed = end;
    }
    let logits_bytes = read_bytes(&last.expect("final chunk logits"));
    let snap = snapshot(&slot);
    let dec_ids = ids(901, 4, m.cfg.unpadded_vocab);
    let dec = decode_rows(m, &mut slot, &dec_ids, 1);
    PrefillOutcome {
        logits_bytes,
        snap,
        dec,
    }
}

#[test]
fn chunk_4096_vs_256_0ulp_toy_n1() {
    assert_eq!(MAX_PREFILL_ROWS, 4096);
    const PROMPT_LEN: usize = 4100;
    const CTX: u32 = 4224;

    for (label, opts) in [
        (
            "n1-f32",
            ModelOpts {
                kv: Elem::F32,
                act: Elem::F32,
            },
        ),
        (
            "n1-f16",
            ModelOpts {
                kv: Elem::F16,
                act: Elem::F16,
            },
        ),
    ] {
        let (_dir, _cfg, _tc, _pack, m) = load_toy_n1(77, opts);
        let prompt = ids(1001, PROMPT_LEN, m.cfg.unpadded_vocab);

        let out_4k = prefill_chunked(&m, CTX, &prompt, 4096);
        let out_256 = prefill_chunked(&m, CTX, &prompt, 256);

        assert_eq!(
            first_diff(&out_4k.snap, &out_256.snap),
            None,
            "{label}: 4096+4 vs 256-row prefill differed in slot state"
        );
        assert_eq!(
            out_4k.logits_bytes, out_256.logits_bytes,
            "{label}: 4096+4 vs 256-row final logits differ"
        );
        assert_eq!(
            out_4k.dec, out_256.dec,
            "{label}: 4096+4 vs 256-row follow-up decode differs"
        );
    }
}

fn upload_f32(b: &MetalBackend, elem: Elem, data: &[f32]) -> View<MetalBackend> {
    let bytes = gpu_rt::elem::host::encode_f32(elem, data);
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    View::new(buf, elem, data.len() as u64)
}

#[test]
fn attend_nax2_prefill_4096_vs_256_0ulp() {
    let b = backend();
    let pool = ScratchPool::default();
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    let kit = Kit::new(ops);
    if !kit.has_nax() {
        return;
    }

    const TOTAL_ROWS: u32 = 4100;
    for (label, g) in [
        ("full-hd128", Geometry::inkling2_mini(false)),
        ("sliding-hd128", Geometry::inkling2_mini(true)),
    ] {
        let kw = (g.hkv * g.hd) as usize;
        let qw = (g.hq * g.hd) as usize;
        let rw = (g.hq * g.dr) as usize;
        let mut k_host = vec![0f32; TOTAL_ROWS as usize * kw];
        let mut v_host = vec![0f32; TOTAL_ROWS as usize * kw];
        for (i, (kv, vv)) in k_host.iter_mut().zip(v_host.iter_mut()).enumerate() {
            let x = ((i as u32).wrapping_mul(2654435761) >> 24) as f32 * (1.0 / 256.0) - 0.5;
            *kv = x * 1.3 + 0.01;
            *vv = (0.25 - x) * 1.1 - 0.02;
        }
        let mut q_host = vec![0f32; TOTAL_ROWS as usize * qw];
        let mut r_host = vec![0f32; TOTAL_ROWS as usize * rw];
        let mut sink_host = vec![0f32; TOTAL_ROWS as usize * g.hq as usize];
        let mut gate_host = vec![0f32; TOTAL_ROWS as usize * qw];
        for (i, x) in q_host.iter_mut().enumerate() {
            *x = (((i as u32).wrapping_mul(1103515245) >> 24) as f32 / 255.0) - 0.5;
        }
        for (i, x) in r_host.iter_mut().enumerate() {
            *x = (((i as u32).wrapping_mul(2246822519) >> 24) as f32 / 255.0) - 0.5;
        }
        for (i, x) in sink_host.iter_mut().enumerate() {
            *x = ((i % 13) as f32 - 6.0) * 0.1;
        }
        for (i, x) in gate_host.iter_mut().enumerate() {
            *x = ((i % 19) as f32 - 9.0) * 0.15;
        }
        let relp_host: Vec<f32> = (0..(g.dr * g.rel_len) as usize)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
            .collect();

        let k_view = upload_f32(&b, Elem::F16, &k_host);
        let v_view = upload_f32(&b, Elem::F16, &v_host);
        let relp = upload_f32(&b, Elem::BF16, &relp_host);
        let src = KvSrc {
            k: k_view,
            v: v_view,
            cap: TOTAL_ROWS,
            origin: 0,
            scales: None,
        };

        let run_chunks = |chunk: u32| -> Vec<u8> {
            let mut all = Vec::new();
            let mut pos = 0u32;
            while pos < TOTAL_ROWS {
                let rows = chunk.min(TOTAL_ROWS - pos);
                let q = upload_f32(
                    &b,
                    Elem::F32,
                    &q_host[pos as usize * qw..(pos + rows) as usize * qw],
                );
                let r = upload_f32(
                    &b,
                    Elem::F32,
                    &r_host[pos as usize * rw..(pos + rows) as usize * rw],
                );
                let sink = upload_f32(
                    &b,
                    Elem::F32,
                    &sink_host[pos as usize * g.hq as usize..(pos + rows) as usize * g.hq as usize],
                );
                let gate = upload_f32(
                    &b,
                    Elem::F32,
                    &gate_host[pos as usize * qw..(pos + rows) as usize * qw],
                );
                let out_len = u64::from(rows) * qw as u64;
                let out_buf = b.alloc(out_len * 4, BufKind::Scratch).unwrap();
                let out = View::new(out_buf, Elem::F32, out_len);
                let mut batch = b.begin();
                let inp = AttnIn {
                    q: &q,
                    r: &r,
                    relp: &relp,
                    sink: &sink,
                    gate: Some(&gate),
                };
                attend::prefill(&kit, &mut batch, &g, &src, &inp, pos, rows, &out).unwrap();
                let ticket = b.commit(batch);
                b.wait(ticket).unwrap();
                all.extend_from_slice(&read_bytes(&out));
                pos += rows;
            }
            all
        };

        let bytes_4k = run_chunks(4096);
        let bytes_256 = run_chunks(256);
        assert_eq!(
            bytes_4k, bytes_256,
            "{label}: attend::prefill(4096+4) vs attend::prefill(256) bytes differ"
        );
    }
}

#[test]
fn bill_4k_scratch_terms_match_spec() {
    let (_dir, cfg, tc, pack, _m) = load_toy_n1(
        78,
        ModelOpts {
            kv: Elem::F32,
            act: Elem::F32,
        },
    );

    let bill_with = |act_f32: bool, prefill_chunk: u32| {
        bill::bill_hrnax(
            &cfg,
            &tc,
            &pack,
            &BillParams {
                ctx: 8192,
                slots: 1,
                kv_bits: if act_f32 { 32 } else { 16 },
                act_f32,
                vision: true,
                drafter: None,
                prefill_chunk,
            },
        )
        .unwrap()
    };

    // F16 activations: 2.500 GiB (<= 2048) -> 4.500 GiB (4096), delta +2.0 GiB.
    let f16_2k = bill_with(false, 2048);
    let f16_4k = bill_with(false, 4096);
    let s16_2k = f16_2k.term("scratch.text").unwrap();
    let s16_4k = f16_4k.term("scratch.text").unwrap();
    assert_eq!(s16_2k.bytes, bill::SCRATCH_TEXT);
    assert_eq!(s16_4k.bytes, bill::SCRATCH_TEXT_4K);
    assert_eq!(s16_4k.bytes - s16_2k.bytes, 2u64 << 30);
    assert_eq!(f16_4k.total() - f16_2k.total(), 2u64 << 30);
    assert!(s16_4k.note.contains("4096-row"), "{}", s16_4k.note);

    // F32 activations: 3.500 GiB (<= 2048) -> 6.000 GiB (4096), delta +2.5 GiB.
    let f32_2k = bill_with(true, 2048);
    let f32_4k = bill_with(true, 4096);
    let s32_2k = f32_2k.term("scratch.text").unwrap();
    let s32_4k = f32_4k.term("scratch.text").unwrap();
    assert_eq!(s32_2k.bytes, bill::SCRATCH_TEXT_F32);
    assert_eq!(s32_4k.bytes, bill::SCRATCH_TEXT_F32_4K);
    assert_eq!(s32_4k.bytes - s32_2k.bytes, 5u64 << 29);
    assert_eq!(f32_4k.total() - f32_2k.total(), 5u64 << 29);
    assert!(s32_4k.note.contains("4096-row"), "{}", s32_4k.note);

    // <= 2048 values stay bit-identical to 2048.
    assert_eq!(bill_with(false, 1024).term("scratch.text").unwrap(), s16_2k);
    assert_eq!(bill_with(true, 0).term("scratch.text").unwrap(), s32_2k);
}
