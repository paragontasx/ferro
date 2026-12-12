#![cfg(target_os = "macos")]
//! Clean-room unit and GPU parity tests for Task 4 (`n1-fast-dflash`):
//! - `matmul_i8_row` against CPU f64 dequant reference (`rel_rms <= 1e-5`) and BF16 twin (`rel_rms <= 0.02`),
//!   including `rows > 8` (`grid.y` tiling for prefill `append`) and full `Int8` `GpuDrafter` forward.
//! - `head_q4_hot` against CPU f64 dequant reference (`rel_rms <= 1e-5`) for both `F16` (pre-rotated)
//!   and `BF16` (plain) inputs, plus `cand` remapping back to original `vocab_id`s for `edges.metal`.
//! - `HotVocab` admission validation (duplicates, out-of-range, empty, bad JSON, absent fallback).

use std::sync::{Arc, OnceLock};

use dflash::forward::quantize_row_i8;
use dflash::kernels::{self, Kit};
use dflash::load::HotVocab;
use dflash::select::ReadoutBufs;
use dflash::testkit::Rng;
use dflash::testkit::tiny::{inkling_like_facts, random_tensors, tiny_twin, write_drafter};
use dflash::twin::forward::block;
use dflash::twin::select::edge;
use dflash::{
    DeviceWeights, DraftTarget, DraftTargetGpu, GpuDrafter, HotHead, Refusal, TargetFacts,
    load as load_drafter,
};
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, MetalBatch, ScratchPool, View, metal};
use ops::{Ops, OpsError};

type B = MetalBackend;
type V = View<B>;

fn backend() -> Arc<B> {
    static B_INST: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    B_INST
        .get_or_init(|| Arc::new(metal().expect("a Metal device")))
        .clone()
}

fn kit() -> Kit<B> {
    static K_INST: OnceLock<Kit<MetalBackend>> = OnceLock::new();
    K_INST
        .get_or_init(|| {
            Kit::new(Arc::new(
                Ops::new(backend(), ScratchPool::default()).expect("ops"),
            ))
        })
        .clone()
}

fn run<T>(f: impl FnOnce(&mut MetalBatch) -> T) -> T {
    let b = backend();
    let mut batch = b.begin();
    let out = f(&mut batch);
    b.wait(b.commit(batch)).expect("batch ran");
    out
}

fn upload_raw(elem: Elem, len: usize, bytes: &[u8]) -> V {
    let b = backend();
    let buf = b
        .alloc((bytes.len() as u64).max(4), BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, bytes).unwrap();
    View::new(buf, elem, len as u64)
}

fn upload_f32(elem: Elem, vals: &[f32]) -> V {
    let bytes = host::encode_f32(elem, vals);
    upload_raw(elem, vals.len(), &bytes)
}

fn zeros(elem: Elem, len: usize) -> V {
    View::new(
        backend()
            .alloc((len * elem.size()).max(4) as u64, BufKind::Scratch)
            .unwrap(),
        elem,
        len as u64,
    )
}

fn read_f32(v: &V) -> Vec<f32> {
    let mut out = vec![0u8; v.bytes() as usize];
    backend().read(&v.buf, v.offset, &mut out).unwrap();
    host::decode_f32(v.elem, &out)
}

fn read_u32(v: &V) -> Vec<u32> {
    let mut out = vec![0u8; v.bytes() as usize];
    backend().read(&v.buf, v.offset, &mut out).unwrap();
    host::bytes_u32(&out)
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut err, mut sig) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output {g}");
        err += (f64::from(g) - f64::from(w)).powi(2);
        sig += f64::from(w).powi(2);
    }
    (err / sig.max(1e-300)).sqrt()
}

#[test]
fn matmul_i8_row_matches_f64_dequant_and_bf16_twin() {
    let mut rng = Rng::new(0x4A_18);
    // Cover small decode rows (<= 8), prefill append rows (> 8 via grid.y), and non-multiple-of-4 OUT.
    for (rows, out_f, in_f) in [
        (1usize, 64usize, 64usize),
        (5, 63, 96),
        (8, 128, 128),
        (9, 64, 256),
        (19, 100, 128),
        (35, 64, 256),
    ] {
        let sd = 1.0 / (in_f as f64).sqrt();
        let w_bits: Vec<u16> = (0..out_f * in_f).map(|_| rng.bf16(0.0, sd)).collect();
        let w_bf16_bytes = host::u16_bytes(&w_bits);
        let w_f32: Vec<f32> = w_bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();

        let (w_i8_bytes, s_f16_bytes) = quantize_row_i8(&w_bf16_bytes, out_f, in_f);
        let s_f32 = host::decode_f32(Elem::F16, &s_f16_bytes);

        let x_bits: Vec<u16> = (0..rows * in_f).map(|_| rng.bf16(0.0, 1.0)).collect();
        let x_f32: Vec<f32> = x_bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();

        let w_v = upload_raw(Elem::U8, out_f * in_f, &w_i8_bytes);
        let s_v = upload_raw(Elem::F16, out_f, &s_f16_bytes);
        let x_v = upload_f32(Elem::BF16, &x_f32);
        let y_v = zeros(Elem::BF16, rows * out_f);

        run(|b| {
            kernels::matmul_i8_row(
                &kit(),
                b,
                &w_v,
                &s_v,
                out_f as u32,
                in_f as u32,
                &x_v,
                rows as u32,
                &y_v,
            )
            .unwrap()
        });
        let got = read_f32(&y_v);

        // 1. Compare against CPU f64 dequant reference (rounded to BF16 output).
        let mut ref_bf16 = Vec::with_capacity(rows * out_f);
        for r in 0..rows {
            let xr = &x_f32[r * in_f..(r + 1) * in_f];
            for o in 0..out_f {
                let wr = &w_i8_bytes[o * in_f..(o + 1) * in_f];
                let mut dot = 0.0f64;
                for k in 0..in_f {
                    dot += f64::from(xr[k]) * f64::from(wr[k] as i8);
                }
                let val = dot * f64::from(s_f32[o]);
                let b16 = ops::cpu::bf16_bits_from_f64(val);
                ref_bf16.push(f32::from_bits(u32::from(b16) << 16));
            }
        }
        let err_ref = rel_rms(&got, &ref_bf16);
        assert!(
            err_ref <= 1e-5,
            "matmul_i8_row ({rows}x{in_f}->{out_f}) f64 ref rel_rms {err_ref:.3e} > 1e-5"
        );

        // 2. Compare against BF16 CPU twin within INT8 quant tolerance.
        let bf16_want = ops::cpu::matmul(&w_f32, 1, out_f, in_f, &x_f32, rows, Elem::BF16);
        let err_bf16 = rel_rms(&got, &bf16_want);
        assert!(
            err_bf16 <= 0.02,
            "matmul_i8_row ({rows}x{in_f}->{out_f}) vs BF16 twin rel_rms {err_bf16:.3e} > 0.02"
        );
    }
}

#[test]
fn gpu_drafter_int8_append_and_block_stay_within_quant_bar_of_bf16_twin() {
    let facts = inkling_like_facts();
    let (mut twin, target) = tiny_twin(facts, 42);
    let cfg = twin.cfg.clone();
    let tensors = random_tensors(&cfg, 42);
    let dw_i8 = DeviceWeights::from_bits_i8(backend().as_ref(), &cfg, |name| {
        tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("{name}"))
            .2
            .clone()
    })
    .unwrap();
    let gd = GpuDrafter::new(kit(), cfg.clone(), dw_i8);
    gd.warm_decode_pipelines().unwrap();

    // Verify `DeviceWeights::from_bits_i8` bytes shrunk significantly vs BF16.
    let dw_bf16 = DeviceWeights::from_bits(backend().as_ref(), &cfg, |name| {
        tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("{name}"))
            .2
            .clone()
    })
    .unwrap();
    assert!(gd.w.bytes < dw_bf16.bytes);

    // Append 12 context tokens (including >8 rows in one append batch!) and run a 8-row block.
    let mut ring = gd.new_ring().unwrap();
    let tp: Vec<f32> = (0..12u64).flat_map(|p| target.taps(p)).collect();
    let tp_v = upload_f32(Elem::BF16, &tp);
    run(|b| gd.append(b, &mut ring, &tp_v, 12, 0).unwrap());
    for p in 0..12u64 {
        let row = &tp[p as usize * cfg.tap_row()..(p as usize + 1) * cfg.tap_row()];
        twin.commit_taps(p, row);
    }

    let x0 = twin.block_input(&target, 7);
    let want = block(&cfg, &twin.w, &twin.ring, &x0, 12);
    let xv = upload_f32(Elem::BF16, &x0);
    let out = zeros(Elem::BF16, cfg.block_size * cfg.hidden);
    run(|b| {
        gd.block(b, &ring, &xv, cfg.block_size, cfg.block_size, 12, &out)
            .unwrap()
    });
    let got = read_f32(&out);
    let err = rel_rms(&got, &want);
    assert!(
        err <= 0.05,
        "Int8 GpuDrafter block vs BF16 twin rel_rms {err:.4} > 0.05"
    );
}

fn encode_q4_rows(w_f32: &[f32], out_f: usize, in_f: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(w_f32.len(), out_f * in_f);
    assert!(in_f.is_multiple_of(2));
    let mut w_q4 = Vec::with_capacity(out_f * (in_f / 2));
    let mut s_f16 = Vec::with_capacity(out_f * 2);
    for o in 0..out_f {
        let row = &w_f32[o * in_f..(o + 1) * in_f];
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale_f32 = if max_abs == 0.0 { 0.0 } else { max_abs / 7.5 };
        let mut s_le = host::encode_f32(Elem::F16, &[scale_f32]);
        let mut scale_q = host::decode_f32(Elem::F16, &s_le)[0];
        if max_abs > 0.0 && scale_q == 0.0 {
            s_le = vec![0x01, 0x00];
            scale_q = host::decode_f32(Elem::F16, &s_le)[0];
        }
        s_f16.extend_from_slice(&s_le);
        let inv_s = if scale_q == 0.0 { 0.0 } else { 1.0 / scale_q };
        for pair in row.as_chunks::<2>().0 {
            let q0 = ((pair[0] * inv_s) - 0.5).round().clamp(-8.0, 7.0) as i8;
            let q1 = ((pair[1] * inv_s) - 0.5).round().clamp(-8.0, 7.0) as i8;
            let n0 = (q0 + 8) as u8;
            let n1 = (q1 + 8) as u8;
            w_q4.push((n0 & 0x0F) | ((n1 & 0x0F) << 4));
        }
    }
    (w_q4, s_f16)
}

#[test]
fn head_q4_hot_matches_f64_dequant_for_f16_and_bf16() {
    let mut rng = Rng::new(0x4B_04);
    for elem in [Elem::F16, Elem::BF16] {
        for (rows, hot_n, in_f) in [(1usize, 16usize, 64usize), (4, 65, 128), (7, 128, 256)] {
            let sd = 1.0 / (in_f as f64).sqrt();
            let w_f32: Vec<f32> = (0..hot_n * in_f)
                .map(|_| f32::from_bits(u32::from(rng.bf16(0.0, sd)) << 16))
                .collect();
            let (w_q4, s_f16) = encode_q4_rows(&w_f32, hot_n, in_f);
            let s_f32 = host::decode_f32(Elem::F16, &s_f16);

            let x_raw: Vec<f32> = (0..rows * in_f).map(|_| rng.normal() as f32).collect();
            let x_bytes = host::encode_f32(elem, &x_raw);
            let x_q = host::decode_f32(elem, &x_bytes);

            let w_v = upload_raw(Elem::U8, hot_n * (in_f / 2), &w_q4);
            let s_v = upload_raw(Elem::F16, hot_n, &s_f16);
            let x_v = upload_raw(elem, rows * in_f, &x_bytes);
            let y_v = zeros(Elem::F32, rows * hot_n);

            run(|b| {
                kernels::head_q4_hot(
                    &kit(),
                    b,
                    &w_v,
                    &s_v,
                    hot_n as u32,
                    in_f as u32,
                    &x_v,
                    rows as u32,
                    &y_v,
                )
                .unwrap()
            });
            let got = read_f32(&y_v);

            let mut want = Vec::with_capacity(rows * hot_n);
            for r in 0..rows {
                let xr = &x_q[r * in_f..(r + 1) * in_f];
                for o in 0..hot_n {
                    let wr = &w_q4[o * (in_f / 2)..(o + 1) * (in_f / 2)];
                    let mut dot = 0.0f64;
                    for (j, &byte) in wr.iter().enumerate() {
                        let q0 = f64::from(((byte & 0x0F) as i8) - 8) + 0.5;
                        let q1 = f64::from(((byte >> 4) as i8) - 8) + 0.5;
                        dot += f64::from(xr[2 * j]) * q0 + f64::from(xr[2 * j + 1]) * q1;
                    }
                    want.push((dot * f64::from(s_f32[o])) as f32);
                }
            }
            let err = rel_rms(&got, &want);
            assert!(
                err <= 1e-5,
                "head_q4_hot ({elem:?} {rows}x{in_f}->{hot_n}) rel_rms {err:.3e} > 1e-5"
            );
        }
    }
}

struct HotTinyTarget {
    facts: TargetFacts,
    embed: Vec<f32>,
    embed_norm: Vec<f32>,
    full_head: Vec<f32>,
    hot_ids: Vec<u32>,
    hot_ids_v: V,
    hot_w_v: V,
    hot_s_v: V,
}

impl HotTinyTarget {
    fn new(
        facts: TargetFacts,
        embed: Vec<f32>,
        embed_norm: Vec<f32>,
        full_head: Vec<f32>,
        hot_ids: Vec<u32>,
    ) -> Self {
        let h = facts.hidden;
        let hot_n = hot_ids.len();
        let mut hot_rows = Vec::with_capacity(hot_n * h);
        for &id in &hot_ids {
            let v = id as usize;
            hot_rows.extend_from_slice(&full_head[v * h..(v + 1) * h]);
        }
        let (w_q4, s_f16) = encode_q4_rows(&hot_rows, hot_n, h);
        let hot_w_v = upload_raw(Elem::U8, w_q4.len(), &w_q4);
        let hot_s_v = upload_raw(Elem::F16, hot_n, &s_f16);
        let hot_ids_v = upload_raw(Elem::U32, hot_n, &host::u32_bytes(&hot_ids));
        Self {
            facts,
            embed,
            embed_norm,
            full_head,
            hot_ids,
            hot_ids_v,
            hot_w_v,
            hot_s_v,
        }
    }
}

impl DraftTarget for HotTinyTarget {
    fn facts(&self) -> &TargetFacts {
        &self.facts
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let h = self.facts.hidden;
        let mut out = Vec::with_capacity(ids.len() * h);
        for &id in ids {
            let v = id as usize;
            out.extend_from_slice(&self.embed[v * h..(v + 1) * h]);
        }
        if self.facts.embedding == dflash::Embedding::Normed {
            ops::cpu::rms_norm(&out, ids.len(), h, Some(&self.embed_norm), 1e-6, Elem::BF16)
        } else {
            out
        }
    }

    fn head_logits(&self, rows: &[f32], n: usize) -> Vec<f32> {
        ops::cpu::matmul(
            &self.full_head,
            1,
            self.facts.valid_vocab,
            self.facts.hidden,
            rows,
            n,
            Elem::F32,
        )
    }
}

impl DraftTargetGpu<B> for HotTinyTarget {
    fn head_gpu(
        &self,
        _ops: &Ops<B>,
        _batch: &mut MetalBatch,
        _rows: &V,
        _n: u32,
        _logits: &V,
    ) -> Result<(), OpsError> {
        unreachable!("hot path must use head_hot_gpu")
    }

    fn hot_vocab_len(&self) -> Option<usize> {
        Some(self.hot_ids.len())
    }

    fn hot_vocab_ids(&self) -> Option<&V> {
        Some(&self.hot_ids_v)
    }

    fn head_hot_gpu(
        &self,
        _ops: &Ops<B>,
        batch: &mut MetalBatch,
        rows: &V,
        n: u32,
        logits: &V,
    ) -> Result<(), OpsError> {
        kernels::head_q4_hot(
            &kit(),
            batch,
            &self.hot_w_v,
            &self.hot_s_v,
            self.hot_ids.len() as u32,
            self.facts.hidden as u32,
            rows,
            n,
            logits,
        )
    }
}

struct AttachedHotHead {
    w: V,
    s: V,
    ids: V,
    hot_n: usize,
    in_features: u32,
}

impl HotHead<B> for AttachedHotHead {
    fn hot_vocab_len(&self) -> usize {
        self.hot_n
    }

    fn hot_vocab_ids(&self) -> &V {
        &self.ids
    }

    fn head_hot_gpu(
        &self,
        k: &Kit<B>,
        batch: &mut MetalBatch,
        rows: &V,
        n: u32,
        logits: &V,
    ) -> Result<(), OpsError> {
        kernels::head_q4_hot(
            k,
            batch,
            &self.w,
            &self.s,
            self.hot_n as u32,
            self.in_features,
            rows,
            n,
            logits,
        )
    }

    fn warm_pipelines(&self, k: &Kit<B>) -> Result<(), OpsError> {
        let x = zeros(Elem::BF16, self.in_features as usize);
        let y = zeros(Elem::F32, self.hot_n);
        let mut batch = k.backend().begin();
        kernels::head_q4_hot(
            k,
            &mut batch,
            &self.w,
            &self.s,
            self.hot_n as u32,
            self.in_features,
            &x,
            1,
            &y,
        )?;
        drop(batch);
        Ok(())
    }
}

#[test]
fn hot_vocab_remaps_cand_to_original_vocab_ids_for_edges() {
    let facts = inkling_like_facts();
    let (twin, target) = tiny_twin(facts.clone(), 77);
    let cfg = twin.cfg.clone();
    let tensors = random_tensors(&cfg, 77);
    let dw = DeviceWeights::from_bits_i8(backend().as_ref(), &cfg, |name| {
        tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("{name}"))
            .2
            .clone()
    })
    .unwrap();
    let gd = GpuDrafter::new(kit(), cfg.clone(), dw);

    // Non-contiguous subset of valid_vocab so local index != original vocab_id for every entry.
    let hot_ids: Vec<u32> = (5..295).step_by(3).collect();
    let hot_target = HotTinyTarget::new(
        facts,
        target.embed.clone(),
        target.embed_norm.clone(),
        target.head.clone(),
        hot_ids.clone(),
    );

    let mut rng = Rng::new(99);
    let m = 4usize;
    let hidden: Vec<f32> = (0..(m + 1) * cfg.hidden)
        .map(|_| f32::from_bits(u32::from(rng.bf16(0.0, 1.0)) << 16))
        .collect();
    let hv = upload_f32(Elem::BF16, &hidden);
    let anchor_id = 251u32;
    let bufs = ReadoutBufs::alloc(backend().as_ref(), &cfg, m).unwrap();
    run(|b| gd.readout(b, &hot_target, &hv, anchor_id, &bufs).unwrap());

    let cand = read_u32(&bufs.cand);
    let hp = read_f32(&bufs.hp);
    let edges_gpu = read_f32(&bufs.edges);
    let k = cfg.selector_top_k;
    assert_eq!(cand.len(), m * k);
    for &c in &cand {
        assert!(
            hot_ids.contains(&c),
            "candidate {c} must be remapped to original vocab_id in hot_ids"
        );
    }
    // Verify edges.metal looked up pred_cb/succ_cb using the remapped original vocab_ids!
    for s in 0..m {
        for p in 0..k {
            let pred = if s == 0 {
                anchor_id
            } else {
                cand[(s - 1) * k + p]
            };
            for c in 0..k {
                let want_e = edge(
                    &twin.w,
                    pred,
                    &hp[s * cfg.selector_rank..(s + 1) * cfg.selector_rank],
                    cand[s * k + c],
                );
                let got_e = edges_gpu[(s * k + p) * k + c];
                assert_eq!(
                    got_e.to_bits(),
                    want_e.to_bits(),
                    "edge mismatch at slot {s} pred {p} cand {c}: {got_e} vs {want_e}"
                );
            }
        }
    }

    // Also verify `GpuDrafter::with_hot_head` path produces bit-exact cand and edges when target
    // itself exposes no hot head.
    struct PlainFallbackTarget(TargetFacts);
    impl DraftTarget for PlainFallbackTarget {
        fn facts(&self) -> &TargetFacts {
            &self.0
        }
        fn embed(&self, _: &[u32]) -> Vec<f32> {
            unreachable!()
        }
        fn head_logits(&self, _: &[f32], _: usize) -> Vec<f32> {
            unreachable!()
        }
    }
    impl DraftTargetGpu<B> for PlainFallbackTarget {
        fn head_gpu(
            &self,
            _: &Ops<B>,
            _: &mut MetalBatch,
            _: &V,
            _: u32,
            _: &V,
        ) -> Result<(), OpsError> {
            unreachable!("must use drafter.hot_head")
        }
    }
    let dw2 = DeviceWeights::from_bits_i8(backend().as_ref(), &cfg, |name| {
        tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("{name}"))
            .2
            .clone()
    })
    .unwrap();
    let attached = Arc::new(AttachedHotHead {
        w: hot_target.hot_w_v.clone(),
        s: hot_target.hot_s_v.clone(),
        ids: hot_target.hot_ids_v.clone(),
        hot_n: hot_ids.len(),
        in_features: cfg.hidden as u32,
    });
    let gd2 = GpuDrafter::new(kit(), cfg.clone(), dw2).with_hot_head(attached);
    gd2.warm_decode_pipelines().unwrap();
    let bufs2 = ReadoutBufs::alloc(backend().as_ref(), &cfg, m).unwrap();
    let plain_t = PlainFallbackTarget(inkling_like_facts());
    run(|b| gd2.readout(b, &plain_t, &hv, anchor_id, &bufs2).unwrap());
    assert_eq!(read_u32(&bufs2.cand), cand);
    assert_eq!(read_f32(&bufs2.edges), edges_gpu);
}

#[test]
fn hot_vocab_admission_validates_and_auto_discovers() {
    assert_eq!(
        HotVocab::admit(b"[0, 5, 9]", 10).unwrap().ids,
        vec![0, 5, 9]
    );
    assert!(matches!(
        HotVocab::admit(b"[]", 10),
        Err(Refusal::HotVocab(_))
    ));
    assert!(matches!(
        HotVocab::admit(b"[1, 2, 1]", 10),
        Err(Refusal::HotVocab(_))
    ));
    assert!(matches!(
        HotVocab::admit(b"[0, 10]", 10),
        Err(Refusal::HotVocab(_))
    ));
    assert!(matches!(
        HotVocab::admit(b"[0, 1, 2, 3, 4]", 4),
        Err(Refusal::HotVocab(_))
    ));
    assert!(matches!(
        HotVocab::admit(b"{\"not\": \"array\"}", 10),
        Err(Refusal::HotVocab(_))
    ));

    // Disk auto-discovery: absent -> None, valid -> Some, duplicate -> Refusal::HotVocab.
    let facts = inkling_like_facts();
    let cfg_val = dflash::testkit::tiny::config_json(&dflash::testkit::tiny::TINY_PIN, &facts);
    let cfg = dflash::testkit::tiny::tiny_config(&facts);
    let tensors = random_tensors(&cfg, 123);
    let dir = tempfile::tempdir().unwrap();
    write_drafter(dir.path(), &cfg_val, &tensors, "BF16");

    let loaded_absent = load_drafter(dir.path(), &dflash::testkit::tiny::TINY_PIN, &facts).unwrap();
    assert!(loaded_absent.hot_vocab.is_none());

    std::fs::write(dir.path().join("hot_vocab.json"), b"[1, 42, 100, 299]").unwrap();
    let loaded_present =
        load_drafter(dir.path(), &dflash::testkit::tiny::TINY_PIN, &facts).unwrap();
    assert_eq!(
        loaded_present.hot_vocab.as_ref().unwrap().ids,
        vec![1, 42, 100, 299]
    );

    std::fs::write(dir.path().join("hot_vocab.json"), b"[1, 42, 42]").unwrap();
    let err = load_drafter(dir.path(), &dflash::testkit::tiny::TINY_PIN, &facts).unwrap_err();
    assert!(matches!(err, Refusal::HotVocab(_)), "got {err:?}");
}

#[test]
fn nax_kernels_and_fused_mlp_match_f64_and_simd_when_available() {
    let k_nax = kit().with_nax(true);
    let k_simd = kit().with_nax(false);
    if !k_nax.hw_has_nax() {
        return;
    }
    assert!(k_nax.has_nax() && k_nax.has_body_nax() && k_nax.has_head_nax());
    assert!(!k_simd.has_nax() && !k_simd.has_body_nax() && !k_simd.has_head_nax());

    let mut rng = Rng::new(0x4A_4A);

    // 1. `matmul_i8_row_nax` across TM=8 (rows<=8) and TM=16 (rows>8) + edge tiles vs CPU f64.
    for (rows, out_f, in_f) in [
        (1usize, 64usize, 64usize),
        (4, 63, 96),
        (8, 128, 128),
        (9, 65, 256),
        (16, 128, 256),
        (24, 100, 128),
    ] {
        let sd = 1.0 / (in_f as f64).sqrt();
        let w_bits: Vec<u16> = (0..out_f * in_f).map(|_| rng.bf16(0.0, sd)).collect();
        let (w_i8_bytes, s_f16_bytes) = quantize_row_i8(&host::u16_bytes(&w_bits), out_f, in_f);
        let s_f32 = host::decode_f32(Elem::F16, &s_f16_bytes);
        let x_bits: Vec<u16> = (0..rows * in_f).map(|_| rng.bf16(0.0, 1.0)).collect();
        let x_f32: Vec<f32> = x_bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();

        let w_v = upload_raw(Elem::U8, out_f * in_f, &w_i8_bytes);
        let s_v = upload_raw(Elem::F16, out_f, &s_f16_bytes);
        let x_v = upload_f32(Elem::BF16, &x_f32);
        let y_nax = zeros(Elem::BF16, rows * out_f);
        run(|b| {
            kernels::matmul_i8_row_nax(
                &k_nax,
                b,
                &w_v,
                &s_v,
                out_f as u32,
                in_f as u32,
                &x_v,
                rows as u32,
                &y_nax,
            )
            .unwrap()
        });
        let got = read_f32(&y_nax);

        let mut ref_bf16 = Vec::with_capacity(rows * out_f);
        for r in 0..rows {
            let xr = &x_f32[r * in_f..(r + 1) * in_f];
            for o in 0..out_f {
                let wr = &w_i8_bytes[o * in_f..(o + 1) * in_f];
                let mut dot = 0.0f64;
                for k in 0..in_f {
                    dot += f64::from(xr[k]) * f64::from(wr[k] as i8);
                }
                let b16 = ops::cpu::bf16_bits_from_f64(dot * f64::from(s_f32[o]));
                ref_bf16.push(f32::from_bits(u32::from(b16) << 16));
            }
        }
        let err = rel_rms(&got, &ref_bf16);
        assert!(
            err <= 1e-5,
            "matmul_i8_row_nax ({rows}x{in_f}->{out_f}) f64 rel_rms {err:.3e} > 1e-5"
        );
    }

    // 2. Fused `gate_up_silu_i8_nax` is 0-ULP bit-exact to separate `matmul_i8_row_nax` + `silu_mul`.
    for (rows, out_f, in_f) in [(4usize, 128usize, 64usize), (8, 192, 128), (16, 129, 96)] {
        let sd = 1.0 / (in_f as f64).sqrt();
        let wg_bits: Vec<u16> = (0..out_f * in_f).map(|_| rng.bf16(0.0, sd)).collect();
        let wu_bits: Vec<u16> = (0..out_f * in_f).map(|_| rng.bf16(0.0, sd)).collect();
        let (wg_b, sg_b) = quantize_row_i8(&host::u16_bytes(&wg_bits), out_f, in_f);
        let (wu_b, su_b) = quantize_row_i8(&host::u16_bytes(&wu_bits), out_f, in_f);
        let x_f32: Vec<f32> = (0..rows * in_f)
            .map(|_| f32::from_bits(u32::from(rng.bf16(0.0, 1.0)) << 16))
            .collect();

        let wg_v = upload_raw(Elem::U8, out_f * in_f, &wg_b);
        let sg_v = upload_raw(Elem::F16, out_f, &sg_b);
        let wu_v = upload_raw(Elem::U8, out_f * in_f, &wu_b);
        let su_v = upload_raw(Elem::F16, out_f, &su_b);
        let x_v = upload_f32(Elem::BF16, &x_f32);
        let g_v = zeros(Elem::BF16, rows * out_f);
        let u_v = zeros(Elem::BF16, rows * out_f);
        let mid_unfused = zeros(Elem::BF16, rows * out_f);
        let mid_fused = zeros(Elem::BF16, rows * out_f);

        run(|b| {
            kernels::matmul_i8_row_nax(
                &k_nax,
                b,
                &wg_v,
                &sg_v,
                out_f as u32,
                in_f as u32,
                &x_v,
                rows as u32,
                &g_v,
            )
            .unwrap();
            kernels::matmul_i8_row_nax(
                &k_nax,
                b,
                &wu_v,
                &su_v,
                out_f as u32,
                in_f as u32,
                &x_v,
                rows as u32,
                &u_v,
            )
            .unwrap();
            kernels::silu_mul(&k_nax, b, &g_v, &u_v, &mid_unfused).unwrap();
            kernels::gate_up_silu_i8_nax(
                &k_nax,
                b,
                &wg_v,
                &sg_v,
                &wu_v,
                &su_v,
                out_f as u32,
                in_f as u32,
                &x_v,
                rows as u32,
                &mid_fused,
            )
            .unwrap();
        });
        let bits_unfused: Vec<u32> = read_f32(&mid_unfused).iter().map(|v| v.to_bits()).collect();
        let bits_fused: Vec<u32> = read_f32(&mid_fused).iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            bits_fused, bits_unfused,
            "gate_up_silu_i8_nax ({rows}x{in_f}->{out_f}) must be 0-ULP identical to unfused"
        );
    }

    // 3. `head_q4_hot_nax` across F16 and BF16, TM=8 and TM=16, inline & pre-bias (hot_n >= 1024),
    // non-multiple-of-64 hot_n vs f64.
    for elem in [Elem::F16, Elem::BF16] {
        for (rows, hot_n, in_f) in [
            (4usize, 65usize, 128usize),
            (8, 128, 256),
            (15, 193, 192),
            (12, 1089, 256),
        ] {
            let sd = 1.0 / (in_f as f64).sqrt();
            let w_f32: Vec<f32> = (0..hot_n * in_f)
                .map(|_| f32::from_bits(u32::from(rng.bf16(0.0, sd)) << 16))
                .collect();
            let (w_q4, s_f16) = encode_q4_rows(&w_f32, hot_n, in_f);
            let s_f32 = host::decode_f32(Elem::F16, &s_f16);
            let x_raw: Vec<f32> = (0..rows * in_f).map(|_| rng.normal() as f32).collect();
            let x_bytes = host::encode_f32(elem, &x_raw);
            let x_q = host::decode_f32(elem, &x_bytes);

            let w_v = upload_raw(Elem::U8, hot_n * (in_f / 2), &w_q4);
            let s_v = upload_raw(Elem::F16, hot_n, &s_f16);
            let x_v = upload_raw(elem, rows * in_f, &x_bytes);
            let y_nax = zeros(Elem::F32, rows * hot_n);

            run(|b| {
                kernels::head_q4_hot_nax(
                    &k_nax,
                    b,
                    &w_v,
                    &s_v,
                    hot_n as u32,
                    in_f as u32,
                    &x_v,
                    rows as u32,
                    &y_nax,
                )
                .unwrap()
            });
            let got = read_f32(&y_nax);
            let mut want = Vec::with_capacity(rows * hot_n);
            for r in 0..rows {
                let xr = &x_q[r * in_f..(r + 1) * in_f];
                for o in 0..hot_n {
                    let wr = &w_q4[o * (in_f / 2)..(o + 1) * (in_f / 2)];
                    let mut dot = 0.0f64;
                    for (j, &byte) in wr.iter().enumerate() {
                        let q0 = f64::from(((byte & 0x0F) as i8) - 8) + 0.5;
                        let q1 = f64::from(((byte >> 4) as i8) - 8) + 0.5;
                        dot += f64::from(xr[2 * j]) * q0 + f64::from(xr[2 * j + 1]) * q1;
                    }
                    want.push((dot * f64::from(s_f32[o])) as f32);
                }
            }
            let err = rel_rms(&got, &want);
            assert!(
                err <= 1e-5,
                "head_q4_hot_nax ({elem:?} {rows}x{in_f}->{hot_n}) rel_rms {err:.3e} > 1e-5"
            );
        }
    }

    // 4. Full `GpuDrafter` INT8 block NAX vs SIMD parity on rows=8.
    let facts = inkling_like_facts();
    let (mut twin, target) = tiny_twin(facts, 108);
    let cfg = twin.cfg.clone();
    let tensors = random_tensors(&cfg, 108);
    let load_i8 = || {
        DeviceWeights::from_bits_i8(backend().as_ref(), &cfg, |name| {
            tensors
                .iter()
                .find(|t| t.0 == name)
                .unwrap_or_else(|| panic!("{name}"))
                .2
                .clone()
        })
        .unwrap()
    };
    let gd_nax = GpuDrafter::new(k_nax, cfg.clone(), load_i8());
    let gd_simd = GpuDrafter::new(k_simd, cfg.clone(), load_i8());
    gd_nax.warm_decode_pipelines().unwrap();
    gd_simd.warm_decode_pipelines().unwrap();

    let mut ring_nax = gd_nax.new_ring().unwrap();
    let mut ring_simd = gd_simd.new_ring().unwrap();
    let tp: Vec<f32> = (0..10u64).flat_map(|p| target.taps(p)).collect();
    let tp_v = upload_f32(Elem::BF16, &tp);
    run(|b| {
        gd_nax.append(b, &mut ring_nax, &tp_v, 10, 0).unwrap();
        gd_simd.append(b, &mut ring_simd, &tp_v, 10, 0).unwrap();
    });
    for p in 0..10u64 {
        let row = &tp[p as usize * cfg.tap_row()..(p as usize + 1) * cfg.tap_row()];
        twin.commit_taps(p, row);
    }
    let x0 = twin.block_input(&target, 5);
    let want_twin = block(&cfg, &twin.w, &twin.ring, &x0, 10);
    let xv = upload_f32(Elem::BF16, &x0);
    let out_nax = zeros(Elem::BF16, cfg.block_size * cfg.hidden);
    let out_simd = zeros(Elem::BF16, cfg.block_size * cfg.hidden);
    run(|b| {
        gd_nax
            .block(
                b,
                &ring_nax,
                &xv,
                cfg.block_size,
                cfg.block_size,
                10,
                &out_nax,
            )
            .unwrap();
        gd_simd
            .block(
                b,
                &ring_simd,
                &xv,
                cfg.block_size,
                cfg.block_size,
                10,
                &out_simd,
            )
            .unwrap();
    });
    let g_nax = read_f32(&out_nax);
    let g_simd = read_f32(&out_simd);
    assert!(rel_rms(&g_nax, &want_twin) <= 0.05);
    let err_nax_simd = rel_rms(&g_nax, &g_simd);
    assert!(
        err_nax_simd <= 1e-4,
        "NAX vs SIMD block rel_rms {err_nax_simd:.3e} > 1e-4"
    );
}

/// Synthetic M5 Max DFlash2 `rows=8` latency microbenchmark (exact Inkling 2 Mini drafter
/// geometry: 5 layers, `D=2304`, `inter=6912`, `heads=32`, `kv_heads=8`, `hd=128`, `rows=8`,
/// `64K` Q4 head), comparing `SIMD` vs `body-NAX + head-SIMD` vs `body-NAX + head-NAX`.
#[test]
#[ignore]
fn bench_dflash2_rows8_simd_vs_nax() {
    use dflash::config::DrafterConfig;
    use dflash::forward::{DrafterMat, LayerW};
    use dflash::{GpuRing, Softcap, SoftcapMode};
    use ops::PlainWeight;
    use std::time::Instant;

    let b = backend();
    let k_base = kit();
    assert!(
        k_base.hw_has_nax(),
        "bench_dflash2_rows8_simd_vs_nax requires Apple M5 NAX silicon"
    );

    let h = 2304usize;
    let inter = 6912usize;
    let heads = 32usize;
    let kv_heads = 8usize;
    let head_dim = 128usize;
    let rows = 8usize;
    let m_readout = 7usize;
    let hot_n = 65_536usize;
    let rank = 256usize;
    let cfg = DrafterConfig {
        num_layers: 5,
        hidden: h,
        intermediate: inter,
        heads,
        kv_heads,
        head_dim,
        sliding_window: 2048,
        rope_theta: 10_000.0,
        rms_eps: 1e-6,
        tap_ids: vec![5, 23, 41, 48],
        mask_id: 200_056,
        block_size: rows,
        conv_group: 16,
        selector_rank: rank,
        selector_top_k: 16,
        softcap: Some(Softcap {
            cap: 30.0,
            mode: SoftcapMode::AfterCorrection,
        }),
        is_causal: false,
        vocab_size: hot_n,
        valid_vocab: hot_n,
    };

    let mut rng = Rng::new(0xD5_2026);
    let mut alloc_bf16 = |len: usize| -> V {
        let mut bytes = vec![0u8; len * 2];
        for (i, ch) in bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let v = if i < 2048 {
                rng.bf16(0.0, 0.02)
            } else {
                0x3C00u16
            };
            ch.copy_from_slice(&v.to_le_bytes());
        }
        let buf = b
            .alloc((bytes.len() as u64).max(4), BufKind::Weights)
            .unwrap();
        b.write(&buf, 0, &bytes).unwrap();
        View::new(buf, Elem::BF16, len as u64)
    };
    let alloc_i8 = |out_f: usize, in_f: usize| -> DrafterMat<B> {
        let w_len = out_f * in_f;
        let mut w_bytes = vec![0u8; w_len];
        for (i, byte) in w_bytes.iter_mut().enumerate() {
            *byte = ((i as u32).wrapping_mul(29) % 127) as u8;
        }
        let s_bytes = host::encode_f32(Elem::F16, &vec![0.01f32; out_f]);
        let wb = b.alloc(w_len as u64, BufKind::Weights).unwrap();
        let sb = b.alloc((out_f * 2) as u64, BufKind::Weights).unwrap();
        b.write(&wb, 0, &w_bytes).unwrap();
        b.write(&sb, 0, &s_bytes).unwrap();
        DrafterMat::Int8 {
            w: View::new(wb, Elem::U8, w_len as u64),
            s: View::new(sb, Elem::F16, out_f as u64),
            out_features: out_f as u32,
            in_features: in_f as u32,
        }
    };

    let mut build_weights = || -> DeviceWeights<B> {
        let crows = cfg.conv_projection_rows();
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            layers.push(LayerW {
                input_norm: alloc_bf16(h),
                post_norm: alloc_bf16(h),
                q: alloc_i8(cfg.q_width(), h),
                k: alloc_i8(cfg.kv_width(), h),
                v: alloc_i8(cfg.kv_width(), h),
                o: alloc_i8(h, cfg.q_width()),
                q_norm: alloc_bf16(head_dim),
                k_norm: alloc_bf16(head_dim),
                gate: alloc_i8(inter, h),
                up: alloc_i8(inter, h),
                down: alloc_i8(h, inter),
                attn_base: alloc_bf16(4 * h),
                attn_proj: alloc_i8(crows, h),
                mlp_base: alloc_bf16(4 * h),
                mlp_proj: alloc_i8(crows, h),
            });
        }
        DeviceWeights {
            fc: alloc_i8(h, cfg.tap_row()),
            hidden_norm: alloc_bf16(h),
            norm: alloc_bf16(h),
            layers,
            hidden_projection: PlainWeight {
                w: alloc_bf16(rank * h),
                groups: 1,
                out_features: rank as u32,
                in_features: h as u32,
            },
            pred_cb: alloc_bf16(hot_n * rank),
            succ_cb: alloc_bf16(hot_n * rank),
            bytes: 0,
        }
    };

    let w_q4_bytes = vec![0x78u8; hot_n * (h / 2)];
    let s_q4_bytes = host::encode_f32(Elem::F16, &vec![0.02f32; hot_n]);
    let w_q4 = upload_raw(Elem::U8, w_q4_bytes.len(), &w_q4_bytes);
    let s_q4 = upload_raw(Elem::F16, hot_n, &s_q4_bytes);
    let x0_v = upload_f32(Elem::BF16, &vec![0.1f32; rows * h]);
    let x_head_f16 = upload_f32(Elem::F16, &vec![0.1f32; m_readout * h]);
    let out_blk = zeros(Elem::BF16, rows * h);
    let out_logits = zeros(Elem::F32, m_readout * hot_n);

    let mut gd = GpuDrafter::new(k_base.clone(), cfg.clone(), build_weights());
    let mut ring = GpuRing::new(b.as_ref(), &cfg).unwrap();
    let tp_v = upload_f32(Elem::BF16, &vec![0.05f32; 128 * cfg.tap_row()]);
    run(|batch| gd.append(batch, &mut ring, &tp_v, 128, 0).unwrap());

    let cand_v = zeros(Elem::U32, m_readout * cfg.selector_top_k);
    let unary_v = zeros(Elem::F32, m_readout * cfg.selector_top_k);
    let warmup = 10usize;
    let iters = 50usize;

    for (label, k_mode) in [
        (
            "SIMD (body=SIMD, head=SIMD)",
            k_base.clone().with_nax(false),
        ),
        (
            "Body-SIMD + Head-NAX (default)",
            k_base.clone().with_body_nax(false).with_head_nax(true),
        ),
        (
            "Body-NAX + Head-SIMD",
            k_base.clone().with_body_nax(true).with_head_nax(false),
        ),
        (
            "Full-NAX (body=NAX, head=NAX)",
            k_base.clone().with_nax(true),
        ),
    ] {
        gd.kit = k_mode;
        gd.warm_decode_pipelines().unwrap();
        {
            let r = m_readout as u32;
            let mut batch = b.begin();
            kernels::head_q4_hot(
                &gd.kit,
                &mut batch,
                &w_q4,
                &s_q4,
                hot_n as u32,
                h as u32,
                &x_head_f16,
                r,
                &out_logits,
            )
            .unwrap();
            kernels::top_vocab_strided(
                &gd.kit,
                &mut batch,
                &out_logits,
                r,
                hot_n as u32,
                hot_n as u32,
                cfg.selector_top_k as u32,
                &cand_v,
                &unary_v,
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();
        }

        for _ in 0..warmup {
            run(|batch| {
                gd.block(batch, &ring, &x0_v, rows, rows, 128, &out_blk)
                    .unwrap();
                kernels::head_q4_hot(
                    &gd.kit,
                    batch,
                    &w_q4,
                    &s_q4,
                    hot_n as u32,
                    h as u32,
                    &x_head_f16,
                    m_readout as u32,
                    &out_logits,
                )
                .unwrap();
                kernels::top_vocab_strided(
                    &gd.kit,
                    batch,
                    &out_logits,
                    m_readout as u32,
                    hot_n as u32,
                    hot_n as u32,
                    cfg.selector_top_k as u32,
                    &cand_v,
                    &unary_v,
                )
                .unwrap();
            });
        }

        let mut blk_times = Vec::with_capacity(iters);
        let mut head_times = Vec::with_capacity(iters);
        let mut tot_times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            run(|batch| {
                gd.block(batch, &ring, &x0_v, rows, rows, 128, &out_blk)
                    .unwrap();
            });
            blk_times.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            run(|batch| {
                kernels::head_q4_hot(
                    &gd.kit,
                    batch,
                    &w_q4,
                    &s_q4,
                    hot_n as u32,
                    h as u32,
                    &x_head_f16,
                    m_readout as u32,
                    &out_logits,
                )
                .unwrap();
            });
            head_times.push(t1.elapsed().as_secs_f64() * 1000.0);

            let t2 = Instant::now();
            run(|batch| {
                gd.block(batch, &ring, &x0_v, rows, rows, 128, &out_blk)
                    .unwrap();
                kernels::head_q4_hot(
                    &gd.kit,
                    batch,
                    &w_q4,
                    &s_q4,
                    hot_n as u32,
                    h as u32,
                    &x_head_f16,
                    m_readout as u32,
                    &out_logits,
                )
                .unwrap();
                kernels::top_vocab_strided(
                    &gd.kit,
                    batch,
                    &out_logits,
                    m_readout as u32,
                    hot_n as u32,
                    hot_n as u32,
                    cfg.selector_top_k as u32,
                    &cand_v,
                    &unary_v,
                )
                .unwrap();
            });
            tot_times.push(t2.elapsed().as_secs_f64() * 1000.0);
        }
        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        eprintln!(
            "[DFlash2 rows=8 bench] {label}: block={:.3} ms, head_64k_q4={:.3} ms, full_draft={:.3} ms",
            median(&mut blk_times),
            median(&mut head_times),
            median(&mut tot_times)
        );
    }
}
