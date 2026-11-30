#![cfg(target_os = "macos")]
//! Batched multi-slot DFlash2 tests (`T3` `dflash-batch`):
//! - `conv2tap_batched` bit-exactness across `C = 2, 4, 8, 16` slots (`res = None` and `Some`).
//! - `matmul_bf16` for `rows > 16` (`17..=128`) against CPU twin and `TR = 8` 0-ULP row invariance.
//! - `GpuDrafter::block_batch` (`C = 1, 2, 4, 8, 16`, uniform and ragged `out_rows`, mixed rings,
//!   `BF16` and `INT8` weights) vs sequential 1-slot `GpuDrafter::block`.
//! - `GpuDrafter::draft_lattices_batch_into_after` (`C = 1, 2, 4, 8, 16`, `BF16`, `INT8`, and
//!   `HotVocab Q4` both on target and via `with_hot_head`) vs sequential `draft_lattice_into_after`.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use dflash::forward::DrafterWeightDtype;
use dflash::kernels::{self, Kit};
use dflash::select::{DraftBufs, PairDraftIn};
use dflash::testkit::Rng;
use dflash::testkit::tiny::{inkling_like_facts, random_tensors, raw_uncapped_facts, tiny_config};
use dflash::testkit::{TinyGpuTarget, TinyTarget};
use dflash::{DeviceWeights, DraftTarget, GpuDrafter, GpuRing, HotHead, TargetFacts};
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, MetalBatch, ScratchPool, View, metal};
use ops::{Ops, OpsError, PlainWeight};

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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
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

fn make_drafter(
    facts: &TargetFacts,
    seed: u64,
    dtype: DrafterWeightDtype,
) -> (TinyTarget, TinyGpuTarget<B>, GpuDrafter<B>) {
    let cfg = tiny_config(facts);
    let target = TinyTarget::new(facts.clone(), seed);
    let tensors = random_tensors(&cfg, seed);
    let w = DeviceWeights::upload_with_dtype(backend().as_ref(), &cfg, dtype, |name| {
        let bits = &tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
            .2;
        Cow::Owned(host::u16_bytes(bits))
    })
    .unwrap();
    let gtarget = TinyGpuTarget::new(backend().as_ref(), target.clone()).unwrap();
    let gd = GpuDrafter::new(kit(), cfg, w);
    gd.warm_decode_pipelines().unwrap();
    (target, gtarget, gd)
}

fn setup_rings(
    gd: &GpuDrafter<B>,
    target: &TinyTarget,
    n_slots: usize,
) -> (Vec<GpuRing<B>>, Vec<u64>) {
    let mut rings = Vec::with_capacity(n_slots);
    let mut anchors = Vec::with_capacity(n_slots);
    for s in 0..n_slots {
        let mut ring = gd.new_ring().unwrap();
        let (fill, gap) = match s % 4 {
            0 => (0usize, 0u64),                 // empty ring
            1 => (12usize, 0u64),                // partial ring
            2 => (gd.cfg.ring_rows() + 5, 0u64), // wrapped full ring
            _ => (7usize, 3u64),                 // gap (drafts blind)
        };
        if fill > 0 {
            let p0 = 100 * (s as u64) + 7;
            let tp: Vec<f32> = (0..fill as u64)
                .flat_map(|i| target.taps(p0 + i + (s as u64 * 10_000)))
                .collect();
            let tv = upload_f32(Elem::BF16, &tp);
            run(|b| gd.append(b, &mut ring, &tv, fill, p0).unwrap());
            anchors.push(p0 + fill as u64 + gap);
        } else {
            anchors.push(s as u64 * 5);
        }
        rings.push(ring);
    }
    (rings, anchors)
}

fn encode_q4_rows(w_f32: &[f32], out_f: usize, in_f: usize) -> (Vec<u8>, Vec<u8>) {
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
            w_q4.push(((q0 + 8) as u8 & 0x0F) | (((q1 + 8) as u8 & 0x0F) << 4));
        }
    }
    (w_q4, s_f16)
}

struct TestHotHead {
    w: V,
    s: V,
    ids: V,
    hot_n: usize,
    in_features: u32,
}

impl TestHotHead {
    fn from_target(target: &TinyTarget, hot_ids: Vec<u32>) -> Self {
        let h = target.facts.hidden;
        let hot_n = hot_ids.len();
        let mut rows = Vec::with_capacity(hot_n * h);
        for &id in &hot_ids {
            let v = id as usize;
            rows.extend_from_slice(&target.head[v * h..(v + 1) * h]);
        }
        let (w_q4, s_f16) = encode_q4_rows(&rows, hot_n, h);
        Self {
            w: upload_raw(Elem::U8, w_q4.len(), &w_q4),
            s: upload_raw(Elem::F16, hot_n, &s_f16),
            ids: upload_raw(Elem::U32, hot_n, &host::u32_bytes(&hot_ids)),
            hot_n,
            in_features: h as u32,
        }
    }
}

impl HotHead<B> for TestHotHead {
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
        let x = zeros(Elem::BF16, 8 * self.in_features as usize);
        let y = zeros(Elem::F32, 8 * self.hot_n);
        let id = zeros(Elem::U32, 16);
        let out_id = zeros(Elem::U32, 16);
        for r in 1u32..=8 {
            let mut batch = k.backend().begin();
            let xv = x.slice(0, u64::from(r) * u64::from(self.in_features));
            let yv = y.slice(0, u64::from(r) * self.hot_n as u64);
            kernels::head_q4_hot(
                k,
                &mut batch,
                &self.w,
                &self.s,
                self.hot_n as u32,
                self.in_features,
                &xv,
                r,
                &yv,
            )?;
            kernels::remap_ids(
                k,
                &mut batch,
                &id,
                &self.ids,
                16,
                self.hot_n as u32,
                &out_id,
            )?;
            drop(batch);
        }
        Ok(())
    }
}

#[test]
fn conv2tap_batched_is_bit_exact_to_per_slot_conv2tap() {
    let mut rng = Rng::new(0xC0_27);
    let hidden = 64usize;
    let group = 16usize;
    let groups = hidden / group;
    for (n_slots, slot_rows) in [(2usize, 8usize), (4, 8), (8, 8), (16, 4), (16, 8)] {
        let tot = n_slots * slot_rows;
        let x_f: Vec<f32> = (0..tot * hidden).map(|_| rng.normal() as f32).collect();
        let d_f: Vec<f32> = (0..tot * 4 * groups).map(|_| rng.normal() as f32).collect();
        let b_f: Vec<f32> = (0..4 * hidden).map(|_| rng.normal() as f32).collect();
        let r_f: Vec<f32> = (0..tot * hidden).map(|_| rng.normal() as f32).collect();

        let xv = upload_f32(Elem::BF16, &x_f);
        let dv = upload_f32(Elem::BF16, &d_f);
        let bv = upload_f32(Elem::BF16, &b_f);
        let rv = upload_f32(Elem::BF16, &r_f);

        for side in [0u32, 1] {
            for with_res in [false, true] {
                let out_batched = zeros(Elem::BF16, tot * hidden);
                let out_solo = zeros(Elem::BF16, tot * hidden);
                run(|b| {
                    kernels::conv2tap_batched(
                        &kit(),
                        b,
                        &xv,
                        tot as u32,
                        slot_rows as u32,
                        hidden as u32,
                        group as u32,
                        &dv,
                        &bv,
                        side,
                        with_res.then_some(&rv),
                        &out_batched,
                    )
                    .unwrap();
                    for s in 0..n_slots {
                        let x_off = (s * slot_rows * hidden) as u64;
                        let d_off = (s * slot_rows * 4 * groups) as u64;
                        let r_slice = rv.slice(x_off, (slot_rows * hidden) as u64);
                        kernels::conv2tap(
                            &kit(),
                            b,
                            &xv.slice(x_off, (slot_rows * hidden) as u64),
                            slot_rows as u32,
                            hidden as u32,
                            group as u32,
                            &dv.slice(d_off, (slot_rows * 4 * groups) as u64),
                            &bv,
                            side,
                            with_res.then_some(&r_slice),
                            &out_solo.slice(x_off, (slot_rows * hidden) as u64),
                        )
                        .unwrap();
                    }
                });
                assert_eq!(
                    bits(&read_f32(&out_batched)),
                    bits(&read_f32(&out_solo)),
                    "conv2tap_batched mismatch C={n_slots} slot_rows={slot_rows} side={side} res={with_res}"
                );
            }
        }
    }
}

#[test]
fn matmul_bf16_large_rows_matches_cpu_and_row_invariant() {
    let mut rng = Rng::new(0xBF16_0064);
    for (rows, out_f, in_f) in [
        (17usize, 64usize, 128usize),
        (32, 96, 256),
        (64, 128, 128),
        (128, 63, 256),
        (24, 64, 96), // non-128-multiple fallback to ops::matmul
    ] {
        let sd = 1.0 / (in_f as f64).sqrt();
        let w_f32: Vec<f32> = (0..out_f * in_f)
            .map(|_| f32::from_bits(u32::from(rng.bf16(0.0, sd)) << 16))
            .collect();
        let x_f32: Vec<f32> = (0..rows * in_f)
            .map(|_| f32::from_bits(u32::from(rng.bf16(0.0, 1.0)) << 16))
            .collect();

        let pw = PlainWeight {
            w: upload_f32(Elem::BF16, &w_f32),
            groups: 1,
            out_features: out_f as u32,
            in_features: in_f as u32,
        };
        let xv = upload_f32(Elem::BF16, &x_f32);
        let yv = zeros(Elem::BF16, rows * out_f);
        run(|b| kernels::matmul_bf16(&kit(), b, &pw, &xv, rows as u32, &yv).unwrap());
        let got = read_f32(&yv);

        let want_cpu = ops::cpu::matmul(&w_f32, 1, out_f, in_f, &x_f32, rows, Elem::BF16);
        let err = rel_rms(&got, &want_cpu);
        assert!(
            err <= 1e-4,
            "matmul_bf16 ({rows}x{in_f}->{out_f}) rel_rms {err:.3e} > 1e-4"
        );

        // Verify 0-ULP row invariance against a 17-row slice (both use the >16 path).
        let y17 = zeros(Elem::BF16, 17 * out_f);
        run(|b| {
            kernels::matmul_bf16(&kit(), b, &pw, &xv.slice(0, (17 * in_f) as u64), 17, &y17)
                .unwrap()
        });
        assert_eq!(
            bits(&got[..17 * out_f]),
            bits(&read_f32(&y17)),
            "matmul_bf16 ({rows}x{in_f}->{out_f}) row invariance vs rows=17"
        );
    }
}

#[test]
fn block_batch_matches_single_slot_block_bf16_and_int8() {
    for dtype in [DrafterWeightDtype::Bf16, DrafterWeightDtype::Int8] {
        for facts in [inkling_like_facts(), raw_uncapped_facts()] {
            let (target, _, gd) = make_drafter(&facts, 17, dtype);
            let h = gd.cfg.hidden;
            let block_rows = gd.cfg.block_size;

            // Cover C = 1, 2, 4, 8 (up to 64 rows) and C = 16 (128 rows, 64 out_rows),
            // both uniform and ragged `out_rows`.
            let cases: Vec<(usize, Vec<usize>)> = vec![
                (1, vec![8]),
                (2, vec![8, 8]),
                (2, vec![7, 3]),
                (4, vec![8, 8, 8, 8]),
                (4, vec![8, 2, 6, 4]),
                (8, vec![8; 8]),
                (8, vec![8, 7, 6, 5, 4, 3, 2, 1]),
                (16, vec![4; 16]),
            ];

            for (c, out_rs) in cases {
                assert_eq!(out_rs.len(), c);
                let (rings, anchors) = setup_rings(&gd, &target, c);
                let mut x0_host = Vec::with_capacity(c * block_rows * h);
                for s in 0..c {
                    let mut ids = vec![gd.cfg.mask_id; block_rows];
                    ids[0] = ((s * 37 + 11) % facts.valid_vocab) as u32;
                    x0_host.extend(target.embed(&ids));
                }
                let x0_v = upload_f32(Elem::BF16, &x0_host);

                let out_batched: Vec<V> =
                    out_rs.iter().map(|&r| zeros(Elem::BF16, r * h)).collect();
                let out_solo: Vec<V> = out_rs.iter().map(|&r| zeros(Elem::BF16, r * h)).collect();

                run(|b| {
                    let slots: Vec<(&GpuRing<B>, usize, u64, &V)> = (0..c)
                        .map(|s| (&rings[s], out_rs[s], anchors[s], &out_batched[s]))
                        .collect();
                    gd.block_batch(b, &x0_v, block_rows, &slots).unwrap();

                    for s in 0..c {
                        let xs = x0_v.slice((s * block_rows * h) as u64, (block_rows * h) as u64);
                        gd.block(
                            b,
                            &rings[s],
                            &xs,
                            block_rows,
                            out_rs[s],
                            anchors[s],
                            &out_solo[s],
                        )
                        .unwrap();
                    }
                });

                for s in 0..c {
                    let got = read_f32(&out_batched[s]);
                    let want = read_f32(&out_solo[s]);
                    let err = rel_rms(&got, &want);
                    assert!(
                        err <= 1e-4,
                        "block_batch dtype={dtype:?} C={c} slot={s} rel_rms={err:.3e}"
                    );
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "block_batch dtype={dtype:?} C={c} slot={s} must be 0-ULP vs single block"
                    );
                }
            }
        }
    }
}

#[test]
fn draft_lattices_batch_matches_sequential_bf16_int8_and_hot_q4() {
    let facts = inkling_like_facts();
    let hot_ids: Vec<u32> = (4..292).step_by(3).collect();

    for (label, dtype, use_hot) in [
        ("bf16-full", DrafterWeightDtype::Bf16, false),
        ("int8-full", DrafterWeightDtype::Int8, false),
        ("int8-hot-q4", DrafterWeightDtype::Int8, true),
    ] {
        let (target, gtarget, mut gd) = make_drafter(&facts, 2026, dtype);
        if use_hot {
            let hh = Arc::new(TestHotHead::from_target(&target, hot_ids.clone()));
            gd = gd.with_hot_head(hh);
            gd.warm_decode_pipelines().unwrap();
        }

        let cases: Vec<(usize, Vec<usize>)> = vec![
            (1, vec![7]),
            (2, vec![7, 5]),
            (4, vec![7, 7, 7, 7]),
            (4, vec![7, 3, 6, 2]),
            (8, vec![7; 8]),
            (8, vec![7, 6, 5, 4, 3, 2, 1, 7]),
            (16, vec![3; 16]),
        ];

        for (c, ms) in cases {
            let (rings, anchors) = setup_rings(&gd, &target, c);
            let bufs_batch: Vec<DraftBufs<B>> = (0..c)
                .map(|_| DraftBufs::alloc(backend().as_ref(), &gd.cfg).unwrap())
                .collect();
            let bufs_solo: Vec<DraftBufs<B>> = (0..c)
                .map(|_| DraftBufs::alloc(backend().as_ref(), &gd.cfg).unwrap())
                .collect();
            let roots: Vec<u32> = (0..c)
                .map(|s| ((s * 41 + 9) % facts.valid_vocab) as u32)
                .collect();

            let (lats_batch, _, prev_res) = gd
                .draft_lattices_batch_into_after(
                    &gtarget,
                    (0..c).map(|s| PairDraftIn {
                        ring: &rings[s],
                        bufs: &bufs_batch[s],
                        root: roots[s],
                        anchor: anchors[s],
                        m: ms[s],
                        prev: None,
                    }),
                )
                .unwrap();
            assert_eq!(lats_batch.len(), c);
            assert!(prev_res.into_iter().all(|r| r.is_ok()));

            for s in 0..c {
                let (lat_solo, _, pr) = gd
                    .draft_lattice_into_after(
                        &gtarget,
                        &rings[s],
                        &bufs_solo[s],
                        roots[s],
                        anchors[s],
                        ms[s],
                        None,
                    )
                    .unwrap();
                pr.unwrap();
                let lb = &lats_batch[s];
                assert_eq!(lb.m, lat_solo.m);
                assert_eq!(lb.k, lat_solo.k);
                assert_eq!(
                    lb.cand, lat_solo.cand,
                    "{label} C={c} slot={s}: cand mismatch"
                );
                let u_err = rel_rms(&lb.unary, &lat_solo.unary);
                assert!(
                    u_err <= 1e-4,
                    "{label} C={c} slot={s}: unary rel_rms={u_err:.3e}"
                );
                assert_eq!(
                    bits(&lb.unary),
                    bits(&lat_solo.unary),
                    "{label} C={c} slot={s}: unary bits mismatch"
                );
                assert_eq!(
                    bits(&lb.edges),
                    bits(&lat_solo.edges),
                    "{label} C={c} slot={s}: edges bits mismatch"
                );
                assert_eq!(
                    lb.best_chain().tokens,
                    lat_solo.best_chain().tokens,
                    "{label} C={c} slot={s}: greedy draft chain mismatch"
                );
            }
        }
    }
}
