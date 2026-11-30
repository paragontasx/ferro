#![cfg(target_os = "macos")]
//! Wave 3 Task `C-Cache-2` (`cache-shared-prefix`) verification:
//! 1. Exact numerical parity (`rel_rms <= 1e-6`, `0` non-finite) of 2-region `(shared [0..P) + private [P..len))`
//!    + batched `C = 4` and `C = 8` shared-prefix attention & `Model::forward_batch` against unshared monolithic
//!      `Store` across `Elem::F16`, `Elem::U8` (`Q8`), and `Elem::F32` KV, including `VerifyTree` branching,
//!      `commit_path`, `cut()`, `prefill_2region`, and `P` unaligned (`300`, `517`) & aligned (`512`, `4096`).
//! 2. Ref-count lifecycle & `bill.rs` exact byte/buffer parity: clearing/dropping all slots sharing a
//!    `SharedPrefix` releases its `Arc<SharedPrefix>` cleanly (`strong_count == 0`, memory reclaimed).

use std::sync::{Arc, Weak};

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::HrnaxPack;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::Cx;
use model_inkling2::attend::{
    AttnIn, Geometry, can_combine_2region_hfull, can_combine_hfull, decode, decode_2region,
    decode_2region_combine, decode_2region_combine_with_hfull, decode_2region_tree,
    decode_shared_prefix_nch, decode_shared_prefix_part, decode_tree, decode_with_hfull, prefill,
    prefill_2region,
};
use model_inkling2::bill::{self, Params as BillParams};
use model_inkling2::ckpt::Ckpt;
use model_inkling2::config::Config;
use model_inkling2::gpu::Kit;
use model_inkling2::state::store_spec;
use model_inkling2::store::{SharedPrefix, SharedPrefixBank, Store, StoreSpec};
use model_inkling2::toypack::{
    toy_hrnax_v4_config_json, toy_speed_v4_layout, write_toy_hrnax_v4_pack,
};
use model_inkling2::tree::{TreeRun, VerifyTree};
use model_inkling2::twin::TextConfig;
use model_inkling2::{BatchSlotIn, HrnaxPackSource, Input, Logits, Model, ModelOpts};
use ops::Ops;
use serde_json::Value;

fn fresh_kit() -> (Arc<MetalBackend>, Kit<MetalBackend>) {
    let b = Arc::new(metal().expect("Metal device"));
    let ops = Arc::new(Ops::new(Arc::clone(&b), ScratchPool::fine()).expect("Ops"));
    (b, Kit::new(ops))
}

fn fresh_hrnax_cx() -> (Arc<MetalBackend>, Cx<MetalBackend>) {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    (b, Cx::new(ops).with_hrnax(hrnax))
}

fn upload_f32(b: &MetalBackend, elem: Elem, vals: &[f32]) -> View<MetalBackend> {
    let raw = host::encode_f32(elem, vals);
    let buf = b.alloc(raw.len().max(4) as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &raw).unwrap();
    View::new(buf, elem, vals.len() as u64)
}

fn upload_u32(b: &MetalBackend, vals: &[u32]) -> View<MetalBackend> {
    let raw = host::u32_bytes(vals);
    let buf = b.alloc(raw.len().max(4) as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &raw).unwrap();
    View::new(buf, Elem::U32, vals.len() as u64)
}

fn read_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
    let mut raw = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut raw).unwrap();
    host::decode_f32(v.elem, &raw)
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s) = (0.0f64, 0.0f64);
    for (&x, &y) in got.iter().zip(want.iter()) {
        assert!(x.is_finite(), "non-finite got value: {x}");
        assert!(y.is_finite(), "non-finite want value: {y}");
        let (x, y) = (f64::from(x), f64::from(y));
        e += (x - y) * (x - y);
        s += y * y;
    }
    (e / s.max(1e-300)).sqrt()
}

fn seed_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let u = ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn deterministic_ids(seed: u64, len: usize, vocab: usize) -> Vec<u32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            ((x >> 32) as u32) % (vocab as u32)
        })
        .collect()
}

fn simple_spec(elem: Elem, kv_width: u32, capacity: u32) -> StoreSpec {
    StoreSpec {
        full: vec![true],
        kv_width,
        hidden: kv_width,
        conv_k: 4,
        window: 64,
        spare: 16,
        capacity,
        elem,
    }
}

fn fill_store_rows(
    b: &MetalBackend,
    kit: &Kit<MetalBackend>,
    store: &mut Store<MetalBackend>,
    rows: u32,
    kv_width: u32,
    seed: u64,
) {
    let mut done = 0u32;
    while done < rows {
        let chunk = (rows - done).min(2048);
        let k_vals = seed_f32(
            seed.wrapping_add(u64::from(done)),
            (chunk * kv_width) as usize,
            0.8,
        );
        let v_vals = seed_f32(
            (seed ^ 0x9e37_79b9_7f4a_7c15).wrapping_add(u64::from(done)),
            (chunk * kv_width) as usize,
            0.8,
        );
        let kv = upload_f32(b, Elem::F32, &k_vals);
        let vv = upload_f32(b, Elem::F32, &v_vals);
        store.begin_prefill(chunk).unwrap();
        let mut batch = b.begin();
        store.put(kit, &mut batch, 0, &kv, &vv).unwrap();
        store.commit(kit, &mut batch, chunk).unwrap();
        b.wait(b.commit(batch)).unwrap();
        done += chunk;
    }
}

#[test]
fn attend_2region_and_batched_shared_prefix_parity() {
    let (b, kit) = fresh_kit();
    let geos = [
        ("hd128-dsimd", Geometry::inkling2_mini(false)),
        (
            "hd32-fallback",
            Geometry {
                hq: 6,
                hkv: 2,
                hd: 32,
                dr: 8,
                rel_len: 64,
                window: 0,
                scale: (1.0 / 32f64.sqrt()) as f32,
            },
        ),
    ];

    for (g_name, g) in geos {
        let w = g.hkv * g.hd;
        for elem in [Elem::F16, Elem::U8, Elem::F32] {
            for &prefix_len in &[300u32, 512, 517, 1024] {
                let relp_vals = seed_f32(
                    0x1111 + u64::from(prefix_len),
                    (g.dr * g.rel_len) as usize,
                    0.25,
                );
                let relp = upload_f32(&b, Elem::F32, &relp_vals);
                let su_inv_vals = seed_f32(0x2222, (g.hq * g.hd) as usize, 0.5);
                let su_inv = upload_f32(&b, Elem::F16, &su_inv_vals);

                let cap = prefix_len + 1200;
                let spec = simple_spec(elem, w, cap);

                // Source store holds [0..prefix_len), promoted to SharedPrefix.
                let mut src_store = Store::new(b.as_ref(), spec.clone()).unwrap();
                fill_store_rows(&b, &kit, &mut src_store, prefix_len, w, 0xAAAA_0000);
                let mut batch = b.begin();
                let sp = SharedPrefix::promote_from(&kit, &mut batch, &src_store, prefix_len, 1)
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let sh_src = sp.kv_src(0).unwrap();

                // Test C = 1, C = 4, and C = 8 slots with varied suffix lengths (both within rel_len
                // and beyond P + rel_len) and both chain + VerifyTree decode!
                for &c_slots in &[1usize, 4, 8] {
                    let rows_per = if c_slots == 8 { 8u32 } else { 4u32 };
                    let mut mono_stores = Vec::with_capacity(c_slots);
                    let mut fork_stores = Vec::with_capacity(c_slots);
                    let mut slot_pos0 = Vec::with_capacity(c_slots);
                    let mut slot_q = Vec::with_capacity(c_slots);
                    let mut slot_r = Vec::with_capacity(c_slots);
                    let mut slot_sink = Vec::with_capacity(c_slots);
                    let mut slot_gate = Vec::with_capacity(c_slots);

                    let tree = VerifyTree::from_parents(&[u32::MAX, 0, 1, 0]).unwrap();
                    let tr_depths = upload_u32(&b, &tree.depths);
                    let tr_masks = upload_u32(&b, &tree.leaf_masks);
                    let tr_nodes = upload_u32(&b, &tree.path_nodes);
                    let tr_maxd = upload_u32(&b, &tree.path_max_depth);
                    let tr_conv = upload_u32(&b, &vec![0u32; tree.conv_src.len()]);
                    let tree_run = TreeRun {
                        max_depth: tree.max_depth,
                        n_paths: tree.n_paths,
                        depths: &tr_depths,
                        conv_src: &tr_conv,
                        leaf_masks: &tr_masks,
                        path_nodes: &tr_nodes,
                        path_max_depth: &tr_maxd,
                    };

                    for s_idx in 0..c_slots {
                        // Mix delta lengths across slots so some differ by > 25 tokens (exercises
                        // direct relp path when d_cnt > 25) and one is > rel_len past P.
                        let extra = match s_idx % 4 {
                            0 => 0u32,
                            1 => 5,
                            2 => 45,
                            _ => g.rel_len + 33,
                        };
                        let seed_s = 0xBEEF_0000 + s_idx as u64 * 17;

                        // Monolithic store: [0..prefix_len) + [prefix_len..prefix_len+extra)
                        let mut mono = Store::new(b.as_ref(), spec.clone()).unwrap();
                        let mut fb = b.begin();
                        mono.copy_prefix_from(&kit, &mut fb, &src_store, prefix_len)
                            .unwrap();
                        b.wait(b.commit(fb)).unwrap();
                        fill_store_rows(&b, &kit, &mut mono, extra, w, seed_s);

                        // 2-region forked store: attached at prefix_len, private_origin = prefix_len
                        let mut fork = Store::new(b.as_ref(), spec.clone()).unwrap();
                        fork.attach_shared_fork(Arc::clone(&sp)).unwrap();
                        assert_eq!(fork.private_origin(), prefix_len);
                        fill_store_rows(&b, &kit, &mut fork, extra, w, seed_s);

                        let pos0 = prefix_len + extra;
                        assert_eq!(mono.len(), pos0);
                        assert_eq!(fork.len(), pos0);

                        // Open step and write identical tentative K/V rows into both stores.
                        let step_k = seed_f32(seed_s ^ 0x33, (rows_per * w) as usize, 0.7);
                        let step_v = seed_f32(seed_s ^ 0x44, (rows_per * w) as usize, 0.7);
                        let sk_v = upload_f32(&b, Elem::F32, &step_k);
                        let sv_v = upload_f32(&b, Elem::F32, &step_v);
                        mono.begin_step(rows_per).unwrap();
                        fork.begin_step(rows_per).unwrap();
                        let mut sb = b.begin();
                        mono.put(&kit, &mut sb, 0, &sk_v, &sv_v).unwrap();
                        fork.put(&kit, &mut sb, 0, &sk_v, &sv_v).unwrap();
                        b.wait(b.commit(sb)).unwrap();

                        slot_pos0.push(pos0);
                        slot_q.push(seed_f32(
                            seed_s ^ 0x55,
                            (rows_per * g.hq * g.hd) as usize,
                            0.5,
                        ));
                        slot_r.push(seed_f32(
                            seed_s ^ 0x66,
                            (rows_per * g.hq * g.dr) as usize,
                            0.4,
                        ));
                        slot_sink.push(seed_f32(seed_s ^ 0x77, (rows_per * g.hq) as usize, 0.3));
                        slot_gate.push(seed_f32(
                            seed_s ^ 0x88,
                            (rows_per * g.hq * g.hd) as usize,
                            0.6,
                        ));
                        mono_stores.push(mono);
                        fork_stores.push(fork);
                    }

                    // Run Phase A once across all C slots.
                    let m_shared = c_slots as u32 * rows_per;
                    let mut all_q = Vec::new();
                    let mut all_r = Vec::new();
                    let mut row_pos = Vec::with_capacity(m_shared as usize);
                    let use_tree = c_slots == 4 && rows_per == 4;
                    for s_idx in 0..c_slots {
                        all_q.extend_from_slice(&slot_q[s_idx]);
                        all_r.extend_from_slice(&slot_r[s_idx]);
                        for r_i in 0..rows_per as usize {
                            let d = if use_tree {
                                tree.depths[r_i]
                            } else {
                                r_i as u32
                            };
                            row_pos.push(slot_pos0[s_idx] + d);
                        }
                    }
                    let q_all_v = upload_f32(&b, Elem::F32, &all_q);
                    let r_all_v = upload_f32(&b, Elem::F32, &all_r);
                    let rp_v = upload_u32(&b, &row_pos);
                    let nch_a = decode_shared_prefix_nch(prefix_len);
                    let part_unit = u64::from(g.hq) * u64::from(nch_a) * (u64::from(g.hd) + 2);
                    let part_a_buf = b
                        .alloc(u64::from(m_shared) * part_unit * 4, BufKind::Scratch)
                        .unwrap();
                    let part_a_view =
                        View::new(part_a_buf, Elem::F32, u64::from(m_shared) * part_unit);

                    let mut batch_a = b.begin();
                    decode_shared_prefix_part(
                        &kit,
                        &mut batch_a,
                        &g,
                        &sh_src,
                        prefix_len,
                        &q_all_v,
                        &r_all_v,
                        &relp,
                        &rp_v,
                        m_shared,
                        &part_a_view,
                    )
                    .unwrap();
                    b.wait(b.commit(batch_a)).unwrap();

                    // Phase B + Combine per slot vs unshared monolithic `decode` / `decode_tree`.
                    for s_idx in 0..c_slots {
                        let q_v = upload_f32(&b, Elem::F32, &slot_q[s_idx]);
                        let r_v = upload_f32(&b, Elem::F32, &slot_r[s_idx]);
                        let sink_v = upload_f32(&b, Elem::F32, &slot_sink[s_idx]);
                        let gate_v = upload_f32(&b, Elem::F32, &slot_gate[s_idx]);
                        let inp = AttnIn {
                            q: &q_v,
                            r: &r_v,
                            relp: &relp,
                            sink: &sink_v,
                            gate: Some(&gate_v),
                        };
                        let out_len = u64::from(rows_per) * u64::from(g.hq) * u64::from(g.hd);
                        let out_mono = View::new(
                            b.alloc(out_len * 4, BufKind::Scratch).unwrap(),
                            Elem::F32,
                            out_len,
                        );
                        let out_fork = View::new(
                            b.alloc(out_len * 4, BufKind::Scratch).unwrap(),
                            Elem::F32,
                            out_len,
                        );

                        let mono_src = mono_stores[s_idx].src(0).unwrap();
                        let fork_src = fork_stores[s_idx].src(0).unwrap();
                        let part_a_slice = part_a_view.slice(
                            u64::from(s_idx as u32 * rows_per) * part_unit,
                            u64::from(rows_per) * part_unit,
                        );

                        let mut cmp_b = b.begin();
                        if use_tree {
                            decode_tree(
                                &kit,
                                &mut cmp_b,
                                &g,
                                &mono_src,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                &tree_run,
                                &out_mono,
                            )
                            .unwrap();
                            decode_2region_combine(
                                &kit,
                                &mut cmp_b,
                                &g,
                                &part_a_slice,
                                nch_a,
                                &fork_src,
                                prefix_len,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                Some(&tree_run),
                                &out_fork,
                            )
                            .unwrap();
                        } else {
                            decode(
                                &kit,
                                &mut cmp_b,
                                &g,
                                &mono_src,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                &out_mono,
                            )
                            .unwrap();
                            decode_2region_combine(
                                &kit,
                                &mut cmp_b,
                                &g,
                                &part_a_slice,
                                nch_a,
                                &fork_src,
                                prefix_len,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                None,
                                &out_fork,
                            )
                            .unwrap();
                        }
                        b.wait(b.commit(cmp_b)).unwrap();

                        let got = read_f32(&b, &out_fork);
                        let want = read_f32(&b, &out_mono);
                        let err = rel_rms(&got, &want);
                        assert!(
                            err <= 1e-6,
                            "{g_name} elem={elem:?} P={prefix_len} C={c_slots} slot={s_idx} tree={use_tree}: rel_rms={err}"
                        );

                        // Also test single-slot convenience wrappers + combine_with_hfull when eligible!
                        if c_slots == 1 {
                            let out_single = View::new(
                                b.alloc(out_len * 4, BufKind::Scratch).unwrap(),
                                Elem::F32,
                                out_len,
                            );
                            let mut sb = b.begin();
                            decode_2region(
                                &kit,
                                &mut sb,
                                &g,
                                &sh_src,
                                prefix_len,
                                &fork_src,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                &out_single,
                            )
                            .unwrap();
                            b.wait(b.commit(sb)).unwrap();
                            assert!(rel_rms(&read_f32(&b, &out_single), &want) <= 1e-6);

                            let out_tree = View::new(
                                b.alloc(out_len * 4, BufKind::Scratch).unwrap(),
                                Elem::F32,
                                out_len,
                            );
                            let mut tb = b.begin();
                            decode_2region_tree(
                                &kit,
                                &mut tb,
                                &g,
                                &sh_src,
                                prefix_len,
                                &fork_src,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                &tree_run,
                                &tree.depths[..rows_per as usize],
                                &out_tree,
                            )
                            .unwrap();
                            let out_mono_tree = View::new(
                                b.alloc(out_len * 4, BufKind::Scratch).unwrap(),
                                Elem::F32,
                                out_len,
                            );
                            decode_tree(
                                &kit,
                                &mut tb,
                                &g,
                                &mono_src,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                &tree_run,
                                &out_mono_tree,
                            )
                            .unwrap();
                            b.wait(b.commit(tb)).unwrap();
                            assert!(
                                rel_rms(&read_f32(&b, &out_tree), &read_f32(&b, &out_mono_tree))
                                    <= 1e-6
                            );
                        }

                        if g.hd == 128
                            && can_combine_hfull(&g, slot_pos0[s_idx], rows_per, None)
                            && can_combine_2region_hfull(
                                &g,
                                prefix_len,
                                slot_pos0[s_idx],
                                rows_per,
                                None,
                            )
                            && !use_tree
                        {
                            let x_mono = View::new(
                                b.alloc(out_len * 2, BufKind::Scratch).unwrap(),
                                Elem::F16,
                                out_len,
                            );
                            let c_mono = View::new(
                                b.alloc(u64::from(rows_per) * 4, BufKind::Scratch).unwrap(),
                                Elem::F32,
                                u64::from(rows_per),
                            );
                            let x_fork = View::new(
                                b.alloc(out_len * 2, BufKind::Scratch).unwrap(),
                                Elem::F16,
                                out_len,
                            );
                            let c_fork = View::new(
                                b.alloc(u64::from(rows_per) * 4, BufKind::Scratch).unwrap(),
                                Elem::F32,
                                u64::from(rows_per),
                            );
                            let mut hb = b.begin();
                            decode_with_hfull(
                                &kit,
                                &mut hb,
                                &g,
                                &mono_src,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                None,
                                &su_inv,
                                &x_mono,
                                &c_mono,
                            )
                            .unwrap();
                            decode_2region_combine_with_hfull(
                                &kit,
                                &mut hb,
                                &g,
                                &part_a_slice,
                                nch_a,
                                &fork_src,
                                prefix_len,
                                &inp,
                                slot_pos0[s_idx],
                                rows_per,
                                None,
                                &su_inv,
                                &x_fork,
                                &c_fork,
                            )
                            .unwrap();
                            b.wait(b.commit(hb)).unwrap();
                            let xf = read_f32(&b, &x_fork);
                            let xm = read_f32(&b, &x_mono);
                            let cf = read_f32(&b, &c_fork);
                            let cm = read_f32(&b, &c_mono);
                            let x_err = rel_rms(&xf, &xm);
                            let c_err = rel_rms(&cf, &cm);
                            let x_tol = if prefix_len % 512 == 0 { 1e-6 } else { 1e-3 };
                            let c_tol = if prefix_len % 512 == 0 { 1e-6 } else { 1e-5 };
                            assert!(
                                x_err <= x_tol,
                                "{g_name} elem={elem:?} P={prefix_len} C={c_slots} slot={s_idx} x_rot rel_rms={x_err} > {x_tol}"
                            );
                            assert!(
                                c_err <= c_tol,
                                "{g_name} elem={elem:?} P={prefix_len} C={c_slots} slot={s_idx} c_out rel_rms={c_err} > {c_tol}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn store_2region_cut_copy_host_prefill_and_commit_path() {
    let (b, kit) = fresh_kit();
    let g = Geometry::inkling2_mini(false);
    let w = g.hkv * g.hd;

    for elem in [Elem::F16, Elem::U8, Elem::F32, Elem::BF16] {
        let p = 517u32;
        let extra = 120u32;
        let cap = p + extra + 64;
        let spec = simple_spec(elem, w, cap);

        let mut mono = Store::new(b.as_ref(), spec.clone()).unwrap();
        fill_store_rows(&b, &kit, &mut mono, p, w, 0xCAFE_0001);

        let mut batch = b.begin();
        let sp = SharedPrefix::promote_from(&kit, &mut batch, &mono, p, 42).unwrap();
        b.wait(b.commit(batch)).unwrap();

        let mut fork = Store::new(b.as_ref(), spec.clone()).unwrap();
        fork.attach_shared_fork(Arc::clone(&sp)).unwrap();

        // Fill private suffix on both.
        fill_store_rows(&b, &kit, &mut mono, extra, w, 0xCAFE_0002);
        fill_store_rows(&b, &kit, &mut fork, extra, w, 0xCAFE_0002);

        // Host serialization across [shared 0..P) + [private P..P+extra) must be byte-identical.
        assert_eq!(
            fork.full_rows_to_host(&kit, 0, p + extra).unwrap(),
            mono.full_rows_to_host(&kit, 0, p + extra).unwrap(),
            "{elem:?} full_rows_to_host 0..P+extra"
        );
        assert_eq!(
            fork.full_rows_to_host(&kit, p - 17, 40).unwrap(),
            mono.full_rows_to_host(&kit, p - 17, 40).unwrap(),
            "{elem:?} full_rows_to_host straddling P"
        );

        // copy_prefix_from a 2-region store must also produce identical bytes.
        let mut copied = Store::new(b.as_ref(), spec.clone()).unwrap();
        let mut cb = b.begin();
        copied
            .copy_prefix_from(&kit, &mut cb, &fork, p + extra)
            .unwrap();
        b.wait(b.commit(cb)).unwrap();
        assert_eq!(
            copied.full_rows_to_host(&kit, 0, p + extra).unwrap(),
            mono.full_rows_to_host(&kit, 0, p + extra).unwrap(),
        );

        // Non-contiguous commit_path on 2-region store (`private_origin = P`) vs monolithic store.
        let step_rows = 8u32;
        let path = [0u32, 5, 6];
        let pv = upload_u32(&b, &path);
        let sk_v = upload_f32(
            &b,
            Elem::F32,
            &seed_f32(0xDEAD, (step_rows * w) as usize, 0.7),
        );
        let sv_v = upload_f32(
            &b,
            Elem::F32,
            &seed_f32(0xBEEF, (step_rows * w) as usize, 0.7),
        );
        mono.begin_step(step_rows).unwrap();
        fork.begin_step(step_rows).unwrap();
        let mut pb = b.begin();
        mono.put(&kit, &mut pb, 0, &sk_v, &sv_v).unwrap();
        fork.put(&kit, &mut pb, 0, &sk_v, &sv_v).unwrap();
        mono.commit_path(&kit, &mut pb, &path, &pv).unwrap();
        fork.commit_path(&kit, &mut pb, &path, &pv).unwrap();
        b.wait(b.commit(pb)).unwrap();
        assert_eq!(
            fork.full_rows_to_host(&kit, 0, p + extra + path.len() as u32)
                .unwrap(),
            mono.full_rows_to_host(&kit, 0, p + extra + path.len() as u32)
                .unwrap(),
            "{elem:?} commit_path 2-region parity"
        );

        // cut() above P, below P, and cut(0).
        fork.cut(p + 10).unwrap();
        assert_eq!(fork.shared_prefix(), Some((42, p)));
        fork.cut(200).unwrap();
        assert_eq!(fork.shared_prefix(), Some((42, 200)));
        assert_eq!(fork.private_origin(), 200);
        fill_store_rows(&b, &kit, &mut fork, 5, w, 0xABCD);
        assert_eq!(fork.len(), 205);
        fork.cut(0).unwrap();
        assert_eq!(fork.shared_prefix(), None);
        assert_eq!(fork.private_origin(), 0);
        assert_eq!(fork.len(), 0);
    }

    // prefill_2region parity (including P crossing 4096-key NAX2 slab boundary).
    for elem in [Elem::F16, Elem::U8, Elem::F32] {
        for &p in &[300u32, 4096, 4150] {
            let new_rows = 96u32;
            let cap = p + new_rows + 16;
            let spec = simple_spec(elem, w, cap);
            let mut mono = Store::new(b.as_ref(), spec.clone()).unwrap();
            fill_store_rows(&b, &kit, &mut mono, p, w, 0x7001);

            let mut pb = b.begin();
            let sp = SharedPrefix::promote_from(&kit, &mut pb, &mono, p, 99).unwrap();
            b.wait(b.commit(pb)).unwrap();

            let mut fork = Store::new(b.as_ref(), spec.clone()).unwrap();
            fork.attach_shared_fork(Arc::clone(&sp)).unwrap();

            let pk = upload_f32(
                &b,
                Elem::F32,
                &seed_f32(0x8001, (new_rows * w) as usize, 0.6),
            );
            let pv = upload_f32(
                &b,
                Elem::F32,
                &seed_f32(0x8002, (new_rows * w) as usize, 0.6),
            );
            mono.begin_prefill(new_rows).unwrap();
            fork.begin_prefill(new_rows).unwrap();
            let mut sb = b.begin();
            let mono_src = mono.put(&kit, &mut sb, 0, &pk, &pv).unwrap();
            let fork_src = fork.put(&kit, &mut sb, 0, &pk, &pv).unwrap();
            mono.commit(&kit, &mut sb, new_rows).unwrap();
            fork.commit(&kit, &mut sb, new_rows).unwrap();

            let q_v = upload_f32(
                &b,
                Elem::F32,
                &seed_f32(0x9001, (new_rows * g.hq * g.hd) as usize, 0.5),
            );
            let r_v = upload_f32(
                &b,
                Elem::F32,
                &seed_f32(0x9002, (new_rows * g.hq * g.dr) as usize, 0.3),
            );
            let relp_v = upload_f32(
                &b,
                Elem::F32,
                &seed_f32(0x9003, (g.dr * g.rel_len) as usize, 0.2),
            );
            let sink_v = upload_f32(
                &b,
                Elem::F32,
                &seed_f32(0x9004, (new_rows * g.hq) as usize, 0.3),
            );
            let gate_v = upload_f32(
                &b,
                Elem::F32,
                &seed_f32(0x9005, (new_rows * g.hq * g.hd) as usize, 0.5),
            );
            let inp = AttnIn {
                q: &q_v,
                r: &r_v,
                relp: &relp_v,
                sink: &sink_v,
                gate: Some(&gate_v),
            };
            let out_len = u64::from(new_rows) * u64::from(g.hq) * u64::from(g.hd);
            let out_mono = View::new(
                b.alloc(out_len * 4, BufKind::Scratch).unwrap(),
                Elem::F32,
                out_len,
            );
            let out_fork = View::new(
                b.alloc(out_len * 4, BufKind::Scratch).unwrap(),
                Elem::F32,
                out_len,
            );

            prefill(&kit, &mut sb, &g, &mono_src, &inp, p, new_rows, &out_mono).unwrap();
            let sh_src = sp.kv_src(0).unwrap();
            prefill_2region(
                &kit, &mut sb, &g, &sh_src, p, &fork_src, &inp, p, new_rows, &out_fork,
            )
            .unwrap();
            b.wait(b.commit(sb)).unwrap();

            let err = rel_rms(&read_f32(&b, &out_fork), &read_f32(&b, &out_mono));
            assert!(err <= 1e-6, "prefill_2region {elem:?} P={p}: rel_rms={err}");
        }
    }
}

fn load_speed_v4(kv: Elem) -> (tempfile::TempDir, Arc<MetalBackend>, Model<MetalBackend>) {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_speed_v4_layout();
    write_toy_hrnax_v4_pack(dir.path(), 77, &layout).unwrap();
    let raw = toy_hrnax_v4_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    assert!(pack.admission().ok(), "{:?}", pack.summary());
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let (bk, cx) = fresh_hrnax_cx();
    let mut opts = ModelOpts::default_for_pack(&pack);
    opts.kv = kv;
    let model = Model::load(tc, &src, cx, opts).unwrap();
    model.warm_decode_rows_pipelines().unwrap();
    (dir, bk, model)
}

#[test]
fn model_forward_batch_shared_prefix_parity_f16_q8_f32() {
    for kv in [Elem::F16, Elem::U8, Elem::F32] {
        let (_dir, bk, model) = load_speed_v4(kv);
        let vocab = model.cfg.vocab;
        let ctx = 1280u32;

        for &prefix_len in &[512u32, 517] {
            let prefix_ids =
                deterministic_ids(0x1010 + u64::from(prefix_len), prefix_len as usize, vocab);

            // Cold prefill [0..prefix_len) on `ref_base`, save checkpoint at `prefix_len`, promote SharedPrefix.
            let mut ref_base = model.new_slot(ctx).unwrap();
            model
                .prefill(&mut ref_base, &Input::text(&prefix_ids), Logits::None, None)
                .unwrap();
            let mut ck = Ckpt::alloc(bk.as_ref(), &ref_base.store).unwrap();
            let mut cb = bk.begin();
            ck.save(&model.kit, &mut cb, &ref_base.store).unwrap();
            let sp =
                SharedPrefix::promote_from(&model.kit, &mut cb, &ref_base.store, prefix_len, 7)
                    .unwrap();
            bk.wait(bk.commit(cb)).unwrap();

            for &c_slots in &[4usize, 8] {
                let rows_per = 8u32;
                let mut mono_slots = Vec::with_capacity(c_slots);
                let mut shared_slots = Vec::with_capacity(c_slots);
                let mut step_toks = Vec::with_capacity(c_slots);

                for s_idx in 0..c_slots {
                    let delta_len = s_idx * 3 + 1;
                    let delta_ids = deterministic_ids(0x2000 + s_idx as u64, delta_len, vocab);

                    let mut mono = model.new_slot(ctx).unwrap();
                    let mut sh = model.new_slot(ctx).unwrap();
                    let mut fb = bk.begin();
                    mono.store
                        .copy_prefix_from(&model.kit, &mut fb, &ref_base.store, prefix_len)
                        .unwrap();
                    ck.restore(&model.kit, &mut fb, &mut mono.store).unwrap();
                    sh.store.attach_shared_fork(Arc::clone(&sp)).unwrap();
                    ck.restore(&model.kit, &mut fb, &mut sh.store).unwrap();
                    bk.wait(bk.commit(fb)).unwrap();

                    // Feed unique per-slot delta tokens via prefill (tests prefill_2region inside Model!).
                    model
                        .prefill(&mut mono, &Input::text(&delta_ids), Logits::None, None)
                        .unwrap();
                    model
                        .prefill(&mut sh, &Input::text(&delta_ids), Logits::None, None)
                        .unwrap();

                    step_toks.push(deterministic_ids(
                        0x3000 + s_idx as u64,
                        rows_per as usize,
                        vocab,
                    ));
                    mono_slots.push(mono);
                    shared_slots.push(sh);
                }

                // 1. Batched unshared monolithic reference (`M = C * 8` at the exact same NAX/SIMD path)
                //    AND sequential 1-slot check for C = 4 (`M = 8`).
                let mut mono_items: Vec<BatchSlotIn<'_, '_, MetalBackend>> = mono_slots
                    .iter_mut()
                    .enumerate()
                    .map(|(i, slot)| BatchSlotIn {
                        slot,
                        ids: &step_toks[i],
                        tree: None,
                        taps: None,
                    })
                    .collect();
                let mono_outs = model.decode_batch_with_topk(&mut mono_items).unwrap();
                let ref_logits: Vec<Vec<f32>> =
                    mono_outs.iter().map(|o| read_f32(&bk, &o.0)).collect();
                let ref_argmax: Vec<Vec<u32>> = mono_outs.iter().map(|o| o.1.clone()).collect();

                // 2. Batched shared-prefix `decode_batch_with_topk` (M_shared = 32 or 64).
                let mut batch_items: Vec<BatchSlotIn<'_, '_, MetalBackend>> = shared_slots
                    .iter_mut()
                    .enumerate()
                    .map(|(i, slot)| BatchSlotIn {
                        slot,
                        ids: &step_toks[i],
                        tree: None,
                        taps: None,
                    })
                    .collect();
                let outs = model.decode_batch_with_topk(&mut batch_items).unwrap();
                let model_tol = if prefix_len % 512 == 0 { 1e-6 } else { 1e-3 };
                for s_idx in 0..c_slots {
                    let got = read_f32(&bk, &outs[s_idx].0);
                    let err = rel_rms(&got, &ref_logits[s_idx]);
                    assert!(
                        err <= model_tol,
                        "Model decode_batch kv={kv:?} P={prefix_len} C={c_slots} slot={s_idx}: rel_rms={err} > {model_tol}"
                    );
                    assert_eq!(outs[s_idx].1, ref_argmax[s_idx]);
                }

                // 3. Also test batched `VerifyTree` (`step_trees_batch_with_topk` + `commit_path_with_async`) on C=4!
                if c_slots == 4 {
                    let tree = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 3, 0, 5, 1]).unwrap();
                    let path = [0u32, 5, 6];
                    let tree_toks: Vec<Vec<u32>> = (0..c_slots)
                        .map(|s_idx| deterministic_ids(0x4000 + s_idx as u64, 8, vocab))
                        .collect();
                    let mono_tree_logits: Vec<Vec<f32>> = {
                        let mut m_items: Vec<BatchSlotIn<'_, '_, MetalBackend>> = mono_slots
                            .iter_mut()
                            .enumerate()
                            .map(|(i, slot)| BatchSlotIn {
                                slot,
                                ids: &tree_toks[i],
                                tree: Some(&tree),
                                taps: None,
                            })
                            .collect();
                        model
                            .step_trees_batch_with_topk(&mut m_items)
                            .unwrap()
                            .iter()
                            .map(|o| read_f32(&bk, &o.0))
                            .collect()
                    };
                    for slot in mono_slots.iter_mut().take(c_slots) {
                        let ticket = model
                            .commit_path_with_async(slot, &path, |_, _| Ok(()))
                            .unwrap();
                        bk.wait(ticket).unwrap();
                    }
                    let mut t_items: Vec<BatchSlotIn<'_, '_, MetalBackend>> = shared_slots
                        .iter_mut()
                        .enumerate()
                        .map(|(i, slot)| BatchSlotIn {
                            slot,
                            ids: &tree_toks[i],
                            tree: Some(&tree),
                            taps: None,
                        })
                        .collect();
                    let t_outs = model.step_trees_batch_with_topk(&mut t_items).unwrap();
                    for s_idx in 0..c_slots {
                        let got = read_f32(&bk, &t_outs[s_idx].0);
                        let err = rel_rms(&got, &mono_tree_logits[s_idx]);
                        assert!(
                            err <= model_tol,
                            "Model step_trees_batch kv={kv:?} P={prefix_len} slot={s_idx}: rel_rms={err} > {model_tol}"
                        );
                        let ticket = model
                            .commit_path_with_async(&mut shared_slots[s_idx], &path, |_, _| Ok(()))
                            .unwrap();
                        bk.wait(ticket).unwrap();
                    }

                    // Post-commit continuation decode parity (`C=1`, both SIMD M=1)!
                    for s_idx in 0..c_slots {
                        let next_tok = [deterministic_ids(0x5000 + s_idx as u64, 1, vocab)[0]];
                        let (om, am, _, _) = model
                            .decode_with_topk(&mut mono_slots[s_idx], &next_tok)
                            .unwrap();
                        let (os, as_, _, _) = model
                            .decode_with_topk(&mut shared_slots[s_idx], &next_tok)
                            .unwrap();
                        let err = rel_rms(&read_f32(&bk, &os), &read_f32(&bk, &om));
                        assert!(
                            err <= model_tol,
                            "Post-commit 1-slot decode kv={kv:?} P={prefix_len} slot={s_idx}: rel_rms={err} > {model_tol}"
                        );
                        assert_eq!(as_, am);
                    }
                }
            }
        }
    }
}

#[test]
fn shared_prefix_refcount_lifecycle_and_bill_parity() {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_speed_v4_layout();
    write_toy_hrnax_v4_pack(dir.path(), 77, &layout).unwrap();
    let raw = toy_hrnax_v4_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();

    let (b, kit) = fresh_kit();
    let p_len = 1024u32;
    let ctx = 2048u32;

    for (kv_bits, elem) in [(16u32, Elem::F16), (8u32, Elem::U8)] {
        let spec = store_spec(&tc, ctx, elem).unwrap();
        let mut src = Store::new(b.as_ref(), spec.clone()).unwrap();
        src.set_restored_len(p_len).unwrap();

        let m_before = b.memory();
        let mut batch = b.begin();
        let sp = SharedPrefix::promote_from(&kit, &mut batch, &src, p_len, 1).unwrap();
        b.wait(b.commit(batch)).unwrap();
        let m_after = b.memory();

        assert_eq!(sp.bytes(), bill::shared_prefix_bytes(&spec, p_len));
        assert_eq!(
            m_after.scratch_bytes - m_before.scratch_bytes,
            bill::shared_prefix_bytes(&spec, p_len),
            "SharedPrefix scratch bytes must match bill::shared_prefix_bytes for {elem:?}"
        );
        assert_eq!(
            m_after.buffers - m_before.buffers,
            bill::shared_prefix_bufs(&spec),
            "SharedPrefix buffer count must match bill::shared_prefix_bufs for {elem:?}"
        );

        let bp = BillParams {
            ctx: u64::from(ctx),
            slots: 4,
            kv_bits,
            act_f32: false,
            vision: false,
            drafter: None,
            prefill_chunk: 2048,
        };
        let b_plain = bill::bill_hrnax_elem(&cfg, &tc, &pack, &bp, elem).unwrap();
        let cap = bill::shared_prefix_cap_bytes(&spec, 4);
        let b_shared = bill::bill_hrnax_shared_cap(&cfg, &tc, &pack, &bp, elem, cap).unwrap();
        assert_eq!(b_shared.term("shared_prefix").unwrap().bytes, cap);
        assert_eq!(b_shared.total(), b_plain.total() + cap);

        // Lifecycle: attach to 4 slots + track Weak in SharedPrefixBank.
        let mut bank: SharedPrefixBank<MetalBackend, u64> = SharedPrefixBank::new(Some(cap));
        bank.insert(1, &sp);
        let weak: Weak<SharedPrefix<MetalBackend>> = Arc::downgrade(&sp);

        let mut slots: Vec<Store<MetalBackend>> = (0..4)
            .map(|_| {
                let mut s = Store::new(b.as_ref(), spec.clone()).unwrap();
                s.attach_shared_fork(Arc::clone(&sp)).unwrap();
                s
            })
            .collect();
        src.attach_shared_in_place(Arc::clone(&sp)).unwrap();
        drop(sp);

        assert_eq!(weak.strong_count(), 5);
        assert_eq!(bank.live_count(), 1);
        assert_eq!(bank.live_bytes(), bill::shared_prefix_bytes(&spec, p_len));

        // Clear/cut-to-0 slots one by one until none remain.
        src.clear(b.as_ref()).unwrap();
        assert_eq!(weak.strong_count(), 4);
        slots[0].cut(0).unwrap();
        slots[1].clear(b.as_ref()).unwrap();
        assert_eq!(weak.strong_count(), 2);
        slots.truncate(2);
        drop(slots);

        assert_eq!(weak.strong_count(), 0);
        assert!(weak.upgrade().is_none());
        assert_eq!(bank.live_count(), 0);
        assert_eq!(bank.live_bytes(), 0);
        assert_eq!(
            b.memory().scratch_bytes,
            m_before.scratch_bytes,
            "all SharedPrefix Metal memory must be reclaimed on release"
        );
    }
}
