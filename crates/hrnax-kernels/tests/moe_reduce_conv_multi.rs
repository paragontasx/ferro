//! 0-ULP bit-exact parity tests for multi-slot `moe_reduce_conv_resid_multi` (via
//! `moe_reduce_conv_resid_slices`, `routed_decode_fused_conv`, and `native_decode_fused_conv`)
//! versus per-slice `moe_reduce_conv_resid` across:
//! - `C ∈ {1, 2, 4, 8, 9, 12}` concurrent slot slices
//! - heterogeneous `rows_s ∈ {1, 4, 6, 8, 16}`
//! - mixed `VerifyTree` (`conv_src = Some`) and linear chain (`conv_src = None`)
//! - mixed `pending = Some` and `pending = None` (all 4 buffer-budget modes: 14, 22, 22, 30)
//! - `conv_w` in `F32`, `BF16`, and `F16`
//! - clean fallback for non-contiguous `resid`/`out` and `rows_s > 16`.

#![cfg(target_os = "macos")]
#![allow(clippy::needless_range_loop)]

mod common;

use common::n0::rand_native;
use common::{
    alloc_out, backend, kernels, make_rotated_input_f16, quant_bank_fixture, rand_normal_f32,
    read_raw, upload_f32, upload_i32, upload_u32,
};
use gpu_rt::{Backend, Elem, MetalBackend, View};
use hrnax_format::Tier;
use hrnax_kernels::defs::{FAM_MOE_REDUCE_CONV_RESID, FAM_MOE_REDUCE_CONV_RESID_MULTI};
use hrnax_kernels::{MoeConvSlice, NativeExpertBank, NativeFmt, RotatedInput};
use hrnax_ref::SplitMix64;

/// Builds a synthetic branching `VerifyTree` `conv_src` (`[rows * 3]` i32, matching `tree.rs`
/// layout: `[lag1, lag2, lag3]` where negative values `-1..-keep` index `tail` and `>= 0`
/// index an earlier row `0..t`).
fn make_branching_conv_src(rows: u32, rng: &mut SplitMix64) -> Vec<i32> {
    let mut parents = Vec::with_capacity(rows as usize);
    for t in 0..rows {
        if t == 0 {
            parents.push(-1i32);
        } else if t == 1 {
            parents.push(0i32);
        } else {
            // Mix linear extension and branching back to an earlier node in the tree.
            let p = if (rng.next_u64() & 3) == 0 {
                (rng.next_u64() % u64::from(t)) as i32
            } else {
                (t - 1) as i32
            };
            parents.push(p);
        }
    }
    let mut conv_src = vec![0i32; rows as usize * 3];
    for t in 0..rows as usize {
        let mut cur = parents[t];
        let mut tail_lag = -1i32;
        for lag in 0..3 {
            if cur >= 0 {
                conv_src[t * 3 + lag] = cur;
                cur = parents[cur as usize];
            } else {
                conv_src[t * 3 + lag] = tail_lag;
                tail_lag -= 1;
            }
        }
    }
    conv_src
}

struct OwnedSlotFixture {
    row_off: u32,
    rows: u32,
    tail: View<MetalBackend>,
    conv_src: Option<View<MetalBackend>>,
    pend_ref: Option<View<MetalBackend>>,
    pend_multi: Option<View<MetalBackend>>,
}

#[allow(clippy::too_many_arguments)]
fn run_direct_case(
    b: &std::sync::Arc<MetalBackend>,
    k: &hrnax_kernels::HrnaxKernels<MetalBackend>,
    seed: u64,
    slot_specs: &[(u32, bool, bool)], // (rows_s, has_stage, has_tree)
    hidden: u32,
    topk: u32,
    conv_w_elem: Elem,
    conv_k: u32,
    expect_multi_launches: u64,
    label: &str,
) {
    let mut rng = SplitMix64::new(seed);
    let total_rows: u32 = slot_specs.iter().map(|&(r, _, _)| r).sum();
    let h = hidden as usize;
    let ns = (total_rows * topk) as usize;
    let conv_div = (conv_k as f32).sqrt();

    let dn = upload_f32(b, Elem::F32, &rand_normal_f32(&mut rng, ns * h, 0.5));
    let weights = upload_f32(b, Elem::F32, &rand_normal_f32(&mut rng, ns, 0.3));
    let conv_w = upload_f32(
        b,
        conv_w_elem,
        &rand_normal_f32(&mut rng, h * conv_k as usize, 0.2),
    );
    let resid = upload_f32(
        b,
        Elem::F32,
        &rand_normal_f32(&mut rng, total_rows as usize * h, 0.5),
    );

    let out_ref = alloc_out(b, Elem::F32, total_rows as usize * h);
    let out_multi = alloc_out(b, Elem::F32, total_rows as usize * h);

    let mut owned = Vec::with_capacity(slot_specs.len());
    let mut row_off = 0u32;
    for &(sr, has_stage, has_tree) in slot_specs {
        let tail = upload_f32(
            b,
            Elem::F32,
            &rand_normal_f32(&mut rng, (conv_k - 1) as usize * h, 0.4),
        );
        let conv_src = has_tree.then(|| {
            let cs = make_branching_conv_src(sr, &mut rng);
            upload_i32(b, &cs)
        });
        let pend_ref = has_stage.then(|| alloc_out(b, Elem::F32, sr as usize * h));
        let pend_multi = has_stage.then(|| alloc_out(b, Elem::F32, sr as usize * h));
        owned.push(OwnedSlotFixture {
            row_off,
            rows: sr,
            tail,
            conv_src,
            pend_ref,
            pend_multi,
        });
        row_off += sr;
    }

    // 1. Reference: loop single-slice `moe_reduce_conv_resid`.
    let _ = k.take_launches();
    let mut batch_ref = b.begin();
    for sl in &owned {
        let ro = u64::from(sl.row_off);
        let sr = sl.rows;
        let tk = u64::from(topk);
        let hu = u64::from(hidden);
        let dn_s = dn.slice(ro * tk * hu, u64::from(sr) * tk * hu);
        let w_s = weights.slice(ro * tk, u64::from(sr) * tk);
        let resid_s = resid.slice(ro * hu, u64::from(sr) * hu);
        let out_s = out_ref.slice(ro * hu, u64::from(sr) * hu);
        k.moe_reduce_conv_resid(
            &mut batch_ref,
            &dn_s,
            &w_s,
            &sl.tail,
            &conv_w,
            &resid_s,
            sl.conv_src.as_ref(),
            sl.pend_ref.as_ref(),
            sr,
            hidden,
            topk,
            conv_k,
            conv_div,
            &out_s,
        )
        .unwrap();
    }
    b.wait(b.commit(batch_ref)).unwrap();
    let ref_launches = k.take_launches();
    assert_eq!(
        ref_launches
            .get(FAM_MOE_REDUCE_CONV_RESID)
            .copied()
            .unwrap_or(0),
        slot_specs.len() as u64,
        "{label}: ref single-slice launch count"
    );

    // 2. Candidate: `moe_reduce_conv_resid_slices`.
    let hu = u64::from(hidden);
    let resid_views: Vec<View<MetalBackend>> = owned
        .iter()
        .map(|sl| resid.slice(u64::from(sl.row_off) * hu, u64::from(sl.rows) * hu))
        .collect();
    let out_views: Vec<View<MetalBackend>> = owned
        .iter()
        .map(|sl| out_multi.slice(u64::from(sl.row_off) * hu, u64::from(sl.rows) * hu))
        .collect();
    let slices: Vec<MoeConvSlice<'_, MetalBackend>> = owned
        .iter()
        .enumerate()
        .map(|(i, sl)| MoeConvSlice {
            row_off: sl.row_off,
            rows: sl.rows,
            tail: &sl.tail,
            conv_w: &conv_w,
            resid: &resid_views[i],
            pending: sl.pend_multi.as_ref(),
            conv_src: sl.conv_src.as_ref(),
            out: &out_views[i],
            conv_k,
            conv_div,
        })
        .collect();

    let mut batch_multi = b.begin();
    k.moe_reduce_conv_resid_slices(
        &mut batch_multi,
        &dn,
        &weights,
        total_rows,
        hidden,
        topk,
        &slices,
    )
    .unwrap();
    b.wait(b.commit(batch_multi)).unwrap();
    let multi_launches = k.take_launches();

    assert_eq!(
        multi_launches
            .get(FAM_MOE_REDUCE_CONV_RESID_MULTI)
            .copied()
            .unwrap_or(0),
        expect_multi_launches,
        "{label}: multi launch count (launches={multi_launches:?})"
    );
    let expect_single = if expect_multi_launches == 0 {
        slot_specs.len() as u64
    } else {
        0
    };
    assert_eq!(
        multi_launches
            .get(FAM_MOE_REDUCE_CONV_RESID)
            .copied()
            .unwrap_or(0),
        expect_single,
        "{label}: single fallback count (launches={multi_launches:?})"
    );

    // 3. Strict 0-ULP byte-exact comparison on `out` and every `pending`.
    assert_eq!(
        read_raw(b, &out_multi),
        read_raw(b, &out_ref),
        "{label}: out bytes mismatch"
    );
    for (i, sl) in owned.iter().enumerate() {
        if let (Some(pm), Some(pr)) = (&sl.pend_multi, &sl.pend_ref) {
            assert_eq!(
                read_raw(b, pm),
                read_raw(b, pr),
                "{label}: pending[{i}] bytes mismatch"
            );
        }
    }
}

#[test]
fn moe_reduce_conv_multi_zero_ulp_matrix() {
    let b = backend();
    let k = kernels(&b, None);

    // 1. All four (ANY_STAGE, ANY_TREE) buffer-layout combinations (14, 22, 22, 30 buffers)
    //    across C = 1, 2, 4, 8, 9 (balanced 5+4), 12 (balanced 6+6), heterogeneous rows in 1..=16,
    //    and conv_w in F32 / BF16 / F16.
    for (ci, &conv_w_elem) in [Elem::F32, Elem::BF16, Elem::F16].iter().enumerate() {
        // C = 1 (must use single-slice fast path).
        run_direct_case(
            &b,
            &k,
            100 + ci as u64,
            &[(6, true, true)],
            256,
            8,
            conv_w_elem,
            4,
            0,
            &format!("C=1 {conv_w_elem:?}"),
        );

        // C = 2: s0t0, s1t0, s0t1, s1t1 (including mixed stage/tree per lane).
        for (mi, specs) in [
            vec![(1, false, false), (4, false, false)],
            vec![(4, true, false), (8, false, false)],
            vec![(6, false, true), (16, false, false)],
            vec![(1, true, false), (16, true, true)],
        ]
        .iter()
        .enumerate()
        {
            run_direct_case(
                &b,
                &k,
                200 + (ci * 10 + mi) as u64,
                specs,
                256,
                8,
                conv_w_elem,
                4,
                1,
                &format!("C=2 mode={mi} {conv_w_elem:?}"),
            );
        }

        // C = 4: heterogeneous rows {1, 4, 8, 16}, mixed tree + chain + stage.
        run_direct_case(
            &b,
            &k,
            300 + ci as u64,
            &[
                (1, true, false),
                (4, false, true),
                (8, true, true),
                (16, false, false),
            ],
            256,
            8,
            conv_w_elem,
            4,
            1,
            &format!("C=4 mixed {conv_w_elem:?}"),
        );

        // C = 8: full 8-slot single launch (exercises all 30 buffers in s1t1!).
        run_direct_case(
            &b,
            &k,
            400 + ci as u64,
            &[
                (1, true, true),
                (4, false, false),
                (6, true, false),
                (8, false, true),
                (16, true, true),
                (4, true, false),
                (6, false, true),
                (1, true, true),
            ],
            256,
            8,
            conv_w_elem,
            4,
            1,
            &format!("C=8 full-30-bufs {conv_w_elem:?}"),
        );
    }

    // C = 9 (balanced 5 + 4 chunks -> 2 launches) and C = 12 (balanced 6 + 6 -> 2 launches).
    let specs_9 = [
        (4, true, true),
        (6, false, false),
        (1, true, false),
        (8, false, true),
        (4, true, true),
        (6, true, false),
        (4, false, true),
        (8, true, true),
        (1, false, false),
    ];
    run_direct_case(
        &b,
        &k,
        501,
        &specs_9,
        256,
        8,
        Elem::BF16,
        4,
        2,
        "C=9 balanced",
    );

    let specs_12 = [
        (4, true, false),
        (6, false, true),
        (4, true, true),
        (1, false, false),
        (8, true, false),
        (4, false, true),
        (6, true, true),
        (4, false, false),
        (8, true, true),
        (1, true, false),
        (6, false, true),
        (4, true, true),
    ];
    run_direct_case(
        &b,
        &k,
        502,
        &specs_12,
        256,
        8,
        Elem::F32,
        4,
        2,
        "C=12 balanced",
    );

    // Non-multiple-of-32 hidden dimension guard (e.g. hidden = 48).
    run_direct_case(
        &b,
        &k,
        601,
        &[(4, true, true), (6, false, false), (8, true, false)],
        48,
        4,
        Elem::F32,
        4,
        1,
        "non-32-aligned hidden=48",
    );
}

#[test]
fn moe_reduce_conv_multi_fallbacks_are_zero_ulp() {
    let b = backend();
    let k = kernels(&b, None);
    let mut rng = SplitMix64::new(0xC0FF_EE42);
    let hidden = 128u32;
    let h = hidden as usize;
    let topk = 4u32;
    let conv_k = 4u32;
    let conv_div = 2.0f32;

    // Fallback case A: separate per-slot resid and out allocations (non-contiguous).
    {
        let rows_list = [4u32, 6u32, 8u32];
        let total_rows: u32 = rows_list.iter().sum();
        let ns = (total_rows * topk) as usize;
        let dn = upload_f32(&b, Elem::F32, &rand_normal_f32(&mut rng, ns * h, 0.5));
        let weights = upload_f32(&b, Elem::F32, &rand_normal_f32(&mut rng, ns, 0.3));
        let conv_w = upload_f32(
            &b,
            Elem::F32,
            &rand_normal_f32(&mut rng, h * conv_k as usize, 0.2),
        );
        let mut tails = Vec::new();
        let mut resids = Vec::new();
        let mut outs_ref = Vec::new();
        let mut outs_got = Vec::new();
        for &sr in &rows_list {
            tails.push(upload_f32(
                &b,
                Elem::F32,
                &rand_normal_f32(&mut rng, (conv_k - 1) as usize * h, 0.4),
            ));
            resids.push(upload_f32(
                &b,
                Elem::F32,
                &rand_normal_f32(&mut rng, sr as usize * h, 0.5),
            ));
            outs_ref.push(alloc_out(&b, Elem::F32, sr as usize * h));
            outs_got.push(alloc_out(&b, Elem::F32, sr as usize * h));
        }

        let mut slices = Vec::new();
        let mut ro = 0u32;
        for (i, &sr) in rows_list.iter().enumerate() {
            slices.push(MoeConvSlice {
                row_off: ro,
                rows: sr,
                tail: &tails[i],
                conv_w: &conv_w,
                resid: &resids[i],
                pending: None,
                conv_src: None,
                out: &outs_got[i],
                conv_k,
                conv_div,
            });
            ro += sr;
        }

        let _ = k.take_launches();
        let mut bt_got = b.begin();
        k.moe_reduce_conv_resid_slices(
            &mut bt_got,
            &dn,
            &weights,
            total_rows,
            hidden,
            topk,
            &slices,
        )
        .unwrap();
        b.wait(b.commit(bt_got)).unwrap();
        let launches = k.take_launches();
        assert_eq!(
            launches
                .get(FAM_MOE_REDUCE_CONV_RESID_MULTI)
                .copied()
                .unwrap_or(0),
            0,
            "separate resid/out buffers must fall back to single-slice"
        );
        assert_eq!(
            launches
                .get(FAM_MOE_REDUCE_CONV_RESID)
                .copied()
                .unwrap_or(0),
            3
        );

        let mut bt_ref = b.begin();
        let mut ro = 0u32;
        for (i, &sr) in rows_list.iter().enumerate() {
            let dn_s = dn.slice(
                u64::from(ro) * u64::from(topk) * u64::from(hidden),
                u64::from(sr) * u64::from(topk) * u64::from(hidden),
            );
            let w_s = weights.slice(
                u64::from(ro) * u64::from(topk),
                u64::from(sr) * u64::from(topk),
            );
            k.moe_reduce_conv_resid(
                &mut bt_ref,
                &dn_s,
                &w_s,
                &tails[i],
                &conv_w,
                &resids[i],
                None,
                None,
                sr,
                hidden,
                topk,
                conv_k,
                conv_div,
                &outs_ref[i],
            )
            .unwrap();
            ro += sr;
        }
        b.wait(b.commit(bt_ref)).unwrap();
        for i in 0..rows_list.len() {
            assert_eq!(read_raw(&b, &outs_got[i]), read_raw(&b, &outs_ref[i]));
        }
    }

    // Fallback case B: slice with `rows_s = 20 > 16` must fall back cleanly and remain 0-ULP exact.
    run_direct_case(
        &b,
        &k,
        0xBEEF_1234,
        &[(20, true, false), (4, false, false)],
        128,
        4,
        Elem::F32,
        4,
        0,
        "rows_s=20 fallback",
    );
}

#[test]
fn routed_and_native_decode_fused_conv_multi_slot_zero_ulp() {
    let b = backend();
    let k = kernels(&b, None);
    let mut rng = SplitMix64::new(0x7777_4444);

    let experts = 16u32;
    let hidden = 128u32;
    let inter = 128u32;
    let topk = 4u32;
    let conv_k = 4u32;
    let conv_div = 2.0f32;
    let h = hidden as usize;

    let slot_specs = [
        (4u32, true, true),
        (6u32, false, false),
        (8u32, true, false),
        (4u32, false, true),
    ];
    let total_rows: u32 = slot_specs.iter().map(|&(r, _, _)| r).sum();
    let ns = (total_rows * topk) as usize;

    let mut ids_host = Vec::with_capacity(ns);
    for _r in 0..total_rows {
        let mut chosen = Vec::with_capacity(topk as usize);
        while chosen.len() < topk as usize {
            let e = (rng.next_u64() % u64::from(experts)) as u32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids_host.extend_from_slice(&chosen);
    }
    let ids = upload_u32(&b, &ids_host);
    let weights = upload_f32(&b, Elem::F32, &rand_normal_f32(&mut rng, ns, 0.35));
    let conv_w = upload_f32(
        &b,
        Elem::BF16,
        &rand_normal_f32(&mut rng, h * conv_k as usize, 0.2),
    );
    let resid = upload_f32(
        &b,
        Elem::F32,
        &rand_normal_f32(&mut rng, total_rows as usize * h, 0.5),
    );

    let mut tails = Vec::new();
    let mut conv_srcs = Vec::new();
    for &(sr, _, has_tree) in &slot_specs {
        tails.push(upload_f32(
            &b,
            Elem::F32,
            &rand_normal_f32(&mut rng, (conv_k - 1) as usize * h, 0.4),
        ));
        conv_srcs.push(has_tree.then(|| upload_i32(&b, &make_branching_conv_src(sr, &mut rng))));
    }

    // 1. HR-NAX `routed_decode_fused_conv` (both T4 and T8).
    let (x_rot, c_rot, _) = make_rotated_input_f16(&b, &mut rng, total_rows, hidden);
    for tier in [Tier::T4, Tier::T8] {
        let (bank, _) = quant_bank_fixture(&b, &mut rng, tier, experts, hidden, inter);
        let out_multi = alloc_out(&b, Elem::F32, total_rows as usize * h);
        let out_ref = alloc_out(&b, Elem::F32, total_rows as usize * h);
        let pends_multi: Vec<Option<View<MetalBackend>>> = slot_specs
            .iter()
            .map(|&(sr, st, _)| st.then(|| alloc_out(&b, Elem::F32, sr as usize * h)))
            .collect();
        let pends_ref: Vec<Option<View<MetalBackend>>> = slot_specs
            .iter()
            .map(|&(sr, st, _)| st.then(|| alloc_out(&b, Elem::F32, sr as usize * h)))
            .collect();

        let mut resid_views = Vec::new();
        let mut out_multi_views = Vec::new();
        let mut out_ref_views = Vec::new();
        let mut ro = 0u32;
        for &(sr, _, _) in &slot_specs {
            let off = u64::from(ro) * u64::from(hidden);
            let len = u64::from(sr) * u64::from(hidden);
            resid_views.push(resid.slice(off, len));
            out_multi_views.push(out_multi.slice(off, len));
            out_ref_views.push(out_ref.slice(off, len));
            ro += sr;
        }

        let mut slices = Vec::new();
        let mut ro = 0u32;
        for (i, &(sr, _, _)) in slot_specs.iter().enumerate() {
            slices.push(MoeConvSlice {
                row_off: ro,
                rows: sr,
                tail: &tails[i],
                conv_w: &conv_w,
                resid: &resid_views[i],
                pending: pends_multi[i].as_ref(),
                conv_src: conv_srcs[i].as_ref(),
                out: &out_multi_views[i],
                conv_k,
                conv_div,
            });
            ro += sr;
        }

        let _ = k.take_launches();
        let mut bt = b.begin();
        k.routed_decode_fused_conv(
            &mut bt,
            &bank,
            RotatedInput {
                x_rot: &x_rot,
                c: &c_rot,
            },
            total_rows,
            &ids,
            &weights,
            topk,
            4.0,
            25.0,
            None,
            &slices,
        )
        .unwrap();
        b.wait(b.commit(bt)).unwrap();
        let launches = k.take_launches();
        assert_eq!(
            launches
                .get(FAM_MOE_REDUCE_CONV_RESID_MULTI)
                .copied()
                .unwrap_or(0),
            1,
            "{tier:?}: routed_decode_fused_conv must use 1 multi-slot launch"
        );

        // Reference: run each slice independently via single-slice `routed_decode_fused_conv`.
        let mut bt_ref = b.begin();
        let mut ro = 0u32;
        for (i, &(sr, _, _)) in slot_specs.iter().enumerate() {
            let xr_s = x_rot.slice(
                u64::from(ro) * u64::from(hidden),
                u64::from(sr) * u64::from(hidden),
            );
            let c_s = c_rot.slice(u64::from(ro), u64::from(sr));
            let ids_s = ids.slice(
                u64::from(ro) * u64::from(topk),
                u64::from(sr) * u64::from(topk),
            );
            let w_s = weights.slice(
                u64::from(ro) * u64::from(topk),
                u64::from(sr) * u64::from(topk),
            );
            let sl = MoeConvSlice {
                row_off: 0,
                rows: sr,
                tail: &tails[i],
                conv_w: &conv_w,
                resid: &resid_views[i],
                pending: pends_ref[i].as_ref(),
                conv_src: conv_srcs[i].as_ref(),
                out: &out_ref_views[i],
                conv_k,
                conv_div,
            };
            k.routed_decode_fused_conv(
                &mut bt_ref,
                &bank,
                RotatedInput {
                    x_rot: &xr_s,
                    c: &c_s,
                },
                sr,
                &ids_s,
                &w_s,
                topk,
                4.0,
                25.0,
                None,
                &[sl],
            )
            .unwrap();
            ro += sr;
        }
        b.wait(b.commit(bt_ref)).unwrap();

        assert_eq!(
            read_raw(&b, &out_multi),
            read_raw(&b, &out_ref),
            "{tier:?}: routed_decode_fused_conv out mismatch"
        );
        for i in 0..slot_specs.len() {
            if let (Some(pm), Some(pr)) = (&pends_multi[i], &pends_ref[i]) {
                assert_eq!(
                    read_raw(&b, pm),
                    read_raw(&b, pr),
                    "{tier:?}: routed_decode_fused_conv pending[{i}] mismatch"
                );
            }
        }
    }

    // 2. Native `native_decode_fused_conv` (NVFP4 bank).
    let gu_h = rand_native(&mut rng, NativeFmt::NvFp4, experts, 2 * inter, hidden);
    let dn_h = rand_native(&mut rng, NativeFmt::NvFp4, experts, hidden, inter);
    let nbank = NativeExpertBank {
        experts,
        hidden,
        inter,
        gate_up_tile: Elem::F16,
        down_tile: Elem::F16,
        gate_up: gu_h.upload(&b),
        down: dn_h.upload(&b),
    };
    nbank.check().unwrap();
    let x_act = upload_f32(
        &b,
        Elem::F16,
        &rand_normal_f32(&mut rng, total_rows as usize * h, 0.5),
    );
    let out_multi = alloc_out(&b, Elem::F32, total_rows as usize * h);
    let out_ref = alloc_out(&b, Elem::F32, total_rows as usize * h);
    let pends_multi: Vec<Option<View<MetalBackend>>> = slot_specs
        .iter()
        .map(|&(sr, st, _)| st.then(|| alloc_out(&b, Elem::F32, sr as usize * h)))
        .collect();
    let pends_ref: Vec<Option<View<MetalBackend>>> = slot_specs
        .iter()
        .map(|&(sr, st, _)| st.then(|| alloc_out(&b, Elem::F32, sr as usize * h)))
        .collect();

    let mut resid_views = Vec::new();
    let mut out_multi_views = Vec::new();
    let mut out_ref_views = Vec::new();
    let mut ro = 0u32;
    for &(sr, _, _) in &slot_specs {
        let off = u64::from(ro) * u64::from(hidden);
        let len = u64::from(sr) * u64::from(hidden);
        resid_views.push(resid.slice(off, len));
        out_multi_views.push(out_multi.slice(off, len));
        out_ref_views.push(out_ref.slice(off, len));
        ro += sr;
    }

    let mut slices = Vec::new();
    let mut ro = 0u32;
    for (i, &(sr, _, _)) in slot_specs.iter().enumerate() {
        slices.push(MoeConvSlice {
            row_off: ro,
            rows: sr,
            tail: &tails[i],
            conv_w: &conv_w,
            resid: &resid_views[i],
            pending: pends_multi[i].as_ref(),
            conv_src: conv_srcs[i].as_ref(),
            out: &out_multi_views[i],
            conv_k,
            conv_div,
        });
        ro += sr;
    }

    let _ = k.take_launches();
    let mut bt = b.begin();
    k.native_decode_fused_conv(
        &mut bt, &nbank, &x_act, total_rows, &ids, &weights, topk, 4.0, 25.0, None, &slices,
    )
    .unwrap();
    b.wait(b.commit(bt)).unwrap();
    let launches = k.take_launches();
    assert_eq!(
        launches
            .get(FAM_MOE_REDUCE_CONV_RESID_MULTI)
            .copied()
            .unwrap_or(0),
        1,
        "native_decode_fused_conv must use 1 multi-slot launch"
    );

    let mut bt_ref = b.begin();
    let mut ro = 0u32;
    for (i, &(sr, _, _)) in slot_specs.iter().enumerate() {
        let x_s = x_act.slice(
            u64::from(ro) * u64::from(hidden),
            u64::from(sr) * u64::from(hidden),
        );
        let ids_s = ids.slice(
            u64::from(ro) * u64::from(topk),
            u64::from(sr) * u64::from(topk),
        );
        let w_s = weights.slice(
            u64::from(ro) * u64::from(topk),
            u64::from(sr) * u64::from(topk),
        );
        let sl = MoeConvSlice {
            row_off: 0,
            rows: sr,
            tail: &tails[i],
            conv_w: &conv_w,
            resid: &resid_views[i],
            pending: pends_ref[i].as_ref(),
            conv_src: conv_srcs[i].as_ref(),
            out: &out_ref_views[i],
            conv_k,
            conv_div,
        };
        k.native_decode_fused_conv(
            &mut bt_ref,
            &nbank,
            &x_s,
            sr,
            &ids_s,
            &w_s,
            topk,
            4.0,
            25.0,
            None,
            &[sl],
        )
        .unwrap();
        ro += sr;
    }
    b.wait(b.commit(bt_ref)).unwrap();

    assert_eq!(
        read_raw(&b, &out_multi),
        read_raw(&b, &out_ref),
        "native_decode_fused_conv out mismatch"
    );
    for i in 0..slot_specs.len() {
        if let (Some(pm), Some(pr)) = (&pends_multi[i], &pends_ref[i]) {
            assert_eq!(
                read_raw(&b, pm),
                read_raw(&b, pr),
                "native_decode_fused_conv pending[{i}] mismatch"
            );
        }
    }
}
