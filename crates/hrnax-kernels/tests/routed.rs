//! Metal GPU parity and strict 0-ULP decode row-invariance tests for routed MoE `T4` (Cand A)
//! and `T8` (Cand B) expert banks across `Phase::Decode` and `Phase::Prefill`, `HwClass::Nax`
//! and forced `HwClass::Simd`, `OutT ∈ {F32, BF16, F16}`, capped and uncapped SwiGLU.

mod common;

use gpu_rt::{Backend, Elem};
use hrnax_format::Tier;
use hrnax_kernels::{HrnaxRouted, HwClass, Phase, sort_slots};
use hrnax_ref::SplitMix64;

fn make_routing_overlapping(
    rng: &mut SplitMix64,
    rows: usize,
    experts: u32,
    topk: usize,
) -> (Vec<u32>, Vec<f32>) {
    // Deliberately concentrate expert IDs into a hot subset so rows 0..rows heavily SHARE
    // experts inside decode buckets (cnt = 2..16), stressing bucket reuse + 0-ULP invariance!
    let mut ids = Vec::with_capacity(rows * topk);
    let mut weights = Vec::with_capacity(rows * topk);
    for r in 0..rows {
        let mut chosen = Vec::with_capacity(topk);
        let mut w_row = Vec::with_capacity(topk);
        for k in 0..topk {
            // Half the slots draw from shared hot experts [0..topk+2], half from full pool.
            let mut e = if k < topk / 2 {
                ((r + k) as u32) % (experts.min(topk as u32 + 2))
            } else {
                (rng.next_u64() as u32) % experts
            };
            while chosen.contains(&e) {
                e = (e + 1) % experts;
            }
            chosen.push(e);
            w_row.push(0.1 + 0.4 * ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32));
        }
        let sum: f32 = w_row.iter().sum();
        for w in &mut w_row {
            *w /= sum;
        }
        ids.extend(chosen);
        weights.extend(w_row);
    }
    (ids, weights)
}

#[allow(clippy::too_many_arguments)]
fn check_routed_parity(
    tier: Tier,
    force_class: Option<HwClass>,
    experts: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
    decode_ms: &[u32],
    prefill_ms: &[u32],
    caps: (f32, f32),
    outs: &[Elem],
) {
    let b = common::backend();
    let runner = common::kernels(&b, force_class);
    let mut rng =
        SplitMix64::new(0x4D4F_4500 ^ (u64::from(hidden) << 12) ^ u64::from(inter) ^ (tier as u64));

    let (bank, oracle) = common::quant_bank_fixture(&b, &mut rng, tier, experts, hidden, inter);
    let max_m = decode_ms
        .iter()
        .chain(prefill_ms.iter())
        .copied()
        .max()
        .unwrap() as usize;
    let x_raw = common::rand_normal_f32(&mut rng, max_m * hidden as usize, 0.9);
    let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
    let (ids_all, wts_all) = make_routing_overlapping(&mut rng, max_m, experts, topk as usize);

    let want_all = oracle.forward_f64(
        &x_f64,
        max_m,
        &ids_all,
        &wts_all,
        topk as usize,
        f64::from(caps.0),
        f64::from(caps.1),
    );

    let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
    let ids_dev = common::upload_u32(&b, &ids_all);
    let wts_dev = common::upload_f32(&b, Elem::F32, &wts_all);

    for &out_elem in outs {
        let bar = match out_elem {
            Elem::F32 => 2e-3,
            Elem::F16 => 2.5e-3,
            Elem::BF16 => 6e-3,
            _ => unreachable!(),
        };

        // Decode cases
        for &m in decode_ms {
            let x = x_dev.slice(0, u64::from(m) * u64::from(hidden));
            let ids = ids_dev.slice(0, u64::from(m) * u64::from(topk));
            let wts = wts_dev.slice(0, u64::from(m) * u64::from(topk));
            let out = common::alloc_out(&b, out_elem, m as usize * hidden as usize);

            let call = HrnaxRouted {
                x: &x,
                rows: m,
                ids: &ids,
                weights: &wts,
                topk,
                gate_cap: caps.0,
                up_cap: caps.1,
                out: &out,
            };
            let mut batch = b.begin();
            runner
                .routed(&mut batch, &bank, &call, Phase::Decode)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();

            let got = common::read_f32(&b, &out);
            let err = common::rel_rms(&got, &want_all[..m as usize * hidden as usize]);
            assert!(
                err < bar,
                "routed Decode tier={tier} hw={:?} M={m} out={out_elem:?} caps={caps:?}: rel_rms={err:.3e} >= {bar:.3e}",
                runner.hw_class()
            );
        }

        // Prefill cases (both `routed(..., Phase::Prefill)` and zero-sync `routed_prefill_sorted`)
        for &m in prefill_ms {
            let x = x_dev.slice(0, u64::from(m) * u64::from(hidden));
            let nslots = m as usize * topk as usize;
            let ids = ids_dev.slice(0, nslots as u64);
            let wts = wts_dev.slice(0, nslots as u64);
            let out = common::alloc_out(&b, out_elem, m as usize * hidden as usize);

            let call = HrnaxRouted {
                x: &x,
                rows: m,
                ids: &ids,
                weights: &wts,
                topk,
                gate_cap: caps.0,
                up_cap: caps.1,
                out: &out,
            };
            let mut batch = b.begin();
            runner
                .routed(&mut batch, &bank, &call, Phase::Prefill)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();

            let got = common::read_f32(&b, &out);
            let err = common::rel_rms(&got, &want_all[..m as usize * hidden as usize]);
            assert!(
                err < bar,
                "routed Prefill tier={tier} hw={:?} M={m} out={out_elem:?} caps={caps:?}: rel_rms={err:.3e} >= {bar:.3e}",
                runner.hw_class()
            );

            // Also verify zero-sync `routed_prefill_sorted` matches byte-for-byte with `routed(..., Prefill)`.
            let (sids_host, ord_host) = sort_slots(&ids_all[..nslots]);
            let sids_dev = common::upload_u32(&b, &sids_host);
            let ord_dev = common::upload_i32(&b, &ord_host);
            let out2 = common::alloc_out(&b, out_elem, m as usize * hidden as usize);
            let call2 = HrnaxRouted {
                x: &x,
                rows: m,
                ids: &ids,
                weights: &wts,
                topk,
                gate_cap: caps.0,
                up_cap: caps.1,
                out: &out2,
            };
            let mut batch = b.begin();
            runner
                .routed_prefill_sorted(&mut batch, &bank, &call2, &sids_dev, &ord_dev)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            assert_eq!(common::read_raw(&b, &out), common::read_raw(&b, &out2));
        }
    }
}

#[test]
fn routed_moe_t4_and_t8_decode_and_prefill_nax_and_simd() {
    for &tier in &[Tier::T4, Tier::T8] {
        // Default HW class (NAX on M5) with Inkling softcap (4.0, 25.0) and odd-128 tail K=384/1152
        check_routed_parity(
            tier,
            None,
            16,
            384,
            256,
            4,
            &[1, 8, 16],
            &[1, 17, 65],
            (4.0, 25.0),
            &[Elem::F32, Elem::BF16, Elem::F16],
        );
        // Uncapped SwiGLU (0.0, 0.0) on odd-128 tail inter=128
        check_routed_parity(
            tier,
            None,
            12,
            256,
            128,
            4,
            &[1, 8],
            &[1, 17],
            (0.0, 0.0),
            &[Elem::F32],
        );
        // Forced HwClass::Simd fallback (verifies both Decode and Prefill SIMD paths!)
        check_routed_parity(
            tier,
            Some(HwClass::Simd),
            16,
            384,
            256,
            4,
            &[1, 8],
            &[1, 17, 65],
            (4.0, 25.0),
            &[Elem::F32, Elem::BF16],
        );
    }
}

#[test]
fn routed_moe_t4_and_t8_decode_strict_zero_ulp_with_shared_experts() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x0000_0050_E0E0);

    // Use Inkling-like topk=8 and odd-128 tail dimensions (hidden=384, inter=128) AND
    // even-256 dimensions (hidden=512, inter=256) with heavy cross-row expert sharing!
    for &tier in &[Tier::T4, Tier::T8] {
        for &(experts, hidden, inter, topk) in &[(16u32, 384u32, 128u32, 8u32), (24, 512, 256, 8)] {
            let (bank, _oracle) =
                common::quant_bank_fixture(&b, &mut rng, tier, experts, hidden, inter);
            let x_raw = common::rand_normal_f32(&mut rng, 16 * hidden as usize, 0.85);
            let (mut ids_all, wts_all) =
                make_routing_overlapping(&mut rng, 16, experts, topk as usize);
            // Force EVERY row 1..16 to share at least 4 exact experts with row 0!
            for r in 1..16usize {
                for k in 0..4usize {
                    ids_all[r * topk as usize + k] = ids_all[k];
                }
            }

            let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
            let ids_dev = common::upload_u32(&b, &ids_all);
            let wts_dev = common::upload_f32(&b, Elem::F32, &wts_all);

            for &out_elem in &[Elem::F32, Elem::BF16, Elem::F16] {
                let row_bytes = hidden as usize * out_elem.size();
                let mut ref_row0: Option<Vec<u8>> = None;

                for &m in &[1u32, 2, 4, 7, 8, 16] {
                    let x = x_dev.slice(0, u64::from(m) * u64::from(hidden));
                    let ids = ids_dev.slice(0, u64::from(m) * u64::from(topk));
                    let wts = wts_dev.slice(0, u64::from(m) * u64::from(topk));
                    let out = common::alloc_out(&b, out_elem, m as usize * hidden as usize);

                    let _ = runner.take_launches();
                    let call = HrnaxRouted {
                        x: &x,
                        rows: m,
                        ids: &ids,
                        weights: &wts,
                        topk,
                        gate_cap: 4.0,
                        up_cap: 25.0,
                        out: &out,
                    };
                    let mut batch = b.begin();
                    runner
                        .routed(&mut batch, &bank, &call, Phase::Decode)
                        .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                    let launches = runner.take_launches();
                    if m == 1 {
                        assert_eq!(
                            launches.get("hrnax_moe_bucket_plan").copied().unwrap_or(0),
                            0,
                            "M=1 must skip moe_bucket_plan, got {launches:?}"
                        );
                        if tier == Tier::T4 && hrnax_kernels::routed::decode_gumid_enabled() {
                            assert_eq!(
                                launches.get("hrnax_t4_moe_m1_gumid").copied().unwrap_or(0),
                                1,
                                "T4 M=1 with HRNAX_DECODE_GUMID must launch hrnax_t4_moe_m1_gumid once, got {launches:?}"
                            );
                            assert_eq!(
                                launches.get("hrnax_hfull_rot_f32").copied().unwrap_or(0),
                                1,
                                "T4 M=1 with HRNAX_DECODE_GUMID must launch hrnax_hfull_rot_f32 once, got {launches:?}"
                            );
                            assert_eq!(
                                launches.get("hrnax_t4_moe_m1_row").copied().unwrap_or(0),
                                1,
                                "T4 M=1 with HRNAX_DECODE_GUMID must launch hrnax_t4_moe_m1_row once (down), got {launches:?}"
                            );
                        } else {
                            let m1_fam = match tier {
                                Tier::T4 => "hrnax_t4_moe_m1_row",
                                Tier::T8 => "hrnax_t8_moe_m1_row",
                            };
                            assert_eq!(
                                launches.get(m1_fam).copied().unwrap_or(0),
                                2,
                                "M=1 must launch {m1_fam} twice (gate_up + down), got {launches:?}"
                            );
                        }
                    } else {
                        assert_eq!(
                            launches.get("hrnax_moe_bucket_plan").copied().unwrap_or(0),
                            1
                        );
                    }

                    let raw = common::read_raw(&b, &out);
                    let row0 = raw[..row_bytes].to_vec();
                    if let Some(ref base) = ref_row0 {
                        assert_eq!(
                            &row0, base,
                            "0-ULP violation in routed MoE decode: tier={tier} H={hidden} I={inter} out={out_elem:?} M={m} != M=1"
                        );
                    } else {
                        ref_row0 = Some(row0);
                    }
                }
            }
        }
    }
}

#[test]
fn routed_warm_compiles_decode_and_prefill() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x1122_3344);
    let (bank, _) = common::quant_bank_fixture(&b, &mut rng, Tier::T4, 8, 256, 128);
    runner
        .warm_routed(&bank, Phase::Decode, &[1, 8], 4, Elem::BF16)
        .unwrap();
    runner
        .warm_routed(&bank, Phase::Prefill, &[16], 4, Elem::BF16)
        .unwrap();
    assert!(runner.compiled_pipelines() >= 6);
    let launches = runner.take_launches();
    assert!(launches.contains_key("hrnax_t4_moe_m1_row"));
    assert!(launches.contains_key("hrnax_t4_moe_bucket_row"));
    if runner.hw_class() == HwClass::Nax {
        assert!(launches.contains_key("hrnax_t4_moe_prefill_row_nax"));
    } else {
        assert!(launches.contains_key("hrnax_t4_moe_sorted_simd"));
    }
}

#[test]
fn routed_moe_duplicate_ids_within_row_zero_ulp() {
    // Adversarial test: duplicate expert IDs inside a single row (exceeding MAX_CNT=2 at M=2)
    // must still split across buckets cleanly and match M=1 (m1_row) byte-for-byte.
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xD0B1_E1D5);

    for &tier in &[Tier::T4, Tier::T8] {
        let (experts, hidden, inter, topk) = (8u32, 256u32, 128u32, 4u32);
        let (bank, _oracle) =
            common::quant_bank_fixture(&b, &mut rng, tier, experts, hidden, inter);
        let x_raw = common::rand_normal_f32(&mut rng, 8 * hidden as usize, 0.8);
        // Every row picks expert 2 three times and expert 5 once!
        let mut ids_all = Vec::with_capacity(8 * topk as usize);
        let mut wts_all = Vec::with_capacity(8 * topk as usize);
        for _ in 0..8 {
            ids_all.extend_from_slice(&[2u32, 2, 5, 2]);
            wts_all.extend_from_slice(&[0.3f32, 0.2, 0.25, 0.25]);
        }
        let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
        let ids_dev = common::upload_u32(&b, &ids_all);
        let wts_dev = common::upload_f32(&b, Elem::F32, &wts_all);

        let mut ref_row0: Option<Vec<u8>> = None;
        let row_bytes = hidden as usize * 4;
        for &m in &[1u32, 2, 4, 8] {
            let x = x_dev.slice(0, u64::from(m) * u64::from(hidden));
            let ids = ids_dev.slice(0, u64::from(m) * u64::from(topk));
            let wts = wts_dev.slice(0, u64::from(m) * u64::from(topk));
            let out = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
            let call = HrnaxRouted {
                x: &x,
                rows: m,
                ids: &ids,
                weights: &wts,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out,
            };
            let mut batch = b.begin();
            runner
                .routed(&mut batch, &bank, &call, Phase::Decode)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let row0 = common::read_raw(&b, &out)[..row_bytes].to_vec();
            if let Some(ref base) = ref_row0 {
                assert_eq!(
                    &row0, base,
                    "duplicate-id 0-ULP mismatch tier={tier} M={m} != M=1"
                );
            } else {
                ref_row0 = Some(row0);
            }
        }
    }
}

#[test]
fn routed_moe_over_256_experts_and_multi_chunk_decode() {
    // Exercises the `experts > 256` planner branch (e.g. 300 experts) AND decode chunking (`M = 20 > 16`).
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x0300_E200);
    let (experts, hidden, inter, topk) = (300u32, 128u32, 128u32, 4u32);
    let (bank, oracle) = common::quant_bank_fixture(&b, &mut rng, Tier::T4, experts, hidden, inter);

    let rows = 20usize;
    let x_raw = common::rand_normal_f32(&mut rng, rows * hidden as usize, 0.8);
    let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
    let mut ids = Vec::with_capacity(rows * topk as usize);
    let mut wts = Vec::with_capacity(rows * topk as usize);
    for r in 0..rows {
        // Include high expert indices (>= 256) alongside low indices.
        for k in 0..topk as usize {
            let e = match k {
                0 => 299 - (r as u32 % 16),
                1 => 260 + (r as u32 % 8),
                2 => (r as u32) % 4,
                _ => ((r * 17 + 7) as u32) % experts,
            };
            ids.push(e);
            wts.push(0.25f32);
        }
    }
    let want = oracle.forward_f64(&x_f64, rows, &ids, &wts, topk as usize, 4.0, 25.0);

    let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
    let ids_dev = common::upload_u32(&b, &ids);
    let wts_dev = common::upload_f32(&b, Elem::F32, &wts);

    for &phase in &[Phase::Decode, Phase::Prefill] {
        let out = common::alloc_out(&b, Elem::F32, rows * hidden as usize);
        let call = HrnaxRouted {
            x: &x_dev,
            rows: rows as u32,
            ids: &ids_dev,
            weights: &wts_dev,
            topk,
            gate_cap: 4.0,
            up_cap: 25.0,
            out: &out,
        };
        let mut batch = b.begin();
        runner.routed(&mut batch, &bank, &call, phase).unwrap();
        b.wait(b.commit(batch)).unwrap();
        let err = common::rel_rms(&common::read_f32(&b, &out), &want);
        assert!(err < 2e-3, "E=300 M=20 {phase:?}: rel_rms={err:.3e}");

        // Verify parity vs M=1 on NAX (`nax_min=12` uses F32 gu_slots, <= 2e-3 vs F16 gumid)
        // AND strict 0-ULP invariance on SIMD (`nax_min=0` uses gumid for all rows).
        if phase == Phase::Decode {
            let x17 = x_dev.slice(17 * u64::from(hidden), u64::from(hidden));
            let ids17 = ids_dev.slice(17 * u64::from(topk), u64::from(topk));
            let wts17 = wts_dev.slice(17 * u64::from(topk), u64::from(topk));
            let out17 = common::alloc_out(&b, Elem::F32, hidden as usize);
            let call17 = HrnaxRouted {
                x: &x17,
                rows: 1,
                ids: &ids17,
                weights: &wts17,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out17,
            };
            let mut batch = b.begin();
            runner
                .routed(&mut batch, &bank, &call17, Phase::Decode)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let all_f32 = common::read_f32(&b, &out);
            let row17_f64: Vec<f64> = common::read_f32(&b, &out17)
                .into_iter()
                .map(f64::from)
                .collect();
            let row_h = hidden as usize;
            let rel17 = common::rel_rms(&all_f32[17 * row_h..18 * row_h], &row17_f64);
            assert!(
                rel17 <= 2e-3,
                "E=300 M=20 row 17 vs M=1 rel_rms={rel17:.3e}"
            );

            let runner_simd = common::kernels(&b, Some(HwClass::Simd));
            let out_simd = common::alloc_out(&b, Elem::F32, rows * hidden as usize);
            let call_simd = HrnaxRouted {
                x: &x_dev,
                rows: rows as u32,
                ids: &ids_dev,
                weights: &wts_dev,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out_simd,
            };
            let mut b_simd = b.begin();
            runner_simd
                .routed(&mut b_simd, &bank, &call_simd, Phase::Decode)
                .unwrap();
            b.wait(b.commit(b_simd)).unwrap();
            let simd_raw = common::read_raw(&b, &out_simd);
            let row_b = hidden as usize * 4;
            assert_eq!(
                &simd_raw[17 * row_b..18 * row_b],
                common::read_raw(&b, &out17).as_slice(),
                "0-ULP violation on SIMD M=20 row 17"
            );
        }
    }
}

#[test]
fn routed_moe_prefill_adaptive_tm_and_edge_row_counts_parity() {
    // Verifies exact numerical parity against `hrnax-ref` f64 oracle across ALL adaptive
    // `(TM, TN, NSG)` regimes (TM = 8, 16, 32, 64) and non-multiple per-expert row counts
    // `{1, 7, 9, 15, 17, 31, 33, 63, 65, 127}` for both T4 and T8, OutT ∈ {F32, BF16, F16}.
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xED6E_7311);

    // 1. Unit check on `choose_prefill_nax_tile` across Inkling 2 Mini (E=128, topk=8) sweep.
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_nax_tile(Tier::T4, 8, 128),
        (8, 64, 1)
    );
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_nax_tile(Tier::T4, 64 * 8, 128),
        (16, 64, 1)
    );
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_nax_tile(Tier::T4, 256 * 8, 128),
        (16, 64, 1)
    );
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_nax_tile(Tier::T4, 512 * 8, 128),
        (32, 64, 2)
    );
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_nax_tile(Tier::T4, 1024 * 8, 128),
        (32, 64, 2)
    );
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_nax_tile(Tier::T4, 2048 * 8, 128),
        (64, 64, 4)
    );
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_nax_tile(Tier::T8, 256 * 8, 128),
        (32, 64, 2)
    );
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_nax_tile(Tier::T8, 2048 * 8, 128),
        (64, 64, 4)
    );

    // 2. Full routed prefill parity across all 4 TM regimes using edge expert counts:
    //    `[1, 7, 9, 15, 17, 31, 33, 63, 65, 127]` (sum = 368 slots -> 92 rows at topk=4,
    //    plus a second bank with 4 experts hitting TM=64 with mean_rows=92 > 80!).
    let edge_counts: [usize; 10] = [1, 7, 9, 15, 17, 31, 33, 63, 65, 127];
    let total_slots: usize = edge_counts.iter().sum();
    assert_eq!(total_slots, 368);
    let topk = 4u32;
    let rows = (total_slots / topk as usize) as u32;

    for &tier in &[Tier::T4, Tier::T8] {
        // Case A: E=12 (mean_rows = 30 -> TM=32 for T4/T8; also slice to 2 rows -> TM=8,
        // 32 rows -> mean_rows=10 -> TM=16 for T4 / TM=32 for T8) with exact edge counts on experts 0..10.
        let (experts_a, hidden, inter) = (12u32, 256u32, 128u32);
        let (bank_a, oracle_a) =
            common::quant_bank_fixture(&b, &mut rng, tier, experts_a, hidden, inter);

        // Assign exact per-expert counts across all `total_slots` slots, shuffled across tokens.
        let mut flat_ids = Vec::with_capacity(total_slots);
        for (e, &cnt) in edge_counts.iter().enumerate() {
            flat_ids.extend(std::iter::repeat_n(e as u32, cnt));
        }
        // Deterministic Fisher-Yates shuffle so slots aren't pre-sorted!
        for i in (1..flat_ids.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            flat_ids.swap(i, j);
        }
        let wts: Vec<f32> = (0..total_slots)
            .map(|i| 0.15 + 0.05 * ((i % 4) as f32))
            .collect();
        let x_raw = common::rand_normal_f32(&mut rng, rows as usize * hidden as usize, 0.8);
        let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
        let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
        let ids_dev = common::upload_u32(&b, &flat_ids);
        let wts_dev = common::upload_f32(&b, Elem::F32, &wts);

        // Check M=2 (nslots=8 -> TM=8), M=32 (nslots=128, mean=10 -> TM=16/32), M=92 (exact edge counts, TM=32).
        for &m in &[2u32, 32, rows] {
            let nsl = m as usize * topk as usize;
            let want = oracle_a.forward_f64(
                &x_f64[..m as usize * hidden as usize],
                m as usize,
                &flat_ids[..nsl],
                &wts[..nsl],
                topk as usize,
                4.0,
                25.0,
            );
            for &out_elem in &[Elem::F32, Elem::BF16, Elem::F16] {
                let bar = match out_elem {
                    Elem::F32 => 2e-3,
                    Elem::F16 => 2.5e-3,
                    Elem::BF16 => 6e-3,
                    _ => unreachable!(),
                };
                let x = x_dev.slice(0, u64::from(m) * u64::from(hidden));
                let ids = ids_dev.slice(0, nsl as u64);
                let w = wts_dev.slice(0, nsl as u64);
                let out = common::alloc_out(&b, out_elem, m as usize * hidden as usize);
                let call = HrnaxRouted {
                    x: &x,
                    rows: m,
                    ids: &ids,
                    weights: &w,
                    topk,
                    gate_cap: 4.0,
                    up_cap: 25.0,
                    out: &out,
                };
                let mut batch = b.begin();
                runner
                    .routed(&mut batch, &bank_a, &call, Phase::Prefill)
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let got = common::read_f32(&b, &out);
                let err = common::rel_rms(&got, &want);
                assert!(
                    err < bar,
                    "edge prefill tier={tier} M={m} out={out_elem:?}: rel_rms={err:.3e} >= {bar:.3e}"
                );
            }
        }

        // Case B: E=4 with counts [127, 65, 33, 17] + [63, 31, 15, 9] -> 360 slots (90 rows, mean_rows=90 > 80 -> TM=64!)
        // Tests TM=64 with all three tail-spec branches (<=16, <=32, >32) + multi-tile experts (65, 127)!
        let (experts_b, rows_b) = (4u32, 90u32);
        let (bank_b, oracle_b) =
            common::quant_bank_fixture(&b, &mut rng, tier, experts_b, hidden, inter);
        // Counts sum to 360 = 90 * 4: expert 0 gets 127 (64+63), expert 1 gets 145 (64+64+17),
        // expert 2 gets 73 (64+9), expert 3 gets 15 (<=16 tail)!
        let counts_b = [127usize, 145, 73, 15];
        assert_eq!(counts_b.iter().sum::<usize>(), (rows_b * topk) as usize);
        let mut ids_b = Vec::with_capacity((rows_b * topk) as usize);
        for (e, &cnt) in counts_b.iter().enumerate() {
            ids_b.extend(std::iter::repeat_n(e as u32, cnt));
        }
        for i in (1..ids_b.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            ids_b.swap(i, j);
        }
        let wts_b = vec![0.25f32; ids_b.len()];
        let xb_raw = common::rand_normal_f32(&mut rng, rows_b as usize * hidden as usize, 0.8);
        let xb_f64 = common::round_elem_f64(Elem::BF16, &xb_raw);
        let want_b = oracle_b.forward_f64(
            &xb_f64,
            rows_b as usize,
            &ids_b,
            &wts_b,
            topk as usize,
            4.0,
            25.0,
        );
        let xb_dev = common::upload_f32(&b, Elem::BF16, &xb_raw);
        let idsb_dev = common::upload_u32(&b, &ids_b);
        let wtsb_dev = common::upload_f32(&b, Elem::F32, &wts_b);
        let out_b = common::alloc_out(&b, Elem::F32, rows_b as usize * hidden as usize);
        let call_b = HrnaxRouted {
            x: &xb_dev,
            rows: rows_b,
            ids: &idsb_dev,
            weights: &wtsb_dev,
            topk,
            gate_cap: 4.0,
            up_cap: 25.0,
            out: &out_b,
        };
        let mut batch = b.begin();
        runner
            .routed(&mut batch, &bank_b, &call_b, Phase::Prefill)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got_b = common::read_f32(&b, &out_b);
        let err_b = common::rel_rms(&got_b, &want_b);
        assert!(
            err_b < 2e-3,
            "TM=64 edge prefill tier={tier} counts={counts_b:?}: rel_rms={err_b:.3e}"
        );
    }
}

#[test]
fn routed_decode_fused_conv_zero_ulp_and_row_invariant_t4_and_t8() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xF05E_C047);

    let (experts, hidden, inter, topk, conv_k) = (16u32, 256u32, 128u32, 8u32, 4u32);
    let keep = conv_k - 1;
    let conv_div = (f64::from(conv_k + 1)).sqrt() as f32;

    for &tier in &[Tier::T4, Tier::T8] {
        let (bank, _oracle) =
            common::quant_bank_fixture(&b, &mut rng, tier, experts, hidden, inter);
        let x_raw = common::rand_normal_f32(&mut rng, 16 * hidden as usize, 0.85);
        let tail_raw = common::rand_normal_f32(&mut rng, keep as usize * hidden as usize, 0.4);
        let cw_raw = common::rand_normal_f32(&mut rng, hidden as usize * conv_k as usize, 0.3);
        let resid_raw = common::rand_normal_f32(&mut rng, 16 * hidden as usize, 0.7);
        let (mut ids_all, wts_all) = make_routing_overlapping(&mut rng, 16, experts, topk as usize);
        for r in 1..16usize {
            for k in 0..4usize {
                ids_all[r * topk as usize + k] = ids_all[k];
            }
        }

        let x_dev = common::upload_f32(&b, Elem::F32, &x_raw);
        let x_rot_all = common::alloc_out(&b, Elem::F16, 16 * hidden as usize);
        let c_all = common::alloc_out(&b, Elem::F32, 16);
        {
            let mut batch = b.begin();
            runner
                .hfull_only(
                    &mut batch,
                    &x_dev,
                    &bank.gate_up_su,
                    16,
                    hidden,
                    &x_rot_all,
                    &c_all,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
        }
        let tail_dev = common::upload_f32(&b, Elem::F32, &tail_raw);
        let cw_dev = common::upload_f32(&b, Elem::F32, &cw_raw);
        let resid_dev = common::upload_f32(&b, Elem::F32, &resid_raw);
        let ids_dev = common::upload_u32(&b, &ids_all);
        let wts_dev = common::upload_f32(&b, Elem::F32, &wts_all);

        let mut ref_out0: Option<Vec<u8>> = None;
        let mut ref_pend0: Option<Vec<u8>> = None;
        let row_bytes = hidden as usize * 4;

        for &m in &[1u32, 2, 4, 7, 8, 16] {
            let xr = x_rot_all.slice(0, u64::from(m) * u64::from(hidden));
            let cr = c_all.slice(0, u64::from(m));
            let ids = ids_dev.slice(0, u64::from(m) * u64::from(topk));
            let wts = wts_dev.slice(0, u64::from(m) * u64::from(topk));
            let resid = resid_dev.slice(0, u64::from(m) * u64::from(hidden));
            let out_fused = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
            let pend_fused = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
            let out_plain = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);

            let sl = hrnax_kernels::MoeConvSlice {
                row_off: 0,
                rows: m,
                tail: &tail_dev,
                conv_w: &cw_dev,
                resid: &resid,
                pending: Some(&pend_fused),
                conv_src: None,
                out: &out_fused,
                conv_k,
                conv_div,
            };
            let mut batch = b.begin();
            runner
                .routed_decode_fused_conv(
                    &mut batch,
                    &bank,
                    hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                    m,
                    &ids,
                    &wts,
                    topk,
                    4.0,
                    25.0,
                    None,
                    &[sl],
                )
                .unwrap();
            runner
                .routed_prerotated(
                    &mut batch,
                    &bank,
                    hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                    m,
                    &ids,
                    &wts,
                    topk,
                    4.0,
                    25.0,
                    Phase::Decode,
                    &out_plain,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();

            // `pending` (the pre-conv MoE output `m`) must match unfused `routed_prerotated` bit-for-bit!
            let pend_raw = common::read_raw(&b, &pend_fused);
            let plain_raw = common::read_raw(&b, &out_plain);
            assert_eq!(
                pend_raw, plain_raw,
                "fused conv pending != unfused routed_prerotated: tier={tier} M={m}"
            );

            // Row 0 of fused output & pending must be 0-ULP identical across M = 1, 2, 4, 7, 8, 16!
            let out_raw = common::read_raw(&b, &out_fused);
            let row0_out = out_raw[..row_bytes].to_vec();
            let row0_pend = pend_raw[..row_bytes].to_vec();
            if let Some(ref base) = ref_out0 {
                assert_eq!(
                    &row0_out, base,
                    "0-ULP row-0 out mismatch in routed_decode_fused_conv: tier={tier} M={m} != M=1"
                );
                assert_eq!(
                    &row0_pend,
                    ref_pend0.as_ref().unwrap(),
                    "0-ULP row-0 pending mismatch in routed_decode_fused_conv: tier={tier} M={m} != M=1"
                );
            } else {
                ref_out0 = Some(row0_out);
                ref_pend0 = Some(row0_pend);
            }

            // Verify exact CPU f32 static conv + residual matches GPU fused output bit-for-bit!
            let m_vals = common::read_f32(&b, &out_plain);
            let got_out = common::read_f32(&b, &out_fused);
            let h = hidden as usize;
            for t in 0..m as usize {
                for c in 0..h {
                    let mut acc = 0.0f32;
                    for j in 0..conv_k as usize {
                        let s = t + j;
                        let v = if s < keep as usize {
                            tail_raw[s * h + c]
                        } else {
                            m_vals[(s - keep as usize) * h + c]
                        };
                        acc += cw_raw[c * conv_k as usize + j] * v;
                    }
                    let want = resid_raw[t * h + c] + (acc + m_vals[t * h + c]) / conv_div;
                    assert_eq!(
                        got_out[t * h + c].to_bits(),
                        want.to_bits(),
                        "fused conv bit mismatch tier={tier} M={m} t={t} c={c}: got={} want={want}",
                        got_out[t * h + c]
                    );
                }
            }
        }
    }
}

#[test]
fn routed_decode_m17_to_m64_and_fused_conv_matches_m1_and_oracle() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let runner_simd = common::kernels(&b, Some(HwClass::Simd));
    let mut rng = SplitMix64::new(0x1732_6464);

    let (experts, hidden, inter, topk, conv_k) = (32u32, 256u32, 128u32, 8u32, 4u32);
    let keep = conv_k - 1;
    let conv_div = (f64::from(conv_k + 1)).sqrt() as f32;

    for &tier in &[Tier::T4, Tier::T8] {
        let (bank, oracle) = common::quant_bank_fixture(&b, &mut rng, tier, experts, hidden, inter);
        let x_raw = common::rand_normal_f32(&mut rng, 64 * hidden as usize, 0.85);
        let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
        let tail_raw = common::rand_normal_f32(&mut rng, keep as usize * hidden as usize, 0.4);
        let cw_raw = common::rand_normal_f32(&mut rng, hidden as usize * conv_k as usize, 0.3);
        let resid_raw = common::rand_normal_f32(&mut rng, 64 * hidden as usize, 0.7);
        // Expert 0 appears in all 64 rows (cnt up to 64!), expert 1 in ~20 rows (cnt=20), plus cold tail.
        let (mut ids_all, wts_all) = make_routing_overlapping(&mut rng, 64, experts, topk as usize);
        for r in 0..64usize {
            let row = &mut ids_all[r * topk as usize..(r + 1) * topk as usize];
            if let Some(pos) = row.iter().position(|&e| e == 0) {
                row.swap(0, pos);
            } else {
                row[0] = 0;
            }
        }

        let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
        let x_rot_all = common::alloc_out(&b, Elem::F16, 64 * hidden as usize);
        let c_all = common::alloc_out(&b, Elem::F32, 64);
        {
            let mut batch = b.begin();
            runner
                .hfull_only(
                    &mut batch,
                    &x_dev,
                    &bank.gate_up_su,
                    64,
                    hidden,
                    &x_rot_all,
                    &c_all,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
        }
        let tail_dev = common::upload_f32(&b, Elem::F32, &tail_raw);
        let cw_dev = common::upload_f32(&b, Elem::F32, &cw_raw);
        let resid_dev = common::upload_f32(&b, Elem::F32, &resid_raw);
        let ids_dev = common::upload_u32(&b, &ids_all);
        let wts_dev = common::upload_f32(&b, Elem::F32, &wts_all);

        // Build M=1 sequential reference for all 64 rows.
        let mut seq_m1_raw = Vec::with_capacity(64 * hidden as usize * 4);
        for r in 0..64u64 {
            let out1 = common::alloc_out(&b, Elem::F32, hidden as usize);
            let mut batch = b.begin();
            runner
                .routed_prerotated(
                    &mut batch,
                    &bank,
                    hrnax_kernels::RotatedInput {
                        x_rot: &x_rot_all.slice(r * u64::from(hidden), u64::from(hidden)),
                        c: &c_all.slice(r, 1),
                    },
                    1,
                    &ids_dev.slice(r * u64::from(topk), u64::from(topk)),
                    &wts_dev.slice(r * u64::from(topk), u64::from(topk)),
                    topk,
                    4.0,
                    25.0,
                    Phase::Decode,
                    &out1,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            seq_m1_raw.extend_from_slice(&common::read_raw(&b, &out1));
        }

        let want_all = oracle.forward_f64(&x_f64, 64, &ids_all, &wts_all, topk as usize, 4.0, 25.0);

        let mut last_m_vals = Vec::new();
        for &m in &[17u32, 32, 48, 64] {
            let xr = x_rot_all.slice(0, u64::from(m) * u64::from(hidden));
            let cr = c_all.slice(0, u64::from(m));
            let ids = ids_dev.slice(0, u64::from(m) * u64::from(topk));
            let wts = wts_dev.slice(0, u64::from(m) * u64::from(topk));

            // 1. Pure R_CAP=8 SIMD loop (cnt up to 64) must be 0-ULP bit-identical to M=1!
            let out_simd = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
            let mut b_simd = b.begin();
            runner_simd
                .routed_prerotated(
                    &mut b_simd,
                    &bank,
                    hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                    m,
                    &ids,
                    &wts,
                    topk,
                    4.0,
                    25.0,
                    Phase::Decode,
                    &out_simd,
                )
                .unwrap();
            b.wait(b.commit(b_simd)).unwrap();
            assert_eq!(
                common::read_raw(&b, &out_simd),
                seq_m1_raw[..m as usize * hidden as usize * 4],
                "R_CAP=8 SIMD loop M={m} tier={tier} != M=1 0-ULP"
            );

            // 2. Hybrid NAX+SIMD decode matches f64 oracle <= 2e-3.
            let out = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
            let mut batch = b.begin();
            runner
                .routed_prerotated(
                    &mut batch,
                    &bank,
                    hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                    m,
                    &ids,
                    &wts,
                    topk,
                    4.0,
                    25.0,
                    Phase::Decode,
                    &out,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let got = common::read_f32(&b, &out);
            let got_raw = common::read_raw(&b, &out);
            let rel_f64 = common::rel_rms(&got, &want_all[..m as usize * hidden as usize]);
            assert!(
                rel_f64 <= 2e-3,
                "routed M={m} tier={tier} vs f64 rel_rms={rel_f64:.3e}"
            );
            if m == 64 {
                last_m_vals = got.clone();
            }

            // 3. routed_decode_fused_conv at M=32 and M=64 (single-slice + pending): 0-ULP vs unfused!
            if m == 32 || m == 64 {
                let resid = resid_dev.slice(0, u64::from(m) * u64::from(hidden));
                let out_f = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
                let pend_f = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
                let sl = hrnax_kernels::MoeConvSlice {
                    row_off: 0,
                    rows: m,
                    tail: &tail_dev,
                    conv_w: &cw_dev,
                    resid: &resid,
                    pending: Some(&pend_f),
                    conv_src: None,
                    out: &out_f,
                    conv_k,
                    conv_div,
                };
                let mut batch = b.begin();
                runner
                    .routed_decode_fused_conv(
                        &mut batch,
                        &bank,
                        hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                        m,
                        &ids,
                        &wts,
                        topk,
                        4.0,
                        25.0,
                        None,
                        &[sl],
                    )
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();
                assert_eq!(
                    common::read_raw(&b, &pend_f),
                    got_raw,
                    "routed_decode_fused_conv M={m} tier={tier} pending != routed_prerotated"
                );
                let got_o = common::read_f32(&b, &out_f);
                let h = hidden as usize;
                let mut want_o = vec![0.0f64; m as usize * h];
                for t in 0..m as usize {
                    for c in 0..h {
                        let mut acc = 0.0f32;
                        for j in 0..conv_k as usize {
                            let s = t + j;
                            let v = if s < keep as usize {
                                tail_raw[s * h + c]
                            } else {
                                got[(s - keep as usize) * h + c]
                            };
                            acc += cw_raw[c * conv_k as usize + j] * v;
                        }
                        want_o[t * h + c] =
                            f64::from(resid_raw[t * h + c] + (acc + got[t * h + c]) / conv_div);
                    }
                }
                let rel_o = common::rel_rms(&got_o, &want_o);
                assert!(
                    rel_o <= 1e-5,
                    "routed_decode_fused_conv M={m} tier={tier} out vs pending+conv rel_rms={rel_o:.3e}"
                );
            }
        }

        // 4. 8-slot (8 x 8 = 64) multi-slice routed_decode_fused_conv.
        let out_slots = common::alloc_out(&b, Elem::F32, 64 * hidden as usize);
        let resid_all = resid_dev.slice(0, 64 * u64::from(hidden));
        let resid_views: Vec<_> = (0..8u32)
            .map(|s| resid_all.slice(u64::from(s * 8) * u64::from(hidden), 8 * u64::from(hidden)))
            .collect();
        let out_views: Vec<_> = (0..8u32)
            .map(|s| out_slots.slice(u64::from(s * 8) * u64::from(hidden), 8 * u64::from(hidden)))
            .collect();
        let slices8: Vec<_> = (0..8usize)
            .map(|s| hrnax_kernels::MoeConvSlice {
                row_off: (s * 8) as u32,
                rows: 8,
                tail: &tail_dev,
                conv_w: &cw_dev,
                resid: &resid_views[s],
                pending: None,
                conv_src: None,
                out: &out_views[s],
                conv_k,
                conv_div,
            })
            .collect();
        let mut batch = b.begin();
        runner
            .routed_decode_fused_conv(
                &mut batch,
                &bank,
                hrnax_kernels::RotatedInput {
                    x_rot: &x_rot_all,
                    c: &c_all,
                },
                64,
                &ids_dev,
                &wts_dev,
                topk,
                4.0,
                25.0,
                None,
                &slices8,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got_8 = common::read_f32(&b, &out_slots);
        let h = hidden as usize;
        let mut want_8 = vec![0.0f64; 64 * h];
        for sl in 0..8usize {
            for t in 0..8usize {
                let g_t = sl * 8 + t;
                for c in 0..h {
                    let mut acc = 0.0f32;
                    for j in 0..conv_k as usize {
                        let s = t + j;
                        let v = if s < keep as usize {
                            tail_raw[s * h + c]
                        } else {
                            last_m_vals[(sl * 8 + s - keep as usize) * h + c]
                        };
                        acc += cw_raw[c * conv_k as usize + j] * v;
                    }
                    want_8[g_t * h + c] = f64::from(
                        resid_raw[g_t * h + c] + (acc + last_m_vals[g_t * h + c]) / conv_div,
                    );
                }
            }
        }
        let rel_8 = common::rel_rms(&got_8, &want_8);
        assert!(
            rel_8 <= 1e-5,
            "routed_decode_fused_conv 8x8=64 tier={tier} rel_rms={rel_8:.3e}"
        );
    }
}

#[test]
fn hfull_rot_f32_f16_input_matches_f32_and_oracle() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xF160_4070);
    let rows = 19u32;

    for &k_dim in &[128u32, 384, 1152] {
        let x_raw = common::rand_normal_f32(&mut rng, rows as usize * k_dim as usize, 0.75);
        // Round to exact F16 values so F16 and F32 inputs represent the exact same numbers.
        let x_f16_f64 = common::round_elem_f64(Elem::F16, &x_raw);
        let x_f16_f32: Vec<f32> = x_f16_f64.iter().map(|&v| v as f32).collect();

        let mut want_y = x_f16_f64.clone();
        hrnax_ref::full_row_rotate_f64(&mut want_y, k_dim as usize);
        let want_c = hrnax_ref::row_mid_riser_scalar_f64(&want_y, rows as usize, k_dim as usize);

        let x_f16 = common::upload_f32(&b, Elem::F16, &x_f16_f32);
        let x_f32 = common::upload_f32(&b, Elem::F32, &x_f16_f32);
        let y_from_f16 = common::alloc_out(&b, Elem::F16, rows as usize * k_dim as usize);
        let c_from_f16 = common::alloc_out(&b, Elem::F32, rows as usize);
        let y_from_f32 = common::alloc_out(&b, Elem::F16, rows as usize * k_dim as usize);
        let c_from_f32 = common::alloc_out(&b, Elem::F32, rows as usize);

        let mut batch = b.begin();
        runner
            .hfull_rot_f32(&mut batch, &x_f16, rows, k_dim, &y_from_f16, &c_from_f16)
            .unwrap();
        runner
            .hfull_rot_f32(&mut batch, &x_f32, rows, k_dim, &y_from_f32, &c_from_f32)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let got_y16 = common::read_f32(&b, &y_from_f16);
        let got_y32 = common::read_f32(&b, &y_from_f32);
        let got_c16 = common::read_f32(&b, &c_from_f16);
        let got_c32 = common::read_f32(&b, &c_from_f32);
        assert_eq!(
            got_y16, got_y32,
            "F16 vs F32 hfull_rot_f32 y mismatch K={k_dim}"
        );
        assert_eq!(
            got_c16, got_c32,
            "F16 vs F32 hfull_rot_f32 c mismatch K={k_dim}"
        );

        let err_y = common::rel_rms(&got_y16, &want_y);
        let err_c = common::rel_rms(&got_c16, &want_c);
        assert!(
            err_y < 1e-3,
            "hfull_rot_f32 F16 y rel_rms={err_y:.3e} K={k_dim}"
        );
        assert!(
            err_c < 1e-4,
            "hfull_rot_f32 F16 c rel_rms={err_c:.3e} K={k_dim}"
        );
    }
}

#[test]
fn t4_moe_prefill_row_nax_tn128_and_bf16_scatter_reduce_parity() {
    use gpu_rt::{Arg, Launch, TemplateValue};
    use hrnax_kernels::defs;

    let b = common::backend();
    let runner = common::kernels(&b, None);
    if runner.hw_class() != HwClass::Nax {
        return;
    }
    let mut rng = SplitMix64::new(0x7412_8BF1);

    // Default `choose_prefill_down_nax_tile` keeps TN=64 when HRNAX_MOE_DN_TN is unset.
    let expected_dn_tile = if std::env::var("HRNAX_MOE_DN_TN").as_deref() == Ok("128") {
        (32, 128, 4)
    } else {
        (32, 64, 2)
    };
    assert_eq!(
        hrnax_kernels::routed::choose_prefill_down_nax_tile(Tier::T4, 512 * 8, 128),
        expected_dn_tile
    );

    // Non-multiple of 128? hidden=384 (3 x 128 -> tests partial TN=128 tail!) and inter=256.
    let (experts, hidden, inter, topk) = (4u32, 384u32, 256u32, 4u32);
    let (bank, oracle) = common::quant_bank_fixture(&b, &mut rng, Tier::T4, experts, hidden, inter);

    // Cover all 4 TM regimes with TN=128: (8,128,1), (16,128,2), (32,128,4), (64,128,4).
    for &(rows, tm, nsg) in &[(2u32, 8u32, 1u32), (8, 16, 2), (24, 32, 4), (72, 64, 4)] {
        let nslots = rows * topk;
        let x_raw = common::rand_normal_f32(&mut rng, rows as usize * hidden as usize, 0.85);
        let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
        let (ids, wts) = make_routing_overlapping(&mut rng, rows as usize, experts, topk as usize);
        let want = oracle.forward_f64(&x_f64, rows as usize, &ids, &wts, topk as usize, 4.0, 25.0);

        let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
        let wts_dev = common::upload_f32(&b, Elem::F32, &wts);
        let (sids_h, ord_h) = sort_slots(&ids);
        let sids_dev = common::upload_u32(&b, &sids_h);
        let ord_dev = common::upload_i32(&b, &ord_h);

        let x_rot = common::alloc_out(&b, Elem::F16, rows as usize * hidden as usize);
        let c_in = common::alloc_out(&b, Elem::F32, rows as usize);
        let max_tiles = nslots.min(nslots.div_ceil(tm) + experts);
        let tile_exp = common::alloc_out(&b, Elem::U32, max_tiles as usize);
        let tile_off = common::alloc_out(&b, Elem::U32, max_tiles as usize);
        let tile_len = common::alloc_out(&b, Elem::U32, max_tiles as usize);
        let inv_ord = common::alloc_out(&b, Elem::U32, nslots as usize);
        let x_sorted = common::alloc_out(&b, Elem::F16, nslots as usize * hidden as usize);
        let c_sorted = common::alloc_out(&b, Elem::F32, nslots as usize);
        let mid_pre = common::alloc_out(&b, Elem::F16, nslots as usize * inter as usize);
        let mid_sorted = common::alloc_out(&b, Elem::F16, nslots as usize * inter as usize);
        let c_mid = common::alloc_out(&b, Elem::F32, nslots as usize);

        let plan_pipe = b
            .pipeline(
                &defs::moe_tile_plan(),
                &gpu_rt::Instance {
                    templates: &[("TM", TemplateValue::Int(tm as i32))],
                    inputs: &[
                        (Elem::U32, false),
                        (Elem::I32, false),
                        (Elem::U32, true),
                        (Elem::U32, true),
                        (Elem::U32, true),
                    ],
                    outputs: &[Elem::U32, Elem::U32, Elem::U32, Elem::U32],
                },
            )
            .unwrap();
        let gather_pipe = b
            .pipeline(
                &defs::moe_gather_rot(),
                &gpu_rt::Instance {
                    templates: &[],
                    inputs: &[
                        (Elem::F16, false),
                        (Elem::F32, false),
                        (Elem::I32, false),
                        (Elem::U32, true),
                        (Elem::U32, true),
                    ],
                    outputs: &[Elem::F16, Elem::F32],
                },
            )
            .unwrap();

        let mut batch = b.begin();
        runner
            .hfull_only(
                &mut batch,
                &x_dev,
                &bank.gate_up_su,
                rows,
                hidden,
                &x_rot,
                &c_in,
            )
            .unwrap();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &plan_pipe,
                inputs: &[
                    Arg::Buf(&sids_dev),
                    Arg::Buf(&ord_dev),
                    Arg::scalar_u32(nslots),
                    Arg::scalar_u32(experts),
                    Arg::scalar_u32(max_tiles),
                ],
                outputs: &[&tile_exp, &tile_off, &tile_len, &inv_ord],
                grid: [256, 1, 1],
                group: [256, 1, 1],
            },
        )
        .unwrap();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &gather_pipe,
                inputs: &[
                    Arg::Buf(&x_rot),
                    Arg::Buf(&c_in),
                    Arg::Buf(&ord_dev),
                    Arg::scalar_u32(hidden),
                    Arg::scalar_u32(topk),
                ],
                outputs: &[&x_sorted, &c_sorted],
                grid: [hidden / 8, nslots, 1],
                group: [(hidden / 8).min(256), 1, 1],
            },
        )
        .unwrap();
        runner
            .t4_moe_prefill_gumid(
                &mut batch,
                &x_sorted,
                &c_sorted,
                &bank.gate_up_w,
                &bank.gate_up_s,
                &bank.down_su,
                &tile_exp,
                &tile_off,
                &tile_len,
                max_tiles,
                tm,
                64,
                if tm <= 16 {
                    1
                } else if tm == 32 {
                    2
                } else {
                    4
                },
                hidden,
                2 * inter,
                4.0,
                25.0,
                &mid_pre,
            )
            .unwrap();
        runner
            .hfull_rot_f32(&mut batch, &mid_pre, nslots, inter, &mid_sorted, &c_mid)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();

        for &dn_elem in &[Elem::F32, Elem::BF16] {
            let dn_sorted = common::alloc_out(&b, dn_elem, nslots as usize * hidden as usize);
            let out = common::alloc_out(&b, Elem::F32, rows as usize * hidden as usize);
            let dn_pipe = b
                .pipeline(
                    &defs::t4_moe_prefill_nax(),
                    &gpu_rt::Instance {
                        templates: &[
                            ("TM", TemplateValue::Int(tm as i32)),
                            ("TN", TemplateValue::Int(128)),
                            ("NSG", TemplateValue::Int(nsg as i32)),
                            ("OutT", TemplateValue::Type(dn_elem)),
                        ],
                        inputs: &[
                            (Elem::F16, false),
                            (Elem::F32, false),
                            (Elem::U8, false),
                            (Elem::F16, false),
                            (Elem::U32, false),
                            (Elem::U32, false),
                            (Elem::U32, false),
                            (Elem::I32, true),
                            (Elem::I32, true),
                        ],
                        outputs: &[dn_elem],
                    },
                )
                .unwrap();
            let red_pipe = b
                .pipeline(
                    &defs::moe_scatter_reduce(),
                    &gpu_rt::Instance {
                        templates: &[("OutT", TemplateValue::Type(Elem::F32))],
                        inputs: &[
                            (dn_elem, false),
                            (Elem::U32, false),
                            (Elem::F32, false),
                            (Elem::U32, true),
                            (Elem::U32, true),
                        ],
                        outputs: &[Elem::F32],
                    },
                )
                .unwrap();
            let tg = nsg * 32;
            let mut batch = b.begin();
            b.dispatch(
                &mut batch,
                &Launch {
                    pipeline: &dn_pipe,
                    inputs: &[
                        Arg::Buf(&mid_sorted),
                        Arg::Buf(&c_mid),
                        Arg::Buf(&bank.down_w),
                        Arg::Buf(&bank.down_s),
                        Arg::Buf(&tile_exp),
                        Arg::Buf(&tile_off),
                        Arg::Buf(&tile_len),
                        Arg::scalar_i32(hidden as i32),
                        Arg::scalar_i32(inter as i32),
                    ],
                    outputs: &[&dn_sorted],
                    grid: [max_tiles * tg, hidden.div_ceil(128), 1],
                    group: [tg, 1, 1],
                },
            )
            .unwrap();
            b.dispatch(
                &mut batch,
                &Launch {
                    pipeline: &red_pipe,
                    inputs: &[
                        Arg::Buf(&dn_sorted),
                        Arg::Buf(&inv_ord),
                        Arg::Buf(&wts_dev),
                        Arg::scalar_u32(hidden),
                        Arg::scalar_u32(topk),
                    ],
                    outputs: &[&out],
                    grid: [hidden / 4, rows, 1],
                    group: [(hidden / 4).min(256), 1, 1],
                },
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();

            let err = common::rel_rms(&common::read_f32(&b, &out), &want);
            let bar = if dn_elem == Elem::BF16 { 3e-3 } else { 2e-3 };
            assert!(
                err <= bar,
                "T4 TN=128 TM={tm} NSG={nsg} dn={dn_elem:?} rows={rows}: rel_rms={err:.3e} > {bar:.3e}"
            );
        }
    }
}

#[test]
fn routed_t4_decode_gumid_zero_ulp_and_unfused_parity() {
    // When spawned as a child with `HRNAX_GUMID_CHILD_OUT`, run M=1 and M=8 with the inherited
    // `HRNAX_DECODE_GUMID` env setting, verify launch families, and write raw F32 outputs to file.
    if let Ok(out_path) = std::env::var("HRNAX_GUMID_CHILD_OUT") {
        let b = common::backend();
        let runner = common::kernels(&b, None);
        let mut rng = SplitMix64::new(0x601D_CAFE);
        let (experts, hidden, inter, topk) = (16u32, 384u32, 256u32, 8u32);
        let (bank, _oracle) =
            common::quant_bank_fixture(&b, &mut rng, Tier::T4, experts, hidden, inter);
        let x_raw = common::rand_normal_f32(&mut rng, 8 * hidden as usize, 0.85);
        let (mut ids_all, wts_all) = make_routing_overlapping(&mut rng, 8, experts, topk as usize);
        for r in 1..8usize {
            for k in 0..4usize {
                ids_all[r * topk as usize + k] = ids_all[k];
            }
        }
        let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
        let ids_dev = common::upload_u32(&b, &ids_all);
        let wts_dev = common::upload_f32(&b, Elem::F32, &wts_all);

        let gumid_on = hrnax_kernels::routed::decode_gumid_enabled();
        let mut payload = Vec::new();
        for &m in &[1u32, 8u32] {
            let x = x_dev.slice(0, u64::from(m) * u64::from(hidden));
            let ids = ids_dev.slice(0, u64::from(m) * u64::from(topk));
            let wts = wts_dev.slice(0, u64::from(m) * u64::from(topk));
            let out = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
            let _ = runner.take_launches();
            let call = HrnaxRouted {
                x: &x,
                rows: m,
                ids: &ids,
                weights: &wts,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out,
            };
            let mut batch = b.begin();
            runner
                .routed(&mut batch, &bank, &call, Phase::Decode)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let launches = runner.take_launches();
            if m == 1 {
                assert_eq!(
                    launches.get("hrnax_t4_moe_m1_gumid").copied().unwrap_or(0),
                    u64::from(gumid_on)
                );
                assert_eq!(
                    launches.get("hrnax_t4_moe_m1_row").copied().unwrap_or(0),
                    if gumid_on { 1 } else { 2 }
                );
            } else {
                assert_eq!(
                    launches
                        .get("hrnax_t4_moe_bucket_gumid")
                        .copied()
                        .unwrap_or(0),
                    u64::from(gumid_on)
                );
                assert_eq!(
                    launches
                        .get("hrnax_t4_moe_bucket_row")
                        .copied()
                        .unwrap_or(0),
                    if gumid_on { 1 } else { 2 }
                );
            }
            payload.extend_from_slice(&common::read_raw(&b, &out));
        }
        std::fs::write(out_path, payload).unwrap();
        return;
    }

    // 1. Direct kernel check: M=1 `t4_moe_m1_gumid` vs M=2..8 `t4_moe_bucket_gumid` 0-ULP invariance
    //    across odd-128 tail (H=384, I=128) and even-256 (H=512, I=256), capped and uncapped.
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x601D_0001);
    for &(experts, hidden, inter, topk, caps) in &[
        (16u32, 384u32, 128u32, 8u32, (4.0f32, 25.0f32)),
        (16u32, 512u32, 256u32, 8u32, (0.0f32, 0.0f32)),
    ] {
        let (bank, oracle) =
            common::quant_bank_fixture(&b, &mut rng, Tier::T4, experts, hidden, inter);
        let x_raw = common::rand_normal_f32(&mut rng, 8 * hidden as usize, 0.85);
        let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
        let (mut ids_all, wts_all) = make_routing_overlapping(&mut rng, 8, experts, topk as usize);
        for r in 1..8usize {
            for k in 0..4usize {
                ids_all[r * topk as usize + k] = ids_all[k];
            }
        }
        let want_all = oracle.forward_f64(
            &x_f64,
            8,
            &ids_all,
            &wts_all,
            topk as usize,
            f64::from(caps.0),
            f64::from(caps.1),
        );
        let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
        let ids_dev = common::upload_u32(&b, &ids_all);
        let wts_dev = common::upload_f32(&b, Elem::F32, &wts_all);

        let mut ref_row0: Option<Vec<u8>> = None;
        let row_bytes = hidden as usize * 4;
        for &m in &[1u32, 2, 4, 7, 8] {
            let x = x_dev.slice(0, u64::from(m) * u64::from(hidden));
            let ids = ids_dev.slice(0, u64::from(m) * u64::from(topk));
            let wts = wts_dev.slice(0, u64::from(m) * u64::from(topk));
            let out = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
            let call = HrnaxRouted {
                x: &x,
                rows: m,
                ids: &ids,
                weights: &wts,
                topk,
                gate_cap: caps.0,
                up_cap: caps.1,
                out: &out,
            };
            let mut batch = b.begin();
            runner
                .routed(&mut batch, &bank, &call, Phase::Decode)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let raw = common::read_raw(&b, &out);
            let row0 = raw[..row_bytes].to_vec();
            if let Some(ref base) = ref_row0 {
                assert_eq!(
                    &row0, base,
                    "gumid 0-ULP mismatch H={hidden} I={inter} M={m} != M=1"
                );
            } else {
                ref_row0 = Some(row0);
            }
            let got = common::read_f32(&b, &out);
            let err = common::rel_rms(&got, &want_all[..m as usize * hidden as usize]);
            assert!(
                err <= 2e-3,
                "gumid vs f64 oracle H={hidden} I={inter} M={m}: rel_rms={err:.3e}"
            );
        }
    }

    // 2. Subprocess A/B check: `HRNAX_DECODE_GUMID=1` vs `HRNAX_DECODE_GUMID=0` (unfused
    //    `gate_up + mid_softcap_hfull`) -> parity <= 2e-3 rel_rms and strict M=1 == M=8 row 0!
    let exe = std::env::current_exe().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let p_on = dir.path().join("gumid_on.bin");
    let p_off = dir.path().join("gumid_off.bin");
    for (val, path) in [("1", &p_on), ("0", &p_off)] {
        let st = std::process::Command::new(&exe)
            .arg("--exact")
            .arg("routed_t4_decode_gumid_zero_ulp_and_unfused_parity")
            .env("HRNAX_DECODE_GUMID", val)
            .env("HRNAX_GUMID_CHILD_OUT", path)
            .status()
            .unwrap();
        assert!(st.success(), "child HRNAX_DECODE_GUMID={val} failed");
    }
    let bytes_on = std::fs::read(&p_on).unwrap();
    let bytes_off = std::fs::read(&p_off).unwrap();
    assert_eq!(bytes_on.len(), bytes_off.len());
    let hidden = 384usize;
    let row_b = hidden * 4;
    // Both M=1 and M=8 in `bytes_on` must be 0-ULP identical on row 0, and likewise in `bytes_off`.
    assert_eq!(bytes_on[..row_b], bytes_on[row_b..2 * row_b]);
    assert_eq!(bytes_off[..row_b], bytes_off[row_b..2 * row_b]);
    let f_on = gpu_rt::elem::host::decode_f32(Elem::F32, &bytes_on);
    let f_off: Vec<f64> = gpu_rt::elem::host::decode_f32(Elem::F32, &bytes_off)
        .into_iter()
        .map(f64::from)
        .collect();
    let err = common::rel_rms(&f_on, &f_off);
    assert!(
        err <= 2e-3,
        "HRNAX_DECODE_GUMID=1 vs 0 (unfused) rel_rms={err:.3e} > 2e-3"
    );
}
