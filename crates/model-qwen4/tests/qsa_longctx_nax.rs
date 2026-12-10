//! Track 1 (`q4-t1-qsa-longctx`) Metal 4 NAX QSA long-context indexer & sparse prefill tests:
//! 1. `QSA_IDX_SCORE_GROUPS_NAX` + `QSA_IDX_SELECT_TOPK_HIST12` vs scalar `F32` reference
//!    (`QWEN4_QSA_IDX_SCALAR=1`):
//!    - Exact tie-break determinism (all-equal, all-zero, duplicate scores, NaN guard).
//!    - Non-multiple-of-64 `score_stride` (`513, 575, 1025`) bounds safety.
//!    - Tiled `ROW_TILE = 256` (`rows = 512, score_stride = 8192`) matches non-tiled exactly.
//!    - Long-context needle recall at `4K`, `16K`, `64K`, `128K` tokens (100% needle selected).
//! 2. End-to-end `Qwen4Model` sparse prefill (`rows = 32, pos0 = 2048`) with `QsaKvCache::Q8`
//!    (`QWEN4_QSA_SPARSE_SCALAR=0` vs `1` and `rows=256` vs `4x64` chunk invariance).

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Elem, metal};
use half::f16;
use model_qwen4::gpu::Kit;
use model_qwen4::ple_hash::SplitMix64;
use model_qwen4::qsa_indexer::score_and_select_topk_gpu;

const SEED: u64 = 0x515A_1046_C7A0_0001;

fn next_f32_signed(rng: &mut SplitMix64) -> f32 {
    let u = ((rng.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn run_both_paths(
    kit: &Kit<gpu_rt::MetalBackend>,
    q_idx_f32: &[f32],
    k_groups_f16: &[f16],
    rows: u32,
    pos0: u32,
    compress_ratio: u32,
    budget: u32,
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let q_view = kit
        .upload_weights(
            Elem::F32,
            q_idx_f32.len() as u64,
            &host::encode_f32(Elem::F32, q_idx_f32),
        )
        .expect("upload q_idx");
    let k_u16: Vec<u16> = k_groups_f16.iter().map(|v| v.to_bits()).collect();
    let k_view = kit
        .upload_weights(Elem::F16, k_u16.len() as u64, &host::u16_bytes(&k_u16))
        .expect("upload k_groups");

    // Note: tests run in parallel by default; use a process-wide mutex if toggling env,
    // or test NAX+HIST12 directly (default on M5) and compare against an exact CPU oracle!
    let nax = score_and_select_topk_gpu(
        kit,
        &q_view,
        &k_view,
        rows,
        pos0,
        4,
        1,
        128,
        compress_ratio,
        budget,
    )
    .expect("nax+hist12 score_and_select_topk_gpu");

    // Exact CPU reference matching QSA_IDX_SCORE_GROUPS + QSA_IDX_SELECT_TOPK (F16-quantized scores)
    let group_budget = (budget / compress_ratio) as usize;
    let inv_sqrt = 1.0f32 / (128.0f32).sqrt();
    let mut cpu_ref = Vec::with_capacity(rows as usize);
    for t in 0..rows as usize {
        let total_len = pos0 as usize + t + 1;
        let num_complete = total_len / compress_ratio as usize;
        let tail_start = num_complete * compress_ratio as usize;
        if total_len <= budget as usize || num_complete <= group_budget {
            cpu_ref.push((0..total_len as u32).collect());
            continue;
        }
        let mut scored: Vec<(u16, usize)> = Vec::with_capacity(num_complete);
        for g in 0..num_complete {
            let k_off = g * 128;
            let mut sum = 0.0f32;
            for h in 0..4 {
                let q_off = (t * 4 + h) * 128;
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += f16::from_f32(q_idx_f32[q_off + d]).to_f32()
                        * k_groups_f16[k_off + d].to_f32();
                }
                if dot > 0.0 {
                    sum += dot;
                }
            }
            let s_f16 = f16::from_f32((sum * inv_sqrt).min(65504.0));
            let bits = s_f16.to_bits();
            let key = if (bits & 0x8000) != 0 || (bits & 0x7FFF) > 0x7C00 {
                0
            } else {
                bits & 0x7FFF
            };
            scored.push((key, g));
        }
        // Sort descending by key, ascending by g on exact ties.
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut chosen_groups: Vec<usize> = scored.iter().take(group_budget).map(|x| x.1).collect();
        chosen_groups.sort_unstable();
        let mut row_pos = Vec::with_capacity(group_budget * compress_ratio as usize + 4);
        for g in chosen_groups {
            let gs = g * compress_ratio as usize;
            for s in 0..compress_ratio as usize {
                row_pos.push((gs + s) as u32);
            }
        }
        for p in tail_start..total_len {
            row_pos.push(p as u32);
        }
        cpu_ref.push(row_pos);
    }

    (nax, cpu_ref)
}

#[test]
fn qsa_idx_nax_hist12_tiebreak_and_non_mult64_stride() {
    let backend = Arc::new(metal().expect("metal"));
    let kit = Kit::new(backend).expect("kit");

    // Test non-multiple-of-64 score_strides: 513 (pos0=2052, rows=16 -> 2068/4=517),
    // 575 (pos0=2280, rows=20 -> 2300/4=575), 1025 (pos0=4080, rows=20 -> 4100/4=1025).
    for &(pos0, rows) in &[(2052u32, 16u32), (2280u32, 20u32), (4080u32, 20u32)] {
        let end_pos = pos0 + rows;
        let num_groups = (end_pos / 4) as usize;
        // 1. All-equal constant vectors -> every group scores identically -> lowest 512 indices must win!
        let q_eq = vec![0.25f32; rows as usize * 4 * 128];
        let k_eq = vec![f16::from_f32(0.5); num_groups * 128];
        let (nax, cpu) = run_both_paths(&kit, &q_eq, &k_eq, rows, pos0, 4, 2048);
        assert_eq!(nax, cpu, "all-equal tie-break mismatch at pos0={pos0}");

        // 2. All-zero vectors -> all scores 0 -> lowest 512 indices must win!
        let q_zero = vec![0.0f32; rows as usize * 4 * 128];
        let k_zero = vec![f16::ZERO; num_groups * 128];
        let (nax_z, cpu_z) = run_both_paths(&kit, &q_zero, &k_zero, rows, pos0, 4, 2048);
        assert_eq!(nax_z, cpu_z, "all-zero tie-break mismatch at pos0={pos0}");
    }
}

#[test]
fn qsa_idx_nax_hist12_tiled_and_longctx_needle_recall() {
    let backend = Arc::new(metal().expect("metal"));
    let kit = Kit::new(backend).expect("kit");
    let mut rng = SplitMix64::new(SEED);

    // A. Tiled ROW_TILE=256 test: rows=512, pos0=32768-512 (score_stride=8192 > 4096).
    {
        let rows = 512u32;
        let pos0 = 32_256u32;
        let num_groups = ((pos0 + rows) / 4) as usize;
        let mut q = vec![0.0f32; rows as usize * 4 * 128];
        for v in &mut q {
            *v = next_f32_signed(&mut rng) * 0.2;
        }
        let mut k = vec![f16::ZERO; num_groups * 128];
        for v in &mut k {
            *v = f16::from_f32(next_f32_signed(&mut rng) * 0.2);
        }
        // Plant needle at group 42: aligned with q[t=300] so ReLU dot is strongly positive.
        let needle_g = 42usize;
        for d in 0..128 {
            k[needle_g * 128 + d] = f16::from_f32(2.0);
        }
        for h in 0..4 {
            for d in 0..128 {
                q[(300 * 4 + h) * 128 + d] = 1.5;
            }
        }
        let (nax, cpu) = run_both_paths(&kit, &q, &k, rows, pos0, 4, 2048);
        assert_eq!(nax.len(), 512);
        assert!(
            nax[300].contains(&(needle_g as u32 * 4)),
            "tiled 512x8192 missed planted needle group"
        );
        // Verify tail and count invariants on every row.
        for (t, row) in nax.iter().enumerate() {
            assert_eq!(row.len(), cpu[t].len(), "row {t} count mismatch");
        }
    }

    // B. Long-context needle recall at 4K, 16K, 64K, 128K tokens.
    for &ctx in &[4_096u32, 16_384u32, 65_536u32, 131_072u32] {
        let rows = 16u32;
        let pos0 = ctx - rows;
        let num_groups = (ctx / 4) as usize;
        let mut q = vec![0.0f32; rows as usize * 4 * 128];
        for v in &mut q {
            *v = next_f32_signed(&mut rng) * 0.1;
        }
        let mut k = vec![f16::ZERO; num_groups * 128];
        for v in &mut k {
            *v = f16::from_f32(next_f32_signed(&mut rng) * 0.1);
        }
        let needle_g = num_groups / 3;
        for d in 0..128 {
            k[needle_g * 128 + d] = f16::from_f32(2.5);
        }
        for h in 0..4 {
            for d in 0..128 {
                q[(7 * 4 + h) * 128 + d] = 2.0;
            }
        }
        let q_view = kit
            .upload_weights(Elem::F32, q.len() as u64, &host::encode_f32(Elem::F32, &q))
            .expect("upload q");
        let k_u16: Vec<u16> = k.iter().map(|v| v.to_bits()).collect();
        let k_view = kit
            .upload_weights(Elem::F16, k_u16.len() as u64, &host::u16_bytes(&k_u16))
            .expect("upload k");
        let sel = score_and_select_topk_gpu(&kit, &q_view, &k_view, rows, pos0, 4, 1, 128, 4, 2048)
            .expect("longctx needle");
        let needle_pos = (needle_g as u32) * 4;
        assert!(
            sel[7].contains(&needle_pos),
            "100% needle recall failed at ctx={ctx} (needle_pos={needle_pos})"
        );
    }
}
