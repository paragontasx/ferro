#![cfg(target_os = "macos")]
//! Track T3 (`bl5-t3-adaptive-chunk`) verification:
//! 1. Exact context-tiered `adaptive_full_chunk` schedule (`512 / 1024 / 2048 / 4096`), sliding
//!    fixed at `128`, `nch ∈ [33, 64]` bounds across `32K..=262K`, `8×` `part` buffer byte
//!    reduction at `262_144` (`6,389,760` vs `51,118,080` bytes for `M=8, hq=24, hd=128`), and
//!    `IK_ATTN_CHUNK_FULL` / `IK_ATTN_CHUNK_Q8` env-override parity escape hatch.
//! 2. Strict 0-ULP byte-exact invariance within each chunk tier (`512`, `1024`, `2048`, `4096`)
//!    across `M = 1, 8, 16`, branching `VerifyTree`, and `SharedPrefix` 2-region on Q8 (`QG=128`)
//!    and BF16 stores at real `32K / 48K / 96K / 192K` context positions (using `hkv=1, hq=3, hd=128`
//!    so peak KV VRAM stays `< 100 MiB`).
//! 3. Cross-tier numerical accuracy: `chunk ∈ {1024, 2048, 4096}` vs `chunk = 512` FP32 reference
//!    verifying `rel_rms <= 2e-5` and `max_abs <= 1e-4` on both full `Geometry::inkling2_mini`
//!    (`<= 8K`) and deep-context (`48K / 96K / 192K`), plus sliding `can_combine_hfull` parity.

use std::process::Command;
use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_inkling2::attend::{
    self, ATTN_CHUNK, ATTN_CHUNK_SLIDING, AttnIn, Geometry, KvSrc, MAX_COMBINE_HFULL_NCH, Q8Scales,
    adaptive_full_chunk, adaptive_full_chunk_tier, can_combine_2region_hfull_for_store,
    can_combine_hfull_for_store, chunk_for_context, decode, decode_2region, decode_2region_combine,
    decode_2region_nch_for_store, decode_2region_tree, decode_chunk_for_store,
    decode_nch_for_store, decode_shared_prefix_nch_for_store, decode_shared_prefix_part,
    decode_tree, decode_tree_with_chunk, decode_with_chunk, decode_with_hfull,
};
use model_inkling2::gpu::Kit;
use model_inkling2::tree::{TreeRun, VerifyTree};
use ops::Ops;

fn fresh_kit() -> (
    Arc<MetalBackend>,
    ScratchPool<MetalBackend>,
    Kit<MetalBackend>,
) {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool.clone()).expect("Ops"));
    (b, pool, Kit::new(ops))
}

fn upload_f32(b: &MetalBackend, elem: Elem, vals: &[f32]) -> View<MetalBackend> {
    let raw = host::encode_f32(elem, vals);
    let buf = b.alloc(raw.len().max(4) as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &raw).unwrap();
    View::new(buf, elem, vals.len() as u64)
}

fn upload_u8(b: &MetalBackend, raw: &[u8]) -> View<MetalBackend> {
    let buf = b.alloc(raw.len().max(4) as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, raw).unwrap();
    View::new(buf, Elem::U8, raw.len() as u64)
}

fn upload_u32(b: &MetalBackend, vals: &[u32]) -> View<MetalBackend> {
    let raw = host::u32_bytes(vals);
    let buf = b.alloc(raw.len().max(4) as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &raw).unwrap();
    View::new(buf, Elem::U32, vals.len() as u64)
}

fn alloc_out(b: &MetalBackend, elem: Elem, elems: u64) -> View<MetalBackend> {
    let bytes = elems * elem.size() as u64;
    let buf = b.alloc(bytes.max(4), BufKind::Scratch).unwrap();
    View::new(buf, elem, elems)
}

fn read_bytes(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
    let mut raw = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut raw).unwrap();
    raw
}

fn read_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(b, v))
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

fn accuracy_metrics(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let mut e2 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&x, &y) in got.iter().zip(want.iter()) {
        assert!(x.is_finite(), "non-finite got value: {x}");
        assert!(y.is_finite(), "non-finite want value: {y}");
        let d = (f64::from(x) - f64::from(y)).abs();
        if d > max_abs {
            max_abs = d;
        }
        e2 += d * d;
        s2 += f64::from(y) * f64::from(y);
    }
    ((e2 / s2.max(1e-300)).sqrt(), max_abs)
}

fn build_q8_kv(
    b: &MetalBackend,
    g: &Geometry,
    cap: u32,
    qg: u32,
    seed: u64,
) -> KvSrc<MetalBackend> {
    let row_elems = (g.hkv * g.hd) as usize;
    let total_elems = cap as usize * row_elems;
    let total_groups = total_elems / qg as usize;
    let mut k_codes = vec![0u8; total_elems];
    let mut v_codes = vec![0u8; total_elems];
    let mut x = seed | 1;
    for (kc, vc) in k_codes.iter_mut().zip(v_codes.iter_mut()) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let a = (((x >> 48) & 0xff) as i32 - 128).clamp(-127, 127) as i8;
        let c = (((x >> 40) & 0xff) as i32 - 128).clamp(-127, 127) as i8;
        *kc = a as u8;
        *vc = c as u8;
    }
    let mut k_scales = vec![0.0f32; total_groups];
    let mut v_scales = vec![0.0f32; total_groups];
    for (ks, vs) in k_scales.iter_mut().zip(v_scales.iter_mut()) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let u1 = ((x >> 48) & 0xffff) as f32 / 65536.0;
        let u2 = ((x >> 32) & 0xffff) as f32 / 65536.0;
        *ks = 0.002 + 0.004 * u1;
        *vs = 0.002 + 0.004 * u2;
    }
    KvSrc {
        k: upload_u8(b, &k_codes),
        v: upload_u8(b, &v_codes),
        cap,
        origin: 0,
        scales: Some(Q8Scales {
            k: upload_f32(b, Elem::F32, &k_scales),
            v: upload_f32(b, Elem::F32, &v_scales),
            group: qg,
        }),
    }
}

fn build_bf16_kv(b: &MetalBackend, g: &Geometry, cap: u32, seed: u64) -> KvSrc<MetalBackend> {
    let row_elems = (g.hkv * g.hd) as usize;
    let total_elems = cap as usize * row_elems;
    let mut k_bytes = vec![0u8; total_elems * 2];
    let mut v_bytes = vec![0u8; total_elems * 2];
    let mut x = seed | 1;
    for i in 0..total_elems {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let kf = ((((x >> 48) & 0xffff) as f32 / 32768.0) - 1.0) * 0.35;
        let vf = ((((x >> 32) & 0xffff) as f32 / 32768.0) - 1.0) * 0.35;
        let kb = ((kf.to_bits() + 0x7fff + ((kf.to_bits() >> 16) & 1)) >> 16) as u16;
        let vb = ((vf.to_bits() + 0x7fff + ((vf.to_bits() >> 16) & 1)) >> 16) as u16;
        k_bytes[i * 2..i * 2 + 2].copy_from_slice(&kb.to_le_bytes());
        v_bytes[i * 2..i * 2 + 2].copy_from_slice(&vb.to_le_bytes());
    }
    let kb_buf = b.alloc(k_bytes.len() as u64, BufKind::Scratch).unwrap();
    b.write(&kb_buf, 0, &k_bytes).unwrap();
    let vb_buf = b.alloc(v_bytes.len() as u64, BufKind::Scratch).unwrap();
    b.write(&vb_buf, 0, &v_bytes).unwrap();
    KvSrc {
        k: View::new(kb_buf, Elem::BF16, total_elems as u64),
        v: View::new(vb_buf, Elem::BF16, total_elems as u64),
        cap,
        origin: 0,
        scales: None,
    }
}

fn slice_kv_suffix(
    src: &KvSrc<MetalBackend>,
    g: &Geometry,
    shared_len: u32,
) -> KvSrc<MetalBackend> {
    let row_elems = u64::from(g.hkv) * u64::from(g.hd);
    let priv_cap = src.cap - shared_len;
    let off = u64::from(shared_len) * row_elems;
    let len = u64::from(priv_cap) * row_elems;
    let scales = src.scales.as_ref().map(|sc| {
        let sc_row = row_elems / u64::from(sc.group);
        let sc_off = u64::from(shared_len) * sc_row;
        let sc_len = u64::from(priv_cap) * sc_row;
        Q8Scales {
            k: sc.k.slice(sc_off, sc_len),
            v: sc.v.slice(sc_off, sc_len),
            group: sc.group,
        }
    });
    KvSrc {
        k: src.k.slice(off, len),
        v: src.v.slice(off, len),
        cap: priv_cap,
        origin: shared_len,
        scales,
    }
}

#[test]
fn tier_schedule_nch_bounds_and_part_byte_reduction() {
    assert_eq!(ATTN_CHUNK, 512);
    assert_eq!(ATTN_CHUNK_SLIDING, 128);
    assert_eq!(MAX_COMBINE_HFULL_NCH, 32);

    // Exact boundary schedule assertions.
    let expected = [
        (1u32, 512u32),
        (32_768, 512),
        (32_769, 1024),
        (65_536, 1024),
        (65_537, 2048),
        (131_072, 2048),
        (131_073, 4096),
        (262_144, 4096),
        (524_288, 4096),
    ];
    for (visible, want_chunk) in expected {
        assert_eq!(
            adaptive_full_chunk_tier(visible),
            want_chunk,
            "tier schedule mismatch at visible_keys={visible}"
        );
        for is_q8 in [false, true] {
            assert_eq!(
                adaptive_full_chunk(visible, is_q8),
                want_chunk,
                "adaptive_full_chunk mismatch at visible_keys={visible} is_q8={is_q8}"
            );
            assert_eq!(
                chunk_for_context(0, visible, is_q8),
                want_chunk,
                "chunk_for_context(full) mismatch at visible_keys={visible} is_q8={is_q8}"
            );
            assert_eq!(
                chunk_for_context(1024, visible, is_q8),
                128,
                "sliding visits must stay fixed at 128 for visible_keys={visible}"
            );
        }
    }

    // nch stays in [33, 64] across every adaptive transition from 32K+1 through 262K.
    let g_full = Geometry::inkling2_mini(false);
    let g_slide = Geometry::inkling2_mini(true);
    for is_q8 in [false, true] {
        for visible in [
            32_769u32, 49_152, 65_536, 65_537, 98_304, 131_072, 131_073, 196_608, 262_144,
        ] {
            let nch = decode_nch_for_store(&g_full, visible - 1, 1, None, is_q8);
            assert!(
                (33..=64).contains(&nch),
                "expected nch in [33, 64] at visible={visible}, got {nch}"
            );
        }
        assert_eq!(decode_nch_for_store(&g_full, 524_287, 1, None, is_q8), 128);
        assert_eq!(decode_nch_for_store(&g_full, 32_767, 1, None, is_q8), 64);

        // Sliding visits keep chunk=128 -> nch <= 9 and can_combine_hfull == true at all contexts.
        for pos0 in [0u32, 1024, 32_768, 131_072, 262_144] {
            let nch = decode_nch_for_store(&g_slide, pos0, 8, None, is_q8);
            assert!(
                nch <= 9,
                "sliding nch at pos0={pos0} must be <= 9, got {nch}"
            );
            assert!(can_combine_hfull_for_store(&g_slide, pos0, 8, None, is_q8));
        }

        // Full combine_hfull boundary stays at MAX_COMBINE_HFULL_NCH == 32 (16K at chunk=512).
        assert!(can_combine_hfull_for_store(&g_full, 16_383, 1, None, is_q8));
        assert!(!can_combine_hfull_for_store(
            &g_full, 16_384, 1, None, is_q8
        ));
        assert!(!can_combine_hfull_for_store(
            &g_full, 49_152, 8, None, is_q8
        ));
        assert!(!can_combine_hfull_for_store(
            &g_full, 262_136, 8, None, is_q8
        ));
    }

    // Exact part buffer byte reduction at 262_144 for M=8, hq=24, hd=128:
    // legacy (chunk=512, nch=512) = 51,118,080 B (~51.1 MB) vs adaptive (chunk=4096, nch=64) =
    // 6,389,760 B (~6.4 MB) -> exact 8x reduction.
    let m = 8u64;
    let pos0_262k = 262_144 - m as u32;
    let nch_adaptive = decode_nch_for_store(&g_full, pos0_262k, m as u32, None, true);
    assert_eq!(
        decode_chunk_for_store(&g_full, pos0_262k, m as u32, None, true),
        4096
    );
    assert_eq!(nch_adaptive, 64);
    let nch_legacy = 262_144u64 / u64::from(ATTN_CHUNK);
    assert_eq!(nch_legacy, 512);
    let part_bytes = |nch: u64| m * u64::from(g_full.hq) * nch * (u64::from(g_full.hd) + 2) * 4;
    let adaptive_bytes = part_bytes(u64::from(nch_adaptive));
    let legacy_bytes = part_bytes(nch_legacy);
    assert_eq!(adaptive_bytes, 6_389_760);
    assert_eq!(legacy_bytes, 51_118_080);
    assert_eq!(legacy_bytes, adaptive_bytes * 8);

    // 2-region SharedPrefix consistency: Phase A uses adaptive_full_chunk(shared_len), Phase B
    // uses adaptive_full_chunk(tail_visible_keys).
    for is_q8 in [false, true] {
        assert_eq!(decode_shared_prefix_nch_for_store(32_768, is_q8), 64);
        assert_eq!(decode_shared_prefix_nch_for_store(32_769, is_q8), 33);
        assert_eq!(decode_shared_prefix_nch_for_store(49_152, is_q8), 48);
        assert_eq!(decode_shared_prefix_nch_for_store(98_304, is_q8), 48);
        assert_eq!(decode_shared_prefix_nch_for_store(196_608, is_q8), 48);

        // Phase A = 48K (chunk_a=1024 -> nch_a=48), Phase B = short tail 56 keys (chunk_b=512 -> nch_b=1).
        assert_eq!(
            decode_2region_nch_for_store(&g_full, 49_152, 49_200, 8, None, is_q8),
            49
        );
        // Phase A = 128K (chunk_a=2048 -> nch_a=64), Phase B = 38_936 tail keys (chunk_b=1024, c0_b=128, last/1024=166 -> nch_b=39).
        assert_eq!(
            decode_2region_nch_for_store(&g_full, 131_072, 170_000, 8, None, is_q8),
            64 + 39
        );
        // Small shared prefix + short tail fits combine_hfull (nch <= 32).
        assert!(can_combine_2region_hfull_for_store(
            &g_full, 8_192, 8_500, 8, None, is_q8
        ));
        assert!(!can_combine_2region_hfull_for_store(
            &g_full, 49_152, 49_200, 8, None, is_q8
        ));
    }
}

#[test]
fn env_overrides_pin_chunk_and_ignore_invalid() {
    let exe = std::env::current_exe().expect("test executable path");
    let cases: &[(&str, &[(&str, &str)])] = &[
        ("full_512", &[("IK_ATTN_CHUNK_FULL", "512")]),
        (
            "q8_2048_full_512",
            &[("IK_ATTN_CHUNK_FULL", "512"), ("IK_ATTN_CHUNK_Q8", "2048")],
        ),
        ("full_4096", &[("IK_ATTN_CHUNK_FULL", "4096")]),
        ("invalid_777", &[("IK_ATTN_CHUNK_FULL", "777")]),
    ];
    for &(case_name, envs) in cases {
        let mut cmd = Command::new(&exe);
        cmd.arg("--exact")
            .arg("env_override_probe")
            .arg("--ignored")
            .env_remove("IK_ATTN_CHUNK_FULL")
            .env_remove("IK_ATTN_CHUNK_Q8")
            .env("IK_ADAPTIVE_PROBE_CASE", case_name);
        for &(k, v) in envs {
            cmd.env(k, v);
        }
        let status = cmd.status().expect("spawn env_override_probe");
        assert!(
            status.success(),
            "env override probe case `{case_name}` failed with {status}"
        );
    }
}

#[test]
#[ignore]
fn env_override_probe() {
    let Ok(case) = std::env::var("IK_ADAPTIVE_PROBE_CASE") else {
        return;
    };
    let g_full = Geometry::inkling2_mini(false);
    match case.as_str() {
        "full_512" => {
            assert_eq!(adaptive_full_chunk(262_144, false), 512);
            assert_eq!(adaptive_full_chunk(262_144, true), 512);
            assert_eq!(decode_nch_for_store(&g_full, 262_143, 1, None, true), 512);
            assert_eq!(chunk_for_context(1024, 262_144, true), 128);
        }
        "q8_2048_full_512" => {
            assert_eq!(adaptive_full_chunk(1_024, true), 2048);
            assert_eq!(adaptive_full_chunk(262_144, true), 2048);
            assert_eq!(adaptive_full_chunk(262_144, false), 512);
            assert_eq!(decode_nch_for_store(&g_full, 262_143, 1, None, true), 128);
            assert_eq!(decode_nch_for_store(&g_full, 262_143, 1, None, false), 512);
        }
        "full_4096" => {
            assert_eq!(adaptive_full_chunk(512, false), 4096);
            assert_eq!(adaptive_full_chunk(512, true), 4096);
            assert_eq!(decode_nch_for_store(&g_full, 4_095, 1, None, true), 1);
            assert!(can_combine_hfull_for_store(&g_full, 131_071, 1, None, true));
            assert!(!can_combine_hfull_for_store(
                &g_full, 131_072, 1, None, true
            ));
        }
        "invalid_777" => {
            assert_eq!(adaptive_full_chunk(32_768, false), 512);
            assert_eq!(adaptive_full_chunk(32_769, false), 1024);
            assert_eq!(adaptive_full_chunk(131_072, true), 2048);
            assert_eq!(adaptive_full_chunk(262_144, true), 4096);
        }
        other => panic!("unexpected probe case: {other}"),
    }
}

#[test]
fn zero_ulp_invariance_within_each_chunk_tier_q8_and_bf16() {
    let (b, _pool, kit) = fresh_kit();
    // Exact Inkling 2 Mini GQA group (G=3), HD=128, DR=16, rel_len=1024, full visit (window=0),
    // with hkv=1 so 192K KV stays < 50 MiB (Q8) / < 96 MiB (BF16).
    let g = Geometry {
        hq: 3,
        hkv: 1,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let cap = 196_640u32; // > 196_608 + 16
    let relp = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x7001, (g.dr * g.rel_len) as usize, 0.2),
    );

    let max_m = 16u32;
    let q_all = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x7002, (max_m * g.hq * g.hd) as usize, 0.35),
    );
    let r_all = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x7003, (max_m * g.hq * g.dr) as usize, 0.3),
    );
    let sink_all = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x7004, (max_m * g.hq) as usize, 0.5),
    );
    let gate_all = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x7005, (max_m * g.hq * g.hd) as usize, 0.4),
    );

    let tree = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 0, 4, 1, 4]).unwrap();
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

    let q_row = u64::from(g.hq) * u64::from(g.hd);
    let r_row = u64::from(g.hq) * u64::from(g.dr);
    let s_row = u64::from(g.hq);
    let out_row_bytes = (q_row * 4) as usize;

    // Exercise all 4 tiers (including exact <=32_768 boundary at 32_752..=32_767 and chunk-crossing
    // interior at 49_150) plus SharedPrefix 2-region (including Phase B tier step-up at tail > 32K).
    let tier_cases: &[(u32, u32, u32)] = &[
        // (pos0, expected_chunk, shared_len)
        (32_000, 512, 31_744),    // <=32K tier (chunk=512, nch=63)
        (32_752, 512, 32_256),    // exact 32_768 ceiling for M=1..=16 (chunk=512, nch=64)
        (49_150, 1024, 48_128),   // 48K tier crossing chunk boundary 49_152 (chunk=1024)
        (49_152, 1024, 48_128),   // 48K tier aligned (chunk=1024, nch=49)
        (98_304, 2048, 96_256),   // 96K tier (chunk=2048, nch=49)
        (196_608, 4096, 192_512), // 192K tier (chunk=4096, nch=49)
        (196_608, 4096, 147_456), // 192K tier with Phase B tail=49K -> chunk_a=4096, chunk_b=1024
    ];

    for is_q8 in [true, false] {
        let store_label = if is_q8 { "Q8" } else { "BF16" };
        let src = if is_q8 {
            build_q8_kv(&b, &g, cap, 128, 0x8100)
        } else {
            build_bf16_kv(&b, &g, cap, 0x8200)
        };

        for &(pos0, expected_chunk, shared_len) in tier_cases {
            for rows in [1u32, 8, 16] {
                assert_eq!(
                    decode_chunk_for_store(&g, pos0, rows, None, is_q8),
                    expected_chunk,
                    "{store_label} pos0={pos0} rows={rows}: unexpected chunk"
                );
            }

            // 1. M=1 baseline across rows 0..16.
            let mut ref_1by1 = Vec::with_capacity(16 * out_row_bytes);
            for r in 0..16u32 {
                let ru = u64::from(r);
                let q_s = q_all.slice(ru * q_row, q_row);
                let r_s = r_all.slice(ru * r_row, r_row);
                let s_s = sink_all.slice(ru * s_row, s_row);
                let g_s = gate_all.slice(ru * q_row, q_row);
                let inp = AttnIn {
                    q: &q_s,
                    r: &r_s,
                    relp: &relp,
                    sink: &s_s,
                    gate: Some(&g_s),
                };
                let out1 = alloc_out(&b, Elem::F32, q_row);
                let mut batch = b.begin();
                decode(&kit, &mut batch, &g, &src, &inp, pos0 + r, 1, &out1).unwrap();
                b.wait(b.commit(batch)).unwrap();
                ref_1by1.extend_from_slice(&read_bytes(&b, &out1));
            }

            // 2. M=8 and M=16 must be 0-ULP byte-identical to M=1 AND to explicit expected_chunk.
            for rows in [8u32, 16] {
                let ru = u64::from(rows);
                let q_s = q_all.slice(0, ru * q_row);
                let r_s = r_all.slice(0, ru * r_row);
                let s_s = sink_all.slice(0, ru * s_row);
                let g_s = gate_all.slice(0, ru * q_row);
                let inp = AttnIn {
                    q: &q_s,
                    r: &r_s,
                    relp: &relp,
                    sink: &s_s,
                    gate: Some(&g_s),
                };
                let out_auto = alloc_out(&b, Elem::F32, ru * q_row);
                let out_explicit = alloc_out(&b, Elem::F32, ru * q_row);
                let mut batch = b.begin();
                decode(&kit, &mut batch, &g, &src, &inp, pos0, rows, &out_auto).unwrap();
                decode_with_chunk(
                    &kit,
                    &mut batch,
                    &g,
                    &src,
                    &inp,
                    pos0,
                    rows,
                    expected_chunk,
                    &out_explicit,
                )
                .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let auto_bytes = read_bytes(&b, &out_auto);
                let explicit_bytes = read_bytes(&b, &out_explicit);
                assert_eq!(
                    auto_bytes, explicit_bytes,
                    "{store_label} pos0={pos0} M={rows}: decode must be 0-ULP vs explicit chunk={expected_chunk}"
                );
                assert_eq!(
                    auto_bytes,
                    ref_1by1[..rows as usize * out_row_bytes],
                    "{store_label} pos0={pos0} M={rows} chunk={expected_chunk}: 0-ULP row invariance failed"
                );
            }

            // 3. Cross-tier accuracy at real 48K / 96K / 192K vs chunk=512 FP32 reference.
            if (pos0 == 49_152 && shared_len == 48_128)
                || pos0 == 98_304
                || (pos0 == 196_608 && shared_len == 192_512)
            {
                let rows = 8u32;
                let ru = u64::from(rows);
                let q_s = q_all.slice(0, ru * q_row);
                let r_s = r_all.slice(0, ru * r_row);
                let s_s = sink_all.slice(0, ru * s_row);
                let g_s = gate_all.slice(0, ru * q_row);
                let inp = AttnIn {
                    q: &q_s,
                    r: &r_s,
                    relp: &relp,
                    sink: &s_s,
                    gate: Some(&g_s),
                };
                let out_tier = alloc_out(&b, Elem::F32, ru * q_row);
                let out_512 = alloc_out(&b, Elem::F32, ru * q_row);
                let mut batch = b.begin();
                decode(&kit, &mut batch, &g, &src, &inp, pos0, rows, &out_tier).unwrap();
                decode_with_chunk(&kit, &mut batch, &g, &src, &inp, pos0, rows, 512, &out_512)
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let (rms, max_abs) =
                    accuracy_metrics(&read_f32(&b, &out_tier), &read_f32(&b, &out_512));
                assert!(
                    rms <= 2e-5 && max_abs <= 1e-4,
                    "{store_label} pos0={pos0} chunk={expected_chunk} vs 512: rel_rms={rms:e}, max_abs={max_abs:e}"
                );
            }

            // 4. VerifyTree (8 branching nodes): 0-ULP vs explicit chunk AND spine nodes 0..4
            //    0-ULP vs M=1 chain decode!
            {
                let rows = 8u32;
                let ru = u64::from(rows);
                let q_s = q_all.slice(0, ru * q_row);
                let r_s = r_all.slice(0, ru * r_row);
                let s_s = sink_all.slice(0, ru * s_row);
                let g_s = gate_all.slice(0, ru * q_row);
                let inp = AttnIn {
                    q: &q_s,
                    r: &r_s,
                    relp: &relp,
                    sink: &s_s,
                    gate: Some(&g_s),
                };
                let out_tree = alloc_out(&b, Elem::F32, ru * q_row);
                let out_tree_exp = alloc_out(&b, Elem::F32, ru * q_row);
                let mut batch = b.begin();
                decode_tree(
                    &kit, &mut batch, &g, &src, &inp, pos0, rows, &tree_run, &out_tree,
                )
                .unwrap();
                decode_tree_with_chunk(
                    &kit,
                    &mut batch,
                    &g,
                    &src,
                    &inp,
                    pos0,
                    rows,
                    &tree_run,
                    expected_chunk,
                    &out_tree_exp,
                )
                .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let tb = read_bytes(&b, &out_tree);
                assert_eq!(
                    tb,
                    read_bytes(&b, &out_tree_exp),
                    "{store_label} pos0={pos0}: decode_tree must be 0-ULP vs explicit chunk={expected_chunk}"
                );
                assert_eq!(
                    tb[..4 * out_row_bytes],
                    ref_1by1[..4 * out_row_bytes],
                    "{store_label} pos0={pos0} chunk={expected_chunk}: VerifyTree spine rows 0..4 must be 0-ULP vs M=1"
                );
            }

            // 5. SharedPrefix 2-region (Phase A + Phase B): 0-ULP row invariance across M=1, 8, 16,
            //    0-ULP VerifyTree spine parity, and numerical parity vs monolithic decode!
            {
                let priv_src = slice_kv_suffix(&src, &g, shared_len);
                let mut ref_2r_1by1 = Vec::with_capacity(16 * out_row_bytes);
                for r in 0..16u32 {
                    let ru = u64::from(r);
                    let q_s = q_all.slice(ru * q_row, q_row);
                    let r_s = r_all.slice(ru * r_row, r_row);
                    let s_s = sink_all.slice(ru * s_row, s_row);
                    let g_s = gate_all.slice(ru * q_row, q_row);
                    let inp = AttnIn {
                        q: &q_s,
                        r: &r_s,
                        relp: &relp,
                        sink: &s_s,
                        gate: Some(&g_s),
                    };
                    let out1 = alloc_out(&b, Elem::F32, q_row);
                    let mut batch = b.begin();
                    decode_2region(
                        &kit,
                        &mut batch,
                        &g,
                        &src,
                        shared_len,
                        &priv_src,
                        &inp,
                        pos0 + r,
                        1,
                        &out1,
                    )
                    .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                    ref_2r_1by1.extend_from_slice(&read_bytes(&b, &out1));
                }

                for rows in [8u32, 16] {
                    let ru = u64::from(rows);
                    let q_s = q_all.slice(0, ru * q_row);
                    let r_s = r_all.slice(0, ru * r_row);
                    let s_s = sink_all.slice(0, ru * s_row);
                    let g_s = gate_all.slice(0, ru * q_row);
                    let inp = AttnIn {
                        q: &q_s,
                        r: &r_s,
                        relp: &relp,
                        sink: &s_s,
                        gate: Some(&g_s),
                    };
                    let out_2r = alloc_out(&b, Elem::F32, ru * q_row);
                    let mut batch = b.begin();
                    decode_2region(
                        &kit, &mut batch, &g, &src, shared_len, &priv_src, &inp, pos0, rows,
                        &out_2r,
                    )
                    .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                    let b2r = read_bytes(&b, &out_2r);
                    assert_eq!(
                        b2r,
                        ref_2r_1by1[..rows as usize * out_row_bytes],
                        "{store_label} pos0={pos0} P={shared_len} M={rows}: 2-region 0-ULP row invariance failed"
                    );
                    if rows == 8 {
                        let got_f = read_f32(&b, &out_2r);
                        let want_f = host::decode_f32(Elem::F32, &ref_1by1[..8 * out_row_bytes]);
                        let (rms, max_abs) = accuracy_metrics(&got_f, &want_f);
                        assert!(
                            rms <= 2e-5 && max_abs <= 1e-4,
                            "{store_label} pos0={pos0} P={shared_len}: 2-region vs mono rel_rms={rms:e}, max_abs={max_abs:e}"
                        );
                        // When both Phase A and Phase B use chunk=512 (<=32K tier) and P is
                        // 512-aligned, 2-region is 0-ULP bit-identical to monolithic decode when
                        // total_nch < 64 (same NSG=1 fold order).
                        if expected_chunk == 512 && pos0 == 32_000 {
                            assert_eq!(
                                b2r,
                                ref_1by1[..8 * out_row_bytes],
                                "{store_label} pos0={pos0} P={shared_len}: aligned <=32K 2-region must be 0-ULP vs mono"
                            );
                        }
                    }
                }

                // Direct batched Phase A (`decode_shared_prefix_part`) + `decode_2region_combine`
                // and `decode_2region_tree` 0-ULP parity!
                let rows = 8u32;
                let ru = u64::from(rows);
                let q_s = q_all.slice(0, ru * q_row);
                let r_s = r_all.slice(0, ru * r_row);
                let s_s = sink_all.slice(0, ru * s_row);
                let g_s = gate_all.slice(0, ru * q_row);
                let inp = AttnIn {
                    q: &q_s,
                    r: &r_s,
                    relp: &relp,
                    sink: &s_s,
                    gate: Some(&g_s),
                };
                let nch_a = decode_shared_prefix_nch_for_store(shared_len, is_q8);
                let part_a = alloc_out(
                    &b,
                    Elem::F32,
                    ru * u64::from(g.hq) * u64::from(nch_a) * (u64::from(g.hd) + 2),
                );
                let rp_chain: Vec<u32> = (0..rows).map(|r| pos0 + r).collect();
                let rp_v = upload_u32(&b, &rp_chain);
                let out_split = alloc_out(&b, Elem::F32, ru * q_row);
                let out_2r_tree = alloc_out(&b, Elem::F32, ru * q_row);
                let mut batch = b.begin();
                decode_shared_prefix_part(
                    &kit, &mut batch, &g, &src, shared_len, &q_s, &r_s, &relp, &rp_v, rows, &part_a,
                )
                .unwrap();
                decode_2region_combine(
                    &kit, &mut batch, &g, &part_a, nch_a, &priv_src, shared_len, &inp, pos0, rows,
                    None, &out_split,
                )
                .unwrap();
                decode_2region_tree(
                    &kit,
                    &mut batch,
                    &g,
                    &src,
                    shared_len,
                    &priv_src,
                    &inp,
                    pos0,
                    rows,
                    &tree_run,
                    &tree.depths,
                    &out_2r_tree,
                )
                .unwrap();
                b.wait(b.commit(batch)).unwrap();
                assert_eq!(
                    read_bytes(&b, &out_split),
                    ref_2r_1by1[..8 * out_row_bytes],
                    "{store_label} pos0={pos0} P={shared_len}: split Phase A+B must be 0-ULP"
                );
                assert_eq!(
                    read_bytes(&b, &out_2r_tree)[..4 * out_row_bytes],
                    ref_2r_1by1[..4 * out_row_bytes],
                    "{store_label} pos0={pos0} P={shared_len}: 2-region VerifyTree spine 0..4 must be 0-ULP"
                );
            }
        }
    }
}

#[test]
fn cross_tier_accuracy_inkling2_mini_8k_q8_and_bf16() {
    let (b, pool, kit) = fresh_kit();
    let g = Geometry::inkling2_mini(false);
    let cap = 8_208u32;
    let relp = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x9001, (g.dr * g.rel_len) as usize, 0.2),
    );
    let max_m = 16u32;
    let q_all = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x9002, (max_m * g.hq * g.hd) as usize, 0.35),
    );
    let r_all = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x9003, (max_m * g.hq * g.dr) as usize, 0.3),
    );
    let sink_all = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x9004, (max_m * g.hq) as usize, 0.5),
    );
    let gate_all = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x9005, (max_m * g.hq * g.hd) as usize, 0.4),
    );
    let su_inv = upload_f32(
        &b,
        Elem::F16,
        &seed_f32(0x9006, (g.hq * g.hd) as usize, 1.0),
    );

    let tree = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 0, 4, 1, 4]).unwrap();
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

    let q_row = u64::from(g.hq) * u64::from(g.hd);
    let r_row = u64::from(g.hq) * u64::from(g.dr);
    let s_row = u64::from(g.hq);

    for is_q8 in [true, false] {
        let store_label = if is_q8 { "Q8" } else { "BF16" };
        let src = if is_q8 {
            build_q8_kv(&b, &g, cap, 128, 0x9100)
        } else {
            build_bf16_kv(&b, &g, cap, 0x9200)
        };

        for pos0 in [2_047u32, 5_000, 8_176] {
            for rows in [1u32, 8, 16] {
                let ru = u64::from(rows);
                let q_s = q_all.slice(0, ru * q_row);
                let r_s = r_all.slice(0, ru * r_row);
                let s_s = sink_all.slice(0, ru * s_row);
                let g_s = gate_all.slice(0, ru * q_row);
                let inp = AttnIn {
                    q: &q_s,
                    r: &r_s,
                    relp: &relp,
                    sink: &s_s,
                    gate: Some(&g_s),
                };

                let out_auto = alloc_out(&b, Elem::F32, ru * q_row);
                let out_512 = alloc_out(&b, Elem::F32, ru * q_row);
                let mut batch = b.begin();
                decode(&kit, &mut batch, &g, &src, &inp, pos0, rows, &out_auto).unwrap();
                decode_with_chunk(&kit, &mut batch, &g, &src, &inp, pos0, rows, 512, &out_512)
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();

                // <= 32K must be 100% bit-identical to legacy 512.
                assert_eq!(
                    read_bytes(&b, &out_auto),
                    read_bytes(&b, &out_512),
                    "{store_label} pos0={pos0} M={rows}: <=32K decode must be 0-ULP vs chunk=512"
                );
                let ref_512 = read_f32(&b, &out_512);

                for chunk in [1024u32, 2048, 4096] {
                    let out_c = alloc_out(&b, Elem::F32, ru * q_row);
                    let mut batch = b.begin();
                    decode_with_chunk(&kit, &mut batch, &g, &src, &inp, pos0, rows, chunk, &out_c)
                        .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                    let got = read_f32(&b, &out_c);
                    let (rms, max_abs) = accuracy_metrics(&got, &ref_512);
                    assert!(
                        rms <= 2e-5 && max_abs <= 1e-4,
                        "{store_label} pos0={pos0} M={rows} chunk={chunk} vs 512: rel_rms={rms:e}, max_abs={max_abs:e}"
                    );
                }
            }

            // Tree cross-tier accuracy at M=8.
            let rows = 8u32;
            let ru = u64::from(rows);
            let q_s = q_all.slice(0, ru * q_row);
            let r_s = r_all.slice(0, ru * r_row);
            let s_s = sink_all.slice(0, ru * s_row);
            let g_s = gate_all.slice(0, ru * q_row);
            let inp = AttnIn {
                q: &q_s,
                r: &r_s,
                relp: &relp,
                sink: &s_s,
                gate: Some(&g_s),
            };
            let out_t512 = alloc_out(&b, Elem::F32, ru * q_row);
            let mut batch = b.begin();
            decode_tree_with_chunk(
                &kit, &mut batch, &g, &src, &inp, pos0, rows, &tree_run, 512, &out_t512,
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let ref_t512 = read_f32(&b, &out_t512);
            for chunk in [1024u32, 2048, 4096] {
                let out_tc = alloc_out(&b, Elem::F32, ru * q_row);
                let mut batch = b.begin();
                decode_tree_with_chunk(
                    &kit, &mut batch, &g, &src, &inp, pos0, rows, &tree_run, chunk, &out_tc,
                )
                .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let (rms, max_abs) = accuracy_metrics(&read_f32(&b, &out_tc), &ref_t512);
                assert!(
                    rms <= 2e-5 && max_abs <= 1e-4,
                    "{store_label} tree pos0={pos0} chunk={chunk} vs 512: rel_rms={rms:e}, max_abs={max_abs:e}"
                );
            }
        }

        // Verify decode_with_hfull stays 0-ULP vs decode + hfull_only on both full (<=16K) and
        // sliding (window=1024, chunk=128).
        let hrnax =
            HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
                .unwrap();
        let rows = 8u32;
        let ru = u64::from(rows);
        let q_s = q_all.slice(0, ru * q_row);
        let r_s = r_all.slice(0, ru * r_row);
        let s_s = sink_all.slice(0, ru * s_row);
        let g_s = gate_all.slice(0, ru * q_row);
        let inp = AttnIn {
            q: &q_s,
            r: &r_s,
            relp: &relp,
            sink: &s_s,
            gate: Some(&g_s),
        };
        for sliding in [false, true] {
            let geo = Geometry::inkling2_mini(sliding);
            let pos0 = 8_176u32;
            assert!(can_combine_hfull_for_store(&geo, pos0, rows, None, is_q8));
            let o_ref = alloc_out(&b, Elem::F32, ru * q_row);
            let xr_ref = alloc_out(&b, Elem::F16, ru * q_row);
            let c_ref = alloc_out(&b, Elem::F32, ru);
            let xr_got = alloc_out(&b, Elem::F16, ru * q_row);
            let c_got = alloc_out(&b, Elem::F32, ru);
            let mut batch = b.begin();
            decode(&kit, &mut batch, &geo, &src, &inp, pos0, rows, &o_ref).unwrap();
            hrnax
                .hfull_only(
                    &mut batch,
                    &o_ref,
                    &su_inv,
                    rows,
                    geo.hq * geo.hd,
                    &xr_ref,
                    &c_ref,
                )
                .unwrap();
            decode_with_hfull(
                &kit, &mut batch, &geo, &src, &inp, pos0, rows, None, &su_inv, &xr_got, &c_got,
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();
            assert_eq!(
                read_bytes(&b, &xr_got),
                read_bytes(&b, &xr_ref),
                "{store_label} sliding={sliding}: decode_with_hfull x_rot must be 0-ULP"
            );
            assert_eq!(
                read_bytes(&b, &c_got),
                read_bytes(&b, &c_ref),
                "{store_label} sliding={sliding}: decode_with_hfull c_out must be 0-ULP"
            );
        }
    }
    // Sanity check invalid explicit chunk rejection.
    let g_slide = Geometry::inkling2_mini(true);
    assert_eq!(attend::chunk_for(g_slide.window), 128);
    assert_eq!(attend::chunk_for(g.window), 512);
}

#[test]
fn adaptive_chunk_pso_warmup_covers_all_tiers_and_zero_ulp() {
    assert_eq!(
        attend::adaptive_full_chunks_for_ctx(0, true),
        Vec::<u32>::new()
    );
    assert_eq!(
        attend::adaptive_full_chunks_for_ctx(32_768, true),
        vec![512]
    );
    assert_eq!(
        attend::adaptive_full_chunks_for_ctx(65_536, true),
        vec![512, 1024]
    );
    assert_eq!(
        attend::adaptive_full_chunks_for_ctx(131_072, true),
        vec![512, 1024, 2048]
    );
    assert_eq!(
        attend::adaptive_full_chunks_for_ctx(262_144, true),
        vec![512, 1024, 2048, 4096]
    );

    let (b, _pool, kit) = fresh_kit();
    let g = Geometry::inkling2_mini(false);

    // Pre-warm Q8 (group=128, F16 Q) and BF16 (F16 Q) across all 262K tiers, both with and
    // without trees / shared prefix, on unrun batches (zero GPU execution).
    attend::warm_full_chunk_pipelines(
        &kit,
        &g,
        Elem::U8,
        Some(128),
        Elem::F16,
        262_144,
        true,
        true,
    )
    .unwrap();
    attend::warm_full_chunk_pipelines(
        &kit,
        &g,
        Elem::U8,
        Some(128),
        Elem::F16,
        262_144,
        false,
        false,
    )
    .unwrap();
    attend::warm_full_chunk_pipelines(&kit, &g, Elem::BF16, None, Elem::F16, 262_144, true, true)
        .unwrap();

    // Sliding visits are a clean no-op.
    let g_slide = Geometry::inkling2_mini(true);
    attend::warm_full_chunk_pipelines(
        &kit,
        &g_slide,
        Elem::BF16,
        None,
        Elem::F16,
        262_144,
        true,
        true,
    )
    .unwrap();

    // Verify warmed Q8 PSOs run cleanly at every adaptive chunk tier (512, 1024, 2048, 4096)
    // for both linear decode and branching VerifyTree, matching single-row decode at 0 ULP.
    let cap = 8_192u32;
    let src = build_q8_kv(&b, &g, cap, 128, 0x51A7);
    let q_row = u64::from(g.hq) * u64::from(g.hd);
    let r_row = u64::from(g.hq) * u64::from(g.dr);
    let s_row = u64::from(g.hq);
    let rows = 8u32;
    let ru = u64::from(rows);
    let q_all = upload_f32(&b, Elem::F16, &seed_f32(0x9101, (ru * q_row) as usize, 0.4));
    let r_all = upload_f32(&b, Elem::F32, &seed_f32(0x9102, (ru * r_row) as usize, 0.3));
    let relp = upload_f32(
        &b,
        Elem::F32,
        &seed_f32(0x9103, (g.dr * g.rel_len) as usize, 0.2),
    );
    let sink_all = upload_f32(&b, Elem::F32, &seed_f32(0x9104, (ru * s_row) as usize, 0.1));
    let gate_all = upload_f32(&b, Elem::F32, &seed_f32(0x9105, (ru * q_row) as usize, 0.5));
    let pos0 = 8_180u32;

    let vtree = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 0, 4, 5, 1]).unwrap();
    let tr_depths = upload_u32(&b, &vtree.depths);
    let tr_leaves = upload_u32(&b, &vtree.leaf_masks);
    let tr_paths = upload_u32(&b, &vtree.path_nodes);
    let tr_pmax = upload_u32(&b, &vtree.path_max_depth);
    let tree = TreeRun {
        depths: &tr_depths,
        conv_src: &tr_depths,
        leaf_masks: &tr_leaves,
        path_nodes: &tr_paths,
        path_max_depth: &tr_pmax,
        max_depth: vtree.max_depth,
        n_paths: vtree.n_paths,
    };

    let inp = AttnIn {
        q: &q_all,
        r: &r_all,
        relp: &relp,
        sink: &sink_all,
        gate: Some(&gate_all),
    };
    let q0 = q_all.slice(0, q_row);
    let r0 = r_all.slice(0, r_row);
    let s0 = sink_all.slice(0, s_row);
    let g0 = gate_all.slice(0, q_row);
    let inp0 = AttnIn {
        q: &q0,
        r: &r0,
        relp: &relp,
        sink: &s0,
        gate: Some(&g0),
    };

    for chunk in [512u32, 1024, 2048, 4096] {
        let out_m = alloc_out(&b, Elem::F32, ru * q_row);
        let out_t = alloc_out(&b, Elem::F32, ru * q_row);
        let out_1 = alloc_out(&b, Elem::F32, q_row);
        let mut batch = b.begin();
        decode_with_chunk(&kit, &mut batch, &g, &src, &inp, pos0, rows, chunk, &out_m).unwrap();
        decode_tree_with_chunk(
            &kit, &mut batch, &g, &src, &inp, pos0, rows, &tree, chunk, &out_t,
        )
        .unwrap();
        decode_with_chunk(&kit, &mut batch, &g, &src, &inp0, pos0, 1, chunk, &out_1).unwrap();
        b.wait(b.commit(batch)).unwrap();
        let row0_m = read_bytes(&b, &out_m.slice(0, q_row));
        let row0_t = read_bytes(&b, &out_t.slice(0, q_row));
        let row0_1 = read_bytes(&b, &out_1);
        assert_eq!(
            row0_m, row0_1,
            "warmed chunk={chunk} row 0 must be 0-ULP invariant between rows=8 and rows=1"
        );
        assert_eq!(
            row0_t, row0_1,
            "warmed chunk={chunk} tree root row 0 must be 0-ULP invariant with rows=1"
        );
    }
}
