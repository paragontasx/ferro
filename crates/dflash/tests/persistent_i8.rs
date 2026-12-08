#![cfg(target_os = "macos")]
//! Track 3 parity tests for the macOS 27+ 1-launch persistent multi-layer DFlash2 INT8 megakernel
//! (`ds_block_persistent_i8`) against discrete `forward.rs` across:
//! - Qwen4-like (`is_causal = true`, `G = 8`) and Inkling2-like (`is_causal = false`, `G = 4`)
//! - Empty ring, partial ring (`ring_len = 37`), wrapped ring (`ring_base > 0`), and multi-chunk
//!   ring (`ring_len = 1023 > 384` exercising Stage 6b combine!)
//! - `out_rows < rows`, `rows = 1`, `rows = 8`, `rows = 12` (multi-TR pass)
//! - Repeated calls in one batch and across batches (sense-reversing barrier reuse)

use std::collections::HashMap;
use std::sync::Arc;

use dflash::kernels::Kit;
use dflash::testkit::tiny::random_tensors;
use dflash::{DeviceWeights, DrafterConfig, GpuDrafter};
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use ops::Ops;

struct SimpleRng(u64);
impl SimpleRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn signed(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn make_cfg(
    is_causal: bool,
    heads: usize,
    kv_heads: usize,
    sliding_window: usize,
) -> DrafterConfig {
    DrafterConfig {
        num_layers: 5,
        hidden: 256,
        heads,
        kv_heads,
        head_dim: 128,
        intermediate: 512,
        rms_eps: 1e-6,
        rope_theta: 1_000_000.0,
        sliding_window,
        vocab_size: 256,
        block_size: 16,
        conv_group: 16,
        selector_rank: 32,
        selector_top_k: 8,
        mask_id: 0,
        tap_ids: vec![0, 1],
        softcap: None,
        is_causal,
        valid_vocab: 256,
    }
}

fn upload_bf16(b: &MetalBackend, vals: &[f32]) -> View<MetalBackend> {
    let bytes = host::encode_f32(Elem::BF16, vals);
    let buf = b
        .alloc((bytes.len() as u64).max(4), BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    View::new(buf, Elem::BF16, vals.len() as u64)
}

fn read_u16_bits(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u16> {
    let mut raw = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut raw).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn assert_bf16_close(label: &str, got: &[u16], want: &[u16], exact_0ulp: bool) {
    assert_eq!(got.len(), want.len());
    let mut max_ulp = 0u32;
    let mut max_abs = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if g == w {
            continue;
        }
        let gf = bf16_to_f32(g);
        let wf = bf16_to_f32(w);
        assert!(
            gf.is_finite() && wf.is_finite(),
            "{label}[{i}]: non-finite got={gf} want={wf}"
        );
        let diff = (gf - wf).abs();
        max_abs = max_abs.max(diff);
        let ulp = if (g ^ w) & 0x8000 == 0 {
            u32::from(g.abs_diff(w))
        } else {
            u32::from(g & 0x7FFF) + u32::from(w & 0x7FFF)
        };
        max_ulp = max_ulp.max(ulp);
        if exact_0ulp {
            panic!(
                "{label}[{i}]: expected 0-ULP match, got=0x{g:04x} ({gf}) want=0x{w:04x} ({wf})"
            );
        }
    }
    assert!(
        max_ulp <= 2 || max_abs <= 1e-3,
        "{label}: parity exceeded bar: max_ulp={max_ulp}, max_abs={max_abs:.4e}"
    );
}

#[test]
fn persistent_5l_int8_megakernel_matches_discrete_across_rings_and_shapes() {
    let b = Arc::new(metal().expect("Metal backend"));
    if b.caps().os_version.0 < 27 {
        return;
    }

    let ops = Arc::new(Ops::new(Arc::clone(&b), ScratchPool::default()).expect("ops"));
    let kit_persist = Kit::new(Arc::clone(&ops)).with_persistent_i8(true);
    let kit_discrete = Kit::new(Arc::clone(&ops)).with_persistent_i8(false);

    let cases = [
        ("qwen4_causal_g8", make_cfg(true, 16, 2, 1024), 0x1111_u64),
        (
            "inkling2_noncausal_g4",
            make_cfg(false, 16, 4, 1024),
            0x2222_u64,
        ),
    ];

    for (name, cfg, seed) in cases {
        let mut rng = SimpleRng(seed ^ 0xA5A5_5A5A);
        let tensor_map: HashMap<String, Vec<u16>> = random_tensors(&cfg, seed)
            .into_iter()
            .map(|(k, _, bits)| (k, bits))
            .collect();
        let w_p = DeviceWeights::from_bits_i8(b.as_ref(), &cfg, |k| tensor_map[k].clone()).unwrap();
        let w_d = DeviceWeights::from_bits_i8(b.as_ref(), &cfg, |k| tensor_map[k].clone()).unwrap();

        let drafter_p = GpuDrafter::new(kit_persist.clone(), cfg.clone(), w_p);
        let drafter_d = GpuDrafter::new(kit_discrete.clone(), cfg.clone(), w_d);
        drafter_p.warm_decode_pipelines().unwrap();

        let mut ring_p = drafter_p.new_ring().unwrap();
        let mut ring_d = drafter_d.new_ring().unwrap();

        let check_case = |tag: &str,
                          rp: &dflash::GpuRing<MetalBackend>,
                          rd: &dflash::GpuRing<MetalBackend>,
                          rows: usize,
                          out_rows: usize,
                          anchor: u64,
                          exact_0ulp: bool,
                          rng: &mut SimpleRng| {
            let x_vals: Vec<f32> = (0..rows * cfg.hidden).map(|_| rng.signed(0.25)).collect();
            let x0 = upload_bf16(b.as_ref(), &x_vals);
            let out_p = View::new(
                b.alloc((out_rows * cfg.hidden * 2) as u64, BufKind::Scratch)
                    .unwrap(),
                Elem::BF16,
                (out_rows * cfg.hidden) as u64,
            );
            let out_d = View::new(
                b.alloc((out_rows * cfg.hidden * 2) as u64, BufKind::Scratch)
                    .unwrap(),
                Elem::BF16,
                (out_rows * cfg.hidden) as u64,
            );

            let mut bp = b.begin();
            drafter_p
                .block(&mut bp, rp, &x0, rows, out_rows, anchor, &out_p)
                .unwrap();
            let st_p = b.wait(b.commit(bp)).unwrap();
            assert_eq!(
                st_p.dispatches, 1,
                "{name}/{tag}: persistent 5L block must be 1 launch, got {}",
                st_p.dispatches
            );
            assert_eq!(
                st_p.barriers, 0,
                "{name}/{tag}: persistent 5L block must have 0 encoder barriers, got {}",
                st_p.barriers
            );

            let mut bd = b.begin();
            drafter_d
                .block(&mut bd, rd, &x0, rows, out_rows, anchor, &out_d)
                .unwrap();
            let st_d = b.wait(b.commit(bd)).unwrap();
            assert!(
                st_d.dispatches >= 40,
                "discrete reference should use many dispatches, got {}",
                st_d.dispatches
            );

            let got = read_u16_bits(b.as_ref(), &out_p);
            let want = read_u16_bits(b.as_ref(), &out_d);
            assert_bf16_close(&format!("{name}/{tag}"), &got, &want, exact_0ulp);
        };

        // 1. Empty ring: rows=8 out=8, rows=8 out=5, rows=1 out=1, rows=12 out=9.
        check_case("empty_r8_o8", &ring_p, &ring_d, 8, 8, 0, true, &mut rng);
        check_case("empty_r8_o5", &ring_p, &ring_d, 8, 5, 13, true, &mut rng);
        check_case("empty_r1_o1", &ring_p, &ring_d, 1, 1, 7, true, &mut rng);
        check_case("empty_r12_o9", &ring_p, &ring_d, 12, 9, 4, true, &mut rng);

        // 2. Partial ring (len=37): single-pass attention (`total_keys = 45 <= 384`) -> 0-ULP!
        let n_part = 37usize;
        let taps_part: Vec<f32> = (0..n_part * cfg.tap_row())
            .map(|_| rng.signed(0.2))
            .collect();
        let tv_part = upload_bf16(b.as_ref(), &taps_part);
        {
            let mut batch = b.begin();
            drafter_p
                .append(&mut batch, &mut ring_p, &tv_part, n_part, 0)
                .unwrap();
            drafter_d
                .append(&mut batch, &mut ring_d, &tv_part, n_part, 0)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
        }
        check_case(
            "partial_r8_o7",
            &ring_p,
            &ring_d,
            8,
            7,
            n_part as u64,
            true,
            &mut rng,
        );
        // Mismatched anchor (drafts blind, ignores ring).
        check_case(
            "blind_anchor",
            &ring_p,
            &ring_d,
            8,
            8,
            (n_part + 5) as u64,
            true,
            &mut rng,
        );

        // 3. Multi-chunk + wrapped ring (append 1100 tokens over sliding_window=1024 -> cap=1023,
        //    wrapped ring_base > 0 AND total_keys = 1031 > 384 exercising Stage 6b combine!).
        let mut pos = n_part as u64;
        for _ in 0..11 {
            let n_add = 100usize;
            let taps: Vec<f32> = (0..n_add * cfg.tap_row())
                .map(|_| rng.signed(0.15))
                .collect();
            let tv = upload_bf16(b.as_ref(), &taps);
            let mut batch = b.begin();
            drafter_p
                .append(&mut batch, &mut ring_p, &tv, n_add, pos)
                .unwrap();
            drafter_d
                .append(&mut batch, &mut ring_d, &tv, n_add, pos)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            pos += n_add as u64;
        }
        assert!(ring_p.base() > 0 && ring_p.len() == ring_p.cap());
        check_case(
            "wrapped_multichunk_r8_o7",
            &ring_p,
            &ring_d,
            8,
            7,
            pos,
            false,
            &mut rng,
        );

        // 4. Two consecutive persistent calls inside the SAME batch (independent sync buffers).
        let x_a = upload_bf16(
            b.as_ref(),
            &(0..8 * cfg.hidden)
                .map(|_| rng.signed(0.2))
                .collect::<Vec<_>>(),
        );
        let x_b = upload_bf16(
            b.as_ref(),
            &(0..8 * cfg.hidden)
                .map(|_| rng.signed(0.2))
                .collect::<Vec<_>>(),
        );
        let out_pa = View::new(
            b.alloc((8 * cfg.hidden * 2) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::BF16,
            (8 * cfg.hidden) as u64,
        );
        let out_pb = View::new(
            b.alloc((8 * cfg.hidden * 2) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::BF16,
            (8 * cfg.hidden) as u64,
        );
        let out_da = View::new(
            b.alloc((8 * cfg.hidden * 2) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::BF16,
            (8 * cfg.hidden) as u64,
        );
        let out_db = View::new(
            b.alloc((8 * cfg.hidden * 2) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::BF16,
            (8 * cfg.hidden) as u64,
        );
        {
            let mut batch = b.begin();
            drafter_p
                .block(&mut batch, &ring_p, &x_a, 8, 8, pos, &out_pa)
                .unwrap();
            drafter_p
                .block(&mut batch, &ring_p, &x_b, 8, 8, pos, &out_pb)
                .unwrap();
            let st = b.wait(b.commit(batch)).unwrap();
            assert_eq!(st.dispatches, 2);
        }
        {
            let mut batch = b.begin();
            drafter_d
                .block(&mut batch, &ring_d, &x_a, 8, 8, pos, &out_da)
                .unwrap();
            drafter_d
                .block(&mut batch, &ring_d, &x_b, 8, 8, pos, &out_db)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
        }
        assert_bf16_close(
            &format!("{name}/same_batch_a"),
            &read_u16_bits(b.as_ref(), &out_pa),
            &read_u16_bits(b.as_ref(), &out_da),
            false,
        );
        assert_bf16_close(
            &format!("{name}/same_batch_b"),
            &read_u16_bits(b.as_ref(), &out_pb),
            &read_u16_bits(b.as_ref(), &out_db),
            false,
        );
    }
}
