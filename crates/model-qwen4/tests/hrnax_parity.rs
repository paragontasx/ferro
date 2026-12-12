//! End-to-end Metal GPU parity & 0-ULP invariance tests for Wave Q7 (`hrnax-v6` + BF16 acts +
//! 2-kernel fused HC + fused DeltaNet decode + M5 NAX `gqa=8` QSA prefill + `chunk=2048` +
//! `pread`/dedup/CLOCK `mmap` PLE):
//! 1. `Q1`-style (`[2, 6, 0]` T8/T6 MoE, BF16 QSA, T8 DeltaNet/shared/head, BF16 embed) and
//!    `S1`-style (symmetric + asymmetric `[1, 2, 5]` / `[2, 2, 4]` vs `[1, 3, 4]` / `[2, 6, 0]`
//!    `SplitT8T6T4` MoE, T8 dense, `ZipfT8T4` head, `INT8 block_128` embed, external Q8 PLE
//!    `--ple-mode mmap`): admission, exact preflight GPU byte bill, GPU vs CPU `TwinModel` parity.
//! 2. Strict `0-ULP` row invariance (`M=1 == M=2 == M=8 == M=16`) + DFlash2 `verify_chain` &
//!    `commit_accepted` rollback in default `Elem::BF16` activation mode.
//! 3. Prefill chunk invariance (`chunk=2048` vs `chunk=512`, `chunk=64` vs `chunk=16`, and
//!    bounded `ScratchPool` mid-prefill flush at `rows >= 256`) + `BF16` vs `F32` act parity.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::{Elem, metal};
use hrnax_ref::resident_budget_qwen4_v6;
use model_qwen4::{
    AdmitOpts, AttnTier, ExpertLayout, HeadTier, KvDtype, ModelFamily, PleFormat, PleMode,
    PleSource, Qwen4BillParams, Qwen4Config, Qwen4LoadOpts, Qwen4Model, ToyPackKind, TwinModel,
    V6Layout, WeightFormat, admit_dir, argmax, bill_from_report, generate_hrnax_v6_toy_pack,
    generate_toy_pack, max_abs_diff, qwen4_arch_from_config,
};

fn kl_div(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let log_sm = |xs: &[f32]| -> (Vec<f64>, Vec<f64>) {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sh: Vec<f64> = xs.iter().map(|&v| f64::from(v) - m).collect();
        let exps: Vec<f64> = sh.iter().map(|&d| d.exp()).collect();
        let s: f64 = exps.iter().sum();
        let ls = s.ln();
        let p = exps.into_iter().map(|e| e / s).collect();
        let lp = sh.into_iter().map(|d| d - ls).collect();
        (p, lp)
    };
    let (p, lp) = log_sm(p_logits);
    let (_, lq) = log_sm(q_logits);
    p.iter()
        .zip(lp.iter())
        .zip(lq.iter())
        .map(|((&pi, &lpi), &lqi)| if pi > 0.0 { pi * (lpi - lqi) } else { 0.0 })
        .sum::<f64>()
        .max(0.0)
}

fn q1_tiny_layout() -> V6Layout {
    V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: vec![[2, 6, 0, 0]; 4],
        expert_gu_tier_counts: Vec::new(),
        expert_dn_tier_counts: Vec::new(),
        attn_tiers: vec![
            AttnTier::T8,
            AttnTier::T8,
            AttnTier::T8,
            AttnTier::Bf16, // L3 is QSA -> exact BF16 like Q1-128G!
        ],
        shared_expert_tier: Some(AttnTier::T8),
        head_tier: HeadTier::T8,
        head_t8_rows: None,
        int8_embed: false,
        act_dtype: "bfloat16".to_owned(),
        kv_dtype: Some("q8".to_owned()),
        ple_format: Some("external_q8_mmap".to_owned()),
        t4_codec: model_qwen4::BaseExpertCodec::T4,
        t3_codec: None,
    }
}

fn s1_tiny_layout() -> V6Layout {
    V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: Vec::new(),
        // Asymmetric gu/dn on Layer 1 + tail floor `[2, 6, 0]` on Layer 3!
        expert_gu_tier_counts: vec![[1, 2, 5, 0], [2, 2, 4, 0], [1, 2, 5, 0], [2, 6, 0, 0]],
        expert_dn_tier_counts: vec![[1, 2, 5, 0], [1, 3, 4, 0], [1, 2, 5, 0], [2, 6, 0, 0]],
        attn_tiers: vec![AttnTier::T8; 4],
        shared_expert_tier: Some(AttnTier::T8),
        head_tier: HeadTier::ZipfT8T4,
        head_t8_rows: Some(128),
        int8_embed: true,
        act_dtype: "bfloat16".to_owned(),
        kv_dtype: Some("q8".to_owned()),
        ple_format: Some("external_q8_mmap".to_owned()),
        t4_codec: model_qwen4::BaseExpertCodec::T4,
        t3_codec: None,
    }
}

#[test]
fn hrnax_v6_q1_and_s1_admission_exact_bill_and_twin_parity() {
    let cfg = Qwen4Config::tiny_hrnax();
    let seq: Vec<u32> = (0..24).map(|i| ((i * 13 + 5) % 240) as u32).collect();

    for (label, layout, seed) in [
        ("Q1-tiny", q1_tiny_layout(), 0x7100_0001u64),
        ("S1-tiny", s1_tiny_layout(), 0x5100_0002u64),
    ] {
        let pack = generate_hrnax_v6_toy_pack(&cfg, &layout, seed, true).expect("gen hrnax-v6");
        let ext_ple = pack.external_ple_path.clone().expect("external q8 ple");

        // 1. Admission + exact GPU byte bill match against `hrnax_ref::resident_budget_qwen4_v6`.
        let admit_opts = AdmitOpts {
            ple_path: Some(ext_ple.clone()),
            allow_lossy_ple: false,
            disable_vision: true,
            disable_mtp: true,
        };
        let report = admit_dir(pack.path(), &admit_opts).expect("admit hrnax-v6");
        assert_eq!(report.weight_format, WeightFormat::HrnaxV6);
        assert_eq!(report.expert_layout, ExpertLayout::HrnaxSplit);
        assert_eq!(report.ple_format, PleFormat::Q8);
        assert!(matches!(report.ple_source, PleSource::ExternalFile(_)));

        let bill = bill_from_report(
            &report,
            0,
            Qwen4BillParams {
                slots: 1,
                max_context: 128,
                kv_dtype: KvDtype::Q8,
                ple_mode: PleMode::Mmap,
                include_vision: false,
                include_drafter: false,
                scratch_and_safety_bytes: 0,
                exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
            },
        );
        assert_eq!(
            bill.ple_wired_bytes, 0,
            "{label}: --ple-mode mmap must bill 0 GPU bytes for PLE table"
        );
        let arch = qwen4_arch_from_config(&pack.config, false);
        let ref_budget = resident_budget_qwen4_v6(&arch, &layout);
        assert_eq!(
            bill.gpu_weights_bytes, ref_budget.total_bytes,
            "{label}: GPU weight bill must match hrnax_ref::resident_budget_qwen4_v6 to the byte"
        );

        // 2. CPU FP32 TwinModel reference (dequantizing T8/T6/T4 + Zipf head + INT8 embed in f64).
        let (_, twin) = TwinModel::load_dir(pack.path(), &admit_opts).expect("load hrnax twin");
        let mut twin_st = twin.new_state();
        let twin_logits = twin.prefill(&mut twin_st, &seq).expect("twin prefill");
        let twin_last = twin_logits.last().unwrap();

        // 3. Metal GPU with FP32 activations (`act_dtype = F32`) vs FP32 TwinModel: proves zero
        //    kernel, dequant, transpose, sign, Zipf permutation, or SplitT8T6T4 bugs!
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Mmap,
            ple_path: Some(ext_ple.clone()),
            allow_lossy_ple: false,
            kv_dtype: KvDtype::Fp16,
            max_ctx: 128,
            max_chunk: 32,
            exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
        };
        let model_f32 = Qwen4Model::load_with_act_dtype(
            Arc::new(metal().unwrap()),
            pack.path(),
            &opts,
            true,
            Elem::F32,
        )
        .expect("load hrnax f32");
        let mut st_pre = model_f32.new_state(128).unwrap();
        model_f32.prefill(&mut st_pre, &seq).unwrap();
        let gpu_f32_pre = model_f32.logits_f32(&st_pre).unwrap();

        let mut st_inc = model_f32.new_state(128).unwrap();
        for &tok in &seq {
            model_f32.decode_step(&mut st_inc, tok).unwrap();
        }
        let gpu_f32_inc = model_f32.logits_f32(&st_inc).unwrap();

        let f32_pre_vs_twin = max_abs_diff(&gpu_f32_pre, twin_last);
        let f32_inc_vs_twin = max_abs_diff(&gpu_f32_inc, twin_last);
        let f32_pre_vs_inc = max_abs_diff(&gpu_f32_pre, &gpu_f32_inc);
        let f32_kl = kl_div(twin_last, &gpu_f32_inc);
        eprintln!(
            "{label} [act=F32]: pre_vs_twin={f32_pre_vs_twin:.4e} inc_vs_twin={f32_inc_vs_twin:.4e} pre_vs_inc={f32_pre_vs_inc:.4e} kl={f32_kl:.4e}"
        );
        assert!(
            f32_inc_vs_twin < 2e-2,
            "{label} [act=F32] inc_vs_twin {f32_inc_vs_twin:.4e} too large"
        );
        assert!(
            f32_pre_vs_inc < 2e-2,
            "{label} [act=F32] pre_vs_inc {f32_pre_vs_inc:.4e} too large"
        );
        assert_eq!(
            argmax(&gpu_f32_inc),
            argmax(twin_last),
            "{label} [act=F32] decode argmax != Twin"
        );
        assert_eq!(
            argmax(&gpu_f32_pre),
            argmax(twin_last),
            "{label} [act=F32] prefill argmax != Twin"
        );

        // 4. Metal GPU with DEFAULT `Elem::BF16` activation stream (+ PleMode::Mmap vs Resident bitwise!).
        let model_bf16 = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).expect("load bf16");
        assert_eq!(model_bf16.act_dtype(), Elem::BF16);
        let mut st_b = model_bf16.new_state(128).unwrap();
        model_bf16.prefill(&mut st_b, &seq).unwrap();
        let gpu_bf16_pre = model_bf16.logits_f32(&st_b).unwrap();

        let opts_res = Qwen4LoadOpts {
            ple_mode: PleMode::Resident,
            ..opts.clone()
        };
        let model_res =
            Qwen4Model::load(metal().unwrap(), pack.path(), &opts_res).expect("load resident");
        let mut st_r = model_res.new_state(128).unwrap();
        model_res.prefill(&mut st_r, &seq).unwrap();
        let gpu_res_pre = model_res.logits_f32(&st_r).unwrap();
        assert_eq!(
            gpu_bf16_pre.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            gpu_res_pre.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label}: optimized pread/CLOCK mmap PLE must be bitwise identical to Resident PLE"
        );

        let mut st_bi = model_bf16.new_state(128).unwrap();
        for &tok in &seq {
            model_bf16.decode_step(&mut st_bi, tok).unwrap();
        }
        let gpu_bf16_inc = model_bf16.logits_f32(&st_bi).unwrap();
        let max_mag = twin_last.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
        let bf16_kl = kl_div(twin_last, &gpu_bf16_pre);
        let bf16_inc_kl = kl_div(twin_last, &gpu_bf16_inc);
        let bf16_pre_vs_inc_kl = kl_div(&gpu_bf16_inc, &gpu_bf16_pre);
        eprintln!(
            "{label} [act=BF16]: max_mag={max_mag:.2} pre_vs_twin={:.4e} (kl={bf16_kl:.4e}) inc_vs_twin={:.4e} (kl={bf16_inc_kl:.4e}) pre_vs_inc={:.4e} (kl={bf16_pre_vs_inc_kl:.4e}) argmax(pre={}, inc={}, twin={})",
            max_abs_diff(&gpu_bf16_pre, twin_last),
            max_abs_diff(&gpu_bf16_inc, twin_last),
            max_abs_diff(&gpu_bf16_pre, &gpu_bf16_inc),
            argmax(&gpu_bf16_pre),
            argmax(&gpu_bf16_inc),
            argmax(twin_last),
        );
        assert!(
            bf16_kl < 5e-2,
            "{label} [act=BF16] kl={bf16_kl:.4e} >= 5e-2"
        );
        assert!(
            bf16_pre_vs_inc_kl < 5e-3,
            "{label} [act=BF16] pre_vs_inc_kl={bf16_pre_vs_inc_kl:.4e} >= 5e-3"
        );
        assert_eq!(
            argmax(&gpu_bf16_pre),
            argmax(twin_last),
            "{label} [act=BF16] prefill argmax != Twin"
        );
    }
}

#[test]
fn hrnax_v6_strict_zero_ulp_row_invariance_m1_m2_m8_m16_and_dflash2_rollback() {
    let cfg = Qwen4Config::tiny_hrnax();
    let prefix: Vec<u32> = (0..10).map(|i| ((i * 7 + 3) % 240) as u32).collect();
    let tail16: Vec<u32> = (0..16).map(|i| ((i * 19 + 11) % 240) as u32).collect();

    for (label, layout, seed) in [
        ("Q1-tiny", q1_tiny_layout(), 0x7100_1111u64),
        ("S1-tiny", s1_tiny_layout(), 0x5100_2222u64),
    ] {
        let pack = generate_hrnax_v6_toy_pack(&cfg, &layout, seed, true).expect("gen hrnax-v6");
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Mmap,
            ple_path: pack.external_ple_path.clone(),
            allow_lossy_ple: false,
            kv_dtype: KvDtype::Q8,
            max_ctx: 128,
            max_chunk: 32,
            exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
        };
        // Default `Elem::BF16` activation stream!
        let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).expect("load model");
        assert_eq!(model.act_dtype(), Elem::BF16);

        // Reference: sequential M=1 decode over all 16 tail tokens.
        let mut st_m1 = model.new_state(128).unwrap();
        model.prefill(&mut st_m1, &prefix).unwrap();
        let mut ref_bits: Vec<Vec<u32>> = Vec::with_capacity(16);
        for &tok in &tail16 {
            model.decode_step(&mut st_m1, tok).unwrap();
            ref_bits.push(
                model
                    .logits_f32(&st_m1)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect(),
            );
        }

        // Check M = 2 and M = 8 via `verify_chain`: EVERY row 0-ULP identical to M=1!
        for m in [2usize, 8usize] {
            let mut st_m = model.new_state(128).unwrap();
            model.prefill(&mut st_m, &prefix).unwrap();
            let mut row_i = 0usize;
            for chunk in tail16.chunks(m) {
                let out = model.verify_chain(&mut st_m, chunk, None).unwrap();
                for j in 0..chunk.len() {
                    let got_bits: Vec<u32> = out
                        .logits_row_f32(model.backend().as_ref(), j as u32)
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    assert_eq!(
                        got_bits, ref_bits[row_i],
                        "{label}: M={m} verify row {row_i} must be 0-ULP identical to M=1"
                    );
                    row_i += 1;
                }
            }
        }

        // Check M = 16 in a single `prefill` call (`rows == 16 <= 16` decode/verify kernels):
        // last row must be 0-ULP identical to 16 sequential M=1 decodes!
        let mut st_m16 = model.new_state(128).unwrap();
        model.prefill(&mut st_m16, &prefix).unwrap();
        model.prefill(&mut st_m16, &tail16).unwrap();
        let got_16: Vec<u32> = model
            .logits_f32(&st_m16)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            got_16, ref_bits[15],
            "{label}: M=16 single batch must be 0-ULP identical to sequential M=1"
        );

        // Check DFlash2 partial-accept rollback (`verify_chain_with_snapshot` + `commit_accepted`)
        // followed by 4 plain decode steps: strict 0-ULP identical to plain decode!
        let mut st_plain = model.new_state(128).unwrap();
        let mut st_spec = model.new_state(128).unwrap();
        model.prefill(&mut st_plain, &prefix).unwrap();
        model.prefill(&mut st_spec, &prefix).unwrap();
        let mut snap = model.alloc_recurrent_snapshot(&st_spec).unwrap();
        let draft_chain = &tail16[..8];
        let step = model
            .verify_chain_into(&mut st_spec, &mut snap, draft_chain, None)
            .unwrap();
        // Accept only first 3 tokens, rollback remaining 5!
        model
            .commit_accepted(&mut st_spec, &snap, step.kv_pos_before(), &draft_chain[..3])
            .unwrap();
        for &tok in &draft_chain[..3] {
            model.decode_step(&mut st_plain, tok).unwrap();
        }
        for &tok in &[17u32, 2, 88, 141] {
            model.decode_step(&mut st_plain, tok).unwrap();
            model.decode_step(&mut st_spec, tok).unwrap();
            let p_bits: Vec<u32> = model
                .logits_f32(&st_plain)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let s_bits: Vec<u32> = model
                .logits_f32(&st_spec)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                s_bits, p_bits,
                "{label}: post-rollback decode diverged after commit_accepted"
            );
        }
    }
}

#[test]
fn hrnax_v6_chunk_invariance_2048_vs_512_and_bounded_prefill_flush() {
    // 1. Test `chunk = 2048` vs `chunk = 512` across 300 tokens on a `q6b_aligned` BF16 pack
    //    (triggers M5 NAX `gqa=8` QSA prefill AND bounded `ScratchPool` flush at `rows >= 256`!).
    let mut cfg = Qwen4Config::tiny_toy();
    let tc = &mut cfg.text_config;
    tc.vocab_size = 128;
    tc.hidden_size = 256;
    tc.hc_count = 4;
    tc.hc_lowrank = 128;
    tc.linear_num_key_heads = 2;
    tc.linear_num_value_heads = 4;
    tc.linear_key_head_dim = 128;
    tc.linear_value_head_dim = 128;
    tc.num_attention_heads = 16;
    tc.num_key_value_heads = 2;
    tc.head_dim = 256;
    tc.partial_rotary_factor = 0.25;
    tc.mrope_section = [11, 11, 10];
    tc.indexer_n_heads = 4;
    tc.indexer_kv_heads = 1;
    tc.indexer_head_dim = 128;
    tc.indexer_compress_ratio = 4;
    tc.indexer_budget = 512; // dense NAX QSA prefill across all 300 tokens!
    tc.num_experts = 16;
    tc.num_experts_per_tok = 4;
    tc.moe_intermediate_size = 128;
    tc.shared_expert_intermediate_size = 128;
    tc.ple_embed_dim = 128;
    tc.max_position_embeddings = 1024;
    cfg.validate().unwrap();

    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, 0xC400_2048).unwrap();
    let prompt_600: Vec<u32> = (0..600).map(|i| ((i * 23 + 7) % 120) as u32).collect();

    let opts_2048 = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Q8,
        max_ctx: 1024,
        max_chunk: 2048,
        ..Qwen4LoadOpts::default()
    };
    let opts_512 = Qwen4LoadOpts {
        max_chunk: 512,
        ..opts_2048.clone()
    };
    let m2048 = Qwen4Model::load(metal().unwrap(), pack.path(), &opts_2048).unwrap();
    let m512 = Qwen4Model::load(metal().unwrap(), pack.path(), &opts_512).unwrap();
    let mut s2048 = m2048.new_state(1024).unwrap();
    let mut s512 = m512.new_state(1024).unwrap();
    m2048.prefill(&mut s2048, &prompt_600).unwrap();
    m512.prefill(&mut s512, &prompt_600).unwrap();
    let l2048 = m2048.logits_f32(&s2048).unwrap();
    let l512 = m512.logits_f32(&s512).unwrap();
    let diff_chunk = max_abs_diff(&l2048, &l512);
    let kl_chunk = kl_div(&l512, &l2048);
    eprintln!(
        "CHUNK_2048_VS_512 (600 toks, NAX QSA Q8 + flush): max_abs={diff_chunk:.4e} kl={kl_chunk:.4e}"
    );
    assert!(
        kl_chunk < 1e-4,
        "chunk=2048 vs chunk=512 KL too large: {kl_chunk:.4e}"
    );
    assert_eq!(argmax(&l2048), argmax(&l512), "chunk=2048 vs 512 argmax");

    // 2. Test `hrnax-v6` `S1` chunk invariance (`chunk=64` vs `chunk=24` over 64 tokens, both > 16
    //    so both run HR-NAX prefill!).
    let hcfg = Qwen4Config::tiny_hrnax();
    let s1 = s1_tiny_layout();
    let hpack = generate_hrnax_v6_toy_pack(&hcfg, &s1, 0x5100_C400, true).unwrap();
    let seq64: Vec<u32> = (0..64).map(|i| ((i * 17 + 9) % 240) as u32).collect();
    let hopts_64 = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: hpack.external_ple_path.clone(),
        kv_dtype: KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 64,
        ..Qwen4LoadOpts::default()
    };
    let hopts_24 = Qwen4LoadOpts {
        max_chunk: 24,
        ..hopts_64.clone()
    };
    let hm64 = Qwen4Model::load(metal().unwrap(), hpack.path(), &hopts_64).unwrap();
    let hm24 = Qwen4Model::load(metal().unwrap(), hpack.path(), &hopts_24).unwrap();
    let mut hs64 = hm64.new_state(128).unwrap();
    let mut hs24 = hm24.new_state(128).unwrap();
    hm64.prefill(&mut hs64, &seq64).unwrap();
    hm24.prefill(&mut hs24, &seq64).unwrap();
    let hl64 = hm64.logits_f32(&hs64).unwrap();
    let hl24 = hm24.logits_f32(&hs24).unwrap();
    let h_diff = max_abs_diff(&hl64, &hl24);
    let h_kl = kl_div(&hl24, &hl64);
    eprintln!("HRNAX_S1_CHUNK_64_VS_24: max_abs={h_diff:.4e} kl={h_kl:.4e}");
    assert!(
        h_kl < 5e-4,
        "hrnax-v6 S1 chunk=64 vs chunk=24 KL too large: {h_kl:.4e}"
    );
    assert_eq!(argmax(&hl64), argmax(&hl24), "hrnax-v6 chunk argmax");
}

#[test]
fn hrnax_v6_chunk_invariance_4096_8192_vs_512() {
    // End-to-end 8192-token chunk invariance (`chunk=8192` and `chunk=4096` vs `chunk=512`)
    // exercising ALL Tier-1 prefill paths simultaneously:
    // - BF16 DeltaNet + BF16 QSA NAX dense & sparse prefill (`head_dim=256, gqa=8, budget=512`)
    // - `HC_DOWN_SILU_NAX` `(128,64,4)` at `M=4096/8192` vs `(64,64,4)` at `M=512`
    // - Register-fused `SplitT8T6T4` `gumid` + `F16 dn_sorted` across all 3 packed tiers
    //   (`T8 + T6 + T4`, while all 9 Direct-L1 codecs + 4-tier banks are verified in
    //   `hrnax-kernels::dl1_split_parity`)
    // - Compact `LayerArena`, reusable `mlp_persist_buf`, and `flush_interval = None`.
    let mut cfg = Qwen4Config::tiny_hrnax();
    let tc = &mut cfg.text_config;
    tc.vocab_size = 128;
    tc.hidden_size = 256;
    tc.hc_count = 4;
    tc.hc_lowrank = 128;
    tc.linear_num_key_heads = 2;
    tc.linear_num_value_heads = 4;
    tc.linear_key_head_dim = 128;
    tc.linear_value_head_dim = 128;
    tc.num_attention_heads = 16;
    tc.num_key_value_heads = 2;
    tc.head_dim = 256;
    tc.partial_rotary_factor = 0.25;
    tc.mrope_section = [11, 11, 10];
    tc.indexer_n_heads = 4;
    tc.indexer_kv_heads = 1;
    tc.indexer_head_dim = 128;
    tc.indexer_compress_ratio = 4;
    tc.indexer_budget = 512;
    tc.num_experts = 8;
    tc.num_experts_per_tok = 2;
    tc.moe_intermediate_size = 256;
    tc.shared_expert_intermediate_size = 256;
    tc.ple_embed_dim = 128;
    tc.max_position_embeddings = 8192;
    cfg.validate().unwrap();

    let split_layout = V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: vec![[1, 2, 5, 0]; 4],
        expert_gu_tier_counts: Vec::new(),
        expert_dn_tier_counts: Vec::new(),
        attn_tiers: vec![AttnTier::Bf16; 4],
        shared_expert_tier: Some(AttnTier::T8),
        head_tier: HeadTier::T8,
        head_t8_rows: None,
        int8_embed: false,
        act_dtype: "bfloat16".to_owned(),
        kv_dtype: Some("q8".to_owned()),
        ple_format: Some("external_q8_mmap".to_owned()),
        t4_codec: model_qwen4::BaseExpertCodec::T4,
        t3_codec: None,
    };
    let pack = generate_hrnax_v6_toy_pack(&cfg, &split_layout, 0xD145_8192, true)
        .expect("gen 3-tier hrnax-v6 pack");
    let seq_8k: Vec<u32> = (0..8192).map(|i| ((i * 29 + 11) % 120) as u32).collect();

    let run_chunk = |max_chunk: u32| -> Vec<f32> {
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Mmap,
            ple_path: pack.external_ple_path.clone(),
            kv_dtype: KvDtype::Q8,
            max_ctx: 8192,
            max_chunk,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
        let mut st = model.new_state(8192).unwrap();
        model.prefill(&mut st, &seq_8k).unwrap();
        model.logits_f32(&st).unwrap()
    };

    let l512 = run_chunk(512);
    let l4096 = run_chunk(4096);
    let l8192 = run_chunk(8192);

    let d4k = max_abs_diff(&l4096, &l512);
    let kl4k = kl_div(&l512, &l4096);
    let d8k = max_abs_diff(&l8192, &l512);
    let kl8k = kl_div(&l512, &l8192);
    eprintln!(
        "HRNAX_SPLIT_CHUNK_4096_VS_512 (8192 toks): max_abs={d4k:.4e} kl={kl4k:.4e}\n\
         HRNAX_SPLIT_CHUNK_8192_VS_512 (8192 toks): max_abs={d8k:.4e} kl={kl8k:.4e}"
    );
    assert!(
        kl4k <= 1e-5,
        "chunk=4096 vs chunk=512 KL exceeded 1e-5: {kl4k:.4e} (max_abs={d4k:.4e})"
    );
    assert!(
        kl8k <= 1e-5,
        "chunk=8192 vs chunk=512 KL exceeded 1e-5: {kl8k:.4e} (max_abs={d8k:.4e})"
    );
    assert_eq!(argmax(&l4096), argmax(&l512), "chunk=4096 vs 512 argmax");
    assert_eq!(argmax(&l8192), argmax(&l512), "chunk=8192 vs 512 argmax");
}

#[test]
fn hrnax_tier2_moe_i8_chunk_invariance_4096_8192_vs_512() {
    use hrnax_kernels::PrefillMoeI8Mode;

    // Exact end-to-end 8192-token chunk invariance (`chunk=4096` and `chunk=8192` vs `chunk=512`)
    // under Tier-2 block-scaled INT8-act MoE-only prefill (`B256` and `B128`) on BOTH:
    // - `Q1-DL1` (`[1, 1, 6]` `dl1_4.5b` + BF16 trunk)
    // - `Q1-Final` (`[2, 6, 0]` `T6` + BF16 trunk)
    let mut cfg = Qwen4Config::tiny_hrnax();
    let tc = &mut cfg.text_config;
    tc.vocab_size = 128;
    tc.hidden_size = 256;
    tc.hc_count = 4;
    tc.hc_lowrank = 128;
    tc.linear_num_key_heads = 2;
    tc.linear_num_value_heads = 4;
    tc.linear_key_head_dim = 128;
    tc.linear_value_head_dim = 128;
    tc.num_attention_heads = 16;
    tc.num_key_value_heads = 2;
    tc.head_dim = 256;
    tc.partial_rotary_factor = 0.25;
    tc.mrope_section = [11, 11, 10];
    tc.indexer_n_heads = 4;
    tc.indexer_kv_heads = 1;
    tc.indexer_head_dim = 128;
    tc.indexer_compress_ratio = 4;
    tc.indexer_budget = 512;
    tc.num_experts = 8;
    tc.num_experts_per_tok = 2;
    tc.moe_intermediate_size = 256;
    tc.shared_expert_intermediate_size = 256;
    tc.ple_embed_dim = 128;
    tc.max_position_embeddings = 8192;
    cfg.validate().unwrap();

    let seq_8k: Vec<u32> = (0..8192).map(|i| ((i * 29 + 11) % 120) as u32).collect();

    let layouts = [
        (
            "Q1-DL1 (dl1_4.5b)",
            V6Layout {
                model_family: ModelFamily::Qwen4,
                expert_tier_counts: vec![[1, 1, 6, 0]; 4],
                expert_gu_tier_counts: Vec::new(),
                expert_dn_tier_counts: Vec::new(),
                attn_tiers: vec![AttnTier::Bf16; 4],
                shared_expert_tier: Some(AttnTier::T8),
                head_tier: HeadTier::T8,
                head_t8_rows: None,
                int8_embed: false,
                act_dtype: "bfloat16".to_owned(),
                kv_dtype: Some("q8".to_owned()),
                ple_format: Some("external_q8_mmap".to_owned()),
                t4_codec: model_qwen4::BaseExpertCodec::Dl1_4p5b,
                t3_codec: None,
            },
            0xD145_7201u64,
        ),
        (
            "Q1-Final (T6)",
            V6Layout {
                model_family: ModelFamily::Qwen4,
                expert_tier_counts: vec![[2, 6, 0, 0]; 4],
                expert_gu_tier_counts: Vec::new(),
                expert_dn_tier_counts: Vec::new(),
                attn_tiers: vec![AttnTier::Bf16; 4],
                shared_expert_tier: Some(AttnTier::T8),
                head_tier: HeadTier::T8,
                head_t8_rows: None,
                int8_embed: false,
                act_dtype: "bfloat16".to_owned(),
                kv_dtype: Some("q8".to_owned()),
                ple_format: Some("external_q8_mmap".to_owned()),
                t4_codec: model_qwen4::BaseExpertCodec::T4,
                t3_codec: None,
            },
            0x0610_7202u64,
        ),
    ];

    for (label, layout, seed) in layouts {
        let pack = generate_hrnax_v6_toy_pack(&cfg, &layout, seed, true).expect("gen pack");
        for mode in [PrefillMoeI8Mode::B256, PrefillMoeI8Mode::B128] {
            let run_chunk = |max_chunk: u32| -> Vec<f32> {
                let opts = Qwen4LoadOpts {
                    ple_mode: PleMode::Mmap,
                    ple_path: pack.external_ple_path.clone(),
                    kv_dtype: KvDtype::Q8,
                    max_ctx: 8192,
                    max_chunk,
                    ..Qwen4LoadOpts::default()
                };
                let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
                model.set_prefill_moe_i8(mode);
                let mut st = model.new_state(8192).unwrap();
                model.prefill(&mut st, &seq_8k).unwrap();
                model.logits_f32(&st).unwrap()
            };

            let l512 = run_chunk(512);
            let l4096 = run_chunk(4096);
            let l8192 = run_chunk(8192);
            let d4k = max_abs_diff(&l4096, &l512);
            let kl4k = kl_div(&l512, &l4096);
            let d8k = max_abs_diff(&l8192, &l512);
            let kl8k = kl_div(&l512, &l8192);
            eprintln!(
                "TIER2_CHUNK_INV {label} [{mode:?}]: 4096_vs_512 max_abs={d4k:.4e} kl={kl4k:.4e} | 8192_vs_512 max_abs={d8k:.4e} kl={kl8k:.4e}"
            );
            assert_eq!(
                d4k, 0.0,
                "{label} [{mode:?}]: chunk=4096 vs 512 must be exact 0.0000e0 (got {d4k:.4e})"
            );
            assert_eq!(
                kl4k, 0.0,
                "{label} [{mode:?}]: chunk=4096 vs 512 KL must be exact 0.0000e0 (got {kl4k:.4e})"
            );
            assert_eq!(
                d8k, 0.0,
                "{label} [{mode:?}]: chunk=8192 vs 512 must be exact 0.0000e0 (got {d8k:.4e})"
            );
            assert_eq!(
                kl8k, 0.0,
                "{label} [{mode:?}]: chunk=8192 vs 512 KL must be exact 0.0000e0 (got {kl8k:.4e})"
            );
        }
    }
}

#[test]
fn hrnax_tier2_moe_i8_toypack_kl_and_default_zero_ulp() {
    use hrnax_kernels::PrefillMoeI8Mode;

    // End-to-end `Q1-DL1` (`dl1_4.5b` + BF16 trunk) and `Q1-Final` (`T6` + BF16 trunk) toypack
    // verification at M=128 (`rows > 64` -> Tier-2 sorted MoE NAX prefill):
    // 1. Default (`Off`) M=8 == M=1 strict 0-ULP decode/verify invariance.
    // 2. With `B128` active, M=8 == M=1 decode/verify remains 0-ULP bitwise identical to `Off`.
    // 3. End-to-end prefill logits KL across `Row`, `B256`, `B128`, `B256Dn128`, `B256DnF16`,
    //    `B128DnF16` against Tier-1 `Off` F16-act reference.
    let mut cfg = Qwen4Config::tiny_hrnax();
    let tc = &mut cfg.text_config;
    tc.vocab_size = 256;
    tc.hidden_size = 512;
    tc.hc_count = 4;
    tc.hc_lowrank = 128;
    tc.linear_num_key_heads = 2;
    tc.linear_num_value_heads = 4;
    tc.linear_key_head_dim = 128;
    tc.linear_value_head_dim = 128;
    tc.num_attention_heads = 16;
    tc.num_key_value_heads = 2;
    tc.head_dim = 256;
    tc.partial_rotary_factor = 0.25;
    tc.mrope_section = [11, 11, 10];
    tc.indexer_n_heads = 4;
    tc.indexer_kv_heads = 1;
    tc.indexer_head_dim = 128;
    tc.indexer_compress_ratio = 4;
    tc.indexer_budget = 256;
    tc.num_experts = 8;
    tc.num_experts_per_tok = 2;
    tc.moe_intermediate_size = 256;
    tc.shared_expert_intermediate_size = 256;
    tc.ple_layer_ids = vec![2];
    tc.ple_embed_dim = 128;
    tc.max_position_embeddings = 512;
    cfg.validate().unwrap();

    let prompt128: Vec<u32> = (0..128).map(|i| ((i * 37 + 13) % 240) as u32).collect();
    let chain8 = [7u32, 19, 43, 81, 109, 137, 173, 211];

    let layouts = [
        (
            "Q1-DL1 (dl1_4.5b + BF16 trunk)",
            V6Layout {
                model_family: ModelFamily::Qwen4,
                expert_tier_counts: vec![[1, 1, 6, 0]; 4],
                expert_gu_tier_counts: Vec::new(),
                expert_dn_tier_counts: Vec::new(),
                attn_tiers: vec![AttnTier::Bf16; 4],
                shared_expert_tier: Some(AttnTier::T8),
                head_tier: HeadTier::T8,
                head_t8_rows: None,
                int8_embed: false,
                act_dtype: "bfloat16".to_owned(),
                kv_dtype: Some("q8".to_owned()),
                ple_format: Some("external_q8_mmap".to_owned()),
                t4_codec: model_qwen4::BaseExpertCodec::Dl1_4p5b,
                t3_codec: None,
            },
            0x04D1_4500u64,
        ),
        (
            "Q1-Final (T6 + BF16 trunk)",
            V6Layout {
                model_family: ModelFamily::Qwen4,
                expert_tier_counts: vec![[2, 6, 0, 0]; 4],
                expert_gu_tier_counts: Vec::new(),
                expert_dn_tier_counts: Vec::new(),
                attn_tiers: vec![AttnTier::Bf16; 4],
                shared_expert_tier: Some(AttnTier::T8),
                head_tier: HeadTier::T8,
                head_t8_rows: None,
                int8_embed: false,
                act_dtype: "bfloat16".to_owned(),
                kv_dtype: Some("q8".to_owned()),
                ple_format: Some("external_q8_mmap".to_owned()),
                t4_codec: model_qwen4::BaseExpertCodec::T4,
                t3_codec: None,
            },
            0x0406_0100u64,
        ),
    ];

    for (label, layout, seed) in layouts {
        let pack = generate_hrnax_v6_toy_pack(&cfg, &layout, seed, true).expect("gen toypack");
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Mmap,
            ple_path: pack.external_ple_path.clone(),
            kv_dtype: KvDtype::Q8,
            max_ctx: 512,
            max_chunk: 256,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).expect("load toypack");
        assert_eq!(model.prefill_moe_i8(), PrefillMoeI8Mode::Off);

        // 1. Verify default (Off) M=8 == M=1 strict 0-ULP!
        let mut st_m1 = model.new_state(512).unwrap();
        let mut st_m8 = model.new_state(512).unwrap();
        model.prefill(&mut st_m1, &prompt128[..24]).unwrap();
        model.prefill(&mut st_m8, &prompt128[..24]).unwrap();
        let ver_off = model.verify_chain(&mut st_m8, &chain8, None).unwrap();
        let mut ref_ver_bits = Vec::with_capacity(8);
        for (j, &tok) in chain8.iter().enumerate() {
            model.decode_step(&mut st_m1, tok).unwrap();
            let r_bits: Vec<u32> = model
                .logits_f32(&st_m1)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let v_bits: Vec<u32> = ver_off
                .logits_row_f32(model.backend().as_ref(), j as u32)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(v_bits, r_bits, "{label}: Off M=8 row {j} != M=1 0-ULP");
            ref_ver_bits.push(r_bits);
        }

        // Verify with B128 active, M=8 verify is STILL 0-ULP bitwise identical to Off!
        model.set_prefill_moe_i8(PrefillMoeI8Mode::B128);
        model.reset_state(&mut st_m8).unwrap();
        model.prefill(&mut st_m8, &prompt128[..24]).unwrap();
        let ver_b128 = model.verify_chain(&mut st_m8, &chain8, None).unwrap();
        for (j, expected) in ref_ver_bits.iter().enumerate() {
            let v_bits: Vec<u32> = ver_b128
                .logits_row_f32(model.backend().as_ref(), j as u32)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                v_bits, *expected,
                "{label}: B128 must leave M=8 decode/verify 0-ULP identical to Off"
            );
        }

        // 2. End-to-end prefill logits KL (M=128 > 64 triggers Tier-2 MoE).
        model.set_prefill_moe_i8(PrefillMoeI8Mode::Off);
        let mut st = model.new_state(512).unwrap();
        model.prefill(&mut st, &prompt128).unwrap();
        let ref_logits = model.logits_f32(&st).unwrap();
        let ref_top1 = argmax(&ref_logits);

        eprintln!("\n=== TOYPACK END-TO-END PREFILL KL — {label} (M=128) ===");
        let mut kl_row = 0.0f64;
        let mut kl_b256 = 0.0f64;
        let mut kl_b128 = 0.0f64;
        for mode in [
            PrefillMoeI8Mode::Row,
            PrefillMoeI8Mode::B256,
            PrefillMoeI8Mode::B128,
            PrefillMoeI8Mode::B256Dn128,
            PrefillMoeI8Mode::B256DnF16,
            PrefillMoeI8Mode::B128DnF16,
        ] {
            model.set_prefill_moe_i8(mode);
            model.reset_state(&mut st).unwrap();
            model.prefill(&mut st, &prompt128).unwrap();
            let got = model.logits_f32(&st).unwrap();
            let kl = kl_div(&ref_logits, &got);
            let ma = max_abs_diff(&ref_logits, &got);
            let top1 = argmax(&got);
            eprintln!(
                "  {:<11} : kl={kl:.4e} | max_abs={ma:.4e} | top1={top1} (ref={ref_top1}, match={})",
                mode.name(),
                top1 == ref_top1
            );
            assert!(
                kl < 5e-3,
                "{label} [{}]: toypack KL={kl:.4e} >= 5e-3",
                mode.name()
            );
            match mode {
                PrefillMoeI8Mode::Row => kl_row = kl,
                PrefillMoeI8Mode::B256 => kl_b256 = kl,
                PrefillMoeI8Mode::B128 => kl_b128 = kl,
                _ => {}
            }
        }
        if layout.t4_codec == model_qwen4::BaseExpertCodec::Dl1_4p5b {
            assert!(
                kl_b256 < kl_row && kl_b128 < kl_row,
                "{label}: expected B256 ({kl_b256:.3e}) and B128 ({kl_b128:.3e}) < Row ({kl_row:.3e})"
            );
        }
    }
}
