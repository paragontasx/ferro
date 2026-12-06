//! End-to-end admit, memory bill, FP32 CPU twin parity (`act=F32` + `act=BF16`), BF16 trunk
//! unpack parity, and strict `0-ULP` `M=1 == M=8` invariance tests for clean-room native EXL3 and
//! EXLR8 packs (`ToyPackKind::Exl3Mixed`).

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::{Elem, metal};
use model_qwen4::{
    AdmitOpts, Exl3TrunkMode, ExpertLayout, KvDtype, PleMode, PleSource, PleTableLayout,
    Qwen4BillParams, Qwen4LoadOpts, Qwen4Model, TwinModel, WeightFormat, admit_dir, argmax,
    bill_from_report, generate_exl3_toy_pack,
};

fn rel_rms(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        let y64 = f64::from(y);
        err_sq += d * d;
        ref_sq += y64 * y64;
    }
    (err_sq / ref_sq.max(1e-30)).sqrt()
}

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

fn top2_margin(xs: &[f32]) -> f32 {
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for &v in xs {
        if v > top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
    }
    top1 - top2
}

#[test]
fn exl3_toypack_admit_and_bill() {
    for &e4m3 in &[false, true] {
        let pack = generate_exl3_toy_pack(0xE413_0001 ^ u64::from(e4m3), e4m3).unwrap();
        let report = admit_dir(pack.path(), &AdmitOpts::text_only()).unwrap();

        assert_eq!(report.weight_format, WeightFormat::Exl3);
        assert_eq!(report.expert_layout, ExpertLayout::Exl3PerExpert);
        assert!(matches!(report.ple_source, PleSource::ExternalFile(_)));
        assert!(matches!(report.ple_layout, PleTableLayout::Sharded { .. }));
        assert!(report.exl3_dense_unpack_auto_delta_bytes > 0);
        assert_eq!(
            report.exl3_dense_unpack_all_delta_bytes,
            report.exl3_dense_unpack_auto_delta_bytes
        );

        let base_params = Qwen4BillParams {
            slots: 1,
            max_context: 128,
            kv_dtype: KvDtype::Q8,
            ple_mode: PleMode::Mmap,
            include_vision: false,
            include_drafter: false,
            scratch_and_safety_bytes: 0,
            exl3_trunk_mode: Exl3TrunkMode::Off,
        };
        let bill_off = bill_from_report(&report, 0, base_params);
        let bill_auto = bill_from_report(
            &report,
            0,
            Qwen4BillParams {
                exl3_trunk_mode: Exl3TrunkMode::Auto,
                ..base_params
            },
        );
        let bill_bf16 = bill_from_report(
            &report,
            0,
            Qwen4BillParams {
                exl3_trunk_mode: Exl3TrunkMode::Bf16,
                ..base_params
            },
        );

        assert_eq!(bill_off.gpu_weights_bytes, report.core_bytes);
        assert_eq!(
            bill_auto.gpu_weights_bytes,
            report.core_bytes + report.exl3_dense_unpack_auto_delta_bytes
        );
        assert_eq!(bill_bf16.gpu_weights_bytes, bill_auto.gpu_weights_bytes);
        assert_eq!(bill_auto.ple_wired_bytes, 0);
    }
}

#[test]
fn exl3_toypack_gpu_vs_cpu_twin_and_0ulp() {
    for &e4m3 in &[false, true] {
        let pack = generate_exl3_toy_pack(0x00A1_1CE7, e4m3).unwrap();
        let seq: Vec<u32> = (0..32u32).map(|i| ((i * 19 + 3) % 250) + 4).collect();
        let prefill_toks = &seq[..24];
        let verify_toks = &seq[24..32];

        // 1. CPU FP32 reference twin.
        let (_, twin) = TwinModel::load_dir(pack.path(), &AdmitOpts::text_only()).unwrap();
        let mut twin_st = twin.new_state();
        let mut twin_logits = twin.prefill(&mut twin_st, prefill_toks).unwrap();
        let verify_logits = twin.prefill(&mut twin_st, verify_toks).unwrap();
        twin_logits.extend(verify_logits);

        let mut auto_f32_last = Vec::new();
        let mut off_f32_last = Vec::new();
        let mut auto_bf16_last = Vec::new();
        let mut off_bf16_last = Vec::new();

        let backend = Arc::new(metal().unwrap());
        for &trunk_mode in &[Exl3TrunkMode::Off, Exl3TrunkMode::Auto] {
            let opts = Qwen4LoadOpts {
                ple_mode: PleMode::Mmap,
                ple_path: None,
                allow_lossy_ple: false,
                kv_dtype: KvDtype::Fp16,
                max_ctx: 128,
                max_chunk: 32,
                exl3_trunk_mode: trunk_mode,
            };

            // 2. [act=F32]: exact EXL3 math check vs FP32 TwinModel + 0-ULP M=1 == M=8.
            let model_f32 = Qwen4Model::load_with_act_dtype(
                Arc::clone(&backend),
                pack.path(),
                &opts,
                true,
                Elem::F32,
            )
            .unwrap();
            let mut st_v32 = model_f32.new_state(128).unwrap();
            model_f32.prefill(&mut st_v32, prefill_toks).unwrap();
            let pre32 = model_f32.logits_f32(&st_v32).unwrap();

            let mut st_d32 = model_f32.new_state(128).unwrap();
            model_f32.prefill(&mut st_d32, prefill_toks).unwrap();

            let f32_tol = if trunk_mode == Exl3TrunkMode::Off {
                5e-3
            } else {
                1.5e-2
            };
            let err_pre32 = rel_rms(&pre32, &twin_logits[23]);
            let kl_pre32 = kl_div(&twin_logits[23], &pre32);
            eprintln!(
                "e4m3={e4m3} mode={trunk_mode:?} [act=F32] pre23 rel_rms={err_pre32:.3e} kl={kl_pre32:.3e}"
            );
            assert!(
                err_pre32 <= f32_tol,
                "e4m3={e4m3} mode={trunk_mode:?} [act=F32] pre23 rel_rms={err_pre32:.3e}"
            );
            assert!(
                kl_pre32 < 1e-3,
                "e4m3={e4m3} mode={trunk_mode:?} [act=F32] pre23 kl={kl_pre32:.3e}"
            );
            assert_eq!(argmax(&pre32), argmax(&twin_logits[23]));

            let vout_32 = model_f32
                .verify_chain(&mut st_v32, verify_toks, None)
                .unwrap();
            let mut dec32_last = Vec::new();
            for (r, &tok) in verify_toks.iter().enumerate() {
                model_f32.decode_step(&mut st_d32, tok).unwrap();
                let d_logits = model_f32.logits_f32(&st_d32).unwrap();
                let v_logits = vout_32.logits_row_f32(&backend, r as u32).unwrap();
                assert_eq!(
                    d_logits.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    v_logits.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    "e4m3={e4m3} mode={trunk_mode:?} [act=F32] 0-ULP M=1 == M=8 mismatch at row {r}"
                );
                let err = rel_rms(&d_logits, &twin_logits[24 + r]);
                let kl = kl_div(&twin_logits[24 + r], &d_logits);
                assert!(
                    err <= f32_tol,
                    "e4m3={e4m3} mode={trunk_mode:?} [act=F32] row={r} rel_rms={err:.3e}"
                );
                assert!(
                    kl < 1e-3,
                    "e4m3={e4m3} mode={trunk_mode:?} [act=F32] row={r} kl={kl:.3e}"
                );
                assert_eq!(argmax(&d_logits), argmax(&twin_logits[24 + r]));
                if r == 7 {
                    dec32_last = d_logits;
                }
            }
            if trunk_mode == Exl3TrunkMode::Auto {
                auto_f32_last = dec32_last;
            } else {
                off_f32_last = dec32_last;
            }

            // 3. [act=BF16]: production path KL + top-1 parity + 0-ULP M=1 == M=8.
            let model_bf16 = Qwen4Model::load_with_act_dtype(
                Arc::clone(&backend),
                pack.path(),
                &opts,
                true,
                Elem::BF16,
            )
            .unwrap();
            let mut st_vb = model_bf16.new_state(128).unwrap();
            model_bf16.prefill(&mut st_vb, prefill_toks).unwrap();
            let pre_b = model_bf16.logits_f32(&st_vb).unwrap();

            let mut st_db = model_bf16.new_state(128).unwrap();
            model_bf16.prefill(&mut st_db, prefill_toks).unwrap();

            let kl_pre_b = kl_div(&twin_logits[23], &pre_b);
            assert!(
                kl_pre_b < 5e-2,
                "e4m3={e4m3} mode={trunk_mode:?} [act=BF16] pre23 kl={kl_pre_b:.3e}"
            );
            assert_eq!(argmax(&pre_b), argmax(&twin_logits[23]));

            let vout_b = model_bf16
                .verify_chain(&mut st_vb, verify_toks, None)
                .unwrap();
            let mut dec_b_last = Vec::new();
            for (r, &tok) in verify_toks.iter().enumerate() {
                model_bf16.decode_step(&mut st_db, tok).unwrap();
                let d_logits = model_bf16.logits_f32(&st_db).unwrap();
                let v_logits = vout_b.logits_row_f32(&backend, r as u32).unwrap();
                assert_eq!(
                    d_logits.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    v_logits.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    "e4m3={e4m3} mode={trunk_mode:?} [act=BF16] 0-ULP M=1 == M=8 mismatch at row {r}"
                );
                let kl = kl_div(&twin_logits[24 + r], &d_logits);
                assert!(
                    kl < 5e-2,
                    "e4m3={e4m3} mode={trunk_mode:?} [act=BF16] row={r} kl={kl:.3e}"
                );
                if top2_margin(&twin_logits[24 + r]) >= 0.05 {
                    assert_eq!(argmax(&d_logits), argmax(&twin_logits[24 + r]));
                }
                if r == 7 {
                    dec_b_last = d_logits;
                }
            }
            if trunk_mode == Exl3TrunkMode::Auto {
                auto_bf16_last = dec_b_last;
            } else {
                off_bf16_last = dec_b_last;
            }
        }

        let trunk_f32_err = rel_rms(&auto_f32_last, &off_f32_last);
        let trunk_f32_kl = kl_div(&off_f32_last, &auto_f32_last);
        assert!(
            trunk_f32_err <= 1.5e-2,
            "e4m3={e4m3} Auto vs Off [act=F32] rel_rms={trunk_f32_err:.3e}"
        );
        assert!(
            trunk_f32_kl < 1e-3,
            "e4m3={e4m3} Auto vs Off [act=F32] kl={trunk_f32_kl:.3e}"
        );
        assert_eq!(argmax(&auto_f32_last), argmax(&off_f32_last));

        let trunk_bf16_kl = kl_div(&off_bf16_last, &auto_bf16_last);
        assert!(
            trunk_bf16_kl < 5e-3,
            "e4m3={e4m3} Auto vs Off [act=BF16] kl={trunk_bf16_kl:.3e}"
        );
        if top2_margin(&off_bf16_last) >= 0.05 {
            assert_eq!(argmax(&auto_bf16_last), argmax(&off_bf16_last));
        }
    }
}
