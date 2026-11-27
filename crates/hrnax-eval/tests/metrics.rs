//! Metric tests: hand-computed rows for KL divergence, top-1 and top-5, first-position split,
//! relative RMS, and BF16-step census at row scale `max(|value|, row RMS)`.

use hrnax_eval::metrics::{
    AGREE_BARS, Aggregator, Bars, PromptVerdict, RowVerdict, StepCensus, argmax, bf16_bits_to_f32,
    bf16_steps_at_row_scale, compare_row, relative_rms, rms, top_k_ids,
};

#[test]
fn kld_and_topk_match_hand_values() {
    let e = std::f64::consts::E;

    let a_ref = [0.0f32, 1.0, 0.0, 0.0];
    let a_ours = [0.0f32, 1.0, 0.0, 0.0];
    let a = compare_row(&a_ref, &a_ours, 5);
    assert!(a.top1_agrees);
    assert!(a.ref_top1_in_our_top_k);
    assert_eq!(a.kl, Some(0.0));
    assert!(!a.nonfinite);

    let want_kl_b = (e - 1.0) / (e + 3.0);
    let b = compare_row(&[1.0f32, 0.0, 0.0, 0.0], &[0.0f32, 1.0, 0.0, 0.0], 5);
    assert!(!b.top1_agrees);
    assert!(b.ref_top1_in_our_top_k);
    let kl_b = b.kl.expect("a finite row has a KL");
    assert!(
        (kl_b - want_kl_b).abs() < 1e-12,
        "KL {kl_b} against the hand value {want_kl_b}"
    );

    let (e2, e3) = (e * e, e * e * e);
    let want_kl_c = (3.0 * e3 - 11.0) / (e3 + 5.0) - (e3 + 5.0).ln() + (e3 + 4.0 * e2 + 1.0).ln();
    let c = compare_row(
        &[0.0f32, 0.0, 0.0, 0.0, 3.0, 0.0],
        &[3.0f32, 2.0, 2.0, 2.0, 0.0, 2.0],
        5,
    );
    assert!(!c.top1_agrees);
    assert!(!c.ref_top1_in_our_top_k, "id 4 is sixth in our top-5");
    let kl_c = c.kl.expect("a finite row has a KL");
    assert!(
        (kl_c - want_kl_c).abs() < 1e-9,
        "KL {kl_c} against the hand value {want_kl_c}"
    );

    assert_eq!(
        top_k_ids(&[3.0f32, 2.0, 2.0, 2.0, 0.0, 2.0], 5),
        vec![0, 1, 2, 3, 5]
    );
    assert_eq!(argmax(&[0.0f32, 0.0, 0.0, 0.0, 3.0, 0.0]), 4);

    let n = compare_row(&[f32::NAN, 0.0, 0.0, 0.0], &[0.0f32, 1.0, 0.0, 0.0], 5);
    assert!(n.nonfinite);
    assert!(!n.top1_agrees);
    assert!(!n.ref_top1_in_our_top_k);
    assert!(n.kl.is_none());
    assert_eq!(n.nonfinite_logits, 1);
    let inf = compare_row(&[0.0f32, 1.0, 0.0, 0.0], &[f32::INFINITY, 0.0, 0.0, 0.0], 5);
    assert!(inf.nonfinite && inf.kl.is_none() && inf.nonfinite_logits == 1);

    let mut agg = Aggregator::new(5);
    agg.begin_prompt("hand");
    let r0 = agg.add_row(&a_ref, &a_ours);
    let r1 = agg.add_row(&[1.0f32, 0.0, 0.0, 0.0], &[0.0f32, 1.0, 0.0, 0.0]);
    agg.end_prompt();
    assert!(r0.top1_agrees && !r1.top1_agrees);
    let t = agg.totals();
    assert_eq!(
        (
            t.positions,
            t.top1_agree,
            t.top1_in_top_k,
            t.nonfinite,
            t.nonfinite_logits,
            t.kl_positions
        ),
        (2, 1, 2, 0, 0, 2)
    );
    assert!((t.kl_sum - want_kl_b).abs() < 1e-12);
    assert!((t.top1_share() - 0.5).abs() < 1e-15);
    assert!((t.mean_kl() - want_kl_b / 2.0).abs() < 1e-15);
    assert_eq!(agg.first_position_totals().positions, 1);
    assert_eq!(agg.first_position_totals().top1_in_top_k, 1);
    assert_eq!(agg.decode_totals().positions, 1);
    assert_eq!(agg.decode_totals().top1_agree, 0);
    assert_eq!(
        agg.prompts(),
        &[PromptVerdict {
            name: "hand".to_owned(),
            counters: agg.totals().clone(),
            first_position_in_top_k: Some(true),
        }]
    );

    assert_eq!(
        AGREE_BARS,
        Bars {
            top1_overall: 0.96,
            top1_prompt: 0.92,
            kld_overall: 0.020,
            kld_prompt: 0.045,
            top_k_overall: 0.99,
            top_k_prompt: 0.97,
        }
    );
}

#[test]
fn rms_and_relative_rms_match_hand_values() {
    assert!((rms(&[1.0f32, -1.0, 1.0, -1.0]) - 1.0).abs() < 1e-12);
    assert!((rms(&[3.0f32]) - 3.0).abs() < 1e-12);
    let reference = [1.0f32, -2.0, 0.5];
    assert_eq!(relative_rms(&reference, &reference).unwrap(), 0.0);
    let doubled = [2.0f32, -4.0, 1.0];
    let rel = relative_rms(&doubled, &reference).unwrap();
    assert!((rel - 1.0).abs() < 1e-12, "relative RMS {rel}");
    assert_eq!(
        relative_rms(&[1.0f32, 0.0], &[0.0f32, 0.0]).unwrap(),
        f64::INFINITY
    );
    assert_eq!(relative_rms(&[0.0f32, 0.0], &[0.0f32, 0.0]).unwrap(), 0.0);
    assert!(relative_rms(&[1.0f32], &[]).is_err(), "shape mismatch");
}

#[test]
fn bf16_steps_are_counted_at_row_scale() {
    let reference = [0x42c8u16, 0x42c8, 0x42c8, 0x3f80];
    let ours = [0x42c8u16, 0x42c8, 0x42c8, 0x3f7f];
    assert_eq!(bf16_bits_to_f32(0x42c8), 100.0);
    assert_eq!(bf16_bits_to_f32(0x3f80), 1.0);
    assert_eq!(bf16_bits_to_f32(0x3f7f), 0.996_093_75);
    let c1 = bf16_steps_at_row_scale(&ours, &reference, 4).unwrap();
    assert_eq!(c1.max_own_steps, 1);
    assert!((c1.max_steps - 0.007_812_5).abs() < 1e-12);
    assert_eq!(c1.differing, 1);
    assert_eq!(c1.within_2, 4);
    assert_eq!(c1.elements, 4);
    assert!((c1.within_2_share() - 1.0).abs() < 1e-15);

    let reference = [0x4300u16, 0x4300, 0x4300, 0x4300];
    let ours = [0x4301u16, 0x4300, 0x4300, 0x4300];
    let c2 = bf16_steps_at_row_scale(&ours, &reference, 4).unwrap();
    assert_eq!(c2.max_own_steps, 1);
    assert!((c2.max_steps - 1.0).abs() < 1e-9);
    assert_eq!(c2.within_2, 4);

    let rows = 1024usize;
    let reference: Vec<u16> = std::iter::once(0x4090u16)
        .chain(std::iter::repeat_n(0x4080u16, rows - 1))
        .collect();
    let ours: Vec<u16> = vec![0x4080u16; rows];
    let c3 = bf16_steps_at_row_scale(&ours, &reference, rows).unwrap();
    assert_eq!(c3.max_own_steps, 16);
    assert!((c3.max_steps - 16.0).abs() < 1e-6);
    assert_eq!(c3.differing, 1);
    assert_eq!(c3.within_2, 1023);
    assert!(c3.within_2_pct() >= 99.9);

    let zero = bf16_steps_at_row_scale(&[0u16; 4], &[0u16; 4], 4).unwrap();
    assert_eq!(
        zero,
        StepCensus {
            elements: 4,
            max_steps: 0.0,
            max_own_steps: 0,
            differing: 0,
            within_2: 4,
        }
    );
    let signed_zero = bf16_steps_at_row_scale(&[0x8000u16], &[0x0000u16], 1).unwrap();
    assert_eq!(signed_zero.differing, 1);
    assert_eq!(signed_zero.max_steps, 0.0);
    assert_eq!(signed_zero.max_own_steps, 0);

    assert!(bf16_steps_at_row_scale(&[0u16; 3], &[0u16; 4], 4).is_err());
    assert!(bf16_steps_at_row_scale(&[0u16; 4], &[0u16; 4], 0).is_err());
    assert!(bf16_steps_at_row_scale(&[0u16; 5], &[0u16; 5], 4).is_err());
}

#[test]
fn row_verdict_is_plain_data() {
    let v = RowVerdict {
        top1_agrees: true,
        ref_top1_in_our_top_k: false,
        kl: Some(0.5),
        nonfinite: false,
        nonfinite_logits: 0,
    };
    assert!(v.top1_agrees && v.kl == Some(0.5));
}

#[test]
fn kl_stays_finite_when_tail_logits_underflow_exp() {
    let reference = [0.0f32, -700.0];
    let ours = [0.0f32, -800.0];
    let v = compare_row(&reference, &ours, 2);
    assert!(v.top1_agrees);
    assert!(!v.nonfinite);
    let kl = v.kl.expect("finite KL");
    assert!(kl.is_finite() && (0.0..1e-100).contains(&kl), "got kl={kl}");
}
