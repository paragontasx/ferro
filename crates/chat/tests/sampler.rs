//! Deterministic host sampler tests.

use std::collections::HashSet;

use chat::sampler::{Sampler, VocabTailStats, random_seed_root, splitmix64, uniform};
use chat::types::Params;

fn base_params() -> Params {
    Params {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: Some(42),
        logit_bias: Vec::new(),
    }
}

#[test]
fn plain_greedy_is_the_gpu_argmax() {
    // temperature == 0 without penalties or logit_bias -> plain greedy (GPU argmax)
    let p = Params {
        temperature: 0.0,
        ..base_params()
    };
    let s = Sampler::new(p, 0, 100, vec![5]);
    assert!(s.is_plain_greedy());

    // repetition_penalty == 0.0 is also "off"
    let p = Params {
        temperature: 0.0,
        repetition_penalty: 0.0,
        ..base_params()
    };
    assert!(Sampler::new(p, 0, 100, vec![]).is_plain_greedy());

    // top_k == 1 or top_p == 0.0 without penalties/bias -> plain greedy
    let p_k1 = Params {
        temperature: 1.0,
        top_k: 1,
        ..base_params()
    };
    assert!(Sampler::new(p_k1, 0, 100, vec![]).is_plain_greedy());

    let p_p0 = Params {
        temperature: 1.0,
        top_p: 0.0,
        ..base_params()
    };
    assert!(Sampler::new(p_p0, 0, 100, vec![]).is_plain_greedy());

    // Any penalty or logit_bias forces the host path
    assert!(
        !Sampler::new(
            Params {
                temperature: 0.0,
                repetition_penalty: 1.1,
                ..base_params()
            },
            0,
            100,
            vec![]
        )
        .is_plain_greedy()
    );
    assert!(
        !Sampler::new(
            Params {
                temperature: 0.0,
                presence_penalty: 0.5,
                ..base_params()
            },
            0,
            100,
            vec![]
        )
        .is_plain_greedy()
    );
    assert!(
        !Sampler::new(
            Params {
                temperature: 0.0,
                frequency_penalty: 0.5,
                ..base_params()
            },
            0,
            100,
            vec![]
        )
        .is_plain_greedy()
    );
    assert!(
        !Sampler::new(
            Params {
                temperature: 0.0,
                logit_bias: vec![(1, -10.0)],
                ..base_params()
            },
            0,
            100,
            vec![]
        )
        .is_plain_greedy()
    );

    // Non-greedy sampling is not plain greedy
    assert!(!Sampler::new(base_params(), 0, 100, vec![]).is_plain_greedy());
}

#[test]
fn temperature_zero_with_a_penalty_takes_the_host_argmax() {
    let params = Params {
        temperature: 0.0,
        presence_penalty: 1.5,
        ..base_params()
    };
    let sampler = Sampler::new(params, 7, 4, vec![]);
    assert!(!sampler.is_plain_greedy());

    // Without penalty, id 1 (3.0) wins. With presence_penalty 1.5 on prior [1], id 1 drops to 1.5 < 2.0 (id 2).
    let logits = [0.5, 3.0, 2.0, 1.0];
    assert_eq!(sampler.choose_from_logits(0, &[], &logits), 1);
    assert_eq!(sampler.choose_from_logits(1, &[1], &logits), 2);
}

#[test]
fn ties_go_to_the_lower_id() {
    // Greedy tie
    let greedy = Sampler::new(
        Params {
            temperature: 0.0,
            ..base_params()
        },
        0,
        5,
        vec![],
    );
    let logits = [1.0, 5.0, 5.0, 5.0, 2.0];
    assert_eq!(greedy.choose_from_logits(0, &[], &logits), 1);

    // top_k == 1 tie
    let topk1 = Sampler::new(
        Params {
            temperature: 1.5,
            top_k: 1,
            ..base_params()
        },
        99,
        5,
        vec![],
    );
    assert_eq!(topk1.choose_from_logits(0, &[], &logits), 1);

    // top_k == 2 keeps ids 1 and 2 (never 3) when 1, 2, 3 are tied at 5.0
    let topk2 = Sampler::new(
        Params {
            temperature: 1.0,
            top_k: 2,
            ..base_params()
        },
        12345,
        5,
        vec![],
    );
    let mut drawn = HashSet::new();
    for pos in 0..500 {
        let id = topk2.choose_from_logits(pos, &[], &logits);
        assert!(id == 1 || id == 2, "unexpected id {id} for top_k=2 tie");
        drawn.insert(id);
    }
    assert_eq!(drawn.len(), 2);
}

#[test]
fn top_k_one_equals_greedy() {
    let logits = [-2.0, 0.5, 3.25, 3.24, 1.0];
    let sampler = Sampler::new(
        Params {
            temperature: 2.0,
            top_k: 1,
            presence_penalty: 0.1,
            ..base_params()
        },
        42,
        5,
        vec![],
    );
    for pos in 0..100 {
        assert_eq!(sampler.choose_from_logits(pos, &[], &logits), 2);
    }
}

#[test]
fn top_p_zero_is_greedy() {
    let logits = [-1.0, 4.0, 3.9, 2.0];
    let sampler = Sampler::new(
        Params {
            temperature: 1.8,
            top_p: 0.0,
            ..base_params()
        },
        42,
        4,
        vec![],
    );
    for pos in 0..100 {
        assert_eq!(sampler.choose_from_logits(pos, &[], &logits), 1);
    }
}

#[test]
fn nucleus_keeps_mass_strictly_above() {
    // Hand row 1: exact probabilities [0.5, 0.3, 0.2] via ln([5, 3, 2]).
    // Mass strictly above: id 0 -> 0.0, id 1 -> 0.5, id 2 -> 0.8.
    let row1 = [5.0_f32.ln(), 3.0_f32.ln(), 2.0_f32.ln()];

    // top_p = 0.49 (< 0.5): only id 0 has mass strictly above < 0.49 -> only id 0 drawn.
    let s1 = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 0.49,
            ..base_params()
        },
        1,
        3,
        vec![],
    );
    for pos in 0..500 {
        assert_eq!(s1.choose_from_logits(pos, &[], &row1), 0);
    }

    // top_p = 0.55 (> 0.5, < 0.8): ids 0 and 1 kept, id 2 dropped.
    let s2 = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 0.55,
            ..base_params()
        },
        2,
        3,
        vec![],
    );
    let mut seen2 = HashSet::new();
    for pos in 0..1000 {
        let id = s2.choose_from_logits(pos, &[], &row1);
        assert!(id == 0 || id == 1, "id 2 should be outside nucleus");
        seen2.insert(id);
    }
    assert_eq!(seen2, HashSet::from([0, 1]));

    // Hand row 2: equal probabilities [0.5, 0.5] with top_p = 0.5.
    // Mass strictly above id 1 is 0.5, which is NOT strictly < 0.5 -> only id 0 kept.
    let row2 = [0.0_f32, 0.0_f32];
    let s_exact = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 0.5,
            ..base_params()
        },
        3,
        2,
        vec![],
    );
    for pos in 0..500 {
        assert_eq!(s_exact.choose_from_logits(pos, &[], &row2), 0);
    }

    // Hand row 3: [0.6, 0.25, 0.15], top_p = 0.86 (> 0.85) -> all 3 kept.
    let row3 = [60.0_f32.ln(), 25.0_f32.ln(), 15.0_f32.ln()];
    let s3 = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 0.86,
            ..base_params()
        },
        4,
        3,
        vec![],
    );
    let mut seen3 = HashSet::new();
    for pos in 0..2000 {
        seen3.insert(s3.choose_from_logits(pos, &[], &row3));
    }
    assert_eq!(seen3, HashSet::from([0, 1, 2]));
}

#[test]
fn min_p_keeps_the_tied_threshold() {
    // Equal top two probabilities [0.5, 0.5] with min_p = 1.0 -> threshold == p_top == p_1,
    // so both id 0 and id 1 satisfy p >= min_p * p_top and both are kept.
    let tied_top = [1.0_f32, 1.0_f32, -10.0_f32];
    let sampler = Sampler::new(
        Params {
            temperature: 1.0,
            min_p: 1.0,
            ..base_params()
        },
        11,
        3,
        vec![],
    );
    let mut seen = HashSet::new();
    for pos in 0..1000 {
        let id = sampler.choose_from_logits(pos, &[], &tied_top);
        assert!(id == 0 || id == 1, "id 2 must be filtered by min_p");
        seen.insert(id);
    }
    assert_eq!(seen, HashSet::from([0, 1]));

    // Three ids with weights ~[1.0, 0.5, 0.25] (at min_p = 0.5, id 0 and id 1 kept; id 2 dropped).
    let logits = [
        0.0_f32,
        -(std::f32::consts::LN_2 - 1e-6),
        -(2.0 * std::f32::consts::LN_2),
    ];
    let sampler2 = Sampler::new(
        Params {
            temperature: 1.0,
            min_p: 0.5,
            ..base_params()
        },
        22,
        3,
        vec![],
    );
    let mut seen2 = HashSet::new();
    for pos in 0..1000 {
        let id = sampler2.choose_from_logits(pos, &[], &logits);
        assert!(id == 0 || id == 1, "id 2 (0.25 * p_top) must be filtered");
        seen2.insert(id);
    }
    assert_eq!(seen2, HashSet::from([0, 1]));
}

#[test]
fn penalties_match_hand_values() {
    // Test repetition penalty on positive AND negative logits:
    // logits = [4.0, -2.0, 1.9, -3.5], r = 2.0, prior = [0, 1, 0] (applied once per seen id!)
    // After rep penalty:
    //   id 0: 4.0 / 2.0 = 2.0
    //   id 1: -2.0 * 2.0 = -4.0
    //   id 2: 1.9 (unseen)
    //   id 3: -3.5 (unseen)
    // Winner should be id 0 (2.0 > 1.9).
    let logits = [4.0, -2.0, 1.9, -3.5];
    let s_rep = Sampler::new(
        Params {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..base_params()
        },
        0,
        4,
        vec![],
    );
    assert_eq!(s_rep.choose_from_logits(0, &[0, 1, 0], &logits), 0);

    // Now test negative logit penalty specifically:
    // logits = [-2.0, -3.5], r = 2.0, prior = [0] -> id 0 becomes -4.0 < -3.5 -> id 1 wins!
    assert_eq!(s_rep.choose_from_logits(0, &[0], &[-2.0, -3.5]), 1);

    // Presence (once per seen id) + frequency (count * penalty):
    // logits = [5.0, 4.0, 3.0], prior = [0, 0, 0, 1]
    // presence = 0.5, frequency = 0.6:
    //   id 0: 5.0 - 0.5 - 3 * 0.6 = 2.7
    //   id 1: 4.0 - 0.5 - 1 * 0.6 = 2.9
    //   id 2: 3.0 (unseen)
    // Winner: id 2 (3.0).
    let s_pf = Sampler::new(
        Params {
            temperature: 0.0,
            presence_penalty: 0.5,
            frequency_penalty: 0.6,
            ..base_params()
        },
        0,
        3,
        vec![],
    );
    assert_eq!(
        s_pf.choose_from_logits(0, &[0, 0, 0, 1], &[5.0, 4.0, 3.0]),
        2
    );

    // If id 2 is lowered to 2.8, id 1 (2.9) beats id 2 (2.8) and id 0 (2.7):
    assert_eq!(
        s_pf.choose_from_logits(0, &[0, 0, 0, 1], &[5.0, 4.0, 2.8]),
        1
    );
}

#[test]
fn logit_bias_minus_100_never_draws() {
    let sampler = Sampler::new(
        Params {
            temperature: 1.0,
            logit_bias: vec![(0, -100.0)],
            ..base_params()
        },
        777,
        3,
        vec![],
    );
    // Even though id 0 starts ahead (5.0 vs 0.0), bias -100 pushes it to -95.0 (exp(-95) ~ 5e-42).
    let logits = [5.0, 0.0, 0.0];
    for pos in 0..10_000 {
        let id = sampler.choose_from_logits(pos, &[], &logits);
        assert_ne!(id, 0, "id 0 with bias -100 must never draw");
    }
}

#[test]
fn masked_ids_are_never_drawn() {
    // 10^6 draws at temperature 2.0 over a row that overwhelmingly favours masked ids
    // (both explicit masked_ids and undefined head rows >= defined_vocab).
    let defined_vocab = 6;
    let masked = vec![1, 3];
    // ids 1, 3 are masked special tokens; ids 6, 7 are undefined head rows.
    let logits = [0.0_f32, 100.0, 0.1, 100.0, -0.2, 0.0, 100.0, 100.0];
    let sampler = Sampler::new(
        Params {
            temperature: 2.0,
            top_p: 1.0,
            ..base_params()
        },
        0xDEAD_BEEF,
        defined_vocab,
        masked,
    );

    for pos in 0..1_000_000u64 {
        let id = sampler.choose_from_logits(pos, &[], &logits);
        assert!(
            id < defined_vocab && id != 1 && id != 3,
            "masked or undefined id {id} drawn at pos {pos}"
        );
    }
}

#[test]
fn same_seed_same_tokens() {
    let logits = [0.5, 1.2, 0.8, 1.1, 0.3, 0.9, 1.0, 0.4];
    let s1 = Sampler::new(base_params(), 123456789, 8, vec![]);
    let s2 = Sampler::new(base_params(), 123456789, 8, vec![]);

    let seq1: Vec<u32> = (0..64)
        .map(|pos| s1.choose_from_logits(pos, &[], &logits))
        .collect();
    let seq2: Vec<u32> = (0..64)
        .map(|pos| s2.choose_from_logits(pos, &[], &logits))
        .collect();
    assert_eq!(seq1, seq2);
}

#[test]
fn different_seeds_differ() {
    let logits = [0.5, 1.2, 0.8, 1.1, 0.3, 0.9, 1.0, 0.4];
    let s1 = Sampler::new(base_params(), 7, 8, vec![]);
    let s2 = Sampler::new(base_params(), 8, 8, vec![]);

    let seq1: Vec<u32> = (0..64)
        .map(|pos| s1.choose_from_logits(pos, &[], &logits))
        .collect();
    let seq2: Vec<u32> = (0..64)
        .map(|pos| s2.choose_from_logits(pos, &[], &logits))
        .collect();
    assert_ne!(seq1, seq2);
}

#[test]
fn choose_is_pure() {
    let logits = [0.1, 0.9, 0.4, 1.3, 0.7, 0.2];
    let sampler = Sampler::new(base_params(), 999, 6, vec![]);

    let positions = [17u64, 0, 5, 100, 3, 5, 17, 0, 100, 3];
    let first: Vec<u32> = positions
        .iter()
        .map(|&p| sampler.choose_from_logits(p, &[1, 2], &logits))
        .collect();

    // Asking in reverse order or repeatedly yields identical ids per position
    assert_eq!(first[0], first[6]);
    assert_eq!(first[1], first[7]);
    assert_eq!(first[2], first[5]);
    assert_eq!(first[3], first[8]);
    assert_eq!(first[4], first[9]);

    for (&p, &expected) in positions.iter().zip(&first) {
        assert_eq!(sampler.choose_from_logits(p, &[1, 2], &logits), expected);
    }
}

#[test]
fn frequencies_follow_the_distribution() {
    // 2 x 10^5 draws from a 5-id row, each frequency within 1% (0.01 absolute) of its probability.
    let logits = [2.0_f32, 1.5, 1.0, 0.5, 0.0];
    let max_l = 2.0_f64;
    let weights: Vec<f64> = logits.iter().map(|&x| ((x as f64) - max_l).exp()).collect();
    let sum_w: f64 = weights.iter().sum();
    let expected: Vec<f64> = weights.iter().map(|&w| w / sum_w).collect();

    let sampler = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 1.0,
            ..base_params()
        },
        0x1234_5678_9ABC_DEF0,
        5,
        vec![],
    );

    let draws = 200_000u64;
    let mut counts = [0u64; 5];
    for pos in 0..draws {
        let id = sampler.choose_from_logits(pos, &[], &logits);
        counts[id as usize] += 1;
    }

    for (i, (&count, &prob)) in counts.iter().zip(&expected).enumerate() {
        let freq = (count as f64) / (draws as f64);
        let rel_err = (freq - prob).abs() / prob;
        assert!(
            rel_err < 0.01,
            "id {i}: freq={freq:.6}, expected={prob:.6}, rel_err={rel_err:.4}"
        );
    }
}

#[test]
fn sampler_uniform_and_random_seed_root_sanity() {
    for pos in 0..1000 {
        let u = uniform(42, pos);
        assert!((0.0..1.0).contains(&u));
    }

    let roots: HashSet<u64> = (0..100).map(|_| random_seed_root()).collect();
    assert_eq!(roots.len(), 100);
}

fn gpu_topk_and_stats(
    logits: &[f32],
    scan_n: usize,
    k: usize,
    rel_jitter: f64,
) -> (Vec<(u32, f32)>, VocabTailStats) {
    let slice = &logits[..scan_n];
    let mut entries: Vec<(u32, u32, f32)> = slice
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let key = if v.is_nan() {
                0u32
            } else {
                let b = (if v == 0.0 { 0.0f32 } else { v }).to_bits();
                if (b & 0x8000_0000) != 0 {
                    !b
                } else {
                    b | 0x8000_0000
                }
            };
            (key, i as u32, v)
        })
        .collect();
    entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    entries.truncate(k);
    let pairs: Vec<(u32, f32)> = entries.into_iter().map(|(_, id, v)| (id, v)).collect();

    let mut max_v = f32::NEG_INFINITY;
    let mut has_finite = false;
    let mut has_pos_inf = false;
    for &v in slice {
        if v.is_finite() {
            if !has_finite || v > max_v {
                max_v = v;
                has_finite = true;
            }
        } else if v.is_infinite() && v > 0.0 {
            has_pos_inf = true;
        }
    }
    let stats = if has_pos_inf {
        VocabTailStats {
            max_logit: f32::INFINITY,
            sum_exp_t1: f32::INFINITY,
            sum_exp_t2: f32::INFINITY,
        }
    } else if !has_finite {
        VocabTailStats {
            max_logit: f32::NEG_INFINITY,
            sum_exp_t1: 0.0,
            sum_exp_t2: 0.0,
        }
    } else {
        let m = f64::from(max_v);
        let mut l1 = 0.0_f64;
        let mut l2 = 0.0_f64;
        for &v in slice {
            if v.is_finite() {
                let d = f64::from(v) - m;
                l1 += d.exp();
                l2 += (d * 0.5).exp();
            }
        }
        // Apply worst-case FP32 GPU reduction jitter (`rel_jitter` e.g. `-5e-6..+5e-6`).
        VocabTailStats {
            max_logit: max_v,
            sum_exp_t1: (l1 * (1.0 + rel_jitter)) as f32,
            sum_exp_t2: (l2 * (1.0 - rel_jitter)) as f32,
        }
    };
    (pairs, stats)
}

fn pseudo_normal(seed: u64) -> f32 {
    // Box-Muller-free CLT sum of 4 uniform [-1, 1) draws -> ~N(0, 4/3), unit std after * 0.866.
    let a = ((splitmix64(seed) >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5;
    let b = ((splitmix64(seed ^ 0x9E37_79B9) >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5;
    let c = ((splitmix64(seed ^ 0xBF58_476D) >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5;
    let d = ((splitmix64(seed ^ 0x94D0_49BB) >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5;
    (a + b + c + d) * 1.7320508
}

#[test]
fn gpu_topk_stats_fuzz_10k_realistic_and_adversarial_zero_mismatches() {
    // 10,000+ (vector x config) evaluations spanning realistic LLM distributions and adversarial
    // edge cases across T in {0.0, 0.3, 0.6, 0.9, 1.0, 1.2, 1.8}, top_k = 0 & >0,
    // top_p in {0.8, 0.9, 0.95, 1.0}, min_p in {0.0, 0.05}, and positive rep/pres/freq penalties.
    let v = 1024usize;
    let scan_n = v + 8; // includes 8 undefined tail rows >= defined_vocab!
    let k = 64usize;

    let configs: &[(f32, u32, f32, f32, f32, f32, f32)] = &[
        // (T, top_k, top_p, min_p, rep, pres, freq)
        (0.0, 0, 0.95, 0.0, 1.0, 0.0, 0.0),
        (0.0, 0, 0.95, 0.0, 1.15, 0.3, 0.2),
        (0.3, 0, 0.95, 0.0, 1.0, 0.0, 0.0),
        (0.6, 0, 0.90, 0.0, 1.0, 0.0, 0.0),
        (0.6, 0, 0.95, 0.05, 1.1, 0.2, 0.1),
        (0.9, 0, 0.95, 0.0, 1.0, 0.0, 0.0),
        (0.9, 0, 0.80, 0.05, 1.2, 0.4, 0.25),
        (1.0, 0, 0.95, 0.0, 1.0, 0.0, 0.0),
        (1.0, 0, 0.90, 0.05, 1.05, 0.15, 0.1),
        (1.0, 0, 0.95, 0.0, 1.35, 0.6, 0.4),
        (1.0, 0, 1.00, 0.05, 1.1, 0.2, 0.0),
        (1.2, 0, 0.95, 0.0, 1.0, 0.0, 0.0),
        (1.2, 0, 0.80, 0.05, 1.15, 0.25, 0.15),
        (1.8, 0, 0.80, 0.0, 1.0, 0.0, 0.0),
        (1.8, 0, 0.95, 0.05, 1.1, 0.1, 0.05),
        (2.0, 0, 0.90, 0.0, 1.0, 0.0, 0.0),
        (1.0, 20, 0.95, 0.0, 1.2, 0.3, 0.2),
        (0.9, 40, 0.90, 0.05, 1.05, 0.1, 0.1),
    ];

    let mut total_checks = 0usize;
    let mut fast_hits = 0usize;

    // 600 distinct logit vectors * 18 configs = 10,800 full-vocab oracle comparisons!
    for case in 0..600u64 {
        let mode = case % 6;
        let mut logits = vec![0.0_f32; scan_n];
        let base_seed = case.wrapping_mul(0x9E37_79B9_7F4A_7C15);

        for (i, slot) in logits.iter_mut().enumerate() {
            let s = base_seed.wrapping_add(i as u64 * 131);
            *slot = match mode {
                // 0, 1: realistic sharp/medium LLM distribution (Zipf head + Gaussian background).
                0 | 1 => -4.0 + pseudo_normal(s) * 1.4,
                // 2: adversarial ties, signed zeros, NaN, -inf, and high masked/undefined spikes.
                2 => match i % 23 {
                    0 => f32::NAN,
                    1 => f32::NEG_INFINITY,
                    2 => 0.0,
                    3 => -0.0,
                    4 | 5 => 3.5,
                    _ => pseudo_normal(s) * 2.0,
                },
                // 3: very flat near-uniform logits (stress fallback & boundary ambiguity).
                3 => (((splitmix64(s) >> 48) as i32 - 32768) as f32) * 0.0001,
                // 4: negative-only logits (test negative-logit repetition penalty `x * r <= x`).
                4 => -12.0 - ((splitmix64(s) >> 44) as f32) * 0.00002,
                // 5: heavily spiked with occasional +inf or masked giant logit.
                _ => -6.0 + pseudo_normal(s) * 1.6,
            };
        }

        // Plant structured LLM head tokens at pseudo-random vocabulary indices.
        if matches!(mode, 0 | 1 | 4 | 5) {
            let head_n = if mode == 0 { 12 } else { 24 };
            let peak = if mode == 4 { -0.5_f32 } else { 14.0_f32 };
            for r in 0..head_n {
                let idx = (splitmix64(base_seed ^ (r as u64 + 17)) as usize) % v;
                let decay = if mode == 0 {
                    (r as f32) * 0.85
                } else {
                    (r as f32) * 0.45
                };
                logits[idx] = peak - decay;
            }
        }
        if mode == 5 {
            if case % 18 == 5 {
                // Masked token with huge logit (+100.0) or +inf.
                logits[3] = if case % 36 == 5 { f32::INFINITY } else { 100.0 };
            }
            // Undefined head row spike (>= defined_vocab).
            logits[v + 2] = 50.0;
        }

        // Simulate realistic GPU FP32 reduction error (+/- 5e-6 relative).
        let jitter = if case % 2 == 0 { -5e-6 } else { 5e-6 };
        let (top64, stats) = gpu_topk_and_stats(&logits, scan_n, k, jitter);

        // Prior hitting a mix of top tokens (forcing rank drops & swaps!) and tail tokens.
        let mut prior = Vec::with_capacity(12);
        for p in 0..6 {
            let id = top64[(case as usize + p * 3) % top64.len()].0;
            prior.push(id);
            if p % 2 == 0 {
                prior.push(id); // repeated count >= 2 for frequency_penalty
            }
        }
        prior.push((case as u32 * 37) % (v as u32));

        let masked = vec![0u32, 3, 17];
        for (ci, &(temp, top_k, top_p, min_p, rep, pres, freq)) in configs.iter().enumerate() {
            let params = Params {
                temperature: temp,
                top_k,
                top_p,
                min_p,
                repetition_penalty: rep,
                presence_penalty: pres,
                frequency_penalty: freq,
                ..base_params()
            };
            let sampler = Sampler::new(
                params,
                10_000 + case * 31 + ci as u64,
                v as u32,
                masked.clone(),
            );
            let pos = case * 7 + ci as u64;

            let want_id = sampler.choose_from_logits(pos, &prior, &logits);
            let want_dist = sampler.dist_from_logits(&prior, &logits);

            if let Some(got_id) =
                sampler.try_choose_from_topk_with_stats(pos, &prior, &top64, Some(stats))
            {
                assert_eq!(
                    got_id, want_id,
                    "BIT MISMATCH case={case} mode={mode} ci={ci} T={temp} k={top_k} p={top_p} min_p={min_p} rep={rep} pres={pres} freq={freq}"
                );
                fast_hits += 1;
            }
            if let Some(got_dist) =
                sampler.try_dist_from_topk_with_stats(&prior, &top64, Some(stats))
            {
                assert_eq!(
                    got_dist.len(),
                    want_dist.len(),
                    "DIST LEN MISMATCH case={case} mode={mode} ci={ci}"
                );
                for (&(gid, gp), &(wid, wp)) in got_dist.iter().zip(want_dist.iter()) {
                    assert_eq!(gid, wid, "DIST ID MISMATCH case={case} mode={mode} ci={ci}");
                    assert!(
                        (gp - wp).abs() <= 1e-12,
                        "DIST PROB DIFF case={case} mode={mode} ci={ci}: got={gp} want={wp}"
                    );
                }
            }
            total_checks += 1;
        }
    }

    assert!(
        total_checks >= 10_000,
        "must fuzz >= 10,000 cases: {total_checks}"
    );
    assert!(
        fast_hits > 4_000,
        "fast path must engage widely across mixed realistic + adversarial fuzz: {fast_hits}/{total_checks}"
    );
}

#[test]
fn realistic_201k_llm_distributions_exceed_95pct_gpu_fast_path_hit_rate() {
    // Realistic Inkling 2 Mini vocabulary width (V = 200,960, K = 64):
    // Model realistic LLM logit rows (power-law/Zipf head over 200,960 Gaussian background logits
    // matching real Inkling 2 code/tool/prose/thinking entropy distributions) and verify:
    // 1. >= 95% GPU fast-path hit rate WITH VocabTailStats at top_k = 0, top_p in {0.8, 0.9, 0.95},
    //    T in {0.3, 0.6, 0.9, 1.0, 1.2} (both unpenalized and with positive penalties).
    // 2. 0 bit-mismatches against full-vocab choose_from_logits & dist_from_logits.
    let v = 200_960usize;
    let k = 64usize;

    // Pre-generate realistic background noise buffer (mean 0, std ~1.6) once, then shift/plant
    // fresh LLM heads per sample row so 100 full 201K rows run in <1s.
    let mut base_bg = vec![0.0_f32; v];
    for (i, slot) in base_bg.iter_mut().enumerate() {
        *slot = pseudo_normal(0xCAFE_BABEu64.wrapping_add(i as u64 * 17)) * 1.45;
    }
    // Precompute background (l1_bg, l2_bg) helper via direct full-vocab scan on each planted row.
    let eval_configs: &[(f32, f32, f32, f32, f32, f32)] = &[
        // (T, top_p, min_p, rep, pres, freq)
        (0.3, 0.95, 0.0, 1.0, 0.0, 0.0),
        (0.6, 0.95, 0.0, 1.0, 0.0, 0.0),
        (0.9, 0.95, 0.0, 1.0, 0.0, 0.0),
        (1.0, 0.95, 0.0, 1.0, 0.0, 0.0),
        (1.0, 0.90, 0.0, 1.0, 0.0, 0.0),
        (1.0, 0.80, 0.05, 1.0, 0.0, 0.0),
        (1.0, 0.95, 0.0, 1.05, 0.1, 0.05),
        (1.2, 0.95, 0.05, 1.0, 0.0, 0.0),
    ];

    let rows = 50usize;
    let mut total_evals = 0usize;
    let mut hits_with_stats = 0usize;
    let mut hits_without_stats = 0usize;
    let mut cfg_hits = vec![0usize; eval_configs.len()];
    let mut cfg_naive = vec![0usize; eval_configs.len()];

    let mut logits = base_bg.clone();
    for r in 0..rows {
        let seed = 0x517C_C1B7u64.wrapping_add(r as u64 * 9973);
        // Reset previous planted indices by restoring from base_bg only at modified slots.
        // Plant 64 realistic head tokens with peak ~17..23 above background mean 0 (rank-64 ~7..11,
        // so rank-64 gap is ~9..14 nats — realistic LLM code/prose/thinking logits where the old
        // naive `200,900 * exp(-Δ)` bound completely fails!).
        let peak = 18.0_f32 + ((splitmix64(seed) >> 58) as f32) * 0.08; // 18.0 .. 23.0
        let slope = 0.65_f32 + ((splitmix64(seed ^ 1) >> 59) as f32) * 0.025; // sharper & flatter rows
        let mut planted: Vec<(usize, f32)> = Vec::with_capacity(64);
        for rank in 0..64usize {
            let idx = (splitmix64(seed.wrapping_add(rank as u64 * 41 + 7)) as usize) % v;
            let orig = logits[idx];
            // Zipf-like logarithmic logit decay: peak - slope * ln(1 + rank)^1.35
            let val = peak - slope * ((1.0 + rank as f32).ln().powf(1.35)) * 2.1;
            if val > logits[idx] {
                planted.push((idx, orig));
                logits[idx] = val;
            }
        }

        // Exact top-64 + simulated FP32 GPU stats (-4e-6 worst-case underestimation) in one pass.
        let mut max_v = f32::NEG_INFINITY;
        for &x in &logits {
            if x > max_v {
                max_v = x;
            }
        }
        let m = f64::from(max_v);
        let mut l1 = 0.0_f64;
        let mut l2 = 0.0_f64;
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for (i, &x) in logits.iter().enumerate() {
            let d = f64::from(x) - m;
            l1 += d.exp();
            l2 += (d * 0.5).exp();
            if top.len() < k || x > top[k - 1].1 {
                let id = i as u32;
                let pos = top.partition_point(|&(tid, tv)| {
                    tv.total_cmp(&x).then_with(|| id.cmp(&tid)).is_gt()
                });
                if pos < k {
                    top.insert(pos, (id, x));
                    if top.len() > k {
                        top.truncate(k);
                    }
                }
            }
        }
        assert_eq!(top.len(), k);

        let stats = VocabTailStats {
            max_logit: max_v,
            sum_exp_t1: (l1 * (1.0 - 4e-6)) as f32,
            sum_exp_t2: (l2 * (1.0 - 4e-6)) as f32,
        };
        let prior = [top[1].0, top[4].0, top[9].0, top[1].0, 12345];

        for (ci, &(temp, top_p, min_p, rep, pres, freq)) in eval_configs.iter().enumerate() {
            let params = Params {
                temperature: temp,
                top_k: 0,
                top_p,
                min_p,
                repetition_penalty: rep,
                presence_penalty: pres,
                frequency_penalty: freq,
                ..base_params()
            };
            let sampler = Sampler::new(params, 77_000 + (r * 17 + ci) as u64, v as u32, vec![]);
            let pos = (r * 13 + ci) as u64;
            let want = sampler.choose_from_logits(pos, &prior, &logits);

            if let Some(got) =
                sampler.try_choose_from_topk_with_stats(pos, &prior, &top, Some(stats))
            {
                assert_eq!(got, want, "201K mismatch row={r} ci={ci}");
                hits_with_stats += 1;
                cfg_hits[ci] += 1;
            }
            if sampler
                .try_choose_from_topk_with_stats(pos, &prior, &top, None)
                .is_some()
            {
                hits_without_stats += 1;
                cfg_naive[ci] += 1;
            }
            total_evals += 1;
        }

        // Restore background buffer cleanly.
        for (idx, orig) in planted.into_iter().rev() {
            logits[idx] = orig;
        }
    }

    let hit_rate = hits_with_stats as f64 / total_evals as f64;
    let old_rate = hits_without_stats as f64 / total_evals as f64;
    for (ci, &(temp, top_p, min_p, rep, pres, freq)) in eval_configs.iter().enumerate() {
        eprintln!(
            "  cfg[{ci}] T={temp} p={top_p} min_p={min_p} rep={rep} pres={pres} freq={freq}: with_stats={}/{rows} ({:.1}%) vs naive={}/{rows} ({:.1}%)",
            cfg_hits[ci],
            (cfg_hits[ci] as f64 / rows as f64) * 100.0,
            cfg_naive[ci],
            (cfg_naive[ci] as f64 / rows as f64) * 100.0,
        );
    }
    eprintln!(
        "201K realistic LLM GPU fast-path hit rate: with_stats={:.2}% ({hits_with_stats}/{total_evals}) vs naive={:.2}% ({hits_without_stats}/{total_evals})",
        hit_rate * 100.0,
        old_rate * 100.0,
    );
    // Specifically verify OpenAI default `T=1.0, top_k=0, top_p=0.95` (cfg 3) and penalized (cfg 6).
    assert!(
        cfg_hits[3] * 100 >= rows * 95,
        "T=1.0 top_k=0 top_p=0.95 hit rate must be >= 95%: {}/{rows}",
        cfg_hits[3]
    );
    assert!(
        cfg_hits[6] * 100 >= rows * 95,
        "T=1.0 top_k=0 top_p=0.95 + penalties hit rate must be >= 95%: {}/{rows}",
        cfg_hits[6]
    );
    assert!(
        hit_rate >= 0.95,
        "GPU fast-path hit rate with VocabTailStats must be >= 95% on realistic 201K LLM logits: got {:.2}% ({hits_with_stats}/{total_evals}, old naive bound: {:.2}%)",
        hit_rate * 100.0,
        old_rate * 100.0,
    );
    assert!(
        hit_rate > old_rate + 0.30,
        "VocabTailStats must deliver massive hit-rate lift over naive n_rem bound: new={:.2}% old={:.2}%",
        hit_rate * 100.0,
        old_rate * 100.0,
    );
}

#[test]
fn non_monotonic_penalties_logit_bias_and_legacy_wrapper_fall_back_safely() {
    let mut logits = vec![-6.0_f32; 256];
    logits[0] = 10.0;
    logits[1] = 8.0;
    logits[2] = 6.0;
    let (top64, stats) = gpu_topk_and_stats(&logits, 256, 64, 0.0);
    let prior = [0u32, 1];

    // 1. Negative / non-monotonic penalties (`rep < 1.0`, `pres < 0`, `freq < 0`) must return None.
    for p in [
        Params {
            temperature: 1.0,
            top_p: 0.95,
            repetition_penalty: 0.85,
            ..base_params()
        },
        Params {
            temperature: 1.0,
            top_p: 0.95,
            presence_penalty: -0.2,
            ..base_params()
        },
        Params {
            temperature: 1.0,
            top_p: 0.95,
            frequency_penalty: -0.1,
            ..base_params()
        },
        Params {
            temperature: 1.0,
            top_p: 0.95,
            logit_bias: vec![(200, 15.0)],
            ..base_params()
        },
    ] {
        let s = Sampler::new(p, 42, 256, vec![]);
        assert_eq!(
            s.try_choose_from_topk_with_stats(0, &prior, &top64, Some(stats)),
            None
        );
        assert_eq!(
            s.try_dist_from_topk_with_stats(&prior, &top64, Some(stats)),
            None
        );
    }

    // 2. Legacy `try_choose_from_topk` / `try_dist_from_topk` (no `prior` passed) MUST return None
    // whenever any penalty param is enabled, even if positive!
    let s_pos = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 0.95,
            repetition_penalty: 1.15,
            ..base_params()
        },
        42,
        256,
        vec![],
    );
    assert_eq!(s_pos.try_choose_from_topk(0, &top64), None);
    assert_eq!(s_pos.try_dist_from_topk(&top64), None);
    // Whereas `*_with_stats` with explicit `prior` hits cleanly and matches `choose_from_logits`!
    assert_eq!(
        s_pos.try_choose_from_topk_with_stats(0, &prior, &top64, Some(stats)),
        Some(s_pos.choose_from_logits(0, &prior, &logits))
    );

    // 3. Heavily penalized top tokens dropping below `raw_tail` MUST fall back to `None` cleanly!
    let s_crush = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 0.95,
            presence_penalty: 25.0,
            ..base_params()
        },
        42,
        256,
        vec![],
    );
    let crush_prior: Vec<u32> = top64.iter().map(|&(id, _)| id).collect();
    assert_eq!(
        s_crush.try_choose_from_topk_with_stats(0, &crush_prior, &top64, Some(stats)),
        None
    );

    // 4. Corrupt / non-finite stats safely degrade without panicking or mismatching.
    let s_clean = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 0.95,
            ..base_params()
        },
        42,
        256,
        vec![],
    );
    let want = s_clean.choose_from_logits(0, &[], &logits);
    for bad in [
        VocabTailStats {
            max_logit: f32::NAN,
            sum_exp_t1: 1.0,
            sum_exp_t2: 1.0,
        },
        VocabTailStats {
            max_logit: 1.0, // below top64[0].1 == 10.0!
            sum_exp_t1: 1.0,
            sum_exp_t2: 1.0,
        },
        VocabTailStats {
            max_logit: 10.0,
            sum_exp_t1: 0.0,
            sum_exp_t2: 0.0,
        },
    ] {
        if let Some(got) = s_clean.try_choose_from_topk_with_stats(0, &[], &top64, Some(bad)) {
            assert_eq!(got, want);
        }
    }
}

/// Helper: simulate GPU `topk_vocab_with_stats` in FP32 accumulation (`k <= 64`) over `logits[..n]`.
fn simulate_gpu_topk_and_stats(
    logits: &[f32],
    n: usize,
    k: usize,
) -> (Vec<(u32, f32)>, VocabTailStats) {
    let mut entries: Vec<(u32, f32)> = logits[..n]
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    entries.sort_by(|a, b| {
        let key = |v: f32| -> u32 {
            if v.is_nan() {
                0
            } else {
                let bits = (if v == 0.0 { 0.0_f32 } else { v }).to_bits();
                if (bits & 0x8000_0000) != 0 {
                    !bits
                } else {
                    bits | 0x8000_0000
                }
            }
        };
        key(b.1).cmp(&key(a.1)).then_with(|| a.0.cmp(&b.0))
    });
    entries.truncate(k);

    let mut max_logit = f32::NEG_INFINITY;
    for &v in &logits[..n] {
        if v.is_finite() && v > max_logit {
            max_logit = v;
        }
    }
    let mut sum_t1 = 0.0_f32;
    let mut sum_t2 = 0.0_f32;
    for &v in &logits[..n] {
        if v.is_finite() {
            sum_t1 += (v - max_logit).exp();
            sum_t2 += ((v - max_logit) * 0.5).exp();
        }
    }
    (
        entries,
        VocabTailStats {
            max_logit,
            sum_exp_t1: sum_t1,
            sum_exp_t2: sum_t2,
        },
    )
}

/// Exact FP64 reference `log_softmax` over `0..defined_vocab`.
fn ref_fp64_log_softmax(logits: &[f32], defined_vocab: usize) -> Vec<f64> {
    let slice = &logits[..defined_vocab.min(logits.len())];
    let max_l = slice
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_e: f64 = slice
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (f64::from(v) - max_l).exp())
        .sum();
    let log_z = max_l + sum_e.ln();
    slice
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (f64::from(v) - log_z).min(0.0)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect()
}

#[test]
fn logprob_fast_path_matches_fp64_reference_within_2e_5_and_handles_fallbacks() {
    let vocab = 8_192usize;
    let mut max_abs_err = 0.0_f64;
    let mut fast_hits = 0usize;
    let mut fallback_hits = 0usize;

    for case in 0..40u64 {
        let mut logits = Vec::with_capacity(vocab);
        for i in 0..vocab {
            let h = splitmix64(case.wrapping_mul(99_991).wrapping_add(i as u64));
            let v = if i % 257 == 0 {
                f32::NAN
            } else if i % 251 == 0 {
                f32::NEG_INFINITY
            } else if i < 12 && case % 3 == 0 {
                // Realistic peaked head.
                14.0 - (i as f32) * 0.75 + (((h >> 48) as f32) * 1e-5)
            } else if case % 3 == 1 && i < 6 {
                // Inject exact ties across distinct token ids.
                6.5_f32
            } else {
                // Broad realistic tail in [-10, +10].
                (((h >> 50) as i32 - 8192) as f32) * 0.0012
            };
            logits.push(v);
        }

        let (top64, stats) = simulate_gpu_topk_and_stats(&logits, vocab, 64);
        let ref_lp = ref_fp64_log_softmax(&logits, vocab);

        // 1. Greedy (`T = 0`), stochastic (`T = 1.0, top_p = 1.0`), and tail token outside top-64.
        for &(temp, top_p, top_k_lp) in &[
            (0.0_f32, 1.0_f32, 0u8),
            (0.0_f32, 1.0_f32, 5u8),
            (0.0_f32, 1.0_f32, 20u8),
            (1.0_f32, 1.0_f32, 5u8),
            (1.0_f32, 0.95_f32, 10u8),
        ] {
            let sampler = Sampler::new(
                Params {
                    temperature: temp,
                    top_p,
                    top_k: 0,
                    ..base_params()
                },
                500 + case,
                vocab as u32,
                vec![],
            );
            let chosen = if temp == 0.0 {
                chat::sampler::raw_argmax_lowest_id(&logits)
            } else {
                sampler.choose_from_logits(case, &[], &logits)
            };
            let full = sampler.logprob_from_logits(chosen, &logits, top_k_lp);
            let chosen_ref = ref_lp[chosen as usize];
            let err_full = (f64::from(full.logprob) - chosen_ref).abs();
            assert!(
                err_full <= 5e-6,
                "full FP64 path error too large: {err_full:.3e}"
            );
            assert_eq!(full.top_logprobs.len(), usize::from(top_k_lp));

            if let Some(fast) = sampler.try_logprob_from_topk(chosen, &top64, stats, top_k_lp) {
                fast_hits += 1;
                let err = (f64::from(fast.logprob) - chosen_ref).abs();
                max_abs_err = max_abs_err.max(err);
                assert!(
                    err <= 2e-5,
                    "fast path chosen err {err:.3e} > 2e-5 (case={case}, chosen={chosen})"
                );
                assert_eq!(fast.top_logprobs.len(), full.top_logprobs.len());
                for (a, b) in fast.top_logprobs.iter().zip(full.top_logprobs.iter()) {
                    assert_eq!(a.0, b.0, "top_logprobs id order mismatch (case={case})");
                    let terr = (f64::from(a.1) - ref_lp[a.0 as usize]).abs();
                    max_abs_err = max_abs_err.max(terr);
                    assert!(
                        terr <= 2e-5,
                        "fast path top err {terr:.3e} > 2e-5 (case={case}, id={})",
                        a.0
                    );
                    assert!(a.1 <= 0.0 && a.1.is_finite());
                }
            } else {
                fallback_hits += 1;
                // Must only fall back when `chosen` was outside top64!
                assert!(
                    !top64.iter().any(|&(id, _)| id == chosen),
                    "fast path should not fall back when chosen={chosen} is inside top64"
                );
            }
        }

        // Explicitly force an out-of-top64 token and verify `try_logprob_from_topk` returns `None`
        // while `logprob_from_logits` produces exact FP64 logprob.
        let outside_id = (0..vocab as u32)
            .find(|&id| logits[id as usize].is_finite() && !top64.iter().any(|&(tid, _)| tid == id))
            .expect("must have a finite token outside top64");
        let sampler = Sampler::new(base_params(), 1, vocab as u32, vec![]);
        assert_eq!(
            sampler.try_logprob_from_topk(outside_id, &top64, stats, 5),
            None
        );
        let fb = sampler.logprob_from_logits(outside_id, &logits, 5);
        assert!(
            (f64::from(fb.logprob) - ref_lp[outside_id as usize]).abs() <= 5e-6,
            "fallback logprob {} vs {}",
            fb.logprob,
            ref_lp[outside_id as usize]
        );
        assert_eq!(fb.top_logprobs.len(), 5);
    }

    assert!(
        fast_hits > 100,
        "expected frequent fast-path hits: {fast_hits}"
    );
    assert!(
        fallback_hits > 0,
        "expected stochastic tail fallbacks: {fallback_hits}"
    );
    assert!(max_abs_err <= 2e-5, "max abs err {max_abs_err:.3e} > 2e-5");

    // Corrupt stats (`max_logit` below top64[0], NaN, zero sum_exp_t1) must return `None`.
    let logits = [5.0_f32, 4.0, 3.0, 2.0];
    let (top4, _) = simulate_gpu_topk_and_stats(&logits, 4, 4);
    let s = Sampler::new(base_params(), 1, 4, vec![]);
    for bad in [
        VocabTailStats {
            max_logit: 4.0,
            sum_exp_t1: 2.0,
            sum_exp_t2: 2.0,
        },
        VocabTailStats {
            max_logit: f32::NAN,
            sum_exp_t1: 2.0,
            sum_exp_t2: 2.0,
        },
        VocabTailStats {
            max_logit: 5.0,
            sum_exp_t1: 0.0,
            sum_exp_t2: 1.0,
        },
    ] {
        assert_eq!(s.try_logprob_from_topk(0, &top4, bad, 2), None);
    }
}
