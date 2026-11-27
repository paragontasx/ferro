//! Deterministic host sampler tests.

use std::collections::HashSet;

use chat::sampler::{Sampler, random_seed_root, uniform};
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
