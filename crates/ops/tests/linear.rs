//! `matmul`, the norms and the causal conv against their twins.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use gpu_rt::{Backend, Elem};
use ops::{PlainWeight, cpu};

fn plain(
    we: Elem,
    groups: usize,
    outf: usize,
    inf: usize,
    seed: u64,
) -> (Vec<f32>, PlainWeight<B>) {
    let w = values(seed, groups * outf * inf, we, 0.05);
    let pw = PlainWeight {
        w: upload(we, &w),
        groups: groups as u32,
        out_features: outf as u32,
        in_features: inf as u32,
    };
    (w, pw)
}

#[test]
fn matmul_meets_g1_every_type() {
    let shapes = [
        (1usize, 128usize, 128usize, 3usize),
        (1, 4096, 128, 3),
        (1, 128, 8192, 8),
        (4, 256, 512, 3),
    ];
    let mut worst = 0f64;
    let (mut twin_equal, mut twin_total) = (0usize, 0usize);
    for seed in 0..SEEDS {
        for &(groups, inf, outf, rows) in &shapes {
            for we in FLOATS {
                let (w, pw) = plain(we, groups, outf, inf, seed * 31 + inf as u64);
                for xe in [Elem::BF16, Elem::F32] {
                    let x = values(seed * 17 + 5, rows * groups * inf, xe, 1.0);
                    let xv = upload(xe, &x);
                    let (t, m) = cpu::matmul_f64(&w, groups, outf, inf, &x, rows);
                    for ye in [Elem::BF16, Elem::F32] {
                        let y = zeros(ye, rows * groups * outf);
                        run(|b| ops().matmul(b, &pw, &xv, rows as u32, &y).unwrap());
                        let got = read_f32(&y);
                        let r = g1(&got, &t, &m, inf, ye).unwrap_or_else(|e| {
                            panic!("matmul {we:?}/{xe:?}->{ye:?} {groups}x{inf}->{outf}: {e}")
                        });
                        worst = worst.max(r);
                        // Not a bar: how often the operation-for-operation twin gives the same bytes.
                        let twin = cpu::matmul(&w, groups, outf, inf, &x, rows, ye);
                        twin_equal += got
                            .iter()
                            .zip(&twin)
                            .filter(|(a, b)| a.to_bits() == b.to_bits())
                            .count();
                        twin_total += got.len();
                    }
                }
            }
        }
    }
    println!("matmul G1 worst error/bar {worst:.3}; twin byte-equal {twin_equal}/{twin_total}");
}

#[test]
fn matmul_row_is_batch_invariant() {
    let (_, pw) = plain(Elem::F16, 2, 384, 256, 7);
    let x = values(11, 128 * 2 * 256, Elem::BF16, 1.0);
    let xv = upload(Elem::BF16, &x);
    let out_row = 2 * 384;
    let full = zeros(Elem::BF16, 128 * out_row);
    run(|b| ops().matmul(b, &pw, &xv, 128, &full).unwrap());
    let full = read_bytes(&full);
    let rb = out_row * 2;
    for rows in [1usize, 2, 8, 9, 33, 128] {
        let y = zeros(Elem::BF16, rows * out_row);
        run(|b| {
            ops()
                .matmul(
                    b,
                    &pw,
                    &xv.slice(0, (rows * 2 * 256) as u64),
                    rows as u32,
                    &y,
                )
                .unwrap()
        });
        assert_eq!(read_bytes(&y), full[..rows * rb], "rows {rows}");
    }
    for r in [0usize, 5, 77, 127] {
        let y = zeros(Elem::BF16, out_row);
        run(|b| {
            ops()
                .matmul(b, &pw, &xv.slice((r * 2 * 256) as u64, 2 * 256), 1, &y)
                .unwrap()
        });
        assert_eq!(read_bytes(&y), full[r * rb..(r + 1) * rb], "row {r} alone");
    }
}

/// The tiled `matmul` gives the baseline kernel's exact bytes across every row count of each tile arm
/// (1, 2, 3–4, 5+), grouped and ungrouped shapes, and every float type in and out.
#[test]
fn matmul_tiled_equals_e2_bytes() {
    let shapes = [
        (1usize, 128usize, 8192usize),
        (64, 256, 512),
        (1, 4096, 128),
        (3, 100, 37),
    ];
    let rows_list = [1usize, 2, 3, 4, 5, 7, 8, 9, 16, 33];
    let mut cases = 0usize;
    for (si, &(groups, inf, outf)) in shapes.iter().enumerate() {
        for we in FLOATS {
            let (_, pw) = plain(we, groups, outf, inf, 900 + si as u64);
            for xe in [Elem::BF16, Elem::F32] {
                let max_rows = *rows_list.last().unwrap();
                let x = values(901 + si as u64, max_rows * groups * inf, xe, 1.0);
                let xv = upload(xe, &x);
                for ye in [Elem::BF16, Elem::F32] {
                    for &rows in &rows_list {
                        let xs = xv.slice(0, (rows * groups * inf) as u64);
                        let tiled = zeros(ye, rows * groups * outf);
                        let e2 = zeros(ye, rows * groups * outf);
                        run(|b| ops().matmul(b, &pw, &xs, rows as u32, &tiled).unwrap());
                        run(|b| ops().matmul_e2(b, &pw, &xs, rows as u32, &e2).unwrap());
                        assert_eq!(
                            read_bytes(&tiled),
                            read_bytes(&e2),
                            "matmul {we:?}/{xe:?}->{ye:?} {groups}x{inf}->{outf} rows {rows}"
                        );
                        cases += 1;
                    }
                }
            }
        }
    }
    println!("matmul tiled == E2 bytes in {cases} cases");
}

#[test]
fn rms_norm_one_step() {
    let mut least = 1f64;
    for seed in 0..SEEDS {
        for d in [128usize, 512, 1536, 4096] {
            for rows in [1usize, 5] {
                for xe in [Elem::BF16, Elem::F32] {
                    let x = values(seed * 3 + d as u64, rows * d, xe, 2.0);
                    let xv = upload(xe, &x);
                    for we in FLOATS {
                        let w = values(seed + 77, d, we, 0.3)
                            .iter()
                            .map(|v| v + 1.0)
                            .map(|v| cpu::round(we, v))
                            .collect::<Vec<_>>();
                        let wv = upload(we, &w);
                        for oe in [Elem::BF16, Elem::F32] {
                            let out = zeros(oe, rows * d);
                            run(|b| {
                                ops()
                                    .rms_norm(b, &xv, rows as u32, d as u32, Some(&wv), 1e-5, &out)
                                    .unwrap()
                            });
                            let twin = cpu::rms_norm(&x, rows, d, Some(&w), 1e-5, oe);
                            let f = s1(&read_f32(&out), &twin, oe).unwrap_or_else(|e| {
                                panic!("rms {xe:?} w {we:?} -> {oe:?} d{d}: {e}")
                            });
                            least = least.min(f);
                        }
                    }
                }
            }
        }
    }
    println!("rms_norm S1 least byte-equal fraction {least:.4}");
}

#[test]
fn rms_norm_without_weight_stays_f32() {
    // The collapse's normalisation (N2): F32 [t][4H] in, no weight, F32 out.
    for seed in 0..SEEDS {
        for d in [512usize, 16384] {
            let rows = 5;
            let x = values(seed + 400, rows * d, Elem::F32, 1.5);
            let xv = upload(Elem::F32, &x);
            let out = zeros(Elem::F32, rows * d);
            run(|b| {
                ops()
                    .rms_norm(b, &xv, rows as u32, d as u32, None, 1e-5, &out)
                    .unwrap()
            });
            let got = read_f32(&out);
            s1(
                &got,
                &cpu::rms_norm(&x, rows, d, None, 1e-5, Elem::F32),
                Elem::F32,
            )
            .unwrap();
            // Nothing was rounded to BF16 on the way.
            let coarse = got
                .iter()
                .filter(|v| cpu::round(Elem::BF16, **v) == **v)
                .count();
            assert!(
                coarse < got.len() / 10,
                "{coarse} of {} outputs are BF16 values",
                got.len()
            );
        }
    }
}

#[test]
fn layer_norm_one_step() {
    let mut least = 1f64;
    for seed in 0..SEEDS {
        for d in [32usize, 128] {
            for rows in [1usize, 33] {
                let x = values(seed + 500, rows * d, Elem::BF16, 1.0);
                let xv = upload(Elem::BF16, &x);
                for we in [Elem::F16, Elem::BF16, Elem::F32] {
                    let w = values(seed + 501, d, we, 0.5);
                    let bias = values(seed + 502, d, we, 0.2);
                    let (wv, bv) = (upload(we, &w), upload(we, &bias));
                    let out = zeros(Elem::BF16, rows * d);
                    run(|b| {
                        ops()
                            .layer_norm(b, &xv, rows as u32, d as u32, &wv, &bv, 1e-6, &out)
                            .unwrap()
                    });
                    let twin = cpu::layer_norm(&x, rows, d, &w, &bias, 1e-6, Elem::BF16);
                    let f = s1(&read_f32(&out), &twin, Elem::BF16)
                        .unwrap_or_else(|e| panic!("layer_norm {we:?} d{d}: {e}"));
                    least = least.min(f);
                }
            }
        }
    }
    println!("layer_norm S1 least byte-equal fraction {least:.4}");
}

#[test]
fn conv1d_causal_is_bit_exact() {
    for seed in 0..SEEDS {
        for c in [384usize, 1000] {
            for t in [1usize, 2, 3, 5, 130] {
                for warm in [false, true] {
                    for we in [Elem::BF16, Elem::F16] {
                        let state = if warm {
                            values(seed + 600, 3 * c, Elem::BF16, 1.0)
                        } else {
                            vec![0.0; 3 * c]
                        };
                        let x = values(seed + 601 + t as u64, t * c, Elem::BF16, 1.0);
                        let w = values(seed + 602, c * 4, we, 0.5);
                        let (sv, xv, wv) = (
                            upload(Elem::BF16, &state),
                            upload(Elem::BF16, &x),
                            upload(we, &w),
                        );
                        for oe in [Elem::BF16, Elem::F32] {
                            let out = zeros(oe, t * c);
                            run(|b| {
                                ops()
                                    .conv1d_causal(b, &sv, &xv, t as u32, c as u32, 4, &wv, &out)
                                    .unwrap()
                            });
                            assert_bytes(
                                &format!("conv c{c} t{t} warm {warm} w {we:?} -> {oe:?}"),
                                &out,
                                &cpu::conv1d_causal(&state, &x, t, c, 4, &w, oe),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn conv_state_next_shifts() {
    for seed in 0..SEEDS {
        for t in [1usize, 2, 3, 5] {
            let c = 384;
            let state = values(seed + 700, 3 * c, Elem::BF16, 1.0);
            let x = values(seed + 701, t * c, Elem::BF16, 1.0);
            let (sv, xv) = (upload(Elem::BF16, &state), upload(Elem::BF16, &x));
            let out = zeros(Elem::BF16, 3 * c);
            run(|b| {
                ops()
                    .conv_state_next(b, &sv, &xv, t as u32, c as u32, 4, &out)
                    .unwrap()
            });
            let twin = cpu::conv_state_next(&state, &x, t, c, 4);
            assert_bytes(&format!("conv_state_next t{t}"), &out, &twin);
            // Spelled out: the new state is the last three rows of [state; x].
            let mut joined = state.clone();
            joined.extend_from_slice(&x);
            assert_eq!(twin, joined[joined.len() - 3 * c..].to_vec());
        }
    }
    // A refusal: the state's type must be x's.
    let b = backend();
    let mut batch = b.begin();
    let s = zeros(Elem::BF16, 3 * 8);
    let x = zeros(Elem::F32, 8);
    let o = zeros(Elem::BF16, 3 * 8);
    assert!(
        ops()
            .conv_state_next(&mut batch, &s, &x, 1, 8, 4, &o)
            .is_err()
    );
}
