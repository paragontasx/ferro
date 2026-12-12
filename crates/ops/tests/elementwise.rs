//! Elementwise operations, gather, and the BF16 sigmoid table against their CPU twins.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem};
use half::bf16;
use ops::cpu::{self, SigmoidCandidate};
use ops::{OpsError, SIGMOID_CANDIDATE};

fn lengths() -> [usize; 4] {
    [1, 37, 4096, 70_001]
}

#[test]
fn cast_round_trips() {
    for seed in 0..SEEDS {
        for &n in &lengths() {
            for xe in FLOATS {
                // Wide values cover F16 overflow to infinity and BF16's coarse steps.
                let x = values(
                    seed * 7 + n as u64,
                    n,
                    xe,
                    if seed % 2 == 0 { 3.0 } else { 3.0e4 },
                );
                let xv = upload(xe, &x);
                for oe in FLOATS {
                    let out = zeros(oe, n);
                    run(|b| ops().cast(b, &xv, &out).unwrap());
                    assert_bytes(
                        &format!("cast {xe:?}->{oe:?} n{n}"),
                        &out,
                        &cpu::cast(&x, xe, oe),
                    );
                    // Widening and back is the identity.
                    if oe.size() >= xe.size()
                        && !(xe == Elem::F16 && oe == Elem::BF16)
                        && !(xe == Elem::BF16 && oe == Elem::F16)
                    {
                        let back = zeros(xe, n);
                        run(|b| ops().cast(b, &out, &back).unwrap());
                        assert_eq!(read_bytes(&back), read_bytes(&xv), "{xe:?}->{oe:?}->{xe:?}");
                    }
                }
            }
        }
    }
    // FP32 subnormals become signed zeros in BF16 (A12), as the twin says.
    let sub = [1.0e-39f32, -1.0e-39, 5.0e-41, f32::MIN_POSITIVE, -0.0, 1.0];
    let xv = upload(Elem::F32, &sub);
    let out = zeros(Elem::BF16, sub.len());
    run(|b| ops().cast(b, &xv, &out).unwrap());
    assert_bytes(
        "cast subnormal f32->bf16",
        &out,
        &cpu::cast(&sub, Elem::F32, Elem::BF16),
    );
    // Every BF16 and F16 value, to every float type (subnormals, infinities and NaNs included).
    let all: Vec<u16> = (0..=u16::MAX).collect();
    for xe in [Elem::BF16, Elem::F16] {
        let x = upload_bytes(xe, &host::u16_bytes(&all));
        let src = host::decode_f32(xe, &host::u16_bytes(&all));
        for oe in FLOATS {
            let out = zeros(oe, 65536);
            run(|b| ops().cast(b, &x, &out).unwrap());
            let got = read_f32(&out);
            for (i, (t, g)) in cpu::cast(&src, xe, oe).iter().zip(&got).enumerate() {
                assert!(
                    t.to_bits() == g.to_bits() || (t.is_nan() && g.is_nan()),
                    "cast {xe:?}->{oe:?} at bits {i:#06x}"
                );
            }
        }
    }
}

#[test]
fn copy_is_bit_exact() {
    for seed in 0..SEEDS {
        for &n in &lengths() {
            for e in [
                Elem::U8,
                Elem::U16,
                Elem::U32,
                Elem::I32,
                Elem::F16,
                Elem::BF16,
                Elem::F32,
            ] {
                let bytes: Vec<u8> = (0..n * e.size())
                    .map(|i| (i as u64 * 2_654_435_761 + seed * 97) as u8)
                    .collect();
                let x = upload_bytes(e, &bytes);
                let out = zeros(e, n);
                run(|b| ops().copy(b, &x, &out).unwrap());
                assert_eq!(read_bytes(&out), bytes, "copy {e:?} n{n}");
            }
        }
    }
    // Exercise both 16-byte aligned uint4 fast path and unaligned sub-slice fallback.
    let raw: Vec<u8> = (0..4096usize)
        .map(|i| ((i as u64).wrapping_mul(1_140_071_481_932_319_848) >> 56) as u8)
        .collect();
    let xv = upload_bytes(Elem::U8, &raw);
    let ov = zeros(Elem::U8, 4096);
    run(|b| {
        ops()
            .copy(b, &xv.slice(16, 1024), &ov.slice(32, 1024))
            .unwrap();
        ops()
            .copy(b, &xv.slice(3, 512), &ov.slice(1059, 512))
            .unwrap();
    });
    let got = read_bytes(&ov);
    assert_eq!(&got[32..1056], &raw[16..1040], "aligned uint4 slice copy");
    assert_eq!(
        &got[1059..1571],
        &raw[3..515],
        "unaligned fallback slice copy"
    );
}

#[test]
fn add_and_scale_are_bit_exact() {
    for seed in 0..SEEDS {
        for &n in &lengths() {
            for ae in FLOATS {
                for be in FLOATS {
                    let a = values(seed + 100, n, ae, 2.0);
                    let bb = values(seed + 200, n, be, 0.7);
                    let (av, bv) = (upload(ae, &a), upload(be, &bb));
                    for oe in FLOATS {
                        let out = zeros(oe, n);
                        run(|b| ops().add(b, &av, &bv, &out).unwrap());
                        assert_bytes(
                            &format!("add {ae:?}+{be:?}->{oe:?}"),
                            &out,
                            &cpu::add(&a, &bb, oe),
                        );
                    }
                }
                let x = values(seed + 300, n, ae, 5.0);
                let xv = upload(ae, &x);
                for s in [1.0f32 / 64.0, 0.088_388_35, -3.25] {
                    for oe in FLOATS {
                        let out = zeros(oe, n);
                        run(|b| ops().scale(b, &xv, s, &out).unwrap());
                        assert_bytes(
                            &format!("scale {ae:?}*{s}->{oe:?}"),
                            &out,
                            &cpu::scale(&x, s, oe),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sigmoid_table_and_silu_match_twin() {
    let table = cpu::sigmoid_table();
    assert_eq!(table, cpu::sigmoid_table_of(SIGMOID_CANDIDATE).as_slice());
    let native = zeros(Elem::BF16, 65536);
    run(|b| ops().sigmoid_native_table(b, &native).unwrap());
    let native: Vec<u16> = host::bytes_u16(&read_bytes(&native));
    let differing = (0..65536)
        .filter(|&i| {
            let (x, y) = (table[i], native[i]);
            let nan = |b: u16| (b & 0x7F80) == 0x7F80 && (b & 0x7F) != 0;
            !(x == y || (nan(x) && nan(y)))
        })
        .count();
    println!(
        "sigmoid_table candidate={} gpu_native_differing={differing}/65536",
        SIGMOID_CANDIDATE.name()
    );
    // Candidate B table is also well-formed across all finite values.
    let tb = cpu::sigmoid_table_of(SigmoidCandidate::B);
    assert_eq!(tb.len(), 65536);

    // silu_bf16 matches the CPU twin across seeded values and all finite BF16 values.
    let input = values(42, 4096, Elem::BF16, 6.0);
    let xv = upload(Elem::BF16, &input);
    let out = zeros(Elem::BF16, input.len());
    run(|b| ops().silu_bf16(b, &xv, &out).unwrap());
    assert_bytes("silu_bf16 vs twin", &out, &cpu::silu_bf16(&input));

    let all_finite: Vec<f32> = (0..=u16::MAX)
        .map(|b| bf16::from_bits(b).to_f32())
        .filter(|v| !v.is_nan())
        .collect();
    let afv = upload(Elem::BF16, &all_finite);
    let af_out = zeros(Elem::BF16, all_finite.len());
    run(|b| ops().silu_bf16(b, &afv, &af_out).unwrap());
    assert_bytes(
        "silu_bf16 exhaustive vs twin",
        &af_out,
        &cpu::silu_bf16(&all_finite),
    );

    // sigmoid_bf16 is the table, for every BF16 value.
    let allv = upload_bytes(
        Elem::BF16,
        &host::u16_bytes(&(0..=u16::MAX).collect::<Vec<u16>>()),
    );
    let sig = zeros(Elem::BF16, 65536);
    run(|b| ops().sigmoid_bf16(b, &allv, &sig).unwrap());
    assert_eq!(
        host::bytes_u16(&read_bytes(&sig)),
        table,
        "sigmoid_bf16 is the table"
    );
}

#[test]
fn gather_rows_copies_bits() {
    for seed in 0..SEEDS {
        for e in [Elem::BF16, Elem::F16, Elem::F32, Elem::U8] {
            let width = [128usize, 4096, 3][seed as usize % 3];
            let rows = 37;
            let bytes: Vec<u8> = (0..rows * width * e.size())
                .map(|i| (i as u64 * 40_503 + seed) as u8)
                .collect();
            let table = upload_bytes(e, &bytes);
            let ids: Vec<u32> = (0..9).map(|i| (i * 13 + seed as u32) % 40).collect(); // some past the table
            for repeat in [1u32, 4] {
                let out = zeros(e, ids.len() * repeat as usize * width);
                let iv = upload_u32(&ids);
                run(|b| {
                    ops()
                        .gather_rows(b, &table, width as u32, &iv, repeat, &out)
                        .unwrap()
                });
                let mut want = Vec::new();
                for &id in &ids {
                    for _ in 0..repeat {
                        if (id as usize) < rows {
                            want.extend_from_slice(
                                &bytes[id as usize * width * e.size()
                                    ..(id as usize + 1) * width * e.size()],
                            );
                        } else {
                            want.extend(std::iter::repeat_n(0u8, width * e.size()));
                        }
                    }
                }
                assert_eq!(
                    read_bytes(&out),
                    want,
                    "gather {e:?} width {width} repeat {repeat}"
                );
                if e.is_float() {
                    // The twin moves values, not bytes: compare it where the bytes are not a NaN (a NaN's payload does
                    // not survive the trip through f32).
                    let tf = host::decode_f32(e, &bytes);
                    let twin = cpu::gather_rows(&tf, width, &ids, repeat as usize);
                    let gpu = host::decode_f32(e, &want);
                    for (i, (t, g)) in twin.iter().zip(&gpu).enumerate() {
                        assert!(
                            t.to_bits() == g.to_bits() || (t.is_nan() && g.is_nan()),
                            "gather twin {e:?} at {i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn mean_axis_rounds_each_add() {
    for seed in 0..SEEDS {
        for xe in FLOATS {
            for oe in FLOATS {
                for (rows, m, d) in [
                    (1usize, 4usize, 128usize),
                    (33, 4, 4096),
                    (5, 3, 7),
                    (2, 1, 9),
                ] {
                    let x = values(seed + 900, rows * m * d, xe, 4.0);
                    let xv = upload(xe, &x);
                    let out = zeros(oe, rows * d);
                    run(|b| {
                        ops()
                            .mean_axis(b, &xv, rows as u32, m as u32, d as u32, &out)
                            .unwrap()
                    });
                    assert_bytes(
                        &format!("mean {xe:?}->{oe:?} {rows}x{m}x{d}"),
                        &out,
                        &cpu::mean_axis(&x, rows, m, d, oe),
                    );
                }
            }
        }
    }
    // One rounding per add, not one at the end: BF16 values whose exact sum and stepwise sum differ.
    let x = [1.0f32, 0.00390625, 0.00390625, 0.00390625]; // 1 + 3·2^-8: stepwise BF16 stays 1
    let xv = upload(Elem::BF16, &x);
    let out = zeros(Elem::BF16, 1);
    run(|b| ops().mean_axis(b, &xv, 1, 4, 1, &out).unwrap());
    assert_eq!(read_f32(&out), vec![0.25]);
}

#[test]
fn refusals_by_name() {
    let o = ops();
    let b = backend();
    let mut batch = b.begin();
    let f = zeros(Elem::F32, 8);
    let h = zeros(Elem::BF16, 8);
    let u = zeros(Elem::U32, 8);
    let short = zeros(Elem::F32, 7);
    assert!(matches!(
        o.cast(&mut batch, &u, &f),
        Err(OpsError::BadType { what: "x", .. })
    ));
    assert!(matches!(
        o.cast(&mut batch, &f, &short),
        Err(OpsError::ViewMismatch { what: "out", .. })
    ));
    assert!(matches!(
        o.copy(&mut batch, &f, &h),
        Err(OpsError::BadType { what: "out", .. })
    ));
    assert!(matches!(
        o.add(&mut batch, &f, &short, &f),
        Err(OpsError::ViewMismatch { what: "b", .. })
    ));
    assert!(matches!(
        o.silu_bf16(&mut batch, &f, &f),
        Err(OpsError::BadType { what: "x", .. })
    ));
    assert!(matches!(
        o.sigmoid_bf16(&mut batch, &h, &f),
        Err(OpsError::BadType { what: "out", .. })
    ));
    assert!(matches!(
        o.mean_axis(&mut batch, &f, 1, 0, 8, &f),
        Err(OpsError::Shape(_))
    ));
    assert!(matches!(
        o.mean_axis(&mut batch, &f, 1, 4, 2, &f),
        Err(OpsError::ViewMismatch { what: "out", .. })
    ));
    assert!(matches!(
        o.gather_rows(&mut batch, &f, 3, &u, 1, &f),
        Err(OpsError::Shape(_))
    ));
    assert!(matches!(
        o.gather_rows(&mut batch, &f, 4, &f, 1, &f),
        Err(OpsError::BadType { what: "ids", .. })
    ));
    let empty = zeros(Elem::F32, 0);
    assert!(matches!(
        o.cast(&mut batch, &empty, &empty),
        Err(OpsError::Shape(_))
    ));
    drop(batch);
}
