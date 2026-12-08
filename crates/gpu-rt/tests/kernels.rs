//! Kernel rendering, pipeline cache, batches, and timing.

#![cfg(target_os = "macos")]

use std::time::Instant;

use gpu_rt::elem::host;
use gpu_rt::{
    Arg, Backend, BufKind, Elem, GpuError, Instance, KernelDef, Lang, Launch, MetalBackend,
    TemplateValue, View, metal,
};

fn def(
    name: &'static str,
    body: &str,
    inputs: Vec<&'static str>,
    outputs: Vec<&'static str>,
) -> KernelDef {
    KernelDef {
        name,
        lang: Lang::Msl,
        header: String::new(),
        body: body.into(),
        inputs,
        outputs,
    }
}

fn floats(b: &MetalBackend, vals: &[f32]) -> View<MetalBackend> {
    let buf = b.alloc(vals.len() as u64 * 4, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &host::encode_f32(Elem::F32, vals))
        .unwrap();
    View::new(buf, Elem::F32, vals.len() as u64)
}

fn read_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
    let mut out = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut out).unwrap();
    host::decode_f32(Elem::F32, &out)
}

const SCALE_BODY: &str =
    "const uint i = thread_position_in_grid.x;\nif (i < uint(x_shape[0])) y[i] = x[i] * k;";

#[test]
fn compiles_and_dispatches() {
    let b = metal().unwrap();
    let d = def("scale", SCALE_BODY, vec!["x", "k"], vec!["y"]);
    let t0 = Instant::now();
    let p = b
        .pipeline(
            &d,
            &Instance {
                templates: &[],
                inputs: &[(Elem::F32, false), (Elem::F32, true)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("cold compile of a trivial kernel: {cold_ms:.1} ms");
    let x = floats(&b, &[1.0, 2.0, 3.0, 4.0, 5.0]);
    let y = View::new(b.alloc(20, BufKind::Scratch).unwrap(), Elem::F32, 5);
    let mut batch = b.begin();
    b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p,
            inputs: &[Arg::Shaped(&x, &[5]), Arg::scalar_f32(2.5)],
            outputs: &[&y],
            grid: [5, 1, 1],
            group: [32, 1, 1],
        },
    )
    .unwrap();
    let st = b.wait(b.commit(batch)).unwrap();
    assert_eq!(read_f32(&b, &y), vec![2.5, 5.0, 7.5, 10.0, 12.5]);
    assert_eq!(st.dispatches, 1);
    assert!(st.gpu_seconds > 0.0 && st.gpu_seconds < 1.0, "{st:?}");
    // A body that names its shape cannot be launched with a plain buffer.
    let mut batch = b.begin();
    let e = b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p,
            inputs: &[Arg::Buf(&x), Arg::scalar_f32(2.5)],
            outputs: &[&y],
            grid: [5, 1, 1],
            group: [32, 1, 1],
        },
    );
    assert!(matches!(e, Err(GpuError::BadLaunch(_))), "{e:?}");
}

#[test]
fn dispatch_reads_what_the_one_before_wrote() {
    let b = metal().unwrap();
    let add = def(
        "add_one",
        "const uint i = thread_position_in_grid.x;\ny[i] = x[i] + 1.0f;",
        vec!["x"],
        vec!["y"],
    );
    let p = b
        .pipeline(
            &add,
            &Instance {
                templates: &[],
                inputs: &[(Elem::F32, false)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let n = 1 << 16;
    let mut views = vec![floats(&b, &vec![0.0; n])];
    for _ in 0..40 {
        views.push(View::new(
            b.alloc(n as u64 * 4, BufKind::Scratch).unwrap(),
            Elem::F32,
            n as u64,
        ));
    }
    let mut batch = b.begin();
    for i in 0..40 {
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &p,
                inputs: &[Arg::Buf(&views[i])],
                outputs: &[&views[i + 1]],
                grid: [n as u32, 1, 1],
                group: [256, 1, 1],
            },
        )
        .unwrap();
    }
    let st = b.wait(b.commit(batch)).unwrap();
    assert_eq!(st.barriers, 39);
    assert!(read_f32(&b, &views[40]).iter().all(|&v| v == 40.0));
}

#[test]
fn compile_error_carries_the_compiler_text() {
    let b = metal().unwrap();
    let d = def(
        "broken",
        "y[0] = undeclared_thing_xyz + x[0];",
        vec!["x"],
        vec!["y"],
    );
    match b.pipeline(
        &d,
        &Instance {
            templates: &[],
            inputs: &[(Elem::F32, false)],
            outputs: &[Elem::F32],
        },
    ) {
        Err(GpuError::Compile { kernel, log }) => {
            assert!(kernel.starts_with("broken"), "{kernel}");
            assert!(log.contains("undeclared_thing_xyz"), "{log}");
        }
        other => panic!("expected a compile error, got {other:?}"),
    }
}

#[test]
fn one_compile_per_instantiation() {
    let b = metal().unwrap();
    let d = def("scale", SCALE_BODY, vec!["x", "k"], vec!["y"]);
    let inst = Instance {
        templates: &[],
        inputs: &[(Elem::F32, false), (Elem::F32, true)],
        outputs: &[Elem::F32],
    };
    let p1 = b.pipeline(&d, &inst).unwrap();
    let s1 = b.stats();
    let p2 = b.pipeline(&d, &inst).unwrap();
    let s2 = b.stats();
    assert_eq!(s1.pipelines_compiled, 1);
    assert_eq!(s2.pipelines_compiled, 1);
    assert_eq!(s2.cache_hits, s1.cache_hits + 1);
    assert_eq!(p1.function(), p2.function());
}

const TEMPLATED: &str =
    "const uint i = thread_position_in_grid.x;\ny[i] = T(float(x[i]) * float(A));";

#[test]
fn template_value_changes_the_pipeline() {
    let b = metal().unwrap();
    let d = def("tmul", TEMPLATED, vec!["x"], vec!["y"]);
    let x = floats(&b, &[1.0, 2.0]);
    let mut outs = Vec::new();
    for a in [3, 5] {
        let p = b
            .pipeline(
                &d,
                &Instance {
                    templates: &[
                        ("A", TemplateValue::Int(a)),
                        ("T", TemplateValue::Type(Elem::F32)),
                    ],
                    inputs: &[(Elem::F32, false)],
                    outputs: &[Elem::F32],
                },
            )
            .unwrap();
        let y = View::new(b.alloc(8, BufKind::Scratch).unwrap(), Elem::F32, 2);
        let mut batch = b.begin();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &p,
                inputs: &[Arg::Buf(&x)],
                outputs: &[&y],
                grid: [2, 1, 1],
                group: [2, 1, 1],
            },
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
        outs.push(read_f32(&b, &y));
    }
    assert_eq!(outs, vec![vec![3.0, 6.0], vec![5.0, 10.0]]);
    assert_eq!(b.stats().pipelines_compiled, 2);
}

#[test]
fn input_dtype_changes_the_pipeline() {
    let b = metal().unwrap();
    let d = def("tmul", TEMPLATED, vec!["x"], vec!["y"]);
    let mk = |e: Elem| {
        b.pipeline(
            &d,
            &Instance {
                templates: &[
                    ("A", TemplateValue::Int(2)),
                    ("T", TemplateValue::Type(Elem::F32)),
                ],
                inputs: &[(e, false)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap()
    };
    let p32 = mk(Elem::F32);
    let p16 = mk(Elem::F16);
    let pb = mk(Elem::BF16);
    assert_eq!(b.stats().pipelines_compiled, 3);
    assert_ne!(p32.function(), p16.function());
    assert_ne!(p16.function(), pb.function());
    // The bf16 pipeline reads bf16 bytes.
    let xb = b.alloc(4, BufKind::Scratch).unwrap();
    b.write(&xb, 0, &host::encode_f32(Elem::BF16, &[1.5, -3.0]))
        .unwrap();
    let x = View::new(xb, Elem::BF16, 2);
    let y = View::new(b.alloc(8, BufKind::Scratch).unwrap(), Elem::F32, 2);
    let mut batch = b.begin();
    b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &pb,
            inputs: &[Arg::Buf(&x)],
            outputs: &[&y],
            grid: [2, 1, 1],
            group: [2, 1, 1],
        },
    )
    .unwrap();
    // A launch whose view type differs from the pipeline's is refused.
    let e = b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p32,
            inputs: &[Arg::Buf(&x)],
            outputs: &[&y],
            grid: [2, 1, 1],
            group: [2, 1, 1],
        },
    );
    assert!(matches!(e, Err(GpuError::BadLaunch(_))));
    b.wait(b.commit(batch)).unwrap();
    assert_eq!(read_f32(&b, &y), vec![3.0, -6.0]);
}

#[test]
fn barrier_only_on_conflict() {
    let b = metal().unwrap();
    let copy = def(
        "copy",
        "const uint i = thread_position_in_grid.x;\ny[i] = x[i];",
        vec!["x"],
        vec!["y"],
    );
    let p = b
        .pipeline(
            &copy,
            &Instance {
                templates: &[],
                inputs: &[(Elem::F32, false)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let v = |b: &MetalBackend| View::new(b.alloc(64, BufKind::Scratch).unwrap(), Elem::F32, 16);
    let (a, c, d, e, f) = (floats(&b, &[7.0; 16]), v(&b), v(&b), v(&b), v(&b));
    let run = |batch: &mut gpu_rt::MetalBatch, x: &View<MetalBackend>, y: &View<MetalBackend>| {
        b.dispatch(
            batch,
            &Launch {
                pipeline: &p,
                inputs: &[Arg::Buf(x)],
                outputs: &[y],
                grid: [16, 1, 1],
                group: [16, 1, 1],
            },
        )
        .unwrap();
    };
    let mut batch = b.begin();
    run(&mut batch, &a, &c); // reads a, writes c
    run(&mut batch, &a, &d); // reads a again, writes d: no conflict
    run(&mut batch, &c, &e); // reads c (written): barrier
    run(&mut batch, &d, &f); // d was written before the barrier: no conflict now
    run(&mut batch, &f, &a); // reads f (written): barrier
    run(&mut batch, &e, &c); // writes c: c was read before the last barrier only: no conflict
    run(&mut batch, &d, &c); // writes c, written since the last barrier: barrier
    let st = b.wait(b.commit(batch)).unwrap();
    assert_eq!(st.dispatches, 7);
    assert_eq!(st.barriers, 3);
    assert_eq!(read_f32(&b, &c), vec![7.0; 16]);
}

#[test]
fn barrier_tracks_byte_ranges_for_disjoint_slices() {
    let b = metal().unwrap();
    let copy = def(
        "copy",
        "const uint i = thread_position_in_grid.x;\ny[i] = x[i];",
        vec!["x"],
        vec!["y"],
    );
    let p = b
        .pipeline(
            &copy,
            &Instance {
                templates: &[],
                inputs: &[(Elem::F32, false)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let src = floats(&b, &[1.0; 32]);
    let dst = View::new(b.alloc(32 * 4, BufKind::Scratch).unwrap(), Elem::F32, 32);
    let dst0 = dst.slice(0, 16);
    let dst1 = dst.slice(16, 16);
    let src0 = src.slice(0, 16);
    let src1 = src.slice(16, 16);
    let run = |batch: &mut gpu_rt::MetalBatch, x: &View<MetalBackend>, y: &View<MetalBackend>| {
        b.dispatch(
            batch,
            &Launch {
                pipeline: &p,
                inputs: &[Arg::Buf(x)],
                outputs: &[y],
                grid: [16, 1, 1],
                group: [16, 1, 1],
            },
        )
        .unwrap();
    };
    let mut batch = b.begin();
    // Disjoint slices of `dst` run concurrently with 0 barriers.
    run(&mut batch, &src0, &dst0);
    run(&mut batch, &src1, &dst1);
    // Reading whole `dst` (overlaps both) triggers 1 barrier.
    let out = View::new(b.alloc(32 * 4, BufKind::Scratch).unwrap(), Elem::F32, 32);
    b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p,
            inputs: &[Arg::Buf(&dst)],
            outputs: &[&out],
            grid: [32, 1, 1],
            group: [32, 1, 1],
        },
    )
    .unwrap();
    let st = b.wait(b.commit(batch)).unwrap();
    assert_eq!(st.dispatches, 3);
    assert_eq!(st.barriers, 1);
    assert_eq!(read_f32(&b, &out), vec![1.0; 32]);
}

#[test]
fn group_larger_than_grant_is_refused() {
    let b = metal().unwrap();
    let d = def(
        "big",
        "threadgroup float t[1024];\nt[thread_index_in_threadgroup] = x[0];\nthreadgroup_barrier(mem_flags::mem_threadgroup);\ny[thread_position_in_grid.x] = t[0];",
        vec!["x"],
        vec!["y"],
    );
    let p = b
        .pipeline(
            &d,
            &Instance {
                templates: &[],
                inputs: &[(Elem::F32, false)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let limit = b.max_group_threads(&p);
    assert!(limit >= 32);
    let x = floats(&b, &[1.0]);
    let y = View::new(
        b.alloc(4 * 4096, BufKind::Scratch).unwrap(),
        Elem::F32,
        4096,
    );
    let mut batch = b.begin();
    let e = b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p,
            inputs: &[Arg::Buf(&x)],
            outputs: &[&y],
            grid: [4096, 1, 1],
            group: [limit + 32, 1, 1],
        },
    );
    match e {
        Err(GpuError::GroupTooLarge { asked, limit: l }) => {
            assert_eq!((asked, l), (limit + 32, limit))
        }
        other => panic!("expected GroupTooLarge, got {other:?}"),
    }
    assert_eq!(b.wait(b.commit(batch)).unwrap().dispatches, 0);
}

/// V3: MSL's `float → bfloat` and `float → half` round to nearest even, as `half` does, over 2²⁰ sampled f32 bit
/// patterns covering every exponent, with the tie and near-tie mantissas of both targets. Exception, measured: an f32
/// subnormal becomes a signed zero in bfloat on the GPU (the f16 result is zero either way).
#[test]
fn float_to_bf16_and_half_round_to_nearest_even() {
    let b = metal().unwrap();
    let d = def(
        "cvt",
        "const uint i = thread_position_in_grid.x;\nconst float v = as_type<float>(x[i]);\nyb[i] = as_type<ushort>(bfloat(v));\nyh[i] = as_type<ushort>(half(v));",
        vec!["x"],
        vec!["yb", "yh"],
    );
    let p = b
        .pipeline(
            &d,
            &Instance {
                templates: &[],
                inputs: &[(Elem::U32, false)],
                outputs: &[Elem::U16, Elem::U16],
            },
        )
        .unwrap();
    let n = 1usize << 20;
    let mut bits = Vec::with_capacity(n);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    // Tails that sit on or next to a rounding boundary for bf16 (low 16 bits) and for f16 (low 13 bits).
    let tails = [
        0x8000u32,
        0x7FFF,
        0x8001,
        0x0000,
        0xFFFF,
        0x1000,
        0x0FFF,
        0x1001,
        0x0000_1FFF,
    ];
    for i in 0..n {
        let sign = (i as u32 & 1) << 31;
        let exp = ((i as u32 >> 1) % 256) << 23;
        let r = next();
        let mant = if i % 4 == 0 {
            (r & 0x7F_0000) | tails[(r as usize >> 3) % tails.len()]
        } else if i % 4 == 1 {
            (r & 0x7F_E000) | (tails[(r as usize >> 3) % tails.len()] & 0x1FFF)
        } else {
            r & 0x7F_FFFF
        };
        bits.push(sign | exp | (mant & 0x7F_FFFF));
    }
    let xb = b.alloc(4 * n as u64, BufKind::Scratch).unwrap();
    b.write(&xb, 0, &host::u32_bytes(&bits)).unwrap();
    let x = View::new(xb, Elem::U32, n as u64);
    let yb = View::new(
        b.alloc(2 * n as u64, BufKind::Scratch).unwrap(),
        Elem::U16,
        n as u64,
    );
    let yh = View::new(
        b.alloc(2 * n as u64, BufKind::Scratch).unwrap(),
        Elem::U16,
        n as u64,
    );
    let mut batch = b.begin();
    b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p,
            inputs: &[Arg::Buf(&x)],
            outputs: &[&yb, &yh],
            grid: [n as u32, 1, 1],
            group: [256, 1, 1],
        },
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();
    let mut gb = vec![0u8; 2 * n];
    let mut gh = vec![0u8; 2 * n];
    b.read(&yb.buf, 0, &mut gb).unwrap();
    b.read(&yh.buf, 0, &mut gh).unwrap();
    let (gb, gh) = (host::bytes_u16(&gb), host::bytes_u16(&gh));
    let (mut bad_b, mut bad_h, mut nan, mut sub) = (0usize, 0usize, 0usize, 0usize);
    let mut first = Vec::new();
    for i in 0..n {
        let v = f32::from_bits(bits[i]);
        if v.is_nan() {
            nan += 1;
            assert!(half::bf16::from_bits(gb[i]).is_nan() && half::f16::from_bits(gh[i]).is_nan());
            continue;
        }
        let wb = if v.is_subnormal() {
            // Measured (E1 T2): the GPU flushes an f32 subnormal to a signed zero before the bf16 conversion; the
            // host keeps it. Pinned here as found; recorded as a departure from V3 in docs/E1-acceptance.md.
            sub += 1;
            if bits[i] >> 31 == 1 { 0x8000 } else { 0x0000 }
        } else {
            half::bf16::from_f32(v).to_bits()
        };
        let wh = half::f16::from_f32(v).to_bits();
        if gb[i] != wb {
            bad_b += 1;
            if first.len() < 8 {
                first.push(format!(
                    "bf16 {:#010x}: gpu {:#06x} host {wb:#06x}",
                    bits[i], gb[i]
                ));
            }
        }
        if gh[i] != wh {
            bad_h += 1;
            if first.len() < 8 {
                first.push(format!(
                    "f16 {:#010x}: gpu {:#06x} host {wh:#06x}",
                    bits[i], gh[i]
                ));
            }
        }
    }
    println!(
        "v3: {n} patterns, {nan} NaN, {sub} f32 subnormal (flushed to signed zero in bf16); mismatches bf16 {bad_b}, f16 {bad_h}"
    );
    assert!(bad_b == 0 && bad_h == 0, "{first:#?}");
}

/// A slow kernel: every thread loops `ITERS` times before writing 101.
fn slow_and_copy(b: &MetalBackend) -> (gpu_rt::MetalPipeline, gpu_rt::MetalPipeline) {
    let slow = def(
        "slow",
        "const uint i = thread_position_in_grid.x;\nfloat v = x[i];\nfor (uint k = 0u; k < uint(ITERS); k++) v = v * 1.0000001f + 1.0f;\ny[i] = (v != v + 1.0e30f || v == v) ? 101.0f : 0.0f;",
        vec!["x"],
        vec!["y"],
    );
    let copy = def(
        "copy",
        "const uint i = thread_position_in_grid.x;\ny[i] = x[i];",
        vec!["x"],
        vec!["y"],
    );
    let ps = b
        .pipeline(
            &slow,
            &Instance {
                templates: &[("ITERS", TemplateValue::Int(40000))],
                inputs: &[(Elem::F32, false)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let pc = b
        .pipeline(
            &copy,
            &Instance {
                templates: &[],
                inputs: &[(Elem::F32, false)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    (ps, pc)
}

fn one(
    b: &MetalBackend,
    batch: &mut gpu_rt::MetalBatch,
    p: &gpu_rt::MetalPipeline,
    x: &View<MetalBackend>,
    y: &View<MetalBackend>,
) {
    b.dispatch(
        batch,
        &Launch {
            pipeline: p,
            inputs: &[Arg::Buf(x)],
            outputs: &[y],
            grid: [x.len as u32, 1, 1],
            group: [256, 1, 1],
        },
    )
    .unwrap();
}

/// Two batches in flight: the second reads what the first wrote (buffers are untracked, so the runtime orders them).
#[test]
fn batches_in_flight_run_in_order() {
    let b = metal().unwrap();
    let (ps, pc) = slow_and_copy(&b);
    let n = 16384usize;
    for _ in 0..5 {
        let x = floats(&b, &vec![1.0; n]);
        let y = View::new(
            b.alloc(4 * n as u64, BufKind::Scratch).unwrap(),
            Elem::F32,
            n as u64,
        );
        let z = View::new(
            b.alloc(4 * n as u64, BufKind::Scratch).unwrap(),
            Elem::F32,
            n as u64,
        );
        let mut a = b.begin();
        one(&b, &mut a, &ps, &x, &y);
        let mut c = b.begin();
        one(&b, &mut c, &pc, &y, &z);
        let ta = b.commit(a);
        let tc = b.commit(c);
        b.wait(tc).unwrap();
        b.wait(ta).unwrap();
        assert!(
            read_f32(&b, &z).iter().all(|&v| v == 101.0),
            "the second batch read stale data"
        );
    }
}

/// A batch dropped unrun does not hold up the batches begun after it.
#[test]
fn dropped_batch_does_not_block_later_ones() {
    let b = metal().unwrap();
    let (_, pc) = slow_and_copy(&b);
    let x = floats(&b, &[3.0; 64]);
    let y = View::new(b.alloc(256, BufKind::Scratch).unwrap(), Elem::F32, 64);
    let mut a = b.begin();
    one(&b, &mut a, &pc, &x, &y);
    let mut c = b.begin();
    one(&b, &mut c, &pc, &x, &y);
    drop(a);
    b.wait(b.commit(c)).unwrap();
    assert_eq!(read_f32(&b, &y), vec![3.0; 64]);
}

/// A batch committed before an earlier-begun one is held back: waiting on it is refused (it could never end); once the
/// earlier one commits, both run in begin order.
#[test]
fn waiting_past_an_unsettled_batch_is_refused() {
    let b = metal().unwrap();
    let (_, pc) = slow_and_copy(&b);
    let x = floats(&b, &[5.0; 64]);
    let y = View::new(b.alloc(256, BufKind::Scratch).unwrap(), Elem::F32, 64);
    let mut a = b.begin();
    one(&b, &mut a, &pc, &x, &y);
    let mut c = b.begin();
    one(&b, &mut c, &pc, &x, &y);
    let tc = b.commit(c);
    assert!(matches!(b.wait(tc), Err(GpuError::BadLaunch(_))));
    b.wait(b.commit(a)).unwrap();
    let mut c2 = b.begin();
    one(&b, &mut c2, &pc, &x, &y);
    let mut a2 = b.begin();
    one(&b, &mut a2, &pc, &x, &y);
    let t_late = b.commit(a2);
    let t_early = b.commit(c2);
    b.wait(t_early).unwrap();
    b.wait(t_late).unwrap();
    let mut d = b.begin();
    one(&b, &mut d, &pc, &x, &y);
    b.wait(b.commit(d)).unwrap();
}

/// A ticket dropped without `wait` blocks until its batch has run: its outputs are complete afterwards.
#[test]
fn dropped_ticket_waits_for_its_batch() {
    let b = metal().unwrap();
    let (ps, _) = slow_and_copy(&b);
    let n = 16384usize;
    let x = floats(&b, &vec![1.0; n]);
    let y = View::new(
        b.alloc(4 * n as u64, BufKind::Scratch).unwrap(),
        Elem::F32,
        n as u64,
    );
    let mut a = b.begin();
    one(&b, &mut a, &ps, &x, &y);
    drop(b.commit(a));
    assert!(read_f32(&b, &y).iter().all(|&v| v == 101.0));
}

/// A view whose offset plus length overflows is refused, not wrapped.
#[test]
fn view_past_the_buffer_is_refused() {
    let b = metal().unwrap();
    let (_, pc) = slow_and_copy(&b);
    let x = floats(&b, &[1.0; 4]);
    let mut bad = x.clone();
    bad.offset = u64::MAX - 7;
    let y = View::new(b.alloc(16, BufKind::Scratch).unwrap(), Elem::F32, 4);
    let mut batch = b.begin();
    let e = b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &pc,
            inputs: &[Arg::Buf(&bad)],
            outputs: &[&y],
            grid: [4, 1, 1],
            group: [4, 1, 1],
        },
    );
    assert!(matches!(e, Err(GpuError::BadLaunch(_))), "{e:?}");
}

/// Regression: many threads submitting >64 batches while an earlier batch stays open and is then
/// dropped unrun must never exhaust `MTLCommandQueue`'s pool or deadlock `MetalBatch::drop`.
#[test]
fn concurrent_threads_behind_open_batch_never_exhaust_command_queue() {
    let b = std::sync::Arc::new(metal().unwrap());
    let held = b.begin();
    let workers: Vec<_> = (0..8)
        .map(|_| {
            let b = std::sync::Arc::clone(&b);
            std::thread::spawn(move || {
                let mut tickets = Vec::with_capacity(12);
                for _ in 0..12 {
                    let batch = b.begin();
                    tickets.push(b.commit(batch));
                }
                for t in tickets {
                    b.wait(t).unwrap();
                }
            })
        })
        .collect();
    std::thread::sleep(std::time::Duration::from_millis(30));
    drop(held);
    for w in workers {
        w.join().unwrap();
    }
}

#[test]
fn metal4_active_and_alloc_uninit() {
    let b = metal().unwrap();
    if b.caps().os_version.0 >= 26 && std::env::var("FERRO_MTL4").as_deref() != Ok("0") {
        assert!(b.is_metal4(), "expected Metal 4 queue on macOS 26+");
    }
    let raw = [1.25f32, -3.5, 42.0, 0.5];
    let bytes = host::encode_f32(Elem::F32, &raw);
    let buf = b
        .alloc_uninit(bytes.len() as u64, BufKind::Weights)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    let v = View::new(buf, Elem::F32, 4);
    assert_eq!(read_f32(&b, &v), raw);
}

#[test]
fn pipeline_hints_and_persistent_barrier_kernel() {
    let b = metal().unwrap();
    let d = def(
        "hinted_scale",
        "const uint i = thread_position_in_grid.x; if (i < n) out[i] = x[i] * 2.0f;",
        vec!["x", "n"],
        vec!["out"],
    );
    let hints = gpu_rt::PipelineHints {
        threadgroup_multiple_of_simd: true,
        required_threads_per_threadgroup: Some([128, 1, 1]),
        max_threads_per_threadgroup: Some(128),
        persistent: false,
    };
    let p = b
        .pipeline_with_hints(
            &d,
            &Instance {
                templates: &[],
                inputs: &[(Elem::F32, false), (Elem::U32, true)],
                outputs: &[Elem::F32],
            },
            hints,
        )
        .unwrap();
    assert_eq!(b.max_group_threads(&p), 128);
    let x = floats(&b, &[3.0; 128]);
    let y = View::new(b.alloc(128 * 4, BufKind::Scratch).unwrap(), Elem::F32, 128);
    let mut batch = b.begin();
    b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p,
            inputs: &[Arg::Buf(&x), Arg::scalar_u32(128)],
            outputs: &[&y],
            grid: [128, 1, 1],
            group: [128, 1, 1],
        },
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();
    assert_eq!(read_f32(&b, &y), vec![6.0; 128]);

    // On macOS 27+, verify persistent kernel pipeline compiles and runs cross-TG coherent barriers.
    if b.caps().os_version.0 >= 27 {
        let pd = def(
            "pers_barrier_check",
            r#"
const uint tgid = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint tpg = threads_per_threadgroup.x;
device coherent(device) float* b0 = (device coherent(device) float*)buf0;
device coherent(device) float* b1 = (device coherent(device) float*)buf1;
device coherent(device) atomic_uint* sy = (device coherent(device) atomic_uint*)sync_buf;
const uint tot = n_tgs * tpg;
const uint base = tgid * tpg + tid;
for (uint s = 0u; s < stages; ++s) {
    device coherent(device) float* src = (s & 1u) ? b1 : b0;
    device coherent(device) float* dst = (s & 1u) ? b0 : b1;
    for (uint i = base; i < n; i += tot) {
        dst[i] = src[(i + 7u) % n] + 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        uint old = atomic_fetch_add_explicit(&sy[0], 1u, memory_order_acq_rel, mem_flags::mem_device);
        uint tgt = s + 1u;
        if (old + 1u == n_tgs) {
            atomic_store_explicit(&sy[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&sy[1], tgt, memory_order_release, mem_flags::mem_device);
        } else {
            while (atomic_load_explicit(&sy[1], memory_order_acquire, mem_flags::mem_device) < tgt) {}
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
}
"#,
            vec!["n", "stages", "n_tgs"],
            vec!["buf0", "buf1", "sync_buf"],
        );
        let ph = gpu_rt::PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([64, 1, 1]),
            max_threads_per_threadgroup: Some(64),
            persistent: true,
        };
        let pp = b
            .pipeline_with_hints(
                &pd,
                &Instance {
                    templates: &[],
                    inputs: &[(Elem::U32, true), (Elem::U32, true), (Elem::U32, true)],
                    outputs: &[Elem::F32, Elem::F32, Elem::U32],
                },
                ph,
            )
            .unwrap();
        let b0 = View::new(b.alloc(512 * 4, BufKind::Scratch).unwrap(), Elem::F32, 512);
        let b1 = View::new(b.alloc(512 * 4, BufKind::Scratch).unwrap(), Elem::F32, 512);
        let sy = View::new(b.alloc(64, BufKind::Scratch).unwrap(), Elem::U32, 16);
        let mut batch = b.begin();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &pp,
                inputs: &[
                    Arg::scalar_u32(512),
                    Arg::scalar_u32(32),
                    Arg::scalar_u32(8),
                ],
                outputs: &[&b0, &b1, &sy],
                grid: [8 * 64, 1, 1],
                group: [64, 1, 1],
            },
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
        // Even stage count (32) lands in b0.
        assert_eq!(read_f32(&b, &b0), vec![32.0; 512]);
    }
}

#[test]
fn dispatch_indirect_runs_gpu_computed_grid() {
    let b = metal().unwrap();
    // Kernel 1 writes threadgroup counts `[5, 1, 1]` into `args`.
    let plan = def(
        "write_indirect",
        "if (thread_position_in_grid.x == 0u) { args[0] = tg_x; args[1] = 1u; args[2] = 1u; }",
        vec!["tg_x"],
        vec!["args"],
    );
    let fill = def(
        "indirect_fill",
        "const uint i = thread_position_in_grid.x; out[i] = float(threadgroup_position_in_grid.x + 1u);",
        vec![],
        vec!["out"],
    );
    let p_plan = b
        .pipeline(
            &plan,
            &Instance {
                templates: &[],
                inputs: &[(Elem::U32, true)],
                outputs: &[Elem::U32],
            },
        )
        .unwrap();
    let p_fill = b
        .pipeline(
            &fill,
            &Instance {
                templates: &[],
                inputs: &[],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let args = View::new(b.alloc(16, BufKind::Scratch).unwrap(), Elem::U32, 4);
    let out = View::new(b.alloc(256 * 4, BufKind::Scratch).unwrap(), Elem::F32, 256);
    let mut batch = b.begin();
    b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p_plan,
            inputs: &[Arg::scalar_u32(5)],
            outputs: &[&args],
            grid: [1, 1, 1],
            group: [1, 1, 1],
        },
    )
    .unwrap();
    b.dispatch_indirect(
        &mut batch,
        &gpu_rt::IndirectLaunch {
            pipeline: &p_fill,
            inputs: &[],
            outputs: &[&out],
            indirect: &args,
            group: [32, 1, 1],
        },
    )
    .unwrap();
    let st = b.wait(b.commit(batch)).unwrap();
    assert_eq!(st.dispatches, 2);
    assert_eq!(
        st.barriers, 1,
        "reading GPU-written indirect buffer inserts a barrier"
    );
    let got = read_f32(&b, &out);
    for tg in 0..5usize {
        for lane in 0..32usize {
            assert_eq!(got[tg * 32 + lane], (tg + 1) as f32);
        }
    }
    for &v in &got[160..] {
        assert_eq!(v, 0.0, "untouched tail beyond indirect grid stays 0");
    }
}

#[test]
fn metal4_constant_ring_overflow_handles_large_batches() {
    let b = metal().unwrap();
    let add_s = def(
        "add_scalar_acc",
        "if (thread_position_in_grid.x == 0u) out[0] = out[0] + v;",
        vec!["v"],
        vec!["out"],
    );
    let p = b
        .pipeline(
            &add_s,
            &Instance {
                templates: &[],
                inputs: &[(Elem::F32, true)],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let out = View::new(b.alloc(16, BufKind::Scratch).unwrap(), Elem::F32, 4);
    // 9,000 dispatches x 16 B aligned scalar = 144 KiB > 128 KiB initial constant ring!
    let mut batch = b.begin();
    for _ in 0..9000 {
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &p,
                inputs: &[Arg::scalar_f32(1.0)],
                outputs: &[&out],
                grid: [1, 1, 1],
                group: [1, 1, 1],
            },
        )
        .unwrap();
    }
    b.wait(b.commit(batch)).unwrap();
    assert_eq!(read_f32(&b, &out)[0], 9000.0);
}

#[test]
fn gpu_address_pointer_table_and_persistent_coherent_grid_barrier() {
    let b = metal().unwrap();
    if b.caps().os_version.0 < 27 {
        return;
    }
    let n_tgs: u32 = 8;
    let tg_size: u32 = 64;
    let k = KernelDef {
        name: "persist_ptr_barrier",
        lang: Lang::Msl,
        header: "struct PtrDesc { uint64_t src_addr; uint32_t n_tgs; uint32_t _pad; };\n".into(),
        body: r#"
const device PtrDesc* d = reinterpret_cast<const device PtrDesc*>(desc);
const device float* src = reinterpret_cast<const device float*>(d->src_addr);
device coherent(device) float* wk = reinterpret_cast<device coherent(device) float*>(work);
device coherent(device) atomic_uint* sy = reinterpret_cast<device coherent(device) atomic_uint*>(sync);
const uint tgid = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint nt = d->n_tgs;
uint sense = 0u;

if (tid == 0u) {
  wk[tgid] = src[tgid];
}
// Sense-reversing grid barrier #1
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
if (tid == 0u) {
  const uint next_s = sense ^ 1u;
  const uint prev = atomic_fetch_add_explicit(&sy[0], 1u, memory_order_acq_rel, mem_flags::mem_device);
  if (prev + 1u == nt) {
    atomic_store_explicit(&sy[0], 0u, memory_order_relaxed, mem_flags::mem_device);
    atomic_store_explicit(&sy[1], next_s, memory_order_release, mem_flags::mem_device);
  } else {
    while (atomic_load_explicit(&sy[1], memory_order_acquire, mem_flags::mem_device) != next_s) {}
  }
}
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
sense ^= 1u;

// Every TG reads a DIFFERENT TG's coherent write and writes back to out.
if (tid == 0u) {
  const uint peer = (tgid + 1u) % nt;
  out[tgid] = wk[tgid] + wk[peer];
}
"#
        .into(),
        inputs: vec!["desc"],
        outputs: vec!["work", "sync", "out"],
    };
    let hints = gpu_rt::PipelineHints {
        threadgroup_multiple_of_simd: true,
        required_threads_per_threadgroup: Some([tg_size, 1, 1]),
        max_threads_per_threadgroup: Some(tg_size),
        persistent: true,
    };
    let p = b
        .pipeline_with_hints(
            &k,
            &Instance {
                templates: &[],
                inputs: &[(Elem::U8, false)],
                outputs: &[Elem::F32, Elem::U32, Elem::F32],
            },
            hints,
        )
        .unwrap();

    let src_vals: Vec<f32> = (0..n_tgs).map(|i| (i + 1) as f32 * 10.0).collect();
    let src = floats(&b, &src_vals);
    let src_addr = src.gpu_address(&b).expect("Metal gpu_address");
    let mut desc_bytes = [0u8; 16];
    desc_bytes[0..8].copy_from_slice(&src_addr.to_le_bytes());
    desc_bytes[8..12].copy_from_slice(&n_tgs.to_le_bytes());
    let desc_buf = b.alloc(16, BufKind::Scratch).unwrap();
    b.write(&desc_buf, 0, &desc_bytes).unwrap();
    let desc = View::new(desc_buf, Elem::U8, 16);
    let work = View::new(
        b.alloc(u64::from(n_tgs) * 4, BufKind::Scratch).unwrap(),
        Elem::F32,
        u64::from(n_tgs),
    );
    let sync = View::new(b.alloc(8, BufKind::Scratch).unwrap(), Elem::U32, 2);
    let out = View::new(
        b.alloc(u64::from(n_tgs) * 4, BufKind::Scratch).unwrap(),
        Elem::F32,
        u64::from(n_tgs),
    );

    let mut batch = b.begin();
    b.keep(&mut batch, Box::new(src.buf.clone()));
    b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &p,
            inputs: &[Arg::Buf(&desc)],
            outputs: &[&work, &sync, &out],
            grid: [n_tgs * tg_size, 1, 1],
            group: [tg_size, 1, 1],
        },
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();

    let got = read_f32(&b, &out);
    for i in 0..n_tgs as usize {
        let want = src_vals[i] + src_vals[(i + 1) % n_tgs as usize];
        assert_eq!(got[i], want, "persistent coherent mismatch at tg={i}");
    }
}
