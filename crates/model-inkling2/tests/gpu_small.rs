//! : Inkling's small GPU ops against the FP64 twin (`model_inkling2::twin`): the static and dynamic
//! short convs and their tails, the message gate (with `ops`' matmul for its three linears), τ, the unit RMS per
//! head. And the row rule: a row's bytes do not depend on how many rows share the launch.

#![cfg(target_os = "macos")]

mod gpu;

use gpu::*;
use gpu_rt::Elem;
use model_inkling2::small::{self, Conv};
use model_inkling2::twin::math::Mat;
use model_inkling2::twin::{self, weights::MsgGate};
use ops::PlainWeight;

const BAR: f64 = 2e-6;

fn mat(rows: usize, cols: usize, v: &[f32]) -> Mat {
    Mat {
        rows,
        cols,
        data: f64s(v),
    }
}

#[test]
fn static_conv_and_tail_match_the_twin() {
    for (c, t) in [(1024usize, 1usize), (2304, 7), (128, 33)] {
        let k = 4usize;
        let x = values(c as u64 + t as u64, t * c, Elem::F32, 1.0);
        let tail = values(c as u64 * 3, (k - 1) * c, Elem::F32, 1.0);
        let w = values(7, c * k, Elem::BF16, 0.5);
        let (xv, tv, wv) = (
            upload(Elem::F32, &x),
            upload(Elem::F32, &tail),
            upload(Elem::BF16, &w),
        );
        let out = zeros(Elem::F32, t * c);
        run(|b| {
            small::short_conv(
                kit(),
                b,
                Conv::Static { w: &wv },
                &tv,
                &xv,
                t as u32,
                c as u32,
                k as u32,
                &out,
            )
            .unwrap();
            small::tail_advance(kit(), b, &tv, &xv, t as u32, c as u32, k as u32).unwrap();
        });
        let mut ttail = rows64(&tail, c);
        let want = twin::static_conv(&rows64(&x, c), &mut ttail, &mat(c, k, &w), false);
        let r = rel_rms(&read_f32(&out), &want.concat());
        assert!(r <= BAR, "static conv C{c} T{t}: {r:e}");
        // The tail is a copy: exact.
        assert_eq!(
            f64s(&read_f32(&tv)),
            ttail.concat(),
            "static tail C{c} T{t}"
        );
        // The tap order matters (U3): the reversed twin is far away.
        let mut t2 = rows64(&tail, c);
        let rev = twin::static_conv(&rows64(&x, c), &mut t2, &mat(c, k, &w), true);
        assert!(rel_rms(&read_f32(&out), &rev.concat()) > 1e-2);
    }
}

#[test]
fn dynamic_conv_and_tail_match_the_twin() {
    for (heads, c, t) in [(8usize, 1024usize, 1usize), (8, 1024, 5), (2, 32, 9)] {
        let k = 4usize;
        let x = values(c as u64 + t as u64, t * c, Elem::F32, 1.0);
        let tail = values(c as u64 * 5, (k - 1) * c, Elem::F32, 1.0);
        let sw = values(11, k * c, Elem::BF16, 0.5);
        let proj = values(13, t * heads * k, Elem::F32, 0.5);
        let (xv, tv, sv, pv) = (
            upload(Elem::F32, &x),
            upload(Elem::F32, &tail),
            upload(Elem::BF16, &sw),
            upload(Elem::F32, &proj),
        );
        let out = zeros(Elem::F32, t * c);
        let conv = Conv::Dynamic {
            w: &sv,
            proj: &pv,
            heads: heads as u32,
        };
        run(|b| {
            small::short_conv(kit(), b, conv, &tv, &xv, t as u32, c as u32, k as u32, &out)
                .unwrap();
            small::tail_advance(kit(), b, &tv, &xv, t as u32, c as u32, k as u32).unwrap();
        });
        let mut ttail = rows64(&tail, c);
        let want = twin::dynamic_conv(
            &rows64(&x, c),
            &rows64(&proj, heads * k),
            &mut ttail,
            &mat(k, c, &sw),
            heads,
            false,
        );
        let r = rel_rms(&read_f32(&out), &want.concat());
        assert!(r <= BAR, "dynamic conv H{heads} C{c} T{t}: {r:e}");
        assert_eq!(f64s(&read_f32(&tv)), ttail.concat(), "dynamic tail");
        let mut t2 = rows64(&tail, c);
        let rev = twin::dynamic_conv(
            &rows64(&x, c),
            &rows64(&proj, heads * k),
            &mut t2,
            &mat(k, c, &sw),
            heads,
            true,
        );
        assert!(rel_rms(&read_f32(&out), &rev.concat()) > 1e-2);
    }
}

fn mkconv<'a>(dynamic: bool, sv: &'a V, wv: &'a V, p: &'a V, heads: u32) -> Conv<'a, B> {
    if dynamic {
        Conv::Dynamic {
            w: sv,
            proj: p,
            heads,
        }
    } else {
        Conv::Static { w: wv }
    }
}

#[test]
fn conv_rows_one_at_a_time_give_the_bytes_of_one_launch() {
    let (c, t, k, heads) = (1024usize, 8usize, 4usize, 8usize);
    let x = values(1, t * c, Elem::F32, 1.0);
    let sw = values(2, k * c, Elem::BF16, 0.5);
    let wst = values(3, c * k, Elem::BF16, 0.5);
    let proj = values(4, t * heads * k, Elem::F32, 0.5);
    let (xv, sv, wv, pv) = (
        upload(Elem::F32, &x),
        upload(Elem::BF16, &sw),
        upload(Elem::BF16, &wst),
        upload(Elem::F32, &proj),
    );
    for dynamic in [false, true] {
        let tail = zeros(Elem::F32, (k - 1) * c);
        let all = zeros(Elem::F32, t * c);
        let pv2 = pv.clone();
        run(|b| {
            small::short_conv(
                kit(),
                b,
                mkconv(dynamic, &sv, &wv, &pv2, heads as u32),
                &tail,
                &xv,
                t as u32,
                c as u32,
                k as u32,
                &all,
            )
            .unwrap()
        });
        let mut one = Vec::new();
        for r in 0..t {
            let xr = xv.slice((r * c) as u64, c as u64);
            let pr = pv.slice((r * heads * k) as u64, (heads * k) as u64);
            let o = zeros(Elem::F32, c);
            run(|b| {
                small::short_conv(
                    kit(),
                    b,
                    mkconv(dynamic, &sv, &wv, &pr, heads as u32),
                    &tail,
                    &xr,
                    1,
                    c as u32,
                    k as u32,
                    &o,
                )
                .unwrap();
                small::tail_advance(kit(), b, &tail, &xr, 1, c as u32, k as u32).unwrap();
            });
            one.extend(read_bytes(&o));
        }
        assert_eq!(one, read_bytes(&all), "dynamic {dynamic}");
    }
}

#[test]
fn message_gate_matches_the_twin() {
    let (d, rank, rows) = (2304usize, 64usize, 3usize);
    let h = values(1, rows * d, Elem::F32, 1.0);
    let m = values(2, rows * d, Elem::F32, 1.5);
    let dw = values(3, rank * 2 * d, Elem::BF16, 0.02);
    let fw = values(4, d * rank, Elem::BF16, 0.2);
    let gw = values(5, d * rank, Elem::BF16, 0.2);
    let (hv, mv) = (upload(Elem::F32, &h), upload(Elem::F32, &m));
    let pw = |v: &[f32], o: usize, i: usize| PlainWeight {
        w: upload(Elem::BF16, v),
        groups: 1,
        out_features: o as u32,
        in_features: i as u32,
    };
    let (dp, fp, gp) = (pw(&dw, rank, 2 * d), pw(&fw, d, rank), pw(&gw, d, rank));
    let cat = zeros(Elem::F32, rows * 2 * d);
    let dd = zeros(Elem::F32, rows * rank);
    let f = zeros(Elem::F32, rows * d);
    let g = zeros(Elem::F32, rows * d);
    let out = zeros(Elem::F32, rows * d);
    run(|b| {
        small::msg_gate_in(kit(), b, &hv, &mv, rows as u32, d as u32, 1e-6, &cat).unwrap();
        kit().ops.matmul(b, &dp, &cat, rows as u32, &dd).unwrap();
        kit().ops.matmul(b, &fp, &dd, rows as u32, &f).unwrap();
        kit().ops.matmul(b, &gp, &dd, rows as u32, &g).unwrap();
        small::msg_gate_out(kit(), b, &f, &g, &hv, &mv, &out).unwrap();
    });
    let gate = MsgGate {
        down: mat(rank, 2 * d, &dw),
        forget: mat(d, rank, &fw),
        gain: mat(d, rank, &gw),
    };
    let mut want = Vec::new();
    let mut want_cat = Vec::new();
    for r in 0..rows {
        let (hr, mr) = (f64s(&h[r * d..(r + 1) * d]), f64s(&m[r * d..(r + 1) * d]));
        want.extend(twin::msg_gate(&gate, &hr, &mr));
        want_cat.extend(twin::math::rms(&hr, 1e-6));
        want_cat.extend(twin::math::rms(&mr, 1e-6));
    }
    let rc = rel_rms(&read_f32(&cat), &want_cat);
    let ro = rel_rms(&read_f32(&out), &want);
    assert!(rc <= BAR, "message gate input: {rc:e}");
    assert!(ro <= 1e-5, "message gate: {ro:e}");
    eprintln!("message gate: input {rc:.2e}, output {ro:.2e}");

    // Verify fused prefill NAX message gate against the FP64 twin + 0-ULP chunk invariance.
    let dd_p = zeros(Elem::F32, rows * rank);
    let out_p = zeros(Elem::F32, rows * d);
    run(|b| {
        small::msg_gate_down_prefill(
            kit(),
            b,
            &hv,
            &mv,
            &dp.w,
            rows as u32,
            1,
            d as u32,
            rank as u32,
            1e-6,
            &dd_p,
        )
        .unwrap();
        small::msg_gate_apply_prefill(
            kit(),
            b,
            &dd_p,
            &fp.w,
            &gp.w,
            &hv,
            &mv,
            rows as u32,
            1,
            d as u32,
            rank as u32,
            &out_p,
        )
        .unwrap();
    });
    let ro_p = rel_rms(&read_f32(&out_p), &want);
    assert!(ro_p <= 1e-5, "message gate prefill nax: {ro_p:e}");
    let mut one_bytes = Vec::new();
    for r in 0..rows {
        let hr = hv.slice((r * d) as u64, d as u64);
        let mr = mv.slice((r * d) as u64, d as u64);
        let ddr = zeros(Elem::F32, rank);
        let or = zeros(Elem::F32, d);
        run(|b| {
            small::msg_gate_down_prefill(
                kit(),
                b,
                &hr,
                &mr,
                &dp.w,
                1,
                1,
                d as u32,
                rank as u32,
                1e-6,
                &ddr,
            )
            .unwrap();
            small::msg_gate_apply_prefill(
                kit(),
                b,
                &ddr,
                &fp.w,
                &gp.w,
                &hr,
                &mr,
                1,
                1,
                d as u32,
                rank as u32,
                &or,
            )
            .unwrap();
        });
        one_bytes.extend(read_bytes(&or));
    }
    assert_eq!(
        one_bytes,
        read_bytes(&out_p),
        "message gate prefill nax 1-row vs multi-row 0-ULP"
    );
}

#[test]
fn tau_matches_the_formula_across_8192() {
    let (alpha, n_floor) = (0.1f32, 8192.0f32);
    for pos0 in [0u32, 8180, 8191, 100_000, 262_100] {
        let rows = 20u32;
        let out = zeros(Elem::F32, rows as usize);
        run(|b| small::tau(kit(), b, pos0, rows, alpha, n_floor, &out).unwrap());
        let got = read_f32(&out);
        for (r, g) in got.iter().enumerate() {
            let pos = f64::from(pos0) + r as f64;
            let want = 1.0 + 0.1 * ((pos + 1.0) / 8192.0).max(1.0).ln();
            assert!(
                (f64::from(*g) - want).abs() <= 2e-7 * want,
                "tau at {pos}: {g} vs {want}"
            );
            if pos + 1.0 <= 8192.0 {
                assert_eq!(*g, 1.0, "tau is exactly 1 up to position 8191");
            }
        }
    }
}

#[test]
fn rms_per_head_matches_the_twin() {
    let (rows, heads, hd) = (5usize, 8usize, 128usize);
    let x = values(9, rows * heads * hd, Elem::F32, 3.0);
    let xv = upload(Elem::F32, &x);
    let out = zeros(Elem::F32, x.len());
    run(|b| {
        small::rms_per_head(
            kit(),
            b,
            &xv,
            rows as u32,
            heads as u32,
            hd as u32,
            1e-6,
            &out,
        )
        .unwrap()
    });
    let want: Vec<f64> = x
        .chunks(hd)
        .flat_map(|h| twin::math::rms(&f64s(h), 1e-6))
        .collect();
    let r = rel_rms(&read_f32(&out), &want);
    assert!(r <= BAR, "rms per head: {r:e}");
}
