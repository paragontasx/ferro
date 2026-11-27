//! Plan N Option A Task 1: full `Moe` native routed layer (`NVFP4`, `MXFP8` normal 2-plane half,
//! and `MXFP8` wide-row 3-plane bfloat) with `Elem::F32` activations via `forward_native_decode_fused`
//! and `forward_native` (decode and sorted prefill), checked against an unrounded CPU `f64` oracle
//! and strict 0-ULP decode == verify across M=1..=16.

#![cfg(target_os = "macos")]

mod packkit;

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::HrnaxPack;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts, MoeConvSlice, Phase};
use hrnax_ref::SplitMix64;
use model_common::{Cx, Uploader};
use model_inkling2::HrnaxPackSource;
use model_inkling2::config::Config;
use model_inkling2::moe::{Moe, MoeSpec, ROUTER_EPS};
use model_inkling2::toypack::{toy_hrnax_v3_config_json, toy_n0_layout, write_toy_hrnax_v3_pack};
use model_inkling2::twin::{TextConfig, Weights as TwinWeights};
use ops::Ops;
use serde_json::Value;

type B = MetalBackend;

/// Layer 3 has wide MXFP8 rows (span > 15 -> 3-plane bfloat prefill); layers 0..=2 use 2-plane half.
const WIDE: [u32; 1] = [3];
const F32_BAR: f64 = 5e-6;

fn fresh_cx() -> (Arc<B>, Cx<B>) {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    (b, Cx::new(ops).with_hrnax(hrnax))
}

fn upload_f32(b: &B, data: &[f32]) -> View<B> {
    let raw = host::encode_f32(Elem::F32, data);
    let buf = b.alloc(raw.len() as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &raw).unwrap();
    View::new(buf, Elem::F32, data.len() as u64)
}

fn alloc_f32(b: &B, len: usize) -> View<B> {
    let buf = b.alloc((len * 4) as u64, BufKind::Scratch).unwrap();
    View::new(buf, Elem::F32, len as u64)
}

fn read_bytes(b: &B, v: &View<B>) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut out).unwrap();
    out
}

fn read_f32(b: &B, v: &View<B>) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(b, v))
}

fn rel_rms(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s) = (0.0f64, 0.0f64);
    for (&x, &y) in got.iter().zip(want) {
        let x = f64::from(x);
        e += (x - y) * (x - y);
        s += y * y;
    }
    (e / s.max(1e-300)).sqrt()
}

fn rand_f32(rng: &mut SplitMix64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let u = (rng.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Unrounded CPU `f64` oracle of the full Inkling 2 routed MoE layer (router + native experts).
fn oracle_layer_moe(
    tc: &TextConfig,
    tw: &TwinWeights,
    layer: usize,
    x: &[f32],
    rows: usize,
) -> Vec<f64> {
    let lw = &tw.layers[layer];
    let h = tc.hidden;
    let inter = tc.inter;
    let e = tc.experts;
    let top = tc.topk;
    let mut out = vec![0.0f64; rows * h];
    for r in 0..rows {
        let xr: Vec<f64> = x[r * h..(r + 1) * h]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        // Sigmoid router: scores = sigmoid(W_gate · x), rank by score + bias, weights from raw scores.
        let mut scores = vec![0.0f64; e];
        let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(e);
        for (ex, score) in scores.iter_mut().enumerate() {
            let dot: f64 = lw.router.row(ex).iter().zip(&xr).map(|(w, v)| w * v).sum();
            let s = 1.0 / (1.0 + (-dot).exp());
            *score = s;
            ranked.push((ex, s + lw.router_bias[ex]));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let sum: f64 = ranked[..top].iter().map(|&(ex, _)| scores[ex]).sum();
        let denom = sum + f64::from(ROUTER_EPS);
        for &(ex, _) in &ranked[..top] {
            let wk = (scores[ex] / denom) * tc.route_scale;
            let ew = &lw.experts[ex];
            let mut mid = vec![0.0f64; inter];
            for (j, mv) in mid.iter_mut().enumerate() {
                let g: f64 = ew.gate.row(j).iter().zip(&xr).map(|(w, v)| w * v).sum();
                let u: f64 = ew.up.row(j).iter().zip(&xr).map(|(w, v)| w * v).sum();
                let gc = (g / tc.gate_cap).tanh() * tc.gate_cap;
                let uc = (u / tc.up_cap).tanh() * tc.up_cap;
                *mv = gc * (1.0 / (1.0 + (-g).exp())) * uc;
            }
            for c in 0..h {
                let dn: f64 = ew.down.row(c).iter().zip(&mid).map(|(w, v)| w * v).sum();
                out[r * h + c] += wk * dn;
            }
        }
    }
    out
}

#[test]
fn native_moe_f32_decode_verify_and_prefill_match_f64_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_n0_layout();
    write_toy_hrnax_v3_pack(dir.path(), 901, &layout, &WIDE).unwrap();
    let raw = toy_hrnax_v3_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    assert!(pack.admission().ok(), "{:?}", pack.summary());
    let tw = packkit::dequant_pack_to_twin(&tc, &pack);
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();

    let (b, cx) = fresh_cx();
    let up = Uploader::new(Arc::clone(&b));
    let spec = MoeSpec {
        experts: tc.experts as u32,
        hidden: tc.hidden as u32,
        inter: tc.inter as u32,
        top: tc.topk as u32,
        route_scale: tc.route_scale as f32,
        gate_cap: tc.gate_cap as f32,
        up_cap: tc.up_cap as f32,
    };

    let mut rng = SplitMix64::new(0xF32_0001);
    let h = tc.hidden;
    let hu = h as u64;

    // Test every native layer in the toy pack:
    // L0-1 NVFP4 (2-plane half), L2 MXFP8 normal (2-plane half), L3 MXFP8 wide (3-plane bfloat).
    for layer in 0..tc.layers {
        let mlp = format!("model.llm.layers.{layer}.mlp");
        let moe = Moe::load(&src, &up, &cx, &mlp, &spec).unwrap();
        assert!(moe.is_native(), "layer {layer} must be native");

        // 1. Decode M=1 vs M=2, 4, 8, 16 (fused conv + resid) -> strict 0-ULP + f64 oracle.
        let dec_rows = 16usize;
        let x_dec_v = rand_f32(&mut rng, dec_rows * h, 0.8);
        let x_dec = upload_f32(&b, &x_dec_v);
        let want_dec = oracle_layer_moe(&tc, &tw, layer, &x_dec_v, dec_rows);

        let out1 = alloc_f32(&b, h);
        let mut m1_rows = Vec::new();
        for r in 0..dec_rows {
            let mut batch = b.begin();
            let xr = x_dec.slice(r as u64 * hu, hu);
            moe.forward_native(&cx, &mut batch, &xr, &xr, 1, Phase::Decode, &out1)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            m1_rows.push(read_bytes(&b, &out1));
        }
        let m1_f32 = host::decode_f32(Elem::F32, &m1_rows.concat());
        let ed = rel_rms(&m1_f32, &want_dec);
        eprintln!("layer {layer} Moe F32 decode M=1 vs f64 oracle: rel_rms {ed:.3e}");
        assert!(ed <= F32_BAR, "layer {layer} F32 decode rel {ed:.3e}");

        // Fused decode + conv + resid at M=1, 2, 4, 8, 16: staged `pend` byte-equal to M=1 unfused.
        let ck = 4u32;
        let tail_v = rand_f32(&mut rng, (ck as usize - 1) * h, 0.5);
        let cw_v = rand_f32(&mut rng, ck as usize * h, 0.4);
        let res_v = rand_f32(&mut rng, dec_rows * h, 1.0);
        let tail = upload_f32(&b, &tail_v);
        let cw = upload_f32(&b, &cw_v);
        let resid = upload_f32(&b, &res_v);
        let div = f64::from(ck + 1).sqrt() as f32;
        for m in [1usize, 2, 4, 8, 16] {
            let out = alloc_f32(&b, m * h);
            let pend = alloc_f32(&b, m * h);
            let xm = x_dec.slice(0, (m * h) as u64);
            let rm = resid.slice(0, (m * h) as u64);
            let mut batch = b.begin();
            let sl = MoeConvSlice {
                row_off: 0,
                rows: m as u32,
                tail: &tail,
                conv_w: &cw,
                resid: &rm,
                pending: Some(&pend),
                conv_src: None,
                out: &out,
                conv_k: ck,
                conv_div: div,
            };
            moe.forward_native_decode_fused(&cx, &mut batch, &xm, &xm, m as u32, &[sl])
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            assert_eq!(
                read_bytes(&b, &pend),
                m1_rows[..m].concat(),
                "layer {layer} F32 fused M={m} differs from M=1"
            );
            if m == dec_rows {
                let keep = ck as usize - 1;
                let mut want_fused = vec![0.0f64; dec_rows * h];
                for t in 0..dec_rows {
                    for c in 0..h {
                        let mut acc = 0.0;
                        for j in 0..ck as usize {
                            let s = t + j;
                            let val = if s < keep {
                                f64::from(tail_v[s * h + c])
                            } else {
                                want_dec[(s - keep) * h + c]
                            };
                            acc += f64::from(cw_v[c * ck as usize + j]) * val;
                        }
                        want_fused[t * h + c] = f64::from(res_v[t * h + c])
                            + (acc + want_dec[t * h + c]) / f64::from(div);
                    }
                }
                let ef = rel_rms(&read_f32(&b, &out), &want_fused);
                eprintln!("layer {layer} Moe F32 fused conv M=16 vs f64 oracle: rel_rms {ef:.3e}");
                assert!(ef <= F32_BAR, "layer {layer} F32 fused rel {ef:.3e}");
            }
        }

        // 2. Sorted prefill (80 rows) with F32 activations: multi-plane vs unrounded f64 oracle
        //    AND vs F32 decode.
        let pf_rows = 80usize;
        let x_pf_v = rand_f32(&mut rng, pf_rows * h, 0.8);
        let x_pf = upload_f32(&b, &x_pf_v);
        let out_pf = alloc_f32(&b, pf_rows * h);
        let out_dc = alloc_f32(&b, pf_rows * h);
        {
            let mut batch = b.begin();
            moe.forward_native(
                &cx,
                &mut batch,
                &x_pf,
                &x_pf,
                pf_rows as u32,
                Phase::Prefill,
                &out_pf,
            )
            .unwrap();
            moe.forward_native(
                &cx,
                &mut batch,
                &x_pf,
                &x_pf,
                pf_rows as u32,
                Phase::Decode,
                &out_dc,
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();
        }
        let got_pf = read_f32(&b, &out_pf);
        let got_dc: Vec<f64> = read_f32(&b, &out_dc).into_iter().map(f64::from).collect();
        let want_pf = oracle_layer_moe(&tc, &tw, layer, &x_pf_v, pf_rows);
        let ep = rel_rms(&got_pf, &want_pf);
        let epd = rel_rms(&got_pf, &got_dc);
        eprintln!(
            "layer {layer} Moe F32 prefill (80 rows): vs f64 oracle {ep:.3e}, vs F32 decode {epd:.3e}"
        );
        assert!(
            ep <= F32_BAR,
            "layer {layer} F32 prefill oracle rel {ep:.3e}"
        );
        assert!(
            epd <= F32_BAR,
            "layer {layer} F32 prefill vs decode rel {epd:.3e}"
        );
    }
}
