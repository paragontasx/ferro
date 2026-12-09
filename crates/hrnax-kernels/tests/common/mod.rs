//! Shared helpers for `hrnax-kernels` Metal GPU parity and 0-ULP invariance tests.

#![allow(dead_code)]

pub mod n0;

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, View};
use hrnax_format::Tier;
use hrnax_kernels::{HrnaxDenseLinear, HrnaxExpertBank, HrnaxKernels, HwClass, KernelOpts};
use hrnax_ref::{
    SplitMix64, encode_f16_le, f16_round_f64, full_row_rotate_f64, matmul_row_f64, pack_i4_le,
    quantize_row_i4, quantize_row_i8, row_mid_riser_scalar_f64,
};

pub fn backend() -> Arc<MetalBackend> {
    Arc::new(gpu_rt::metal().expect("open Metal backend"))
}

pub fn kernels(b: &Arc<MetalBackend>, force: Option<HwClass>) -> HrnaxKernels<MetalBackend> {
    HrnaxKernels::new(Arc::clone(b), KernelOpts { force_class: force }).expect("init HrnaxKernels")
}

pub fn upload_bytes(b: &MetalBackend, elem: Elem, bytes: &[u8]) -> View<MetalBackend> {
    let buf = b
        .alloc((bytes.len() as u64).max(4), BufKind::Weights)
        .expect("alloc");
    if !bytes.is_empty() {
        b.write(&buf, 0, bytes).expect("write");
    }
    View::new(buf, elem, (bytes.len() / elem.size()) as u64)
}

pub fn upload_f32(b: &MetalBackend, elem: Elem, vals: &[f32]) -> View<MetalBackend> {
    let bytes = host::encode_f32(elem, vals);
    upload_bytes(b, elem, &bytes)
}

pub fn upload_u32(b: &MetalBackend, vals: &[u32]) -> View<MetalBackend> {
    let bytes = host::u32_bytes(vals);
    upload_bytes(b, Elem::U32, &bytes)
}

pub fn upload_i32(b: &MetalBackend, vals: &[i32]) -> View<MetalBackend> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(b, Elem::I32, &bytes)
}

pub fn alloc_out(b: &MetalBackend, elem: Elem, len: usize) -> View<MetalBackend> {
    let bytes = (len * elem.size()) as u64;
    let buf = b.alloc(bytes.max(4), BufKind::Scratch).expect("alloc out");
    View::new(buf, elem, len as u64)
}

pub fn read_raw(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut out).expect("read");
    out
}

pub fn read_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
    host::decode_f32(v.elem, &read_raw(b, v))
}

pub fn rand_normal_f32(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (rng.normal_f64() as f32) * scale)
        .collect()
}

pub fn rand_su_f64(rng: &mut SplitMix64, len: usize) -> Vec<f64> {
    (0..len)
        .map(|_| {
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            let mag = 0.5 + ((rng.next_u64() >> 40) as f64 / (1u64 << 24) as f64);
            f16_round_f64(sign * mag)
        })
        .collect()
}

pub fn round_elem_f64(elem: Elem, vals: &[f32]) -> Vec<f64> {
    let bytes = host::encode_f32(elem, vals);
    host::decode_f32(elem, &bytes)
        .into_iter()
        .map(f64::from)
        .collect()
}

pub fn rel_rms(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite(), "non-finite GPU output {g}");
        let d = f64::from(g) - w;
        err2 += d * d;
        ref2 += w * w;
    }
    (err2 / ref2.max(1e-30)).sqrt()
}

pub fn quant_dense_fixture(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    k: u32,
    n: u32,
) -> (HrnaxDenseLinear<MetalBackend>, Vec<i8>, Vec<f64>, Vec<f64>) {
    let (ku, nu) = (k as usize, n as usize);
    let w_f64: Vec<f64> = (0..nu * ku).map(|_| rng.normal_f64() * 0.08).collect();
    let (q, s_f32) = match tier {
        Tier::T8 => quantize_row_i8(&w_f64, nu, ku),
        Tier::T4 => quantize_row_i4(&w_f64, nu, ku),
    };
    let s_f64: Vec<f64> = s_f32.iter().map(|&v| f64::from(v)).collect();
    let su_f64 = rand_su_f64(rng, ku);
    let w_bytes: Vec<u8> = match tier {
        Tier::T8 => q.iter().map(|&v| v as u8).collect(),
        Tier::T4 => pack_i4_le(&q),
    };
    let s_bytes = encode_f16_le(&s_f64);
    let su_bytes = encode_f16_le(&su_f64);

    let lin = HrnaxDenseLinear {
        w: upload_bytes(b, Elem::U8, &w_bytes),
        s: upload_bytes(b, Elem::F16, &s_bytes),
        su: upload_bytes(b, Elem::F16, &su_bytes),
        in_features: k,
        out_features: n,
        tier,
    };
    lin.check().expect("valid dense fixture");
    (lin, q, s_f64, su_f64)
}

pub struct BankOracle {
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub gu_q: Vec<i8>,
    pub gu_s: Vec<f64>,
    pub gu_su: Vec<f64>,
    pub dn_q: Vec<i8>,
    pub dn_s: Vec<f64>,
    pub dn_su: Vec<f64>,
}

impl BankOracle {
    /// Exact CPU `f64` reference for the full routed MoE chain (matching `F16` rotated activations).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_f64(
        &self,
        x_in: &[f64],
        rows: usize,
        ids: &[u32],
        weights: &[f32],
        topk: usize,
        gate_cap: f64,
        up_cap: f64,
    ) -> Vec<f64> {
        let (h, inter) = (self.hidden, self.inter);
        // 1. Pre-rotate x with shared gate_up_su and round to F16.
        let mut x_rot = vec![0.0f64; rows * h];
        for r in 0..rows {
            for k in 0..h {
                x_rot[r * h + k] = x_in[r * h + k] * self.gu_su[k];
            }
        }
        full_row_rotate_f64(&mut x_rot, h);
        for v in &mut x_rot {
            *v = f16_round_f64(*v);
        }

        let mut out = vec![0.0f64; rows * h];
        for r in 0..rows {
            let xr = &x_rot[r * h..(r + 1) * h];
            for k_idx in 0..topk {
                let slot = r * topk + k_idx;
                let e = ids[slot] as usize;
                let wt = f64::from(weights[slot]);

                // 2. gate_up matmul for expert e.
                let gu_q_e = &self.gu_q[e * (2 * inter) * h..(e + 1) * (2 * inter) * h];
                let gu_s_e = &self.gu_s[e * (2 * inter)..(e + 1) * (2 * inter)];
                let gu = matmul_row_f64(xr, gu_q_e, gu_s_e, 1, 2 * inter, h);

                // 3. Soft-capped SwiGLU + per-expert down_su + Q rotation + F16 round.
                let dn_su_e = &self.dn_su[e * inter..(e + 1) * inter];
                let mut mid = vec![0.0f64; inter];
                for j in 0..inter {
                    let g = gu[2 * j];
                    let u = gu[2 * j + 1];
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let gc = if gate_cap > 0.0 {
                        (g / gate_cap).tanh() * gate_cap
                    } else {
                        g
                    };
                    let uc = if up_cap > 0.0 {
                        (u / up_cap).tanh() * up_cap
                    } else {
                        u
                    };
                    mid[j] = gc * sig * uc * dn_su_e[j];
                }
                full_row_rotate_f64(&mut mid, inter);
                for v in &mut mid {
                    *v = f16_round_f64(*v);
                }

                // 4. down matmul for expert e.
                let dn_q_e = &self.dn_q[e * h * inter..(e + 1) * h * inter];
                let dn_s_e = &self.dn_s[e * h..(e + 1) * h];
                let dn = matmul_row_f64(&mid, dn_q_e, dn_s_e, 1, h, inter);

                // 5. Weighted accumulate.
                for j in 0..h {
                    out[r * h + j] += wt * dn[j];
                }
            }
        }
        out
    }
}

pub fn quant_bank_fixture(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    experts: u32,
    hidden: u32,
    inter: u32,
) -> (HrnaxExpertBank<MetalBackend>, BankOracle) {
    let (e, h, i) = (experts as usize, hidden as usize, inter as usize);
    let gu_f64: Vec<f64> = (0..e * (2 * i) * h)
        .map(|_| rng.normal_f64() * 0.06)
        .collect();
    let dn_f64: Vec<f64> = (0..e * h * i).map(|_| rng.normal_f64() * 0.06).collect();
    let (gu_q, gu_s_f32) = match tier {
        Tier::T8 => quantize_row_i8(&gu_f64, e * 2 * i, h),
        Tier::T4 => quantize_row_i4(&gu_f64, e * 2 * i, h),
    };
    let (dn_q, dn_s_f32) = match tier {
        Tier::T8 => quantize_row_i8(&dn_f64, e * h, i),
        Tier::T4 => quantize_row_i4(&dn_f64, e * h, i),
    };
    let gu_s: Vec<f64> = gu_s_f32.iter().map(|&v| f64::from(v)).collect();
    let dn_s: Vec<f64> = dn_s_f32.iter().map(|&v| f64::from(v)).collect();
    let gu_su = rand_su_f64(rng, h);
    let dn_su = rand_su_f64(rng, e * i);

    let gu_w_bytes: Vec<u8> = match tier {
        Tier::T8 => gu_q.iter().map(|&v| v as u8).collect(),
        Tier::T4 => pack_i4_le(&gu_q),
    };
    let dn_w_bytes: Vec<u8> = match tier {
        Tier::T8 => dn_q.iter().map(|&v| v as u8).collect(),
        Tier::T4 => pack_i4_le(&dn_q),
    };

    let bank = HrnaxExpertBank {
        experts,
        hidden,
        inter,
        tier,
        codec: hrnax_format::BaseExpertCodec::T4,
        dl1_lut: None,
        gate_up_w: upload_bytes(b, Elem::U8, &gu_w_bytes),
        gate_up_s: upload_bytes(b, Elem::F16, &encode_f16_le(&gu_s)),
        gate_up_su: upload_bytes(b, Elem::F16, &encode_f16_le(&gu_su)),
        down_w: upload_bytes(b, Elem::U8, &dn_w_bytes),
        down_s: upload_bytes(b, Elem::F16, &encode_f16_le(&dn_s)),
        down_su: upload_bytes(b, Elem::F16, &encode_f16_le(&dn_su)),
    };
    bank.check().expect("valid bank fixture");

    let oracle = BankOracle {
        experts: e,
        hidden: h,
        inter: i,
        gu_q,
        gu_s,
        gu_su,
        dn_q,
        dn_s,
        dn_su,
    };
    (bank, oracle)
}

pub fn make_rotated_input_f16(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    rows: u32,
    k: u32,
) -> (View<MetalBackend>, View<MetalBackend>, Vec<f64>) {
    let (m, ku) = (rows as usize, k as usize);
    let raw = rand_normal_f32(rng, m * ku, 0.75);
    let x_f64 = round_elem_f64(Elem::F16, &raw);
    let c_f64 = row_mid_riser_scalar_f64(&x_f64, m, ku);
    let c_f32: Vec<f32> = c_f64.iter().map(|&v| v as f32).collect();
    let x_view = upload_f32(b, Elem::F16, &raw);
    let c_view = upload_f32(b, Elem::F32, &c_f32);
    (x_view, c_view, x_f64)
}
