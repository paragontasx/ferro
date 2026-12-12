//! Tier-2 block-scaled (`B256` / `B128` / hybrid / `Row`) INT8-activation MoE-only NAX prefill
//! parity, exact block-INT8 oracle verification, SNR/accuracy stress table (Gaussian & heavy-tailed
//! post-SiLU activations across `T8`, `T6`, `T4`, and `dl1_4.5b`), dense-trunk isolation, and exact
//! tile/chunk invariance tests.

#![cfg(target_os = "macos")]

mod common;

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, View, metal};
use hrnax_format::{BaseExpertCodec, Tier};
use hrnax_kernels::{
    HrnaxDenseLinear, HrnaxKernels, HrnaxRouted, HrnaxSplitExpertBank, HrnaxSplitProj, HwClass,
    KernelOpts, Phase, PrefillMoeI8Mode,
};
use hrnax_ref::{
    SplitMix64, encode_f16_le, f16_round_f64, full_row_rotate_f64, pack_i4_le, pack_t6_le,
    quantize_row_i4, quantize_row_i8, quantize_row_t6, unpack_dl1_row_i8,
};

fn rand_bytes(rng: &mut SplitMix64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for c in out.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    out
}

fn rand_su(rng: &mut SplitMix64, len: usize) -> Vec<f64> {
    (0..len)
        .map(|_| {
            let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
            f16_round_f64(sign * (0.65 + 0.7 * rng.uniform_f64()))
        })
        .collect()
}

struct SplitCpuProj {
    counts: [u32; 4],
    /// Decoded rotated weights `[E, N, K]` as `i8` (exact integers for T8/T6/T4/DL1).
    q_i8: Vec<Vec<i8>>,
    /// Per-expert `has_mid_riser` (`true` for T8/T6/T4, `false` for Direct-L1).
    has_cm: Vec<bool>,
    /// Per-row F16-rounded scales `[E, N]`.
    s: Vec<Vec<f64>>,
}

struct SplitCpuBank {
    gate_up: SplitCpuProj,
    gate_up_su: Vec<f64>,
    down: SplitCpuProj,
    down_su: Vec<Vec<f64>>,
    hidden: usize,
    inter: usize,
}

fn build_split_proj(
    b: &gpu_rt::MetalBackend,
    rng: &mut SplitMix64,
    counts: [u32; 4],
    t4_codec: BaseExpertCodec,
    t3_codec: Option<BaseExpertCodec>,
    in_f: u32,
    out_f: u32,
) -> (HrnaxSplitProj<gpu_rt::MetalBackend>, SplitCpuProj) {
    let [n8, n6, n4, n3] = counts;
    let e_tot = (n8 + n6 + n4 + n3) as usize;
    let k = in_f as usize;
    let n = out_f as usize;

    let mut q_i8 = Vec::with_capacity(e_tot);
    let mut has_cm = Vec::with_capacity(e_tot);
    let mut s_all_f64 = Vec::with_capacity(e_tot);
    let mut s_flat = Vec::with_capacity(e_tot * n);

    let mut w8_bytes = Vec::new();
    let mut w6_hi_bytes = Vec::new();
    let mut w6_lo_bytes = Vec::new();
    let mut w4_bytes = Vec::new();
    let mut w3_bytes = Vec::new();

    for _ in 0..n8 {
        let w: Vec<f64> = (0..n * k)
            .map(|_| rng.normal_f64() * (0.5 / (k as f64).sqrt()))
            .collect();
        let (q, sc) = quantize_row_i8(&w, n, k);
        let sc_f16: Vec<f64> = sc.iter().map(|&v| f16_round_f64(f64::from(v))).collect();
        w8_bytes.extend(q.iter().map(|&v| v as u8));
        q_i8.push(q);
        has_cm.push(true);
        s_flat.extend_from_slice(&sc_f16);
        s_all_f64.push(sc_f16);
    }
    for _ in 0..n6 {
        let w: Vec<f64> = (0..n * k)
            .map(|_| rng.normal_f64() * (0.5 / (k as f64).sqrt()))
            .collect();
        let (q_hi, q_lo, sc) = quantize_row_t6(&w, n, k);
        let sc_f16: Vec<f64> = sc.iter().map(|&v| f16_round_f64(f64::from(v))).collect();
        let (hi, lo) = pack_t6_le(&q_hi, &q_lo);
        let q: Vec<i8> = q_hi
            .iter()
            .zip(&q_lo)
            .map(|(&h, &l)| h * 4 + (l as i8))
            .collect();
        w6_hi_bytes.extend_from_slice(&hi);
        w6_lo_bytes.extend_from_slice(&lo);
        q_i8.push(q);
        has_cm.push(true);
        s_flat.extend_from_slice(&sc_f16);
        s_all_f64.push(sc_f16);
    }
    for _ in 0..n4 {
        if t4_codec == BaseExpertCodec::T4 {
            let w: Vec<f64> = (0..n * k)
                .map(|_| rng.normal_f64() * (0.5 / (k as f64).sqrt()))
                .collect();
            let (q, sc) = quantize_row_i4(&w, n, k);
            let sc_f16: Vec<f64> = sc.iter().map(|&v| f16_round_f64(f64::from(v))).collect();
            w4_bytes.extend_from_slice(&pack_i4_le(&q));
            q_i8.push(q);
            has_cm.push(true);
            s_flat.extend_from_slice(&sc_f16);
            s_all_f64.push(sc_f16);
        } else {
            let rb = t4_codec.row_bytes(u64::from(in_f)) as usize;
            let raw = rand_bytes(rng, n * rb);
            let mut dec = Vec::with_capacity(n * k);
            for r in 0..n {
                dec.extend_from_slice(&unpack_dl1_row_i8(t4_codec, &raw[r * rb..(r + 1) * rb], k));
            }
            let sc_f16: Vec<f64> = (0..n)
                .map(|_| f16_round_f64((0.008 + 0.012 * rng.uniform_f64()) / (k as f64).sqrt()))
                .collect();
            w4_bytes.extend_from_slice(&raw);
            q_i8.push(dec);
            has_cm.push(false);
            s_flat.extend_from_slice(&sc_f16);
            s_all_f64.push(sc_f16);
        }
    }
    if let Some(c3) = t3_codec {
        let rb = c3.row_bytes(u64::from(in_f)) as usize;
        for _ in 0..n3 {
            let raw = rand_bytes(rng, n * rb);
            let mut dec = Vec::with_capacity(n * k);
            for r in 0..n {
                dec.extend_from_slice(&unpack_dl1_row_i8(c3, &raw[r * rb..(r + 1) * rb], k));
            }
            let sc_f16: Vec<f64> = (0..n)
                .map(|_| f16_round_f64((0.008 + 0.012 * rng.uniform_f64()) / (k as f64).sqrt()))
                .collect();
            w3_bytes.extend_from_slice(&raw);
            q_i8.push(dec);
            has_cm.push(false);
            s_flat.extend_from_slice(&sc_f16);
            s_all_f64.push(sc_f16);
        }
    }

    let gpu = HrnaxSplitProj {
        counts,
        w_t8: (n8 > 0).then(|| common::upload_bytes(b, Elem::U8, &w8_bytes)),
        w_t6_hi: (n6 > 0).then(|| common::upload_bytes(b, Elem::U8, &w6_hi_bytes)),
        w_t6_lo: (n6 > 0).then(|| common::upload_bytes(b, Elem::U8, &w6_lo_bytes)),
        w_t4: (n4 > 0).then(|| common::upload_bytes(b, Elem::U8, &w4_bytes)),
        w_t3: (n3 > 0).then(|| common::upload_bytes(b, Elem::U8, &w3_bytes)),
        t4_codec,
        t3_codec,
        s: common::upload_bytes(b, Elem::F16, &encode_f16_le(&s_flat)),
    };
    let cpu = SplitCpuProj {
        counts,
        q_i8,
        has_cm,
        s: s_all_f64,
    };
    (gpu, cpu)
}

fn build_split_bank(
    b: &gpu_rt::MetalBackend,
    rng: &mut SplitMix64,
    counts: [u32; 4],
    t4_codec: BaseExpertCodec,
    t3_codec: Option<BaseExpertCodec>,
    hidden: u32,
    inter: u32,
) -> (HrnaxSplitExpertBank<gpu_rt::MetalBackend>, SplitCpuBank) {
    let experts: u32 = counts.iter().sum();
    let (gu_gpu, gu_cpu) = build_split_proj(b, rng, counts, t4_codec, t3_codec, hidden, 2 * inter);
    let (dn_gpu, dn_cpu) = build_split_proj(b, rng, counts, t4_codec, t3_codec, inter, hidden);
    let gu_su = rand_su(rng, hidden as usize);
    let mut dn_su_all = Vec::with_capacity(experts as usize);
    let mut dn_su_flat = Vec::with_capacity((experts * inter) as usize);
    for _ in 0..experts {
        let su = rand_su(rng, inter as usize);
        dn_su_flat.extend_from_slice(&su);
        dn_su_all.push(su);
    }
    let gpu = HrnaxSplitExpertBank {
        experts,
        hidden,
        inter,
        gate_up: gu_gpu,
        gate_up_su: common::upload_bytes(b, Elem::F16, &encode_f16_le(&gu_su)),
        down: dn_gpu,
        down_su: common::upload_bytes(b, Elem::F16, &encode_f16_le(&dn_su_flat)),
    };
    let cpu = SplitCpuBank {
        gate_up: gu_cpu,
        gate_up_su: gu_su,
        down: dn_cpu,
        down_su: dn_su_all,
        hidden: hidden as usize,
        inter: inter as usize,
    };
    (gpu, cpu)
}

fn quant_block_i8_row(x: &[f64], blk_k: usize) -> (Vec<i8>, Vec<f64>) {
    let k = x.len();
    let eff_blk = if blk_k == 0 { k } else { blk_k };
    let n_blk = k / eff_blk;
    let mut q = vec![0i8; k];
    let mut sx = vec![0.0f64; n_blk];
    for b in 0..n_blk {
        let sl = &x[b * eff_blk..(b + 1) * eff_blk];
        let mx = sl.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let sc = if mx > 0.0 {
            ((mx as f32) / 127.0f32) as f64
        } else {
            0.0
        };
        let inv = if sc > 0.0 { 1.0f32 / (sc as f32) } else { 0.0 };
        sx[b] = sc;
        for j in 0..eff_blk {
            let v = ((sl[j] as f32) * inv)
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8;
            q[b * eff_blk + j] = v;
        }
    }
    (q, sx)
}

fn softcap_swiglu_f64(g: f64, u: f64, gcap: f64, ucap: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-g).exp());
    let gc = if gcap > 0.0 {
        gcap * (g / gcap).tanh()
    } else {
        g
    };
    let uc = if ucap > 0.0 {
        ucap * (u / ucap).tanh()
    } else {
        u
    };
    gc * sig * uc
}

impl SplitCpuBank {
    /// Exact CPU oracle matching Tier-2 block-scaled INT8-activation algebra (`blk = None` => F16).
    #[allow(clippy::too_many_arguments)]
    fn forward_i8_blk_f64(
        &self,
        x_rows: &[f64],
        rows: usize,
        ids: &[u32],
        weights: &[f32],
        topk: usize,
        gcap: f64,
        ucap: f64,
        gu_blk: Option<usize>,
        dn_blk: Option<usize>,
    ) -> Vec<f64> {
        let mut out = vec![0.0f64; rows * self.hidden];
        let _ = self.gate_up.counts;
        for m in 0..rows {
            let xm = &x_rows[m * self.hidden..(m + 1) * self.hidden];
            let mut x_rot_f64: Vec<f64> = xm
                .iter()
                .zip(&self.gate_up_su)
                .map(|(&a, &b)| a * b)
                .collect();
            full_row_rotate_f64(&mut x_rot_f64, self.hidden);
            let x_rot_f16: Vec<f64> = x_rot_f64.iter().map(|&v| f16_round_f64(v)).collect();
            let c_x: f64 = 0.5 * x_rot_f64.iter().sum::<f64>();
            let q_gu = gu_blk.map(|bk| quant_block_i8_row(&x_rot_f16, bk));

            let mut acc_row = vec![0.0f64; self.hidden];
            for k_idx in 0..topk {
                let e = ids[m * topk + k_idx] as usize;
                let wt = f64::from(weights[m * topk + k_idx]);

                // gate_up -> mid_pre
                let mut mid_pre = vec![0.0f64; self.inter];
                let cm_gu = if self.gate_up.has_cm[e] { c_x } else { 0.0 };
                for (j, mid_slot) in mid_pre.iter_mut().enumerate().take(self.inter) {
                    let g_row =
                        &self.gate_up.q_i8[e][(2 * j) * self.hidden..(2 * j + 1) * self.hidden];
                    let u_row =
                        &self.gate_up.q_i8[e][(2 * j + 1) * self.hidden..(2 * j + 2) * self.hidden];
                    let (dg, du) = match (&q_gu, gu_blk) {
                        (Some((qx, sx)), Some(bk)) => {
                            let eb = if bk == 0 { self.hidden } else { bk };
                            let nb = self.hidden / eb;
                            let mut ag = 0.0f64;
                            let mut au = 0.0f64;
                            for (bi, &sx_b) in sx.iter().enumerate().take(nb) {
                                let mut ig = 0i32;
                                let mut iu = 0i32;
                                for t in 0..eb {
                                    let idx = bi * eb + t;
                                    ig += i32::from(qx[idx]) * i32::from(g_row[idx]);
                                    iu += i32::from(qx[idx]) * i32::from(u_row[idx]);
                                }
                                ag += f64::from(ig) * sx_b;
                                au += f64::from(iu) * sx_b;
                            }
                            (ag, au)
                        }
                        _ => {
                            let ag: f64 = x_rot_f16
                                .iter()
                                .zip(g_row)
                                .map(|(&a, &b)| a * f64::from(b))
                                .sum();
                            let au: f64 = x_rot_f16
                                .iter()
                                .zip(u_row)
                                .map(|(&a, &b)| a * f64::from(b))
                                .sum();
                            (ag, au)
                        }
                    };
                    let gv = self.gate_up.s[e][2 * j] * (dg + cm_gu);
                    let uv = self.gate_up.s[e][2 * j + 1] * (du + cm_gu);
                    let sw = softcap_swiglu_f64(gv, uv, gcap, ucap);
                    *mid_slot = sw * self.down_su[e][j];
                }

                // Hfull rotation on mid_pre -> down
                let mut mid_rot_f64 = mid_pre;
                full_row_rotate_f64(&mut mid_rot_f64, self.inter);
                let c_mid: f64 = 0.5 * mid_rot_f64.iter().sum::<f64>();
                let cm_dn = if self.down.has_cm[e] { c_mid } else { 0.0 };
                let q_dn = dn_blk.map(|bk| quant_block_i8_row(&mid_rot_f64, bk));
                let mid_rot_f16: Vec<f64> = mid_rot_f64.iter().map(|&v| f16_round_f64(v)).collect();

                for (n_idx, acc_slot) in acc_row.iter_mut().enumerate().take(self.hidden) {
                    let w_row = &self.down.q_i8[e][n_idx * self.inter..(n_idx + 1) * self.inter];
                    let dot = match (&q_dn, dn_blk) {
                        (Some((qx, sx)), Some(bk)) => {
                            let eb = if bk == 0 { self.inter } else { bk };
                            let nb = self.inter / eb;
                            let mut a = 0.0f64;
                            for (bi, &sx_b) in sx.iter().enumerate().take(nb) {
                                let mut iv = 0i32;
                                for t in 0..eb {
                                    let idx = bi * eb + t;
                                    iv += i32::from(qx[idx]) * i32::from(w_row[idx]);
                                }
                                a += f64::from(iv) * sx_b;
                            }
                            a
                        }
                        _ => mid_rot_f16
                            .iter()
                            .zip(w_row)
                            .map(|(&a, &b)| a * f64::from(b))
                            .sum(),
                    };
                    let val = self.down.s[e][n_idx] * (dot + cm_dn);
                    *acc_slot += wt * val;
                }
            }
            out[m * self.hidden..(m + 1) * self.hidden].copy_from_slice(&acc_row);
        }
        out
    }
}

fn snr_db(got: &[f32], reference: &[f32]) -> (f64, f64, f64) {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&g, &r) in got.iter().zip(reference) {
        let dg = f64::from(g);
        let dr = f64::from(r);
        let d = (dg - dr).abs();
        if d > max_abs {
            max_abs = d;
        }
        sig += dr * dr;
        err += d * d;
    }
    let rel_rms = (err / sig.max(1e-30)).sqrt();
    let snr = 10.0 * (sig / err.max(1e-30)).log10();
    (rel_rms, max_abs, snr)
}

fn read_out_f32(b: &gpu_rt::MetalBackend, v: &View<gpu_rt::MetalBackend>) -> Vec<f32> {
    let mut raw = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut raw).unwrap();
    host::decode_f32(v.elem, &raw)
}

#[test]
fn tier2_i8_blk_exact_oracle_all_tiers_codecs_and_trunk_isolation() {
    let b = Arc::new(metal().expect("Metal backend"));
    let k_off = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
        .expect("hrnax")
        .with_prefill_int8(false)
        .with_prefill_moe_i8(PrefillMoeI8Mode::Off);
    if k_off.hw_class() != HwClass::Nax {
        return;
    }

    // 1. Test ALL 4 tiers (`T8 + T6 + t4_codec + t3_codec`) across `T4`, `dl1_4.5b`, `dl1_4b`,
    //    `dl1_3b`, `dl1_2b`, `dl1_2.5b`, `dl1_3b_fast`, `dl1_3.5b`, `dl1_4b_t12`, `dl1_4b_l13`,
    //    both `F32` and `BF16` outputs, and both `B256` and `B128` (+ `B256Dn128`, `B256DnF16`, `Row`).
    let mut rng = SplitMix64::new(0x71E2_0001);
    let hidden = 512u32;
    let inter = 256u32;
    let topk = 4u32;
    let rows = 53u32; // Exercises partial tail tiles (`rows_e = 53` -> TM=32/64 sub-tiles!)

    let codecs_to_test: &[(
        BaseExpertCodec,
        Option<BaseExpertCodec>,
        &[PrefillMoeI8Mode],
    )] = &[
        (
            BaseExpertCodec::T4,
            None,
            &[
                PrefillMoeI8Mode::B256,
                PrefillMoeI8Mode::B128,
                PrefillMoeI8Mode::Row,
            ],
        ),
        (
            BaseExpertCodec::Dl1_4p5b,
            Some(BaseExpertCodec::Dl1_3b),
            &[
                PrefillMoeI8Mode::B256,
                PrefillMoeI8Mode::B128,
                PrefillMoeI8Mode::B256Dn128,
                PrefillMoeI8Mode::B256DnF16,
                PrefillMoeI8Mode::B128DnF16,
                PrefillMoeI8Mode::Row,
            ],
        ),
        (
            BaseExpertCodec::Dl1_4b,
            Some(BaseExpertCodec::Dl1_2b),
            &[PrefillMoeI8Mode::B256],
        ),
        (
            BaseExpertCodec::Dl1_3bFast,
            Some(BaseExpertCodec::Dl1_2p5b),
            &[PrefillMoeI8Mode::B128],
        ),
        (
            BaseExpertCodec::Dl1_4bL13,
            Some(BaseExpertCodec::Dl1_3p5b),
            &[PrefillMoeI8Mode::B256],
        ),
        (BaseExpertCodec::Dl1_4bT12, None, &[PrefillMoeI8Mode::B128]),
    ];

    let x_f32 = common::rand_normal_f32(&mut rng, (rows * hidden) as usize, 0.5);
    let x_f64 = common::round_elem_f64(Elem::BF16, &x_f32);
    let x_v = common::upload_f32(&b, Elem::BF16, &x_f32);

    for &(c4, c3, modes) in codecs_to_test {
        let counts = if c3.is_some() {
            [1u32, 1, 2, 2]
        } else {
            [1u32, 1, 2, 0]
        };
        let experts: u32 = counts.iter().sum();
        let (bank, cpu) = build_split_bank(&b, &mut rng, counts, c4, c3, hidden, inter);

        let mut ids = Vec::with_capacity((rows * topk) as usize);
        let mut weights = Vec::with_capacity((rows * topk) as usize);
        for r in 0..rows {
            for t in 0..topk {
                ids.push((r + t) % experts);
                weights.push(0.25f32);
            }
        }
        let ids_v = common::upload_u32(&b, &ids);
        let wts_v = common::upload_f32(&b, Elem::F32, &weights);

        for &mode in modes {
            let k_t2 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
                .unwrap()
                .with_prefill_int8(false)
                .with_prefill_moe_i8(mode);

            let want_f64 = cpu.forward_i8_blk_f64(
                &x_f64,
                rows as usize,
                &ids,
                &weights,
                topk as usize,
                4.0,
                25.0,
                mode.gate_up_blk(hidden).map(|v| v as usize),
                mode.down_blk(inter).map(|v| v as usize),
            );
            let want_f32: Vec<f32> = want_f64.iter().map(|&v| v as f32).collect();

            let out_elems: &[Elem] =
                if matches!(c4, BaseExpertCodec::T4 | BaseExpertCodec::Dl1_4p5b) {
                    &[Elem::F32, Elem::BF16]
                } else {
                    &[Elem::F32]
                };
            for &out_elem in out_elems {
                let out_v = common::alloc_out(&b, out_elem, (rows * hidden) as usize);
                let mut batch = b.begin();
                k_t2.routed_split(
                    &mut batch,
                    &bank,
                    &HrnaxRouted {
                        x: &x_v,
                        rows,
                        ids: &ids_v,
                        weights: &wts_v,
                        topk,
                        gate_cap: 4.0,
                        up_cap: 25.0,
                        out: &out_v,
                    },
                    Phase::Prefill,
                )
                .expect("tier2 routed_split");
                b.wait(b.commit(batch)).unwrap();
                let got = read_out_f32(&b, &out_v);
                let (rel_rms, max_abs, _) = snr_db(&got, &want_f32);
                let tol = if out_elem == Elem::F32 { 2.5e-3 } else { 8e-3 };
                assert!(
                    rel_rms < tol,
                    "codec={}/{:?} mode={} out={out_elem:?}: rel_rms={rel_rms:.3e} max_abs={max_abs:.3e} >= {tol:.3e}",
                    c4.name(),
                    c3.map(BaseExpertCodec::name),
                    mode.name()
                );
            }
        }
    }

    // 2. Verify K=128 clamping (`B256` falls back cleanly to `B128` on `inter = 128`).
    {
        let (bank_128, cpu_128) = build_split_bank(
            &b,
            &mut rng,
            [1, 1, 2, 0],
            BaseExpertCodec::T4,
            None,
            256,
            128,
        );
        let rows_128 = 32u32;
        let x128_f32 = common::rand_normal_f32(&mut rng, (rows_128 * 256) as usize, 0.5);
        let x128_f64 = common::round_elem_f64(Elem::BF16, &x128_f32);
        let x128_v = common::upload_f32(&b, Elem::BF16, &x128_f32);
        let ids: Vec<u32> = (0..rows_128 * 4).map(|i| i % 4).collect();
        let wts = vec![0.25f32; (rows_128 * 4) as usize];
        let ids_v = common::upload_u32(&b, &ids);
        let wts_v = common::upload_f32(&b, Elem::F32, &wts);
        let out_v = common::alloc_out(&b, Elem::F32, (rows_128 * 256) as usize);

        let k_b256 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
            .unwrap()
            .with_prefill_int8(false)
            .with_prefill_moe_i8(PrefillMoeI8Mode::B256);
        let mut batch = b.begin();
        k_b256
            .routed_split(
                &mut batch,
                &bank_128,
                &HrnaxRouted {
                    x: &x128_v,
                    rows: rows_128,
                    ids: &ids_v,
                    weights: &wts_v,
                    topk: 4,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out_v,
                },
                Phase::Prefill,
            )
            .expect("K=128 clamp");
        b.wait(b.commit(batch)).unwrap();
        let got = read_out_f32(&b, &out_v);
        let want: Vec<f32> = cpu_128
            .forward_i8_blk_f64(
                &x128_f64,
                rows_128 as usize,
                &ids,
                &wts,
                4,
                0.0,
                0.0,
                Some(256),
                Some(128),
            )
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let (rel_rms, _, _) = snr_db(&got, &want);
        assert!(rel_rms < 2.5e-3, "K=128 clamp rel_rms={rel_rms:.3e}");
    }

    // 3. Verify 0-ULP sub-tile / batch-size invariance (`M=24` TM=16/NSG=1 vs `M=256` TM=64/NSG=4)!
    {
        let (bank_inv, _) = build_split_bank(
            &b,
            &mut rng,
            [1, 1, 2, 0],
            BaseExpertCodec::Dl1_4p5b,
            None,
            512,
            256,
        );
        let x256 = common::rand_normal_f32(&mut rng, 256 * 512, 0.5);
        let ids256: Vec<u32> = (0..256u32 * 4).map(|i| i % 4).collect();
        let wts256 = vec![0.25f32; 256 * 4];
        let x24_v = common::upload_f32(&b, Elem::BF16, &x256[..24 * 512]);
        let ids24_v = common::upload_u32(&b, &ids256[..24 * 4]);
        let wts24_v = common::upload_f32(&b, Elem::F32, &wts256[..24 * 4]);
        let x256_v = common::upload_f32(&b, Elem::BF16, &x256);
        let ids256_v = common::upload_u32(&b, &ids256);
        let wts256_v = common::upload_f32(&b, Elem::F32, &wts256);

        for mode in [PrefillMoeI8Mode::B256, PrefillMoeI8Mode::B128] {
            let k_t2 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
                .unwrap()
                .with_prefill_int8(false)
                .with_prefill_moe_i8(mode);
            let out24 = common::alloc_out(&b, Elem::BF16, 24 * 512);
            let out256 = common::alloc_out(&b, Elem::BF16, 256 * 512);

            let mut b1 = b.begin();
            k_t2.routed_split(
                &mut b1,
                &bank_inv,
                &HrnaxRouted {
                    x: &x24_v,
                    rows: 24,
                    ids: &ids24_v,
                    weights: &wts24_v,
                    topk: 4,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out24,
                },
                Phase::Prefill,
            )
            .unwrap();
            b.wait(b.commit(b1)).unwrap();

            let mut b2 = b.begin();
            k_t2.routed_split(
                &mut b2,
                &bank_inv,
                &HrnaxRouted {
                    x: &x256_v,
                    rows: 256,
                    ids: &ids256_v,
                    weights: &wts256_v,
                    topk: 4,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out256,
                },
                Phase::Prefill,
            )
            .unwrap();
            b.wait(b.commit(b2)).unwrap();

            let mut raw24 = vec![0u8; 24 * 512 * 2];
            let mut raw256_head = vec![0u8; 24 * 512 * 2];
            b.read(&out24.buf, out24.offset, &mut raw24).unwrap();
            b.read(&out256.buf, out256.offset, &mut raw256_head)
                .unwrap();
            assert_eq!(
                raw24,
                raw256_head,
                "mode={}: M=24 (TM=32/NSG=2) vs M=256 (TM=64/NSG=4) must be 0-ULP bitwise identical!",
                mode.name()
            );
        }
        // Also test skewed small-tile (`TM=16, NSG=1` -> `SUB_TM=8` & `SUB_TM=16`!) vs large-tile
        // (`TM=64, NSG=4` -> `SUB_TM=16/32/64`) bitwise 0-ULP invariance across Row/B256/B128!
        let (bank_skew, oracle_skew) = build_split_bank(
            &b,
            &mut rng,
            [4, 4, 8, 0],
            BaseExpertCodec::Dl1_4p5b,
            None,
            512,
            256,
        );
        // M=24, topk=4 => nslots=96, E=16 => mean_rows=6 => TM=16, NSG=1!
        // Assign skewed counts so experts hit rows_e in {1, 3, 7, 8, 9, 12, 16}.
        let mut ids_s24 = Vec::with_capacity(96);
        let skew_counts: [usize; 16] = [1, 3, 7, 8, 9, 12, 16, 2, 5, 6, 8, 4, 3, 2, 5, 5];
        for (e, &cnt) in skew_counts.iter().enumerate() {
            for _ in 0..cnt {
                ids_s24.push(e as u32);
            }
        }
        assert_eq!(ids_s24.len(), 96);
        let wts_s24 = vec![0.25f32; 96];
        let x_s24 = common::rand_normal_f32(&mut rng, 24 * 512, 0.5);
        let x_s24_v = common::upload_f32(&b, Elem::BF16, &x_s24);
        let ids_s24_v = common::upload_u32(&b, &ids_s24);
        let wts_s24_v = common::upload_f32(&b, Elem::F32, &wts_s24);
        let mut x_s256 = x_s24.clone();
        x_s256.extend(common::rand_normal_f32(&mut rng, (256 - 24) * 512, 0.5));
        let mut ids_s256 = ids_s24.clone();
        ids_s256.extend((96..1024).map(|i| (i % 16) as u32));
        let wts_s256 = vec![0.25f32; 1024];
        let x_s256_v = common::upload_f32(&b, Elem::BF16, &x_s256);
        let ids_s256_v = common::upload_u32(&b, &ids_s256);
        let wts_s256_v = common::upload_f32(&b, Elem::F32, &wts_s256);

        for mode in [
            PrefillMoeI8Mode::Row,
            PrefillMoeI8Mode::B256,
            PrefillMoeI8Mode::B128,
        ] {
            let k_t2 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
                .unwrap()
                .with_prefill_int8(false)
                .with_prefill_moe_i8(mode);
            let out24 = common::alloc_out(&b, Elem::F32, 24 * 512);
            let out256 = common::alloc_out(&b, Elem::F32, 256 * 512);
            let mut b1 = b.begin();
            k_t2.routed_split(
                &mut b1,
                &bank_skew,
                &HrnaxRouted {
                    x: &x_s24_v,
                    rows: 24,
                    ids: &ids_s24_v,
                    weights: &wts_s24_v,
                    topk: 4,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out24,
                },
                Phase::Prefill,
            )
            .unwrap();
            b.wait(b.commit(b1)).unwrap();

            let mut b2 = b.begin();
            k_t2.routed_split(
                &mut b2,
                &bank_skew,
                &HrnaxRouted {
                    x: &x_s256_v,
                    rows: 256,
                    ids: &ids_s256_v,
                    weights: &wts_s256_v,
                    topk: 4,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out256,
                },
                Phase::Prefill,
            )
            .unwrap();
            b.wait(b.commit(b2)).unwrap();

            let got24 = read_out_f32(&b, &out24);
            let got256 = read_out_f32(&b, &out256);
            assert!(
                got24.iter().all(|v| v.is_finite()),
                "mode={}: non-finite in TM=16/SUB_TM=8 output!",
                mode.name()
            );
            let x_s24_bf16_f64 = common::round_elem_f64(Elem::BF16, &x_s24);
            let expected: Vec<f32> = oracle_skew
                .forward_i8_blk_f64(
                    &x_s24_bf16_f64,
                    24,
                    &ids_s24,
                    &wts_s24,
                    4,
                    0.0,
                    0.0,
                    mode.gate_up_blk(512).map(|v| v as usize),
                    mode.down_blk(256).map(|v| v as usize),
                )
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let (rel, _, _) = snr_db(&got24, &expected);
            assert!(
                rel < 2.5e-3,
                "mode={}: skewed TM=16/SUB_TM=8 oracle rel_rms={rel:.4e}",
                mode.name()
            );
            let b24: Vec<u32> = got24.iter().map(|v| v.to_bits()).collect();
            let b256: Vec<u32> = got256[..24 * 512].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                b24,
                b256,
                "mode={}: skewed TM=16 (SUB_TM=8/16) vs TM=64 (SUB_TM=16/32/64) must be 0-ULP identical!",
                mode.name()
            );
        }
    }

    // 4. Verify dense-trunk isolation: setting `PrefillMoeI8Mode::B128` must NEVER touch dense `T8`!
    {
        let k_dense = 512u32;
        let n_dense = 256u32;
        let m_dense = 128u32;
        let w_f64: Vec<f64> = (0..(n_dense * k_dense) as usize)
            .map(|_| rng.normal_f64() * 0.25)
            .collect();
        let (q8, s8) = quantize_row_i8(&w_f64, n_dense as usize, k_dense as usize);
        let lin = HrnaxDenseLinear {
            w: common::upload_bytes(
                &b,
                Elem::U8,
                &q8.iter().map(|&v| v as u8).collect::<Vec<_>>(),
            ),
            s: common::upload_f32(&b, Elem::F16, &s8),
            su: common::upload_f32(&b, Elem::F16, &vec![1.0f32; k_dense as usize]),
            in_features: k_dense,
            out_features: n_dense,
            tier: Tier::T8,
        };
        let xd = common::upload_f32(
            &b,
            Elem::BF16,
            &common::rand_normal_f32(&mut rng, (m_dense * k_dense) as usize, 0.5),
        );
        let out_off = common::alloc_out(&b, Elem::BF16, (m_dense * n_dense) as usize);
        let out_b128 = common::alloc_out(&b, Elem::BF16, (m_dense * n_dense) as usize);
        let k_b128 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
            .unwrap()
            .with_prefill_int8(false)
            .with_prefill_moe_i8(PrefillMoeI8Mode::B128);

        let mut b1 = b.begin();
        k_off
            .project(&mut b1, &lin, &xd, m_dense, Phase::Prefill, &out_off)
            .unwrap();
        b.wait(b.commit(b1)).unwrap();

        let mut b2 = b.begin();
        k_b128
            .project(&mut b2, &lin, &xd, m_dense, Phase::Prefill, &out_b128)
            .unwrap();
        b.wait(b.commit(b2)).unwrap();

        let mut r1 = vec![0u8; out_off.bytes() as usize];
        let mut r2 = vec![0u8; out_b128.bytes() as usize];
        b.read(&out_off.buf, out_off.offset, &mut r1).unwrap();
        b.read(&out_b128.buf, out_b128.offset, &mut r2).unwrap();
        assert_eq!(
            r1, r2,
            "PrefillMoeI8Mode must leave dense projections 0-ULP bitwise untouched!"
        );
    }
}

#[test]
fn tier2_i8_blk_snr_comparison_gaussian_and_heavy_tailed() {
    let b = Arc::new(metal().expect("Metal backend"));
    let k_ref = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
        .expect("hrnax")
        .with_prefill_int8(false)
        .with_prefill_moe_i8(PrefillMoeI8Mode::Off);
    if k_ref.hw_class() != HwClass::Nax {
        return;
    }

    // Real Qwen4-35B-A3B expert geometry: hidden=2048, inter=512!
    let hidden = 2048u32;
    let inter = 512u32;
    let rows = 64u32;
    let topk = 4u32;
    let mut rng = SplitMix64::new(0x5A12_B256);

    // Activation stress set A: standard Gaussian activations.
    let x_gauss = common::rand_normal_f32(&mut rng, (rows * hidden) as usize, 0.7);
    // Activation stress set B: heavy-tailed outlier activations (realistic post-LayerNorm + large
    // channel spikes creating heavy-tailed post-SiLU intermediates for down_proj!).
    let mut x_heavy = common::rand_normal_f32(&mut rng, (rows * hidden) as usize, 0.7);
    for m in 0..rows as usize {
        // Inject 4 sparse 18x outliers per token (creating sharp post-SiLU spikes in down_proj!).
        for s in 0..4 {
            let col = (m * 97 + s * 389 + 13) % hidden as usize;
            let sign = if (m + s) & 1 == 0 { 1.0f32 } else { -1.0f32 };
            x_heavy[m * hidden as usize + col] = sign * 14.0;
        }
    }

    let ids: Vec<u32> = (0..rows * topk).map(|i| i % 4).collect();
    let wts = vec![0.25f32; (rows * topk) as usize];
    let ids_v = common::upload_u32(&b, &ids);
    let wts_v = common::upload_f32(&b, Elem::F32, &wts);

    let tiers: &[(&str, [u32; 4], BaseExpertCodec)] = &[
        ("T8", [4, 0, 0, 0], BaseExpertCodec::T4),
        ("T6", [0, 4, 0, 0], BaseExpertCodec::T4),
        ("T4", [0, 0, 4, 0], BaseExpertCodec::T4),
        ("dl1_4.5b", [0, 0, 4, 0], BaseExpertCodec::Dl1_4p5b),
    ];

    println!(
        "\n=== Tier-2 Synthetic Precision vs F16-act Reference (H=2048, I=512, M=64, topk=4) ==="
    );
    println!(
        "{:<10} {:<12} {:<11} {:>10} {:>10} {:>9}",
        "Tier", "Dist", "Mode", "rel_rms", "max_abs", "SNR (dB)"
    );

    for &(tname, counts, codec) in tiers {
        let (bank, _) = build_split_bank(&b, &mut rng, counts, codec, None, hidden, inter);

        for &(dname, x_data) in &[("Gaussian", &x_gauss), ("HeavyTail", &x_heavy)] {
            let x_v = common::upload_f32(&b, Elem::BF16, x_data);
            let out_ref_v = common::alloc_out(&b, Elem::F32, (rows * hidden) as usize);
            let mut batch = b.begin();
            k_ref
                .routed_split(
                    &mut batch,
                    &bank,
                    &HrnaxRouted {
                        x: &x_v,
                        rows,
                        ids: &ids_v,
                        weights: &wts_v,
                        topk,
                        gate_cap: 0.0,
                        up_cap: 0.0,
                        out: &out_ref_v,
                    },
                    Phase::Prefill,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let ref_f32 = read_out_f32(&b, &out_ref_v);

            let mut rms_row = 0.0f64;
            let mut rms_b256 = 0.0f64;
            let mut rms_b128 = 0.0f64;
            for mode in [
                PrefillMoeI8Mode::Row,
                PrefillMoeI8Mode::B256,
                PrefillMoeI8Mode::B128,
                PrefillMoeI8Mode::B256Dn128,
                PrefillMoeI8Mode::B256DnF16,
                PrefillMoeI8Mode::B128DnF16,
            ] {
                let k_t2 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
                    .unwrap()
                    .with_prefill_int8(false)
                    .with_prefill_moe_i8(mode);
                let out_v = common::alloc_out(&b, Elem::F32, (rows * hidden) as usize);
                let mut batch = b.begin();
                k_t2.routed_split(
                    &mut batch,
                    &bank,
                    &HrnaxRouted {
                        x: &x_v,
                        rows,
                        ids: &ids_v,
                        weights: &wts_v,
                        topk,
                        gate_cap: 0.0,
                        up_cap: 0.0,
                        out: &out_v,
                    },
                    Phase::Prefill,
                )
                .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let got = read_out_f32(&b, &out_v);
                let (rel_rms, max_abs, snr) = snr_db(&got, &ref_f32);
                println!(
                    "{:<10} {:<12} {:<11} {:>10.4e} {:>10.4e} {:>8.2} dB",
                    tname,
                    dname,
                    mode.name(),
                    rel_rms,
                    max_abs,
                    snr
                );
                match mode {
                    PrefillMoeI8Mode::Row => rms_row = rel_rms,
                    PrefillMoeI8Mode::B256 => rms_b256 = rel_rms,
                    PrefillMoeI8Mode::B128 => rms_b128 = rel_rms,
                    _ => {}
                }
            }
            assert!(
                rms_b256 < rms_row,
                "{tname}/{dname}: expected B256 ({rms_b256:.3e}) < Row ({rms_row:.3e})"
            );
            assert!(
                rms_b128 < rms_b256,
                "{tname}/{dname}: expected B128 ({rms_b128:.3e}) < B256 ({rms_b256:.3e})"
            );
        }
    }
}
