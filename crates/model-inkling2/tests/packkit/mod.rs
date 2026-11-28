//! Shared support for the toy-pack tests: decode a toy `hrnax` pack in `f64` into the CPU twin's
//! weights (dense HR-NAX linears, stacked HR-NAX expert banks, plain tensors).

#![allow(dead_code)]

use std::collections::HashMap;

use hrnax_format::{HrnaxPack, NativeFormat, Tier};
use hrnax_ref::native::{decode_mxfp8, decode_nvfp4};
use hrnax_ref::{decode_f16_le, full_row_inv_rotate_f64, unpack_i4_le};
use model_inkling2::twin::weights::Plain;
use model_inkling2::twin::{TextConfig, TwinError, Weights};

/// Dequantize a quantized `[rows, k]` HR-NAX matrix in `f64` back to unrotated weights
/// `W_eff[n, :] = Q^T(s[n] * (q[n, :] + 0.5)) ⊙ su_inv[:]`, matching `x' (W')^T = x W_eff^T`.
pub fn dequant_hrnax_matrix_f64(
    tier: Tier,
    rows: usize,
    k: usize,
    w_bytes: &[u8],
    s_f64: &[f64],
    su_inv_f64: &[f64],
) -> Vec<f64> {
    assert_eq!(s_f64.len(), rows);
    assert_eq!(su_inv_f64.len(), k);
    let row_bytes = tier.row_bytes(k as u32) as usize;
    assert_eq!(w_bytes.len(), rows * row_bytes);
    let mut mat = vec![0.0f64; rows * k];
    for r in 0..rows {
        let s = s_f64[r];
        let src = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut mat[r * k..(r + 1) * k];
        match tier {
            Tier::T8 => {
                for c in 0..k {
                    dst[c] = s * (f64::from(src[c] as i8) + 0.5);
                }
            }
            Tier::T4 => {
                let q = unpack_i4_le(src);
                for c in 0..k {
                    dst[c] = s * (f64::from(q[c]) + 0.5);
                }
            }
        }
    }
    full_row_inv_rotate_f64(&mut mat, k);
    for r in 0..rows {
        let dst = &mut mat[r * k..(r + 1) * k];
        for c in 0..k {
            dst[c] *= su_inv_f64[c];
        }
    }
    mat
}

/// Decode every plain and `hrnax-v1` quantized tensor in `pack` in `f64` into the CPU `twin`'s `Weights`.
pub fn dequant_pack_to_twin(cfg: &TextConfig, pack: &HrnaxPack) -> Weights {
    let mut dense: HashMap<String, Plain> = HashMap::new();

    // 1. Dense HR-NAX linears (`unembed` + 6 attention projections per layer).
    for g in &pack.admission().dense_groups {
        if !g.base.starts_with("model.llm.") {
            continue;
        }
        let rows = g.out_features as usize;
        let k = g.in_features as usize;
        let s_f64 = decode_f16_le(pack.bytes(g.s));
        let su_f64 = decode_f16_le(pack.bytes(g.su));
        let w = dequant_hrnax_matrix_f64(g.tier, rows, k, pack.bytes(g.w), &s_f64, &su_f64);
        dense.insert(format!("{}.weight", g.base), (vec![rows, k], w));
    }

    // 1b. `hrnax-v4` Zipf-split unembed head (T8 top rows + T4 tail rows scattered via `vocab_perm`).
    if let Some(z) = &pack.admission().zipf_head
        && z.base.starts_with("model.llm.")
    {
        let k = z.in_features as usize;
        let vocab = z.vocab_size as usize;
        let n8 = z.t8_rows as usize;
        let n4 = z.t4_rows as usize;
        let su_f64 = decode_f16_le(pack.bytes(z.su));
        let s8 = decode_f16_le(pack.bytes(z.s_t8));
        let s4 = decode_f16_le(pack.bytes(z.s_t4));
        let w8 = dequant_hrnax_matrix_f64(Tier::T8, n8, k, pack.bytes(z.w_t8), &s8, &su_f64);
        let w4 = dequant_hrnax_matrix_f64(Tier::T4, n4, k, pack.bytes(z.w_t4), &s4, &su_f64);
        let perm_bytes = pack.bytes(z.vocab_perm);
        let mut full = vec![0.0f64; vocab * k];
        for (r, chunk) in perm_bytes.as_chunks::<4>().0.iter().enumerate() {
            let vid = u32::from_le_bytes(*chunk) as usize;
            let src = if r < n8 {
                &w8[r * k..(r + 1) * k]
            } else {
                let r4 = r - n8;
                &w4[r4 * k..(r4 + 1) * k]
            };
            full[vid * k..(vid + 1) * k].copy_from_slice(src);
        }
        dense.insert(format!("{}.weight", z.base), (vec![vocab, k], full));
    }

    // 2. Stacked HR-NAX routed expert banks (`gate_up` interleaved even=gate/odd=up + per-expert `down`).
    for b in &pack.admission().expert_banks {
        let e_n = b.experts as usize;
        let h = b.hidden as usize;
        let i = b.inter as usize;
        let gu_row_bytes = b.tier.row_bytes(b.hidden) as usize;
        let dn_row_bytes = b.tier.row_bytes(b.inter) as usize;
        let gu_w_all = pack.bytes(b.gate_up_w);
        let gu_s_all = decode_f16_le(pack.bytes(b.gate_up_s));
        let gu_su = decode_f16_le(pack.bytes(b.gate_up_su));
        let dn_w_all = pack.bytes(b.down_w);
        let dn_s_all = decode_f16_le(pack.bytes(b.down_s));
        let dn_su_all = decode_f16_le(pack.bytes(b.down_su));

        for e in 0..e_n {
            let gu_w = &gu_w_all[e * (2 * i) * gu_row_bytes..(e + 1) * (2 * i) * gu_row_bytes];
            let gu_s = &gu_s_all[e * (2 * i)..(e + 1) * (2 * i)];
            let gu_full = dequant_hrnax_matrix_f64(b.tier, 2 * i, h, gu_w, gu_s, &gu_su);
            // Un-interleave even rows = gate, odd rows = up.
            let mut gate = Vec::with_capacity(i * h);
            let mut up = Vec::with_capacity(i * h);
            for r in 0..i {
                gate.extend_from_slice(&gu_full[(2 * r) * h..(2 * r + 1) * h]);
                up.extend_from_slice(&gu_full[(2 * r + 1) * h..(2 * r + 2) * h]);
            }
            dense.insert(
                format!("{}.{e}.gate_proj.weight", b.prefix),
                (vec![i, h], gate),
            );
            dense.insert(format!("{}.{e}.up_proj.weight", b.prefix), (vec![i, h], up));

            let dn_w = &dn_w_all[e * h * dn_row_bytes..(e + 1) * h * dn_row_bytes];
            let dn_s = &dn_s_all[e * h..(e + 1) * h];
            let dn_su = &dn_su_all[e * i..(e + 1) * i];
            let dn = dequant_hrnax_matrix_f64(b.tier, h, i, dn_w, dn_s, dn_su);
            dense.insert(
                format!("{}.{e}.down_proj.weight", b.prefix),
                (vec![h, i], dn),
            );
        }
    }

    // 3. Native `hrnax-v3` expert banks, decoded exactly (`g = amax / denom`, one f32 division).
    for b in &pack.admission().native_banks {
        let (e_n, h, i) = (b.experts as usize, b.hidden as usize, b.inter as usize);
        let g = b.global_scales(pack.pack());
        let dec = |codes: &[u8], scales: &[u8], e: usize, n: usize, k: usize, g: Option<f32>| {
            let (cb, sb) = match b.format {
                NativeFormat::Nvfp4 => (n * k / 2, n * k / 16),
                NativeFormat::Mxfp8 => (n * k, n * k / 32),
            };
            let (c, s) = (&codes[e * cb..(e + 1) * cb], &scales[e * sb..(e + 1) * sb]);
            match b.format {
                NativeFormat::Nvfp4 => decode_nvfp4(c, s, g.expect("NVFP4 g"), n, k),
                NativeFormat::Mxfp8 => decode_mxfp8(c, s, n, k),
            }
        };
        for e in 0..e_n {
            let g13 = g.as_ref().map(|(a, _)| a[e]);
            let g2 = g.as_ref().map(|(_, c)| c[e]);
            let gu = dec(pack.bytes(b.w13), pack.bytes(b.w13_scale), e, 2 * i, h, g13);
            let mut gate = Vec::with_capacity(i * h);
            let mut up = Vec::with_capacity(i * h);
            for r in 0..i {
                gate.extend_from_slice(&gu[(2 * r) * h..(2 * r + 1) * h]);
                up.extend_from_slice(&gu[(2 * r + 1) * h..(2 * r + 2) * h]);
            }
            dense.insert(
                format!("{}.{e}.gate_proj.weight", b.prefix),
                (vec![i, h], gate),
            );
            dense.insert(format!("{}.{e}.up_proj.weight", b.prefix), (vec![i, h], up));
            let dn = dec(pack.bytes(b.w2), pack.bytes(b.w2_scale), e, h, i, g2);
            dense.insert(
                format!("{}.{e}.down_proj.weight", b.prefix),
                (vec![h, i], dn),
            );
        }
    }

    Weights::load(cfg, &|name: &str| -> Option<Result<Plain, TwinError>> {
        if let Some(p) = dense.get(name) {
            return Some(Ok(p.clone()));
        }
        let id = pack.plain(name)?;
        let e = pack.entry(id);
        let bytes = pack.bytes(id);
        let shape: Vec<usize> = e.shape.iter().map(|&d| d as usize).collect();
        let vals: Vec<f64> = match e.dtype? {
            safetensors_mmap::Dtype::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_bits(u16::from_le_bytes(*b)).to_f64())
                .collect(),
            safetensors_mmap::Dtype::F16 => decode_f16_le(bytes),
            safetensors_mmap::Dtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
            other => {
                return Some(Err(TwinError::Weights(format!(
                    "{name}: unsupported plain dtype {other:?}"
                ))));
            }
        };
        Some(Ok((shape, vals)))
    })
    .expect("dequantize HR-NAX pack into twin Weights")
}
