//! Gate N0 synthetic fixtures: native NVFP4 / MXFP8 expert banks and dense BF16 matrices.
//! Synthetic random bytes only (nothing derived from real weights).

use gpu_rt::{Elem, MetalBackend};
use hrnax_kernels::{NativeExpertMat, NativeFmt};
use hrnax_ref::SplitMix64;
use hrnax_ref::native::{
    decode_mxfp8, decode_nvfp4, f32_to_bf16_bits, f64_to_e4m3, mxfp8_row_max_exp,
};

use super::upload_bytes;

/// Host copy of one native bank (all experts of one matrix).
pub struct NativeHost {
    pub fmt: NativeFmt,
    pub experts: u32,
    pub n: u32,
    pub k: u32,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub g: Vec<f32>,
    pub rexp: Vec<u8>,
}

pub fn fill_random(rng: &mut SplitMix64, buf: &mut [u8]) {
    for chunk in buf.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
}

/// A random native bank. NVFP4: uniform codes, E4M3 block scales spread over [~2^-3, ~8] with ~2%
/// subnormal scales, g per expert near 2^-8. MXFP8: E4M3 codes (NaN codes replaced), E8M0 block
/// exponents in [112, 123] (row spread <= 11, so the half tile fold is exact).
pub fn rand_native(
    rng: &mut SplitMix64,
    fmt: NativeFmt,
    experts: u32,
    n: u32,
    k: u32,
) -> NativeHost {
    let rows = experts as usize * n as usize;
    let mut codes = vec![0u8; rows * fmt.row_bytes(k) as usize];
    fill_random(rng, &mut codes);
    let ns = rows * fmt.scale_row_bytes(k) as usize;
    let mut raw = vec![0u8; ns];
    fill_random(rng, &mut raw);
    let (scales, g): (Vec<u8>, Vec<f32>) = match fmt {
        NativeFmt::NvFp4 => {
            let lut: Vec<u8> = (0..256)
                .map(|i| {
                    if i % 50 == 0 {
                        (1 + (i % 7)) as u8 // subnormal scale bytes 0x01..0x07
                    } else {
                        f64_to_e4m3(2f64.powf(-3.0 + 6.0 * (i as f64) / 255.0))
                    }
                })
                .collect();
            let sc: Vec<u8> = raw.iter().map(|&r| lut[r as usize]).collect();
            let g = (0..experts)
                .map(|e| (2f64.powi(-8) * (1.0 + 0.01 * f64::from(e % 17))) as f32)
                .collect();
            (sc, g)
        }
        NativeFmt::MxFp8 => {
            for c in codes.iter_mut() {
                if *c & 0x7F == 0x7F {
                    *c ^= 0x01; // NaN -> ±448
                }
            }
            let sc: Vec<u8> = raw.iter().map(|&r| 112 + (r % 12)).collect();
            (sc, Vec::new())
        }
    };
    let rexp = match fmt {
        NativeFmt::MxFp8 => mxfp8_row_max_exp(&scales, rows, k as usize),
        NativeFmt::NvFp4 => Vec::new(),
    };
    NativeHost {
        fmt,
        experts,
        n,
        k,
        codes,
        scales,
        g,
        rexp,
    }
}

impl NativeHost {
    /// Exact `f64` weights of expert `e`, `[n, k]` (NVFP4 includes `g`).
    pub fn decoded(&self, e: u32) -> Vec<f64> {
        let (n, k) = (self.n as usize, self.k as usize);
        let cb = n * self.fmt.row_bytes(self.k) as usize;
        let sb = n * self.fmt.scale_row_bytes(self.k) as usize;
        let e = e as usize;
        let codes = &self.codes[e * cb..(e + 1) * cb];
        let scales = &self.scales[e * sb..(e + 1) * sb];
        match self.fmt {
            NativeFmt::NvFp4 => decode_nvfp4(codes, scales, self.g[e], n, k),
            NativeFmt::MxFp8 => decode_mxfp8(codes, scales, n, k),
        }
    }

    pub fn upload(&self, b: &MetalBackend) -> NativeExpertMat<MetalBackend> {
        let m = NativeExpertMat {
            fmt: self.fmt,
            experts: self.experts,
            n: self.n,
            k: self.k,
            w: upload_bytes(b, Elem::U8, &self.codes),
            sc: upload_bytes(b, Elem::U8, &self.scales),
            g: (self.fmt == NativeFmt::NvFp4).then(|| {
                let bytes: Vec<u8> = self.g.iter().flat_map(|v| v.to_le_bytes()).collect();
                upload_bytes(b, Elem::F32, &bytes)
            }),
            rexp: (self.fmt == NativeFmt::MxFp8).then(|| upload_bytes(b, Elem::U8, &self.rexp)),
        };
        m.check().expect("valid native bank");
        m
    }

    /// Bytes per expert (codes + scales).
    pub fn expert_bytes(&self) -> u64 {
        u64::from(self.n) * self.fmt.bytes_per_row(self.k)
    }
}

/// Random BF16 weight bits `[n, k]` (normal, std `std`) as little-endian bytes.
pub fn rand_bf16_bytes(rng: &mut SplitMix64, n: u32, k: u32, std: f64) -> Vec<u8> {
    (0..n as usize * k as usize)
        .flat_map(|_| f32_to_bf16_bits((rng.normal_f64() * std) as f32).to_le_bytes())
        .collect()
}

/// Fast random half/bfloat weight bytes for large ceiling banks: random mantissas and signs with
/// an exponent window around 2^-6 (finite, normal values).
pub fn fast_tw_bytes(rng: &mut SplitMix64, elem: Elem, count: usize) -> Vec<u8> {
    let mut out = vec![0u8; count * 2];
    fill_random(rng, &mut out);
    for c in out.as_chunks_mut::<2>().0 {
        let v = u16::from_le_bytes(*c);
        let bits = match elem {
            // half: sign | exp 9..=12 (2^-6..2^-3) | mantissa
            Elem::F16 => (v & 0x83FF) | ((9 + (v >> 10 & 3)) << 10),
            // bfloat: sign | exp 121..=124 | mantissa
            _ => (v & 0x807F) | ((121 + (v >> 7 & 3)) << 7),
        };
        *c = bits.to_le_bytes();
    }
    out
}
