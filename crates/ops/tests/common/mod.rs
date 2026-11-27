//! Test support for `ops`: one backend and one `Ops` per test binary, uploads, reads, seeded values.

#![allow(dead_code)]

use std::sync::{Arc, OnceLock};

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, MetalBatch, ScratchPool, View, metal};
use hrnax_ref::rng::SplitMix64;
use ops::Ops;

pub type B = MetalBackend;
pub type V = View<MetalBackend>;

pub fn backend() -> Arc<B> {
    static B: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    B.get_or_init(|| Arc::new(metal().expect("a Metal device")))
        .clone()
}

pub fn ops() -> &'static Ops<B> {
    static O: OnceLock<Ops<MetalBackend>> = OnceLock::new();
    O.get_or_init(|| Ops::new(backend(), ScratchPool::default()).expect("ops"))
}

/// A fresh `Ops` (for tests that override bodies).
pub fn fresh_ops() -> Ops<B> {
    Ops::new(backend(), ScratchPool::default()).expect("ops")
}

pub fn run<T>(f: impl FnOnce(&mut MetalBatch) -> T) -> T {
    let b = backend();
    let mut batch = b.begin();
    let t = f(&mut batch);
    b.wait(b.commit(batch)).expect("the batch ran");
    t
}

pub fn upload_bytes(elem: Elem, bytes: &[u8]) -> V {
    let b = backend();
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, bytes).unwrap();
    View::new(buf, elem, (bytes.len() / elem.size()) as u64)
}

pub fn upload(elem: Elem, v: &[f32]) -> V {
    upload_bytes(elem, &host::encode_f32(elem, v))
}

pub fn upload_u32(v: &[u32]) -> V {
    upload_bytes(Elem::U32, &host::u32_bytes(v))
}

pub fn upload_i32(v: &[i32]) -> V {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(Elem::I32, &bytes)
}

pub fn zeros(elem: Elem, len: usize) -> V {
    let b = backend();
    View::new(
        b.alloc((len * elem.size()).max(4) as u64, BufKind::Scratch)
            .unwrap(),
        elem,
        len as u64,
    )
}

pub fn read_bytes(v: &V) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    backend().read(&v.buf, v.offset, &mut out).unwrap();
    out
}

pub fn read_f32(v: &V) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(v))
}

pub fn read_u32(v: &V) -> Vec<u32> {
    host::bytes_u32(&read_bytes(v))
}

pub fn read_i32(v: &V) -> Vec<i32> {
    read_bytes(v)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

/// Seeded normal values scaled by `scale`, as exact values of `elem`.
pub fn values(seed: u64, n: usize, elem: Elem, scale: f32) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0F5);
    (0..n)
        .map(|_| ops::cpu::round(elem, (rng.normal_f64() as f32) * scale))
        .collect()
}

pub const FLOATS: [Elem; 3] = [Elem::F16, Elem::BF16, Elem::F32];
pub const SEEDS: u64 = 8;

/// Asserts the GPU's bytes equal the twin's encoded bytes, naming the first difference.
pub fn assert_bytes(what: &str, got: &V, twin: &[f32]) {
    let want = host::encode_f32(got.elem, twin);
    let have = read_bytes(got);
    if have != want {
        let es = got.elem.size();
        let i = (0..have.len() / es)
            .find(|&i| have[i * es..(i + 1) * es] != want[i * es..(i + 1) * es])
            .unwrap();
        let g = host::decode_f32(got.elem, &have[i * es..(i + 1) * es])[0];
        panic!(
            "{what}: element {i} of {}: gpu {g:e} twin {:e} ({:?})",
            have.len() / es,
            twin[i],
            got.elem
        );
    }
}

/// One step of `elem` at `v` (the spacing of representable values there); 0 for F32 (G1's first term vanishes).
pub fn step(elem: Elem, v: f64) -> f64 {
    let a = v.abs();
    match elem {
        Elem::F32 => 0.0,
        Elem::BF16 => {
            if a < f64::from(f32::MIN_POSITIVE) {
                2f64.powi(-133)
            } else {
                2f64.powi(a.log2().floor() as i32 - 7)
            }
        }
        Elem::F16 => {
            if a < 2f64.powi(-14) {
                2f64.powi(-24)
            } else {
                2f64.powi(a.log2().floor() as i32 - 10)
            }
        }
        _ => panic!("step of {elem:?}"),
    }
}

/// One step of `elem` at `v`, F32 included (its own ulp): S1's tolerance.
pub fn ulp(elem: Elem, v: f32) -> f64 {
    match elem {
        Elem::F32 => {
            let a = v.abs();
            if a < f32::MIN_POSITIVE {
                f64::from(f32::from_bits(1))
            } else {
                2f64.powi(f64::from(a).log2().floor() as i32 - 23)
            }
        }
        e => step(e, f64::from(v)),
    }
}

/// G1: per element `|got − t| ≤ ½·step_out(t) + in·2⁻²⁴·Σ|w·x|`. Returns the worst ratio of error to bar.
pub fn g1(got: &[f32], truth: &[f64], mag: &[f64], inf: usize, out: Elem) -> Result<f64, String> {
    let mut worst = 0f64;
    for i in 0..got.len() {
        let bar = 0.5 * step(out, truth[i]) + inf as f64 * 2f64.powi(-24) * mag[i];
        let err = (f64::from(got[i]) - truth[i]).abs();
        if !got[i].is_finite() || err > bar {
            return Err(format!(
                "G1 at {i}: got {} truth {} err {err:e} bar {bar:e}",
                got[i], truth[i]
            ));
        }
        if bar > 0.0 {
            worst = worst.max(err / bar);
        }
    }
    Ok(worst)
}

/// S1: every element within one step of the output type of the twin's value, and at least 99% byte-equal. Returns the
/// fraction byte-equal.
pub fn s1(got: &[f32], twin: &[f32], out: Elem) -> Result<f64, String> {
    let mut equal = 0usize;
    for i in 0..got.len() {
        if got[i].to_bits() == twin[i].to_bits() {
            equal += 1;
            continue;
        }
        let d = (f64::from(got[i]) - f64::from(twin[i])).abs();
        if !got[i].is_finite() || d > ulp(out, twin[i]) * 1.0000001 {
            return Err(format!(
                "S1 at {i}: got {} twin {} ({out:?})",
                got[i], twin[i]
            ));
        }
    }
    let frac = equal as f64 / got.len() as f64;
    if frac < 0.99 {
        return Err(format!("S1: only {:.4} byte-equal", frac));
    }
    Ok(frac)
}
