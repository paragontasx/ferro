//! Test support for the Inkling GPU tests (T6): one backend and kit per binary, uploads, reads, seeded values.

#![allow(dead_code)]

use std::sync::{Arc, OnceLock};

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, MetalBatch, ScratchPool, View, metal};
use model_inkling2::gpu::Kit;
use ops::Ops;

pub type B = MetalBackend;
pub type V = View<MetalBackend>;

pub fn backend() -> Arc<B> {
    static B: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    B.get_or_init(|| Arc::new(metal().expect("a Metal device")))
        .clone()
}

pub fn kit() -> &'static Kit<B> {
    static K: OnceLock<Kit<MetalBackend>> = OnceLock::new();
    K.get_or_init(|| {
        Kit::new(Arc::new(
            Ops::new(backend(), ScratchPool::default()).expect("ops"),
        ))
    })
}

pub fn run<T>(f: impl FnOnce(&mut MetalBatch) -> T) -> T {
    let b = backend();
    let mut batch = b.begin();
    let t = f(&mut batch);
    b.wait(b.commit(batch)).expect("the batch ran");
    t
}

pub fn upload(elem: Elem, v: &[f32]) -> V {
    let bytes = host::encode_f32(elem, v);
    let b = backend();
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    View::new(buf, elem, v.len() as u64)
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

pub fn write_bytes(v: &V, bytes: &[u8]) {
    backend().write(&v.buf, v.offset, bytes).unwrap();
}

pub fn read_f32(v: &V) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(v))
}

/// Values of `elem` (exactly representable), as f32.
pub fn round(elem: Elem, v: &[f32]) -> Vec<f32> {
    host::decode_f32(elem, &host::encode_f32(elem, v))
}

/// SplitMix64 normals, scaled, rounded to `elem`.
pub fn values(seed: u64, n: usize, elem: Elem, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51_7cc1_b727_220a;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let raw: Vec<f32> = (0..n)
        .map(|_| {
            let u1 = ((next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u2 = ((next() >> 11) as f64) / (1u64 << 53) as f64;
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32 * scale
        })
        .collect();
    round(elem, &raw)
}

pub fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// `[n][w]` rows of a flat vector.
pub fn rows64(v: &[f32], w: usize) -> Vec<Vec<f64>> {
    v.chunks(w).map(f64s).collect()
}

/// Relative RMS of `got` against `want`; non-finite fails.
pub fn rel_rms(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output");
        e += (f64::from(*g) - w).powi(2);
        s += w * w;
    }
    (e / s.max(1e-300)).sqrt()
}
