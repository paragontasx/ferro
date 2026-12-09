//! Shared test helpers for `model-common`.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, MetalBatch, ScratchPool, View, metal};
use hrnax_format::Tier;
use hrnax_kernels::{HrnaxKernels, KernelOpts};
use hrnax_ref::rng::SplitMix64;
use model_common::{Cx, HrnaxBankRef, HrnaxLinearRef, PlainTensor, WeightSource};
use ops::Ops;
use safetensors_mmap::Dtype;

pub type B = MetalBackend;
pub type V = View<B>;

pub fn backend() -> Arc<B> {
    static B: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    B.get_or_init(|| Arc::new(metal().expect("a Metal device")))
        .clone()
}

pub fn cx() -> Cx<MetalBackend> {
    static C: OnceLock<Cx<MetalBackend>> = OnceLock::new();
    C.get_or_init(|| {
        let b = backend();
        let pool = ScratchPool::default();
        let ops = Arc::new(Ops::new(Arc::clone(&b), pool.clone()).expect("ops"));
        let hrnax =
            Arc::new(HrnaxKernels::new_with_pool(b, KernelOpts::default(), pool).expect("hrnax"));
        Cx::new(ops).with_hrnax(hrnax)
    })
    .clone()
}

pub fn run<T>(b: &Arc<B>, f: impl FnOnce(&mut MetalBatch) -> T) -> (T, f64) {
    let mut batch = b.begin();
    let t = f(&mut batch);
    let secs = b.wait(b.commit(batch)).expect("batch").gpu_seconds;
    (t, secs)
}

pub fn as_elem(elem: Elem, v: f32) -> f32 {
    ops::cpu::round(elem, v)
}

pub fn inputs(seed: u64, rows: usize, cols: usize, elem: Elem, scale: f32) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51A);
    (0..rows * cols)
        .map(|_| as_elem(elem, (rng.normal_f64() as f32) * scale))
        .collect()
}

pub fn upload_f32_as(b: &Arc<B>, elem: Elem, vals: &[f32]) -> V {
    let bytes = host::encode_f32(elem, vals);
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    View::new(buf, elem, vals.len() as u64)
}

pub fn zeros(b: &Arc<B>, elem: Elem, len: usize) -> V {
    View::new(
        b.alloc((len * elem.size()).max(4) as u64, BufKind::Scratch)
            .unwrap(),
        elem,
        len as u64,
    )
}

pub fn read_bytes(b: &Arc<B>, v: &V) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut out).unwrap();
    out
}

pub fn read_f32(b: &Arc<B>, v: &V) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(b, v))
}

pub fn read_u32(b: &Arc<B>, v: &V) -> Vec<u32> {
    host::bytes_u32(&read_bytes(b, v))
}

pub struct HrnaxLinEntry {
    pub inf: u32,
    pub outf: u32,
    pub tier: Tier,
    pub w: Vec<u8>,
    pub s: Vec<u8>,
    pub su: Vec<u8>,
    pub su_key: Option<u64>,
}

pub struct HrnaxBankEntry {
    pub e: u32,
    pub h: u32,
    pub i: u32,
    pub tier: Tier,
    pub gu_w: Vec<u8>,
    pub gu_s: Vec<u8>,
    pub gu_su: Vec<u8>,
    pub dn_w: Vec<u8>,
    pub dn_s: Vec<u8>,
    pub dn_su: Vec<u8>,
}

#[derive(Default)]
pub struct MemSource {
    pub plains: HashMap<String, PlainTensor>,
    pub linears: HashMap<String, HrnaxLinEntry>,
    pub banks: HashMap<String, HrnaxBankEntry>,
}

impl MemSource {
    pub fn put_plain(&mut self, name: &str, dtype: Dtype, shape: &[u64], vals: &[f32]) {
        self.plains
            .insert(name.to_string(), PlainTensor::from_f32(dtype, shape, vals));
    }
}

impl WeightSource for MemSource {
    fn plain(&self, name: &str) -> Option<PlainTensor> {
        self.plains.get(name).cloned()
    }

    fn with_hrnax_linear(&self, base: &str, f: &mut dyn FnMut(HrnaxLinearRef<'_>)) -> bool {
        let Some(e) = self.linears.get(base) else {
            return false;
        };
        f(HrnaxLinearRef {
            in_features: e.inf,
            out_features: e.outf,
            tier: e.tier,
            w: &e.w,
            s: &e.s,
            su: &e.su,
            su_key: e.su_key,
        });
        true
    }

    fn with_hrnax_bank(&self, prefix: &str, f: &mut dyn FnMut(HrnaxBankRef<'_>)) -> bool {
        let Some(b) = self.banks.get(prefix) else {
            return false;
        };
        f(HrnaxBankRef {
            experts: b.e,
            hidden: b.h,
            inter: b.i,
            tier: b.tier,
            codec: hrnax_format::BaseExpertCodec::T4,
            gate_up_w: &b.gu_w,
            gate_up_s: &b.gu_s,
            gate_up_su: &b.gu_su,
            down_w: &b.dn_w,
            down_s: &b.dn_s,
            down_su: &b.dn_su,
        });
        true
    }
}

/// CPU FP32 twin of the sigmoid router.
#[allow(clippy::too_many_arguments)]
pub fn twin_router(
    w: &[f32],
    bias: &[f32],
    x: &[f32],
    rows: usize,
    experts: usize,
    hidden: usize,
    top: usize,
    factor: f32,
    norm: bool,
    eps: f32,
) -> (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let logits = ops::cpu::matmul(w, 1, experts, hidden, x, rows, Elem::F32);
    let mut scores = vec![0.0f32; rows * experts];
    let mut sel = vec![0.0f32; rows * experts];
    for r in 0..rows {
        for e in 0..experts {
            let s = (1.0f64 / (1.0 + (-f64::from(logits[r * experts + e])).exp())) as f32;
            scores[r * experts + e] = s;
            sel[r * experts + e] = s + bias[e];
        }
    }
    let ids = ops::cpu::topk_small(&sel, rows, experts, top);
    let mut weights = vec![0.0f32; rows * top];
    for r in 0..rows {
        let mut sum = 0.0f32;
        for k in 0..top {
            sum += scores[r * experts + ids[r * top + k] as usize];
        }
        let denom = if norm { sum + eps } else { 1.0 };
        for k in 0..top {
            let s = scores[r * experts + ids[r * top + k] as usize];
            weights[r * top + k] = (s / denom) * factor;
        }
    }
    (ids, weights, scores, sel)
}
