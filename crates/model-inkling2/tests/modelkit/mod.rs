//! Test support for the whole-model tests: the tiny fixture as a weight source and as twin weights,
//! compute contexts, and comparisons.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::Tier;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::source::{HrnaxBankRef, HrnaxLinearRef, PlainTensor};
use model_common::{Cx, WeightSource};
use model_inkling2::twin::weights::{Plain, read_plain};
use model_inkling2::twin::{State, TextConfig, Trace, Twin, TwinError, Variant, Weights};
use model_inkling2::{Input, Logits, Model, ModelOpts, Slot};
use ops::Ops;
use safetensors_mmap::{Dtype, Shard};

pub type B = MetalBackend;

pub fn backend() -> Arc<B> {
    static BK: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    BK.get_or_init(|| Arc::new(metal().expect("a Metal device")))
        .clone()
}

/// A fresh context: its own pipeline caches and trace (tests that trace must not share one).
pub fn fresh_cx() -> Cx<B> {
    let b = backend();
    let pool = ScratchPool::default();
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool.clone()).expect("ops"));
    let hrnax =
        Arc::new(HrnaxKernels::new_with_pool(b, HrnaxKernelOpts::default(), pool).expect("hrnax"));
    Cx::new(ops).with_hrnax(hrnax)
}

/// One shared context for the tests that do not trace.
pub fn cx() -> Cx<B> {
    static C: OnceLock<Cx<MetalBackend>> = OnceLock::new();
    C.get_or_init(fresh_cx).clone()
}

pub fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inkling2")
}

/// Owned synthetic `hrnax-v1` dense linear tensors for in-memory test sources.
#[derive(Clone)]
pub struct HrnaxLinEntry {
    pub in_features: u32,
    pub out_features: u32,
    pub tier: Tier,
    pub w: Vec<u8>,
    pub s: Vec<u8>,
    pub su: Vec<u8>,
}

/// Owned synthetic `hrnax-v1` stacked expert bank tensors for in-memory test sources.
#[derive(Clone)]
pub struct HrnaxBankEntry {
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub tier: Tier,
    pub gate_up_w: Vec<u8>,
    pub gate_up_s: Vec<u8>,
    pub gate_up_su: Vec<u8>,
    pub down_w: Vec<u8>,
    pub down_s: Vec<u8>,
    pub down_su: Vec<u8>,
}

fn fill_rand_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(n);
    let mut next = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        s.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    for _ in 0..(n / 8) {
        out.extend_from_slice(&next().to_le_bytes());
    }
    let rem = n % 8;
    if rem > 0 {
        out.extend_from_slice(&next().to_le_bytes()[..rem]);
    }
    out
}

fn fill_f16_scales(seed: u64, n: usize, base: f32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1;
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
        let val = base * (0.5 + u);
        out.extend_from_slice(&half::f16::from_f32(val).to_bits().to_le_bytes());
    }
    out
}

fn fill_f16_su(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x94D0_49BB_1331_11EB) | 1;
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let r = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let sign = if (r & 1) == 0 { -1.0f32 } else { 1.0f32 };
        let mag = 0.75 + 0.5 * ((r >> 40) as f32 / (1u64 << 24) as f32);
        out.extend_from_slice(&half::f16::from_f32(sign * mag).to_bits().to_le_bytes());
    }
    out
}

pub fn hrnax_lin(seed: u64, in_features: u32, out_features: u32, tier: Tier) -> HrnaxLinEntry {
    let w_len = (u64::from(out_features) * tier.row_bytes(in_features)) as usize;
    let base = match tier {
        Tier::T8 => 0.014 / (in_features as f32).sqrt(),
        Tier::T4 => 0.22 / (in_features as f32).sqrt(),
    };
    HrnaxLinEntry {
        in_features,
        out_features,
        tier,
        w: fill_rand_bytes(seed ^ 1, w_len),
        s: fill_f16_scales(seed ^ 2, out_features as usize, base),
        su: fill_f16_su(seed ^ 3, in_features as usize),
    }
}

pub fn hrnax_bank(seed: u64, experts: u32, hidden: u32, inter: u32, tier: Tier) -> HrnaxBankEntry {
    let gu_rows = (u64::from(experts) * 2 * u64::from(inter)) as usize;
    let gu_w_len = (gu_rows as u64 * tier.row_bytes(hidden)) as usize;
    let dn_rows = (u64::from(experts) * u64::from(hidden)) as usize;
    let dn_w_len = (dn_rows as u64 * tier.row_bytes(inter)) as usize;
    let gu_base = match tier {
        Tier::T8 => 0.014 / (hidden as f32).sqrt(),
        Tier::T4 => 0.22 / (hidden as f32).sqrt(),
    };
    let dn_base = match tier {
        Tier::T8 => 0.014 / (inter as f32).sqrt(),
        Tier::T4 => 0.22 / (inter as f32).sqrt(),
    };
    HrnaxBankEntry {
        experts,
        hidden,
        inter,
        tier,
        gate_up_w: fill_rand_bytes(seed ^ 11, gu_w_len),
        gate_up_s: fill_f16_scales(seed ^ 12, gu_rows, gu_base),
        gate_up_su: fill_f16_su(seed ^ 13, hidden as usize),
        down_w: fill_rand_bytes(seed ^ 14, dn_w_len),
        down_s: fill_f16_scales(seed ^ 15, dn_rows, dn_base),
        down_su: fill_f16_su(seed ^ 16, (experts * inter) as usize),
    }
}

/// Plain tensors and optional synthetic `hrnax-v1` linears/banks by name.
#[derive(Default)]
pub struct MapSource {
    pub plains: HashMap<String, PlainTensor>,
    pub hrnax_linears: HashMap<String, HrnaxLinEntry>,
    pub hrnax_banks: HashMap<String, HrnaxBankEntry>,
}

impl WeightSource for MapSource {
    fn plain(&self, name: &str) -> Option<PlainTensor> {
        self.plains.get(name).cloned()
    }

    fn with_hrnax_linear(&self, base: &str, f: &mut dyn FnMut(HrnaxLinearRef<'_>)) -> bool {
        let Some(e) = self.hrnax_linears.get(base) else {
            return false;
        };
        f(HrnaxLinearRef {
            in_features: e.in_features,
            out_features: e.out_features,
            tier: e.tier,
            w: &e.w,
            s: &e.s,
            su: &e.su,
            su_key: None,
        });
        true
    }

    fn with_hrnax_bank(&self, experts_prefix: &str, f: &mut dyn FnMut(HrnaxBankRef<'_>)) -> bool {
        let Some(b) = self.hrnax_banks.get(experts_prefix) else {
            return false;
        };
        f(HrnaxBankRef {
            experts: b.experts,
            hidden: b.hidden,
            inter: b.inter,
            tier: b.tier,
            codec: hrnax_format::BaseExpertCodec::T4,
            gate_up_w: &b.gate_up_w,
            gate_up_s: &b.gate_up_s,
            gate_up_su: &b.gate_up_su,
            down_w: &b.down_w,
            down_s: &b.down_s,
            down_su: &b.down_su,
        });
        true
    }
}

/// Which tiny model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The fixture as recorded: every linear plain.
    Plain,
}

pub struct Tiny {
    pub kind: Kind,
    pub cfg: TextConfig,
    pub src: MapSource,
    pub weights: Weights,
    pub prompts: HashMap<String, Vec<u32>>,
}

pub fn meta() -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir().join("inkling2_tiny.json")).unwrap()).unwrap()
}

fn shard() -> &'static Shard {
    static S: OnceLock<Shard> = OnceLock::new();
    S.get_or_init(|| Shard::open(&dir().join("inkling2_tiny_weights.safetensors")).unwrap())
}

pub fn tiny(kind: Kind) -> &'static Tiny {
    static P: OnceLock<Tiny> = OnceLock::new();
    match kind {
        Kind::Plain => P.get_or_init(|| build(kind)),
    }
}

fn build(kind: Kind) -> Tiny {
    let m = meta();
    let tc = m["config"]["text_config"].clone();
    let cfg = TextConfig::from_json(&tc).unwrap();
    let sh = shard();
    let mut src = MapSource::default();
    for t in sh.tensors() {
        src.plains.insert(
            t.name.clone(),
            PlainTensor {
                dtype: t.dtype.expect("a known dtype"),
                shape: t.shape.clone(),
                bytes: sh.bytes(t).to_vec(),
            },
        );
    }
    let weights = Weights::load(&cfg, &|n: &str| -> Option<Result<Plain, TwinError>> {
        read_plain(sh, n)
    })
    .unwrap();
    let prompts = m["prompts"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect(),
            )
        })
        .collect();
    Tiny {
        kind,
        cfg,
        src,
        weights,
        prompts,
    }
}

impl Tiny {
    pub fn model(&self, cx: Cx<B>, kv: Elem) -> Model<B> {
        Model::load(
            self.cfg.clone(),
            &self.src,
            cx,
            ModelOpts {
                kv,
                ..ModelOpts::default()
            },
        )
        .expect("model load")
    }

    pub fn twin(&self) -> Twin<'_> {
        Twin {
            cfg: &self.cfg,
            w: &self.weights,
            variant: Variant::default(),
        }
    }

    /// The twin over `ids` in calls of `chunks` rows; its trace and logits.
    pub fn twin_run(&self, ids: &[u32], chunk: usize) -> (Trace, Vec<Vec<f64>>, State) {
        let tw = self.twin();
        let mut st = State::new(&self.cfg);
        let mut tr = Trace::default();
        let mut logits = Vec::new();
        for c in ids.chunks(chunk) {
            logits.extend(tw.forward(&mut st, c, &mut tr));
        }
        (tr, logits, st)
    }
}

/// `n` pseudo-random token ids below the unpadded vocabulary.
pub fn ids(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % vocab as u64) as u32
        })
        .collect()
}

pub fn read_bytes(v: &View<B>) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    backend().read(&v.buf, v.offset, &mut out).unwrap();
    out
}

pub fn read_f32(v: &View<B>) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(v))
}

pub fn read_u32(v: &View<B>) -> Vec<u32> {
    host::bytes_u32(&read_bytes(v))
}

pub fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s) = (0f64, 0f64);
    for (x, y) in got.iter().zip(want) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        e += (x - y) * (x - y);
        s += y * y;
    }
    (e / s.max(1e-300)).sqrt()
}

/// Prefill of all `ids` in chunks of `chunk` rows; the logits of every row, as bytes per row.
pub fn prefill_rows(m: &Model<B>, slot: &mut Slot<B>, ids: &[u32], chunk: usize) -> Vec<Vec<u8>> {
    let mut rows = Vec::new();
    for c in ids.chunks(chunk) {
        let v = m
            .prefill(slot, &Input::text(c), Logits::All, None)
            .unwrap()
            .unwrap();
        let b = read_bytes(&v);
        let w = b.len() / c.len();
        rows.extend(b.chunks(w).map(<[u8]>::to_vec));
    }
    rows
}

/// Decode of `ids` one step of `n` rows at a time (every row committed); logits bytes per row.
pub fn decode_rows(m: &Model<B>, slot: &mut Slot<B>, ids: &[u32], n: usize) -> Vec<Vec<u8>> {
    let mut rows = Vec::new();
    for c in ids.chunks(n) {
        let v = m.decode(slot, c).unwrap();
        let b = read_bytes(&v);
        let w = b.len() / c.len();
        rows.extend(b.chunks(w).map(<[u8]>::to_vec));
    }
    rows
}

/// The slot's live state as named byte parts.
pub fn snapshot(slot: &Slot<B>) -> Vec<(String, Vec<u8>)> {
    slot.snapshot(backend().as_ref()).unwrap()
}

/// The first part where two snapshots differ, if any.
pub fn first_diff(a: &[(String, Vec<u8>)], b: &[(String, Vec<u8>)]) -> Option<String> {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .find(|(x, y)| x != y)
        .map(|(x, _)| x.0.clone())
}

pub fn dtype_f32() -> Dtype {
    Dtype::F32
}
