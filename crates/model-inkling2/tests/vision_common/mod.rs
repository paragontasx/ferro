//! Shared by the vision tests: the fixture (`fixtures/inkling2/vision`, made from random weights
//! and generated images) and weight sources over it.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use gpu_rt::{MetalBackend, metal};
use model_common::{PlainTensor, WeightSource};
use model_inkling2::config::VisionConfig;
use model_inkling2::vision::{Pixels, load};
use safetensors_mmap::{Dtype, Shard};

pub fn backend() -> Arc<MetalBackend> {
    static BK: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    BK.get_or_init(|| Arc::new(metal().expect("a Metal device")))
        .clone()
}

pub fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inkling2/vision")
}

pub struct Fixture {
    pub meta: serde_json::Value,
    pub cfg: VisionConfig,
    /// `tower.<image>.<stage>` → (shape, F32 values).
    pub trace: BTreeMap<String, (Vec<u64>, Vec<f32>)>,
    pub plains: HashMap<String, PlainTensor>,
}

pub fn fixture() -> &'static Fixture {
    static FX: OnceLock<Fixture> = OnceLock::new();
    FX.get_or_init(|| {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir().join("vision.json")).unwrap()).unwrap();
        let cfg = VisionConfig::from_json(&meta["vision_config"]).expect("vision config");
        let t = Shard::open(&dir().join("vision_trace.safetensors")).unwrap();
        let trace = t
            .tensors()
            .iter()
            .filter(|e| e.name.starts_with("tower."))
            .map(|e| {
                assert_eq!(e.dtype, Some(Dtype::F32), "{}", e.name);
                let v = t
                    .bytes(e)
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                (e.name.clone(), (e.shape.clone(), v))
            })
            .collect();
        let w = Shard::open(&dir().join("vision_weights.safetensors")).unwrap();
        let plains = w
            .tensors()
            .iter()
            .map(|e| {
                (
                    e.name.clone(),
                    PlainTensor {
                        dtype: e.dtype.unwrap(),
                        shape: e.shape.clone(),
                        bytes: w.bytes(e).to_vec(),
                    },
                )
            })
            .collect();
        Fixture {
            meta,
            cfg,
            trace,
            plains,
        }
    })
}

/// The five tower images: (name, pixels).
pub fn tower_images() -> Vec<(String, Pixels)> {
    fixture().meta["tower_images"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            let bytes =
                std::fs::read(dir().join(format!("images/{}.png", v.as_str().unwrap()))).unwrap();
            (k.clone(), load(&bytes).unwrap())
        })
        .collect()
}

pub fn stage(image: &str, stage: &str) -> &'static [f32] {
    &fixture().trace[&format!("tower.{image}.{stage}")].1
}

#[derive(Default, Clone)]
pub struct Src {
    pub plains: HashMap<String, PlainTensor>,
}

impl WeightSource for Src {
    fn plain(&self, name: &str) -> Option<PlainTensor> {
        self.plains.get(name).cloned()
    }
}

/// The fixture's weights: every linear plain BF16 (matching `hrnax-v1` native BF16 vision storage).
pub fn plain_source() -> Src {
    Src {
        plains: fixture().plains.clone(),
    }
}

/// Relative RMS of `got` against `want`.
pub fn rel_rms(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut r) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output");
        e += (f64::from(*g) - w).powi(2);
        r += w * w;
    }
    (e / r.max(1e-300)).sqrt()
}

pub fn flat(rows: &[Vec<f64>]) -> Vec<f64> {
    rows.iter().flatten().copied().collect()
}
