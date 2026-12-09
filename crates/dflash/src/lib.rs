//! The DFlash2 block drafter for Inkling 2.
//!
//! The drafter's exact forward, with sources, is `docs/dflash2-notes.md`. Includes admission (`config`,
//! `manifest`, `load`), the [`DraftTarget`] trait, the CPU twin of the whole forward and of the chain selection
//! (`twin`), the tiny and scripted drafters for tests (`testkit`), and the GPU forward, ring, and selector kernels
//! (`ctx`, `forward`, `kernels`, `select`, `path`): [`GpuDrafter`] with a [`GpuRing`] per request, written against
//! [`DraftTargetGpu`].

#![forbid(unsafe_code)]

pub mod config;
pub mod cost;
pub mod ctx;
pub mod forward;
pub mod gate;
pub mod kernels;
pub mod load;
pub mod lookup;
pub mod manifest;
pub mod path;
mod persistent;
pub mod select;
pub mod source;
pub mod target;
pub mod testkit;
pub mod tree;
pub mod twin;

pub use config::{DrafterConfig, Pin};
pub use cost::{CostTable, CtxBucket};
pub use ctx::{BatchRingAppend, GpuRing, ring_bytes_per_token};
pub use forward::{DeviceWeights, DrafterMat, DrafterWeightDtype, GpuDrafter};
pub use gate::{
    GATE_DECAY, GATE_INKLING_MARGIN, GATE_INKLING_RETRIAL_CAP_TOKENS, GATE_INKLING_RETRIAL_TOKENS,
    GATE_INKLING_WINDOW, GATE_MARGIN, GATE_PROBE_TICKS, GATE_REPROBE_TOKENS, GATE_RETRIAL_TOKENS,
    GATE_WINDOW, Gate, GateConfig, GateState,
};
pub use kernels::Kit;
pub use load::{Discovery, HOT_VOCAB, HotVocab, Loaded, discover, load};
pub use lookup::{LookupIndex, LookupProposal};
pub use select::{DraftBufs, DraftLattice, GpuDraft, GpuProposer, PairDraftIn};
pub use source::{ChainSource, OracleSource, RandomSource, ScriptedSource};
pub use target::{
    DraftTarget, DraftTargetGpu, Embedding, HotHead, Softcap, SoftcapMode, TargetFacts,
};
pub use tree::{AcceptanceModel, CostModel, DraftTree, TreeCost, TreeSampling, build_tree};

/// A source of draft chains for a round: the twin, the GPU drafter, or a scripted one in tests.
/// A proposal never changes output: it only decides how many verify rows a round tries.
pub trait Proposer {
    /// Record one committed token at `pos`: its concatenated taps in capture order.
    fn commit(&mut self, pos: u64, taps: &[f32]);

    /// Up to `m` draft tokens to follow `root`, which sits at position `anchor`.
    fn propose(&mut self, target: &dyn DraftTarget, root: u32, anchor: u64, m: usize) -> Vec<u32>;
}

/// Why a drafter folder is refused. The caller exits 78 and prints `hivengine: pack refused: <this>`.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error("dflash2/: {file} missing or unreadable: {why}")]
    Unreadable { file: String, why: String },
    #[error("dflash2/config.json: not valid JSON: {0}")]
    ConfigJson(String),
    #[error("dflash2/config.json: {key} is {found}, want {want}")]
    Config {
        key: String,
        found: String,
        want: String,
    },
    #[error("dflash2/model.safetensors: {name} {why}")]
    Tensor { name: String, why: String },
    #[error("dflash2/hot_vocab.json: {0}")]
    HotVocab(String),
}

impl Refusal {
    /// The process exit code for a refused pack.
    pub const EXIT: i32 = 78;

    /// The config key or tensor name refused, when there is one.
    pub fn subject(&self) -> Option<&str> {
        match self {
            Refusal::Config { key, .. } => Some(key),
            Refusal::Tensor { name, .. } => Some(name),
            Refusal::Unreadable { .. } | Refusal::ConfigJson(_) | Refusal::HotVocab(_) => None,
        }
    }
}
