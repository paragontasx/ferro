//! Inkling 2 Mini (`model_type` `inkling2_loop`) on HR-NAX (`hrnax-v1`).
//!
//! - [`config`]: parse and pin `config.json`.
//! - [`twin`]: FP64 CPU text forward checked against reference fixtures.
//! - [`vision`]: image preprocessing, FP64 twin, and tiled GPU vision tower.
//! - [`small`], [`attend`], [`store`], [`store8`], [`ckpt`]: convs, tails, message gates,
//!   relative attention, KV stores, checkpoints, and prefix reuse.
//! - [`layer`], [`looprun`], [`moe`], [`state`], [`model`], [`pack`], [`bill`], [`taps`],
//!   [`tentative`], [`tree`]: 48-visit looped forward, routed HR-NAX experts, DFlash2 taps &
//!   tentative verification, and memory billing.

#![forbid(unsafe_code)]

pub mod twin;

/// `config.json` `model_type` of an Inkling 2 pack.
pub const MODEL_TYPE: &str = "inkling2_loop";

pub mod attend;
pub mod attend_multi;
pub mod bill;
pub mod ckpt;
pub mod config;
pub mod gpu;
pub mod layer;
pub mod looprun;
pub mod model;
pub mod moe;
pub mod pack;
pub mod small;
pub mod state;
pub mod store;
pub mod store8;
pub mod taps;
pub mod tentative;
#[cfg(feature = "testkit")]
pub mod toypack;
pub mod tree;
pub mod vision;

/// The file that marks a toy pack: its `config.json` is not the pinned one.
pub const TOY_MARKER: &str = "hivengine-toy-pack";

/// True in a `testkit` build (tests, `make-toy-pack`): a loader may then read the unpinned config of a pack that
/// carries [`TOY_MARKER`]. False in the release binary, which pins every config.
pub const TOY_READS: bool = cfg!(feature = "testkit");

pub use config::{Config, ConfigError};
pub use model::{BatchSlotIn, Input, Logits, Model, ModelOpts, ReadoutOpts, RowPatch, Taps};
pub use pack::HrnaxPackSource;
pub use state::Slot;
pub use taps::{INKLING2_MASK_ID, INKLING2_TAP_IDS, InklingDraftTarget, TapBufs};
pub use tentative::{BatchVerifyIn, VerifyStep};
pub use tree::VerifyTree;
pub use twin::TextConfig;
