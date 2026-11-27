//! The CPU twin of the whole drafter (notes §3–§4, arithmetic §8): the context encode into the ring, the block
//! forward, the readout through the target's head, the selector and its best path. It is the reference T13's GPU
//! forward is measured against on the tiny drafter, and a slow reference on real weights.

pub mod forward;
pub mod math;
pub mod ring;
pub mod select;
pub mod weights;

use crate::Proposer;
use crate::config::DrafterConfig;
use crate::target::DraftTarget;
use ring::Ring;
use select::Chain;
use weights::Weights;

/// Everything one round computed, for tests and reports.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    /// The block's final-normed hidden rows `[rows][hidden]`.
    pub hidden: Vec<f32>,
    pub readout: select::Readout,
    pub chain: Chain,
}

/// The twin drafter of one request: weights, config and its ring.
#[derive(Clone, Debug)]
pub struct TwinDrafter {
    pub cfg: DrafterConfig,
    pub w: Weights,
    pub ring: Ring,
}

impl TwinDrafter {
    pub fn new(cfg: DrafterConfig, w: Weights) -> TwinDrafter {
        let ring = Ring::new(cfg.ring_rows());
        TwinDrafter { cfg, w, ring }
    }

    /// Commit one token's taps at `pos` into the ring.
    pub fn commit_taps(&mut self, pos: u64, taps: &[f32]) {
        let enc = forward::encode(&self.cfg, &self.w, taps);
        let entry = forward::context_entry(&self.cfg, &self.w, &enc, pos);
        self.ring.push(pos, entry);
    }

    /// The block's input rows: the target's embedding of `[root, mask × (block − 1)]`.
    pub fn block_input(&self, target: &dyn DraftTarget, root: u32) -> Vec<f32> {
        let mut ids = vec![self.cfg.mask_id; self.cfg.block_size];
        ids[0] = root;
        target.embed(&ids)
    }

    /// One round: the block at `anchor` (the root's position), the readout of `m ≤ block − 1` slots and the chain.
    pub fn draft(&self, target: &dyn DraftTarget, root: u32, anchor: u64, m: usize) -> Draft {
        assert!(m >= 1 && m < self.cfg.block_size, "m = {m}");
        let x0 = self.block_input(target, root);
        let hidden = forward::block(&self.cfg, &self.w, &self.ring, &x0, anchor);
        let readout = select::readout(&self.cfg, &self.w, target, &hidden, m);
        let chain = select::chain(&self.w, &readout, root, target.facts().softcap);
        Draft {
            hidden,
            readout,
            chain,
        }
    }
}

impl Proposer for TwinDrafter {
    fn commit(&mut self, pos: u64, taps: &[f32]) {
        self.commit_taps(pos, taps);
    }

    fn propose(&mut self, target: &dyn DraftTarget, root: u32, anchor: u64, m: usize) -> Vec<u32> {
        if m == 0 {
            return Vec::new();
        }
        self.draft(target, root, anchor, m.min(self.cfg.block_size - 1))
            .chain
            .tokens
    }
}
