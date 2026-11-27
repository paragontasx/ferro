//! A drafter that proposes fixed chains: round `i` proposes `script[i]` (cut to `m`), then nothing. It records every
//! call, so a test can check what the round asked for.

use std::collections::VecDeque;

use crate::Proposer;
use crate::target::DraftTarget;

#[derive(Clone, Debug, Default)]
pub struct ScriptedDrafter {
    script: VecDeque<Vec<u32>>,
    /// Every committed position, in order.
    pub commits: Vec<u64>,
    /// Every `propose` call: `(root, anchor, m)`.
    pub calls: Vec<(u32, u64, usize)>,
}

impl ScriptedDrafter {
    pub fn new(rounds: Vec<Vec<u32>>) -> ScriptedDrafter {
        ScriptedDrafter {
            script: rounds.into(),
            ..Default::default()
        }
    }

    /// Rounds not yet proposed.
    pub fn remaining(&self) -> usize {
        self.script.len()
    }
}

impl Proposer for ScriptedDrafter {
    fn commit(&mut self, pos: u64, _taps: &[f32]) {
        self.commits.push(pos);
    }

    fn propose(&mut self, _target: &dyn DraftTarget, root: u32, anchor: u64, m: usize) -> Vec<u32> {
        self.calls.push((root, anchor, m));
        let mut v = self.script.pop_front().unwrap_or_default();
        v.truncate(m);
        v
    }
}
