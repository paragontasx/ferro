//! The chain (notes §4.9–4.10, EI-D7): the single best path through the selector's lattice, on the host from the
//! GPU's candidates and edges. Slot 0's predecessor is the anchor (every row of its lattice is the same); slot `s ≥ 1`
//! reads the row of the candidate chosen at `s − 1`. Scores are the twin's (`twin::select::score`: `unary + edge`, then
//! the soft cap where the target says), argmax lowest index on ties. The best path of length `m` is the first `m`
//! steps of the best path of any longer length, so a round may cut it.
//!
//! E6 adds `tree` beside this module; the chain stays EI's verify shape.

use crate::target::Softcap;
use crate::twin::select::{Chain, Readout, score};

/// The chain of `r.m` tokens from the readout and its edges (`[m][k][k]`, FP32).
pub fn walk(r: &Readout, edges: &[f32], cap: Option<Softcap>) -> Chain {
    let (m, k) = (r.m, r.k);
    assert_eq!(edges.len(), m * k * k, "edges [m][k][k]");
    let mut out = Chain {
        tokens: Vec::with_capacity(m),
        index: Vec::with_capacity(m),
        scores: Vec::with_capacity(m * k),
    };
    let mut p = 0usize;
    for s in 0..m {
        let row: Vec<f32> = (0..k)
            .map(|c| score(r.unary[s * k + c], edges[(s * k + p) * k + c], cap))
            .collect();
        let i = ops::cpu::argmax(&row, 1, k)[0] as usize;
        out.tokens.push(r.cand[s * k + i]);
        out.index.push(i);
        out.scores.extend(row);
        p = i;
    }
    out
}
