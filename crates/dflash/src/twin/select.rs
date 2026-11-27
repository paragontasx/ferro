//! The twin of the readout and the selector (notes §4.6–4.10): the target's head over the valid vocabulary, top-k
//! candidates, the two-codebook edges, the soft cap where the target says, and the best path.

use gpu_rt::Elem;
use ops::cpu::{fadd, fmul, round};

use super::math::{linear, softcap};
use super::weights::Weights;
use crate::config::DrafterConfig;
use crate::target::{DraftTarget, Softcap, SoftcapMode};

/// The readout of `m` draft slots.
#[derive(Clone, Debug, PartialEq)]
pub struct Readout {
    pub m: usize,
    pub k: usize,
    /// `[m][k]` candidate ids, by logit descending, id ascending on ties.
    pub cand: Vec<u32>,
    /// `[m][k]` their head logits (FP32, uncapped).
    pub unary: Vec<f32>,
    /// `[m][rank]` `hidden_projection` of each slot's hidden row, BF16.
    pub hp: Vec<f32>,
}

/// Slots `0..m` read hidden rows `1..=m` of `hidden` (`[rows][hidden]`; row 0, the anchor, is not read out).
pub fn readout(
    cfg: &DrafterConfig,
    w: &Weights,
    target: &dyn DraftTarget,
    hidden: &[f32],
    m: usize,
) -> Readout {
    let h = cfg.hidden;
    assert!(
        m >= 1 && (m + 1) * h <= hidden.len(),
        "readout of {m} slots"
    );
    let rows = &hidden[h..(m + 1) * h];
    let valid = target.facts().valid_vocab;
    let logits = target.head_logits(rows, m);
    assert_eq!(logits.len(), m * valid, "head logits [m][valid_vocab]");
    let k = cfg.selector_top_k;
    let cand = ops::cpu::topk_small(&logits, m, valid, k);
    let unary = cand
        .iter()
        .enumerate()
        .map(|(i, &id)| logits[(i / k) * valid + id as usize])
        .collect();
    let hp = linear(&w.hidden_projection, cfg.selector_rank, h, rows, m);
    Readout {
        m,
        k,
        cand,
        unary,
        hp,
    }
}

/// `⟨A[pred] ⊙ hp, B[cand]⟩`: `w_r = BF16(A[pred][r] · hp[r])`, then an FP32 sum of `w_r · B[cand][r]`, r ascending.
pub fn edge(w: &Weights, pred: u32, hp: &[f32], cand: u32) -> f32 {
    let a = w.pred_row(pred);
    let b = w.succ_row(cand);
    let mut acc = 0f32;
    for r in 0..w.rank {
        let wr = round(Elem::BF16, fmul(a[r], hp[r]));
        acc = fadd(acc, fmul(wr, b[r]));
    }
    acc
}

/// The lattice score of a candidate with unary logit `u` and edge `e`, under the target's cap rule.
pub fn score(u: f32, e: f32, cap: Option<Softcap>) -> f32 {
    match cap {
        None => fadd(u, e),
        Some(Softcap {
            cap,
            mode: SoftcapMode::AfterCorrection,
        }) => softcap(fadd(u, e), cap),
        Some(Softcap {
            cap,
            mode: SoftcapMode::BeforeCorrection,
        }) => fadd(softcap(u, cap), e),
    }
}

/// The whole lattice, `[m][k predecessors][k candidates]`, as SGLang builds it (D:1729–1821): slot 0's predecessor
/// rows are all the anchor; slot `s ≥ 1`'s row `p` has predecessor `cand[s−1][p]`.
pub fn lattice(w: &Weights, r: &Readout, anchor: u32, cap: Option<Softcap>) -> Vec<f32> {
    let (m, k, rank) = (r.m, r.k, w.rank);
    let mut out = Vec::with_capacity(m * k * k);
    for s in 0..m {
        let hp = &r.hp[s * rank..(s + 1) * rank];
        for p in 0..k {
            let pred = if s == 0 {
                anchor
            } else {
                r.cand[(s - 1) * k + p]
            };
            for c in 0..k {
                let e = edge(w, pred, hp, r.cand[s * k + c]);
                out.push(score(r.unary[s * k + c], e, cap));
            }
        }
    }
    out
}

/// The best path through a full lattice by following argmax maps (D:1754–1760, 1856–1861): candidate indices.
pub fn follow(lattice: &[f32], m: usize, k: usize) -> Vec<usize> {
    let mut path = Vec::with_capacity(m);
    let mut idx = ops::cpu::argmax(&lattice[..k], 1, k)[0] as usize;
    path.push(idx);
    for s in 1..m {
        let row = &lattice[(s * k + idx) * k..(s * k + idx + 1) * k];
        idx = ops::cpu::argmax(row, 1, k)[0] as usize;
        path.push(idx);
    }
    path
}

/// The selected chain.
#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    /// Draft tokens `d_1..d_m`.
    pub tokens: Vec<u32>,
    /// Their candidate indices.
    pub index: Vec<usize>,
    /// The chosen row of scores per slot, `[m][k]` (what a policy's confidence reads).
    pub scores: Vec<f32>,
}

/// The best path computed one step at a time: only the chosen predecessor's row is scored. Equal to
/// `follow(lattice(..))` (test `chain_is_the_selectors_best_path`).
pub fn chain(w: &Weights, r: &Readout, anchor: u32, cap: Option<Softcap>) -> Chain {
    let (m, k, rank) = (r.m, r.k, w.rank);
    let mut pred = anchor;
    let mut out = Chain {
        tokens: Vec::with_capacity(m),
        index: Vec::with_capacity(m),
        scores: Vec::with_capacity(m * k),
    };
    for s in 0..m {
        let hp = &r.hp[s * rank..(s + 1) * rank];
        let row: Vec<f32> = (0..k)
            .map(|c| {
                score(
                    r.unary[s * k + c],
                    edge(w, pred, hp, r.cand[s * k + c]),
                    cap,
                )
            })
            .collect();
        let i = ops::cpu::argmax(&row, 1, k)[0] as usize;
        pred = r.cand[s * k + i];
        out.tokens.push(pred);
        out.index.push(i);
        out.scores.extend(row);
    }
    out
}
