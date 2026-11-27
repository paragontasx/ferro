//! The 8-bit K/V store of the full visits, selected by `ModelOpts { kv: Elem::U8 }`
//! (the served `--kv-quant 8` once that flag exists; on this branch it stays refused).
//!
//! Layout per full visit: K and V codes, U8 `[capacity][kv_width]` holding int8 bit patterns, and F32 scales
//! `[capacity][kv_width / group]`, one per [`group`] consecutive values of a row (128 = one key head on Inkling 2 Mini:
//! 8 scales per row each for K and V, 64 B per visit per token, §6.1's 16,896 B/token). A value reads back as
//! `float(code as i8) · scale`. The sliding rings stay BF16 (they are 161 MiB in all; §6.1 quantizes only the full
//! K/V), so a checkpoint has the same shape at both widths.
//!
//! Rule EI-D9 holds as for the BF16 store: [`crate::store::Store::put`] writes the open rows' codes and scales first
//! (`kv_put8`), and the attention of those rows reads the codes (`ik_attn_keys_q8`), itself included, in decode,
//! prefill and tentative steps alike. A code depends only on its own group's values, so a row's bytes depend on no
//! other row, on the row count or on the phase.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::gpu::{K, Kit, Result, count, shape};

const KV_PUT8: K = K {
    name: "ik_kv_put8",
    header: "",
    body: include_str!("../msl/kv_put8.metal"),
    inputs: &["k", "v", "count", "qg", "w", "pos0", "cap", "origin"],
    outputs: &["ks", "vs", "ksc", "vsc"],
};

/// Values per scale for a K/V row of `kv_width` values: 128 (one head of 128) when it divides the row, else the whole
/// row (the tiny fixtures).
pub fn group(kv_width: u32) -> u32 {
    if kv_width.is_multiple_of(128) {
        128
    } else {
        kv_width
    }
}

/// Bytes per token of one full visit at 8 bits: codes and scales of K and V.
pub fn bytes_per_row(kv_width: u32) -> u64 {
    2 * (u64::from(kv_width) + 4 * u64::from(kv_width / group(kv_width)))
}

/// Writes `rows` rows of K and V (`[rows][w]`, any float type) at positions `pos0 ..` into the codes `ks`, `vs` and
/// scales `ksc`, `vsc` of a store of `cap` rows from `origin`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn put<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    k_rows: &View<B>,
    v_rows: &View<B>,
    rows: u32,
    w: u32,
    pos0: u32,
    dst: (&View<B>, &View<B>, &View<B>, &View<B>),
    cap: u32,
    origin: u32,
) -> Result<()> {
    let g = group(w);
    if dst.0.elem != Elem::U8 || dst.2.elem != Elem::F32 || !w.is_multiple_of(g) {
        return Err(shape(format!(
            "8-bit put: codes {:?}, scales {:?}, row {w}",
            dst.0.elem, dst.2.elem
        )));
    }
    let n = count("kv put8", u64::from(rows) * u64::from(w / g))?;
    KV_PUT8.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(k_rows),
            Arg::Buf(v_rows),
            Arg::scalar_u32(n),
            Arg::scalar_u32(g),
            Arg::scalar_u32(w),
            Arg::scalar_u32(pos0),
            Arg::scalar_u32(cap),
            Arg::scalar_u32(origin),
        ],
        &[dst.0, dst.1, dst.2, dst.3],
        [n, 1, 1],
        [64, 1, 1],
    )
}

/// The values codes and scales stand for, on the host: `codes` `[rows][w]` (int8 bit patterns), `scales`
/// `[rows][w / group]`. Exactly what the attention reads (`float(code) · scale` in FP32).
pub fn dequant(codes: &[u8], scales: &[f32], w: u32) -> Vec<f32> {
    let g = group(w) as usize;
    codes
        .iter()
        .enumerate()
        .map(|(e, &c)| f32::from(c as i8) * scales[e / g])
        .collect()
}
