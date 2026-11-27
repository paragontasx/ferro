//! One encoder layer's GPU pieces: the
//! bidirectional attention over every row of the image (one thread per query row and head, keys staged KT at a time,
//! a running softmax per key, so neither the query tiling nor KT changes a bit), and the layer-scaled residual add.
//! The tower ([`super::tower`]) strings them with the layer norms and the linears in row tiles.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::gpu::{K, Kit, Result, count, exact, float, int, shape};

const NAX_HEADER: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";

const ATTN: K = K {
    name: "iv_attn",
    header: "",
    body: include_str!("../../msl/iv_attn.metal"),
    inputs: &["qv", "kv", "vv", "rows", "n", "heads", "scale"],
    outputs: &["out"],
};
const ATTN_NAX: K = K {
    name: "iv_attn_nax",
    header: NAX_HEADER,
    body: include_str!("../../msl/iv_attn_nax.metal"),
    inputs: &["qv", "kv", "vv", "rows", "n", "heads", "scale"],
    outputs: &["out"],
};
const RESIDUAL: K = K {
    name: "iv_residual",
    header: "",
    body: include_str!("../../msl/iv_residual.metal"),
    inputs: &["y", "bias", "ls", "count", "d"],
    outputs: &["h"],
};

/// Largest key stage: `KT · hd · 8` bytes of threadgroup memory must stay within 32 KiB.
pub const MAX_KEY_TILE_BYTES: u64 = 32 << 10;
/// Query rows per attention threadgroup (8 simdgroups = 256 threads per threadgroup, T21).
pub const ATTN_GROUP: u32 = 8;
const ATTN_THREADS: u32 = ATTN_GROUP * 32;

/// `out [rows][heads][hd]` = softmax(q kᵀ · scale) v over all `n` keys: `q` F32 `[rows][heads][hd]`, `k`, `v` F32
/// `[n][heads][hd]`, `out` F32. `key_tile` keys are staged at a time.
#[allow(clippy::too_many_arguments)]
pub fn attention<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    q: &View<B>,
    k: &View<B>,
    v: &View<B>,
    rows: u32,
    n: u32,
    heads: u32,
    hd: u32,
    key_tile: u32,
    out: &View<B>,
) -> Result<()> {
    if rows == 0 || n == 0 || heads == 0 || hd == 0 || key_tile == 0 {
        return Err(shape(format!(
            "attention of {rows} rows over {n} keys, {heads} x {hd}, KT {key_tile}"
        )));
    }
    if u64::from(key_tile) * u64::from(hd) * 8 > MAX_KEY_TILE_BYTES {
        return Err(shape(format!(
            "key tile {key_tile} x head {hd} exceeds threadgroup memory"
        )));
    }
    let w = u64::from(heads) * u64::from(hd);
    exact("q", q, Elem::F32, u64::from(rows) * w)?;
    exact("k", k, Elem::F32, u64::from(n) * w)?;
    exact("v", v, Elem::F32, u64::from(n) * w)?;
    exact("out", out, Elem::F32, u64::from(rows) * w)?;
    if kit.has_nax() && (hd == 32 || hd == 64) {
        let groups = count("attention rows", u64::from(rows.div_ceil(64)))?;
        return ATTN_NAX.run(
            kit,
            batch,
            &[("HD", int(hd))],
            &[
                Arg::Buf(q),
                Arg::Buf(k),
                Arg::Buf(v),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(n),
                Arg::scalar_u32(heads),
                Arg::scalar_f32(1.0 / (hd as f32).sqrt()),
            ],
            &[out],
            [
                count("attention threads", u64::from(groups) * 128)?,
                heads,
                1,
            ],
            [128, 1, 1],
        );
    }
    let groups = count("attention rows", u64::from(rows.div_ceil(ATTN_GROUP)))?;
    ATTN.run(
        kit,
        batch,
        &[("HD", int(hd)), ("KT", int(key_tile))],
        &[
            Arg::Buf(q),
            Arg::Buf(k),
            Arg::Buf(v),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(n),
            Arg::scalar_u32(heads),
            Arg::scalar_f32(1.0 / (hd as f32).sqrt()),
        ],
        &[out],
        [
            count(
                "attention threads",
                u64::from(groups) * u64::from(ATTN_THREADS),
            )?,
            heads,
            1,
        ],
        [ATTN_THREADS, 1, 1],
    )
}

/// In place: `h [rows][d] += ls ⊙ (y + bias)`; `h`, `y` F32, `bias` and `ls` `[d]` any float.
#[allow(clippy::too_many_arguments)]
pub fn residual<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    h: &View<B>,
    y: &View<B>,
    bias: &View<B>,
    ls: &View<B>,
    rows: u32,
    d: u32,
) -> Result<()> {
    let n = u64::from(rows) * u64::from(d);
    exact("h", h, Elem::F32, n)?;
    exact("y", y, Elem::F32, n)?;
    float("bias", bias, u64::from(d))?;
    float("ls", ls, u64::from(d))?;
    let threads = count("residual", n)?;
    RESIDUAL.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(y),
            Arg::Buf(bias),
            Arg::Buf(ls),
            Arg::scalar_u32(threads),
            Arg::scalar_u32(d),
        ],
        &[h],
        [threads, 1, 1],
        [256, 1, 1],
    )
}
