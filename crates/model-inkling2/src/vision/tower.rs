//! The vision tower on the GPU: one image at a time, in the prefill phase, in row tiles, so a
//! 4096 × 4096 image (42,437 tower rows) runs in a fixed workspace.
//!
//! Per image:
//! 1. patch tiles: the host cuts `tiles.rows` patches, `ops::matmul` embeds them (plain BF16 `1200 → hidden`), `iv_embed`
//!    adds the position term into the state `h` (F32, every row of the image), the class row first; then `ln_pre` in
//!    place, tile by tile;
//! 2. per layer, pass A over row tiles: `ln_1` → k, v (BF16 GEMM + bias; k rotated) into K and V for every row;
//!    pass B over row tiles: `ln_1` → q (+ bias, rotated) → attention over all of K, V → `out_proj` (+ bias) → `h +=
//!    ls_1 ⊙ ·` → `ln_2` → `c_fc` + bias → GELU → `c_proj` (+ bias) → `h += ls_2 ⊙ ·`. Pass B of a tile changes only that
//!    tile's rows of `h`, and every q, K and V of the layer is taken from `h` as it was before the layer, as in the
//!    reference;
//! 3. merger in tiles of `tiles.rows / 4` tokens over the class-less state viewed as `[tokens][4·hidden]`.
//!
//! Every tile is its own batch (committed and waited), so the pool leases return before the next tile:
//! the scratch is the workspace ([`VisionScratch`]) plus one tile's leases. A row's bytes depend on no other row's
//! (GEMM row rule, per-thread attention), so the tile sizes change no bit (`tests/vision_gpu.rs`).

use std::sync::Arc;

use gpu_rt::{Backend, BufKind, Elem, View, elem::host};
use model_common::{Cx, Linear, ModelError, PLAIN, Phase, Uploader, WeightSource};

use super::embed::{embed, patch_tile};
use super::layer::{attention, residual};
use super::merger::bias_act;
use super::names;
use super::preprocess::{MAX_SIDE, Pixels, image_tokens};
use super::rope::{RopeAt, bias_rope, inv_freq};
use super::twin::ROPE_THETA;
use crate::config::VisionConfig;
use crate::gpu::Kit;

type R<T> = Result<T, ModelError>;

/// A linear with its optional bias (added after the dense kernel).
pub struct BiasedLinear<B: Backend> {
    pub lin: Linear<B>,
    pub bias: Option<View<B>>,
}

impl<B: Backend> BiasedLinear<B> {
    /// `hrnax(base)` or `plain(base.weight)`, plus `base.bias` when `bias`.
    pub fn load(
        src: &dyn WeightSource,
        up: &Uploader<B>,
        base: &str,
        inf: u32,
        outf: u32,
        bias: bool,
    ) -> R<Self> {
        let lin = Linear::load(src, up, base, inf, outf)?;
        let bias = if bias {
            let name = format!("{base}.bias");
            if src.plain(&name).is_none() {
                return Err(ModelError::MissingWeight(name));
            }
            Some(up.plain(src, &name, PLAIN, &[u64::from(outf)])?)
        } else {
            None
        };
        Ok(BiasedLinear { lin, bias })
    }
}

struct LayerGpu<B: Backend> {
    ln1: (View<B>, View<B>),
    ln2: (View<B>, View<B>),
    ls1: View<B>,
    ls2: View<B>,
    q: BiasedLinear<B>,
    k: BiasedLinear<B>,
    v: BiasedLinear<B>,
    o: BiasedLinear<B>,
    fc1: BiasedLinear<B>,
    fc2: BiasedLinear<B>,
}

/// The tower's weights on the device.
pub struct VisionTower<B: Backend> {
    pub cfg: VisionConfig,
    patch: BiasedLinear<B>,
    pos: View<B>,
    cls: View<B>,
    cls_pos: View<B>,
    ln_pre: (View<B>, View<B>),
    layers: Vec<LayerGpu<B>>,
    proj_in: BiasedLinear<B>,
    proj_out: BiasedLinear<B>,
    inv_freq: View<B>,
}

/// Row tile and key stage sizes. `rows` must be a positive multiple of 4 (the merger takes `rows / 4` tokens a tile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    pub rows: u32,
    pub keys: u32,
}

impl Default for Tiles {
    /// 2,048 rows (the text prefill chunk, §10), 32 keys a stage.
    fn default() -> Self {
        Tiles {
            rows: 2048,
            keys: 32,
        }
    }
}

/// The fixed workspace for images of up to `max_tokens` tokens: the state, K and V for every tower row, and one row
/// tile's intermediates.
pub struct VisionScratch<B: Backend> {
    pub tiles: Tiles,
    pub max_rows: u32,
    h: View<B>,
    k: View<B>,
    v: View<B>,
    patches: View<B>,
    a: View<B>,
    b: View<B>,
    c: View<B>,
    mid: View<B>,
    proj: View<B>,
    out: View<B>,
    bytes: u64,
}

/// Tower rows of an image of `tokens` tokens: 4 patches per token plus the class row.
pub fn tower_rows(tokens: u32, merge: u32) -> u32 {
    tokens * merge * merge + 1
}

impl<B: Backend> VisionScratch<B> {
    /// For the largest image the limits admit (4096 × 4096: 10,609 tokens, 42,437 rows).
    pub fn for_max_image(b: &Arc<B>, cfg: &VisionConfig, tiles: Tiles) -> R<Self> {
        Self::new(b, cfg, image_tokens(MAX_SIDE, MAX_SIDE), tiles)
    }

    pub fn new(b: &Arc<B>, cfg: &VisionConfig, max_tokens: u32, tiles: Tiles) -> R<Self> {
        let sizes = workspace_elems(cfg, max_tokens, tiles)?;
        let mut views = Vec::with_capacity(sizes.len());
        let mut bytes = 0u64;
        for len in sizes {
            let n = len.max(1) * 4;
            bytes += n;
            views.push(View::new(b.alloc(n, BufKind::Scratch)?, Elem::F32, len));
        }
        let mut it = views.into_iter();
        let mut next = || it.next().expect("ten workspace views");
        Ok(VisionScratch {
            tiles,
            max_rows: tower_rows(max_tokens, cfg.adapter_merge_size),
            h: next(),
            k: next(),
            v: next(),
            patches: next(),
            a: next(),
            b: next(),
            c: next(),
            mid: next(),
            proj: next(),
            out: next(),
            bytes,
        })
    }

    /// The workspace's bytes for a tower of `cfg`, without allocating (the bill uses it for the real tower).
    pub fn workspace_bytes(cfg: &VisionConfig, max_tokens: u32, tiles: Tiles) -> R<u64> {
        Ok(workspace_elems(cfg, max_tokens, tiles)?
            .into_iter()
            .map(|n| n.max(1) * 4)
            .sum())
    }

    /// Bytes of the workspace (the pool's leases come on top: see [`VisionTower::encode`]).
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// F32 element counts of the workspace views: `h`, `K`, `V` for every tower row; one row tile's patches, three
/// hidden-wide buffers and the MLP's middle; one token tile's projector middle and output.
fn workspace_elems(cfg: &VisionConfig, max_tokens: u32, tiles: Tiles) -> R<[u64; 10]> {
    if tiles.rows == 0 || !tiles.rows.is_multiple_of(4) || tiles.keys == 0 || max_tokens == 0 {
        return Err(ModelError::Shape(format!(
            "vision tiles {tiles:?} for {max_tokens} tokens"
        )));
    }
    let max_rows = tower_rows(max_tokens, cfg.adapter_merge_size);
    let (d, mlp) = (u64::from(cfg.hidden_size), u64::from(cfg.mlp_width()));
    let t = u64::from(tiles.rows.min(max_rows));
    let tt = u64::from((tiles.rows / 4).min(max_tokens));
    let rows = u64::from(max_rows);
    Ok([
        rows * d,
        rows * d,
        rows * d,
        t * u64::from(cfg.patch_inputs()),
        t * d,
        t * d,
        t * d,
        t * mlp,
        tt * u64::from(cfg.projection_hidden_dim),
        tt * u64::from(cfg.text_hidden_size),
    ])
}

/// Copies of the stages of one image (tests): rows of F32 as on the device.
#[derive(Clone, Debug, Default)]
pub struct GpuTrace {
    pub embed: Vec<f32>,
    pub ln_pre: Vec<f32>,
    pub layers: Vec<Vec<f32>>,
    pub proj_in: Vec<f32>,
}

fn run<B: Backend>(cx: &Cx<B>, f: impl FnOnce(&mut B::Batch) -> R<()>) -> R<()> {
    let b = cx.backend();
    let mut batch = b.begin();
    let r = f(&mut batch);
    b.wait(b.commit(batch))?;
    r
}

fn read<B: Backend>(b: &Arc<B>, v: &View<B>) -> R<Vec<f32>> {
    let mut bytes = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut bytes)?;
    Ok(host::decode_f32(v.elem, &bytes))
}

fn ln<B: Backend>(
    src: &dyn WeightSource,
    up: &Uploader<B>,
    base: &str,
    d: u64,
) -> R<(View<B>, View<B>)> {
    Ok((
        up.plain(src, &format!("{base}.weight"), PLAIN, &[d])?,
        up.plain(src, &format!("{base}.bias"), PLAIN, &[d])?,
    ))
}

impl<B: Backend> VisionTower<B> {
    /// Loads the tower by checkpoint / pack name (`model.visual.*`): HR-NAX or plain linears, biases beside them.
    pub fn load(
        cfg: &VisionConfig,
        src: &dyn WeightSource,
        up: &Uploader<B>,
        b: &Arc<B>,
    ) -> R<Self> {
        let d = cfg.hidden_size;
        let dd = u64::from(d);
        let hd = cfg.head_dim();
        if d == 0 || hd == 0 || !hd.is_multiple_of(4) || hd * cfg.num_attention_heads != d {
            return Err(ModelError::Shape(format!(
                "vision hidden {d} over {} heads",
                cfg.num_attention_heads
            )));
        }
        let g = u64::from(cfg.posemb_grid_size);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for i in 0..cfg.num_hidden_layers {
            let p = names::layer(i);
            let m = cfg.mlp_width();
            let bl = |name: &str, inf, outf| {
                BiasedLinear::load(src, up, &format!("{p}.{name}"), inf, outf, true)
            };
            layers.push(LayerGpu {
                ln1: ln(src, up, &format!("{p}.ln_1"), dd)?,
                ln2: ln(src, up, &format!("{p}.ln_2"), dd)?,
                ls1: up.plain(src, &format!("{p}.ls_1.gamma"), PLAIN, &[dd])?,
                ls2: up.plain(src, &format!("{p}.ls_2.gamma"), PLAIN, &[dd])?,
                q: bl("self_attn.q_proj", d, d)?,
                k: bl("self_attn.k_proj", d, d)?,
                v: bl("self_attn.v_proj", d, d)?,
                o: bl("self_attn.out_proj", d, d)?,
                fc1: bl("mlp.c_fc", d, m)?,
                fc2: bl("mlp.c_proj", m, d)?,
            });
        }
        let inv = inv_freq(hd, ROPE_THETA);
        let buf = b.alloc((inv.len() * 4) as u64, BufKind::Weights)?;
        b.write(&buf, 0, &host::encode_f32(Elem::F32, &inv))?;
        Ok(VisionTower {
            cfg: cfg.clone(),
            patch: BiasedLinear::load(src, up, names::PATCH, cfg.patch_inputs(), d, false)?,
            pos: up.plain(src, names::POS, PLAIN, &[g * g, dd])?,
            cls: up.plain(src, names::CLS, PLAIN, &[dd])?,
            cls_pos: up.plain(src, names::CLS_POS, PLAIN, &[dd])?,
            ln_pre: ln(src, up, names::LN_PRE, dd)?,
            layers,
            proj_in: BiasedLinear::load(
                src,
                up,
                names::PROJ_IN,
                cfg.merged_width(),
                cfg.projection_hidden_dim,
                cfg.projector_bias,
            )?,
            proj_out: BiasedLinear::load(
                src,
                up,
                names::PROJ_OUT,
                cfg.projection_hidden_dim,
                cfg.text_hidden_size,
                cfg.projector_bias,
            )?,
            inv_freq: View::new(buf, Elem::F32, inv.len() as u64),
        })
    }

    /// Encodes one image into `out` `[tokens][text_hidden]` (any float type): the rows that replace the image
    /// placeholders. `trace` (tests) receives copies of the stages.
    pub fn encode(
        &self,
        cx: &Cx<B>,
        ws: &VisionScratch<B>,
        px: &Pixels,
        out: &View<B>,
        mut trace: Option<&mut GpuTrace>,
    ) -> R<()> {
        let cfg = &self.cfg;
        let kit = Kit {
            ops: Arc::clone(&cx.ops),
            mk: Arc::clone(&cx.mk),
        };
        let b = Arc::clone(cx.backend());
        let (p, m) = (cfg.native_patch_size, cfg.adapter_merge_size);
        let (d, heads, hd) = (cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim());
        let dd = u64::from(d);
        let mlp = cfg.mlp_width();
        let tokens = px.tokens();
        let n_patch = tokens * m * m;
        let rows = n_patch + 1;
        if rows > ws.max_rows {
            return Err(ModelError::Shape(format!(
                "image of {tokens} tokens ({rows} tower rows) exceeds the workspace's {} rows",
                ws.max_rows
            )));
        }
        let th = cfg.text_hidden_size;
        if !out.elem.is_float() || out.len != u64::from(tokens) * u64::from(th) {
            return Err(ModelError::Shape(format!(
                "image rows: {} {:?} elements, want {tokens} x {th}",
                out.len, out.elem
            )));
        }
        let grid = (px.rows * m, px.cols * m);
        let t = ws.tiles.rows;
        let h_rows = |r0: u32, n: u32| ws.h.slice(u64::from(r0) * dd, u64::from(n) * dd);
        let tile = |v: &View<B>, n: u32, width: u32| v.slice(0, u64::from(n) * u64::from(width));

        // 1. Embeddings, tile by tile; then ln_pre.
        let mut host_tile = vec![0f32; (t * cfg.patch_inputs()) as usize];
        let mut i0 = 0;
        while i0 < n_patch {
            let n = t.min(n_patch - i0);
            let k = (n * cfg.patch_inputs()) as usize;
            patch_tile(px, p, m, i0, n, &mut host_tile[..k]);
            b.write(
                &ws.patches.buf,
                ws.patches.offset,
                &host::encode_f32(Elem::F32, &host_tile[..k]),
            )?;
            let x = tile(&ws.patches, n, cfg.patch_inputs());
            let pe = tile(&ws.a, n, d);
            let (r0, nr) = if i0 == 0 { (0, n + 1) } else { (i0 + 1, n) };
            run(cx, |batch| {
                self.patch
                    .lin
                    .apply(cx, batch, &x, n, Phase::Prefill, &pe)?;
                embed(
                    &kit,
                    batch,
                    &pe,
                    &self.pos,
                    &self.cls,
                    &self.cls_pos,
                    i0,
                    n,
                    d,
                    grid,
                    m,
                    cfg.posemb_grid_size,
                    &h_rows(r0, nr),
                )?;
                Ok(())
            })?;
            i0 += n;
        }
        if let Some(tr) = trace.as_deref_mut() {
            tr.embed = read(&b, &h_rows(0, rows))?;
        }
        let eps = cfg.layer_norm_eps;
        let mut r0 = 0;
        while r0 < rows {
            let n = t.min(rows - r0);
            let hv = h_rows(r0, n);
            run(cx, |batch| {
                cx.ops
                    .layer_norm(batch, &hv, n, d, &self.ln_pre.0, &self.ln_pre.1, eps, &hv)?;
                Ok(())
            })?;
            r0 += n;
        }
        if let Some(tr) = trace.as_deref_mut() {
            tr.ln_pre = read(&b, &h_rows(0, rows))?;
        }

        // 2. Layers.
        let at = |row0| RopeAt {
            row0,
            grid_w: grid.1,
            merge: m,
        };
        for lw in &self.layers {
            let mut r0 = 0;
            while r0 < rows {
                let n = t.min(rows - r0);
                let (x, y) = (tile(&ws.a, n, d), tile(&ws.b, n, d));
                let kv = |v: &View<B>| v.slice(u64::from(r0) * dd, u64::from(n) * dd);
                run(cx, |batch| {
                    cx.ops.layer_norm(
                        batch,
                        &h_rows(r0, n),
                        n,
                        d,
                        &lw.ln1.0,
                        &lw.ln1.1,
                        eps,
                        &x,
                    )?;
                    lw.k.lin.apply(cx, batch, &x, n, Phase::Prefill, &y)?;
                    bias_rope(
                        &kit,
                        batch,
                        &y,
                        lw.k.bias.as_ref(),
                        Some((&self.inv_freq, at(r0))),
                        n,
                        heads,
                        hd,
                        &kv(&ws.k),
                    )?;
                    let y2 = tile(&ws.c, n, d);
                    lw.v.lin.apply(cx, batch, &x, n, Phase::Prefill, &y2)?;
                    bias_rope(
                        &kit,
                        batch,
                        &y2,
                        lw.v.bias.as_ref(),
                        None,
                        n,
                        heads,
                        hd,
                        &kv(&ws.v),
                    )?;
                    Ok(())
                })?;
                r0 += n;
            }
            let kfull = ws.k.slice(0, u64::from(rows) * dd);
            let vfull = ws.v.slice(0, u64::from(rows) * dd);
            let mut r0 = 0;
            while r0 < rows {
                let n = t.min(rows - r0);
                let hv = h_rows(r0, n);
                let (x, y, z) = (tile(&ws.a, n, d), tile(&ws.b, n, d), tile(&ws.c, n, d));
                let mid = tile(&ws.mid, n, mlp);
                run(cx, |batch| {
                    cx.ops
                        .layer_norm(batch, &hv, n, d, &lw.ln1.0, &lw.ln1.1, eps, &x)?;
                    lw.q.lin.apply(cx, batch, &x, n, Phase::Prefill, &y)?;
                    bias_rope(
                        &kit,
                        batch,
                        &y,
                        lw.q.bias.as_ref(),
                        Some((&self.inv_freq, at(r0))),
                        n,
                        heads,
                        hd,
                        &z,
                    )?;
                    attention(
                        &kit,
                        batch,
                        &z,
                        &kfull,
                        &vfull,
                        n,
                        rows,
                        heads,
                        hd,
                        ws.tiles.keys,
                        &x,
                    )?;
                    lw.o.lin.apply(cx, batch, &x, n, Phase::Prefill, &y)?;
                    residual(&kit, batch, &hv, &y, bias_of(&lw.o)?, &lw.ls1, n, d)?;
                    cx.ops
                        .layer_norm(batch, &hv, n, d, &lw.ln2.0, &lw.ln2.1, eps, &x)?;
                    lw.fc1.lin.apply(cx, batch, &x, n, Phase::Prefill, &mid)?;
                    bias_act(&kit, batch, &mid, lw.fc1.bias.as_ref(), true, n, mlp, &mid)?;
                    lw.fc2.lin.apply(cx, batch, &mid, n, Phase::Prefill, &y)?;
                    residual(&kit, batch, &hv, &y, bias_of(&lw.fc2)?, &lw.ls2, n, d)?;
                    Ok(())
                })?;
                r0 += n;
            }
            if let Some(tr) = trace.as_deref_mut() {
                tr.layers.push(read(&b, &h_rows(0, rows))?);
            }
        }

        // 3. Merger: tokens in tiles of t / 4.
        let (merged, ph) = (cfg.merged_width(), cfg.projection_hidden_dim);
        let tt = t / 4;
        let mut k0 = 0;
        let mut proj_trace = Vec::new();
        while k0 < tokens {
            let n = tt.min(tokens - k0);
            let x = ws.h.slice(
                (1 + u64::from(k0) * u64::from(m * m)) * dd,
                u64::from(n) * u64::from(merged),
            );
            let pm = tile(&ws.proj, n, ph);
            let y = tile(&ws.out, n, th);
            let dst = out.slice(u64::from(k0) * u64::from(th), u64::from(n) * u64::from(th));
            if trace.is_some() {
                run(cx, |batch| {
                    self.proj_in
                        .lin
                        .apply(cx, batch, &x, n, Phase::Prefill, &pm)?;
                    Ok(())
                })?;
                proj_trace.extend(read(&b, &pm)?);
            }
            run(cx, |batch| {
                self.proj_in
                    .lin
                    .apply(cx, batch, &x, n, Phase::Prefill, &pm)?;
                bias_act(
                    &kit,
                    batch,
                    &pm,
                    self.proj_in.bias.as_ref(),
                    true,
                    n,
                    ph,
                    &pm,
                )?;
                self.proj_out
                    .lin
                    .apply(cx, batch, &pm, n, Phase::Prefill, &y)?;
                bias_act(
                    &kit,
                    batch,
                    &y,
                    self.proj_out.bias.as_ref(),
                    false,
                    n,
                    th,
                    &dst,
                )?;
                Ok(())
            })?;
            k0 += n;
        }
        if let Some(tr) = trace {
            tr.proj_in = proj_trace;
        }
        Ok(())
    }
}

fn bias_of<B: Backend>(l: &BiasedLinear<B>) -> R<&View<B>> {
    l.bias
        .as_ref()
        .ok_or_else(|| ModelError::Shape("a layer projection without its bias".into()))
}
