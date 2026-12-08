//! Track 3: macOS 27+ 1-launch persistent multi-layer DFlash2 INT8 megakernel (`ds_block_persistent_i8`).
//!
//! Runs the entire 5-layer drafter block (input norm -> attn_proj -> conv2tap -> concurrent K/V/Q ->
//! fused QK-norm+RoPE -> KV-grouped FlashAttention-2 -> O -> residual conv2tap -> post norm ->
//! mlp_proj -> conv2tap -> fused gate+up+SiLU -> down -> residual conv2tap -> final norm) in ONE
//! persistent Metal compute dispatch synchronized by L2/SLC-coherent grid barriers (`~0.8 us` each),
//! eliminating ~90 discrete dispatches and ~80 pipeline-draining encoder barriers.
//!
//! Automatically falls back to discrete `forward.rs` on macOS < 27, non-INT8 weights, unsupported
//! shapes, or when `FERRO_DFLASH_PERSISTENT=0`.

use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, PipelineHints, TemplateValue, View};

use crate::ctx::GpuRing;
use crate::forward::{DrafterMat, GpuDrafter};
use crate::kernels::{self, Result};

const FAM_BLOCK_PERSISTENT_I8: &str = "ds_block_persistent_i8";
const PERSIST_MAX_LAYERS: usize = 8;
const PERSIST_MAX_ROWS: usize = 16;
const PERSIST_TG_THREADS: u32 = 256;

fn choose_persistent_tgs(device_name: &str) -> u32 {
    if let Ok(raw) = std::env::var("FERRO_DFLASH_PERSIST_TGS")
        && let Ok(n) = raw.trim().parse::<u32>()
        && (1..=160).contains(&n)
    {
        return n;
    }
    let lower = device_name.to_ascii_lowercase();
    if lower.contains("ultra") {
        128
    } else if lower.contains("max") {
        80
    } else if lower.contains("pro") {
        32
    } else {
        16
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DflashLayerPtrs {
    input_norm: u64,
    post_norm: u64,
    q_w: u64,
    q_s: u64,
    k_w: u64,
    k_s: u64,
    v_w: u64,
    v_s: u64,
    o_w: u64,
    o_s: u64,
    q_norm: u64,
    k_norm: u64,
    gate_w: u64,
    gate_s: u64,
    up_w: u64,
    up_s: u64,
    down_w: u64,
    down_s: u64,
    attn_base: u64,
    attn_proj_w: u64,
    attn_proj_s: u64,
    mlp_base: u64,
    mlp_proj_w: u64,
    mlp_proj_s: u64,
    ring_k: u64,
    ring_v: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DflashPersistDesc {
    final_norm: u64,
    anchor: u64,
    ring_pos: u64,
    num_layers: u32,
    rows: u32,
    out_rows: u32,
    ring_len: u32,
    ring_phys: u32,
    ring_cap: u32,
    window: u32,
    nch: u32,
    n_tgs: u32,
    hidden: u32,
    inter: u32,
    heads: u32,
    kv_heads: u32,
    crows: u32,
    conv_group: u32,
    rms_eps: f32,
    attn_scale: f32,
    chunk: u32,
    layers: [DflashLayerPtrs; PERSIST_MAX_LAYERS],
}

fn desc_to_bytes(desc: &DflashPersistDesc) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of::<DflashPersistDesc>());
    out.extend_from_slice(&desc.final_norm.to_le_bytes());
    out.extend_from_slice(&desc.anchor.to_le_bytes());
    out.extend_from_slice(&desc.ring_pos.to_le_bytes());
    out.extend_from_slice(&desc.num_layers.to_le_bytes());
    out.extend_from_slice(&desc.rows.to_le_bytes());
    out.extend_from_slice(&desc.out_rows.to_le_bytes());
    out.extend_from_slice(&desc.ring_len.to_le_bytes());
    out.extend_from_slice(&desc.ring_phys.to_le_bytes());
    out.extend_from_slice(&desc.ring_cap.to_le_bytes());
    out.extend_from_slice(&desc.window.to_le_bytes());
    out.extend_from_slice(&desc.nch.to_le_bytes());
    out.extend_from_slice(&desc.n_tgs.to_le_bytes());
    out.extend_from_slice(&desc.hidden.to_le_bytes());
    out.extend_from_slice(&desc.inter.to_le_bytes());
    out.extend_from_slice(&desc.heads.to_le_bytes());
    out.extend_from_slice(&desc.kv_heads.to_le_bytes());
    out.extend_from_slice(&desc.crows.to_le_bytes());
    out.extend_from_slice(&desc.conv_group.to_le_bytes());
    out.extend_from_slice(&desc.rms_eps.to_le_bytes());
    out.extend_from_slice(&desc.attn_scale.to_le_bytes());
    out.extend_from_slice(&desc.chunk.to_le_bytes());
    for l in &desc.layers {
        for &ptr in &[
            l.input_norm,
            l.post_norm,
            l.q_w,
            l.q_s,
            l.k_w,
            l.k_s,
            l.v_w,
            l.v_s,
            l.o_w,
            l.o_s,
            l.q_norm,
            l.k_norm,
            l.gate_w,
            l.gate_s,
            l.up_w,
            l.up_s,
            l.down_w,
            l.down_s,
            l.attn_base,
            l.attn_proj_w,
            l.attn_proj_s,
            l.mlp_base,
            l.mlp_proj_w,
            l.mlp_proj_s,
            l.ring_k,
            l.ring_v,
        ] {
            out.extend_from_slice(&ptr.to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), std::mem::size_of::<DflashPersistDesc>());
    out
}

fn persist_kernel_def() -> KernelDef {
    KernelDef {
        name: FAM_BLOCK_PERSISTENT_I8,
        lang: Lang::Msl,
        header: include_str!("../msl/block_persistent_i8_header.metal").to_string(),
        body: include_str!("../msl/block_persistent_i8.metal").to_string(),
        inputs: vec!["x0", "ring_buf", "cs", "sn", "sig_table", "desc"],
        outputs: vec!["out", "work_buf", "att_part", "sync"],
    }
}

fn mat_i8_addrs<B: Backend>(b: &B, m: &DrafterMat<B>) -> Option<(u64, u64)> {
    match m {
        DrafterMat::Int8 { w, s, .. } => Some((w.gpu_address(b)?, s.gpu_address(b)?)),
        DrafterMat::Bf16(_) => None,
    }
}

fn push_mat_bufs<B: Backend>(keep: &mut Vec<B::Buffer>, m: &DrafterMat<B>) {
    if let DrafterMat::Int8 { w, s, .. } = m {
        keep.push(w.buf.clone());
        keep.push(s.buf.clone());
    }
}

impl<B: Backend> GpuDrafter<B> {
    /// Returns `true` when this drafter + device + `rows` is eligible for the 1-launch macOS 27
    /// persistent INT8 megakernel.
    pub(crate) fn can_use_persistent_i8(&self, rows: usize) -> bool {
        if !self.kit.has_persistent_i8() {
            return false;
        }
        let b = self.kit.backend();
        if b.caps().os_version.0 < 27 {
            return false;
        }
        if b.gpu_address(&self.w.norm.buf).is_none() {
            return false;
        }
        let cfg = &self.cfg;
        if cfg.num_layers == 0 || cfg.num_layers > PERSIST_MAX_LAYERS {
            return false;
        }
        if rows == 0 || rows > PERSIST_MAX_ROWS {
            return false;
        }
        if cfg.head_dim != 128 {
            return false;
        }
        if cfg.kv_heads == 0 || !cfg.heads.is_multiple_of(cfg.kv_heads) {
            return false;
        }
        let g = cfg.heads / cfg.kv_heads;
        if g == 0 || g > 8 || !8usize.is_multiple_of(g) {
            return false;
        }
        let crows = cfg.conv_projection_rows();
        if cfg.conv_group == 0
            || !cfg.hidden.is_multiple_of(cfg.conv_group)
            || !cfg.hidden.is_multiple_of(8)
            || !cfg.intermediate.is_multiple_of(8)
            || !crows.is_multiple_of(8)
            || !cfg.q_width().is_multiple_of(8)
            || !cfg.kv_width().is_multiple_of(8)
        {
            return false;
        }
        self.w.layers.iter().all(|l| {
            l.q.is_int8()
                && l.k.is_int8()
                && l.v.is_int8()
                && l.o.is_int8()
                && l.gate.is_int8()
                && l.up.is_int8()
                && l.down.is_int8()
                && l.attn_proj.is_int8()
                && l.mlp_proj.is_int8()
        })
    }

    /// Pre-compiles the persistent INT8 megakernel pipeline for `cfg.block_size` (and `rows = 1`)
    /// during [`GpuDrafter::warm_decode_pipelines`].
    pub(crate) fn warm_persistent_i8_pipeline(&self) -> Result<()> {
        let bs = self.cfg.block_size.min(PERSIST_MAX_ROWS);
        if !self.can_use_persistent_i8(bs) {
            return Ok(());
        }
        let cfg = &self.cfg;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([PERSIST_TG_THREADS, 1, 1]),
            max_threads_per_threadgroup: Some(PERSIST_TG_THREADS),
            persistent: true,
        };
        let tr = bs.min(8) as i32;
        let _ = self.kit.mk.pipe_with_hints(
            FAM_BLOCK_PERSISTENT_I8,
            None,
            persist_kernel_def,
            &[
                ("TR", TemplateValue::Int(tr)),
                ("CAUSAL", TemplateValue::Bool(cfg.is_causal)),
            ],
            &[
                (Elem::BF16, false),
                (Elem::BF16, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::BF16, false),
                (Elem::U8, false),
            ],
            &[Elem::BF16, Elem::BF16, Elem::F32, Elem::U32],
            hints,
        )?;
        Ok(())
    }

    /// Attempts to run the entire multi-layer drafter block in 1 persistent Metal 4.1 launch.
    /// Returns `Ok(true)` if dispatched, or `Ok(false)` to fall back to discrete `forward.rs`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_block_persistent_i8(
        &self,
        batch: &mut B::Batch,
        ring: &GpuRing<B>,
        x0: &View<B>,
        rows: usize,
        out_rows: usize,
        anchor: u64,
        tables: &(View<B>, View<B>),
        out: &View<B>,
    ) -> Result<bool> {
        if !self.can_use_persistent_i8(rows) {
            return Ok(false);
        }
        let b = self.kit.backend();
        let cfg = &self.cfg;
        let use_ring = !ring.is_empty() && ring.end() == anchor;
        let ring_len = if use_ring { ring.len() as u32 } else { 0 };
        let total_keys = ring_len + rows as u32;
        if total_keys > kernels::ATTEND_MAX_KEYS {
            return Ok(false);
        }
        let grp = (cfg.heads / cfg.kv_heads) as u32;
        let rt = (rows as u32).min((8 / grp).max(1)).max(1);
        let base_tgs = (rows as u32).div_ceil(rt) * (cfg.kv_heads as u32);
        let (nch, chunk) = kernels::block_attend_chunk_plan(total_keys, base_tgs);
        let n_tgs = choose_persistent_tgs(&b.caps().device_name);

        let mut layers = [DflashLayerPtrs::default(); PERSIST_MAX_LAYERS];
        let mut keep: Vec<B::Buffer> = Vec::with_capacity(1 + cfg.num_layers * 24);
        keep.push(self.w.norm.buf.clone());

        for (li, lw) in self.w.layers.iter().enumerate() {
            let Some((q_w, q_s)) = mat_i8_addrs(b.as_ref(), &lw.q) else {
                return Ok(false);
            };
            let Some((k_w, k_s)) = mat_i8_addrs(b.as_ref(), &lw.k) else {
                return Ok(false);
            };
            let Some((v_w, v_s)) = mat_i8_addrs(b.as_ref(), &lw.v) else {
                return Ok(false);
            };
            let Some((o_w, o_s)) = mat_i8_addrs(b.as_ref(), &lw.o) else {
                return Ok(false);
            };
            let Some((gate_w, gate_s)) = mat_i8_addrs(b.as_ref(), &lw.gate) else {
                return Ok(false);
            };
            let Some((up_w, up_s)) = mat_i8_addrs(b.as_ref(), &lw.up) else {
                return Ok(false);
            };
            let Some((down_w, down_s)) = mat_i8_addrs(b.as_ref(), &lw.down) else {
                return Ok(false);
            };
            let Some((attn_proj_w, attn_proj_s)) = mat_i8_addrs(b.as_ref(), &lw.attn_proj) else {
                return Ok(false);
            };
            let Some((mlp_proj_w, mlp_proj_s)) = mat_i8_addrs(b.as_ref(), &lw.mlp_proj) else {
                return Ok(false);
            };

            let rk = ring.k(li);
            let rv = ring.v(li);
            layers[li] = DflashLayerPtrs {
                input_norm: lw.input_norm.gpu_address(b.as_ref()).unwrap(),
                post_norm: lw.post_norm.gpu_address(b.as_ref()).unwrap(),
                q_w,
                q_s,
                k_w,
                k_s,
                v_w,
                v_s,
                o_w,
                o_s,
                q_norm: lw.q_norm.gpu_address(b.as_ref()).unwrap(),
                k_norm: lw.k_norm.gpu_address(b.as_ref()).unwrap(),
                gate_w,
                gate_s,
                up_w,
                up_s,
                down_w,
                down_s,
                attn_base: lw.attn_base.gpu_address(b.as_ref()).unwrap(),
                attn_proj_w,
                attn_proj_s,
                mlp_base: lw.mlp_base.gpu_address(b.as_ref()).unwrap(),
                mlp_proj_w,
                mlp_proj_s,
                ring_k: rk.gpu_address(b.as_ref()).unwrap(),
                ring_v: rv.gpu_address(b.as_ref()).unwrap(),
            };

            keep.push(lw.input_norm.buf.clone());
            keep.push(lw.post_norm.buf.clone());
            keep.push(lw.q_norm.buf.clone());
            keep.push(lw.k_norm.buf.clone());
            keep.push(lw.attn_base.buf.clone());
            keep.push(lw.mlp_base.buf.clone());
            push_mat_bufs::<B>(&mut keep, &lw.q);
            push_mat_bufs::<B>(&mut keep, &lw.k);
            push_mat_bufs::<B>(&mut keep, &lw.v);
            push_mat_bufs::<B>(&mut keep, &lw.o);
            push_mat_bufs::<B>(&mut keep, &lw.gate);
            push_mat_bufs::<B>(&mut keep, &lw.up);
            push_mat_bufs::<B>(&mut keep, &lw.down);
            push_mat_bufs::<B>(&mut keep, &lw.attn_proj);
            push_mat_bufs::<B>(&mut keep, &lw.mlp_proj);
        }

        let desc = DflashPersistDesc {
            final_norm: self.w.norm.gpu_address(b.as_ref()).unwrap(),
            anchor,
            ring_pos: if use_ring { ring.base() } else { 0 },
            num_layers: cfg.num_layers as u32,
            rows: rows as u32,
            out_rows: out_rows as u32,
            ring_len,
            ring_phys: if use_ring {
                ring.slot(ring.base()) as u32
            } else {
                0
            },
            ring_cap: ring.cap() as u32,
            window: cfg.sliding_window as u32,
            nch,
            n_tgs,
            hidden: cfg.hidden as u32,
            inter: cfg.intermediate as u32,
            heads: cfg.heads as u32,
            kv_heads: cfg.kv_heads as u32,
            crows: cfg.conv_projection_rows() as u32,
            conv_group: cfg.conv_group as u32,
            rms_eps: cfg.rms_eps,
            attn_scale: (cfg.head_dim as f32).sqrt().recip(),
            chunk,
            layers,
        };
        let desc_bytes = desc_to_bytes(&desc);
        let desc_v = self.kit.scratch(batch, Elem::U8, desc_bytes.len() as u64)?;
        b.write(&desc_v.buf, desc_v.offset, &desc_bytes)?;

        // Single coherent SLC-resident intermediate slab:
        // 6 * (rows * H) + (rows * CROWS) + 2 * (rows * KV_W) + 2 * (rows * Q_W) + (rows * INTER).
        let h = cfg.hidden as u64;
        let crows = cfg.conv_projection_rows() as u64;
        let kvw = cfg.kv_width() as u64;
        let qw = cfg.q_width() as u64;
        let inter = cfg.intermediate as u64;
        let work_elems = rows as u64 * (6 * h + crows + 2 * kvw + 2 * qw + inter);
        let work_buf = self.kit.scratch(batch, Elem::BF16, work_elems)?;

        let part_elems = if nch > 1 {
            (rows * cfg.heads) as u64 * u64::from(nch) * 130
        } else {
            4
        };
        let att_part = self.kit.scratch(batch, Elem::F32, part_elems)?;
        let sync = self.kit.upload_u32(batch, &[0u32, 0u32])?;

        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([PERSIST_TG_THREADS, 1, 1]),
            max_threads_per_threadgroup: Some(PERSIST_TG_THREADS),
            persistent: true,
        };
        let tr = rows.min(8) as i32;
        let pipe = self.kit.mk.pipe_with_hints(
            FAM_BLOCK_PERSISTENT_I8,
            None,
            persist_kernel_def,
            &[
                ("TR", TemplateValue::Int(tr)),
                ("CAUSAL", TemplateValue::Bool(cfg.is_causal)),
            ],
            &[
                (Elem::BF16, false),
                (Elem::BF16, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::BF16, false),
                (Elem::U8, false),
            ],
            &[Elem::BF16, Elem::BF16, Elem::F32, Elem::U32],
            hints,
        )?;

        // Keep all pointer-referenced weight buffers alive until this batch completes.
        b.keep(batch, Box::new(keep));

        self.kit.mk.launch(
            batch,
            FAM_BLOCK_PERSISTENT_I8,
            &pipe,
            &[
                Arg::Buf(x0),
                Arg::Buf(ring.raw_buf()),
                Arg::Buf(&tables.0),
                Arg::Buf(&tables.1),
                Arg::Buf(self.kit.ops.sigmoid_table()),
                Arg::Buf(&desc_v),
            ],
            &[out, &work_buf, &att_part, &sync],
            [n_tgs * PERSIST_TG_THREADS, 1, 1],
            [PERSIST_TG_THREADS, 1, 1],
        )?;
        Ok(true)
    }
}
