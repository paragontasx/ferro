//! Clean-room Metal 4 NAX and SIMD kernels for EXL3 and EXLR8 trellis quantization.

use std::sync::Arc;

use exl3_ref::Codebook;
use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, PipeCache, TemplateValue, View};
use thiserror::Error;

const EXL3_COMMON_MSL: &str = include_str!("../msl/exl3_common.metal");
const MPP_PREAMBLE: &str = "\
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
using namespace mpp::tensor_ops;\n";

const CODEBOOK_CHECK_BODY: &str = include_str!("../msl/exl3_codebook_check.metal");
const H128_IN_BODY: &str = include_str!("../msl/exl3_h128_in.metal");
const H128_IN_F32_BODY: &str = include_str!("../msl/exl3_h128_in_f32.metal");
const H128_OUT_BODY: &str = include_str!("../msl/exl3_h128_out.metal");
const UNPACK_TILES_BODY: &str = include_str!("../msl/exl3_unpack_tiles.metal");
const PREFILL_NAX_BODY: &str = include_str!("../msl/exl3_prefill_nax.metal");
const DECODE_1LAUNCH_BODY: &str = include_str!("../msl/exl3_decode_1launch.metal");
const GEMV_SPLIT_BODY: &str = include_str!("../msl/exl3_gemv_split.metal");
const MOE_UNIFIED_BODY: &str = include_str!("../msl/exl3_moe_unified.metal");
const MOE_SPLIT_HEADER: &str = include_str!("../msl/exl3_moe_gemv_split_header.metal");
const MOE_GEMV_SPLIT_BODY: &str = include_str!("../msl/exl3_moe_gemv_split.metal");
const REDUCE_H128_OUT_BODY: &str = include_str!("../msl/exl3_reduce_h128_out.metal");

#[derive(Debug, Error)]
pub enum Exl3KernelError {
    #[error("gpu error: {0}")]
    Gpu(#[from] gpu_rt::GpuError),
    #[error("invalid shape or argument: {0}")]
    Shape(String),
}

pub type Result<T> = std::result::Result<T, Exl3KernelError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwClass {
    Nax,
    Simd,
}

fn def_codebook_check() -> KernelDef {
    KernelDef {
        name: "exl3_codebook_check",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: CODEBOOK_CHECK_BODY.to_string(),
        inputs: vec![],
        outputs: vec!["out_f16", "out_e4m3"],
    }
}

fn def_h128_in() -> KernelDef {
    KernelDef {
        name: "exl3_h128_in",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: H128_IN_BODY.to_string(),
        inputs: vec!["x", "suh", "m_dim", "k_dim"],
        outputs: vec!["x_rot"],
    }
}

fn def_h128_in_f32() -> KernelDef {
    KernelDef {
        name: "exl3_h128_in_f32",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: H128_IN_F32_BODY.to_string(),
        inputs: vec!["x", "suh", "expert_meta", "active_experts", "k_dim"],
        outputs: vec!["x_rot"],
    }
}

fn def_gemv_split() -> KernelDef {
    KernelDef {
        name: "exl3_gemv_split",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: GEMV_SPLIT_BODY.to_string(),
        inputs: vec!["x_rot", "trellis", "in_dim", "out_dim"],
        outputs: vec!["part"],
    }
}

fn def_moe_gemv_split() -> KernelDef {
    KernelDef {
        name: "exl3_moe_gemv_split",
        lang: Lang::Msl,
        header: format!("{EXL3_COMMON_MSL}\n{MOE_SPLIT_HEADER}"),
        body: MOE_GEMV_SPLIT_BODY.to_string(),
        inputs: vec![
            "x_rot",
            "trellis_bank",
            "expert_meta",
            "active_experts",
            "in_dim",
            "out_dim",
            "total_slots",
        ],
        outputs: vec!["part"],
    }
}

fn def_reduce_h128_out() -> KernelDef {
    KernelDef {
        name: "exl3_reduce_h128_out",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: REDUCE_H128_OUT_BODY.to_string(),
        inputs: vec![
            "part",
            "svh",
            "expert_meta",
            "active_experts",
            "total_rows",
            "n_dim",
        ],
        outputs: vec!["out"],
    }
}

fn def_h128_out() -> KernelDef {
    KernelDef {
        name: "exl3_h128_out",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: H128_OUT_BODY.to_string(),
        inputs: vec!["z", "svh", "m_dim", "n_dim"],
        outputs: vec!["out"],
    }
}

fn def_unpack_tiles() -> KernelDef {
    KernelDef {
        name: "exl3_unpack_tiles",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: UNPACK_TILES_BODY.to_string(),
        inputs: vec!["trellis", "in_dim", "out_dim"],
        outputs: vec!["w_t"],
    }
}

fn def_prefill_nax() -> KernelDef {
    KernelDef {
        name: "exl3_prefill_nax",
        lang: Lang::Msl,
        header: format!("{EXL3_COMMON_MSL}\n{MPP_PREAMBLE}"),
        body: PREFILL_NAX_BODY.to_string(),
        inputs: vec!["x_rot", "w_t", "svh", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

fn def_decode_1launch() -> KernelDef {
    KernelDef {
        name: "exl3_decode_1launch",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: DECODE_1LAUNCH_BODY.to_string(),
        inputs: vec!["x", "trellis", "suh", "svh", "in_dim", "out_dim"],
        outputs: vec!["out"],
    }
}

fn def_moe_unified() -> KernelDef {
    KernelDef {
        name: "exl3_moe_unified",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: MOE_UNIFIED_BODY.to_string(),
        inputs: vec![
            "x",
            "trellis_bank",
            "suh_bank",
            "svh_bank",
            "expert_meta",
            "active_experts",
            "in_dim",
            "out_dim",
        ],
        outputs: vec!["out"],
    }
}

/// Clean-room Metal kernel host interface for EXL3 + EXLR8.
pub struct Exl3Kernels<B: Backend> {
    pipes: PipeCache<B>,
    hw_class: HwClass,
}

impl<B: Backend> Exl3Kernels<B> {
    pub fn new(backend: Arc<B>) -> Self {
        let pipes = PipeCache::new(backend);
        let probe = pipes.pipe(
            "exl3_prefill_nax",
            None,
            def_prefill_nax,
            &[
                ("TM", TemplateValue::Int(64)),
                ("TN", TemplateValue::Int(64)),
                ("NSG", TemplateValue::Int(4)),
                ("IS_FP8", TemplateValue::Int(1)),
                ("FUSE_H128_OUT", TemplateValue::Int(0)),
                ("OutT", TemplateValue::Type(Elem::F32)),
            ],
            &[
                (Elem::F16, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        );
        let hw_class = match probe {
            Ok(_) => HwClass::Nax,
            Err(e) => {
                eprintln!("exl3_prefill_nax NAX probe failed (falling back to Simd): {e}");
                HwClass::Simd
            }
        };
        Self { pipes, hw_class }
    }

    pub fn backend(&self) -> &Arc<B> {
        self.pipes.backend()
    }

    pub fn hw_class(&self) -> HwClass {
        self.hw_class
    }

    pub fn codebook_check(
        &self,
        batch: &mut B::Batch,
        cb: Codebook,
        out_f16: &View<B>,
        out_e4m3: &View<B>,
    ) -> Result<()> {
        let pipe = self.pipes.pipe(
            "exl3_codebook_check",
            None,
            def_codebook_check,
            &[("CB", TemplateValue::Int(cb.as_i32()))],
            &[],
            &[Elem::U16, Elem::U8],
        )?;
        self.pipes.launch(
            batch,
            "exl3_codebook_check",
            &pipe,
            &[],
            &[out_f16, out_e4m3],
            [65536, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    pub fn h128_in(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        suh: &View<B>,
        m_dim: u32,
        k_dim: u32,
        x_rot: &View<B>,
    ) -> Result<()> {
        if !k_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!("k_dim={k_dim} % 128 != 0")));
        }
        let pipe = self.pipes.pipe(
            "exl3_h128_in",
            None,
            def_h128_in,
            &[],
            &[
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F16],
        )?;
        let n_blk = k_dim / 128;
        let groups_x = n_blk.div_ceil(4);
        self.pipes.launch(
            batch,
            "exl3_h128_in",
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(suh),
                Arg::scalar_i32(m_dim as i32),
                Arg::scalar_i32(k_dim as i32),
            ],
            &[x_rot],
            [groups_x * 128, m_dim, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn h128_out(
        &self,
        batch: &mut B::Batch,
        z: &View<B>,
        svh: &View<B>,
        m_dim: u32,
        n_dim: u32,
        out: &View<B>,
    ) -> Result<()> {
        if !n_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!("n_dim={n_dim} % 128 != 0")));
        }
        let pipe = self.pipes.pipe(
            "exl3_h128_out",
            None,
            def_h128_out,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (Elem::F32, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        let n_blk = n_dim / 128;
        let groups_x = n_blk.div_ceil(4);
        self.pipes.launch(
            batch,
            "exl3_h128_out",
            &pipe,
            &[
                Arg::Buf(z),
                Arg::Buf(svh),
                Arg::scalar_i32(m_dim as i32),
                Arg::scalar_i32(n_dim as i32),
            ],
            &[out],
            [groups_x * 128, m_dim, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unpack_tiles(
        &self,
        batch: &mut B::Batch,
        trellis: &View<B>,
        in_dim: u32,
        out_dim: u32,
        k_bpw: u32,
        cb: Codebook,
        w_t: &View<B>,
    ) -> Result<()> {
        let out_fp8 = match w_t.elem {
            Elem::U8 => 1,
            Elem::F16 => 0,
            other => {
                return Err(Exl3KernelError::Shape(format!(
                    "unpack_tiles expects U8 or F16 output, got {other:?}"
                )));
            }
        };
        let pipe = self.pipes.pipe(
            "exl3_unpack_tiles",
            None,
            def_unpack_tiles,
            &[
                ("K_BPW", TemplateValue::Int(k_bpw as i32)),
                ("CB", TemplateValue::Int(cb.as_i32())),
                ("OUT_FP8", TemplateValue::Int(out_fp8)),
            ],
            &[(Elem::U32, false), (Elem::I32, true), (Elem::I32, true)],
            &[w_t.elem],
        )?;
        let ot = out_dim / 16;
        let it = in_dim / 16;
        let groups_x = ot.div_ceil(4);
        self.pipes.launch(
            batch,
            "exl3_unpack_tiles",
            &pipe,
            &[
                Arg::Buf(trellis),
                Arg::scalar_i32(in_dim as i32),
                Arg::scalar_i32(out_dim as i32),
            ],
            &[w_t],
            [groups_x * 128, it, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_nax(
        &self,
        batch: &mut B::Batch,
        x_rot: &View<B>,
        w_t: &View<B>,
        svh: &View<B>,
        m_dim: u32,
        n_dim: u32,
        k_dim: u32,
        tm: i32,
        tn: i32,
        fuse_h128_out: bool,
        out: &View<B>,
    ) -> Result<()> {
        let is_fp8 = i32::from(w_t.elem == Elem::U8);
        let fuse = i32::from(fuse_h128_out);
        if fuse_h128_out && tn != 128 {
            return Err(Exl3KernelError::Shape(format!(
                "fuse_h128_out requires tn=128, got {tn}"
            )));
        }
        let nsg = 4i32;
        let pipe = self.pipes.pipe(
            "exl3_prefill_nax",
            None,
            def_prefill_nax,
            &[
                ("TM", TemplateValue::Int(tm)),
                ("TN", TemplateValue::Int(tn)),
                ("NSG", TemplateValue::Int(nsg)),
                ("IS_FP8", TemplateValue::Int(is_fp8)),
                ("FUSE_H128_OUT", TemplateValue::Int(fuse)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
                (w_t.elem, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        let gx = n_dim.div_ceil(tn as u32) * (nsg as u32) * 32;
        let gy = m_dim.div_ceil(tm as u32);
        self.pipes.launch(
            batch,
            "exl3_prefill_nax",
            &pipe,
            &[
                Arg::Buf(x_rot),
                Arg::Buf(w_t),
                Arg::Buf(svh),
                Arg::scalar_i32(m_dim as i32),
                Arg::scalar_i32(n_dim as i32),
                Arg::scalar_i32(k_dim as i32),
            ],
            &[out],
            [gx, gy, 1],
            [(nsg as u32) * 32, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_1launch(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        trellis: &View<B>,
        suh: &View<B>,
        svh: &View<B>,
        in_dim: u32,
        out_dim: u32,
        m_rows: u32,
        k_bpw: u32,
        cb: Codebook,
        deferred_affine: bool,
        out: &View<B>,
    ) -> Result<()> {
        if !in_dim.is_multiple_of(128) || !out_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "dims {in_dim}x{out_dim} must be multiples of 128"
            )));
        }
        let nsg = 4i32;
        let pipe = self.pipes.pipe(
            "exl3_decode_1launch",
            None,
            def_decode_1launch,
            &[
                ("K_BPW", TemplateValue::Int(k_bpw as i32)),
                ("CB", TemplateValue::Int(cb.as_i32())),
                ("NSG", TemplateValue::Int(nsg)),
                ("M_ROWS", TemplateValue::Int(m_rows as i32)),
                (
                    "DEFERRED_AFFINE",
                    TemplateValue::Int(i32::from(deferred_affine)),
                ),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        let n_blk = out_dim / 128;
        let group_w = (nsg as u32) * 32;
        self.pipes.launch(
            batch,
            "exl3_decode_1launch",
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(trellis),
                Arg::Buf(suh),
                Arg::Buf(svh),
                Arg::scalar_i32(in_dim as i32),
                Arg::scalar_i32(out_dim as i32),
            ],
            &[out],
            [n_blk * group_w, 1, 1],
            [group_w, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn h128_in_f32(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        suh: &View<B>,
        expert_meta: &View<B>,
        active_experts: &View<B>,
        k_dim: u32,
        total_rows: u32,
        top_k: u32,
        is_moe: bool,
        x_rot: &View<B>,
    ) -> Result<()> {
        if !k_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!("k_dim={k_dim} % 128 != 0")));
        }
        let pipe = self.pipes.pipe(
            "exl3_h128_in_f32",
            None,
            def_h128_in_f32,
            &[
                ("IS_MOE", TemplateValue::Int(i32::from(is_moe))),
                ("TOP_K", TemplateValue::Int(top_k as i32)),
            ],
            &[
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::I32, false),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let n_blk = k_dim / 128;
        let groups_x = n_blk.div_ceil(4);
        self.pipes.launch(
            batch,
            "exl3_h128_in_f32",
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(suh),
                Arg::Buf(expert_meta),
                Arg::Buf(active_experts),
                Arg::scalar_i32(k_dim as i32),
            ],
            &[x_rot],
            [groups_x * 128, total_rows, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_split(
        &self,
        batch: &mut B::Batch,
        x_rot: &View<B>,
        trellis: &View<B>,
        in_dim: u32,
        out_dim: u32,
        m_rows: u32,
        k_bpw: u32,
        cb: Codebook,
        k_splits: u32,
        part: &View<B>,
    ) -> Result<()> {
        if !in_dim.is_multiple_of(128) || !out_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "dims {in_dim}x{out_dim} must be multiples of 128"
            )));
        }
        let pipe = self.pipes.pipe(
            "exl3_gemv_split",
            None,
            def_gemv_split,
            &[
                ("K_BPW", TemplateValue::Int(k_bpw as i32)),
                ("CB", TemplateValue::Int(cb.as_i32())),
                ("M_ROWS", TemplateValue::Int(m_rows as i32)),
                ("K_SPLITS", TemplateValue::Int(k_splits as i32)),
            ],
            &[
                (Elem::F32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let ot = out_dim / 16;
        let groups_x = ot.div_ceil(4);
        self.pipes.launch(
            batch,
            "exl3_gemv_split",
            &pipe,
            &[
                Arg::Buf(x_rot),
                Arg::Buf(trellis),
                Arg::scalar_i32(in_dim as i32),
                Arg::scalar_i32(out_dim as i32),
            ],
            &[part],
            [groups_x * 128, k_splits, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gemv_split(
        &self,
        batch: &mut B::Batch,
        x_rot: &View<B>,
        trellis_bank: &View<B>,
        expert_meta: &View<B>,
        active_experts: &View<B>,
        in_dim: u32,
        out_dim: u32,
        total_slots: u32,
        k_splits: u32,
        part: &View<B>,
    ) -> Result<()> {
        if !in_dim.is_multiple_of(128) || !out_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "moe dims {in_dim}x{out_dim} must be multiples of 128"
            )));
        }
        let pipe = self.pipes.pipe(
            "exl3_moe_gemv_split",
            None,
            def_moe_gemv_split,
            &[("K_SPLITS", TemplateValue::Int(k_splits as i32))],
            &[
                (Elem::F32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let ot = out_dim / 16;
        let groups_x = ot.div_ceil(4);
        self.pipes.launch(
            batch,
            "exl3_moe_gemv_split",
            &pipe,
            &[
                Arg::Buf(x_rot),
                Arg::Buf(trellis_bank),
                Arg::Buf(expert_meta),
                Arg::Buf(active_experts),
                Arg::scalar_i32(in_dim as i32),
                Arg::scalar_i32(out_dim as i32),
                Arg::scalar_i32(total_slots as i32),
            ],
            &[part],
            [groups_x * 128, k_splits, total_slots],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reduce_h128_out(
        &self,
        batch: &mut B::Batch,
        part: &View<B>,
        svh: &View<B>,
        expert_meta: &View<B>,
        active_experts: &View<B>,
        total_rows: u32,
        n_dim: u32,
        k_splits: u32,
        is_moe: bool,
        out: &View<B>,
    ) -> Result<()> {
        if !n_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!("n_dim={n_dim} % 128 != 0")));
        }
        let pipe = self.pipes.pipe(
            "exl3_reduce_h128_out",
            None,
            def_reduce_h128_out,
            &[
                ("K_SPLITS", TemplateValue::Int(k_splits as i32)),
                ("IS_MOE", TemplateValue::Int(i32::from(is_moe))),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F32, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::I32, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        let n_blk = n_dim / 128;
        let groups_x = n_blk.div_ceil(4);
        self.pipes.launch(
            batch,
            "exl3_reduce_h128_out",
            &pipe,
            &[
                Arg::Buf(part),
                Arg::Buf(svh),
                Arg::Buf(expert_meta),
                Arg::Buf(active_experts),
                Arg::scalar_i32(total_rows as i32),
                Arg::scalar_i32(n_dim as i32),
            ],
            &[out],
            [groups_x * 128, total_rows, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_unified(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        trellis_bank: &View<B>,
        suh_bank: &View<B>,
        svh_bank: &View<B>,
        expert_meta: &View<B>,
        active_experts: &View<B>,
        in_dim: u32,
        out_dim: u32,
        m_rows: u32,
        top_k: u32,
        out: &View<B>,
    ) -> Result<()> {
        if !in_dim.is_multiple_of(128) || !out_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "moe dims {in_dim}x{out_dim} must be multiples of 128"
            )));
        }
        let nsg = 4i32;
        let pipe = self.pipes.pipe(
            "exl3_moe_unified",
            None,
            def_moe_unified,
            &[
                ("NSG", TemplateValue::Int(nsg)),
                ("M_ROWS", TemplateValue::Int(m_rows as i32)),
                ("TOP_K", TemplateValue::Int(top_k as i32)),
            ],
            &[
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::I32, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let n_blk = out_dim / 128;
        let group_w = (nsg as u32) * 32;
        self.pipes.launch(
            batch,
            "exl3_moe_unified",
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(trellis_bank),
                Arg::Buf(suh_bank),
                Arg::Buf(svh_bank),
                Arg::Buf(expert_meta),
                Arg::Buf(active_experts),
                Arg::scalar_i32(in_dim as i32),
                Arg::scalar_i32(out_dim as i32),
            ],
            &[out],
            [n_blk * group_w, m_rows * top_k, 1],
            [group_w, 1, 1],
        )?;
        Ok(())
    }
}
