//! Clean-room Metal 4 NAX and SIMD kernels for EXL3 and EXLR8 trellis quantization.

use std::sync::Arc;

use exl3_ref::Codebook;
use gpu_rt::{
    Arg, Backend, BufKind, Elem, KernelDef, Lang, PipeCache, ScratchPool, TemplateValue, View,
};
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
const UNPACK_TILES_CHUNK_BODY: &str = include_str!("../msl/exl3_unpack_tiles_chunk.metal");
const PUBLIC_BF16_PASS1_BODY: &str = include_str!("../msl/exl3_public_bf16_pass1.metal");
const PUBLIC_BF16_PASS2_BODY: &str = include_str!("../msl/exl3_public_bf16_pass2.metal");
const PREFILL_NAX_BODY: &str = include_str!("../msl/exl3_prefill_nax.metal");
const DECODE_1LAUNCH_BODY: &str = include_str!("../msl/exl3_decode_1launch.metal");
const DENSE_FUSED_DECODE_BODY: &str = include_str!("../msl/exl3_dense_fused_decode.metal");
const GEMV_SPLIT_BODY: &str = include_str!("../msl/exl3_gemv_split.metal");
const MOE_UNIFIED_BODY: &str = include_str!("../msl/exl3_moe_unified.metal");
const MOE_FUSED_DECODE_BODY: &str = include_str!("../msl/exl3_moe_fused_decode.metal");
const MOE_FUSED_GATE_UP_BODY: &str = include_str!("../msl/exl3_moe_fused_gate_up_decode.metal");
const MOE_GATHER_H128_F16_BODY: &str = include_str!("../msl/exl3_moe_gather_h128_f16.metal");
const MOE_BUCKET_NAX_HEADER: &str = include_str!("../msl/exl3_moe_bucket_nax_header.metal");
const MOE_BUCKET_NAX_BODY: &str = include_str!("../msl/exl3_moe_bucket_nax.metal");
const MOE_SPLIT_HEADER: &str = include_str!("../msl/exl3_moe_gemv_split_header.metal");
const MOE_GEMV_SPLIT_BODY: &str = include_str!("../msl/exl3_moe_gemv_split.metal");
const MOE_BUCKET_HEADER: &str = include_str!("../msl/exl3_moe_bucket_header.metal");
const MOE_BUCKET_GEMM_BODY: &str = include_str!("../msl/exl3_moe_bucket_gemm.metal");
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

/// One EXL3 / EXLR8 dense projection on device.
#[derive(Clone)]
pub struct Exl3DenseLinear<B: Backend> {
    /// Raw trellis `U32` view (`[(in_features/16) * (out_features/16) * (k_bpw * 8)]`).
    pub trellis: View<B>,
    /// Input Hadamard scale vector (`Elem::F16`, `[in_features]`).
    pub suh: View<B>,
    /// Output Hadamard scale vector (`Elem::F16`, `[out_features]`).
    pub svh: View<B>,
    pub in_features: u32,
    pub out_features: u32,
    pub k_bpw: u32,
    pub codebook: Codebook,
}

/// One coalesced bank of `num_experts` routed expert projections (`gate`, `up`, or `down`).
#[derive(Clone)]
pub struct Exl3ExpertProjBank<B: Backend> {
    pub trellis_bank: View<B>,
    pub suh_bank: View<B>,
    pub svh_bank: View<B>,
    /// Packed `Elem::U32` descriptors `[num_experts * 8]`:
    /// `(trellis_word_off_lo, hi, suh_off_lo, hi, svh_off_lo, hi, k_bpw, codebook)`.
    pub expert_meta: View<B>,
    pub num_experts: u32,
    pub in_features: u32,
    pub out_features: u32,
    /// Present when every expert in this bank uses the same bits-per-weight (`3|4|5|6|8`).
    pub uniform_k_bpw: Option<u32>,
    /// Present when every expert in this bank uses the same [`Codebook`].
    pub uniform_cb: Option<Codebook>,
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

fn def_moe_bucket_gemm() -> KernelDef {
    KernelDef {
        name: "exl3_moe_bucket_gemm",
        lang: Lang::Msl,
        header: format!("{EXL3_COMMON_MSL}\n{MOE_BUCKET_HEADER}"),
        body: MOE_BUCKET_GEMM_BODY.to_string(),
        inputs: vec![
            "x_rot",
            "trellis_bank",
            "expert_meta",
            "b_exp",
            "b_off",
            "b_cnt",
            "b_slots",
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

fn def_unpack_tiles_chunk() -> KernelDef {
    KernelDef {
        name: "exl3_unpack_tiles_chunk",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: UNPACK_TILES_CHUNK_BODY.to_string(),
        inputs: vec!["trellis", "in_dim", "total_ot", "to_start", "chunk_ot"],
        outputs: vec!["inner_t"],
    }
}

fn def_public_bf16_pass1() -> KernelDef {
    KernelDef {
        name: "exl3_public_bf16_pass1",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: PUBLIC_BF16_PASS1_BODY.to_string(),
        inputs: vec!["inner_t", "suh", "chunk_out", "k_dim"],
        outputs: vec!["tmp"],
    }
}

fn def_public_bf16_pass2() -> KernelDef {
    KernelDef {
        name: "exl3_public_bf16_pass2",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: PUBLIC_BF16_PASS2_BODY.to_string(),
        inputs: vec!["tmp", "svh", "o_start", "k_dim", "chunk_out"],
        outputs: vec!["w_bf16"],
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

fn def_dense_fused_decode() -> KernelDef {
    KernelDef {
        name: "exl3_dense_fused_decode",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: DENSE_FUSED_DECODE_BODY.to_string(),
        inputs: vec!["x", "trellis", "suh", "svh", "in_dim", "out_dim"],
        outputs: vec!["out"],
    }
}

fn def_moe_fused_decode() -> KernelDef {
    KernelDef {
        name: "exl3_moe_fused_decode",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: MOE_FUSED_DECODE_BODY.to_string(),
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

fn def_moe_fused_gate_up() -> KernelDef {
    KernelDef {
        name: "exl3_moe_fused_gate_up_decode",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: MOE_FUSED_GATE_UP_BODY.to_string(),
        inputs: vec![
            "x",
            "gate_trellis",
            "gate_suh",
            "gate_svh",
            "gate_meta",
            "up_trellis",
            "up_suh",
            "up_svh",
            "up_meta",
            "active_experts",
            "in_dim",
            "out_dim",
        ],
        outputs: vec!["g_out", "u_out"],
    }
}

fn def_moe_gather_h128_f16() -> KernelDef {
    KernelDef {
        name: "exl3_moe_gather_h128_f16",
        lang: Lang::Msl,
        header: EXL3_COMMON_MSL.to_string(),
        body: MOE_GATHER_H128_F16_BODY.to_string(),
        inputs: vec![
            "x",
            "suh_bank",
            "expert_meta",
            "active_experts",
            "b_slots",
            "k_dim",
        ],
        outputs: vec!["x_sorted_f16"],
    }
}

fn def_moe_bucket_nax() -> KernelDef {
    KernelDef {
        name: "exl3_moe_bucket_nax",
        lang: Lang::Msl,
        header: format!("{EXL3_COMMON_MSL}\n{MPP_PREAMBLE}\n{MOE_BUCKET_NAX_HEADER}"),
        body: MOE_BUCKET_NAX_BODY.to_string(),
        inputs: vec![
            "x_sorted_f16",
            "trellis_bank",
            "svh_bank",
            "expert_meta",
            "b_exp",
            "b_off",
            "b_cnt",
            "b_slots",
            "in_dim",
            "out_dim",
        ],
        outputs: vec!["out"],
    }
}

/// Chooses Split-K partition count for bucketed MoE prefill; uses `1` at `rows >= 32` so
/// large prefill chunks have enough `(out_blocks, buckets)` concurrency without multiplying
/// `part` scratch memory by `k_splits`.
pub fn choose_moe_prefill_k_splits(rows: u32, in_dim: u32) -> u32 {
    if rows >= 32 {
        1
    } else {
        choose_moe_k_splits(in_dim)
    }
}

fn choose_dense_k_splits(in_dim: u32, codebook: Codebook) -> u32 {
    if codebook.is_mcg() {
        if in_dim >= 1024 { 8 } else { 4 }
    } else if in_dim >= 2048 {
        16
    } else if in_dim >= 512 {
        8
    } else {
        4
    }
}

fn choose_moe_k_splits(in_dim: u32) -> u32 {
    if in_dim >= 2048 { 8 } else { 4 }
}

/// Clean-room Metal kernel host interface for EXL3 + EXLR8.
pub struct Exl3Kernels<B: Backend> {
    pipes: PipeCache<B>,
    scratch: ScratchPool<B>,
    dummy_u32: View<B>,
    hw_class: HwClass,
}

impl<B: Backend> Exl3Kernels<B> {
    pub fn new(backend: Arc<B>) -> Self {
        Self::new_with_pool(backend, ScratchPool::fine())
    }

    pub fn new_with_pool(backend: Arc<B>, scratch: ScratchPool<B>) -> Self {
        let dummy_buf = backend
            .alloc(32, BufKind::Weights)
            .expect("alloc exl3 dummy buf");
        let dummy_u32 = View::new(dummy_buf, Elem::U32, 8);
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
        Self {
            pipes,
            scratch,
            dummy_u32,
            hw_class,
        }
    }

    pub fn backend(&self) -> &Arc<B> {
        self.pipes.backend()
    }

    pub fn hw_class(&self) -> HwClass {
        self.hw_class
    }

    fn lease_scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        Ok(self.scratch.view(self.backend(), batch, elem, len)?)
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
            &[("InT", TemplateValue::Type(x.elem))],
            &[
                (x.elem, false),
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
        x_per_slot: bool,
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
                ("X_PER_SLOT", TemplateValue::Int(i32::from(x_per_slot))),
                ("InT", TemplateValue::Type(x.elem)),
            ],
            &[
                (x.elem, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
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
                (Elem::U32, false),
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
    pub fn moe_bucket_gemm(
        &self,
        batch: &mut B::Batch,
        x_rot: &View<B>,
        trellis_bank: &View<B>,
        expert_meta: &View<B>,
        b_exp: &View<B>,
        b_off: &View<B>,
        b_cnt: &View<B>,
        b_slots: &View<B>,
        in_dim: u32,
        out_dim: u32,
        total_slots: u32,
        num_buckets: u32,
        k_splits: u32,
        k_mode: u32,
        cb_mode: i32,
        part: &View<B>,
    ) -> Result<()> {
        if !in_dim.is_multiple_of(128) || !out_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "moe bucket dims {in_dim}x{out_dim} must be multiples of 128"
            )));
        }
        let pipe = self.pipes.pipe(
            "exl3_moe_bucket_gemm",
            None,
            def_moe_bucket_gemm,
            &[
                ("K_SPLITS", TemplateValue::Int(k_splits as i32)),
                ("K_MODE", TemplateValue::Int(k_mode as i32)),
                ("CB_MODE", TemplateValue::Int(cb_mode)),
            ],
            &[
                (Elem::F32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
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
            "exl3_moe_bucket_gemm",
            &pipe,
            &[
                Arg::Buf(x_rot),
                Arg::Buf(trellis_bank),
                Arg::Buf(expert_meta),
                Arg::Buf(b_exp),
                Arg::Buf(b_off),
                Arg::Buf(b_cnt),
                Arg::Buf(b_slots),
                Arg::scalar_i32(in_dim as i32),
                Arg::scalar_i32(out_dim as i32),
                Arg::scalar_i32(total_slots as i32),
            ],
            &[part],
            [groups_x * 128, k_splits, num_buckets],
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
                (Elem::U32, false),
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
    pub fn unpack_tiles_chunk(
        &self,
        batch: &mut B::Batch,
        trellis: &View<B>,
        in_dim: u32,
        total_ot: u32,
        to_start: u32,
        chunk_ot: u32,
        k_bpw: u32,
        cb: Codebook,
        inner_t: &View<B>,
    ) -> Result<()> {
        let pipe = self.pipes.pipe(
            "exl3_unpack_tiles_chunk",
            None,
            def_unpack_tiles_chunk,
            &[
                ("K_BPW", TemplateValue::Int(k_bpw as i32)),
                ("CB", TemplateValue::Int(cb.as_i32())),
            ],
            &[
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F16],
        )?;
        let it = in_dim / 16;
        let groups_x = chunk_ot.div_ceil(4);
        self.pipes.launch(
            batch,
            "exl3_unpack_tiles_chunk",
            &pipe,
            &[
                Arg::Buf(trellis),
                Arg::scalar_i32(in_dim as i32),
                Arg::scalar_i32(total_ot as i32),
                Arg::scalar_i32(to_start as i32),
                Arg::scalar_i32(chunk_ot as i32),
            ],
            &[inner_t],
            [groups_x * 128, it, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unpack_public_bf16(
        &self,
        trellis: &View<B>,
        suh: &View<B>,
        svh: &View<B>,
        in_features: u32,
        out_features: u32,
        k_bpw: u32,
        cb: Codebook,
    ) -> Result<View<B>> {
        if !in_features.is_multiple_of(128) || !out_features.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "unpack_public_bf16 dims {in_features}x{out_features} must be multiples of 128"
            )));
        }
        let total_elems = u64::from(out_features) * u64::from(in_features);
        let w_buf = self
            .backend()
            .alloc((total_elems * 2).max(4), BufKind::Weights)?;
        let w_bf16 = View::new(w_buf, Elem::BF16, total_elems);

        let chunk_cap = out_features.min(4096);
        let chunk_elems = u64::from(chunk_cap) * u64::from(in_features);
        let inner_buf = self
            .backend()
            .alloc((chunk_elems * 2).max(4), BufKind::Scratch)?;
        let tmp_buf = self
            .backend()
            .alloc((chunk_elems * 4).max(4), BufKind::Scratch)?;
        let inner_full = View::new(inner_buf, Elem::F16, chunk_elems);
        let tmp_full = View::new(tmp_buf, Elem::F32, chunk_elems);

        let total_ot = out_features / 16;
        let pass1_pipe = self.pipes.pipe(
            "exl3_public_bf16_pass1",
            None,
            def_public_bf16_pass1,
            &[],
            &[
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let pass2_pipe = self.pipes.pipe(
            "exl3_public_bf16_pass2",
            None,
            def_public_bf16_pass2,
            &[],
            &[
                (Elem::F32, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::BF16],
        )?;

        let mut o_start = 0u32;
        while o_start < out_features {
            let chunk_out = (out_features - o_start).min(chunk_cap);
            let n_elems = u64::from(chunk_out) * u64::from(in_features);
            let inner_t = inner_full.slice(0, n_elems);
            let tmp = tmp_full.slice(0, n_elems);

            let mut batch = self.backend().begin();
            self.unpack_tiles_chunk(
                &mut batch,
                trellis,
                in_features,
                total_ot,
                o_start / 16,
                chunk_out / 16,
                k_bpw,
                cb,
                &inner_t,
            )?;
            let k_blk_gx = (in_features / 128).div_ceil(4) * 128;
            self.pipes.launch(
                &mut batch,
                "exl3_public_bf16_pass1",
                &pass1_pipe,
                &[
                    Arg::Buf(&inner_t),
                    Arg::Buf(suh),
                    Arg::scalar_i32(chunk_out as i32),
                    Arg::scalar_i32(in_features as i32),
                ],
                &[&tmp],
                [k_blk_gx, chunk_out, 1],
                [128, 1, 1],
            )?;
            self.pipes.launch(
                &mut batch,
                "exl3_public_bf16_pass2",
                &pass2_pipe,
                &[
                    Arg::Buf(&tmp),
                    Arg::Buf(svh),
                    Arg::scalar_i32(o_start as i32),
                    Arg::scalar_i32(in_features as i32),
                    Arg::scalar_i32(chunk_out as i32),
                ],
                &[&w_bf16],
                [(chunk_out / 128) * 128, in_features / 32, 1],
                [128, 1, 1],
            )?;
            self.backend().wait(self.backend().commit(batch))?;
            o_start += chunk_out;
        }

        Ok(w_bf16)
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
                (Elem::U32, false),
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

    #[allow(clippy::too_many_arguments)]
    pub fn dense_fused_decode(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        trellis: &View<B>,
        suh: &View<B>,
        svh: &View<B>,
        in_dim: u32,
        out_dim: u32,
        rows: u32,
        k_bpw: u32,
        cb: Codebook,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if !in_dim.is_multiple_of(128) || !out_dim.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "dense fused dims {in_dim}x{out_dim} must be multiples of 128"
            )));
        }
        let pipe = self.pipes.pipe(
            "exl3_dense_fused_decode",
            None,
            def_dense_fused_decode,
            &[
                ("K_BPW", TemplateValue::Int(k_bpw as i32)),
                ("CB", TemplateValue::Int(cb.as_i32())),
                ("InT", TemplateValue::Type(x.elem)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (x.elem, false),
                (Elem::U32, false),
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        let n_blk = out_dim / 128;
        let group_w = 256u32;
        self.pipes.launch(
            batch,
            "exl3_dense_fused_decode",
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
            [n_blk * group_w, rows, 1],
            [group_w, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_decode(
        &self,
        batch: &mut B::Batch,
        bank: &Exl3ExpertProjBank<B>,
        x: &View<B>,
        active_experts: &View<B>,
        rows: u32,
        top_k: u32,
        x_per_slot: bool,
        out: &View<B>,
    ) -> Result<()> {
        let total_slots = rows * top_k;
        if total_slots == 0 {
            return Ok(());
        }
        if !bank.in_features.is_multiple_of(128) || !bank.out_features.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "moe fused dims {}x{} must be multiples of 128",
                bank.in_features, bank.out_features
            )));
        }
        let k_mode = bank.uniform_k_bpw.unwrap_or(0) as i32;
        let cb_mode = bank.uniform_cb.map_or(-1, |c| c.as_i32());
        let pipe = self.pipes.pipe(
            "exl3_moe_fused_decode",
            None,
            def_moe_fused_decode,
            &[
                ("K_MODE", TemplateValue::Int(k_mode)),
                ("CB_MODE", TemplateValue::Int(cb_mode)),
                ("TOP_K", TemplateValue::Int(top_k as i32)),
                ("X_PER_SLOT", TemplateValue::Int(i32::from(x_per_slot))),
                ("InT", TemplateValue::Type(x.elem)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (x.elem, false),
                (Elem::U32, false),
                (Elem::F16, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        let n_blk = bank.out_features / 128;
        let group_w = 256u32;
        self.pipes.launch(
            batch,
            "exl3_moe_fused_decode",
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(&bank.trellis_bank),
                Arg::Buf(&bank.suh_bank),
                Arg::Buf(&bank.svh_bank),
                Arg::Buf(&bank.expert_meta),
                Arg::Buf(active_experts),
                Arg::scalar_i32(bank.in_features as i32),
                Arg::scalar_i32(bank.out_features as i32),
            ],
            &[out],
            [n_blk * group_w, total_slots, 1],
            [group_w, 1, 1],
        )?;
        Ok(())
    }

    /// Runs routed `gate` and `up` expert banks in ONE Metal dispatch (`rows <= 16`) with
    /// doubled threadgroup count (`grid.z = 2`), falling back for `rows > 16`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_moe_gate_up_proj(
        &self,
        batch: &mut B::Batch,
        gate: &Exl3ExpertProjBank<B>,
        up: &Exl3ExpertProjBank<B>,
        x: &View<B>,
        active_experts: &View<B>,
        rows: u32,
        top_k: u32,
        g_out: &View<B>,
        u_out: &View<B>,
    ) -> Result<()> {
        let total_slots = rows * top_k;
        if total_slots == 0 {
            return Ok(());
        }
        if rows <= 16
            && gate.in_features == up.in_features
            && gate.out_features == up.out_features
            && gate.in_features.is_multiple_of(128)
            && gate.out_features.is_multiple_of(128)
            && g_out.elem == u_out.elem
        {
            let g_k_mode = gate.uniform_k_bpw.unwrap_or(0) as i32;
            let g_cb_mode = gate.uniform_cb.map_or(-1, |c| c.as_i32());
            let u_k_mode = up.uniform_k_bpw.unwrap_or(0) as i32;
            let u_cb_mode = up.uniform_cb.map_or(-1, |c| c.as_i32());
            let pipe = self.pipes.pipe(
                "exl3_moe_fused_gate_up_decode",
                None,
                def_moe_fused_gate_up,
                &[
                    ("G_K_MODE", TemplateValue::Int(g_k_mode)),
                    ("G_CB_MODE", TemplateValue::Int(g_cb_mode)),
                    ("U_K_MODE", TemplateValue::Int(u_k_mode)),
                    ("U_CB_MODE", TemplateValue::Int(u_cb_mode)),
                    ("TOP_K", TemplateValue::Int(top_k as i32)),
                    ("InT", TemplateValue::Type(x.elem)),
                    ("OutT", TemplateValue::Type(g_out.elem)),
                ],
                &[
                    (x.elem, false),
                    (Elem::U32, false),
                    (Elem::F16, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::F16, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                ],
                &[g_out.elem, u_out.elem],
            )?;
            let n_blk = gate.out_features / 128;
            let group_w = 256u32;
            self.pipes.launch(
                batch,
                "exl3_moe_fused_gate_up_decode",
                &pipe,
                &[
                    Arg::Buf(x),
                    Arg::Buf(&gate.trellis_bank),
                    Arg::Buf(&gate.suh_bank),
                    Arg::Buf(&gate.svh_bank),
                    Arg::Buf(&gate.expert_meta),
                    Arg::Buf(&up.trellis_bank),
                    Arg::Buf(&up.suh_bank),
                    Arg::Buf(&up.svh_bank),
                    Arg::Buf(&up.expert_meta),
                    Arg::Buf(active_experts),
                    Arg::scalar_i32(gate.in_features as i32),
                    Arg::scalar_i32(gate.out_features as i32),
                ],
                &[g_out, u_out],
                [n_blk * group_w, total_slots, 2],
                [group_w, 1, 1],
            )?;
            return Ok(());
        }
        self.forward_moe_proj(batch, gate, x, active_experts, rows, top_k, false, g_out)?;
        self.forward_moe_proj(batch, up, x, active_experts, rows, top_k, false, u_out)?;
        Ok(())
    }

    /// High-level dense EXL3/EXLR8 forward pass:
    /// - `rows <= 16`: 1-dispatch fused decode kernel (`exl3_dense_fused_decode`, zero scratch,
    ///   strict `0-ULP` row invariance `M=1..=16`).
    /// - `rows > 16`: `Decode-Once + Metal 4 NAX 32x128 fused` on `HwClass::Nax` (or chunked Split-K on `Simd`).
    pub fn forward_dense(
        &self,
        batch: &mut B::Batch,
        lin: &Exl3DenseLinear<B>,
        x: &View<B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        self.forward_dense_with_scratch(batch, lin, x, rows, out, None, None)
    }

    /// Dense EXL3/EXLR8 forward pass allowing the caller to supply reusable `LayerArena` scratch
    /// views (`x_rot_f16 [rows, in_features]`, `w_t [out_features, in_features]`) for `rows > 16`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dense_with_scratch(
        &self,
        batch: &mut B::Batch,
        lin: &Exl3DenseLinear<B>,
        x: &View<B>,
        rows: u32,
        out: &View<B>,
        x_rot_f16: Option<&View<B>>,
        w_t: Option<&View<B>>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows <= 16
            && lin.in_features.is_multiple_of(128)
            && lin.out_features.is_multiple_of(128)
            && lin.out_features >= 4096
        {
            return self.dense_fused_decode(
                batch,
                x,
                &lin.trellis,
                &lin.suh,
                &lin.svh,
                lin.in_features,
                lin.out_features,
                rows,
                lin.k_bpw,
                lin.codebook,
                out,
            );
        }
        if rows > 16 && self.hw_class == HwClass::Nax {
            let owned_x_rot;
            let x_rot = match x_rot_f16 {
                Some(v) => v,
                None => {
                    owned_x_rot = self.lease_scratch(
                        batch,
                        Elem::F16,
                        u64::from(rows) * u64::from(lin.in_features),
                    )?;
                    &owned_x_rot
                }
            };
            let w_elem = if lin.codebook.is_e4m3() {
                Elem::U8
            } else {
                Elem::F16
            };
            let owned_w_t;
            let w_t_view = match w_t {
                Some(v) => v,
                None => {
                    owned_w_t = self.lease_scratch(
                        batch,
                        w_elem,
                        u64::from(lin.out_features) * u64::from(lin.in_features),
                    )?;
                    &owned_w_t
                }
            };
            self.h128_in(batch, x, &lin.suh, rows, lin.in_features, x_rot)?;
            self.unpack_tiles(
                batch,
                &lin.trellis,
                lin.in_features,
                lin.out_features,
                lin.k_bpw,
                lin.codebook,
                w_t_view,
            )?;
            self.prefill_nax(
                batch,
                x_rot,
                w_t_view,
                &lin.svh,
                rows,
                lin.out_features,
                lin.in_features,
                32,
                128,
                true,
                out,
            )?;
            return Ok(());
        }

        let k_splits = choose_dense_k_splits(lin.in_features, lin.codebook);
        let mut r0 = 0u32;
        while r0 < rows {
            let c_rows = (rows - r0).min(8);
            let x_slice = x.slice(
                u64::from(r0) * u64::from(lin.in_features),
                u64::from(c_rows) * u64::from(lin.in_features),
            );
            let out_slice = out.slice(
                u64::from(r0) * u64::from(lin.out_features),
                u64::from(c_rows) * u64::from(lin.out_features),
            );
            let x_rot = self.lease_scratch(
                batch,
                Elem::F32,
                u64::from(c_rows) * u64::from(lin.in_features),
            )?;
            let part = self.lease_scratch(
                batch,
                Elem::F32,
                u64::from(k_splits) * u64::from(c_rows) * u64::from(lin.out_features),
            )?;
            self.h128_in_f32(
                batch,
                &x_slice,
                &lin.suh,
                &self.dummy_u32,
                &self.dummy_u32,
                lin.in_features,
                c_rows,
                1,
                false,
                false,
                &x_rot,
            )?;
            self.gemv_split(
                batch,
                &x_rot,
                &lin.trellis,
                lin.in_features,
                lin.out_features,
                c_rows,
                lin.k_bpw,
                lin.codebook,
                k_splits,
                &part,
            )?;
            self.reduce_h128_out(
                batch,
                &part,
                &lin.svh,
                &self.dummy_u32,
                &self.dummy_u32,
                c_rows,
                lin.out_features,
                k_splits,
                false,
                &out_slice,
            )?;
            r0 += c_rows;
        }
        Ok(())
    }

    /// High-level routed MoE projection forward (`rows <= 16` decode or fallback).
    /// `x_per_slot = false` (`gate`/`up`): `x` has shape `[rows, in_features]`.
    /// `x_per_slot = true` (`down`): `x` has shape `[rows * top_k, in_features]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_moe_proj(
        &self,
        batch: &mut B::Batch,
        bank: &Exl3ExpertProjBank<B>,
        x: &View<B>,
        active_experts: &View<B>,
        rows: u32,
        top_k: u32,
        x_per_slot: bool,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 || top_k == 0 {
            return Ok(());
        }
        if rows <= 16
            && bank.in_features.is_multiple_of(128)
            && bank.out_features.is_multiple_of(128)
        {
            return self.moe_fused_decode(
                batch,
                bank,
                x,
                active_experts,
                rows,
                top_k,
                x_per_slot,
                out,
            );
        }
        let k_splits = choose_moe_prefill_k_splits(rows, bank.in_features);
        let mut r0 = 0u32;
        while r0 < rows {
            let c_rows = (rows - r0).min(8);
            let slots = c_rows * top_k;
            let x_slice = if x_per_slot {
                x.slice(
                    u64::from(r0 * top_k) * u64::from(bank.in_features),
                    u64::from(slots) * u64::from(bank.in_features),
                )
            } else {
                x.slice(
                    u64::from(r0) * u64::from(bank.in_features),
                    u64::from(c_rows) * u64::from(bank.in_features),
                )
            };
            let act_slice = active_experts.slice(u64::from(r0 * top_k), u64::from(slots));
            let out_slice = out.slice(
                u64::from(r0 * top_k) * u64::from(bank.out_features),
                u64::from(slots) * u64::from(bank.out_features),
            );
            let x_rot = self.lease_scratch(
                batch,
                Elem::F32,
                u64::from(slots) * u64::from(bank.in_features),
            )?;
            let part = self.lease_scratch(
                batch,
                Elem::F32,
                u64::from(k_splits) * u64::from(slots) * u64::from(bank.out_features),
            )?;
            self.h128_in_f32(
                batch,
                &x_slice,
                &bank.suh_bank,
                &bank.expert_meta,
                &act_slice,
                bank.in_features,
                slots,
                top_k,
                true,
                x_per_slot,
                &x_rot,
            )?;
            self.moe_gemv_split(
                batch,
                &x_rot,
                &bank.trellis_bank,
                &bank.expert_meta,
                &act_slice,
                bank.in_features,
                bank.out_features,
                slots,
                k_splits,
                &part,
            )?;
            self.reduce_h128_out(
                batch,
                &part,
                &bank.svh_bank,
                &bank.expert_meta,
                &act_slice,
                slots,
                bank.out_features,
                k_splits,
                true,
                &out_slice,
            )?;
            r0 += c_rows;
        }
        Ok(())
    }

    /// Bucketed MoE prefill projection (0-ULP identical per slot to [`Self::forward_moe_proj`]
    /// at identical `k_splits`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_moe_bucketed(
        &self,
        batch: &mut B::Batch,
        bank: &Exl3ExpertProjBank<B>,
        x: &View<B>,
        active_experts: &View<B>,
        b_exp: &View<B>,
        b_off: &View<B>,
        b_cnt: &View<B>,
        b_slots: &View<B>,
        rows: u32,
        top_k: u32,
        num_buckets: u32,
        x_per_slot: bool,
        out: &View<B>,
    ) -> Result<()> {
        let total_slots = rows * top_k;
        if total_slots == 0 || num_buckets == 0 {
            return Ok(());
        }
        let k_splits = choose_moe_prefill_k_splits(rows, bank.in_features);
        let x_rot = self.lease_scratch(
            batch,
            Elem::F32,
            u64::from(total_slots) * u64::from(bank.in_features),
        )?;
        let part = self.lease_scratch(
            batch,
            Elem::F32,
            u64::from(k_splits) * u64::from(total_slots) * u64::from(bank.out_features),
        )?;
        self.forward_moe_bucketed_with_scratch(
            batch,
            bank,
            x,
            active_experts,
            b_exp,
            b_off,
            b_cnt,
            b_slots,
            rows,
            top_k,
            num_buckets,
            x_per_slot,
            k_splits,
            &x_rot,
            &part,
            out,
        )
    }

    /// Bucketed MoE prefill projection using caller-provided reusable scratch views (`x_rot` and `part`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_moe_bucketed_with_scratch(
        &self,
        batch: &mut B::Batch,
        bank: &Exl3ExpertProjBank<B>,
        x: &View<B>,
        active_experts: &View<B>,
        b_exp: &View<B>,
        b_off: &View<B>,
        b_cnt: &View<B>,
        b_slots: &View<B>,
        rows: u32,
        top_k: u32,
        num_buckets: u32,
        x_per_slot: bool,
        k_splits: u32,
        x_rot: &View<B>,
        part: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        let total_slots = rows * top_k;
        if total_slots == 0 || num_buckets == 0 {
            return Ok(());
        }
        let k_mode = bank.uniform_k_bpw.unwrap_or(0);
        let cb_mode = bank.uniform_cb.map_or(-1, |c| c.as_i32());
        self.h128_in_f32(
            batch,
            x,
            &bank.suh_bank,
            &bank.expert_meta,
            active_experts,
            bank.in_features,
            total_slots,
            top_k,
            true,
            x_per_slot,
            x_rot,
        )?;
        self.moe_bucket_gemm(
            batch,
            x_rot,
            &bank.trellis_bank,
            &bank.expert_meta,
            b_exp,
            b_off,
            b_cnt,
            b_slots,
            bank.in_features,
            bank.out_features,
            total_slots,
            num_buckets,
            k_splits,
            k_mode,
            cb_mode,
            part,
        )?;
        self.reduce_h128_out(
            batch,
            part,
            &bank.svh_bank,
            &bank.expert_meta,
            active_experts,
            total_slots,
            bank.out_features,
            k_splits,
            true,
            out,
        )?;
        Ok(())
    }

    /// Metal 4 NAX double-buffered threadgroup bucketed MoE prefill projection using a caller
    /// scratch buffer `x_sorted_f16` (`Elem::F16`, `rows * top_k * bank.in_features`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_moe_bucketed_nax_with_scratch(
        &self,
        batch: &mut B::Batch,
        bank: &Exl3ExpertProjBank<B>,
        x: &View<B>,
        active_experts: &View<B>,
        b_exp: &View<B>,
        b_off: &View<B>,
        b_cnt: &View<B>,
        b_slots: &View<B>,
        rows: u32,
        top_k: u32,
        num_buckets: u32,
        x_per_slot: bool,
        x_sorted_f16: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        let total_slots = rows * top_k;
        if total_slots == 0 || num_buckets == 0 {
            return Ok(());
        }
        if !bank.in_features.is_multiple_of(128) || !bank.out_features.is_multiple_of(128) {
            return Err(Exl3KernelError::Shape(format!(
                "moe nax dims {}x{} must be multiples of 128",
                bank.in_features, bank.out_features
            )));
        }
        let gather_pipe = self.pipes.pipe(
            "exl3_moe_gather_h128_f16",
            None,
            def_moe_gather_h128_f16,
            &[
                ("TOP_K", TemplateValue::Int(top_k as i32)),
                ("X_PER_SLOT", TemplateValue::Int(i32::from(x_per_slot))),
                ("InT", TemplateValue::Type(x.elem)),
            ],
            &[
                (x.elem, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
            ],
            &[Elem::F16],
        )?;
        let k_blocks = bank.in_features / 128;
        let gx_gather = k_blocks.div_ceil(4) * 128;
        self.pipes.launch(
            batch,
            "exl3_moe_gather_h128_f16",
            &gather_pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(&bank.suh_bank),
                Arg::Buf(&bank.expert_meta),
                Arg::Buf(active_experts),
                Arg::Buf(b_slots),
                Arg::scalar_i32(bank.in_features as i32),
            ],
            &[x_sorted_f16],
            [gx_gather, total_slots, 1],
            [128, 1, 1],
        )?;

        let k_mode = bank.uniform_k_bpw.unwrap_or(0) as i32;
        let cb_mode = bank.uniform_cb.map_or(-1, |c| c.as_i32());
        let nax_pipe = self.pipes.pipe(
            "exl3_moe_bucket_nax",
            None,
            def_moe_bucket_nax,
            &[
                ("K_MODE", TemplateValue::Int(k_mode)),
                ("CB_MODE", TemplateValue::Int(cb_mode)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        let n_blk = bank.out_features / 128;
        self.pipes.launch(
            batch,
            "exl3_moe_bucket_nax",
            &nax_pipe,
            &[
                Arg::Buf(x_sorted_f16),
                Arg::Buf(&bank.trellis_bank),
                Arg::Buf(&bank.svh_bank),
                Arg::Buf(&bank.expert_meta),
                Arg::Buf(b_exp),
                Arg::Buf(b_off),
                Arg::Buf(b_cnt),
                Arg::Buf(b_slots),
                Arg::scalar_i32(bank.in_features as i32),
                Arg::scalar_i32(bank.out_features as i32),
            ],
            &[out],
            [n_blk * 128, num_buckets, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }
}
