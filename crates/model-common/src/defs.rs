//! Shared model kernel definitions (`K`, `grid`, `ty`, `int`) and the router kernel families
//! (`common_router_*`). Every model kernel takes its float types as template parameters,
//! `T`, `InT`, `OutT`, `WT`, rendered into the source at compile time so the oracle tests can run
//! it in FP32.

use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, TemplateValue, View};

use crate::error::Result;
use crate::linear::Cx;
/// One kernel family: name, header and body text, argument names.
pub struct K {
    pub name: &'static str,
    pub header: &'static str,
    pub body: &'static str,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
}

impl K {
    pub fn def(&self) -> KernelDef {
        KernelDef {
            name: self.name,
            lang: Lang::Msl,
            header: self.header.to_string(),
            body: self.body.to_string(),
            inputs: self.inputs.to_vec(),
            outputs: self.outputs.to_vec(),
        }
    }

    pub fn pipe<B: Backend>(
        &self,
        cx: &Cx<B>,
        templates: &[(&'static str, TemplateValue)],
        ins: &[(Elem, bool)],
        outs: &[Elem],
    ) -> Result<B::Pipeline> {
        Ok(cx
            .mk
            .pipe(self.name, None, || self.def(), templates, ins, outs)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch<B: Backend>(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        p: &B::Pipeline,
        inputs: &[Arg<'_, B>],
        outputs: &[&View<B>],
        grid: [u32; 3],
        group: [u32; 3],
    ) -> Result<()> {
        Ok(cx
            .mk
            .launch(batch, self.name, p, inputs, outputs, grid, group)?)
    }
}

/// A launch's thread count (or a kernel's 32-bit index range) as `u32`, refused by name when zero or past `u32::MAX`
/// (the carried kernels index with 32-bit `uint`s; a larger call must be cut by the caller).
pub fn grid(what: &str, n: u64) -> Result<u32> {
    if n == 0 || n > u64::from(u32::MAX) {
        return Err(crate::error::ModelError::Shape(format!(
            "{what}: {n} elements pass a 32-bit launch"
        )));
    }
    Ok(n as u32)
}

pub fn ty(e: Elem) -> TemplateValue {
    TemplateValue::Type(e)
}

pub fn int(v: u32) -> TemplateValue {
    TemplateValue::Int(v as i32)
}

// ---- router ----

const MPP_HDR: &str = "\
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
using namespace mpp::tensor_ops;\n\
#pragma clang fp contract(off)\n";

/// The router's FP32 logits, sigmoid scores and biased selection scores (`msl/router_logits.metal`).
pub const ROUTER_LOGITS: K = K {
    name: "common_router_logits",
    header: "",
    body: include_str!("../msl/router_logits.metal"),
    inputs: &["w", "x", "bias", "rows"],
    outputs: &["scores", "sel"],
};
/// Vectorized split of router input into 2 half planes (`msl/router_split_half.metal`).
pub const ROUTER_SPLIT_HALF: K = K {
    name: "common_router_split_half",
    header: "#pragma clang fp contract(off)\n",
    body: include_str!("../msl/router_split_half.metal"),
    inputs: &["x", "len"],
    outputs: &["planes"],
};
/// Prefill NAX router logits + sigmoid + bias (`msl/router_logits_nax.metal`).
pub const ROUTER_LOGITS_NAX: K = K {
    name: "common_router_logits_nax",
    header: MPP_HDR,
    body: include_str!("../msl/router_logits_nax.metal"),
    inputs: &["w", "planes", "bias", "rows"],
    outputs: &["scores", "sel"],
};
/// Fused prefill NAX router logits + sigmoid + bias + top-k + weights for `E <= 128, TOP <= 16`
/// (`msl/router_prefill_fused_nax.metal`).
pub const ROUTER_PREFILL_FUSED_NAX: K = K {
    name: "common_router_prefill_fused_nax",
    header: MPP_HDR,
    body: include_str!("../msl/router_prefill_fused_nax.metal"),
    inputs: &["w", "planes", "bias", "rows", "factor", "eps"],
    outputs: &["scores", "sel", "ids", "weights"],
};
/// The router's weights from the chosen experts' scores, with the denominator epsilon (`msl/router_weights.metal`).
pub const ROUTER_WEIGHTS: K = K {
    name: "common_router_weights",
    header: "",
    body: include_str!("../msl/router_weights.metal"),
    inputs: &["scores", "ids", "factor", "rows", "eps"],
    outputs: &["weights"],
};
/// Fused top-k selection + normalised sigmoid weights for `E <= 256, TOP <= 16` (`msl/router_topk_weights.metal`).
pub const ROUTER_TOPK_WEIGHTS: K = K {
    name: "common_router_topk_weights",
    header: "",
    body: include_str!("../msl/router_topk_weights.metal"),
    inputs: &["sel", "scores", "factor", "eps"],
    outputs: &["ids", "weights"],
};
/// Fused top-k selection + weights + HR-NAX decode expert bucket planner (`2 <= rows <= 16, E <= 256, TOP <= 16`).
pub const ROUTER_TOPK_BUCKET: K = K {
    name: "common_router_topk_bucket",
    header: "",
    body: include_str!("../msl/router_topk_bucket.metal"),
    inputs: &["sel", "scores", "rows", "factor", "eps"],
    outputs: &["ids", "weights", "b_exp", "b_cnt", "b_rows", "b_slots"],
};
