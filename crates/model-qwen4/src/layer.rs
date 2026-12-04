//! One full Qwen4 GPU transformer layer: optional PLE + pre-attn HC + (DeltaNet | QSA) +
//! pre-MLP HC + Sparse MoE + shared expert.

use std::sync::Arc;

use gpu_rt::{Backend, View};
use safetensors_mmap::Pack;

use crate::bill::PleMode;
use crate::config::{LayerType, TextConfig};
use crate::deltanet::{DeltaNetGpuState, DeltaNetGpuWeights};
use crate::error::Result;
use crate::gpu::Kit;
use crate::gpu_weights::GpuPackLoader;
use crate::hc::HcGpuWeights;
use crate::moe::MoeGpuWeights;
use crate::ple::{PleGpuLayer, PleGpuState};
use crate::qsa::{QsaGpuState, QsaGpuWeights};

/// Per-layer GPU attention block.
pub(crate) enum AttnGpuLayer<B: Backend> {
    DeltaNet(DeltaNetGpuWeights<B>),
    Qsa(QsaGpuWeights<B>),
}

/// Complete GPU weights for one Qwen4 transformer layer.
pub(crate) struct Qwen4Layer<B: Backend> {
    pub ple: Option<PleGpuLayer<B>>,
    pub attn_hc: HcGpuWeights<B>,
    pub attn: AttnGpuLayer<B>,
    pub mlp_hc: HcGpuWeights<B>,
    pub moe: MoeGpuWeights<B>,
}

impl<B: Backend> Qwen4Layer<B> {
    pub fn load(
        pack: Arc<Pack>,
        loader: &GpuPackLoader<'_, B>,
        layer_idx: usize,
        tc: &TextConfig,
        ple_mode: PleMode,
    ) -> Result<Self> {
        let ple = match tc.ple_ordinal_at(layer_idx) {
            Some(ord) => Some(PleGpuLayer::load(
                Arc::clone(&pack),
                loader,
                layer_idx,
                ord,
                tc,
                ple_mode,
            )?),
            None => None,
        };
        let base = format!("layers.{layer_idx}");
        let attn_hc =
            HcGpuWeights::load(loader, &format!("{base}.attn_hyper_connection"), tc, true)?;
        let attn = match tc.layer_types[layer_idx] {
            LayerType::LinearAttention => {
                AttnGpuLayer::DeltaNet(DeltaNetGpuWeights::load(loader, layer_idx, tc)?)
            }
            LayerType::FullAttention => {
                AttnGpuLayer::Qsa(QsaGpuWeights::load(loader, layer_idx, tc)?)
            }
        };
        let mlp_hc = HcGpuWeights::load(loader, &format!("{base}.mlp_hyper_connection"), tc, true)?;
        let moe = MoeGpuWeights::load(loader, layer_idx, tc)?;

        Ok(Self {
            ple,
            attn_hc,
            attn,
            mlp_hc,
            moe,
        })
    }

    /// Executes one full Qwen4 layer in place on `h [rows, hc_width]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h: &View<B>,
        ple_emb: Option<&View<B>>,
        ple_state: Option<&PleGpuState<B>>,
        dn_state: Option<&DeltaNetGpuState<B>>,
        qsa_state: Option<&mut QsaGpuState<B>>,
        rows: u32,
        pos0: u32,
    ) -> Result<()> {
        // 1. Optional PLE layer (executed before attn_hyper_connection).
        if let (Some(ple_w), Some(ple_e), Some(ple_st)) = (&self.ple, ple_emb, ple_state) {
            ple_w.forward_gpu(kit, batch, ple_st, ple_e, h, rows)?;
        }

        // 2. Pre-attention Hyper-Connection -> (DeltaNet | QSA) -> residual writeback.
        let (x_attn, inj_attn) = self.attn_hc.pre_block(kit, batch, h, rows)?;
        let attn_out = match &self.attn {
            AttnGpuLayer::DeltaNet(dn) => {
                let st = dn_state.expect("deltanet state");
                dn.forward(kit, batch, st, &x_attn, rows)?
            }
            AttnGpuLayer::Qsa(qsa) => {
                let st = qsa_state.expect("qsa state");
                qsa.forward(kit, batch, st, &x_attn, rows, pos0)?
            }
        };
        self.attn_hc.writeback(
            kit,
            batch,
            h,
            &attn_out,
            inj_attn.as_ref().expect("attn inj"),
            rows,
        )?;

        // 3. Pre-MLP Hyper-Connection -> Sparse MoE + shared expert -> residual writeback.
        let (x_mlp, inj_mlp) = self.mlp_hc.pre_block(kit, batch, h, rows)?;
        let mlp_out = self.moe.forward(kit, batch, &x_mlp, rows)?;
        self.mlp_hc.writeback(
            kit,
            batch,
            h,
            &mlp_out,
            inj_mlp.as_ref().expect("mlp inj"),
            rows,
        )?;

        Ok(())
    }
}
