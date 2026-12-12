//! One full Qwen4 GPU transformer layer: optional PLE + pre-attn HC + (DeltaNet | QSA) +
//! pre-MLP HC + Sparse MoE + shared expert.

use std::sync::Arc;

use gpu_rt::{Backend, View};
use safetensors_mmap::Pack;

use crate::bill::PleMode;
use crate::config::{LayerType, TextConfig};
use crate::deltanet::{DeltaNetBatchSlot, DeltaNetGpuState, DeltaNetGpuWeights};
use crate::error::Result;
use crate::gpu::Kit;
use crate::gpu_weights::GpuPackLoader;
use crate::hc::HcGpuWeights;
use crate::moe::MoeGpuWeights;
use crate::ple::{PleBatchSlot, PleGpuLayer, PleGpuState};
use crate::qsa::{QsaBatchSlot, QsaGpuState, QsaGpuWeights};
use crate::state::{DeltaNetReplay, PleReplay, QsaIndexerReplay};
use crate::taps::{Qwen4TapMode, TapCapture};
use crate::tentative::GpuTreeCtx;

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

    /// Executes one full Qwen4 layer on the ping-pong residual stream `h_bufs[*h_cur]`, optionally
    /// consuming and producing a deferred residual writeback `pending_resid = (block_out, inj_raw)`
    /// fused into the next Hyper-Connection block's `QWEN4_HC_DECODE2_ND` pass (and optionally
    /// capturing read-only DFlash2 taps without modifying any target tensor).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h_bufs: &[View<B>; 2],
        h_cur: &mut usize,
        pending_resid: &mut Option<(View<B>, View<B>)>,
        ple_emb: Option<&View<B>>,
        ple_state: Option<&PleGpuState<B>>,
        dn_state: Option<&DeltaNetGpuState<B>>,
        qsa_state: Option<&mut QsaGpuState<B>>,
        ple_replay: Option<&PleReplay<B>>,
        dn_replay: Option<&DeltaNetReplay<B>>,
        qsa_replay: Option<&QsaIndexerReplay<B>>,
        layer_idx: usize,
        rows: u32,
        pos0: u32,
        rope_pos0: u32,
        pos3d_gpu: Option<&View<B>>,
        pos3d_host: Option<&[[u32; 3]]>,
        tap_capture: Option<&TapCapture<'_, B>>,
        can_defer_post_mlp: bool,
        mlp_persist_buf: Option<&View<B>>,
        x_mlp_persist_buf: Option<&View<B>>,
        tree: Option<&GpuTreeCtx<'_, B>>,
    ) -> Result<()> {
        // 1. Optional PLE layer (executed before attn_hyper_connection): flush any pending
        //    residual writeback from the previous layer before PLE reads/updates `H`.
        if let (Some(ple_w), Some(ple_e), Some(ple_st)) = (&self.ple, ple_emb, ple_state) {
            if let Some((prev_out, prev_inj)) = pending_resid.take() {
                self.attn_hc
                    .writeback(kit, batch, &h_bufs[*h_cur], &prev_out, &prev_inj, rows)?;
            }
            if let Some(tr) = tree {
                ple_w.forward_gpu_tree(
                    kit,
                    batch,
                    ple_st,
                    ple_e,
                    &h_bufs[*h_cur],
                    rows,
                    &tr.depths,
                    &tr.anc,
                    ple_replay,
                )?;
            } else {
                ple_w.forward_gpu(kit, batch, ple_st, ple_e, &h_bufs[*h_cur], rows, ple_replay)?;
            }
        }

        // 2. Pre-attention Hyper-Connection (fusing any deferred writeback from layer `i-1`) ->
        //    (DeltaNet | QSA) -> deferred or immediate residual writeback.
        let (x_attn, inj_attn, swapped_a) = {
            let prev_ref = pending_resid.as_ref().map(|(o, i)| (o, i));
            self.attn_hc.pre_block_fused(
                kit,
                batch,
                &h_bufs[*h_cur],
                &h_bufs[1 - *h_cur],
                prev_ref,
                rows,
            )?
        };
        *pending_resid = None;
        if swapped_a {
            *h_cur ^= 1;
        }
        if let Some(cap) = tap_capture
            && cap.mode == Qwen4TapMode::NextAttnHcMixed
            && layer_idx > 0
        {
            let prev_layer = (layer_idx - 1) as u32;
            for (slot, &tid) in cap.tap_ids.iter().enumerate() {
                if tid == prev_layer {
                    cap.record_hidden(
                        kit,
                        batch,
                        &x_attn,
                        rows,
                        self.attn_hc.hidden_size,
                        slot as u32,
                    )?;
                }
            }
        }
        let attn_out = match &self.attn {
            AttnGpuLayer::DeltaNet(dn) => {
                let st = dn_state.expect("deltanet state");
                if let Some(tr) = tree {
                    dn.forward_tree(
                        kit,
                        batch,
                        st,
                        &x_attn,
                        rows,
                        &tr.parents,
                        &tr.depths,
                        &tr.anc,
                        &tr.fork_slot,
                        tr.num_forks,
                        dn_replay,
                    )?
                } else {
                    dn.forward(kit, batch, st, &x_attn, rows, dn_replay)?
                }
            }
            AttnGpuLayer::Qsa(qsa) => {
                let st = qsa_state.expect("qsa state");
                if let Some(tr) = tree {
                    qsa.forward_tree(
                        kit,
                        batch,
                        st,
                        &x_attn,
                        rows,
                        tr.max_depth,
                        pos0,
                        rope_pos0,
                        &tr.depths,
                        &tr.anc,
                        &tr.tree_lens,
                        qsa_replay,
                    )?
                } else {
                    qsa.forward(
                        kit, batch, st, &x_attn, rows, pos0, rope_pos0, pos3d_gpu, pos3d_host,
                        qsa_replay,
                    )?
                }
            }
        };
        let inj_attn_v = inj_attn.expect("attn inj");
        if self.mlp_hc.can_fuse_decode2(rows)
            || self
                .mlp_hc
                .can_fuse_prefill_nax(kit, rows, h_bufs[*h_cur].elem)
        {
            *pending_resid = Some((attn_out, inj_attn_v));
        } else {
            self.attn_hc
                .writeback(kit, batch, &h_bufs[*h_cur], &attn_out, &inj_attn_v, rows)?;
        }

        // 3. Pre-MLP Hyper-Connection (fusing attn residual writeback!) -> Sparse MoE + shared.
        let mid_layer_arena_reset = rows > 64
            && x_mlp_persist_buf.is_some()
            && self
                .mlp_hc
                .can_fuse_prefill_nax(kit, rows, h_bufs[*h_cur].elem);
        let (x_mlp, inj_mlp, swapped_m) = {
            let prev_ref = pending_resid.as_ref().map(|(o, i)| (o, i));
            self.mlp_hc.pre_block_fused_into(
                kit,
                batch,
                &h_bufs[*h_cur],
                &h_bufs[1 - *h_cur],
                prev_ref,
                rows,
                if mid_layer_arena_reset {
                    x_mlp_persist_buf
                } else {
                    None
                },
            )?
        };
        *pending_resid = None;
        if swapped_m {
            *h_cur ^= 1;
        }
        if mid_layer_arena_reset {
            // All `attn_hc + attn + mlp_hc` intermediates are dead now (`x_mlp` lives in
            // `x_mlp_persist_buf` and `inj_mlp` in `ops.scratch`), so reclaim the whole
            // `LayerArena` slab for MoE!
            kit.reset_layer_arena();
        }
        let mlp_out = self.moe.forward_with_persist_buf(
            kit,
            batch,
            &x_mlp,
            rows,
            rows <= 16 || can_defer_post_mlp,
            mlp_persist_buf,
        )?;
        let inj_mlp_v = inj_mlp.expect("mlp inj");

        // 4. Post-layer Hyper-Connection tap extraction (read-only on `h`).
        let needs_post_tap = tap_capture.is_some_and(|cap| {
            matches!(
                cap.mode,
                Qwen4TapMode::PostLayerStreamMean | Qwen4TapMode::PostLayerStream0
            ) && cap.tap_ids.contains(&(layer_idx as u32))
        });
        if !needs_post_tap && can_defer_post_mlp {
            *pending_resid = Some((mlp_out, inj_mlp_v));
        } else {
            self.mlp_hc
                .writeback(kit, batch, &h_bufs[*h_cur], &mlp_out, &inj_mlp_v, rows)?;
            if needs_post_tap && let Some(cap) = tap_capture {
                let cur_layer = layer_idx as u32;
                for (slot, &tid) in cap.tap_ids.iter().enumerate() {
                    if tid == cur_layer {
                        cap.record_hc_state(
                            kit,
                            batch,
                            &h_bufs[*h_cur],
                            rows,
                            self.mlp_hc.hc_count,
                            self.mlp_hc.hidden_size,
                            slot as u32,
                        )?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Executes one full Qwen4 layer across multiple independent slots concatenated along the row
    /// axis (`total_rows = sum_b rows_b`), sharing ONE GPU weight read across all dense/HC/MoE
    /// projections while updating each slot's PLE, DeltaNet, QSA, and tap buffers independently.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        h_bufs: &[View<B>; 2],
        h_cur: &mut usize,
        pending_resid: &mut Option<(View<B>, View<B>)>,
        ple_emb: Option<&View<B>>,
        ple_slots: &[PleBatchSlot<'_, B>],
        dn_slots: &[DeltaNetBatchSlot<'_, B>],
        qsa_slots: &mut [QsaBatchSlot<'_, B>],
        tap_slots: &[(u32, u32, Option<&TapCapture<'_, B>>)],
        layer_idx: usize,
        total_rows: u32,
        can_defer_post_mlp: bool,
    ) -> Result<()> {
        // 1. Optional PLE layer (executed before attn_hyper_connection): flush deferred writeback.
        if let (Some(ple_w), Some(ple_e)) = (&self.ple, ple_emb) {
            if let Some((prev_out, prev_inj)) = pending_resid.take() {
                self.attn_hc.writeback(
                    kit,
                    batch,
                    &h_bufs[*h_cur],
                    &prev_out,
                    &prev_inj,
                    total_rows,
                )?;
            }
            ple_w.forward_gpu_batch(kit, batch, ple_slots, ple_e, &h_bufs[*h_cur], total_rows)?;
        }

        // 2. Pre-attention Hyper-Connection -> (DeltaNet | QSA) across all `total_rows`.
        let (x_attn, inj_attn, swapped_a) = {
            let prev_ref = pending_resid.as_ref().map(|(o, i)| (o, i));
            self.attn_hc.pre_block_fused(
                kit,
                batch,
                &h_bufs[*h_cur],
                &h_bufs[1 - *h_cur],
                prev_ref,
                total_rows,
            )?
        };
        *pending_resid = None;
        if swapped_a {
            *h_cur ^= 1;
        }
        if layer_idx > 0 {
            let prev_layer = (layer_idx - 1) as u32;
            for &(row_off, rows, cap_opt) in tap_slots {
                if let Some(cap) = cap_opt
                    && cap.mode == Qwen4TapMode::NextAttnHcMixed
                {
                    for (slot, &tid) in cap.tap_ids.iter().enumerate() {
                        if tid == prev_layer {
                            cap.record_hidden_range(
                                kit,
                                batch,
                                &x_attn,
                                row_off,
                                rows,
                                self.attn_hc.hidden_size,
                                slot as u32,
                            )?;
                        }
                    }
                }
            }
        }
        let attn_out = match &self.attn {
            AttnGpuLayer::DeltaNet(dn) => {
                dn.forward_batch(kit, batch, dn_slots, &x_attn, total_rows)?
            }
            AttnGpuLayer::Qsa(qsa) => {
                qsa.forward_batch(kit, batch, qsa_slots, &x_attn, total_rows)?
            }
        };
        let inj_attn_v = inj_attn.expect("attn inj");
        if self.mlp_hc.can_fuse_decode2(total_rows)
            || self
                .mlp_hc
                .can_fuse_prefill_nax(kit, total_rows, h_bufs[*h_cur].elem)
        {
            *pending_resid = Some((attn_out, inj_attn_v));
        } else {
            self.attn_hc.writeback(
                kit,
                batch,
                &h_bufs[*h_cur],
                &attn_out,
                &inj_attn_v,
                total_rows,
            )?;
        }

        // 3. Pre-MLP Hyper-Connection -> Sparse MoE + shared across all `total_rows`.
        let (x_mlp, inj_mlp, swapped_m) = {
            let prev_ref = pending_resid.as_ref().map(|(o, i)| (o, i));
            self.mlp_hc.pre_block_fused(
                kit,
                batch,
                &h_bufs[*h_cur],
                &h_bufs[1 - *h_cur],
                prev_ref,
                total_rows,
            )?
        };
        *pending_resid = None;
        if swapped_m {
            *h_cur ^= 1;
        }
        let mlp_out = self.moe.forward_with_persist(
            kit,
            batch,
            &x_mlp,
            total_rows,
            total_rows <= 16 || can_defer_post_mlp,
        )?;
        let inj_mlp_v = inj_mlp.expect("mlp inj");

        // 4. Post-layer Hyper-Connection tap extraction or deferred writeback.
        let cur_layer = layer_idx as u32;
        let needs_post_tap = tap_slots.iter().any(|&(_, _, cap_opt)| {
            cap_opt.is_some_and(|cap| {
                matches!(
                    cap.mode,
                    Qwen4TapMode::PostLayerStreamMean | Qwen4TapMode::PostLayerStream0
                ) && cap.tap_ids.contains(&cur_layer)
            })
        });
        if !needs_post_tap && can_defer_post_mlp {
            *pending_resid = Some((mlp_out, inj_mlp_v));
        } else {
            self.mlp_hc.writeback(
                kit,
                batch,
                &h_bufs[*h_cur],
                &mlp_out,
                &inj_mlp_v,
                total_rows,
            )?;
            if needs_post_tap {
                for &(row_off, rows, cap_opt) in tap_slots {
                    if let Some(cap) = cap_opt
                        && matches!(
                            cap.mode,
                            Qwen4TapMode::PostLayerStreamMean | Qwen4TapMode::PostLayerStream0
                        )
                    {
                        for (slot, &tid) in cap.tap_ids.iter().enumerate() {
                            if tid == cur_layer {
                                cap.record_hc_state_range(
                                    kit,
                                    batch,
                                    &h_bufs[*h_cur],
                                    row_off,
                                    rows,
                                    self.mlp_hc.hc_count,
                                    self.mlp_hc.hidden_size,
                                    slot as u32,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }
}
