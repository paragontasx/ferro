//! The routed MoE of one layer: the sigmoid router (`model_common::Router`, Inkling 2's
//! `eps = 1e-20` and factor `route_scale`) and the routed experts with soft-capped SwiGLU mid.
//!
//! Real packs use [`Experts::Hrnax`] (stacked `T4` / `T8` `hrnax-v1` banks, with fused decode and
//! sorted prefill kernels) or [`Experts::Native`] (`hrnax-v3`: the release's NVFP4 / MXFP8 expert
//! bytes as stored, read by the Gate N0 kernels on the unrotated F16 input). Plain fixtures use
//! [`Experts::Plain`] (two small reference kernels).

use gpu_rt::{Arg, Backend, Elem, View};
use hrnax_kernels::{
    HrnaxExpertBank, HrnaxRouted, MoeConvSlice, NativeExpertBank, Phase, RotatedInput,
};
use model_common::source::{PLAIN, Proj, WeightSource};
use model_common::{Cx, ModelError, Result, Router, RouterSpec, Routing, Uploader};

use crate::gpu::{K, Kit};

const PMOE_MID: K = K {
    name: "ik_pmoe_mid",
    header: "",
    body: include_str!("../msl/pmoe_mid.metal"),
    inputs: &[
        "x", "ids", "wg", "wu", "count", "inter", "d", "topk", "gcap", "ucap",
    ],
    outputs: &["mid"],
};
const PMOE_DOWN: K = K {
    name: "ik_pmoe_down",
    header: "",
    body: include_str!("../msl/pmoe_down.metal"),
    inputs: &["mid", "ids", "weights", "wd", "count", "inter", "d", "topk"],
    outputs: &["out"],
};

/// Router epsilon: `s / (Σ s + 1e-20) · route_scale`.
pub const ROUTER_EPS: f32 = 1e-20;

/// Default maximum row count using single-TG fused `Router::route_with_buckets`.
/// Overrideable via `FERRO_ROUTER_BUCKET_MAX` clamped to `0..=DECODE_BUCKET_CAP (64)`.
const DEFAULT_ROUTER_BUCKET_MAX: u32 = 32;

fn parse_router_bucket_max(raw: Option<&str>) -> u32 {
    raw.and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.min(hrnax_kernels::DECODE_BUCKET_CAP))
        .unwrap_or(DEFAULT_ROUTER_BUCKET_MAX)
}

pub(crate) fn router_bucket_max_rows() -> u32 {
    static MAX_ROWS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MAX_ROWS.get_or_init(|| {
        parse_router_bucket_max(std::env::var("FERRO_ROUTER_BUCKET_MAX").ok().as_deref())
    })
}

/// Plain experts, every projection stacked in expert order: `gate`, `up` `[E][inter][hidden]`, `down`
/// `[E][hidden][inter]`, any float type.
pub struct PlainExperts<B: Backend> {
    pub gate: View<B>,
    pub up: View<B>,
    pub down: View<B>,
}

/// The routed experts of a layer.
#[allow(clippy::large_enum_variant)]
pub enum Experts<B: Backend> {
    /// Stacked `hrnax-v1` routed experts (`Tier::T4` or `Tier::T8`).
    Hrnax(HrnaxExpertBank<B>),
    /// Native `hrnax-v3` routed experts (the release's NVFP4 or MXFP8 bytes as stored).
    Native(NativeExpertBank<B>),
    /// Plain experts (synthetic fixtures).
    Plain(PlainExperts<B>),
}

pub struct Moe<B: Backend> {
    pub router: Router<B>,
    pub experts: Experts<B>,
    pub hidden: u32,
    pub inter: u32,
    pub top: u32,
    /// Soft caps of the gate and up projections (4.0, 25.0).
    pub gate_cap: f32,
    pub up_cap: f32,
}

/// What [`Moe::load`] needs from the config.
#[derive(Clone, Copy, Debug)]
pub struct MoeSpec {
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub top: u32,
    pub route_scale: f32,
    pub gate_cap: f32,
    pub up_cap: f32,
}

fn expert_base(mlp: &str, e: u32, p: Proj) -> String {
    format!("{mlp}.experts.{e}.{}", p.name())
}

/// Plain experts stacked: `{mlp}.experts.{e}.{proj}.weight`, `[out][in]` each.
fn plain_stack<B: Backend>(
    src: &dyn WeightSource,
    up: &Uploader<B>,
    mlp: &str,
    p: Proj,
    s: &MoeSpec,
) -> Result<View<B>> {
    let (inf, outf) = p.dims(s.hidden, s.inter);
    let mut bytes = Vec::new();
    let mut elem = None;
    for e in 0..s.experts {
        let name = format!("{}.weight", expert_base(mlp, e, p));
        let t = src
            .plain(&name)
            .ok_or_else(|| ModelError::MissingWeight(name.clone()))?;
        let el = Uploader::<B>::check(&name, &t, PLAIN, &[u64::from(outf), u64::from(inf)])?;
        if *elem.get_or_insert(el) != el {
            return Err(ModelError::WeightType {
                name,
                dtype: format!("{:?}", t.dtype),
            });
        }
        bytes.extend_from_slice(&t.bytes);
    }
    up.bytes(elem.expect("at least one expert"), &bytes)
}

impl<B: Backend> Moe<B> {
    /// `{mlp}.gate.{weight,bias}` and the experts of `{mlp}` (native `hrnax-v3` bank, else
    /// `hrnax-v1` bank, else plain).
    pub fn load(
        src: &dyn WeightSource,
        up: &Uploader<B>,
        _cx: &Cx<B>,
        mlp: &str,
        s: &MoeSpec,
    ) -> Result<Self> {
        let router = Router::load(
            src,
            up,
            &RouterSpec {
                weight: format!("{mlp}.gate.weight"),
                bias: format!("{mlp}.gate.bias"),
                experts: s.experts,
                hidden: s.hidden,
                top: s.top,
                factor: s.route_scale,
                norm: true,
                eps: ROUTER_EPS,
            },
        )?;
        let prefix = format!("{mlp}.experts");
        let experts = match up.native_bank_streamed(src, &prefix, s.experts, s.hidden, s.inter) {
            Ok(bank) => Experts::Native(bank),
            Err(ModelError::MissingWeight(_)) => {
                match up.hrnax_bank_streamed(src, &prefix, s.experts, s.hidden, s.inter) {
                    Ok(bank) => Experts::Hrnax(bank),
                    Err(ModelError::MissingWeight(_)) => Experts::Plain(PlainExperts {
                        gate: plain_stack(src, up, mlp, Proj::Gate, s)?,
                        up: plain_stack(src, up, mlp, Proj::Up, s)?,
                        down: plain_stack(src, up, mlp, Proj::Down, s)?,
                    }),
                    Err(e) => return Err(e),
                }
            }
            Err(e) => return Err(e),
        };
        Ok(Moe {
            router,
            experts,
            hidden: s.hidden,
            inter: s.inter,
            top: s.top,
            gate_cap: s.gate_cap,
            up_cap: s.up_cap,
        })
    }

    /// True for `hrnax-v1` stacked routed experts (`T4` or `T8`).
    pub fn is_hrnax(&self) -> bool {
        matches!(self.experts, Experts::Hrnax(_))
    }

    /// True for native `hrnax-v3` routed experts (NVFP4 / MXFP8): the MLP input is the unrotated
    /// normed hidden state (`F16` or `F32`).
    pub fn is_native(&self) -> bool {
        matches!(self.experts, Experts::Native(_))
    }

    /// Borrow the `hrnax-v1` expert bank's shared `gate_up_su` vector when HR-NAX.
    pub fn hrnax_gate_up_su(&self) -> Option<&View<B>> {
        match &self.experts {
            Experts::Hrnax(bank) => Some(&bank.gate_up_su),
            _ => None,
        }
    }

    /// Fused HR-NAX decode routed MoE + static post-MLP `short_conv` + residual add using pre-rotated
    /// `(x_rot, c)` from Stage 4 (eliminates `hfull_only`, `moe_bucket_plan` at M>=2, `moe_reduce`,
    /// `mlp_sconv`, and 2–3 barriers per visit).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hrnax_decode_fused(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        slices: &[MoeConvSlice<'_, B>],
    ) -> Result<Routing<B>> {
        let Experts::Hrnax(bank) = &self.experts else {
            return Err(ModelError::Unsupported {
                name: "moe".into(),
                why: "forward_hrnax_decode_fused requires Experts::Hrnax".into(),
            });
        };
        let (routing, buckets) = if rows <= router_bucket_max_rows() {
            self.router.route_with_buckets(cx, batch, x, rows)?
        } else {
            (self.router.route(cx, batch, x, rows)?, None)
        };
        let hrnax = cx.hrnax()?;
        let bk = buckets.as_ref().map(|b| b.as_hrnax());
        hrnax.routed_decode_fused_conv(
            batch,
            bank,
            rot,
            rows,
            &routing.ids,
            &routing.weights,
            self.top,
            self.gate_cap,
            self.up_cap,
            bk.as_ref(),
            slices,
        )?;
        Ok(routing)
    }

    /// Fused native decode / verify routed MoE (`1..=64` rows) + static post-MLP `short_conv` +
    /// residual: router (with fused bucket planning up to `FERRO_ROUTER_BUCKET_MAX`, default `32`)
    /// on `x` (F32 normed hidden), experts on `x_act` (`F16` or `F32`, typically `&x` itself when
    /// `F32`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_native_decode_fused(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        x_act: &View<B>,
        rows: u32,
        slices: &[MoeConvSlice<'_, B>],
    ) -> Result<Routing<B>> {
        let Experts::Native(bank) = &self.experts else {
            return Err(ModelError::Unsupported {
                name: "moe".into(),
                why: "forward_native_decode_fused requires Experts::Native".into(),
            });
        };
        let (routing, buckets) = if rows <= router_bucket_max_rows() {
            self.router.route_with_buckets(cx, batch, x, rows)?
        } else {
            (self.router.route(cx, batch, x, rows)?, None)
        };
        let bk = buckets.as_ref().map(|b| b.as_hrnax());
        cx.hrnax()?.native_decode_fused_conv(
            batch,
            bank,
            x_act,
            rows,
            &routing.ids,
            &routing.weights,
            self.top,
            self.gate_cap,
            self.up_cap,
            bk.as_ref(),
            slices,
        )?;
        Ok(routing)
    }

    /// Native routed MoE on `x` (F32 normed hidden, the router's input) and `x_act` (`F16` or
    /// `F32`, the experts' input) into `out` `[rows][hidden]`: sorted prefill or chunked decode.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_native(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        x_act: &View<B>,
        rows: u32,
        phase: Phase,
        out: &View<B>,
    ) -> Result<Routing<B>> {
        let Experts::Native(bank) = &self.experts else {
            return Err(ModelError::Unsupported {
                name: "moe".into(),
                why: "forward_native requires Experts::Native".into(),
            });
        };
        let routing = match (&self.experts, phase) {
            (Experts::Plain(_), _) | (_, Phase::Decode) => self.router.route(cx, batch, x, rows)?,
            (_, Phase::Prefill) => self.router.route_prefill(cx, batch, x, rows)?,
        };
        let hrnax = cx.hrnax()?;
        match phase {
            Phase::Decode => hrnax.native_routed_decode(
                batch,
                bank,
                x_act,
                rows,
                &routing.ids,
                &routing.weights,
                self.top,
                self.gate_cap,
                self.up_cap,
                out,
            )?,
            Phase::Prefill => {
                let n = u64::from(rows) * u64::from(self.top);
                let sids = cx.scratch(batch, Elem::U32, n)?;
                let ord = cx.scratch(batch, Elem::I32, n)?;
                cx.ops
                    .sort_slots(batch, &routing.ids, bank.experts, &sids, &ord)?;
                hrnax.native_prefill_sorted(
                    batch,
                    bank,
                    x_act,
                    rows,
                    &routing.ids,
                    &routing.weights,
                    self.top,
                    self.gate_cap,
                    self.up_cap,
                    &sids,
                    &ord,
                    out,
                )?;
            }
        }
        Ok(routing)
    }

    /// HR-NAX prefill routed MoE using pre-rotated `(x_rot, c)` (eliminates `hfull_only`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hrnax_prefill_prerotated(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rot: RotatedInput<'_, B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<Routing<B>> {
        let Experts::Hrnax(bank) = &self.experts else {
            return Err(ModelError::Unsupported {
                name: "moe".into(),
                why: "forward_hrnax_prefill_prerotated requires Experts::Hrnax".into(),
            });
        };
        let routing = self.router.route_prefill(cx, batch, x, rows)?;
        let hrnax = cx.hrnax()?;
        let n = u64::from(rows) * u64::from(self.top);
        let sids = cx.scratch(batch, Elem::U32, n)?;
        let ord = cx.scratch(batch, Elem::I32, n)?;
        cx.ops
            .sort_slots(batch, &routing.ids, bank.experts, &sids, &ord)?;
        hrnax.routed_prefill_sorted_prerotated(
            batch,
            bank,
            rot,
            rows,
            &routing.weights,
            self.top,
            self.gate_cap,
            self.up_cap,
            &sids,
            &ord,
            out,
        )?;
        Ok(routing)
    }

    /// Routed MoE forward for `x` `[rows][hidden]` (any float type) into `out` `[rows][hidden]`
    /// (BF16 or F32). Returns the routing.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        cx: &Cx<B>,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        phase: Phase,
        out: &View<B>,
    ) -> Result<Routing<B>> {
        if self.is_native() {
            let x16 = cx.scratch(batch, Elem::F16, u64::from(rows) * u64::from(self.hidden))?;
            cx.ops.cast(batch, x, &x16)?;
            return self.forward_native(cx, batch, x, &x16, rows, phase, out);
        }
        let routing = match (&self.experts, phase) {
            (Experts::Plain(_), _) | (_, Phase::Decode) => self.router.route(cx, batch, x, rows)?,
            (_, Phase::Prefill) => self.router.route_prefill(cx, batch, x, rows)?,
        };
        let hcall = HrnaxRouted {
            x,
            rows,
            ids: &routing.ids,
            weights: &routing.weights,
            topk: self.top,
            gate_cap: self.gate_cap,
            up_cap: self.up_cap,
            out,
        };
        match &self.experts {
            Experts::Hrnax(bank) => {
                let hrnax = cx.hrnax()?;
                match phase {
                    Phase::Decode => {
                        hrnax.routed(batch, bank, &hcall, Phase::Decode)?;
                    }
                    Phase::Prefill => {
                        let n = u64::from(rows) * u64::from(self.top);
                        let sids = cx.scratch(batch, Elem::U32, n)?;
                        let ord = cx.scratch(batch, Elem::I32, n)?;
                        cx.ops
                            .sort_slots(batch, &routing.ids, bank.experts, &sids, &ord)?;
                        hrnax.routed_prefill_sorted(batch, bank, &hcall, &sids, &ord)?;
                    }
                }
            }
            Experts::Plain(p) => self.plain(kit, batch, p, &hcall)?,
            Experts::Native(_) => unreachable!("native experts returned above"),
        }
        Ok(routing)
    }

    fn plain(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        p: &PlainExperts<B>,
        r: &HrnaxRouted<'_, B>,
    ) -> Result<()> {
        let (h, i, k) = (self.hidden, self.inter, self.top);
        let nmid = u64::from(r.rows) * u64::from(k) * u64::from(i);
        let nout = u64::from(r.rows) * u64::from(h);
        let mid = kit.scratch(batch, Elem::F32, nmid)?;
        let (cm, co) = (
            crate::gpu::count("plain experts mid", nmid)?,
            crate::gpu::count("plain experts out", nout)?,
        );
        PMOE_MID.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(r.x),
                Arg::Buf(r.ids),
                Arg::Buf(&p.gate),
                Arg::Buf(&p.up),
                Arg::scalar_u32(cm),
                Arg::scalar_u32(i),
                Arg::scalar_u32(h),
                Arg::scalar_u32(k),
                Arg::scalar_f32(self.gate_cap),
                Arg::scalar_f32(self.up_cap),
            ],
            &[&mid],
            [cm, 1, 1],
            [64, 1, 1],
        )?;
        PMOE_DOWN.run(
            kit,
            batch,
            &[("OutT", crate::gpu::ty(r.out.elem))],
            &[
                Arg::Buf(&mid),
                Arg::Buf(r.ids),
                Arg::Buf(r.weights),
                Arg::Buf(&p.down),
                Arg::scalar_u32(co),
                Arg::scalar_u32(i),
                Arg::scalar_u32(h),
                Arg::scalar_u32(k),
            ],
            &[r.out],
            [co, 1, 1],
            [64, 1, 1],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::parse_router_bucket_max;

    #[test]
    fn router_bucket_max_parses_and_clamps() {
        assert_eq!(parse_router_bucket_max(None), 32);
        assert_eq!(parse_router_bucket_max(Some("")), 32);
        assert_eq!(parse_router_bucket_max(Some("not-a-num")), 32);
        assert_eq!(parse_router_bucket_max(Some("0")), 0);
        assert_eq!(parse_router_bucket_max(Some("16")), 16);
        assert_eq!(parse_router_bucket_max(Some(" 48 ")), 48);
        assert_eq!(parse_router_bucket_max(Some("64")), 64);
        assert_eq!(
            parse_router_bucket_max(Some("128")),
            hrnax_kernels::DECODE_BUCKET_CAP
        );
    }
}
