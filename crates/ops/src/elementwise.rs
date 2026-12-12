//! Elementwise operations: `cast`, `copy`, `add`, `scale`, `sigmoid_bf16`, `silu_bf16`, `mean_axis`.
//! One kernel family each, one arithmetic at every length.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::ctx::{Kdef, Ops, as_bits, check, check_float, count, only, ty};
use crate::error::{OpsError, Result};

const GROUP: [u32; 3] = [256, 1, 1];

pub(crate) const CAST: Kdef = Kdef {
    name: "ops_cast",
    header: "",
    body: include_str!("../msl/cast.metal"),
    inputs: &["x", "n"],
    outputs: &["out"],
};
pub(crate) const COPY: Kdef = Kdef {
    name: "ops_copy",
    header: "",
    body: include_str!("../msl/copy.metal"),
    inputs: &["x", "n", "vec4"],
    outputs: &["out"],
};
pub(crate) const ADD: Kdef = Kdef {
    name: "ops_add",
    header: "",
    body: include_str!("../msl/add.metal"),
    inputs: &["a", "b", "n"],
    outputs: &["out"],
};
pub(crate) const SCALE: Kdef = Kdef {
    name: "ops_scale",
    header: "",
    body: include_str!("../msl/scale.metal"),
    inputs: &["x", "s", "n"],
    outputs: &["out"],
};
pub(crate) const SIGMOID: Kdef = Kdef {
    name: "ops_sigmoid_bf16",
    header: "",
    body: include_str!("../msl/sigmoid_bf16.metal"),
    inputs: &["x", "table", "n"],
    outputs: &["out"],
};
pub(crate) const SILU: Kdef = Kdef {
    name: "ops_silu_bf16",
    header: "",
    body: include_str!("../msl/silu_bf16.metal"),
    inputs: &["x", "table", "n"],
    outputs: &["out"],
};
pub(crate) const MEAN: Kdef = Kdef {
    name: "ops_mean_axis",
    header: "",
    body: include_str!("../msl/mean_axis.metal"),
    inputs: &["x", "count", "m", "d", "inv"],
    outputs: &["out"],
};
pub(crate) const NATIVE: Kdef = Kdef {
    name: "ops_sigmoid_native",
    header: "",
    body: include_str!("../msl/sigmoid_native.metal"),
    inputs: &["n"],
    outputs: &["out"],
};

/// The SiLU kernel's text (for the broken-kernel tests, which override it).
#[doc(hidden)]
pub fn elementwise_body_silu() -> &'static str {
    SILU.body
}

impl<B: Backend> Ops<B> {
    /// `out = OutT(x)`, elementwise; float types. Between equal types it is a bit copy.
    pub fn cast(&self, batch: &mut B::Batch, x: &View<B>, out: &View<B>) -> Result<()> {
        let n = count("cast", x.len)?;
        let xe = check_float("x", x, x.len)?;
        let oe = check_float("out", out, x.len)?;
        if xe == oe {
            return self.copy(batch, x, out);
        }
        let p = self.pipe(
            &CAST,
            &[("OutT", ty(oe))],
            &[(xe, false), (Elem::U32, true)],
            &[oe],
        )?;
        self.launch(
            batch,
            &CAST,
            &p,
            &[Arg::Buf(x), Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            GROUP,
        )
    }

    /// A bit copy of `x` into `out` (same type and length; any type).
    pub fn copy(&self, batch: &mut B::Batch, x: &View<B>, out: &View<B>) -> Result<()> {
        let n = count("copy", x.len)?;
        check("out", out, x.elem, x.len)?;
        let (xb, ob) = (as_bits(x), as_bits(out));
        let total_bytes = x.bytes();
        let use_vec4 = total_bytes >= 64
            && total_bytes.is_multiple_of(16)
            && x.offset.is_multiple_of(16)
            && out.offset.is_multiple_of(16);
        let elems = if use_vec4 {
            count("copy_u4", total_bytes / 16)?
        } else {
            n
        };
        let p = self.pipe(
            &COPY,
            &[],
            &[(xb.elem, false), (Elem::U32, true), (Elem::U32, true)],
            &[ob.elem],
        )?;
        self.launch(
            batch,
            &COPY,
            &p,
            &[
                Arg::Buf(&xb),
                Arg::scalar_u32(elems),
                Arg::scalar_u32(u32::from(use_vec4)),
            ],
            &[&ob],
            [elems, 1, 1],
            GROUP,
        )
    }

    /// `out = OutT(f32(a) + f32(b))`; float types, any mix.
    pub fn add(&self, batch: &mut B::Batch, a: &View<B>, b: &View<B>, out: &View<B>) -> Result<()> {
        let n = count("add", a.len)?;
        let ae = check_float("a", a, a.len)?;
        let be = check_float("b", b, a.len)?;
        let oe = check_float("out", out, a.len)?;
        let p = self.pipe(
            &ADD,
            &[("OutT", ty(oe))],
            &[(ae, false), (be, false), (Elem::U32, true)],
            &[oe],
        )?;
        self.launch(
            batch,
            &ADD,
            &p,
            &[Arg::Buf(a), Arg::Buf(b), Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            GROUP,
        )
    }

    /// `out = OutT(f32(x) · s)`.
    pub fn scale(&self, batch: &mut B::Batch, x: &View<B>, s: f32, out: &View<B>) -> Result<()> {
        let n = count("scale", x.len)?;
        let xe = check_float("x", x, x.len)?;
        let oe = check_float("out", out, x.len)?;
        let p = self.pipe(
            &SCALE,
            &[("OutT", ty(oe))],
            &[(xe, false), (Elem::F32, true), (Elem::U32, true)],
            &[oe],
        )?;
        self.launch(
            batch,
            &SCALE,
            &p,
            &[Arg::Buf(x), Arg::scalar_f32(s), Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            GROUP,
        )
    }

    fn table_op(&self, batch: &mut B::Batch, k: &Kdef, x: &View<B>, out: &View<B>) -> Result<()> {
        let n = count(k.name, x.len)?;
        check("x", x, Elem::BF16, x.len)?;
        check("out", out, Elem::BF16, x.len)?;
        let p = self.pipe(
            k,
            &[],
            &[(Elem::BF16, false), (Elem::BF16, false), (Elem::U32, true)],
            &[Elem::BF16],
        )?;
        self.launch(
            batch,
            k,
            &p,
            &[Arg::Buf(x), Arg::Buf(&self.sigmoid), Arg::scalar_u32(n)],
            &[out],
            [n, 1, 1],
            GROUP,
        )
    }

    /// `out = table[bits(x)]`, BF16 → BF16.
    pub fn sigmoid_bf16(&self, batch: &mut B::Batch, x: &View<B>, out: &View<B>) -> Result<()> {
        self.table_op(batch, &SIGMOID, x, out)
    }

    /// `out = BF16(x · table[bits(x)])`, BF16 → BF16.
    pub fn silu_bf16(&self, batch: &mut B::Batch, x: &View<B>, out: &View<B>) -> Result<()> {
        self.table_op(batch, &SILU, x, out)
    }

    /// `x [rows][m][d] → out [rows][d]`, the mean over the middle axis with one rounding per add.
    #[allow(clippy::too_many_arguments)]
    pub fn mean_axis(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        m: u32,
        d: u32,
        out: &View<B>,
    ) -> Result<()> {
        if m == 0 {
            return Err(OpsError::Shape("mean_axis over zero entries".into()));
        }
        let n = count("mean_axis", u64::from(rows) * u64::from(d))?;
        let xe = check_float("x", x, u64::from(n) * u64::from(m))?;
        let oe = check_float("out", out, u64::from(n))?;
        let inv = crate::cpu::mean_inv(m, oe);
        let p = self.pipe(
            &MEAN,
            &[("OutT", ty(oe))],
            &[
                (xe, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &MEAN,
            &p,
            &[
                Arg::Buf(x),
                Arg::scalar_u32(n),
                Arg::scalar_u32(m),
                Arg::scalar_u32(d),
                Arg::scalar_f32(inv),
            ],
            &[out],
            [n, 1, 1],
            GROUP,
        )
    }

    /// Diagnostic (§4.3): MLX's sigmoid expression evaluated on the GPU in native `bfloat` for every BF16 value, into
    /// `out` (BF16 `[65536]`). The engine's table is the host's; this is what T2 compares it with.
    #[doc(hidden)]
    pub fn sigmoid_native_table(&self, batch: &mut B::Batch, out: &View<B>) -> Result<()> {
        check("out", out, Elem::BF16, 65536)?;
        only("out", out.elem, &[Elem::BF16])?;
        let p = self.pipe(&NATIVE, &[], &[(Elem::U32, true)], &[Elem::BF16])?;
        self.launch(
            batch,
            &NATIVE,
            &p,
            &[Arg::scalar_u32(65536)],
            &[out],
            [65536, 1, 1],
            GROUP,
        )
    }
}
