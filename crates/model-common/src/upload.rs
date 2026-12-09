//! Putting weights on the device as stored (streamed from mmap storage into `BufKind::Weights`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use gpu_rt::{Backend, BufKind, Elem, View};
use hrnax_kernels::{
    HrnaxDenseLinear, HrnaxExpertBank, HrnaxZipfHead, NativeExpertBank, NativeExpertMat, NativeFmt,
};
use safetensors_mmap::Dtype;

use crate::error::{ModelError, Result};
use crate::source::{
    HrnaxBankRef, HrnaxLinearRef, NativeBankRef, NativeMatRef, PlainTensor, WeightSource,
    ZipfHeadRef, elem_of,
};

/// Uploads weights to one backend (`BufKind::Weights`).
pub struct Uploader<B: Backend> {
    pub b: Arc<B>,
    /// Deduplication cache for shared `hrnax-v1` input rotation vectors (`su_key -> View<B>`).
    su_cache: Mutex<HashMap<u64, View<B>>>,
}

impl<B: Backend> Uploader<B> {
    pub fn new(b: Arc<B>) -> Self {
        Uploader {
            b,
            su_cache: Mutex::new(HashMap::new()),
        }
    }

    /// `bytes` as a weights view of `elem`.
    pub fn bytes(&self, elem: Elem, bytes: &[u8]) -> Result<View<B>> {
        let alloc_len = bytes.len().max(4) as u64;
        let buf = if bytes.len() >= 4 {
            self.b.alloc_uninit(alloc_len, BufKind::Weights)?
        } else {
            self.b.alloc(alloc_len, BufKind::Weights)?
        };
        self.b.write(&buf, 0, bytes)?;
        Ok(View::new(buf, elem, (bytes.len() / elem.size()) as u64))
    }

    /// A weights buffer at its final size (zero-filled by `alloc`), seen as `elem`.
    fn weights(&self, bytes: u64, elem: Elem, elems: u64) -> Result<View<B>> {
        let buf = self.b.alloc(bytes.max(4), BufKind::Weights)?;
        Ok(View::new(buf, elem, elems))
    }

    /// Checks `t` against the slot (`types`, `shape`) and returns its device type.
    pub fn check(name: &str, t: &PlainTensor, types: &[Dtype], shape: &[u64]) -> Result<Elem> {
        check_parts(name, t.dtype, &t.shape, types, shape)
    }

    /// The plain tensor `name` from `src`, checked and uploaded as stored (streamed: the bytes go to the
    /// device straight from the source, no host copy).
    pub fn plain(
        &self,
        src: &dyn WeightSource,
        name: &str,
        types: &[Dtype],
        shape: &[u64],
    ) -> Result<View<B>> {
        let mut res: Option<Result<View<B>>> = None;
        let found = src.with_plain(name, &mut |dtype, got, bytes| {
            res = Some((|| {
                let e = check_parts(name, dtype, got, types, shape)?;
                self.bytes(e, bytes)
            })());
        });
        match (found, res) {
            (true, Some(r)) => r,
            _ => Err(ModelError::MissingWeight(name.to_string())),
        }
    }

    /// The plain tensor `name` read to the host as `f32` values (checked like `plain`).
    pub fn host_f32(
        src: &dyn WeightSource,
        name: &str,
        types: &[Dtype],
        shape: &[u64],
    ) -> Result<Vec<f32>> {
        let t = src
            .plain(name)
            .ok_or_else(|| ModelError::MissingWeight(name.to_string()))?;
        Self::check(name, &t, types, shape)?;
        Ok(t.to_f32().expect("a float dtype"))
    }

    /// A dense `hrnax-v1` linear streamed straight from the source into `BufKind::Weights` (zero host copy),
    /// deduplicating shared `su` tensors by [`HrnaxLinearRef::su_key`].
    pub fn hrnax_dense_streamed(
        &self,
        src: &dyn WeightSource,
        base: &str,
        in_f: u32,
        out_f: u32,
    ) -> Result<HrnaxDenseLinear<B>> {
        let mut res: Option<Result<HrnaxDenseLinear<B>>> = None;
        let found = src.with_hrnax_linear(base, &mut |h| {
            res = Some(stream_hrnax_dense(self, base, in_f, out_f, &h));
        });
        match (found, res) {
            (true, Some(r)) => r,
            _ => Err(ModelError::MissingWeight(base.to_string())),
        }
    }

    /// A stacked `hrnax-v1` routed-expert bank (`T4` or `T8`) streamed straight from the source into
    /// `BufKind::Weights` (six device buffers, zero host copies).
    pub fn hrnax_bank_streamed(
        &self,
        src: &dyn WeightSource,
        prefix: &str,
        experts: u32,
        hidden: u32,
        inter: u32,
    ) -> Result<HrnaxExpertBank<B>> {
        let mut res: Option<Result<HrnaxExpertBank<B>>> = None;
        let found = src.with_hrnax_bank(prefix, &mut |h| {
            res = Some(stream_hrnax_bank(self, prefix, experts, hidden, inter, &h));
        });
        match (found, res) {
            (true, Some(r)) => r,
            _ => Err(ModelError::MissingWeight(prefix.to_string())),
        }
    }
}

impl<B: Backend> Uploader<B> {
    /// One layer's native routed experts (`hrnax-v3` `nvfp4` / `mxfp8`) streamed from the source:
    /// codes and block scales as stored, plus what the kernels derive at load — NVFP4
    /// `g[e] = amax[e] / denom` (one f32 division) and MXFP8 per-row largest E8M0 byte (`rexp`)
    /// with the prefill tile type (bfloat when a row's block exponents span more than 15).
    /// Six device buffers either way. Fails closed on value checks the kernels rely on.
    pub fn native_bank_streamed(
        &self,
        src: &dyn WeightSource,
        prefix: &str,
        experts: u32,
        hidden: u32,
        inter: u32,
    ) -> Result<NativeExpertBank<B>> {
        let mut res: Option<Result<NativeExpertBank<B>>> = None;
        let found = src.with_native_bank(prefix, &mut |h| {
            res = Some(stream_native_bank(self, prefix, experts, hidden, inter, &h));
        });
        match (found, res) {
            (true, Some(r)) => r,
            _ => Err(ModelError::MissingWeight(prefix.to_string())),
        }
    }

    /// An `hrnax-v4` Zipf-split unembed head (`T8` top-`t8_rows` + `T4` tail-`t4_rows`, shared `su`,
    /// `vocab_perm`) streamed straight from the source into `BufKind::Weights` (6 device buffers).
    pub fn zipf_head_streamed(
        &self,
        src: &dyn WeightSource,
        base: &str,
        in_f: u32,
        vocab_size: u32,
    ) -> Result<HrnaxZipfHead<B>> {
        let mut res: Option<Result<HrnaxZipfHead<B>>> = None;
        let found = src.with_zipf_head(base, &mut |z| {
            res = Some(stream_zipf_head(self, base, in_f, vocab_size, &z));
        });
        match (found, res) {
            (true, Some(r)) => r,
            _ => Err(ModelError::MissingWeight(base.to_string())),
        }
    }
}

fn f32_le(name: &str, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 4 {
        return Err(ModelError::WeightShape {
            name: name.to_string(),
            got: vec![bytes.len() as u64],
            want: vec![n as u64 * 4],
        });
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// One native matrix `[experts, n, k]` on device (codes, scales, NVFP4 `g` / MXFP8 `rexp`) and its
/// prefill tile type.
fn stream_native_mat<B: Backend>(
    up: &Uploader<B>,
    name: &str,
    fmt: NativeFmt,
    experts: u32,
    n: u32,
    k: u32,
    m: &NativeMatRef<'_>,
) -> Result<(NativeExpertMat<B>, Elem)> {
    let rows = u64::from(experts) * u64::from(n);
    let want = (rows * fmt.row_bytes(k), rows * fmt.scale_row_bytes(k));
    let have = (m.codes.len() as u64, m.scales.len() as u64);
    if want != have {
        return Err(ModelError::WeightShape {
            name: name.to_string(),
            got: vec![have.0, have.1],
            want: vec![want.0, want.1],
        });
    }
    let bad = |why: String| ModelError::Unsupported {
        name: name.to_string(),
        why,
    };
    let (g, rexp, tile) = match fmt {
        NativeFmt::NvFp4 => {
            let (Some(amax), Some(denom)) = (m.amax, m.denom) else {
                return Err(bad(
                    "NVFP4 bank needs weight_amax and outer_scale_denominator".into(),
                ));
            };
            let amax = f32_le(&format!("{name}_amax"), amax, experts as usize)?;
            let denom = f32_le(&format!("{name}_outer_scale_denominator"), denom, 1)?[0];
            let g =
                hrnax_kernels::nvfp4_global_scales(&amax, denom).map_err(|e| bad(e.to_string()))?;
            hrnax_kernels::nvfp4_check_scales(m.scales).map_err(|e| bad(e.to_string()))?;
            let gb: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
            (Some(up.bytes(Elem::F32, &gb)?), None, Elem::F16)
        }
        NativeFmt::MxFp8 => {
            if m.amax.is_some() || m.denom.is_some() {
                return Err(bad("MXFP8 bank carries NVFP4 scales".into()));
            }
            let scan = hrnax_kernels::mxfp8_scan_scales(m.scales, rows, k)
                .map_err(|e| bad(e.to_string()))?;
            if let Some(w) = m.wide_rows
                && w != scan.wide_rows
            {
                return Err(bad(format!(
                    "admission counted {w} MXFP8 rows with exponent span > 15, the loader {}",
                    scan.wide_rows
                )));
            }
            let tile = scan.tile();
            (None, Some(up.bytes(Elem::U8, &scan.rexp)?), tile)
        }
    };
    let w = up.weights(want.0, Elem::U8, want.0)?;
    up.b.write(&w.buf, 0, m.codes)?;
    let sc = up.weights(want.1, Elem::U8, want.1)?;
    up.b.write(&sc.buf, 0, m.scales)?;
    let mat = NativeExpertMat {
        fmt,
        experts,
        n,
        k,
        w,
        sc,
        g,
        rexp,
    };
    mat.check()?;
    Ok((mat, tile))
}

fn stream_native_bank<B: Backend>(
    up: &Uploader<B>,
    prefix: &str,
    experts: u32,
    hidden: u32,
    inter: u32,
    h: &NativeBankRef<'_>,
) -> Result<NativeExpertBank<B>> {
    if (h.experts, h.hidden, h.inter) != (experts, hidden, inter) {
        return Err(ModelError::WeightShape {
            name: prefix.to_string(),
            got: vec![
                u64::from(h.experts),
                u64::from(h.hidden),
                u64::from(h.inter),
            ],
            want: vec![u64::from(experts), u64::from(hidden), u64::from(inter)],
        });
    }
    if experts == 0
        || experts > hrnax_kernels::MAX_EXPERTS
        || hidden == 0
        || !hidden.is_multiple_of(128)
        || inter == 0
        || !inter.is_multiple_of(128)
    {
        return Err(ModelError::Shape(format!(
            "{prefix}: native bank (E={experts}, H={hidden}, I={inter}) requires 0 < E <= {} and H, I multiples of 128",
            hrnax_kernels::MAX_EXPERTS
        )));
    }
    let (gate_up, gate_up_tile) = stream_native_mat(
        up,
        &format!("{prefix}.w13_weight"),
        h.fmt,
        experts,
        2 * inter,
        hidden,
        &h.w13,
    )?;
    let (down, down_tile) = stream_native_mat(
        up,
        &format!("{prefix}.w2_weight"),
        h.fmt,
        experts,
        hidden,
        inter,
        &h.w2,
    )?;
    let bank = NativeExpertBank {
        experts,
        hidden,
        inter,
        gate_up,
        down,
        gate_up_tile,
        down_tile,
    };
    bank.check()?;
    Ok(bank)
}

/// Checks a plain tensor's parts against the slot (`types`, `shape`) and returns its device type.
fn check_parts(
    name: &str,
    dtype: Dtype,
    got: &[u64],
    types: &[Dtype],
    want: &[u64],
) -> Result<Elem> {
    if !types.contains(&dtype) {
        return Err(ModelError::WeightType {
            name: name.to_string(),
            dtype: dtype.name().to_string(),
        });
    }
    if got != want {
        return Err(ModelError::WeightShape {
            name: name.to_string(),
            got: got.to_vec(),
            want: want.to_vec(),
        });
    }
    elem_of(dtype).ok_or_else(|| ModelError::WeightType {
        name: name.to_string(),
        dtype: dtype.name().to_string(),
    })
}

/// One dense `hrnax-v1` linear streamed from `h`, validating geometry and byte lengths before allocating.
fn stream_hrnax_dense<B: Backend>(
    up: &Uploader<B>,
    base: &str,
    in_f: u32,
    out_f: u32,
    h: &HrnaxLinearRef<'_>,
) -> Result<HrnaxDenseLinear<B>> {
    if h.in_features != in_f || h.out_features != out_f {
        return Err(ModelError::WeightShape {
            name: base.to_string(),
            got: vec![u64::from(h.in_features), u64::from(h.out_features)],
            want: vec![u64::from(in_f), u64::from(out_f)],
        });
    }
    if in_f == 0 || !in_f.is_multiple_of(128) || out_f == 0 {
        return Err(ModelError::Shape(format!(
            "{base}: hrnax dimensions ({in_f} -> {out_f}) require K > 0 multiple of 128 and N > 0"
        )));
    }
    let want = (h.w_bytes(), h.s_bytes(), h.su_bytes());
    let have = (h.w.len() as u64, h.s.len() as u64, h.su.len() as u64);
    if want != have {
        return Err(ModelError::WeightShape {
            name: base.to_string(),
            got: vec![have.0, have.1, have.2],
            want: vec![want.0, want.1, want.2],
        });
    }
    let w = up.weights(want.0, Elem::U8, want.0)?;
    up.b.write(&w.buf, 0, h.w)?;
    let s = up.weights(want.1, Elem::F16, u64::from(out_f))?;
    up.b.write(&s.buf, 0, h.s)?;
    let su = match h.su_key {
        Some(key) => {
            let cached = up
                .su_cache
                .lock()
                .expect("su cache lock")
                .get(&key)
                .cloned();
            if let Some(v) = cached {
                if v.elem != Elem::F16 || v.len != u64::from(in_f) {
                    return Err(ModelError::WeightShape {
                        name: format!("{base}.hrq_su"),
                        got: vec![v.len],
                        want: vec![u64::from(in_f)],
                    });
                }
                v
            } else {
                let v = up.weights(want.2, Elem::F16, u64::from(in_f))?;
                up.b.write(&v.buf, 0, h.su)?;
                up.su_cache
                    .lock()
                    .expect("su cache lock")
                    .insert(key, v.clone());
                v
            }
        }
        None => {
            let v = up.weights(want.2, Elem::F16, u64::from(in_f))?;
            up.b.write(&v.buf, 0, h.su)?;
            v
        }
    };
    let lin = HrnaxDenseLinear {
        w,
        s,
        su,
        in_features: in_f,
        out_features: out_f,
        tier: h.tier,
    };
    lin.check()?;
    Ok(lin)
}

/// One stacked `hrnax-v1` expert bank (`T4` or `T8`) streamed from `h`, validating shapes and byte lengths
/// before allocating.
fn stream_hrnax_bank<B: Backend>(
    up: &Uploader<B>,
    prefix: &str,
    experts: u32,
    hidden: u32,
    inter: u32,
    h: &HrnaxBankRef<'_>,
) -> Result<HrnaxExpertBank<B>> {
    if (h.experts, h.hidden, h.inter) != (experts, hidden, inter) {
        return Err(ModelError::WeightShape {
            name: prefix.to_string(),
            got: vec![
                u64::from(h.experts),
                u64::from(h.hidden),
                u64::from(h.inter),
            ],
            want: vec![u64::from(experts), u64::from(hidden), u64::from(inter)],
        });
    }
    if experts == 0
        || hidden == 0
        || !hidden.is_multiple_of(128)
        || inter == 0
        || !inter.is_multiple_of(128)
    {
        return Err(ModelError::Shape(format!(
            "{prefix}: hrnax bank (E={experts}, H={hidden}, I={inter}) requires E > 0 and H, I multiples of 128"
        )));
    }
    let want = [
        h.gate_up_w_bytes(),
        h.gate_up_s_bytes(),
        h.gate_up_su_bytes(),
        h.down_w_bytes(),
        h.down_s_bytes(),
        h.down_su_bytes(),
    ];
    let have = [
        h.gate_up_w.len() as u64,
        h.gate_up_s.len() as u64,
        h.gate_up_su.len() as u64,
        h.down_w.len() as u64,
        h.down_s.len() as u64,
        h.down_su.len() as u64,
    ];
    if want != have {
        return Err(ModelError::WeightShape {
            name: prefix.to_string(),
            got: have.to_vec(),
            want: want.to_vec(),
        });
    }
    let e = u64::from(experts);
    let hd = u64::from(hidden);
    let it = u64::from(inter);

    let gate_up_w = up.weights(want[0], Elem::U8, want[0])?;
    up.b.write(&gate_up_w.buf, 0, h.gate_up_w)?;
    let gate_up_s = up.weights(want[1], Elem::F16, e * (2 * it))?;
    up.b.write(&gate_up_s.buf, 0, h.gate_up_s)?;
    let gate_up_su = up.weights(want[2], Elem::F16, hd)?;
    up.b.write(&gate_up_su.buf, 0, h.gate_up_su)?;

    let down_w = up.weights(want[3], Elem::U8, want[3])?;
    up.b.write(&down_w.buf, 0, h.down_w)?;
    let down_s = up.weights(want[4], Elem::F16, e * hd)?;
    up.b.write(&down_s.buf, 0, h.down_s)?;
    let down_su = up.weights(want[5], Elem::F16, e * it)?;
    up.b.write(&down_su.buf, 0, h.down_su)?;

    let bank = HrnaxExpertBank {
        experts,
        hidden,
        inter,
        tier: h.tier,
        codec: h.codec,
        dl1_lut: None,
        gate_up_w,
        gate_up_s,
        gate_up_su,
        down_w,
        down_s,
        down_su,
    };
    bank.check()?;
    Ok(bank)
}

fn stream_zipf_head<B: Backend>(
    up: &Uploader<B>,
    base: &str,
    in_f: u32,
    vocab_size: u32,
    z: &ZipfHeadRef<'_>,
) -> Result<HrnaxZipfHead<B>> {
    if z.in_features != in_f
        || z.vocab_size != vocab_size
        || z.t8_rows.checked_add(z.t4_rows) != Some(vocab_size)
    {
        return Err(ModelError::WeightShape {
            name: base.to_string(),
            got: vec![
                u64::from(z.in_features),
                u64::from(z.t8_rows),
                u64::from(z.t4_rows),
            ],
            want: vec![u64::from(in_f), u64::from(vocab_size)],
        });
    }
    let want = [
        z.w_t8_bytes(),
        z.s_t8_bytes(),
        z.w_t4_bytes(),
        z.s_t4_bytes(),
        z.su_bytes(),
        z.vocab_perm_bytes(),
    ];
    let have = [
        z.w_t8.len() as u64,
        z.s_t8.len() as u64,
        z.w_t4.len() as u64,
        z.s_t4.len() as u64,
        z.su.len() as u64,
        z.vocab_perm.len() as u64,
    ];
    if want != have {
        return Err(ModelError::WeightShape {
            name: base.to_string(),
            got: have.to_vec(),
            want: want.to_vec(),
        });
    }
    let w_t8 = up.weights(want[0], Elem::U8, want[0])?;
    up.b.write(&w_t8.buf, 0, z.w_t8)?;
    let s_t8 = up.weights(want[1], Elem::F16, u64::from(z.t8_rows))?;
    up.b.write(&s_t8.buf, 0, z.s_t8)?;
    let w_t4 = up.weights(want[2], Elem::U8, want[2])?;
    up.b.write(&w_t4.buf, 0, z.w_t4)?;
    let s_t4 = up.weights(want[3], Elem::F16, u64::from(z.t4_rows))?;
    up.b.write(&s_t4.buf, 0, z.s_t4)?;
    let su = up.weights(want[4], Elem::F16, u64::from(in_f))?;
    up.b.write(&su.buf, 0, z.su)?;
    let vocab_perm = up.weights(want[5], Elem::U32, u64::from(vocab_size))?;
    up.b.write(&vocab_perm.buf, 0, z.vocab_perm)?;
    let head = HrnaxZipfHead {
        w_t8,
        s_t8,
        w_t4,
        s_t4,
        su,
        vocab_perm,
        in_features: in_f,
        vocab_size,
        t8_rows: z.t8_rows,
        t4_rows: z.t4_rows,
        tail_codec: z.tail_codec,
    };
    head.check()?;
    Ok(head)
}
