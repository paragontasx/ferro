//! The weight-source seam: what a loader hands the model (`PlainTensor`, `HrnaxLinearRef`, `HrnaxBankRef`).

use gpu_rt::Elem;
use gpu_rt::elem::host;
use safetensors_mmap::Dtype;

/// The float types a plain slot accepts.
pub const PLAIN: &[Dtype] = &[Dtype::F16, Dtype::BF16, Dtype::F32];

/// A plain tensor as stored: its dtype, shape and little-endian bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct PlainTensor {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

impl PlainTensor {
    /// The device element type of a float dtype.
    pub fn elem(&self) -> Option<Elem> {
        elem_of(self.dtype)
    }

    /// Elements, from the shape.
    pub fn len(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values as `f32` (exact for F16, BF16 and F32); `None` for other dtypes.
    pub fn to_f32(&self) -> Option<Vec<f32>> {
        Some(host::decode_f32(self.elem()?, &self.bytes))
    }

    /// A tensor of `dtype` holding `vals` (rounded to the dtype).
    pub fn from_f32(dtype: Dtype, shape: &[u64], vals: &[f32]) -> PlainTensor {
        let e = elem_of(dtype).expect("a float dtype");
        PlainTensor {
            dtype,
            shape: shape.to_vec(),
            bytes: host::encode_f32(e, vals),
        }
    }
}

/// The device element type of a float dtype; `None` for the others.
pub fn elem_of(d: Dtype) -> Option<Elem> {
    match d {
        Dtype::F16 => Some(Elem::F16),
        Dtype::BF16 => Some(Elem::BF16),
        Dtype::F32 => Some(Elem::F32),
        _ => None,
    }
}

/// One projection of a routed bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Gate,
    Up,
    Down,
}

impl Proj {
    /// `gate_proj`, `up_proj`, `down_proj`.
    pub fn name(self) -> &'static str {
        match self {
            Proj::Gate => "gate_proj",
            Proj::Up => "up_proj",
            Proj::Down => "down_proj",
        }
    }

    /// The projection's input and output width inside a bank of `hidden`/`inter`.
    pub fn dims(self, hidden: u32, inter: u32) -> (u32, u32) {
        match self {
            Proj::Gate | Proj::Up => (hidden, inter),
            Proj::Down => (inter, hidden),
        }
    }
}

/// One dense `hrnax-v1` linear's borrowed bytes (`T8` `I8 [N, K]` or `T4` packed `U8 [N, K/2]`),
/// streamed straight from the source's mmap storage.
pub struct HrnaxLinearRef<'a> {
    pub in_features: u32,
    pub out_features: u32,
    pub tier: hrnax_format::Tier,
    /// Raw weight bytes (`N * K` for `T8`, `N * (K / 2)` for `T4`).
    pub w: &'a [u8],
    /// Per-row `F16` scale bytes (`[N]`).
    pub s: &'a [u8],
    /// Pre-rotation input `F16` scale/sign bytes (`[K]`).
    pub su: &'a [u8],
    /// Optional stable identity key (e.g. packed `(shard << 32) | tensor`) so linears sharing one
    /// group `su` tensor upload it once and share the resulting device `View<B>`.
    pub su_key: Option<u64>,
}

impl HrnaxLinearRef<'_> {
    /// Expected weight byte length for `(out_features, in_features, tier)`.
    pub fn w_bytes(&self) -> u64 {
        u64::from(self.out_features) * self.tier.row_bytes(self.in_features)
    }

    /// Expected per-row `F16` scale byte length (`out_features * 2`).
    pub fn s_bytes(&self) -> u64 {
        u64::from(self.out_features) * 2
    }

    /// Expected input `F16` rotation scale byte length (`in_features * 2`).
    pub fn su_bytes(&self) -> u64 {
        u64::from(self.in_features) * 2
    }
}

/// One stacked `hrnax-v1` routed-expert bank's borrowed bytes (`T4` or `T8`), streamed straight
/// from the source's mmap storage into device `BufKind::Weights` buffers.
pub struct HrnaxBankRef<'a> {
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub tier: hrnax_format::Tier,
    pub codec: hrnax_format::BaseExpertCodec,
    /// `[E, 2 * inter, tier.row_bytes(hidden)]` (`even = gate`, `odd = up`).
    pub gate_up_w: &'a [u8],
    /// `F16 [E, 2 * inter]`.
    pub gate_up_s: &'a [u8],
    /// `F16 [hidden]` (shared across all experts).
    pub gate_up_su: &'a [u8],
    /// `[E, hidden, tier.row_bytes(inter)]`.
    pub down_w: &'a [u8],
    /// `F16 [E, hidden]`.
    pub down_s: &'a [u8],
    /// `F16 [E, inter]` (per-expert).
    pub down_su: &'a [u8],
}

impl HrnaxBankRef<'_> {
    pub fn gate_up_w_bytes(&self) -> u64 {
        let rb = if self.codec.is_dl1() {
            self.codec.row_bytes(u64::from(self.hidden))
        } else {
            self.tier.row_bytes(self.hidden)
        };
        u64::from(self.experts) * (2 * u64::from(self.inter)) * rb
    }
    pub fn gate_up_s_bytes(&self) -> u64 {
        u64::from(self.experts) * (2 * u64::from(self.inter)) * 2
    }
    pub fn gate_up_su_bytes(&self) -> u64 {
        u64::from(self.hidden) * 2
    }
    pub fn down_w_bytes(&self) -> u64 {
        let rb = if self.codec.is_dl1() {
            self.codec.row_bytes(u64::from(self.inter))
        } else {
            self.tier.row_bytes(self.inter)
        };
        u64::from(self.experts) * u64::from(self.hidden) * rb
    }
    pub fn down_s_bytes(&self) -> u64 {
        u64::from(self.experts) * u64::from(self.hidden) * 2
    }
    pub fn down_su_bytes(&self) -> u64 {
        u64::from(self.experts) * u64::from(self.inter) * 2
    }
}

/// One native expert matrix of a bank as stored in the release (`w13` or `w2`), borrowed bytes.
pub struct NativeMatRef<'a> {
    /// `U8` codes `[E, n, k / 2]` (NVFP4, low nibble = even k) or E4M3 codes `[E, n, k]` (MXFP8).
    pub codes: &'a [u8],
    /// E4M3 block scales `[E, n, k / 16]` (NVFP4) or E8M0 block scales `[E, n, k / 32]` (MXFP8).
    pub scales: &'a [u8],
    /// NVFP4 only: `F32 [E]` `weight_amax`, little-endian bytes.
    pub amax: Option<&'a [u8]>,
    /// NVFP4 only: `F32 [1]` `weight_outer_scale_denominator`, little-endian bytes.
    pub denom: Option<&'a [u8]>,
    /// MXFP8, when admission read the values: how many rows' E8M0 block exponents span more
    /// than 15 (the loader's own scan must agree; it picks the bfloat prefill tile when > 0).
    pub wide_rows: Option<u64>,
}

/// One layer's native routed experts (`hrnax-v3` `nvfp4` / `mxfp8` tier): the release's
/// `mlp.experts.w13_*` (gate/up interleaved: rows even = gate, odd = up) and `w2_*` tensors.
pub struct NativeBankRef<'a> {
    pub fmt: hrnax_kernels::NativeFmt,
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    /// `[E, 2 * inter, hidden]`.
    pub w13: NativeMatRef<'a>,
    /// `[E, hidden, inter]`.
    pub w2: NativeMatRef<'a>,
}

/// One `hrnax-v4` Zipf-split output unembed head (`T8` top-`t8_rows` + `T4` tail-`t4_rows`, shared `su`,
/// canonical permutation `vocab_perm`), streamed straight from the source's mmap storage.
pub struct ZipfHeadRef<'a> {
    pub in_features: u32,
    pub vocab_size: u32,
    pub t8_rows: u32,
    pub t4_rows: u32,
    pub tail_codec: hrnax_format::BaseExpertCodec,
    pub w_t8: &'a [u8],
    pub s_t8: &'a [u8],
    pub w_t4: &'a [u8],
    pub s_t4: &'a [u8],
    pub su: &'a [u8],
    pub vocab_perm: &'a [u8],
}

impl ZipfHeadRef<'_> {
    pub fn w_t8_bytes(&self) -> u64 {
        u64::from(self.t8_rows) * u64::from(self.in_features)
    }
    pub fn s_t8_bytes(&self) -> u64 {
        u64::from(self.t8_rows) * 2
    }
    pub fn w_t4_bytes(&self) -> u64 {
        u64::from(self.t4_rows) * u64::from(self.in_features / 2)
    }
    pub fn s_t4_bytes(&self) -> u64 {
        u64::from(self.t4_rows) * 2
    }
    pub fn su_bytes(&self) -> u64 {
        u64::from(self.in_features) * 2
    }
    pub fn vocab_perm_bytes(&self) -> u64 {
        u64::from(self.vocab_size) * 4
    }
}

/// Where the model's weights come from.
pub trait WeightSource {
    /// The plain tensor `name`, as stored.
    fn plain(&self, name: &str) -> Option<PlainTensor>;

    /// The plain tensor `name` as borrowed bytes (the streamed upload writes them as they are). Default: the
    /// owned form, re-lent.
    #[allow(clippy::type_complexity)]
    fn with_plain(&self, name: &str, f: &mut dyn FnMut(Dtype, &[u64], &[u8])) -> bool {
        match self.plain(name) {
            None => false,
            Some(t) => {
                f(t.dtype, &t.shape, &t.bytes);
                true
            }
        }
    }

    /// One dense `hrnax-v1` linear `base` as borrowed bytes. Default: `false` (plain-only sources).
    fn with_hrnax_linear(&self, _base: &str, _f: &mut dyn FnMut(HrnaxLinearRef<'_>)) -> bool {
        false
    }

    /// Whether layer `layer`'s attention linears are exact BF16 (`hrnax-v3` `attn_tiers = bf16`).
    /// Default: `false` (HR-NAX or plain sources decide per tensor).
    fn attn_bf16(&self, _layer: u32) -> bool {
        false
    }

    /// One stacked `hrnax-v1` routed-expert bank `experts_prefix` (e.g. `model.llm.layers.0.mlp.experts`)
    /// as borrowed bytes. Default: `false` (plain-only sources).
    fn with_hrnax_bank(&self, _experts_prefix: &str, _f: &mut dyn FnMut(HrnaxBankRef<'_>)) -> bool {
        false
    }

    /// One layer's native routed experts `experts_prefix` (e.g. `model.llm.layers.0.mlp.experts`)
    /// as borrowed bytes. Default: `false` (sources without native banks).
    fn with_native_bank(
        &self,
        _experts_prefix: &str,
        _f: &mut dyn FnMut(NativeBankRef<'_>),
    ) -> bool {
        false
    }

    /// An `hrnax-v4` Zipf-split unembed head `base` (e.g. `model.llm.unembed`) as borrowed bytes.
    /// Default: `false`.
    fn with_zipf_head(&self, _base: &str, _f: &mut dyn FnMut(ZipfHeadRef<'_>)) -> bool {
        false
    }
}
