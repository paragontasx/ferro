//! One slot's state that crosses tokens: the full K/V store of each full visit, the
//! sliding rings of each sliding visit (`window + spare` rows), and the four conv tails of every visit. K/V are BF16
//! (`kv 16`), or on the full visits the 8-bit store of [`crate::store8`] (`elem` U8, T17b; rings stay BF16); tails
//! FP32.
//!
//! A **step** writes up to `spare` (8) rows above the committed length: their K/V go to the full store's next rows or
//! to the ring slots `pos % (window + spare)`, which never hold a row a committed row still needs; their conv inputs
//! are staged beside each tail. [`Store::commit`] of the first `a + 1` rows advances the length and sets each tail to
//! the 3 inputs ending at the last accepted row; the rest is simply not counted, and no committed byte is touched
//! during a step. A **prefill** writes any number of rows and commits them all; on sliding visits its rows go through
//! a staging copy of the window (the bytes the ring then receives), since a multi-thousand-row chunk does not fit the ring.
//!
//! Rule EI-D9: [`Store::put`] writes the rows' K and V in the store's format and returns the source the attention
//! reads, so every row (itself included) reads stored bytes. Call order per visit: `put`, then attention on the
//! returned [`KvSrc`]; `conv` before or after, once per tail per step.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::{Arc, Weak};

use gpu_rt::{Arg, Backend, BufKind, Elem, View};

use crate::attend::{KvSrc, MAX_PREFILL_ROWS, Q8Scales};
use crate::gpu::{K, Kit, Result, count, exact, float, shape, ty};
use crate::small::{
    Conv, short_conv_stage_resid_tree, tail_advance, tail_advance_all4_path, tail_advance_batch,
    tail_advance_batch_path,
};
use crate::store8;

const KV_PUT: K = K {
    name: "ik_kv_put",
    header: "",
    body: include_str!("../msl/kv_put.metal"),
    inputs: &["k", "v", "count", "w", "pos0", "cap", "origin"],
    outputs: &["ks", "vs"],
};
const KV_FINISH_PUT: K = K {
    name: "ik_kv_finish_put",
    header: "",
    body: include_str!("../msl/kv_finish_put.metal"),
    inputs: &[
        "kc", "vc", "hkv", "hd", "qk_clip", "eps", "pos0", "cap", "origin",
    ],
    outputs: &["ks", "vs"],
};
const KV_CONV_PUT: K = K {
    name: "ik_kv_conv_put",
    header: "#define IS_Q8 0\n",
    body: include_str!("../msl/kv_conv_put.metal"),
    inputs: &[
        "k_tail", "v_tail", "kp", "vp", "kw", "vw", "k_proj", "v_proj", "conv_src", "hkv", "hd",
        "K", "div", "qk_clip", "eps", "pos0", "cap", "origin",
    ],
    outputs: &["ks", "vs", "k_pend", "v_pend"],
};
const KV_CONV_PUT_Q8: K = K {
    name: "ik_kv_conv_put_q8",
    header: "#define IS_Q8 1\n",
    body: include_str!("../msl/kv_conv_put.metal"),
    inputs: &[
        "k_tail", "v_tail", "kp", "vp", "kw", "vw", "k_proj", "v_proj", "conv_src", "hkv", "hd",
        "K", "div", "qk_clip", "eps", "pos0", "cap", "origin",
    ],
    outputs: &["ks", "vs", "ksc", "vsc", "k_pend", "v_pend"],
};
const KV_COPY: K = K {
    name: "ik_kv_copy",
    header: "",
    body: include_str!("../msl/kv_copy.metal"),
    inputs: &["sk", "sv", "count", "w", "p0", "so", "sc", "do_", "dc"],
    outputs: &["dk", "dv"],
};
const KV_COMPACT_PATH: K = K {
    name: "ik_kv_compact_path",
    header: "",
    body: include_str!("../msl/kv_compact_path.metal"),
    inputs: &["path", "w", "pos0", "cap", "keep"],
    outputs: &["ks", "vs"],
};

/// The four conv tails of a visit (§6.1), in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    /// Input of the K conv (`k_proj` output), `kv_width` wide.
    KIn = 0,
    /// Input of the V conv, `kv_width` wide.
    VIn = 1,
    /// Input of `attn_sconv` (the attention output), `hidden` wide.
    AttnOut = 2,
    /// Input of `mlp_sconv` (the expert output), `hidden` wide.
    MlpOut = 3,
}

impl Tail {
    pub const ALL: [Tail; 4] = [Tail::KIn, Tail::VIn, Tail::AttnOut, Tail::MlpOut];
}

/// The shape of one slot's store.
#[derive(Clone, Debug, PartialEq)]
pub struct StoreSpec {
    /// Per visit: `true` for a full visit, `false` for a sliding one.
    pub full: Vec<bool>,
    /// K (and V) values per row: key heads × head size.
    pub kv_width: u32,
    /// Channels of the attention-output and expert-output convs.
    pub hidden: u32,
    /// Conv kernel size; tails hold `conv_k − 1` rows.
    pub conv_k: u32,
    /// Sliding window.
    pub window: u32,
    /// Rows a step may write above the committed length (ring spare rows).
    pub spare: u32,
    /// Tokens the full store holds.
    pub capacity: u32,
    /// K/V type: BF16 (`kv 16`); U8 = the 8-bit store on the full visits (`kv 8`, [`crate::store8`]; rings BF16);
    /// F32 is accepted for tests.
    pub elem: Elem,
}

impl StoreSpec {
    /// Inkling 2 Mini (§5.1, §6.1): 48 visits, full on `v5, v11, …, v47`; K/V 8 × 128; hidden 2304; conv 4; window
    /// 1,024; 16 spare rows (F4 tree verify); BF16.
    pub fn inkling2_mini(capacity: u32) -> StoreSpec {
        StoreSpec {
            full: (0..48).map(|v| v % 6 == 5).collect(),
            kv_width: 1024,
            hidden: 2304,
            conv_k: 4,
            window: 1024,
            spare: 16,
            capacity,
            elem: Elem::BF16,
        }
    }

    /// True for the 8-bit store.
    pub fn q8(&self) -> bool {
        self.elem == Elem::U8
    }

    /// The type of the sliding rings: the store's, except BF16 under the 8-bit store.
    pub fn ring_elem(&self) -> Elem {
        if self.q8() { Elem::BF16 } else { self.elem }
    }

    /// Rows of a sliding ring.
    pub fn ring_rows(&self) -> u32 {
        self.window + self.spare
    }

    /// Channels of a tail.
    pub fn tail_width(&self, t: Tail) -> u32 {
        match t {
            Tail::KIn | Tail::VIn => self.kv_width,
            Tail::AttnOut | Tail::MlpOut => self.hidden,
        }
    }

    /// Bytes of the whole store.
    pub fn bytes(&self) -> u64 {
        let es = self.elem.size() as u64;
        let w = u64::from(self.kv_width);
        let kv: u64 = self
            .full
            .iter()
            .map(|&f| match (f, self.q8()) {
                (true, true) => u64::from(self.capacity) * store8::bytes_per_row(self.kv_width),
                (true, false) => 2 * es * w * u64::from(self.capacity),
                (false, _) => 2 * self.ring_elem().size() as u64 * w * u64::from(self.ring_rows()),
            })
            .sum();
        let per_visit: u64 = Tail::ALL
            .iter()
            .map(|&t| 4 * u64::from(self.tail_width(t)) * u64::from(self.conv_k - 1 + self.spare))
            .sum();
        kv + per_visit * self.full.len() as u64
    }
}

/// What the store is in the middle of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Idle,
    /// Up to `spare` tentative rows (`Store::staged[4·visit + tail]` once that tail's inputs are staged).
    Step {
        rows: u32,
    },
    Prefill {
        rows: u32,
    },
}

/// Default minimum shared prefix length (tokens) to promote a cross-slot fork into a
/// read-only [`SharedPrefix`] instead of copying full-KV rows.
pub const SHARED_PREFIX_MIN_TOKENS: u32 = 4096;

#[derive(Clone)]
struct SharedVisitKv<B: Backend> {
    k: View<B>,
    v: View<B>,
    scales: Option<(View<B>, View<B>)>,
}

/// Immutable, ref-counted `[0..len)` prefix of the full-attention visits' K/V (and Q8 scales).
/// Shared across slots via `Arc<SharedPrefix<B>>` so `C` slots store `1 × prefix + C × delta`
/// and Phase A attention reads the shared `[0..len)` KV bytes once per batch.
pub struct SharedPrefix<B: Backend> {
    id: u64,
    len: u32,
    kv_width: u32,
    elem: Elem,
    full: Vec<bool>,
    visits: Vec<Option<SharedVisitKv<B>>>,
    bytes: u64,
}

impl<B: Backend> SharedPrefix<B> {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn elem(&self) -> Elem {
        self.elem
    }

    pub fn kv_width(&self) -> u32 {
        self.kv_width
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Full-visit K/V source for `[0..len)` (`origin = 0, cap = len`), or `None` for sliding visits.
    pub fn kv_src(&self, v: usize) -> Option<KvSrc<B>> {
        let vis = self.visits.get(v)?.as_ref()?;
        Some(KvSrc {
            k: vis.k.clone(),
            v: vis.v.clone(),
            cap: self.len,
            origin: 0,
            scales: vis.scales.as_ref().map(|(ks, vs)| Q8Scales {
                k: ks.clone(),
                v: vs.clone(),
                group: store8::group(self.kv_width),
            }),
        })
    }

    /// Promotes `[0..len)` of `src`'s full-attention visits into an immutable [`SharedPrefix<B>`].
    pub fn promote_from(
        kit: &Kit<B>,
        batch: &mut B::Batch,
        src: &Store<B>,
        len: u32,
        id: u64,
    ) -> Result<Arc<SharedPrefix<B>>> {
        if src.mode != Mode::Idle || len == 0 || len > src.len {
            return Err(shape(format!(
                "promote SharedPrefix len {len} from store len {} ({:?})",
                src.len, src.mode
            )));
        }
        let b = kit.backend();
        let w = u64::from(src.spec.kv_width);
        let kv_elems = u64::from(len) * w;
        let sc_elems =
            u64::from(len) * u64::from(src.spec.kv_width / store8::group(src.spec.kv_width));
        let mut visits = Vec::with_capacity(src.spec.full.len());
        for (v, &full) in src.spec.full.iter().enumerate() {
            if !full {
                visits.push(None);
                continue;
            }
            let dk = alloc(b.as_ref(), src.spec.elem, kv_elems)?;
            let dv = alloc(b.as_ref(), src.spec.elem, kv_elems)?;
            let d_scales = if src.spec.q8() {
                Some((
                    alloc(b.as_ref(), Elem::F32, sc_elems)?,
                    alloc(b.as_ref(), Elem::F32, sc_elems)?,
                ))
            } else {
                None
            };
            copy_full_visit_prefix(
                kit,
                batch,
                src,
                v,
                &dk,
                &dv,
                d_scales.as_ref().map(|(k, v)| (k, v)),
                len,
            )?;
            visits.push(Some(SharedVisitKv {
                k: dk,
                v: dv,
                scales: d_scales,
            }));
        }
        let bytes = src.full_rows_bytes(len);
        Ok(Arc::new(SharedPrefix {
            id,
            len,
            kv_width: src.spec.kv_width,
            elem: src.spec.elem,
            full: src.spec.full.clone(),
            visits,
            bytes,
        }))
    }
}

/// Weak-referenced cache of live [`SharedPrefix`] entries with an optional total byte cap.
/// Because entries are held as [`Weak`], dropping or clearing all slots referencing a prefix
/// immediately releases its device buffers.
pub struct SharedPrefixBank<B: Backend, K = [u8; 32]> {
    next_id: u64,
    max_bytes: Option<u64>,
    entries: HashMap<K, Weak<SharedPrefix<B>>>,
}

impl<B: Backend, K: Eq + Hash> SharedPrefixBank<B, K> {
    pub fn new(max_bytes: Option<u64>) -> Self {
        Self {
            next_id: 1,
            max_bytes,
            entries: HashMap::new(),
        }
    }

    pub fn next_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    pub fn set_max_bytes(&mut self, max_bytes: Option<u64>) {
        self.max_bytes = max_bytes;
    }

    pub fn max_bytes(&self) -> Option<u64> {
        self.max_bytes
    }

    pub fn prune(&mut self) {
        self.entries.retain(|_, w| w.strong_count() > 0);
    }

    pub fn live_count(&mut self) -> usize {
        self.prune();
        self.entries.len()
    }

    pub fn live_bytes(&mut self) -> u64 {
        self.prune();
        let mut seen = HashSet::new();
        let mut total = 0u64;
        for w in self.entries.values() {
            if let Some(sp) = w.upgrade()
                && seen.insert(sp.id)
            {
                total = total.saturating_add(sp.bytes);
            }
        }
        total
    }

    pub fn get(&mut self, key: &K) -> Option<Arc<SharedPrefix<B>>> {
        match self.entries.get(key).and_then(Weak::upgrade) {
            Some(sp) => Some(sp),
            None => {
                self.entries.remove(key);
                None
            }
        }
    }

    pub fn insert(&mut self, key: K, sp: &Arc<SharedPrefix<B>>) {
        self.prune();
        self.entries.insert(key, Arc::downgrade(sp));
    }

    pub fn can_fit(&mut self, extra_bytes: u64) -> bool {
        match self.max_bytes {
            None => true,
            Some(cap) => self.live_bytes().saturating_add(extra_bytes) <= cap,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_full_visit_prefix<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    src: &Store<B>,
    v: usize,
    dk: &View<B>,
    dv: &View<B>,
    d_scales: Option<(&View<B>, &View<B>)>,
    len: u32,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let w = u64::from(src.spec.kv_width);
    let sc_w = u64::from(src.spec.kv_width / store8::group(src.spec.kv_width));
    let shared_take = len.min(src.shared_len);
    if shared_take > 0 {
        let sp = src
            .shared
            .as_ref()
            .expect("shared_len > 0 requires shared prefix");
        let vis = sp.visits[v].as_ref().expect("full visit has SharedVisitKv");
        let kv_elems = u64::from(shared_take) * w;
        kit.ops
            .copy(batch, &vis.k.slice(0, kv_elems), &dk.slice(0, kv_elems))?;
        kit.ops
            .copy(batch, &vis.v.slice(0, kv_elems), &dv.slice(0, kv_elems))?;
        if let (Some((sks, svs)), Some((dks, dvs))) = (&vis.scales, d_scales) {
            let sc_elems = u64::from(shared_take) * sc_w;
            kit.ops
                .copy(batch, &sks.slice(0, sc_elems), &dks.slice(0, sc_elems))?;
            kit.ops
                .copy(batch, &svs.slice(0, sc_elems), &dvs.slice(0, sc_elems))?;
        }
    }
    if len > shared_take {
        let priv_rows = u64::from(len - shared_take);
        let dst_off = u64::from(shared_take) * w;
        let src_off = u64::from(shared_take - src.private_origin) * w;
        let kv_elems = priv_rows * w;
        let (sk, sv) = &src.kv[v];
        kit.ops.copy(
            batch,
            &sk.slice(src_off, kv_elems),
            &dk.slice(dst_off, kv_elems),
        )?;
        kit.ops.copy(
            batch,
            &sv.slice(src_off, kv_elems),
            &dv.slice(dst_off, kv_elems),
        )?;
        if let (Some((sks, svs)), Some((dks, dvs))) = (&src.scales[v], d_scales) {
            let sc_dst_off = u64::from(shared_take) * sc_w;
            let sc_src_off = u64::from(shared_take - src.private_origin) * sc_w;
            let sc_elems = priv_rows * sc_w;
            kit.ops.copy(
                batch,
                &sks.slice(sc_src_off, sc_elems),
                &dks.slice(sc_dst_off, sc_elems),
            )?;
            kit.ops.copy(
                batch,
                &svs.slice(sc_src_off, sc_elems),
                &dvs.slice(sc_dst_off, sc_elems),
            )?;
        }
    }
    Ok(())
}

/// One slot's K/V store, rings and tails.
pub struct Store<B: Backend> {
    spec: StoreSpec,
    len: u32,
    mode: Mode,
    staged: Vec<bool>,
    /// Immutable shared prefix `[0..shared_len)` for full visits, if attached.
    shared: Option<Arc<SharedPrefix<B>>>,
    /// Logical token count read from `shared` (`0 <= private_origin <= shared_len <= len`).
    shared_len: u32,
    /// Logical position stored at physical row 0 of `kv[v]` on full visits (`0` or `P`).
    private_origin: u32,
    /// Per visit: K and V, `[capacity][kv_width]` (full) or `[ring_rows][kv_width]` (sliding).
    kv: Vec<(View<B>, View<B>)>,
    /// Per visit, the 8-bit store's K and V scales (full visits of a U8 store only).
    scales: Vec<Option<(View<B>, View<B>)>>,
    /// Four contiguous slabs `[visits][conv_k - 1][width]` F32, one per [`Tail`] kind (T21 batched commit).
    tails_slab: [View<B>; 4],
    /// Four contiguous slabs `[visits][spare][width]` F32, one per [`Tail`] kind.
    pending_slab: [View<B>; 4],
    /// Per visit and tail: F32 `[conv_k − 1][width]` slices into `tails_slab`.
    tails: Vec<[View<B>; 4]>,
    /// Per visit and tail: F32 `[spare][width]` slices into `pending_slab`.
    pending: Vec<[View<B>; 4]>,
}

fn alloc<B: Backend>(b: &B, elem: Elem, len: u64) -> Result<View<B>> {
    let buf = b.alloc((len * elem.size() as u64).max(4), BufKind::Scratch)?;
    Ok(View::new(buf, elem, len))
}

fn bits<B: Backend>(v: &View<B>) -> View<B> {
    let mut w = v.clone();
    w.elem = match v.elem.size() {
        2 => Elem::U16,
        _ => Elem::U32,
    };
    w
}

impl<B: Backend> Store<B> {
    /// A zeroed store (`BufKind::Scratch` accounting): tails start at zero, as a new context's do.
    pub fn new(backend: &B, spec: StoreSpec) -> Result<Store<B>> {
        if spec.full.is_empty()
            || spec.kv_width == 0
            || spec.hidden == 0
            || !(2..=crate::small::MAX_CONV_K).contains(&spec.conv_k)
            || spec.window == 0
            || spec.spare == 0
            || spec.capacity == 0
            || !matches!(spec.elem, Elem::BF16 | Elem::F16 | Elem::F32 | Elem::U8)
            || (spec.elem == Elem::U8
                && !spec.kv_width.is_multiple_of(store8::group(spec.kv_width)))
        {
            return Err(shape(format!("store spec {spec:?}")));
        }
        let nvisits = spec.full.len();
        let w = u64::from(spec.kv_width);
        let mut kv = Vec::with_capacity(nvisits);
        let mut scales = Vec::with_capacity(nvisits);
        for &f in &spec.full {
            let rows = u64::from(if f { spec.capacity } else { spec.ring_rows() });
            let elem = if f { spec.elem } else { spec.ring_elem() };
            kv.push((
                alloc(backend, elem, rows * w)?,
                alloc(backend, elem, rows * w)?,
            ));
            scales.push(if f && spec.q8() {
                let n = rows * w / u64::from(store8::group(spec.kv_width));
                Some((alloc(backend, Elem::F32, n)?, alloc(backend, Elem::F32, n)?))
            } else {
                None
            });
        }
        let mk_slabs = |rows_per_visit: u32| -> Result<[View<B>; 4]> {
            let v: Vec<View<B>> = Tail::ALL
                .iter()
                .map(|&t| {
                    alloc(
                        backend,
                        Elem::F32,
                        nvisits as u64 * u64::from(rows_per_visit) * u64::from(spec.tail_width(t)),
                    )
                })
                .collect::<Result<_>>()?;
            Ok(v.try_into().unwrap_or_else(|_| unreachable!()))
        };
        let tails_slab = mk_slabs(spec.conv_k - 1)?;
        let pending_slab = mk_slabs(spec.spare)?;
        let mut tails = Vec::with_capacity(nvisits);
        let mut pending = Vec::with_capacity(nvisits);
        for v in 0..nvisits {
            let tv: [View<B>; 4] = std::array::from_fn(|ti| {
                let len = u64::from(spec.conv_k - 1) * u64::from(spec.tail_width(Tail::ALL[ti]));
                tails_slab[ti].slice(v as u64 * len, len)
            });
            let pv: [View<B>; 4] = std::array::from_fn(|ti| {
                let len = u64::from(spec.spare) * u64::from(spec.tail_width(Tail::ALL[ti]));
                pending_slab[ti].slice(v as u64 * len, len)
            });
            tails.push(tv);
            pending.push(pv);
        }
        Ok(Store {
            staged: vec![false; nvisits * 4],
            spec,
            len: 0,
            mode: Mode::Idle,
            shared: None,
            shared_len: 0,
            private_origin: 0,
            kv,
            scales,
            tails_slab,
            pending_slab,
            tails,
            pending,
        })
    }

    pub fn spec(&self) -> &StoreSpec {
        &self.spec
    }

    /// Committed rows (tokens in the context).
    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Rows of the open step or prefill (0 when idle).
    pub fn open_rows(&self) -> u32 {
        match self.mode {
            Mode::Idle => 0,
            Mode::Step { rows } | Mode::Prefill { rows } => rows,
        }
    }

    fn visit(&self, v: usize) -> Result<()> {
        if v >= self.spec.full.len() {
            return Err(shape(format!("visit {v} of {}", self.spec.full.len())));
        }
        Ok(())
    }

    /// Opens a step of `rows` (1..=spare) tentative rows at positions `len ..`; returns `len` (the first position).
    pub fn begin_step(&mut self, rows: u32) -> Result<u32> {
        self.open(rows, rows <= self.spec.spare, Mode::Step { rows })
    }

    /// Opens a prefill of `rows` (1..=4,096) rows at positions `len ..`; returns `len`.
    pub fn begin_prefill(&mut self, rows: u32) -> Result<u32> {
        self.open(rows, rows <= MAX_PREFILL_ROWS, Mode::Prefill { rows })
    }

    fn open(&mut self, rows: u32, fits: bool, mode: Mode) -> Result<u32> {
        if self.mode != Mode::Idle
            || rows == 0
            || !fits
            || u64::from(self.len) + u64::from(rows) > u64::from(self.spec.capacity)
        {
            return Err(shape(format!(
                "open {rows} rows at {} ({:?}, capacity {})",
                self.len, self.mode, self.spec.capacity
            )));
        }
        self.mode = mode;
        self.staged.fill(false);
        Ok(self.len)
    }

    /// Writes the open rows' K and V (`[rows][kv_width]` each, any float type: the finished `k` and `v` of §5.4) into
    /// visit `v`'s store in its format, and returns the source the attention of these rows must read (EI-D9).
    pub fn put(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        k_rows: &View<B>,
        v_rows: &View<B>,
    ) -> Result<KvSrc<B>> {
        self.visit(v)?;
        let (rows, prefill) = match self.mode {
            Mode::Idle => return Err(shape("put with no open step".into())),
            Mode::Step { rows } => (rows, false),
            Mode::Prefill { rows } => (rows, true),
        };
        let w = self.spec.kv_width;
        let n = u64::from(rows) * u64::from(w);
        float("k rows", k_rows, n)?;
        float("v rows", v_rows, n)?;
        let (ks, vs) = &self.kv[v];
        let full = self.spec.full[v];
        let ring = self.spec.ring_rows();
        let full_origin = self.private_origin;
        if let Some((ksc, vsc)) = &self.scales[v] {
            // The 8-bit store (full visits): codes and scales first, then the attention reads them (EI-D9).
            let cap = self.spec.capacity;
            store8::put(
                kit,
                batch,
                k_rows,
                v_rows,
                rows,
                w,
                self.len,
                (ks, vs, ksc, vsc),
                cap,
                full_origin,
            )?;
            return Ok(KvSrc {
                k: ks.clone(),
                v: vs.clone(),
                cap,
                origin: full_origin,
                scales: Some(Q8Scales {
                    k: ksc.clone(),
                    v: vsc.clone(),
                    group: store8::group(w),
                }),
            });
        }
        if full || !prefill {
            let cap = if full { self.spec.capacity } else { ring };
            let origin = if full { full_origin } else { 0 };
            self.put_rows(kit, batch, k_rows, v_rows, rows, ks, vs, cap, origin)?;
            return Ok(KvSrc {
                k: ks.clone(),
                v: vs.clone(),
                cap,
                origin,
                scales: None,
            });
        }
        // Sliding prefill: staging = the committed window's rows, then the new rows.
        let origin = (self.len + 1).saturating_sub(self.spec.window);
        let cap = self.len - origin + rows;
        let re = self.spec.ring_elem();
        let sk = kit.scratch(batch, re, u64::from(cap) * u64::from(w))?;
        let sv = kit.scratch(batch, re, u64::from(cap) * u64::from(w))?;
        if self.len > origin {
            self.copy_rows(
                kit,
                batch,
                (ks, vs, ring, 0),
                (&sk, &sv, cap, origin),
                origin,
                self.len - origin,
            )?;
        }
        self.put_rows(kit, batch, k_rows, v_rows, rows, &sk, &sv, cap, origin)?;
        // The ring gets the same bytes for the rows it keeps.
        let end = self.len + rows;
        let first = self.len.max(end.saturating_sub(self.spec.window));
        self.copy_rows(
            kit,
            batch,
            (&sk, &sv, cap, origin),
            (ks, vs, ring, 0),
            first,
            end - first,
        )?;
        Ok(KvSrc {
            k: sk,
            v: sv,
            cap,
            origin,
            scales: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn put_rows(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        k_rows: &View<B>,
        v_rows: &View<B>,
        rows: u32,
        ks: &View<B>,
        vs: &View<B>,
        cap: u32,
        origin: u32,
    ) -> Result<()> {
        let w = self.spec.kv_width;
        let n = count("kv put", u64::from(rows) * u64::from(w))?;
        KV_PUT.run(
            kit,
            batch,
            &[("StT", ty(ks.elem))],
            &[
                Arg::Buf(k_rows),
                Arg::Buf(v_rows),
                Arg::scalar_u32(n),
                Arg::scalar_u32(w),
                Arg::scalar_u32(self.len),
                Arg::scalar_u32(cap),
                Arg::scalar_u32(origin),
            ],
            &[ks, vs],
            [n, 1, 1],
            [256, 1, 1],
        )
    }

    /// True if visit `v` uses the 8-bit K/V store (cannot use the non-Q8 fused `put_finish`).
    pub fn visit_is_q8(&self, v: usize) -> bool {
        self.scales.get(v).is_some_and(Option::is_some)
    }

    /// True if visit `v` uses an FP32 K/V store (callers keep `Q` in FP32).
    pub fn visit_is_f32(&self, v: usize) -> bool {
        self.kv.get(v).is_some_and(|(k, _)| k.elem == Elem::F32)
    }

    /// Fused `l2_clip(kc)` + `rms_per_head(vc)` + `Store::put` in one launch for BF16/F32 visits with `hd <= 128`
    /// (bit-identical to the three separate calls; eliminates 2 launches + 1 barrier + `vn` scratch buffer per visit,
    /// T21).
    #[allow(clippy::too_many_arguments)]
    pub fn put_finish(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        kc: &View<B>,
        vc: &View<B>,
        hkv: u32,
        hd: u32,
        qk_clip: f32,
        eps: f32,
    ) -> Result<KvSrc<B>> {
        self.visit(v)?;
        let (rows, prefill) = match self.mode {
            Mode::Idle => return Err(shape("put_finish with no open step".into())),
            Mode::Step { rows } => (rows, false),
            Mode::Prefill { rows } => (rows, true),
        };
        let w = self.spec.kv_width;
        let n = u64::from(rows) * u64::from(w);
        float("kc", kc, n)?;
        float("vc", vc, n)?;
        let (ks, vs) = &self.kv[v];
        let full = self.spec.full[v];
        let ring = self.spec.ring_rows();
        let launch_finish = |batch: &mut B::Batch,
                             dk: &View<B>,
                             dv: &View<B>,
                             cap: u32,
                             origin: u32|
         -> Result<()> {
            KV_FINISH_PUT.run(
                kit,
                batch,
                &[("StT", ty(dk.elem))],
                &[
                    Arg::Buf(kc),
                    Arg::Buf(vc),
                    Arg::scalar_u32(hkv),
                    Arg::scalar_u32(hd),
                    Arg::scalar_f32(qk_clip),
                    Arg::scalar_f32(eps),
                    Arg::scalar_u32(self.len),
                    Arg::scalar_u32(cap),
                    Arg::scalar_u32(origin),
                ],
                &[dk, dv],
                [count("kv finish put", u64::from(hkv) * 128)?, rows, 2],
                [128, 1, 1],
            )
        };
        if full || !prefill {
            let cap = if full { self.spec.capacity } else { ring };
            let origin = if full { self.private_origin } else { 0 };
            launch_finish(batch, ks, vs, cap, origin)?;
            return Ok(KvSrc {
                k: ks.clone(),
                v: vs.clone(),
                cap,
                origin,
                scales: None,
            });
        }
        let origin = (self.len + 1).saturating_sub(self.spec.window);
        let cap = self.len - origin + rows;
        let re = self.spec.ring_elem();
        let sk = kit.scratch(batch, re, u64::from(cap) * u64::from(w))?;
        let sv = kit.scratch(batch, re, u64::from(cap) * u64::from(w))?;
        if self.len > origin {
            self.copy_rows(
                kit,
                batch,
                (ks, vs, ring, 0),
                (&sk, &sv, cap, origin),
                origin,
                self.len - origin,
            )?;
        }
        launch_finish(batch, &sk, &sv, cap, origin)?;
        let end = self.len + rows;
        let first = self.len.max(end.saturating_sub(self.spec.window));
        self.copy_rows(
            kit,
            batch,
            (&sk, &sv, cap, origin),
            (ks, vs, ring, 0),
            first,
            end - first,
        )?;
        Ok(KvSrc {
            k: sk,
            v: sv,
            cap,
            origin,
            scales: None,
        })
    }

    /// Fused K & V `short_conv` (static or dynamic, with `Mode::Step` pending staging) + K L2-clip + V unit RMS
    /// per head + BF16/F32 or Q8 store write into ONE dispatch (eliminates 2 dispatches, 1 barrier, and intermediate
    /// `kc`/`vc` buffers per visit, T21).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_put(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        kp: &View<B>,
        vp: &View<B>,
        kw: &View<B>,
        vw: &View<B>,
        dyn_proj: Option<(&View<B>, &View<B>)>,
        hkv: u32,
        hd: u32,
        qk_clip: f32,
        eps: f32,
    ) -> Result<KvSrc<B>> {
        self.conv_put_tree(
            kit, batch, v, kp, vp, kw, vw, dyn_proj, None, hkv, hd, qk_clip, eps,
        )
    }

    /// [`Store::conv_put`] with optional tree parent indices `conv_src` (`I32 [16 * 3]`, T21 F4).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_put_tree(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        kp: &View<B>,
        vp: &View<B>,
        kw: &View<B>,
        vw: &View<B>,
        dyn_proj: Option<(&View<B>, &View<B>)>,
        conv_src: Option<&View<B>>,
        hkv: u32,
        hd: u32,
        qk_clip: f32,
        eps: f32,
    ) -> Result<KvSrc<B>> {
        self.visit(v)?;
        let (rows, prefill) = match self.mode {
            Mode::Idle => return Err(shape("conv_put with no open step".into())),
            Mode::Step { rows } => (rows, false),
            Mode::Prefill { rows } => (rows, true),
        };
        let w = self.spec.kv_width;
        let k_len = self.spec.conv_k;
        if hkv == 0 || hd == 0 || hd > 128 || u64::from(hkv) * u64::from(hd) != u64::from(w) {
            return Err(shape(format!(
                "conv_put geometry {hkv}x{hd} for kv_width {w}"
            )));
        }
        if self.scales[v].is_some() && hd != store8::group(w) {
            return Err(shape(format!(
                "conv_put Q8 requires hd ({hd}) == store8 group ({})",
                store8::group(w)
            )));
        }
        let n = u64::from(rows) * u64::from(w);
        exact("kp", kp, Elem::F32, n)?;
        exact("vp", vp, Elem::F32, n)?;
        let dynamic = dyn_proj.is_some();
        let (k_proj, v_proj) = dyn_proj.unwrap_or((kp, vp));
        let is_tree = conv_src.is_some();
        let cs_view = conv_src.unwrap_or(kp);
        let stage = !prefill;
        let k_tail = self.tails[v][Tail::KIn as usize].clone();
        let v_tail = self.tails[v][Tail::VIn as usize].clone();
        let k_pend_opt = stage.then(|| self.pending[v][Tail::KIn as usize].slice(0, n));
        let v_pend_opt = stage.then(|| self.pending[v][Tail::VIn as usize].slice(0, n));
        let full = self.spec.full[v];
        let ring = self.spec.ring_rows();
        let (ks, vs) = (self.kv[v].0.clone(), self.kv[v].1.clone());
        let div = crate::small::conv_div(dynamic, k_len);
        let launch_cp = |batch: &mut B::Batch,
                         dk: &View<B>,
                         dv: &View<B>,
                         cap: u32,
                         origin: u32|
         -> Result<()> {
            let kpv = k_pend_opt.as_ref().unwrap_or(dk);
            let vpv = v_pend_opt.as_ref().unwrap_or(dv);
            KV_CONV_PUT.run(
                kit,
                batch,
                &[
                    ("WT", ty(kw.elem)),
                    ("StT", ty(dk.elem)),
                    ("PendT", ty(kpv.elem)),
                    ("DYN", gpu_rt::TemplateValue::Bool(dynamic)),
                    ("STAGE", gpu_rt::TemplateValue::Bool(stage)),
                    ("TREE", gpu_rt::TemplateValue::Bool(is_tree)),
                ],
                &[
                    Arg::Buf(&k_tail),
                    Arg::Buf(&v_tail),
                    Arg::Buf(kp),
                    Arg::Buf(vp),
                    Arg::Buf(kw),
                    Arg::Buf(vw),
                    Arg::Buf(k_proj),
                    Arg::Buf(v_proj),
                    Arg::Buf(cs_view),
                    Arg::scalar_u32(hkv),
                    Arg::scalar_u32(hd),
                    Arg::scalar_u32(k_len),
                    Arg::scalar_f32(div),
                    Arg::scalar_f32(qk_clip),
                    Arg::scalar_f32(eps),
                    Arg::scalar_u32(self.len),
                    Arg::scalar_u32(cap),
                    Arg::scalar_u32(origin),
                ],
                &[dk, dv, kpv, vpv],
                [count("kv conv put", u64::from(hkv) * 128)?, rows, 2],
                [128, 1, 1],
            )
        };
        let src = if let Some((ksc, vsc)) = self.scales[v].clone() {
            let cap = self.spec.capacity;
            let origin = self.private_origin;
            let kpv = k_pend_opt.as_ref().unwrap_or(&ks);
            let vpv = v_pend_opt.as_ref().unwrap_or(&vs);
            KV_CONV_PUT_Q8.run(
                kit,
                batch,
                &[
                    ("WT", ty(kw.elem)),
                    ("PendT", ty(kpv.elem)),
                    ("DYN", gpu_rt::TemplateValue::Bool(dynamic)),
                    ("STAGE", gpu_rt::TemplateValue::Bool(stage)),
                    ("TREE", gpu_rt::TemplateValue::Bool(is_tree)),
                ],
                &[
                    Arg::Buf(&k_tail),
                    Arg::Buf(&v_tail),
                    Arg::Buf(kp),
                    Arg::Buf(vp),
                    Arg::Buf(kw),
                    Arg::Buf(vw),
                    Arg::Buf(k_proj),
                    Arg::Buf(v_proj),
                    Arg::Buf(cs_view),
                    Arg::scalar_u32(hkv),
                    Arg::scalar_u32(hd),
                    Arg::scalar_u32(k_len),
                    Arg::scalar_f32(div),
                    Arg::scalar_f32(qk_clip),
                    Arg::scalar_f32(eps),
                    Arg::scalar_u32(self.len),
                    Arg::scalar_u32(cap),
                    Arg::scalar_u32(origin),
                ],
                &[&ks, &vs, &ksc, &vsc, kpv, vpv],
                [count("kv conv put q8", u64::from(hkv) * 128)?, rows, 2],
                [128, 1, 1],
            )?;
            KvSrc {
                k: ks,
                v: vs,
                cap,
                origin,
                scales: Some(Q8Scales {
                    k: ksc,
                    v: vsc,
                    group: hd,
                }),
            }
        } else if full || !prefill {
            let cap = if full { self.spec.capacity } else { ring };
            let origin = if full { self.private_origin } else { 0 };
            launch_cp(batch, &ks, &vs, cap, origin)?;
            KvSrc {
                k: ks,
                v: vs,
                cap,
                origin,
                scales: None,
            }
        } else {
            let origin = (self.len + 1).saturating_sub(self.spec.window);
            let cap = self.len - origin + rows;
            let re = self.spec.ring_elem();
            let sk = kit.scratch(batch, re, u64::from(cap) * u64::from(w))?;
            let sv = kit.scratch(batch, re, u64::from(cap) * u64::from(w))?;
            if self.len > origin {
                self.copy_rows(
                    kit,
                    batch,
                    (&ks, &vs, ring, 0),
                    (&sk, &sv, cap, origin),
                    origin,
                    self.len - origin,
                )?;
            }
            launch_cp(batch, &sk, &sv, cap, origin)?;
            let end = self.len + rows;
            let first = self.len.max(end.saturating_sub(self.spec.window));
            self.copy_rows(
                kit,
                batch,
                (&sk, &sv, cap, origin),
                (&ks, &vs, ring, 0),
                first,
                end - first,
            )?;
            KvSrc {
                k: sk,
                v: sv,
                cap,
                origin,
                scales: None,
            }
        };
        if stage {
            self.staged[v * 4 + Tail::KIn as usize] = true;
            self.staged[v * 4 + Tail::VIn as usize] = true;
        } else {
            tail_advance(kit, batch, &k_tail, kp, rows, w, k_len)?;
            tail_advance(kit, batch, &v_tail, vp, rows, w, k_len)?;
        }
        Ok(src)
    }

    /// Bit copy of positions `p0 .. p0 + n` between two layouts `(k, v, cap, origin)`.
    #[allow(clippy::type_complexity)]
    fn copy_rows(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        src: (&View<B>, &View<B>, u32, u32),
        dst: (&View<B>, &View<B>, u32, u32),
        p0: u32,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let w = self.spec.kv_width;
        let cnt = count("kv copy", u64::from(n) * u64::from(w))?;
        let (sk, sv, dk, dv) = (bits(src.0), bits(src.1), bits(dst.0), bits(dst.1));
        KV_COPY.run(
            kit,
            batch,
            &[],
            &[
                Arg::Buf(&sk),
                Arg::Buf(&sv),
                Arg::scalar_u32(cnt),
                Arg::scalar_u32(w),
                Arg::scalar_u32(p0),
                Arg::scalar_u32(src.3),
                Arg::scalar_u32(src.2),
                Arg::scalar_u32(dst.3),
                Arg::scalar_u32(dst.2),
            ],
            &[&dk, &dv],
            [cnt, 1, 1],
            [256, 1, 1],
        )
    }

    /// The source a visit's attention reads outside a step (the committed rows): the full store or the ring.
    pub fn src(&self, v: usize) -> Result<KvSrc<B>> {
        self.visit(v)?;
        let (k, vv) = &self.kv[v];
        let full = self.spec.full[v];
        Ok(KvSrc {
            k: k.clone(),
            v: vv.clone(),
            cap: if full {
                self.spec.capacity
            } else {
                self.spec.ring_rows()
            },
            origin: if full { self.private_origin } else { 0 },
            scales: self.scales[v].as_ref().map(|(k, v)| Q8Scales {
                k: k.clone(),
                v: v.clone(),
                group: store8::group(self.spec.kv_width),
            }),
        })
    }

    /// Logical token count backed by the attached immutable [`SharedPrefix`], if any.
    pub fn shared_len(&self) -> u32 {
        self.shared_len
    }

    /// Logical position stored at row 0 of private `kv[v]` on full visits (`0` or `P`).
    pub fn private_origin(&self) -> u32 {
        self.private_origin
    }

    /// `(shared_id, shared_len)` if a [`SharedPrefix`] is attached with `shared_len > 0`.
    pub fn shared_prefix(&self) -> Option<(u64, u32)> {
        self.shared
            .as_ref()
            .filter(|_| self.shared_len > 0)
            .map(|sp| (sp.id, self.shared_len))
    }

    /// Returns the attached `Arc<SharedPrefix>` if its full length equals `len` and `shared_len == len`.
    pub fn shared_prefix_exact(&self, len: u32) -> Option<Arc<SharedPrefix<B>>> {
        self.shared
            .as_ref()
            .filter(|sp| sp.len == len && self.shared_len == len)
            .cloned()
    }

    /// `(shared_id, shared_len, KvSrc)` for full visit `v` when a [`SharedPrefix`] is attached.
    pub fn shared_kv_src(&self, v: usize) -> Option<(u64, u32, KvSrc<B>)> {
        if self.shared_len == 0 || !self.spec.full.get(v).copied().unwrap_or(false) {
            return None;
        }
        let sp = self.shared.as_ref()?;
        let src = sp.kv_src(v)?;
        Some((sp.id, self.shared_len, src))
    }

    /// Attaches an immutable [`SharedPrefix`] (`[0..P)`) to an idle destination store without
    /// copying `[0..P)` full-KV rows. Subsequent writes at `pos >= P` go into `self.kv` at
    /// local row `pos - P` (`private_origin = P`). The caller must restore sliding rings and
    /// conv tails at `P` before the next forward.
    pub fn attach_shared_fork(&mut self, sp: Arc<SharedPrefix<B>>) -> Result<()> {
        if self.mode != Mode::Idle {
            return Err(shape(format!(
                "attach_shared_fork with open store ({:?})",
                self.mode
            )));
        }
        if self.spec.full != sp.full
            || self.spec.kv_width != sp.kv_width
            || self.spec.elem != sp.elem
        {
            return Err(shape(
                "attach_shared_fork between mismatched store specs".into(),
            ));
        }
        if sp.len == 0 || sp.len > self.spec.capacity {
            return Err(shape(format!(
                "attach_shared_fork len {} out of bounds (capacity {})",
                sp.len, self.spec.capacity
            )));
        }
        let p = sp.len;
        self.shared = Some(sp);
        self.shared_len = p;
        self.private_origin = p;
        self.len = p;
        self.staged.fill(false);
        Ok(())
    }

    /// Attaches `sp` (`[0..P)`, promoted from `self`) in-place onto `self` without moving
    /// existing private rows `[P..len)`. If `self.len == P`, switches `private_origin = P`
    /// with zero copy; if `self.len > P`, preserves `self.private_origin`.
    pub fn attach_shared_in_place(&mut self, sp: Arc<SharedPrefix<B>>) -> Result<()> {
        if self.mode != Mode::Idle {
            return Err(shape(format!(
                "attach_shared_in_place with open store ({:?})",
                self.mode
            )));
        }
        if self.spec.full != sp.full
            || self.spec.kv_width != sp.kv_width
            || self.spec.elem != sp.elem
        {
            return Err(shape(
                "attach_shared_in_place between mismatched store specs".into(),
            ));
        }
        if sp.len == 0 || sp.len > self.len || self.private_origin > sp.len {
            return Err(shape(format!(
                "attach_shared_in_place len {} invalid for store len {} (private_origin {})",
                sp.len, self.len, self.private_origin
            )));
        }
        let p = sp.len;
        if self.len == p {
            self.private_origin = p;
        }
        self.shared = Some(sp);
        self.shared_len = p;
        Ok(())
    }

    /// Detaches any shared prefix without touching tails or rings.
    pub fn drop_shared(&mut self) {
        self.shared = None;
        self.shared_len = 0;
        self.private_origin = 0;
    }

    /// The short conv of tail `t` of visit `v` over `[tail; x]` for the open rows (`x` `[rows][width]`, any float
    /// type), into `out`. In a step the inputs are staged for [`Store::commit`]; in a prefill the tail moves now.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        t: Tail,
        conv: Conv<'_, B>,
        x: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        self.conv_opt(kit, batch, v, t, conv, x, None, None, out)
    }

    /// [`Store::conv`] with optional tree parent indices `conv_src` (T21 F4).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_tree(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        t: Tail,
        conv: Conv<'_, B>,
        x: &View<B>,
        conv_src: Option<&View<B>>,
        out: &View<B>,
    ) -> Result<()> {
        self.conv_opt(kit, batch, v, t, conv, x, None, conv_src, out)
    }

    /// [`Store::conv`] with fused residual add `out = OutT(resid + conv)` (bit-identical to `conv` + `ops.add`,
    /// eliminating 1 launch + 1 barrier per call, T21).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_resid(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        t: Tail,
        conv: Conv<'_, B>,
        x: &View<B>,
        resid: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        self.conv_opt(kit, batch, v, t, conv, x, Some(resid), None, out)
    }

    /// [`Store::conv_resid`] with optional tree parent indices `conv_src` (T21 F4).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_resid_tree(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        t: Tail,
        conv: Conv<'_, B>,
        x: &View<B>,
        resid: &View<B>,
        conv_src: Option<&View<B>>,
        out: &View<B>,
    ) -> Result<()> {
        self.conv_opt(kit, batch, v, t, conv, x, Some(resid), conv_src, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_opt(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        t: Tail,
        conv: Conv<'_, B>,
        x: &View<B>,
        resid: Option<&View<B>>,
        conv_src: Option<&View<B>>,
        out: &View<B>,
    ) -> Result<()> {
        self.visit(v)?;
        let rows = self.open_rows();
        if rows == 0 {
            return Err(shape("conv with no open step".into()));
        }
        let c = self.spec.tail_width(t);
        let k = self.spec.conv_k;
        let tail = &self.tails[v][t as usize];
        match self.mode {
            Mode::Step { .. } => {
                let p = self.pending[v][t as usize].slice(0, u64::from(rows) * u64::from(c));
                short_conv_stage_resid_tree(
                    kit,
                    batch,
                    conv,
                    tail,
                    x,
                    rows,
                    c,
                    k,
                    out,
                    Some(&p),
                    resid,
                    conv_src,
                )?;
                self.staged[v * 4 + t as usize] = true;
            }
            Mode::Prefill { .. } => {
                short_conv_stage_resid_tree(
                    kit, batch, conv, tail, x, rows, c, k, out, None, resid, conv_src,
                )?;
                tail_advance(kit, batch, tail, x, rows, c, k)?;
            }
            Mode::Idle => unreachable!(),
        }
        Ok(())
    }

    /// Returns `(tail, pending_opt, rows)` for a fused conv kernel on `(v, t)` and marks `t` staged in `Mode::Step`.
    pub fn prepare_fused_conv(
        &mut self,
        v: usize,
        t: Tail,
    ) -> Result<(View<B>, Option<View<B>>, u32)> {
        self.visit(v)?;
        let rows = self.open_rows();
        if rows == 0 {
            return Err(shape("prepare_fused_conv with no open step".into()));
        }
        let c = self.spec.tail_width(t);
        let tail = self.tails[v][t as usize].clone();
        match self.mode {
            Mode::Step { .. } => {
                let p = self.pending[v][t as usize].slice(0, u64::from(rows) * u64::from(c));
                self.staged[v * 4 + t as usize] = true;
                Ok((tail, Some(p), rows))
            }
            Mode::Prefill { .. } => Ok((tail, None, rows)),
            Mode::Idle => unreachable!(),
        }
    }

    /// Advances tail `(v, t)` from `x` in `Mode::Prefill` after a fused conv kernel; no-op in `Mode::Step`.
    pub fn finish_fused_conv_prefill(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        v: usize,
        t: Tail,
        x: &View<B>,
    ) -> Result<()> {
        if let Mode::Prefill { rows } = self.mode {
            let c = self.spec.tail_width(t);
            tail_advance(
                kit,
                batch,
                &self.tails[v][t as usize],
                x,
                rows,
                c,
                self.spec.conv_k,
            )?;
        }
        Ok(())
    }

    /// Ends the open step or prefill keeping its first `rows` rows. A step keeps `0..=rows` of its rows (the
    /// drafter's `a + 1`): every staged tail becomes the last `conv_k − 1` inputs ending at the last kept row. A
    /// prefill keeps all its rows (`rows` must equal them).
    pub fn commit(&mut self, kit: &Kit<B>, batch: &mut B::Batch, rows: u32) -> Result<()> {
        match self.mode {
            Mode::Idle => Err(shape("commit with no open step".into())),
            Mode::Prefill { rows: n } => {
                if rows != n {
                    return Err(shape(format!("commit {rows} of a prefill of {n}")));
                }
                self.len += n;
                self.mode = Mode::Idle;
                Ok(())
            }
            Mode::Step { rows: n } => {
                if rows > n {
                    return Err(shape(format!("commit {rows} of a step of {n}")));
                }
                let nvisits = self.spec.full.len();
                let all4_staged = rows > 0 && self.staged.iter().all(|&s| s);
                if all4_staged {
                    tail_advance_all4_path(
                        kit,
                        batch,
                        &self.tails_slab,
                        &self.pending_slab,
                        None,
                        rows,
                        self.spec.kv_width,
                        self.spec.hidden,
                        self.spec.conv_k,
                        self.spec.spare,
                        nvisits as u32,
                    )?;
                } else if rows > 0 {
                    for t in Tail::ALL {
                        let ti = t as usize;
                        let all_staged = (0..nvisits).all(|v| self.staged[v * 4 + ti]);
                        if all_staged {
                            tail_advance_batch(
                                kit,
                                batch,
                                &self.tails_slab[ti],
                                &self.pending_slab[ti],
                                rows,
                                self.spec.tail_width(t),
                                self.spec.conv_k,
                                self.spec.spare,
                                nvisits as u32,
                            )?;
                        } else {
                            for v in 0..nvisits {
                                if self.staged[v * 4 + ti] {
                                    tail_advance(
                                        kit,
                                        batch,
                                        &self.tails[v][ti],
                                        &self.pending[v][ti],
                                        rows,
                                        self.spec.tail_width(t),
                                        self.spec.conv_k,
                                    )?;
                                }
                            }
                        }
                    }
                }
                self.len += rows;
                self.mode = Mode::Idle;
                Ok(())
            }
        }
    }

    /// Commits a non-contiguous accepted tree `path` (`path[d] >= d` in topological order, `len = keep <= rows`,
    /// uploaded to `path_view` as `U32`): compacts K/V (and Q8 scales) into contiguous slots `len .. len + keep`,
    /// advances all 4 conv tail slabs along `path`, and closes the step (T21 F4).
    /// When `path` is already `0..keep`, delegates directly to [`Self::commit`] with zero K/V copies.
    pub fn commit_path(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        path: &[u32],
        path_view: &View<B>,
    ) -> Result<()> {
        let keep = path.len() as u32;
        if path.iter().enumerate().all(|(d, &r)| r == d as u32) {
            return self.commit(kit, batch, keep);
        }
        let Mode::Step { rows: n } = self.mode else {
            return Err(shape("commit_path with no open step".into()));
        };
        if keep > n {
            return Err(shape(format!("commit_path {keep} of a step of {n}")));
        }
        for (d, &r) in path.iter().enumerate() {
            if r < d as u32 || r >= n {
                return Err(shape(format!(
                    "commit_path invalid entry path[{d}] = {r} (rows {n})"
                )));
            }
        }
        let nvisits = self.spec.full.len();
        let w = self.spec.kv_width;
        let ring = self.spec.ring_rows();
        // 1. Compact K/V (and Q8 scales if any) across all visits concurrently in one wave.
        for v in 0..nvisits {
            let full = self.spec.full[v];
            let cap = if full { self.spec.capacity } else { ring };
            let compact_pos0 = if full {
                self.len - self.private_origin
            } else {
                self.len
            };
            let (ks, vs) = &self.kv[v];
            KV_COMPACT_PATH.run(
                kit,
                batch,
                &[],
                &[
                    Arg::Buf(path_view),
                    Arg::scalar_u32(w),
                    Arg::scalar_u32(compact_pos0),
                    Arg::scalar_u32(cap),
                    Arg::scalar_u32(keep),
                ],
                &[ks, vs],
                [w, 1, 1],
                [256, 1, 1],
            )?;
            if let Some((ksc, vsc)) = &self.scales[v] {
                let sw = w / store8::group(w);
                KV_COMPACT_PATH.run(
                    kit,
                    batch,
                    &[],
                    &[
                        Arg::Buf(path_view),
                        Arg::scalar_u32(sw),
                        Arg::scalar_u32(compact_pos0),
                        Arg::scalar_u32(cap),
                        Arg::scalar_u32(keep),
                    ],
                    &[ksc, vsc],
                    [sw, 1, 1],
                    [64, 1, 1],
                )?;
            }
        }
        // 2. Advance all 4 conv tail slabs along `path` in 1 fused dispatch when all staged.
        if keep > 0 && self.staged.iter().all(|&s| s) {
            tail_advance_all4_path(
                kit,
                batch,
                &self.tails_slab,
                &self.pending_slab,
                Some(path_view),
                keep,
                self.spec.kv_width,
                self.spec.hidden,
                self.spec.conv_k,
                self.spec.spare,
                nvisits as u32,
            )?;
        } else if keep > 0 {
            for t in Tail::ALL {
                let ti = t as usize;
                let all_staged = (0..nvisits).all(|v| self.staged[v * 4 + ti]);
                if all_staged {
                    tail_advance_batch_path(
                        kit,
                        batch,
                        &self.tails_slab[ti],
                        &self.pending_slab[ti],
                        Some(path_view),
                        keep,
                        self.spec.tail_width(t),
                        self.spec.conv_k,
                        self.spec.spare,
                        nvisits as u32,
                    )?;
                }
            }
        }
        self.len += keep;
        self.mode = Mode::Idle;
        Ok(())
    }

    /// Cuts the context to `len` committed rows (prefix reuse, §6.3). Only the full store's length moves; its rows
    /// past `len` are dead and get overwritten. The rings and tails are **not** rewound: the caller restores them
    /// for position `len` (T17's checkpoints) before the next step.
    pub fn cut(&mut self, len: u32) -> Result<()> {
        if self.mode != Mode::Idle || len > self.len {
            return Err(shape(format!(
                "cut to {len} of {} ({:?})",
                self.len, self.mode
            )));
        }
        if len == 0 {
            self.drop_shared();
        } else if len < self.shared_len {
            self.shared_len = len;
            if self.private_origin > len {
                self.private_origin = len;
            }
        }
        self.len = len;
        Ok(())
    }

    /// Copies the full-attention K/V rows (and Q8 scales, if any) for positions `0..len` from `src`
    /// into `self` (bit copies, in `batch`) and sets `self.len = len`. Used for cross-slot prefix
    /// forks; the caller must restore the sliding rings and conv tails at `len` (from a checkpoint)
    /// in the same batch before the next forward.
    pub fn copy_prefix_from(
        &mut self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        src: &Store<B>,
        len: u32,
    ) -> Result<()> {
        if self.mode != Mode::Idle || src.mode != Mode::Idle {
            return Err(shape(format!(
                "copy_prefix_from with open store (dst {:?}, src {:?})",
                self.mode, src.mode
            )));
        }
        if self.spec.full != src.spec.full
            || self.spec.kv_width != src.spec.kv_width
            || self.spec.elem != src.spec.elem
        {
            return Err(shape(
                "copy_prefix_from between mismatched store specs".into(),
            ));
        }
        if len > src.len || len > self.spec.capacity {
            return Err(shape(format!(
                "copy_prefix_from len {len} exceeds src {} or dst capacity {}",
                src.len, self.spec.capacity
            )));
        }
        self.drop_shared();
        if len > 0 {
            for (v, &full) in self.spec.full.iter().enumerate() {
                if !full {
                    continue;
                }
                let (dk, dv) = &self.kv[v];
                let d_scales = self.scales[v].as_ref().map(|(k, v)| (k, v));
                copy_full_visit_prefix(kit, batch, src, v, dk, dv, d_scales, len)?;
            }
        }
        self.len = len;
        self.staged.fill(false);
        Ok(())
    }

    /// Back to an empty context without reallocating (T17b): length 0, nothing open, every tail zero (a new context's
    /// tails). Rows of the full store and of the rings are left as they are: no row is read before it is written again
    /// (EI-D9, and a row's visible keys are earlier rows of its own context). Use after a failed forward too.
    pub fn clear(&mut self, backend: &B) -> Result<()> {
        for slab in &self.tails_slab {
            backend.write(&slab.buf, slab.offset, &vec![0u8; slab.bytes() as usize])?;
        }
        self.drop_shared();
        self.len = 0;
        self.mode = Mode::Idle;
        self.staged.fill(false);
        Ok(())
    }

    /// Visit `v`'s 8-bit scales (K, V: F32 `[capacity][kv_width / group]`); `None` on a float store or a ring.
    pub fn scales(&self, v: usize) -> Option<(&View<B>, &View<B>)> {
        self.scales[v].as_ref().map(|(k, v)| (k, v))
    }

    /// Visit `v`'s K and V buffers (`[capacity or ring_rows][kv_width]`), for checkpoints and tests.
    pub fn kv(&self, v: usize) -> (&View<B>, &View<B>) {
        (&self.kv[v].0, &self.kv[v].1)
    }

    /// Tail `t` of visit `v`: F32 `[conv_k − 1][width]`, for checkpoints and tests.
    pub fn tail(&self, v: usize, t: Tail) -> &View<B> {
        &self.tails[v][t as usize]
    }

    /// The ring row of position `p` on a sliding visit.
    pub fn ring_slot(&self, p: u32) -> u32 {
        p % self.spec.ring_rows()
    }

    /// Exact host byte length of `len` contiguous full-attention rows across all full visits
    /// (preserving exact BF16/F32/U8 layout, plus F32 scales for Q8 full visits).
    pub fn full_rows_bytes(&self, len: u32) -> u64 {
        let full_visits = self.spec.full.iter().filter(|&&f| f).count() as u64;
        let per_visit_row = if self.spec.q8() {
            store8::bytes_per_row(self.spec.kv_width)
        } else {
            2 * u64::from(self.spec.kv_width) * self.spec.elem.size() as u64
        };
        full_visits * u64::from(len) * per_visit_row
    }

    /// Reads contiguous committed rows `[start, start + len)` across all full-attention visits to
    /// the host in deterministic visit order (`K`, `V`, and if Q8, `K_scales`, `V_scales`).
    pub fn full_rows_to_host(&self, kit: &Kit<B>, start: u32, len: u32) -> Result<Vec<u8>> {
        if self.mode != Mode::Idle {
            return Err(shape(format!(
                "full_rows_to_host with open store ({:?})",
                self.mode
            )));
        }
        let end = u64::from(start) + u64::from(len);
        if end > u64::from(self.len) {
            return Err(shape(format!(
                "full_rows_to_host [{start}..{end}) exceeds committed len {}",
                self.len
            )));
        }
        let total = usize::try_from(self.full_rows_bytes(len))
            .map_err(|_| shape("full_rows_to_host byte size overflow".into()))?;
        let mut out = vec![0u8; total];
        if len == 0 {
            return Ok(out);
        }
        let b = kit.backend();
        let w = u64::from(self.spec.kv_width);
        let es = self.spec.elem.size() as u64;
        let kv_row_bytes = w * es;
        let sc_row_bytes = u64::from(self.spec.kv_width / store8::group(self.spec.kv_width)) * 4;
        let end_u32 = start + len;
        let shared_start = start.min(self.shared_len);
        let shared_end = end_u32.min(self.shared_len);
        let shared_rows = shared_end.saturating_sub(shared_start);
        let priv_start = start.max(self.shared_len);
        let priv_end = end_u32.max(self.shared_len);
        let priv_rows = priv_end.saturating_sub(priv_start);

        let read_two = |shared_v: Option<&View<B>>,
                        priv_v: &View<B>,
                        row_bytes: u64,
                        dst: &mut [u8]|
         -> Result<()> {
            let mut off = 0usize;
            if shared_rows > 0 {
                let sv = shared_v.expect("shared_rows > 0 requires shared view");
                let n = (u64::from(shared_rows) * row_bytes) as usize;
                b.read(
                    &sv.buf,
                    sv.offset + u64::from(shared_start) * row_bytes,
                    &mut dst[off..off + n],
                )?;
                off += n;
            }
            if priv_rows > 0 {
                let n = (u64::from(priv_rows) * row_bytes) as usize;
                let p_off = u64::from(priv_start - self.private_origin) * row_bytes;
                b.read(&priv_v.buf, priv_v.offset + p_off, &mut dst[off..off + n])?;
                off += n;
            }
            debug_assert_eq!(off, dst.len());
            Ok(())
        };

        let kv_len = (u64::from(len) * kv_row_bytes) as usize;
        let sc_len = (u64::from(len) * sc_row_bytes) as usize;
        let mut cursor = 0usize;
        for (v, &full) in self.spec.full.iter().enumerate() {
            if !full {
                continue;
            }
            let shared_vis = self
                .shared
                .as_ref()
                .and_then(|sp| sp.visits.get(v))
                .and_then(Option::as_ref);
            let (k, vv) = &self.kv[v];
            read_two(
                shared_vis.map(|sv| &sv.k),
                k,
                kv_row_bytes,
                &mut out[cursor..cursor + kv_len],
            )?;
            cursor += kv_len;
            read_two(
                shared_vis.map(|sv| &sv.v),
                vv,
                kv_row_bytes,
                &mut out[cursor..cursor + kv_len],
            )?;
            cursor += kv_len;
            if let Some((ksc, vsc)) = &self.scales[v] {
                let s_sc = shared_vis.and_then(|sv| sv.scales.as_ref());
                read_two(
                    s_sc.map(|(ks, _)| ks),
                    ksc,
                    sc_row_bytes,
                    &mut out[cursor..cursor + sc_len],
                )?;
                cursor += sc_len;
                read_two(
                    s_sc.map(|(_, vs)| vs),
                    vsc,
                    sc_row_bytes,
                    &mut out[cursor..cursor + sc_len],
                )?;
                cursor += sc_len;
            }
        }
        debug_assert_eq!(cursor, total);
        Ok(out)
    }

    /// Writes contiguous rows `[start, start + len)` across all full-attention visits from host
    /// bytes produced by [`Store::full_rows_to_host`]. Does not move `self.len`.
    pub fn full_rows_from_host(
        &mut self,
        kit: &Kit<B>,
        start: u32,
        len: u32,
        bytes: &[u8],
    ) -> Result<()> {
        self.full_rows_from_host_prefix(kit, start, len, len, bytes)
    }

    /// Writes the leading `write_len` rows of a `seg_len`-row buffer (produced by
    /// [`Store::full_rows_to_host`] for `[start, start + seg_len)`) into `[start, start + write_len)`.
    /// Validates exact buffer byte length for `seg_len` and capacity bounds. Does not move `self.len`.
    pub fn full_rows_from_host_prefix(
        &mut self,
        kit: &Kit<B>,
        start: u32,
        seg_len: u32,
        write_len: u32,
        bytes: &[u8],
    ) -> Result<()> {
        if self.mode != Mode::Idle {
            return Err(shape(format!(
                "full_rows_from_host with open store ({:?})",
                self.mode
            )));
        }
        if write_len > seg_len {
            return Err(shape(format!(
                "full_rows_from_host write_len {write_len} exceeds seg_len {seg_len}"
            )));
        }
        let end = u64::from(start) + u64::from(write_len);
        if end > u64::from(self.spec.capacity) {
            return Err(shape(format!(
                "full_rows_from_host [{start}..{end}) exceeds capacity {}",
                self.spec.capacity
            )));
        }
        let expected = self.full_rows_bytes(seg_len);
        if bytes.len() as u64 != expected {
            return Err(shape(format!(
                "full_rows_from_host byte length {} != expected {expected} for {seg_len} rows",
                bytes.len()
            )));
        }
        if write_len == 0 {
            return Ok(());
        }
        if start == 0 {
            self.drop_shared();
        } else if self.shared.is_some() {
            return Err(shape(format!(
                "full_rows_from_host_prefix at start {start} while shared prefix is attached"
            )));
        }
        let b = kit.backend();
        let w = u64::from(self.spec.kv_width);
        let es = self.spec.elem.size() as u64;
        let kv_row_bytes = w * es;
        let kv_off = u64::from(start) * kv_row_bytes;
        let kv_seg = (u64::from(seg_len) * kv_row_bytes) as usize;
        let kv_write = (u64::from(write_len) * kv_row_bytes) as usize;
        let sc_row_bytes = u64::from(self.spec.kv_width / store8::group(self.spec.kv_width)) * 4;
        let sc_off = u64::from(start) * sc_row_bytes;
        let sc_seg = (u64::from(seg_len) * sc_row_bytes) as usize;
        let sc_write = (u64::from(write_len) * sc_row_bytes) as usize;

        let mut cursor = 0usize;
        for (v, &full) in self.spec.full.iter().enumerate() {
            if !full {
                continue;
            }
            let (k, vv) = &self.kv[v];
            b.write(&k.buf, k.offset + kv_off, &bytes[cursor..cursor + kv_write])?;
            cursor += kv_seg;
            b.write(
                &vv.buf,
                vv.offset + kv_off,
                &bytes[cursor..cursor + kv_write],
            )?;
            cursor += kv_seg;
            if let Some((ksc, vsc)) = &self.scales[v] {
                b.write(
                    &ksc.buf,
                    ksc.offset + sc_off,
                    &bytes[cursor..cursor + sc_write],
                )?;
                cursor += sc_seg;
                b.write(
                    &vsc.buf,
                    vsc.offset + sc_off,
                    &bytes[cursor..cursor + sc_write],
                )?;
                cursor += sc_seg;
            }
        }
        debug_assert_eq!(cursor, bytes.len());
        Ok(())
    }

    /// Sets the store's committed length to `len` after full-visit rows `[0, len)` have been
    /// restored from host bytes (disk prefix restore). The caller must restore the sliding rings
    /// and conv tails at `len` before the next forward.
    pub fn set_restored_len(&mut self, len: u32) -> Result<()> {
        if self.mode != Mode::Idle || len > self.spec.capacity {
            return Err(shape(format!(
                "set_restored_len {len} (mode {:?}, capacity {})",
                self.mode, self.spec.capacity
            )));
        }
        self.len = len;
        self.staged.fill(false);
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod host_roundtrip_tests {
    use std::sync::Arc;

    use super::*;
    use gpu_rt::{ScratchPool, metal};

    fn test_kit() -> Kit<gpu_rt::MetalBackend> {
        let b = Arc::new(metal().expect("Metal backend"));
        let ops = Arc::new(ops::Ops::new(b, ScratchPool::fine()).expect("Ops"));
        Kit::new(ops)
    }

    fn toy_spec(elem: Elem) -> StoreSpec {
        StoreSpec {
            full: vec![false, true, false, false, true, false],
            kv_width: 32,
            hidden: 64,
            conv_k: 4,
            window: 8,
            spare: 4,
            capacity: 32,
            elem,
        }
    }

    fn seed_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        let mut out = vec![0u8; len];
        for b in &mut out {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = (x & 0xff) as u8;
        }
        out
    }

    #[test]
    fn full_rows_roundtrip_bf16_and_q8_and_prefix() {
        let kit = test_kit();
        let b = kit.backend();
        for elem in [Elem::BF16, Elem::F16, Elem::F32, Elem::U8] {
            let spec = toy_spec(elem);
            let mut src = Store::new(b.as_ref(), spec.clone()).unwrap();
            let mut dst = Store::new(b.as_ref(), spec.clone()).unwrap();

            // Write deterministic bytes across all full visits for 12 rows.
            src.set_restored_len(12).unwrap();
            let total_12 = src.full_rows_bytes(12) as usize;
            let raw_12 = seed_bytes(total_12, 0x1234_5678 ^ elem.size() as u64);
            src.full_rows_from_host(&kit, 0, 12, &raw_12).unwrap();

            let read_all = src.full_rows_to_host(&kit, 0, 12).unwrap();
            assert_eq!(read_all, raw_12, "{elem:?} full 0..12 round-trip");

            // Read two contiguous segments [0..8) and [8..12) and restore into `dst`.
            let seg0 = src.full_rows_to_host(&kit, 0, 8).unwrap();
            let seg1 = src.full_rows_to_host(&kit, 8, 4).unwrap();
            dst.full_rows_from_host(&kit, 0, 8, &seg0).unwrap();
            dst.full_rows_from_host(&kit, 8, 4, &seg1).unwrap();
            dst.set_restored_len(12).unwrap();
            assert_eq!(
                dst.full_rows_to_host(&kit, 0, 12).unwrap(),
                raw_12,
                "{elem:?} segmented restore byte-identical"
            );

            // Partial prefix restore: write only first 5 rows of the 8-row segment `seg0`.
            let mut dst_prefix = Store::new(b.as_ref(), spec.clone()).unwrap();
            dst_prefix
                .full_rows_from_host_prefix(&kit, 0, 8, 5, &seg0)
                .unwrap();
            dst_prefix.set_restored_len(5).unwrap();
            assert_eq!(
                dst_prefix.full_rows_to_host(&kit, 0, 5).unwrap(),
                src.full_rows_to_host(&kit, 0, 5).unwrap(),
                "{elem:?} partial prefix restore byte-identical"
            );

            // Exact length validation rejects short or long buffers.
            assert!(
                dst.full_rows_from_host(&kit, 0, 8, &seg0[..seg0.len() - 1])
                    .is_err()
            );
            let mut extra = seg0.clone();
            extra.push(0);
            assert!(dst.full_rows_from_host(&kit, 0, 8, &extra).is_err());
            // Out-of-bounds read/write rejected.
            assert!(src.full_rows_to_host(&kit, 10, 4).is_err());
            assert!(dst.full_rows_from_host(&kit, 30, 4, &seg1).is_err());
        }
    }
}
