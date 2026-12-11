//! Lossless PLE host/mmap n-gram table provider (`PleMode::Mmap` = 0 GiB GPU wired RAM,
//! `PleMode::Resident` = lossless Q8/BF16 in host RAM) and clean-room Metal PLE layer execution.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, Elem, View};
use half::{bf16, f16};
use safetensors_mmap::{Dtype, Pack, Shard, TensorEntry, TensorId};

use crate::admit::{
    AdmissionReport, PleSource, PleTableLayout, normalize_name, validate_mlx_affine_nd,
};
use crate::bill::PleMode;
use crate::config::TextConfig;
use crate::error::{Qwen4Error, Result};
use crate::gpu::{K, Kit, count, ty};
use crate::gpu_weights::{GpuLinear, GpuPackLoader};
use crate::hc::grouped_rmsnorm_plus1;
use crate::ple_hash::{PleHashParams, PleHashState};
use crate::state::PleReplay;
use crate::weights::{PackReader, decode_float_bytes};

const PLE_MSL: &str = include_str!("../msl/qwen4_ple.metal");

const PLE_GATE_GV: K = K {
    name: "qwen4_ple_gate_gv",
    header: "#define QWEN4_PLE_GATE_GV 1\n",
    body: PLE_MSL,
    inputs: &["k", "q", "v", "rows", "hc_count", "d", "inv_sqrt_d"],
    outputs: &["gv"],
};

const PLE_CONV_ADD: K = K {
    name: "qwen4_ple_conv_add",
    header: "#define QWEN4_PLE_CONV_ADD 1\n",
    body: PLE_MSL,
    inputs: &[
        "normed",
        "gv",
        "conv_w",
        "conv_state",
        "rows",
        "channels",
        "conv_k",
        "dilation",
    ],
    outputs: &["h"],
};

const PLE_CONV_ADD_TREE: K = K {
    name: "qwen4_ple_conv_add_tree",
    header: "#define QWEN4_PLE_CONV_ADD_TREE 1\n",
    body: PLE_MSL,
    inputs: &[
        "normed",
        "gv",
        "conv_w",
        "conv_state",
        "node_depths",
        "tree_anc",
        "rows",
        "channels",
        "conv_k",
        "dilation",
    ],
    outputs: &["h"],
};

const CONV_STATE_UPDATE: K = K {
    name: "qwen4_conv_state_update",
    header: "#define QWEN4_CONV_STATE_UPDATE 1\n",
    body: PLE_MSL,
    inputs: &["frames", "rows", "channels", "hist_len"],
    outputs: &["conv_state"],
};

/// Shifts a rolling causal conv state `[hist_len, channels]` left by `rows` and appends the
/// trailing frames of `frames [rows, channels]` on GPU. Shared by PLE and Gated DeltaNet.
pub(crate) fn update_conv_state<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    frames: &View<B>,
    conv_state: &View<B>,
    rows: u32,
    channels: u32,
    hist_len: u32,
) -> Result<()> {
    if hist_len == 0 || rows == 0 {
        return Ok(());
    }
    CONV_STATE_UPDATE.run(
        kit,
        batch,
        &[("StateT", ty(conv_state.elem))],
        &[
            Arg::Buf(frames),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(channels),
            Arg::scalar_u32(hist_len),
        ],
        &[conv_state],
        [channels, 1, 1],
        [256, 1, 1],
    )
}

// ---------------------------------------------------------------------------
// Lossless PLE Host / Mmap Table Provider
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum SegmentEncoding {
    Bf16,
    F16,
    F32,
    Q8Symmetric {
        scale_dtype: Dtype,
    },
    MlxAffine {
        bits: u32,
        group_size: u32,
        scale_dtype: Dtype,
        bias_dtype: Dtype,
    },
}

/// Default host RAM ceiling for the `--ple-mode mmap` CLOCK row cache (~100 MiB).
/// Grown lazily up to `min(total_rows, budget / row_entry_bytes)` so small synthetic packs
/// allocate only a few KiB while full 78M-row Qwen4-35B-A3B caches ~690K hot Zipf n-grams.
const PLE_CLOCK_CACHE_BUDGET_BYTES: usize = 100 * 1024 * 1024;

/// Minimum unique cold PLE row misses in one chunk before fanning out parallel `pread` workers.
/// Set to `4` so `M=8` DFlash2 verify batches (up to `32` misses across 4 n-gram tables) and
/// cold `M=1` steps overlap NVMe random `pread` latency across up to `8` workers.
const PLE_PARALLEL_PREAD_THRESHOLD: usize = 4;

struct PreadSegment {
    start_row: u64,
    w_file: Arc<File>,
    w_offset: u64,
    s_loc: Option<(Arc<File>, u64)>,
    b_loc: Option<(Arc<File>, u64)>,
    encoding: SegmentEncoding,
}

/// Bounded CLOCK (second-chance LRU) cache of decoded BF16 PLE n-gram rows.
struct PleClockCache {
    head_dim: usize,
    capacity: usize,
    hand: usize,
    keys: Vec<u64>,
    ref_bits: Vec<u8>,
    values: Vec<u16>,
    index: HashMap<u64, u32>,
}

impl PleClockCache {
    fn new(head_dim: usize, total_rows: u64) -> Self {
        let entry_bytes = head_dim * 2 + 24;
        let max_cap = (PLE_CLOCK_CACHE_BUDGET_BYTES / entry_bytes.max(1)).max(64);
        let capacity = (total_rows as usize).min(max_cap);
        Self {
            head_dim,
            capacity,
            hand: 0,
            keys: Vec::new(),
            ref_bits: Vec::new(),
            values: Vec::new(),
            index: HashMap::new(),
        }
    }

    #[inline]
    fn get_into(&mut self, row_id: u64, dst: &mut [u16]) -> bool {
        if let Some(&slot_u32) = self.index.get(&row_id) {
            let slot = slot_u32 as usize;
            self.ref_bits[slot] = 1;
            let start = slot * self.head_dim;
            dst.copy_from_slice(&self.values[start..start + self.head_dim]);
            true
        } else {
            false
        }
    }

    fn insert(&mut self, row_id: u64, row_bf16: &[u16]) {
        if self.capacity == 0 {
            return;
        }
        if let Some(&slot_u32) = self.index.get(&row_id) {
            self.ref_bits[slot_u32 as usize] = 1;
            return;
        }
        if self.keys.len() < self.capacity {
            let slot = self.keys.len();
            self.keys.push(row_id);
            self.ref_bits.push(1);
            self.values.extend_from_slice(row_bf16);
            self.index.insert(row_id, slot as u32);
            return;
        }
        loop {
            let slot = self.hand;
            self.hand += 1;
            if self.hand == self.capacity {
                self.hand = 0;
            }
            if self.ref_bits[slot] == 0 {
                let old_key = self.keys[slot];
                self.index.remove(&old_key);
                self.keys[slot] = row_id;
                self.ref_bits[slot] = 1;
                let start = slot * self.head_dim;
                self.values[start..start + self.head_dim].copy_from_slice(row_bf16);
                self.index.insert(row_id, slot as u32);
                return;
            }
            self.ref_bits[slot] = 0;
        }
    }
}

enum ResidentSegmentData {
    Bf16(Vec<u16>),
    Q8Symmetric {
        codes: Vec<u8>,
        scales: Vec<f32>,
    },
    MlxAffine {
        weight_bytes: Vec<u8>,
        scales: Vec<f32>,
        biases: Vec<f32>,
        bits: u32,
        group_size: u32,
    },
}

struct ResidentSegment {
    start_row: u64,
    data: ResidentSegmentData,
}

enum PleTableBackend {
    /// Zero-GPU-RAM random-access `pread` backend (no sequential mmap readahead pollution) with
    /// per-chunk row deduplication, parallel `pread` on cold prefill misses, and a bounded
    /// ~100 MiB CLOCK cache for hot Zipf n-grams.
    Pread {
        segments: Vec<PreadSegment>,
        cache: Mutex<PleClockCache>,
    },
    Resident {
        segments: Vec<ResidentSegment>,
    },
}

/// Lossless host/mmap PLE n-gram embedding table provider.
///
/// - In [`PleMode::Mmap`], holds `0` wired GPU bytes and gathers `16 × head_dim` rows directly
///   from OS memory-mapped safetensors files into a reusable BF16 staging buffer.
/// - In [`PleMode::Resident`], keeps the compact lossless table (BF16 or Q8) in host RAM for
///   zero-page-fault lookups.
pub struct PleTable {
    mode: PleMode,
    head_dim: usize,
    total_rows: u64,
    backend: PleTableBackend,
}

impl PleTable {
    /// Opens a PLE n-gram table according to `report.ple_source` and `mode`.
    pub fn open(
        pack: Arc<Pack>,
        report: &AdmissionReport,
        layer_idx: usize,
        tc: &TextConfig,
        mode: PleMode,
    ) -> Result<Self> {
        let head_dim = tc.ple_head_dim() as usize;
        match &report.ple_source {
            PleSource::ExternalFile(path) => Self::open_shard_file(path, head_dim, mode),
            PleSource::ExternalDir(dir) => {
                let ext_pack = Arc::new(Pack::open(dir)?);
                Self::open_external_pack(ext_pack, head_dim, mode)
            }
            PleSource::Bundled => Self::open_bundled(pack, report, layer_idx, head_dim, mode),
            PleSource::None => Err(Qwen4Error::Weight(
                "PleTable::open called when PleSource::None".into(),
            )),
        }
    }

    pub fn mode(&self) -> PleMode {
        self.mode
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn total_rows(&self) -> u64 {
        self.total_rows
    }

    /// Gathers BF16 raw bits (`u16`) for `ngram_ids` (`[ids.len() * head_dim]`).
    pub fn gather_bf16(&self, ngram_ids: &[u64]) -> Vec<u16> {
        let mut out = Vec::with_capacity(ngram_ids.len() * self.head_dim);
        self.gather_bf16_into(ngram_ids, &mut out);
        out
    }

    /// Gathers BF16 raw bits (`u16`) for `ngram_ids` into a caller-owned scratch `Vec<u16>`
    /// with zero heap churn once warmed.
    ///
    /// In [`PleMode::Mmap`], deduplicates repeated `ngram_ids` within the chunk, serves hot rows
    /// from the bounded ~100 MiB CLOCK cache, and fans out parallel `pread` reads when cold
    /// unique misses reach [`PLE_PARALLEL_PREAD_THRESHOLD`].
    pub fn gather_bf16_into(&self, ngram_ids: &[u64], out: &mut Vec<u16>) {
        let hd = self.head_dim;
        let needed = ngram_ids.len() * hd;
        out.clear();
        if out.capacity() < needed {
            out.reserve(needed);
        }
        match &self.backend {
            PleTableBackend::Pread { segments, cache } => {
                out.resize(needed, 0);
                let mut unique_misses: Vec<u64> = Vec::new();
                let mut miss_index: HashMap<u64, usize> = HashMap::new();
                let mut miss_slots: Vec<(usize, usize)> = Vec::new();

                {
                    let mut guard = cache.lock().expect("ple clock cache lock");
                    for (slot_i, &row_id) in ngram_ids.iter().enumerate() {
                        let dst = &mut out[slot_i * hd..(slot_i + 1) * hd];
                        if !guard.get_into(row_id, dst) {
                            let m_idx = *miss_index.entry(row_id).or_insert_with(|| {
                                let idx = unique_misses.len();
                                unique_misses.push(row_id);
                                idx
                            });
                            miss_slots.push((slot_i, m_idx));
                        }
                    }
                }

                if unique_misses.is_empty() {
                    return;
                }

                let mut fetched = vec![0u16; unique_misses.len() * hd];
                if unique_misses.len() >= PLE_PARALLEL_PREAD_THRESHOLD {
                    let n_workers = (unique_misses.len() / 2).clamp(2, 8);
                    let chunk_rows = unique_misses.len().div_ceil(n_workers);
                    std::thread::scope(|scope| {
                        let mut chunks = unique_misses
                            .chunks(chunk_rows)
                            .zip(fetched.chunks_mut(chunk_rows * hd));
                        let first = chunks.next();
                        for (ids_chunk, dst_chunk) in chunks {
                            scope.spawn(move || {
                                let mut row_scratch = Vec::with_capacity(hd * 4);
                                for (&row_id, dst_row) in
                                    ids_chunk.iter().zip(dst_chunk.chunks_exact_mut(hd))
                                {
                                    pread_row_to_bf16(
                                        segments,
                                        row_id,
                                        hd,
                                        &mut row_scratch,
                                        dst_row,
                                    );
                                }
                            });
                        }
                        if let Some((ids_chunk, dst_chunk)) = first {
                            let mut row_scratch = Vec::with_capacity(hd * 4);
                            for (&row_id, dst_row) in
                                ids_chunk.iter().zip(dst_chunk.chunks_exact_mut(hd))
                            {
                                pread_row_to_bf16(segments, row_id, hd, &mut row_scratch, dst_row);
                            }
                        }
                    });
                } else {
                    let mut row_scratch = Vec::with_capacity(hd * 4);
                    for (&row_id, dst_row) in unique_misses.iter().zip(fetched.chunks_exact_mut(hd))
                    {
                        pread_row_to_bf16(segments, row_id, hd, &mut row_scratch, dst_row);
                    }
                }

                for &(slot_i, m_idx) in &miss_slots {
                    out[slot_i * hd..(slot_i + 1) * hd]
                        .copy_from_slice(&fetched[m_idx * hd..(m_idx + 1) * hd]);
                }

                let mut guard = cache.lock().expect("ple clock cache lock");
                for (m_idx, &row_id) in unique_misses.iter().enumerate() {
                    guard.insert(row_id, &fetched[m_idx * hd..(m_idx + 1) * hd]);
                }
            }
            PleTableBackend::Resident { segments } => {
                for &row_id in ngram_ids {
                    let seg = find_segment(segments, |s| s.start_row, row_id);
                    let local_row = (row_id - seg.start_row) as usize;
                    match &seg.data {
                        ResidentSegmentData::Bf16(words) => {
                            let start = local_row * self.head_dim;
                            out.extend_from_slice(&words[start..start + self.head_dim]);
                        }
                        ResidentSegmentData::Q8Symmetric { codes, scales } => {
                            let sc = scales[local_row];
                            let row =
                                &codes[local_row * self.head_dim..(local_row + 1) * self.head_dim];
                            for &byte in row {
                                out.push(bf16::from_f32(f32::from(byte as i8) * sc).to_bits());
                            }
                        }
                        ResidentSegmentData::MlxAffine {
                            weight_bytes,
                            scales,
                            biases,
                            bits,
                            group_size,
                        } => {
                            decode_mlx_affine_row_f32_params(
                                weight_bytes,
                                scales,
                                biases,
                                local_row,
                                self.head_dim,
                                *bits,
                                *group_size,
                                out,
                            );
                        }
                    }
                }
            }
        }
    }

    fn open_bundled(
        pack: Arc<Pack>,
        report: &AdmissionReport,
        layer_idx: usize,
        head_dim: usize,
        mode: PleMode,
    ) -> Result<Self> {
        let p = format!("layers.{layer_idx}.ple");
        let get_id = |canon: &str| -> Option<TensorId> {
            let raw = report.canonical_to_raw.get(canon)?;
            pack.find(raw)
        };

        let mut mod_prefixes = Vec::new();
        match report.ple_layout {
            PleTableLayout::Sharded { num_shards } => {
                let prefix = if get_id(&format!("{p}.ngram_embedding.shard_0.weight")).is_some() {
                    format!("{p}.ngram_embedding.shard_")
                } else if get_id(&format!("{p}.shard_0.weight")).is_some() {
                    format!("{p}.shard_")
                } else if get_id(&format!("{p}.ngram_embedding.shards.0.weight")).is_some() {
                    format!("{p}.ngram_embedding.shards.")
                } else {
                    format!("{p}.shards.")
                };
                for s in 0..num_shards {
                    mod_prefixes.push(format!("{prefix}{s}"));
                }
            }
            PleTableLayout::PerHead { num_heads } => {
                for h in 0..num_heads {
                    mod_prefixes.push(format!("{p}.ngram_embedding.{h}"));
                }
            }
            PleTableLayout::Consolidated => {
                mod_prefixes.push(format!("{p}.ngram_embedding"));
            }
            PleTableLayout::None => {
                return Err(Qwen4Error::Weight("no PLE layout in report".into()));
            }
        }

        let mut pread_segs = Vec::with_capacity(mod_prefixes.len());
        let mut open_files: BTreeMap<PathBuf, Arc<File>> = BTreeMap::new();
        let mut res_segs = Vec::new();
        let mut cursor = 0u64;

        for mp in &mod_prefixes {
            let w_id = get_id(&format!("{mp}.weight"))
                .ok_or_else(|| Qwen4Error::Weight(format!("missing PLE tensor `{mp}.weight`")))?;
            let s_id = get_id(&format!("{mp}.scales"));
            let b_id = get_id(&format!("{mp}.biases"));
            let w_e = pack.entry(w_id);
            let s_e = s_id.map(|id| pack.entry(id));
            let b_e = b_id.map(|id| pack.entry(id));
            let (num_rows, enc) = inspect_segment(mp, w_e, s_e, b_e, head_dim)?;

            match mode {
                PleMode::Mmap => {
                    let (w_file, w_offset) = open_pack_tensor_loc(&pack, w_id, &mut open_files)?;
                    let s_loc = match s_id {
                        Some(id) => Some(open_pack_tensor_loc(&pack, id, &mut open_files)?),
                        None => None,
                    };
                    let b_loc = match b_id {
                        Some(id) => Some(open_pack_tensor_loc(&pack, id, &mut open_files)?),
                        None => None,
                    };
                    pread_segs.push(PreadSegment {
                        start_row: cursor,
                        w_file,
                        w_offset,
                        s_loc,
                        b_loc,
                        encoding: enc,
                    });
                }
                PleMode::Resident => {
                    let data = build_resident_segment(
                        pack.bytes(w_id),
                        s_id.map(|id| pack.bytes(id)),
                        b_id.map(|id| pack.bytes(id)),
                        num_rows as usize,
                        head_dim,
                        enc,
                    )?;
                    res_segs.push(ResidentSegment {
                        start_row: cursor,
                        data,
                    });
                }
            }
            cursor += num_rows;
        }

        let backend = match mode {
            PleMode::Mmap => {
                // Advise OS to drop any sequential mmap pages cached while scanning headers.
                pack.release_pages();
                PleTableBackend::Pread {
                    segments: pread_segs,
                    cache: Mutex::new(PleClockCache::new(head_dim, cursor)),
                }
            }
            PleMode::Resident => PleTableBackend::Resident { segments: res_segs },
        };

        Ok(Self {
            mode,
            head_dim,
            total_rows: cursor,
            backend,
        })
    }

    fn open_shard_file(path: &Path, head_dim: usize, mode: PleMode) -> Result<Self> {
        let shard = Shard::open(path)?;
        let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for (idx, t) in shard.tensors().iter().enumerate() {
            by_name.insert(t.name.as_str(), idx);
        }
        let weight_indices: Vec<usize> = if let Some(&w_idx) = by_name
            .get("weight")
            .or_else(|| by_name.get("ple.ngram_embedding.weight"))
            .or_else(|| by_name.get("ngram_embedding.weight"))
        {
            vec![w_idx]
        } else {
            let mut sharded: Vec<(usize, usize)> = by_name
                .iter()
                .filter_map(|(&name, &idx)| {
                    let prefix = name.strip_suffix(".weight")?;
                    let (_, s_str) = prefix
                        .rsplit_once(".shard_")
                        .or_else(|| prefix.rsplit_once(".shards."))?;
                    let s_idx = s_str.parse::<usize>().ok()?;
                    Some((s_idx, idx))
                })
                .collect();
            if sharded.is_empty() {
                return Err(Qwen4Error::Weight(format!(
                    "external PLE shard {} missing `weight` or `*.shard_*.weight`",
                    path.display()
                )));
            }
            sharded.sort_by_key(|(s, _)| *s);
            sharded.into_iter().map(|(_, idx)| idx).collect()
        };

        let tensors = shard.tensors();
        let mut pread_segs = Vec::with_capacity(weight_indices.len());
        let mut res_segs = Vec::with_capacity(weight_indices.len());
        let file = match mode {
            PleMode::Mmap => Some(Arc::new(
                File::open(path).map_err(|e| Qwen4Error::io(path, e))?,
            )),
            PleMode::Resident => None,
        };
        let data_start = shard.data_start();
        let mut cursor = 0u64;

        for w_idx in weight_indices {
            let w_e = &tensors[w_idx];
            let prefix = w_e.name.strip_suffix(".weight").unwrap_or("");
            let s_key = if prefix.is_empty() {
                "scales".to_string()
            } else {
                format!("{prefix}.scales")
            };
            let b_key = if prefix.is_empty() {
                "biases".to_string()
            } else {
                format!("{prefix}.biases")
            };
            let s_idx = by_name.get(s_key.as_str()).copied();
            let b_idx = by_name.get(b_key.as_str()).copied();
            let s_e = s_idx.map(|i| &tensors[i]);
            let b_e = b_idx.map(|i| &tensors[i]);

            let (num_rows, enc) = inspect_segment(&w_e.name, w_e, s_e, b_e, head_dim)?;
            match mode {
                PleMode::Mmap => {
                    let f = file.as_ref().expect("file opened for mmap mode");
                    let w_offset = data_start + w_e.begin;
                    let s_off = s_e.map(|e| data_start + e.begin);
                    let b_off = b_e.map(|e| data_start + e.begin);
                    pread_segs.push(PreadSegment {
                        start_row: cursor,
                        w_file: Arc::clone(f),
                        w_offset,
                        s_loc: s_off.map(|o| (Arc::clone(f), o)),
                        b_loc: b_off.map(|o| (Arc::clone(f), o)),
                        encoding: enc,
                    });
                }
                PleMode::Resident => {
                    let data = build_resident_segment(
                        shard.bytes(w_e),
                        s_idx.map(|i| shard.bytes(&tensors[i])),
                        b_idx.map(|i| shard.bytes(&tensors[i])),
                        num_rows as usize,
                        head_dim,
                        enc,
                    )?;
                    res_segs.push(ResidentSegment {
                        start_row: cursor,
                        data,
                    });
                }
            }
            cursor += num_rows;
        }

        let backend = match mode {
            PleMode::Mmap => {
                // Drop the sequential mmap immediately after reading headers -> zero readahead bloat!
                shard.release_pages();
                drop(shard);
                PleTableBackend::Pread {
                    segments: pread_segs,
                    cache: Mutex::new(PleClockCache::new(head_dim, cursor)),
                }
            }
            PleMode::Resident => PleTableBackend::Resident { segments: res_segs },
        };

        Ok(Self {
            mode,
            head_dim,
            total_rows: cursor,
            backend,
        })
    }

    fn open_external_pack(pack: Arc<Pack>, head_dim: usize, mode: PleMode) -> Result<Self> {
        let mut by_canon: BTreeMap<String, TensorId> = BTreeMap::new();
        for id in pack.ids() {
            let e = pack.entry(id);
            let (_, canon, _) = normalize_name(&e.name);
            by_canon.insert(canon, id);
        }
        let mut weight_keys: Vec<String> = by_canon
            .keys()
            .filter(|k| k.ends_with(".weight") || k.as_str() == "weight")
            .cloned()
            .collect();
        weight_keys.sort_by_key(|k| extract_trailing_index(k));

        let mut pread_segs = Vec::with_capacity(weight_keys.len());
        let mut open_files: BTreeMap<PathBuf, Arc<File>> = BTreeMap::new();
        let mut res_segs = Vec::new();
        let mut cursor = 0u64;

        for wk in &weight_keys {
            let prefix = wk.strip_suffix(".weight").unwrap_or("");
            let w_id = by_canon[wk];
            let s_id = if prefix.is_empty() {
                by_canon.get("scales").copied()
            } else {
                by_canon.get(&format!("{prefix}.scales")).copied()
            };
            let b_id = if prefix.is_empty() {
                by_canon.get("biases").copied()
            } else {
                by_canon.get(&format!("{prefix}.biases")).copied()
            };
            let w_e = pack.entry(w_id);
            let s_e = s_id.map(|id| pack.entry(id));
            let b_e = b_id.map(|id| pack.entry(id));
            let (num_rows, enc) = inspect_segment(wk, w_e, s_e, b_e, head_dim)?;

            match mode {
                PleMode::Mmap => {
                    let (w_file, w_offset) = open_pack_tensor_loc(&pack, w_id, &mut open_files)?;
                    let s_loc = match s_id {
                        Some(id) => Some(open_pack_tensor_loc(&pack, id, &mut open_files)?),
                        None => None,
                    };
                    let b_loc = match b_id {
                        Some(id) => Some(open_pack_tensor_loc(&pack, id, &mut open_files)?),
                        None => None,
                    };
                    pread_segs.push(PreadSegment {
                        start_row: cursor,
                        w_file,
                        w_offset,
                        s_loc,
                        b_loc,
                        encoding: enc,
                    });
                }
                PleMode::Resident => {
                    let data = build_resident_segment(
                        pack.bytes(w_id),
                        s_id.map(|id| pack.bytes(id)),
                        b_id.map(|id| pack.bytes(id)),
                        num_rows as usize,
                        head_dim,
                        enc,
                    )?;
                    res_segs.push(ResidentSegment {
                        start_row: cursor,
                        data,
                    });
                }
            }
            cursor += num_rows;
        }

        let backend = match mode {
            PleMode::Mmap => {
                pack.release_pages();
                drop(pack);
                PleTableBackend::Pread {
                    segments: pread_segs,
                    cache: Mutex::new(PleClockCache::new(head_dim, cursor)),
                }
            }
            PleMode::Resident => PleTableBackend::Resident { segments: res_segs },
        };

        Ok(Self {
            mode,
            head_dim,
            total_rows: cursor,
            backend,
        })
    }
}

fn find_segment<S>(segments: &[S], start_fn: impl Fn(&S) -> u64, row_id: u64) -> &S {
    let idx = segments.partition_point(|s| start_fn(s) <= row_id);
    assert!(idx > 0, "PLE row_id {row_id} before first segment");
    &segments[idx - 1]
}

fn inspect_segment(
    label: &str,
    w_e: &TensorEntry,
    s_e: Option<&TensorEntry>,
    b_e: Option<&TensorEntry>,
    head_dim: usize,
) -> Result<(u64, SegmentEncoding)> {
    let rows = w_e.shape[0];
    let enc = match (w_e.dtype, s_e, b_e) {
        (Some(Dtype::BF16), None, None) => SegmentEncoding::Bf16,
        (Some(Dtype::F16), None, None) => SegmentEncoding::F16,
        (Some(Dtype::F32), None, None) => SegmentEncoding::F32,
        (Some(Dtype::I8), Some(se), None) => SegmentEncoding::Q8Symmetric {
            scale_dtype: se
                .dtype
                .ok_or_else(|| Qwen4Error::Weight(format!("`{label}` unknown Q8 scale dtype")))?,
        },
        (Some(Dtype::U32), Some(se), Some(be)) => {
            let (bits, group_size) =
                validate_mlx_affine_nd(label, w_e, se, be, &[rows], head_dim as u64)?;
            SegmentEncoding::MlxAffine {
                bits,
                group_size,
                scale_dtype: se.dtype.expect("validated"),
                bias_dtype: be.dtype.expect("validated"),
            }
        }
        _ => {
            return Err(Qwen4Error::Weight(format!(
                "unsupported PLE segment format on `{label}`"
            )));
        }
    };
    Ok((rows, enc))
}

fn build_resident_segment(
    w_b: &[u8],
    s_b: Option<&[u8]>,
    b_b: Option<&[u8]>,
    rows: usize,
    head_dim: usize,
    enc: SegmentEncoding,
) -> Result<ResidentSegmentData> {
    match enc {
        SegmentEncoding::Bf16 => {
            let words: Vec<u16> = w_b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Ok(ResidentSegmentData::Bf16(words))
        }
        SegmentEncoding::F16 => {
            let words: Vec<u16> = w_b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_f32(f16::from_le_bytes(*c).to_f32()).to_bits())
                .collect();
            Ok(ResidentSegmentData::Bf16(words))
        }
        SegmentEncoding::F32 => {
            let words: Vec<u16> = w_b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| bf16::from_f32(f32::from_le_bytes(*c)).to_bits())
                .collect();
            Ok(ResidentSegmentData::Bf16(words))
        }
        SegmentEncoding::Q8Symmetric { scale_dtype } => {
            let scales = decode_float_bytes(s_b.expect("q8 scales"), scale_dtype)?;
            if scales.len() != rows || w_b.len() != rows * head_dim {
                return Err(Qwen4Error::Weight("PLE Q8 resident shape mismatch".into()));
            }
            Ok(ResidentSegmentData::Q8Symmetric {
                codes: w_b.to_vec(),
                scales,
            })
        }
        SegmentEncoding::MlxAffine {
            bits,
            group_size,
            scale_dtype,
            bias_dtype,
        } => {
            let scales = decode_float_bytes(s_b.expect("mlx scales"), scale_dtype)?;
            let biases = decode_float_bytes(b_b.expect("mlx biases"), bias_dtype)?;
            Ok(ResidentSegmentData::MlxAffine {
                weight_bytes: w_b.to_vec(),
                scales,
                biases,
                bits,
                group_size,
            })
        }
    }
}

#[inline]
fn read_float_elem(bytes: &[u8], dtype: Dtype, idx: usize) -> f32 {
    match dtype {
        Dtype::BF16 => {
            let off = idx * 2;
            bf16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
        }
        Dtype::F16 => {
            let off = idx * 2;
            f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
        }
        Dtype::F32 => {
            let off = idx * 4;
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        }
        _ => 0.0,
    }
}

fn open_pack_tensor_loc(
    pack: &Pack,
    id: TensorId,
    open_files: &mut BTreeMap<PathBuf, Arc<File>>,
) -> Result<(Arc<File>, u64)> {
    let path = pack.shard_of(id).path().to_path_buf();
    let file = match open_files.get(&path) {
        Some(f) => Arc::clone(f),
        None => {
            let f = Arc::new(File::open(&path).map_err(|e| Qwen4Error::io(&path, e))?);
            open_files.insert(path, Arc::clone(&f));
            f
        }
    };
    Ok((file, pack.file_offset(id)))
}

#[cfg(unix)]
#[inline]
fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) {
    file.read_exact_at(buf, offset)
        .expect("PLE pread failed on validated safetensors shard");
}

#[cfg(not(unix))]
fn read_exact_at_file(_file: &File, _offset: u64, _buf: &mut [u8]) {
    panic!("PLE pread requires a unix platform");
}

fn pread_row_to_bf16(
    segments: &[PreadSegment],
    row_id: u64,
    head_dim: usize,
    scratch: &mut Vec<u8>,
    dst: &mut [u16],
) {
    let seg = find_segment(segments, |s| s.start_row, row_id);
    let local_row = row_id - seg.start_row;
    match seg.encoding {
        SegmentEncoding::Bf16 => {
            let nbytes = head_dim * 2;
            scratch.resize(nbytes, 0);
            read_exact_at_file(
                &seg.w_file,
                seg.w_offset + local_row * (nbytes as u64),
                scratch,
            );
            for (d, &c) in dst.iter_mut().zip(scratch.as_chunks::<2>().0.iter()) {
                *d = u16::from_le_bytes(c);
            }
        }
        SegmentEncoding::F16 => {
            let nbytes = head_dim * 2;
            scratch.resize(nbytes, 0);
            read_exact_at_file(
                &seg.w_file,
                seg.w_offset + local_row * (nbytes as u64),
                scratch,
            );
            for (d, &c) in dst.iter_mut().zip(scratch.as_chunks::<2>().0.iter()) {
                *d = bf16::from_f32(f16::from_le_bytes(c).to_f32()).to_bits();
            }
        }
        SegmentEncoding::F32 => {
            let nbytes = head_dim * 4;
            scratch.resize(nbytes, 0);
            read_exact_at_file(
                &seg.w_file,
                seg.w_offset + local_row * (nbytes as u64),
                scratch,
            );
            for (d, &c) in dst.iter_mut().zip(scratch.as_chunks::<4>().0.iter()) {
                *d = bf16::from_f32(f32::from_le_bytes(c)).to_bits();
            }
        }
        SegmentEncoding::Q8Symmetric { scale_dtype } => {
            let sc_sz = scale_dtype.size();
            let mut sc_raw = [0u8; 4];
            let (s_file, s_off) = seg.s_loc.as_ref().expect("q8 scales");
            read_exact_at_file(
                s_file,
                s_off + local_row * (sc_sz as u64),
                &mut sc_raw[..sc_sz],
            );
            let sc = read_float_elem(&sc_raw[..sc_sz], scale_dtype, 0);
            scratch.resize(head_dim, 0);
            read_exact_at_file(
                &seg.w_file,
                seg.w_offset + local_row * (head_dim as u64),
                scratch,
            );
            for (d, &byte) in dst.iter_mut().zip(scratch.iter()) {
                *d = bf16::from_f32(f32::from(byte as i8) * sc).to_bits();
            }
        }
        SegmentEncoding::MlxAffine {
            bits,
            group_size,
            scale_dtype,
            bias_dtype,
        } => {
            let gs = group_size as usize;
            let bytes_per_row = ((head_dim * bits as usize) / 32) * 4;
            let groups_per_row = head_dim / gs;
            let s_row_bytes = groups_per_row * scale_dtype.size();
            let b_row_bytes = groups_per_row * bias_dtype.size();
            scratch.resize(bytes_per_row + s_row_bytes + b_row_bytes, 0);
            let (rb, rest) = scratch.split_at_mut(bytes_per_row);
            let (sb, bb) = rest.split_at_mut(s_row_bytes);
            read_exact_at_file(
                &seg.w_file,
                seg.w_offset + local_row * (bytes_per_row as u64),
                rb,
            );
            let (s_file, s_off) = seg.s_loc.as_ref().expect("mlx scales");
            read_exact_at_file(s_file, s_off + local_row * (s_row_bytes as u64), sb);
            let (b_file, b_off) = seg.b_loc.as_ref().expect("mlx biases");
            read_exact_at_file(b_file, b_off + local_row * (b_row_bytes as u64), bb);
            let mask = (1u16 << bits) - 1;
            for (k, d) in dst.iter_mut().enumerate().take(head_dim) {
                let bit_pos = k * bits as usize;
                let byte_idx = bit_pos / 8;
                let bit_off = bit_pos % 8;
                let lo = u16::from(rb[byte_idx]);
                let hi = if byte_idx + 1 < bytes_per_row {
                    u16::from(rb[byte_idx + 1])
                } else {
                    0
                };
                let raw = ((lo | (hi << 8)) >> bit_off) & mask;
                let g = k / gs;
                let sc = read_float_elem(sb, scale_dtype, g);
                let bi = read_float_elem(bb, bias_dtype, g);
                *d = bf16::from_f32(f32::from(raw) * sc + bi).to_bits();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_mlx_affine_row_f32_params(
    weight_bytes: &[u8],
    scales: &[f32],
    biases: &[f32],
    local_row: usize,
    head_dim: usize,
    bits: u32,
    group_size: u32,
    out: &mut Vec<u16>,
) {
    let gs = group_size as usize;
    let bytes_per_row = ((head_dim * bits as usize) / 32) * 4;
    let groups_per_row = head_dim / gs;
    let rb = &weight_bytes[local_row * bytes_per_row..(local_row + 1) * bytes_per_row];
    let g_base = local_row * groups_per_row;
    let mask = (1u16 << bits) - 1;
    for k in 0..head_dim {
        let bit_pos = k * bits as usize;
        let byte_idx = bit_pos / 8;
        let bit_off = bit_pos % 8;
        let lo = u16::from(rb[byte_idx]);
        let hi = if byte_idx + 1 < bytes_per_row {
            u16::from(rb[byte_idx + 1])
        } else {
            0
        };
        let raw = ((lo | (hi << 8)) >> bit_off) & mask;
        let g = g_base + (k / gs);
        out.push(bf16::from_f32(f32::from(raw) * scales[g] + biases[g]).to_bits());
    }
}

fn extract_trailing_index(key: &str) -> (usize, String) {
    let stem = key.strip_suffix(".weight").unwrap_or(key);
    let tail = stem
        .rsplit(['.', '_'])
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    (tail, key.to_string())
}

// ---------------------------------------------------------------------------
// GPU PLE Layer Weights & Forward Pass
// ---------------------------------------------------------------------------

/// GPU weights + host/mmap table provider for one PLE layer.
pub(crate) struct PleGpuLayer<B: Backend> {
    pub hc_count: u32,
    pub hidden_size: u32,
    pub conv_k: u32,
    pub conv_dilation: u32,
    pub eps: f32,
    pub hash_params: PleHashParams,
    pub table: PleTable,
    pub key_proj: GpuLinear<B>,
    pub value_proj: GpuLinear<B>,
    pub norm_key: View<B>,
    pub norm_query: View<B>,
    pub norm_conv: View<B>,
    pub conv1d: View<B>,
}

/// Per-slot slice descriptor for batched multi-slot PLE execution.
pub(crate) struct PleBatchSlot<'a, B: Backend> {
    pub state: &'a PleGpuState<B>,
    pub replay: Option<&'a PleReplay<B>>,
    pub row_off: u32,
    pub rows: u32,
}

/// GPU + CPU recurrent state for one PLE layer.
pub(crate) struct PleGpuState<B: Backend> {
    pub hash: PleHashState,
    /// Dilated causal conv1d rolling history `[(conv_k - 1) * dilation, hc_width]` (BF16).
    pub conv_state: View<B>,
    pub hist_len: u32,
}

impl<B: Backend> PleGpuLayer<B> {
    pub fn load(
        pack: Arc<Pack>,
        loader: &GpuPackLoader<'_, B>,
        layer_idx: usize,
        ple_ordinal: usize,
        tc: &TextConfig,
        ple_mode: PleMode,
    ) -> Result<Self> {
        let hc_w = tc.hc_width();
        let p = format!("layers.{layer_idx}.ple");
        let cpu_reader = PackReader::with_mode(loader.pack, loader.report, loader.norm_mode);
        let hash_params = cpu_reader.load_ple_hash_params(layer_idx, ple_ordinal)?;
        let table = PleTable::open(pack, loader.report, layer_idx, tc, ple_mode)?;

        Ok(Self {
            hc_count: tc.hc_count,
            hidden_size: tc.hidden_size,
            conv_k: tc.ple_conv_kernel_size,
            conv_dilation: tc.ple_conv_dilation,
            eps: tc.rms_norm_eps,
            hash_params,
            table,
            key_proj: loader.load_linear_2d(&format!("{p}.key_proj"), hc_w, tc.ple_embed_dim)?,
            value_proj: loader.load_linear_2d(
                &format!("{p}.value_proj"),
                tc.hidden_size,
                tc.ple_embed_dim,
            )?,
            norm_key: loader.load_delta_norm_f32(&format!("{p}.norm_key.weight"), hc_w as usize)?,
            norm_query: loader
                .load_delta_norm_f32(&format!("{p}.norm_query.weight"), hc_w as usize)?,
            norm_conv: loader
                .load_delta_norm_f32(&format!("{p}.norm_conv.weight"), hc_w as usize)?,
            conv1d: loader.load_conv1d_f32(
                &format!("{p}.conv1d.weight"),
                hc_w as usize,
                tc.ple_conv_kernel_size as usize,
            )?,
        })
    }

    pub fn new_state(&self, kit: &Kit<B>) -> Result<PleGpuState<B>> {
        let hist_len = self.conv_k.saturating_sub(1) * self.conv_dilation;
        let channels = self.hc_count * self.hidden_size;
        let conv_state = kit.alloc_state(Elem::F32, u64::from(hist_len) * u64::from(channels))?;
        Ok(PleGpuState {
            hash: self.hash_params.init_state(),
            conv_state,
            hist_len,
        })
    }

    /// Gathers BF16 PLE embeddings for `token_ids` on the CPU (advancing `state.hash`), reusing
    /// `bf16_scratch`, and uploads them into a tiny GPU staging view `[T, ple_embed_dim]` (BF16).
    pub fn gather_and_stage(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &mut PleGpuState<B>,
        token_ids: &[u32],
        id_scratch: &mut Vec<u64>,
        bf16_scratch: &mut Vec<u16>,
    ) -> Result<View<B>> {
        id_scratch.clear();
        for &tok in token_ids {
            let ids = self.hash_params.hash_step(&mut state.hash, tok);
            id_scratch.extend_from_slice(&ids);
        }
        self.table.gather_bf16_into(id_scratch, bf16_scratch);
        let elems = bf16_scratch.len() as u64;
        let view = kit.scratch(batch, Elem::BF16, elems)?;
        kit.backend()
            .write(&view.buf, view.offset, &host::u16_bytes(bf16_scratch))?;
        Ok(view)
    }

    /// Gathers and uploads `[rows, ple_embed_dim]` BF16 n-gram embeddings for a speculative tree
    /// along `parents` WITHOUT mutating `state.hash`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_and_stage_tree(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &PleGpuState<B>,
        token_ids: &[u32],
        parents: &[u32],
        id_scratch: &mut Vec<u64>,
        bf16_scratch: &mut Vec<u16>,
    ) -> Result<View<B>> {
        id_scratch.clear();
        let mut node_hashes: Vec<PleHashState> = Vec::with_capacity(token_ids.len());
        for (t, &tok) in token_ids.iter().enumerate() {
            let mut h_st = if t == 0 {
                state.hash.clone()
            } else {
                node_hashes[parents[t] as usize].clone()
            };
            let ids = self.hash_params.hash_step(&mut h_st, tok);
            id_scratch.extend_from_slice(&ids);
            node_hashes.push(h_st);
        }
        self.table.gather_bf16_into(id_scratch, bf16_scratch);
        let elems = bf16_scratch.len() as u64;
        let view = kit.scratch(batch, Elem::BF16, elems)?;
        kit.backend()
            .write(&view.buf, view.offset, &host::u16_bytes(bf16_scratch))?;
        Ok(view)
    }

    fn prepare_normed_and_gv(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        ple_emb: &View<B>,
        h: &View<B>,
        rows: u32,
    ) -> Result<(View<B>, View<B>)> {
        let hc_w = self.hc_count * self.hidden_size;
        let total_hc = u64::from(rows) * u64::from(hc_w);
        let total_d = u64::from(rows) * u64::from(self.hidden_size);

        let act = h.elem;
        let key_raw = kit.scratch(batch, act, total_hc)?;
        let k = kit.scratch(batch, act, total_hc)?;
        let v = kit.scratch(batch, act, total_d)?;
        let q = kit.scratch(batch, act, total_hc)?;
        let gv = kit.scratch(batch, act, total_hc)?;
        let normed = kit.scratch(batch, act, total_hc)?;

        GpuLinear::forward_multi(
            kit,
            batch,
            ple_emb,
            rows,
            &[(&self.key_proj, &key_raw), (&self.value_proj, &v)],
        )?;

        grouped_rmsnorm_plus1(
            kit,
            batch,
            &key_raw,
            &self.norm_key,
            rows,
            self.hc_count,
            self.hidden_size,
            self.eps,
            false,
            &k,
        )?;
        grouped_rmsnorm_plus1(
            kit,
            batch,
            h,
            &self.norm_query,
            rows,
            self.hc_count,
            self.hidden_size,
            self.eps,
            false,
            &q,
        )?;

        let inv_sqrt_d = 1.0f32 / (self.hidden_size as f32).sqrt();
        let gx = count("ple_gate_gv", u64::from(self.hc_count) * 32)?;
        PLE_GATE_GV.run(
            kit,
            batch,
            &[("OutT", ty(gv.elem))],
            &[
                Arg::Buf(&k),
                Arg::Buf(&q),
                Arg::Buf(&v),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(self.hc_count),
                Arg::scalar_u32(self.hidden_size),
                Arg::scalar_f32(inv_sqrt_d),
            ],
            &[&gv],
            [gx, rows, 1],
            [128, 1, 1],
        )?;

        grouped_rmsnorm_plus1(
            kit,
            batch,
            &gv,
            &self.norm_conv,
            rows,
            self.hc_count,
            self.hidden_size,
            self.eps,
            false,
            &normed,
        )?;
        Ok((normed, gv))
    }

    /// Executes the GPU PLE block in place on `h [rows, hc_width]`: `H += gv + silu(conv1d(norm_conv(gv)))`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &PleGpuState<B>,
        ple_emb: &View<B>,
        h: &View<B>,
        rows: u32,
        replay: Option<&PleReplay<B>>,
    ) -> Result<()> {
        let hc_w = self.hc_count * self.hidden_size;
        let total_hc = u64::from(rows) * u64::from(hc_w);
        let (normed, gv) = self.prepare_normed_and_gv(kit, batch, ple_emb, h, rows)?;

        PLE_CONV_ADD.run(
            kit,
            batch,
            &[("OutT", ty(h.elem))],
            &[
                Arg::Buf(&normed),
                Arg::Buf(&gv),
                Arg::Buf(&self.conv1d),
                Arg::Buf(&state.conv_state),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(hc_w),
                Arg::scalar_u32(self.conv_k),
                Arg::scalar_u32(self.conv_dilation),
            ],
            &[h],
            [hc_w, rows, 1],
            [256, 1, 1],
        )?;

        if let Some(r) = replay {
            let dst = r.normed.slice(0, total_hc);
            kit.ops.copy(batch, &normed, &dst)?;
        }

        update_conv_state(
            kit,
            batch,
            &normed,
            &state.conv_state,
            rows,
            hc_w,
            state.hist_len,
        )
    }

    /// Read-only tree variant of [`Self::forward_gpu`]: follows `node_depths`/`tree_anc` without
    /// mutating `state.conv_state` and records `normed` into `replay`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu_tree(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        state: &PleGpuState<B>,
        ple_emb: &View<B>,
        h: &View<B>,
        rows: u32,
        node_depths: &View<B>,
        tree_anc: &View<B>,
        replay: Option<&PleReplay<B>>,
    ) -> Result<()> {
        let hc_w = self.hc_count * self.hidden_size;
        let total_hc = u64::from(rows) * u64::from(hc_w);
        let (normed, gv) = self.prepare_normed_and_gv(kit, batch, ple_emb, h, rows)?;

        PLE_CONV_ADD_TREE.run(
            kit,
            batch,
            &[("OutT", ty(h.elem))],
            &[
                Arg::Buf(&normed),
                Arg::Buf(&gv),
                Arg::Buf(&self.conv1d),
                Arg::Buf(&state.conv_state),
                Arg::Buf(node_depths),
                Arg::Buf(tree_anc),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(hc_w),
                Arg::scalar_u32(self.conv_k),
                Arg::scalar_u32(self.conv_dilation),
            ],
            &[h],
            [hc_w, rows, 1],
            [256, 1, 1],
        )?;

        if let Some(r) = replay {
            let dst = r.normed.slice(0, total_hc);
            kit.ops.copy(batch, &normed, &dst)?;
        }
        Ok(())
    }

    /// Gathers BF16 PLE embeddings for multiple independent slots in ONE deduplicated table lookup
    /// (sharing parallel `pread` across all slots' cold misses) and uploads one contiguous
    /// `[total_rows, ple_embed_dim]` BF16 view.
    pub fn gather_and_stage_batch(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        slots: &mut [(&mut PleGpuState<B>, &[u32])],
        id_scratch: &mut Vec<u64>,
        bf16_scratch: &mut Vec<u16>,
    ) -> Result<View<B>> {
        id_scratch.clear();
        for (st, toks) in slots.iter_mut() {
            for &tok in *toks {
                let ids = self.hash_params.hash_step(&mut st.hash, tok);
                id_scratch.extend_from_slice(&ids);
            }
        }
        self.table.gather_bf16_into(id_scratch, bf16_scratch);
        let elems = bf16_scratch.len() as u64;
        let view = kit.scratch(batch, Elem::BF16, elems)?;
        kit.backend()
            .write(&view.buf, view.offset, &host::u16_bytes(bf16_scratch))?;
        Ok(view)
    }

    /// Executes the GPU PLE block across multiple independent slots sharing ONE `key_proj`/
    /// `value_proj` read and row-wise gating/norm pass, then updating each slot's causal conv state
    /// independently on its contiguous row slice.
    pub fn forward_gpu_batch(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        slots: &[PleBatchSlot<'_, B>],
        ple_emb: &View<B>,
        h: &View<B>,
        total_rows: u32,
    ) -> Result<()> {
        let hc_w = self.hc_count * self.hidden_size;
        let total_hc = u64::from(total_rows) * u64::from(hc_w);
        let total_d = u64::from(total_rows) * u64::from(self.hidden_size);

        let act = h.elem;
        let key_raw = kit.scratch(batch, act, total_hc)?;
        let k = kit.scratch(batch, act, total_hc)?;
        let v = kit.scratch(batch, act, total_d)?;
        let q = kit.scratch(batch, act, total_hc)?;
        let gv = kit.scratch(batch, act, total_hc)?;
        let normed = kit.scratch(batch, act, total_hc)?;

        GpuLinear::forward_multi(
            kit,
            batch,
            ple_emb,
            total_rows,
            &[(&self.key_proj, &key_raw), (&self.value_proj, &v)],
        )?;

        grouped_rmsnorm_plus1(
            kit,
            batch,
            &key_raw,
            &self.norm_key,
            total_rows,
            self.hc_count,
            self.hidden_size,
            self.eps,
            false,
            &k,
        )?;
        grouped_rmsnorm_plus1(
            kit,
            batch,
            h,
            &self.norm_query,
            total_rows,
            self.hc_count,
            self.hidden_size,
            self.eps,
            false,
            &q,
        )?;

        let inv_sqrt_d = 1.0f32 / (self.hidden_size as f32).sqrt();
        let gx = count("ple_gate_gv", u64::from(self.hc_count) * 32)?;
        PLE_GATE_GV.run(
            kit,
            batch,
            &[("OutT", ty(gv.elem))],
            &[
                Arg::Buf(&k),
                Arg::Buf(&q),
                Arg::Buf(&v),
                Arg::scalar_u32(total_rows),
                Arg::scalar_u32(self.hc_count),
                Arg::scalar_u32(self.hidden_size),
                Arg::scalar_f32(inv_sqrt_d),
            ],
            &[&gv],
            [gx, total_rows, 1],
            [128, 1, 1],
        )?;

        grouped_rmsnorm_plus1(
            kit,
            batch,
            &gv,
            &self.norm_conv,
            total_rows,
            self.hc_count,
            self.hidden_size,
            self.eps,
            false,
            &normed,
        )?;

        let stride = u64::from(hc_w);
        for slot in slots {
            let off = u64::from(slot.row_off) * stride;
            let len = u64::from(slot.rows) * stride;
            let normed_s = normed.slice(off, len);
            let gv_s = gv.slice(off, len);
            let h_s = h.slice(off, len);
            PLE_CONV_ADD.run(
                kit,
                batch,
                &[("OutT", ty(h.elem))],
                &[
                    Arg::Buf(&normed_s),
                    Arg::Buf(&gv_s),
                    Arg::Buf(&self.conv1d),
                    Arg::Buf(&slot.state.conv_state),
                    Arg::scalar_u32(slot.rows),
                    Arg::scalar_u32(hc_w),
                    Arg::scalar_u32(self.conv_k),
                    Arg::scalar_u32(self.conv_dilation),
                ],
                &[&h_s],
                [hc_w, slot.rows, 1],
                [256, 1, 1],
            )?;
            if let Some(r) = slot.replay {
                let dst = r.normed.slice(0, len);
                kit.ops.copy(batch, &normed_s, &dst)?;
            }
            update_conv_state(
                kit,
                batch,
                &normed_s,
                &slot.state.conv_state,
                slot.rows,
                hc_w,
                slot.state.hist_len,
            )?;
        }
        Ok(())
    }
}
