//! Lossless PLE host/mmap n-gram table provider (`PleMode::Mmap` = 0 GiB GPU wired RAM,
//! `PleMode::Resident` = lossless Q8/BF16 in host RAM) and clean-room Metal PLE layer execution.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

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

struct MmapPackSegment {
    start_row: u64,
    w_id: TensorId,
    s_id: Option<TensorId>,
    b_id: Option<TensorId>,
    encoding: SegmentEncoding,
}

struct MmapShardSegment {
    start_row: u64,
    w_idx: usize,
    s_idx: Option<usize>,
    b_idx: Option<usize>,
    encoding: SegmentEncoding,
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
    MmapPack {
        pack: Arc<Pack>,
        segments: Vec<MmapPackSegment>,
    },
    MmapShard {
        shard: Shard,
        segments: Vec<MmapShardSegment>,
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
    pub fn gather_bf16_into(&self, ngram_ids: &[u64], out: &mut Vec<u16>) {
        out.clear();
        let needed = ngram_ids.len() * self.head_dim;
        if out.capacity() < needed {
            out.reserve(needed - out.len());
        }
        match &self.backend {
            PleTableBackend::MmapPack { pack, segments } => {
                for &row_id in ngram_ids {
                    let seg = find_segment(segments, |s| s.start_row, row_id);
                    let local_row = (row_id - seg.start_row) as usize;
                    let w_b = pack.bytes(seg.w_id);
                    let s_b = seg.s_id.map(|id| pack.bytes(id));
                    let b_b = seg.b_id.map(|id| pack.bytes(id));
                    decode_row_to_bf16(w_b, s_b, b_b, local_row, self.head_dim, seg.encoding, out);
                }
            }
            PleTableBackend::MmapShard { shard, segments } => {
                let tensors = shard.tensors();
                for &row_id in ngram_ids {
                    let seg = find_segment(segments, |s| s.start_row, row_id);
                    let local_row = (row_id - seg.start_row) as usize;
                    let w_b = shard.bytes(&tensors[seg.w_idx]);
                    let s_b = seg.s_idx.map(|i| shard.bytes(&tensors[i]));
                    let b_b = seg.b_idx.map(|i| shard.bytes(&tensors[i]));
                    decode_row_to_bf16(w_b, s_b, b_b, local_row, self.head_dim, seg.encoding, out);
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

        let mut mmap_segs = Vec::with_capacity(mod_prefixes.len());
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
                PleMode::Mmap => mmap_segs.push(MmapPackSegment {
                    start_row: cursor,
                    w_id,
                    s_id,
                    b_id,
                    encoding: enc,
                }),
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
            PleMode::Mmap => PleTableBackend::MmapPack {
                pack,
                segments: mmap_segs,
            },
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
        let w_idx = *by_name
            .get("weight")
            .or_else(|| by_name.get("ple.ngram_embedding.weight"))
            .or_else(|| by_name.get("ngram_embedding.weight"))
            .ok_or_else(|| Qwen4Error::Weight("external PLE shard missing `weight`".into()))?;
        let w_e = &shard.tensors()[w_idx];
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
        let s_e = s_idx.map(|i| &shard.tensors()[i]);
        let b_e = b_idx.map(|i| &shard.tensors()[i]);

        let (num_rows, enc) = inspect_segment(&w_e.name, w_e, s_e, b_e, head_dim)?;
        let backend = match mode {
            PleMode::Mmap => PleTableBackend::MmapShard {
                segments: vec![MmapShardSegment {
                    start_row: 0,
                    w_idx,
                    s_idx,
                    b_idx,
                    encoding: enc,
                }],
                shard,
            },
            PleMode::Resident => {
                let tensors = shard.tensors();
                let data = build_resident_segment(
                    shard.bytes(&tensors[w_idx]),
                    s_idx.map(|i| shard.bytes(&tensors[i])),
                    b_idx.map(|i| shard.bytes(&tensors[i])),
                    num_rows as usize,
                    head_dim,
                    enc,
                )?;
                PleTableBackend::Resident {
                    segments: vec![ResidentSegment { start_row: 0, data }],
                }
            }
        };

        Ok(Self {
            mode,
            head_dim,
            total_rows: num_rows,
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

        let mut mmap_segs = Vec::with_capacity(weight_keys.len());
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
                PleMode::Mmap => mmap_segs.push(MmapPackSegment {
                    start_row: cursor,
                    w_id,
                    s_id,
                    b_id,
                    encoding: enc,
                }),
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
            PleMode::Mmap => PleTableBackend::MmapPack {
                pack,
                segments: mmap_segs,
            },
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

fn decode_row_to_bf16(
    w_b: &[u8],
    s_b: Option<&[u8]>,
    b_b: Option<&[u8]>,
    local_row: usize,
    head_dim: usize,
    enc: SegmentEncoding,
    out: &mut Vec<u16>,
) {
    match enc {
        SegmentEncoding::Bf16 => {
            let start = local_row * head_dim * 2;
            let slice = &w_b[start..start + head_dim * 2];
            for &c in slice.as_chunks::<2>().0 {
                out.push(u16::from_le_bytes(c));
            }
        }
        SegmentEncoding::F16 => {
            let start = local_row * head_dim * 2;
            let slice = &w_b[start..start + head_dim * 2];
            for &c in slice.as_chunks::<2>().0 {
                out.push(bf16::from_f32(f16::from_le_bytes(c).to_f32()).to_bits());
            }
        }
        SegmentEncoding::F32 => {
            let start = local_row * head_dim * 4;
            let slice = &w_b[start..start + head_dim * 4];
            for &c in slice.as_chunks::<4>().0 {
                out.push(bf16::from_f32(f32::from_le_bytes(c)).to_bits());
            }
        }
        SegmentEncoding::Q8Symmetric { scale_dtype } => {
            let sc = read_float_elem(s_b.expect("q8 scales"), scale_dtype, local_row);
            let start = local_row * head_dim;
            let row = &w_b[start..start + head_dim];
            for &byte in row {
                out.push(bf16::from_f32(f32::from(byte as i8) * sc).to_bits());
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
            let rb = &w_b[local_row * bytes_per_row..(local_row + 1) * bytes_per_row];
            let s_bytes = s_b.expect("mlx scales");
            let b_bytes = b_b.expect("mlx biases");
            let mask = (1u16 << bits) - 1;
            let g_base = local_row * groups_per_row;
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
                let sc = read_float_elem(s_bytes, scale_dtype, g);
                let bi = read_float_elem(b_bytes, bias_dtype, g);
                out.push(bf16::from_f32(f32::from(raw) * sc + bi).to_bits());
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
        let total_d = u64::from(rows) * u64::from(self.hidden_size);

        let key_raw = kit.scratch(batch, Elem::F32, total_hc)?;
        let k = kit.scratch(batch, Elem::F32, total_hc)?;
        let v = kit.scratch(batch, Elem::F32, total_d)?;
        let q = kit.scratch(batch, Elem::F32, total_hc)?;
        let gv = kit.scratch(batch, Elem::F32, total_hc)?;
        let normed = kit.scratch(batch, Elem::F32, total_hc)?;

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
}
