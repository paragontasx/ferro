//! Clean-room header-only EXL3 admission (`mul1` and `mcg`), side-sign bitfield unpacking, and summary stats.

use std::collections::{BTreeMap, BTreeSet};

use exl3_ref::{Codebook, MCG_MULT, MUL1_MULT};
use half::f16;
use safetensors_mmap::{Dtype, Pack, TensorId};

use crate::rate::Rate;

/// Input or output Hadamard side vector storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// Pre-unpacked `F16` sign/scale vector (`suh` / `svh`).
    Scale(TensorId),
    /// Bit-packed `I16`/`U16` sign vector (`su` / `sv`), 16 bits per word LSB-first (`1 => -1.0, 0 => +1.0`).
    Signs(TensorId),
}

impl Side {
    pub fn tensor_id(self) -> TensorId {
        match self {
            Side::Scale(id) | Side::Signs(id) => id,
        }
    }
}

/// Unpacks legacy `su`/`sv` packed `I16` sign words (`bit set => -1.0`, `clear => +1.0`) into `f16`.
pub fn unpack_sign_bitfield(bytes: &[u8], expected_len: usize) -> Vec<f16> {
    let mut out = Vec::with_capacity(expected_len);
    for idx in 0..expected_len {
        let word_idx = idx >> 4;
        let bit_idx = idx & 15;
        let w = u16::from_le_bytes([bytes[2 * word_idx], bytes[2 * word_idx + 1]]);
        let val = if ((w >> bit_idx) & 1) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        out.push(f16::from_f32(val));
    }
    out
}

/// One admitted EXL3 quantized linear projection group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrellisGroup {
    pub base: String,
    pub in_features: u32,
    pub out_features: u32,
    pub rate: Rate,
    pub codebook: Codebook,
    pub trellis: TensorId,
    pub input: Side,
    pub output: Side,
    pub marker: TensorId,
    pub bias: Option<TensorId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorClass {
    Trellis,
    SideScale,
    SideSigns,
    CodebookMarker,
    GroupBias,
    Plain(Dtype),
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefusalCode {
    TrellisDtype,
    TrellisRank,
    TrellisDims,
    UnsupportedRate,
    SideMissing,
    SideDtype,
    SideShape,
    MarkerMissingOrConflicting,
    MarkerDtype,
    MarkerValue,
    BiasDtype,
    BiasShape,
    DisallowedPlainDtype,
    UnknownTensorDtype,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Admitted,
    Refused(RefusalCode),
}

#[derive(Clone, Debug)]
pub struct TensorVerdict {
    pub id: TensorId,
    pub class: TensorClass,
    pub verdict: Verdict,
    pub detail: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerCheck {
    Value,
    PresenceOnly,
}

/// Policy governing EXL3 admission (`v1` or `v1_headers_only`).
#[derive(Clone, Debug)]
pub struct AdmitPolicy {
    pub codebooks: Vec<Codebook>,
    pub min_n: u32,
    pub max_n: u32,
    pub plain_dtypes: Vec<Dtype>,
    pub marker_check: MarkerCheck,
}

impl AdmitPolicy {
    pub fn v1() -> Self {
        Self {
            codebooks: vec![Codebook::Mul1, Codebook::Mcg],
            min_n: 16,
            max_n: 128,
            plain_dtypes: vec![Dtype::BF16, Dtype::F16, Dtype::F32, Dtype::I64],
            marker_check: MarkerCheck::Value,
        }
    }

    pub fn v1_headers_only() -> Self {
        Self {
            marker_check: MarkerCheck::PresenceOnly,
            ..Self::v1()
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub shards: usize,
    pub tensors: usize,
    pub groups: usize,
    pub group_tensors: usize,
    pub unknown: usize,
    pub refused_tensors: usize,
    pub refused_groups: usize,
    pub groups_by_n: BTreeMap<u32, u64>,
    pub groups_by_codebook: BTreeMap<&'static str, u64>,
    pub plain_counts: BTreeMap<&'static str, u64>,
    pub plain_bytes_by_dtype: BTreeMap<&'static str, u64>,
    pub trellis_bytes: u64,
    pub side_bytes: u64,
    pub marker_bytes: u64,
    pub bias_bytes: u64,
    pub plain_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Admission {
    pub verdicts: Vec<TensorVerdict>,
    pub groups: Vec<TrellisGroup>,
    pub summary: Summary,
}

impl Admission {
    pub fn ok(&self) -> bool {
        self.summary.unknown == 0 && self.summary.refused_tensors == 0
    }
}

struct GroupCandidate {
    trellis: TensorId,
    suh: Option<TensorId>,
    su: Option<TensorId>,
    svh: Option<TensorId>,
    sv: Option<TensorId>,
    mul1: Option<TensorId>,
    mcg: Option<TensorId>,
    bias: Option<TensorId>,
}

fn split_base_leaf(name: &str) -> (&str, &str) {
    match name.rsplit_once('.') {
        Some((b, l)) => (b, l),
        None => ("", name),
    }
}

fn codebook_label(cb: Codebook) -> &'static str {
    match cb {
        Codebook::Mul1 => "mul1",
        Codebook::Mcg => "mcg",
        Codebook::Mul1E4m3 => "mul1_e4m3",
        Codebook::McgE4m3 => "mcg_e4m3",
    }
}

fn validate_side(
    pack: &Pack,
    h_opt: Option<TensorId>,
    bits_opt: Option<TensorId>,
    expected_len: u32,
) -> Result<Side, RefusalCode> {
    if let Some(id) = h_opt {
        let e = pack.entry(id);
        if e.dtype != Some(Dtype::F16) {
            return Err(RefusalCode::SideDtype);
        }
        if e.shape.as_slice() != [u64::from(expected_len)] {
            return Err(RefusalCode::SideShape);
        }
        Ok(Side::Scale(id))
    } else if let Some(id) = bits_opt {
        let e = pack.entry(id);
        if !matches!(e.dtype, Some(Dtype::I16 | Dtype::U16)) {
            return Err(RefusalCode::SideDtype);
        }
        if e.shape.as_slice() != [u64::from(expected_len / 16)] {
            return Err(RefusalCode::SideShape);
        }
        Ok(Side::Signs(id))
    } else {
        Err(RefusalCode::SideMissing)
    }
}

fn validate_group(
    pack: &Pack,
    base: &str,
    cand: &GroupCandidate,
    policy: &AdmitPolicy,
) -> Result<TrellisGroup, RefusalCode> {
    let te = pack.entry(cand.trellis);
    if !matches!(te.dtype, Some(Dtype::I16 | Dtype::U16)) {
        return Err(RefusalCode::TrellisDtype);
    }
    if te.shape.len() != 3 {
        return Err(RefusalCode::TrellisRank);
    }
    let (it, ot, n_raw) = (te.shape[0], te.shape[1], te.shape[2]);
    if it == 0 || ot == 0 || !it.is_multiple_of(8) || !ot.is_multiple_of(8) {
        return Err(RefusalCode::TrellisDims);
    }
    let rate = Rate::from_n(n_raw)
        .filter(|r| r.n() >= policy.min_n && r.n() <= policy.max_n)
        .ok_or(RefusalCode::UnsupportedRate)?;

    let in_features = (it * 16) as u32;
    let out_features = (ot * 16) as u32;

    let input = validate_side(pack, cand.suh, cand.su, in_features)?;
    let output = validate_side(pack, cand.svh, cand.sv, out_features)?;

    let (codebook, marker) = match (cand.mul1, cand.mcg) {
        (Some(id), None) => (Codebook::Mul1, id),
        (None, Some(id)) => (Codebook::Mcg, id),
        _ => return Err(RefusalCode::MarkerMissingOrConflicting),
    };
    if !policy.codebooks.contains(&codebook) {
        return Err(RefusalCode::MarkerMissingOrConflicting);
    }

    let me = pack.entry(marker);
    if me.dtype != Some(Dtype::I32) || !me.shape.is_empty() {
        return Err(RefusalCode::MarkerDtype);
    }
    if policy.marker_check == MarkerCheck::Value {
        let bytes = pack.bytes(marker);
        let got = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let want = match codebook {
            Codebook::Mul1 => MUL1_MULT,
            Codebook::Mcg => MCG_MULT,
            _ => unreachable!(),
        };
        if got != want {
            return Err(RefusalCode::MarkerValue);
        }
    }

    if let Some(bias_id) = cand.bias {
        let be = pack.entry(bias_id);
        if !matches!(be.dtype, Some(Dtype::F16 | Dtype::BF16 | Dtype::F32)) {
            return Err(RefusalCode::BiasDtype);
        }
        if be.shape.as_slice() != [u64::from(out_features)] {
            return Err(RefusalCode::BiasShape);
        }
    }

    Ok(TrellisGroup {
        base: base.to_string(),
        in_features,
        out_features,
        rate,
        codebook,
        trellis: cand.trellis,
        input,
        output,
        marker,
        bias: cand.bias,
    })
}

/// Inspects every tensor in `pack` under `policy`, admitting native EXL3 trellis groups and plain tensors.
pub fn admit_exl3(pack: &Pack, policy: &AdmitPolicy) -> Admission {
    let mut bases_with_trellis: BTreeSet<String> = BTreeSet::new();
    for id in pack.ids() {
        let (base, leaf) = split_base_leaf(&pack.entry(id).name);
        if leaf == "trellis" {
            bases_with_trellis.insert(base.to_string());
        }
    }

    let mut cands: BTreeMap<String, GroupCandidate> = BTreeMap::new();
    for id in pack.ids() {
        let (base, leaf) = split_base_leaf(&pack.entry(id).name);
        if !bases_with_trellis.contains(base) {
            continue;
        }
        let cand = cands
            .entry(base.to_string())
            .or_insert_with(|| GroupCandidate {
                trellis: id,
                suh: None,
                su: None,
                svh: None,
                sv: None,
                mul1: None,
                mcg: None,
                bias: None,
            });
        match leaf {
            "trellis" => cand.trellis = id,
            "suh" => cand.suh = Some(id),
            "su" => cand.su = Some(id),
            "svh" => cand.svh = Some(id),
            "sv" => cand.sv = Some(id),
            "mul1" => cand.mul1 = Some(id),
            "mcg" => cand.mcg = Some(id),
            "bias" => cand.bias = Some(id),
            _ => {}
        }
    }

    let mut group_results: BTreeMap<String, Result<TrellisGroup, RefusalCode>> = BTreeMap::new();
    let mut groups = Vec::new();
    let mut summary = Summary {
        shards: pack.shards().len(),
        tensors: pack.len(),
        ..Summary::default()
    };

    for (base, cand) in &cands {
        let res = validate_group(pack, base, cand, policy);
        match &res {
            Ok(g) => {
                summary.groups += 1;
                *summary.groups_by_n.entry(g.rate.n()).or_insert(0) += 1;
                *summary
                    .groups_by_codebook
                    .entry(codebook_label(g.codebook))
                    .or_insert(0) += 1;
                groups.push(g.clone());
            }
            Err(_) => {
                summary.refused_groups += 1;
            }
        }
        group_results.insert(base.clone(), res);
    }

    let mut verdicts = Vec::with_capacity(pack.len());
    for id in pack.ids() {
        let entry = pack.entry(id);
        let (base, leaf) = split_base_leaf(&entry.name);
        let is_group_leaf = matches!(
            leaf,
            "trellis" | "suh" | "su" | "svh" | "sv" | "mul1" | "mcg" | "bias"
        );
        if is_group_leaf && let Some(res) = group_results.get(base) {
            summary.group_tensors += 1;
            let class = match leaf {
                "trellis" => TensorClass::Trellis,
                "suh" | "svh" => TensorClass::SideScale,
                "su" | "sv" => TensorClass::SideSigns,
                "mul1" | "mcg" => TensorClass::CodebookMarker,
                "bias" => TensorClass::GroupBias,
                _ => unreachable!(),
            };
            let bytes = entry.len();
            match class {
                TensorClass::Trellis => summary.trellis_bytes += bytes,
                TensorClass::SideScale | TensorClass::SideSigns => summary.side_bytes += bytes,
                TensorClass::CodebookMarker => summary.marker_bytes += bytes,
                TensorClass::GroupBias => summary.bias_bytes += bytes,
                _ => {}
            }
            let (verdict, detail) = match res {
                Ok(_) => (Verdict::Admitted, String::new()),
                Err(code) => {
                    summary.refused_tensors += 1;
                    (Verdict::Refused(*code), format!("{code:?}"))
                }
            };
            verdicts.push(TensorVerdict {
                id,
                class,
                verdict,
                detail,
            });
            continue;
        }

        match entry.dtype {
            Some(dt) if policy.plain_dtypes.contains(&dt) => {
                let name = dt.name();
                *summary.plain_counts.entry(name).or_insert(0) += 1;
                *summary.plain_bytes_by_dtype.entry(name).or_insert(0) += entry.len();
                summary.plain_bytes += entry.len();
                verdicts.push(TensorVerdict {
                    id,
                    class: TensorClass::Plain(dt),
                    verdict: Verdict::Admitted,
                    detail: String::new(),
                });
            }
            Some(dt) => {
                summary.refused_tensors += 1;
                verdicts.push(TensorVerdict {
                    id,
                    class: TensorClass::Plain(dt),
                    verdict: Verdict::Refused(RefusalCode::DisallowedPlainDtype),
                    detail: format!("disallowed plain dtype {}", dt.name()),
                });
            }
            None => {
                summary.unknown += 1;
                summary.refused_tensors += 1;
                verdicts.push(TensorVerdict {
                    id,
                    class: TensorClass::Unknown,
                    verdict: Verdict::Refused(RefusalCode::UnknownTensorDtype),
                    detail: format!("unknown dtype {}", entry.dtype_raw),
                });
            }
        }
    }

    Admission {
        verdicts,
        groups,
        summary,
    }
}
