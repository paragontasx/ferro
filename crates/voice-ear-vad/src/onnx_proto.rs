//! Clean-room minimal ONNX `ModelProto` / `GraphProto` Protobuf wire decoder (`#![forbid(unsafe_code)]`).
//!
//! Decodes ONNX initializers (`TensorProto`) and graph nodes (`NodeProto`) with zero external
//! C++ or protobuf runtime dependencies. Supports both `raw_data` (field 9) and typed repeated
//! fields (`float_data` field 4, `int32_data` field 5 — critical for scalar `I8`/`U8` zero-points,
//! `int64_data` field 7) in packed or unpacked Protobuf wire form, plus symmetric/asymmetric
//! per-tensor and per-channel weight dequantization and 2D transposition.

use std::collections::HashMap;

use gpu_rt::Elem;
use gpu_rt::elem::host;

use crate::error::{EarError, Result};

/// ONNX `TensorProto.DataType` enum values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum OnnxDataType {
    Undefined = 0,
    F32 = 1,
    U8 = 2,
    I8 = 3,
    U16 = 4,
    I16 = 5,
    I32 = 6,
    I64 = 7,
    String = 8,
    Bool = 9,
    F16 = 10,
    F64 = 11,
    U32 = 12,
    U64 = 13,
    Bf16 = 16,
}

impl OnnxDataType {
    /// Converts a raw ONNX `TensorProto.data_type` integer into an [`OnnxDataType`].
    pub fn from_raw(v: u64) -> Result<Self> {
        match v {
            0 => Ok(Self::Undefined),
            1 => Ok(Self::F32),
            2 => Ok(Self::U8),
            3 => Ok(Self::I8),
            4 => Ok(Self::U16),
            5 => Ok(Self::I16),
            6 => Ok(Self::I32),
            7 => Ok(Self::I64),
            8 => Ok(Self::String),
            9 => Ok(Self::Bool),
            10 => Ok(Self::F16),
            11 => Ok(Self::F64),
            12 => Ok(Self::U32),
            13 => Ok(Self::U64),
            16 => Ok(Self::Bf16),
            other => Err(EarError::Onnx(format!(
                "unsupported ONNX TensorProto data_type {other}"
            ))),
        }
    }

    /// Bytes per scalar element for fixed-width numeric types.
    pub fn elem_bytes(self) -> Option<usize> {
        match self {
            Self::U8 | Self::I8 | Self::Bool => Some(1),
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => Some(2),
            Self::F32 | Self::I32 | Self::U32 => Some(4),
            Self::F64 | Self::I64 | Self::U64 => Some(8),
            Self::Undefined | Self::String => None,
        }
    }
}

/// Decoded ONNX `TensorProto` initializer borrowing `raw_data` directly from the input buffer.
#[derive(Clone, Debug)]
pub struct OnnxTensor<'a> {
    pub name: String,
    pub dims: Vec<i64>,
    pub data_type: OnnxDataType,
    pub raw_data: Option<&'a [u8]>,
    pub float_data: Vec<f32>,
    pub int32_data: Vec<i32>,
    pub int64_data: Vec<i64>,
}

impl<'a> OnnxTensor<'a> {
    /// Total number of elements (`1` for scalar `dims = []`).
    pub fn numel(&self) -> Result<usize> {
        let mut prod = 1usize;
        for &d in &self.dims {
            if d < 0 {
                return Err(EarError::Onnx(format!(
                    "tensor `{}` has negative dim {d}",
                    self.name
                )));
            }
            prod = prod
                .checked_mul(d as usize)
                .ok_or_else(|| EarError::Onnx(format!("tensor `{}` shape overflow", self.name)))?;
        }
        Ok(prod)
    }

    /// Returns the shape as `Vec<usize>`, rejecting negative dims.
    pub fn shape_usize(&self) -> Result<Vec<usize>> {
        let mut out = Vec::with_capacity(self.dims.len());
        for &d in &self.dims {
            if d < 0 {
                return Err(EarError::Onnx(format!(
                    "tensor `{}` has negative dim {d}",
                    self.name
                )));
            }
            out.push(d as usize);
        }
        Ok(out)
    }

    /// Returns raw byte length of the tensor payload if stored in `raw_data`, else inferred size.
    pub fn byte_len(&self) -> Result<usize> {
        if let Some(raw) = self.raw_data {
            return Ok(raw.len());
        }
        let n = self.numel()?;
        let sz = self.data_type.elem_bytes().ok_or_else(|| {
            EarError::Onnx(format!(
                "tensor `{}` has non-fixed data_type {:?}",
                self.name, self.data_type
            ))
        })?;
        n.checked_mul(sz)
            .ok_or_else(|| EarError::Onnx(format!("tensor `{}` byte_len overflow", self.name)))
    }

    /// Decodes `F32`, `F16`, or `BF16` tensor data into `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let numel = self.numel()?;
        match self.data_type {
            OnnxDataType::F32 => {
                if let Some(raw) = self.raw_data {
                    if raw.len() != numel * 4 {
                        return Err(EarError::Onnx(format!(
                            "tensor `{}` F32 raw_data len {} != expected {}",
                            self.name,
                            raw.len(),
                            numel * 4
                        )));
                    }
                    let (chunks, _) = raw.as_chunks::<4>();
                    Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
                } else if self.float_data.len() == numel {
                    Ok(self.float_data.clone())
                } else {
                    Err(EarError::Onnx(format!(
                        "tensor `{}` F32 float_data len {} != expected {numel}",
                        self.name,
                        self.float_data.len()
                    )))
                }
            }
            OnnxDataType::F16 => {
                if let Some(raw) = self.raw_data {
                    if raw.len() != numel * 2 {
                        return Err(EarError::Onnx(format!(
                            "tensor `{}` F16 raw_data len {} != expected {}",
                            self.name,
                            raw.len(),
                            numel * 2
                        )));
                    }
                    Ok(host::decode_f32(Elem::F16, raw))
                } else if self.int32_data.len() == numel {
                    let mut raw = Vec::with_capacity(numel * 2);
                    for &v in &self.int32_data {
                        raw.extend_from_slice(&(v as u16).to_le_bytes());
                    }
                    Ok(host::decode_f32(Elem::F16, &raw))
                } else {
                    Err(EarError::Onnx(format!(
                        "tensor `{}` F16 missing payload for {numel} elements",
                        self.name
                    )))
                }
            }
            OnnxDataType::Bf16 => {
                if let Some(raw) = self.raw_data {
                    if raw.len() != numel * 2 {
                        return Err(EarError::Onnx(format!(
                            "tensor `{}` BF16 raw_data len {} != expected {}",
                            self.name,
                            raw.len(),
                            numel * 2
                        )));
                    }
                    Ok(host::decode_f32(Elem::BF16, raw))
                } else if self.int32_data.len() == numel {
                    let mut raw = Vec::with_capacity(numel * 2);
                    for &v in &self.int32_data {
                        raw.extend_from_slice(&(v as u16).to_le_bytes());
                    }
                    Ok(host::decode_f32(Elem::BF16, &raw))
                } else {
                    Err(EarError::Onnx(format!(
                        "tensor `{}` BF16 missing payload for {numel} elements",
                        self.name
                    )))
                }
            }
            other => Err(EarError::Onnx(format!(
                "tensor `{}` has dtype {other:?}, expected F32/F16/BF16",
                self.name
            ))),
        }
    }

    /// Decodes a scalar `F32` (or `F16`/`BF16`) tensor.
    pub fn scalar_f32(&self) -> Result<f32> {
        let v = self.to_f32_vec()?;
        if v.len() != 1 {
            return Err(EarError::Onnx(format!(
                "tensor `{}` expected scalar float, got {} elements",
                self.name,
                v.len()
            )));
        }
        Ok(v[0])
    }

    /// Decodes an `I8` tensor into `Vec<i8>` (checking both `raw_data` and `int32_data`).
    pub fn to_i8_vec(&self) -> Result<Vec<i8>> {
        if self.data_type != OnnxDataType::I8 {
            return Err(EarError::Onnx(format!(
                "tensor `{}` has dtype {:?}, expected I8",
                self.name, self.data_type
            )));
        }
        let numel = self.numel()?;
        if let Some(raw) = self.raw_data {
            if raw.len() != numel {
                return Err(EarError::Onnx(format!(
                    "tensor `{}` I8 raw_data len {} != expected {numel}",
                    self.name,
                    raw.len()
                )));
            }
            Ok(raw.iter().map(|&b| b as i8).collect())
        } else if self.int32_data.len() == numel {
            Ok(self.int32_data.iter().map(|&v| v as i8).collect())
        } else {
            Err(EarError::Onnx(format!(
                "tensor `{}` I8 int32_data len {} != expected {numel}",
                self.name,
                self.int32_data.len()
            )))
        }
    }

    /// Decodes a `U8` tensor into `Vec<u8>` (checking both `raw_data` and `int32_data`).
    pub fn to_u8_vec(&self) -> Result<Vec<u8>> {
        if self.data_type != OnnxDataType::U8 {
            return Err(EarError::Onnx(format!(
                "tensor `{}` has dtype {:?}, expected U8",
                self.name, self.data_type
            )));
        }
        let numel = self.numel()?;
        if let Some(raw) = self.raw_data {
            if raw.len() != numel {
                return Err(EarError::Onnx(format!(
                    "tensor `{}` U8 raw_data len {} != expected {numel}",
                    self.name,
                    raw.len()
                )));
            }
            Ok(raw.to_vec())
        } else if self.int32_data.len() == numel {
            Ok(self.int32_data.iter().map(|&v| v as u8).collect())
        } else {
            Err(EarError::Onnx(format!(
                "tensor `{}` U8 int32_data len {} != expected {numel}",
                self.name,
                self.int32_data.len()
            )))
        }
    }

    /// Returns a borrowed raw byte slice when the tensor is 1-byte (`I8`/`U8`) and stored in `raw_data`.
    pub fn raw_bytes_exact(&self) -> Result<&'a [u8]> {
        let numel = self.numel()?;
        let sz = self.data_type.elem_bytes().ok_or_else(|| {
            EarError::Onnx(format!(
                "tensor `{}` non-fixed dtype {:?}",
                self.name, self.data_type
            ))
        })?;
        let raw = self.raw_data.ok_or_else(|| {
            EarError::Onnx(format!("tensor `{}` has no raw_data payload", self.name))
        })?;
        if raw.len() != numel * sz {
            return Err(EarError::Onnx(format!(
                "tensor `{}` raw_data len {} != expected {}",
                self.name,
                raw.len(),
                numel * sz
            )));
        }
        Ok(raw)
    }

    /// Decodes an `I32`, `I8`, or `U8` tensor into `Vec<i32>` (preserving signedness for `I8`/`I32`
    /// and unsignedness for `U8`, reading `raw_data` or `int32_data`).
    pub fn to_i32_vec(&self) -> Result<Vec<i32>> {
        let numel = self.numel()?;
        match self.data_type {
            OnnxDataType::I32 => {
                if let Some(raw) = self.raw_data {
                    if raw.len() != numel * 4 {
                        return Err(EarError::Onnx(format!(
                            "tensor `{}` I32 raw_data len {} != expected {}",
                            self.name,
                            raw.len(),
                            numel * 4
                        )));
                    }
                    let (chunks, _) = raw.as_chunks::<4>();
                    Ok(chunks.iter().map(|c| i32::from_le_bytes(*c)).collect())
                } else if self.int32_data.len() == numel {
                    Ok(self.int32_data.clone())
                } else {
                    Err(EarError::Onnx(format!(
                        "tensor `{}` I32 int32_data len {} != expected {numel}",
                        self.name,
                        self.int32_data.len()
                    )))
                }
            }
            OnnxDataType::I8 => Ok(self.to_i8_vec()?.into_iter().map(i32::from).collect()),
            OnnxDataType::U8 => Ok(self.to_u8_vec()?.into_iter().map(i32::from).collect()),
            other => Err(EarError::Onnx(format!(
                "tensor `{}` has dtype {other:?}, expected I32/I8/U8",
                self.name
            ))),
        }
    }

    /// Decodes an `I64` tensor into `Vec<i64>` (checking both `raw_data` and `int64_data`).
    pub fn to_i64_vec(&self) -> Result<Vec<i64>> {
        if self.data_type != OnnxDataType::I64 {
            return Err(EarError::Onnx(format!(
                "tensor `{}` has dtype {:?}, expected I64",
                self.name, self.data_type
            )));
        }
        let numel = self.numel()?;
        if let Some(raw) = self.raw_data {
            if raw.len() != numel * 8 {
                return Err(EarError::Onnx(format!(
                    "tensor `{}` I64 raw_data len {} != expected {}",
                    self.name,
                    raw.len(),
                    numel * 8
                )));
            }
            let (chunks, _) = raw.as_chunks::<8>();
            Ok(chunks.iter().map(|c| i64::from_le_bytes(*c)).collect())
        } else if self.int64_data.len() == numel {
            Ok(self.int64_data.clone())
        } else {
            Err(EarError::Onnx(format!(
                "tensor `{}` I64 int64_data len {} != expected {numel}",
                self.name,
                self.int64_data.len()
            )))
        }
    }

    /// Decodes a scalar integer (`I8`, `U8`, or `I32`) tensor as `i32`.
    pub fn scalar_i32(&self) -> Result<i32> {
        let v = self.to_i32_vec()?;
        if v.len() != 1 {
            return Err(EarError::Onnx(format!(
                "tensor `{}` expected scalar integer, got {} elements",
                self.name,
                v.len()
            )));
        }
        Ok(v[0])
    }
}

/// Decoded ONNX `NodeProto`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxNode {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// Decoded ONNX `ModelProto` → `GraphProto` (borrowing tensor `raw_data` slices from file bytes).
#[derive(Clone, Debug)]
pub struct OnnxGraph<'a> {
    pub ir_version: i64,
    pub name: String,
    pub nodes: Vec<OnnxNode>,
    pub initializers: Vec<OnnxTensor<'a>>,
    init_index: HashMap<String, usize>,
    node_index: HashMap<String, usize>,
}

impl<'a> OnnxGraph<'a> {
    /// Parses a binary ONNX `ModelProto` buffer into an [`OnnxGraph`].
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let mut ir_version = 0i64;
        let mut graph_slice: Option<&'a [u8]> = None;

        let mut pos = 0usize;
        while pos < bytes.len() {
            let (field_num, wire_type, next_pos) = read_tag(bytes, pos)?;
            pos = next_pos;
            match (field_num, wire_type) {
                (1, 0) => {
                    let (v, p) = read_varint(bytes, pos)?;
                    ir_version = v as i64;
                    pos = p;
                }
                (7, 2) => {
                    let (slice, p) = read_bytes(bytes, pos)?;
                    graph_slice = Some(slice);
                    pos = p;
                }
                (_, wt) => {
                    pos = skip_field(bytes, pos, wt)?;
                }
            }
        }

        let g_bytes = graph_slice
            .ok_or_else(|| EarError::Onnx("ONNX ModelProto missing GraphProto (field 7)".into()))?;
        parse_graph_proto(g_bytes, ir_version)
    }

    /// Looks up an initializer by exact name.
    pub fn initializer(&self, name: &str) -> Option<&OnnxTensor<'a>> {
        self.init_index
            .get(name)
            .map(|&idx| &self.initializers[idx])
    }

    /// Looks up an initializer by exact name or returns an `EarError::Admit`.
    pub fn require_initializer(&self, name: &str) -> Result<&OnnxTensor<'a>> {
        self.initializer(name)
            .ok_or_else(|| EarError::Admit(format!("ONNX missing required initializer `{name}`")))
    }

    /// Looks up a node by exact name.
    pub fn node_by_name(&self, name: &str) -> Option<&OnnxNode> {
        self.node_index.get(name).map(|&idx| &self.nodes[idx])
    }

    /// Looks up a node by exact name or returns an `EarError::Admit`.
    pub fn require_node(&self, name: &str) -> Result<&OnnxNode> {
        self.node_by_name(name)
            .ok_or_else(|| EarError::Admit(format!("ONNX missing required node `{name}`")))
    }
}

/// Dequantizes a quantized weight or bias tensor (`I8`, `U8`, or `I32`) using `scale` (`F32`/`F16`/`BF16`)
/// and optional `zero_point` (`I8`/`U8`/`I32`).
///
/// Formula: `out = (q as f32 - zp as f32) * scale`.
///
/// - When `scale` has 1 element (`[]` or `[1]`): per-tensor broadcast (`axis` may be `None` or `Some(_)`).
/// - When `scale` has `C > 1` elements: per-channel along `axis` (must be `Some(ax)` with
///   `w.dims[ax] == C`). Supports arbitrary rank tensors (`axis = 0`, `axis = 1`, etc.).
pub fn dequantize_linear_weight(
    w: &OnnxTensor<'_>,
    scale: &OnnxTensor<'_>,
    zero_point: Option<&OnnxTensor<'_>>,
    axis: Option<usize>,
) -> Result<Vec<f32>> {
    let shape = w.shape_usize()?;
    let numel = w.numel()?;
    let scales = scale.to_f32_vec()?;
    if scales.is_empty() {
        return Err(EarError::Onnx(format!(
            "dequantize `{}`: empty scale tensor `{}`",
            w.name, scale.name
        )));
    }
    let zps: Vec<i32> = match zero_point {
        Some(zp) => zp.to_i32_vec()?,
        None => vec![0i32; scales.len()],
    };
    if zps.len() != 1 && zps.len() != scales.len() {
        return Err(EarError::Onnx(format!(
            "dequantize `{}`: zero_point len {} != scale len {}",
            w.name,
            zps.len(),
            scales.len()
        )));
    }

    let q_vals: Vec<i32> = w.to_i32_vec()?;
    if q_vals.len() != numel {
        return Err(EarError::Onnx(format!(
            "dequantize `{}`: decoded len {} != numel {numel}",
            w.name,
            q_vals.len()
        )));
    }

    let mut out = Vec::with_capacity(numel);
    if scales.len() == 1 {
        let sc = scales[0];
        let zp = zps[0] as f32;
        for q in q_vals {
            out.push((q as f32 - zp) * sc);
        }
        return Ok(out);
    }

    let ax = axis.ok_or_else(|| {
        EarError::Onnx(format!(
            "dequantize `{}`: per-channel scale len {} requires an explicit axis",
            w.name,
            scales.len()
        ))
    })?;
    if ax >= shape.len() {
        return Err(EarError::Onnx(format!(
            "dequantize `{}`: axis {ax} out of range for shape {shape:?}",
            w.name
        )));
    }
    let c_dim = shape[ax];
    if scales.len() != c_dim {
        return Err(EarError::Onnx(format!(
            "dequantize `{}`: scale len {} != dim[{ax}]={c_dim} (shape {shape:?})",
            w.name,
            scales.len(),
            shape = shape
        )));
    }

    let inner: usize = shape[ax + 1..].iter().product();
    let stride_outer = c_dim * inner;
    for (idx, q) in q_vals.into_iter().enumerate() {
        let ch = (idx % stride_outer) / inner;
        let sc = scales[ch];
        let zp = if zps.len() == 1 { zps[0] } else { zps[ch] } as f32;
        out.push((q as f32 - zp) * sc);
    }
    Ok(out)
}

/// Transposes a 2D row-major matrix `[rows, cols]` -> `[cols, rows]`.
pub fn transpose_2d<T: Copy + Default>(src: &[T], rows: usize, cols: usize) -> Result<Vec<T>> {
    if src.len() != rows * cols {
        return Err(EarError::Shape(format!(
            "transpose_2d: len {} != {rows}x{cols}",
            src.len()
        )));
    }
    let mut dst = vec![T::default(); rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = row[c];
        }
    }
    Ok(dst)
}

fn parse_graph_proto<'a>(bytes: &'a [u8], ir_version: i64) -> Result<OnnxGraph<'a>> {
    let mut name = String::new();
    let mut nodes = Vec::new();
    let mut initializers = Vec::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let (field_num, wire_type, next_pos) = read_tag(bytes, pos)?;
        pos = next_pos;
        match (field_num, wire_type) {
            (1, 2) => {
                let (slice, p) = read_bytes(bytes, pos)?;
                nodes.push(parse_node_proto(slice)?);
                pos = p;
            }
            (2, 2) => {
                let (slice, p) = read_bytes(bytes, pos)?;
                name = String::from_utf8_lossy(slice).into_owned();
                pos = p;
            }
            (5, 2) => {
                let (slice, p) = read_bytes(bytes, pos)?;
                initializers.push(parse_tensor_proto(slice)?);
                pos = p;
            }
            (_, wt) => {
                pos = skip_field(bytes, pos, wt)?;
            }
        }
    }

    let mut init_index = HashMap::with_capacity(initializers.len());
    for (idx, t) in initializers.iter().enumerate() {
        init_index.insert(t.name.clone(), idx);
    }
    let mut node_index = HashMap::with_capacity(nodes.len());
    for (idx, n) in nodes.iter().enumerate() {
        if !n.name.is_empty() {
            node_index.insert(n.name.clone(), idx);
        }
    }

    Ok(OnnxGraph {
        ir_version,
        name,
        nodes,
        initializers,
        init_index,
        node_index,
    })
}

fn parse_node_proto(bytes: &[u8]) -> Result<OnnxNode> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut name = String::new();
    let mut op_type = String::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let (field_num, wire_type, next_pos) = read_tag(bytes, pos)?;
        pos = next_pos;
        match (field_num, wire_type) {
            (1, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                inputs.push(String::from_utf8_lossy(s).into_owned());
                pos = p;
            }
            (2, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                outputs.push(String::from_utf8_lossy(s).into_owned());
                pos = p;
            }
            (3, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                name = String::from_utf8_lossy(s).into_owned();
                pos = p;
            }
            (4, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                op_type = String::from_utf8_lossy(s).into_owned();
                pos = p;
            }
            (_, wt) => {
                pos = skip_field(bytes, pos, wt)?;
            }
        }
    }

    Ok(OnnxNode {
        op_type,
        name,
        inputs,
        outputs,
    })
}

fn parse_tensor_proto<'a>(bytes: &'a [u8]) -> Result<OnnxTensor<'a>> {
    let mut dims = Vec::new();
    let mut data_type = OnnxDataType::Undefined;
    let mut name = String::new();
    let mut raw_data: Option<&'a [u8]> = None;
    let mut float_data = Vec::new();
    let mut int32_data = Vec::new();
    let mut int64_data = Vec::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let (field_num, wire_type, next_pos) = read_tag(bytes, pos)?;
        pos = next_pos;
        match (field_num, wire_type) {
            // dims: repeated int64 (packed or unpacked)
            (1, 0) => {
                let (v, p) = read_varint(bytes, pos)?;
                dims.push(v as i64);
                pos = p;
            }
            (1, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                let mut sp = 0usize;
                while sp < s.len() {
                    let (v, np) = read_varint(s, sp)?;
                    dims.push(v as i64);
                    sp = np;
                }
                pos = p;
            }
            // data_type: int32
            (2, 0) => {
                let (v, p) = read_varint(bytes, pos)?;
                data_type = OnnxDataType::from_raw(v)?;
                pos = p;
            }
            // float_data: repeated float (packed or unpacked)
            (4, 5) => {
                let (v, p) = read_fixed32_f32(bytes, pos)?;
                float_data.push(v);
                pos = p;
            }
            (4, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                if !s.len().is_multiple_of(4) {
                    return Err(EarError::Onnx(format!(
                        "packed float_data len {} not divisible by 4",
                        s.len()
                    )));
                }
                let (chunks, _) = s.as_chunks::<4>();
                float_data.extend(chunks.iter().map(|c| f32::from_le_bytes(*c)));
                pos = p;
            }
            // int32_data: repeated int32 (packed or unpacked)
            (5, 0) => {
                let (v, p) = read_varint(bytes, pos)?;
                int32_data.push(v as i32);
                pos = p;
            }
            (5, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                let mut sp = 0usize;
                while sp < s.len() {
                    let (v, np) = read_varint(s, sp)?;
                    int32_data.push(v as i32);
                    sp = np;
                }
                pos = p;
            }
            // int64_data: repeated int64 (packed or unpacked)
            (7, 0) => {
                let (v, p) = read_varint(bytes, pos)?;
                int64_data.push(v as i64);
                pos = p;
            }
            (7, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                let mut sp = 0usize;
                while sp < s.len() {
                    let (v, np) = read_varint(s, sp)?;
                    int64_data.push(v as i64);
                    sp = np;
                }
                pos = p;
            }
            // name: string
            (8, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                name = String::from_utf8_lossy(s).into_owned();
                pos = p;
            }
            // raw_data: bytes
            (9, 2) => {
                let (s, p) = read_bytes(bytes, pos)?;
                raw_data = Some(s);
                pos = p;
            }
            (_, wt) => {
                pos = skip_field(bytes, pos, wt)?;
            }
        }
    }

    Ok(OnnxTensor {
        name,
        dims,
        data_type,
        raw_data,
        float_data,
        int32_data,
        int64_data,
    })
}

#[inline]
fn read_varint(bytes: &[u8], mut pos: usize) -> Result<(u64, usize)> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if pos >= bytes.len() {
            return Err(EarError::Onnx(
                "unexpected EOF while decoding protobuf varint".into(),
            ));
        }
        let b = bytes[pos];
        pos += 1;
        if shift >= 64 && b != 0 {
            return Err(EarError::Onnx("protobuf varint overflow".into()));
        }
        if shift < 64 {
            result |= u64::from(b & 0x7F) << shift;
        }
        if (b & 0x80) == 0 {
            return Ok((result, pos));
        }
        shift += 7;
        if shift > 70 {
            return Err(EarError::Onnx("protobuf varint exceeded 10 bytes".into()));
        }
    }
}

#[inline]
fn read_tag(bytes: &[u8], pos: usize) -> Result<(u32, u8, usize)> {
    let (tag, next) = read_varint(bytes, pos)?;
    let field_num = (tag >> 3) as u32;
    let wire_type = (tag & 0x7) as u8;
    if field_num == 0 {
        return Err(EarError::Onnx("invalid protobuf field number 0".into()));
    }
    Ok((field_num, wire_type, next))
}

#[inline]
fn read_bytes(bytes: &[u8], pos: usize) -> Result<(&[u8], usize)> {
    let (len_u64, start) = read_varint(bytes, pos)?;
    let len = usize::try_from(len_u64)
        .map_err(|_| EarError::Onnx(format!("protobuf length {len_u64} overflows usize")))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| EarError::Onnx("protobuf length addition overflow".into()))?;
    if end > bytes.len() {
        return Err(EarError::Onnx(format!(
            "protobuf field truncated: need {end} bytes, have {}",
            bytes.len()
        )));
    }
    Ok((&bytes[start..end], end))
}

#[inline]
fn read_fixed32_f32(bytes: &[u8], pos: usize) -> Result<(f32, usize)> {
    let end = pos
        .checked_add(4)
        .ok_or_else(|| EarError::Onnx("protobuf fixed32 overflow".into()))?;
    if end > bytes.len() {
        return Err(EarError::Onnx("protobuf fixed32 truncated".into()));
    }
    let val = f32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
    Ok((val, end))
}

#[inline]
fn skip_field(bytes: &[u8], pos: usize, wire_type: u8) -> Result<usize> {
    match wire_type {
        0 => Ok(read_varint(bytes, pos)?.1),
        1 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| EarError::Onnx("protobuf fixed64 overflow".into()))?;
            if end > bytes.len() {
                return Err(EarError::Onnx("protobuf fixed64 truncated".into()));
            }
            Ok(end)
        }
        2 => Ok(read_bytes(bytes, pos)?.1),
        5 => {
            let end = pos
                .checked_add(4)
                .ok_or_else(|| EarError::Onnx("protobuf fixed32 overflow".into()))?;
            if end > bytes.len() {
                return Err(EarError::Onnx("protobuf fixed32 truncated".into()));
            }
            Ok(end)
        }
        other => Err(EarError::Onnx(format!(
            "unsupported protobuf wire_type {other} at offset {pos}"
        ))),
    }
}

#[cfg(test)]
pub(crate) mod test_encoder {
    //! Minimal Protobuf wire encoder used solely by unit tests to synthesize ONNX `ModelProto` bytes.

    pub fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
        loop {
            let byte = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                buf.push(byte);
                break;
            }
            buf.push(byte | 0x80);
        }
    }

    pub fn push_tag(buf: &mut Vec<u8>, field: u32, wire_type: u8) {
        push_varint(buf, ((field as u64) << 3) | u64::from(wire_type));
    }

    pub fn push_bytes_field(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
        push_tag(buf, field, 2);
        push_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    pub fn push_varint_field(buf: &mut Vec<u8>, field: u32, v: u64) {
        push_tag(buf, field, 0);
        push_varint(buf, v);
    }

    pub fn push_f32_field(buf: &mut Vec<u8>, field: u32, v: f32) {
        push_tag(buf, field, 5);
        buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn encode_tensor_raw(name: &str, dims: &[i64], data_type: u32, raw: &[u8]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            push_varint_field(&mut t, 1, d as u64);
        }
        push_varint_field(&mut t, 2, u64::from(data_type));
        push_bytes_field(&mut t, 8, name.as_bytes());
        push_bytes_field(&mut t, 9, raw);
        t
    }

    pub fn encode_tensor_f32_typed(name: &str, dims: &[i64], vals: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            push_varint_field(&mut t, 1, d as u64);
        }
        push_varint_field(&mut t, 2, 1);
        for &v in vals {
            push_f32_field(&mut t, 4, v);
        }
        push_bytes_field(&mut t, 8, name.as_bytes());
        t
    }

    pub fn encode_tensor_i32_typed(
        name: &str,
        dims: &[i64],
        data_type: u32,
        vals: &[i32],
    ) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            push_varint_field(&mut t, 1, d as u64);
        }
        push_varint_field(&mut t, 2, u64::from(data_type));
        for &v in vals {
            push_varint_field(&mut t, 5, v as i64 as u64);
        }
        push_bytes_field(&mut t, 8, name.as_bytes());
        t
    }

    pub fn encode_node(op_type: &str, name: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
        let mut n = Vec::new();
        for inp in inputs {
            push_bytes_field(&mut n, 1, inp.as_bytes());
        }
        for out in outputs {
            push_bytes_field(&mut n, 2, out.as_bytes());
        }
        push_bytes_field(&mut n, 3, name.as_bytes());
        push_bytes_field(&mut n, 4, op_type.as_bytes());
        n
    }

    pub fn encode_model(graph_name: &str, nodes: &[Vec<u8>], initializers: &[Vec<u8>]) -> Vec<u8> {
        let mut g = Vec::new();
        for n in nodes {
            push_bytes_field(&mut g, 1, n);
        }
        push_bytes_field(&mut g, 2, graph_name.as_bytes());
        for init in initializers {
            push_bytes_field(&mut g, 5, init);
        }
        let mut m = Vec::new();
        push_varint_field(&mut m, 1, 10);
        push_bytes_field(&mut m, 7, &g);
        m
    }
}

#[cfg(test)]
mod tests {
    use super::test_encoder::*;
    use super::*;

    #[test]
    fn onnx_proto_parses_typed_and_raw_tensors_nodes_and_dequantizes() {
        // 1. I8 weight [2, 3] stored in raw_data, per-channel axis=1 scale [3] in float_data,
        //    zero_point [3] in int32_data (exact ONNX static/dynamic QDQ convention).
        let w_raw: Vec<u8> = [2i8, -4, 6, -1, 3, -5].iter().map(|&v| v as u8).collect();
        let t_w = encode_tensor_raw("val_17_quantized", &[2, 3], 3, &w_raw);
        let t_sc = encode_tensor_f32_typed("val_17_scale", &[3], &[0.5, 0.25, 0.1]);
        let t_zp = encode_tensor_i32_typed("val_17_zero_point", &[3], 3, &[0, 0, 0]);

        // 2. Asymmetric U8 embedding [2, 2] with scalar U8 zero_point=139 in int32_data.
        let emb_raw = vec![139u8, 149, 129, 139];
        let t_emb = encode_tensor_raw("embed.weight_quantized", &[2, 2], 2, &emb_raw);
        let t_emb_sc = encode_tensor_f32_typed("embed.weight_scale", &[], &[0.01]);
        let t_emb_zp = encode_tensor_i32_typed("embed.weight_zero_point", &[], 2, &[139]);

        // 3. I32 bias [2] with axis=0 per-channel scale.
        let mut b_raw = Vec::new();
        for v in [100i32, -200i32] {
            b_raw.extend_from_slice(&v.to_le_bytes());
        }
        let t_b = encode_tensor_raw("bias_quantized", &[2], 6, &b_raw);
        let t_b_sc = encode_tensor_f32_typed("bias_quantized_scale", &[2], &[0.001, 0.002]);
        let t_b_zp = encode_tensor_i32_typed("bias_quantized_zero_point", &[], 6, &[0]);

        // 4. F16 and BF16 tensors in raw_data.
        let f16_raw = host::encode_f32(Elem::F16, &[1.5, -2.25]);
        let bf16_raw = host::encode_f32(Elem::BF16, &[3.0, -0.5]);
        let t_f16 = encode_tensor_raw("half_t", &[2], 10, &f16_raw);
        let t_bf16 = encode_tensor_raw("bfloat_t", &[2], 16, &bf16_raw);

        // 5. I64 tensor in int64_data (field 7).
        let mut t_i64 = Vec::new();
        push_varint_field(&mut t_i64, 1, 2);
        push_varint_field(&mut t_i64, 2, 7);
        push_varint_field(&mut t_i64, 7, 151_645);
        push_varint_field(&mut t_i64, 7, (-7i64) as u64);
        push_bytes_field(&mut t_i64, 8, b"idx_i64");

        let n0 = encode_node(
            "MatMulInteger",
            "/model/lm_head/MatMul_quant",
            &["act_u8", "val_17_quantized", "act_zp", "val_17_zero_point"],
            &["mm_out"],
        );

        let model_bytes = encode_model(
            "test_graph",
            &[n0],
            &[
                t_w, t_sc, t_zp, t_emb, t_emb_sc, t_emb_zp, t_b, t_b_sc, t_b_zp, t_f16, t_bf16,
                t_i64,
            ],
        );

        let graph = OnnxGraph::parse(&model_bytes).expect("parse synthetic ONNX");
        assert_eq!(graph.ir_version, 10);
        assert_eq!(graph.name, "test_graph");
        assert_eq!(graph.nodes.len(), 1);
        let node = graph.require_node("/model/lm_head/MatMul_quant").unwrap();
        assert_eq!(node.op_type, "MatMulInteger");
        assert_eq!(node.inputs[1], "val_17_quantized");

        // Axis=1 dequant + transpose [2, 3] -> [3, 2].
        let dq = dequantize_linear_weight(
            graph.require_initializer("val_17_quantized").unwrap(),
            graph.require_initializer("val_17_scale").unwrap(),
            Some(graph.require_initializer("val_17_zero_point").unwrap()),
            Some(1),
        )
        .unwrap();
        let want_dq = [1.0_f32, -1.0, 0.6, -0.5, 0.75, -0.5];
        for (a, b) in dq.iter().zip(want_dq.iter()) {
            assert!((a - b).abs() < 1e-6, "got {a}, want {b}");
        }
        let tr = transpose_2d(&dq, 2, 3).unwrap();
        let want_tr = [1.0_f32, -0.5, -1.0, 0.75, 0.6, -0.5];
        for (a, b) in tr.iter().zip(want_tr.iter()) {
            assert!((a - b).abs() < 1e-6, "tr got {a}, want {b}");
        }

        // Asymmetric U8 scalar zero_point=139.
        let emb_dq = dequantize_linear_weight(
            graph.require_initializer("embed.weight_quantized").unwrap(),
            graph.require_initializer("embed.weight_scale").unwrap(),
            Some(
                graph
                    .require_initializer("embed.weight_zero_point")
                    .unwrap(),
            ),
            None,
        )
        .unwrap();
        let want_emb = [0.0_f32, 0.1, -0.1, 0.0];
        for (a, b) in emb_dq.iter().zip(want_emb.iter()) {
            assert!((a - b).abs() < 1e-6, "emb got {a}, want {b}");
        }

        // I32 bias per-channel axis=0 with scalar zero_point.
        let b_dq = dequantize_linear_weight(
            graph.require_initializer("bias_quantized").unwrap(),
            graph.require_initializer("bias_quantized_scale").unwrap(),
            Some(
                graph
                    .require_initializer("bias_quantized_zero_point")
                    .unwrap(),
            ),
            Some(0),
        )
        .unwrap();
        assert!((b_dq[0] - 0.1).abs() < 1e-6);
        assert!((b_dq[1] + 0.4).abs() < 1e-6);

        // F16, BF16, I64 decoding.
        assert_eq!(
            graph
                .require_initializer("half_t")
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            vec![1.5, -2.25]
        );
        assert_eq!(
            graph
                .require_initializer("bfloat_t")
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            vec![3.0, -0.5]
        );
        assert_eq!(
            graph
                .require_initializer("idx_i64")
                .unwrap()
                .to_i64_vec()
                .unwrap(),
            vec![151_645, -7]
        );
    }
}
