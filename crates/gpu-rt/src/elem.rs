//! Element types that cross the host/GPU boundary.

/// The element type of a [`crate::View`] or a kernel argument. A buffer is bytes; the type lives in the view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Elem {
    U8,
    U16,
    U32,
    I32,
    F16,
    BF16,
    F32,
}

impl Elem {
    pub const ALL: [Elem; 7] = [
        Elem::U8,
        Elem::U16,
        Elem::U32,
        Elem::I32,
        Elem::F16,
        Elem::BF16,
        Elem::F32,
    ];

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Elem::U8 => 1,
            Elem::U16 | Elem::F16 | Elem::BF16 => 2,
            Elem::U32 | Elem::I32 | Elem::F32 => 4,
        }
    }

    /// The Metal Shading Language type name.
    pub fn msl(self) -> &'static str {
        match self {
            Elem::U8 => "uint8_t",
            Elem::U16 => "uint16_t",
            Elem::U32 => "uint32_t",
            Elem::I32 => "int32_t",
            Elem::F16 => "float16_t",
            Elem::BF16 => "bfloat16_t",
            Elem::F32 => "float",
        }
    }

    /// A stable one-byte code for pipeline keys.
    pub fn code(self) -> u8 {
        self as u8
    }

    pub fn is_float(self) -> bool {
        matches!(self, Elem::F16 | Elem::BF16 | Elem::F32)
    }
}

/// Host-side conversions for the float element types (round to nearest even, as `half` does).
pub mod host {
    use half::{bf16, f16};

    /// f32 values to little-endian bytes of `elem` (F16, BF16 or F32).
    pub fn encode_f32(elem: super::Elem, vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * elem.size());
        for &v in vals {
            match elem {
                super::Elem::F16 => out.extend_from_slice(&f16::from_f32(v).to_le_bytes()),
                super::Elem::BF16 => out.extend_from_slice(&bf16::from_f32(v).to_le_bytes()),
                super::Elem::F32 => out.extend_from_slice(&v.to_le_bytes()),
                other => panic!("encode_f32: {other:?} is not a float type"),
            }
        }
        out
    }

    /// Little-endian bytes of `elem` (F16, BF16 or F32) to f32 values (exact).
    pub fn decode_f32(elem: super::Elem, bytes: &[u8]) -> Vec<f32> {
        match elem {
            super::Elem::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect(),
            super::Elem::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect(),
            super::Elem::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            other => panic!("decode_f32: {other:?} is not a float type"),
        }
    }

    /// u16 halfwords to little-endian bytes.
    pub fn u16_bytes(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// u32 words to little-endian bytes.
    pub fn u32_bytes(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Little-endian bytes to u16 halfwords.
    pub fn bytes_u16(b: &[u8]) -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    }

    /// Little-endian bytes to u32 words.
    pub fn bytes_u32(b: &[u8]) -> Vec<u32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }
}
