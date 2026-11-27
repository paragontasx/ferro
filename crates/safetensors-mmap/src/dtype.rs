//! Safetensors dtype names.

/// A safetensors element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    F64,
    I64,
    U64,
    F8E4M3,
    F8E5M2,
}

const TABLE: [(Dtype, &str, usize); 15] = [
    (Dtype::Bool, "BOOL", 1),
    (Dtype::U8, "U8", 1),
    (Dtype::I8, "I8", 1),
    (Dtype::I16, "I16", 2),
    (Dtype::U16, "U16", 2),
    (Dtype::F16, "F16", 2),
    (Dtype::BF16, "BF16", 2),
    (Dtype::I32, "I32", 4),
    (Dtype::U32, "U32", 4),
    (Dtype::F32, "F32", 4),
    (Dtype::F64, "F64", 8),
    (Dtype::I64, "I64", 8),
    (Dtype::U64, "U64", 8),
    (Dtype::F8E4M3, "F8_E4M3", 1),
    (Dtype::F8E5M2, "F8_E5M2", 1),
];

impl Dtype {
    /// Every dtype, in table order.
    pub const ALL: [Dtype; 15] = {
        let mut out = [Dtype::Bool; 15];
        let mut i = 0;
        while i < 15 {
            out[i] = TABLE[i].0;
            i += 1;
        }
        out
    };

    /// Parse a safetensors dtype string (`"F16"`, `"F8_E4M3"`, ...). Unknown strings give `None`.
    pub fn parse(s: &str) -> Option<Dtype> {
        TABLE.iter().find(|(_, n, _)| *n == s).map(|(d, _, _)| *d)
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        TABLE[self as usize].2
    }

    /// The safetensors name.
    pub fn name(self) -> &'static str {
        TABLE[self as usize].1
    }
}

impl std::fmt::Display for Dtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_order_matches_discriminants() {
        for (i, (d, _, _)) in TABLE.iter().enumerate() {
            assert_eq!(*d as usize, i);
        }
    }
}
