//! Clean-room EXL3 and EXLR8 safetensors admission, rate validation, and side-sign decoding.

pub mod admit;
pub mod exlr8;
pub mod rate;

pub use admit::{
    Admission, AdmitPolicy, MarkerCheck, RefusalCode, Side, Summary, TensorClass, TensorVerdict,
    TrellisGroup, Verdict, admit_exl3, unpack_sign_bitfield,
};
pub use exlr8::{Exlr8FormatError, Exlr8ReleaseInfo, inspect_exlr8_dir, is_exlr8_dir};
pub use rate::Rate;
