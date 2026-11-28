//! Model-generic loading and execution pieces for Inkling 2 HR-NAX: linears (`Hrnax` / `Plain`),
//! compute context (`Cx`), weight-source seam (`WeightSource`), streamed uploader (`Uploader`),
//! and the sigmoid MoE router (`Router` + fused `route_with_buckets`).

#![forbid(unsafe_code)]

pub mod defs;
pub mod error;
pub mod linear;
pub mod router;
pub mod source;
pub mod upload;

pub use error::{ModelError, Result};
pub use hrnax_kernels::Phase;
pub use linear::{Cx, Linear, Trace};
pub use router::{RoutedBuckets, Router, RouterSpec, Routing};
pub use source::{
    HrnaxBankRef, HrnaxLinearRef, NativeBankRef, NativeMatRef, PLAIN, PlainTensor, Proj,
    WeightSource, ZipfHeadRef,
};
pub use upload::Uploader;
