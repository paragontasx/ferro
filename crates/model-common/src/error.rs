//! Every refusal and failure of the model by name.

use gpu_rt::GpuError;
use ops::OpsError;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// No tensor under this name in the weight source.
    #[error("missing weight `{0}`")]
    MissingWeight(String),
    /// A tensor whose shape is not the manifest's.
    #[error("weight `{name}`: shape {got:?}, want {want:?}")]
    WeightShape {
        name: String,
        got: Vec<u64>,
        want: Vec<u64>,
    },
    /// A tensor stored in a type its slot does not accept.
    #[error("weight `{name}`: dtype {dtype} is not accepted here")]
    WeightType { name: String, dtype: String },
    /// A weight storage the loader refuses, named.
    #[error("weight `{name}`: {why}")]
    Unsupported { name: String, why: String },
    /// The device's weight total after a layer's bank does not match the plan.
    #[error("after `{name}`'s bank the device holds {got} bytes of weights, the plan says {want}")]
    WeightMemory { name: String, got: u64, want: u64 },
    /// A request that would pass its capacity or the model's context, or was left failed by an earlier error.
    #[error("request: {0}")]
    Request(String),
    /// A call whose shapes do not fit the module.
    #[error("shape: {0}")]
    Shape(String),
    #[error(transparent)]
    Ops(#[from] OpsError),
    #[error(transparent)]
    HrnaxKernel(#[from] hrnax_kernels::KernelError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

pub type Result<T, E = ModelError> = std::result::Result<T, E>;
