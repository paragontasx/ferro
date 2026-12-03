//! EmbeddingGemma 2 (`embedding_gemma2`) text backbone in Rust and Metal.
//!
//! Clean-room implementation supporting both MLX 8-bit group-64 affine packs
//! (`mlx-community/embeddinggemma-2-8bit`) and official BF16 checkpoints
//! (`google/embeddinggemma-2`), with header-only admission, page-rounded Metal memory billing,
//! Sentence-Transformers task prompts, CPU twin, and Metal inference engine.

#![forbid(unsafe_code)]

pub mod admit;
pub mod bill;
pub mod config;
pub mod error;
pub mod pool;
pub mod prompts;
pub mod text;
pub mod tokenizer;

pub use admit::{AdmitOptions, AdmitReport, AdmitStatus, WeightFormat, admit_dir, admit_pack};
pub use bill::{Eg2Bill, Eg2BillParams, ROUND, bill_dir, compute_bill, round_page};
pub use config::{
    Eg2Config, LayerType, PerLayerAttnConfig, PoolingConfig, PoolingMode, QuantizationConfig,
    RopeParams, TextConfig,
};
pub use error::{Eg2Error, Result};
pub use pool::{
    DEFAULT_EMBEDDING_DIM, MIN_MATRYOSHKA_DIM, cosine_similarity, matryoshka_l2_normalize,
    max_abs_diff, mean_pool_cpu, validate_matryoshka_dims,
};
pub use prompts::{OFFICIAL_PROMPTS, PromptRegistry};
pub use text::{
    CpuLayerWeights, CpuLinear, CpuTextModel, DEFAULT_MAX_SEQ_LEN, EmbeddingGemma2Engine,
    geglu_tanh_cpu, rope_half_cpu,
};
pub use tokenizer::{CompactBpeTokenizer, Eg2Tokenizer};
