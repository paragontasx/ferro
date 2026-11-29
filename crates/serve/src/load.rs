//! `hivengine load`: open, admit, run memory preflight, and load an Inkling 2 Mini HR-NAX pack
//! resident on the GPU.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;

#[derive(Args)]
pub struct LoadArgs {
    /// The Inkling 2 Mini HR-NAX pack directory.
    #[arg(long)]
    pub model: PathBuf,
    /// Request context rows; the KV state bill grows with them.
    #[arg(long, default_value_t = 8_192)]
    pub ctx_size: u64,
    /// Resident memory budget (`GB` = 2³⁰ bytes, default 32GB).
    #[arg(long, value_name = "N", default_value = "32GB")]
    pub max_resident_mem: String,
    /// KV cache precision (`bf16`, `f16`/`fp16`, or `f32`; default `f32` on N1 packs, `bf16` on Q1/N0).
    #[arg(long, value_enum)]
    pub kv_dtype: Option<crate::cli::KvDtype>,
    /// Activation precision (`f16` or `f32`; default `f32` on N1 packs, `f16` on Q1/N0).
    #[arg(long, value_enum)]
    pub act_dtype: Option<crate::cli::ActDtype>,
    /// DFlash2 drafter weight precision (`i8` or `bf16`; default `i8`).
    #[arg(long, value_enum)]
    pub drafter_dtype: Option<crate::cli::DrafterDtype>,
    /// Maximum tokens per idle prefill chunk (`2048` or `4096`, default `2048`).
    #[arg(
        long,
        value_name = "2048|4096",
        default_value_t = crate::cli::DEFAULT_PREFILL_CHUNK,
        value_parser = crate::cli::parse_prefill_chunk_clap
    )]
    pub prefill_chunk: u32,
}

pub fn run(args: &LoadArgs) -> ExitCode {
    crate::inkling::run_load(args)
}
