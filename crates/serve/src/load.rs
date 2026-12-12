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
    /// Optional standalone DFlash2 drafter directory path (outside `<pack>/dflash2/`).
    #[arg(long, value_name = "PATH")]
    pub drafter_path: Option<PathBuf>,
    /// Disable DFlash2 drafter discovery and loading even if `<pack>/dflash2/` is present.
    #[arg(long)]
    pub no_drafter: bool,
    /// Maximum tokens per idle prefill chunk (`2048`, `4096`, or `8192`, default `2048`).
    #[arg(
        long,
        value_name = "2048|4096|8192",
        default_value_t = crate::cli::DEFAULT_PREFILL_CHUNK,
        value_parser = crate::cli::parse_prefill_chunk_clap
    )]
    pub prefill_chunk: u32,
    /// Qwen4 PLE n-gram table residency mode (`mmap` or `resident`, default `mmap`).
    #[arg(long, value_enum, default_value_t = crate::cli::PleMode::Mmap)]
    pub ple_mode: crate::cli::PleMode,
    /// Optional standalone lossless Q8/BF16 PLE file or directory for Qwen4 packs.
    #[arg(long, value_name = "PATH")]
    pub ple_path: Option<PathBuf>,
    /// Allow lossy `< 8`-bit PLE tables in Qwen4 packs (default: false).
    #[arg(long)]
    pub allow_lossy_ple: bool,
    /// Skip vision tower weights and billing (`--disable-vision`, default: false for multimodal Qwen4).
    #[arg(long)]
    pub disable_vision: bool,
    /// EXL3/EXLR8 dense trunk BF16 unpack policy (`auto`, `bf16`, or `off`, default `auto`).
    #[arg(long, value_enum, default_value_t = crate::cli::Exl3TrunkMode::Auto)]
    pub exl3_unpack_trunk: crate::cli::Exl3TrunkMode,
}

pub fn run(args: &LoadArgs) -> ExitCode {
    if crate::boot::is_qwen4_pack(&args.model) {
        return crate::qwen4::run_load(args);
    }
    crate::inkling::run_load(args)
}
