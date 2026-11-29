//! `hivengine generate`: tokenize, prefill in chunks, and decode an Inkling 2 Mini HR-NAX prompt.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;

#[derive(Args)]
pub struct GenerateArgs {
    /// The Inkling 2 Mini HR-NAX pack directory.
    #[arg(long)]
    pub model: PathBuf,
    /// A user message formatted through the Inkling 2 chat template.
    #[arg(long)]
    pub user: Option<String>,
    /// A raw prompt: tokenized as given, nothing added.
    #[arg(long)]
    pub prompt: Option<String>,
    /// Prompt token ids, little-endian u32; nothing is tokenized.
    #[arg(long)]
    pub ids_file: Option<PathBuf>,
    /// Reasoning effort (`none|minimal|low|medium|high|xhigh|max` or float in `0..=0.99`).
    #[arg(long)]
    pub effort: Option<String>,
    /// Maximum tokens to generate (default 256).
    #[arg(long, default_value_t = 256)]
    pub max_new: u32,
    /// Request context rows (default 8,192).
    #[arg(long, default_value_t = 8_192)]
    pub ctx_size: u64,
    /// Prefill chunk rows (default 2,048; up to 4,096).
    #[arg(long, default_value_t = 2_048)]
    pub chunk: u32,
    /// Resident memory budget (`GB` = 2³⁰ bytes, default 32GB).
    #[arg(long, default_value = "32GB")]
    pub max_resident_mem: String,
    /// Write the prompt ids (little-endian u32).
    #[arg(long)]
    pub dump_ids: Option<PathBuf>,
    /// Write the full FP32 first-position logits.
    #[arg(long)]
    pub dump_logits: Option<PathBuf>,
    /// Print one JSON object instead of the text report.
    #[arg(long)]
    pub json: bool,
    /// Sampling seed (default 0).
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Greedy decoding instead of sampling.
    #[arg(long)]
    pub greedy: bool,
    /// Built-in canary (`19×23 → 437`, greedy, effort 0); with `--image`, the vision canary.
    #[arg(long)]
    pub canary: bool,
    /// Path to an image file (PNG, JPEG, or WebP) attached to the user message.
    #[arg(long)]
    pub image: Option<PathBuf>,
    /// KV cache precision (`bf16`, `f16`/`fp16`, or `f32`; default `f32` on N1 packs, `bf16` on Q1/N0).
    #[arg(long, value_enum)]
    pub kv_dtype: Option<crate::cli::KvDtype>,
    /// Activation precision (`f16` or `f32`; default `f32` on N1 packs, `f16` on Q1/N0).
    #[arg(long, value_enum)]
    pub act_dtype: Option<crate::cli::ActDtype>,
    /// DFlash2 drafter weight precision (`i8` or `bf16`; default `i8`).
    #[arg(long, value_enum)]
    pub drafter_dtype: Option<crate::cli::DrafterDtype>,
}

pub fn run(args: &GenerateArgs) -> ExitCode {
    crate::inkling::run_generate(args)
}
