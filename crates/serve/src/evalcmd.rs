//! Evaluation subcommands:
//! - `capture-info`: validates a `hivengine-capture-v1` capture directory.
//! - `agree`: whole-model teacher-forced agreement against a reference capture (text or vision).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use hrnax_eval::capture::Capture;

#[derive(Args)]
pub struct CaptureInfoArgs {
    /// The capture directory (its `manifest.json` and files).
    pub capture: PathBuf,
    /// Optional pack directory (enables canary answer decoding when the recorded pack path differs).
    #[arg(long)]
    pub pack: Option<PathBuf>,
}

#[derive(Args)]
pub struct AgreeArgs {
    /// The Inkling 2 Mini HR-NAX pack directory.
    #[arg(long)]
    pub model: PathBuf,
    /// The reference capture directory.
    #[arg(long)]
    pub capture: PathBuf,
    /// Request context rows (default 8,192).
    #[arg(long, default_value_t = 8_192)]
    pub ctx_size: u64,
    /// Prefill chunk rows (default 2,048; up to 4,096).
    #[arg(long, default_value_t = 2_048)]
    pub chunk: u32,
    /// Resident memory budget (`GB` = 2³⁰ bytes, default 32GB).
    #[arg(long, default_value = "32GB")]
    pub max_resident_mem: String,
    /// Optional single prompt name inside the capture to evaluate (partial run, never PASS).
    #[arg(long)]
    pub prompt: Option<String>,
    /// Print per-position diagnostic lines for top-1 misses.
    #[arg(long)]
    pub verbose: bool,
    /// After agreement, prefill `--chunk-check-prompt` again at this chunk size and compare logits
    /// and state bytes against `--chunk`.
    #[arg(long)]
    pub chunk_check: Option<u32>,
    /// Capture prompt used for `--chunk-check`.
    #[arg(long, default_value = "chat-long")]
    pub chunk_check_prompt: String,
    /// Prefill the longest prompt once more (or on a vision capture, encode 1024² and 4096² images)
    /// and print scratch and peak footprint.
    #[arg(long)]
    pub scratch_probe: bool,
    /// `ei-v1.json` prompt set path locating the capture's PNG images when `manifest.settings.vision`
    /// is true.
    #[arg(long)]
    pub prompts: Option<PathBuf>,
    /// `extra/` directory (`extra.json` + `<name>/image_rows.f32`) for comparing encoded image rows
    /// against the reference; defaults to `<capture>/../extra`.
    #[arg(long)]
    pub extra: Option<PathBuf>,
    /// Run the multi-row decode identity check (1, 2, 7, 15, 16 tree rows + non-contiguous
    /// side-branch commit against 1-at-a-time plain decode, byte-equal logits and argmax).
    #[arg(long)]
    pub row_check: bool,
    /// Capture prompt used for `--row-check` (defaults to `chat-code` or first prompt).
    #[arg(long)]
    pub row_check_prompt: Option<String>,
    /// KV cache precision (`bf16`, `f16`/`fp16`, or `f32`; default `f32` on N1 packs, `bf16` on Q1/N0).
    #[arg(long, value_enum)]
    pub kv_dtype: Option<crate::cli::KvDtype>,
    /// Activation precision (`f16` or `f32`; default `f32` on N1 packs, `f16` on Q1/N0; Qwen4
    /// defaults to `bf16` and accepts `f32` for exact FP32-activation debugging).
    #[arg(long, value_enum)]
    pub act_dtype: Option<crate::cli::ActDtype>,
    /// Qwen4 PLE n-gram table residency (`mmap` = 0 GiB GPU wired, or `resident` in host RAM).
    #[arg(long, value_enum, default_value_t = crate::cli::PleMode::Mmap)]
    pub ple_mode: crate::cli::PleMode,
    /// Optional standalone lossless Q8/BF16 PLE safetensors file or directory for Qwen4.
    #[arg(long, value_name = "PATH")]
    pub ple_path: Option<PathBuf>,
    /// Allow lossy `< 8`-bit PLE n-gram tables in Qwen4 packs (default: false).
    #[arg(long)]
    pub allow_lossy_ple: bool,
    /// Skip vision tower weights/scratch on Qwen4 text agreement runs.
    #[arg(long)]
    pub disable_vision: bool,
    /// EXL3/EXLR8 dense trunk BF16 unpack policy (`auto`, `bf16`, or `off`, default `auto`).
    #[arg(long, value_enum, default_value_t = crate::cli::Exl3TrunkMode::Auto)]
    pub exl3_unpack_trunk: crate::cli::Exl3TrunkMode,
}

#[derive(Args)]
pub struct Qwen4CaptureArgs {
    /// Qwen4 pack directory (BF16, MLX affine, or `hrnax-v6`).
    #[arg(long)]
    pub model: PathBuf,
    /// JSON prompt suite (`[{"name", "kind", "text"?, "ids"?, "max_tokens"?}]` or `{"prompts": [...]}`).
    #[arg(long)]
    pub prompts: PathBuf,
    /// Output `hivengine-capture-v1` directory (written atomically via `<out>.partial`).
    #[arg(long)]
    pub out: PathBuf,
    /// Optional path (outside `--out`) for compact JSONL top-64 FP32 logits per decision row.
    #[arg(long)]
    pub top64_out: Option<PathBuf>,
    /// Default maximum greedy completion tokens per prompt (overridable per prompt in JSON).
    #[arg(long, default_value_t = 32)]
    pub max_tokens: u32,
    /// Request context rows (default 8,192).
    #[arg(long, default_value_t = 8_192)]
    pub ctx_size: u64,
    /// Prefill chunk rows (default 2,048).
    #[arg(long, default_value_t = 2_048)]
    pub chunk: u32,
    /// Resident memory budget (`GB` = 2³⁰ bytes, default 128GB for BF16 oracle captures).
    #[arg(long, default_value = "128GB")]
    pub max_resident_mem: String,
    /// KV cache precision for Qwen4 (`q8` or `f16`/`fp16`; default `f16` for sealed BF16 captures).
    #[arg(long, value_enum)]
    pub kv_dtype: Option<crate::cli::KvDtype>,
    /// Activation precision (`f32` overrides Qwen4's default `bf16` activation stream).
    #[arg(long, value_enum)]
    pub act_dtype: Option<crate::cli::ActDtype>,
    /// Qwen4 PLE n-gram table residency (`mmap` = 0 GiB GPU wired, or `resident` in host RAM).
    #[arg(long, value_enum, default_value_t = crate::cli::PleMode::Mmap)]
    pub ple_mode: crate::cli::PleMode,
    /// Optional standalone lossless Q8/BF16 PLE safetensors file or directory for Qwen4.
    #[arg(long, value_name = "PATH")]
    pub ple_path: Option<PathBuf>,
    /// Allow lossy `< 8`-bit PLE n-gram tables in Qwen4 packs (default: false).
    #[arg(long)]
    pub allow_lossy_ple: bool,
    /// Skip vision tower weights/scratch during text-only captures (default: true).
    #[arg(long, default_value_t = true)]
    pub disable_vision: bool,
    /// EXL3/EXLR8 dense trunk BF16 unpack policy (`auto`, `bf16`, or `off`, default `auto`).
    #[arg(long, value_enum, default_value_t = crate::cli::Exl3TrunkMode::Auto)]
    pub exl3_unpack_trunk: crate::cli::Exl3TrunkMode,
}

/// Validate a capture directory and summarize its contents. Exit 0 when valid, 1 on problems.
pub fn run_capture_info(args: &CaptureInfoArgs) -> ExitCode {
    match capture_info(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("hivengine capture-info: {reason}");
            ExitCode::from(1)
        }
    }
}

/// Whole-model teacher-forced agreement against a reference capture.
pub fn run_agree(args: &AgreeArgs) -> ExitCode {
    if crate::boot::is_qwen4_pack(&args.model) {
        crate::qwen4::run_agree(args)
    } else {
        crate::inkling::run_agree(args)
    }
}

/// Record a sealed `hivengine-capture-v1` teacher oracle from a Qwen4 pack (BF16, MLX, or `hrnax-v6`).
pub fn run_qwen4_capture(args: &Qwen4CaptureArgs) -> ExitCode {
    crate::qwen4::run_capture(args)
}

fn capture_info(args: &CaptureInfoArgs) -> Result<(), String> {
    let (capture, problems) = Capture::open_reporting(&args.capture)
        .map_err(|e| format!("{}: {e}", args.capture.display()))?;
    let m = capture.manifest();
    let present = capture.expected_files().len().saturating_sub(
        problems
            .iter()
            .filter(|p| p.counts_against_expected())
            .count(),
    );
    let verdict = if problems.is_empty() {
        "complete"
    } else {
        "not complete"
    };
    println!(
        "capture: schema {}, {verdict}, prompts {}, files {present} of {} present with the sizes the manifest gives",
        m.schema,
        m.prompts.len(),
        capture.expected_files().len()
    );
    println!(
        "producer: {} {} ({}), binary sha256 {}",
        m.producer.engine,
        m.producer.version,
        m.producer.commit.replace('+', " + "),
        m.producer.binary_sha256
    );
    println!(
        "pack: {}, config sha256 {}",
        m.pack.name, m.pack.config_sha256
    );
    println!(
        "settings: latent {}, drafter {}, vision {}, chunk {}, effort {}",
        m.settings.latent_bits,
        on_off(m.settings.drafter),
        on_off(m.settings.vision),
        m.settings.chunk,
        m.settings.effort
    );
    println!(
        "geometry: vocab {}, hidden {}, streams {}, layers {}, experts {}, topk {}",
        m.geometry.vocab,
        m.geometry.hidden,
        m.geometry.streams,
        m.geometry.layers,
        m.geometry.experts,
        m.geometry.topk
    );
    for p in &m.prompts {
        let mut line = format!(
            "{}: {} prompt tokens, {} generated, stop {}, masked-argmax changes {}",
            p.name, p.prompt_tokens, p.generated, p.stop, p.masked_changes
        );
        if p.name == "canary" {
            line.push_str(&canary_answer_clause(&capture, args.pack.as_deref())?);
        }
        println!("{line}");
    }
    for problem in &problems {
        println!(
            "problem: {}: {}: {}",
            problem.path, problem.kind, problem.problem
        );
    }
    if !problems.is_empty() {
        return Err(format!(
            "the capture is not complete: {} wrong file{} (see the problem lines)",
            problems.len(),
            if problems.len() == 1 { "" } else { "s" }
        ));
    }
    Ok(())
}

fn canary_answer_clause(capture: &Capture, pack: Option<&Path>) -> Result<String, String> {
    let gen_ids = capture
        .read_gen("canary")
        .map_err(|e| format!("canary: {e}"))?;
    let dir = match pack {
        Some(p) => Some(p.to_owned()),
        None => {
            let recorded = PathBuf::from(&capture.manifest().pack.name);
            (recorded.is_dir() && recorded.join("tokenizer.json").is_file()).then_some(recorded)
        }
    };
    let Some(dir) = dir else {
        return Ok(", answer not checked (no pack tokenizer found)".to_owned());
    };
    match decode(&dir, &gen_ids) {
        Err(fail) => Ok(format!(", answer not checked ({fail})")),
        Ok(text) => {
            let answer = text.rsplit("<|content_text|>").next().unwrap_or(&text);
            if answer.contains("437") {
                Ok(", answer contains 437".to_owned())
            } else {
                Err(format!(
                    "canary: the decoded answer does not contain 437: {text:?}"
                ))
            }
        }
    }
}

fn decode(pack_dir: &Path, ids: &[u32]) -> Result<String, String> {
    let tokenizer = tokenizers::Tokenizer::from_file(pack_dir.join("tokenizer.json"))
        .map_err(|e| format!("the pack tokenizer did not load: {e}"))?;
    tokenizer
        .decode(ids, false)
        .map_err(|e| format!("the pack tokenizer did not decode: {e}"))
}

fn on_off(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}
