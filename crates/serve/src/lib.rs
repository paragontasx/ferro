//! Library exports for `hivengine` (`serve` crate).
//!
//! Exposing the serving modules as a library lets integration tests (`crates/serve/tests/`) test
//! the CLI parser, scheduler, script core, metrics, and Axum router directly in-process while
//! `src/main.rs` stays a thin entry point.

pub mod admit;
pub mod boot;
pub mod cli;
pub mod draft_round;
pub mod embed_core;
pub mod engine_thread;
pub mod evalcmd;
pub mod exit;
pub mod generate;
pub mod http;
pub mod inkling;
pub mod inkling_core;
#[forbid(unsafe_code)]
pub mod inkling_prefix_disk;
pub mod lazy_host;
pub mod load;
pub mod media;
pub mod mem;
pub mod menubar;
pub mod metrics;
pub mod preflight;
pub mod qwen4;
#[forbid(unsafe_code)]
pub mod qwen4_prefix_cache;
pub mod sched;
#[cfg(feature = "script-engine")]
pub mod script_core;
pub mod seam;
pub mod shutdown;
pub mod slot;
pub mod tokenizer;
#[cfg(feature = "testkit")]
pub mod toypack;
pub mod tts_core;
pub mod turn;
pub mod voice_live;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};

/// Exact `--version` line: `hivengine <semver> (<git short hash>)`.
pub fn version_line() -> String {
    format!(
        "hivengine {} ({})",
        env!("CARGO_PKG_VERSION"),
        env!("HIVENGINE_GIT_HASH")
    )
}

const SERVE_AFTER_HELP: &str = "\
SERVE MODE (--serve):
  hivengine --serve --model <PATH> --port <PORT> [OPTIONS]

  --model <PATH>                  Inkling 2 Mini HR-NAX pack directory
  --host <IP>                     Bind IP literal (default: 127.0.0.1)
  --port <PORT>                   Bind TCP port (1..=65535)
  --api-key-env <VAR>             Env var holding Bearer API key (required if non-loopback)
  --ctx-size <N>                  Context tokens per slot (default: 32768)
  --max-tokens <N>                Default max completion tokens
  --max-concurrent <N>            Concurrent request slots (1..=64, default: 1)
  --max-resident-mem <N>GB        Resident memory bound in GiB (1..=4096)
  --max-body-mib <N>              Maximum HTTP request body size in MiB (1..=1024, default: 256)
  --no-drafter                    Disable DFlash2 speculative drafter
  --reuse-decode-prefix           Reuse decoded token rows across turns (default in --serve)
  --no-reuse-decode-prefix        Disable decode-row reuse for strict 0-ULP X1 prefill-only parity (alias: --strict-prefill-prefix)
  --prefix-cache-disk <N>GB       Enable disk prefix cache with N GiB budget (1..=64)
  --prefix-cache-disk-dir <PATH>  Override disk prefix cache directory (default: $HOME/.hivengine/prefix/v1-{inkling,qwen4})
  --kv-dtype <bf16|f16|f32|q8>    KV cache precision (default: f32 on N1, bf16 on Q1/N0, q8 on Qwen4)
  --act-dtype <f16|f32>           Activation precision for BF16 attn & native experts (default: f32 on N1, f16 on Q1/N0)
  --ple-mode <mmap|resident>      Qwen4 PLE n-gram table residency (default: mmap)
  --ple-path <PATH>               Optional standalone lossless Q8/BF16 PLE file or directory for Qwen4
  --allow-lossy-ple               Allow lossy < 8-bit PLE n-gram tables in Qwen4 packs (default: false)
  --dimensions <64..=768>         Default Matryoshka output dimensions for EmbeddingGemma 2 (default: 768)
  --disable-vision                Skip vision tower weights/scratch (default: on for text-only EmbeddingGemma 2)
  --disable-audio                 Skip audio tower weights/scratch (default: on for text-only EmbeddingGemma 2)
  --lazy                          Defer model loading until the first request
  --idle-unload-secs <N>          Unload idle model weights after N seconds (default: 0, disabled)
  --live-voice <SPEC>             Default TTS voice (default: serena for Qwen3-TTS, af_heart:0.7,af_bella:0.3 for Kokoro)
  --live-speed <F32>              Default Kokoro speech speed (default: 0.97, clamped 0.5..=2.0)
  --tts-dtype <bf16|f32>          TTS weight precision (default: bf16 for Kokoro, f32 for Qwen3-TTS vocoder)
  --tts-stream-interval <SECS>    Qwen3-TTS streaming chunk interval in seconds (default: 0.4, clamped 0.1..=2.0)
  --voice-live                    Serve Live Voice (/ws + /v1/audio/speech); --model optional
  --vad <PATH>                    Silero VAD pack directory (required with --voice-live)
  --turn <PATH>                   Smart-Turn v3 / v3.2 pack directory or ONNX path (required with --voice-live)
  --livekit-eot <PATH>            Optional LiveKit Turn Detector (v0.4.1-intl) directory for Dual-EOT gating
  --asr <PATH>                    Parakeet-TDT-0.6B (v2 or v3) pack directory (required with --voice-live)
  --tts <PATH>                    Qwen3-TTS or Kokoro-82M pack directory (required with --voice-live)
  --menubar                       Force-enable the embedded macOS menu bar icon
  --no-menubar                    Disable the embedded macOS menu bar icon (headless mode)
  --default-thinking-budget <N>   Default reasoning token budget (0 = off, or >= 64)
  --think-warn1-cap <N>           Cap on Stage 1 soft-landing warning threshold (default: 32768, >= 32)
  --think-reserve-answer <N>      Answer tokens reserved inside max_tokens (default: 2048, >= 64)
  --soft-think-landing            Auto-derive thinking budget from max_tokens when >= 4096
  --loop-guard                    Enable real-time reasoning loop-guard (in-place close on loop)
  --context-compact               Enable hysteresis prefix-preserving context compaction
  --iq-default                    Enable adaptive IQ Quorum-2 / consensus for bare <model> requests
  --iq-max-lanes <N>              Maximum total lanes for IQ escalation (2..=16, default: 4)
  --iq-tool-rtok <N>              Reasoning-token threshold for Lane 0 fast-path accept (default: 6000, >= 1)
  --iq-conf-mean <F32>            Minimum mean reasoning logprob for Lane 0 fast-path (default: -0.95, <= 0.0)
  --iq-conf-tail <F32>            Minimum tail-512 reasoning logprob for Lane 0 fast-path (default: -1.15, <= 0.0)
  --iq-beta <F32>                 Confidence-weighted voting exponent scale (default: 4.0, > 0.0)";

#[derive(Parser)]
#[command(
    name = "hivengine",
    disable_version_flag = true,
    about = "Hivengine — Inkling 2 Mini HR-NAX inference engine for Apple Silicon / Metal",
    after_help = SERVE_AFTER_HELP
)]
struct ClapCli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Classify every tensor of an HR-NAX pack and print the admission report.
    Admit(AdmitArgs),
    /// Memory preflight: the bill and the machine readings, refusing when short.
    Preflight(preflight::PreflightArgs),
    /// Load the pack resident on the GPU, behind the preflight.
    Load(load::LoadArgs),
    /// Tokenize, prefill in chunks, and decode a prompt.
    Generate(generate::GenerateArgs),
    /// Validate and summarize a reference capture directory.
    CaptureInfo(evalcmd::CaptureInfoArgs),
    /// Whole-model teacher-forced agreement against a reference capture.
    Agree(evalcmd::AgreeArgs),
    /// Record a `hivengine-capture-v1` teacher oracle (with optional top-64 FP32 logits) from Qwen4.
    #[command(name = "qwen4-capture", visible_alias = "capture")]
    Qwen4Capture(evalcmd::Qwen4CaptureArgs),
    /// Write a seeded toy HR-NAX Inkling 2 pack (feature `testkit`).
    #[cfg(feature = "testkit")]
    MakeToyPack(toypack::MakeToyPackArgs),
}

#[derive(Args)]
pub struct AdmitArgs {
    /// The pack directory (shards, index files, `config.json`).
    pub dir: PathBuf,
    /// Storage-only admission: inspect safetensors headers without requiring `config.json`.
    #[arg(long)]
    pub headers_only: bool,
    /// Print one JSON object instead of the text report.
    #[arg(long)]
    pub json: bool,
    /// Add one line per tensor: verdict, class, dtype, shape, name.
    #[arg(long)]
    pub names: bool,
    /// Add the class table (all-digit name segments collapsed to `#`).
    #[arg(long)]
    pub classes: bool,
    /// Optional standalone lossless Q8/BF16 PLE file or directory for Qwen4 packs.
    #[arg(long, value_name = "PATH")]
    pub ple_path: Option<PathBuf>,
    /// Allow lossy `< 8`-bit PLE tables in Qwen4 packs (default: false).
    #[arg(long)]
    pub allow_lossy_ple: bool,
}

/// Top-level binary entry point: inspects raw argv for `--version` / `--serve` before handing
/// subcommands to `clap`.
pub fn run_main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.len() == 1 && (raw[0] == "--version" || raw[0] == "-V") {
        println!("{}", version_line());
        return ExitCode::SUCCESS;
    }
    if raw.iter().any(|a| a == "--serve") {
        return match cli::parse_serve(&raw) {
            Ok(args) => shutdown::run(args),
            Err(e) => {
                eprintln!("{e}");
                ExitCode::from(e.exit_code())
            }
        };
    }
    let cli = ClapCli::parse();
    match cli.cmd {
        Some(Cmd::Admit(args)) => admit::run(&args),
        Some(Cmd::Preflight(args)) => preflight::run(&args),
        Some(Cmd::Load(args)) => load::run(&args),
        Some(Cmd::Generate(args)) => generate::run(&args),
        Some(Cmd::CaptureInfo(args)) => evalcmd::run_capture_info(&args),
        Some(Cmd::Agree(args)) => evalcmd::run_agree(&args),
        Some(Cmd::Qwen4Capture(args)) => evalcmd::run_qwen4_capture(&args),
        #[cfg(feature = "testkit")]
        Some(Cmd::MakeToyPack(args)) => toypack::run(&args),
        None => {
            eprintln!("hivengine: no command; use --serve or --help");
            ExitCode::from(2)
        }
    }
}
