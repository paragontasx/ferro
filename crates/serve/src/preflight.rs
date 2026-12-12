//! `hivengine preflight`: memory bill and machine readings, refusing with exit code 3 when memory
//! is short. The decision itself is pure (tests inject readings); machine readings live in `mem`.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use gpu_rt::Backend;

use crate::mem::{self, Bill, Readings};

#[derive(Args)]
pub struct PreflightArgs {
    /// The pack directory (Inkling 2, EmbeddingGemma 2, Qwen3-TTS, or Kokoro-82M); not needed for `--need` or `--voice-live`.
    #[arg(
        long,
        value_name = "DIR",
        required_unless_present_any = ["need", "voice_live"],
        conflicts_with = "need"
    )]
    pub model: Option<PathBuf>,
    /// Preflight the Live Voice bundle (`--vad`, `--turn`, optional `--livekit-eot`, `--asr`, `--tts`).
    #[arg(long, conflicts_with = "need")]
    pub voice_live: bool,
    /// Silero VAD pack directory (for `--voice-live`).
    #[arg(long, value_name = "DIR")]
    pub vad: Option<PathBuf>,
    /// Smart-Turn v3 / v3.2 pack directory or ONNX path (for `--voice-live`).
    #[arg(long, value_name = "PATH")]
    pub turn: Option<PathBuf>,
    /// Optional LiveKit Turn Detector (`v0.4.1-intl`) snapshot directory (for `--voice-live`).
    #[arg(long, value_name = "DIR")]
    pub livekit_eot: Option<PathBuf>,
    /// Parakeet-TDT-0.6B (v2 or v3) pack directory (for `--voice-live`).
    #[arg(long, value_name = "DIR")]
    pub asr: Option<PathBuf>,
    /// Fish Audio Drama 3, Qwen3-TTS, or Kokoro-82M pack directory (for `--voice-live`).
    #[arg(long, value_name = "DIR")]
    pub tts: Option<PathBuf>,
    /// Tiered Mouth auto-selection (`auto`, `drama3-3bit`, `drama3-2bpw`, `qwen3-1.7b`, `qwen3-0.6b`, `kokoro`).
    #[arg(long, value_enum)]
    pub tts_tier: Option<crate::cli::TtsTier>,
    /// TTS weight precision (`bf16` or `f32`; default `bf16` for Kokoro, `f32` for Qwen3-TTS vocoder).
    #[arg(long, value_enum)]
    pub tts_dtype: Option<crate::cli::TtsDtype>,
    /// Optional Qwen3-TTS streaming chunk interval in seconds (default `0.4`, clamped `0.1..=2.0`).
    #[arg(
        long,
        value_name = "SECS",
        value_parser = crate::cli::parse_tts_stream_interval_clap
    )]
    pub tts_stream_interval: Option<f32>,
    /// Request context rows; the KV state bill grows with them (default 8,192).
    #[arg(long, default_value_t = 8_192)]
    pub ctx_size: u64,
    /// Resident memory budget (`GB` = 2³⁰ bytes, default 32GB).
    #[arg(long, value_name = "N", default_value = "32GB")]
    pub max_resident_mem: String,
    /// Headers only: bill from shard headers without reading tensor bodies.
    #[arg(long)]
    pub plan_only: bool,
    /// Concurrent request slots the bill counts.
    #[arg(long, default_value_t = 1)]
    pub slots: u64,
    /// Check host available memory against `<SIZE>` without opening a pack (e.g. `--need 24GiB`).
    #[arg(long, value_name = "SIZE")]
    pub need: Option<String>,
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
    /// Disable DFlash2 drafter discovery and billing even if `<pack>/dflash2/` is present.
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
    /// Skip vision tower validation and billing (`--disable-vision`, default: false for multimodal Qwen4).
    #[arg(long)]
    pub disable_vision: bool,
    /// EXL3/EXLR8 dense trunk BF16 unpack policy (`auto`, `bf16`, or `off`, default `auto`).
    #[arg(long, value_enum, default_value_t = crate::cli::Exl3TrunkMode::Auto)]
    pub exl3_unpack_trunk: crate::cli::Exl3TrunkMode,
}

pub fn run(args: &PreflightArgs) -> ExitCode {
    if let Some(need) = &args.need {
        return match need_run(need) {
            Ok(code) => code,
            Err(msg) => {
                eprintln!("hivengine preflight: {msg}");
                ExitCode::from(2)
            }
        };
    }
    if args.voice_live {
        return run_voice_live_preflight(args);
    }
    if let Some(dir) = args.model.as_deref() {
        if crate::boot::is_embedding_gemma2(dir) {
            return run_embedding_gemma2_preflight(args, dir);
        }
        if crate::boot::is_drama3_pack(dir) {
            return run_drama3_preflight(args, dir);
        }
        if crate::boot::is_qwen3_tts_pack(dir) {
            return run_qwen3_tts_preflight(args, dir);
        }
        if crate::boot::is_kokoro_pack(dir) {
            return run_kokoro_preflight(args, dir);
        }
        if crate::boot::is_qwen4_pack(dir) {
            return crate::qwen4::run_preflight(args, dir);
        }
    }
    crate::inkling::run_preflight(args)
}

fn run_embedding_gemma2_preflight(args: &PreflightArgs, dir: &std::path::Path) -> ExitCode {
    let r = (|| -> Result<ExitCode, String> {
        let budget = parse_size(&args.max_resident_mem)
            .ok_or_else(|| format!("--max-resident-mem {}: not a size", args.max_resident_mem))?;
        let params = model_embeddinggemma2::Eg2BillParams::text_only_8k();
        let (report, bill) =
            model_embeddinggemma2::bill_dir(dir, params).map_err(|e| e.to_string())?;
        let pack = safetensors_mmap::Pack::open(dir).map_err(|e| e.to_string())?;
        let largest = report
            .admitted_tensor_ids
            .iter()
            .filter_map(|&id| {
                let e = pack.entry(id);
                let (norm, _) = model_embeddinggemma2::admit::strip_model_prefix(&e.name);
                if norm.ends_with(".layer_scalar") {
                    None
                } else {
                    Some(e.end - e.begin)
                }
            })
            .max()
            .unwrap_or(0);

        const GIB_F: f64 = (1u64 << 30) as f64;
        println!(
            "plan: model_type=embedding_gemma2 format={:?} tensors={}/{} (vision_skip={} audio_skip={}) peak_tokens={}",
            report.weight_format,
            report.admitted_tensors,
            report.total_tensors,
            params.disable_vision,
            params.disable_audio,
            params.peak_tokens(),
        );
        println!(
            "bill: weights {:.3} GiB ({} bufs) + scratch {:.3} GiB + safety {:.3} GiB = {:.3} GiB",
            bill.weights_bytes as f64 / GIB_F,
            bill.weight_buffers,
            bill.scratch_bytes as f64 / GIB_F,
            bill.safety_bytes as f64 / GIB_F,
            bill.total_bytes as f64 / GIB_F,
        );

        let mb = Bill {
            weights: bill.weights_bytes,
            state: 0,
            scratch: bill.scratch_bytes,
            safety: bill.safety_bytes,
            required: bill.total_bytes,
        };
        let (readings, max_buffer) = machine_readings();
        println!("{}", readings_line(&readings, largest, max_buffer));
        for l in heavy_report_lines() {
            println!("{l}");
        }
        match decide(&mb, &readings, largest, max_buffer, budget) {
            Ok(()) => {
                println!("PREFLIGHT OK");
                Ok(ExitCode::SUCCESS)
            }
            Err(line) => {
                eprintln!("{line}");
                Ok(ExitCode::from(3))
            }
        }
    })();
    r.unwrap_or_else(|msg| {
        eprintln!("hivengine preflight: {msg}");
        ExitCode::from(2)
    })
}

fn run_kokoro_preflight(args: &PreflightArgs, dir: &std::path::Path) -> ExitCode {
    let r = (|| -> Result<ExitCode, String> {
        let budget = parse_size(&args.max_resident_mem)
            .ok_or_else(|| format!("--max-resident-mem {}: not a size", args.max_resident_mem))?;
        let tts_dtype = args.tts_dtype.unwrap_or_default();
        let precision = tts_dtype.to_kokoro();
        let adm = tts_kokoro::admit_kokoro_dir(dir).map_err(|e| e.to_string())?;
        let bill = adm.bill(precision);
        let shard = safetensors_mmap::Shard::open(&adm.model_path).map_err(|e| e.to_string())?;
        let largest = shard
            .tensors()
            .iter()
            .map(|t| t.end.saturating_sub(t.begin))
            .max()
            .unwrap_or(0);

        const GIB_F: f64 = (1u64 << 30) as f64;
        println!(
            "plan: model_type=kokoro dtype={} tensors={} voices={}",
            tts_dtype.as_str(),
            adm.tensor_count,
            adm.voice_names.len(),
        );
        println!(
            "bill: weights {:.3} GiB + voices {:.3} GiB + scratch {:.3} GiB + safety {:.3} GiB = {:.3} GiB",
            bill.weights_bytes as f64 / GIB_F,
            bill.voices_bytes as f64 / GIB_F,
            bill.scratch_bytes as f64 / GIB_F,
            bill.safety_bytes as f64 / GIB_F,
            bill.total_bytes as f64 / GIB_F,
        );

        let mb = Bill {
            weights: bill.weights_bytes + bill.voices_bytes,
            state: 0,
            scratch: bill.scratch_bytes,
            safety: bill.safety_bytes,
            required: bill.total_bytes,
        };
        let (readings, max_buffer) = machine_readings();
        println!("{}", readings_line(&readings, largest, max_buffer));
        for l in heavy_report_lines() {
            println!("{l}");
        }
        match decide(&mb, &readings, largest, max_buffer, budget) {
            Ok(()) => {
                println!("PREFLIGHT OK");
                Ok(ExitCode::SUCCESS)
            }
            Err(line) => {
                eprintln!("{line}");
                Ok(ExitCode::from(3))
            }
        }
    })();
    r.unwrap_or_else(|msg| {
        eprintln!("hivengine preflight: {msg}");
        ExitCode::from(2)
    })
}

fn qwen3_largest_gpu_buffer(adm: &tts_qwen3::Qwen3TtsAdmission) -> Result<u64, String> {
    let main_shard =
        safetensors_mmap::Shard::open(&adm.main_model_path).map_err(|e| e.to_string())?;
    let main_largest = main_shard
        .tensors()
        .iter()
        .filter(|t| t.name != tts_qwen3::admit::TEXT_EMBEDDING_KEY)
        .map(|t| t.end.saturating_sub(t.begin))
        .max()
        .unwrap_or(0);
    let st_shard = safetensors_mmap::Shard::open(&adm.speech_tokenizer_model_path)
        .map_err(|e| e.to_string())?;
    let st_largest = st_shard
        .tensors()
        .iter()
        .filter(|t| t.name.starts_with("decoder."))
        .map(|t| t.end.saturating_sub(t.begin))
        .max()
        .unwrap_or(0);
    Ok(main_largest.max(st_largest))
}

fn run_qwen3_tts_preflight(args: &PreflightArgs, dir: &std::path::Path) -> ExitCode {
    let r = (|| -> Result<ExitCode, String> {
        let budget = parse_size(&args.max_resident_mem)
            .ok_or_else(|| format!("--max-resident-mem {}: not a size", args.max_resident_mem))?;
        let tts_dtype = args.tts_dtype.unwrap_or(crate::cli::TtsDtype::F32);
        let precision = tts_dtype.to_qwen3_vocoder();
        let adm = tts_qwen3::admit_qwen3_tts_dir(dir).map_err(|e| e.to_string())?;
        let bill = adm.bill(precision);
        let largest = qwen3_largest_gpu_buffer(&adm)?;

        const GIB_F: f64 = (1u64 << 30) as f64;
        const MIB_F: f64 = (1u64 << 20) as f64;
        println!(
            "plan: model_type=qwen3_tts vocoder_dtype={} main_tensors={} decoder_tensors={} speakers={}",
            tts_dtype.as_str(),
            adm.main_tensor_count,
            adm.decoder_tensor_count,
            adm.config.talker_config.spk_id.len(),
        );
        println!(
            "bill: talker {:.3} GiB + vocoder {:.3} GiB + kv {:.3} GiB + scratch {:.3} GiB + safety {:.3} GiB = {:.3} GiB (text_mmap {:.1} MiB)",
            bill.talker_gpu_weights_bytes as f64 / GIB_F,
            bill.vocoder_gpu_weights_bytes as f64 / GIB_F,
            bill.kv_cache_bytes as f64 / GIB_F,
            bill.scratch_bytes as f64 / GIB_F,
            bill.safety_bytes as f64 / GIB_F,
            bill.total_metal_bytes as f64 / GIB_F,
            bill.text_embedding_mmap_bytes as f64 / MIB_F,
        );

        let mb = Bill {
            weights: bill.talker_gpu_weights_bytes + bill.vocoder_gpu_weights_bytes,
            state: bill.kv_cache_bytes,
            scratch: bill.scratch_bytes,
            safety: bill.safety_bytes,
            required: bill.total_metal_bytes,
        };
        let (readings, max_buffer) = machine_readings();
        println!("{}", readings_line(&readings, largest, max_buffer));
        for l in heavy_report_lines() {
            println!("{l}");
        }
        match decide(&mb, &readings, largest, max_buffer, budget) {
            Ok(()) => {
                println!("PREFLIGHT OK");
                Ok(ExitCode::SUCCESS)
            }
            Err(line) => {
                eprintln!("{line}");
                Ok(ExitCode::from(3))
            }
        }
    })();
    r.unwrap_or_else(|msg| {
        eprintln!("hivengine preflight: {msg}");
        ExitCode::from(2)
    })
}

fn drama3_largest_gpu_buffer(adm: &tts_drama3::Drama3Admission) -> u64 {
    adm.tensor_map
        .iter()
        .filter(|(name, _)| !name.contains("embed_tokens"))
        .map(|(_, loc)| loc.nbytes)
        .max()
        .unwrap_or(0)
}

fn run_drama3_preflight(args: &PreflightArgs, dir: &std::path::Path) -> ExitCode {
    let r = (|| -> Result<ExitCode, String> {
        let budget = parse_size(&args.max_resident_mem)
            .ok_or_else(|| format!("--max-resident-mem {}: not a size", args.max_resident_mem))?;
        let adm = tts_drama3::admit_drama3_dir(dir).map_err(|e| e.to_string())?;
        let b = &adm.bill;
        let largest = drama3_largest_gpu_buffer(&adm);

        const GIB_F: f64 = (1u64 << 30) as f64;
        println!(
            "plan: model_type=fish_drama3 format={} experts={}/{} shards={} tensors={}",
            adm.pack_kind_str(),
            adm.config.text_config.num_experts_per_tok,
            adm.config.text_config.num_experts,
            adm.model_shards.len(),
            adm.tensor_map.len(),
        );
        println!(
            "bill: dense {:.3} GiB + experts {:.3} GiB + tower {:.3} GiB + dac {:.3} GiB + state {:.3} GiB = {:.3} GiB ({:.2} GB live; embed_mmap {:.2} GiB)",
            b.backbone_dense_bytes as f64 / GIB_F,
            b.routed_experts_bytes as f64 / GIB_F,
            b.tower_bytes as f64 / GIB_F,
            b.dac_decoder_bytes as f64 / GIB_F,
            b.runtime_state_bytes as f64 / GIB_F,
            b.live_gpu_bytes() as f64 / GIB_F,
            b.live_gpu_gb(),
            b.host_mmap_embed_bytes as f64 / GIB_F,
        );

        let weights =
            b.backbone_dense_bytes + b.routed_experts_bytes + b.tower_bytes + b.dac_decoder_bytes;
        let mb = Bill {
            weights,
            state: b.runtime_state_bytes,
            scratch: 0,
            safety: 0,
            required: b.live_gpu_bytes(),
        };
        let (readings, max_buffer) = machine_readings();
        println!("{}", readings_line(&readings, largest, max_buffer));
        for l in heavy_report_lines() {
            println!("{l}");
        }
        match decide(&mb, &readings, largest, max_buffer, budget) {
            Ok(()) => {
                println!("PREFLIGHT OK");
                Ok(ExitCode::SUCCESS)
            }
            Err(line) => {
                eprintln!("{line}");
                Ok(ExitCode::from(3))
            }
        }
    })();
    r.unwrap_or_else(|msg| {
        eprintln!("hivengine preflight: {msg}");
        ExitCode::from(2)
    })
}

/// Combined memory bill across the Live Voice bundle
/// (Silero VAD + Smart-Turn v3/v3.2 + optional LiveKit EOT + Parakeet-TDT v2/v3 + Drama 3 / Qwen3-TTS / Kokoro-82M).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveVoiceBillSummary {
    pub silero_bytes: u64,
    pub smart_turn_bytes: u64,
    pub livekit_eot_bytes: Option<u64>,
    pub parakeet_bytes: u64,
    pub tts_bytes: u64,
    pub tts_kind: crate::boot::TtsKind,
    pub is_qwen3_tts: bool,
    pub weights_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
    pub safety_bytes: u64,
    pub total_bytes: u64,
    pub largest_buffer_bytes: u64,
}

/// Compute the header-only combined preflight bill for all Live Voice packs without loading weights.
pub fn bill_voice_live(
    vad_dir: &std::path::Path,
    turn_dir: &std::path::Path,
    livekit_eot_dir: Option<&std::path::Path>,
    asr_dir: &std::path::Path,
    tts_dir: &std::path::Path,
    tts_dtype: Option<crate::cli::TtsDtype>,
) -> Result<LiveVoiceBillSummary, String> {
    let silero = voice_ear_vad::bill_silero(vad_dir).map_err(|e| format!("--vad: {e}"))?;
    let smart_turn =
        voice_ear_vad::bill_smart_turn(turn_dir).map_err(|e| format!("--turn: {e}"))?;
    let livekit_eot = match livekit_eot_dir {
        Some(dir) => {
            Some(voice_ear_vad::bill_livekit_eot(dir).map_err(|e| format!("--livekit-eot: {e}"))?)
        }
        None => None,
    };
    let (_asr_rep, parakeet) =
        speech_conformer::bill_dir(asr_dir, speech_conformer::ParakeetBillParams::default())
            .map_err(|e| format!("--asr: {e}"))?;

    let asr_pack = safetensors_mmap::Pack::open(asr_dir).map_err(|e| format!("--asr: {e}"))?;
    let asr_largest = asr_pack
        .shards()
        .iter()
        .flat_map(|s| s.tensors())
        .map(|t| t.end.saturating_sub(t.begin))
        .max()
        .unwrap_or(0);

    let tts_kind = crate::boot::detect_tts_kind(tts_dir);
    let is_qwen3_tts = tts_kind == crate::boot::TtsKind::Qwen3Tts;
    let (tts_weights, tts_state, tts_scratch, tts_safety, tts_total, tts_largest) = match tts_kind {
        crate::boot::TtsKind::Drama3 => {
            let adm = tts_drama3::admit_drama3_dir(tts_dir).map_err(|e| format!("--tts: {e}"))?;
            let b = &adm.bill;
            let weights = b.backbone_dense_bytes
                + b.routed_experts_bytes
                + b.tower_bytes
                + b.dac_decoder_bytes;
            let largest = drama3_largest_gpu_buffer(&adm);
            (
                weights,
                b.runtime_state_bytes,
                0,
                0,
                b.live_gpu_bytes(),
                largest,
            )
        }
        crate::boot::TtsKind::Qwen3Tts => {
            let adm = tts_qwen3::admit_qwen3_tts_dir(tts_dir).map_err(|e| format!("--tts: {e}"))?;
            let prec = tts_dtype
                .unwrap_or(crate::cli::TtsDtype::F32)
                .to_qwen3_vocoder();
            let b = adm.bill(prec);
            let largest = qwen3_largest_gpu_buffer(&adm).map_err(|e| format!("--tts: {e}"))?;
            (
                b.talker_gpu_weights_bytes + b.vocoder_gpu_weights_bytes,
                b.kv_cache_bytes,
                b.scratch_bytes,
                b.safety_bytes,
                b.total_metal_bytes,
                largest,
            )
        }
        crate::boot::TtsKind::Kokoro => {
            let kokoro_adm =
                tts_kokoro::admit_kokoro_dir(tts_dir).map_err(|e| format!("--tts: {e}"))?;
            let prec = tts_dtype.unwrap_or_default().to_kokoro();
            let kokoro = kokoro_adm.bill(prec);
            let tts_shard = safetensors_mmap::Shard::open(&kokoro_adm.model_path)
                .map_err(|e| format!("--tts: {e}"))?;
            let tts_largest = tts_shard
                .tensors()
                .iter()
                .map(|t| t.end.saturating_sub(t.begin))
                .max()
                .unwrap_or(0);
            (
                kokoro.weights_bytes + kokoro.voices_bytes,
                0,
                kokoro.scratch_bytes,
                kokoro.safety_bytes,
                kokoro.total_bytes,
                tts_largest,
            )
        }
    };

    let (lk_weights, lk_scratch, livekit_eot_bytes) = match &livekit_eot {
        Some(lk) => (
            lk.gpu_weight_bytes + lk.cpu_embed_bytes,
            lk.gpu_scratch_bytes,
            Some(lk.gpu_total_bytes + lk.cpu_embed_bytes),
        ),
        None => (0, 0, None),
    };

    let largest_buffer_bytes = asr_largest.max(tts_largest);
    let weights_bytes = silero.active_weight_bytes
        + smart_turn.weight_bytes
        + lk_weights
        + parakeet.weights_bytes
        + tts_weights;
    let state_bytes = silero.state_bytes + tts_state;
    let scratch_bytes = silero.scratch_bytes
        + smart_turn.scratch_bytes
        + lk_scratch
        + parakeet.scratch_bytes
        + tts_scratch;
    let safety_bytes = parakeet.safety_bytes + tts_safety;
    let total_bytes = weights_bytes + state_bytes + scratch_bytes + safety_bytes;

    Ok(LiveVoiceBillSummary {
        silero_bytes: silero.total_bytes,
        smart_turn_bytes: smart_turn.total_bytes,
        livekit_eot_bytes,
        parakeet_bytes: parakeet.total_bytes,
        tts_bytes: tts_total,
        tts_kind,
        is_qwen3_tts,
        weights_bytes,
        state_bytes,
        scratch_bytes,
        safety_bytes,
        total_bytes,
        largest_buffer_bytes,
    })
}

fn run_voice_live_preflight(args: &PreflightArgs) -> ExitCode {
    let r = (|| -> Result<ExitCode, String> {
        let budget = parse_size(&args.max_resident_mem)
            .ok_or_else(|| format!("--max-resident-mem {}: not a size", args.max_resident_mem))?;
        let vad = args
            .vad
            .as_deref()
            .ok_or_else(|| "--voice-live requires --vad <DIR>".to_owned())?;
        let turn = args
            .turn
            .as_deref()
            .ok_or_else(|| "--voice-live requires --turn <PATH>".to_owned())?;
        let asr = args
            .asr
            .as_deref()
            .ok_or_else(|| "--voice-live requires --asr <DIR>".to_owned())?;
        let tts_owned = match (args.tts.as_deref(), args.tts_tier) {
            (Some(p), _) => p.to_path_buf(),
            (None, Some(tier)) => {
                let (p, _) = crate::boot::resolve_tts_tier_path(tier, None, Some(budget))?;
                p
            }
            (None, None) => {
                return Err("--voice-live requires --tts <DIR> or --tts-tier <TIER>".to_owned());
            }
        };
        let tts = tts_owned.as_path();

        let sum = bill_voice_live(
            vad,
            turn,
            args.livekit_eot.as_deref(),
            asr,
            tts,
            args.tts_dtype,
        )?;
        const GIB_F: f64 = (1u64 << 30) as f64;
        let tts_engine = sum.tts_kind.as_str();
        let eff_dtype = match sum.tts_kind {
            crate::boot::TtsKind::Drama3 => tts_drama3::admit_drama3_dir(tts)
                .map(|a| a.pack_kind_str())
                .unwrap_or("exl3"),
            crate::boot::TtsKind::Qwen3Tts => {
                args.tts_dtype.unwrap_or(crate::cli::TtsDtype::F32).as_str()
            }
            crate::boot::TtsKind::Kokoro => args
                .tts_dtype
                .unwrap_or(crate::cli::TtsDtype::Bf16)
                .as_str(),
        };
        if let Some(lk_bytes) = sum.livekit_eot_bytes {
            println!(
                "plan: mode=voice-live tts_engine={tts_engine} tts_dtype={eff_dtype} silero={:.3}GiB smart_turn={:.3}GiB livekit_eot={:.3}GiB parakeet={:.3}GiB tts={:.3}GiB",
                sum.silero_bytes as f64 / GIB_F,
                sum.smart_turn_bytes as f64 / GIB_F,
                lk_bytes as f64 / GIB_F,
                sum.parakeet_bytes as f64 / GIB_F,
                sum.tts_bytes as f64 / GIB_F,
            );
        } else {
            println!(
                "plan: mode=voice-live tts_engine={tts_engine} tts_dtype={eff_dtype} silero={:.3}GiB smart_turn={:.3}GiB parakeet={:.3}GiB tts={:.3}GiB",
                sum.silero_bytes as f64 / GIB_F,
                sum.smart_turn_bytes as f64 / GIB_F,
                sum.parakeet_bytes as f64 / GIB_F,
                sum.tts_bytes as f64 / GIB_F,
            );
        }
        println!(
            "bill: weights {:.3} GiB + state {:.4} GiB + scratch {:.3} GiB + safety {:.3} GiB = {:.3} GiB",
            sum.weights_bytes as f64 / GIB_F,
            sum.state_bytes as f64 / GIB_F,
            sum.scratch_bytes as f64 / GIB_F,
            sum.safety_bytes as f64 / GIB_F,
            sum.total_bytes as f64 / GIB_F,
        );

        let mb = Bill {
            weights: sum.weights_bytes,
            state: sum.state_bytes,
            scratch: sum.scratch_bytes,
            safety: sum.safety_bytes,
            required: sum.total_bytes,
        };
        let (readings, max_buffer) = machine_readings();
        println!(
            "{}",
            readings_line(&readings, sum.largest_buffer_bytes, max_buffer)
        );
        for l in heavy_report_lines() {
            println!("{l}");
        }
        match decide(&mb, &readings, sum.largest_buffer_bytes, max_buffer, budget) {
            Ok(()) => {
                println!("PREFLIGHT OK");
                Ok(ExitCode::SUCCESS)
            }
            Err(line) => {
                eprintln!("{line}");
                Ok(ExitCode::from(3))
            }
        }
    })();
    r.unwrap_or_else(|msg| {
        eprintln!("hivengine preflight: {msg}");
        ExitCode::from(2)
    })
}

fn need_run(need: &str) -> Result<ExitCode, String> {
    let want = parse_size(need).ok_or_else(|| format!("--need {need}: not a size like 32GiB"))?;
    let (readings, max_buffer) = machine_readings();
    println!("{}", readings_line(&readings, 0, max_buffer));
    for line in heavy_report_lines() {
        println!("{line}");
    }
    let refused = |why: String| {
        eprintln!("PREFLIGHT REFUSED: need {}; {why}", gib_1(want));
        ExitCode::from(3)
    };
    let Some(available) = readings.host_available else {
        return Ok(refused("host available unread".into()));
    };
    if available < want {
        return Ok(refused(format!("host available {}", gib_1(available))));
    }
    println!("PREFLIGHT OK");
    Ok(ExitCode::SUCCESS)
}

/// Machine readings: host available memory, Metal headroom, and `max_buffer_length`.
pub fn machine_readings() -> (Readings, Option<u64>) {
    let host = mem::host_available();
    match gpu_rt::metal() {
        Ok(b) => {
            let caps = b.caps();
            let headroom =
                mem::metal_headroom(caps.recommended_working_set, b.memory().device_allocated);
            (
                Readings {
                    host_available: host,
                    metal_headroom: Some(headroom),
                },
                Some(caps.max_buffer_length),
            )
        }
        Err(_) => (
            Readings {
                host_available: host,
                metal_headroom: None,
            },
            None,
        ),
    }
}

/// Format machine readings; an unread reading prints `unread` and does not block.
pub fn readings_line(r: &Readings, largest_buffer: u64, max_buffer: Option<u64>) -> String {
    format!(
        "readings: host available {}, Metal headroom {}, largest buffer {largest_buffer} of {} bytes",
        r.host_available
            .map(gib_1)
            .unwrap_or_else(|| "unread".into()),
        r.metal_headroom
            .map(gib_1)
            .unwrap_or_else(|| "unread".into()),
        max_buffer
            .map(|b| b.to_string())
            .unwrap_or_else(|| "unread".into()),
    )
}

/// Pure four-way preflight decision: `required ≤ budget`, `required ≤ host available`,
/// `required ≤ Metal headroom`, `largest_buffer ≤ max_buffer_length`. Unread readings never block;
/// a reading of zero blocks.
pub fn decide(
    bill: &Bill,
    readings: &Readings,
    largest_buffer: u64,
    max_buffer: Option<u64>,
    budget: u64,
) -> Result<(), String> {
    let mut line = format!(
        "PREFLIGHT REFUSED: needs {:.1} GiB (weights {:.2}, state {:.2}, scratch {:.2}, safety {:.2})",
        bill.required as f64 / (1u64 << 30) as f64,
        bill.weights as f64 / (1u64 << 30) as f64,
        bill.state as f64 / (1u64 << 30) as f64,
        bill.scratch as f64 / (1u64 << 30) as f64,
        bill.safety as f64 / (1u64 << 30) as f64,
    );
    if bill.required > budget {
        line.push_str(&format!("; budget {} GiB", budget / (1u64 << 30)));
    }
    if let Some(a) = readings.host_available
        && a < bill.required
    {
        line.push_str(&format!("; host available {}", gib_1(a)));
    }
    if let Some(h) = readings.metal_headroom
        && h < bill.required
    {
        line.push_str(&format!("; Metal headroom {}", gib_1(h)));
    }
    if let Some(m) = max_buffer
        && largest_buffer > m
    {
        line.push_str(&format!(
            "; largest buffer {largest_buffer} > max_buffer_length {m} bytes"
        ));
    }
    let passes = bill.required <= budget
        && readings.host_available.is_none_or(|a| a >= bill.required)
        && readings.metal_headroom.is_none_or(|h| h >= bill.required)
        && max_buffer.is_none_or(|m| largest_buffer <= m);
    if passes { Ok(()) } else { Err(line) }
}

fn gib_1(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// `<N>[K|M|G][i]B` (`GB` = 2³⁰ bytes). A bare integer is bytes.
pub fn parse_size(text: &str) -> Option<u64> {
    let t = text.trim();
    let digits_len = t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len());
    let (digits, suffix) = t.split_at(digits_len);
    let shift = match suffix.trim().to_ascii_lowercase().as_str() {
        "" | "b" | "bytes" => 0,
        "k" | "kb" | "kib" => 10,
        "m" | "mb" | "mib" => 20,
        "g" | "gb" | "gib" => 30,
        _ => return None,
    };
    let n: u64 = digits.parse().ok()?;
    n.checked_mul(1u64 << shift)
}

/// Formatted lines listing processes above 2 GiB, by name and size; never stops anything.
pub fn heavy_report_lines() -> Vec<String> {
    let heavy = mem::heavy_processes();
    if heavy.is_empty() {
        return vec!["processes above 2 GiB: none".to_owned()];
    }
    let mut lines = vec!["processes above 2 GiB:".to_owned()];
    for h in heavy {
        lines.push(format!(
            "  {:.2} GiB {} (pid {})",
            h.bytes as f64 / (1u64 << 30) as f64,
            h.path.rsplit('/').next().unwrap_or(&h.path),
            h.pid
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bill(weights: u64, state: u64) -> Bill {
        Bill::new(weights, state)
    }

    const GB: u64 = 1 << 30;

    #[test]
    fn preflight_refuses_each_shortfall_by_name() {
        let bill = bill(20 * GB, 512 << 20);
        let r = decide(&bill, &Readings::default(), 0, Some(1 << 40), 24 * GB);
        let line = r.unwrap_err();
        assert!(line.contains("PREFLIGHT REFUSED"), "{line}");
        assert!(line.contains("budget 24 GiB"), "{line}");
        assert!(line.contains("weights 20.00"), "{line}");
        assert!(line.contains("scratch 3.50"), "{line}");
        assert!(!line.contains("host available"), "{line}");

        let short = Readings {
            host_available: Some(bill.required - 1),
            metal_headroom: None,
        };
        let line = decide(&bill, &short, 0, Some(1 << 40), 64 * GB)
            .err()
            .unwrap();
        assert!(line.contains("host available"), "{line}");

        let zero = Readings {
            host_available: Some(0),
            metal_headroom: None,
        };
        let line = decide(&bill, &zero, 0, Some(1 << 40), 64 * GB)
            .err()
            .unwrap();
        assert!(line.contains("host available 0.0 GiB"), "{line}");

        let short = Readings {
            host_available: Some(bill.required + GB),
            metal_headroom: Some(bill.required - 1),
        };
        let line = decide(&bill, &short, 0, Some(1 << 40), 64 * GB)
            .err()
            .unwrap();
        assert!(line.contains("Metal headroom"), "{line}");

        let fine = Readings {
            host_available: Some(bill.required + GB),
            metal_headroom: Some(bill.required + GB),
        };
        let line = decide(&bill, &fine, (1 << 40) + 1, Some(1 << 40), 64 * GB)
            .err()
            .unwrap();
        assert!(
            line.contains("largest buffer 1099511627777 > max_buffer_length 1099511627776 bytes"),
            "{line}"
        );

        let all = Readings {
            host_available: Some(1),
            metal_headroom: Some(1),
        };
        let line = decide(&bill, &all, u64::MAX, Some(1), 1).err().unwrap();
        for figure in [
            "budget 0 GiB",
            "host available",
            "Metal headroom",
            "max_buffer_length",
        ] {
            assert!(line.contains(figure), "{figure}: {line}");
        }
    }

    #[test]
    fn preflight_unread_reading_does_not_block() {
        let bill = bill(18 * GB, 512 << 20);
        let unread = Readings::default();
        assert!(decide(&bill, &unread, 0, Some(1 << 40), 32 * GB).is_ok());
        assert!(decide(&bill, &unread, 0, None, 32 * GB).is_ok());
        let zero = Readings {
            host_available: Some(0),
            metal_headroom: Some(0),
        };
        assert!(decide(&bill, &zero, 0, Some(1 << 40), 32 * GB).is_err());
    }

    #[test]
    fn max_resident_mem_reads_gb_as_2pow30() {
        assert_eq!(parse_size("32GB"), Some(32 << 30));
        assert_eq!(parse_size("32GiB"), Some(32 << 30));
        assert_eq!(parse_size("1gib"), Some(1 << 30));
        assert_eq!(parse_size("2GB"), Some(2 << 30));
        assert_eq!(parse_size("512MiB"), Some(512 << 20));
        assert_eq!(parse_size("4096"), Some(4096));
        assert_eq!(parse_size(""), None);
        assert_eq!(parse_size("1.5GB"), None);
        assert_eq!(parse_size("100000TiB"), None);
    }
}
