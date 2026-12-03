//! `hivengine preflight`: memory bill and machine readings, refusing with exit code 3 when memory
//! is short. The decision itself is pure (tests inject readings); machine readings live in `mem`.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use gpu_rt::Backend;

use crate::mem::{self, Bill, Readings};

#[derive(Args)]
pub struct PreflightArgs {
    /// The Inkling 2 Mini HR-NAX pack directory; not needed for `--need`.
    #[arg(
        long,
        value_name = "DIR",
        required_unless_present = "need",
        conflicts_with = "need"
    )]
    pub model: Option<PathBuf>,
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
    /// Maximum tokens per idle prefill chunk (`2048` or `4096`, default `2048`).
    #[arg(
        long,
        value_name = "2048|4096",
        default_value_t = crate::cli::DEFAULT_PREFILL_CHUNK,
        value_parser = crate::cli::parse_prefill_chunk_clap
    )]
    pub prefill_chunk: u32,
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
    if let Some(dir) = args.model.as_deref()
        && crate::boot::is_embedding_gemma2(dir)
    {
        return run_embedding_gemma2_preflight(args, dir);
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
