//! `hivengine admit`: the `hrnax-v1` / `hrnax-v3` admission report of a pack, as text or JSON.
//!
//! Full mode reads `config.json` and checks tensor values. `--headers-only` still reads
//! `config.json` when present (the format version gate), but reads no tensor bytes; without a
//! `config.json` it admits `hrnax-v1` tensor classes only.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::ExitCode;

use hrnax_format::{
    Admission, AdmitPolicy, HrnaxFormatError, NativeFormat, Pack, TensorClass, Tier, Verdict,
    admit_with_config, read_raw_quantization_config,
};
use serde_json::{Value, json};

use crate::AdmitArgs;

const GIB: f64 = (1u64 << 30) as f64;

fn gib(bytes: u64) -> String {
    format!("{:.2}", bytes as f64 / GIB)
}

fn shape_str(shape: &[u64]) -> String {
    let s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("[{}]", s.join(", "))
}

/// Replace every all-digit dot segment with `#`.
fn pattern(name: &str) -> String {
    name.split('.')
        .map(|s| {
            if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
                "#"
            } else {
                s
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

fn mode_line(headers_only: bool, has_config: bool) -> &'static str {
    match (headers_only, has_config) {
        (false, _) => {
            "full (safetensors headers + config.json quantization_config + tensor values)"
        }
        (true, true) => "headers-only (safetensors headers + config.json; no tensor values)",
        (true, false) => "headers-only (safetensors headers only; no config.json: v1 classes only)",
    }
}

pub fn run(args: &AdmitArgs) -> ExitCode {
    if crate::boot::is_embedding_gemma2(&args.dir) {
        return run_embedding_gemma2(args);
    }
    if crate::boot::is_drama3_pack(&args.dir) {
        return run_drama3(args);
    }
    if crate::boot::is_qwen3_tts_pack(&args.dir) {
        return run_qwen3_tts(args);
    }
    if crate::boot::is_kokoro_pack(&args.dir) {
        return run_kokoro(args);
    }
    if crate::boot::is_qwen4_pack(&args.dir) {
        return run_qwen4(args);
    }
    if exl3_format::is_exlr8_dir(&args.dir) {
        return run_exl3(args);
    }
    let pack = match Pack::open(&args.dir) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("hivengine admit: {e}");
            return ExitCode::from(2);
        }
    };
    let raw_cfg = match read_raw_quantization_config(&args.dir) {
        Ok(c) => Some(c),
        // Headers-only on a directory without a quantization_config: storage-only admission,
        // which refuses every v3-only tensor class (the version gate).
        Err(HrnaxFormatError::MissingQuantizationConfig { .. }) if args.headers_only => None,
        Err(HrnaxFormatError::Io { ref source, .. })
            if args.headers_only && source.kind() == std::io::ErrorKind::NotFound =>
        {
            None
        }
        Err(e) => {
            eprintln!("hivengine admit: {e}");
            return ExitCode::from(2);
        }
    };
    let policy = if args.headers_only {
        AdmitPolicy::headers_only()
    } else {
        AdmitPolicy::v1()
    };
    let adm = admit_with_config(&pack, raw_cfg.as_ref(), &policy);
    let has_config = raw_cfg.is_some();
    let protocol = raw_cfg.as_ref().and_then(|c| c.protocol.as_ref());
    let out = if args.json {
        let mut s = serde_json::to_string(&report_json(args, &pack, &adm, has_config, protocol))
            .expect("JSON");
        s.push('\n');
        s
    } else {
        report_text(args, &pack, &adm, has_config, protocol)
    };
    // A closed pipe (`| head`) is not an error worth a panic.
    let _ = std::io::stdout().lock().write_all(out.as_bytes());
    if adm.ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn report_text(
    args: &AdmitArgs,
    pack: &Pack,
    adm: &Admission,
    has_config: bool,
    protocol: Option<&hrnax_format::ProtocolProvenance>,
) -> String {
    let s = &adm.summary;
    let mut o = String::new();
    let pad = " ".repeat(9);
    let _ = writeln!(o, "pack     {}", args.dir.display());
    let _ = writeln!(o, "mode     {}", mode_line(args.headers_only, has_config));
    if let Some(p) = protocol {
        let _ = writeln!(o, "protocol {}", p.short_label());
    }
    let _ = writeln!(o, "shards   {}   tensors {}", s.shards, s.tensors);
    if pack.index_files().is_empty() {
        let _ = writeln!(o, "index    none");
    }
    for (i, f) in pack.index_files().iter().enumerate() {
        let lead = if i == 0 { "index    " } else { pad.as_str() };
        let _ = writeln!(o, "{lead}{} {} names", f.file_name, f.names);
    }
    for f in pack.skipped() {
        let _ = writeln!(
            o,
            "skipped  {} {} tensors ({})",
            f.file_name, f.tensors, f.reason
        );
    }
    let _ = writeln!(
        o,
        "hrnax    {} dense   {} expert banks (T4 {}, T8 {})   T8 {} GiB + T4 {} GiB + scale {} GiB + su {} GiB",
        s.dense_groups,
        s.expert_banks,
        s.t4_expert_banks,
        s.t8_expert_banks,
        gib(s.t8_weight_bytes),
        gib(s.t4_weight_bytes),
        gib(s.scale_bytes),
        gib(s.su_bytes),
    );
    if let Some(z) = &adm.zipf_head {
        let z_bytes = pack.entry(z.w_t8).len()
            + pack.entry(z.s_t8).len()
            + pack.entry(z.w_t4).len()
            + pack.entry(z.s_t4).len()
            + pack.entry(z.su).len()
            + pack.entry(z.vocab_perm).len();
        let _ = writeln!(
            o,
            "zipf     {} (T8 {}, T4 {}, vocab {})   {} GiB",
            z.base,
            z.t8_rows,
            z.t4_rows,
            z.vocab_size,
            gib(z_bytes),
        );
    }
    if s.nvfp4_expert_banks + s.mxfp8_expert_banks > 0 {
        let _ = writeln!(
            o,
            "native   {} expert banks (NVFP4 {}, MXFP8 {})   codes {} GiB + block scales {} GiB + amax/denom {} B   MXFP8 wide rows {}",
            s.nvfp4_expert_banks + s.mxfp8_expert_banks,
            s.nvfp4_expert_banks,
            s.mxfp8_expert_banks,
            gib(s.native_code_bytes),
            gib(s.native_scale_bytes),
            s.native_global_bytes,
            s.mxfp8_wide_rows,
        );
    }
    if s.dense_bf16_groups > 0 {
        let _ = writeln!(
            o,
            "bf16     {} dense   {} GiB (in plain)",
            s.dense_bf16_groups,
            gib(s.dense_bf16_bytes)
        );
    }
    let _ = writeln!(
        o,
        "plain    {} tensors   {} GiB",
        s.plain_tensors,
        gib(s.plain_bytes)
    );
    if !s.plain.is_empty() {
        let ds: Vec<String> = s
            .plain
            .iter()
            .map(|(k, v)| format!("{k} {}", v.count))
            .collect();
        let _ = writeln!(o, "{pad}{}", ds.join("   "));
    }
    if let Some(err) = &adm.config_error {
        let _ = writeln!(o, "config   refused ({err})");
    }
    for err in &adm.layout_errors {
        let _ = writeln!(o, "layout   {err}");
    }
    let _ = writeln!(o, "unknown  {}", s.unknown);
    for tv in adm.tensors.iter().filter(|t| t.verdict == Verdict::Unknown) {
        let e = pack.entry(tv.id);
        let _ = writeln!(o, "unknown {} {}", e.name, e.dtype_raw);
    }
    let _ = writeln!(o, "refused  {}", s.refused_tensors);
    for tv in &adm.tensors {
        if let Verdict::Refused(code) = tv.verdict {
            let e = pack.entry(tv.id);
            let _ = writeln!(
                o,
                "refused {code} {} {} {}",
                e.name,
                e.dtype_raw,
                shape_str(&e.shape)
            );
        }
    }
    if args.classes {
        classes_text(pack, adm, &mut o);
    }
    if args.names {
        for tv in &adm.tensors {
            let e = pack.entry(tv.id);
            let verdict = match tv.verdict {
                Verdict::Refused(code) => format!("refused:{code}"),
                v => v.name().to_string(),
            };
            let _ = writeln!(
                o,
                "{verdict} {} {} {} {}",
                tv.class,
                e.dtype_raw,
                shape_str(&e.shape),
                e.name
            );
        }
    }
    let _ = writeln!(o, "{}", if adm.ok() { "ADMITTED" } else { "REFUSED" });
    o
}

type DenseClass = (BTreeMap<(u32, u32), u64>, BTreeMap<Tier, u64>);
type BankClass = (BTreeMap<(u32, u32, u32), u64>, BTreeMap<Tier, u64>);
type NativeClass = BTreeMap<(NativeFormat, u32, u32, u32), u64>;

/// Dense linear, expert bank, and plain tensor patterns collapsed across numeric layer segments.
fn classes_text(pack: &Pack, adm: &Admission, o: &mut String) {
    let mut dense: BTreeMap<String, DenseClass> = BTreeMap::new();
    for g in &adm.dense_groups {
        let e = dense.entry(pattern(&g.base)).or_default();
        *e.0.entry((g.in_features, g.out_features)).or_default() += 1;
        *e.1.entry(g.tier).or_default() += 1;
    }
    let mut banks: BTreeMap<String, BankClass> = BTreeMap::new();
    for b in &adm.expert_banks {
        let e = banks.entry(pattern(&b.prefix)).or_default();
        *e.0.entry((b.experts, b.hidden, b.inter)).or_default() += 1;
        *e.1.entry(b.tier).or_default() += 1;
    }
    let mut plain: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    for tv in &adm.tensors {
        if let TensorClass::Plain(d) = tv.class {
            let e = pack.entry(tv.id);
            *plain
                .entry(pattern(&e.name))
                .or_default()
                .entry(d.name().to_string())
                .or_default() += 1;
        }
    }
    let pad = " ".repeat(9);
    let _ = writeln!(o, "classes  dense ({} patterns)", dense.len());
    for (p, (geo, tiers)) in &dense {
        let g: Vec<String> = geo
            .iter()
            .map(|((i, x), c)| format!("{i}->{x} ({c})"))
            .collect();
        let t: Vec<String> = tiers
            .iter()
            .map(|(tier, c)| format!("{tier} {c}"))
            .collect();
        let _ = writeln!(o, "{pad}{p}   {}   {}", g.join(", "), t.join("   "));
    }
    let _ = writeln!(o, "{pad}experts ({} patterns)", banks.len());
    for (p, (geo, tiers)) in &banks {
        let g: Vec<String> = geo
            .iter()
            .map(|((e, h, i), c)| format!("{e}x({h}->{i}) ({c})"))
            .collect();
        let t: Vec<String> = tiers
            .iter()
            .map(|(tier, c)| format!("{tier} {c}"))
            .collect();
        let _ = writeln!(o, "{pad}{p}   {}   {}", g.join(", "), t.join("   "));
    }
    let mut native: BTreeMap<String, NativeClass> = BTreeMap::new();
    for b in &adm.native_banks {
        *native
            .entry(pattern(&b.prefix))
            .or_default()
            .entry((b.format, b.experts, b.hidden, b.inter))
            .or_default() += 1;
    }
    let _ = writeln!(o, "{pad}native experts ({} patterns)", native.len());
    for (p, geo) in &native {
        let g: Vec<String> = geo
            .iter()
            .map(|((f, e, h, i), c)| format!("{f} {e}x({h}->{i}) ({c})"))
            .collect();
        let _ = writeln!(o, "{pad}{p}   {}", g.join(", "));
    }
    let _ = writeln!(o, "{pad}plain ({} patterns)", plain.len());
    for (p, ds) in &plain {
        let d: Vec<String> = ds.iter().map(|(k, c)| format!("{k} {c}")).collect();
        let _ = writeln!(o, "{pad}{p}   {}", d.join("   "));
    }
}

fn report_json(
    args: &AdmitArgs,
    pack: &Pack,
    adm: &Admission,
    has_config: bool,
    protocol: Option<&hrnax_format::ProtocolProvenance>,
) -> Value {
    let shards: Vec<Value> = pack
        .shards()
        .iter()
        .map(|s| {
            json!({"file": s.file_name(), "file_len": s.file_len(), "header_len": s.header_len(),
                   "tensors": s.tensors().len()})
        })
        .collect();
    let index: Vec<Value> = pack
        .index_files()
        .iter()
        .map(|f| json!({"file": f.file_name, "names": f.names}))
        .collect();
    let skipped: Vec<Value> = pack
        .skipped()
        .iter()
        .map(|f| {
            json!({"file": f.file_name, "file_len": f.file_len, "tensors": f.tensors, "reason": f.reason})
        })
        .collect();
    let dense_groups: Vec<Value> = adm
        .dense_groups
        .iter()
        .map(|g| {
            json!({"base": g.base, "tier": g.tier.name(), "in_features": g.in_features,
                   "out_features": g.out_features, "shared_su": g.shared_su,
                   "w": pack.entry(g.w).name, "s": pack.entry(g.s).name,
                   "su": pack.entry(g.su).name})
        })
        .collect();
    let expert_banks: Vec<Value> = adm
        .expert_banks
        .iter()
        .map(|b| {
            json!({"prefix": b.prefix, "tier": b.tier.name(), "experts": b.experts,
                   "hidden": b.hidden, "inter": b.inter,
                   "gate_up_w": pack.entry(b.gate_up_w).name,
                   "gate_up_s": pack.entry(b.gate_up_s).name,
                   "gate_up_su": pack.entry(b.gate_up_su).name,
                   "down_w": pack.entry(b.down_w).name,
                   "down_s": pack.entry(b.down_s).name,
                   "down_su": pack.entry(b.down_su).name})
        })
        .collect();
    let native_banks: Vec<Value> = adm
        .native_banks
        .iter()
        .map(|b| {
            let name = |id: Option<hrnax_format::TensorId>| id.map(|i| pack.entry(i).name.clone());
            json!({"prefix": b.prefix, "format": b.format.name(), "experts": b.experts,
                   "hidden": b.hidden, "inter": b.inter, "values_checked": b.values_checked,
                   "w13": pack.entry(b.w13).name, "w13_scale": pack.entry(b.w13_scale).name,
                   "w13_amax": name(b.w13_amax), "w13_denom": name(b.w13_denom),
                   "w2": pack.entry(b.w2).name, "w2_scale": pack.entry(b.w2_scale).name,
                   "w2_amax": name(b.w2_amax), "w2_denom": name(b.w2_denom),
                   "w13_wide_rows": b.w13_wide_rows.count(),
                   "w2_wide_rows": b.w2_wide_rows.count()})
        })
        .collect();
    let dense_bf16: Vec<Value> = adm
        .dense_bf16
        .iter()
        .map(|g| {
            json!({"base": g.base, "in_features": g.in_features,
                   "out_features": g.out_features, "w": pack.entry(g.w).name})
        })
        .collect();
    let zipf_head: Value = match &adm.zipf_head {
        Some(z) => json!({
            "base": z.base,
            "in_features": z.in_features,
            "vocab_size": z.vocab_size,
            "t8_rows": z.t8_rows,
            "t4_rows": z.t4_rows,
            "w_t8": pack.entry(z.w_t8).name,
            "s_t8": pack.entry(z.s_t8).name,
            "w_t4": pack.entry(z.w_t4).name,
            "s_t4": pack.entry(z.s_t4).name,
            "su": pack.entry(z.su).name,
            "vocab_perm": pack.entry(z.vocab_perm).name,
        }),
        None => Value::Null,
    };
    let tensors: Vec<Value> = adm
        .tensors
        .iter()
        .map(|tv| {
            let e = pack.entry(tv.id);
            let code = match tv.verdict {
                Verdict::Refused(c) => Value::from(c.name()),
                _ => Value::Null,
            };
            json!({"name": e.name, "shard": pack.shard_of(tv.id).file_name(), "dtype": e.dtype_raw,
                   "shape": e.shape, "class": tv.class.name(), "verdict": tv.verdict.name(),
                   "refusal": code, "detail": tv.detail})
        })
        .collect();
    json!({
        "pack": args.dir.display().to_string(),
        "mode": if args.headers_only { "headers-only" } else { "full" },
        "config_read": has_config,
        "protocol": protocol,
        "ok": adm.ok(),
        "config_error": adm.config_error,
        "layout_errors": adm.layout_errors,
        "shards": shards,
        "index": index,
        "skipped": skipped,
        "summary": serde_json::to_value(&adm.summary).expect("summary"),
        "dense_groups": dense_groups,
        "expert_banks": expert_banks,
        "native_banks": native_banks,
        "dense_bf16": dense_bf16,
        "zipf_head": zipf_head,
        "tensors": tensors,
    })
}

fn run_embedding_gemma2(args: &AdmitArgs) -> ExitCode {
    use model_embeddinggemma2::{AdmitOptions, Eg2Error, admit_dir};

    let options = AdmitOptions::text_only();
    match admit_dir(&args.dir, options) {
        Ok(report) => {
            let out = if args.json {
                let mut s = serde_json::to_string(&eg2_report_json(args, &report)).expect("JSON");
                s.push('\n');
                s
            } else {
                eg2_report_text(args, &report)
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::SUCCESS
        }
        Err(Eg2Error::Admit(reason) | Eg2Error::Config(reason)) => {
            let out = if args.json {
                let v = json!({
                    "pack": args.dir.display().to_string(),
                    "model_type": crate::boot::EMBEDDING_GEMMA2_MODEL_TYPE,
                    "ok": false,
                    "status": "REFUSED",
                    "disable_vision": options.disable_vision,
                    "disable_audio": options.disable_audio,
                    "error": reason,
                });
                let mut s = serde_json::to_string(&v).expect("JSON");
                s.push('\n');
                s
            } else {
                let mut o = String::new();
                let _ = writeln!(o, "pack     {}", args.dir.display());
                let _ = writeln!(o, "arch     {}", crate::boot::EMBEDDING_GEMMA2_MODEL_TYPE);
                let _ = writeln!(
                    o,
                    "skip     vision={}   audio={}",
                    options.disable_vision, options.disable_audio
                );
                let _ = writeln!(o, "error    {reason}");
                let _ = writeln!(o, "REFUSED");
                o
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("hivengine admit: {e}");
            ExitCode::from(2)
        }
    }
}

fn eg2_quant_label(report: &model_embeddinggemma2::AdmitReport) -> String {
    use model_embeddinggemma2::WeightFormat;
    match (report.weight_format, report.config.quantization.as_ref()) {
        (WeightFormat::Q8G64, Some(q)) => format!(
            "q8_g64 (bits={}, group_size={}, mode={})",
            q.bits, q.group_size, q.mode
        ),
        (WeightFormat::Q8G64, None) => "q8_g64".to_owned(),
        (WeightFormat::Bf16, _) => "bf16 (unquantized)".to_owned(),
    }
}

fn eg2_report_text(args: &AdmitArgs, report: &model_embeddinggemma2::AdmitReport) -> String {
    const MIB: f64 = (1u64 << 20) as f64;
    let mut o = String::new();
    let _ = writeln!(o, "pack     {}", args.dir.display());
    let _ = writeln!(o, "arch     {}", crate::boot::EMBEDDING_GEMMA2_MODEL_TYPE);
    let _ = writeln!(
        o,
        "mode     headers-only (safetensors headers + config.json)"
    );
    let _ = writeln!(o, "quant    {}", eg2_quant_label(report));
    let _ = writeln!(
        o,
        "tensors  {}/{} admitted (text {}, vision {}, audio {})",
        report.admitted_tensors,
        report.total_tensors,
        report.text_tensors,
        report.vision_tensors,
        report.audio_tensors,
    );
    let _ = writeln!(
        o,
        "modules  {} quantized   {} dense",
        report.quantized_modules, report.dense_modules
    );
    let _ = writeln!(
        o,
        "bytes    text {} B ({:.2} MiB)   pack {} B ({:.2} MiB)",
        report.text_weight_bytes,
        report.text_weight_bytes as f64 / MIB,
        report.total_pack_bytes,
        report.total_pack_bytes as f64 / MIB,
    );
    let _ = writeln!(
        o,
        "skip     vision={}   audio={}",
        report.options.disable_vision, report.options.disable_audio
    );
    let _ = writeln!(o, "{}", report.status);
    o
}

fn eg2_report_json(args: &AdmitArgs, report: &model_embeddinggemma2::AdmitReport) -> Value {
    use model_embeddinggemma2::WeightFormat;
    let fmt = match report.weight_format {
        WeightFormat::Q8G64 => "q8_g64",
        WeightFormat::Bf16 => "bf16",
    };
    let quant = report.config.quantization.as_ref().map(|q| {
        json!({
            "bits": q.bits,
            "group_size": q.group_size,
            "mode": q.mode,
        })
    });
    json!({
        "pack": args.dir.display().to_string(),
        "model_type": crate::boot::EMBEDDING_GEMMA2_MODEL_TYPE,
        "ok": true,
        "status": report.status.to_string(),
        "weight_format": fmt,
        "quantization": quant,
        "stripped_model_prefix": report.stripped_model_prefix,
        "total_tensors": report.total_tensors,
        "admitted_tensors": report.admitted_tensors,
        "text_tensors": report.text_tensors,
        "vision_tensors": report.vision_tensors,
        "audio_tensors": report.audio_tensors,
        "quantized_modules": report.quantized_modules,
        "dense_modules": report.dense_modules,
        "text_weight_bytes": report.text_weight_bytes,
        "vision_weight_bytes": report.vision_weight_bytes,
        "audio_weight_bytes": report.audio_weight_bytes,
        "total_pack_bytes": report.total_pack_bytes,
        "disable_vision": report.options.disable_vision,
        "disable_audio": report.options.disable_audio,
        "embedding_dim": report.config.text_config.embedding_dim,
        "error": Value::Null,
    })
}

fn run_kokoro(args: &AdmitArgs) -> ExitCode {
    use tts_kokoro::{KokoroError, KokoroPrecision, admit_kokoro_dir};

    match admit_kokoro_dir(&args.dir) {
        Ok(adm) => {
            let bill_bf16 = adm.bill(KokoroPrecision::Bf16);
            let bill_f32 = adm.bill(KokoroPrecision::F32);
            let out = if args.json {
                let v = json!({
                    "pack": args.dir.display().to_string(),
                    "model_type": "kokoro",
                    "ok": true,
                    "status": "ADMITTED",
                    "tensor_count": adm.tensor_count,
                    "raw_weight_bytes": adm.raw_weight_bytes,
                    "folded_heavy_elements": adm.folded_heavy_elements,
                    "folded_f32_elements": adm.folded_f32_elements,
                    "voices_count": adm.voice_names.len(),
                    "voice_names": adm.voice_names,
                    "voice_pack_rows": adm.voice_pack_rows,
                    "voice_pack_bytes": adm.voice_pack_bytes,
                    "bill_bf16_bytes": bill_bf16.total_bytes,
                    "bill_f32_bytes": bill_f32.total_bytes,
                    "error": Value::Null,
                });
                let mut s = serde_json::to_string(&v).expect("JSON");
                s.push('\n');
                s
            } else {
                const MIB: f64 = (1u64 << 20) as f64;
                let mut o = String::new();
                let _ = writeln!(o, "pack     {}", args.dir.display());
                let _ = writeln!(o, "arch     kokoro");
                let _ = writeln!(
                    o,
                    "mode     headers-only (kokoro-v1_0.safetensors + config.json + voices)"
                );
                let _ = writeln!(o, "tensors  {} tensors", adm.tensor_count);
                let _ = writeln!(
                    o,
                    "voices   {} packs ({} rows, {:.2} MiB)",
                    adm.voice_names.len(),
                    adm.voice_pack_rows,
                    adm.voice_pack_bytes as f64 / MIB,
                );
                let _ = writeln!(
                    o,
                    "bytes    raw {} B ({:.2} MiB)   bf16 bill {} GiB   f32 bill {} GiB",
                    adm.raw_weight_bytes,
                    adm.raw_weight_bytes as f64 / MIB,
                    gib(bill_bf16.total_bytes),
                    gib(bill_f32.total_bytes),
                );
                let _ = writeln!(o, "ADMITTED");
                o
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::SUCCESS
        }
        Err(KokoroError::Admit(reason) | KokoroError::Config(reason)) => {
            let out = if args.json {
                let v = json!({
                    "pack": args.dir.display().to_string(),
                    "model_type": "kokoro",
                    "ok": false,
                    "status": "REFUSED",
                    "error": reason,
                });
                let mut s = serde_json::to_string(&v).expect("JSON");
                s.push('\n');
                s
            } else {
                let mut o = String::new();
                let _ = writeln!(o, "pack     {}", args.dir.display());
                let _ = writeln!(o, "arch     kokoro");
                let _ = writeln!(o, "error    {reason}");
                let _ = writeln!(o, "REFUSED");
                o
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("hivengine admit: {e}");
            ExitCode::from(2)
        }
    }
}

fn run_drama3(args: &AdmitArgs) -> ExitCode {
    use tts_drama3::{Drama3Error, admit_drama3_dir};

    match admit_drama3_dir(&args.dir) {
        Ok(adm) => {
            let b = &adm.bill;
            let out = if args.json {
                let v = json!({
                    "pack": args.dir.display().to_string(),
                    "model_type": crate::boot::DRAMA3_TTS_MODEL_TYPE,
                    "ok": true,
                    "status": "ADMITTED",
                    "pack_kind": adm.pack_kind_str(),
                    "num_experts": adm.config.text_config.num_experts,
                    "num_experts_per_tok": adm.config.text_config.num_experts_per_tok,
                    "exl3_avg_k_bpw": adm.exl3_avg_k_bpw,
                    "compact_tier": adm.is_compact_tier(),
                    "shards": adm.model_shards.len(),
                    "tensors": adm.tensor_map.len(),
                    "backbone_dense_bytes": b.backbone_dense_bytes,
                    "routed_experts_bytes": b.routed_experts_bytes,
                    "tower_bytes": b.tower_bytes,
                    "dac_decoder_bytes": b.dac_decoder_bytes,
                    "runtime_state_bytes": b.runtime_state_bytes,
                    "live_gpu_bytes": b.live_gpu_bytes(),
                    "host_mmap_embed_bytes": b.host_mmap_embed_bytes,
                    "lazy_dac_encoder_bytes": b.lazy_dac_encoder_bytes,
                    "error": Value::Null,
                });
                let mut s = serde_json::to_string(&v).expect("JSON");
                s.push('\n');
                s
            } else {
                let mut o = String::new();
                let _ = writeln!(o, "pack     {}", args.dir.display());
                let _ = writeln!(o, "arch     {}", crate::boot::DRAMA3_TTS_MODEL_TYPE);
                let _ = writeln!(
                    o,
                    "mode     headers-only (model shards + codec.safetensors + config.json)"
                );
                let k_str = adm
                    .exl3_avg_k_bpw
                    .map(|k| format!(" (avg K={k:.2} bpw)"))
                    .unwrap_or_default();
                let _ = writeln!(
                    o,
                    "format   {}{}   experts {}/{}   shards {}   tensors {}",
                    adm.pack_kind_str(),
                    k_str,
                    adm.config.text_config.num_experts_per_tok,
                    adm.config.text_config.num_experts,
                    adm.model_shards.len(),
                    adm.tensor_map.len(),
                );
                let _ = writeln!(
                    o,
                    "bill     dense {} GiB + experts {} GiB + tower {} GiB + dac {} GiB + state {} GiB = {} GiB ({:.2} GB live)",
                    gib(b.backbone_dense_bytes),
                    gib(b.routed_experts_bytes),
                    gib(b.tower_bytes),
                    gib(b.dac_decoder_bytes),
                    gib(b.runtime_state_bytes),
                    gib(b.live_gpu_bytes()),
                    b.live_gpu_gb(),
                );
                let _ = writeln!(
                    o,
                    "host     embed_mmap {} GiB   lazy_dac_encoder {} GiB",
                    gib(b.host_mmap_embed_bytes),
                    gib(b.lazy_dac_encoder_bytes),
                );
                let _ = writeln!(o, "ADMITTED");
                o
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::SUCCESS
        }
        Err(Drama3Error::Admit(reason) | Drama3Error::Config(reason)) => {
            let out = if args.json {
                let v = json!({
                    "pack": args.dir.display().to_string(),
                    "model_type": crate::boot::DRAMA3_TTS_MODEL_TYPE,
                    "ok": false,
                    "status": "REFUSED",
                    "error": reason,
                });
                let mut s = serde_json::to_string(&v).expect("JSON");
                s.push('\n');
                s
            } else {
                let mut o = String::new();
                let _ = writeln!(o, "pack     {}", args.dir.display());
                let _ = writeln!(o, "arch     {}", crate::boot::DRAMA3_TTS_MODEL_TYPE);
                let _ = writeln!(o, "error    {reason}");
                let _ = writeln!(o, "REFUSED");
                o
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("hivengine admit: {e}");
            ExitCode::from(2)
        }
    }
}

fn run_qwen3_tts(args: &AdmitArgs) -> ExitCode {
    use tts_qwen3::{Qwen3TtsError, VocoderPrecision, admit_qwen3_tts_dir};

    match admit_qwen3_tts_dir(&args.dir) {
        Ok(adm) => {
            let bill_f32 = adm.bill(VocoderPrecision::F32);
            let bill_bf16 = adm.bill(VocoderPrecision::Bf16);
            let speakers: Vec<&str> = adm
                .config
                .talker_config
                .spk_id
                .keys()
                .map(String::as_str)
                .collect();
            let out = if args.json {
                let v = json!({
                    "pack": args.dir.display().to_string(),
                    "model_type": crate::boot::QWEN3_TTS_MODEL_TYPE,
                    "ok": true,
                    "status": "ADMITTED",
                    "tts_model_size": adm.config.tts_model_size,
                    "main_tensor_count": adm.main_tensor_count,
                    "quantized_linear_count": adm.quantized_linear_count,
                    "decoder_tensor_count": adm.decoder_tensor_count,
                    "skipped_encoder_tensor_count": adm.skipped_encoder_tensor_count,
                    "speakers_count": speakers.len(),
                    "speakers": speakers,
                    "text_embedding_mmap_bytes": adm.text_embedding_mmap_bytes,
                    "bill_f32_metal_bytes": bill_f32.total_metal_bytes,
                    "bill_bf16_metal_bytes": bill_bf16.total_metal_bytes,
                    "error": Value::Null,
                });
                let mut s = serde_json::to_string(&v).expect("JSON");
                s.push('\n');
                s
            } else {
                const MIB: f64 = (1u64 << 20) as f64;
                let mut o = String::new();
                let _ = writeln!(o, "pack     {}", args.dir.display());
                let _ = writeln!(o, "arch     {}", crate::boot::QWEN3_TTS_MODEL_TYPE);
                let _ = writeln!(
                    o,
                    "mode     headers-only (model.safetensors + speech_tokenizer/model.safetensors decoder-only)"
                );
                let _ = writeln!(
                    o,
                    "tensors  main {} ({} Q8G64)   decoder {} (skipped {} encoder)",
                    adm.main_tensor_count,
                    adm.quantized_linear_count,
                    adm.decoder_tensor_count,
                    adm.skipped_encoder_tensor_count,
                );
                let _ = writeln!(o, "speakers {} ({})", speakers.len(), speakers.join(", "),);
                let _ = writeln!(
                    o,
                    "bytes    text_mmap {:.2} MiB   f32 bill {} GiB   bf16 bill {} GiB",
                    adm.text_embedding_mmap_bytes as f64 / MIB,
                    gib(bill_f32.total_metal_bytes),
                    gib(bill_bf16.total_metal_bytes),
                );
                let _ = writeln!(o, "ADMITTED");
                o
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::SUCCESS
        }
        Err(Qwen3TtsError::Admission(reason) | Qwen3TtsError::Config(reason)) => {
            let out = if args.json {
                let v = json!({
                    "pack": args.dir.display().to_string(),
                    "model_type": crate::boot::QWEN3_TTS_MODEL_TYPE,
                    "ok": false,
                    "status": "REFUSED",
                    "error": reason,
                });
                let mut s = serde_json::to_string(&v).expect("JSON");
                s.push('\n');
                s
            } else {
                let mut o = String::new();
                let _ = writeln!(o, "pack     {}", args.dir.display());
                let _ = writeln!(o, "arch     {}", crate::boot::QWEN3_TTS_MODEL_TYPE);
                let _ = writeln!(o, "error    {reason}");
                let _ = writeln!(o, "REFUSED");
                o
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("hivengine admit: {e}");
            ExitCode::from(2)
        }
    }
}

fn run_qwen4(args: &AdmitArgs) -> ExitCode {
    use model_qwen4::{
        AdmissionReport, AdmitOpts, Dialect, ExpertLayout, PleFormat, PleSource, PleTableLayout,
        Qwen4Error, WeightFormat, admit_dir,
    };

    fn dialect_str(d: Dialect) -> &'static str {
        match d {
            Dialect::OfficialHf => "official_hf",
            Dialect::MlxLm => "mlx_lm",
            Dialect::MlxVlm => "mlx_vlm",
        }
    }

    fn t4_codec_name(r: &AdmissionReport) -> Option<&'static str> {
        r.config
            .hrnax_config()
            .ok()
            .flatten()
            .map(|hc| hc.t4_codec.name())
    }

    fn t3_codec_name(r: &AdmissionReport) -> Option<&'static str> {
        r.config
            .hrnax_config()
            .ok()
            .flatten()
            .and_then(|hc| hc.t3_codec.map(|c| c.name()))
    }

    fn expert_layout_str(
        e: ExpertLayout,
        t4_codec: Option<&'static str>,
        t3_codec: Option<&'static str>,
    ) -> String {
        match e {
            ExpertLayout::FusedGateUp => "fused_gate_up".to_owned(),
            ExpertLayout::SplitSwitchMlp => "split_switch_mlp".to_owned(),
            ExpertLayout::HrnaxSplit => match t3_codec {
                Some(c3) => format!("hrnax_split_t8_t6_{}_{c3}", t4_codec.unwrap_or("t4")),
                None => format!("hrnax_split_t8_t6_{}", t4_codec.unwrap_or("t4")),
            },
            ExpertLayout::Exl3PerExpert => "exl3_per_expert".to_owned(),
        }
    }

    fn weight_format_label(
        wf: WeightFormat,
        t4_codec: Option<&'static str>,
        t3_codec: Option<&'static str>,
    ) -> String {
        match wf {
            WeightFormat::Bf16 => "bf16".to_owned(),
            WeightFormat::MlxAffine { bits, group_size } => {
                format!("mlx_affine (bits={bits}, group_size={group_size})")
            }
            WeightFormat::Mixed => "mixed".to_owned(),
            WeightFormat::HrnaxV6 => match (t4_codec, t3_codec) {
                (Some(c4), Some(c3)) => format!("hrnax-v6 (t4_codec={c4}, t3_codec={c3})"),
                (Some(c4), None) => format!("hrnax-v6 (t4_codec={c4})"),
                _ => "hrnax-v6".to_owned(),
            },
            WeightFormat::Exl3 => "exl3".to_owned(),
        }
    }

    fn ple_format_label(pf: PleFormat) -> String {
        match pf {
            PleFormat::Bf16 => "bf16".to_owned(),
            PleFormat::Q8 => "q8".to_owned(),
            PleFormat::LossyQ4 => "lossy_q4".to_owned(),
            PleFormat::LossyOther { bits } => format!("lossy_q{bits}"),
            PleFormat::None => "none".to_owned(),
        }
    }

    fn ple_source_label(ps: &PleSource) -> String {
        match ps {
            PleSource::Bundled => "bundled".to_owned(),
            PleSource::ExternalFile(p) => format!("external_file:{}", p.display()),
            PleSource::ExternalDir(p) => format!("external_dir:{}", p.display()),
            PleSource::None => "none".to_owned(),
        }
    }

    fn ple_layout_label(pl: PleTableLayout) -> String {
        match pl {
            PleTableLayout::Sharded { num_shards } => format!("sharded({num_shards})"),
            PleTableLayout::PerHead { num_heads } => format!("per_head({num_heads})"),
            PleTableLayout::Consolidated => "consolidated".to_owned(),
            PleTableLayout::None => "none".to_owned(),
        }
    }

    fn qwen4_protocol(r: &AdmissionReport) -> Option<hrnax_format::ProtocolProvenance> {
        r.config
            .hrnax_config()
            .ok()
            .flatten()
            .and_then(|hc| hc.protocol)
    }

    fn qwen4_report_text(args: &AdmitArgs, r: &AdmissionReport) -> String {
        let t4_codec = t4_codec_name(r);
        let t3_codec = t3_codec_name(r);
        let protocol = qwen4_protocol(r);
        let mut o = String::new();
        let _ = writeln!(o, "pack     {}", args.dir.display());
        let _ = writeln!(o, "arch     {}", r.config.model_type);
        if let Some(p) = &protocol {
            let _ = writeln!(o, "protocol {}", p.short_label());
        }
        let _ = writeln!(
            o,
            "dialect  {}   experts {}",
            dialect_str(r.dialect),
            expert_layout_str(r.expert_layout, t4_codec, t3_codec)
        );
        let _ = writeln!(
            o,
            "weights  {}",
            weight_format_label(r.weight_format, t4_codec, t3_codec)
        );
        if let Some(codec) = t4_codec {
            let _ = writeln!(o, "t4_codec {codec}");
        }
        if let Some(codec3) = t3_codec {
            let _ = writeln!(o, "t3_codec {codec3}");
        }
        let _ = writeln!(
            o,
            "ple      format={}   source={}   layout={}",
            ple_format_label(r.ple_format),
            ple_source_label(&r.ple_source),
            ple_layout_label(r.ple_layout)
        );
        let _ = writeln!(
            o,
            "tensors  total {}   core {}   ple {}   vision {}   mtp {}",
            r.total_tensors, r.core_tensors, r.ple_tensors, r.vision_tensors, r.mtp_tensors
        );
        let _ = writeln!(
            o,
            "bytes    core {} GiB   ple {} GiB   vision {} GiB   mtp {} GiB   pack {} GiB",
            gib(r.core_bytes),
            gib(r.ple_bytes),
            gib(r.vision_bytes),
            gib(r.mtp_bytes),
            gib(r.total_pack_bytes),
        );
        let _ = writeln!(o, "ADMITTED");
        o
    }

    fn qwen4_report_json(args: &AdmitArgs, r: &AdmissionReport) -> Value {
        let t4_codec = t4_codec_name(r);
        let t3_codec = t3_codec_name(r);
        let protocol = qwen4_protocol(r);
        json!({
            "pack": args.dir.display().to_string(),
            "model_type": r.config.model_type,
            "protocol": protocol,
            "ok": true,
            "status": "ADMITTED",
            "dialect": dialect_str(r.dialect),
            "expert_layout": expert_layout_str(r.expert_layout, t4_codec, t3_codec),
            "weight_format": weight_format_label(r.weight_format, t4_codec, t3_codec),
            "t4_codec": t4_codec,
            "t3_codec": t3_codec,
            "ple_format": ple_format_label(r.ple_format),
            "ple_source": ple_source_label(&r.ple_source),
            "ple_layout": ple_layout_label(r.ple_layout),
            "total_tensors": r.total_tensors,
            "core_tensors": r.core_tensors,
            "ple_tensors": r.ple_tensors,
            "vision_tensors": r.vision_tensors,
            "mtp_tensors": r.mtp_tensors,
            "core_bytes": r.core_bytes,
            "ple_bytes": r.ple_bytes,
            "vision_bytes": r.vision_bytes,
            "mtp_bytes": r.mtp_bytes,
            "total_pack_bytes": r.total_pack_bytes,
            "has_stored_ple_hash_buffers": r.has_stored_ple_hash_buffers,
            "allow_lossy_ple": args.allow_lossy_ple,
            "ple_path": args.ple_path.as_ref().map(|p| p.display().to_string()),
            "error": Value::Null,
        })
    }

    let opts = AdmitOpts {
        ple_path: args.ple_path.clone(),
        allow_lossy_ple: args.allow_lossy_ple,
        disable_vision: true,
        disable_mtp: true,
    };

    match admit_dir(&args.dir, &opts) {
        Ok(report) => {
            let out = if args.json {
                let mut s = serde_json::to_string(&qwen4_report_json(args, &report)).expect("JSON");
                s.push('\n');
                s
            } else {
                qwen4_report_text(args, &report)
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::SUCCESS
        }
        Err(
            e @ (Qwen4Error::Admit(_) | Qwen4Error::Config(_) | Qwen4Error::LossyPleRefused { .. }),
        ) => {
            let reason = e.to_string();
            let out = if args.json {
                let v = json!({
                    "pack": args.dir.display().to_string(),
                    "model_type": crate::boot::QWEN4_MODEL_TYPE,
                    "ok": false,
                    "status": "REFUSED",
                    "allow_lossy_ple": args.allow_lossy_ple,
                    "ple_path": args.ple_path.as_ref().map(|p| p.display().to_string()),
                    "error": reason,
                });
                let mut s = serde_json::to_string(&v).expect("JSON");
                s.push('\n');
                s
            } else {
                let mut o = String::new();
                let _ = writeln!(o, "pack     {}", args.dir.display());
                let _ = writeln!(o, "arch     {}", crate::boot::QWEN4_MODEL_TYPE);
                let _ = writeln!(o, "error    {reason}");
                let _ = writeln!(o, "REFUSED");
                o
            };
            let _ = std::io::stdout().lock().write_all(out.as_bytes());
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("hivengine admit: {e}");
            ExitCode::from(2)
        }
    }
}

fn run_exl3(args: &AdmitArgs) -> ExitCode {
    let pack = match Pack::open(&args.dir) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("hivengine admit: {e}");
            return ExitCode::from(2);
        }
    };
    let policy = if args.headers_only {
        exl3_format::AdmitPolicy::v1_headers_only()
    } else {
        exl3_format::AdmitPolicy::v1()
    };
    let adm = exl3_format::admit_exl3(&pack, &policy);
    let info = exl3_format::inspect_exlr8_dir(&args.dir).ok();
    let s = &adm.summary;
    let out = if args.json {
        let v = json!({
            "pack": args.dir.display().to_string(),
            "ok": adm.ok(),
            "status": if adm.ok() { "ADMITTED" } else { "REFUSED" },
            "headers_only": args.headers_only,
            "exlr8": info.as_ref().map(|r| json!({
                "format": r.format,
                "num_layers": r.num_layers,
                "index_files": r.index_files.len(),
                "trellis_files": r.trellis_files.len(),
                "total_bytes": r.total_bytes,
            })),
            "shards": s.shards,
            "tensors": s.tensors,
            "groups": s.groups,
            "group_tensors": s.group_tensors,
            "unknown": s.unknown,
            "refused_tensors": s.refused_tensors,
            "refused_groups": s.refused_groups,
            "trellis_bytes": s.trellis_bytes,
            "side_bytes": s.side_bytes,
            "marker_bytes": s.marker_bytes,
            "bias_bytes": s.bias_bytes,
            "plain_bytes": s.plain_bytes,
        });
        let mut s = serde_json::to_string(&v).expect("JSON");
        s.push('\n');
        s
    } else {
        let mut o = String::new();
        let _ = writeln!(o, "pack     {}", args.dir.display());
        let _ = writeln!(o, "shards   {}   tensors {}", s.shards, s.tensors);
        let _ = writeln!(
            o,
            "exl3     {} groups ({} tensors)   trellis {} GiB + side {} GiB + plain {} GiB",
            s.groups,
            s.group_tensors,
            gib(s.trellis_bytes),
            gib(s.side_bytes),
            gib(s.plain_bytes),
        );
        if let Some(r) = &info {
            let _ = writeln!(
                o,
                "exlr8    format={} layers={} index_files={} trellis_files={} total={} GiB",
                r.format,
                r.num_layers,
                r.index_files.len(),
                r.trellis_files.len(),
                gib(r.total_bytes),
            );
        }
        let _ = writeln!(
            o,
            "unknown  {}   refused  {} (groups {})",
            s.unknown, s.refused_tensors, s.refused_groups
        );
        let _ = writeln!(o, "{}", if adm.ok() { "ADMITTED" } else { "REFUSED" });
        o
    };
    let _ = std::io::stdout().lock().write_all(out.as_bytes());
    if adm.ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
