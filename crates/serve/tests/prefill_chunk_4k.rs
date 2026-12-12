#![cfg(target_os = "macos")]
//! Integration tests for T5 (`n1-chunk-4k`) in `serve`:
//! 1. `preflight` CLI and `bill_of_precision_drafter_chunk` verify `--prefill-chunk 2048` vs
//!    `--prefill-chunk 4096` billing delta (`+2.0 GiB` for F16 acts, `+2.5 GiB` for F32 acts, and
//!    `"4096-row"` note).
//! 2. Invalid `--prefill-chunk 3000` is rejected with exit code 2 (`EXIT_USAGE`) on `--serve`,
//!    `preflight`, and `load`.
//! 3. `InklingCore::with_prefill_chunk(4096)` exposes `info().chunk == 4096`.

#[path = "../../model-inkling2/tests/modelkit/mod.rs"]
mod modelkit;

use std::path::Path;
use std::process::Command;

use gpu_rt::Elem;
use model_inkling2::ckpt::Policy;
use model_inkling2::toypack::write_toy_hrnax_pack;
use modelkit::{Kind, fresh_cx, tiny};
use serve::cli::DrafterDtype;
use serve::exit::EXIT_USAGE;
use serve::inkling::{PrecisionArgs, bill_of_precision_drafter_chunk, open, resolve_model_opts};
use serve::inkling_core::{CHUNK, InklingCore};
use serve::seam::Core;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hivengine"))
}

fn p(d: &Path) -> &str {
    d.to_str().unwrap()
}

#[test]
fn preflight_prefill_chunk_2048_vs_4096_billing_delta() {
    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(d.path(), 83, &[]).unwrap();

    let op = open(d.path()).unwrap();
    for (act_flag, act_cli, expected_delta, expected_4k_gib) in [
        ("f16", serve::cli::ActDtype::F16, 2u64 << 30, "4.500 GiB"),
        ("f32", serve::cli::ActDtype::F32, 5u64 << 29, "6.000 GiB"),
    ] {
        let opts = resolve_model_opts(
            &op.pack,
            PrecisionArgs {
                kv_dtype: None,
                act_dtype: Some(act_cli),
                drafter_dtype: Some(DrafterDtype::I8),
            },
        );
        let b2k = bill_of_precision_drafter_chunk(&op, 4096, 1, false, opts, true, 2048).unwrap();
        let b4k = bill_of_precision_drafter_chunk(&op, 4096, 1, false, opts, true, 4096).unwrap();
        assert_eq!(
            b4k.term("scratch.text").unwrap().bytes - b2k.term("scratch.text").unwrap().bytes,
            expected_delta
        );
        assert_eq!(b4k.total() - b2k.total(), expected_delta);
        assert!(b4k.term("scratch.text").unwrap().note.contains("4096-row"));

        let out_2k = bin()
            .args([
                "preflight",
                "--model",
                p(d.path()),
                "--ctx-size",
                "4096",
                "--max-resident-mem",
                "64GB",
                "--plan-only",
                "--act-dtype",
                act_flag,
                "--prefill-chunk",
                "2048",
            ])
            .output()
            .unwrap();
        let out_4k = bin()
            .args([
                "preflight",
                "--model",
                p(d.path()),
                "--ctx-size",
                "4096",
                "--max-resident-mem",
                "64GB",
                "--plan-only",
                "--act-dtype",
                act_flag,
                "--prefill-chunk",
                "4096",
            ])
            .output()
            .unwrap();
        assert!(
            matches!(out_2k.status.code(), Some(0) | Some(3)),
            "{}",
            String::from_utf8_lossy(&out_2k.stderr)
        );
        assert!(
            matches!(out_4k.status.code(), Some(0) | Some(3)),
            "{}",
            String::from_utf8_lossy(&out_4k.stderr)
        );
        let s2k = String::from_utf8(out_2k.stdout).unwrap();
        let s4k = String::from_utf8(out_4k.stdout).unwrap();
        assert!(s2k.contains("2,048-row"), "{s2k}");
        assert!(s4k.contains("4096-row"), "{s4k}");
        assert!(s4k.contains(expected_4k_gib), "{s4k}");
    }
}

#[test]
fn invalid_prefill_chunk_rejected_across_commands() {
    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(d.path(), 84, &[]).unwrap();

    // `--serve --prefill-chunk 3000` -> `BadValue("--prefill-chunk")`, exit 2 (`EXIT_USAGE`).
    let serve_out = bin()
        .args([
            "--serve",
            "--model",
            p(d.path()),
            "--port",
            "18650",
            "--prefill-chunk",
            "3000",
        ])
        .output()
        .unwrap();
    assert_eq!(serve_out.status.code(), Some(i32::from(EXIT_USAGE)));
    let serve_err = String::from_utf8_lossy(&serve_out.stderr);
    assert!(
        serve_err.contains("bad value for --prefill-chunk"),
        "{serve_err}"
    );

    // `preflight --prefill-chunk 3000` -> clap usage error, exit 2.
    let pf_out = bin()
        .args([
            "preflight",
            "--model",
            p(d.path()),
            "--prefill-chunk",
            "3000",
        ])
        .output()
        .unwrap();
    assert_eq!(pf_out.status.code(), Some(i32::from(EXIT_USAGE)));

    // `load --prefill-chunk 3000` -> clap usage error, exit 2.
    let ld_out = bin()
        .args(["load", "--model", p(d.path()), "--prefill-chunk", "3000"])
        .output()
        .unwrap();
    assert_eq!(ld_out.status.code(), Some(i32::from(EXIT_USAGE)));
}

#[test]
fn inkling_core_exposes_prefill_chunk_4096() {
    let t = tiny(Kind::Plain);
    let m_default = t.model(fresh_cx(), Elem::BF16);
    let v = t.cfg.unpadded_vocab as u32;
    let core_default =
        InklingCore::with_policy(m_default, 96, 1, v, vec![v - 1], Policy::default()).unwrap();
    assert_eq!(core_default.info().chunk, CHUNK);

    let m_4k = t.model(fresh_cx(), Elem::BF16);
    let core_4k = InklingCore::with_policy(m_4k, 96, 1, v, vec![v - 1], Policy::default())
        .unwrap()
        .with_prefill_chunk(4096);
    assert_eq!(core_4k.info().chunk, 4096);
}

#[test]
fn load_and_generate_bill_4k_when_requested() {
    let d = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(d.path(), 85, &[]).unwrap();

    // `load --prefill-chunk 4096 --act-dtype f16` bills 4.500 GiB (`4096-row`) and loads cleanly.
    let ld = bin()
        .args([
            "load",
            "--model",
            p(d.path()),
            "--ctx-size",
            "512",
            "--max-resident-mem",
            "16GB",
            "--act-dtype",
            "f16",
            "--prefill-chunk",
            "4096",
        ])
        .output()
        .unwrap();
    let ld_err = String::from_utf8_lossy(&ld.stderr);
    assert_eq!(ld.status.code(), Some(0), "{ld_err}");
    assert!(ld_err.contains("4096-row"), "{ld_err}");
    assert!(ld_err.contains("4.500 GiB"), "{ld_err}");

    // `generate --chunk 4096` bills 4096-row scratch (`4.500 GiB` for `--act-dtype f16`) cleanly.
    let gn = bin()
        .args([
            "generate",
            "--model",
            p(d.path()),
            "--user",
            "Hi",
            "--greedy",
            "--max-new",
            "4",
            "--ctx-size",
            "512",
            "--max-resident-mem",
            "16GB",
            "--act-dtype",
            "f16",
            "--chunk",
            "4096",
        ])
        .output()
        .unwrap();
    let gn_err = String::from_utf8_lossy(&gn.stderr);
    assert_eq!(gn.status.code(), Some(0), "{gn_err}");
    assert!(gn_err.contains("4096-row"), "{gn_err}");
    assert!(gn_err.contains("4.500 GiB"), "{gn_err}");
}

#[test]
fn qwen4_prefill_chunk_auto_sizing_and_headroom() {
    use model_qwen4::{PleMode, Qwen4Config};
    use serve::cli::GIB;
    use serve::qwen4::{resolve_qwen4_prefill_chunk, scratch_and_safety_bytes};

    // Auto-sizing (explicit = false): 4096 on >= 64 GiB hosts, 2048 on 32 GiB or tight budget.
    assert_eq!(
        resolve_qwen4_prefill_chunk(2048, false, None, 128 * GIB, 131_072),
        4096
    );
    assert_eq!(
        resolve_qwen4_prefill_chunk(2048, false, None, 64 * GIB, 131_072),
        4096
    );
    assert_eq!(
        resolve_qwen4_prefill_chunk(2048, false, Some(32 * GIB), 128 * GIB, 131_072),
        2048
    );
    assert_eq!(
        resolve_qwen4_prefill_chunk(2048, false, None, 32 * GIB, 131_072),
        2048
    );
    // Clamped to max_ctx when ctx < resolved chunk.
    assert_eq!(
        resolve_qwen4_prefill_chunk(2048, false, None, 128 * GIB, 1024),
        1024
    );
    // Explicit values honored (including 2048 override on 128 GiB and 8192 opt-in).
    assert_eq!(
        resolve_qwen4_prefill_chunk(2048, true, None, 128 * GIB, 131_072),
        2048
    );
    assert_eq!(
        resolve_qwen4_prefill_chunk(4096, true, Some(32 * GIB), 32 * GIB, 131_072),
        4096
    );
    assert_eq!(
        resolve_qwen4_prefill_chunk(8192, true, None, 128 * GIB, 131_072),
        8192
    );

    // Scratch + safety headroom scales monotonically for full-size 35B-A3B geometry.
    let mut cfg = Qwen4Config::tiny_hrnax();
    cfg.text_config.num_hidden_layers = 40;
    cfg.text_config.hidden_size = 2048;
    let s2k = scratch_and_safety_bytes(&cfg.text_config, 131_072, PleMode::Mmap, 24 * GIB, 2048);
    let s4k = scratch_and_safety_bytes(&cfg.text_config, 131_072, PleMode::Mmap, 24 * GIB, 4096);
    let s8k = scratch_and_safety_bytes(&cfg.text_config, 131_072, PleMode::Mmap, 24 * GIB, 8192);
    assert_eq!(s2k, (1.20 * GIB as f64).round() as u64);
    assert_eq!(s4k, (1.70 * GIB as f64).round() as u64);
    assert_eq!(s8k, (3.00 * GIB as f64).round() as u64);
}
