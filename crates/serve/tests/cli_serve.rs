//! Integration tests for `--serve` CLI parser, exit codes, and `--version`.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};

use serve::cli::{
    ActDtype, ApiKey, CliError, DEFAULT_CTX_SIZE, DEFAULT_HOST, DEFAULT_MAX_BODY_MIB,
    DEFAULT_MAX_CONCURRENT, GIB, KvDtype, MAX_MAX_BODY_MIB, MIB, MIN_MAX_BODY_MIB,
    parse_serve_with_env,
};
use serve::exit::{EXIT_ERR, EXIT_NO_FIT, EXIT_OK, EXIT_PACK_REFUSED, EXIT_USAGE};

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
}

fn empty_env(_: &str) -> Option<String> {
    None
}

fn env_with<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl FnMut(&str) -> Option<String> + 'a {
    let map: HashMap<&str, &str> = pairs.iter().copied().collect();
    move |k: &str| map.get(k).map(|v| (*v).to_owned())
}

fn words(line: &str) -> Vec<String> {
    line.split_whitespace().map(str::to_owned).collect()
}

fn substitute_model_and_port(mut argv: Vec<String>, model: &str, port: &str) -> Vec<String> {
    let mut i = 0;
    while i + 1 < argv.len() {
        if argv[i] == "--model" {
            argv[i + 1] = model.to_owned();
            i += 2;
        } else if argv[i] == "--port" {
            argv[i + 1] = port.to_owned();
            i += 2;
        } else {
            i += 1;
        }
    }
    argv
}

#[test]
fn c8_plain_fixture_parses_verbatim_and_substituted() {
    let line =
        std::fs::read_to_string(repo_root().join("fixtures/contract/hivengine_argv_plain.txt"))
            .expect("read plain fixture");
    let raw = words(&line);

    let parsed = parse_serve_with_env(&raw, env_with(&[("HIVENGINE_API_KEY", "test-key-123")]))
        .expect("plain fixture must parse");
    assert_eq!(
        parsed.model,
        PathBuf::from("/state/cache/models/inkling2-mini-hrnax")
    );
    assert_eq!(parsed.served_id, "inkling2-mini-hrnax");
    assert_eq!(parsed.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(parsed.port, 18650);
    assert_eq!(parsed.api_key_env.as_deref(), Some("HIVENGINE_API_KEY"));
    assert!(parsed.api_key.as_ref().unwrap().ct_eq(b"test-key-123"));
    assert_eq!(parsed.ctx_size, DEFAULT_CTX_SIZE);
    assert_eq!(parsed.max_tokens, None);
    assert_eq!(parsed.max_concurrent, DEFAULT_MAX_CONCURRENT);
    assert_eq!(parsed.max_resident_mem_bytes, Some(32 * GIB));
    assert_eq!(parsed.max_resident_mem_gib(), Some(32));
    assert_eq!(parsed.max_body_mib, DEFAULT_MAX_BODY_MIB);
    assert_eq!(parsed.max_body_bytes(), 256 * MIB);

    // With substituted model path and port.
    let sub = substitute_model_and_port(raw, "/tmp/custom-pack-name", "18651");
    let parsed_sub = parse_serve_with_env(&sub, env_with(&[("HIVENGINE_API_KEY", "k")]))
        .expect("substituted plain fixture must parse");
    assert_eq!(parsed_sub.model, PathBuf::from("/tmp/custom-pack-name"));
    assert_eq!(parsed_sub.served_id, "custom-pack-name");
    assert_eq!(parsed_sub.port, 18651);
}

#[test]
fn c8_full_fixture_refused_at_kv_quant() {
    let line =
        std::fs::read_to_string(repo_root().join("fixtures/contract/hivengine_argv_full.txt"))
            .expect("read full fixture");
    let raw = words(&line);

    // Even with a valid env and substituted model/port, Pass 1 refuses at `--kv-quant`.
    let sub = substitute_model_and_port(raw.clone(), "/tmp/my-model", "18651");
    for argv in [&raw, &sub] {
        let err = parse_serve_with_env(argv, env_with(&[("HIVENGINE_API_KEY", "k")]))
            .expect_err("full fixture must fail on unsupported --kv-quant");
        assert_eq!(err, CliError::UnsupportedFlag("--kv-quant".to_owned()));
        assert_eq!(
            err.to_string(),
            "hivengine: --kv-quant is not supported by this build"
        );
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // Even with an unset env variable, Pass 1 still reports `--kv-quant` before Pass 2 runs.
    let err = parse_serve_with_env(&raw, empty_env).expect_err("must fail in Pass 1");
    assert_eq!(err, CliError::UnsupportedFlag("--kv-quant".to_owned()));
}

#[test]
fn every_c2_flag_accepted_or_refused_by_milestone() {
    // All supported serve flags together.
    let args = words(
        "--serve --model /packs/inkling2 --host 127.0.0.1 --port 18650 \
         --api-key-env MY_KEY --ctx-size 262144 --max-tokens 8192 \
         --max-concurrent 4 --max-resident-mem 32GB",
    );
    let parsed = parse_serve_with_env(&args, env_with(&[("MY_KEY", "secret")]))
        .expect("all serve flags must parse");
    assert_eq!(parsed.model, PathBuf::from("/packs/inkling2"));
    assert_eq!(parsed.served_id, "inkling2");
    assert_eq!(parsed.host, DEFAULT_HOST);
    assert_eq!(parsed.port, 18650);
    assert_eq!(parsed.ctx_size, 262_144);
    assert_eq!(parsed.max_tokens, Some(8192));
    assert_eq!(parsed.max_concurrent, 4);
    assert_eq!(parsed.max_resident_mem_bytes, Some(32 * GIB));

    // Later-milestone flags (E5) are refused by name with exact message and exit 2.
    let later_cases = [
        (
            "--kv-quant",
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--kv-quant",
                "8",
            ][..],
        ),
        (
            "--prefix-cache-mem",
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--prefix-cache-mem",
                "4GB",
            ],
        ),
    ];
    for (flag, argv) in later_cases {
        let err = parse_serve_with_env(argv, empty_env).expect_err("later-milestone flag");
        assert_eq!(err, CliError::UnsupportedFlag(flag.to_owned()));
        assert_eq!(
            err.to_string(),
            format!("hivengine: {flag} is not supported by this build")
        );
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // HR-NAX F6: `--prefix-cache-disk <n>GB` (1..=64) and optional `--prefix-cache-disk-dir <PATH>`.
    let plain_disk =
        parse_serve_with_env(&["--serve", "--model", "/m", "--port", "8080"], empty_env)
            .expect("default off");
    assert_eq!(plain_disk.prefix_cache_disk_bytes, None);
    assert_eq!(plain_disk.prefix_cache_disk_dir, None);

    for (spec, gib) in [("1GB", 1u64), ("16GB", 16), ("64GB", 64)] {
        let p = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--prefix-cache-disk",
                spec,
            ],
            empty_env,
        )
        .expect("valid --prefix-cache-disk");
        assert_eq!(p.prefix_cache_disk_bytes, Some(gib * GIB));
        assert_eq!(p.prefix_cache_disk_dir, None);
    }
    let with_dir = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--prefix-cache-disk",
            "8GB",
            "--prefix-cache-disk-dir",
            "/tmp/inkling-cache",
        ],
        empty_env,
    )
    .expect("disk + dir");
    assert_eq!(with_dir.prefix_cache_disk_bytes, Some(8 * GIB));
    assert_eq!(
        with_dir.prefix_cache_disk_dir,
        Some(PathBuf::from("/tmp/inkling-cache"))
    );
    for bad in ["0GB", "65GB", "16", "16gb", "GB", "-1GB", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--prefix-cache-disk",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--prefix-cache-disk".to_owned()));
    }
    let dir_without_budget = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--prefix-cache-disk-dir",
            "/tmp/inkling-cache",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(
        dir_without_budget,
        CliError::BadValue("--prefix-cache-disk-dir".to_owned())
    );
    let dup_disk = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--prefix-cache-disk",
            "8GB",
            "--prefix-cache-disk",
            "16GB",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(
        dup_disk,
        CliError::BadValue("--prefix-cache-disk".to_owned())
    );

    // EI T20 / E6: `--no-drafter` is accepted as a boolean flag; duplicate is BadValue.
    let parsed = parse_serve_with_env(
        &["--serve", "--model", "/m", "--port", "8080", "--no-drafter"],
        empty_env,
    )
    .expect("--no-drafter is accepted");
    assert!(parsed.no_drafter);
    let plain = parse_serve_with_env(&["--serve", "--model", "/m", "--port", "8080"], empty_env)
        .expect("default");
    assert!(!plain.no_drafter);
    let dup = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--no-drafter",
            "--no-drafter",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(dup, CliError::BadValue("--no-drafter".to_owned()));

    // `--reuse-decode-prefix` is ON by default in `--serve`; `--no-reuse-decode-prefix` and
    // `--strict-prefill-prefix` opt out; duplicates and conflicting combinations are BadValue.
    assert!(plain.reuse_decode_prefix);
    let parsed_rdp = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--reuse-decode-prefix",
        ],
        empty_env,
    )
    .expect("--reuse-decode-prefix is accepted");
    assert!(parsed_rdp.reuse_decode_prefix);
    let dup_rdp = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--reuse-decode-prefix",
            "--reuse-decode-prefix",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(
        dup_rdp,
        CliError::BadValue("--reuse-decode-prefix".to_owned())
    );
    for off_flag in ["--no-reuse-decode-prefix", "--strict-prefill-prefix"] {
        let parsed_off = parse_serve_with_env(
            &["--serve", "--model", "/m", "--port", "8080", off_flag],
            empty_env,
        )
        .expect("opt-out flag must parse");
        assert!(!parsed_off.reuse_decode_prefix);
        let dup_off = parse_serve_with_env(
            &[
                "--serve", "--model", "/m", "--port", "8080", off_flag, off_flag,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(dup_off, CliError::BadValue(off_flag.to_owned()));
    }
    for (first, second) in [
        ("--reuse-decode-prefix", "--no-reuse-decode-prefix"),
        ("--no-reuse-decode-prefix", "--reuse-decode-prefix"),
        ("--reuse-decode-prefix", "--strict-prefill-prefix"),
        ("--strict-prefill-prefix", "--reuse-decode-prefix"),
        ("--no-reuse-decode-prefix", "--strict-prefill-prefix"),
        ("--strict-prefill-prefix", "--no-reuse-decode-prefix"),
    ] {
        let conflict = parse_serve_with_env(
            &["--serve", "--model", "/m", "--port", "8080", first, second],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(conflict, CliError::BadValue(second.to_owned()));
        assert_eq!(conflict.exit_code(), EXIT_USAGE);
    }

    // Plan N Option A + W1-Q8: `--kv-dtype bf16|f16|f32|q8` (`fp16` alias) and `--act-dtype f16|f32` (default None).
    assert_eq!(plain.kv_dtype, None);
    assert_eq!(plain.act_dtype, None);
    for (kv_s, kv_e, act_s, act_e) in [
        ("bf16", KvDtype::Bf16, "f16", ActDtype::F16),
        ("f16", KvDtype::F16, "f32", ActDtype::F32),
        ("fp16", KvDtype::F16, "f32", ActDtype::F32),
        ("f32", KvDtype::F32, "f32", ActDtype::F32),
        ("q8", KvDtype::Q8, "f16", ActDtype::F16),
    ] {
        let p = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--kv-dtype",
                kv_s,
                "--act-dtype",
                act_s,
            ],
            empty_env,
        )
        .expect("valid dtype flags");
        assert_eq!(p.kv_dtype, Some(kv_e));
        assert_eq!(p.act_dtype, Some(act_e));
    }
    assert_eq!(KvDtype::Q8.to_elem(), gpu_rt::Elem::U8);
    assert_eq!(KvDtype::Q8.bits(), 8);
    assert_eq!(KvDtype::Q8.as_str(), "q8");
    for bad in ["q4", "int8", "32", "BF16", "F16", "Q8", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--kv-dtype",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--kv-dtype".to_owned()));
    }
    for bad in ["bf16", "fp16", "32", "F32", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--act-dtype",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--act-dtype".to_owned()));
    }
    assert_eq!(
        parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--kv-dtype",
                "bf16",
                "--kv-dtype",
                "f32",
            ],
            empty_env,
        )
        .unwrap_err(),
        CliError::BadValue("--kv-dtype".to_owned())
    );
    assert_eq!(
        parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--act-dtype",
                "f16",
                "--act-dtype",
                "f32",
            ],
            empty_env,
        )
        .unwrap_err(),
        CliError::BadValue("--act-dtype".to_owned())
    );

    // T5 / PL-3b: `--prefill-chunk 2048|4096|8192` (default 2048, strict validation).
    assert_eq!(plain.prefill_chunk, 2048);
    assert!(!plain.prefill_chunk_explicit);
    for (flag_val, expected) in [("2048", 2048u32), ("4096", 4096u32), ("8192", 8192u32)] {
        let p = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--prefill-chunk",
                flag_val,
            ],
            empty_env,
        )
        .expect("valid prefill-chunk");
        assert_eq!(p.prefill_chunk, expected);
        assert!(p.prefill_chunk_explicit);
    }
    for bad in [
        "3000", "1024", "16384", "2047", "4095", "+4096", "04096", "abc", "",
    ] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--prefill-chunk",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--prefill-chunk".to_owned()));
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }
    assert_eq!(
        parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--prefill-chunk",
                "2048",
                "--prefill-chunk",
                "4096",
            ],
            empty_env,
        )
        .unwrap_err(),
        CliError::BadValue("--prefill-chunk".to_owned())
    );
    // Two-pass order: bad `--prefill-chunk` value before unknown flag reports unknown flag in Pass 1.
    assert_eq!(
        parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--prefill-chunk",
                "3000",
                "--bogus-flag",
                "1",
            ],
            empty_env,
        )
        .unwrap_err(),
        CliError::UnknownFlag("--bogus-flag".to_owned())
    );
}

#[test]
fn two_pass_order_checks_all_names_before_any_value() {
    // Bad `--port` value before `--kv-quant` -> Pass 1 reports `--kv-quant`.
    let err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "99999",
            "--kv-quant",
            "8",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::UnsupportedFlag("--kv-quant".to_owned()));

    // Bad `--ctx-size` value before unknown flag -> Pass 1 reports unknown flag.
    let err = parse_serve_with_env(
        &["--serve", "--ctx-size", "0", "--bogus-flag", "1"],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::UnknownFlag("--bogus-flag".to_owned()));

    // Missing value for `--port` followed by `--prefix-cache-mem` -> Pass 1 still sees `--prefix-cache-mem`.
    let err = parse_serve_with_env(
        &["--serve", "--model", "/m", "--port", "--prefix-cache-mem"],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(
        err,
        CliError::UnsupportedFlag("--prefix-cache-mem".to_owned())
    );

    // Missing value for `--model` followed by unknown flag -> Pass 1 still sees unknown flag.
    let err = parse_serve_with_env(
        &["--serve", "--model", "--unknown", "--port", "8080"],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::UnknownFlag("--unknown".to_owned()));

    // Within Pass 1, order is left-to-right.
    let err =
        parse_serve_with_env(&["--serve", "--bogus", "--kv-quant", "8"], empty_env).unwrap_err();
    assert_eq!(err, CliError::UnknownFlag("--bogus".to_owned()));

    let err =
        parse_serve_with_env(&["--serve", "--prefix-cache-mem", "--bogus"], empty_env).unwrap_err();
    assert_eq!(
        err,
        CliError::UnsupportedFlag("--prefix-cache-mem".to_owned())
    );
}

#[test]
fn reserved_flags_equals_syntax_and_stray_words_are_unknown() {
    let reserved = [
        "--api-key",
        "--drafter",
        "--model-dir",
        "--config-overrides",
        "--skip-mem-preflight",
        "--no-metrics",
    ];
    for flag in reserved {
        let argv = ["--serve", "--model", "/m", "--port", "8080", flag, "x"];
        let err = parse_serve_with_env(&argv, empty_env).unwrap_err();
        assert_eq!(err, CliError::UnknownFlag(flag.to_owned()));
        assert_eq!(err.to_string(), format!("hivengine: unknown flag {flag}"));
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // `--flag=value` is refused as unknown.
    for bad in [
        "--port=18600",
        "--model=/tmp/m",
        "--host=127.0.0.1",
        "--kv-quant=8",
        "--max-resident-mem=100GB",
    ] {
        let argv = ["--serve", "--model", "/m", "--port", "8080", bad];
        let err = parse_serve_with_env(&argv, empty_env).unwrap_err();
        assert_eq!(err, CliError::UnknownFlag(bad.to_owned()));
        assert_eq!(err.to_string(), format!("hivengine: unknown flag {bad}"));
    }

    // Stray positional words and short flags are unknown.
    for stray in ["extra", "-p", "-h", "12345"] {
        let argv = ["--serve", "--model", "/m", "--port", "8080", stray];
        let err = parse_serve_with_env(&argv, empty_env).unwrap_err();
        assert_eq!(err, CliError::UnknownFlag(stray.to_owned()));
        assert_eq!(err.to_string(), format!("hivengine: unknown flag {stray}"));
    }
}

#[test]
fn flags_accepted_in_any_order_and_defaults_applied() {
    let argv = [
        "--max-resident-mem",
        "42GB",
        "--port",
        "1",
        "--model",
        "/a/b/my-model",
        "--max-concurrent",
        "64",
        "--ctx-size",
        "1048576",
        "--max-tokens",
        "1",
        "--serve",
    ];
    let parsed = parse_serve_with_env(&argv, empty_env).expect("any order must parse");
    assert_eq!(parsed.served_id, "my-model");
    assert_eq!(parsed.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(parsed.port, 1);
    assert_eq!(parsed.ctx_size, 1_048_576);
    assert_eq!(parsed.max_tokens, Some(1));
    assert_eq!(parsed.max_concurrent, 64);
    assert_eq!(parsed.max_resident_mem_bytes, Some(42 * GIB));
    assert_eq!(parsed.api_key_env, None);
    assert_eq!(parsed.api_key, None);

    // Minimal required flags only.
    let minimal = ["--model", "only-name", "--serve", "--port", "65535"];
    let parsed = parse_serve_with_env(&minimal, empty_env).expect("minimal flags must parse");
    assert_eq!(parsed.model, PathBuf::from("only-name"));
    assert_eq!(parsed.served_id, "only-name");
    assert_eq!(parsed.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(parsed.port, 65535);
    assert_eq!(parsed.ctx_size, 32_768);
    assert_eq!(parsed.max_tokens, None);
    assert_eq!(parsed.max_concurrent, 1);
    assert_eq!(parsed.max_resident_mem_bytes, None);
}

#[test]
fn range_edges_missing_and_repeated_values() {
    // --port edges: 1..=65535
    for ok_port in ["1", "8080", "65535"] {
        let p = parse_serve_with_env(&["--serve", "--model", "/m", "--port", ok_port], empty_env)
            .unwrap();
        assert_eq!(p.port, ok_port.parse::<u16>().unwrap());
    }
    for bad_port in ["0", "65536", "-1", "+80", "abc", ""] {
        let err =
            parse_serve_with_env(&["--serve", "--model", "/m", "--port", bad_port], empty_env)
                .unwrap_err();
        assert_eq!(err, CliError::BadValue("--port".to_owned()));
        assert_eq!(err.to_string(), "hivengine: bad value for --port");
    }

    // --ctx-size edges: 1..=1_048_576
    for ok_ctx in ["1", "32768", "1048576"] {
        let p = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--ctx-size",
                ok_ctx,
            ],
            empty_env,
        )
        .unwrap();
        assert_eq!(p.ctx_size, ok_ctx.parse::<u64>().unwrap());
    }
    for bad_ctx in ["0", "1048577", "-1", "+10", "32k", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--ctx-size",
                bad_ctx,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--ctx-size".to_owned()));
    }

    // --max-tokens edges: >= 1
    for ok_tok in ["1", "8192", "4294967295"] {
        let p = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--max-tokens",
                ok_tok,
            ],
            empty_env,
        )
        .unwrap();
        assert_eq!(p.max_tokens, Some(ok_tok.parse::<u64>().unwrap()));
    }
    for bad_tok in ["0", "-5", "+1", "abc", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--max-tokens",
                bad_tok,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--max-tokens".to_owned()));
    }

    // --max-concurrent edges: 1..=64
    for ok_c in ["1", "64"] {
        let p = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--max-concurrent",
                ok_c,
            ],
            empty_env,
        )
        .unwrap();
        assert_eq!(p.max_concurrent, ok_c.parse::<usize>().unwrap());
    }
    for bad_c in ["0", "65", "-1", "+2", "two", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--max-concurrent",
                bad_c,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--max-concurrent".to_owned()));
    }

    // --max-resident-mem edges: <n>GB, n in 1..=4096
    for (spec, gib) in [("1GB", 1u64), ("105GB", 105), ("4096GB", 4096)] {
        let p = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--max-resident-mem",
                spec,
            ],
            empty_env,
        )
        .unwrap();
        assert_eq!(p.max_resident_mem_bytes, Some(gib * GIB));
    }
    for bad_mem in [
        "0GB", "4097GB", "100", "100gb", "100GiB", "GB", "-1GB", "+1GB", "1.5GB", "",
    ] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--max-resident-mem",
                bad_mem,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--max-resident-mem".to_owned()));
    }

    // --model bad values
    for bad_model in ["", "/", ".", ".."] {
        let err = parse_serve_with_env(
            &["--serve", "--model", bad_model, "--port", "8080"],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--model".to_owned()));
    }

    // Missing required flags and missing values
    assert_eq!(
        parse_serve_with_env(&["--serve", "--port", "8080"], empty_env).unwrap_err(),
        CliError::BadValue("--model".to_owned())
    );
    assert_eq!(
        parse_serve_with_env(&["--serve", "--model", "/m"], empty_env).unwrap_err(),
        CliError::BadValue("--port".to_owned())
    );
    assert_eq!(
        parse_serve_with_env(&["--model", "/m", "--port", "8080"], empty_env).unwrap_err(),
        CliError::BadValue("--serve".to_owned())
    );
    assert_eq!(
        parse_serve_with_env(&["--serve", "--model", "--port", "8080"], empty_env).unwrap_err(),
        CliError::BadValue("--model".to_owned())
    );
    assert_eq!(
        parse_serve_with_env(&["--serve", "--model", "/m", "--port"], empty_env).unwrap_err(),
        CliError::BadValue("--port".to_owned())
    );

    // Repeated flags
    assert_eq!(
        parse_serve_with_env(
            &["--serve", "--serve", "--model", "/m", "--port", "8080"],
            empty_env
        )
        .unwrap_err(),
        CliError::BadValue("--serve".to_owned())
    );
    assert_eq!(
        parse_serve_with_env(
            &[
                "--serve", "--model", "/m1", "--model", "/m2", "--port", "8080"
            ],
            empty_env
        )
        .unwrap_err(),
        CliError::BadValue("--model".to_owned())
    );
    assert_eq!(
        parse_serve_with_env(
            &[
                "--serve", "--model", "/m", "--port", "8080", "--port", "8081"
            ],
            empty_env
        )
        .unwrap_err(),
        CliError::BadValue("--port".to_owned())
    );
    assert_eq!(
        parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--ctx-size",
                "16",
                "--ctx-size",
                "32"
            ],
            empty_env
        )
        .unwrap_err(),
        CliError::BadValue("--ctx-size".to_owned())
    );
}

#[test]
fn host_loopback_and_non_loopback_key_requirement() {
    // IPv4 and IPv6 loopback work without `--api-key-env`.
    let v4 = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
        ],
        empty_env,
    )
    .unwrap();
    assert_eq!(v4.host, IpAddr::V4(Ipv4Addr::LOCALHOST));

    let v6 = parse_serve_with_env(
        &[
            "--serve", "--model", "/m", "--host", "::1", "--port", "8080",
        ],
        empty_env,
    )
    .unwrap();
    assert_eq!(v6.host, IpAddr::V6(Ipv6Addr::LOCALHOST));

    // Hostname (not an IP literal) is rejected.
    let err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--host",
            "localhost",
            "--port",
            "8080",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::BadValue("--host".to_owned()));

    // Non-loopback without `--api-key-env` is refused as bad `--host`.
    for non_loop in ["0.0.0.0", "::", "192.168.1.25"] {
        let err = parse_serve_with_env(
            &[
                "--serve", "--model", "/m", "--host", non_loop, "--port", "8080",
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--host".to_owned()));
        assert_eq!(err.to_string(), "hivengine: bad value for --host");
    }

    // Non-loopback WITH a valid `--api-key-env` succeeds.
    let ok = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--api-key-env",
            "HIVENGINE_API_KEY",
        ],
        env_with(&[("HIVENGINE_API_KEY", "valid-key")]),
    )
    .unwrap();
    assert_eq!(ok.host, IpAddr::V4(Ipv4Addr::UNSPECIFIED));
}

#[test]
fn api_key_env_unset_empty_set_and_redacted_everywhere() {
    let secret = "sk-SUPER-SECRET-VALUE-DO-NOT-PRINT-9942";

    // Unset env var -> X5: `bad value for --api-key-env`, exit 2.
    let err_unset = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--api-key-env",
            "HIVENGINE_API_KEY",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err_unset, CliError::BadValue("--api-key-env".to_owned()));
    assert_eq!(
        err_unset.to_string(),
        "hivengine: bad value for --api-key-env"
    );
    assert_eq!(err_unset.exit_code(), EXIT_USAGE);

    // Empty env var -> X5: `bad value for --api-key-env`, exit 2.
    let err_empty = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--api-key-env",
            "HIVENGINE_API_KEY",
        ],
        env_with(&[("HIVENGINE_API_KEY", "")]),
    )
    .unwrap_err();
    assert_eq!(err_empty, CliError::BadValue("--api-key-env".to_owned()));

    // Invalid env var name -> bad value for `--api-key-env`.
    for bad_name in ["", "BAD=NAME"] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--api-key-env",
                bad_name,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--api-key-env".to_owned()));
    }

    // Set env var -> parsed key works, but Debug & Display NEVER leak the secret.
    let parsed = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--api-key-env",
            "HIVENGINE_API_KEY",
        ],
        env_with(&[("HIVENGINE_API_KEY", secret)]),
    )
    .unwrap();
    let key = parsed.api_key.as_ref().expect("key must be present");
    assert!(key.ct_eq(secret.as_bytes()));
    assert!(!key.ct_eq(b"wrong"));
    assert!(!key.ct_eq(&secret.as_bytes()[..secret.len() - 1]));
    assert!(!key.ct_eq(format!("{secret}x").as_bytes()));

    let key_debug = format!("{key:?}");
    let key_display = format!("{key}");
    let args_debug = format!("{parsed:?}");
    assert!(
        !key_debug.contains(secret),
        "ApiKey Debug leaked secret: {key_debug}"
    );
    assert!(
        !key_display.contains(secret),
        "ApiKey Display leaked secret: {key_display}"
    );
    assert!(
        !args_debug.contains(secret),
        "ServeArgs Debug leaked secret: {args_debug}"
    );

    let direct = ApiKey::new(secret);
    assert_eq!(direct, *key);
    assert!(!format!("{direct:?}").contains(secret));
}

#[cfg(unix)]
#[test]
fn served_id_uses_symlink_name_without_canonicalizing() {
    use std::os::unix::fs::symlink;

    let tmp = tempfile::tempdir().expect("tempdir");
    let target = tmp.path().join("actual-target-pack-dir");
    std::fs::create_dir(&target).expect("create target dir");
    let link = tmp.path().join("inkling2-mini-hrnax");
    symlink(&target, &link).expect("create symlink");

    let link_str = link.to_str().expect("utf8 path");
    let parsed = parse_serve_with_env(
        &["--serve", "--model", link_str, "--port", "18600"],
        empty_env,
    )
    .unwrap();
    assert_eq!(parsed.model, link);
    assert_eq!(parsed.served_id, "inkling2-mini-hrnax");

    // Trailing slash also preserves the link's own name.
    let link_slash = format!("{link_str}/");
    let parsed_slash = parse_serve_with_env(
        &["--serve", "--model", &link_slash, "--port", "18600"],
        empty_env,
    )
    .unwrap();
    assert_eq!(parsed_slash.served_id, "inkling2-mini-hrnax");
}

#[test]
fn version_line_matches_contract_c1_format_and_exit_codes() {
    let line = serve::version_line();
    assert!(!line.contains('\n'), "version line must be single-line");
    let expected_prefix = format!("hivengine {} (", env!("CARGO_PKG_VERSION"));
    assert!(
        line.starts_with(&expected_prefix) && line.ends_with(')'),
        "unexpected --version format: {line}"
    );
    let hash = &line[expected_prefix.len()..line.len() - 1];
    let base_hash = hash.strip_suffix("-dirty").unwrap_or(hash);
    assert!(
        hash == "unknown"
            || (!base_hash.is_empty() && base_hash.bytes().all(|b| b.is_ascii_hexdigit())),
        "unexpected git hash token in --version: {hash}"
    );

    // Contract C7 exit codes.
    assert_eq!(EXIT_OK, 0);
    assert_eq!(EXIT_ERR, 1);
    assert_eq!(EXIT_USAGE, 2);
    assert_eq!(EXIT_NO_FIT, 75);
    assert_eq!(EXIT_PACK_REFUSED, 78);
}

#[test]
fn max_body_mib_default_bounds_and_refusals() {
    assert_eq!(DEFAULT_MAX_BODY_MIB, 256);
    assert_eq!(MIN_MAX_BODY_MIB, 1);
    assert_eq!(MAX_MAX_BODY_MIB, 1024);

    let default =
        parse_serve_with_env(&["--serve", "--model", "/m", "--port", "8080"], empty_env).unwrap();
    assert_eq!(default.max_body_mib, 256);
    assert_eq!(default.max_body_bytes(), 256 << 20);

    for (raw, expected) in [
        ("1", 1usize),
        ("64", 64),
        ("256", 256),
        ("512", 512),
        ("1024", 1024),
    ] {
        let parsed = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--max-body-mib",
                raw,
            ],
            empty_env,
        )
        .expect("valid --max-body-mib");
        assert_eq!(parsed.max_body_mib, expected);
        assert_eq!(parsed.max_body_bytes(), expected * MIB);
    }

    for bad in [
        "0",
        "1025",
        "-1",
        "+256",
        "256MiB",
        "256MB",
        "256.5",
        "abc",
        "",
        "99999999999999999999999999999",
    ] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8080",
                "--max-body-mib",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--max-body-mib".to_owned()));
        assert_eq!(err.to_string(), "hivengine: bad value for --max-body-mib");
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // Missing value (trailing or followed by another flag) and duplicate flag.
    for argv in [
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--max-body-mib",
        ][..],
        &[
            "--serve",
            "--model",
            "/m",
            "--max-body-mib",
            "--port",
            "8080",
        ][..],
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--max-body-mib",
            "64",
            "--max-body-mib",
            "128",
        ][..],
    ] {
        let err = parse_serve_with_env(argv, empty_env).unwrap_err();
        assert_eq!(err, CliError::BadValue("--max-body-mib".to_owned()));
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // `--flag=value` syntax is refused as unknown.
    let eq_err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--max-body-mib=128",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(
        eq_err,
        CliError::UnknownFlag("--max-body-mib=128".to_owned())
    );

    // Two-pass order: Pass 1 checks names before Pass 2 checks `--max-body-mib` range.
    let pass1_err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--max-body-mib",
            "0",
            "--bogus-flag",
            "1",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(pass1_err, CliError::UnknownFlag("--bogus-flag".to_owned()));
}

#[test]
fn pipeline_cache_flag_default_auto_off_path_and_refusals() {
    use serve::cli::PipelineCacheMode;

    let default =
        parse_serve_with_env(&["--serve", "--model", "/m", "--port", "8080"], empty_env).unwrap();
    assert_eq!(default.pipeline_cache, PipelineCacheMode::Auto);

    let auto = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--pipeline-cache",
            "auto",
        ],
        empty_env,
    )
    .unwrap();
    assert_eq!(auto.pipeline_cache, PipelineCacheMode::Auto);

    let off = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--pipeline-cache",
            "off",
        ],
        empty_env,
    )
    .unwrap();
    assert_eq!(off.pipeline_cache, PipelineCacheMode::Off);

    let custom = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--pipeline-cache",
            "/tmp/custom-pso.bin",
        ],
        empty_env,
    )
    .unwrap();
    assert_eq!(
        custom.pipeline_cache,
        PipelineCacheMode::Path(PathBuf::from("/tmp/custom-pso.bin"))
    );

    // Duplicate `--pipeline-cache` is rejected.
    let dup = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--pipeline-cache",
            "auto",
            "--pipeline-cache",
            "off",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(dup, CliError::BadValue("--pipeline-cache".to_owned()));

    // Missing or empty `--pipeline-cache` value is rejected.
    let missing = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--pipeline-cache",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(missing, CliError::BadValue("--pipeline-cache".to_owned()));

    let empty = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8080",
            "--pipeline-cache",
            "",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(empty, CliError::BadValue("--pipeline-cache".to_owned()));
}
