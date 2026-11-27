//! Integration tests for Prometheus metrics and process footprint.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serve::metrics::{CancelPhase, FailPhase, Metrics, PROMETHEUS_CONTENT_TYPE};

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
}

/// Parse `# HELP`, `# TYPE`, and sample lines from Prometheus text format.
struct ParsedPage {
    order: Vec<String>,
    helps: BTreeMap<String, String>,
    types: BTreeMap<String, String>,
    values: BTreeMap<String, f64>,
}

fn parse_prometheus(page: &str) -> ParsedPage {
    let mut order = Vec::new();
    let mut helps = BTreeMap::new();
    let mut types = BTreeMap::new();
    let mut values = BTreeMap::new();

    for raw_line in page.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let (name, desc) = rest.split_once(' ').expect("HELP must have name and text");
            helps.insert(name.to_owned(), desc.to_owned());
        } else if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, kind) = rest.split_once(' ').expect("TYPE must have name and kind");
            types.insert(name.to_owned(), kind.to_owned());
        } else {
            assert!(
                !line.starts_with('#'),
                "unexpected comment line in metrics page: {line}"
            );
            let (name, val_str) = line
                .split_once(' ')
                .expect("sample line must be `<name> <value>`");
            let val: f64 = val_str
                .parse()
                .unwrap_or_else(|e| panic!("non-numeric value for {name}: {val_str:?} ({e})"));
            order.push(name.to_owned());
            values.insert(name.to_owned(), val);
        }
    }

    ParsedPage {
        order,
        helps,
        types,
        values,
    }
}

const E5_NAMES: [&str; 3] = [
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "hivengine:prefix_cache_tokens_total",
];

#[test]
fn page_names_and_types_equal_the_fixture() {
    assert_eq!(PROMETHEUS_CONTENT_TYPE, "text/plain; version=0.0.4");

    let fixture_text =
        std::fs::read_to_string(repo_root().join("fixtures/contract/hivengine_metrics.txt"))
            .expect("read metrics fixture");
    let fixture = parse_prometheus(&fixture_text);

    // 14 E4 metrics + 3 EI/E6 spec_decode metrics (E5 prefix metrics remain absent until E5 merges).
    let expected_order: Vec<String> = fixture
        .order
        .iter()
        .filter(|name| !E5_NAMES.contains(&name.as_str()))
        .cloned()
        .collect();
    assert_eq!(
        expected_order.len(),
        17,
        "fixture must contain 14 E4 + 3 spec_decode metrics"
    );

    let metrics = Metrics::with_footprint_fn(32_768, 2, || Some(128 << 20));
    let page = metrics.render_prometheus();
    let got = parse_prometheus(&page);

    assert_eq!(
        got.order, expected_order,
        "metric names/order must match fixture"
    );
    for name in &expected_order {
        assert_eq!(
            got.types.get(name),
            fixture.types.get(name),
            "TYPE mismatch for {name}"
        );
        assert_eq!(
            got.helps.get(name),
            fixture.helps.get(name),
            "HELP mismatch for {name}"
        );
        assert!(got.values.contains_key(name), "missing sample for {name}");
    }
}

#[test]
fn e5_names_are_absent_and_spec_decode_counters_move() {
    let metrics = Metrics::with_footprint_fn(32_768, 1, || Some(64 << 20));
    let page = metrics.render_prometheus();
    for forbidden in E5_NAMES {
        assert!(
            !page.contains(forbidden),
            "E5 prefix metric {forbidden} must be absent before E5 merges"
        );
    }
    let before = metrics.snapshot();
    assert_eq!(before.spec_decode_num_drafts_total, 0);
    assert_eq!(before.spec_decode_num_draft_tokens_total, 0);
    assert_eq!(before.spec_decode_num_accepted_tokens_total, 0);

    metrics.on_spec_round(1, 7, 4);
    metrics.on_spec_round(1, 5, 2);
    let after = metrics.snapshot();
    assert_eq!(after.spec_decode_num_drafts_total, 2);
    assert_eq!(after.spec_decode_num_draft_tokens_total, 12);
    assert_eq!(after.spec_decode_num_accepted_tokens_total, 6);
}

#[test]
fn no_label_anywhere() {
    let metrics = Metrics::with_footprint_fn(32_768, 2, || Some(64 << 20));
    metrics.on_enqueue();
    metrics.on_dequeue_to_prefill();
    metrics.on_prefill_chunk(1024);
    metrics.on_prefill_end(1024);
    metrics.on_token_generated();
    metrics.set_kv_tokens(1025);
    let page = metrics.render_prometheus();

    for line in page.lines() {
        assert!(
            !line.contains('{'),
            "unexpected label brace in line: {line}"
        );
        assert!(
            !line.contains('}'),
            "unexpected label brace in line: {line}"
        );
        if !line.starts_with('#') {
            assert!(
                !line.contains('='),
                "unexpected label `=` in sample line: {line}"
            );
        }
    }
}

#[test]
fn snapshot_is_consistent() {
    const SLOTS: usize = 4;
    const CTX: u64 = 32_768;
    const SCRAPES: usize = 10_000;

    let metrics = Arc::new(Metrics::with_footprint_fn(CTX, SLOTS, || Some(512 << 20)));
    let done = Arc::new(AtomicBool::new(false));

    let writer_metrics = Arc::clone(&metrics);
    let writer_done = Arc::clone(&done);
    let writer = thread::spawn(move || {
        let mut iter = 0u64;
        while !writer_done.load(Ordering::Relaxed) {
            // Simulate concurrent activity across all 4 slots and queue.
            writer_metrics.on_enqueue();
            writer_metrics.on_dequeue_to_prefill();
            writer_metrics.on_prefill_chunk(512);
            writer_metrics.set_kv_tokens(512);
            writer_metrics.on_prefill_chunk(512);
            writer_metrics.set_kv_tokens(1024);

            match iter % 4 {
                0 => {
                    // Normal completion
                    writer_metrics.on_prefill_end(1024);
                    for k in 1..=8 {
                        writer_metrics.on_token_generated();
                        writer_metrics.set_kv_tokens(1024 + k);
                    }
                    writer_metrics.on_request_finish(1024, 8);
                    writer_metrics.set_kv_tokens(0);
                }
                1 => {
                    // Cancelled during prefill
                    writer_metrics.on_request_cancelled(CancelPhase::Prefilling {
                        computed_tokens: 1024,
                    });
                    writer_metrics.set_kv_tokens(0);
                }
                2 => {
                    // Cancelled during decode
                    writer_metrics.on_prefill_end(1024);
                    writer_metrics.on_tokens_generated(3);
                    writer_metrics.on_request_cancelled(CancelPhase::Decoding {
                        prompt_tokens: 1024,
                    });
                    writer_metrics.set_kv_tokens(0);
                }
                _ => {
                    // Failed during prefill + rejected request + waiting cancel
                    writer_metrics.on_request_failed(FailPhase::Prefilling {
                        computed_tokens: 1024,
                    });
                    writer_metrics.on_request_rejected();
                    writer_metrics.on_enqueue();
                    writer_metrics.on_request_cancelled(CancelPhase::Waiting);
                    writer_metrics.set_kv_tokens(0);
                }
            }
            iter += 1;
        }
    });

    let mut prev_prefill_sum = 0u64;
    let mut prev_gen_live = 0u64;
    let mut prev_prompt_total = 0u64;
    let mut prev_gen_total = 0u64;
    let mut prev_success = 0u64;
    let mut prev_cancelled = 0u64;
    let mut prev_failed = 0u64;
    let mut prev_rejected = 0u64;

    for _ in 0..SCRAPES {
        let snap = metrics.snapshot();
        let prefill_sum = snap.prefill_tokens_live + snap.prefill_tokens_total;

        assert!(
            prefill_sum >= prev_prefill_sum,
            "prefill _live + _total decreased: {prefill_sum} < {prev_prefill_sum}"
        );
        assert!(
            snap.generation_tokens_live >= prev_gen_live,
            "generation_tokens_live decreased"
        );
        assert!(snap.prompt_tokens_total >= prev_prompt_total);
        assert!(snap.generation_tokens_total >= prev_gen_total);
        assert!(snap.request_success_total >= prev_success);
        assert!(snap.request_cancelled_total >= prev_cancelled);
        assert!(snap.request_failed_total >= prev_failed);
        assert!(snap.request_rejected_total >= prev_rejected);

        // Slot accounting invariants: running + free == slots and prefilling <= running.
        assert!(snap.num_requests_running <= SLOTS as u64);
        assert_eq!(snap.num_requests_running + snap.free_slots(), SLOTS as u64);
        assert!(snap.requests_prefilling <= snap.num_requests_running);
        assert!((0.0..=1.0).contains(&snap.kv_cache_usage_perc));

        prev_prefill_sum = prefill_sum;
        prev_gen_live = snap.generation_tokens_live;
        prev_prompt_total = snap.prompt_tokens_total;
        prev_gen_total = snap.generation_tokens_total;
        prev_success = snap.request_success_total;
        prev_cancelled = snap.request_cancelled_total;
        prev_failed = snap.request_failed_total;
        prev_rejected = snap.request_rejected_total;
    }

    done.store(true, Ordering::Relaxed);
    writer.join().expect("writer thread");
}

#[cfg(target_os = "macos")]
#[test]
fn memory_mb_is_the_footprint() {
    // Independent direct `proc_pid_rusage` call in the test.
    let direct_bytes = {
        let pid = unsafe { libc::getpid() };
        let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        let ok =
            unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V2, (&raw mut info).cast()) };
        assert_eq!(ok, 0, "proc_pid_rusage failed");
        info.ri_phys_footprint
    };
    let direct_mb = direct_bytes as f64 / (1u64 << 20) as f64;
    assert!(direct_mb > 0.0, "expected positive process footprint");

    let metrics = Metrics::new(32_768, 1);
    let page = metrics.render_prometheus();
    let parsed = parse_prometheus(&page);
    let reported_mb = *parsed
        .values
        .get("hivengine:memory_mb")
        .expect("hivengine:memory_mb present");

    let rel_err = (reported_mb - direct_mb).abs() / direct_mb;
    assert!(
        rel_err <= 0.05,
        "hivengine:memory_mb={reported_mb:.2} MiB differs from direct proc_pid_rusage={direct_mb:.2} MiB by {:.2}% (>5%)",
        rel_err * 100.0
    );

    // Also check injected footprint hook for deterministic values and None -> 0.
    let injected = Metrics::with_footprint_fn(32_768, 1, || Some(99_328u64 << 20));
    let parsed_inj = parse_prometheus(&injected.render_prometheus());
    assert_eq!(parsed_inj.values["hivengine:memory_mb"], 99_328.0);

    let missing = Metrics::with_footprint_fn(32_768, 1, || None);
    let parsed_none = parse_prometheus(&missing.render_prometheus());
    assert_eq!(parsed_none.values["hivengine:memory_mb"], 0.0);
}

#[test]
fn kv_gauge_is_held_over_capacity() {
    // §6.8 worked example: 5,622 / (262,144 * 1) = 0.021446...
    let m1 = Metrics::with_footprint_fn(262_144, 1, || Some(0));
    assert_eq!(m1.snapshot().kv_cache_usage_perc, 0.0);
    m1.set_kv_tokens(5_622);
    let expected = 5_622.0 / 262_144.0;
    assert!((m1.snapshot().kv_cache_usage_perc - expected).abs() < 1e-12);

    // Multi-slot capacity = ctx_size * slots.
    let m2 = Metrics::with_footprint_fn(1000, 4, || Some(0));
    assert_eq!(m2.kv_capacity(), 4000);
    m2.set_kv_tokens(1000);
    let parsed = parse_prometheus(&m2.render_prometheus());
    assert!((parsed.values["vllm:kv_cache_usage_perc"] - 0.25).abs() < 1e-12);

    // Full and clamped above capacity.
    m2.set_kv_tokens(4000);
    assert_eq!(m2.snapshot().kv_cache_usage_perc, 1.0);
    m2.set_kv_tokens(9999);
    assert_eq!(m2.snapshot().kv_cache_usage_perc, 1.0);

    // Reset at release returns to 0.
    m2.set_kv_tokens(0);
    assert_eq!(m2.snapshot().kv_cache_usage_perc, 0.0);

    // Zero capacity never produces NaN/Inf.
    let m0 = Metrics::with_footprint_fn(0, 0, || Some(0));
    m0.set_kv_tokens(10);
    assert_eq!(m0.snapshot().kv_cache_usage_perc, 0.0);
}

#[test]
fn scrape_answers_under_50_ms_while_a_slow_turn_runs() {
    let metrics = Arc::new(Metrics::new(32_768, 1));
    let running = Arc::new(AtomicBool::new(true));

    let turn_metrics = Arc::clone(&metrics);
    let turn_running = Arc::clone(&running);
    let slow_turn = thread::spawn(move || {
        turn_metrics.on_prefill_start();
        // Simulate slow GPU prefill chunks (e.g. 150ms each) that never hold the metrics lock.
        for _ in 0..3 {
            thread::sleep(Duration::from_millis(120));
            turn_metrics.on_prefill_chunk(2048);
        }
        turn_metrics.on_prefill_end(6144);
        // Simulate slow decode tokens.
        for _ in 0..3 {
            thread::sleep(Duration::from_millis(80));
            turn_metrics.on_token_generated();
        }
        turn_metrics.on_request_finish(6144, 3);
        turn_running.store(false, Ordering::Relaxed);
    });

    let mut scrapes = 0usize;
    let mut worst = Duration::ZERO;
    while running.load(Ordering::Relaxed) {
        let t0 = Instant::now();
        let page = metrics.render_prometheus();
        let elapsed = t0.elapsed();
        assert!(!page.is_empty());
        assert!(
            elapsed < Duration::from_millis(50),
            "scrape took {elapsed:?} (>= 50 ms) while slow turn ran"
        );
        if elapsed > worst {
            worst = elapsed;
        }
        scrapes += 1;
        thread::sleep(Duration::from_millis(10));
    }

    slow_turn.join().expect("slow turn thread");
    assert!(scrapes >= 5, "expected multiple scrapes during slow turn");
    assert!(worst < Duration::from_millis(50));
}

#[test]
fn prefix_disk_metrics_render_only_when_enabled_and_track_live_counters() {
    let metrics = Metrics::with_footprint_fn(32_768, 2, || Some(64 << 20));
    let off_page = metrics.render_prometheus();
    assert!(!off_page.contains("hivengine:prefix_disk_"));

    metrics.attach_prefix_disk(Arc::new(|| serve::inkling_prefix_disk::DiskStats {
        hits: 3,
        misses: 2,
        saved: 4,
        restored_tokens: 16_384,
        corrupt: 1,
        evicted: 5,
        ..Default::default()
    }));
    let on_page = metrics.render_prometheus();
    let parsed = parse_prometheus(&on_page);
    for (name, want) in [
        ("hivengine:prefix_disk_hits_total", 3.0),
        ("hivengine:prefix_disk_misses_total", 2.0),
        ("hivengine:prefix_disk_saved_total", 4.0),
        ("hivengine:prefix_disk_restored_tokens_total", 16_384.0),
        ("hivengine:prefix_disk_corrupt_total", 1.0),
        ("hivengine:prefix_disk_evicted_total", 5.0),
    ] {
        assert_eq!(parsed.types.get(name).map(String::as_str), Some("counter"));
        assert!(parsed.helps.contains_key(name));
        assert_eq!(parsed.values.get(name), Some(&want));
    }
    for line in on_page.lines() {
        assert!(!line.contains('{') && !line.contains('}'));
    }
}
