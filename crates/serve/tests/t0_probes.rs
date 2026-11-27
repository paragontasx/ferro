//! Contract fixture checks and runtime probes (axum disconnect cancellation + multi-slot isolation).

#[cfg(target_os = "macos")]
#[path = "../../model-inkling2/tests/modelkit/mod.rs"]
mod modelkit;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::{Router, routing::post};
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
}

/// Verifies the three shared contract fixtures match the CLI and `/metrics` contract.
#[test]
fn contract_fixtures_equal_the_contract() {
    let dir = repo_root().join("fixtures/contract");
    let plain = std::fs::read_to_string(dir.join("hivengine_argv_plain.txt"))
        .expect("hivengine_argv_plain.txt");
    let full = std::fs::read_to_string(dir.join("hivengine_argv_full.txt"))
        .expect("hivengine_argv_full.txt");
    let metrics =
        std::fs::read_to_string(dir.join("hivengine_metrics.txt")).expect("hivengine_metrics.txt");

    assert_eq!(
        plain.trim(),
        "--serve --model /state/cache/models/inkling2-mini-hrnax --host 127.0.0.1 --port 18650 --api-key-env HIVENGINE_API_KEY --max-resident-mem 32GB"
    );
    assert_eq!(
        full.trim(),
        "--serve --model /state/cache/models/inkling2-mini-hrnax --host 127.0.0.1 --port 18650 --api-key-env HIVENGINE_API_KEY --ctx-size 32768 --max-tokens 8192 --max-concurrent 2 --kv-quant 8 --no-drafter --prefix-cache-mem 4GB --prefix-cache-disk 16GB --max-resident-mem 32GB"
    );

    let core_metrics = [
        ("vllm:prompt_tokens_total", "counter"),
        ("vllm:generation_tokens_total", "counter"),
        ("vllm:request_success_total", "counter"),
        ("vllm:request_cancelled_total", "counter"),
        ("vllm:num_requests_running", "gauge"),
        ("vllm:num_requests_waiting", "gauge"),
        ("vllm:kv_cache_usage_perc", "gauge"),
        ("hivengine:generation_tokens_live", "counter"),
        ("hivengine:prefill_tokens_total", "counter"),
        ("hivengine:prefill_tokens_live", "gauge"),
        ("hivengine:requests_prefilling", "gauge"),
        ("hivengine:request_failed_total", "counter"),
        ("hivengine:request_rejected_total", "counter"),
        ("hivengine:memory_mb", "gauge"),
    ];
    for (name, kind) in core_metrics {
        assert!(
            metrics.contains(&format!("# HELP {name} ")),
            "missing HELP for {name}"
        );
        assert!(
            metrics.contains(&format!("# TYPE {name} {kind}\n")),
            "missing TYPE {kind} for {name}"
        );
    }
}

/// Verify `axum` / `hyper` drops a pending non-streamed handler future when the client closes
/// its TCP connection before headers are sent.
#[test]
fn u3_axum_drops_handler_future_on_client_disconnect() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async {
        let entered = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::new(AtomicBool::new(false));

        struct CancelGuard(Arc<AtomicBool>);
        impl Drop for CancelGuard {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let entered_h = Arc::clone(&entered);
        let cancelled_h = Arc::clone(&cancelled);
        let app = Router::new().route(
            "/slow",
            post(move || {
                let entered = Arc::clone(&entered_h);
                let cancelled = Arc::clone(&cancelled_h);
                async move {
                    let _guard = CancelGuard(cancelled);
                    entered.store(true, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    "late"
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut sock = TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST /slow HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
            .await
            .unwrap();

        for _ in 0..100 {
            if entered.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(entered.load(Ordering::SeqCst), "handler did not start");

        drop(sock);

        for _ in 0..100 {
            if cancelled.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            cancelled.load(Ordering::SeqCst),
            "axum/hyper must drop the non-streamed handler future on client disconnect"
        );
        srv.abort();
    });
}

/// Two `Slot`s taking turns on one Inkling 2 `Model` produce byte-identical logits to running
/// each `Slot` alone.
#[cfg(target_os = "macos")]
#[test]
fn u4_two_slots_interleaved_on_one_model_equal_each_alone() {
    use gpu_rt::Elem;
    use model_inkling2::{Input, Logits};
    use modelkit::{Kind, fresh_cx, read_bytes, tiny};

    let t = tiny(Kind::Plain);
    let model = t.model(fresh_cx(), Elem::BF16);

    let prompt_a = [1u32, 5, 9, 13, 2, 7];
    let steps_a = [4u32, 11, 3];
    let prompt_b = [8u32, 2, 14, 6];
    let steps_b = [12u32, 1, 9];

    let run_alone = |prompt: &[u32], steps: &[u32]| -> Vec<Vec<u8>> {
        let mut slot = model.new_slot(64).unwrap();
        let mut out = Vec::new();
        let v = model
            .prefill(&mut slot, &Input::text(prompt), Logits::Last, None)
            .unwrap()
            .unwrap();
        out.push(read_bytes(&v));
        for &tok in steps {
            let v = model.decode(&mut slot, &[tok]).unwrap();
            out.push(read_bytes(&v));
        }
        out
    };

    let solo_a = run_alone(&prompt_a, &steps_a);
    let solo_b = run_alone(&prompt_b, &steps_b);

    let mut slot_a = model.new_slot(64).unwrap();
    let mut slot_b = model.new_slot(64).unwrap();
    let mut inter_a = Vec::new();
    let mut inter_b = Vec::new();

    model
        .prefill(
            &mut slot_a,
            &Input::text(&prompt_a[..3]),
            Logits::None,
            None,
        )
        .unwrap();
    let vb0 = model
        .prefill(&mut slot_b, &Input::text(&prompt_b), Logits::Last, None)
        .unwrap()
        .unwrap();
    inter_b.push(read_bytes(&vb0));

    let va0 = model
        .prefill(
            &mut slot_a,
            &Input::text(&prompt_a[3..]),
            Logits::Last,
            None,
        )
        .unwrap()
        .unwrap();
    inter_a.push(read_bytes(&va0));

    for i in 0..steps_a.len() {
        let va = model.decode(&mut slot_a, &[steps_a[i]]).unwrap();
        inter_a.push(read_bytes(&va));

        let vb = model.decode(&mut slot_b, &[steps_b[i]]).unwrap();
        inter_b.push(read_bytes(&vb));
    }

    assert_eq!(inter_a, solo_a, "slot A logits changed when interleaved");
    assert_eq!(inter_b, solo_b, "slot B logits changed when interleaved");
}
