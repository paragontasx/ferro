//! The `--serve` process: start, readiness, `SIGTERM`/`SIGINT` with requests in flight.
//!
//! | time | what happens |
//! |---|---|
//! | 0 | `shutting down gracefully`; state `stopping`; new and waiting requests 503 `shutting_down` |
//! | 0 … drain (20 s) | running requests continue and may finish |
//! | drain | running requests are cut: an error event or a 503, counted failed |
//! | after the last | the engine thread drops the slots and the model; `stopped`; exit 0 |
//! | 45 s | watchdog: `drain deadline reached`, exit 0 |
//!
//! A signal during the load prints the line and exits 0 at once; a second signal exits 0 at once.
//! The signal handlers are installed before the listener is bound, so a signal any time after
//! the `listening on` line gets the graceful line.
//!
//! Panic policy: a panic is printed as one `hivengine: ` line. If the engine
//! thread panics, its requests fail with 500s (see `engine_thread`), the state reads `stopping`,
//! `hivengine: engine thread panicked: …; exiting with code 1` is printed and the process exits 1.
//! If the boot thread panics, the process prints
//! `hivengine: boot thread panicked: …` and exits 1 instead of staying `loading`.
//! The process reads no environment variable of its own beyond the key (the runtime is built with a
//! fixed thread count) and writes no file.

use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

use tokio::signal::unix::{Signal, SignalKind, signal};

use crate::boot::{self, BootError, Ready};
use crate::cli::ServeArgs;
use crate::engine_thread::{EngineHandle, panic_message};
use crate::exit;
use crate::http::stats::{RunInfo, run_sampler};
use crate::http::{AppState, HttpConfig, router};
use crate::metrics::Metrics;

/// Seconds after the first signal before the watchdog exits regardless (§5.6).
pub const WATCHDOG_SECS: u64 = 45;

/// HTTP worker threads (§6: a runtime built by hand, so `tokio` reads no variable).
pub const HTTP_THREADS: usize = 4;

/// Time given to the HTTP side to flush the last events of cut requests before the exit.
const FLUSH_MS: u64 = 300;

enum Control {
    Signal,
    Boot(Box<Result<Ready, BootError>>),
    Drained,
    /// The engine thread panicked (S3): its message.
    EngineFailed(String),
}

fn quit(code: u8) -> ! {
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
    std::process::exit(i32::from(code))
}

/// Install the handler for `kind` now (not when a task first runs: N1).
fn install_signal(rt: &tokio::runtime::Runtime, kind: SignalKind) -> std::io::Result<Signal> {
    let _guard = rt.enter();
    signal(kind)
}

fn forward_signal(rt: &tokio::runtime::Runtime, mut s: Signal, tx: Sender<Control>) {
    rt.spawn(async move {
        while s.recv().await.is_some() {
            if tx.send(Control::Signal).is_err() {
                return;
            }
        }
    });
}

/// Print a panic as one `hivengine: ` line, whatever thread it is on.
fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current();
        exit::log_line(&format!(
            "panic in thread {}: {info}",
            thread.name().unwrap_or("unnamed")
        ));
    }));
}

/// Run `hivengine --serve` with parsed flags until a signal.
pub fn run(args: ServeArgs) -> ExitCode {
    if args.voice_live {
        if args.prefix_cache_disk_bytes.is_some() {
            eprintln!(
                "{}",
                exit::format_line(
                    "--prefix-cache-disk is only supported for Inkling 2 packs in this build"
                )
            );
            return ExitCode::from(exit::EXIT_USAGE);
        }
        return run_voice_live(args);
    }
    // Step 2: in milliseconds, before the listener.
    let kind = match boot::check_pack(&args.model) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("{}", e.line);
            return ExitCode::from(e.code);
        }
    };
    if let Err(e) = boot::check_prefix_disk(&args, kind, std::env::var_os("HOME").as_deref()) {
        eprintln!("{}", e.line);
        return ExitCode::from(e.code);
    }
    if kind == boot::PackKind::EmbeddingGemma2 {
        return run_embedding_gemma2(args);
    }
    if kind == boot::PackKind::Kokoro || kind == boot::PackKind::Qwen3Tts {
        return run_standalone_tts(args, kind);
    }
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(HTTP_THREADS)
        .thread_name("hivengine-http")
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            exit::log_line(&format!("cannot start the HTTP runtime: {e}"));
            return ExitCode::from(exit::EXIT_ERR);
        }
    };
    install_panic_hook();
    // Signals first (N1): from here on SIGTERM/SIGINT reach the control loop below.
    let (tx, rx) = channel::<Control>();
    for sig in [SignalKind::terminate(), SignalKind::interrupt()] {
        match install_signal(&rt, sig) {
            Ok(s) => forward_signal(&rt, s, tx.clone()),
            Err(e) => {
                exit::log_line(&format!("cannot install the signal handlers: {e}"));
                return ExitCode::from(exit::EXIT_ERR);
            }
        }
    }
    let metrics = Arc::new(Metrics::new(args.ctx_size, args.max_concurrent));
    let state = Arc::new(
        AppState::new(
            args.served_id.clone(),
            args.api_key.clone(),
            Arc::clone(&metrics),
        )
        .with_config(HttpConfig {
            max_body_bytes: args.max_body_bytes(),
            ..HttpConfig::default()
        })
        .with_run_info(RunInfo::from_args(&args)),
    );

    // Step 3: bind, print, serve `loading`.
    let listener = match rt.block_on(tokio::net::TcpListener::bind((args.host, args.port))) {
        Ok(l) => l,
        Err(e) => {
            exit::log_line(&format!(
                "cannot listen on {}:{}: {e}",
                args.host, args.port
            ));
            return ExitCode::from(exit::EXIT_ERR);
        }
    };
    exit::log_listening(&args.host.to_string(), args.port);
    let app = router(Arc::clone(&state));
    rt.spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    // `/stats` history: one metrics snapshot a second, never touching the engine thread.
    rt.spawn(run_sampler(Arc::clone(&state)));

    // Steps 4–8 on their own thread (the engine thread is spawned from there).
    {
        let tx = tx.clone();
        let args = args.clone();
        let metrics = Arc::clone(&metrics);
        std::thread::Builder::new()
            .name("hivengine-boot".into())
            .spawn(move || {
                // A panic here must not leave the server `loading` for ever (S3).
                let r = catch_unwind(AssertUnwindSafe(|| boot::load(&args, kind, metrics)))
                    .unwrap_or_else(|p| {
                        Err(BootError::panicked(&format!(
                            "boot thread panicked: {}",
                            panic_message(&*p)
                        )))
                    });
                let _ = tx.send(Control::Boot(Box::new(r)));
            })
            .expect("spawn the boot thread");
    }

    let mut engine: Option<EngineHandle> = None;
    let mut stopping = false;
    while let Ok(msg) = rx.recv() {
        match msg {
            Control::Signal if stopping => quit(exit::EXIT_OK),
            Control::Signal => {
                exit::log_shutting_down();
                stopping = true;
                state.set_stopping();
                let Some(mut e) = engine.take() else {
                    // A signal during the load: the line, then exit 0 at once.
                    quit(exit::EXIT_OK);
                };
                e.scheduler().begin_shutdown();
                std::thread::Builder::new()
                    .name("hivengine-watchdog".into())
                    .spawn(|| {
                        std::thread::sleep(Duration::from_secs(WATCHDOG_SECS));
                        exit::log_drain_deadline();
                        quit(exit::EXIT_OK);
                    })
                    .expect("spawn the watchdog");
                let tx = tx.clone();
                std::thread::Builder::new()
                    .name("hivengine-drain".into())
                    .spawn(move || {
                        e.shutdown_and_join();
                        drop(e);
                        let _ = tx.send(Control::Drained);
                    })
                    .expect("spawn the drain thread");
            }
            Control::Boot(r) => match *r {
                Ok(ready) => {
                    if stopping {
                        quit(exit::EXIT_OK);
                    }
                    {
                        let tx = tx.clone();
                        ready.engine.on_failure(move |m| {
                            let _ = tx.send(Control::EngineFailed(m));
                        });
                    }
                    if let Some(info) = ready.info {
                        state.set_boot_info(info);
                    }
                    state.set_ready(ready.kit.into_serving(ready.engine.scheduler()));
                    exit::log_model_ready(&args.served_id);
                    for l in &ready.lines {
                        eprintln!("{l}");
                    }
                    engine = Some(ready.engine);
                }
                Err(e) => {
                    state.set_stopping();
                    eprintln!("{}", e.line);
                    quit(e.code);
                }
            },
            Control::EngineFailed(m) => {
                // The engine thread has already answered its requests with 500s; new ones get a
                // 500 at once and the state reads `stopping`. Give the answers time to leave.
                state.set_stopping();
                exit::log_line(&format!(
                    "engine thread panicked: {m}; exiting with code {}",
                    exit::EXIT_ERR
                ));
                std::thread::sleep(Duration::from_millis(FLUSH_MS));
                quit(exit::EXIT_ERR);
            }
            Control::Drained => {
                std::thread::sleep(Duration::from_millis(FLUSH_MS));
                exit::log_stopped();
                quit(exit::EXIT_OK);
            }
        }
    }
    ExitCode::from(exit::EXIT_ERR)
}

/// Run `hivengine --serve` for an EmbeddingGemma 2 (`embedding_gemma2`) pack.
fn run_embedding_gemma2(args: ServeArgs) -> ExitCode {
    use crate::embed_core::{EmbedConfig, EmbedCore};
    use crate::http::embeddings::{EmbedAppState, embeddings_router};
    use crate::lazy_host::LazyHostConfig;

    // Header-only admission & memory bill check before binding the listener.
    let bill_params = model_embeddinggemma2::Eg2BillParams {
        disable_vision: args.disable_vision,
        disable_audio: args.disable_audio,
        ..model_embeddinggemma2::Eg2BillParams::text_only_8k()
    };
    let (_report, bill) = match model_embeddinggemma2::bill_dir(&args.model, bill_params) {
        Ok(ok) => ok,
        Err(e) => {
            exit::log_pack_refused(&e.to_string());
            return ExitCode::from(exit::EXIT_PACK_REFUSED);
        }
    };
    if let Err(e) = boot::check_bill(bill.total_bytes, args.max_resident_mem_bytes) {
        eprintln!("{}", e.line);
        return ExitCode::from(e.code);
    }

    let idle_unload =
        (args.idle_unload_secs > 0).then(|| Duration::from_secs(args.idle_unload_secs));
    let embed_cfg = EmbedConfig {
        model_dir: args.model.clone(),
        served_id: args.served_id.clone(),
        default_dimensions: args.dimensions,
        disable_vision: args.disable_vision,
        disable_audio: args.disable_audio,
        lazy: LazyHostConfig {
            lazy: args.lazy,
            idle_unload,
        },
    };
    let core = match EmbedCore::from_config(embed_cfg) {
        Ok(c) => Arc::new(c),
        Err(e) => {
            exit::log_pack_refused(&e);
            return ExitCode::from(exit::EXIT_PACK_REFUSED);
        }
    };

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(HTTP_THREADS)
        .thread_name("hivengine-embed-http")
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            exit::log_line(&format!("cannot start the HTTP runtime: {e}"));
            return ExitCode::from(exit::EXIT_ERR);
        }
    };
    install_panic_hook();

    let (sig_tx, sig_rx) = channel::<()>();
    for sig_kind in [SignalKind::terminate(), SignalKind::interrupt()] {
        match install_signal(&rt, sig_kind) {
            Ok(mut s) => {
                let tx = sig_tx.clone();
                rt.spawn(async move {
                    while s.recv().await.is_some() {
                        if tx.send(()).is_err() {
                            return;
                        }
                    }
                });
            }
            Err(e) => {
                exit::log_line(&format!("cannot install the signal handlers: {e}"));
                return ExitCode::from(exit::EXIT_ERR);
            }
        }
    }

    let listener = match rt.block_on(tokio::net::TcpListener::bind((args.host, args.port))) {
        Ok(l) => l,
        Err(e) => {
            exit::log_line(&format!(
                "cannot listen on {}:{}: {e}",
                args.host, args.port
            ));
            return ExitCode::from(exit::EXIT_ERR);
        }
    };
    exit::log_listening(&args.host.to_string(), args.port);

    let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
    let reaper_handle = idle_unload.map(|timeout| {
        let poll = (timeout / 2).clamp(Duration::from_millis(50), Duration::from_millis(250));
        let _guard = rt.enter();
        core.spawn_reaper(poll, shutdown_rx.clone())
    });

    let state = Arc::new(
        EmbedAppState::new(Arc::clone(&core), args.api_key.clone())
            .with_max_body_bytes(args.max_body_bytes()),
    );
    let app = embeddings_router(state);
    let server_handle = rt.spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                while !*shutdown_rx.borrow() {
                    if shutdown_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
    });

    if !args.lazy
        && let Err(e) = rt.block_on(core.warm_if_eager())
    {
        exit::log_line(&format!("eager embedding load failed: {e}"));
        let _ = shutdown_tx.send(true);
        quit(exit::EXIT_ERR);
    }
    exit::log_model_ready(&args.served_id);

    // Wait for first SIGTERM/SIGINT; a second signal exits immediately.
    if sig_rx.recv().is_ok() {
        exit::log_shutting_down();
        core.set_stopping();
        let _ = shutdown_tx.send(true);

        std::thread::Builder::new()
            .name("hivengine-watchdog".into())
            .spawn(|| {
                std::thread::sleep(Duration::from_secs(WATCHDOG_SECS));
                exit::log_drain_deadline();
                quit(exit::EXIT_OK);
            })
            .expect("spawn the watchdog");

        // Second signal handler while draining.
        std::thread::Builder::new()
            .name("hivengine-sig2".into())
            .spawn(move || {
                if sig_rx.recv().is_ok() {
                    quit(exit::EXIT_OK);
                }
            })
            .expect("spawn second-signal thread");

        rt.block_on(async {
            let _ = server_handle.await;
            if let Some(h) = reaper_handle {
                let _ = h.await;
            }
        });
        core.force_unload();
        exit::log_stopped();
        quit(exit::EXIT_OK);
    }

    ExitCode::from(exit::EXIT_ERR)
}

/// Run `hivengine --serve` for a standalone TTS pack (`PackKind::Kokoro` or `PackKind::Qwen3Tts`).
fn run_standalone_tts(args: ServeArgs, kind: boot::PackKind) -> ExitCode {
    use crate::http::speech::{SpeechAppState, speech_router};
    use crate::lazy_host::LazyHostConfig;
    use crate::tts_core::{TtsConfig, TtsCore};

    let is_qwen3 = kind == boot::PackKind::Qwen3Tts;
    let precision = args.tts_dtype.to_kokoro();
    let qwen3_vocoder_precision = args.qwen3_vocoder_precision();

    let required_bytes = if is_qwen3 {
        let adm = match tts_qwen3::admit_qwen3_tts_dir(&args.model) {
            Ok(adm) => adm,
            Err(e) => {
                exit::log_pack_refused(&e.to_string());
                return ExitCode::from(exit::EXIT_PACK_REFUSED);
            }
        };
        adm.bill(qwen3_vocoder_precision).total_metal_bytes
    } else {
        let adm = match tts_kokoro::admit_kokoro_dir(&args.model) {
            Ok(adm) => adm,
            Err(e) => {
                exit::log_pack_refused(&e.to_string());
                return ExitCode::from(exit::EXIT_PACK_REFUSED);
            }
        };
        adm.bill(precision).total_bytes
    };
    if let Err(e) = boot::check_bill(required_bytes, args.max_resident_mem_bytes) {
        eprintln!("{}", e.line);
        return ExitCode::from(e.code);
    }

    let idle_unload =
        (args.idle_unload_secs > 0).then(|| Duration::from_secs(args.idle_unload_secs));
    let default_voice = args.resolve_default_voice(is_qwen3);
    let tts_cfg = TtsConfig {
        model_dir: args.model.clone(),
        served_id: args.served_id.clone(),
        default_voice,
        default_speed: args.live_speed,
        precision,
        qwen3_vocoder_precision,
        stream_interval_secs: args.tts_stream_interval,
        lazy: LazyHostConfig {
            lazy: args.lazy,
            idle_unload,
        },
    };
    let core = match TtsCore::from_config(tts_cfg) {
        Ok(c) => Arc::new(c),
        Err(e) => {
            exit::log_pack_refused(&e);
            return ExitCode::from(exit::EXIT_PACK_REFUSED);
        }
    };

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(HTTP_THREADS)
        .thread_name("hivengine-tts-http")
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            exit::log_line(&format!("cannot start the HTTP runtime: {e}"));
            return ExitCode::from(exit::EXIT_ERR);
        }
    };
    install_panic_hook();

    let (sig_tx, sig_rx) = channel::<()>();
    for sig_kind in [SignalKind::terminate(), SignalKind::interrupt()] {
        match install_signal(&rt, sig_kind) {
            Ok(mut s) => {
                let tx = sig_tx.clone();
                rt.spawn(async move {
                    while s.recv().await.is_some() {
                        if tx.send(()).is_err() {
                            return;
                        }
                    }
                });
            }
            Err(e) => {
                exit::log_line(&format!("cannot install the signal handlers: {e}"));
                return ExitCode::from(exit::EXIT_ERR);
            }
        }
    }

    let listener = match rt.block_on(tokio::net::TcpListener::bind((args.host, args.port))) {
        Ok(l) => l,
        Err(e) => {
            exit::log_line(&format!(
                "cannot listen on {}:{}: {e}",
                args.host, args.port
            ));
            return ExitCode::from(exit::EXIT_ERR);
        }
    };
    exit::log_listening(&args.host.to_string(), args.port);

    let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
    let reaper_handle = idle_unload.map(|timeout| {
        let poll = (timeout / 2).clamp(Duration::from_millis(50), Duration::from_millis(250));
        let _guard = rt.enter();
        core.spawn_reaper(poll, shutdown_rx.clone())
    });

    let state = Arc::new(
        SpeechAppState::new(Arc::clone(&core), args.api_key.clone())
            .with_max_body_bytes(args.max_body_bytes()),
    );
    let app = speech_router(state);
    let server_handle = rt.spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                while !*shutdown_rx.borrow() {
                    if shutdown_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
    });

    if !args.lazy
        && let Err(e) = rt.block_on(core.warm_if_eager())
    {
        exit::log_line(&format!("eager Kokoro TTS load failed: {e}"));
        let _ = shutdown_tx.send(true);
        quit(exit::EXIT_ERR);
    }
    exit::log_model_ready(&args.served_id);

    if sig_rx.recv().is_ok() {
        exit::log_shutting_down();
        core.set_stopping();
        let _ = shutdown_tx.send(true);

        std::thread::Builder::new()
            .name("hivengine-watchdog".into())
            .spawn(|| {
                std::thread::sleep(Duration::from_secs(WATCHDOG_SECS));
                exit::log_drain_deadline();
                quit(exit::EXIT_OK);
            })
            .expect("spawn the watchdog");

        std::thread::Builder::new()
            .name("hivengine-sig2".into())
            .spawn(move || {
                if sig_rx.recv().is_ok() {
                    quit(exit::EXIT_OK);
                }
            })
            .expect("spawn second-signal thread");

        rt.block_on(async {
            let _ = server_handle.await;
            if let Some(h) = reaper_handle {
                let _ = h.await;
            }
        });
        core.force_unload();
        exit::log_stopped();
        quit(exit::EXIT_OK);
    }

    ExitCode::from(exit::EXIT_ERR)
}

/// Run `hivengine --serve --voice-live` for the 4-model Live Voice bundle
/// (Silero VAD + Smart-Turn v3 + Parakeet-TDT-0.6B-v2 + Kokoro-82M).
fn run_voice_live(args: ServeArgs) -> ExitCode {
    use crate::lazy_host::LazyHostConfig;
    use crate::voice_live::{LiveVoiceAppState, LiveVoiceConfig, LiveVoiceCore, live_voice_router};

    let (Some(vad_dir), Some(turn_dir), Some(asr_dir), Some(tts_dir)) = (
        args.vad.as_deref(),
        args.turn.as_deref(),
        args.asr.as_deref(),
        args.tts.as_deref(),
    ) else {
        exit::log_line("--voice-live requires --vad, --turn, --asr, and --tts");
        return ExitCode::from(exit::EXIT_USAGE);
    };

    let bill = match crate::preflight::bill_voice_live(
        vad_dir,
        turn_dir,
        args.livekit_eot.as_deref(),
        asr_dir,
        tts_dir,
        args.tts_dtype_explicit.then_some(args.tts_dtype),
    ) {
        Ok(b) => b,
        Err(e) => {
            exit::log_pack_refused(&e);
            return ExitCode::from(exit::EXIT_PACK_REFUSED);
        }
    };
    if let Err(e) = boot::check_bill(bill.total_bytes, args.max_resident_mem_bytes) {
        eprintln!("{}", e.line);
        return ExitCode::from(e.code);
    }

    let is_qwen3 = bill.is_qwen3_tts;
    let default_voice = args.resolve_default_voice(is_qwen3);
    let qwen3_vocoder_precision = args.qwen3_vocoder_precision();

    let idle_unload =
        (args.idle_unload_secs > 0).then(|| Duration::from_secs(args.idle_unload_secs));
    let voice_cfg = LiveVoiceConfig {
        vad_dir: vad_dir.to_path_buf(),
        turn_dir: turn_dir.to_path_buf(),
        livekit_eot_dir: args.livekit_eot.clone(),
        asr_dir: asr_dir.to_path_buf(),
        tts_dir: tts_dir.to_path_buf(),
        served_id: args.served_id.clone(),
        default_voice,
        default_speed: args.live_speed,
        tts_precision: args.tts_dtype.to_kokoro(),
        qwen3_vocoder_precision,
        tts_stream_interval_secs: args.tts_stream_interval,
        trace_path: None,
        lazy: LazyHostConfig {
            lazy: args.lazy,
            idle_unload,
        },
    };
    let core = match LiveVoiceCore::from_config(voice_cfg) {
        Ok(c) => Arc::new(c),
        Err(e) => {
            exit::log_pack_refused(&e);
            return ExitCode::from(exit::EXIT_PACK_REFUSED);
        }
    };

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(HTTP_THREADS)
        .thread_name("hivengine-voice-http")
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            exit::log_line(&format!("cannot start the HTTP runtime: {e}"));
            return ExitCode::from(exit::EXIT_ERR);
        }
    };
    install_panic_hook();

    let (sig_tx, sig_rx) = channel::<()>();
    for sig_kind in [SignalKind::terminate(), SignalKind::interrupt()] {
        match install_signal(&rt, sig_kind) {
            Ok(mut s) => {
                let tx = sig_tx.clone();
                rt.spawn(async move {
                    while s.recv().await.is_some() {
                        if tx.send(()).is_err() {
                            return;
                        }
                    }
                });
            }
            Err(e) => {
                exit::log_line(&format!("cannot install the signal handlers: {e}"));
                return ExitCode::from(exit::EXIT_ERR);
            }
        }
    }

    let listener = match rt.block_on(tokio::net::TcpListener::bind((args.host, args.port))) {
        Ok(l) => l,
        Err(e) => {
            exit::log_line(&format!(
                "cannot listen on {}:{}: {e}",
                args.host, args.port
            ));
            return ExitCode::from(exit::EXIT_ERR);
        }
    };
    exit::log_listening(&args.host.to_string(), args.port);

    let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
    let reaper_handle = idle_unload.map(|timeout| {
        let poll = (timeout / 2).clamp(Duration::from_millis(50), Duration::from_millis(250));
        let _guard = rt.enter();
        core.spawn_reaper(poll, shutdown_rx.clone())
    });

    let state = Arc::new(
        LiveVoiceAppState::new(Arc::clone(&core), args.api_key.clone())
            .with_max_body_bytes(args.max_body_bytes()),
    );
    let app = live_voice_router(state);
    let server_handle = rt.spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                while !*shutdown_rx.borrow() {
                    if shutdown_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
    });

    if !args.lazy
        && let Err(e) = rt.block_on(core.warm_if_eager())
    {
        exit::log_line(&format!("eager Live Voice load failed: {e}"));
        let _ = shutdown_tx.send(true);
        quit(exit::EXIT_ERR);
    }
    exit::log_model_ready(&args.served_id);

    if sig_rx.recv().is_ok() {
        exit::log_shutting_down();
        core.set_stopping();
        let _ = shutdown_tx.send(true);

        std::thread::Builder::new()
            .name("hivengine-watchdog".into())
            .spawn(|| {
                std::thread::sleep(Duration::from_secs(WATCHDOG_SECS));
                exit::log_drain_deadline();
                quit(exit::EXIT_OK);
            })
            .expect("spawn the watchdog");

        std::thread::Builder::new()
            .name("hivengine-sig2".into())
            .spawn(move || {
                if sig_rx.recv().is_ok() {
                    quit(exit::EXIT_OK);
                }
            })
            .expect("spawn second-signal thread");

        rt.block_on(async {
            let _ = server_handle.await;
            if let Some(h) = reaper_handle {
                let _ = h.await;
            }
        });
        core.force_unload();
        exit::log_stopped();
        quit(exit::EXIT_OK);
    }

    ExitCode::from(exit::EXIT_ERR)
}
