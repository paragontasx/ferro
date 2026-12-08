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
    Menu(crate::menubar::MenuCommand),
    Boot {
        generation: u64,
        result: Box<Result<Ready, BootError>>,
    },
    Drained,
    UnloadDone,
    /// The engine thread panicked (S3): its message.
    EngineFailed(String),
}

enum AfterBoot {
    Pause,
    Load(Box<ServeArgs>),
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
                    "--prefix-cache-disk is only supported for Inkling 2 and Qwen4 packs in this build"
                )
            );
            return ExitCode::from(exit::EXIT_USAGE);
        }
        return run_voice_live(args);
    }
    // Standalone `--tts-tier` without `--model`: resolve local TTS pack directory first.
    let mut args = args;
    if args.model.as_os_str().is_empty() && args.tts_tier_explicit {
        match boot::resolve_tts_tier_path(args.tts_tier, None, args.max_resident_mem_bytes) {
            Ok((path, resolved_tier)) => {
                exit::log_line(&format!(
                    "selected TTS tier {} -> {}",
                    resolved_tier.as_str(),
                    path.display()
                ));
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    args.served_id = name.to_owned();
                }
                args.model = path;
            }
            Err(e) => {
                exit::log_pack_refused(&e);
                return ExitCode::from(exit::EXIT_PACK_REFUSED);
            }
        }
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
    if matches!(
        kind,
        boot::PackKind::Kokoro | boot::PackKind::Qwen3Tts | boot::PackKind::Drama3Tts
    ) {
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

    let menubar_enabled = crate::menubar::should_enable_menubar(&args, kind);
    if menubar_enabled {
        let (menu_tx, menu_rx) = channel::<crate::menubar::MenuCommand>();
        let bridge = Arc::new(crate::menubar::MenubarBridge::new(
            args.clone(),
            Arc::clone(&state),
            menu_tx,
        ));
        // Forward menu commands into the unified control channel.
        {
            let ctrl_tx = tx.clone();
            std::thread::Builder::new()
                .name("hivengine-menu-fwd".into())
                .spawn(move || {
                    while let Ok(cmd) = menu_rx.recv() {
                        if ctrl_tx.send(Control::Menu(cmd)).is_err() {
                            break;
                        }
                    }
                })
                .expect("spawn menu forwarder");
        }

        let exit_code = Arc::new(std::sync::atomic::AtomicU8::new(exit::EXIT_OK));
        let exit_code_bg = Arc::clone(&exit_code);
        let bridge_bg = Arc::clone(&bridge);
        let ctrl_handle = std::thread::Builder::new()
            .name("hivengine-ctrl".into())
            .spawn(move || {
                let code = run_control_loop(args, kind, state, metrics, tx, rx, Some(bridge_bg));
                exit_code_bg.store(code, std::sync::atomic::Ordering::Release);
                crate::menubar::stop_event_loop();
            })
            .expect("spawn control thread");

        // Block thread 0 (macOS main thread) running the native AppKit menu bar until exit.
        crate::menubar::run_event_loop(bridge);
        let _ = ctrl_handle.join();
        let _ = std::io::stderr().flush();
        let _ = std::io::stdout().flush();
        return ExitCode::from(exit_code.load(std::sync::atomic::Ordering::Acquire));
    }

    let code = run_control_loop(args, kind, state, metrics, tx, rx, None);
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
    ExitCode::from(code)
}

fn spawn_boot_thread(
    args: ServeArgs,
    kind: boot::PackKind,
    metrics: Arc<Metrics>,
    tx: Sender<Control>,
    generation: u64,
) {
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
            let _ = tx.send(Control::Boot {
                generation,
                result: Box::new(r),
            });
        })
        .expect("spawn the boot thread");
}

fn run_control_loop(
    initial_args: ServeArgs,
    initial_kind: boot::PackKind,
    state: Arc<AppState>,
    metrics: Arc<Metrics>,
    tx: Sender<Control>,
    rx: std::sync::mpsc::Receiver<Control>,
    bridge: Option<Arc<crate::menubar::MenubarBridge>>,
) -> u8 {
    let notify_ui = |b: &Option<Arc<crate::menubar::MenubarBridge>>| {
        if b.is_some() {
            crate::menubar::notify();
        }
    };

    let mut active_args = initial_args;
    let mut generation: u64 = 1;
    let mut is_initial_boot = true;
    let mut boot_in_flight = true;
    let mut unloading = false;
    let mut engine: Option<EngineHandle> = None;
    let mut stopping = false;
    let mut pending_load: Option<ServeArgs> = None;
    let mut pending_after_boot: Option<AfterBoot> = None;

    spawn_boot_thread(
        active_args.clone(),
        initial_kind,
        Arc::clone(&metrics),
        tx.clone(),
        generation,
    );

    let start_reload = |new_args: ServeArgs,
                        active_args: &mut ServeArgs,
                        generation: &mut u64,
                        is_initial_boot: &mut bool,
                        boot_in_flight: &mut bool|
     -> Result<(), String> {
        let kind = boot::check_pack(&new_args.model).map_err(|e| e.line)?;
        boot::check_prefix_disk(&new_args, kind, std::env::var_os("HOME").as_deref())
            .map_err(|e| e.line)?;
        *active_args = new_args.clone();
        *is_initial_boot = false;
        *generation += 1;
        *boot_in_flight = true;
        if let Some(ref b) = bridge {
            b.set_live_args(&new_args);
            b.set_transition(Some(crate::menubar::MenuTransition::Starting));
        }
        state.begin_reload(&new_args);
        exit::log_line(&format!(
            "loading {} ({} slots × {} ctx)",
            new_args.served_id, new_args.max_concurrent, new_args.ctx_size
        ));
        spawn_boot_thread(
            new_args,
            kind,
            Arc::clone(&metrics),
            tx.clone(),
            *generation,
        );
        notify_ui(&bridge);
        Ok(())
    };

    let begin_exit =
        |stopping: &mut bool, engine: &mut Option<EngineHandle>, unloading: bool| -> Option<u8> {
            if *stopping {
                return Some(exit::EXIT_OK);
            }
            exit::log_shutting_down();
            *stopping = true;
            state.set_stopping();
            if let Some(ref b) = bridge {
                b.set_transition(Some(crate::menubar::MenuTransition::Pausing));
            }
            notify_ui(&bridge);
            if let Some(mut e) = engine.take() {
                state.clear_serving();
                e.scheduler().begin_shutdown();
                std::thread::Builder::new()
                    .name("hivengine-watchdog".into())
                    .spawn(|| {
                        std::thread::sleep(Duration::from_secs(WATCHDOG_SECS));
                        exit::log_drain_deadline();
                        crate::menubar::stop_event_loop();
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
                None
            } else if unloading {
                std::thread::Builder::new()
                    .name("hivengine-watchdog".into())
                    .spawn(|| {
                        std::thread::sleep(Duration::from_secs(WATCHDOG_SECS));
                        exit::log_drain_deadline();
                        crate::menubar::stop_event_loop();
                        quit(exit::EXIT_OK);
                    })
                    .expect("spawn the watchdog");
                None
            } else {
                // Signal/Quit during initial load or while paused: exit 0 at once.
                Some(exit::EXIT_OK)
            }
        };

    let begin_unload_for_pause_or_switch =
        |engine: &mut Option<EngineHandle>,
         unloading: &mut bool,
         tr: crate::menubar::MenuTransition| {
            if let Some(mut e) = engine.take() {
                *unloading = true;
                state.set_stopping();
                state.clear_serving();
                if let Some(ref b) = bridge {
                    b.set_transition(Some(tr));
                }
                notify_ui(&bridge);
                e.scheduler().begin_shutdown();
                let tx = tx.clone();
                std::thread::Builder::new()
                    .name("hivengine-unload".into())
                    .spawn(move || {
                        e.shutdown_and_join();
                        drop(e);
                        let _ = tx.send(Control::UnloadDone);
                    })
                    .expect("spawn the unload thread");
            }
        };

    while let Ok(msg) = rx.recv() {
        match msg {
            Control::Signal | Control::Menu(crate::menubar::MenuCommand::Quit) => {
                if let Some(code) = begin_exit(&mut stopping, &mut engine, unloading) {
                    if bridge.is_some() {
                        return code;
                    }
                    quit(code);
                }
            }
            Control::Menu(crate::menubar::MenuCommand::Pause) => {
                if stopping {
                    continue;
                }
                pending_load = None;
                if engine.is_some() {
                    pending_after_boot = None;
                    begin_unload_for_pause_or_switch(
                        &mut engine,
                        &mut unloading,
                        crate::menubar::MenuTransition::Pausing,
                    );
                } else if boot_in_flight {
                    pending_after_boot = Some(AfterBoot::Pause);
                    state.set_stopping();
                    if let Some(ref b) = bridge {
                        b.set_transition(Some(crate::menubar::MenuTransition::Pausing));
                    }
                    notify_ui(&bridge);
                } else if !unloading {
                    state.set_paused(None);
                    if let Some(ref b) = bridge {
                        b.set_transition(None);
                    }
                    notify_ui(&bridge);
                }
            }
            Control::Menu(crate::menubar::MenuCommand::Load(new_args)) => {
                if stopping {
                    continue;
                }
                if engine.is_some() {
                    pending_load = Some(*new_args);
                    begin_unload_for_pause_or_switch(
                        &mut engine,
                        &mut unloading,
                        crate::menubar::MenuTransition::Switching,
                    );
                } else if boot_in_flight {
                    pending_after_boot = Some(AfterBoot::Load(new_args));
                    state.set_stopping();
                    if let Some(ref b) = bridge {
                        b.set_transition(Some(crate::menubar::MenuTransition::Switching));
                    }
                    notify_ui(&bridge);
                } else if unloading {
                    pending_load = Some(*new_args);
                } else if let Err(err_line) = start_reload(
                    *new_args,
                    &mut active_args,
                    &mut generation,
                    &mut is_initial_boot,
                    &mut boot_in_flight,
                ) {
                    eprintln!("{err_line}");
                    state.set_paused(Some(err_line));
                    if let Some(ref b) = bridge {
                        b.set_transition(None);
                    }
                    notify_ui(&bridge);
                }
            }
            Control::UnloadDone => {
                unloading = false;
                if stopping {
                    std::thread::sleep(Duration::from_millis(FLUSH_MS));
                    exit::log_stopped();
                    if bridge.is_some() {
                        return exit::EXIT_OK;
                    }
                    quit(exit::EXIT_OK);
                }
                if let Some(next_args) = pending_load.take() {
                    if let Err(err_line) = start_reload(
                        next_args,
                        &mut active_args,
                        &mut generation,
                        &mut is_initial_boot,
                        &mut boot_in_flight,
                    ) {
                        eprintln!("{err_line}");
                        state.set_paused(Some(err_line));
                        if let Some(ref b) = bridge {
                            b.set_transition(None);
                        }
                        notify_ui(&bridge);
                    }
                } else {
                    state.set_paused(None);
                    if let Some(ref b) = bridge {
                        b.set_transition(None);
                    }
                    exit::log_line("model paused (weights unloaded; 0 GiB GPU RAM)");
                    notify_ui(&bridge);
                }
            }
            Control::Boot {
                generation: boot_gen,
                result,
            } => {
                if boot_gen != generation {
                    if let Ok(mut stale) = *result {
                        stale.engine.shutdown_and_join();
                    }
                    continue;
                }
                boot_in_flight = false;
                if stopping {
                    if let Ok(mut ready) = *result {
                        ready.engine.shutdown_and_join();
                    }
                    if bridge.is_some() {
                        return exit::EXIT_OK;
                    }
                    quit(exit::EXIT_OK);
                }
                if let Some(after) = pending_after_boot.take() {
                    if let Ok(mut ready) = *result {
                        ready.engine.shutdown_and_join();
                        drop(ready);
                    }
                    match after {
                        AfterBoot::Pause => {
                            state.set_paused(None);
                            if let Some(ref b) = bridge {
                                b.set_transition(None);
                            }
                            exit::log_line("model paused (weights unloaded; 0 GiB GPU RAM)");
                            notify_ui(&bridge);
                        }
                        AfterBoot::Load(next_args) => {
                            if let Err(err_line) = start_reload(
                                *next_args,
                                &mut active_args,
                                &mut generation,
                                &mut is_initial_boot,
                                &mut boot_in_flight,
                            ) {
                                eprintln!("{err_line}");
                                state.set_paused(Some(err_line));
                                if let Some(ref b) = bridge {
                                    b.set_transition(None);
                                }
                                notify_ui(&bridge);
                            }
                        }
                    }
                    continue;
                }
                match *result {
                    Ok(ready) => {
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
                        exit::log_model_ready(&active_args.served_id);
                        for l in &ready.lines {
                            eprintln!("{l}");
                        }
                        engine = Some(ready.engine);
                        if let Some(ref b) = bridge {
                            b.set_live_args(&active_args);
                            b.set_transition(None);
                        }
                        notify_ui(&bridge);
                    }
                    Err(e) => {
                        eprintln!("{}", e.line);
                        if !is_initial_boot && bridge.is_some() {
                            state.set_paused(Some(e.line));
                            if let Some(ref b) = bridge {
                                b.set_transition(None);
                            }
                            notify_ui(&bridge);
                        } else {
                            state.set_stopping();
                            if bridge.is_some() {
                                return e.code;
                            }
                            quit(e.code);
                        }
                    }
                }
            }
            Control::EngineFailed(m) => {
                // The engine thread has already answered its requests with 500s; new ones get a
                // 500 at once and the state reads `stopping`. Give the answers time to leave.
                state.set_stopping();
                exit::log_line(&format!(
                    "engine thread panicked: {m}; exiting with code {}",
                    exit::EXIT_ERR
                ));
                std::thread::sleep(Duration::from_millis(FLUSH_MS));
                if bridge.is_some() {
                    return exit::EXIT_ERR;
                }
                quit(exit::EXIT_ERR);
            }
            Control::Drained => {
                std::thread::sleep(Duration::from_millis(FLUSH_MS));
                exit::log_stopped();
                if bridge.is_some() {
                    return exit::EXIT_OK;
                }
                quit(exit::EXIT_OK);
            }
        }
    }
    exit::EXIT_ERR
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

/// Run `hivengine --serve` for a standalone TTS pack (`PackKind::Drama3Tts`, `PackKind::Qwen3Tts`, or `PackKind::Kokoro`).
fn run_standalone_tts(args: ServeArgs, kind: boot::PackKind) -> ExitCode {
    use crate::http::speech::{SpeechAppState, speech_router};
    use crate::lazy_host::LazyHostConfig;
    use crate::tts_core::{TtsConfig, TtsCore};

    let tts_kind = match kind {
        boot::PackKind::Drama3Tts => boot::TtsKind::Drama3,
        boot::PackKind::Qwen3Tts => boot::TtsKind::Qwen3Tts,
        _ => boot::TtsKind::Kokoro,
    };
    let precision = args.tts_dtype.to_kokoro();
    let qwen3_vocoder_precision = args.qwen3_vocoder_precision();

    let required_bytes = match tts_kind {
        boot::TtsKind::Drama3 => {
            let adm = match tts_drama3::admit_drama3_dir(&args.model) {
                Ok(adm) => adm,
                Err(e) => {
                    exit::log_pack_refused(&e.to_string());
                    return ExitCode::from(exit::EXIT_PACK_REFUSED);
                }
            };
            adm.bill.live_gpu_bytes()
        }
        boot::TtsKind::Qwen3Tts => {
            let adm = match tts_qwen3::admit_qwen3_tts_dir(&args.model) {
                Ok(adm) => adm,
                Err(e) => {
                    exit::log_pack_refused(&e.to_string());
                    return ExitCode::from(exit::EXIT_PACK_REFUSED);
                }
            };
            adm.bill(qwen3_vocoder_precision).total_metal_bytes
        }
        boot::TtsKind::Kokoro => {
            let adm = match tts_kokoro::admit_kokoro_dir(&args.model) {
                Ok(adm) => adm,
                Err(e) => {
                    exit::log_pack_refused(&e.to_string());
                    return ExitCode::from(exit::EXIT_PACK_REFUSED);
                }
            };
            adm.bill(precision).total_bytes
        }
    };
    if let Err(e) = boot::check_bill(required_bytes, args.max_resident_mem_bytes) {
        eprintln!("{}", e.line);
        return ExitCode::from(e.code);
    }

    let idle_unload =
        (args.idle_unload_secs > 0).then(|| Duration::from_secs(args.idle_unload_secs));
    let default_voice = args.resolve_default_voice_for_kind(tts_kind);
    let stream_interval_secs = args.resolve_tts_stream_interval(tts_kind);
    let tts_cfg = TtsConfig {
        model_dir: args.model.clone(),
        served_id: args.served_id.clone(),
        default_voice,
        default_speed: args.live_speed,
        precision,
        qwen3_vocoder_precision,
        stream_interval_secs,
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

/// Run `hivengine --serve --voice-live` for the Live Voice bundle
/// (Silero VAD + Smart-Turn v3/v3.2 + optional LiveKit EOT + Parakeet-TDT + Drama 3 / Qwen3-TTS / Kokoro-82M).
fn run_voice_live(args: ServeArgs) -> ExitCode {
    use crate::lazy_host::LazyHostConfig;
    use crate::voice_live::{LiveVoiceAppState, LiveVoiceConfig, LiveVoiceCore, live_voice_router};

    let (Some(vad_dir), Some(turn_dir), Some(asr_dir)) = (
        args.vad.as_deref(),
        args.turn.as_deref(),
        args.asr.as_deref(),
    ) else {
        exit::log_line("--voice-live requires --vad, --turn, --asr, and --tts (or --tts-tier)");
        return ExitCode::from(exit::EXIT_USAGE);
    };

    let tts_dir_owned = match boot::resolve_tts_tier_path(
        args.tts_tier,
        args.tts.as_deref(),
        args.max_resident_mem_bytes,
    ) {
        Ok((path, resolved_tier)) => {
            if args.tts.is_none() {
                exit::log_line(&format!(
                    "selected TTS tier {} -> {}",
                    resolved_tier.as_str(),
                    path.display()
                ));
            }
            path
        }
        Err(e) => {
            exit::log_pack_refused(&e);
            return ExitCode::from(exit::EXIT_PACK_REFUSED);
        }
    };
    let tts_dir = tts_dir_owned.as_path();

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

    let default_voice = args.resolve_default_voice_for_kind(bill.tts_kind);
    let tts_stream_interval_secs = args.resolve_tts_stream_interval(bill.tts_kind);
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
        tts_stream_interval_secs,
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
