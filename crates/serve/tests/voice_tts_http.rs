#![forbid(unsafe_code)]
//! Unit and real-pack integration tests for:
//! - Kokoro-82M standalone serving (`PackKind::Kokoro`, `admit`, `preflight`, `POST /v1/audio/speech`,
//!   `--lazy` + `--idle-unload-secs`)
//! - 4-model Live Voice serving (`--voice-live`: Silero VAD + Smart-Turn v3 + Parakeet-TDT-0.6B-v2 +
//!   Kokoro-82M over `/ws` + `/v1/audio/speech`)

use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, UNIX_EPOCH};

use axum::body::Bytes;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use serve::boot::{PackKind, is_kokoro_pack, is_qwen3_tts_pack, pack_kind};
use serve::cli::{
    CliError, DEFAULT_LIVE_SPEED, DEFAULT_LIVE_VOICE, DEFAULT_QWEN3_VOICE,
    DEFAULT_TTS_STREAM_INTERVAL_SECS, MAX_LIVE_SPEED, MAX_TTS_STREAM_INTERVAL_SECS, MIN_LIVE_SPEED,
    MIN_TTS_STREAM_INTERVAL_SECS, TtsDtype, parse_serve_with_env,
};
use serve::exit::EXIT_USAGE;
use serve::http::speech::{SpeechAppState, parse_speech_body, speech_router};
use serve::http::ws_voice::SayRequest;
use serve::lazy_host::LazyHostConfig;
use serve::tts_core::{SpeechInputFormat, SpeechResponseFormat, TtsConfig, TtsCore};
use serve::voice_live::{
    BARGE_IN_MIN_HITS, DUAL_EOT_STAGE1_SILENCE_CHUNKS, DUAL_EOT_STAGE2_SILENCE_CHUNKS,
    DualStage1Decision, EarChunkAction, LIVEKIT_RECENT_TURNS_CAP, LiveEarMachine,
    LiveVoiceAppState, LiveVoiceConfig, LiveVoiceCore, MAX_SILENCE_CHUNKS, ONSET_MIN_HITS,
    PRE_ROLL_CHUNKS, QueuedUtterance, SAY_COALESCE_MAX_CHARS, SHORT_LINE_LEAD_SILENCE_SAMPLES,
    SPEAKING_ROLL_CHUNKS, STAGE1_LONG_TURN_SAMPLES, STAGE1_LONG_TURN_SILENCE_CHUNKS,
    STAGE1_SILENCE_CHUNKS, STAGE2_SILENCE_CHUNKS, Stage1Decision, VAD_CHUNK_MS, VAD_CHUNK_SAMPLES,
    VOICE_TRACE_SOURCE, VoiceTraceWriter, apply_short_line_lead_silence, build_livekit_context,
    count_spoken_words, format_utc_iso8601, has_dangling_tail, live_voice_router,
    pop_coalesced_utterance, push_recent_turn, resolve_line_speed, resolve_line_voice,
    short_line_lead_silence_samples, trim_silence_for_asr,
};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tts_kokoro::KokoroPrecision;
use tts_qwen3::VocoderPrecision;
use voice_ear_vad::{LIVEKIT_DEFAULT_EN_THRESHOLD, TurnMessage};

const BIN: &str = env!("CARGO_BIN_EXE_hivengine");

fn empty_env(_: &str) -> Option<String> {
    None
}

// ---------------------------------------------------------------------------
// 1. CLI parsing tests for Kokoro standalone & --voice-live (unconditional)
// ---------------------------------------------------------------------------

#[test]
fn kokoro_and_voice_live_cli_flags_defaults_clamping_and_validation() {
    // Standalone Kokoro / default flags.
    let def = parse_serve_with_env(
        &["--serve", "--model", "/m/kokoro", "--port", "8997"],
        empty_env,
    )
    .expect("minimal serve flags");
    assert_eq!(def.live_voice, DEFAULT_LIVE_VOICE);
    assert!((def.live_speed - DEFAULT_LIVE_SPEED).abs() < 1e-6);
    assert_eq!(def.tts_dtype, TtsDtype::Bf16);
    assert!(!def.voice_live);
    assert!(def.vad.is_none());
    assert!(def.turn.is_none());
    assert!(def.asr.is_none());
    assert!(def.tts.is_none());

    // Explicit Kokoro flags + speed clamping into 0.5..=2.0.
    let low_speed = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m/kokoro",
            "--port",
            "8997",
            "--live-voice",
            "af_heart:0.6,af_bella:0.4",
            "--live-speed",
            "0.25",
            "--tts-dtype",
            "f32",
            "--lazy",
            "--idle-unload-secs",
            "45",
        ],
        empty_env,
    )
    .expect("kokoro flags parse");
    assert_eq!(low_speed.live_voice, "af_heart:0.6,af_bella:0.4");
    assert!((low_speed.live_speed - MIN_LIVE_SPEED).abs() < 1e-6);
    assert_eq!(low_speed.tts_dtype, TtsDtype::F32);
    assert!(low_speed.lazy);
    assert_eq!(low_speed.idle_unload_secs, 45);

    let high_speed = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m/kokoro",
            "--port",
            "8997",
            "--live-speed",
            "3.5",
        ],
        empty_env,
    )
    .expect("high speed clamps");
    assert!((high_speed.live_speed - MAX_LIVE_SPEED).abs() < 1e-6);

    // Invalid speed / dtype / voice rejected.
    for bad in ["0", "-1.0", "NaN", "inf", "fast", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8997",
                "--live-speed",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(err, CliError::BadValue("--live-speed".to_owned()));
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    let err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8997",
            "--tts-dtype",
            "fp16",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::BadValue("--tts-dtype".to_owned()));

    let err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--port",
            "8997",
            "--live-voice",
            "af_heart:badweight",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::BadValue("--live-voice".to_owned()));

    // --voice-live without --model succeeds when all 4 dirs are provided.
    let live = parse_serve_with_env(
        &[
            "--serve",
            "--voice-live",
            "--vad",
            "/p/silero",
            "--turn",
            "/p/smart-turn",
            "--asr",
            "/p/parakeet",
            "--tts",
            "/p/kokoro",
            "--port",
            "8998",
            "--live-voice",
            "af_heart",
            "--live-speed",
            "1.05",
            "--tts-dtype",
            "bf16",
            "--lazy",
            "--idle-unload-secs",
            "120",
        ],
        empty_env,
    )
    .expect("voice-live without --model must parse");
    assert!(live.voice_live);
    assert_eq!(live.served_id, "voice-live");
    assert_eq!(live.vad.as_deref(), Some(Path::new("/p/silero")));
    assert_eq!(live.turn.as_deref(), Some(Path::new("/p/smart-turn")));
    assert_eq!(live.asr.as_deref(), Some(Path::new("/p/parakeet")));
    assert_eq!(live.tts.as_deref(), Some(Path::new("/p/kokoro")));
    assert_eq!(live.live_voice, "af_heart");
    assert!((live.live_speed - 1.05).abs() < 1e-6);
    assert!(live.lazy);
    assert_eq!(live.idle_unload_secs, 120);

    // Missing any of --vad/--turn/--asr/--tts in --voice-live fails cleanly.
    for (missing, argv) in [
        (
            "--vad",
            &[
                "--serve",
                "--voice-live",
                "--turn",
                "/t",
                "--asr",
                "/a",
                "--tts",
                "/k",
                "--port",
                "8998",
            ][..],
        ),
        (
            "--turn",
            &[
                "--serve",
                "--voice-live",
                "--vad",
                "/v",
                "--asr",
                "/a",
                "--tts",
                "/k",
                "--port",
                "8998",
            ],
        ),
        (
            "--asr",
            &[
                "--serve",
                "--voice-live",
                "--vad",
                "/v",
                "--turn",
                "/t",
                "--tts",
                "/k",
                "--port",
                "8998",
            ],
        ),
        (
            "--tts",
            &[
                "--serve",
                "--voice-live",
                "--vad",
                "/v",
                "--turn",
                "/t",
                "--asr",
                "/a",
                "--port",
                "8998",
            ],
        ),
    ] {
        let err = parse_serve_with_env(argv, empty_env).unwrap_err();
        assert_eq!(err, CliError::BadValue(missing.to_owned()));
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // Passing --vad without --voice-live is rejected.
    let err = parse_serve_with_env(
        &["--serve", "--model", "/m", "--vad", "/v", "--port", "8998"],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::BadValue("--vad".to_owned()));
}

#[test]
fn pack_kind_auto_detects_kokoro_without_affecting_inkling_or_eg2() {
    let dir = TempDir::new().unwrap();
    // Missing model file -> not Kokoro.
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"istftnet": {}, "plbert": {}}"#,
    )
    .unwrap();
    assert!(!is_kokoro_pack(dir.path()));
    assert!(pack_kind(dir.path()).is_err());

    // Adding kokoro-v1_0.safetensors -> PackKind::Kokoro.
    std::fs::write(dir.path().join("kokoro-v1_0.safetensors"), b"").unwrap();
    assert!(is_kokoro_pack(dir.path()));
    assert_eq!(pack_kind(dir.path()).unwrap(), PackKind::Kokoro);

    // Inkling and EmbeddingGemma 2 continue to detect as before.
    let ink = TempDir::new().unwrap();
    std::fs::write(
        ink.path().join("config.json"),
        r#"{"model_type":"inkling2_loop"}"#,
    )
    .unwrap();
    assert_eq!(pack_kind(ink.path()).unwrap(), PackKind::Inkling2);

    let eg2 = TempDir::new().unwrap();
    std::fs::write(
        eg2.path().join("config.json"),
        r#"{"model_type":"embedding_gemma2"}"#,
    )
    .unwrap();
    assert_eq!(pack_kind(eg2.path()).unwrap(), PackKind::EmbeddingGemma2);
}

#[test]
fn speech_body_parser_handles_defaults_and_rejects_bad_fields() {
    let ok = parse_speech_body(&Bytes::from_static(br#"{"input":"Hello world"}"#)).unwrap();
    assert_eq!(ok.req.input, "Hello world");
    assert_eq!(ok.req.response_format, SpeechResponseFormat::Wav);
    assert_eq!(ok.req.input_format, SpeechInputFormat::Text);
    assert!(ok.req.normalize);
    assert!(ok.req.voice.is_none());
    assert!(ok.req.speed.is_none());
    assert!(ok.req.seed.is_none());

    let custom = parse_speech_body(&Bytes::from_static(
        r#"{"input":"həlˈO","model":"kokoro","voice":"af_heart:0.7,af_bella:0.3","speed":4.0,"seed":42,"response_format":"pcm","input_format":"phonemes","normalize":false}"#.as_bytes(),
    ))
    .unwrap();
    assert_eq!(custom.model.as_deref(), Some("kokoro"));
    assert_eq!(
        custom.req.voice.as_deref(),
        Some("af_heart:0.7,af_bella:0.3")
    );
    assert!((custom.req.speed.unwrap() - MAX_LIVE_SPEED).abs() < 1e-6);
    assert_eq!(custom.req.seed, Some(42));
    assert_eq!(custom.req.response_format, SpeechResponseFormat::Pcm);
    assert_eq!(custom.req.input_format, SpeechInputFormat::Phonemes);
    assert!(!custom.req.normalize);

    let zero_seed = parse_speech_body(&Bytes::from_static(br#"{"input":"hi","seed":0}"#)).unwrap();
    assert_eq!(zero_seed.req.seed, Some(0));
    let null_seed =
        parse_speech_body(&Bytes::from_static(br#"{"input":"hi","seed":null}"#)).unwrap();
    assert_eq!(null_seed.req.seed, None);

    for bad in [
        r#"{}"#,
        r#"{"input":""}"#,
        r#"{"input":"hi","response_format":"mp3"}"#,
        r#"{"input":"hi","input_format":"ssml"}"#,
        r#"{"input":"hi","speed":-1}"#,
        r#"{"input":"hi","normalize":"yes"}"#,
        r#"{"input":"hi","seed":-1}"#,
        r#"{"input":"hi","seed":1.5}"#,
        r#"{"input":"hi","seed":"42"}"#,
    ] {
        assert!(
            parse_speech_body(&Bytes::from(bad.as_bytes().to_vec())).is_err(),
            "expected error for {bad}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. LiveEarMachine & Live Voice state machine unit tests (unconditional)
// ---------------------------------------------------------------------------

fn tagged_chunk(tag: f32) -> [f32; VAD_CHUNK_SAMPLES] {
    [tag; VAD_CHUNK_SAMPLES]
}

#[test]
fn ear_machine_preserves_512ms_pre_speech_roll_on_onset() {
    let mut ear = LiveEarMachine::new();

    // Feed 20 silent chunks (tags 1..=20); pre_roll retains last 16 (512 ms).
    for i in 1..=20u32 {
        let act = ear.step_chunk_with_rms(tagged_chunk(i as f32 * 0.0001), 0.05, 0.001, false);
        assert_eq!(act, EarChunkAction::None);
        assert!(!ear.in_speech());
    }
    assert_eq!(ear.pre_roll_len(), PRE_ROLL_CHUNKS);

    // 1 onset hit is not enough (requires ONSET_MIN_HITS = 2).
    assert_eq!(ONSET_MIN_HITS, 2);
    let act1 = ear.step_chunk_with_rms(tagged_chunk(0.05), 0.80, 0.05, false);
    assert_eq!(act1, EarChunkAction::None);
    assert!(!ear.in_speech());

    // 2nd consecutive onset hit transitions into speech and seeds all 16 pre-roll chunks
    // (14 pre-speech silence chunks + 2 onset chunks = 16 chunks = 8,192 samples = 512 ms).
    let act2 = ear.step_chunk_with_rms(tagged_chunk(0.06), 0.85, 0.06, false);
    assert_eq!(act2, EarChunkAction::None);
    assert!(ear.in_speech());
    assert_eq!(ear.turn_chunks_len(), PRE_ROLL_CHUNKS);
    assert_eq!(ear.pre_roll_len(), 0);
}

#[test]
fn ear_machine_barge_in_requires_6_chunks_and_seeds_speaking_roll() {
    let mut ear = LiveEarMachine::new();

    // Feed 10 quiet speaking chunks to populate speaking_roll.
    for _ in 0..10 {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.1, 0.001, true);
        assert_eq!(act, EarChunkAction::None);
    }

    // Transient 4-chunk burst (< 6 hits) followed by 4 quiet chunks decays barge_hits back to 0.
    for _ in 0..4 {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.03), 0.80, 0.03, true);
        assert_eq!(act, EarChunkAction::None);
    }
    assert_eq!(ear.barge_hits(), 4);
    for _ in 0..4 {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.002), 0.10, 0.002, true);
        assert_eq!(act, EarChunkAction::None);
    }
    assert_eq!(ear.barge_hits(), 0);
    assert!(!ear.in_speech());

    // Sustained 6-chunk speech during playback (prob >= 0.65, rms >= 0.015) triggers BargeIn!
    for hit in 1..=BARGE_IN_MIN_HITS {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.04), 0.78, 0.04, true);
        if hit < BARGE_IN_MIN_HITS {
            assert_eq!(act, EarChunkAction::None);
        } else {
            assert_eq!(act, EarChunkAction::BargeIn);
        }
    }
    assert!(ear.in_speech());
    assert_eq!(ear.turn_chunks_len(), SPEAKING_ROLL_CHUNKS);
    assert_eq!(ear.barge_hits(), 0);
}

#[test]
fn ear_machine_two_stage_smart_turn_dangling_tail_and_hard_cap() {
    // 1. Stage 1 finalizes when eot_prob >= 0.50 and tail is complete.
    let mut ear = LiveEarMachine::new();
    for _ in 0..ONSET_MIN_HITS {
        ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    assert!(ear.in_speech());

    let mut saw_stage1 = false;
    for s in 1..=STAGE1_SILENCE_CHUNKS {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s < STAGE1_SILENCE_CHUNKS {
            assert_eq!(act, EarChunkAction::None);
        } else {
            assert!(matches!(act, EarChunkAction::CheckStage1 { .. }));
            saw_stage1 = true;
        }
    }
    assert!(saw_stage1);
    assert_eq!(
        ear.decide_stage1(0.75, "Hello, Ferro is ready."),
        Stage1Decision::Finalize
    );
    assert!(!ear.in_speech());

    // 2. Dangling-tail guard holds Stage 1 even when Smart-Turn says 0.95, then Stage 2 finalizes.
    let mut ear2 = LiveEarMachine::new();
    for _ in 0..ONSET_MIN_HITS {
        ear2.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    for _ in 0..STAGE1_SILENCE_CHUNKS {
        let _ = ear2.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
    }
    assert!(has_dangling_tail("Can you check the"));
    assert!(has_dangling_tail("I think because..."));
    assert!(!has_dangling_tail("Can you check the build?"));
    assert_eq!(
        ear2.decide_stage1(0.95, "Can you check the"),
        Stage1Decision::HoldDanglingTail
    );
    assert!(ear2.in_speech());

    // Continue silence until Stage 2 (38 chunks = 1216 ms).
    let mut saw_stage2 = false;
    for s in (STAGE1_SILENCE_CHUNKS + 1)..=STAGE2_SILENCE_CHUNKS {
        let act = ear2.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s < STAGE2_SILENCE_CHUNKS {
            assert_eq!(act, EarChunkAction::None);
        } else {
            assert!(matches!(act, EarChunkAction::CheckStage2 { .. }));
            saw_stage2 = true;
        }
    }
    assert!(saw_stage2);
    // Low prob at Stage 2 holds until hard silence cap (80 chunks = 2560 ms).
    assert!(!ear2.decide_stage2(0.15));
    assert!(ear2.in_speech());

    let mut saw_cap = false;
    for s in (STAGE2_SILENCE_CHUNKS + 1)..=MAX_SILENCE_CHUNKS {
        let act = ear2.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s < MAX_SILENCE_CHUNKS {
            assert_eq!(act, EarChunkAction::None);
        } else {
            assert!(matches!(act, EarChunkAction::FinalizeCap { .. }));
            saw_cap = true;
        }
    }
    assert!(saw_cap);
    assert!(!ear2.in_speech());
}

#[test]
fn say_queue_coalescing_and_asr_silence_trim() {
    let session_voice = "af_heart:0.7,af_bella:0.3";
    let session_speed = 0.97_f32;
    let avail: BTreeSet<String> = [
        "af_heart".to_owned(),
        "af_bella".to_owned(),
        "af_nicole".to_owned(),
        "am_michael".to_owned(),
    ]
    .into_iter()
    .collect();

    // 1. Same (voice, speed) within 280 chars merges; > 280 chars splits.
    let mut q = VecDeque::from([
        QueuedUtterance::from_request(
            &SayRequest::text("First sentence."),
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
        QueuedUtterance::from_request(
            &SayRequest::text("Second sentence."),
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
        QueuedUtterance::from_request(
            &SayRequest::text("x".repeat(270)),
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
    ]);
    let first = pop_coalesced_utterance(&mut q, SAY_COALESCE_MAX_CHARS).unwrap();
    assert_eq!(first.text, "First sentence. Second sentence.");
    assert_eq!(first.voice, session_voice);
    assert!((first.speed - session_speed).abs() < 1e-6);
    let second = pop_coalesced_utterance(&mut q, SAY_COALESCE_MAX_CHARS).unwrap();
    assert_eq!(second.text.len(), 270);
    assert!(pop_coalesced_utterance(&mut q, SAY_COALESCE_MAX_CHARS).is_none());

    // 2. Different voice (same speed) -> NOT merged; order & exact voices preserved.
    let mut q_voice = VecDeque::from([
        QueuedUtterance::from_request(
            &SayRequest {
                text: "Nova line.".to_owned(),
                voice: Some("af_nicole:0.7,af_heart:0.3".to_owned()),
                speed: Some(1.0),
                persona: Some("Nova".to_owned()),
                seed: None,
            },
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
        QueuedUtterance::from_request(
            &SayRequest {
                text: "Atlas line.".to_owned(),
                voice: Some("am_michael".to_owned()),
                speed: Some(1.0),
                persona: Some("Atlas".to_owned()),
                seed: None,
            },
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
    ]);
    let b1 = pop_coalesced_utterance(&mut q_voice, SAY_COALESCE_MAX_CHARS).unwrap();
    let b2 = pop_coalesced_utterance(&mut q_voice, SAY_COALESCE_MAX_CHARS).unwrap();
    assert_eq!(b1.text, "Nova line.");
    assert_eq!(b1.voice, "af_nicole:0.7,af_heart:0.3");
    assert_eq!(b2.text, "Atlas line.");
    assert_eq!(b2.voice, "am_michael");
    assert!(pop_coalesced_utterance(&mut q_voice, SAY_COALESCE_MAX_CHARS).is_none());

    // 3. Different speed (same voice) -> NOT merged; order & exact speeds preserved.
    let mut q_speed = VecDeque::from([
        QueuedUtterance::from_request(
            &SayRequest {
                text: "Fast line.".to_owned(),
                voice: Some("am_michael".to_owned()),
                speed: Some(1.15),
                persona: None,
                seed: None,
            },
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
        QueuedUtterance::from_request(
            &SayRequest {
                text: "Slow line.".to_owned(),
                voice: Some("am_michael".to_owned()),
                speed: Some(0.85),
                persona: None,
                seed: None,
            },
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
    ]);
    let s1 = pop_coalesced_utterance(&mut q_speed, SAY_COALESCE_MAX_CHARS).unwrap();
    let s2 = pop_coalesced_utterance(&mut q_speed, SAY_COALESCE_MAX_CHARS).unwrap();
    assert_eq!(s1.text, "Fast line.");
    assert!((s1.speed - 1.15).abs() < 1e-6);
    assert_eq!(s2.text, "Slow line.");
    assert!((s2.speed - 0.85).abs() < 1e-6);
    assert!(pop_coalesced_utterance(&mut q_speed, SAY_COALESCE_MAX_CHARS).is_none());

    // 4. Invalid / unavailable voice specs fall back cleanly to session voice and coalesce with
    //    default session-voice lines.
    assert_eq!(
        resolve_line_voice(Some("haru-warm"), session_voice, Some(&avail)),
        session_voice
    );
    assert_eq!(
        resolve_line_voice(Some("af_unknown"), session_voice, Some(&avail)),
        session_voice
    );
    assert_eq!(
        resolve_line_voice(Some("af_heart:badweight"), session_voice, None),
        session_voice
    );
    assert_eq!(
        resolve_line_voice(Some("  am_michael  "), session_voice, Some(&avail)),
        "am_michael"
    );
    assert!((resolve_line_speed(Some(0.2), session_speed) - MIN_LIVE_SPEED).abs() < 1e-6);
    assert!((resolve_line_speed(Some(3.5), session_speed) - MAX_LIVE_SPEED).abs() < 1e-6);
    assert!((resolve_line_speed(Some(f32::NAN), session_speed) - session_speed).abs() < 1e-6);
    assert!((resolve_line_speed(Some(f32::INFINITY), session_speed) - session_speed).abs() < 1e-6);

    let mut q_fallback = VecDeque::from([
        QueuedUtterance::from_request(
            &SayRequest::text("Session default line."),
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
        QueuedUtterance::from_request(
            &SayRequest {
                text: "Invalid voice line.".to_owned(),
                voice: Some("not-a-kokoro-voice".to_owned()),
                speed: Some(f32::NAN),
                persona: None,
                seed: None,
            },
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
    ]);
    let merged = pop_coalesced_utterance(&mut q_fallback, SAY_COALESCE_MAX_CHARS).unwrap();
    assert_eq!(merged.text, "Session default line. Invalid voice line.");
    assert_eq!(merged.voice, session_voice);
    assert!((merged.speed - session_speed).abs() < 1e-6);
    assert!(pop_coalesced_utterance(&mut q_fallback, SAY_COALESCE_MAX_CHARS).is_none());

    // 5. Explicit `seed` prevents coalescing so pinned lines keep their exact seed.
    let mut q_seeded = VecDeque::from([
        QueuedUtterance::from_request(
            &SayRequest {
                text: "Pinned A.".to_owned(),
                voice: None,
                speed: None,
                persona: None,
                seed: Some(7),
            },
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
        QueuedUtterance::from_request(
            &SayRequest {
                text: "Pinned B.".to_owned(),
                voice: None,
                speed: None,
                persona: None,
                seed: Some(7),
            },
            session_voice,
            session_speed,
            Some(&avail),
        )
        .unwrap(),
    ]);
    let p1 = pop_coalesced_utterance(&mut q_seeded, SAY_COALESCE_MAX_CHARS).unwrap();
    let p2 = pop_coalesced_utterance(&mut q_seeded, SAY_COALESCE_MAX_CHARS).unwrap();
    assert_eq!(p1.text, "Pinned A.");
    assert_eq!(p1.seed, Some(7));
    assert_eq!(p2.text, "Pinned B.");
    assert_eq!(p2.seed, Some(7));
    assert!(pop_coalesced_utterance(&mut q_seeded, SAY_COALESCE_MAX_CHARS).is_none());

    // Trim leading/trailing silence while keeping 1,600-sample (100 ms) padding.
    let mut wav = vec![0.0_f32; 16_000];
    for s in &mut wav[6_000..10_000] {
        *s = 0.25;
    }
    let trimmed = trim_silence_for_asr(&wav, 1_600);
    assert_eq!(trimmed.len(), (10_000 + 1_600) - (6_000 - 1_600));
}

#[test]
fn short_line_leading_silence_applies_to_one_through_six_words_only() {
    assert_eq!(SHORT_LINE_LEAD_SILENCE_SAMPLES, 3_840);

    // Empty and punctuation-only lines -> 0 spoken words -> 0 leading silence.
    for empty_or_punct in ["", "   ", "...", "— ! ?", ".,?!"] {
        assert_eq!(count_spoken_words(empty_or_punct), 0, "{empty_or_punct:?}");
        assert_eq!(short_line_lead_silence_samples(empty_or_punct), 0);
        let pcm = vec![0.25_f32; 100];
        let out = apply_short_line_lead_silence(empty_or_punct, pcm.clone());
        assert_eq!(out, pcm);
    }

    // 1..=6 spoken words -> exact 3,840 zero samples (160 ms @ 24 kHz) prepended.
    for (line, expected_words) in [
        ("Okay.", 1),
        ("Got it.", 2),
        ("Got it, on it now.", 5),
        ("Got it — on it now.", 5),
        ("One two three four five six.", 6),
    ] {
        assert_eq!(count_spoken_words(line), expected_words, "{line:?}");
        assert_eq!(short_line_lead_silence_samples(line), 3_840, "{line:?}");
        let body = vec![0.5_f32; 64];
        let out = apply_short_line_lead_silence(line, body.clone());
        assert_eq!(out.len(), 3_840 + 64);
        assert!(out[..3_840].iter().all(|&s| s == 0.0));
        assert_eq!(&out[3_840..], body.as_slice());
    }

    // 7+ spoken words -> 0 leading silence prepended.
    for long_line in [
        "One two three four five six seven.",
        "Checking the latest build status on the main branch right now.",
    ] {
        assert!(count_spoken_words(long_line) >= 7, "{long_line:?}");
        assert_eq!(short_line_lead_silence_samples(long_line), 0);
        let body = vec![0.5_f32; 64];
        let out = apply_short_line_lead_silence(long_line, body.clone());
        assert_eq!(out, body);
    }
}

#[test]
fn dangling_tail_punctuation_fillers_and_complete_sentences() {
    // 1. Trailing incomplete punctuation MUST return true before word stripping.
    for incomplete_punct in [
        "...and selects the top three,",
        "Selects the top three,  ",
        "He said \"selects the top three,\"",
        "Hold on -",
        "From part one–",
        "Wait a second—",
        "Wait...",
        "Selects the top three…",
        "Here are the items:",
        "First step done;",
    ] {
        assert!(
            has_dangling_tail(incomplete_punct),
            "expected dangling punctuation for {incomplete_punct:?}"
        );
    }

    // 2. Speech fillers ("uh", "um", "er", "erm", "like", "so") bare and with trailing '.' / ','.
    for filler in [
        "I want to check, uh",
        "I want to check uh.",
        "I want to check uh,",
        "I was thinking um",
        "I was thinking um.",
        "I was thinking um,",
        "Maybe we could er",
        "Maybe we could er.",
        "Wait erm",
        "Wait erm.",
        "It's kind of like",
        "It's kind of like.",
        "And then so",
        "And then so.",
    ] {
        assert!(
            has_dangling_tail(filler),
            "expected dangling filler for {filler:?}"
        );
    }

    // 3. Complete sentences and empty/terminal-punctuation-only inputs return false.
    for complete in [
        "Selects the top three.",
        "Done!",
        "What is the weather?",
        "Are you ready?",
        "Hello, Ferro is ready.",
        "",
        "   ",
        ".",
        "!",
        "?",
    ] {
        assert!(
            !has_dangling_tail(complete),
            "expected complete sentence for {complete:?}"
        );
    }
}

#[test]
fn ear_machine_adaptive_stage1_silence_threshold_short_vs_long_turns() {
    assert_eq!(STAGE1_SILENCE_CHUNKS, 12);
    assert_eq!(STAGE1_LONG_TURN_SILENCE_CHUNKS, 15);
    assert_eq!(STAGE1_LONG_TURN_SAMPLES, 48_000);
    assert_eq!(VAD_CHUNK_MS, 32);

    // 1. Short turn (<= 3.0 s active utterance audio, excluding 512 ms pre-roll):
    //    14 silent pre-roll + 2 onset + 91 active voice chunks = 93 active chunks (47,616 samples = 2,976 ms).
    //    Total turn_chunks is 107 (> 3 s if pre-roll were wrongly included), yet active audio is <= 3 s.
    let mut short_ear = LiveEarMachine::new();
    for _ in 0..(PRE_ROLL_CHUNKS - ONSET_MIN_HITS) {
        assert_eq!(
            short_ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false),
            EarChunkAction::None
        );
    }
    for _ in 0..ONSET_MIN_HITS {
        assert_eq!(
            short_ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false),
            EarChunkAction::None
        );
    }
    assert!(short_ear.in_speech());
    for _ in 0..91 {
        let _ = short_ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    assert_eq!(short_ear.active_speech_chunks(), 93);
    assert_eq!(short_ear.active_speech_samples(), 47_616);
    assert!(short_ear.active_speech_samples() <= STAGE1_LONG_TURN_SAMPLES);
    assert_eq!(short_ear.stage1_silence_chunks(), STAGE1_SILENCE_CHUNKS);

    for s in 1..=STAGE1_SILENCE_CHUNKS {
        let act = short_ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s < STAGE1_SILENCE_CHUNKS {
            assert_eq!(act, EarChunkAction::None, "short turn chunk {s}");
        } else {
            assert!(
                matches!(act, EarChunkAction::CheckStage1 { .. }),
                "expected Stage-1 check at chunk 12 (384 ms)"
            );
        }
    }
    let st = short_ear.turn_timing();
    assert_eq!(st.silence_ms, 384);
    assert_eq!(st.speech_ms, 93 * VAD_CHUNK_MS);
    assert_eq!(st.stage1_threshold_ms, 384);

    // 2. Long turn (> 3.0 s active utterance audio):
    //    2 onset + 92 active voice chunks = 94 active chunks (48,128 samples = 3,008 ms > 48,000).
    //    Must NOT trigger Stage 1 at 12, 13, or 14 silence chunks; MUST trigger at 15 (480 ms).
    let mut long_ear = LiveEarMachine::new();
    for _ in 0..ONSET_MIN_HITS {
        long_ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    for _ in 0..92 {
        let _ = long_ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    assert_eq!(long_ear.active_speech_chunks(), 94);
    assert_eq!(long_ear.active_speech_samples(), 48_128);
    assert!(long_ear.active_speech_samples() > STAGE1_LONG_TURN_SAMPLES);
    assert_eq!(
        long_ear.stage1_silence_chunks(),
        STAGE1_LONG_TURN_SILENCE_CHUNKS
    );

    for s in 1..=STAGE1_LONG_TURN_SILENCE_CHUNKS {
        let act = long_ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s < STAGE1_LONG_TURN_SILENCE_CHUNKS {
            assert_eq!(
                act,
                EarChunkAction::None,
                "long turn must hold through chunk {s} (< 15)"
            );
        } else {
            assert!(
                matches!(act, EarChunkAction::CheckStage1 { .. }),
                "expected Stage-1 check at chunk 15 (480 ms)"
            );
        }
    }
    let lt = long_ear.turn_timing();
    assert_eq!(lt.silence_ms, 480);
    assert_eq!(lt.speech_ms, 94 * VAD_CHUNK_MS);
    assert_eq!(lt.stage1_threshold_ms, 480);
}

#[test]
fn voice_trace_jsonl_turn_eot_session_and_barge_in_atomic_logging() {
    // 1. Pure-Rust ISO-8601 UTC timestamp verification (epoch + leap day + 2026-12-03).
    assert_eq!(format_utc_iso8601(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
    let leap_2024 =
        UNIX_EPOCH + Duration::from_secs(19_782 * 86_400 + 3_661) + Duration::from_millis(42);
    assert_eq!(format_utc_iso8601(leap_2024), "2024-02-29T01:01:01.042Z");
    // 2026-12-03T12:00:00.500Z (20_790 days since 1970-01-01).
    let dec_2026 =
        UNIX_EPOCH + Duration::from_secs(20_790 * 86_400 + 43_200) + Duration::from_millis(500);
    assert_eq!(format_utc_iso8601(dec_2026), "2026-12-03T12:00:00.500Z");

    // 2. Missing parent directory must be a silent no-op and never create directories.
    let dir = TempDir::new().unwrap();
    let missing_dir = dir.path().join("does-not-exist");
    let missing_writer = VoiceTraceWriter::with_path(missing_dir.join("voice-trace.jsonl"));
    missing_writer.record_barge_in("vad", true);
    assert!(!missing_dir.exists());

    // 3. Atomic JSONL writes into tempdir verify session.start, barge_in, and every turn.eot path.
    let trace_path = dir.path().join("voice-trace.jsonl");
    let writer = VoiceTraceWriter::with_path(&trace_path);

    writer.record_session_start(
        Some("bot-1"),
        Some("Relay"),
        "af_heart:0.7,af_bella:0.3",
        0.97,
        24_000,
        1_920,
        42.6,
    );
    writer.record_barge_in("vad", true);

    let mut ear = LiveEarMachine::with_trace(writer.clone());
    // Long turn: 2 onset + 105 voice = 107 active chunks (3,424 ms > 3,000 ms) -> 480 ms Stage-1.
    for _ in 0..ONSET_MIN_HITS {
        ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    for _ in 0..105 {
        let _ = ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    for s in 1..=STAGE1_LONG_TURN_SILENCE_CHUNKS {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s == STAGE1_LONG_TURN_SILENCE_CHUNKS {
            assert!(matches!(act, EarChunkAction::CheckStage1 { .. }));
        }
    }
    // Held due to trailing comma even though Smart-Turn prob is 0.95.
    assert_eq!(
        ear.decide_stage1(0.95, "...and selects the top three,"),
        Stage1Decision::HoldDanglingTail
    );
    assert!(ear.in_speech());

    // User resumes speaking briefly, then pauses 480 ms and finishes cleanly.
    let _ = ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    for s in 1..=STAGE1_LONG_TURN_SILENCE_CHUNKS {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s == STAGE1_LONG_TURN_SILENCE_CHUNKS {
            assert!(matches!(act, EarChunkAction::CheckStage1 { .. }));
        }
    }
    assert_eq!(
        ear.decide_stage1(0.95, "Selects the top three."),
        Stage1Decision::Finalize
    );
    assert!(!ear.in_speech());

    // Second short turn testing stage1_eot_wait -> stage2_eot_wait -> hard_cap.
    for _ in 0..ONSET_MIN_HITS {
        ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    for _ in 0..STAGE1_SILENCE_CHUNKS {
        let _ = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
    }
    assert_eq!(
        ear.decide_stage1(0.22, "Quick check."),
        Stage1Decision::HoldSmartTurn
    );
    for _ in (STAGE1_SILENCE_CHUNKS + 1)..=STAGE2_SILENCE_CHUNKS {
        let _ = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
    }
    assert!(!ear.decide_stage2_with_text(0.15, ""));
    for s in (STAGE2_SILENCE_CHUNKS + 1)..=MAX_SILENCE_CHUNKS {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s == MAX_SILENCE_CHUNKS {
            assert!(matches!(act, EarChunkAction::FinalizeCap { .. }));
        }
    }
    ear.trace_hard_cap("Quick check.");

    // Third short turn testing stage2_smart_turn commit with transcript.
    for _ in 0..ONSET_MIN_HITS {
        ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
    }
    for _ in 0..STAGE2_SILENCE_CHUNKS {
        let _ = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
    }
    assert!(ear.decide_stage2_with_text(0.45, "All done now."));

    let raw = std::fs::read_to_string(&trace_path).expect("voice-trace.jsonl must exist");
    let records: Vec<Value> = raw
        .lines()
        .map(|line| {
            serde_json::from_str::<Value>(line).expect("each JSONL line must be valid JSON")
        })
        .collect();
    assert_eq!(records.len(), 8);

    // Every line has ISO-8601 UTC `ts` and `source == "ferro_live"`.
    for rec in &records {
        let ts = rec["ts"].as_str().expect("ts string");
        assert!(ts.ends_with('Z') && ts.contains('T'), "invalid ts: {ts}");
        assert_eq!(rec["source"], VOICE_TRACE_SOURCE);
    }

    assert_eq!(records[0]["event"], "session.start");
    assert_eq!(records[0]["data"]["botName"], "Relay");
    assert_eq!(records[0]["data"]["voice"], "af_heart:0.7,af_bella:0.3");
    assert_eq!(records[0]["data"]["sttLanguages"], Value::Null);
    assert_eq!(records[0]["data"]["sttMaskedTokens"], 0);

    // Also verify `record_session_start_v3` records `sttLanguages` and `sttMaskedTokens`.
    let v3_trace_path = dir.path().join("voice-trace-v3.jsonl");
    let v3_writer = VoiceTraceWriter::with_path(&v3_trace_path);
    let langs = vec!["en".to_owned(), "el".to_owned()];
    v3_writer.record_session_start_v3(
        Some("relay"),
        Some("Relay"),
        "af_heart:0.7,af_bella:0.3",
        0.97,
        24_000,
        1_920,
        12.3,
        true,
        true,
        "kokoro",
        Some(&langs),
        1_161,
    );
    let v3_raw = std::fs::read_to_string(&v3_trace_path).unwrap();
    let v3_rec: Value = serde_json::from_str(v3_raw.trim()).unwrap();
    assert_eq!(v3_rec["event"], "session.start");
    assert_eq!(v3_rec["data"]["sttLanguages"], json!(["en", "el"]));
    assert_eq!(v3_rec["data"]["sttMaskedTokens"], 1_161);

    assert_eq!(records[1]["event"], "barge_in");
    assert_eq!(records[1]["data"]["initiator"], "vad");
    assert_eq!(records[1]["data"]["wasActive"], true);

    // Held dangling comma on long turn (480 ms Stage-1).
    assert_eq!(records[2]["event"], "turn.eot");
    assert_eq!(records[2]["data"]["reason"], "stage1_dangling");
    assert_eq!(records[2]["data"]["prob"], 0.95);
    assert_eq!(records[2]["data"]["prediction"], 1);
    assert_eq!(records[2]["data"]["dangling"], true);
    assert_eq!(records[2]["data"]["silenceMs"], 480);
    assert_eq!(records[2]["data"]["speechMs"], 107 * VAD_CHUNK_MS);
    assert_eq!(records[2]["data"]["stage1ThresholdMs"], 480);
    assert_eq!(records[2]["data"]["text"], "...and selects the top three,");

    // Committed Stage-1 on long turn (480 ms Stage-1).
    assert_eq!(records[3]["event"], "turn.eot");
    assert_eq!(records[3]["data"]["reason"], "stage1_smart_turn");
    assert_eq!(records[3]["data"]["prob"], 0.95);
    assert_eq!(records[3]["data"]["prediction"], 1);
    assert_eq!(records[3]["data"]["dangling"], false);
    assert_eq!(records[3]["data"]["silenceMs"], 480);
    assert_eq!(
        records[3]["data"]["speechMs"],
        (107 + 15 + 1) * VAD_CHUNK_MS
    );
    assert_eq!(records[3]["data"]["stage1ThresholdMs"], 480);
    assert_eq!(records[3]["data"]["text"], "Selects the top three.");

    // Short turn stage1_eot_wait -> stage2_eot_wait -> hard_cap.
    assert_eq!(records[4]["event"], "turn.eot");
    assert_eq!(records[4]["data"]["reason"], "stage1_eot_wait");
    assert_eq!(records[4]["data"]["prediction"], 0);
    assert_eq!(records[4]["data"]["dangling"], false);
    assert_eq!(records[4]["data"]["silenceMs"], 384);
    assert_eq!(records[4]["data"]["stage1ThresholdMs"], 384);

    assert_eq!(records[5]["event"], "turn.eot");
    assert_eq!(records[5]["data"]["reason"], "stage2_eot_wait");
    assert_eq!(records[5]["data"]["prediction"], 0);
    assert_eq!(records[5]["data"]["silenceMs"], 1216);

    assert_eq!(records[6]["event"], "turn.eot");
    assert_eq!(records[6]["data"]["reason"], "hard_cap");
    assert_eq!(records[6]["data"]["prob"], 1.0);
    assert_eq!(records[6]["data"]["prediction"], 1);
    assert_eq!(records[6]["data"]["silenceMs"], 2560);
    assert_eq!(records[6]["data"]["text"], "Quick check.");

    // Stage-2 commit with transcript.
    assert_eq!(records[7]["event"], "turn.eot");
    assert_eq!(records[7]["data"]["reason"], "stage2_smart_turn");
    assert_eq!(records[7]["data"]["prob"], 0.45);
    assert_eq!(records[7]["data"]["prediction"], 1);
    assert_eq!(records[7]["data"]["dangling"], false);
    assert_eq!(records[7]["data"]["silenceMs"], 1216);
    assert_eq!(records[7]["data"]["text"], "All done now.");
}

// ---------------------------------------------------------------------------
// 3. Real-pack helpers & #[ignore] E2E integration tests
// ---------------------------------------------------------------------------

fn find_hf_snapshot(repo_dir_name: &str) -> PathBuf {
    let home = std::env::var("HOME").expect("HOME env var must be set");
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(repo_dir_name)
        .join("snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&snaps)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", snaps.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    entries
        .pop()
        .unwrap_or_else(|| panic!("no snapshot directory inside {}", snaps.display()))
}

fn read_wav_pcm16_mono(path: &Path) -> (u32, Vec<u8>) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(data.len() >= 44, "wav too short");
    assert_eq!(&data[0..4], b"RIFF");
    assert_eq!(&data[8..12], b"WAVE");
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut pcm: Option<Vec<u8>> = None;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let payload_start = pos + 8;
        let payload_end = (payload_start + size).min(data.len());
        if id == b"fmt " && payload_end - payload_start >= 16 {
            sample_rate = u32::from_le_bytes(
                data[payload_start + 4..payload_start + 8]
                    .try_into()
                    .unwrap(),
            );
        } else if id == b"data" {
            pcm = Some(data[payload_start..payload_end].to_vec());
        }
        pos = payload_start + size + (size % 2);
    }
    (sample_rate, pcm.expect("WAV missing data chunk"))
}

fn pcm16_le_rms(bytes: &[u8]) -> f32 {
    if bytes.len() < 2 {
        return 0.0;
    }
    let n = bytes.len() / 2;
    let mut sum_sq = 0.0_f64;
    let (pairs, _) = bytes[..n * 2].as_chunks::<2>();
    for &pair in pairs {
        let v = f64::from(i16::from_le_bytes(pair)) / 32_768.0;
        sum_sq += v * v;
    }
    (sum_sq / (n as f64)).sqrt() as f32
}

async fn http_request_tcp(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    auth_bearer: Option<&str>,
) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).await.expect("connect loopback");
    let body_bytes = body.unwrap_or(&[]);
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    if let Some(tok) = auth_bearer {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).await.unwrap();
    }
    stream.flush().await.unwrap();

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.unwrap();
    let split = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header separator");
    let header_str = String::from_utf8(resp[..split].to_vec()).unwrap();
    let status_line = header_str.lines().next().unwrap();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let resp_body = resp[split + 4..].to_vec();
    (status, header_str, resp_body)
}

fn word_match_ratio(got: &str, want: &str) -> f64 {
    let norm = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|w| !w.is_empty())
            .map(str::to_ascii_lowercase)
            .collect()
    };
    let a = norm(got);
    let b = norm(want);
    if b.is_empty() {
        return 1.0;
    }
    // LCS length over word sequences.
    let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 0..a.len() {
        for j in 0..b.len() {
            dp[i + 1][j + 1] = if a[i] == b[j] {
                dp[i][j] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    dp[a.len()][b.len()] as f64 / b.len() as f64
}

#[cfg(target_os = "macos")]
#[ignore = "requires cached mlx-community/Kokoro-82M-bf16 snapshot on Apple Silicon"]
#[tokio::test]
async fn real_kokoro_cli_http_and_lazy() {
    let kokoro_dir = find_hf_snapshot("models--mlx-community--Kokoro-82M-bf16");
    let dir_str = kokoro_dir.to_str().unwrap();

    // 1. CLI admit (text + JSON)
    let o = Command::new(BIN).args(["admit", dir_str]).output().unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    assert_eq!(o.status.code(), Some(0), "admit stdout={out}");
    assert!(out.contains("arch     kokoro"), "{out}");
    assert_eq!(out.lines().last(), Some("ADMITTED"), "{out}");

    let o = Command::new(BIN)
        .args(["admit", dir_str, "--json"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["model_type"], "kokoro");
    assert_eq!(v["status"], "ADMITTED");
    assert!(v["voices_count"].as_u64().unwrap() >= 2);

    // 2. CLI preflight (OK under 4GB, REFUSED under 1MiB)
    let o = Command::new(BIN)
        .args(["preflight", "--model", dir_str, "--max-resident-mem", "4GB"])
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(0), "stdout={out}\nstderr={err}");
    assert!(out.contains("model_type=kokoro"), "{out}");
    assert!(out.contains("PREFLIGHT OK"), "{out}");

    let o = Command::new(BIN)
        .args([
            "preflight",
            "--model",
            dir_str,
            "--max-resident-mem",
            "1MiB",
        ])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(3));

    // 3. Boot Kokoro HTTP server with --lazy --idle-unload-secs 1
    let core = Arc::new(
        TtsCore::from_config(TtsConfig {
            model_dir: kokoro_dir.clone(),
            served_id: "Kokoro-82M-bf16".to_owned(),
            default_voice: DEFAULT_LIVE_VOICE.to_owned(),
            default_speed: DEFAULT_LIVE_SPEED,
            precision: KokoroPrecision::Bf16,
            qwen3_vocoder_precision: VocoderPrecision::F32,
            stream_interval_secs: DEFAULT_TTS_STREAM_INTERVAL_SECS,
            lazy: LazyHostConfig::lazy(Some(Duration::from_secs(1))),
        })
        .expect("init TtsCore"),
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let reaper = core.spawn_reaper(Duration::from_millis(100), shutdown_rx);
    let app = speech_router(Arc::new(SpeechAppState::new(Arc::clone(&core), None)));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Starts unloaded.
    let (st, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
    assert_eq!(st, 200);
    let h0: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(h0["ok"], true);
    assert_eq!(h0["loaded"], false);
    assert_eq!(h0["voice"], DEFAULT_LIVE_VOICE);
    assert_eq!(h0["ttsDtype"], "bf16");

    // POST /v1/audio/speech (WAV, blended voice) -> triggers lazy load.
    let wav_req = serde_json::to_vec(&json!({
        "input": "Hello, Ferro is ready.",
        "voice": "af_heart:0.7,af_bella:0.3",
        "speed": 0.97,
        "response_format": "wav"
    }))
    .unwrap();
    let (st, hdr, wav_bytes) =
        http_request_tcp(addr, "POST", "/v1/audio/speech", Some(&wav_req), None).await;
    assert_eq!(st, 200, "headers={hdr}");
    assert!(hdr.to_ascii_lowercase().contains("content-type: audio/wav"));
    assert!(wav_bytes.len() > 44);
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    let sr = u32::from_le_bytes(wav_bytes[24..28].try_into().unwrap());
    assert_eq!(sr, 24_000);
    let wav_rms = pcm16_le_rms(&wav_bytes[44..]);
    assert!(wav_rms > 0.01, "expected non-silent WAV, rms={wav_rms}");

    // POST /v1/audio/speech (raw PCM)
    let pcm_req = serde_json::to_vec(&json!({
        "input": "Hello, Ferro is ready.",
        "voice": "af_heart:0.7,af_bella:0.3",
        "response_format": "pcm"
    }))
    .unwrap();
    let (st, hdr, pcm_bytes) =
        http_request_tcp(addr, "POST", "/v1/audio/speech", Some(&pcm_req), None).await;
    assert_eq!(st, 200);
    assert!(hdr.to_ascii_lowercase().contains("content-type: audio/pcm"));
    assert!(pcm_bytes.len() > 4_800 && pcm_bytes.len().is_multiple_of(2));
    let pcm_rms = pcm16_le_rms(&pcm_bytes);
    assert!(pcm_rms > 0.01, "expected non-silent PCM, rms={pcm_rms}");
    eprintln!(
        "[real_kokoro_cli_http_and_lazy] wav={} B (rms={wav_rms:.4}), pcm={} B (rms={pcm_rms:.4})",
        wav_bytes.len(),
        pcm_bytes.len()
    );

    // Check /v1/models and /metrics.
    let (st, _, raw) = http_request_tcp(addr, "GET", "/v1/models", None, None).await;
    assert_eq!(st, 200);
    let m: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(m["data"][0]["id"], "Kokoro-82M-bf16");

    let (st, _, raw) = http_request_tcp(addr, "GET", "/metrics", None, None).await;
    assert_eq!(st, 200);
    let prom = String::from_utf8(raw).unwrap();
    assert!(prom.contains("tts_requests_total 2"), "{prom}");
    assert!(prom.contains("tts_loaded 1"), "{prom}");

    // Wait for idle unload (idle_unload = 1s).
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (_, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
        let h: Value = serde_json::from_slice(&raw).unwrap();
        if h["loaded"] == false && h["unloadCount"].as_u64().unwrap_or(0) >= 1 {
            break;
        }
        assert!(Instant::now() < deadline, "did not unload in time: {h}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // Clean reload on next request.
    let (st, _, wav2) =
        http_request_tcp(addr, "POST", "/v1/audio/speech", Some(&wav_req), None).await;
    assert_eq!(st, 200);
    assert_eq!(&wav2[0..4], b"RIFF");
    let (_, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
    let h_reload: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(h_reload["loaded"], true);
    assert!(h_reload["loadCount"].as_u64().unwrap() >= 2);
    assert!(h_reload["unloadCount"].as_u64().unwrap() >= 1);

    let _ = shutdown_tx.send(true);
    let _ = reaper.await;
    server.abort();
}

#[cfg(target_os = "macos")]
#[ignore = "requires cached Silero + Smart-Turn + Parakeet + Kokoro HF snapshots & ~/.lowatt/voices/haru-warm.wav"]
#[tokio::test]
async fn real_live_voice_ws_e2e() {
    let vad_dir = find_hf_snapshot("models--mlx-community--silero-vad");
    let turn_dir = find_hf_snapshot("models--mlx-community--smart-turn-v3");
    let asr_dir = find_hf_snapshot("models--mlx-community--parakeet-tdt-0.6b-v2");
    let tts_dir = find_hf_snapshot("models--mlx-community--Kokoro-82M-bf16");

    // 1. CLI preflight --voice-live checks combined bill (~1.84–2.2 GiB).
    let o = Command::new(BIN)
        .args([
            "preflight",
            "--voice-live",
            "--vad",
            vad_dir.to_str().unwrap(),
            "--turn",
            turn_dir.to_str().unwrap(),
            "--asr",
            asr_dir.to_str().unwrap(),
            "--tts",
            tts_dir.to_str().unwrap(),
            "--max-resident-mem",
            "4GB",
        ])
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(0), "stdout={out}\nstderr={err}");
    assert!(out.contains("mode=voice-live"), "{out}");
    assert!(out.contains("PREFLIGHT OK"), "{out}");
    eprintln!("[real_live_voice_ws_e2e] preflight:\n{out}");

    // Tiny budget must fail with exit 3.
    let o_ref = Command::new(BIN)
        .args([
            "preflight",
            "--voice-live",
            "--vad",
            vad_dir.to_str().unwrap(),
            "--turn",
            turn_dir.to_str().unwrap(),
            "--asr",
            asr_dir.to_str().unwrap(),
            "--tts",
            tts_dir.to_str().unwrap(),
            "--max-resident-mem",
            "1GB",
        ])
        .output()
        .unwrap();
    assert_eq!(o_ref.status.code(), Some(3));

    // 2. Boot --voice-live loopback server with --lazy --idle-unload-secs 2.
    let core = Arc::new(
        LiveVoiceCore::from_config(LiveVoiceConfig {
            vad_dir,
            turn_dir,
            livekit_eot_dir: None,
            asr_dir,
            tts_dir,
            served_id: "voice-live".to_owned(),
            default_voice: DEFAULT_LIVE_VOICE.to_owned(),
            default_speed: DEFAULT_LIVE_SPEED,
            tts_precision: KokoroPrecision::Bf16,
            qwen3_vocoder_precision: VocoderPrecision::F32,
            tts_stream_interval_secs: DEFAULT_TTS_STREAM_INTERVAL_SECS,
            trace_path: None,
            lazy: LazyHostConfig::lazy(Some(Duration::from_secs(2))),
        })
        .expect("init LiveVoiceCore"),
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let reaper = core.spawn_reaper(Duration::from_millis(100), shutdown_rx);
    let app = live_voice_router(Arc::new(LiveVoiceAppState::new(Arc::clone(&core), None)));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Starts unloaded.
    let (st, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
    assert_eq!(st, 200);
    let h0: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(h0["loaded"], false);
    assert_eq!(h0["mode"], "live");

    // 3. Connect WS -> lazy-loads all 4 models, send session.start -> expect state: listening.
    let (mut ws, _) = connect_async(format!("ws://{addr}/ws"))
        .await
        .expect("WS connect");
    ws.send(WsMessage::Text(
        json!({
            "type": "session.start",
            "sample_rate": 24_000,
            "frame_samples": 1_920,
            "voice_preset": "af_heart:0.7,af_bella:0.3",
            "bot": {"id": "relay", "name": "Relay"}
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let first_msg = tokio::time::timeout(Duration::from_secs(10), ws.next())
        .await
        .expect("state listening timeout")
        .unwrap()
        .unwrap();
    let WsMessage::Text(txt) = first_msg else {
        panic!("expected text frame, got {first_msg:?}");
    };
    assert_eq!(
        serde_json::from_str::<Value>(txt.as_str()).unwrap(),
        json!({"type": "state", "state": "listening"})
    );

    // 4. Stream real 24 kHz speech (~/.lowatt/voices/haru-warm.wav) + 1.5s silence in 1,920-sample chunks.
    let home = std::env::var("HOME").unwrap();
    let wav_path = PathBuf::from(home).join(".lowatt/voices/haru-warm.wav");
    let (sr, mut pcm_bytes) = read_wav_pcm16_mono(&wav_path);
    assert_eq!(sr, 24_000);
    // Append 1.5 s of 24 kHz silence (36,000 samples = 72,000 bytes).
    pcm_bytes.resize(pcm_bytes.len() + 36_000 * 2, 0);

    let chunk_bytes = 1_920 * 2;
    let mut final_transcript: Option<String> = None;
    let mut partials: Vec<String> = Vec::new();

    for chunk in pcm_bytes.chunks(chunk_bytes) {
        ws.send(WsMessage::Binary(chunk.to_vec().into()))
            .await
            .unwrap();
        // Drain any readily available server events without blocking send.
        while let Ok(Some(Ok(msg))) =
            tokio::time::timeout(Duration::from_millis(1), ws.next()).await
        {
            if let WsMessage::Text(t) = msg {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                match v["type"].as_str() {
                    Some("user.partial") => {
                        if let Some(s) = v["text"].as_str() {
                            partials.push(s.to_owned());
                        }
                    }
                    Some("user.final") => {
                        assert_eq!(v["dispatch_brain"], true);
                        final_transcript = v["text"].as_str().map(str::to_owned);
                    }
                    _ => {}
                }
            }
        }
        if final_transcript.is_some() {
            break;
        }
    }

    // Wait up to 15 s for user.final if not already drained.
    let deadline = Instant::now() + Duration::from_secs(15);
    while final_transcript.is_none() && Instant::now() < deadline {
        if let Ok(Some(Ok(WsMessage::Text(t)))) =
            tokio::time::timeout(Duration::from_secs(5), ws.next()).await
        {
            let v: Value = serde_json::from_str(t.as_str()).unwrap();
            match v["type"].as_str() {
                Some("user.partial") => {
                    if let Some(s) = v["text"].as_str() {
                        partials.push(s.to_owned());
                    }
                }
                Some("user.final") => {
                    assert_eq!(v["dispatch_brain"], true);
                    final_transcript = v["text"].as_str().map(str::to_owned);
                }
                _ => {}
            }
        }
    }

    let got_transcript = final_transcript.expect("did not receive user.final");
    let expected = "Hello, I am ready whenever you want to talk, just ask me anything, and feel free to interrupt anytime.";
    let match_ratio = word_match_ratio(&got_transcript, expected);
    eprintln!(
        "[real_live_voice_ws_e2e] partials={} user.final={got_transcript:?} match_ratio={match_ratio:.4}",
        partials.len()
    );
    assert!(
        match_ratio >= 0.95,
        "transcript mismatch: got={got_transcript:?} want={expected:?} ratio={match_ratio:.4}"
    );

    // 5. Send `say` -> verify state: speaking, non-silent 24 kHz binary PCM + assistant.transcript -> state: listening.
    ws.send(WsMessage::Text(
        json!({"type": "say", "text": "The RTX 5090 costs about 2000 dollars."})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();

    let mut saw_speaking = false;
    let mut saw_transcript = false;
    let mut saw_listening_after = false;
    let mut tts_pcm = Vec::<u8>::new();
    let mut pcm_frame_count = 0usize;

    let say_deadline = Instant::now() + Duration::from_secs(20);
    while !saw_listening_after && Instant::now() < say_deadline {
        let frame = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("say receive timeout")
            .unwrap()
            .unwrap();
        match frame {
            WsMessage::Binary(b) => {
                pcm_frame_count += 1;
                tts_pcm.extend_from_slice(&b);
            }
            WsMessage::Text(t) => {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                match v["type"].as_str() {
                    Some("state") if v["state"] == "speaking" => saw_speaking = true,
                    Some("assistant.transcript") => {
                        assert_eq!(v["is_final"], true);
                        assert!(v["text"].as_str().unwrap_or("").contains("RTX 5090"));
                        saw_transcript = true;
                    }
                    Some("state") if v["state"] == "listening" && saw_speaking => {
                        saw_listening_after = true;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    assert!(saw_speaking, "missing state: speaking");
    assert!(saw_transcript, "missing assistant.transcript");
    assert!(saw_listening_after, "missing trailing state: listening");
    assert!(pcm_frame_count >= 2 && tts_pcm.len() > 16_000);
    let tts_rms = pcm16_le_rms(&tts_pcm);
    assert!(tts_rms > 0.01, "expected non-silent TTS PCM, rms={tts_rms}");
    eprintln!(
        "[real_live_voice_ws_e2e] say frames={pcm_frame_count} pcm_bytes={} rms={tts_rms:.4}",
        tts_pcm.len()
    );

    // 6. Test `barge_in` command while speaking.
    ws.send(WsMessage::Text(
        json!({
            "type": "say",
            "text": "This is a longer sentence meant to keep speaking long enough so that the barge in command interrupts playback cleanly right in the middle."
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    // Wait until state: speaking + first binary frame arrive, then send barge_in.
    let mut sent_barge = false;
    let mut saw_barge_ack = false;
    let mut saw_barge_listening = false;
    let barge_deadline = Instant::now() + Duration::from_secs(15);
    while !(saw_barge_ack && saw_barge_listening) && Instant::now() < barge_deadline {
        let frame = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("barge_in timeout")
            .unwrap()
            .unwrap();
        match frame {
            WsMessage::Binary(_) if !sent_barge => {
                ws.send(WsMessage::Text(
                    json!({"type": "barge_in"}).to_string().into(),
                ))
                .await
                .unwrap();
                sent_barge = true;
            }
            WsMessage::Text(t) => {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                match v["type"].as_str() {
                    Some("barge_in") => saw_barge_ack = true,
                    Some("state") if v["state"] == "listening" && saw_barge_ack => {
                        saw_barge_listening = true;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    assert!(sent_barge && saw_barge_ack && saw_barge_listening);

    // 6b. Verify POST /v1/audio/speech & GET /metrics on the same --voice-live router.
    let speech_req = serde_json::to_vec(&json!({
        "input": "Live voice speech endpoint ready.",
        "response_format": "wav"
    }))
    .unwrap();
    let (st, hdr, live_wav) =
        http_request_tcp(addr, "POST", "/v1/audio/speech", Some(&speech_req), None).await;
    assert_eq!(st, 200, "headers={hdr}");
    assert_eq!(&live_wav[0..4], b"RIFF");
    assert!(pcm16_le_rms(&live_wav[44..]) > 0.01);

    let (st, _, raw_metrics) = http_request_tcp(addr, "GET", "/metrics", None, None).await;
    assert_eq!(st, 200);
    let prom = String::from_utf8(raw_metrics).unwrap();
    assert!(prom.contains("voice_sessions_total 1"), "{prom}");
    assert!(prom.contains("voice_turns_total 1"), "{prom}");
    assert!(prom.contains("voice_barge_ins_total 1"), "{prom}");
    assert!(prom.contains("voice_loaded 1"), "{prom}");

    // 7. Disconnect WS -> idle reaper unloads all 4 models cleanly.
    ws.close(None).await.unwrap();
    drop(ws);

    let unload_deadline = Instant::now() + Duration::from_secs(8);
    loop {
        let (_, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
        let h: Value = serde_json::from_slice(&raw).unwrap();
        if h["loaded"] == false
            && h["activeLeases"] == 0
            && h["unloadCount"].as_u64().unwrap_or(0) >= 1
        {
            eprintln!("[real_live_voice_ws_e2e] unloaded cleanly: {h}");
            break;
        }
        assert!(
            Instant::now() < unload_deadline,
            "idle reaper did not unload Live Voice bundle in time: {h}"
        );
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    let _ = shutdown_tx.send(true);
    let _ = reaper.await;
    server.abort();
}

#[cfg(target_os = "macos")]
#[ignore = "requires cached Silero + Smart-Turn + Parakeet + Kokoro HF snapshots on Apple Silicon"]
#[tokio::test]
async fn real_live_voice_ws_per_line_personas_and_short_lead_silence() {
    let vad_dir = find_hf_snapshot("models--mlx-community--silero-vad");
    let turn_dir = find_hf_snapshot("models--mlx-community--smart-turn-v3");
    let asr_dir = find_hf_snapshot("models--mlx-community--parakeet-tdt-0.6b-v2");
    let tts_dir = find_hf_snapshot("models--mlx-community--Kokoro-82M-bf16");

    let core = Arc::new(
        LiveVoiceCore::from_config(LiveVoiceConfig {
            vad_dir,
            turn_dir,
            livekit_eot_dir: None,
            asr_dir,
            tts_dir,
            served_id: "voice-live".to_owned(),
            default_voice: DEFAULT_LIVE_VOICE.to_owned(),
            default_speed: DEFAULT_LIVE_SPEED,
            tts_precision: KokoroPrecision::Bf16,
            qwen3_vocoder_precision: VocoderPrecision::F32,
            tts_stream_interval_secs: DEFAULT_TTS_STREAM_INTERVAL_SECS,
            trace_path: None,
            lazy: LazyHostConfig::lazy(None),
        })
        .expect("init LiveVoiceCore"),
    );

    let app = live_voice_router(Arc::new(LiveVoiceAppState::new(Arc::clone(&core), None)));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/ws"))
        .await
        .expect("WS connect");
    ws.send(WsMessage::Text(
        json!({
            "type": "session.start",
            "sample_rate": 24_000,
            "frame_samples": 1_920,
            "voice_preset": "af_heart:0.7,af_bella:0.3",
            "bot": {"id": "relay", "name": "Relay"}
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    // Expect initial `state: listening`.
    let first_msg = tokio::time::timeout(Duration::from_secs(10), ws.next())
        .await
        .expect("state listening timeout")
        .unwrap()
        .unwrap();
    let WsMessage::Text(txt) = first_msg else {
        panic!("expected text frame, got {first_msg:?}");
    };
    assert_eq!(
        serde_json::from_str::<Value>(txt.as_str()).unwrap(),
        json!({"type": "state", "state": "listening"})
    );

    // 1. Send two back-to-back `say` lines with DIFFERENT voices & speeds:
    //    - Line 1 (Nova): <= 6 words -> must get exact 160 ms (3,840 samples = 7,680 bytes) leading silence.
    //    - Line 2 (Atlas): >= 7 words -> distinct voice/speed (NOT coalesced), no forced 160 ms lead-in.
    let nova_text = "Got it, on it now.";
    let atlas_text = "Checking the latest build status on the main branch right now.";
    ws.send(WsMessage::Text(
        json!({
            "type": "say",
            "text": nova_text,
            "voice": "af_nicole:0.7,af_heart:0.3",
            "speed": 1.05,
            "persona": "Nova"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    ws.send(WsMessage::Text(
        json!({
            "type": "say",
            "text": atlas_text,
            "voice": "am_michael",
            "speed": 0.92,
            "persona": "Atlas"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut transcripts: Vec<String> = Vec::new();
    let mut utterance_pcms: Vec<Vec<u8>> = Vec::new();
    let mut saw_final_listening = false;

    let deadline = Instant::now() + Duration::from_secs(30);
    while !saw_final_listening && Instant::now() < deadline {
        let frame = tokio::time::timeout(Duration::from_secs(15), ws.next())
            .await
            .expect("multi-persona say receive timeout")
            .unwrap()
            .unwrap();
        match frame {
            WsMessage::Binary(b) => {
                let cur = utterance_pcms
                    .last_mut()
                    .expect("binary PCM arrived before assistant.transcript");
                cur.extend_from_slice(&b);
            }
            WsMessage::Text(t) => {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                match v["type"].as_str() {
                    Some("assistant.transcript") => {
                        assert_eq!(v["is_final"], true);
                        transcripts.push(v["text"].as_str().unwrap().to_owned());
                        utterance_pcms.push(Vec::new());
                    }
                    Some("state") if v["state"] == "listening" && transcripts.len() >= 2 => {
                        saw_final_listening = true;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    assert!(saw_final_listening, "missing trailing state: listening");
    assert_eq!(
        transcripts,
        vec![nova_text.to_owned(), atlas_text.to_owned()],
        "distinct personas must not coalesce into one transcript"
    );
    assert_eq!(utterance_pcms.len(), 2);

    let lead_bytes = SHORT_LINE_LEAD_SILENCE_SAMPLES * 2; // 3,840 samples * 2 bytes = 7,680 B
    let nova_pcm = &utterance_pcms[0];
    let atlas_pcm = &utterance_pcms[1];

    assert!(
        nova_pcm.len() > lead_bytes + 4_800,
        "short persona PCM too small: {} B",
        nova_pcm.len()
    );
    assert!(
        nova_pcm[..lead_bytes].iter().all(|&b| b == 0),
        "expected exact 160 ms ({lead_bytes} zero bytes) leading silence on <= 6-word Nova line"
    );
    let nova_speech_rms = pcm16_le_rms(&nova_pcm[lead_bytes..]);
    assert!(
        nova_speech_rms > 0.01,
        "expected non-silent Nova speech after 160 ms lead-in, rms={nova_speech_rms}"
    );

    assert!(
        atlas_pcm.len() > 16_000,
        "Atlas PCM too small: {} B",
        atlas_pcm.len()
    );
    let atlas_rms = pcm16_le_rms(atlas_pcm);
    assert!(
        atlas_rms > 0.01,
        "expected non-silent Atlas speech, rms={atlas_rms}"
    );
    let leading_zero_samples = |pcm: &[u8]| -> usize {
        pcm.as_chunks::<2>()
            .0
            .iter()
            .take_while(|pair| *pair == &[0, 0])
            .count()
    };
    eprintln!(
        "[real_live_voice_ws_per_line_personas] nova={} B (lead_zeros={} samples >= {SHORT_LINE_LEAD_SILENCE_SAMPLES}, speech_rms={nova_speech_rms:.4}), atlas={} B (lead_zeros={} samples, rms={atlas_rms:.4})",
        nova_pcm.len(),
        leading_zero_samples(nova_pcm),
        atlas_pcm.len(),
        leading_zero_samples(atlas_pcm),
    );

    // 2. Verify `barge_in` flushes queued multi-persona lines cleanly.
    let flushed_atlas_text = "Atlas follow-up that must be flushed on barge in.";
    ws.send(WsMessage::Text(
        json!({
            "type": "say",
            "text": "Nova is starting a longer explanation so that a barge in interrupts mid playback cleanly.",
            "voice": "af_nicole:0.7,af_heart:0.3",
            "speed": 0.95,
            "persona": "Nova"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    ws.send(WsMessage::Text(
        json!({
            "type": "say",
            "text": flushed_atlas_text,
            "voice": "am_michael",
            "speed": 0.92,
            "persona": "Atlas"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut sent_barge = false;
    let mut saw_barge_ack = false;
    let mut saw_barge_listening = false;
    let mut saw_flushed_atlas = false;
    let barge_deadline = Instant::now() + Duration::from_secs(15);
    while !(saw_barge_ack && saw_barge_listening) && Instant::now() < barge_deadline {
        let frame = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("multi-persona barge_in timeout")
            .unwrap()
            .unwrap();
        match frame {
            WsMessage::Binary(_) if !sent_barge => {
                ws.send(WsMessage::Text(
                    json!({"type": "barge_in"}).to_string().into(),
                ))
                .await
                .unwrap();
                sent_barge = true;
            }
            WsMessage::Text(t) => {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                match v["type"].as_str() {
                    Some("assistant.transcript")
                        if v["text"].as_str() == Some(flushed_atlas_text) =>
                    {
                        saw_flushed_atlas = true;
                    }
                    Some("barge_in") => saw_barge_ack = true,
                    Some("state") if v["state"] == "listening" && saw_barge_ack => {
                        saw_barge_listening = true;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    assert!(sent_barge && saw_barge_ack && saw_barge_listening);
    assert!(
        !saw_flushed_atlas,
        "queued second persona line should have been flushed by barge_in"
    );

    ws.close(None).await.unwrap();
    server.abort();
}

// ---------------------------------------------------------------------------
// 4. Voice v2 unit tests (unconditional)
// ---------------------------------------------------------------------------

#[test]
fn voice_v2_cli_flags_livekit_eot_stream_interval_and_default_voice() {
    // Defaults when omitted.
    let def = parse_serve_with_env(
        &[
            "--serve",
            "--voice-live",
            "--vad",
            "/p/vad",
            "--turn",
            "/p/turn",
            "--asr",
            "/p/asr",
            "--tts",
            "/p/tts",
            "--port",
            "8998",
        ],
        empty_env,
    )
    .expect("voice-live defaults");
    assert!(def.livekit_eot.is_none());
    assert!((def.tts_stream_interval - DEFAULT_TTS_STREAM_INTERVAL_SECS).abs() < 1e-6);
    assert!(!def.live_voice_explicit);
    assert_eq!(def.resolve_default_voice(true), DEFAULT_QWEN3_VOICE);
    assert_eq!(def.resolve_default_voice(false), DEFAULT_LIVE_VOICE);
    assert_eq!(def.qwen3_vocoder_precision(), VocoderPrecision::F32);

    // Explicit --livekit-eot, --tts-stream-interval clamping, and Qwen3 speaker.
    let parsed = parse_serve_with_env(
        &[
            "--serve",
            "--voice-live",
            "--vad",
            "/p/vad",
            "--turn",
            "/p/smart-turn-v3.2-cpu.onnx",
            "--livekit-eot",
            "/p/livekit-eot",
            "--asr",
            "/p/parakeet-v3",
            "--tts",
            "/p/qwen3-tts",
            "--tts-stream-interval",
            "0.02",
            "--live-voice",
            "Ryan",
            "--tts-dtype",
            "bf16",
            "--port",
            "8998",
        ],
        empty_env,
    )
    .expect("voice-v2 flags");
    assert_eq!(
        parsed.livekit_eot.as_deref(),
        Some(Path::new("/p/livekit-eot"))
    );
    assert!((parsed.tts_stream_interval - MIN_TTS_STREAM_INTERVAL_SECS).abs() < 1e-6);
    assert!(parsed.live_voice_explicit);
    assert_eq!(parsed.resolve_default_voice(true), "ryan");
    assert_eq!(parsed.qwen3_vocoder_precision(), VocoderPrecision::Bf16);

    // Upper clamp at 2.0 s.
    let hi = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/p/qwen3-tts",
            "--tts-stream-interval",
            "9.5",
            "--live-voice",
            "af_heart:0.7,af_bella:0.3",
            "--port",
            "8998",
        ],
        empty_env,
    )
    .expect("high interval clamps");
    assert!((hi.tts_stream_interval - MAX_TTS_STREAM_INTERVAL_SECS).abs() < 1e-6);
    // Kokoro blend passed with Qwen3-TTS falls back cleanly to "serena".
    assert_eq!(hi.resolve_default_voice(true), DEFAULT_QWEN3_VOICE);
    assert_eq!(hi.resolve_default_voice(false), "af_heart:0.7,af_bella:0.3");

    // Invalid --tts-stream-interval values rejected.
    for bad in ["0", "-0.4", "NaN", "inf", "fast", ""] {
        let err = parse_serve_with_env(
            &[
                "--serve",
                "--model",
                "/m",
                "--port",
                "8998",
                "--tts-stream-interval",
                bad,
            ],
            empty_env,
        )
        .unwrap_err();
        assert_eq!(
            err,
            CliError::BadValue("--tts-stream-interval".to_owned()),
            "bad={bad}"
        );
        assert_eq!(err.exit_code(), EXIT_USAGE);
    }

    // --livekit-eot without --voice-live is rejected.
    let err = parse_serve_with_env(
        &[
            "--serve",
            "--model",
            "/m",
            "--livekit-eot",
            "/p/lk",
            "--port",
            "8998",
        ],
        empty_env,
    )
    .unwrap_err();
    assert_eq!(err, CliError::BadValue("--livekit-eot".to_owned()));

    // Auto-detection of PackKind::Qwen3Tts without affecting Inkling / EG2 / Kokoro.
    let q3 = TempDir::new().unwrap();
    std::fs::write(
        q3.path().join("config.json"),
        r#"{"model_type":"qwen3_tts"}"#,
    )
    .unwrap();
    assert!(is_qwen3_tts_pack(q3.path()));
    assert!(!is_kokoro_pack(q3.path()));
    assert_eq!(pack_kind(q3.path()).unwrap(), PackKind::Qwen3Tts);

    // POST /v1/audio/speech accepts optional persona & instruct fields.
    let sp = parse_speech_body(&Bytes::from_static(
        br#"{"input":"Hello","voice":"serena","persona":"warm","instruct":"Gentle and warm."}"#,
    ))
    .unwrap();
    assert_eq!(sp.req.voice.as_deref(), Some("serena"));
    assert_eq!(sp.req.persona.as_deref(), Some("warm"));
    assert_eq!(sp.req.instruct.as_deref(), Some("Gentle and warm."));
}

#[test]
fn voice_v2_dual_eot_gating_and_rolling_four_turn_context() {
    assert_eq!(DUAL_EOT_STAGE1_SILENCE_CHUNKS, 12);
    assert_eq!(DUAL_EOT_STAGE2_SILENCE_CHUNKS, 44);
    assert_eq!(LIVEKIT_RECENT_TURNS_CAP, 4);

    let thr = LIVEKIT_DEFAULT_EN_THRESHOLD; // 0.011

    // 1. Rolling 4-turn history cap and LiveKit context (recent_turns[-3:] + partial).
    let mut turns: VecDeque<TurnMessage> = VecDeque::new();
    push_recent_turn(&mut turns, "user", "Turn one.");
    push_recent_turn(&mut turns, "assistant", "Reply one.");
    push_recent_turn(&mut turns, "user", "Turn two.");
    push_recent_turn(&mut turns, "assistant", "Reply two.");
    push_recent_turn(&mut turns, "user", "Turn three.");
    assert_eq!(turns.len(), 4);
    assert_eq!(turns[0].content, "Reply one.");
    assert_eq!(turns[3].content, "Turn three.");

    // Empty / whitespace turns ignored.
    push_recent_turn(&mut turns, "assistant", "   ");
    assert_eq!(turns.len(), 4);

    let ctx = build_livekit_context(&turns, "And what about now?");
    assert_eq!(ctx.len(), 4);
    assert_eq!(ctx[0], TurnMessage::new("user", "Turn two."));
    assert_eq!(ctx[1], TurnMessage::new("assistant", "Reply two."));
    assert_eq!(ctx[2], TurnMessage::new("user", "Turn three."));
    assert_eq!(ctx[3], TurnMessage::new("user", "And what about now?"));

    // Helper to prime a Dual-EOT ear into active speech and advance `silence` quiet chunks.
    let prime_to_silence = |trace: VoiceTraceWriter, silence_chunks: usize| -> LiveEarMachine {
        let mut ear = LiveEarMachine::with_trace(trace).with_dual_eot(true, true);
        for _ in 0..ONSET_MIN_HITS {
            ear.step_chunk_with_rms(tagged_chunk(0.05), 0.90, 0.05, false);
        }
        assert!(ear.in_speech());
        for s in 1..=silence_chunks {
            let act = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
            if s == DUAL_EOT_STAGE1_SILENCE_CHUNKS {
                assert!(matches!(act, EarChunkAction::CheckStage1 { .. }));
            } else if s == DUAL_EOT_STAGE2_SILENCE_CHUNKS {
                assert!(matches!(act, EarChunkAction::CheckStage2 { .. }));
            }
        }
        ear
    };

    let dir = TempDir::new().unwrap();
    let trace_path = dir.path().join("voice-trace.jsonl");
    let writer = VoiceTraceWriter::with_path(&trace_path);

    // 2. Stage-1 finalize: (eot >= 0.50 && lk >= thr && !dangling).
    let mut ear = prime_to_silence(writer.clone(), DUAL_EOT_STAGE1_SILENCE_CHUNKS);
    assert_eq!(
        ear.decide_dual_stage1(0.50, Some(2.1), thr, Some(6.8), thr, "Hello there."),
        DualStage1Decision::Finalize
    );
    assert!(!ear.in_speech());

    // 3. Stage-1 strong-LK finalize: (lk >= 0.15 && eot >= 0.25 && !dangling).
    let mut ear = prime_to_silence(writer.clone(), DUAL_EOT_STAGE1_SILENCE_CHUNKS);
    assert_eq!(
        ear.decide_dual_stage1(0.25, Some(2.0), 0.15, Some(7.0), thr, "Sounds good."),
        DualStage1Decision::Finalize
    );
    assert!(!ear.in_speech());

    // 4. Stage-1 dangling hold even when both probs are high.
    let mut ear = prime_to_silence(writer.clone(), DUAL_EOT_STAGE1_SILENCE_CHUNKS);
    assert_eq!(
        ear.decide_dual_stage1(0.92, Some(2.0), 0.80, Some(6.5), thr, "Wait, because"),
        DualStage1Decision::HoldDanglingTail
    );
    assert!(ear.in_speech());

    // 5. Stage-1 LiveKit hold (eot >= 0.50, lk < 0.011).
    let mut ear = prime_to_silence(writer.clone(), DUAL_EOT_STAGE1_SILENCE_CHUNKS);
    assert_eq!(
        ear.decide_dual_stage1(0.75, Some(2.0), 0.004, Some(6.9), thr, "I was thinking"),
        DualStage1Decision::HoldLiveKit
    );
    assert!(ear.in_speech());

    // 6. Stage-1 Smart-Turn hold (eot < 0.50 and lk < 0.15).
    let mut ear = prime_to_silence(writer.clone(), DUAL_EOT_STAGE1_SILENCE_CHUNKS);
    assert_eq!(
        ear.decide_dual_stage1(0.35, Some(2.0), 0.05, Some(6.9), thr, "Just checking."),
        DualStage1Decision::HoldSmartTurn
    );
    assert!(ear.in_speech());

    // 7. Stage-2 at 44 chunks (1,408 ms): finalize on (eot >= 0.30 && lk >= thr * 0.5).
    let mut ear = prime_to_silence(writer.clone(), DUAL_EOT_STAGE2_SILENCE_CHUNKS);
    assert!(ear.decide_dual_stage2(0.30, Some(2.1), thr * 0.5, Some(6.7), thr, "All set."));
    assert!(!ear.in_speech());

    // 8. Stage-2 finalize on acoustic override eot >= 0.65 even when lk is tiny.
    let mut ear = prime_to_silence(writer.clone(), DUAL_EOT_STAGE2_SILENCE_CHUNKS);
    assert!(ear.decide_dual_stage2(0.65, Some(2.1), 0.001, Some(6.7), thr, "Okay."));
    assert!(!ear.in_speech());

    // 9. Stage-2 hold -> hard cap at 80 chunks (2,560 ms, reason = "max_silence_cap").
    let mut ear = prime_to_silence(writer.clone(), DUAL_EOT_STAGE2_SILENCE_CHUNKS);
    assert!(!ear.decide_dual_stage2(0.25, Some(2.1), 0.002, Some(6.7), thr, "Still thinking"));
    assert!(ear.in_speech());
    let mut saw_cap = false;
    for s in (DUAL_EOT_STAGE2_SILENCE_CHUNKS + 1)..=MAX_SILENCE_CHUNKS {
        let act = ear.step_chunk_with_rms(tagged_chunk(0.001), 0.05, 0.001, false);
        if s < MAX_SILENCE_CHUNKS {
            assert_eq!(act, EarChunkAction::None);
        } else {
            assert!(matches!(act, EarChunkAction::FinalizeCap { .. }));
            saw_cap = true;
        }
    }
    assert!(saw_cap);
    ear.trace_hard_cap("Still thinking");

    // Verify atomic voice-trace.jsonl records.
    let raw = std::fs::read_to_string(&trace_path).unwrap();
    let recs: Vec<Value> = raw
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert_eq!(recs.len(), 9);
    let reasons: Vec<&str> = recs
        .iter()
        .map(|r| r["data"]["reason"].as_str().unwrap())
        .collect();
    assert_eq!(
        reasons,
        vec![
            "smart_turn_livekit_stage1",
            "smart_turn_livekit_stage1",
            "dangling_tail",
            "livekit_hold",
            "smart_turn_hold",
            "smart_turn_livekit_stage2",
            "smart_turn_livekit_stage2",
            "stage2_hold",
            "max_silence_cap",
        ]
    );
    assert_eq!(recs[0]["data"]["livekitEot"], true);
    assert_eq!(recs[0]["data"]["smartTurnV32"], true);
    assert_eq!(recs[0]["data"]["eotProb"], 0.5);
    assert_eq!(recs[0]["data"]["lkProb"], 0.011);
    assert_eq!(recs[5]["data"]["silenceMs"], 1408);
    assert_eq!(recs[8]["data"]["silenceMs"], 2560);
}

#[test]
fn voice_v2_persona_safe_coalescing_prevents_merging_on_persona_mismatch() {
    let speakers: BTreeSet<String> = ["serena", "ryan", "vivian"]
        .into_iter()
        .map(str::to_owned)
        .collect();

    // Same (voice, speed, persona) merges cleanly (case-insensitive persona match).
    let mut q_same = VecDeque::from([
        QueuedUtterance::from_request_qwen3(
            &SayRequest {
                text: "First warm line.".to_owned(),
                voice: Some("serena".to_owned()),
                speed: Some(1.0),
                persona: Some("warm".to_owned()),
                seed: None,
            },
            "serena",
            1.0,
            &speakers,
        )
        .unwrap(),
        QueuedUtterance::from_request_qwen3(
            &SayRequest {
                text: "Second warm line.".to_owned(),
                voice: Some("Serena".to_owned()),
                speed: Some(1.0),
                persona: Some("WARM".to_owned()),
                seed: None,
            },
            "serena",
            1.0,
            &speakers,
        )
        .unwrap(),
    ]);
    let merged = pop_coalesced_utterance(&mut q_same, SAY_COALESCE_MAX_CHARS).unwrap();
    assert_eq!(merged.text, "First warm line. Second warm line.");
    assert_eq!(merged.voice, "serena");
    assert_eq!(merged.persona.as_deref(), Some("warm"));
    assert!(q_same.is_empty());

    // Same (voice, speed) with DIFFERENT persona MUST NOT merge!
    let mut q_diff = VecDeque::from([
        QueuedUtterance::from_request_qwen3(
            &SayRequest {
                text: "Warm intro.".to_owned(),
                voice: Some("serena".to_owned()),
                speed: Some(1.0),
                persona: Some("warm".to_owned()),
                seed: None,
            },
            "serena",
            1.0,
            &speakers,
        )
        .unwrap(),
        QueuedUtterance::from_request_qwen3(
            &SayRequest {
                text: "Urgent alert!".to_owned(),
                voice: Some("serena".to_owned()),
                speed: Some(1.0),
                persona: Some("urgent".to_owned()),
                seed: None,
            },
            "serena",
            1.0,
            &speakers,
        )
        .unwrap(),
        QueuedUtterance::from_request_qwen3(
            &SayRequest {
                text: "Default persona line.".to_owned(),
                voice: Some("serena".to_owned()),
                speed: Some(1.0),
                persona: None,
                seed: None,
            },
            "serena",
            1.0,
            &speakers,
        )
        .unwrap(),
    ]);
    let u1 = pop_coalesced_utterance(&mut q_diff, SAY_COALESCE_MAX_CHARS).unwrap();
    let u2 = pop_coalesced_utterance(&mut q_diff, SAY_COALESCE_MAX_CHARS).unwrap();
    let u3 = pop_coalesced_utterance(&mut q_diff, SAY_COALESCE_MAX_CHARS).unwrap();
    assert_eq!(u1.text, "Warm intro.");
    assert_eq!(u1.persona.as_deref(), Some("warm"));
    assert_eq!(u2.text, "Urgent alert!");
    assert_eq!(u2.persona.as_deref(), Some("urgent"));
    assert_eq!(u3.text, "Default persona line.");
    assert_eq!(u3.persona, None);
    assert!(q_diff.is_empty());

    // Unknown/Kokoro blend voice on Qwen3-TTS falls back cleanly to session speaker.
    let fb = QueuedUtterance::from_request_qwen3(
        &SayRequest {
            text: "Fallback test.".to_owned(),
            voice: Some("af_heart:0.7,af_bella:0.3".to_owned()),
            speed: None,
            persona: Some("calm".to_owned()),
            seed: None,
        },
        "serena",
        1.0,
        &speakers,
    )
    .unwrap();
    assert_eq!(fb.voice, "serena");
    assert_eq!(fb.persona.as_deref(), Some("calm"));
}

fn find_hf_snapshot_matching(repo_dir_name: &str, required_rel: &str) -> PathBuf {
    let home = std::env::var("HOME").expect("HOME env var must be set");
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(repo_dir_name)
        .join("snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&snaps)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", snaps.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir() && p.join(required_rel).is_file())
        .collect();
    entries.sort();
    entries.pop().unwrap_or_else(|| {
        panic!(
            "no snapshot directory containing `{required_rel}` inside {}",
            snaps.display()
        )
    })
}

#[cfg(target_os = "macos")]
#[ignore = "requires all 5 cached Voice v2 HF snapshots & ~/.lowatt/voices/haru-warm.wav on Apple Silicon"]
#[tokio::test]
async fn real_voice_v2_full_stack_ws_e2e() {
    let vad_dir = find_hf_snapshot("models--mlx-community--silero-vad");
    let turn_dir = find_hf_snapshot_matching(
        "models--pipecat-ai--smart-turn-v3",
        "smart-turn-v3.2-cpu.onnx",
    );
    let livekit_dir =
        find_hf_snapshot_matching("models--livekit--turn-detector", "onnx/model_q8.onnx");
    let asr_dir = find_hf_snapshot("models--mlx-community--parakeet-tdt-0.6b-v3");
    let tts_dir = find_hf_snapshot("models--mlx-community--Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit");

    // 1. CLI admit & preflight for standalone Qwen3-TTS + full 5-model --voice-live --livekit-eot.
    let o_adm = Command::new(BIN)
        .args(["admit", tts_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(o_adm.status.code(), Some(0));
    let adm_v: Value = serde_json::from_slice(&o_adm.stdout).unwrap();
    assert_eq!(adm_v["ok"], true);
    assert_eq!(adm_v["model_type"], "qwen3_tts");
    assert_eq!(adm_v["status"], "ADMITTED");

    let o_q3_pre = Command::new(BIN)
        .args([
            "preflight",
            "--model",
            tts_dir.to_str().unwrap(),
            "--max-resident-mem",
            "4GB",
        ])
        .output()
        .unwrap();
    let q3_pre_out = String::from_utf8(o_q3_pre.stdout).unwrap();
    assert_eq!(o_q3_pre.status.code(), Some(0), "stdout={q3_pre_out}");
    assert!(q3_pre_out.contains("model_type=qwen3_tts"), "{q3_pre_out}");
    assert!(q3_pre_out.contains("PREFLIGHT OK"), "{q3_pre_out}");

    let o = Command::new(BIN)
        .args([
            "preflight",
            "--voice-live",
            "--vad",
            vad_dir.to_str().unwrap(),
            "--turn",
            turn_dir.to_str().unwrap(),
            "--livekit-eot",
            livekit_dir.to_str().unwrap(),
            "--asr",
            asr_dir.to_str().unwrap(),
            "--tts",
            tts_dir.to_str().unwrap(),
            "--max-resident-mem",
            "4GB",
        ])
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    let err = String::from_utf8(o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(0), "stdout={out}\nstderr={err}");
    assert!(out.contains("mode=voice-live"), "{out}");
    assert!(out.contains("tts_engine=qwen3_tts"), "{out}");
    assert!(out.contains("livekit_eot="), "{out}");
    assert!(out.contains("PREFLIGHT OK"), "{out}");
    eprintln!("[real_voice_v2_full_stack_ws_e2e] preflight:\n{out}");

    // Tiny budget must fail with exit 3.
    let o_ref = Command::new(BIN)
        .args([
            "preflight",
            "--voice-live",
            "--vad",
            vad_dir.to_str().unwrap(),
            "--turn",
            turn_dir.to_str().unwrap(),
            "--livekit-eot",
            livekit_dir.to_str().unwrap(),
            "--asr",
            asr_dir.to_str().unwrap(),
            "--tts",
            tts_dir.to_str().unwrap(),
            "--max-resident-mem",
            "1GB",
        ])
        .output()
        .unwrap();
    assert_eq!(o_ref.status.code(), Some(3));

    // 2. Boot --voice-live loopback server with ALL 5 upgraded models + --lazy --idle-unload-secs 2.
    let trace_dir = TempDir::new().unwrap();
    let trace_path = trace_dir.path().join("voice-trace.jsonl");

    let core = Arc::new(
        LiveVoiceCore::from_config(LiveVoiceConfig {
            vad_dir,
            turn_dir,
            livekit_eot_dir: Some(livekit_dir),
            asr_dir,
            tts_dir,
            served_id: "voice-live".to_owned(),
            default_voice: DEFAULT_QWEN3_VOICE.to_owned(),
            default_speed: DEFAULT_LIVE_SPEED,
            tts_precision: KokoroPrecision::Bf16,
            qwen3_vocoder_precision: VocoderPrecision::F32,
            tts_stream_interval_secs: DEFAULT_TTS_STREAM_INTERVAL_SECS,
            trace_path: Some(trace_path.clone()),
            lazy: LazyHostConfig::lazy(Some(Duration::from_secs(2))),
        })
        .expect("init LiveVoiceCore v2"),
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let reaper = core.spawn_reaper(Duration::from_millis(100), shutdown_rx);
    let app = live_voice_router(Arc::new(LiveVoiceAppState::new(Arc::clone(&core), None)));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Starts unloaded; verify GET /health fields.
    let (st, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
    assert_eq!(st, 200);
    let h0: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(h0["ok"], true);
    assert_eq!(h0["mode"], "live");
    assert_eq!(h0["ttsEngine"], "qwen3_tts");
    assert_eq!(h0["livekitEot"], true);
    assert_eq!(h0["smartTurnV32"], true);
    assert_eq!(h0["streamIntervalSecs"], 0.4);
    assert_eq!(h0["voice"], "serena");
    assert_eq!(h0["loaded"], false);
    assert_eq!(h0["lazy"], true);
    assert_eq!(h0["idleUnloadSecs"], 2);

    // 3. Connect WS -> lazy-loads all 5 models, send session.start -> expect state: listening.
    let (mut ws, _) = connect_async(format!("ws://{addr}/ws"))
        .await
        .expect("WS connect");
    ws.send(WsMessage::Text(
        json!({
            "type": "session.start",
            "sample_rate": 24_000,
            "frame_samples": 1_920,
            "voice_preset": "serena",
            "bot": {"id": "relay", "name": "Relay"}
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let first_msg = tokio::time::timeout(Duration::from_secs(15), ws.next())
        .await
        .expect("state listening timeout")
        .unwrap()
        .unwrap();
    let WsMessage::Text(txt) = first_msg else {
        panic!("expected text frame, got {first_msg:?}");
    };
    assert_eq!(
        serde_json::from_str::<Value>(txt.as_str()).unwrap(),
        json!({"type": "state", "state": "listening"})
    );

    // Direct LiveKit sanity probabilities check on complete vs incomplete turns.
    {
        let lease = core.host().acquire().await.expect("acquire bundle");
        let lk = lease
            .livekit_eot
            .as_ref()
            .expect("livekit_eot must be loaded");
        let p_complete = lk
            .predict_turn_probability(&[TurnMessage::new(
                "user",
                "Hello, I am ready whenever you want to talk, just ask me anything, and feel free to interrupt anytime.",
            )])
            .expect("livekit complete");
        let p_incomplete = lk
            .predict_turn_probability(&[TurnMessage::new("user", "Wait, I was thinking about")])
            .expect("livekit incomplete");
        eprintln!(
            "[real_voice_v2_full_stack_ws_e2e] livekit sanity: complete={:.4} ({:.1} ms) vs incomplete={:.4} ({:.1} ms) thr={:.4}",
            p_complete.probability,
            p_complete.elapsed_ms,
            p_incomplete.probability,
            p_incomplete.elapsed_ms,
            p_complete.threshold,
        );
        assert!(
            p_complete.probability > p_incomplete.probability,
            "expected complete ({}) > incomplete ({})",
            p_complete.probability,
            p_incomplete.probability
        );
        assert!(p_complete.is_complete);
        assert!(!p_incomplete.is_complete);
    }

    // 4. Stream haru-warm.wav + 1.5s silence -> verify Parakeet v3 exact transcript + Dual-EOT telemetry.
    let home = std::env::var("HOME").unwrap();
    let wav_path = PathBuf::from(home).join(".lowatt/voices/haru-warm.wav");
    let (sr, mut pcm_bytes) = read_wav_pcm16_mono(&wav_path);
    assert_eq!(sr, 24_000);
    pcm_bytes.resize(pcm_bytes.len() + 36_000 * 2, 0);

    let chunk_bytes = 1_920 * 2;
    let mut final_transcript: Option<String> = None;
    let mut partials: Vec<String> = Vec::new();

    for chunk in pcm_bytes.chunks(chunk_bytes) {
        ws.send(WsMessage::Binary(chunk.to_vec().into()))
            .await
            .unwrap();
        while let Ok(Some(Ok(msg))) =
            tokio::time::timeout(Duration::from_millis(1), ws.next()).await
        {
            if let WsMessage::Text(t) = msg {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                match v["type"].as_str() {
                    Some("user.partial") => {
                        if let Some(s) = v["text"].as_str() {
                            partials.push(s.to_owned());
                        }
                    }
                    Some("user.final") => {
                        assert_eq!(v["dispatch_brain"], true);
                        final_transcript = v["text"].as_str().map(str::to_owned);
                    }
                    _ => {}
                }
            }
        }
        if final_transcript.is_some() {
            break;
        }
    }

    let deadline = Instant::now() + Duration::from_secs(15);
    while final_transcript.is_none() && Instant::now() < deadline {
        if let Ok(Some(Ok(WsMessage::Text(t)))) =
            tokio::time::timeout(Duration::from_secs(5), ws.next()).await
        {
            let v: Value = serde_json::from_str(t.as_str()).unwrap();
            match v["type"].as_str() {
                Some("user.partial") => {
                    if let Some(s) = v["text"].as_str() {
                        partials.push(s.to_owned());
                    }
                }
                Some("user.final") => {
                    assert_eq!(v["dispatch_brain"], true);
                    final_transcript = v["text"].as_str().map(str::to_owned);
                }
                _ => {}
            }
        }
    }

    let got_transcript = final_transcript.expect("did not receive user.final");
    let expected = "Hello, I am ready whenever you want to talk, just ask me anything, and feel free to interrupt anytime.";
    let match_ratio = word_match_ratio(&got_transcript, expected);
    eprintln!(
        "[real_voice_v2_full_stack_ws_e2e] parakeet-v3 partials={} user.final={got_transcript:?} match_ratio={match_ratio:.4}",
        partials.len()
    );
    assert!(
        match_ratio >= 0.95,
        "Parakeet v3 transcript mismatch: got={got_transcript:?} want={expected:?} ratio={match_ratio:.4}"
    );

    // 5. Streaming Qwen3-TTS: run 1st (warmup) + 2nd (warm) `say` and measure live WS streaming TTFA!
    let mut warm_ws_ttfa_ms = f64::INFINITY;
    let mut warm_first_speech_ms = f64::INFINITY;
    for pass in 0..2 {
        let t_send = Instant::now();
        ws.send(WsMessage::Text(
            json!({
                "type": "say",
                "text": "Hello, Ferro is ready.",
                "voice": "serena",
                "persona": "warm"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();

        let mut saw_speaking = false;
        let mut saw_transcript = false;
        let mut saw_listening_after = false;
        let mut tts_pcm = Vec::<u8>::new();
        let mut pcm_frame_count = 0usize;
        let mut first_frame_ms: Option<f64> = None;
        let mut first_nonsilent_ms: Option<f64> = None;

        let say_deadline = Instant::now() + Duration::from_secs(20);
        while !saw_listening_after && Instant::now() < say_deadline {
            let frame = tokio::time::timeout(Duration::from_secs(10), ws.next())
                .await
                .expect("say receive timeout")
                .unwrap()
                .unwrap();
            match frame {
                WsMessage::Binary(b) => {
                    assert_eq!(
                        b.len(),
                        1_920 * 2,
                        "expected exact 1,920-sample Int16 LE frame"
                    );
                    if first_frame_ms.is_none() {
                        first_frame_ms = Some(t_send.elapsed().as_secs_f64() * 1000.0);
                    }
                    if first_nonsilent_ms.is_none() && pcm16_le_rms(&b) > 0.005 {
                        first_nonsilent_ms = Some(t_send.elapsed().as_secs_f64() * 1000.0);
                    }
                    pcm_frame_count += 1;
                    tts_pcm.extend_from_slice(&b);
                }
                WsMessage::Text(t) => {
                    let v: Value = serde_json::from_str(t.as_str()).unwrap();
                    match v["type"].as_str() {
                        Some("state") if v["state"] == "speaking" => saw_speaking = true,
                        Some("assistant.transcript") => {
                            assert_eq!(v["is_final"], true);
                            assert_eq!(v["text"], "Hello, Ferro is ready.");
                            saw_transcript = true;
                        }
                        Some("state") if v["state"] == "listening" && saw_speaking => {
                            saw_listening_after = true;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        assert!(saw_speaking, "missing state: speaking on pass {pass}");
        assert!(
            saw_transcript,
            "missing assistant.transcript on pass {pass}"
        );
        assert!(
            saw_listening_after,
            "missing trailing state: listening on pass {pass}"
        );
        assert!(pcm_frame_count >= 4, "frames={pcm_frame_count}");
        let lead_bytes = SHORT_LINE_LEAD_SILENCE_SAMPLES * 2;
        assert!(
            tts_pcm[..lead_bytes].iter().all(|&b| b == 0),
            "expected 160 ms ({lead_bytes} B) leading silence on 4-word line"
        );
        let speech_rms = pcm16_le_rms(&tts_pcm[lead_bytes..]);
        assert!(
            speech_rms > 0.01,
            "expected non-silent Qwen3-TTS PCM, rms={speech_rms}"
        );
        let ttfa = first_frame_ms.unwrap();
        let first_speech = first_nonsilent_ms.unwrap();
        eprintln!(
            "[real_voice_v2_full_stack_ws_e2e] say pass={pass} frames={pcm_frame_count} pcm={} B speech_rms={speech_rms:.4} ws_ttfa={ttfa:.1} ms first_speech={first_speech:.1} ms",
            tts_pcm.len()
        );
        if pass == 1 {
            warm_ws_ttfa_ms = ttfa;
            warm_first_speech_ms = first_speech;
        }
    }
    assert!(
        warm_ws_ttfa_ms <= 200.0,
        "warm 2nd say live WS TTFA {warm_ws_ttfa_ms:.1} ms > 200 ms (first_speech={warm_first_speech_ms:.1} ms)"
    );

    // 6. Mid-sentence barge_in during long streaming Qwen3-TTS `say` -> verify abort in < 150 ms.
    ws.send(WsMessage::Text(
        json!({
            "type": "say",
            "text": "This is a much longer sentence designed to stream several chunks of Qwen three speech so that a mid sentence barge in command interrupts generation and playback cleanly.",
            "voice": "serena",
            "persona": "calm"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut sent_barge_at: Option<Instant> = None;
    let mut saw_barge_ack = false;
    let mut saw_barge_listening = false;
    let mut barge_latency_ms = f64::INFINITY;
    let barge_deadline = Instant::now() + Duration::from_secs(15);
    while !(saw_barge_ack && saw_barge_listening) && Instant::now() < barge_deadline {
        let frame = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("barge_in timeout")
            .unwrap()
            .unwrap();
        match frame {
            WsMessage::Binary(_) if sent_barge_at.is_none() => {
                sent_barge_at = Some(Instant::now());
                ws.send(WsMessage::Text(
                    json!({"type": "barge_in"}).to_string().into(),
                ))
                .await
                .unwrap();
            }
            WsMessage::Text(t) => {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                match v["type"].as_str() {
                    Some("barge_in") => saw_barge_ack = true,
                    Some("state") if v["state"] == "listening" && saw_barge_ack => {
                        saw_barge_listening = true;
                        barge_latency_ms =
                            sent_barge_at.expect("barge sent").elapsed().as_secs_f64() * 1000.0;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    assert!(sent_barge_at.is_some() && saw_barge_ack && saw_barge_listening);
    eprintln!("[real_voice_v2_full_stack_ws_e2e] barge_in latency={barge_latency_ms:.1} ms");
    assert!(
        barge_latency_ms < 150.0,
        "barge_in took {barge_latency_ms:.1} ms >= 150 ms"
    );

    // 7. Verify POST /v1/audio/speech on the Qwen3-TTS --voice-live router.
    let speech_req = serde_json::to_vec(&json!({
        "input": "Ferro voice two is ready.",
        "voice": "serena",
        "persona": "warm",
        "response_format": "wav"
    }))
    .unwrap();
    let (st, hdr, live_wav) =
        http_request_tcp(addr, "POST", "/v1/audio/speech", Some(&speech_req), None).await;
    assert_eq!(st, 200, "headers={hdr}");
    assert_eq!(&live_wav[0..4], b"RIFF");
    let http_rms = pcm16_le_rms(&live_wav[44..]);
    assert!(
        http_rms > 0.01,
        "expected non-silent HTTP WAV, rms={http_rms}"
    );

    // 8. Verify voice-trace.jsonl Dual-EOT + Qwen3-TTS telemetry!
    let trace_raw = std::fs::read_to_string(&trace_path).expect("read temp voice-trace.jsonl");
    let trace_recs: Vec<Value> = trace_raw
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("valid JSONL"))
        .collect();
    let session_rec = trace_recs
        .iter()
        .find(|r| r["event"] == "session.start")
        .expect("session.start record");
    assert_eq!(session_rec["data"]["ttsEngine"], "qwen3_tts");
    assert_eq!(session_rec["data"]["livekitEot"], true);
    assert_eq!(session_rec["data"]["smartTurnV32"], true);

    let eot_rec = trace_recs
        .iter()
        .find(|r| r["event"] == "turn.eot")
        .expect("turn.eot record");
    assert_eq!(eot_rec["data"]["livekitEot"], true);
    assert_eq!(eot_rec["data"]["smartTurnV32"], true);
    let eot_prob = eot_rec["data"]["eotProb"].as_f64().expect("eotProb");
    let eot_ms = eot_rec["data"]["eotMs"].as_f64().expect("eotMs");
    let lk_prob = eot_rec["data"]["lkProb"].as_f64().expect("lkProb");
    let lk_ms = eot_rec["data"]["lkMs"].as_f64().expect("lkMs");
    eprintln!(
        "[real_voice_v2_full_stack_ws_e2e] trace turn.eot: reason={} eotProb={eot_prob:.4} ({eot_ms:.1} ms) lkProb={lk_prob:.4} ({lk_ms:.1} ms) combined={:.1} ms",
        eot_rec["data"]["reason"],
        eot_ms + lk_ms
    );

    let tts_done_recs: Vec<&Value> = trace_recs
        .iter()
        .filter(|r| r["event"] == "tts.done")
        .collect();
    assert!(tts_done_recs.len() >= 2, "expected >= 2 tts.done records");
    let warm_trace_ttfa = tts_done_recs[1]["data"]["ttfaMs"]
        .as_f64()
        .expect("warm ttfaMs in trace");
    assert_eq!(tts_done_recs[1]["data"]["ttsEngine"], "qwen3_tts");
    eprintln!(
        "[real_voice_v2_full_stack_ws_e2e] trace warm tts.done ttfaMs={warm_trace_ttfa:.1} ms"
    );
    assert!(
        warm_trace_ttfa <= 200.0,
        "trace warm ttfaMs={warm_trace_ttfa:.1} ms > 200 ms"
    );

    // 9. Disconnect WS -> idle reaper unloads all 5 models cleanly.
    ws.close(None).await.unwrap();
    drop(ws);

    let unload_deadline = Instant::now() + Duration::from_secs(8);
    loop {
        let (_, _, raw) = http_request_tcp(addr, "GET", "/health", None, None).await;
        let h: Value = serde_json::from_slice(&raw).unwrap();
        if h["loaded"] == false
            && h["activeLeases"] == 0
            && h["unloadCount"].as_u64().unwrap_or(0) >= 1
        {
            eprintln!("[real_voice_v2_full_stack_ws_e2e] unloaded cleanly: {h}");
            break;
        }
        assert!(
            Instant::now() < unload_deadline,
            "idle reaper did not unload Voice v2 bundle in time: {h}"
        );
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    let _ = shutdown_tx.send(true);
    let _ = reaper.await;
    server.abort();
}

#[test]
fn drama3_cli_tts_tier_speech_body_and_voice_mapping() {
    use serve::boot::{TtsKind, auto_tier_order, detect_tts_kind, is_drama3_pack};
    use serve::cli::{DEFAULT_DRAMA3_VOICE, TtsTier, parse_serve};
    use serve::tts_core::{prepare_drama3_text_spans, resolve_drama3_voice};
    use serve::voice_live::DRAMA3_DEFAULT_FRAME_SAMPLES;

    // 1. `--tts-tier` parses all 6 tiers cleanly in both `--voice-live` (without `--tts`) and standalone.
    for (raw, expected) in [
        ("auto", TtsTier::Auto),
        ("drama3-3bit", TtsTier::Drama3_3Bit),
        ("drama3-2bpw", TtsTier::Drama3_2Bpw),
        ("qwen3-1.7b", TtsTier::Qwen3_1_7B),
        ("qwen3-0.6b", TtsTier::Qwen3_0_6B),
        ("kokoro", TtsTier::Kokoro),
    ] {
        let vl = parse_serve(&[
            "--serve",
            "--voice-live",
            "--vad",
            "/tmp/vad",
            "--turn",
            "/tmp/turn",
            "--asr",
            "/tmp/asr",
            "--tts-tier",
            raw,
            "--live-voice",
            "relay-drama3",
            "--port",
            "8998",
        ])
        .unwrap_or_else(|e| panic!("failed to parse --tts-tier {raw}: {e}"));
        assert_eq!(vl.tts_tier, expected);
        assert!(vl.tts_tier_explicit);
        assert!(vl.tts.is_none());
        assert_eq!(
            vl.resolve_default_voice_for_kind(TtsKind::Drama3),
            "relay-drama3"
        );
        assert!(
            (vl.resolve_tts_stream_interval(TtsKind::Drama3)
                - tts_drama3::DEFAULT_STREAMING_INTERVAL_SECS)
                .abs()
                < 1e-6
        );
        assert!(
            (vl.resolve_tts_stream_interval(TtsKind::Qwen3Tts) - DEFAULT_TTS_STREAM_INTERVAL_SECS)
                .abs()
                < 1e-6
        );

        let standalone = parse_serve(&["--serve", "--tts-tier", raw, "--port", "8998"])
            .unwrap_or_else(|e| panic!("failed standalone --tts-tier {raw}: {e}"));
        assert_eq!(standalone.tts_tier, expected);
    }

    assert_eq!(
        parse_serve(&["--serve", "--tts-tier", "bogus", "--port", "8998"]),
        Err(CliError::BadValue("--tts-tier".to_owned()))
    );
    assert_eq!(DRAMA3_DEFAULT_FRAME_SAMPLES, 3_200);

    // 2. Auto tier cascade obeys RAM boundaries (`48+`, `24..48`, `16..24`, `<16` GiB).
    assert_eq!(
        auto_tier_order(64),
        &[
            TtsTier::Drama3_3Bit,
            TtsTier::Drama3_2Bpw,
            TtsTier::Qwen3_1_7B,
            TtsTier::Qwen3_0_6B,
            TtsTier::Kokoro,
        ]
    );
    assert_eq!(
        auto_tier_order(32),
        &[
            TtsTier::Drama3_2Bpw,
            TtsTier::Qwen3_1_7B,
            TtsTier::Qwen3_0_6B,
            TtsTier::Kokoro,
        ]
    );
    assert_eq!(auto_tier_order(16), &[TtsTier::Qwen3_0_6B, TtsTier::Kokoro]);
    assert_eq!(auto_tier_order(8), &[TtsTier::Kokoro]);

    // 3. Auto-detection of `fish_drama3` pack directory.
    let tmp = TempDir::new().unwrap();
    std::fs::write(
        tmp.path().join("config.json"),
        r#"{"model_type":"fish_drama3"}"#,
    )
    .unwrap();
    assert!(is_drama3_pack(tmp.path()));
    assert_eq!(detect_tts_kind(tmp.path()), TtsKind::Drama3);
    assert_eq!(pack_kind(tmp.path()).unwrap(), PackKind::Drama3Tts);

    // 4. `POST /v1/audio/speech` accepts `sample_rate: 44100`, `response_format: "pcm16"`, `stream: true`.
    let parsed = parse_speech_body(&Bytes::from_static(
        br#"{"input":"[chuckle] Hi!","voice":"relay-drama3","response_format":"pcm16","sample_rate":44100,"stream":true}"#,
    ))
    .expect("parse Drama 3 speech body");
    assert_eq!(parsed.req.response_format, SpeechResponseFormat::Pcm);
    assert_eq!(parsed.req.sample_rate, Some(44_100));
    assert!(parsed.req.stream);

    assert!(
        parse_speech_body(&Bytes::from_static(
            br#"{"input":"hi","sample_rate":16000}"#
        ))
        .is_err()
    );
    assert!(parse_speech_body(&Bytes::from_static(br#"{"input":"hi","stream":"yes"}"#)).is_err());

    // 5. Drama 3 normalization preserves inline performance cues and rejects raw IPA phonemes.
    let (spans, spoken) = prepare_drama3_text_spans(
        "[chuckle] The RTX 5090 costs $2000 [sighs] and whispers [whispers] nicely.",
        SpeechInputFormat::Text,
        true,
    )
    .expect("drama3 spans");
    assert!(!spans.is_empty());
    assert!(spoken.contains("[chuckle]"), "missing [chuckle]: {spoken}");
    assert!(spoken.contains("[sighs]"), "missing [sighs]: {spoken}");
    assert!(
        spoken.contains("[whispers]"),
        "missing [whispers]: {spoken}"
    );
    assert!(prepare_drama3_text_spans("həlˈO", SpeechInputFormat::Phonemes, true).is_err());

    // 6. Legacy preset aliases route cleanly to `--live-voice`, while custom names pass through.
    for legacy in [
        "haru-warm",
        "af_heart",
        "af_heart:0.7,af_bella:0.3",
        "serena",
        "default",
        "",
    ] {
        assert_eq!(
            resolve_drama3_voice(Some(legacy), "relay-drama3"),
            "relay-drama3",
            "legacy `{legacy}` should map to relay-drama3"
        );
        let req = SayRequest {
            text: "Hello!".to_owned(),
            voice: Some(legacy.to_owned()),
            speed: None,
            persona: None,
            seed: None,
        };
        let utt = QueuedUtterance::from_request_drama3(&req, "relay-drama3", 1.0).unwrap();
        assert_eq!(utt.voice, "relay-drama3");
    }
    assert_eq!(
        resolve_drama3_voice(Some("narrator-warm"), DEFAULT_DRAMA3_VOICE),
        "narrator-warm"
    );
}
