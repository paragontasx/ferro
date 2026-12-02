//! Comprehensive tests for `tts-frontend`:
//! - Full behavioral parity with Lowatt's `test_speech_norm.py`
//! - Kokoro 114-symbol vocabulary & lexicon invariants
//! - Pure-Rust English G2P (K0 utterances, overrides, morphology, contractions, numbers, OOV, fuzz)
//! - 24 kHz TTS audio shaping, breath pause, PCM16 clamping, and WAV header encoding

use std::collections::HashSet;

use tts_frontend::{
    ACTIVE_SYMBOL_COUNT, BOS_TOKEN_ID, DEFAULT_BREATH_PAUSE_MS, DEFAULT_MAX_SPAN_CHARS,
    EOS_TOKEN_ID, KOKORO_SAMPLE_RATE, KOKORO_VOCAB, VOCAB_SIZE, char_to_token_id,
    coalesce_sentences, en_lexicon, encode_wav_pcm16, f32_to_pcm16_le, is_valid_kokoro_char,
    is_valid_kokoro_voice_spec, join_segments_with_breath_pause, normalize_for_speech,
    normalize_for_speech_spans, parse_voice_spec, phonemes_to_token_ids, phonemize,
    phonemize_or_raw, shape_tts_segment, split_and_coalesce_spans, voice_pack_index,
};

fn assert_all_valid_kokoro_ipa(ipa: &str) {
    for ch in ipa.chars() {
        assert!(
            is_valid_kokoro_char(ch),
            "invalid Kokoro IPA char {:?} (U+{:04X}) in {:?}",
            ch,
            ch as u32,
            ipa
        );
    }
}

// ============================================================================
// 1. Speech Normalizer Tests (Lowatt `test_speech_norm.py` Behavioral Parity)
// ============================================================================

#[test]
fn test_gpu_and_cpu_model_numbers() {
    assert_eq!(
        normalize_for_speech("RTX 5090 costs ~$1,999 with 32GB VRAM.", false),
        "RTX fifty ninety costs about 1,999 dollars with 32 gigabytes VRAM."
    );
    assert_eq!(
        normalize_for_speech("RTX 5090 Ti vs RX 7900 XTX and i9-14900K", true),
        "RTX fifty ninety [Ti](/tˌiˈI/) vs RX seventy nine hundred XTX and i9 fourteen nine hundred K"
    );
    assert_eq!(
        normalize_for_speech("Upgrade from GTX 1080 to RTX 4070 Super.", false),
        "Upgrade from GTX ten eighty to RTX forty seventy Super."
    );
    assert_eq!(
        normalize_for_speech("RTX 4090 Ti, M5 Max, and H100 cluster.", true),
        "RTX forty ninety [Ti](/tˌiˈI/), M5 Max, and H one hundred cluster."
    );
}

#[test]
fn test_ignores_stray_symbols_and_markdown() {
    assert_eq!(
        normalize_for_speech("Ignore $# and ~^| symbols please!", false),
        "Ignore and symbols please!"
    );
    assert_eq!(
        normalize_for_speech("Ranked #1 in C# and C++.", false),
        "Ranked number 1 in C sharp and C plus plus."
    );
    let md = "## Heading\n- First item with `code`\n- Second [link](https://example.com)\n```rust\nfn main() {}\n```";
    let out = normalize_for_speech(md, false);
    assert!(out.contains("Heading"), "out={out}");
    assert!(out.contains("First item with code"), "out={out}");
    assert!(out.contains("Second link"), "out={out}");
    assert!(
        !out.contains("fn main"),
        "code block must be dropped: {out}"
    );
    for bad in ['#', '`', '[', ']', '*'] {
        assert!(!out.contains(bad), "unexpected symbol {bad} in {out}");
    }
}

#[test]
fn test_real_scout_trace_prices_ranges_and_slashes() {
    let raw = "Scout finished: Here's a short list of private chefs / caterers in Limassol, Cyprus: \
        Platforms Take a Chef, 72+ vetted chefs; ~$224/guest (3–6 guests), ~$257/guest (2 guests), ~$185/guest (13+);";
    let out = normalize_for_speech(raw, true);
    assert!(out.contains("private chefs or caterers"), "out={out}");
    assert!(out.contains("[Limassol](/lˌɪməsˈɔl/)"), "out={out}");
    assert!(out.contains("over 72 vetted chefs"), "out={out}");
    assert!(
        out.contains("about 224 dollars per guest, 3 to 6 guests"),
        "out={out}"
    );
    assert!(
        out.contains("about 257 dollars per guest, 2 guests"),
        "out={out}"
    );
    assert!(
        out.contains("about 185 dollars per guest, over 13"),
        "out={out}"
    );

    let cleaned_ipa = out.replace("[Limassol](/lˌɪməsˈɔl/)", "Limassol");
    for bad in ['$', '~', '/', ';', '(', ')', '+'] {
        assert!(
            !cleaned_ipa.contains(bad),
            "unexpected symbol {bad} in {cleaned_ipa}"
        );
    }
}

#[test]
fn test_versions_dates_ports_units_and_ipa_lexicon() {
    let out = normalize_for_speech(
        "API v2.3.1 on 127.0.0.1:4173 took ~27ms (CUDA + MLX + SQLite + JSON).",
        true,
    );
    assert!(
        out.contains("[API](/ˌApˌiˈI/) version 2 point 3 point 1"),
        "out={out}"
    );
    assert!(out.contains("localhost port 4173"), "out={out}");
    assert!(out.contains("about 27 milliseconds"), "out={out}");
    assert!(
        out.contains(
            "[CUDA](/kˈudə/) plus [MLX](/ˌɛmˌɛlˈɛks/) plus [SQLite](/sˈikwəlˌIt/) plus [JSON](/ʤˈAsən/)"
        ),
        "out={out}"
    );

    let out2 = normalize_for_speech(
        "Llama-3.3-70B and Qwen3 on Lowatt at 2026-12-02 (~120 tok/s, 99.5%).",
        true,
    );
    assert!(out2.contains("Llama 3 point 3, 70B"), "out2={out2}");
    assert!(out2.contains("[Qwen](/kwˈɛn/) 3"), "out2={out2}");
    assert!(out2.contains("[Lowatt](/lˈOwɑt/)"), "out2={out2}");
    assert!(out2.contains("December 2nd, 2026"), "out2={out2}");
    assert!(out2.contains("about 120 tokens per second"), "out2={out2}");
    assert!(out2.contains("99.5 percent"), "out2={out2}");

    let out3 = normalize_for_speech(
        "Ferro CLI runs TTS and ASR on vLLM at 24kHz using 16GiB RAM at 24°C and 72°F (100 km/h).",
        true,
    );
    assert!(out3.contains("[Ferro](/fˈɛɹO/)"), "out3={out3}");
    assert!(out3.contains("[CLI](/sˌiˌɛlˈI/)"), "out3={out3}");
    assert!(out3.contains("[TTS](/tˌitˌiˈɛs/)"), "out3={out3}");
    assert!(out3.contains("[ASR](/ˌAˌɛsˈɑɹ/)"), "out3={out3}");
    assert!(out3.contains("[vLLM](/vˌiˌɛlˌɛlˈɛm/)"), "out3={out3}");
    assert!(out3.contains("24 kilohertz"), "out3={out3}");
    assert!(out3.contains("16 gibibytes"), "out3={out3}");
    assert!(out3.contains("24 degrees Celsius"), "out3={out3}");
    assert!(out3.contains("72 degrees Fahrenheit"), "out3={out3}");
    assert!(out3.contains("100 kilometers per hour"), "out3={out3}");
}

#[test]
fn test_urls_and_file_paths() {
    assert_eq!(
        normalize_for_speech(
            "Check crates/lowatt-runtime/src/jobs.rs and https://docs.runpod.io/serverless/endpoints",
            false,
        ),
        "Check jobs dot R S and docs dot runpod dot io"
    );
}

#[test]
fn test_phone_numbers_read_in_natural_digit_groups() {
    assert_eq!(
        normalize_for_speech("+357 99 23 45 93", false),
        "plus three five seven... ninety-nine... twenty-three... forty-five... ninety-three"
    );
    assert_eq!(
        normalize_for_speech("+357 99-23-45-93", false),
        "plus three five seven... ninety-nine... twenty-three... forty-five... ninety-three"
    );
    assert_eq!(
        normalize_for_speech(
            "Approval needed for Relay: Send message to +357 99 234593. Say yes to approve or no to cancel.",
            false,
        ),
        "Approval needed for Relay, Send message to plus three five seven... ninety-nine... twenty-three... forty-five... ninety-three. Say yes to approve or no to cancel."
    );
    assert_eq!(
        normalize_for_speech("+35799234593", false),
        "plus three five seven... ninety-nine... twenty-three... forty-five... ninety-three"
    );
    assert_eq!(
        normalize_for_speech("+1 (555) 234-5678", false),
        "plus one... five five five... two three four... fifty-six... seventy-eight"
    );
    assert_eq!(
        normalize_for_speech("Call 99 05 00 93.", false),
        "Call ninety-nine... oh five... zero zero... ninety-three."
    );
    assert_eq!(
        normalize_for_speech("Phone: 99234593", false),
        "Phone ninety-nine... twenty-three... forty-five... ninety-three"
    );

    // Span splitting paces phone spans slower (0.82x) while prose stays 1.0x.
    let spans =
        normalize_for_speech_spans("Send message to +357 99 234593. Say yes to approve.", false);
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0], ("Send message to".to_string(), 1.0));
    assert_eq!(
        spans[1],
        (
            "plus three five seven... ninety-nine... twenty-three... forty-five... ninety-three."
                .to_string(),
            0.82
        )
    );
    assert_eq!(spans[2], ("Say yes to approve.".to_string(), 1.0));

    // Dates and comma-formatted large numbers must NOT be misread as phone numbers.
    assert_eq!(
        normalize_for_speech("On 2026-12-02 revenue hit $1,999,000.", false),
        "On December 2nd, 2026 revenue hit 1,999,000 dollars."
    );
}

#[test]
fn test_sentence_splitting_and_coalescing() {
    let short = coalesce_sentences(&["Hello there.", "Ferro is ready."], DEFAULT_MAX_SPAN_CHARS);
    assert_eq!(short, vec!["Hello there. Ferro is ready."]);

    let long_prose = "First sentence is comfortably clear and concise. ".repeat(10);
    let spans = split_and_coalesce_spans(&long_prose, DEFAULT_MAX_SPAN_CHARS);
    assert!(spans.len() >= 2, "expected multiple spans, got {spans:?}");
    for span in &spans {
        assert!(
            span.chars().count() <= DEFAULT_MAX_SPAN_CHARS,
            "span exceeded 280 chars: {} ({:?})",
            span.chars().count(),
            span
        );
    }
}

#[test]
fn test_voice_spec_parsing_and_validation() {
    let parsed = parse_voice_spec("af_heart:0.7,af_bella:0.3");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].0, "af_heart");
    assert!((parsed[0].1 - 0.7).abs() < 1e-6);
    assert_eq!(parsed[1].0, "af_bella");
    assert!((parsed[1].1 - 0.3).abs() < 1e-6);

    let equal = parse_voice_spec("af_heart,af_bella");
    assert_eq!(equal.len(), 2);
    assert!((equal[0].1 - 0.5).abs() < 1e-6);
    assert!((equal[1].1 - 0.5).abs() < 1e-6);

    let unnorm = parse_voice_spec("af_heart:3,af_bella:1");
    assert!((unnorm[0].1 - 0.75).abs() < 1e-6);
    assert!((unnorm[1].1 - 0.25).abs() < 1e-6);

    let fallback = parse_voice_spec("   ");
    assert_eq!(fallback, vec![("af_heart".to_string(), 1.0)]);

    assert!(is_valid_kokoro_voice_spec("af_heart:0.7,af_bella:0.3"));
    assert!(is_valid_kokoro_voice_spec("am_michael"));
    assert!(!is_valid_kokoro_voice_spec("haru-warm"));
    assert!(!is_valid_kokoro_voice_spec("NATF2"));
    assert!(!is_valid_kokoro_voice_spec(""));
}

// ============================================================================
// 2. Kokoro 114-Symbol Vocabulary & Built-in Lexicon Invariants
// ============================================================================

#[test]
fn test_kokoro_vocab_invariants() {
    assert_eq!(KOKORO_VOCAB.len(), ACTIVE_SYMBOL_COUNT);
    assert_eq!(ACTIVE_SYMBOL_COUNT, 114);
    assert_eq!(VOCAB_SIZE, 178);
    assert_eq!(BOS_TOKEN_ID, 0);
    assert_eq!(EOS_TOKEN_ID, 0);

    let mut seen_chars = HashSet::new();
    let mut seen_ids = HashSet::new();
    for &(ch, id) in KOKORO_VOCAB {
        assert!(seen_chars.insert(ch), "duplicate vocab char {:?}", ch);
        assert!(seen_ids.insert(id), "duplicate vocab id {}", id);
        assert!(id > 0 && (id as usize) < VOCAB_SIZE);
        assert_eq!(char_to_token_id(ch), Some(id));
    }
    // ASCII 'g' is not in Kokoro vocab; IPA 'ɡ' (U+0261) is id 92.
    assert_eq!(char_to_token_id('g'), None);
    assert_eq!(char_to_token_id('ɡ'), Some(92));
}

#[test]
fn test_en_lexicon_coverage_and_validity() {
    let entries = en_lexicon::raw_entries();
    assert!(
        en_lexicon::lexicon_len() >= 1_500,
        "expected >= 1,500 built-in lexicon entries, got {}",
        en_lexicon::lexicon_len()
    );
    let mut seen = HashSet::with_capacity(entries.len());
    for &(word, ipa) in entries {
        assert!(
            seen.insert(word),
            "duplicate lexicon entry for word {:?}",
            word
        );
        assert!(!word.is_empty());
        assert!(!ipa.is_empty(), "empty IPA for word {:?}", word);
        assert_eq!(
            word,
            word.to_ascii_lowercase(),
            "lexicon key must be lowercase: {:?}",
            word
        );
        assert_all_valid_kokoro_ipa(ipa);
    }
}

// ============================================================================
// 3. Clean-Room English G2P Tests
// ============================================================================

#[test]
fn test_g2p_k0_utterances_and_oracle_alignment() {
    // K0 utterance 0
    let u0 = "Hello, Ferro is ready.";
    let p0 = phonemize(u0);
    assert_all_valid_kokoro_ipa(&p0);
    assert_eq!(p0, "həlˈO, fˈɛɹO ɪz ɹˈɛdi.");
    assert_eq!(voice_pack_index(&p0), Some(21));
    assert_eq!(
        phonemes_to_token_ids(&p0),
        vec![
            0, 50, 83, 54, 156, 31, 3, 16, 48, 156, 86, 123, 31, 16, 102, 68, 16, 123, 156, 86, 46,
            51, 4, 0
        ]
    );

    // K0 utterance 1
    let u1 = "The RTX 5090 costs about 2000 dollars and runs 3 to 6 times faster.";
    let p1 = phonemize(u1);
    assert_all_valid_kokoro_ipa(&p1);
    assert_eq!(
        p1,
        "ði ˌɑɹtˌiˈɛks fˈɪfti nˈIndi kˈɔsts əbˈWt tˈu θˈWzᵊnd dˈɑləɹz ænd ɹˈʌnz θɹˈi tə sˈɪks tˈImz fˈæstəɹ."
    );
    assert_eq!(voice_pack_index(&p1), Some(98));
    assert_eq!(phonemes_to_token_ids(&p1).len(), 101);

    // K0 utterance 2
    let u2 = "Limassol weather is twenty four degrees Celsius.";
    let p2 = phonemize(u2);
    assert_all_valid_kokoro_ipa(&p2);
    assert_eq!(p2, "lˈɪməsɔl wˈɛðəɹ ɪz twˈɛnti fˈɔɹ dəɡɹˈiz sˈɛlsiəs.");
    assert_eq!(voice_pack_index(&p2), Some(48));
    assert_eq!(phonemes_to_token_ids(&p2).len(), 51);
}

#[test]
fn test_g2p_overrides_and_trailing_digits() {
    // Trailing digit after `[word](/ipa/)` override must not misalign.
    let out = phonemize("[Lowatt](/lˈoʊwɒt/) 2");
    assert_all_valid_kokoro_ipa(&out);
    assert_eq!(out, "lˈoʊwɒt tˈu");

    // American English flap `ɾ` inside override maps to Kokoro `T`.
    let flap = phonemize("[water](/wˈɔɾəɹ/)");
    assert_all_valid_kokoro_ipa(&flap);
    assert_eq!(flap, "wˈɔTəɹ");

    // End-to-end speech_norm -> g2p on Qwen3 + Lowatt2.
    let norm = normalize_for_speech("Qwen3 on Lowatt2 runs CUDA and JSON.", true);
    let ipa = phonemize(&norm);
    assert_all_valid_kokoro_ipa(&ipa);
    assert!(ipa.contains("kwˈɛn θɹˈi"), "ipa={ipa}");
    assert!(ipa.contains("lˈOwɑt tˈu"), "ipa={ipa}");
    assert!(ipa.contains("kˈudə"), "ipa={ipa}");
    assert!(ipa.contains("ʤˈAsən"), "ipa={ipa}");
}

#[test]
fn test_g2p_contractions_morphology_numbers_and_oov() {
    // Contractions & possessives
    let c = phonemize("I don't think Ferro's box's lid won't close.");
    assert_all_valid_kokoro_ipa(&c);
    assert!(c.contains("dˈOnt"), "c={c}");
    assert!(c.contains("fˈɛɹOz"), "c={c}");
    assert!(c.contains("bˈɑksɪz"), "c={c}");
    assert!(c.contains("wˈOnt"), "c={c}");

    // Inflectional allomorphs: plurals /s, z, ɪz/ and past /t, d, ɪd/
    let plurals = phonemize("cats dogs boxes");
    assert_all_valid_kokoro_ipa(&plurals);
    assert_eq!(plurals, "kˈæts dˈɔɡz bˈɑksɪz");

    let past = phonemize("walked played waited");
    assert_all_valid_kokoro_ipa(&past);
    assert_eq!(past, "wˈɔkt plˈAd wˈAtɪd");

    // Gerunds, adverbs, derivations, hyphenated compounds
    let morph = phonemize("quickly happiness twenty-three");
    assert_all_valid_kokoro_ipa(&morph);
    assert!(morph.contains("kwˈɪkli"), "morph={morph}");
    assert!(morph.contains("hˈæpinəs"), "morph={morph}");
    assert!(morph.contains("twˈɛnti θɹˈi"), "morph={morph}");

    // Clock times, ordinals, decimals, alphanumerics
    let nums = phonemize("At 4:30 on the 21st, M5 hit 99.5.");
    assert_all_valid_kokoro_ipa(&nums);
    assert!(nums.contains("fˈɔɹ θˈɜɹti"), "nums={nums}");
    assert!(nums.contains("twˈɛnti fˈɜɹst"), "nums={nums}");
    assert!(nums.contains("pˈYnt fˈIv"), "nums={nums}");

    // OOV proper nouns & technical terms via LTS fallback
    for oov in [
        "Krzysztof",
        "Zürich",
        "Stravinsky",
        "Kallisto",
        "Kubernetes",
        "Antigravity",
        "Hivengine",
    ] {
        let ipa = phonemize(oov);
        assert_all_valid_kokoro_ipa(&ipa);
        assert!(!ipa.is_empty(), "OOV {oov} produced empty IPA");
        assert!(ipa.len() >= 3, "OOV {oov} too short: {ipa}");
    }
}

#[test]
fn test_g2p_raw_passthrough_and_adversarial_inputs() {
    let raw = phonemize_or_raw("həlˈO, wˈɔɾəɹ! 🚫", true);
    assert_all_valid_kokoro_ipa(&raw);
    assert_eq!(raw, "həlˈO, wˈɔTəɹ!");

    for adversarial in [
        "",
        "   \n\t  ",
        "🔥🚀✨🌍",
        "你好世界",
        "[unclosed](/lˈOwɑt",
        "[]()",
        "[empty](//)",
        "!!!???...———",
        "\u{200B}\u{FEFF}\u{0000}",
        "gɾgɾ",
    ] {
        let ipa = phonemize(adversarial);
        assert_all_valid_kokoro_ipa(&ipa);
        let ids = phonemes_to_token_ids(&ipa);
        assert_eq!(ids.first(), Some(&BOS_TOKEN_ID));
        assert_eq!(ids.last(), Some(&EOS_TOKEN_ID));
    }
}

// ============================================================================
// 4. 24 kHz Audio Shaping & WAV Encoding Tests
// ============================================================================

#[test]
fn test_audio_shape_fade_and_breath_pause() {
    let mut pcm = vec![1.0_f32; 2_400];
    shape_tts_segment(&mut pcm, KOKORO_SAMPLE_RATE);

    // 8 ms @ 24 kHz = 192 samples fade on each side.
    let fade_samples = 192usize;
    assert_eq!(pcm[0], 0.0);
    assert_eq!(pcm[pcm.len() - 1], 0.0);
    // Midpoint of raised-cosine fade should be ~0.5.
    assert!((pcm[fade_samples / 2] - 0.5).abs() < 0.02);
    // Interior must be completely untouched.
    assert_eq!(pcm[fade_samples], 1.0);
    assert_eq!(pcm[1_200], 1.0);
    assert_eq!(pcm[pcm.len() - 1 - fade_samples], 1.0);
    // Monotonically non-decreasing on fade-in.
    for w in pcm[..fade_samples].windows(2) {
        assert!(w[1] >= w[0] - 1e-6);
    }

    // Breath pause: 90 ms @ 24 kHz = 2,160 zero samples.
    let seg1 = vec![0.5_f32; 100];
    let seg2 = vec![-0.5_f32; 120];
    let joined = join_segments_with_breath_pause(
        &[seg1.clone(), vec![], seg2.clone()],
        KOKORO_SAMPLE_RATE,
        DEFAULT_BREATH_PAUSE_MS,
    );
    assert_eq!(joined.len(), 100 + 2_160 + 120);
    assert!(joined[..100].iter().all(|&x| x == 0.5));
    assert!(joined[100..2_260].iter().all(|&x| x == 0.0));
    assert!(joined[2_260..].iter().all(|&x| x == -0.5));

    // Tiny buffers must not panic.
    for len in [0usize, 1, 2, 3, 4, 8] {
        let mut tiny = vec![0.75_f32; len];
        shape_tts_segment(&mut tiny, KOKORO_SAMPLE_RATE);
    }
    assert!(join_segments_with_breath_pause(&[], KOKORO_SAMPLE_RATE, 90).is_empty());
    assert!(join_segments_with_breath_pause(&[vec![], vec![]], KOKORO_SAMPLE_RATE, 90).is_empty());
}

#[test]
fn test_end_to_end_speech_norm_to_g2p_pipeline() {
    let utterances = [
        "RTX 5090 Ti costs ~$1,999 with 32GB VRAM on M5 Max or H100.",
        "Send message to +357 99 234593. Say yes to approve.",
        "API v2.3.1 on 127.0.0.1:4173 took ~27ms (CUDA + MLX + SQLite + JSON).",
    ];
    for text in utterances {
        let spans = normalize_for_speech_spans(text, true);
        assert!(!spans.is_empty());
        for (span, speed) in spans {
            assert!(speed > 0.0 && speed <= 1.0);
            let ipa = phonemize(&span);
            assert_all_valid_kokoro_ipa(&ipa);
            assert!(!ipa.is_empty(), "empty IPA for span {span:?}");
            let ids = phonemes_to_token_ids(&ipa);
            assert!(ids.len() >= 3);
            assert_eq!(ids[0], BOS_TOKEN_ID);
            assert_eq!(*ids.last().unwrap(), EOS_TOKEN_ID);
        }
    }
}

#[test]
fn test_pcm16_clamping_and_wav_header() {
    let samples = [0.0_f32, 1.0, -1.0, 2.5, -3.0, 0.5, f32::NAN];
    let pcm = f32_to_pcm16_le(&samples);
    assert_eq!(pcm.len(), samples.len() * 2);

    let decoded: Vec<i16> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c))
        .collect();
    assert_eq!(decoded, vec![0, 32767, -32767, 32767, -32767, 16384, 0]);

    let wav = encode_wav_pcm16(&samples, KOKORO_SAMPLE_RATE);
    assert_eq!(wav.len(), 44 + pcm.len());
    assert_eq!(&wav[0..4], b"RIFF");
    let riff_size = u32::from_le_bytes(wav[4..8].try_into().unwrap());
    assert_eq!(riff_size, 36 + pcm.len() as u32);
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(u32::from_le_bytes(wav[16..20].try_into().unwrap()), 16);
    assert_eq!(u16::from_le_bytes(wav[20..22].try_into().unwrap()), 1); // PCM
    assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1); // mono
    assert_eq!(
        u32::from_le_bytes(wav[24..28].try_into().unwrap()),
        KOKORO_SAMPLE_RATE
    );
    assert_eq!(
        u32::from_le_bytes(wav[28..32].try_into().unwrap()),
        KOKORO_SAMPLE_RATE * 2
    );
    assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 2); // block align
    assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16); // bits/sample
    assert_eq!(&wav[36..40], b"data");
    assert_eq!(
        u32::from_le_bytes(wav[40..44].try_into().unwrap()),
        pcm.len() as u32
    );
    assert_eq!(&wav[44..], pcm.as_slice());
}
