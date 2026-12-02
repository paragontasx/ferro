//! Clean-room pure-Rust English Grapheme-to-Phoneme (G2P) converter targeting
//! Kokoro-82M's 114-symbol IPA vocabulary.
//!
//! Zero Python, zero Misaki, and zero eSpeak runtime dependencies.
//!
//! Pipeline:
//! 1. Explicit `[word](/ipa/)` override extraction (preserving exact IPA verbatim,
//!    with American English `ɾ -> T` and ASCII `g -> ɡ` normalization).
//! 2. Punctuation preservation mapped into Kokoro's prosody symbols (`, . ! ? ; : — …`).
//! 3. Cardinal/ordinal numbers, decimals, clock times, acronyms, and mixed alphanumeric tokens.
//! 4. Built-in clean-room American English IPA lexicon with context-sensitive function words
//!    (`the` -> `ði`/`ðə`, `to` -> `tu`/`tə`).
//! 5. Morphological stemmer & affix rules (plurals, past tense, gerunds, comparatives,
//!    adverbs, derivational suffixes/prefixes, contractions, hyphenated compounds).
//! 6. Context-sensitive English letter-to-sound (LTS) fallback for OOV words & proper nouns.
//! 7. Final strict Kokoro 114-symbol vocab filter guaranteeing 100% valid token output.

use crate::en_lexicon;
use crate::vocab::{filter_to_kokoro_vocab, is_valid_kokoro_char, normalize_american_ipa_char};

/// Convert English text (optionally containing `[word](/ipa/)` overrides) into
/// a Kokoro-82M 114-symbol IPA string.
pub fn phonemize(text: &str) -> String {
    phonemize_or_raw(text, false)
}

/// Convert text to Kokoro IPA, or pass through raw phonemes when `raw_phonemes` is `true`.
///
/// In both modes, American English IPA normalizations (`ɾ -> T`, `g -> ɡ`) and
/// strict Kokoro 114-symbol vocabulary filtering are guaranteed.
pub fn phonemize_or_raw(text: &str, raw_phonemes: bool) -> String {
    if raw_phonemes {
        return filter_to_kokoro_vocab(text).trim().to_string();
    }
    let tokens = tokenize(text);
    if tokens.is_empty() {
        return String::new();
    }

    // First pass: resolve each token to raw IPA (or punctuation), keeping context
    // for GPU model numbers (`RTX 5090`) and vowel-initial lookahead (`the`/`to`).
    let mut rendered: Vec<RenderedToken> = Vec::with_capacity(tokens.len());
    let mut prev_word_upper = String::new();

    for tok in &tokens {
        match tok {
            Token::Override(ipa) => {
                let norm = normalize_override_ipa(ipa);
                if !norm.is_empty() {
                    rendered.push(RenderedToken::Word(norm));
                }
                prev_word_upper.clear();
            }
            Token::Word(w) => {
                let lower = w.to_ascii_lowercase();
                if lower == "the" {
                    rendered.push(RenderedToken::ContextThe);
                } else if lower == "to" {
                    rendered.push(RenderedToken::ContextTo);
                } else {
                    let ipa = phonemize_token(w, &prev_word_upper);
                    if !ipa.is_empty() {
                        rendered.push(RenderedToken::Word(ipa));
                    }
                }
                prev_word_upper = w.to_ascii_uppercase();
            }
            Token::Punct(p) => {
                rendered.push(RenderedToken::Punct(*p));
                if matches!(*p, '.' | '!' | '?' | ';' | ':') {
                    prev_word_upper.clear();
                }
            }
        }
    }

    // Second pass: resolve context-sensitive `the` and `to` based on the following IPA sound.
    let mut resolved: Vec<RenderedToken> = Vec::with_capacity(rendered.len());
    for i in 0..rendered.len() {
        match &rendered[i] {
            RenderedToken::ContextThe => {
                let next_vowel =
                    next_word_ipa(&rendered[i + 1..]).is_some_and(starts_with_vowel_ipa);
                let ipa = if next_vowel { "ði" } else { "ðə" };
                resolved.push(RenderedToken::Word(ipa.to_string()));
            }
            RenderedToken::ContextTo => {
                let next_vowel =
                    next_word_ipa(&rendered[i + 1..]).is_some_and(starts_with_vowel_ipa);
                let ipa = if next_vowel { "tu" } else { "tə" };
                resolved.push(RenderedToken::Word(ipa.to_string()));
            }
            other => resolved.push(other.clone()),
        }
    }

    // Assemble with clean spacing around punctuation.
    let mut out = String::new();
    let mut prev_was_open_punct = false;
    for tok in resolved {
        match tok {
            RenderedToken::Word(w) => {
                if !out.is_empty() && !prev_was_open_punct {
                    out.push(' ');
                }
                out.push_str(&w);
                prev_was_open_punct = false;
            }
            RenderedToken::Punct(p) => {
                if matches!(p, '(' | '\u{201C}') {
                    if !out.is_empty() && !prev_was_open_punct {
                        out.push(' ');
                    }
                    out.push(p);
                    prev_was_open_punct = true;
                } else if p == '\u{2014}' {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push(p);
                    prev_was_open_punct = false;
                } else {
                    out.push(p);
                    prev_was_open_punct = false;
                }
            }
            RenderedToken::ContextThe | RenderedToken::ContextTo => {}
        }
    }

    filter_to_kokoro_vocab(out.trim())
}

#[derive(Debug, Clone)]
enum Token {
    Override(String),
    Word(String),
    Punct(char),
}

#[derive(Debug, Clone)]
enum RenderedToken {
    Word(String),
    Punct(char),
    ContextThe,
    ContextTo,
}

fn next_word_ipa(slice: &[RenderedToken]) -> Option<&str> {
    for item in slice {
        match item {
            RenderedToken::Word(w) => return Some(w.as_str()),
            RenderedToken::Punct(p) if matches!(*p, ',' | '.' | '!' | '?' | ';' | ':') => {
                return None;
            }
            _ => {}
        }
    }
    None
}

fn starts_with_vowel_ipa(ipa: &str) -> bool {
    for ch in ipa.chars() {
        if matches!(ch, 'ˈ' | 'ˌ' | 'ː' | ' ') {
            continue;
        }
        return is_ipa_vowel(ch);
    }
    false
}

fn is_ipa_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'A'
            | 'I'
            | 'O'
            | 'Q'
            | 'W'
            | 'Y'
            | 'ɑ'
            | 'ɐ'
            | 'ɒ'
            | 'æ'
            | 'ɔ'
            | 'ə'
            | 'ɚ'
            | 'ɛ'
            | 'ɜ'
            | 'ɨ'
            | 'ɪ'
            | 'ʊ'
            | 'ʌ'
            | 'ø'
            | 'œ'
            | 'ᵊ'
            | 'ᵻ'
    )
}

fn normalize_override_ipa(ipa: &str) -> String {
    let mut out = String::with_capacity(ipa.len());
    for ch in ipa.chars() {
        let norm = normalize_american_ipa_char(ch);
        if is_valid_kokoro_char(norm) {
            out.push(norm);
        }
    }
    out.trim().to_string()
}

/// Tokenize input into `[word](/ipa/)` overrides, words/numbers, and Kokoro punctuation.
fn tokenize(text: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];

        if ch.is_whitespace() {
            i += 1;
            continue;
        }

        // 1. Explicit `[word](/ipa/)` override.
        if ch == '['
            && let Some((ipa, next_i)) = try_parse_ipa_override(&chars, i)
        {
            tokens.push(Token::Override(ipa));
            i = next_i;
            continue;
        }

        // 2. Ellipsis `...` -> `…` (Kokoro vocab id 10).
        if ch == '.' && i + 2 < n && chars[i + 1] == '.' && chars[i + 2] == '.' {
            tokens.push(Token::Punct('\u{2026}'));
            i += 3;
            while i < n && chars[i] == '.' {
                i += 1;
            }
            continue;
        }

        // 3. Word, number, contraction, decimal, clock time, or hyphenated compound.
        if is_token_start(ch) {
            let mut word = String::new();
            while i < n {
                let c = chars[i];
                if c.is_alphanumeric() {
                    word.push(c);
                    i += 1;
                } else if (c == '\'' || c == '\u{2019}')
                    && !word.is_empty()
                    && i + 1 < n
                    && chars[i + 1].is_alphabetic()
                {
                    word.push('\'');
                    i += 1;
                } else if c == '-'
                    && !word.is_empty()
                    && i + 1 < n
                    && chars[i + 1].is_alphanumeric()
                {
                    word.push('-');
                    i += 1;
                } else if (c == '.' || c == ',' || c == ':')
                    && word.chars().last().is_some_and(|p| p.is_ascii_digit())
                    && i + 1 < n
                    && chars[i + 1].is_ascii_digit()
                {
                    word.push(c);
                    i += 1;
                } else {
                    break;
                }
            }
            if !word.is_empty() {
                tokens.push(Token::Word(word));
            }
            continue;
        }

        // 4. Kokoro prosody punctuation.
        match ch {
            ',' | '.' | '!' | '?' | ';' | ':' | '\u{2014}' | '\u{2026}' | '(' | ')' | '"'
            | '\u{201C}' | '\u{201D}' => {
                tokens.push(Token::Punct(ch));
            }
            '\u{2013}' => {
                tokens.push(Token::Punct('\u{2014}'));
            }
            _ => {}
        }
        i += 1;
    }

    tokens
}

fn try_parse_ipa_override(chars: &[char], start: usize) -> Option<(String, usize)> {
    let n = chars.len();
    let mut j = start + 1;
    while j < n && chars[j] != ']' && chars[j] != '[' {
        j += 1;
    }
    if j >= n || chars[j] != ']' {
        return None;
    }
    if j + 2 >= n || chars[j + 1] != '(' || chars[j + 2] != '/' {
        return None;
    }
    let ipa_start = j + 3;
    let mut k = ipa_start;
    while k + 1 < n {
        if chars[k] == '/' && chars[k + 1] == ')' {
            let ipa: String = chars[ipa_start..k].iter().collect();
            return Some((ipa, k + 2));
        }
        k += 1;
    }
    None
}

fn is_token_start(ch: char) -> bool {
    ch.is_alphanumeric()
}

fn is_gpu_prefix_word(upper: &str) -> bool {
    matches!(
        upper,
        "RTX" | "GTX" | "RX" | "GT" | "ARC" | "RADEON" | "GEFORCE" | "RYZEN" | "QUADRO"
    )
}

fn phonemize_token(raw: &str, prev_word_upper: &str) -> String {
    // 1. Hyphenated compound (e.g. "twenty-three", "real-time").
    if raw.contains('-') {
        let parts: Vec<String> = raw
            .split('-')
            .filter(|p| !p.is_empty())
            .map(|p| phonemize_token(p, ""))
            .filter(|p| !p.is_empty())
            .collect();
        return parts.join(" ");
    }

    // 2. Clock time `HH:MM`.
    if let Some((hh, mm)) = raw.split_once(':')
        && !hh.is_empty()
        && !mm.is_empty()
        && hh.bytes().all(|b| b.is_ascii_digit())
        && mm.bytes().all(|b| b.is_ascii_digit())
        && mm.len() == 2
    {
        return phonemize_clock_time(hh, mm);
    }

    // 3. Pure integer or comma-formatted integer (`2000`, `1,999`, `5090`).
    let stripped_commas = raw.replace(',', "");
    if !stripped_commas.is_empty() && stripped_commas.bytes().all(|b| b.is_ascii_digit()) {
        if stripped_commas.len() == 4 && is_gpu_prefix_word(prev_word_upper) {
            return phonemize_gpu_number(&stripped_commas);
        }
        return phonemize_number_str(&stripped_commas);
    }

    // 4. Decimal or dotted numeric string (`99.5`, `2.3.1`).
    if raw.contains('.') && raw.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        let parts: Vec<String> = raw
            .split('.')
            .filter(|p| !p.is_empty())
            .enumerate()
            .map(|(idx, p)| {
                if idx == 0 {
                    phonemize_number_str(p)
                } else {
                    phonemize_digits_individually(p)
                }
            })
            .collect();
        return parts.join(" pˈYnt ");
    }

    // 5. Ordinals (`1st`, `2nd`, `3rd`, `24th`).
    if let Some(ipa) = try_phonemize_ordinal(raw) {
        return ipa;
    }

    // 6. Mixed alphanumeric tokens (`M5`, `70B`, `i9`, `H100`, `Qwen3`, `3D`).
    let has_digit = raw.chars().any(|c| c.is_ascii_digit());
    let has_alpha = raw.chars().any(|c| c.is_alphabetic());
    if has_digit && has_alpha {
        return phonemize_alphanumeric(raw);
    }

    // 7. All-caps acronyms (`RTX`, `CPU`, `GPU`, `XTX`, `VRAM`, `USB`, etc.).
    if is_spelled_acronym(raw) {
        return spell_acronym(raw);
    }

    // 8. Standard alphabetic word (with optional apostrophe).
    phonemize_alpha_word(raw)
}

fn phonemize_clock_time(hh: &str, mm: &str) -> String {
    let h = hh.parse::<u64>().unwrap_or(0);
    let m = mm.parse::<u64>().unwrap_or(0);
    let h_ipa = phonemize_words(&number_to_words(h));
    if m == 0 {
        format!("{h_ipa} əklˈɑk")
    } else if m < 10 {
        let m_ipa = phonemize_words(&number_to_words(m));
        format!("{h_ipa} ˈO {m_ipa}")
    } else {
        let m_ipa = phonemize_words(&number_to_words(m));
        format!("{h_ipa} {m_ipa}")
    }
}

fn phonemize_gpu_number(digits: &str) -> String {
    let n = digits.parse::<u64>().unwrap_or(0);
    let hi = n / 100;
    let lo = n % 100;
    let spoken = if lo == 0 {
        if hi.is_multiple_of(10) {
            format!("{} thousand", number_to_words(hi / 10))
        } else {
            format!("{} hundred", number_to_words(hi))
        }
    } else if lo < 10 {
        format!("{} oh {}", number_to_words(hi), number_to_words(lo))
    } else {
        format!("{} {}", number_to_words(hi), number_to_words(lo))
    };
    phonemize_words(&spoken)
}

fn phonemize_number_str(digits: &str) -> String {
    if digits.len() > 12 || (digits.len() > 1 && digits.starts_with('0')) {
        return phonemize_digits_individually(digits);
    }
    match digits.parse::<u64>() {
        Ok(n) => phonemize_words(&number_to_words(n)),
        Err(_) => phonemize_digits_individually(digits),
    }
}

fn phonemize_digits_individually(digits: &str) -> String {
    digits
        .bytes()
        .filter(|b| b.is_ascii_digit())
        .map(|b| {
            let d = (b - b'0') as u64;
            phonemize_alpha_word(&number_to_words(d))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn try_phonemize_ordinal(raw: &str) -> Option<String> {
    let lower = raw.to_ascii_lowercase();
    let num_part = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))?;
    if num_part.is_empty() || !num_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n = num_part.parse::<u64>().ok()?;
    let words = ordinal_to_words(n);
    Some(phonemize_words(&words))
}

fn phonemize_alphanumeric(raw: &str) -> String {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut cur_is_digit: Option<bool> = None;

    for ch in raw.chars() {
        let is_d = ch.is_ascii_digit();
        if let Some(prev) = cur_is_digit
            && prev != is_d
            && !cur.is_empty()
        {
            parts.push(std::mem::take(&mut cur));
        }
        cur.push(ch);
        cur_is_digit = Some(is_d);
    }
    if !cur.is_empty() {
        parts.push(cur);
    }

    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        if part.bytes().all(|b| b.is_ascii_digit()) {
            out.push(phonemize_number_str(&part));
        } else if part.len() == 1 {
            let ch = part.chars().next().unwrap().to_ascii_lowercase();
            out.push(stress_letter(letter_ipa(ch), true));
        } else if is_spelled_acronym(&part) {
            out.push(spell_acronym(&part));
        } else {
            out.push(phonemize_alpha_word(&part));
        }
    }
    out.join(" ")
}

fn is_spelled_acronym(raw: &str) -> bool {
    let clean = raw
        .strip_suffix("'s")
        .or_else(|| raw.strip_suffix("'S"))
        .unwrap_or(raw);
    if clean.len() < 2 || clean.len() > 6 {
        return false;
    }
    if !clean.bytes().all(|b| b.is_ascii_uppercase()) {
        return false;
    }
    let lower = clean.to_ascii_lowercase();
    // Pronounceable acronyms in lexicon (CUDA, JSON, RAM, VRAM, MAX, PRO, etc.) are read as words.
    if en_lexicon::lookup(&lower).is_some() {
        return false;
    }
    // Common short English acronyms with vowels that are always spelled out.
    if matches!(
        clean,
        "AI" | "API"
            | "ASR"
            | "CLI"
            | "CPU"
            | "CSS"
            | "DNS"
            | "EOF"
            | "FAQ"
            | "FPS"
            | "GPU"
            | "GUI"
            | "HTML"
            | "HTTP"
            | "HTTPS"
            | "ID"
            | "IO"
            | "IP"
            | "IPA"
            | "JSONL"
            | "LLM"
            | "MLX"
            | "OS"
            | "PC"
            | "PCM"
            | "PDF"
            | "RGB"
            | "RTX"
            | "GTX"
            | "RX"
            | "SDK"
            | "SQL"
            | "SSD"
            | "SSH"
            | "SSL"
            | "TCP"
            | "TLS"
            | "TTS"
            | "UDP"
            | "UI"
            | "UK"
            | "URL"
            | "US"
            | "USA"
            | "USB"
            | "UX"
            | "VAD"
            | "VPN"
            | "WAV"
            | "WS"
            | "XML"
            | "XTX"
            | "XT"
            | "FE"
            | "TI"
            | "OK"
    ) {
        return true;
    }
    // Any all-caps sequence with no standard vowel letters (A, E, I, O, U) is spelled out.
    !clean
        .bytes()
        .any(|b| matches!(b, b'A' | b'E' | b'I' | b'O' | b'U'))
}

fn spell_acronym(raw: &str) -> String {
    let (base, possessive) =
        if let Some(b) = raw.strip_suffix("'s").or_else(|| raw.strip_suffix("'S")) {
            (b, true)
        } else {
            (raw, false)
        };
    let letters: Vec<char> = base
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if letters.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for (idx, &ch) in letters.iter().enumerate() {
        let is_last = idx + 1 == letters.len();
        out.push_str(&stress_letter(letter_ipa(ch), is_last));
    }
    if possessive {
        append_s_allomorph(&mut out);
    }
    out
}

fn letter_ipa(ch: char) -> &'static str {
    match ch {
        'a' => "A",
        'b' => "bi",
        'c' => "si",
        'd' => "di",
        'e' => "i",
        'f' => "ɛf",
        'g' => "ʤi",
        'h' => "Aʧ",
        'i' => "I",
        'j' => "ʤA",
        'k' => "kA",
        'l' => "ɛl",
        'm' => "ɛm",
        'n' => "ɛn",
        'o' => "O",
        'p' => "pi",
        'q' => "kju",
        'r' => "ɑɹ",
        's' => "ɛs",
        't' => "ti",
        'u' => "ju",
        'v' => "vi",
        'w' => "dʌbəlju",
        'x' => "ɛks",
        'y' => "wI",
        'z' => "zi",
        _ => "",
    }
}

fn stress_letter(ipa: &str, primary: bool) -> String {
    let mark = if primary { 'ˈ' } else { 'ˌ' };
    insert_stress_before_first_vowel(ipa, mark)
}

fn phonemize_words(phrase: &str) -> String {
    phrase
        .split_whitespace()
        .map(phonemize_alpha_word)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn phonemize_alpha_word(raw: &str) -> String {
    // Handle single ASCII letters cleanly (`K` -> `kˈA`, `R` -> `ˈɑɹ`, `a` -> `ə`, `I` -> `ˈI`).
    if raw.len() == 1 {
        let ch = raw.chars().next().unwrap();
        if ch == 'a' {
            return "ə".to_string();
        }
        if ch == 'A' {
            return "ˈA".to_string();
        }
        if ch == 'I' || ch == 'i' {
            return "ˈI".to_string();
        }
        if ch.is_ascii_alphabetic() {
            return stress_letter(letter_ipa(ch.to_ascii_lowercase()), true);
        }
    }

    let lower = normalize_latin_diacritics(raw);
    if lower.is_empty() {
        return String::new();
    }

    // 1. Direct lexicon lookup.
    if let Some(ipa) = en_lexicon::lookup(&lower) {
        return ipa.to_string();
    }

    // 2. Productive contractions (`word's`, `word're`, `word've`, `word'll`, `word'd`, `word't`).
    if let Some(ipa) = try_contraction(&lower) {
        return ipa;
    }

    // Strip any stray apostrophes for stem/LTS processing.
    let clean = lower.replace('\'', "");
    if let Some(ipa) = en_lexicon::lookup(&clean) {
        return ipa.to_string();
    }

    // 3. Morphological stemmer & affix rules against lexicon roots.
    if let Some(ipa) = try_morphology(&clean) {
        return ipa;
    }

    // 4. Context-sensitive English LTS fallback for OOV words and proper nouns.
    lts_phonemize(&clean)
}

fn normalize_latin_diacritics(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let mapped = match ch {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => {
                'a'
            }
            'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' => 'e',
            'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' => 'i',
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => {
                'o'
            }
            'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' => 'u',
            'ñ' | 'Ñ' => 'n',
            'ç' | 'Ç' => 's',
            'ý' | 'ÿ' | 'Ý' => 'y',
            'ß' => {
                out.push_str("ss");
                continue;
            }
            '\'' => '\'',
            c if c.is_ascii_alphabetic() => c.to_ascii_lowercase(),
            _ => continue,
        };
        out.push(mapped);
    }
    out
}

fn try_contraction(lower: &str) -> Option<String> {
    let (stem, suffix) = lower.rsplit_once('\'')?;
    if stem.is_empty() {
        return None;
    }
    let mut base = phonemize_alpha_word(stem);
    if base.is_empty() {
        return None;
    }
    match suffix {
        "s" => {
            append_s_allomorph(&mut base);
            Some(base)
        }
        "re" => {
            base.push_str("əɹ");
            Some(base)
        }
        "ve" => {
            base.push('v');
            Some(base)
        }
        "ll" => {
            base.push_str("əl");
            Some(base)
        }
        "d" => {
            base.push('d');
            Some(base)
        }
        "t" => {
            base.push('t');
            Some(base)
        }
        _ => None,
    }
}

fn append_s_allomorph(ipa: &mut String) {
    match ipa.chars().last() {
        Some('s' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') => ipa.push_str("ɪz"),
        Some('p' | 't' | 'k' | 'f' | 'θ') => ipa.push('s'),
        _ => ipa.push('z'),
    }
}

fn append_ed_allomorph(ipa: &mut String) {
    match ipa.chars().last() {
        Some('t' | 'd') => ipa.push_str("ɪd"),
        Some('p' | 'k' | 'f' | 's' | 'ʃ' | 'ʧ' | 'θ') => ipa.push('t'),
        _ => ipa.push('d'),
    }
}

fn try_morphology(word: &str) -> Option<String> {
    if word.len() < 4 {
        return None;
    }

    // Plurals & 3rd-person singular `-ies`, `-es`, `-s`.
    if let Some(stem) = word.strip_suffix("ies")
        && stem.len() >= 2
    {
        let cand = format!("{stem}y");
        if let Some(base) = en_lexicon::lookup(&cand) {
            let mut out = base.to_string();
            out.push('z');
            return Some(out);
        }
    }
    if let Some(stem) = word.strip_suffix("ves")
        && stem.len() >= 2
    {
        for tail in ["f", "fe"] {
            let cand = format!("{stem}{tail}");
            if let Some(base) = en_lexicon::lookup(&cand)
                && let Some(trimmed) = base.strip_suffix('f')
            {
                return Some(format!("{trimmed}vz"));
            }
        }
    }
    if let Some(stem) = word.strip_suffix("es")
        && stem.len() >= 2
    {
        if let Some(base) = en_lexicon::lookup(stem) {
            let mut out = base.to_string();
            append_s_allomorph(&mut out);
            return Some(out);
        }
        let cand_e = format!("{stem}e");
        if let Some(base) = en_lexicon::lookup(&cand_e) {
            let mut out = base.to_string();
            append_s_allomorph(&mut out);
            return Some(out);
        }
    }
    if let Some(stem) = word.strip_suffix('s')
        && !stem.ends_with('s')
        && stem.len() >= 2
        && let Some(base) = en_lexicon::lookup(stem)
    {
        let mut out = base.to_string();
        append_s_allomorph(&mut out);
        return Some(out);
    }

    // Past tense `-ied`, `-ed`, `-d`.
    if let Some(stem) = word.strip_suffix("ied")
        && stem.len() >= 2
    {
        let cand = format!("{stem}y");
        if let Some(base) = en_lexicon::lookup(&cand) {
            return Some(format!("{base}d"));
        }
    }
    if let Some(stem) = word.strip_suffix("ed")
        && stem.len() >= 2
        && let Some(base) = lookup_stem_variants(stem)
    {
        let mut out = base.to_string();
        append_ed_allomorph(&mut out);
        return Some(out);
    }

    // Gerund / present participle `-ing`.
    if let Some(stem) = word.strip_suffix("ing")
        && stem.len() >= 2
        && let Some(base) = lookup_stem_variants(stem)
    {
        return Some(format!("{base}ɪŋ"));
    }

    // Comparatives / superlatives / agent nouns `-er`, `-est`.
    if let Some(stem) = word.strip_suffix("ier")
        && stem.len() >= 2
        && let Some(base) = en_lexicon::lookup(&format!("{stem}y"))
    {
        return Some(format!("{base}əɹ"));
    }
    if let Some(stem) = word.strip_suffix("iest")
        && stem.len() >= 2
        && let Some(base) = en_lexicon::lookup(&format!("{stem}y"))
    {
        return Some(format!("{base}əst"));
    }
    if let Some(stem) = word.strip_suffix("er")
        && stem.len() >= 3
        && let Some(base) = lookup_stem_variants(stem)
    {
        return Some(format!("{base}əɹ"));
    }
    if let Some(stem) = word.strip_suffix("est")
        && stem.len() >= 3
        && let Some(base) = lookup_stem_variants(stem)
    {
        return Some(format!("{base}əst"));
    }

    // Adverbs `-ily`, `-ly`.
    if let Some(stem) = word.strip_suffix("ily")
        && stem.len() >= 2
        && let Some(base) = en_lexicon::lookup(&format!("{stem}y"))
    {
        return Some(format!("{base}li"));
    }
    if let Some(stem) = word.strip_suffix("ly")
        && stem.len() >= 3
    {
        if let Some(base) = en_lexicon::lookup(stem) {
            return Some(format!("{base}li"));
        }
        let cand_le = format!("{stem}le");
        if let Some(base) = en_lexicon::lookup(&cand_le) {
            let stripped = base
                .strip_suffix("əl")
                .or_else(|| base.strip_suffix('l'))
                .unwrap_or(base);
            return Some(format!("{stripped}li"));
        }
    }

    // Derivational suffixes.
    const DERIV_SUFFIXES: &[(&str, &str)] = &[
        ("ness", "nəs"),
        ("ment", "mənt"),
        ("ments", "mənts"),
        ("ful", "fəl"),
        ("less", "ləs"),
        ("able", "əbəl"),
        ("ible", "əbəl"),
        ("ship", "ʃɪp"),
        ("hood", "hʊd"),
        ("ward", "wəɹd"),
        ("wards", "wəɹdz"),
        ("like", "lIk"),
        ("proof", "pɹuf"),
        ("ist", "ɪst"),
        ("ism", "ɪzəm"),
        ("ize", "Iz"),
        ("ised", "Izd"),
        ("ized", "Izd"),
        ("izing", "Izɪŋ"),
        ("tion", "ʃən"),
        ("tions", "ʃənz"),
    ];
    for &(suf, ipa_suf) in DERIV_SUFFIXES {
        if let Some(stem) = word.strip_suffix(suf)
            && stem.len() >= 3
        {
            if let Some(base) = lookup_stem_variants(stem) {
                return Some(format!("{base}{ipa_suf}"));
            }
            if let Some(y_stem) = stem.strip_suffix('i')
                && let Some(base) = en_lexicon::lookup(&format!("{y_stem}y"))
            {
                return Some(format!("{base}{ipa_suf}"));
            }
        }
    }

    // Productive prefixes when the root is in the lexicon.
    const PREFIXES: &[(&str, &str)] = &[
        ("un", "ʌn"),
        ("re", "ɹi"),
        ("pre", "pɹi"),
        ("non", "nɑn"),
        ("dis", "dɪs"),
        ("mis", "mɪs"),
        ("sub", "sʌb"),
        ("over", "ˌOvəɹ"),
        ("under", "ˌʌndəɹ"),
        ("out", "Wt"),
        ("co", "kO"),
        ("auto", "ˌɔtO"),
        ("multi", "mˌʌlti"),
        ("semi", "sˌɛmi"),
        ("anti", "ˌænti"),
        ("super", "sˌupəɹ"),
        ("micro", "mˌIkɹO"),
        ("macro", "mˌækɹO"),
        ("inter", "ˌɪntəɹ"),
        ("trans", "tɹænz"),
        ("hyper", "hˌIpəɹ"),
        ("ultra", "ˌʌltɹə"),
        ("cyber", "sˌIbəɹ"),
        ("meta", "mˌɛtə"),
        ("pseudo", "sˌudO"),
    ];
    for &(pre, ipa_pre) in PREFIXES {
        if let Some(rest) = word.strip_prefix(pre)
            && rest.len() >= 3
        {
            if let Some(base) = en_lexicon::lookup(rest) {
                return Some(format!("{ipa_pre}{base}"));
            }
            if let Some(morph) = try_morphology_no_prefix(rest) {
                return Some(format!("{ipa_pre}{morph}"));
            }
        }
    }

    None
}

fn try_morphology_no_prefix(word: &str) -> Option<String> {
    if let Some(stem) = word.strip_suffix('s')
        && let Some(base) = en_lexicon::lookup(stem)
    {
        let mut out = base.to_string();
        append_s_allomorph(&mut out);
        return Some(out);
    }
    if let Some(stem) = word.strip_suffix("ed")
        && let Some(base) = lookup_stem_variants(stem)
    {
        let mut out = base.to_string();
        append_ed_allomorph(&mut out);
        return Some(out);
    }
    if let Some(stem) = word.strip_suffix("ing")
        && let Some(base) = lookup_stem_variants(stem)
    {
        return Some(format!("{base}ɪŋ"));
    }
    None
}

fn lookup_stem_variants(stem: &str) -> Option<&'static str> {
    if let Some(ipa) = en_lexicon::lookup(stem) {
        return Some(ipa);
    }
    // Silent-e restoration (`making` -> `mak` + `e` -> `make`).
    let with_e = format!("{stem}e");
    if let Some(ipa) = en_lexicon::lookup(&with_e) {
        return Some(ipa);
    }
    // Doubled final consonant (`running` -> `runn` -> `run`, `stopped` -> `stopp` -> `stop`).
    let bytes = stem.as_bytes();
    if bytes.len() >= 3
        && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
        && let Some(ipa) = en_lexicon::lookup(&stem[..stem.len() - 1])
    {
        return Some(ipa);
    }
    None
}

/// Clean-room context-sensitive English letter-to-sound (LTS) converter for OOV words.
fn lts_phonemize(word: &str) -> String {
    let chars: Vec<char> = word.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if chars.is_empty() {
        return String::new();
    }
    let n = chars.len();
    let s: String = chars.iter().collect();

    // Detect silent final `e` (e.g. `bake`, `time`, `code`, `mute`, but not `the`, `be`, `me`).
    let has_silent_e = n >= 3
        && chars[n - 1] == 'e'
        && !is_letter_vowel(chars[n - 2])
        && chars[n - 2] != 'l'
        && chars[..n - 1].iter().any(|&c| is_letter_vowel(c));
    let end_limit = if has_silent_e { n - 1 } else { n };

    let mut out = String::with_capacity(n * 2);
    let mut i = 0usize;

    while i < end_limit {
        let rest = &s[i..end_limit];

        // Multi-character suffix and cluster rules (longest match first).
        if i == 0 {
            if rest.starts_with("kn") || rest.starts_with("gn") || rest.starts_with("pn") {
                out.push('n');
                i += 2;
                continue;
            }
            if rest.starts_with("wr") || rest.starts_with("rh") {
                out.push('ɹ');
                i += 2;
                continue;
            }
            if rest.starts_with("ps") {
                out.push('s');
                i += 2;
                continue;
            }
            if rest.starts_with("wh") {
                out.push('w');
                i += 2;
                continue;
            }
            if rest.starts_with("gh") {
                out.push('ɡ');
                i += 2;
                continue;
            }
            if rest.starts_with('x') {
                out.push('z');
                i += 1;
                continue;
            }
        }

        // Common English multi-letter sequences.
        if rest.starts_with("tion") {
            out.push_str("ʃən");
            i += 4;
            continue;
        }
        if rest.starts_with("sion") {
            let voiced = i > 0 && is_letter_vowel(chars[i - 1]);
            out.push_str(if voiced { "ʒən" } else { "ʃən" });
            i += 4;
            continue;
        }
        if rest.starts_with("cian") {
            out.push_str("ʃən");
            i += 4;
            continue;
        }
        if rest.starts_with("cious") || rest.starts_with("tious") {
            out.push_str("ʃəs");
            i += 5;
            continue;
        }
        if rest.starts_with("cial") || rest.starts_with("tial") {
            out.push_str("ʃəl");
            i += 4;
            continue;
        }
        if rest.starts_with("ture") || (rest == "tur" && has_silent_e) {
            out.push_str("ʧəɹ");
            i += rest.len().min(4);
            continue;
        }
        if rest.starts_with("eigh") {
            out.push('A');
            i += 4;
            continue;
        }
        if rest.starts_with("ough") {
            out.push('O');
            i += 4;
            continue;
        }
        if rest.starts_with("igh") {
            out.push('I');
            i += 3;
            continue;
        }
        if rest.starts_with("tch") {
            out.push('ʧ');
            i += 3;
            continue;
        }
        if rest.starts_with("dge") || (rest == "dg" && has_silent_e) {
            out.push('ʤ');
            i += rest.len().min(3);
            continue;
        }
        if rest.starts_with("sch") {
            out.push_str("sk");
            i += 3;
            continue;
        }
        if rest.starts_with("ous") && rest.len() == 3 {
            out.push_str("əs");
            i += 3;
            continue;
        }
        if rest.starts_with("ing") && rest.len() == 3 {
            out.push_str("ɪŋ");
            i += 3;
            continue;
        }
        if rest.starts_with("air") || (rest == "ar" && has_silent_e) {
            out.push_str("ɛɹ");
            i += rest.len().min(3);
            continue;
        }
        if rest.starts_with("ear") || rest.starts_with("eer") {
            out.push_str("ɪɹ");
            i += 3;
            continue;
        }
        if rest.starts_with("oor") || (rest == "or" && has_silent_e) {
            out.push_str("ɔɹ");
            i += rest.len().min(3);
            continue;
        }
        if rest.starts_with("our") {
            out.push_str("Wəɹ");
            i += 3;
            continue;
        }

        // Digraphs (consonants).
        if rest.starts_with("sh") {
            out.push('ʃ');
            i += 2;
            continue;
        }
        if rest.starts_with("ch") {
            out.push('ʧ');
            i += 2;
            continue;
        }
        if rest.starts_with("th") {
            out.push('θ');
            i += 2;
            continue;
        }
        if rest.starts_with("ph") {
            out.push('f');
            i += 2;
            continue;
        }
        if rest.starts_with("ck") {
            out.push('k');
            i += 2;
            continue;
        }
        if rest.starts_with("qu") {
            out.push_str("kw");
            i += 2;
            continue;
        }
        if rest.starts_with("ng") {
            out.push('ŋ');
            i += 2;
            continue;
        }
        if rest.starts_with("nk") {
            out.push_str("ŋk");
            i += 2;
            continue;
        }
        if rest.starts_with("gh") {
            // Word-medial/final `gh` is usually silent in English.
            i += 2;
            continue;
        }
        if rest.starts_with("gu") && i + 2 < end_limit && is_front_vowel(chars[i + 2]) {
            out.push('ɡ');
            i += 2;
            continue;
        }
        if rest.starts_with("sc") && i + 2 < end_limit && is_front_vowel(chars[i + 2]) {
            out.push('s');
            i += 2;
            continue;
        }
        if rest == "mb" {
            out.push('m');
            i += 2;
            continue;
        }
        if rest == "le" && i > 0 && !is_letter_vowel(chars[i - 1]) {
            out.push_str("əl");
            i += 2;
            continue;
        }

        // Vowel teams.
        if rest.starts_with("ee") || rest.starts_with("ea") {
            out.push('i');
            i += 2;
            continue;
        }
        if rest.starts_with("oo") {
            out.push('u');
            i += 2;
            continue;
        }
        if rest.starts_with("ou") {
            out.push('W');
            i += 2;
            continue;
        }
        if rest.starts_with("ow") {
            if i + 2 == end_limit && n >= 4 {
                out.push('O');
            } else {
                out.push('W');
            }
            i += 2;
            continue;
        }
        if rest.starts_with("ai") || rest.starts_with("ay") {
            out.push('A');
            i += 2;
            continue;
        }
        if rest.starts_with("oi") || rest.starts_with("oy") {
            out.push('Y');
            i += 2;
            continue;
        }
        if rest.starts_with("au") || rest.starts_with("aw") {
            out.push('ɔ');
            i += 2;
            continue;
        }
        if rest.starts_with("oa") || rest.starts_with("oe") {
            out.push('O');
            i += 2;
            continue;
        }
        if rest.starts_with("ie") {
            out.push(if i + 2 == end_limit && n <= 4 {
                'I'
            } else {
                'i'
            });
            i += 2;
            continue;
        }
        if rest.starts_with("ei") || rest.starts_with("ey") {
            out.push(if i + 2 == end_limit { 'i' } else { 'A' });
            i += 2;
            continue;
        }
        if rest.starts_with("eu") || rest.starts_with("ew") {
            out.push('u');
            i += 2;
            continue;
        }
        if rest.starts_with("ui") || rest.starts_with("ue") {
            out.push('u');
            i += 2;
            continue;
        }

        // R-controlled vowels (when `r` is not followed by another vowel).
        if i + 1 < end_limit
            && chars[i + 1] == 'r'
            && (i + 2 >= end_limit || !is_letter_vowel(chars[i + 2]))
        {
            match chars[i] {
                'a' => {
                    out.push_str("ɑɹ");
                    i += 2;
                    continue;
                }
                'e' | 'i' | 'u' => {
                    out.push_str(if i + 2 == end_limit && i > 1 {
                        "əɹ"
                    } else {
                        "ɜɹ"
                    });
                    i += 2;
                    continue;
                }
                'o' => {
                    out.push_str("ɔɹ");
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        // Collapse double consonants (`ll`, `ss`, `tt`, `rr`, etc., except `cc` before front vowel).
        let ch = chars[i];
        if !is_letter_vowel(ch) && i + 1 < end_limit && chars[i + 1] == ch {
            if ch == 'c' && i + 2 < end_limit && is_front_vowel(chars[i + 2]) {
                out.push_str("ks");
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        // Check if this vowel is lengthened by a silent final `e` (`VCe$`).
        let is_silent_e_target =
            has_silent_e && is_letter_vowel(ch) && i + 2 == n - 1 && !is_letter_vowel(chars[i + 1]);
        let is_open_syllable = is_letter_vowel(ch)
            && i + 2 < end_limit
            && !is_letter_vowel(chars[i + 1])
            && is_letter_vowel(chars[i + 2]);

        match ch {
            'a' => {
                if is_silent_e_target {
                    out.push('A');
                } else if i + 1 == end_limit && n > 2 {
                    out.push('ə');
                } else if is_open_syllable && i > 0 {
                    out.push('A');
                } else {
                    out.push('æ');
                }
            }
            'e' => {
                if is_silent_e_target || i + 1 == end_limit {
                    out.push('i');
                } else {
                    out.push('ɛ');
                }
            }
            'i' => {
                if is_silent_e_target {
                    out.push('I');
                } else if i + 1 == end_limit {
                    out.push('i');
                } else {
                    out.push('ɪ');
                }
            }
            'o' => {
                if is_silent_e_target || i + 1 == end_limit || is_open_syllable {
                    out.push('O');
                } else {
                    out.push('ɑ');
                }
            }
            'u' => {
                if is_silent_e_target || is_open_syllable {
                    out.push('u');
                } else {
                    out.push('ʌ');
                }
            }
            'y' => {
                if i == 0 {
                    out.push('j');
                } else if i + 1 == end_limit {
                    let prior_vowels = chars[..i].iter().filter(|&&c| is_letter_vowel(c)).count();
                    out.push(if prior_vowels == 0 { 'I' } else { 'i' });
                } else {
                    out.push('ɪ');
                }
            }
            'b' => out.push('b'),
            'c' => {
                let next_front = i + 1 < n && is_front_vowel(chars[i + 1]);
                out.push(if next_front { 's' } else { 'k' });
            }
            'd' => out.push('d'),
            'f' => out.push('f'),
            'g' => {
                let next_front = i + 1 < n && is_front_vowel(chars[i + 1]);
                out.push(if next_front { 'ʤ' } else { 'ɡ' });
            }
            'h' => out.push('h'),
            'j' => out.push('ʤ'),
            'k' => out.push('k'),
            'l' => out.push('l'),
            'm' => out.push('m'),
            'n' => out.push('n'),
            'p' => out.push('p'),
            'q' => out.push('k'),
            'r' => out.push('ɹ'),
            's' => {
                let between_vowels = i > 0
                    && i + 1 < end_limit
                    && is_letter_vowel(chars[i - 1])
                    && is_letter_vowel(chars[i + 1]);
                out.push(if between_vowels { 'z' } else { 's' });
            }
            't' => out.push('t'),
            'v' => out.push('v'),
            'w' => out.push('w'),
            'x' => out.push_str("ks"),
            'z' => out.push('z'),
            _ => {}
        }
        i += 1;
    }

    insert_stress_before_first_vowel(&out, 'ˈ')
}

fn insert_stress_before_first_vowel(ipa: &str, mark: char) -> String {
    if ipa.contains('ˈ') || ipa.contains('ˌ') {
        return ipa.to_string();
    }
    let mut out = String::with_capacity(ipa.len() + mark.len_utf8());
    let mut inserted = false;
    for ch in ipa.chars() {
        if !inserted && is_ipa_vowel(ch) {
            out.push(mark);
            inserted = true;
        }
        out.push(ch);
    }
    out
}

fn is_letter_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u')
}

fn is_front_vowel(ch: char) -> bool {
    matches!(ch, 'e' | 'i' | 'y')
}

/// Convert a non-negative integer (`0..=999_999_999_999`) to spoken English words.
pub fn number_to_words(n: u64) -> String {
    const SMALL: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    if n < 20 {
        return SMALL[n as usize].to_string();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let o = (n % 10) as usize;
        return if o == 0 {
            TENS[t].to_string()
        } else {
            format!("{} {}", TENS[t], SMALL[o])
        };
    }
    if n < 1_000 {
        let h = n / 100;
        let rem = n % 100;
        return if rem == 0 {
            format!("{} hundred", SMALL[h as usize])
        } else {
            format!("{} hundred {}", SMALL[h as usize], number_to_words(rem))
        };
    }

    const SCALES: &[(u64, &str)] = &[
        (1_000_000_000_000, "trillion"),
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ];

    let mut rem = n;
    let mut parts = Vec::new();
    for &(unit, label) in SCALES {
        if rem >= unit {
            let q = rem / unit;
            rem %= unit;
            parts.push(format!("{} {label}", number_to_words(q)));
        }
    }
    if rem > 0 {
        parts.push(number_to_words(rem));
    }
    parts.join(" ")
}

fn ordinal_to_words(n: u64) -> String {
    let base = number_to_words(n);
    let mut words: Vec<&str> = base.split_whitespace().collect();
    let Some(last) = words.pop() else {
        return base;
    };
    let ord_last = match last {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => "fifth".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        w if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
        w => format!("{w}th"),
    };
    if words.is_empty() {
        ord_last
    } else {
        format!("{} {ord_last}", words.join(" "))
    }
}
