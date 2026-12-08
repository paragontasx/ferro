//! Deterministic clean-room speech normalizer, sentence span coalescer,
//! and Kokoro voice blend parser.
//!
//! Converts raw assistant output (markdown, GPU/CPU SKUs, prices, phone numbers,
//! units, dates, versions, URLs, paths, and stray symbols) into natural spoken
//! English with optional Kokoro inline IPA overrides (`[word](/ipa/)`).

use std::sync::LazyLock;

use regex::{Captures, Regex};

/// Default maximum characters per coalesced prose synthesis span.
pub const DEFAULT_MAX_SPAN_CHARS: usize = 280;

/// Speed multiplier applied to spoken phone-number spans for clarity.
pub const PHONE_SPEED_SCALE: f32 = 0.82;

const PHONE_OPEN: char = '\u{E000}';
const PHONE_CLOSE: char = '\u{E001}';
const CUE_PLACEHOLDER_BASE: u32 = 0xE100;

const MONTHS: [&str; 13] = [
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

const ONES: [&str; 20] = [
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

const VALID_VOICE_PREFIXES: &[&str] = &[
    "af_", "am_", "bf_", "bm_", "ef_", "em_", "ff_", "hf_", "hm_", "if_", "im_", "jf_", "jm_",
    "pf_", "pm_", "zf_", "zm_",
];

struct CompiledPatterns {
    drama3_cue: Regex,
    fenced_code: Regex,
    md_image: Regex,
    md_link: Regex,
    md_heading: Regex,
    md_blockquote: Regex,
    md_hr: Regex,
    md_table_sep: Regex,
    md_bullet: Regex,
    pipe_between: Regex,
    cpp: Regex,
    csharp: Regex,
    fsharp: Regex,
    node_js: Regex,
    next_js: Regex,
    vue_js: Regex,
    loopback_port: Regex,
    localhost_port: Regex,
    url: Regex,
    file_path: Regex,
    iso_date: Regex,
    intl_phone: Regex,
    paren_phone: Regex,
    hyphen_phone: Regex,
    space_phone: Regex,
    context_phone: Regex,
    arrows: Regex,
    gte: Regex,
    lte: Regex,
    currency_range: Regex,
    currency: Regex,
    hyphen_decimal: Regex,
    version: Regex,
    model_prefix: Regex,
    standalone_sku: Regex,
    intel_cpu: Regex,
    standalone_cpu: Regex,
    accel_sku: Regex,
    temp_unit: Regex,
    unit: Regex,
    approx_num: Regex,
    num_range: Regex,
    plus_count: Regex,
    ranked_num: Regex,
    percent: Regex,
    ampersand: Regex,
    email: Regex,
    tok_per_s: Regex,
    km_per_h: Regex,
    fraction: Regex,
    slash_words: Regex,
    word_plus_word: Regex,
    stray_symbols: Regex,
    standalone_plus_eq: Regex,
    short_paren: Regex,
    semicolon: Regex,
    dash_pause: Regex,
    multi_comma: Regex,
    comma_before_term: Regex,
    many_dots: Regex,
    repeat_exclam_q: Regex,
    leading_punct: Regex,
    lexicon_digit_split: Regex,
    gpu_ti: Regex,
    ipa_lexicon: Vec<(Regex, &'static str)>,
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("compiled speech_norm regex must be valid")
}

static RE: LazyLock<CompiledPatterns> = LazyLock::new(|| CompiledPatterns {
    // Fish Audio Drama 3 inline delivery/prosody cues (`[chuckle]`, `[sighs]`, `[whispers]`,
    // `[clears throat]`, etc.) and explicit speaker turns (`<|speaker:0|>`).
    // Excludes markdown links `[label](url)` (handled before cue protection).
    drama3_cue: re(r"<\|speaker:\d+\|>|\[[A-Za-z][A-Za-z0-9 _'-]{0,40}\]"),
    fenced_code: re(r"(?s)```.*?```"),
    md_image: re(r"!\[([^\]]*)\]\([^)]*\)"),
    md_link: re(r"\[([^\]]+)\]\([^)]*\)"),
    md_heading: re(r"(?m)^\s*#{1,6}\s*"),
    md_blockquote: re(r"(?m)^\s*>\s*"),
    md_hr: re(r"(?m)^\s*[-*_]{3,}\s*$"),
    md_table_sep: re(r"(?m)^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$"),
    md_bullet: re(r"(?m)^\s*[-*•]\s+"),
    pipe_between: re(r"([A-Za-z0-9)])\s*\|\s*([A-Za-z0-9(])"),
    cpp: re(r"\bC\+\+"),
    csharp: re(r"\bC#"),
    fsharp: re(r"\bF#"),
    node_js: re(r"(?i)\bNode\.js\b"),
    next_js: re(r"(?i)\bNext\.js\b"),
    vue_js: re(r"(?i)\bVue\.js\b"),
    loopback_port: re(r"\b127\.0\.0\.1:(\d{2,5})\b"),
    localhost_port: re(r"(?i)\blocalhost:(\d{2,5})\b"),
    url: re(r"https?://\S+"),
    file_path: re(r"(?:~|/[A-Za-z0-9._-]+|[A-Za-z0-9._-]+)(?:/[A-Za-z0-9._-]+){2,}"),
    iso_date: re(r"\b(20\d{2}|19\d{2})-(\d{2})-(\d{2})\b"),
    intl_phone: re(r"\+\d{1,3}(?:[\s().-]*\d){6,14}\b"),
    paren_phone: re(r"\(\d{2,4}\)[\s.-]*\d{2,4}(?:[\s.-]+\d{2,6}){1,3}\b"),
    hyphen_phone: re(r"(?:\d{1,4}-){2,4}\d{2,6}\b"),
    space_phone: re(r"(?:\d{2,5}\s+){2,4}\d{2,6}\b"),
    context_phone: re(
        r"(?i)\b(call|calling|phone|tel|telephone|number|dial|whatsapp|mobile|cell|text|texting|sms|reach|message\s+to)\s*:?\s*(\d{7,12})\b",
    ),
    arrows: re(r"\s*(?:->|=>|→)\s*"),
    gte: re(r"\s*>=\s*"),
    lte: re(r"\s*<=\s*"),
    currency_range: re(
        r"(?P<approx>~\s*)?(?P<sym>[$€£¥])\s*(?P<lo>\d[\d,]*(?:\.\d+)?)\s*[-–—]\s*[$€£¥]?\s*(?P<hi>\d[\d,]*(?:\.\d+)?)(?P<mag>[kKmMbBtT])?(?:\s*/\s*(?P<per>[A-Za-z]+))?",
    ),
    currency: re(
        r"(?P<approx>~\s*)?(?P<sym>[$€£¥])\s*(?P<amt>\d[\d,]*(?:\.\d+)?)(?P<mag>[kKmMbBtT])?(?:\s*/\s*(?P<per>[A-Za-z]+))?",
    ),
    hyphen_decimal: re(r"\b([A-Za-z][A-Za-z0-9]*)-(\d+)\.(\d+)(?:-([A-Za-z0-9]+))?\b"),
    version: re(r"\bv(\d+(?:\.\d+)+)\b"),
    model_prefix: re(
        r"(?i)\b(RTX|GTX|RX|GT|ARC|HD|RADEON|GEFORCE|RYZEN|CORE|INTEL|EPYC|XEON|QUADRO|TESLA|PRO)\s*-?\s*(\d{4,5})([A-Za-z0-9]{0,3})\b",
    ),
    standalone_sku: re(r"\b(\d{4})\s+(Ti|Super|XT|XTX|FE|Pro|Max|Ultra)\b"),
    intel_cpu: re(r"(?i)\b(i[3579])\s*-\s*(1[234]\d00)([KFSkfs]{1,2})?\b"),
    standalone_cpu: re(r"\b(1[234]\d00)([KFSkfs]{1,2})\b"),
    accel_sku: re(r"\b([HAB])([12]00)\b"),
    temp_unit: re(r"(?P<approx>~\s*)?(?P<num>-?\d+(?:\.\d+)?)\s*°\s*(?P<scale>[CFcf])\b"),
    unit: re(
        r"(?P<approx>~\s*)?(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>TiB|GiB|MiB|KiB|Gbps|Mbps|Kbps|GHz|MHz|kHz|Hz|TB|GB|MB|KB|ms|us|µs|ns|fps|mph|kph|km|kg|mg|ml|cm|mm|W)\b",
    ),
    approx_num: re(r"~\s*(\d[\d,]*(?:\.\d+)?)"),
    num_range: re(r"\b(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\b"),
    plus_count: re(r"\b(\d[\d,]*)\+"),
    ranked_num: re(r"#(\d+)\b"),
    percent: re(r"(\d+(?:\.\d+)?)\s*%"),
    ampersand: re(r"\s*&\s*"),
    email: re(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"),
    tok_per_s: re(r"(?i)\btok/s\b"),
    km_per_h: re(r"(?i)\bkm/h\b"),
    fraction: re(r"\b(\d{1,2})/(\d{1,2})\b"),
    slash_words: re(r"\b([A-Za-z0-9]+)\s*/\s*([A-Za-z]+)\b"),
    word_plus_word: re(r"([A-Za-z0-9)])\s+\+\s+([A-Za-z0-9(])"),
    stray_symbols: re(r"[$#~^|`*\\<>\[\]{}@/•]+"),
    standalone_plus_eq: re(r"[+=]+"),
    short_paren: re(r"\s*\(([^()]{1,80})\)"),
    semicolon: re(r"\s*;\s*"),
    dash_pause: re(r"\s*[—–]\s*"),
    multi_comma: re(r",\s*,+"),
    comma_before_term: re(r",\s*([.!?])"),
    many_dots: re(r"\.{4,}"),
    repeat_exclam_q: re(r"([!?]){2,}"),
    leading_punct: re(r"^\s*[,.;:]+\s*"),
    lexicon_digit_split: re(r"(?i)\b(Qwen|Lowatt|Ferro)(\d)"),
    gpu_ti: re(r"\b(fifty|forty|thirty|twenty|sixty|seventy|eighty|ninety)\s+Ti\b"),
    ipa_lexicon: vec![
        (re(r"(?i)\bLowatt\b"), "[Lowatt](/lˈOwɑt/)"),
        (re(r"(?i)\bFerro\b"), "[Ferro](/fˈɛɹO/)"),
        (re(r"(?i)\bLimassol\b"), "[Limassol](/lˌɪməsˈɔl/)"),
        (re(r"\bCUDA\b"), "[CUDA](/kˈudə/)"),
        (re(r"\bJSON\b"), "[JSON](/ʤˈAsən/)"),
        (re(r"(?i)\bSQLite\b"), "[SQLite](/sˈikwəlˌIt/)"),
        (re(r"(?i)\bQwen\b"), "[Qwen](/kwˈɛn/)"),
        (re(r"(?i)\bPyTorch\b"), "[PyTorch](/pˈI tˈɔɹʧ/)"),
        (re(r"\bMLX\b"), "[MLX](/ˌɛmˌɛlˈɛks/)"),
        (re(r"\bCLI\b"), "[CLI](/sˌiˌɛlˈI/)"),
        (re(r"\bAPI\b"), "[API](/ˌApˌiˈI/)"),
        (re(r"\bTTS\b"), "[TTS](/tˌitˌiˈɛs/)"),
        (re(r"\bASR\b"), "[ASR](/ˌAˌɛsˈɑɹ/)"),
        (re(r"\bvLLM\b"), "[vLLM](/vˌiˌɛlˌɛlˈɛm/)"),
    ],
});

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn prev_char_is_word(s: &str, byte_idx: usize) -> bool {
    s[..byte_idx].chars().next_back().is_some_and(is_word_char)
}

fn next_char_is_word(s: &str, byte_idx: usize) -> bool {
    s[byte_idx..].chars().next().is_some_and(is_word_char)
}

fn two_digit_word(n: usize) -> String {
    if n < 20 {
        return ONES[n].to_string();
    }
    let tens = n / 10;
    let ones = n % 10;
    if ones == 0 {
        TENS[tens].to_string()
    } else {
        format!("{} {}", TENS[tens], ONES[ones])
    }
}

fn ordinal_day(day: u32) -> String {
    let suffix = if (11..=13).contains(&(day % 100)) {
        "th"
    } else {
        match day % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        }
    };
    format!("{day}{suffix}")
}

fn speak_model_number(num_str: &str) -> String {
    let Ok(n) = num_str.parse::<usize>() else {
        return num_str.to_string();
    };
    match num_str.len() {
        4 => {
            let hi = n / 100;
            let lo = n % 100;
            if lo == 0 {
                if hi.is_multiple_of(10) {
                    format!("{} thousand", ONES[hi / 10])
                } else {
                    format!("{} hundred", two_digit_word(hi))
                }
            } else if lo < 10 {
                format!("{} oh {}", two_digit_word(hi), ONES[lo])
            } else {
                format!("{} {}", two_digit_word(hi), two_digit_word(lo))
            }
        }
        5 => {
            let hi = n / 1000;
            let lo = n % 1000;
            let rem_h = lo / 100;
            let rem_lo = lo % 100;
            if rem_lo == 0 && rem_h > 0 {
                format!("{} {} hundred", two_digit_word(hi), ONES[rem_h])
            } else if lo == 0 {
                format!("{} thousand", two_digit_word(hi))
            } else {
                num_str.to_string()
            }
        }
        _ => num_str.to_string(),
    }
}

fn split_alnum_runs(s: &str) -> String {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut cur_is_digit: Option<bool> = None;
    for ch in s.chars() {
        if !ch.is_ascii_alphanumeric() {
            continue;
        }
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
    parts.join(" ")
}

fn chunk_digits(digits: &str) -> Vec<&str> {
    let n = digits.len();
    match n {
        0 => vec![],
        1..=3 => vec![digits],
        4 => vec![&digits[..2], &digits[2..]],
        5 => vec![&digits[..2], &digits[2..]],
        6 => vec![&digits[..2], &digits[2..4], &digits[4..]],
        7 => vec![&digits[..3], &digits[3..5], &digits[5..]],
        8 => vec![&digits[..2], &digits[2..4], &digits[4..6], &digits[6..]],
        9 => vec![&digits[..3], &digits[3..5], &digits[5..7], &digits[7..]],
        10 => vec![&digits[..3], &digits[3..6], &digits[6..8], &digits[8..]],
        11 => {
            if digits.starts_with('1') {
                vec![
                    &digits[..1],
                    &digits[1..4],
                    &digits[4..7],
                    &digits[7..9],
                    &digits[9..],
                ]
            } else {
                vec![
                    &digits[..3],
                    &digits[3..5],
                    &digits[5..7],
                    &digits[7..9],
                    &digits[9..],
                ]
            }
        }
        _ => {
            let mut chunks = vec![&digits[..3]];
            let mut rest = &digits[3..];
            while rest.len() > 3 {
                chunks.push(&rest[..2]);
                rest = &rest[2..];
            }
            if !rest.is_empty() {
                chunks.push(rest);
            }
            chunks
        }
    }
}

fn speak_phone_chunk(chunk: &str) -> String {
    if chunk.len() == 2 {
        if chunk == "00" {
            return "zero zero".to_string();
        }
        let bytes = chunk.as_bytes();
        if bytes[0] == b'0' {
            let d = (bytes[1] - b'0') as usize;
            return format!("oh {}", ONES[d]);
        }
        let n = chunk.parse::<usize>().unwrap_or(0);
        if n < 20 {
            return ONES[n].to_string();
        }
        let tens = n / 10;
        let ones = n % 10;
        return if ones == 0 {
            TENS[tens].to_string()
        } else {
            format!("{}-{}", TENS[tens], ONES[ones])
        };
    }
    chunk
        .bytes()
        .filter(|b| b.is_ascii_digit())
        .map(|b| ONES[(b - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_digit_groups(raw: &str) -> Vec<&str> {
    let mut groups = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in raw.char_indices() {
        if ch.is_ascii_digit() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            groups.push(&raw[s..idx]);
        }
    }
    if let Some(s) = start {
        groups.push(&raw[s..]);
    }
    groups
}

fn format_phone_match(raw: &str, wrap_span: bool) -> String {
    let has_plus = raw.trim_start().starts_with('+');
    let raw_groups = extract_digit_groups(raw);
    let total_digits: usize = raw_groups.iter().map(|g| g.len()).sum();
    if !(7..=15).contains(&total_digits) {
        return raw.to_string();
    }

    // Avoid false-matching space-grouped thousands like `1 000 000`.
    if !has_plus
        && !raw.contains('-')
        && !raw.contains('(')
        && raw_groups.len() >= 2
        && raw_groups[0].len() <= 3
        && raw_groups[1..].iter().all(|g| g.len() == 3)
        && raw_groups[1] == "000"
    {
        return raw.to_string();
    }

    let mut spoken_groups = Vec::new();
    for g in &raw_groups {
        for chunk in chunk_digits(g) {
            spoken_groups.push(speak_phone_chunk(chunk));
        }
    }

    let body = spoken_groups.join("... ");
    let formatted = if has_plus {
        format!("plus {body}")
    } else {
        body
    };
    if wrap_span {
        format!("{PHONE_OPEN}{formatted}{PHONE_CLOSE}")
    } else {
        formatted
    }
}

fn replace_if_not_after_word<F>(text: &str, pattern: &Regex, mut f: F) -> String
where
    F: FnMut(&str) -> String,
{
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    for m in pattern.find_iter(text) {
        if prev_char_is_word(text, m.start()) {
            continue;
        }
        out.push_str(&text[last..m.start()]);
        out.push_str(&f(m.as_str()));
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

fn expand_phone_numbers(text: &str, wrap_span: bool) -> String {
    let s = replace_if_not_after_word(text, &RE.intl_phone, |m| format_phone_match(m, wrap_span));
    let s = replace_if_not_after_word(&s, &RE.paren_phone, |m| format_phone_match(m, wrap_span));
    let s = replace_if_not_after_word(&s, &RE.hyphen_phone, |m| format_phone_match(m, wrap_span));
    let s = replace_if_not_after_word(&s, &RE.space_phone, |m| format_phone_match(m, wrap_span));
    RE.context_phone
        .replace_all(&s, |caps: &Captures<'_>| {
            let lead = &caps[1];
            let digits = &caps[2];
            format!("{lead} {}", format_phone_match(digits, wrap_span))
        })
        .into_owned()
}

fn currency_names(sym: &str) -> (&'static str, &'static str) {
    match sym {
        "€" => ("euro", "euros"),
        "£" => ("pound", "pounds"),
        "¥" => ("yen", "yen"),
        _ => ("dollar", "dollars"),
    }
}

fn magnitude_word(mag: &str) -> Option<&'static str> {
    match mag {
        "k" | "K" => Some("thousand"),
        "m" | "M" => Some("million"),
        "b" | "B" => Some("billion"),
        "t" | "T" => Some("trillion"),
        _ => None,
    }
}

fn per_unit_word(unit: &str) -> Option<&'static str> {
    match unit.to_ascii_lowercase().as_str() {
        "s" | "sec" | "secs" => Some("second"),
        "min" | "mins" => Some("minute"),
        "h" | "hr" | "hrs" => Some("hour"),
        "d" => Some("day"),
        "wk" => Some("week"),
        "mo" => Some("month"),
        "yr" => Some("year"),
        "tok" => Some("token"),
        _ => None,
    }
}

fn unit_expansion(unit: &str) -> Option<&'static str> {
    match unit {
        "TiB" => Some("tebibytes"),
        "GiB" => Some("gibibytes"),
        "MiB" => Some("mebibytes"),
        "KiB" => Some("kibibytes"),
        "W" => Some("watts"),
        other => match other.to_ascii_lowercase().as_str() {
            "tb" => Some("terabytes"),
            "gb" => Some("gigabytes"),
            "mb" => Some("megabytes"),
            "kb" => Some("kilobytes"),
            "ms" => Some("milliseconds"),
            "us" | "µs" => Some("microseconds"),
            "ns" => Some("nanoseconds"),
            "ghz" => Some("gigahertz"),
            "mhz" => Some("megahertz"),
            "khz" => Some("kilohertz"),
            "hz" => Some("hertz"),
            "gbps" => Some("gigabits per second"),
            "mbps" => Some("megabits per second"),
            "kbps" => Some("kilobits per second"),
            "fps" => Some("frames per second"),
            "km" => Some("kilometers"),
            "kg" => Some("kilograms"),
            "mg" => Some("milligrams"),
            "ml" => Some("milliliters"),
            "cm" => Some("centimeters"),
            "mm" => Some("millimeters"),
            "mph" => Some("miles per hour"),
            "kph" => Some("kilometers per hour"),
            _ => None,
        },
    }
}

fn file_ext_word(ext: &str) -> Option<&'static str> {
    match ext {
        ".rs" => Some("dot R S"),
        ".py" => Some("dot pie"),
        ".ts" => Some("dot T S"),
        ".tsx" => Some("dot T S X"),
        ".js" => Some("dot J S"),
        ".jsx" => Some("dot J S X"),
        ".json" => Some("dot JSON"),
        ".jsonl" => Some("dot JSON L"),
        ".toml" => Some("dot toml"),
        ".yaml" | ".yml" => Some("dot yaml"),
        ".md" => Some("dot markdown"),
        ".sh" => Some("dot shell"),
        ".sql" => Some("dot sequel"),
        ".swift" => Some("dot swift"),
        ".html" => Some("dot H T M L"),
        ".css" => Some("dot C S S"),
        ".env" => Some("dot env"),
        ".log" => Some("dot log"),
        ".txt" => Some("dot text"),
        _ => None,
    }
}

fn expand_url(raw: &str) -> String {
    let trimmed = raw.trim_end_matches(['.', ',', ';', ':', ')', ']', '!', '?']);
    let trailing = &raw[trimmed.len()..];
    let after_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let after_www = after_scheme.strip_prefix("www.").unwrap_or(after_scheme);
    let host = after_www
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .replace('.', " dot ");
    if host.is_empty() {
        trailing.to_string()
    } else {
        format!("{host}{trailing}")
    }
}

fn expand_file_path(raw: &str) -> String {
    let trimmed = raw.trim_end_matches(['.', ',', ';', ':', ')', ']', '!', '?']);
    let trailing = &raw[trimmed.len()..];
    let name = trimmed.rsplit('/').next().unwrap_or("");
    if name.is_empty() {
        return trailing.to_string();
    }
    if let Some(dot_idx) = name.rfind('.')
        && dot_idx > 0
    {
        let stem = name[..dot_idx].replace(['_', '-'], " ");
        let ext = name[dot_idx..].to_ascii_lowercase();
        if let Some(spoken_ext) = file_ext_word(&ext) {
            return format!("{stem} {spoken_ext}{trailing}");
        }
    }
    format!("{}{trailing}", name.replace('_', " "))
}

fn apply_prosody_punctuation(input: &str) -> String {
    let mut text = RE.short_paren.replace_all(input, ", $1,").into_owned();
    text = text.replace(['(', ')'], ", ");
    text = RE.semicolon.replace_all(&text, ". ").into_owned();

    // Replace colons with comma pauses except inside clock times (digit:digit).
    let mut colon_fixed = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == ':' {
            let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_digit = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
            if prev_digit && next_digit {
                colon_fixed.push(':');
                i += 1;
            } else {
                while colon_fixed.ends_with(' ') {
                    colon_fixed.pop();
                }
                colon_fixed.push_str(", ");
                i += 1;
                while i < chars.len() && chars[i].is_whitespace() {
                    i += 1;
                }
            }
        } else {
            colon_fixed.push(chars[i]);
            i += 1;
        }
    }
    text = colon_fixed;

    text = RE.dash_pause.replace_all(&text, ", ").into_owned();
    text = RE.multi_comma.replace_all(&text, ", ").into_owned();

    // Collapse a single period followed by commas (`. ,` -> `. `) while preserving `...`.
    let mut dot_comma_fixed = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut idx = 0usize;
    while idx < text.len() {
        let ch = text[idx..].chars().next().unwrap();
        if ch == '.' {
            let prev_is_dot = idx > 0 && bytes[idx - 1] == b'.';
            let next_idx = idx + 1;
            let next_is_dot = next_idx < bytes.len() && bytes[next_idx] == b'.';
            if !prev_is_dot && !next_is_dot {
                let rest = &text[next_idx..];
                let ws_len = rest.len() - rest.trim_start().len();
                let after_ws = &rest[ws_len..];
                if after_ws.starts_with(',') {
                    let comma_count = after_ws.chars().take_while(|&c| c == ',').count();
                    dot_comma_fixed.push_str(". ");
                    idx = next_idx + ws_len + comma_count;
                    continue;
                }
            }
        }
        dot_comma_fixed.push(ch);
        idx += ch.len_utf8();
    }
    text = dot_comma_fixed;

    text = RE.comma_before_term.replace_all(&text, "$1").into_owned();
    text = RE.many_dots.replace_all(&text, "...").into_owned();
    text = RE.repeat_exclam_q.replace_all(&text, "$1").into_owned();
    text = RE.leading_punct.replace(&text, "").into_owned();
    text
}

fn replace_loop<F>(mut s: String, pattern: &Regex, mut repl: F) -> String
where
    F: FnMut(&Captures<'_>) -> String,
{
    loop {
        let next = pattern.replace_all(&s, |caps: &Captures<'_>| repl(caps));
        if next == s {
            return s;
        }
        s = next.into_owned();
    }
}

fn normalize_internal(
    text: &str,
    kokoro_ipa: bool,
    mark_phone_spans: bool,
    preserve_drama3_cues: bool,
) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // 1. Drop fenced code blocks & markdown links/images.
    let mut s = RE.fenced_code.replace_all(trimmed, " ").into_owned();
    s = RE.md_image.replace_all(&s, "$1").into_owned();
    s = RE.md_link.replace_all(&s, "$1").into_owned();

    // 1b. Optionally shield Drama 3 inline bracket cues (`[chuckle]`, `[sighs]`, `<|speaker:0|>`)
    //     using Private Use Area single-character placeholders so normalization leaves them intact.
    let mut saved_cues: Vec<String> = Vec::new();
    if preserve_drama3_cues {
        s = RE
            .drama3_cue
            .replace_all(&s, |c: &Captures<'_>| {
                let idx = saved_cues.len();
                if idx < 256
                    && let Some(ph) = char::from_u32(CUE_PLACEHOLDER_BASE + idx as u32)
                {
                    saved_cues.push(c[0].to_string());
                    return format!(" {ph} ");
                }
                c[0].to_string()
            })
            .into_owned();
    }

    // 2. Strip markdown headings, blockquotes, rules, table borders, bullets, and inline pipes.
    s = RE.md_heading.replace_all(&s, "").into_owned();
    s = RE.md_blockquote.replace_all(&s, "").into_owned();
    s = RE.md_hr.replace_all(&s, " ").into_owned();
    s = RE.md_table_sep.replace_all(&s, " ").into_owned();
    s = RE.md_bullet.replace_all(&s, "").into_owned();
    s = replace_loop(s, &RE.pipe_between, |c| format!("{}, {}", &c[1], &c[2]));

    // 3. Programming language names before stripping symbols.
    s = RE.cpp.replace_all(&s, "C plus plus").into_owned();
    s = RE.csharp.replace_all(&s, "C sharp").into_owned();
    s = RE.fsharp.replace_all(&s, "F sharp").into_owned();
    s = RE.node_js.replace_all(&s, "Node J S").into_owned();
    s = RE.next_js.replace_all(&s, "Next J S").into_owned();
    s = RE.vue_js.replace_all(&s, "Vue J S").into_owned();

    // 4. Localhost/IP:port, URLs, and multi-segment file paths.
    s = RE
        .loopback_port
        .replace_all(&s, "localhost port $1")
        .into_owned();
    s = RE
        .localhost_port
        .replace_all(&s, "localhost port $1")
        .into_owned();
    s = RE
        .url
        .replace_all(&s, |c: &Captures<'_>| expand_url(&c[0]))
        .into_owned();
    s = RE
        .file_path
        .replace_all(&s, |c: &Captures<'_>| expand_file_path(&c[0]))
        .into_owned();

    // 5. ISO dates (before phone numbers and hyphen rules).
    s = RE
        .iso_date
        .replace_all(&s, |c: &Captures<'_>| {
            let year = &c[1];
            let month = c[2].parse::<usize>().unwrap_or(0);
            let day = c[3].parse::<u32>().unwrap_or(0);
            if (1..=12).contains(&month) && (1..=31).contains(&day) {
                format!("{} {}, {}", MONTHS[month], ordinal_day(day), year)
            } else {
                c[0].to_string()
            }
        })
        .into_owned();

    // 5b. Phone numbers.
    s = expand_phone_numbers(&s, mark_phone_spans);

    // 6. Arrows and comparison operators.
    s = RE.arrows.replace_all(&s, ", ").into_owned();
    s = RE.gte.replace_all(&s, " at least ").into_owned();
    s = RE.lte.replace_all(&s, " at most ").into_owned();
    s = s.replace('\u{00D7}', " by ");

    // 7. Currency ranges and amounts.
    s = RE
        .currency_range
        .replace_all(&s, |c: &Captures<'_>| {
            let approx = if c.name("approx").is_some() {
                "about "
            } else {
                ""
            };
            let sym = c.name("sym").map_or("$", |m| m.as_str());
            let lo = &c["lo"];
            let hi = &c["hi"];
            let mag = c.name("mag").map_or("", |m| m.as_str());
            let per = c.name("per").map_or("", |m| m.as_str());
            let (_, plural) = currency_names(sym);
            let mag_part = magnitude_word(mag)
                .map(|w| format!(" {w}"))
                .unwrap_or_default();
            let per_part = if per.is_empty() {
                String::new()
            } else {
                let clean = per_unit_word(per).unwrap_or(per);
                format!(" per {clean}")
            };
            format!("{approx}{lo} to {hi}{mag_part} {plural}{per_part}")
        })
        .into_owned();

    s = RE
        .currency
        .replace_all(&s, |c: &Captures<'_>| {
            let approx = if c.name("approx").is_some() {
                "about "
            } else {
                ""
            };
            let sym = c.name("sym").map_or("$", |m| m.as_str());
            let amt = &c["amt"];
            let mag = c.name("mag").map_or("", |m| m.as_str());
            let per = c.name("per").map_or("", |m| m.as_str());
            let (singular, plural) = currency_names(sym);
            let mag_part = magnitude_word(mag)
                .map(|w| format!(" {w}"))
                .unwrap_or_default();
            let unit = if matches!(amt, "1" | "1.0" | "1.00") && mag_part.is_empty() {
                singular
            } else {
                plural
            };
            let per_part = if per.is_empty() {
                String::new()
            } else {
                let clean = per_unit_word(per).unwrap_or(per);
                format!(" per {clean}")
            };
            format!("{approx}{amt}{mag_part} {unit}{per_part}")
        })
        .into_owned();

    // 8. Hyphenated versioned model names (Llama-3.3-70B -> Llama 3 point 3, 70B).
    s = RE
        .hyphen_decimal
        .replace_all(&s, |c: &Captures<'_>| {
            let left = &c[1];
            let d1 = &c[2];
            let d2 = &c[3];
            match c.get(4) {
                Some(tail) if !tail.as_str().is_empty() => {
                    format!("{left} {d1} point {d2}, {}", tail.as_str())
                }
                _ => format!("{left} {d1} point {d2}"),
            }
        })
        .into_owned();

    // 9. Software versions (v2.3.1 -> version 2 point 3 point 1).
    s = RE
        .version
        .replace_all(&s, |c: &Captures<'_>| {
            let parts: Vec<&str> = c[1].split('.').collect();
            format!("version {}", parts.join(" point "))
        })
        .into_owned();

    // 10. GPU / CPU / accelerator hardware SKUs.
    s = RE
        .model_prefix
        .replace_all(&s, |c: &Captures<'_>| {
            let prefix = &c[1];
            let digits = &c[2];
            let suffix = c.get(3).map_or("", |m| m.as_str());
            let spoken = speak_model_number(digits);
            if suffix.is_empty() {
                format!("{prefix} {spoken}")
            } else {
                format!("{prefix} {spoken} {}", split_alnum_runs(suffix))
            }
        })
        .into_owned();

    s = RE
        .standalone_sku
        .replace_all(&s, |c: &Captures<'_>| {
            format!("{} {}", speak_model_number(&c[1]), &c[2])
        })
        .into_owned();

    s = RE
        .intel_cpu
        .replace_all(&s, |c: &Captures<'_>| {
            let family = &c[1];
            let spoken = speak_model_number(&c[2]);
            match c.get(3) {
                Some(suf) if !suf.as_str().is_empty() => {
                    let letters: Vec<String> = suf
                        .as_str()
                        .to_ascii_uppercase()
                        .chars()
                        .map(|ch| ch.to_string())
                        .collect();
                    format!("{family} {spoken} {}", letters.join(" "))
                }
                _ => format!("{family} {spoken}"),
            }
        })
        .into_owned();

    s = RE
        .standalone_cpu
        .replace_all(&s, |c: &Captures<'_>| {
            let spoken = speak_model_number(&c[1]);
            let letters: Vec<String> = c[2]
                .to_ascii_uppercase()
                .chars()
                .map(|ch| ch.to_string())
                .collect();
            format!("{spoken} {}", letters.join(" "))
        })
        .into_owned();

    s = RE
        .accel_sku
        .replace_all(&s, |c: &Captures<'_>| {
            let prefix = &c[1];
            let num = match &c[2] {
                "100" => "one hundred",
                "200" => "two hundred",
                other => other,
            };
            format!("{prefix} {num}")
        })
        .into_owned();

    // 11. Temperatures and units.
    s = RE
        .temp_unit
        .replace_all(&s, |c: &Captures<'_>| {
            let approx = if c.name("approx").is_some() {
                "about "
            } else {
                ""
            };
            let num = &c["num"];
            let scale = if c["scale"].eq_ignore_ascii_case("c") {
                "Celsius"
            } else {
                "Fahrenheit"
            };
            let deg = if num == "1" || num == "-1" {
                "degree"
            } else {
                "degrees"
            };
            format!("{approx}{num} {deg} {scale}")
        })
        .into_owned();

    s = RE
        .unit
        .replace_all(&s, |c: &Captures<'_>| {
            let approx = if c.name("approx").is_some() {
                "about "
            } else {
                ""
            };
            let num = &c["num"];
            let raw_unit = &c["unit"];
            let Some(expanded) = unit_expansion(raw_unit) else {
                return c[0].to_string();
            };
            let spoken_unit = if num == "1" && expanded.ends_with('s') && !expanded.ends_with("ss")
            {
                &expanded[..expanded.len() - 1]
            } else {
                expanded
            };
            format!("{approx}{num} {spoken_unit}")
        })
        .into_owned();

    s = RE.approx_num.replace_all(&s, "about $1").into_owned();

    // 12. Numeric ranges (3–6 -> 3 to 6) and plus counts (72+ -> over 72).
    s = RE.num_range.replace_all(&s, "$1 to $2").into_owned();
    {
        let mut out = String::with_capacity(s.len());
        let mut last = 0usize;
        for caps in RE.plus_count.captures_iter(&s) {
            let m = caps.get(0).unwrap();
            let after_ok = s[m.end()..].chars().next().is_none_or(|c| {
                c.is_whitespace() || matches!(c, ',' | '.' | ';' | ':' | ')' | '!' | '?')
            });
            if after_ok {
                out.push_str(&s[last..m.start()]);
                out.push_str("over ");
                out.push_str(&caps[1]);
                last = m.end();
            }
        }
        out.push_str(&s[last..]);
        s = out;
    }

    // 13. Numbered rank (#1 -> number 1).
    s = RE.ranked_num.replace_all(&s, "number $1").into_owned();

    // 14. Percentages, ampersands, emails, fractions, and slash words.
    s = RE.percent.replace_all(&s, "$1 percent").into_owned();
    s = RE.ampersand.replace_all(&s, " and ").into_owned();
    s = RE
        .email
        .replace_all(&s, |c: &Captures<'_>| {
            format!("{} at {}", &c[1], c[2].replace('.', " dot "))
        })
        .into_owned();
    s = RE
        .tok_per_s
        .replace_all(&s, "tokens per second")
        .into_owned();
    s = RE
        .km_per_h
        .replace_all(&s, "kilometers per hour")
        .into_owned();
    s = RE
        .fraction
        .replace_all(&s, |c: &Captures<'_>| match (&c[1], &c[2]) {
            ("24", "7") => "twenty four seven".to_string(),
            ("1", "2") => "one half".to_string(),
            ("1", "3") => "one third".to_string(),
            ("2", "3") => "two thirds".to_string(),
            ("1", "4") => "one quarter".to_string(),
            ("3", "4") => "three quarters".to_string(),
            ("1", "5") => "one fifth".to_string(),
            ("2", "5") => "two fifths".to_string(),
            ("3", "5") => "three fifths".to_string(),
            ("4", "5") => "four fifths".to_string(),
            ("1", "8") => "one eighth".to_string(),
            (a, b) => format!("{a} out of {b}"),
        })
        .into_owned();
    s = RE
        .slash_words
        .replace_all(&s, |c: &Captures<'_>| {
            let left = &c[1];
            let right = &c[2];
            if let Some(unit) = per_unit_word(right) {
                format!("{left} per {unit}")
            } else if left.eq_ignore_ascii_case("and") && right.eq_ignore_ascii_case("or") {
                "and or".to_string()
            } else {
                format!("{left} or {right}")
            }
        })
        .into_owned();

    // 15. Strip remaining non-spoken symbols.
    s = replace_loop(s, &RE.word_plus_word, |c| {
        format!("{} plus {}", &c[1], &c[2])
    });
    s = s.replace('_', " ");
    s = RE.stray_symbols.replace_all(&s, " ").into_owned();
    {
        let mut out = String::with_capacity(s.len());
        let mut last = 0usize;
        for m in RE.standalone_plus_eq.find_iter(&s) {
            if !prev_char_is_word(&s, m.start()) && !next_char_is_word(&s, m.end()) {
                out.push_str(&s[last..m.start()]);
                out.push(' ');
                last = m.end();
            }
        }
        out.push_str(&s[last..]);
        s = out;
    }

    // 16. Prosody punctuation polish.
    s = apply_prosody_punctuation(&s);

    // 17. Collapse whitespace.
    s = s.split_whitespace().collect::<Vec<_>>().join(" ");

    // 17b. Restore shielded Drama 3 inline cues cleanly.
    if !saved_cues.is_empty() {
        let mut restored = String::with_capacity(s.len() + saved_cues.len() * 12);
        for ch in s.chars() {
            let cp = ch as u32;
            if cp >= CUE_PLACEHOLDER_BASE
                && let Some(cue) = saved_cues.get((cp - CUE_PLACEHOLDER_BASE) as usize)
            {
                restored.push_str(cue);
                continue;
            }
            restored.push(ch);
        }
        s = restored.split_whitespace().collect::<Vec<_>>().join(" ");
    }

    // 18. Kokoro IPA overrides (applied last so brackets/slashes aren't stripped).
    if kokoro_ipa && !s.is_empty() {
        s = RE.lexicon_digit_split.replace_all(&s, "$1 $2").into_owned();
        for (pat, repl) in &RE.ipa_lexicon {
            s = pat.replace_all(&s, *repl).into_owned();
        }
        s = RE.gpu_ti.replace_all(&s, "$1 [Ti](/tˌiˈI/)").into_owned();
    }

    s
}

/// Normalize text for natural spoken TTS synthesis.
///
/// When `kokoro_ipa` is `true`, emits Kokoro inline IPA overrides (`[word](/ipa/)`)
/// for domain terms that default English G2P may otherwise mispronounce.
pub fn normalize_for_speech(text: &str, kokoro_ipa: bool) -> String {
    normalize_internal(text, kokoro_ipa, false, false)
}

/// Normalize text for Fish Audio Drama 3 synthesis, preserving inline bracket delivery cues
/// (`[chuckle]`, `[sighs]`, `[whispers]`, `[laughs]`, `[clears throat]`, etc.) and
/// `<|speaker:N|>` turn tags without stripping or spelling them out.
pub fn normalize_for_drama3(text: &str) -> String {
    normalize_internal(text, false, false, true)
}

/// Normalize text for Fish Audio Drama 3 and coalesce into sentence spans (`<= max_chars`).
pub fn normalize_for_drama3_spans(text: &str, max_chars: usize) -> Vec<String> {
    let norm = normalize_for_drama3(text);
    if norm.is_empty() {
        return Vec::new();
    }
    split_and_coalesce_spans(&norm, max_chars)
}

/// Split long prose into sentences and coalesce adjacent sentences up to `max_chars`
/// characters (`<= 280` by default) so Kokoro preserves cross-sentence intonation
/// without exceeding its optimal span length.
pub fn split_and_coalesce_spans(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let limit = max_chars.max(1);
    if trimmed.chars().count() <= limit {
        return vec![trimmed.to_string()];
    }

    let sentences = split_sentences(trimmed);
    let mut coalesced = Vec::new();
    let mut current = String::new();

    for sentence in sentences {
        let s = sentence.trim();
        if s.is_empty() {
            continue;
        }
        if s.chars().count() > limit {
            if !current.is_empty() {
                coalesced.push(std::mem::take(&mut current));
            }
            for piece in split_overlong_sentence(s, limit) {
                coalesced.push(piece);
            }
            continue;
        }
        if current.is_empty() {
            current.push_str(s);
        } else if current.chars().count() + 1 + s.chars().count() <= limit {
            current.push(' ');
            current.push_str(s);
        } else {
            coalesced.push(std::mem::take(&mut current));
            current.push_str(s);
        }
    }

    if !current.is_empty() {
        coalesced.push(current);
    }
    coalesced
}

/// Coalesce a slice of pre-split sentences into chunks of at most `max_chars` characters.
pub fn coalesce_sentences<S: AsRef<str>>(sentences: &[S], max_chars: usize) -> Vec<String> {
    let limit = max_chars.max(1);
    let mut out = Vec::new();
    let mut current = String::new();
    for item in sentences {
        let s = item.as_ref().trim();
        if s.is_empty() {
            continue;
        }
        if current.is_empty() {
            current.push_str(s);
        } else if current.chars().count() + 1 + s.chars().count() <= limit {
            current.push(' ');
            current.push_str(s);
        } else {
            out.push(std::mem::take(&mut current));
            current.push_str(s);
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    let mut in_ipa_bracket = false;

    while let Some(ch) = chars.next() {
        cur.push(ch);
        if ch == '[' {
            in_ipa_bracket = true;
        } else if ch == ']' && in_ipa_bracket {
            // Kokoro IPA overrides are `[word](/ipa/)`, so stay inside if followed by `(`.
            // Standalone Drama 3 cues (`[chuckle]`, `[sighs]`) close immediately on `]`.
            if chars.peek() != Some(&'(') {
                in_ipa_bracket = false;
            }
        } else if ch == ')' && in_ipa_bracket {
            in_ipa_bracket = false;
        }

        if !in_ipa_bracket && matches!(ch, '.' | '!' | '?') {
            // Keep ellipses (`...`) together rather than splitting mid-ellipsis.
            if ch == '.' && chars.peek() == Some(&'.') {
                continue;
            }
            if chars.peek().is_some_and(|c| c.is_whitespace()) {
                while chars.peek().is_some_and(|c| c.is_whitespace()) {
                    chars.next();
                }
                let piece = cur.trim();
                if !piece.is_empty() {
                    out.push(piece.to_string());
                }
                cur.clear();
            }
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn split_overlong_sentence(sentence: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for word in sentence.split_whitespace() {
        if cur.is_empty() {
            cur.push_str(word);
        } else if cur.chars().count() + 1 + word.chars().count() <= max_chars {
            cur.push(' ');
            cur.push_str(word);
        } else {
            out.push(std::mem::take(&mut cur));
            cur.push_str(word);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Normalize text and split into `(spoken_span, speed_scale)` pairs.
///
/// Normal prose runs at `1.0` (coalesced into spans of at most 280 chars).
/// Phone-number spans run at `0.82` so digit groups are clearly articulated.
pub fn normalize_for_speech_spans(text: &str, kokoro_ipa: bool) -> Vec<(String, f32)> {
    let marked = normalize_internal(text, kokoro_ipa, true, false);
    if marked.is_empty() {
        return Vec::new();
    }
    if !marked.contains(PHONE_OPEN) {
        return split_and_coalesce_spans(&marked, DEFAULT_MAX_SPAN_CHARS)
            .into_iter()
            .map(|span| (span, 1.0))
            .collect();
    }

    let mut spans = Vec::new();
    let mut pos = 0usize;
    while pos < marked.len() {
        let Some(rel_start) = marked[pos..].find(PHONE_OPEN) else {
            let tail = marked[pos..].replace(PHONE_CLOSE, "");
            for prose in split_and_coalesce_spans(&tail, DEFAULT_MAX_SPAN_CHARS) {
                spans.push((prose, 1.0));
            }
            break;
        };
        let start = pos + rel_start;
        let before = marked[pos..start].trim();
        for prose in split_and_coalesce_spans(before, DEFAULT_MAX_SPAN_CHARS) {
            spans.push((prose, 1.0));
        }

        let after_open = start + PHONE_OPEN.len_utf8();
        let Some(rel_end) = marked[after_open..].find(PHONE_CLOSE) else {
            let phone = marked[after_open..].trim();
            if !phone.is_empty() {
                spans.push((phone.to_string(), PHONE_SPEED_SCALE));
            }
            break;
        };
        let end = after_open + rel_end;
        let mut phone = marked[after_open..end].trim().to_string();
        let mut after_pos = end + PHONE_CLOSE.len_utf8();
        while let Some(ch) = marked[after_pos..].chars().next() {
            if matches!(ch, '.' | '!' | '?' | ',') {
                phone.push(ch);
                after_pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if !phone.is_empty() {
            spans.push((phone, PHONE_SPEED_SCALE));
        }
        pos = after_pos;
    }

    spans
}

/// Parse a Kokoro voice string or weighted blend into `(voice_id, normalized_weight)` pairs.
///
/// Weights are normalized to sum to `1.0`. Falls back to `[("af_heart", 1.0)]` if empty.
///
/// Examples:
/// - `"af_heart"` -> `[("af_heart", 1.0)]`
/// - `"af_heart,af_bella"` -> `[("af_heart", 0.5), ("af_bella", 0.5)]`
/// - `"af_heart:0.7,af_bella:0.3"` -> `[("af_heart", 0.7), ("af_bella", 0.3)]`
pub fn parse_voice_spec(spec: &str) -> Vec<(String, f32)> {
    let mut parts: Vec<(String, f32)> = Vec::new();
    for raw in spec.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        let (name, weight) = if let Some((n, w_str)) = token.rsplit_once(':') {
            let w = w_str.trim().parse::<f32>().unwrap_or(1.0);
            (n.trim(), w)
        } else {
            (token, 1.0)
        };
        if !name.is_empty() && weight.is_finite() && weight > 0.0 {
            parts.push((name.to_string(), weight));
        }
    }
    if parts.is_empty() {
        return vec![("af_heart".to_string(), 1.0)];
    }
    let total: f32 = parts.iter().map(|(_, w)| *w).sum();
    parts.into_iter().map(|(n, w)| (n, w / total)).collect()
}

/// Return `true` if `spec` contains one or more syntactically valid Kokoro voice IDs.
pub fn is_valid_kokoro_voice_spec(spec: &str) -> bool {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return false;
    }
    for raw in trimmed.split(',') {
        let token = raw.trim();
        let name = token.split(':').next().unwrap_or("").trim();
        if name.is_empty() || !VALID_VOICE_PREFIXES.iter().any(|p| name.starts_with(p)) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod drama3_cue_tests {
    use super::*;

    #[test]
    fn drama3_preserves_inline_cues_and_normalizes_prose() {
        let input = "[chuckle] The RTX 5090 costs $2000 [sighs] — check [the docs](https://example.com). [whispers] Done!";
        let norm = normalize_for_drama3(input);
        assert!(norm.contains("[chuckle]"), "missing [chuckle]: {norm}");
        assert!(norm.contains("[sighs]"), "missing [sighs]: {norm}");
        assert!(norm.contains("[whispers]"), "missing [whispers]: {norm}");
        assert!(
            norm.contains("the docs") && !norm.contains("https://"),
            "markdown link should expand cleanly: {norm}"
        );
        assert!(
            norm.to_lowercase().contains("dollar"),
            "currency should still normalize: {norm}"
        );
    }

    #[test]
    fn drama3_preserves_speaker_tags_and_splits_sentences() {
        let input = "<|speaker:0|> [clears throat] First sentence is here. Second sentence follows! [laughs] Third one.";
        let spans = normalize_for_drama3_spans(input, 55);
        assert!(spans.len() >= 2, "expected multiple spans: {spans:?}");
        let joined = spans.join(" ");
        assert!(joined.contains("<|speaker:0|>"), "joined={joined}");
        assert!(joined.contains("[clears throat]"), "joined={joined}");
        assert!(joined.contains("[laughs]"), "joined={joined}");
    }
}
