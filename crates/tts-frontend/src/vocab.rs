//! Kokoro-82M 114-symbol IPA vocabulary and token-ID conversion.
//!
//! Pinned against `mlx-community/Kokoro-82M-bf16` (`config.json`, `n_token = 178`,
//! `BOS = 0`, `EOS = 0`, maximum phoneme sequence length `510`).

/// Beginning-of-sequence padding token ID.
pub const BOS_TOKEN_ID: u32 = 0;

/// End-of-sequence padding token ID.
pub const EOS_TOKEN_ID: u32 = 0;

/// Total embedding table size in Kokoro-82M (`config.json` `n_token`).
pub const VOCAB_SIZE: usize = 178;

/// Number of active IPA and punctuation symbols in Kokoro-82M's vocabulary.
pub const ACTIVE_SYMBOL_COUNT: usize = 114;

/// Maximum number of phoneme characters indexed by Kokoro voice packs (`[510, 1, 256]`).
pub const MAX_PHONEME_LEN: usize = 510;

/// All 114 `(symbol, token_id)` pairs from Kokoro-82M's `config.json`.
pub const KOKORO_VOCAB: &[(char, u32)] = &[
    (';', 1),
    (':', 2),
    (',', 3),
    ('.', 4),
    ('!', 5),
    ('?', 6),
    ('\u{2014}', 9),  // —
    ('\u{2026}', 10), // …
    ('"', 11),
    ('(', 12),
    (')', 13),
    ('\u{201C}', 14), // “
    ('\u{201D}', 15), // ”
    (' ', 16),
    ('\u{0303}', 17), // combining tilde
    ('\u{02A3}', 18), // ʣ
    ('\u{02A5}', 19), // ʥ
    ('\u{02A6}', 20), // ʦ
    ('\u{02A8}', 21), // ʨ
    ('\u{1D5D}', 22), // ᵝ
    ('\u{AB67}', 23), // ꭧ
    ('A', 24),
    ('I', 25),
    ('O', 31),
    ('Q', 33),
    ('S', 35),
    ('T', 36),
    ('W', 39),
    ('Y', 41),
    ('\u{1D4A}', 42), // ᵊ
    ('a', 43),
    ('b', 44),
    ('c', 45),
    ('d', 46),
    ('e', 47),
    ('f', 48),
    ('h', 50),
    ('i', 51),
    ('j', 52),
    ('k', 53),
    ('l', 54),
    ('m', 55),
    ('n', 56),
    ('o', 57),
    ('p', 58),
    ('q', 59),
    ('r', 60),
    ('s', 61),
    ('t', 62),
    ('u', 63),
    ('v', 64),
    ('w', 65),
    ('x', 66),
    ('y', 67),
    ('z', 68),
    ('\u{0251}', 69),  // ɑ
    ('\u{0250}', 70),  // ɐ
    ('\u{0252}', 71),  // ɒ
    ('\u{00E6}', 72),  // æ
    ('\u{03B2}', 75),  // β
    ('\u{0254}', 76),  // ɔ
    ('\u{0255}', 77),  // ɕ
    ('\u{00E7}', 78),  // ç
    ('\u{0256}', 80),  // ɖ
    ('\u{00F0}', 81),  // ð
    ('\u{02A4}', 82),  // ʤ
    ('\u{0259}', 83),  // ə
    ('\u{025A}', 85),  // ɚ
    ('\u{025B}', 86),  // ɛ
    ('\u{025C}', 87),  // ɜ
    ('\u{025F}', 90),  // ɟ
    ('\u{0261}', 92),  // ɡ
    ('\u{0265}', 99),  // ɥ
    ('\u{0268}', 101), // ɨ
    ('\u{026A}', 102), // ɪ
    ('\u{029D}', 103), // ʝ
    ('\u{026F}', 110), // ɯ
    ('\u{0270}', 111), // ɰ
    ('\u{014B}', 112), // ŋ
    ('\u{0273}', 113), // ɳ
    ('\u{0272}', 114), // ɲ
    ('\u{0274}', 115), // ɴ
    ('\u{00F8}', 116), // ø
    ('\u{0278}', 118), // ɸ
    ('\u{03B8}', 119), // θ
    ('\u{0153}', 120), // œ
    ('\u{0279}', 123), // ɹ
    ('\u{027E}', 125), // ɾ
    ('\u{027B}', 126), // ɻ
    ('\u{0281}', 128), // ʁ
    ('\u{027D}', 129), // ɽ
    ('\u{0282}', 130), // ʂ
    ('\u{0283}', 131), // ʃ
    ('\u{0288}', 132), // ʈ
    ('\u{02A7}', 133), // ʧ
    ('\u{028A}', 135), // ʊ
    ('\u{028B}', 136), // ʋ
    ('\u{028C}', 138), // ʌ
    ('\u{0263}', 139), // ɣ
    ('\u{0264}', 140), // ɤ
    ('\u{03C7}', 142), // χ
    ('\u{028E}', 143), // ʎ
    ('\u{0292}', 147), // ʒ
    ('\u{0294}', 148), // ʔ
    ('\u{02C8}', 156), // ˈ
    ('\u{02CC}', 157), // ˌ
    ('\u{02D0}', 158), // ː
    ('\u{02B0}', 162), // ʰ
    ('\u{02B2}', 164), // ʲ
    ('\u{2193}', 169), // ↓
    ('\u{2192}', 171), // →
    ('\u{2197}', 172), // ↗
    ('\u{2198}', 173), // ↘
    ('\u{1D7B}', 177), // ᵻ
];

/// Map a single phoneme/punctuation character to its Kokoro-82M token ID.
#[inline]
pub fn char_to_token_id(ch: char) -> Option<u32> {
    let id = match ch {
        ';' => 1,
        ':' => 2,
        ',' => 3,
        '.' => 4,
        '!' => 5,
        '?' => 6,
        '\u{2014}' => 9,
        '\u{2026}' => 10,
        '"' => 11,
        '(' => 12,
        ')' => 13,
        '\u{201C}' => 14,
        '\u{201D}' => 15,
        ' ' => 16,
        '\u{0303}' => 17,
        '\u{02A3}' => 18,
        '\u{02A5}' => 19,
        '\u{02A6}' => 20,
        '\u{02A8}' => 21,
        '\u{1D5D}' => 22,
        '\u{AB67}' => 23,
        'A' => 24,
        'I' => 25,
        'O' => 31,
        'Q' => 33,
        'S' => 35,
        'T' => 36,
        'W' => 39,
        'Y' => 41,
        '\u{1D4A}' => 42,
        'a' => 43,
        'b' => 44,
        'c' => 45,
        'd' => 46,
        'e' => 47,
        'f' => 48,
        'h' => 50,
        'i' => 51,
        'j' => 52,
        'k' => 53,
        'l' => 54,
        'm' => 55,
        'n' => 56,
        'o' => 57,
        'p' => 58,
        'q' => 59,
        'r' => 60,
        's' => 61,
        't' => 62,
        'u' => 63,
        'v' => 64,
        'w' => 65,
        'x' => 66,
        'y' => 67,
        'z' => 68,
        '\u{0251}' => 69,
        '\u{0250}' => 70,
        '\u{0252}' => 71,
        '\u{00E6}' => 72,
        '\u{03B2}' => 75,
        '\u{0254}' => 76,
        '\u{0255}' => 77,
        '\u{00E7}' => 78,
        '\u{0256}' => 80,
        '\u{00F0}' => 81,
        '\u{02A4}' => 82,
        '\u{0259}' => 83,
        '\u{025A}' => 85,
        '\u{025B}' => 86,
        '\u{025C}' => 87,
        '\u{025F}' => 90,
        '\u{0261}' => 92,
        '\u{0265}' => 99,
        '\u{0268}' => 101,
        '\u{026A}' => 102,
        '\u{029D}' => 103,
        '\u{026F}' => 110,
        '\u{0270}' => 111,
        '\u{014B}' => 112,
        '\u{0273}' => 113,
        '\u{0272}' => 114,
        '\u{0274}' => 115,
        '\u{00F8}' => 116,
        '\u{0278}' => 118,
        '\u{03B8}' => 119,
        '\u{0153}' => 120,
        '\u{0279}' => 123,
        '\u{027E}' => 125,
        '\u{027B}' => 126,
        '\u{0281}' => 128,
        '\u{027D}' => 129,
        '\u{0282}' => 130,
        '\u{0283}' => 131,
        '\u{0288}' => 132,
        '\u{02A7}' => 133,
        '\u{028A}' => 135,
        '\u{028B}' => 136,
        '\u{028C}' => 138,
        '\u{0263}' => 139,
        '\u{0264}' => 140,
        '\u{03C7}' => 142,
        '\u{028E}' => 143,
        '\u{0292}' => 147,
        '\u{0294}' => 148,
        '\u{02C8}' => 156,
        '\u{02CC}' => 157,
        '\u{02D0}' => 158,
        '\u{02B0}' => 162,
        '\u{02B2}' => 164,
        '\u{2193}' => 169,
        '\u{2192}' => 171,
        '\u{2197}' => 172,
        '\u{2198}' => 173,
        '\u{1D7B}' => 177,
        _ => return None,
    };
    Some(id)
}

/// Return `true` iff `ch` is one of Kokoro-82M's 114 valid vocabulary symbols.
#[inline]
pub fn is_valid_kokoro_char(ch: char) -> bool {
    char_to_token_id(ch).is_some()
}

/// Normalize American English IPA characters to Kokoro's conventions.
///
/// Maps alveolar tap `ɾ` -> `T` (American English Kokoro convention) and
/// ASCII `g` -> IPA `ɡ` (U+0261, since ASCII `g` is absent from Kokoro's vocab).
#[inline]
pub fn normalize_american_ipa_char(ch: char) -> char {
    match ch {
        '\u{027E}' => 'T',        // ɾ -> T
        'g' => '\u{0261}',        // ASCII g -> IPA ɡ
        '\u{2013}' => '\u{2014}', // en-dash -> em-dash
        _ => ch,
    }
}

/// Filter and normalize an IPA string so 100% of remaining characters are valid
/// Kokoro-82M vocabulary symbols.
pub fn filter_to_kokoro_vocab(phonemes: &str) -> String {
    let mut out = String::with_capacity(phonemes.len());
    for ch in phonemes.chars() {
        let norm = normalize_american_ipa_char(ch);
        if is_valid_kokoro_char(norm) {
            out.push(norm);
        }
    }
    out
}

/// Convert a Kokoro IPA string into `[BOS, ...token_ids, EOS]`.
///
/// Unknown characters are dropped, American IPA normalizations (`ɾ -> T`, `g -> ɡ`)
/// are applied, and phoneme length is capped at [`MAX_PHONEME_LEN`] (510).
pub fn phonemes_to_token_ids(phonemes: &str) -> Vec<u32> {
    let mut ids = Vec::with_capacity(phonemes.chars().count().min(MAX_PHONEME_LEN) + 2);
    ids.push(BOS_TOKEN_ID);
    for ch in phonemes.chars() {
        if ids.len() > MAX_PHONEME_LEN {
            break;
        }
        let norm = normalize_american_ipa_char(ch);
        if let Some(id) = char_to_token_id(norm) {
            ids.push(id);
        }
    }
    ids.push(EOS_TOKEN_ID);
    ids
}

/// Compute Kokoro's 0-based voice pack index (`len(valid_phonemes) - 1`, capped at `509`).
///
/// Returns `None` if `phonemes` contains no valid vocabulary characters.
pub fn voice_pack_index(phonemes: &str) -> Option<usize> {
    let valid_count = phonemes
        .chars()
        .map(normalize_american_ipa_char)
        .filter(|&c| is_valid_kokoro_char(c))
        .count()
        .min(MAX_PHONEME_LEN);
    valid_count.checked_sub(1)
}
