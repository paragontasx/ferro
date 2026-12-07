//! Precomputed per-vocabulary script mask for restricting multilingual ASR decoding
//! (e.g., Parakeet-TDT-0.6B-v3) to a user's spoken languages.
//!
//! Masking by Unicode script rather than language keeps decoding O(V) with a single
//! precomputed `bool` per vocabulary entry applied before the greedy arg-max:
//! - Tokens containing any letter whose script belongs to none of the requested languages are
//!   masked out (`allowed[id] = false`).
//! - Digits, punctuation, currency/symbol tokens, SentencePiece word-boundary markers (`▁`),
//!   special control tokens (`<unk>`, `<pad>`, `<|...|>`), and `blank_id` are never masked.
//! - When no languages are given, none are recognized, or no vocabulary tokens are masked,
//!   [`TokenScriptMask::from_languages`] returns `None` so decoding takes the unchanged
//!   unmasked fast path.

use std::collections::HashSet;

use crate::tdt::is_special_piece;

/// Major Unicode writing scripts used to classify vocabulary tokens and language tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Script {
    Latin,
    Greek,
    Cyrillic,
    Arabic,
    Hebrew,
    Devanagari,
    Han,
    Hiragana,
    Katakana,
    Hangul,
    Thai,
    Armenian,
    Georgian,
    Other,
}

/// Classifies a Unicode character into its writing [`Script`], or returns `None` for
/// non-alphabetic characters (digits, punctuation, symbols, whitespace, SentencePiece `▁`).
#[inline]
pub fn char_script(c: char) -> Option<Script> {
    if !c.is_alphabetic() {
        return None;
    }
    let cp = u32::from(c);
    let script = match cp {
        // Greek and Coptic, Greek Extended, Greek phonetic extensions
        0x0370..=0x03FF | 0x1F00..=0x1FFF | 0x1D26..=0x1D2A | 0x1D5D..=0x1D61 | 0x1D66..=0x1D6A => {
            Script::Greek
        }

        // Cyrillic, Cyrillic Supplement, Cyrillic Extended-A/B/C/D, Cyrillic phonetic extensions
        0x0400..=0x052F
        | 0x1C80..=0x1C8F
        | 0x1D2B
        | 0x1D78
        | 0x2DE0..=0x2DFF
        | 0xA640..=0xA69F
        | 0x1E030..=0x1E08F => Script::Cyrillic,

        // Basic Latin, Latin-1 Supplement, Latin Extended-A/B, IPA, Phonetic Extensions,
        // Latin Extended Additional/C/D/E, Latin ligatures, Fullwidth Latin
        0x0041..=0x005A
        | 0x0061..=0x007A
        | 0x00AA
        | 0x00BA
        | 0x00C0..=0x00D6
        | 0x00D8..=0x00F6
        | 0x00F8..=0x02AF
        | 0x1D00..=0x1DBF
        | 0x1E00..=0x1EFF
        | 0x2C60..=0x2C7F
        | 0xA720..=0xA7FF
        | 0xAB30..=0xAB6F
        | 0xFB00..=0xFB06
        | 0xFF21..=0xFF3A
        | 0xFF41..=0xFF5A => Script::Latin,

        // Armenian
        0x0530..=0x058F => Script::Armenian,

        // Hebrew
        0x0590..=0x05FF => Script::Hebrew,

        // Arabic + supplements + presentation forms
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF => {
            Script::Arabic
        }

        // Devanagari
        0x0900..=0x097F => Script::Devanagari,

        // Thai
        0x0E00..=0x0E7F => Script::Thai,

        // Georgian + Extended + Supplement
        0x10A0..=0x10FF | 0x1C90..=0x1CBF | 0x2D00..=0x2D2F => Script::Georgian,

        // Hiragana
        0x3040..=0x309F => Script::Hiragana,

        // Katakana + Phonetic Extensions + Halfwidth Katakana
        0x30A0..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F => Script::Katakana,

        // CJK Unified Ideographs + Extensions + Compatibility
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F => Script::Han,

        // Hangul Jamo + Compatibility Jamo + Syllables
        0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7AF => Script::Hangul,

        _ => Script::Other,
    };
    Some(script)
}

fn iso15924_subtag_scripts(subtag: &str) -> Option<&'static [Script]> {
    match subtag {
        "latn" => Some(&[Script::Latin]),
        "grek" => Some(&[Script::Greek]),
        "cyrl" => Some(&[Script::Cyrillic]),
        "arab" => Some(&[Script::Arabic]),
        "hebr" => Some(&[Script::Hebrew]),
        "deva" => Some(&[Script::Devanagari]),
        "hani" | "hans" | "hant" => Some(&[Script::Han]),
        "hira" => Some(&[Script::Hiragana]),
        "kana" => Some(&[Script::Katakana]),
        "jpan" => Some(&[Script::Han, Script::Hiragana, Script::Katakana]),
        "hang" | "kore" => Some(&[Script::Hangul, Script::Han]),
        "thai" => Some(&[Script::Thai]),
        "armn" => Some(&[Script::Armenian]),
        "geor" => Some(&[Script::Georgian]),
        _ => None,
    }
}

/// Maps a BCP-47 language tag (e.g. `"en"`, `"el"`, `"en-US"`, `"el_GR"`, `"sr-Latn"`, `"sr-Cyrl"`)
/// or common ISO 639-1/2/3 code / English name to the writing script(s) it uses.
///
/// Returns an empty slice if the tag is blank or unrecognized.
pub fn language_scripts(tag: &str) -> &'static [Script] {
    let trimmed = tag.trim();
    if trimmed.is_empty() {
        return &[];
    }

    let mut subtags = trimmed
        .split(['-', '_'])
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    let Some(primary) = subtags.next() else {
        return &[];
    };

    // An explicit 4-letter ISO 15924 script subtag (e.g. `sr-Latn`, `sr-Cyrl`) takes precedence.
    for sub in subtags {
        if sub.len() == 4
            && let Some(scripts) = iso15924_subtag_scripts(&sub)
        {
            return scripts;
        }
    }

    match primary.as_str() {
        // Latin-script languages (covers all 21 Latin languages in Parakeet v3 + common global tags)
        "en" | "eng" | "english" | "es" | "spa" | "spanish" | "fr" | "fra" | "fre" | "french"
        | "de" | "deu" | "ger" | "german" | "it" | "ita" | "italian" | "pt" | "por"
        | "portuguese" | "nl" | "nld" | "dut" | "dutch" | "pl" | "pol" | "polish" | "cs"
        | "ces" | "cze" | "czech" | "sk" | "slk" | "slo" | "slovak" | "sl" | "slv"
        | "slovenian" | "hr" | "hrv" | "croatian" | "ro" | "ron" | "rum" | "romanian" | "hu"
        | "hun" | "hungarian" | "fi" | "fin" | "finnish" | "et" | "est" | "estonian" | "lv"
        | "lav" | "latvian" | "lt" | "lit" | "lithuanian" | "da" | "dan" | "danish" | "sv"
        | "swe" | "swedish" | "mt" | "mlt" | "maltese" | "no" | "nor" | "nb" | "nob" | "nn"
        | "nno" | "norwegian" | "is" | "isl" | "ice" | "icelandic" | "ca" | "cat" | "catalan"
        | "eu" | "eus" | "baq" | "basque" | "gl" | "glg" | "galician" | "ga" | "gle" | "irish"
        | "cy" | "cym" | "wel" | "welsh" | "gd" | "gla" | "sq" | "sqi" | "alb" | "albanian"
        | "bs" | "bos" | "bosnian" | "tr" | "tur" | "turkish" | "az" | "aze" | "id" | "ind"
        | "indonesian" | "ms" | "msa" | "may" | "malay" | "vi" | "vie" | "vietnamese" | "tl"
        | "tgl" | "fil" | "tagalog" | "filipino" | "sw" | "swa" | "swahili" | "af" | "afr"
        | "afrikaans" | "la" | "lat" | "latin" | "eo" | "epo" | "lb" | "ltz" | "fo" | "fao"
        | "oc" | "br" | "tk" | "tuk" | "mi" | "haw" | "ht" | "jv" | "su" | "mg" | "sn" | "so"
        | "yo" | "ha" | "ig" | "zu" | "xh" | "st" | "rw" | "ny" | "gn" | "qu" | "ay" => {
            &[Script::Latin]
        }

        // Greek
        "el" | "ell" | "gre" | "greek" | "grc" => &[Script::Greek],

        // Cyrillic-script languages (covers all 3 Cyrillic languages in Parakeet v3 + neighbors)
        "ru" | "rus" | "russian" | "uk" | "ukr" | "ukrainian" | "bg" | "bul" | "bulgarian"
        | "be" | "bel" | "belarusian" | "mk" | "mkd" | "mac" | "macedonian" | "kk" | "kaz"
        | "kazakh" | "ky" | "kir" | "kyrgyz" | "mn" | "mon" | "mongolian" | "tg" | "tgk"
        | "tajik" | "tt" | "tat" | "ba" | "bak" | "cv" | "chv" | "ce" | "che" | "os" | "oss"
        | "ab" | "abk" | "av" | "ava" | "kv" | "kom" | "sah" => &[Script::Cyrillic],

        // Biscriptal Latin + Cyrillic (unless disambiguated with `-Latn` / `-Cyrl` above)
        "sr" | "srp" | "serbian" | "cnr" | "uz" | "uzb" => &[Script::Latin, Script::Cyrillic],

        // Other major scripts (future-proofing beyond Parakeet v3)
        "ar" | "ara" | "arabic" | "fa" | "fas" | "per" | "persian" | "ur" | "urd" | "urdu"
        | "ps" | "pus" | "ku" | "ckb" | "sd" | "ug" => &[Script::Arabic],
        "he" | "heb" | "iw" | "hebrew" | "yi" | "yid" => &[Script::Hebrew],
        "hi" | "hin" | "hindi" | "mr" | "mar" | "ne" | "nep" | "sa" | "san" => {
            &[Script::Devanagari]
        }
        "zh" | "zho" | "chi" | "chinese" | "yue" | "cmn" => &[Script::Han],
        "ja" | "jpn" | "japanese" => &[Script::Han, Script::Hiragana, Script::Katakana],
        "ko" | "kor" | "korean" => &[Script::Hangul, Script::Han],
        "th" | "tha" | "thai" => &[Script::Thai],
        "hy" | "hye" | "arm" | "armenian" => &[Script::Armenian],
        "ka" | "kat" | "geo" | "georgian" => &[Script::Georgian],

        _ => &[],
    }
}

/// Precomputed per-token boolean mask for restricting TDT greedy decoding to the scripts of a
/// user's languages.
///
/// Length is `blank_id + 1`. `allowed()[id] == true` permits token `id`; `false` suppresses it
/// before greedy arg-max. `allowed()[blank_id]` is always `true`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenScriptMask {
    allowed: Vec<bool>,
    masked_count: usize,
}

impl TokenScriptMask {
    /// Builds a script mask for `vocab` + `blank_id` from a list of BCP-47 language tags
    /// (e.g. `["en", "el"]`).
    ///
    /// Returns `None` when no restriction should be applied:
    /// - `languages` is empty,
    /// - no tag in `languages` maps to a known script, or
    /// - zero vocabulary tokens would be masked (e.g. English-only v2 pack with `["en"]`, or
    ///   all scripts present in the vocabulary are allowed).
    pub fn from_languages<S: AsRef<str>>(
        vocab: &[String],
        blank_id: usize,
        languages: &[S],
    ) -> Option<Self> {
        if languages.is_empty() {
            return None;
        }
        let mut allowed_scripts: HashSet<Script> = HashSet::new();
        for lang in languages {
            for &script in language_scripts(lang.as_ref()) {
                allowed_scripts.insert(script);
            }
        }
        if allowed_scripts.is_empty() {
            return None;
        }

        let mut allowed = vec![true; blank_id + 1];
        let mut masked_count = 0usize;
        for (id, piece) in vocab.iter().enumerate() {
            if id >= blank_id || is_special_piece(piece) {
                continue;
            }
            if piece
                .chars()
                .filter_map(char_script)
                .any(|s| !allowed_scripts.contains(&s))
            {
                allowed[id] = false;
                masked_count += 1;
            }
        }
        allowed[blank_id] = true;

        if masked_count == 0 {
            return None;
        }
        Some(Self {
            allowed,
            masked_count,
        })
    }

    /// Per-token allow flags of length `blank_id + 1` (`allowed()[blank_id] == true`).
    #[inline]
    pub fn allowed(&self) -> &[bool] {
        &self.allowed
    }

    /// Returns `true` if `token_id` is permitted by this mask.
    #[inline]
    pub fn is_allowed(&self, token_id: usize) -> bool {
        self.allowed.get(token_id).copied().unwrap_or(false)
    }

    /// Number of vocabulary tokens masked out (`allowed[id] == false`).
    #[inline]
    pub fn masked_count(&self) -> usize {
        self.masked_count
    }

    /// Index of the blank token (`allowed().len() - 1`).
    #[inline]
    pub fn blank_id(&self) -> usize {
        self.allowed.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_multilingual_vocab() -> Vec<String> {
        vec![
            "<unk>".to_string(),     // 0: special
            "<pad>".to_string(),     // 1: special
            "<|ru|>".to_string(),    // 2: special
            "0".to_string(),         // 3: digit
            "9".to_string(),         // 4: digit
            ".".to_string(),         // 5: punct
            "?".to_string(),         // 6: punct
            "▁".to_string(),         // 7: sentencepiece boundary
            "€".to_string(),         // 8: currency symbol
            "▁Stop".to_string(),     // 9: Latin
            "▁café".to_string(),     // 10: Latin accented
            "▁Стоп".to_string(),     // 11: Cyrillic
            "▁Старт".to_string(),    // 12: Cyrillic
            "▁Καλημέρα".to_string(), // 13: Greek accented
            "▁ναι".to_string(),      // 14: Greek
            "▁mixА".to_string(),     // 15: Latin + Cyrillic A -> masked for ["en", "el"]
            "▁¿".to_string(),        // 16: punct
            "▁'".to_string(),        // 17: punct
        ]
    }

    #[test]
    fn en_el_masks_only_cyrillic_and_keeps_digits_punct_special_blank() {
        let vocab = sample_multilingual_vocab();
        let blank_id = vocab.len();
        let mask =
            TokenScriptMask::from_languages(&vocab, blank_id, &["en", "el"]).expect("some mask");

        assert_eq!(mask.allowed().len(), blank_id + 1);
        assert_eq!(mask.blank_id(), blank_id);
        assert_eq!(mask.masked_count(), 3); // ids 11, 12, 15

        // Special, digits, punctuation, SentencePiece marker, currency, Latin, Greek, blank: allowed
        for id in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 16, 17, blank_id] {
            assert!(mask.is_allowed(id), "token {id} should be allowed");
        }
        // Cyrillic and mixed-Cyrillic: masked
        for id in [11, 12, 15] {
            assert!(!mask.is_allowed(id), "token {id} should be masked");
        }
    }

    #[test]
    fn en_only_masks_both_cyrillic_and_greek() {
        let vocab = sample_multilingual_vocab();
        let blank_id = vocab.len();
        let mask = TokenScriptMask::from_languages(&vocab, blank_id, &["en"]).expect("some mask");

        assert_eq!(mask.masked_count(), 5); // 11, 12, 13, 14, 15
        assert!(mask.is_allowed(9));
        assert!(mask.is_allowed(10));
        assert!(!mask.is_allowed(11));
        assert!(!mask.is_allowed(13));
        assert!(!mask.is_allowed(14));
        assert!(mask.is_allowed(blank_id));
    }

    #[test]
    fn el_only_keeps_greek_and_special_tokens_masks_latin_and_cyrillic() {
        let vocab = sample_multilingual_vocab();
        let blank_id = vocab.len();
        let mask = TokenScriptMask::from_languages(&vocab, blank_id, &["el"]).expect("some mask");

        assert_eq!(mask.masked_count(), 5); // 9, 10, 11, 12, 15
        // Special tokens (<unk>, <pad>, <|ru|>) are NOT masked even though spelled with ASCII
        assert!(mask.is_allowed(0));
        assert!(mask.is_allowed(1));
        assert!(mask.is_allowed(2));
        // Digits, punct, Greek, blank allowed
        for id in [3, 4, 5, 6, 7, 8, 13, 14, 16, 17, blank_id] {
            assert!(mask.is_allowed(id), "token {id} should be allowed for el");
        }
        // Latin and Cyrillic masked
        for id in [9, 10, 11, 12, 15] {
            assert!(!mask.is_allowed(id), "token {id} should be masked for el");
        }
    }

    #[test]
    fn bcp47_regions_casing_and_script_subtags_work() {
        assert_eq!(language_scripts("en-US"), &[Script::Latin]);
        assert_eq!(language_scripts("EN_gb"), &[Script::Latin]);
        assert_eq!(language_scripts("el-GR"), &[Script::Greek]);
        assert_eq!(language_scripts("ru-RU"), &[Script::Cyrillic]);
        assert_eq!(language_scripts("sr"), &[Script::Latin, Script::Cyrillic]);
        assert_eq!(language_scripts("sr-Latn"), &[Script::Latin]);
        assert_eq!(language_scripts("sr-Cyrl-RS"), &[Script::Cyrillic]);
        assert_eq!(language_scripts("Greek"), &[Script::Greek]);
        assert_eq!(language_scripts("English"), &[Script::Latin]);
        assert!(language_scripts("").is_empty());
        assert!(language_scripts("zz-unknown").is_empty());
    }

    #[test]
    fn empty_unrecognized_or_all_allowed_returns_none() {
        let vocab = sample_multilingual_vocab();
        let blank_id = vocab.len();
        assert!(TokenScriptMask::from_languages(&vocab, blank_id, &[] as &[&str]).is_none());
        assert!(TokenScriptMask::from_languages(&vocab, blank_id, &["zz"]).is_none());
        // Allowing Latin + Greek + Cyrillic masks zero tokens in this vocab -> None fast path
        assert!(TokenScriptMask::from_languages(&vocab, blank_id, &["en", "el", "ru"]).is_none());
    }

    #[test]
    fn non_letters_never_have_a_script() {
        for ch in [
            '0', '9', '.', ',', '?', '!', '-', '\'', '▁', '$', '€', '£', '¿', '¡', ' ', '\u{037E}',
        ] {
            assert_eq!(char_script(ch), None, "char {ch:?} must not have a script");
        }
        assert_eq!(char_script('A'), Some(Script::Latin));
        assert_eq!(char_script('é'), Some(Script::Latin));
        assert_eq!(char_script('Ω'), Some(Script::Greek));
        assert_eq!(char_script('ά'), Some(Script::Greek));
        assert_eq!(char_script('Ж'), Some(Script::Cyrillic));
        assert_eq!(char_script('Ґ'), Some(Script::Cyrillic));
    }
}
