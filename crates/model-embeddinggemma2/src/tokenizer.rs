//! Zero-churn compact BPE tokenizer for EmbeddingGemma 2.
//!
//! `tokenizers::Tokenizer::from_file` deserializes the 31 MiB Gemma `tokenizer.json` (262,144
//! vocab entries + 514,906 `[String, String]` BPE merges) via `serde_json`, producing >1,000,000
//! tiny heap allocations that fragment macOS `libmalloc` small/large magazines and leave ~500 MiB
//! of empty resident pages even after the `Tokenizer` is dropped on idle unload.
//!
//! This module stream-parses Gemma-BPE `tokenizer.json` directly from a 64 KiB `BufReader<File>`
//! into a handful of large contiguous `Vec` buffers (~16.3 MiB resident total) that macOS
//! allocates via `mmap` and returns 100% to the OS kernel immediately on `drop`.
//! Any non-Gemma schema (such as synthetic `WordLevel` test tokenizers) falls back transparently
//! to `tokenizers::Tokenizer::from_file`.

#![forbid(unsafe_code)]

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{Eg2Error, Result};

/// Unified EmbeddingGemma 2 tokenizer: uses the zero-churn compact BPE engine for Gemma-BPE
/// `tokenizer.json` files and falls back to `tokenizers::Tokenizer` for other schemas (e.g.
/// synthetic `WordLevel` test packs).
pub enum Eg2Tokenizer {
    Compact(Box<CompactBpeTokenizer>),
    Fallback(Box<tokenizers::Tokenizer>),
}

impl Eg2Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        if let Some(compact) = CompactBpeTokenizer::try_load(path)? {
            return Ok(Self::Compact(Box::new(compact)));
        }
        let tok = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| Eg2Error::Tokenizer(format!("{}: {e}", path.display())))?;
        Ok(Self::Fallback(Box::new(tok)))
    }

    pub fn is_compact(&self) -> bool {
        matches!(self, Self::Compact(_))
    }

    pub fn encode_ids(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match self {
            Self::Compact(c) => Ok(c.encode_ids(text, add_special_tokens)),
            Self::Fallback(t) => {
                let enc = t
                    .encode(text, add_special_tokens)
                    .map_err(|e| Eg2Error::Tokenizer(e.to_string()))?;
                Ok(enc.get_ids().to_vec())
            }
        }
    }
}

/// Compact open-addressed `(id_a, id_b) -> (rank, merged_id)` hash table backed by 1 contiguous `Vec`.
struct MergeTable {
    keys: Vec<u64>,
    vals: Vec<u64>,
    mask: usize,
}

impl MergeTable {
    const EMPTY: u64 = u64::MAX;

    fn with_capacity(entries: usize) -> Self {
        let cap = (entries * 2).next_power_of_two().max(1024);
        Self {
            keys: vec![Self::EMPTY; cap],
            vals: vec![0u64; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash_u64(mut x: u64) -> usize {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        x as usize
    }

    #[inline]
    fn insert(&mut self, a: u32, b: u32, rank: u32, merged: u32) {
        let key = (u64::from(a) << 32) | u64::from(b);
        let val = (u64::from(rank) << 32) | u64::from(merged);
        let mut idx = Self::hash_u64(key) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == Self::EMPTY {
                self.keys[idx] = key;
                self.vals[idx] = val;
                return;
            }
            if k == key {
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = (u64::from(a) << 32) | u64::from(b);
        let mut idx = Self::hash_u64(key) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                let v = self.vals[idx];
                return Some(((v >> 32) as u32, v as u32));
            }
            if k == Self::EMPTY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Compact open-addressed `char -> u32` lookup table backed by 1 contiguous `Vec`.
struct CharVocab {
    keys: Vec<u32>,
    vals: Vec<u32>,
    mask: usize,
}

impl CharVocab {
    const EMPTY: u32 = u32::MAX;

    fn with_capacity(entries: usize) -> Self {
        let cap = (entries * 2).next_power_of_two().max(64);
        Self {
            keys: vec![Self::EMPTY; cap],
            vals: vec![0u32; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash_u32(mut x: u32) -> usize {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x as usize
    }

    #[inline]
    fn insert(&mut self, ch: char, id: u32) {
        let key = ch as u32;
        let mut idx = Self::hash_u32(key) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == Self::EMPTY || k == key {
                self.keys[idx] = key;
                self.vals[idx] = id;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, ch: char) -> Option<u32> {
        let key = ch as u32;
        let mut idx = Self::hash_u32(key) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                return Some(self.vals[idx]);
            }
            if k == Self::EMPTY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Temporary flat-arena string->id table used only during streaming load of `model.merges`,
/// then dropped immediately so its memory returns straight to the OS.
struct TempVocab {
    arena: Vec<u8>,
    slots_off: Vec<u32>,
    slots_len: Vec<u16>,
    slots_id: Vec<u32>,
    mask: usize,
}

impl TempVocab {
    const EMPTY: u32 = u32::MAX;

    fn with_capacity(entries: usize, arena_bytes: usize) -> Self {
        let cap = (entries * 2).next_power_of_two().max(1024);
        Self {
            arena: Vec::with_capacity(arena_bytes),
            slots_off: vec![Self::EMPTY; cap],
            slots_len: vec![0u16; cap],
            slots_id: vec![0u32; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> usize {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h as usize
    }

    fn insert(&mut self, s: &str, id: u32) -> bool {
        let bytes = s.as_bytes();
        let Ok(len) = u16::try_from(bytes.len()) else {
            return false;
        };
        let Ok(off) = u32::try_from(self.arena.len()) else {
            return false;
        };
        self.arena.extend_from_slice(bytes);
        let mut idx = Self::hash_bytes(bytes) & self.mask;
        loop {
            let cur_off = self.slots_off[idx];
            if cur_off == Self::EMPTY {
                self.slots_off[idx] = off;
                self.slots_len[idx] = len;
                self.slots_id[idx] = id;
                return true;
            }
            let cur_len = self.slots_len[idx] as usize;
            let cur_slice = &self.arena[cur_off as usize..cur_off as usize + cur_len];
            if cur_slice == bytes {
                self.slots_id[idx] = id;
                return true;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, bytes: &[u8]) -> Option<u32> {
        let mut idx = Self::hash_bytes(bytes) & self.mask;
        loop {
            let cur_off = self.slots_off[idx];
            if cur_off == Self::EMPTY {
                return None;
            }
            let cur_len = self.slots_len[idx] as usize;
            if cur_len == bytes.len()
                && &self.arena[cur_off as usize..cur_off as usize + cur_len] == bytes
            {
                return Some(self.slots_id[idx]);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Compact pure-Rust BPE tokenizer tailored for the Gemma / EmbeddingGemma 2 tokenizer schema:
/// - `added_tokens`: unnormalized exact-match special tokens
/// - `normalizer`: `Replace(" " -> "▁")`
/// - `pre_tokenizer`: `Split(" ", MergedWithPrevious, invert=false)` (no-op after space replace)
/// - `model`: `BPE` with `byte_fallback=true`, `fuse_unk=true`, `dropout=None`, `ignore_merges=false`
/// - `post_processor`: `TemplateProcessing` `[bos_id, A, eos_id]`
pub struct CompactBpeTokenizer {
    merges: MergeTable,
    char_vocab: CharVocab,
    byte_tokens: [u32; 256],
    /// Sorted descending by byte length so leftmost-longest match is deterministic.
    added_tokens: Vec<(String, u32)>,
    bos_id: u32,
    eos_id: u32,
    unk_id: u32,
    fuse_unk: bool,
    byte_fallback: bool,
}

impl CompactBpeTokenizer {
    /// Attempts to stream-load a Gemma-BPE `tokenizer.json`. Returns `Ok(None)` if the file uses
    /// a different tokenizer schema (allowing seamless fallback to `tokenizers::Tokenizer`).
    pub fn try_load(path: &Path) -> Result<Option<Self>> {
        let file = File::open(path)
            .map_err(|e| Eg2Error::Tokenizer(format!("{}: {e}", path.display())))?;
        let mut r = JsonStream::new(BufReader::with_capacity(64 * 1024, file));

        let mut added_tokens: Vec<(String, u32)> = Vec::new();
        let mut normalizer_ok = false;
        let mut pre_tok_ok = false;
        let mut post_proc_ok = false;
        let mut bos_id: Option<u32> = None;
        let mut eos_id: Option<u32> = None;
        let mut model_ok = false;
        let mut unk_token: Option<String> = None;
        let mut fuse_unk = true;
        let mut byte_fallback = true;
        let mut merges: Option<MergeTable> = None;
        let mut char_vocab: Option<CharVocab> = None;
        let mut byte_tokens = [u32::MAX; 256];
        let mut unk_id: Option<u32> = None;

        r.expect_byte(b'{')?;
        let mut key = String::with_capacity(64);
        let mut first_top = true;
        loop {
            r.skip_ws()?;
            if r.peek()? == Some(b'}') {
                r.bump();
                break;
            }
            if !first_top {
                r.expect_byte(b',')?;
            }
            first_top = false;
            r.read_string_into(&mut key)?;
            r.expect_byte(b':')?;

            match key.as_str() {
                "added_tokens" => {
                    let Some(parsed) = parse_added_tokens(&mut r)? else {
                        return Ok(None);
                    };
                    added_tokens = parsed;
                }
                "normalizer" => {
                    normalizer_ok = check_normalizer(&mut r)?;
                    if !normalizer_ok {
                        return Ok(None);
                    }
                }
                "pre_tokenizer" => {
                    pre_tok_ok = check_pre_tokenizer(&mut r)?;
                    if !pre_tok_ok {
                        return Ok(None);
                    }
                }
                "post_processor" => {
                    let Some((b_id, e_id)) = parse_post_processor(&mut r)? else {
                        return Ok(None);
                    };
                    bos_id = Some(b_id);
                    eos_id = Some(e_id);
                    post_proc_ok = true;
                }
                "model" => {
                    let Some(parsed) = parse_bpe_model(&mut r)? else {
                        return Ok(None);
                    };
                    model_ok = true;
                    unk_token = parsed.unk_token;
                    fuse_unk = parsed.fuse_unk;
                    byte_fallback = parsed.byte_fallback;
                    merges = Some(parsed.merges);
                    char_vocab = Some(parsed.char_vocab);
                    byte_tokens = parsed.byte_tokens;
                    unk_id = parsed.unk_id;
                }
                _ => {
                    r.skip_value()?;
                }
            }
        }

        if !(normalizer_ok && pre_tok_ok && post_proc_ok && model_ok) {
            return Ok(None);
        }
        let (Some(bos_id), Some(eos_id), Some(merges), Some(char_vocab)) =
            (bos_id, eos_id, merges, char_vocab)
        else {
            return Ok(None);
        };
        if byte_fallback && byte_tokens.contains(&u32::MAX) {
            return Ok(None);
        }
        let unk_id = match (unk_token, unk_id) {
            (Some(_), Some(id)) => id,
            (None, _) => 0,
            (Some(_), None) => return Ok(None),
        };

        // Sort added_tokens longest-first for deterministic leftmost-longest matching.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Some(CompactBpeTokenizer {
            merges,
            char_vocab,
            byte_tokens,
            added_tokens,
            bos_id,
            eos_id,
            unk_id,
            fuse_unk,
            byte_fallback,
        }))
    }

    /// Encodes `text` into token IDs, matching HuggingFace `tokenizers` 100% identically.
    pub fn encode_ids(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_special_tokens {
            out.push(self.bos_id);
        }

        if !text.is_empty() {
            // Fast path: check if any added_token could appear (all Gemma special tokens start with '<').
            let has_lt = text.as_bytes().contains(&b'<');
            if !has_lt || self.added_tokens.is_empty() {
                self.encode_span(text, &mut out);
            } else {
                let mut pos = 0usize;
                let mut span_start = 0usize;
                let bytes = text.as_bytes();
                while pos < bytes.len() {
                    if bytes[pos] == b'<'
                        && let Some((tok_len, tok_id)) = self.match_added_at(&text[pos..])
                    {
                        if pos > span_start {
                            self.encode_span(&text[span_start..pos], &mut out);
                        }
                        out.push(tok_id);
                        pos += tok_len;
                        span_start = pos;
                        continue;
                    }
                    // Advance by one UTF-8 char.
                    let ch = text[pos..].chars().next().unwrap();
                    pos += ch.len_utf8();
                }
                if span_start < bytes.len() {
                    self.encode_span(&text[span_start..], &mut out);
                }
            }
        }

        if add_special_tokens {
            out.push(self.eos_id);
        }
        out
    }

    #[inline]
    fn match_added_at(&self, s: &str) -> Option<(usize, u32)> {
        // `added_tokens` is sorted longest-first, so the first prefix match is the longest match.
        for (tok, id) in &self.added_tokens {
            if s.starts_with(tok.as_str()) {
                return Some((tok.len(), *id));
            }
        }
        None
    }

    fn encode_span(&self, span: &str, out: &mut Vec<u32>) {
        // Normalize `' ' -> '▁'` on the fly while building the doubly-linked symbol list.
        // Because `pre_tokenizer` is `Split(" ", MergedWithPrevious)` which runs AFTER `' ' -> '▁'`,
        // the entire span is a single word with zero ASCII spaces.
        #[derive(Clone, Copy)]
        struct Sym {
            c: u32,
            prev: isize,
            next: isize,
            len: u32,
        }

        let mut syms: Vec<Sym> = Vec::with_capacity(span.len());
        let mut prev_was_unk = false;
        let mut utf8_buf = [0u8; 4];

        for raw_ch in span.chars() {
            let ch = if raw_ch == ' ' { '\u{2581}' } else { raw_ch };
            if let Some(id) = self.char_vocab.get(ch) {
                prev_was_unk = false;
                let idx = syms.len() as isize;
                if idx > 0 {
                    syms[(idx - 1) as usize].next = idx;
                }
                syms.push(Sym {
                    c: id,
                    prev: idx - 1,
                    next: -1,
                    len: 1,
                });
            } else if self.byte_fallback {
                prev_was_unk = false;
                let encoded = ch.encode_utf8(&mut utf8_buf);
                for &b in encoded.as_bytes() {
                    let idx = syms.len() as isize;
                    if idx > 0 {
                        syms[(idx - 1) as usize].next = idx;
                    }
                    syms.push(Sym {
                        c: self.byte_tokens[b as usize],
                        prev: idx - 1,
                        next: -1,
                        len: 1,
                    });
                }
            } else if !(self.fuse_unk && prev_was_unk) {
                prev_was_unk = true;
                let idx = syms.len() as isize;
                if idx > 0 {
                    syms[(idx - 1) as usize].next = idx;
                }
                syms.push(Sym {
                    c: self.unk_id,
                    prev: idx - 1,
                    next: -1,
                    len: 1,
                });
            }
        }

        if syms.is_empty() {
            return;
        }
        if syms.len() == 1 {
            out.push(syms[0].c);
            return;
        }

        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(syms.len());
        for i in 0..syms.len() - 1 {
            if let Some((rank, _)) = self.merges.get(syms[i].c, syms[i + 1].c) {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((rank, pos))) = heap.pop() {
            let cur = syms[pos];
            if cur.len == 0 || cur.next < 0 {
                continue;
            }
            let next_pos = cur.next as usize;
            let nxt = syms[next_pos];
            if nxt.len == 0 {
                continue;
            }
            let Some((actual_rank, merged_id)) = self.merges.get(cur.c, nxt.c) else {
                continue;
            };
            if actual_rank != rank {
                continue;
            }

            syms[pos].c = merged_id;
            syms[pos].len = cur.len + nxt.len;
            syms[next_pos].len = 0;
            let nn = nxt.next;
            syms[pos].next = nn;
            if nn >= 0 {
                syms[nn as usize].prev = pos as isize;
            }

            if cur.prev >= 0 {
                let p = cur.prev as usize;
                if let Some((r, _)) = self.merges.get(syms[p].c, merged_id) {
                    heap.push(Reverse((r, p)));
                }
            }
            if nn >= 0 {
                let n = nn as usize;
                if let Some((r, _)) = self.merges.get(merged_id, syms[n].c) {
                    heap.push(Reverse((r, pos)));
                }
            }
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let s = syms[cur as usize];
            if s.len > 0 {
                out.push(s.c);
            }
            cur = s.next;
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal zero-churn streaming JSON reader (`#![forbid(unsafe_code)]`)
// ---------------------------------------------------------------------------

struct JsonStream<R: BufRead> {
    r: R,
    raw: Vec<u8>,
}

impl<R: BufRead> JsonStream<R> {
    fn new(r: R) -> Self {
        Self {
            r,
            raw: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn err(&self, msg: impl Into<String>) -> Eg2Error {
        Eg2Error::Tokenizer(format!("tokenizer.json parse error: {}", msg.into()))
    }

    #[inline]
    fn peek(&mut self) -> Result<Option<u8>> {
        let buf = self
            .r
            .fill_buf()
            .map_err(|e| Eg2Error::Tokenizer(e.to_string()))?;
        Ok(buf.first().copied())
    }

    #[inline]
    fn bump(&mut self) {
        self.r.consume(1);
    }

    #[inline]
    fn next_byte(&mut self) -> Result<u8> {
        match self.peek()? {
            Some(b) => {
                self.bump();
                Ok(b)
            }
            None => Err(self.err("unexpected EOF")),
        }
    }

    #[inline]
    fn skip_ws(&mut self) -> Result<()> {
        loop {
            let buf = self
                .r
                .fill_buf()
                .map_err(|e| Eg2Error::Tokenizer(e.to_string()))?;
            let len = buf.len();
            if len == 0 {
                return Ok(());
            }
            let mut n = 0;
            while n < len && matches!(buf[n], b' ' | b'\t' | b'\r' | b'\n') {
                n += 1;
            }
            if n > 0 {
                self.r.consume(n);
            }
            if n < len {
                return Ok(());
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<()> {
        self.skip_ws()?;
        let b = self.next_byte()?;
        if b != expected {
            return Err(self.err(format!(
                "expected '{}', got '{}'",
                expected as char, b as char
            )));
        }
        Ok(())
    }

    fn read_string_into(&mut self, out: &mut String) -> Result<()> {
        out.clear();
        self.raw.clear();
        self.expect_byte(b'"')?;
        let mut utf8_tmp = [0u8; 4];
        loop {
            let buf = self
                .r
                .fill_buf()
                .map_err(|e| Eg2Error::Tokenizer(e.to_string()))?;
            if buf.is_empty() {
                return Err(self.err("unterminated string"));
            }
            // Fast scan until '"' or '\\' — accumulates raw bytes so multi-byte UTF-8
            // sequences straddling the 64 KiB BufReader boundary decode cleanly.
            let mut i = 0;
            while i < buf.len() && buf[i] != b'"' && buf[i] != b'\\' {
                i += 1;
            }
            if i > 0 {
                self.raw.extend_from_slice(&buf[..i]);
                self.r.consume(i);
            }
            let Some(b) = self.peek()? else {
                return Err(self.err("unterminated string"));
            };
            if b == b'"' {
                self.bump();
                let s = std::str::from_utf8(&self.raw)
                    .map_err(|e| self.err(format!("invalid utf-8 in string: {e}")))?;
                out.push_str(s);
                return Ok(());
            }
            if b == b'\\' {
                self.bump();
                let esc = self.next_byte()?;
                match esc {
                    b'"' => self.raw.push(b'"'),
                    b'\\' => self.raw.push(b'\\'),
                    b'/' => self.raw.push(b'/'),
                    b'b' => self.raw.push(0x08),
                    b'f' => self.raw.push(0x0C),
                    b'n' => self.raw.push(b'\n'),
                    b'r' => self.raw.push(b'\r'),
                    b't' => self.raw.push(b'\t'),
                    b'u' => {
                        let u1 = self.read_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&u1) {
                            if self.next_byte()? != b'\\' || self.next_byte()? != b'u' {
                                return Err(self.err("expected low surrogate"));
                            }
                            let u2 = self.read_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err(self.err("invalid low surrogate"));
                            }
                            let cp = 0x10000
                                + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                            char::from_u32(cp).ok_or_else(|| self.err("invalid unicode scalar"))?
                        } else {
                            char::from_u32(u32::from(u1))
                                .ok_or_else(|| self.err("invalid unicode scalar"))?
                        };
                        self.raw
                            .extend_from_slice(ch.encode_utf8(&mut utf8_tmp).as_bytes());
                    }
                    other => return Err(self.err(format!("invalid escape \\{}", other as char))),
                }
            }
        }
    }

    fn read_hex4(&mut self) -> Result<u16> {
        let mut v = 0u16;
        for _ in 0..4 {
            let b = self.next_byte()?;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("invalid hex digit")),
            };
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn read_u32(&mut self) -> Result<u32> {
        self.skip_ws()?;
        let mut val: u64 = 0;
        let mut saw = false;
        while let Some(b) = self.peek()? {
            if b.is_ascii_digit() {
                saw = true;
                val = val * 10 + u64::from(b - b'0');
                if val > u64::from(u32::MAX) {
                    return Err(self.err("u32 overflow"));
                }
                self.bump();
            } else {
                break;
            }
        }
        if !saw {
            return Err(self.err("expected unsigned integer"));
        }
        Ok(val as u32)
    }

    fn read_bool(&mut self) -> Result<bool> {
        self.skip_ws()?;
        match self.peek()? {
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(true)
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(false)
            }
            _ => Err(self.err("expected bool")),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<()> {
        for &want in lit {
            let got = self.next_byte()?;
            if got != want {
                return Err(self.err("unexpected literal"));
            }
        }
        Ok(())
    }

    fn read_opt_string(&mut self, buf: &mut String) -> Result<Option<String>> {
        self.skip_ws()?;
        if self.peek()? == Some(b'n') {
            self.expect_literal(b"null")?;
            return Ok(None);
        }
        self.read_string_into(buf)?;
        Ok(Some(buf.clone()))
    }

    fn skip_string(&mut self) -> Result<()> {
        self.expect_byte(b'"')?;
        loop {
            let buf = self
                .r
                .fill_buf()
                .map_err(|e| Eg2Error::Tokenizer(e.to_string()))?;
            if buf.is_empty() {
                return Err(self.err("unterminated string"));
            }
            let mut i = 0;
            while i < buf.len() && buf[i] != b'"' && buf[i] != b'\\' {
                i += 1;
            }
            if i > 0 {
                self.r.consume(i);
            }
            let b = self.next_byte()?;
            if b == b'"' {
                return Ok(());
            }
            if b == b'\\' {
                let _ = self.next_byte()?;
            }
        }
    }

    fn skip_value(&mut self) -> Result<()> {
        self.skip_ws()?;
        match self.peek()? {
            Some(b'"') => self.skip_string(),
            Some(b'{') => {
                self.bump();
                let mut first = true;
                loop {
                    self.skip_ws()?;
                    if self.peek()? == Some(b'}') {
                        self.bump();
                        return Ok(());
                    }
                    if !first {
                        self.expect_byte(b',')?;
                    }
                    first = false;
                    self.skip_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                }
            }
            Some(b'[') => {
                self.bump();
                let mut first = true;
                loop {
                    self.skip_ws()?;
                    if self.peek()? == Some(b']') {
                        self.bump();
                        return Ok(());
                    }
                    if !first {
                        self.expect_byte(b',')?;
                    }
                    first = false;
                    self.skip_value()?;
                }
            }
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => {
                while let Some(b) = self.peek()? {
                    if matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                        self.bump();
                    } else {
                        break;
                    }
                }
                Ok(())
            }
            _ => Err(self.err("unexpected token in value")),
        }
    }
}

// ---------------------------------------------------------------------------
// Schema-checked streaming section parsers
// ---------------------------------------------------------------------------

fn parse_added_tokens<R: BufRead>(r: &mut JsonStream<R>) -> Result<Option<Vec<(String, u32)>>> {
    r.expect_byte(b'[')?;
    let mut out = Vec::new();
    let mut k = String::with_capacity(32);
    let mut s = String::with_capacity(64);
    let mut first = true;
    loop {
        r.skip_ws()?;
        if r.peek()? == Some(b']') {
            r.bump();
            return Ok(Some(out));
        }
        if !first {
            r.expect_byte(b',')?;
        }
        first = false;
        r.expect_byte(b'{')?;
        let mut id: Option<u32> = None;
        let mut content: Option<String> = None;
        let mut supported = true;
        let mut first_f = true;
        loop {
            r.skip_ws()?;
            if r.peek()? == Some(b'}') {
                r.bump();
                break;
            }
            if !first_f {
                r.expect_byte(b',')?;
            }
            first_f = false;
            r.read_string_into(&mut k)?;
            r.expect_byte(b':')?;
            match k.as_str() {
                "id" => id = Some(r.read_u32()?),
                "content" => {
                    r.read_string_into(&mut s)?;
                    content = Some(s.clone());
                }
                "single_word" | "lstrip" | "rstrip" | "normalized" => {
                    if r.read_bool()? {
                        supported = false;
                    }
                }
                _ => r.skip_value()?,
            }
        }
        if !supported {
            return Ok(None);
        }
        if let (Some(c), Some(i)) = (content, id) {
            out.push((c, i));
        }
    }
}

/// Verifies `{"type": "Replace", "pattern": {"String": " "}, "content": "▁"}`.
fn check_normalizer<R: BufRead>(r: &mut JsonStream<R>) -> Result<bool> {
    r.skip_ws()?;
    if r.peek()? != Some(b'{') {
        r.skip_value()?;
        return Ok(false);
    }
    r.bump();
    let mut k = String::with_capacity(32);
    let mut s = String::with_capacity(32);
    let mut ty_ok = false;
    let mut pat_ok = false;
    let mut content_ok = false;
    let mut first = true;
    loop {
        r.skip_ws()?;
        if r.peek()? == Some(b'}') {
            r.bump();
            break;
        }
        if !first {
            r.expect_byte(b',')?;
        }
        first = false;
        r.read_string_into(&mut k)?;
        r.expect_byte(b':')?;
        match k.as_str() {
            "type" => {
                r.read_string_into(&mut s)?;
                ty_ok = s == "Replace";
            }
            "content" => {
                r.read_string_into(&mut s)?;
                content_ok = s == "\u{2581}";
            }
            "pattern" => {
                r.skip_ws()?;
                if r.peek()? == Some(b'{') {
                    r.bump();
                    let mut pk = String::with_capacity(16);
                    let mut pf = true;
                    loop {
                        r.skip_ws()?;
                        if r.peek()? == Some(b'}') {
                            r.bump();
                            break;
                        }
                        if !pf {
                            r.expect_byte(b',')?;
                        }
                        pf = false;
                        r.read_string_into(&mut pk)?;
                        r.expect_byte(b':')?;
                        if pk == "String" {
                            r.read_string_into(&mut s)?;
                            pat_ok = s == " ";
                        } else {
                            r.skip_value()?;
                        }
                    }
                } else {
                    r.skip_value()?;
                }
            }
            _ => r.skip_value()?,
        }
    }
    Ok(ty_ok && pat_ok && content_ok)
}

/// Verifies `{"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false}`.
fn check_pre_tokenizer<R: BufRead>(r: &mut JsonStream<R>) -> Result<bool> {
    r.skip_ws()?;
    if r.peek()? != Some(b'{') {
        r.skip_value()?;
        return Ok(false);
    }
    r.bump();
    let mut k = String::with_capacity(32);
    let mut s = String::with_capacity(32);
    let mut ty_ok = false;
    let mut pat_ok = false;
    let mut beh_ok = false;
    let mut inv_ok = false;
    let mut first = true;
    loop {
        r.skip_ws()?;
        if r.peek()? == Some(b'}') {
            r.bump();
            break;
        }
        if !first {
            r.expect_byte(b',')?;
        }
        first = false;
        r.read_string_into(&mut k)?;
        r.expect_byte(b':')?;
        match k.as_str() {
            "type" => {
                r.read_string_into(&mut s)?;
                ty_ok = s == "Split";
            }
            "behavior" => {
                r.read_string_into(&mut s)?;
                beh_ok = s == "MergedWithPrevious";
            }
            "invert" => {
                inv_ok = !r.read_bool()?;
            }
            "pattern" => {
                r.skip_ws()?;
                if r.peek()? == Some(b'{') {
                    r.bump();
                    let mut pk = String::with_capacity(16);
                    let mut pf = true;
                    loop {
                        r.skip_ws()?;
                        if r.peek()? == Some(b'}') {
                            r.bump();
                            break;
                        }
                        if !pf {
                            r.expect_byte(b',')?;
                        }
                        pf = false;
                        r.read_string_into(&mut pk)?;
                        r.expect_byte(b':')?;
                        if pk == "String" {
                            r.read_string_into(&mut s)?;
                            pat_ok = s == " ";
                        } else {
                            r.skip_value()?;
                        }
                    }
                } else {
                    r.skip_value()?;
                }
            }
            _ => r.skip_value()?,
        }
    }
    Ok(ty_ok && pat_ok && beh_ok && inv_ok)
}

/// Verifies `TemplateProcessing` with `single = [SpecialToken(<bos>), Sequence(A), SpecialToken(<eos>)]`
/// and extracts `(bos_id, eos_id)`.
fn parse_post_processor<R: BufRead>(r: &mut JsonStream<R>) -> Result<Option<(u32, u32)>> {
    r.skip_ws()?;
    if r.peek()? != Some(b'{') {
        r.skip_value()?;
        return Ok(None);
    }
    r.bump();
    let mut k = String::with_capacity(32);
    let mut s = String::with_capacity(32);
    let mut ty_ok = false;
    let mut single_names: Vec<(bool, String)> = Vec::new(); // (is_special, id)
    let mut specials: Vec<(String, u32)> = Vec::new();
    let mut first = true;
    loop {
        r.skip_ws()?;
        if r.peek()? == Some(b'}') {
            r.bump();
            break;
        }
        if !first {
            r.expect_byte(b',')?;
        }
        first = false;
        r.read_string_into(&mut k)?;
        r.expect_byte(b':')?;
        match k.as_str() {
            "type" => {
                r.read_string_into(&mut s)?;
                ty_ok = s == "TemplateProcessing";
            }
            "single" => {
                r.expect_byte(b'[')?;
                let mut fi = true;
                loop {
                    r.skip_ws()?;
                    if r.peek()? == Some(b']') {
                        r.bump();
                        break;
                    }
                    if !fi {
                        r.expect_byte(b',')?;
                    }
                    fi = false;
                    r.expect_byte(b'{')?;
                    let mut ik = String::with_capacity(16);
                    let mut f2 = true;
                    loop {
                        r.skip_ws()?;
                        if r.peek()? == Some(b'}') {
                            r.bump();
                            break;
                        }
                        if !f2 {
                            r.expect_byte(b',')?;
                        }
                        f2 = false;
                        r.read_string_into(&mut ik)?;
                        r.expect_byte(b':')?;
                        let is_sp = ik == "SpecialToken";
                        let is_seq = ik == "Sequence";
                        if is_sp || is_seq {
                            r.expect_byte(b'{')?;
                            let mut jk = String::with_capacity(16);
                            let mut f3 = true;
                            let mut item_id = String::new();
                            loop {
                                r.skip_ws()?;
                                if r.peek()? == Some(b'}') {
                                    r.bump();
                                    break;
                                }
                                if !f3 {
                                    r.expect_byte(b',')?;
                                }
                                f3 = false;
                                r.read_string_into(&mut jk)?;
                                r.expect_byte(b':')?;
                                if jk == "id" {
                                    r.read_string_into(&mut item_id)?;
                                } else {
                                    r.skip_value()?;
                                }
                            }
                            single_names.push((is_sp, item_id));
                        } else {
                            r.skip_value()?;
                        }
                    }
                }
            }
            "special_tokens" => {
                r.expect_byte(b'{')?;
                let mut sp_key = String::with_capacity(16);
                let mut fs = true;
                loop {
                    r.skip_ws()?;
                    if r.peek()? == Some(b'}') {
                        r.bump();
                        break;
                    }
                    if !fs {
                        r.expect_byte(b',')?;
                    }
                    fs = false;
                    r.read_string_into(&mut sp_key)?;
                    r.expect_byte(b':')?;
                    r.expect_byte(b'{')?;
                    let mut fk = String::with_capacity(16);
                    let mut ff = true;
                    let mut first_id: Option<u32> = None;
                    let mut id_count = 0usize;
                    loop {
                        r.skip_ws()?;
                        if r.peek()? == Some(b'}') {
                            r.bump();
                            break;
                        }
                        if !ff {
                            r.expect_byte(b',')?;
                        }
                        ff = false;
                        r.read_string_into(&mut fk)?;
                        r.expect_byte(b':')?;
                        if fk == "ids" {
                            r.expect_byte(b'[')?;
                            let mut fa = true;
                            loop {
                                r.skip_ws()?;
                                if r.peek()? == Some(b']') {
                                    r.bump();
                                    break;
                                }
                                if !fa {
                                    r.expect_byte(b',')?;
                                }
                                fa = false;
                                let v = r.read_u32()?;
                                if first_id.is_none() {
                                    first_id = Some(v);
                                }
                                id_count += 1;
                            }
                        } else {
                            r.skip_value()?;
                        }
                    }
                    if id_count == 1
                        && let Some(v) = first_id
                    {
                        specials.push((sp_key.clone(), v));
                    }
                }
            }
            _ => r.skip_value()?,
        }
    }

    if !ty_ok || single_names.len() != 3 {
        return Ok(None);
    }
    if !(single_names[0].0 && !single_names[1].0 && single_names[1].1 == "A" && single_names[2].0) {
        return Ok(None);
    }
    let bos_id = specials
        .iter()
        .find(|(k, _)| k == &single_names[0].1)
        .map(|(_, id)| *id);
    let eos_id = specials
        .iter()
        .find(|(k, _)| k == &single_names[2].1)
        .map(|(_, id)| *id);
    match (bos_id, eos_id) {
        (Some(b), Some(e)) => Ok(Some((b, e))),
        _ => Ok(None),
    }
}

struct ParsedBpeModel {
    unk_token: Option<String>,
    unk_id: Option<u32>,
    fuse_unk: bool,
    byte_fallback: bool,
    merges: MergeTable,
    char_vocab: CharVocab,
    byte_tokens: [u32; 256],
}

fn parse_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() == 6 && &b[..3] == b"<0x" && b[5] == b'>' {
        let hi = match b[3] {
            b'0'..=b'9' => b[3] - b'0',
            b'A'..=b'F' => b[3] - b'A' + 10,
            b'a'..=b'f' => b[3] - b'a' + 10,
            _ => return None,
        };
        let lo = match b[4] {
            b'0'..=b'9' => b[4] - b'0',
            b'A'..=b'F' => b[4] - b'A' + 10,
            b'a'..=b'f' => b[4] - b'a' + 10,
            _ => return None,
        };
        return Some((hi << 4) | lo);
    }
    None
}

fn parse_bpe_model<R: BufRead>(r: &mut JsonStream<R>) -> Result<Option<ParsedBpeModel>> {
    r.expect_byte(b'{')?;
    let mut k = String::with_capacity(32);
    let mut s = String::with_capacity(64);
    let mut a_buf = String::with_capacity(64);
    let mut b_buf = String::with_capacity(64);
    let mut ab_buf = String::with_capacity(128);

    let mut is_bpe = false;
    let mut supported = true;
    let mut unk_token: Option<String> = None;
    let mut fuse_unk = false;
    let mut byte_fallback = false;

    let mut temp_vocab: Option<TempVocab> = None;
    let mut char_vocab: Option<CharVocab> = None;
    let mut byte_tokens = [u32::MAX; 256];
    let mut merges: Option<MergeTable> = None;

    let mut first = true;
    loop {
        r.skip_ws()?;
        if r.peek()? == Some(b'}') {
            r.bump();
            break;
        }
        if !first {
            r.expect_byte(b',')?;
        }
        first = false;
        r.read_string_into(&mut k)?;
        r.expect_byte(b':')?;

        match k.as_str() {
            "type" => {
                r.read_string_into(&mut s)?;
                is_bpe = s == "BPE";
                if !is_bpe {
                    // Abort early without scanning the rest of a non-BPE model.
                    return Ok(None);
                }
            }
            "dropout" | "continuing_subword_prefix" | "end_of_word_suffix" => {
                if r.read_opt_string(&mut s)?.is_some() {
                    supported = false;
                }
            }
            "unk_token" => {
                unk_token = r.read_opt_string(&mut s)?;
            }
            "fuse_unk" => {
                fuse_unk = r.read_bool()?;
            }
            "byte_fallback" => {
                byte_fallback = r.read_bool()?;
            }
            "ignore_merges" => {
                if r.read_bool()? {
                    supported = false;
                }
            }
            "vocab" => {
                if !is_bpe || !supported {
                    return Ok(None);
                }
                r.expect_byte(b'{')?;
                let mut tv = TempVocab::with_capacity(262_144, 3 * 1024 * 1024);
                let mut cv = CharVocab::with_capacity(24_576);
                let mut vf = true;
                loop {
                    r.skip_ws()?;
                    if r.peek()? == Some(b'}') {
                        r.bump();
                        break;
                    }
                    if !vf {
                        r.expect_byte(b',')?;
                    }
                    vf = false;
                    r.read_string_into(&mut s)?;
                    r.expect_byte(b':')?;
                    let id = r.read_u32()?;
                    if !tv.insert(&s, id) {
                        return Ok(None);
                    }
                    let mut chars = s.chars();
                    if let (Some(ch), None) = (chars.next(), chars.next()) {
                        cv.insert(ch, id);
                    } else if let Some(b) = parse_byte_token(&s) {
                        byte_tokens[b as usize] = id;
                    }
                }
                temp_vocab = Some(tv);
                char_vocab = Some(cv);
            }
            "merges" => {
                let Some(tv) = temp_vocab.as_ref() else {
                    // `merges` appeared before `vocab` — fall back cleanly.
                    return Ok(None);
                };
                r.expect_byte(b'[')?;
                let mut mt = MergeTable::with_capacity(524_288);
                let mut mf = true;
                let mut rank: u32 = 0;
                loop {
                    r.skip_ws()?;
                    if r.peek()? == Some(b']') {
                        r.bump();
                        break;
                    }
                    if !mf {
                        r.expect_byte(b',')?;
                    }
                    mf = false;
                    r.skip_ws()?;
                    if r.peek()? == Some(b'[') {
                        // Modern tuple format: ["a", "b"]
                        r.bump();
                        r.read_string_into(&mut a_buf)?;
                        r.expect_byte(b',')?;
                        r.read_string_into(&mut b_buf)?;
                        r.expect_byte(b']')?;
                    } else {
                        // Legacy string format: "a b"
                        r.read_string_into(&mut s)?;
                        let Some((a, b)) = s.split_once(' ') else {
                            return Ok(None);
                        };
                        a_buf.clear();
                        a_buf.push_str(a);
                        b_buf.clear();
                        b_buf.push_str(b);
                    }
                    ab_buf.clear();
                    ab_buf.push_str(&a_buf);
                    ab_buf.push_str(&b_buf);
                    if let (Some(id_a), Some(id_b), Some(id_ab)) = (
                        tv.get(a_buf.as_bytes()),
                        tv.get(b_buf.as_bytes()),
                        tv.get(ab_buf.as_bytes()),
                    ) {
                        mt.insert(id_a, id_b, rank, id_ab);
                    }
                    rank = rank.checked_add(1).ok_or_else(|| r.err("rank overflow"))?;
                }
                merges = Some(mt);
            }
            _ => r.skip_value()?,
        }
    }

    if !is_bpe || !supported {
        return Ok(None);
    }
    let (Some(tv), Some(char_vocab), Some(merges)) = (temp_vocab, char_vocab, merges) else {
        return Ok(None);
    };
    let unk_id = unk_token.as_deref().and_then(|u| tv.get(u.as_bytes()));
    // `tv` drops right here, returning its ~8 MiB temp arena + hash table to the OS!
    drop(tv);

    Ok(Some(ParsedBpeModel {
        unk_token,
        unk_id,
        fuse_unk,
        byte_fallback,
        merges,
        char_vocab,
        byte_tokens,
    }))
}
