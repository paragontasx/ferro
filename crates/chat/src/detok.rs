//! ByteLevel token-id to raw-bytes table and incremental UTF-8 carry decoder.

use std::sync::OnceLock;

use tokenizers::Tokenizer;

/// Maximum Unicode code point in the GPT-2 / HuggingFace ByteLevel bijection is 323 (`0x143`).
const BYTE_LEVEL_TABLE_LEN: usize = 324;

/// Reverse GPT-2 / HuggingFace ByteLevel lookup table: Unicode scalar value -> raw byte.
fn unicode_to_byte_table() -> &'static [Option<u8>; BYTE_LEVEL_TABLE_LEN] {
    static TABLE: OnceLock<[Option<u8>; BYTE_LEVEL_TABLE_LEN]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [None; BYTE_LEVEL_TABLE_LEN];
        let mut is_direct = [false; 256];
        for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
            is_direct[b as usize] = true;
            table[b as usize] = Some(b);
        }
        let mut next_cp = 256usize;
        for (b, &direct) in is_direct.iter().enumerate() {
            if !direct {
                table[next_cp] = Some(b as u8);
                next_cp += 1;
            }
        }
        debug_assert_eq!(next_cp, BYTE_LEVEL_TABLE_LEN);
        table
    })
}

/// Reverse-decode a ByteLevel BPE token string into its raw bytes.
fn decode_byte_level_token(token: &str) -> Vec<u8> {
    let table = unicode_to_byte_table();
    let mut out = Vec::with_capacity(token.len());
    let mut utf8_buf = [0u8; 4];
    for ch in token.chars() {
        let cp = ch as usize;
        if let Some(Some(b)) = table.get(cp) {
            out.push(*b);
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
        }
    }
    out
}

/// Maps every defined token id (`0..defined_vocab`) to its raw byte sequence (§8.1).
///
/// Regular BPE tokens reverse the GPT-2 / HuggingFace ByteLevel bijection; added tokens map
/// directly to the exact UTF-8 bytes of their spelling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteTable {
    entries: Vec<Option<Vec<u8>>>,
}

impl ByteTable {
    /// Build a [`ByteTable`] from the loaded HuggingFace `Tokenizer`.
    pub fn from_tokenizer(tok: &Tokenizer) -> Self {
        let base_vocab = tok.get_vocab(false);
        let added_map = tok.get_added_tokens_decoder();

        let defined_vocab = base_vocab
            .values()
            .copied()
            .chain(added_map.keys().copied())
            .max()
            .map_or(0, |m| m as usize + 1);

        let mut entries = vec![None; defined_vocab];

        for (token, id) in base_vocab {
            entries[id as usize] = Some(decode_byte_level_token(&token));
        }

        // Added tokens always use the exact UTF-8 bytes of their literal spelling.
        for (id, added) in added_map {
            entries[id as usize] = Some(added.content.into_bytes());
        }

        Self { entries }
    }

    /// Construct a [`ByteTable`] directly from raw per-id byte entries (e.g. from a pure-Rust
    /// tiktoken table).
    pub fn from_entries(entries: Vec<Option<Vec<u8>>>) -> Self {
        Self { entries }
    }

    /// Raw bytes for `id`, or `None` if `id` is undefined (`>= defined_vocab`) or absent.
    pub fn get(&self, id: u32) -> Option<&[u8]> {
        self.entries.get(id as usize).and_then(|e| e.as_deref())
    }

    /// Number of slots (`defined_vocab`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True iff the table contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Defined vocabulary size (`max(id) + 1`).
    pub fn defined_vocab(&self) -> u32 {
        self.entries.len() as u32
    }
}

/// Incremental byte-to-UTF-8 decoder that carries incomplete trailing UTF-8 sequences across
/// token boundaries and flushes `U+FFFD` on [`Utf8Carry::finish`] (§8.4).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Utf8Carry {
    pending: Vec<u8>,
}

impl Utf8Carry {
    /// Create an empty UTF-8 carry buffer.
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Feed raw bytes and return all complete UTF-8 text decoded so far.
    ///
    /// Any invalid byte sequence that cannot be completed by future bytes emits `U+FFFD`
    /// immediately (following the standard UTF-8 maximal-subpart rule). Any incomplete valid
    /// prefix at the end (1–3 bytes) is held for the next call.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        let mut out = String::new();
        self.push_into(bytes, &mut out);
        out
    }

    /// Same as [`Utf8Carry::push`], appending decoded text directly into `out`.
    pub fn push_into(&mut self, bytes: &[u8], out: &mut String) {
        if bytes.is_empty() && self.pending.is_empty() {
            return;
        }
        self.pending.extend_from_slice(bytes);

        let mut pos = 0usize;
        while pos < self.pending.len() {
            let slice = &self.pending[pos..];
            match std::str::from_utf8(slice) {
                Ok(valid) => {
                    out.push_str(valid);
                    pos = self.pending.len();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&slice[..valid_up_to])
                            .expect("prefix up to valid_up_to is valid UTF-8");
                        out.push_str(valid);
                        pos += valid_up_to;
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            pos += bad_len;
                        }
                        None => {
                            // Incomplete trailing sequence; keep remaining 1..=3 bytes.
                            break;
                        }
                    }
                }
            }
        }

        if pos >= self.pending.len() {
            self.pending.clear();
        } else if pos > 0 {
            self.pending.drain(..pos);
        }
    }

    /// Flush any incomplete trailing UTF-8 sequence as `U+FFFD` at end of generation.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        flushed
    }

    /// Discard any buffered bytes without emitting them.
    pub fn clear(&mut self) {
        self.pending.clear();
    }

    /// True iff no incomplete trailing bytes are currently held.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}
