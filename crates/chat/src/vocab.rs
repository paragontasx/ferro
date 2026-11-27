//! Tag and stop token IDs resolved by exact text from the loaded tokenizer.

use thiserror::Error;

pub use crate::types::Specials;

/// Errors returned while resolving [`Specials`] from a tokenizer.
#[derive(Debug, Error)]
pub enum VocabError {
    #[error("required tag token `{0}` not found in tokenizer")]
    MissingTag(&'static str),
    #[error("tokenizer vocabulary is empty")]
    EmptyVocab,
    #[error("tokenizer vocabulary id overflow")]
    VocabOverflow,
}

impl Specials {
    /// True iff `id` is within the tokenizer's defined vocabulary (`0..defined_vocab`).
    pub fn is_defined(&self, id: u32) -> bool {
        id < self.defined_vocab
    }

    /// True iff `id` is an end-of-turn special token in chat mode.
    pub fn is_chat_stop(&self, id: u32) -> bool {
        self.chat_stop_ids.contains(&id)
    }

    /// True iff `id` is an EOS token from `generation_config.json`.
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    /// True iff `id` should be masked to `-inf` by the host sampler.
    pub fn is_masked_special(&self, id: u32) -> bool {
        self.masked_special_ids.contains(&id)
    }
}
