//! Task prompt registry for EmbeddingGemma 2 (`config_sentence_transformers.json`).

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::error::{Eg2Error, Result};

/// The 20 official EmbeddingGemma 2 Sentence-Transformers task prompts.
pub const OFFICIAL_PROMPTS: &[(&str, &str)] = &[
    ("BitextMining", "task: search result | query: "),
    ("Classification", "task: classification | query: "),
    ("Clustering", "task: clustering | query: "),
    ("CodeRetrieval", "task: code retrieval | query: "),
    ("Document", "title: none | text: "),
    ("FactChecking", "task: fact checking | query: "),
    ("InstructionRetrieval", "task: code retrieval | query: "),
    ("MultilabelClassification", "task: classification | query: "),
    ("PairClassification", "task: sentence similarity | query: "),
    ("QuestionAnswering", "task: question answering | query: "),
    ("Reranking", "task: search result | query: "),
    ("Retrieval", "task: search result | query: "),
    ("Retrieval-document", "title: none | text: "),
    ("Retrieval-query", "task: search result | query: "),
    ("STS", "task: sentence similarity | query: "),
    ("SearchQuery", "task: search result | query: "),
    ("SentenceSimilarity", "task: sentence similarity | query: "),
    ("Summarization", "task: sentence similarity | query: "),
    ("document", "title: none | text: "),
    ("query", "task: search result | query: "),
];

/// Registry of named task prompts loaded from `config_sentence_transformers.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptRegistry {
    pub default_prompt_name: Option<String>,
    pub similarity_fn_name: String,
    pub prompts: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct RawSentenceTransformersConfig {
    #[serde(default)]
    default_prompt_name: Option<String>,
    #[serde(default = "default_similarity")]
    similarity_fn_name: String,
    #[serde(default)]
    prompts: BTreeMap<String, String>,
}

fn default_similarity() -> String {
    "cosine".to_string()
}

impl Default for PromptRegistry {
    fn default() -> Self {
        Self::official_defaults()
    }
}

impl PromptRegistry {
    /// Returns a registry pre-populated with all 20 official EmbeddingGemma 2 task prompts.
    pub fn official_defaults() -> Self {
        let prompts = OFFICIAL_PROMPTS
            .iter()
            .map(|&(k, v)| (k.to_string(), v.to_string()))
            .collect();
        PromptRegistry {
            default_prompt_name: None,
            similarity_fn_name: "cosine".to_string(),
            prompts,
        }
    }

    /// Parses `config_sentence_transformers.json` from raw bytes.
    pub fn from_json_bytes(bytes: &[u8], path: &Path) -> Result<Self> {
        let raw: RawSentenceTransformersConfig =
            serde_json::from_slice(bytes).map_err(|e| Eg2Error::Json {
                path: path.to_path_buf(),
                message: e.to_string(),
            })?;
        Ok(PromptRegistry {
            default_prompt_name: raw.default_prompt_name,
            similarity_fn_name: raw.similarity_fn_name,
            prompts: raw.prompts,
        })
    }

    /// Reads `<dir>/config_sentence_transformers.json`, or falls back to [`Self::official_defaults`]
    /// if the file does not exist.
    pub fn from_dir_or_default(dir: &Path) -> Result<Self> {
        let path = dir.join("config_sentence_transformers.json");
        if !path.exists() {
            return Ok(Self::official_defaults());
        }
        let bytes = std::fs::read(&path).map_err(|e| Eg2Error::io(&path, e))?;
        Self::from_json_bytes(&bytes, &path)
    }

    /// Reads `<dir>/config_sentence_transformers.json` strictly (errors if missing).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config_sentence_transformers.json");
        let bytes = std::fs::read(&path).map_err(|e| Eg2Error::io(&path, e))?;
        Self::from_json_bytes(&bytes, &path)
    }

    /// Looks up a prompt prefix by exact name.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.prompts.get(name).map(String::as_str)
    }

    /// Number of registered task prompts.
    pub fn len(&self) -> usize {
        self.prompts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prompts.is_empty()
    }

    /// Formats `text` with the named prompt prefix (e.g. `"query"` -> `"task: search result | query: <text>"`).
    pub fn format(&self, prompt_name: &str, text: &str) -> Result<String> {
        let prefix = self
            .get(prompt_name)
            .ok_or_else(|| Eg2Error::UnknownPrompt(prompt_name.to_string()))?;
        Ok(format!("{prefix}{text}"))
    }

    /// Formats a document with an optional title (`title: <title|none> | text: <text>`).
    ///
    /// Matches EmbeddingGemma 2's document prompt convention where missing or whitespace-only
    /// titles render as `title: none | text: <text>`.
    pub fn format_document(title: Option<&str>, text: &str) -> String {
        let clean_title = title
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .unwrap_or("none");
        format!("title: {clean_title} | text: {text}")
    }
}
