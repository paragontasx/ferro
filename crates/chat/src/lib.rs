//! GPU-free serving logic for `hivengine`.
//!
//! Modules:
//! - `types`: shared request, error, template, output, and sampler types.
//! - `api`: request parsing and validation for `/v1/chat/completions` and `/v1/completions`.
//! - `template`, `pyjson`: Jinja chat template rendering and Python-compatible `tojson`.
//! - `encode`: segmented caller-safe prompt encoding.
//! - `vocab`, `detok`, `gate`: special-token metadata, ByteLevel table, UTF-8/whitespace/stop gates.
//! - `output`, `fold`, `loop_guard`: raw completion output machine, stream-event fold, and real-time reasoning loop-guard.
//! - `sampler`: deterministic host sampler and plain-greedy rule.
//! - `family`: model-family chat templates, caller marking, reasoning effort, and output machines.

#![forbid(unsafe_code)]

pub mod api;
pub mod detok;
pub mod encode;
pub mod family;
pub mod fold;
pub mod gate;
pub mod loop_guard;
pub mod output;
pub mod pyjson;
pub mod sampler;
pub mod template;
pub mod types;
pub mod vocab;
