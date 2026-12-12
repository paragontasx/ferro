//! Embedded macOS menu bar controller, model catalog, exact preflight RAM estimator, and
//! C-ABI bridge to `macos/ferro_menubar.m`.
//!
//! All domain logic (pack discovery, safetensors header classification, Qwen4/Inkling flag
//! normalization, exact Rust memory billing, and snapshot/action serialization) lives in pure
//! Rust here so it is unit-tested under `cargo test` and stays 100% consistent with the engine.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use serde::Serialize;
use serde_json::{Value, json};

use crate::boot::{self, PackKind};
use crate::cli::{ActDtype, DrafterDtype, GIB, KvDtype, PleMode, ServeArgs};
use crate::http::{AppState, ServeState};

/// Control commands emitted by the menu bar UI into `shutdown.rs`'s lifecycle loop.
#[derive(Debug)]
pub enum MenuCommand {
    Pause,
    Load(Box<ServeArgs>),
    Quit,
}

/// Supported chat LLM model families discovered for switching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFamily {
    Qwen4,
    Inkling2,
}

impl ModelFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::Inkling2 => "inkling2",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Qwen4 => "Qwen4",
            Self::Inkling2 => "Inkling 2",
        }
    }

    pub const fn from_pack_kind(kind: PackKind) -> Option<Self> {
        match kind {
            PackKind::Qwen4 => Some(Self::Qwen4),
            PackKind::Inkling2 => Some(Self::Inkling2),
            _ => None,
        }
    }
}

/// A servable chat LLM pack discovered on disk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DiscoveredModel {
    pub id: String,
    pub path: PathBuf,
    pub family: ModelFamily,
    pub disk_bytes: u64,
    pub core_bytes: u64,
    pub vision_bytes: u64,
    pub bundled_ple_bytes: u64,
    pub has_vision: bool,
    pub needs_disable_vision: bool,
    pub needs_external_ple: bool,
    pub has_local_drafter: bool,
    pub hidden_size: Option<u64>,
    pub vocab_size: Option<u64>,
}

/// An external lossless PLE n-gram table (`.safetensors`) discovered alongside packs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DiscoveredPleTable {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub precision_label: String,
    pub is_bf16: bool,
}

/// A standalone DFlash2 speculative drafter directory discovered alongside packs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DiscoveredDrafter {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub hidden_size: Option<u64>,
    pub vocab_size: Option<u64>,
}

/// Discovered models, PLE tables, and standalone drafters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CatalogSnapshot {
    pub models: Vec<DiscoveredModel>,
    pub ple_tables: Vec<DiscoveredPleTable>,
    pub drafters: Vec<DiscoveredDrafter>,
}

impl CatalogSnapshot {
    pub fn find_model_by_path(&self, path: &Path) -> Option<&DiscoveredModel> {
        let target = canonical_or_raw(path);
        self.models
            .iter()
            .find(|m| canonical_or_raw(&m.path) == target)
    }

    pub fn preferred_ple_table(&self, current: Option<&Path>) -> Option<DiscoveredPleTable> {
        if let Some(cur) = current {
            let cur_canon = canonical_or_raw(cur);
            if let Some(found) = self
                .ple_tables
                .iter()
                .find(|p| canonical_or_raw(&p.path) == cur_canon)
            {
                return Some(found.clone());
            }
            if let Some(inspected) = inspect_ple_table(cur) {
                return Some(inspected);
            }
        }
        self.ple_tables.first().cloned()
    }

    pub fn compatible_drafter(&self, model: &DiscoveredModel) -> Option<&DiscoveredDrafter> {
        if model.has_local_drafter {
            return None;
        }
        self.drafters.iter().find(|d| {
            if let (Some(mh), Some(dh)) = (model.hidden_size, d.hidden_size)
                && mh != dh
            {
                return false;
            }
            if let (Some(mv), Some(dv)) = (model.vocab_size, d.vocab_size)
                && mv != dv
            {
                return false;
            }
            d.hidden_size.is_some() || d.vocab_size.is_some()
        })
    }
}

/// Shared & Inkling-specific preferences preserved across menu-bar model switches.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RememberedInklingPrefs {
    pub prefix_cache_disk_bytes: Option<u64>,
    pub prefix_cache_disk_dir: Option<PathBuf>,
    pub act_dtype: Option<ActDtype>,
}

impl RememberedInklingPrefs {
    pub fn record_from(&mut self, args: &ServeArgs) {
        if let Some(bytes) = args.prefix_cache_disk_bytes {
            self.prefix_cache_disk_bytes = Some(bytes);
            self.prefix_cache_disk_dir = args.prefix_cache_disk_dir.clone();
        }
        if matches!(boot::pack_kind(&args.model), Ok(PackKind::Inkling2))
            && let Some(act) = args.act_dtype
        {
            self.act_dtype = Some(act);
        }
    }
}

/// Exact preflight RAM estimate for a staged or previewed `ServeArgs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamEstimate {
    pub total_bytes: u64,
    pub budget_bytes: Option<u64>,
}

impl RamEstimate {
    pub fn exceeds_budget(self) -> bool {
        self.budget_bytes
            .is_some_and(|b| b > 0 && self.total_bytes > b)
    }

    pub fn format_line(self) -> String {
        let est = format_gib(self.total_bytes);
        if let Some(b) = self.budget_bytes
            && b > 0
        {
            let budget = format_gib(b);
            if self.exceeds_budget() {
                return format!("Est. RAM: ~{est} — exceeds {budget} budget");
            }
            return format!("Est. RAM: ~{est} (budget {budget})");
        }
        format!("Est. RAM: ~{est}")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RamCacheKey {
    model: PathBuf,
    slots: usize,
    ctx_size: u64,
    kv_dtype: Option<KvDtype>,
    act_dtype: Option<ActDtype>,
    drafter_dtype: Option<DrafterDtype>,
    no_drafter: bool,
    drafter_path: Option<PathBuf>,
    ple_mode: PleMode,
    ple_path: Option<PathBuf>,
    disable_vision: bool,
    prefill_chunk: u32,
    budget_bytes: Option<u64>,
}

impl RamCacheKey {
    fn from_args(args: &ServeArgs) -> Self {
        Self {
            model: args.model.clone(),
            slots: args.max_concurrent,
            ctx_size: args.ctx_size,
            kv_dtype: args.kv_dtype,
            act_dtype: args.act_dtype,
            drafter_dtype: args.drafter_dtype,
            no_drafter: args.no_drafter,
            drafter_path: args.drafter_path.clone(),
            ple_mode: args.ple_mode,
            ple_path: args.ple_path.clone(),
            disable_vision: args.disable_vision_explicit,
            prefill_chunk: args.prefill_chunk,
            budget_bytes: args.max_resident_mem_bytes,
        }
    }
}

/// Active transition reported to the menu bar icon/labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuTransition {
    Starting,
    Pausing,
    Switching,
}

// ---------------------------------------------------------------------------
// Enablement detection (macOS GUI vs headless/tests)
// ---------------------------------------------------------------------------

/// True when `dir/config.json` looks like a compact synthetic toy test pack (`< 16` layers and
/// `hidden_size < 1024`). Real models are always well above both thresholds.
pub fn is_toy_pack(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let tc = val.get("text_config").unwrap_or(&val);
    let layers = tc
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let hidden = tc.get("hidden_size").and_then(Value::as_u64).unwrap_or(0);
    layers > 0 && hidden > 0 && layers < 16 && hidden < 1024
}

/// Whether the embedded macOS menu bar should be started for this `--serve` invocation.
pub fn should_enable_menubar(args: &ServeArgs, kind: PackKind) -> bool {
    if !cfg!(target_os = "macos") {
        return false;
    }
    if !matches!(kind, PackKind::Inkling2 | PackKind::Qwen4) {
        return false;
    }
    match args.menubar {
        Some(false) => false,
        Some(true) => has_gui_session(),
        None => {
            if std::env::var_os("CARGO_PKG_NAME").is_some()
                || std::env::var_os("NEXTEST").is_some()
                || std::env::var_os("FERRO_NO_MENUBAR").is_some()
                || std::env::var_os("HIVENGINE_NO_MENUBAR").is_some()
            {
                return false;
            }
            if is_toy_pack(&args.model) {
                return false;
            }
            has_gui_session()
        }
    }
}

// ---------------------------------------------------------------------------
// Model, PLE, and Drafter discovery
// ---------------------------------------------------------------------------

fn canonical_or_raw(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn default_packs_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    if home.is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join("hive-exl3-data").join("packs"))
}

pub fn pack_search_dirs(current_model: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(parent) = current_model.parent()
        && !parent.as_os_str().is_empty()
    {
        dirs.push(parent.to_path_buf());
    }
    if let Some(def) = default_packs_dir() {
        dirs.push(def);
    }
    for env_key in ["FERRO_MODELS_DIR", "HIVENGINE_MENU_MODELS_DIR"] {
        if let Ok(raw) = std::env::var(env_key) {
            for part in raw.split(':') {
                let trimmed = part.trim();
                if !trimmed.is_empty() {
                    dirs.push(expand_tilde(trimmed));
                }
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut deduped = Vec::new();
    for d in dirs {
        let key = canonical_or_raw(&d);
        if seen.insert(key) {
            deduped.push(d);
        }
    }
    deduped
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
}

fn is_ple_table_tensor(name: &str) -> bool {
    name.contains(".ple.")
        && (name.contains("ngram_embedding") || name.contains("shard_") || name.contains("shards."))
}

fn is_mtp_tensor(name: &str) -> bool {
    name.starts_with("mtp.") || name.contains(".mtp.")
}

fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("visual.")
        || name.starts_with("model.visual.")
        || name.starts_with("vision_tower.")
        || name.starts_with("model.vision_tower.")
}

fn sum_safetensors_bytes(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors")
            && let Ok(meta) = std::fs::metadata(&p)
        {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// Inspect a directory as a servable Inkling 2 or Qwen4 pack (headers only, follows symlinks).
pub fn inspect_model(dir: &Path) -> Result<DiscoveredModel, String> {
    let kind = boot::pack_kind(dir).map_err(|e| e.line)?;
    let family = ModelFamily::from_pack_kind(kind).ok_or_else(|| {
        format!(
            "{} is not a chat LLM pack (expected inkling2_loop or qwen4_moe)",
            dir.display()
        )
    })?;
    let id = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("invalid model path: {}", dir.display()))?;

    let disk_bytes = sum_safetensors_bytes(dir);
    if disk_bytes == 0 {
        return Err(format!("Folder \"{id}\" has no .safetensors weight files."));
    }

    let cfg_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("config.json: {e}"))?;
    let raw: Value =
        serde_json::from_str(&cfg_text).map_err(|e| format!("config.json is not JSON: {e}"))?;
    let text_cfg = raw.get("text_config").unwrap_or(&raw);
    let hidden_size = text_cfg.get("hidden_size").and_then(Value::as_u64);
    let vocab_size = text_cfg
        .get("vocab_size")
        .or_else(|| raw.get("vocab_size"))
        .and_then(Value::as_u64);
    let has_ple_layers = text_cfg
        .get("ple_layer_ids")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let has_vision_config = raw.get("vision_config").is_some_and(|v| !v.is_null());
    let language_model_only = raw
        .get("language_model_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let has_local_drafter = dir.join("dflash2").join("config.json").is_file();

    let (core_bytes, vision_bytes, bundled_ple_bytes, has_vision, needs_disable_vision) =
        match family {
            ModelFamily::Inkling2 => (disk_bytes, 0, 0, has_vision_config, false),
            ModelFamily::Qwen4 => {
                let mut ple_bytes = 0u64;
                let mut vis_bytes = 0u64;
                let mut mtp_bytes = 0u64;
                let mut parsed_pack = false;
                if let Ok(pack) = safetensors_mmap::Pack::open(dir) {
                    parsed_pack = true;
                    for id_t in pack.ids() {
                        let e = pack.entry(id_t);
                        let sz = e.len();
                        if is_ple_table_tensor(&e.name) {
                            ple_bytes = ple_bytes.saturating_add(sz);
                        } else if is_mtp_tensor(&e.name) {
                            mtp_bytes = mtp_bytes.saturating_add(sz);
                        } else if is_vision_tensor(&e.name) {
                            vis_bytes = vis_bytes.saturating_add(sz);
                        }
                    }
                }
                let non_core = ple_bytes
                    .saturating_add(vis_bytes)
                    .saturating_add(mtp_bytes);
                let core = if parsed_pack {
                    disk_bytes.saturating_sub(non_core)
                } else {
                    disk_bytes
                };
                let has_vis = has_vision_config && vis_bytes > 0;
                let needs_dis_vis = has_vision_config && !language_model_only && vis_bytes == 0;
                (core, vis_bytes, ple_bytes, has_vis, needs_dis_vis)
            }
        };

    let needs_external_ple =
        family == ModelFamily::Qwen4 && has_ple_layers && bundled_ple_bytes == 0;

    Ok(DiscoveredModel {
        id,
        path: dir.to_path_buf(),
        family,
        disk_bytes,
        core_bytes,
        vision_bytes,
        bundled_ple_bytes,
        has_vision,
        needs_disable_vision,
        needs_external_ple,
        has_local_drafter,
        hidden_size,
        vocab_size,
    })
}

pub fn inspect_ple_table(path: &Path) -> Option<DiscoveredPleTable> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    let name = path.file_name()?.to_string_lossy().into_owned();
    let lower = name.to_ascii_lowercase();
    let is_bf16 = lower.contains("bf16") || lower.contains("f16") || lower.contains("fp16");
    let precision_label = if lower.contains("bf16") {
        "BF16"
    } else if lower.contains("q8") || lower.contains("i8") || lower.contains("int8") {
        "Q8"
    } else {
        "External"
    };
    Some(DiscoveredPleTable {
        name,
        path: path.to_path_buf(),
        size_bytes: meta.len(),
        precision_label: precision_label.to_owned(),
        is_bf16,
    })
}

pub fn inspect_drafter(dir: &Path) -> Option<DiscoveredDrafter> {
    if !dir.is_dir() {
        return None;
    }
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let raw: Value = serde_json::from_str(&text).ok()?;
    let has_arch = raw
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("DFlash2DraftModel")));
    if !has_arch && raw.get("dflash_config").is_none() {
        return None;
    }
    let size_bytes = sum_safetensors_bytes(dir);
    if size_bytes == 0 {
        return None;
    }
    Some(DiscoveredDrafter {
        name: dir.file_name()?.to_string_lossy().into_owned(),
        path: dir.to_path_buf(),
        size_bytes,
        hidden_size: raw.get("hidden_size").and_then(Value::as_u64),
        vocab_size: raw
            .get("vocab_size")
            .or_else(|| raw.get("draft_vocab_size"))
            .and_then(Value::as_u64),
    })
}

/// Discover servable models, external PLE tables, and sibling DFlash2 drafters across `search_dirs`.
pub fn discover_catalog_in(
    search_dirs: &[PathBuf],
    extra_models: &[PathBuf],
    current_ple: Option<&Path>,
    current_drafter: Option<&Path>,
) -> CatalogSnapshot {
    let mut seen_models = BTreeSet::new();
    let mut seen_ple = BTreeSet::new();
    let mut seen_drafters = BTreeSet::new();

    let mut models = Vec::new();
    let mut ple_tables = Vec::new();
    let mut drafters = Vec::new();

    let mut consider_model = |p: &Path| {
        let key = canonical_or_raw(p);
        if seen_models.contains(&key) {
            return;
        }
        if let Ok(m) = inspect_model(p) {
            seen_models.insert(key);
            models.push(m);
        }
    };

    for m in extra_models {
        consider_model(m);
    }

    for dir in search_dirs {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                let key = canonical_or_raw(&p);
                if !seen_models.contains(&key)
                    && let Ok(m) = inspect_model(&p)
                {
                    seen_models.insert(key);
                    models.push(m);
                } else if !seen_drafters.contains(&key)
                    && let Some(d) = inspect_drafter(&p)
                {
                    seen_drafters.insert(key);
                    drafters.push(d);
                }
            } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors")
                && name.to_ascii_lowercase().contains("ple")
            {
                let key = canonical_or_raw(&p);
                if !seen_ple.contains(&key)
                    && let Some(t) = inspect_ple_table(&p)
                {
                    seen_ple.insert(key);
                    ple_tables.push(t);
                }
            }
        }
    }

    if let Some(ple) = current_ple {
        let key = canonical_or_raw(ple);
        if !seen_ple.contains(&key)
            && let Some(t) = inspect_ple_table(ple)
        {
            seen_ple.insert(key);
            ple_tables.push(t);
        }
    }
    if let Some(d_path) = current_drafter {
        let key = canonical_or_raw(d_path);
        if !seen_drafters.contains(&key)
            && let Some(d) = inspect_drafter(d_path)
        {
            seen_drafters.insert(key);
            drafters.push(d);
        }
    }

    models.sort_by(|a, b| a.family.cmp(&b.family).then_with(|| a.id.cmp(&b.id)));
    ple_tables.sort_by(|a, b| b.is_bf16.cmp(&a.is_bf16).then_with(|| a.name.cmp(&b.name)));
    drafters.sort_by(|a, b| a.name.cmp(&b.name));

    CatalogSnapshot {
        models,
        ple_tables,
        drafters,
    }
}

/// Build family-safe [`ServeArgs`] when switching from `base` to `target`.
pub fn plan_model_switch(
    base: &ServeArgs,
    target: &DiscoveredModel,
    catalog: &CatalogSnapshot,
    remembered: &RememberedInklingPrefs,
    explicit_ple_path: Option<&Path>,
) -> Result<ServeArgs, ModelSwitchError> {
    let mut next = base.clone();
    next.model = target.path.clone();
    next.served_id = target.id.clone();

    match target.family {
        ModelFamily::Qwen4 => {
            if next.prefix_cache_disk_bytes.is_none()
                && let Some(bytes) = remembered.prefix_cache_disk_bytes
            {
                next.prefix_cache_disk_bytes = Some(bytes);
                next.prefix_cache_disk_dir = remembered.prefix_cache_disk_dir.clone();
            }
            next.act_dtype = None;
            next.disable_vision_explicit = target.needs_disable_vision;

            // Qwen4 accepts q8 or f16/fp16 only; normalize bf16/f32 to q8.
            match next.kv_dtype {
                Some(KvDtype::Q8 | KvDtype::F16) => {}
                _ => next.kv_dtype = Some(KvDtype::Q8),
            }

            if target.needs_external_ple {
                let ple = if let Some(p) = explicit_ple_path {
                    inspect_ple_table(p).map(|t| t.path)
                } else {
                    catalog
                        .preferred_ple_table(base.ple_path.as_deref())
                        .map(|t| t.path)
                };
                match ple {
                    Some(p) => next.ple_path = Some(p),
                    None => {
                        return Err(ModelSwitchError::MissingExternalPle(target.id.clone()));
                    }
                }
            } else {
                next.ple_path = None;
            }

            if target.has_local_drafter {
                next.drafter_path = None;
            } else if let Some(d) = catalog.compatible_drafter(target) {
                next.drafter_path = Some(d.path.clone());
            } else {
                next.drafter_path = None;
            }
        }
        ModelFamily::Inkling2 => {
            next.ple_mode = PleMode::Mmap;
            next.ple_path = None;
            next.allow_lossy_ple = false;
            next.drafter_path = None;
            next.disable_vision_explicit = false;

            if next.prefix_cache_disk_bytes.is_none()
                && let Some(bytes) = remembered.prefix_cache_disk_bytes
            {
                next.prefix_cache_disk_bytes = Some(bytes);
                next.prefix_cache_disk_dir = remembered.prefix_cache_disk_dir.clone();
            }
            if next.act_dtype.is_none()
                && let Some(act) = remembered.act_dtype
            {
                next.act_dtype = Some(act);
            }
        }
    }

    Ok(next)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelSwitchError {
    MissingExternalPle(String),
    InvalidModel(String),
}

impl std::fmt::Display for ModelSwitchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingExternalPle(id) => write!(
                f,
                "{id} requires an external PLE table (e.g. ple_ngram_bf16.safetensors or ple_ngram_q8.safetensors)."
            ),
            Self::InvalidModel(msg) => f.write_str(msg),
        }
    }
}

/// Exact header-only Rust memory bill matching `hivengine preflight` for both Inkling 2 and Qwen4.
pub fn estimate_ram_exact(args: &ServeArgs) -> Option<RamEstimate> {
    let kind = boot::pack_kind(&args.model).ok()?;
    let total_bytes = match kind {
        PackKind::Inkling2 => {
            let op = crate::inkling::open(&args.model).ok()?;
            let prec = crate::inkling::PrecisionArgs {
                kv_dtype: args.kv_dtype,
                act_dtype: args.act_dtype,
                drafter_dtype: args.drafter_dtype,
            };
            let opts = crate::inkling::resolve_model_opts(&op.pack, prec);
            let drafter_int8 = args.drafter_dtype.unwrap_or_default() == DrafterDtype::I8;
            let bill = crate::inkling::bill_of_precision_drafter_chunk(
                &op,
                args.ctx_size,
                args.max_concurrent as u64,
                args.no_drafter,
                opts,
                drafter_int8,
                args.prefill_chunk,
            )
            .ok()?;
            bill.total()
        }
        PackKind::Qwen4 => {
            let kv_dtype = crate::qwen4::resolve_kv_dtype(args.kv_dtype).ok()?;
            let admit_opts = model_qwen4::AdmitOpts {
                ple_path: args.ple_path.clone(),
                allow_lossy_ple: args.allow_lossy_ple,
                disable_vision: args.disable_vision_explicit,
                disable_mtp: true,
            };
            let report = model_qwen4::admit_dir(&args.model, &admit_opts).ok()?;
            let df_dtype = args.drafter_dtype.unwrap_or_default().to_dflash();
            let slots_u32 = u32::try_from(args.max_concurrent)
                .unwrap_or(u32::MAX)
                .max(1);
            let max_ctx = u32::try_from(args.ctx_size).unwrap_or(u32::MAX).max(1);
            let (loaded_df, _, drafter_bytes) = crate::qwen4::discover_and_admit_drafter(
                &args.model,
                &report.config,
                args.no_drafter,
                args.drafter_path.as_deref(),
                df_dtype,
                slots_u32,
            )
            .ok()?;
            let total_ram = crate::mem::host_total().unwrap_or(0);
            let eff_chunk = crate::qwen4::resolve_qwen4_prefill_chunk(
                args.prefill_chunk,
                args.prefill_chunk_explicit,
                args.max_resident_mem_bytes,
                total_ram,
                max_ctx,
            );
            let mut params = crate::qwen4::bill_params_for_with_options(
                &report,
                slots_u32,
                max_ctx,
                kv_dtype,
                args.ple_mode.to_qwen4(),
                eff_chunk,
                report.has_vision,
                loaded_df.is_some(),
            );
            params.exl3_trunk_mode = args.exl3_unpack_trunk.to_qwen4();
            let bill = model_qwen4::bill_from_report(&report, drafter_bytes, params);
            bill.total_wired_bytes()
        }
        _ => return None,
    };

    Some(RamEstimate {
        total_bytes,
        budget_bytes: args.max_resident_mem_bytes,
    })
}

// ---------------------------------------------------------------------------
// Formatting & parsing helpers (shared between snapshot JSON and actions)
// ---------------------------------------------------------------------------

pub fn format_gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

pub fn format_memory(footprint: Option<u64>, budget: Option<u64>) -> String {
    match (footprint, budget) {
        (Some(fp), Some(b)) if b > 0 => {
            format!(
                "{:.1} / {:.1} GiB",
                fp as f64 / GIB as f64,
                b as f64 / GIB as f64
            )
        }
        (Some(fp), _) => format_gib(fp),
        _ => "—".to_owned(),
    }
}

pub fn format_context_tokens(tokens: u64) -> String {
    if tokens == 1_048_576 {
        return "1M".to_owned();
    }
    if tokens >= 1_024 && tokens.is_multiple_of(1_024) {
        return format!("{}K", tokens / 1_024);
    }
    format_decimal(tokens)
}

pub fn format_decimal(value: u64) -> String {
    let s = value.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

pub fn format_uptime(seconds: u64) -> String {
    if seconds < 60 {
        return "<1m".to_owned();
    }
    let days = seconds / 86_400;
    let hours = (seconds % 86_400) / 3_600;
    let minutes = (seconds % 3_600) / 60;
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {minutes}m")
    } else {
        format!("{minutes}m")
    }
}

pub fn parse_context_tokens(raw: &str) -> Option<u64> {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| !matches!(c, ',' | '_' | ' '))
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    let (num_part, mult) = if let Some(p) = cleaned.strip_suffix(['K', 'k']) {
        (p, 1_024u64)
    } else if let Some(p) = cleaned.strip_suffix(['M', 'm']) {
        (p, 1_048_576u64)
    } else {
        (cleaned.as_str(), 1u64)
    };
    if num_part.is_empty() || !num_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let base: u64 = num_part.parse().ok()?;
    let total = base.checked_mul(mult)?;
    (crate::cli::MIN_CTX_SIZE..=crate::cli::MAX_CTX_SIZE)
        .contains(&total)
        .then_some(total)
}

pub fn parse_resident_mem_gb(raw: &str) -> Option<u64> {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect::<String>()
        .to_ascii_uppercase();
    let digits = cleaned
        .strip_suffix("GIB")
        .or_else(|| cleaned.strip_suffix("GB"))
        .or_else(|| cleaned.strip_suffix('G'))
        .unwrap_or(&cleaned);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let gb: u64 = digits.parse().ok()?;
    (crate::cli::MIN_MAX_RESIDENT_MEM_GIB..=crate::cli::MAX_MAX_RESIDENT_MEM_GIB)
        .contains(&gb)
        .then_some(gb)
}

// ---------------------------------------------------------------------------
// MenubarBridge: live state + actions shared between Rust & ObjC AppKit
// ---------------------------------------------------------------------------

struct MenubarInner {
    live_args: ServeArgs,
    staged_args: ServeArgs,
    transition: Option<MenuTransition>,
    remembered_inkling: RememberedInklingPrefs,
    custom_model_paths: Vec<PathBuf>,
    catalog: CatalogSnapshot,
    cached_ram: Option<(RamCacheKey, Option<RamEstimate>)>,
}

pub struct MenubarBridge {
    state: Arc<AppState>,
    cmd_tx: Sender<MenuCommand>,
    catalog_rev: AtomicU64,
    inner: Mutex<MenubarInner>,
}

impl MenubarBridge {
    pub fn new(initial_args: ServeArgs, state: Arc<AppState>, cmd_tx: Sender<MenuCommand>) -> Self {
        let mut remembered = RememberedInklingPrefs::default();
        remembered.record_from(&initial_args);

        let search_dirs = pack_search_dirs(&initial_args.model);
        let catalog = discover_catalog_in(
            &search_dirs,
            std::slice::from_ref(&initial_args.model),
            initial_args.ple_path.as_deref(),
            initial_args.drafter_path.as_deref(),
        );

        Self {
            state,
            cmd_tx,
            catalog_rev: AtomicU64::new(1),
            inner: Mutex::new(MenubarInner {
                live_args: initial_args.clone(),
                staged_args: initial_args,
                transition: None,
                remembered_inkling: remembered,
                custom_model_paths: Vec::new(),
                catalog,
                cached_ram: None,
            }),
        }
    }

    pub fn set_live_args(&self, args: &ServeArgs) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.remembered_inkling.record_from(args);
        g.live_args = args.clone();
    }

    pub fn set_transition(&self, tr: Option<MenuTransition>) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.transition = tr;
    }

    pub fn refresh_catalog(&self) {
        let (model_path, extra, cur_ple, cur_drafter) = {
            let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut extra = vec![g.staged_args.model.clone(), g.live_args.model.clone()];
            extra.extend(g.custom_model_paths.iter().cloned());
            (
                g.staged_args.model.clone(),
                extra,
                g.staged_args.ple_path.clone(),
                g.staged_args.drafter_path.clone(),
            )
        };
        let search_dirs = pack_search_dirs(&model_path);
        let next = discover_catalog_in(
            &search_dirs,
            &extra,
            cur_ple.as_deref(),
            cur_drafter.as_deref(),
        );
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.catalog != next {
            g.catalog = next;
            self.catalog_rev.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn cached_or_compute_ram(g: &mut MenubarInner) -> Option<RamEstimate> {
        let key = RamCacheKey::from_args(&g.staged_args);
        if let Some((ref prev_key, prev_est)) = g.cached_ram
            && *prev_key == key
        {
            return prev_est;
        }
        let est = estimate_ram_exact(&g.staged_args);
        g.cached_ram = Some((key, est));
        est
    }

    fn compute_decode_rate(&self) -> f64 {
        let samples = self.state.history.samples();
        if samples.len() < 2 {
            return 0.0;
        }
        let newest = samples[samples.len() - 1];
        let mut earlier = samples[samples.len() - 2];
        for s in samples[..samples.len() - 1].iter().rev() {
            earlier = *s;
            if newest.t_unix_ms.saturating_sub(s.t_unix_ms) >= 3_000 {
                break;
            }
        }
        let dt_ms = newest.t_unix_ms.saturating_sub(earlier.t_unix_ms);
        let dtok = newest
            .generation_tokens_live
            .saturating_sub(earlier.generation_tokens_live);
        if dt_ms == 0 {
            return 0.0;
        }
        let rate = dtok as f64 / (dt_ms as f64 / 1_000.0);
        if rate.is_finite() && rate >= 0.0 {
            rate
        } else {
            0.0
        }
    }

    /// Produce the complete UI snapshot JSON read by the native AppKit menu bar.
    pub fn snapshot_json(&self) -> Value {
        let serve_state = self.state.state();
        let live_model = self.state.served_id();
        let last_error = self.state.last_error();
        let msnap = self.state.metrics.snapshot();
        let fp_bytes = crate::mem::footprint();
        let cache_sums = self.state.recent.cache_sums();
        let cache_pct = if cache_sums.prompt_tokens > 0 {
            Some(
                ((cache_sums.cached_tokens as f64 / cache_sums.prompt_tokens as f64) * 100.0)
                    .min(100.0),
            )
        } else {
            None
        };
        let decode_tps = self.compute_decode_rate();
        let uptime_s = self.state.uptime().as_secs();

        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let est = Self::cached_or_compute_ram(&mut g);

        let phase_str = match (g.transition, serve_state) {
            (Some(MenuTransition::Pausing), _) => "pausing",
            (Some(MenuTransition::Starting | MenuTransition::Switching), _) => "loading",
            (None, ServeState::Ready) => "ready",
            (None, ServeState::Loading) => "loading",
            (None, ServeState::Stopping) => "stopping",
            (None, ServeState::Paused) => {
                if last_error.is_some() {
                    "error"
                } else {
                    "paused"
                }
            }
        };

        let connect_host = if g.live_args.host.is_unspecified() {
            "127.0.0.1".to_owned()
        } else {
            g.live_args.host.to_string()
        };
        let addr = format!("{connect_host}:{}", g.live_args.port);
        let dashboard_url = format!("http://{addr}/dashboard");

        let budget_live = g.live_args.max_resident_mem_bytes;
        let mem_str = format_memory(fp_bytes, budget_live);
        let rate_str = format!("{decode_tps:.1} tok/s");
        let cache_str = cache_pct.map_or_else(|| "—".to_owned(), |p| format!("{p:.1}%"));
        let up_str = format_uptime(uptime_s);

        let header = match phase_str {
            "ready" => format!("Ferro — Ready · {addr}"),
            "loading" => "Ferro — Loading…".to_owned(),
            "pausing" => "Ferro — Pausing…".to_owned(),
            "stopping" => "Ferro — Stopping…".to_owned(),
            "paused" => "Ferro — Paused".to_owned(),
            _ => "Ferro — Error".to_owned(),
        };

        let tooltip = match phase_str {
            "ready" => format!("Ferro: Ready ({live_model}, {mem_str})"),
            "loading" => format!("Ferro: Loading {}…", g.staged_args.served_id),
            "pausing" => "Ferro: Pausing…".to_owned(),
            "stopping" => "Ferro: Stopping…".to_owned(),
            "paused" => format!("Ferro: Paused ({})", g.staged_args.served_id),
            _ => format!(
                "Ferro: Error — {}",
                last_error.as_deref().unwrap_or("load failed")
            ),
        };

        let mut detail1 = match phase_str {
            "ready" => {
                let mut t = format!(
                    "RAM: {mem_str} · Slots: {}/{} · Ctx: {}",
                    msnap.num_requests_running,
                    msnap.slots,
                    format_context_tokens(msnap.ctx_size)
                );
                if msnap.num_requests_waiting > 0 {
                    t.push_str(&format!(" · Wait: {}", msnap.num_requests_waiting));
                }
                t
            }
            "paused" | "error" => {
                let total_ctx =
                    (g.staged_args.max_concurrent as u64).saturating_mul(g.staged_args.ctx_size);
                let slot_w = if g.staged_args.max_concurrent == 1 {
                    "slot"
                } else {
                    "slots"
                };
                format!(
                    "Launch: {} {slot_w} × {} ctx ({} total)",
                    g.staged_args.max_concurrent,
                    format_context_tokens(g.staged_args.ctx_size),
                    format_context_tokens(total_ctx),
                )
            }
            _ => format!(
                "Loading {} ({} × {})…",
                g.staged_args.served_id,
                g.staged_args.max_concurrent,
                format_context_tokens(g.staged_args.ctx_size)
            ),
        };
        if phase_str == "pausing" {
            detail1 = "Unloading weights to free RAM…".to_owned();
        }

        let detail2 = if phase_str == "ready" {
            Some(format!(
                "Speed: {rate_str} · Cache: {cache_str} · Up {up_str}"
            ))
        } else {
            None
        };

        let model_changed = serve_state == ServeState::Ready
            && canonical_or_raw(&g.staged_args.model) != canonical_or_raw(&g.live_args.model);
        let config_changed = serve_state == ServeState::Ready
            && (model_changed
                || g.staged_args.max_concurrent != g.live_args.max_concurrent
                || g.staged_args.ctx_size != g.live_args.ctx_size
                || g.staged_args.kv_dtype != g.live_args.kv_dtype
                || g.staged_args.no_drafter != g.live_args.no_drafter
                || g.staged_args.drafter_path != g.live_args.drafter_path
                || g.staged_args.ple_mode != g.live_args.ple_mode
                || g.staged_args.ple_path != g.live_args.ple_path
                || g.staged_args.max_resident_mem_bytes != g.live_args.max_resident_mem_bytes);

        let restart_title = if model_changed {
            format!("Reload to Load {}", g.staged_args.served_id)
        } else if config_changed {
            format!(
                "Reload to Apply ({} × {})",
                g.staged_args.max_concurrent,
                format_context_tokens(g.staged_args.ctx_size)
            )
        } else {
            "Reload Model".to_owned()
        };

        let staged_family = boot::pack_kind(&g.staged_args.model)
            .ok()
            .and_then(ModelFamily::from_pack_kind);
        let staged_kv = g.staged_args.kv_dtype.map(|k| k.as_str()).unwrap_or(
            if staged_family == Some(ModelFamily::Qwen4) {
                "q8"
            } else {
                "bf16"
            },
        );

        let staged_model_entry = g.catalog.find_model_by_path(&g.staged_args.model).cloned();
        let (drafter_label, has_any_drafter) = match staged_model_entry.as_ref() {
            Some(m) if m.has_local_drafter => ("built-in".to_owned(), true),
            Some(m) => {
                if let Some(dp) = g.staged_args.drafter_path.as_ref().filter(|p| p.exists()) {
                    let name = dp
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "external".to_owned());
                    (name, true)
                } else if let Some(d) = g.catalog.compatible_drafter(m) {
                    (d.name.clone(), true)
                } else {
                    ("none found".to_owned(), false)
                }
            }
            None => ("auto".to_owned(), true),
        };

        let mut opt_parts = vec![format!("KV {}", staged_kv.to_ascii_uppercase())];
        if staged_family == Some(ModelFamily::Qwen4) {
            opt_parts.push(format!("PLE {}", g.staged_args.ple_mode.as_str()));
        }
        if g.staged_args.no_drafter {
            opt_parts.push("No Drafter".to_owned());
        }
        let options_summary = format!("Options ({})", opt_parts.join(" · "));

        let staged_model_canon = canonical_or_raw(&g.staged_args.model);
        let staged_ple_canon = g.staged_args.ple_path.as_deref().map(canonical_or_raw);

        let models_json: Vec<Value> = g
            .catalog
            .models
            .iter()
            .map(|m| {
                let selected = canonical_or_raw(&m.path) == staged_model_canon;
                let badge = if m.has_vision && m.family == ModelFamily::Qwen4 {
                    format!("{} · VL", format_gib(m.disk_bytes))
                } else {
                    format_gib(m.disk_bytes)
                };
                json!({
                    "id": m.id,
                    "path": m.path.to_string_lossy(),
                    "family": m.family.as_str(),
                    "family_name": m.family.display_name(),
                    "title": format!("{} ({badge})", m.id),
                    "selected": selected,
                })
            })
            .collect();

        let ple_tables_json: Vec<Value> = g
            .catalog
            .ple_tables
            .iter()
            .map(|t| {
                let selected = staged_ple_canon
                    .as_ref()
                    .is_some_and(|cur| *cur == canonical_or_raw(&t.path));
                json!({
                    "name": t.name,
                    "path": t.path.to_string_lossy(),
                    "title": format!("Table: {} ({} · {})", t.name, t.precision_label, format_gib(t.size_bytes)),
                    "selected": selected,
                })
            })
            .collect();

        let default_packs = default_packs_dir()
            .or_else(|| g.staged_args.model.parent().map(Path::to_path_buf))
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        let logs_dir = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".hivengine").join("logs"))
            .filter(|p| p.is_dir())
            .map(|p| p.to_string_lossy().into_owned());

        let est_ram_line = est
            .map(RamEstimate::format_line)
            .unwrap_or_else(|| "Est. RAM: —".to_owned());

        json!({
            "phase": phase_str,
            "busy": g.transition.is_some() || serve_state == ServeState::Stopping,
            "header": header,
            "tooltip": tooltip,
            "loaded_model": live_model,
            "show_loaded_model": matches!(phase_str, "ready" | "loading" | "stopping" | "pausing"),
            "detail1": detail1,
            "detail2": detail2,
            "error": last_error,
            "restart_title": restart_title,
            "can_reload": serve_state == ServeState::Ready && g.transition.is_none(),
            "dashboard_url": dashboard_url,
            "dashboard_reachable": true,
            "logs_dir": logs_dir,
            "default_packs_dir": default_packs,
            "catalog_rev": self.catalog_rev.load(Ordering::Acquire),
            "staged": {
                "model_id": g.staged_args.served_id,
                "model_path": g.staged_args.model.to_string_lossy(),
                "family": staged_family.map(ModelFamily::as_str),
                "slots": g.staged_args.max_concurrent,
                "ctx_size": g.staged_args.ctx_size,
                "ctx_label": format_context_tokens(g.staged_args.ctx_size),
                "ctx_exact": format_decimal(g.staged_args.ctx_size),
                "max_resident_mem_gb": g.staged_args.max_resident_mem_gib(),
                "kv_dtype": staged_kv,
                "ple_mode": g.staged_args.ple_mode.as_str(),
                "ple_path": g.staged_args.ple_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "needs_external_ple": staged_model_entry.as_ref().is_some_and(|m| m.needs_external_ple),
                "no_drafter": g.staged_args.no_drafter,
                "drafter_label": drafter_label,
                "has_any_drafter": has_any_drafter,
                "options_summary": options_summary,
                "est_ram_line": est_ram_line,
                "exceeds_budget": est.is_some_and(RamEstimate::exceeds_budget),
            },
            "models": models_json,
            "ple_tables": ple_tables_json,
        })
    }

    /// Dispatch a JSON action coming from the native AppKit menu bar UI.
    pub fn handle_action_json(&self, raw_json: &str) -> Value {
        let Ok(req) = serde_json::from_str::<Value>(raw_json) else {
            return json!({"ok": false, "error": "invalid action payload"});
        };
        let Some(action) = req.get("action").and_then(Value::as_str) else {
            return json!({"ok": false, "error": "missing action"});
        };

        match action {
            "refresh_catalog" => {
                self.refresh_catalog();
                json!({"ok": true})
            }
            "pause" => {
                {
                    let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if g.transition.is_some() {
                        return json!({"ok": false, "error": "transition in progress"});
                    }
                    g.transition = Some(MenuTransition::Pausing);
                }
                let _ = self.cmd_tx.send(MenuCommand::Pause);
                json!({"ok": true})
            }
            "resume" | "restart" => {
                let target_args = {
                    let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if g.transition.is_some() {
                        return json!({"ok": false, "error": "transition in progress"});
                    }
                    g.transition = Some(MenuTransition::Starting);
                    g.staged_args.clone()
                };
                let _ = self.cmd_tx.send(MenuCommand::Load(Box::new(target_args)));
                json!({"ok": true})
            }
            "quit" => {
                {
                    let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    g.transition = Some(MenuTransition::Pausing);
                }
                let _ = self.cmd_tx.send(MenuCommand::Quit);
                json!({"ok": true})
            }
            "set_slots" => {
                let Some(slots) = req.get("slots").and_then(Value::as_u64) else {
                    return json!({"ok": false, "error": "invalid slots"});
                };
                if !(crate::cli::MIN_MAX_CONCURRENT as u64..=crate::cli::MAX_MAX_CONCURRENT as u64)
                    .contains(&slots)
                {
                    return json!({"ok": false, "error": "slots out of range"});
                }
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                g.staged_args.max_concurrent = slots as usize;
                g.cached_ram = None;
                json!({"ok": true})
            }
            "set_ctx" => {
                let Some(ctx) = req.get("ctx_size").and_then(Value::as_u64) else {
                    return json!({"ok": false, "error": "invalid ctx_size"});
                };
                if !(crate::cli::MIN_CTX_SIZE..=crate::cli::MAX_CTX_SIZE).contains(&ctx) {
                    return json!({"ok": false, "error": "ctx_size out of range"});
                }
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                g.staged_args.ctx_size = ctx;
                g.cached_ram = None;
                json!({"ok": true})
            }
            "set_kv_dtype" => {
                let Some(kv_str) = req.get("kv_dtype").and_then(Value::as_str) else {
                    return json!({"ok": false, "error": "missing kv_dtype"});
                };
                let Some(kv) = KvDtype::from_flag(kv_str) else {
                    return json!({"ok": false, "error": "invalid kv_dtype"});
                };
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                g.staged_args.kv_dtype = Some(kv);
                g.cached_ram = None;
                json!({"ok": true})
            }
            "set_ple_mode" => {
                let Some(mode_str) = req.get("ple_mode").and_then(Value::as_str) else {
                    return json!({"ok": false, "error": "missing ple_mode"});
                };
                let Some(mode) = PleMode::from_flag(mode_str) else {
                    return json!({"ok": false, "error": "invalid ple_mode"});
                };
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                g.staged_args.ple_mode = mode;
                g.cached_ram = None;
                json!({"ok": true})
            }
            "set_ple_path" => {
                let path = req
                    .get("path")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from);
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                g.staged_args.ple_path = path;
                g.cached_ram = None;
                self.catalog_rev.fetch_add(1, Ordering::AcqRel);
                json!({"ok": true})
            }
            "toggle_drafter" => {
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                let next_no_drafter = !g.staged_args.no_drafter;
                g.staged_args.no_drafter = next_no_drafter;
                if !next_no_drafter
                    && g.staged_args.drafter_path.is_none()
                    && let Some(m) = g.catalog.find_model_by_path(&g.staged_args.model).cloned()
                    && m.family == ModelFamily::Qwen4
                    && !m.has_local_drafter
                    && let Some(d) = g.catalog.compatible_drafter(&m)
                {
                    g.staged_args.drafter_path = Some(d.path.clone());
                }
                g.cached_ram = None;
                json!({"ok": true})
            }
            "inspect_model_folder" => {
                let Some(path_str) = req.get("path").and_then(Value::as_str) else {
                    return json!({"ok": false, "error": "missing path"});
                };
                let path = PathBuf::from(path_str);
                match inspect_model(&path) {
                    Ok(m) => {
                        {
                            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                            let canon = canonical_or_raw(&path);
                            if !g
                                .custom_model_paths
                                .iter()
                                .any(|p| canonical_or_raw(p) == canon)
                            {
                                g.custom_model_paths.push(path);
                            }
                        }
                        self.refresh_catalog();
                        json!({"ok": true, "model_id": m.id, "path": m.path.to_string_lossy()})
                    }
                    Err(e) => json!({"ok": false, "error": e}),
                }
            }
            "select_model" => self.handle_select_model(&req),
            "estimate_ram" => self.handle_estimate_ram(&req),
            "configure_launch" => self.handle_configure_launch(&req),
            _ => json!({"ok": false, "error": format!("unknown action: {action}")}),
        }
    }

    fn handle_select_model(&self, req: &Value) -> Value {
        let Some(path_str) = req.get("path").and_then(Value::as_str) else {
            return json!({"ok": false, "error": "missing model path"});
        };
        let stage_only = req
            .get("stage_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let force = req.get("force").and_then(Value::as_bool).unwrap_or(false);
        let explicit_ple = req
            .get("ple_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let path = PathBuf::from(path_str);
        let model = match inspect_model(&path) {
            Ok(m) => m,
            Err(e) => return json!({"ok": false, "error": e}),
        };

        let (planned, live_same) = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if g.transition.is_some() {
                return json!({"ok": false, "error": "transition in progress"});
            }
            let staged_snapshot = g.staged_args.clone();
            g.remembered_inkling.record_from(&staged_snapshot);
            let planned = match plan_model_switch(
                &g.staged_args,
                &model,
                &g.catalog,
                &g.remembered_inkling,
                explicit_ple.as_deref(),
            ) {
                Ok(p) => p,
                Err(ModelSwitchError::MissingExternalPle(id)) => {
                    return json!({
                        "ok": false,
                        "needs_ple_file": id,
                        "error": format!("{id} requires an external PLE table (e.g. ple_ngram_bf16.safetensors).")
                    });
                }
                Err(ModelSwitchError::InvalidModel(msg)) => {
                    return json!({"ok": false, "error": msg});
                }
            };
            let live_same = self.state.state() == ServeState::Ready
                && canonical_or_raw(&g.live_args.model) == canonical_or_raw(&planned.model);
            (planned, live_same)
        };

        let est = estimate_ram_exact(&planned);
        if !stage_only
            && !force
            && let Some(e) = est
            && e.exceeds_budget()
            && let Some(budget) = e.budget_bytes
        {
            return json!({
                "ok": false,
                "needs_confirm_budget": {
                    "model_id": planned.served_id,
                    "model_path": planned.model.to_string_lossy(),
                    "ple_path": planned.ple_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                    "est_gib": format_gib(e.total_bytes),
                    "budget_gib": format_gib(budget),
                    "slots": planned.max_concurrent,
                    "ctx_label": format_context_tokens(planned.ctx_size),
                    "max_resident_mem_gb": planned.max_resident_mem_gib(),
                }
            });
        }

        let should_load = !stage_only && (!live_same || self.state.state() != ServeState::Ready);
        {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.staged_args = planned.clone();
            g.cached_ram = Some((RamCacheKey::from_args(&planned), est));
            if should_load {
                g.transition = Some(MenuTransition::Switching);
            }
            self.catalog_rev.fetch_add(1, Ordering::AcqRel);
        }

        if should_load {
            let _ = self.cmd_tx.send(MenuCommand::Load(Box::new(planned)));
        }
        json!({"ok": true, "loaded": should_load})
    }

    fn handle_estimate_ram(&self, req: &Value) -> Value {
        let Some(slots_raw) = req.get("slots_str").and_then(Value::as_str) else {
            return json!({"line": "Est. RAM: —", "exceeds_budget": false});
        };
        let Some(ctx_raw) = req.get("ctx_str").and_then(Value::as_str) else {
            return json!({"line": "Est. RAM: —", "exceeds_budget": false});
        };
        let mem_raw = req.get("mem_str").and_then(Value::as_str).unwrap_or("");

        let slots: usize = match slots_raw.trim().parse::<usize>() {
            Ok(v)
                if (crate::cli::MIN_MAX_CONCURRENT..=crate::cli::MAX_MAX_CONCURRENT)
                    .contains(&v) =>
            {
                v
            }
            _ => {
                return json!({
                    "line": "Est. RAM: enter valid slots (1–64) and context (1–1M)",
                    "exceeds_budget": false
                });
            }
        };
        let Some(ctx_size) = parse_context_tokens(ctx_raw) else {
            return json!({
                "line": "Est. RAM: enter valid slots (1–64) and context (1–1M)",
                "exceeds_budget": false
            });
        };
        let budget_bytes = if mem_raw.trim().is_empty() {
            None
        } else if let Some(gb) = parse_resident_mem_gb(mem_raw) {
            Some(gb * GIB)
        } else {
            return json!({
                "line": "Est. RAM: enter valid max RAM (1–4096GB) or leave blank",
                "exceeds_budget": false
            });
        };

        let preview = match self.build_dialog_args(req, slots, ctx_size, budget_bytes) {
            Ok(a) => a,
            Err(_) => return json!({"line": "Est. RAM: —", "exceeds_budget": false}),
        };

        match estimate_ram_exact(&preview) {
            Some(est) => json!({
                "line": est.format_line(),
                "exceeds_budget": est.exceeds_budget(),
            }),
            None => json!({"line": "Est. RAM: —", "exceeds_budget": false}),
        }
    }

    fn handle_configure_launch(&self, req: &Value) -> Value {
        let slots_raw = req.get("slots_str").and_then(Value::as_str).unwrap_or("");
        let ctx_raw = req.get("ctx_str").and_then(Value::as_str).unwrap_or("");
        let mem_raw = req.get("mem_str").and_then(Value::as_str).unwrap_or("");
        let mode = req.get("mode").and_then(Value::as_str).unwrap_or("save");

        let slots: usize = match slots_raw.trim().parse::<usize>() {
            Ok(v)
                if (crate::cli::MIN_MAX_CONCURRENT..=crate::cli::MAX_MAX_CONCURRENT)
                    .contains(&v) =>
            {
                v
            }
            _ => {
                return json!({
                    "ok": false,
                    "error": "Slots must be an integer between 1 and 64."
                });
            }
        };
        let Some(ctx_size) = parse_context_tokens(ctx_raw) else {
            return json!({
                "ok": false,
                "error": "Context per slot must be between 1 and 1M (1,048,576) tokens, e.g. 128K, 256K, 1M."
            });
        };
        let budget_bytes = if mem_raw.trim().is_empty() {
            None
        } else if let Some(gb) = parse_resident_mem_gb(mem_raw) {
            Some(gb * GIB)
        } else {
            return json!({
                "ok": false,
                "error": "Max RAM budget must be between 1 and 4096 GB (e.g. 72GB), or blank for unlimited."
            });
        };

        let next_args = match self.build_dialog_args(req, slots, ctx_size, budget_bytes) {
            Ok(a) => a,
            Err(e) => return json!({"ok": false, "error": e}),
        };

        let trigger_load = matches!(mode, "start" | "restart");
        {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if trigger_load && g.transition.is_some() {
                return json!({"ok": false, "error": "transition in progress"});
            }
            g.staged_args = next_args.clone();
            g.cached_ram = None;
            if trigger_load {
                g.transition = Some(MenuTransition::Starting);
            }
            self.catalog_rev.fetch_add(1, Ordering::AcqRel);
        }

        if trigger_load {
            let _ = self.cmd_tx.send(MenuCommand::Load(Box::new(next_args)));
        }
        json!({"ok": true})
    }

    fn build_dialog_args(
        &self,
        req: &Value,
        slots: usize,
        ctx_size: u64,
        budget_bytes: Option<u64>,
    ) -> Result<ServeArgs, String> {
        let pending_model = req
            .get("model_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let explicit_ple = req
            .get("ple_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let mut base = {
            let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref mp) = pending_model {
                let m = inspect_model(mp)?;
                plan_model_switch(
                    &g.staged_args,
                    &m,
                    &g.catalog,
                    &g.remembered_inkling,
                    explicit_ple.as_deref(),
                )
                .map_err(|e| e.to_string())?
            } else {
                g.staged_args.clone()
            }
        };
        base.max_concurrent = slots;
        base.ctx_size = ctx_size;
        base.max_resident_mem_bytes = budget_bytes;
        Ok(base)
    }
}

// ---------------------------------------------------------------------------
// macOS AppKit FFI bridge (`macos/ferro_menubar.m`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::sync::Arc;

    use super::MenubarBridge;

    type SnapshotFn = extern "C" fn(*mut c_void) -> *mut c_char;
    type ActionFn = extern "C" fn(*mut c_void, *const c_char) -> *mut c_char;
    type FreeStrFn = extern "C" fn(*mut c_char);

    unsafe extern "C" {
        fn ferro_menubar_has_gui_session() -> bool;
        fn ferro_menubar_run(
            ctx: *mut c_void,
            snapshot_fn: SnapshotFn,
            action_fn: ActionFn,
            free_str_fn: FreeStrFn,
        );
        fn ferro_menubar_notify();
        fn ferro_menubar_stop();
    }

    extern "C" fn snapshot_trampoline(ctx: *mut c_void) -> *mut c_char {
        if ctx.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: `ctx` is an `Arc<MenubarBridge>` pointer kept alive for the entire duration of `ferro_menubar_run`.
        let bridge = unsafe { &*(ctx as *const MenubarBridge) };
        let text = bridge.snapshot_json().to_string();
        CString::new(text)
            .map(CString::into_raw)
            .unwrap_or(std::ptr::null_mut())
    }

    extern "C" fn action_trampoline(ctx: *mut c_void, raw_json: *const c_char) -> *mut c_char {
        if ctx.is_null() || raw_json.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: `ctx` is live for the duration of `ferro_menubar_run`; `raw_json` is a valid C string from ObjC.
        let bridge = unsafe { &*(ctx as *const MenubarBridge) };
        let input = unsafe { CStr::from_ptr(raw_json) }.to_string_lossy();
        let reply = bridge.handle_action_json(&input).to_string();
        CString::new(reply)
            .map(CString::into_raw)
            .unwrap_or(std::ptr::null_mut())
    }

    extern "C" fn free_str_trampoline(ptr: *mut c_char) {
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated by `CString::into_raw` in `snapshot_trampoline` or `action_trampoline`.
            unsafe {
                drop(CString::from_raw(ptr));
            }
        }
    }

    pub fn has_gui_session() -> bool {
        // SAFETY: Pure CoreGraphics session check, thread-safe, no arguments.
        unsafe { ferro_menubar_has_gui_session() }
    }

    /// Block the main thread running macOS AppKit's menu bar event loop until [`stop_event_loop`] is called.
    pub fn run_event_loop(bridge: Arc<MenubarBridge>) {
        let ptr = Arc::as_ptr(&bridge) as *mut c_void;
        // SAFETY: `bridge` stays alive on this stack frame for the entire blocking call to `ferro_menubar_run`.
        unsafe {
            ferro_menubar_run(
                ptr,
                snapshot_trampoline,
                action_trampoline,
                free_str_trampoline,
            );
        }
        drop(bridge);
    }

    pub fn notify() {
        // SAFETY: Dispatches safely to the AppKit main queue; no-op if menu bar is not active.
        unsafe {
            ferro_menubar_notify();
        }
    }

    pub fn stop_event_loop() {
        // SAFETY: Dispatches safely to the AppKit main queue; no-op if menu bar is not active.
        unsafe {
            ferro_menubar_stop();
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    use std::sync::Arc;

    use super::MenubarBridge;

    pub fn has_gui_session() -> bool {
        false
    }

    pub fn run_event_loop(_bridge: Arc<MenubarBridge>) {}

    pub fn notify() {}

    pub fn stop_event_loop() {}
}

pub use platform::{has_gui_session, notify, run_event_loop, stop_event_loop};
