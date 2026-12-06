//! Clean-room EXLR8 v2/v4 directory & metadata detector.

use std::path::Path;

use safetensors_mmap::Shard;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Exlr8FormatError {
    #[error("io error at {0}: {1}")]
    Io(String, #[source] std::io::Error),
    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors_mmap::FormatError),
    #[error("invalid exlr8 release layout: {0}")]
    Invalid(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exlr8ReleaseInfo {
    pub format: String,
    pub num_layers: usize,
    pub index_files: Vec<String>,
    pub trellis_files: Vec<String>,
    pub total_bytes: u64,
}

/// Returns `true` if `dir` uses the EXLR8 release directory layout (`experts/exlr8-layer-*.index.safetensors`).
pub fn is_exlr8_dir(dir: &Path) -> bool {
    let exp_dir = dir.join("experts");
    if !exp_dir.is_dir() {
        return false;
    }
    let Ok(rd) = std::fs::read_dir(&exp_dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        if name.starts_with("exlr8-layer-") && name.ends_with(".index.safetensors") {
            return true;
        }
    }
    false
}

/// Reads and inventories an EXLR8 v2/v4 directory without loading weight data into RAM.
pub fn inspect_exlr8_dir(dir: &Path) -> Result<Exlr8ReleaseInfo, Exlr8FormatError> {
    if !is_exlr8_dir(dir) {
        return Err(Exlr8FormatError::Invalid(format!(
            "{} is not an exlr8 directory",
            dir.display()
        )));
    }
    let exp_dir = dir.join("experts");
    let mut index_files = Vec::new();
    let mut trellis_files = Vec::new();
    let mut total_bytes = 0u64;
    let mut detected_format: Option<String> = None;

    for sub in ["dense", "experts"] {
        let p = dir.join(sub);
        if !p.is_dir() {
            continue;
        }
        let mut names = Vec::new();
        for ent in
            std::fs::read_dir(&p).map_err(|e| Exlr8FormatError::Io(p.display().to_string(), e))?
        {
            let ent = ent.map_err(|e| Exlr8FormatError::Io(p.display().to_string(), e))?;
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.ends_with(".safetensors") {
                names.push((name, ent.path()));
            }
        }
        names.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, path) in names {
            let shard = Shard::open(&path)?;
            total_bytes += shard.file_len();
            if detected_format.is_none()
                && let Some(fmt) = shard.metadata().get("format")
                && (fmt == "exlr8-v2" || fmt == "exlr8-v4")
            {
                detected_format = Some(fmt.clone());
            }
            if sub == "experts" {
                if name.ends_with(".index.safetensors") {
                    index_files.push(name);
                } else {
                    trellis_files.push(name);
                }
            }
        }
    }

    let format = detected_format.ok_or_else(|| {
        Exlr8FormatError::Invalid(format!(
            "no exlr8-v2 or exlr8-v4 format metadata found under {}",
            exp_dir.display()
        ))
    })?;

    Ok(Exlr8ReleaseInfo {
        format,
        num_layers: index_files.len(),
        index_files,
        trellis_files,
        total_bytes,
    })
}
