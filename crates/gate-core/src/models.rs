use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::GateError;

pub const DEFAULT_TEXT_MODEL_URL: &str =
    "https://huggingface.co/weavetab/gate-2/resolve/main/text/model_i8.onnx";
pub const DEFAULT_TEXT_TOK_URL: &str =
    "https://huggingface.co/weavetab/gate-2/resolve/main/text/tokenizer.json";

pub const DEFAULT_VISION_MODEL_URL: &str =
    "https://huggingface.co/weavetab/gate-2/resolve/main/vision/model_i8.onnx";
pub const DEFAULT_VISION_TOK_URL: &str =
    "https://huggingface.co/weavetab/gate-2/resolve/main/vision/tokenizer.json";

pub(crate) fn cache_dir(override_dir: Option<&Path>) -> PathBuf {
    if let Some(p) = override_dir {
        return p.to_path_buf();
    }
    if let Ok(env_dir) = std::env::var("WEAVETAB_GATE_CACHE") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("weavetab-gate")
}

pub(crate) fn ensure_file(dir: &Path, rel: &str, url: &str) -> Result<PathBuf, GateError> {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        let local = if let Some(rest) = url.strip_prefix("file://") {
            #[cfg(windows)]
            let rest = if rest.starts_with('/') && rest.as_bytes().get(2) == Some(&b':') {
                &rest[1..]
            } else {
                rest
            };
            PathBuf::from(rest)
        } else {
            PathBuf::from(url)
        };
        if local.exists() && local.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            return Ok(local);
        }
        return Err(GateError::ModelDownload(format!(
            "missing local file: {}",
            local.display()
        )));
    }

    let dest = dir.join(rel);
    if dest.exists() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
        return Ok(dest);
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp = dest.with_extension("part");
    let res = ureq::get(url)
        .set("User-Agent", "weavetab-gate/2.0")
        .call()
        .map_err(|e| GateError::ModelDownload(format!("{url}: {e}")))?;

    let mut reader = res.into_reader();
    let mut file = fs::File::create(&tmp)?;
    io::copy(&mut reader, &mut file)?;
    drop(file);
    fs::rename(&tmp, &dest)?;
    Ok(dest)
}
