//! Security primitives shared by the binary and library crates.
//!
//! - `resolve_confined_path`: rejects path traversal, absolute paths outside the
//!   base directory and symlinks that escape it (fail-closed).
//! - `validate_s3_endpoint`: anti-SSRF allowlist for S3/MinIO endpoints.

use anyhow::{Result, anyhow};
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

/// Resolve `requested` against `base_dir`, refusing every escape vector.
///
/// Rules (fail-closed):
/// - empty paths are rejected;
/// - any `..` path component is rejected up front;
/// - the resolved path (with symlinks canonicalized) must live under the
///   canonicalized `base_dir`;
/// - absolute paths are only accepted when they are already inside `base_dir`.
pub fn resolve_confined_path(base_dir: &Path, requested: &str) -> Result<PathBuf> {
    if requested.trim().is_empty() {
        return Err(anyhow!("Empty path rejected"));
    }

    let requested_path = Path::new(requested);
    for component in requested_path.components() {
        if matches!(component, Component::ParentDir) {
            return Err(anyhow!(
                "Path traversal ('..') rejected: {}",
                requested
            ));
        }
    }

    let canonical_base = base_dir.canonicalize().map_err(|e| {
        anyhow!(
            "Cannot canonicalize base dir {}: {}",
            base_dir.display(),
            e
        )
    })?;

    let candidate = if requested_path.is_absolute() {
        requested_path.to_path_buf()
    } else {
        canonical_base.join(requested_path)
    };

    let resolved = resolve_existing_prefix(&candidate)?;

    if !resolved.starts_with(&canonical_base) {
        return Err(anyhow!(
            "Path escapes base dir {}: {}",
            base_dir.display(),
            requested
        ));
    }

    Ok(resolved)
}

/// Canonicalize the deepest existing ancestor of `path` and re-append the
/// not-yet-existing tail, so symlinks in the existing part cannot escape.
fn resolve_existing_prefix(path: &Path) -> Result<PathBuf> {
    let mut tail: Vec<OsString> = Vec::new();
    let mut current = path.to_path_buf();

    loop {
        match current.canonicalize() {
            Ok(canonical) => {
                let mut out = canonical;
                for part in tail.iter().rev() {
                    out.push(part);
                }
                return Ok(out);
            }
            Err(_) => match (current.file_name(), current.parent()) {
                (Some(name), Some(parent)) => {
                    tail.push(name.to_os_string());
                    current = parent.to_path_buf();
                }
                _ => {
                    return Err(anyhow!("Cannot resolve path: {}", path.display()));
                }
            },
        }
    }
}

/// Anti-SSRF allowlist for S3-compatible endpoints.
///
/// Only http/https schemes are accepted, link-local metadata addresses are
/// always rejected, and the host must be either the configured `MINIO_ENDPOINT`
/// or an endpoint explicitly listed in `BGUST_ALLOWED_S3_ENDPOINTS`
/// (comma-separated).
pub fn validate_s3_endpoint(endpoint: &str) -> Result<()> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("Empty S3 endpoint rejected"));
    }

    let lower = trimmed.to_ascii_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return Err(anyhow!(
            "S3 endpoint scheme must be http/https: {}",
            trimmed
        ));
    }

    if lower.contains("169.254.169.254") {
        return Err(anyhow!(
            "Link-local metadata address rejected: {}",
            trimmed
        ));
    }

    let mut allowed: Vec<String> =
        vec![bgust_common::config::minio_endpoint().to_string()];
    if let Ok(extra) = std::env::var("BGUST_ALLOWED_S3_ENDPOINTS") {
        allowed.extend(
            extra
                .split(',')
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty()),
        );
    }

    let normalize = |value: &str| value.trim().trim_end_matches('/').to_ascii_lowercase();
    let target = normalize(trimmed);

    for candidate in &allowed {
        let candidate = normalize(candidate);
        if target == candidate || target.starts_with(&format!("{}/", candidate)) {
            return Ok(());
        }
    }

    Err(anyhow!(
        "S3 endpoint not present in allowlist (MINIO_ENDPOINT / BGUST_ALLOWED_S3_ENDPOINTS): {}",
        trimmed
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_base() -> PathBuf {
        let base = std::env::temp_dir().join("bgust_security_test_base");
        std::fs::create_dir_all(&base).expect("create test base dir");
        base.canonicalize().expect("canonicalize test base dir")
    }

    #[test]
    fn resolve_confined_path_rejects_traversal() {
        let base = test_base();
        assert!(resolve_confined_path(&base, "../../etc/passwd").is_err());
    }

    #[test]
    fn resolve_confined_path_rejects_foreign_absolute_path() {
        let base = test_base();
        assert!(resolve_confined_path(&base, "/etc/shadow").is_err());
    }

    #[test]
    fn resolve_confined_path_accepts_relative_child() {
        let base = test_base();
        let resolved = resolve_confined_path(&base, "models/model.safetensors")
            .expect("relative child must be accepted");
        assert!(resolved.starts_with(&base));
    }

    #[test]
    fn weights_endpoint_allowlist_rejects_metadata_service() {
        assert!(validate_s3_endpoint("http://169.254.169.254/latest/meta-data/").is_err());
    }

    #[test]
    fn weights_endpoint_allowlist_rejects_non_http_schemes() {
        assert!(validate_s3_endpoint("ftp://evil.example.com/").is_err());
        assert!(validate_s3_endpoint("file:///etc/passwd").is_err());
    }

    #[test]
    fn weights_endpoint_allowlist_accepts_configured_minio() {
        let minio = bgust_common::config::minio_endpoint().to_string();
        assert!(validate_s3_endpoint(&minio).is_ok());
    }
}
