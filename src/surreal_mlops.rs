//! Native SurrealDB MLOps tracker for the MOHAWK distill pipeline.
//!
//! Persists run lineage to `mlops_runs`, per-metric rows to `mlops_metrics` and
//! challenger model versions to `mlops_model_versions` through the SurrealDB
//! HTTP `/sql` endpoint using `reqwest` (Basic Auth + `surreal-ns` / `surreal-db`
//! headers), so no SDK beyond `reqwest` is required and every payload builder
//! stays testable offline.
//!
//! Connection settings come from the environment: `SURREALDB_USER` /
//! `SURREALDB_PASS` (default `root` / `root`), `SURREALDB_NS` (default `bgust`)
//! and `SURREALDB_DB` (default `ecosystem`). Every call carries a hard 15s
//! timeout and the endpoint is restricted to `http`/`https` without the
//! link-local metadata range `169.254.0.0/16`.

use anyhow::{anyhow, bail, Result};
use reqwest::{Client, Url};
use std::time::Duration;
use uuid::Uuid;

/// Hard timeout for every SurrealDB HTTP call.
const SURREAL_REQUEST_TIMEOUT_SECS: u64 = 15;

const DEFAULT_SURREAL_USER: &str = "root";
const DEFAULT_SURREAL_PASS: &str = "root";
const DEFAULT_SURREAL_NS: &str = "bgust";
const DEFAULT_SURREAL_DB: &str = "ecosystem";

/// Fixed alias recorded for every tracked model version.
pub const CHALLENGER_ALIAS: &str = "challenger";

/// Validate a SurrealDB endpoint URL: only `http`/`https` schemes are allowed
/// and the link-local metadata range `169.254.0.0/16` (e.g. the cloud
/// `169.254.169.254` metadata endpoint) is rejected. Returns the normalized
/// base URL without a trailing slash.
pub fn validate_endpoint(url: &str) -> Result<String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        bail!("SurrealDB URL must not be empty");
    }
    let parsed = Url::parse(trimmed)
        .map_err(|e| anyhow!("invalid SurrealDB URL {trimmed:?}: {e}"))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => bail!("SurrealDB URL {trimmed:?} has disallowed scheme {other:?} (only http/https)"),
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow!("SurrealDB URL {trimmed:?} has no host"))?
        .to_ascii_lowercase();
    if host == "169.254.169.254" || host.starts_with("169.254.") {
        bail!("SurrealDB URL {trimmed:?} targets the link-local metadata range 169.254.0.0/16");
    }
    Ok(trimmed.trim_end_matches('/').to_string())
}

/// SHA-256 (FIPS 180-4) of `data`, lowercase hex, implemented in pure `std`
/// so no extra crate is needed for corpus fingerprinting.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let msg_len_bits = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&msg_len_bits.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().enumerate().take(16) {
            *word = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{:08x}", word));
    }
    out
}

/// Resolve the git SHA recorded for a run; falls back to `"unknown"`.
pub fn resolve_git_sha(explicit: Option<&str>) -> String {
    match explicit.map(str::trim) {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => "unknown".to_string(),
    }
}

/// Resolve the git SHA from `GIT_SHA` (then `GITHUB_SHA`) for run lineage.
pub fn git_sha_from_env() -> String {
    let candidate = std::env::var("GIT_SHA")
        .ok()
        .or_else(|| std::env::var("GITHUB_SHA").ok());
    resolve_git_sha(candidate.as_deref())
}

fn now_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Serialize a string as a double-quoted SurrealQL literal (JSON escaping is
/// valid SurrealQL).
fn sql_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string())
}

/// Serialize an optional string; `None` becomes `null`.
fn opt_sql_string(value: &Option<String>) -> String {
    match value {
        Some(v) => sql_string(v),
        None => "null".to_string(),
    }
}

/// Serialize an `f64`; non-finite values become `null`.
fn sql_number(value: f64) -> String {
    if value.is_finite() {
        serde_json::to_string(&value).unwrap_or_else(|_| "0".to_string())
    } else {
        "null".to_string()
    }
}

/// Build a `{ "key": value, ... }` object literal from pre-serialized values.
fn sql_object(fields: &[(&str, String)]) -> String {
    if fields.is_empty() {
        return "{}".to_string();
    }
    let inner: Vec<String> = fields
        .iter()
        .map(|(k, v)| format!("{}: {}", sql_string(k), v))
        .collect();
    format!("{{ {} }}", inner.join(", "))
}

/// Run record persisted to `mlops_runs`.
pub struct MlopsRunRecord {
    pub run_id: String,
    pub experiment: String,
    pub pipeline: String,
    pub teacher_dir: String,
    pub bssm_local_path: String,
    pub minio_uri: Option<String>,
    pub quant: String,
    pub git_sha: String,
    pub corpus_sha256: String,
    pub params: Vec<(String, String)>,
    pub summary_metrics: Vec<(String, f64)>,
    pub created_at: i64,
}

impl MlopsRunRecord {
    /// `CREATE mlops_runs CONTENT { ... };` payload (non-finite metrics omitted).
    pub fn to_sql(&self) -> String {
        let params_fields: Vec<(&str, String)> = self
            .params
            .iter()
            .map(|(k, v)| (k.as_str(), sql_string(v)))
            .collect();
        let metrics_fields: Vec<(&str, String)> = self
            .summary_metrics
            .iter()
            .filter(|(_, v)| v.is_finite())
            .map(|(k, v)| (k.as_str(), sql_number(*v)))
            .collect();
        let fields: Vec<(&str, String)> = vec![
            ("run_id", sql_string(&self.run_id)),
            ("experiment", sql_string(&self.experiment)),
            ("pipeline", sql_string(&self.pipeline)),
            ("teacher_dir", sql_string(&self.teacher_dir)),
            ("bssm_local_path", sql_string(&self.bssm_local_path)),
            ("minio_uri", opt_sql_string(&self.minio_uri)),
            ("quant", sql_string(&self.quant)),
            ("git_sha", sql_string(&self.git_sha)),
            ("corpus_sha256", sql_string(&self.corpus_sha256)),
            ("params", sql_object(params_fields.as_slice())),
            ("summary_metrics", sql_object(&metrics_fields)),
            ("created_at", self.created_at.to_string()),
        ];
        format!("CREATE mlops_runs CONTENT {};", sql_object(&fields))
    }
}

/// Model version record persisted to `mlops_model_versions`.
pub struct ModelVersionRecord {
    pub model_name: String,
    pub run_id: String,
    pub alias: String,
    pub artifact_path: String,
    pub minio_uri: Option<String>,
    pub output_bytes: u64,
    pub quant: String,
    pub created_at: i64,
}

impl ModelVersionRecord {
    /// `CREATE mlops_model_versions CONTENT { ... };` payload.
    pub fn to_sql(&self) -> String {
        let fields: Vec<(&str, String)> = vec![
            ("model_name", sql_string(&self.model_name)),
            ("run_id", sql_string(&self.run_id)),
            ("alias", sql_string(&self.alias)),
            ("artifact_path", sql_string(&self.artifact_path)),
            ("minio_uri", opt_sql_string(&self.minio_uri)),
            ("output_bytes", self.output_bytes.to_string()),
            ("quant", sql_string(&self.quant)),
            ("created_at", self.created_at.to_string()),
        ];
        format!("CREATE mlops_model_versions CONTENT {};", sql_object(&fields))
    }
}

/// `CREATE mlops_metrics CONTENT { ... };` payload for a single metric row.
pub fn build_metric_sql(run_id: &str, metric: &str, step: i64, value: f64) -> String {
    let fields: Vec<(&str, String)> = vec![
        ("run_id", sql_string(run_id)),
        ("metric", sql_string(metric)),
        ("step", step.to_string()),
        ("value", sql_number(value)),
    ];
    format!("CREATE mlops_metrics CONTENT {};", sql_object(&fields))
}

/// One `mlops_metrics` statement per finite metric; empty string when there is
/// nothing to persist.
fn metrics_sql(run_id: &str, metrics: &[(String, f64)], step: i64) -> String {
    let mut sql = String::new();
    for (metric, value) in metrics {
        if value.is_finite() {
            if !sql.is_empty() {
                sql.push('\n');
            }
            sql.push_str(&build_metric_sql(run_id, metric, step, *value));
        }
    }
    sql
}

/// Distillation run input assembled by the `bgust-distill` CLI.
pub struct DistillRunInput {
    pub experiment: String,
    pub pipeline: String,
    pub teacher_dir: String,
    pub bssm_local_path: String,
    pub minio_uri: Option<String>,
    pub quant: String,
    pub git_sha: String,
    pub corpus_sha256: String,
    pub params: Vec<(String, String)>,
    pub summary_metrics: Vec<(String, f64)>,
    pub metric_step: i64,
    pub model_name: String,
    pub artifact_path: String,
    pub output_bytes: u64,
}

/// SurrealDB MLOps tracker speaking to `{url}/sql` over HTTP.
pub struct SurrealMlopsClient {
    client: Client,
    base_url: String,
    user: String,
    pass: String,
    ns: String,
    db: String,
}

impl SurrealMlopsClient {
    /// Build a tracker from a validated endpoint plus explicit credentials.
    pub fn with_auth(url: &str, user: &str, pass: &str, ns: &str, db: &str) -> Result<Self> {
        let base_url = validate_endpoint(url)?;
        let client = Client::builder()
            .timeout(Duration::from_secs(SURREAL_REQUEST_TIMEOUT_SECS))
            .build()?;
        Ok(Self {
            client,
            base_url,
            user: user.to_string(),
            pass: pass.to_string(),
            ns: ns.to_string(),
            db: db.to_string(),
        })
    }

    /// Build a tracker from a validated endpoint and the `SURREALDB_*` env
    /// defaults (`root`/`root`, `bgust`, `ecosystem`).
    pub fn new(url: &str) -> Result<Self> {
        let user = std::env::var("SURREALDB_USER").unwrap_or_else(|_| DEFAULT_SURREAL_USER.to_string());
        let pass = std::env::var("SURREALDB_PASS").unwrap_or_else(|_| DEFAULT_SURREAL_PASS.to_string());
        let ns = std::env::var("SURREALDB_NS").unwrap_or_else(|_| DEFAULT_SURREAL_NS.to_string());
        let db = std::env::var("SURREALDB_DB").unwrap_or_else(|_| DEFAULT_SURREAL_DB.to_string());
        Self::with_auth(url, &user, &pass, &ns, &db)
    }

    /// POST one or more SurrealQL statements to `{url}/sql` with Basic Auth,
    /// `surreal-ns` / `surreal-db` headers and `Accept: application/json`,
    /// failing when any statement reports `status: "ERR"`.
    pub async fn execute_sql(&self, sql: &str) -> Result<serde_json::Value> {
        let url = format!("{}/sql", self.base_url);
        let response = self
            .client
            .post(&url)
            .basic_auth(&self.user, Some(&self.pass))
            .header("surreal-ns", &self.ns)
            .header("surreal-db", &self.db)
            .header("Accept", "application/json")
            .body(sql.to_string())
            .send()
            .await?
            .error_for_status()?
            .json::<serde_json::Value>()
            .await?;
        check_sql_response(&response)?;
        Ok(response)
    }

    /// Persist a run record to `mlops_runs`.
    pub async fn record_run(&self, run: &MlopsRunRecord) -> Result<()> {
        self.execute_sql(&run.to_sql()).await.map(|_| ())
    }

    /// Persist metric rows to `mlops_metrics` (non-finite values are skipped).
    pub async fn record_metrics(&self, run_id: &str, metrics: &[(String, f64)], step: i64) -> Result<()> {
        let sql = metrics_sql(run_id, metrics, step);
        if sql.is_empty() {
            return Ok(());
        }
        self.execute_sql(&sql).await.map(|_| ())
    }

    /// Persist a model version to `mlops_model_versions`.
    pub async fn record_model_version(&self, version: &ModelVersionRecord) -> Result<()> {
        self.execute_sql(&version.to_sql()).await.map(|_| ())
    }

    /// Ensure the target SurrealDB namespace and database exist (required on
    /// fresh SurrealDB v2/v3 instances before sending `surreal-ns`/`surreal-db`
    /// scoped statements).
    pub async fn ensure_namespace_and_db(&self) -> Result<()> {
        let url = format!("{}/sql", self.base_url);
        let ns_ident = self.ns.replace('`', "");
        let db_ident = self.db.replace('`', "");
        let bootstrap = format!(
            "DEFINE NAMESPACE IF NOT EXISTS `{ns_ident}`; USE NS `{ns_ident}`; DEFINE DATABASE IF NOT EXISTS `{db_ident}`; USE DB `{db_ident}`;"
        );
        let response = self
            .client
            .post(&url)
            .basic_auth(&self.user, Some(&self.pass))
            .header("Accept", "application/json")
            .body(bootstrap)
            .send()
            .await?
            .error_for_status()?
            .json::<serde_json::Value>()
            .await?;
        check_sql_response(&response)?;
        Ok(())
    }

    /// Persist a full distillation lineage in one `/sql` call (run record,
    /// metric rows and challenger model version) and return the generated
    /// `run_id`.
    pub async fn track_distill_run(&self, input: &DistillRunInput) -> Result<String> {
        self.ensure_namespace_and_db().await?;
        let run_id = Uuid::new_v4().to_string();
        let created_at = now_millis();
        let run = MlopsRunRecord {
            run_id: run_id.clone(),
            experiment: input.experiment.clone(),
            pipeline: input.pipeline.clone(),
            teacher_dir: input.teacher_dir.clone(),
            bssm_local_path: input.bssm_local_path.clone(),
            minio_uri: input.minio_uri.clone(),
            quant: input.quant.clone(),
            git_sha: input.git_sha.clone(),
            corpus_sha256: input.corpus_sha256.clone(),
            params: input.params.clone(),
            summary_metrics: input.summary_metrics.clone(),
            created_at,
        };
        let version = ModelVersionRecord {
            model_name: input.model_name.clone(),
            run_id: run_id.clone(),
            alias: CHALLENGER_ALIAS.to_string(),
            artifact_path: input.artifact_path.clone(),
            minio_uri: input.minio_uri.clone(),
            output_bytes: input.output_bytes,
            quant: input.quant.clone(),
            created_at,
        };

        let mut sql = run.to_sql();
        let metrics_block = metrics_sql(&run_id, &input.summary_metrics, input.metric_step);
        if !metrics_block.is_empty() {
            sql.push('\n');
            sql.push_str(&metrics_block);
        }
        sql.push('\n');
        sql.push_str(&version.to_sql());
        self.execute_sql(&sql).await?;
        Ok(run_id)
    }
}

/// Fail when any statement of a `/sql` response reports `status: "ERR"`.
fn check_sql_response(response: &serde_json::Value) -> Result<()> {
    let entries = response
        .as_array()
        .ok_or_else(|| anyhow!("unexpected SurrealDB /sql response: expected an array"))?;
    for entry in entries {
        if entry.get("status").and_then(|s| s.as_str()) == Some("ERR") {
            let detail = entry
                .get("detail")
                .and_then(|d| d.as_str())
                .unwrap_or("unknown SurrealDB error");
            bail!("SurrealDB statement failed: {detail}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_endpoint_allows_http_and_https() {
        assert_eq!(
            validate_endpoint("http://127.0.0.1:8000").unwrap(),
            "http://127.0.0.1:8000"
        );
        assert_eq!(
            validate_endpoint("https://surreal.internal:8443").unwrap(),
            "https://surreal.internal:8443"
        );
        assert_eq!(
            validate_endpoint("http://localhost:8000/").unwrap(),
            "http://localhost:8000"
        );
        assert_eq!(validate_endpoint("  http://db:8000  ").unwrap(), "http://db:8000");
    }

    #[test]
    fn test_validate_endpoint_rejects_non_http_schemes_and_malformed() {
        for bad in [
            "",
            "   ",
            "not a url",
            "ftp://db:8000",
            "file:///etc/passwd",
            "ws://db:8000",
            "http://",
        ] {
            assert!(validate_endpoint(bad).is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn test_validate_endpoint_rejects_link_local_metadata_range() {
        for bad in [
            "http://169.254.169.254",
            "http://169.254.169.254:8000",
            "https://169.254.169.254/latest/meta-data",
            "http://169.254.10.5:8000",
        ] {
            assert!(validate_endpoint(bad).is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn test_sha256_hex_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"hello world"),
            "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(b"The quick brown fox jumps over the lazy dog"),
            "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"
        );
    }

    #[test]
    fn test_sha256_hex_block_boundary_vectors() {
        // 55/56/64/120 bytes exercise every padding and multi-block branch.
        assert_eq!(
            sha256_hex(&b"x".repeat(55)),
            "d5e285683cd4efc02d021a5c62014694958901005d6f71e89e0989fac77e4072"
        );
        assert_eq!(
            sha256_hex(&b"x".repeat(56)),
            "04c26261370ee7541549d16dee320c723e3fd14671e66a099afe0a377c16888e"
        );
        assert_eq!(
            sha256_hex(&b"x".repeat(64)),
            "7ce100971f64e7001e8fe5a51973ecdfe1ced42befe7ee8d5fd6219506b5393c"
        );
        assert_eq!(
            sha256_hex(&b"x".repeat(120)),
            "13f05a0b594787f5ecd315edc96141bd3243203d1b7d4f0836f37308b276ba98"
        );
    }

    #[test]
    fn test_build_metric_sql_payload() {
        assert_eq!(
            build_metric_sql("run-1", "stage1_mse_end", 1, 0.25),
            "CREATE mlops_metrics CONTENT { \"run_id\": \"run-1\", \"metric\": \"stage1_mse_end\", \"step\": 1, \"value\": 0.25 };"
        );
        assert_eq!(
            build_metric_sql("run-1", "kl_end", -2, -0.125),
            "CREATE mlops_metrics CONTENT { \"run_id\": \"run-1\", \"metric\": \"kl_end\", \"step\": -2, \"value\": -0.125 };"
        );
    }

    #[test]
    fn test_build_run_sql_payload() {
        let run = MlopsRunRecord {
            run_id: "run-1".to_string(),
            experiment: "mohawk-distill".to_string(),
            pipeline: "layerwise_true_mohawk".to_string(),
            teacher_dir: "/teachers/llama".to_string(),
            bssm_local_path: "/out/model.bssm".to_string(),
            minio_uri: None,
            quant: "Q4_0".to_string(),
            git_sha: "abc123".to_string(),
            corpus_sha256: "deadbeef".to_string(),
            params: vec![
                ("quant".to_string(), "Q4_0".to_string()),
                ("alpha_kl".to_string(), "0.95".to_string()),
            ],
            summary_metrics: vec![
                ("stage1_mse_end".to_string(), 0.25),
                ("elapsed_secs".to_string(), 1.5),
            ],
            created_at: 1234567890,
        };
        assert_eq!(
            run.to_sql(),
            "CREATE mlops_runs CONTENT { \"run_id\": \"run-1\", \"experiment\": \"mohawk-distill\", \"pipeline\": \"layerwise_true_mohawk\", \"teacher_dir\": \"/teachers/llama\", \"bssm_local_path\": \"/out/model.bssm\", \"minio_uri\": null, \"quant\": \"Q4_0\", \"git_sha\": \"abc123\", \"corpus_sha256\": \"deadbeef\", \"params\": { \"quant\": \"Q4_0\", \"alpha_kl\": \"0.95\" }, \"summary_metrics\": { \"stage1_mse_end\": 0.25, \"elapsed_secs\": 1.5 }, \"created_at\": 1234567890 };"
        );
    }

    #[test]
    fn test_build_run_sql_embeds_minio_uri_and_drops_non_finite_metrics() {
        let run = MlopsRunRecord {
            run_id: "run-2".to_string(),
            experiment: "mohawk-distill".to_string(),
            pipeline: "layerwise_true_mohawk".to_string(),
            teacher_dir: "/teachers/llama".to_string(),
            bssm_local_path: "/out/model.bssm".to_string(),
            minio_uri: Some("s3://bgust-models/bssm/model.bssm".to_string()),
            quant: "Q8_0".to_string(),
            git_sha: "unknown".to_string(),
            corpus_sha256: "cafebabe".to_string(),
            params: vec![],
            summary_metrics: vec![
                ("ok_metric".to_string(), 2.0),
                ("nan_metric".to_string(), f64::NAN),
                ("inf_metric".to_string(), f64::INFINITY),
            ],
            created_at: 42,
        };
        let sql = run.to_sql();
        assert!(sql.contains("\"minio_uri\": \"s3://bgust-models/bssm/model.bssm\""));
        assert!(sql.contains("\"params\": {}"));
        assert!(sql.contains("\"ok_metric\": 2.0"));
        assert!(!sql.contains("nan_metric"));
        assert!(!sql.contains("inf_metric"));
    }

    #[test]
    fn test_build_model_version_sql_payload() {
        let version = ModelVersionRecord {
            model_name: "model".to_string(),
            run_id: "run-1".to_string(),
            alias: CHALLENGER_ALIAS.to_string(),
            artifact_path: "/out/model.bssm".to_string(),
            minio_uri: Some("s3://bgust-models/bssm/model.bssm".to_string()),
            output_bytes: 4096,
            quant: "Q4_0".to_string(),
            created_at: 1234567890,
        };
        assert_eq!(
            version.to_sql(),
            "CREATE mlops_model_versions CONTENT { \"model_name\": \"model\", \"run_id\": \"run-1\", \"alias\": \"challenger\", \"artifact_path\": \"/out/model.bssm\", \"minio_uri\": \"s3://bgust-models/bssm/model.bssm\", \"output_bytes\": 4096, \"quant\": \"Q4_0\", \"created_at\": 1234567890 };"
        );
        assert_eq!(CHALLENGER_ALIAS, "challenger");
    }

    #[test]
    fn test_sql_string_escapes_quotes_newlines_and_backslashes() {
        assert_eq!(sql_string("a\"b"), "\"a\\\"b\"");
        assert_eq!(sql_string("a\\b"), "\"a\\\\b\"");
        assert_eq!(sql_string("a\nb"), "\"a\\nb\"");
    }

    #[test]
    fn test_metrics_sql_skips_non_finite_values() {
        let metrics = vec![
            ("a".to_string(), 1.0),
            ("b".to_string(), f64::NAN),
            ("c".to_string(), f64::NEG_INFINITY),
        ];
        let sql = metrics_sql("run-1", &metrics, 3);
        assert!(sql.contains("\"metric\": \"a\""));
        assert!(sql.contains("\"step\": 3"));
        assert!(!sql.contains("\"metric\": \"b\""));
        assert!(!sql.contains("\"metric\": \"c\""));
        assert!(metrics_sql("run-1", &[], 3).is_empty());
    }

    #[test]
    fn test_check_sql_response_reports_statement_errors() {
        assert!(check_sql_response(&serde_json::json!([{"status": "OK", "result": []}])).is_ok());
        let err = check_sql_response(&serde_json::json!([{"status": "ERR", "detail": "bad query"}]))
            .unwrap_err();
        assert!(err.to_string().contains("bad query"));
        assert!(check_sql_response(&serde_json::json!({"status": "OK"})).is_err());
    }

    #[test]
    fn test_resolve_git_sha_defaults_to_unknown() {
        assert_eq!(resolve_git_sha(Some("abc123")), "abc123");
        assert_eq!(resolve_git_sha(Some("  ")), "unknown");
        assert_eq!(resolve_git_sha(Some("")), "unknown");
        assert_eq!(resolve_git_sha(None), "unknown");
    }
}
