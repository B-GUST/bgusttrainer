use anyhow::{Result, anyhow};
use aws_sdk_s3::Client as S3Client;
use aws_sdk_s3::primitives::ByteStream;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::security::validate_s3_endpoint;

/// Build an S3 client pinned to `endpoint` with path-style addressing
/// (required by MinIO) and the anti-SSRF allowlist enforced up front.
async fn s3_client(endpoint: &str) -> Result<S3Client> {
    validate_s3_endpoint(endpoint)?;

    let shared_config = aws_config::defaults(aws_config::BehaviorVersion::latest())
        .endpoint_url(endpoint)
        .load()
        .await;

    let s3_cfg = aws_sdk_s3::config::Builder::from(&shared_config)
        .force_path_style(true)
        .build();

    Ok(S3Client::from_conf(s3_cfg))
}

/// Downloads a file from local MinIO / S3.
pub async fn download_weights_from_s3(
    bucket: &str,
    key: &str,
    dest_path: &str,
    endpoint: &str,
) -> Result<()> {
    let client = s3_client(endpoint).await?;

    println!(
        "📥 [S3 CLIENT] Downloading s3://{}/{} to local file: {}...",
        bucket, key, dest_path
    );

    let resp = client
        .get_object()
        .bucket(bucket)
        .key(key)
        .send()
        .await
        .map_err(|e| anyhow!("Failed to download object from S3: {:?}", e))?;

    let data = resp
        .body
        .collect()
        .await
        .map_err(|e| anyhow!("Failed to read S3 object body: {:?}", e))?;

    let bytes = data.into_bytes();

    if let Some(parent) = Path::new(dest_path).parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut file = File::create(dest_path)?;
    file.write_all(&bytes)?;
    println!("✅ [S3 CLIENT] Download completed: {}", dest_path);

    Ok(())
}

/// Uploads a local artifact to MinIO / S3.
pub async fn upload_artifact_to_s3(
    bucket: &str,
    key: &str,
    local_path: &str,
    endpoint: &str,
) -> Result<()> {
    let client = s3_client(endpoint).await?;

    let bytes = std::fs::read(local_path)
        .map_err(|e| anyhow!("Failed to read local artifact {}: {}", local_path, e))?;

    println!(
        "📤 [S3 CLIENT] Uploading {} to s3://{}/{}...",
        local_path, bucket, key
    );

    client
        .put_object()
        .bucket(bucket)
        .key(key)
        .body(ByteStream::from(bytes))
        .send()
        .await
        .map_err(|e| anyhow!("Failed to upload object to S3: {:?}", e))?;

    println!("✅ [S3 CLIENT] Upload completed: s3://{}/{}", bucket, key);
    Ok(())
}
