use aws_sdk_s3::Client as S3Client;
use std::path::Path;
use std::fs::File;
use std::io::Write;
use anyhow::{Result, anyhow};

/// Downloads a file from local MinIO / S3.
pub async fn download_weights_from_s3(
    bucket: &str,
    key: &str,
    dest_path: &str,
    endpoint: &str,
) -> Result<()> {
    let config = aws_config::defaults(aws_config::BehaviorVersion::latest())
        .endpoint_url(endpoint)
        .load()
        .await;

    let client = S3Client::new(&config);

    println!("📥 [S3 CLIENT] Downloading s3://{}/{} to local file: {}...", bucket, key, dest_path);

    let resp = client.get_object()
        .bucket(bucket)
        .key(key)
        .send()
        .await
        .map_err(|e| anyhow!("Failed to download object from S3: {:?}", e))?;

    let data = resp.body.collect().await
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
