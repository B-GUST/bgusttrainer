// El bin consume la librería `bgusttrainer` en lugar de recompilar su árbol de
// módulos con `mod X;`. Duplicarlo compilaba todo dos veces y generaba warnings
// de dead_code sobre ítems que sí son API pública de la lib.
use anyhow::{Result, anyhow};
use rdkafka::consumer::{CommitMode, Consumer as KafkaConsumer, StreamConsumer};
use rdkafka::config::ClientConfig;
use rdkafka::message::Message;
use rdkafka::producer::FutureProducer;
use rdkafka::topic_partition_list::{Offset, TopicPartitionList};
use bgusttrainer::mlflow::MlflowClient;
use bgusttrainer::lego::{LegoBlock, BertBlock, MambaBlock, IsaBlock, DqnBlock, TrainingContext};
use bgusttrainer::security::{resolve_confined_path, validate_s3_endpoint};
use burn::backend::wgpu::WgpuDevice;
use polars::prelude::*;
use std::fs::File;
use std::sync::Arc;
use surrealdb::engine::remote::http::Client;
use surrealdb::Surreal;

/// Fail-closed read of a required secret/credential environment variable.
fn require_env(key: &str) -> Result<String> {
    match std::env::var(key) {
        Ok(value) if !value.trim().is_empty() => Ok(value),
        _ => Err(anyhow!(
            "Missing or empty required environment variable: {}",
            key
        )),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    println!("🚀 BGUST Trainer - Dynamic Multi-Functional ML Training & Fine-Tuning Service Starting...");

    // ==========================================
    // Externalized configuration (no hardcoded endpoints or credentials)
    // ==========================================
    let surreal_endpoint = bgust_common::config::surreal_endpoint().to_string();
    let surreal_user = require_env("SURREALDB_USER")?;
    let surreal_pass = require_env("SURREALDB_PASS")?;
    let surreal_namespace = bgust_common::config::surreal_namespace().to_string();
    let surreal_database = bgust_common::config::surreal_database().to_string();
    let redpanda_endpoint = bgust_common::config::redpanda_endpoint().to_string();
    let mlflow_endpoint = bgust_common::config::mlflow_endpoint().to_string();
    let minio_endpoint = bgust_common::config::minio_endpoint().to_string();
    validate_s3_endpoint(&minio_endpoint)?;

    let max_concurrency = bgust_common::config::env_or("BGUST_TRAINER_MAX_CONCURRENCY", "2")
        .parse::<usize>()
        .unwrap_or(2)
        .max(1);

    let device = WgpuDevice::default();
    let mlflow = MlflowClient::new(&mlflow_endpoint)?;

    println!("🔩 Registering burn backbones via unified ForgedBackbone interface...");
    for handle in bgusttrainer::burn_adapter::all_backbones() {
        println!("  - {} ({:?}, dim={})", handle.name, handle.family, handle.dim);
    }
    println!("🔬 Burn-unified descriptors (P2 — BurnForgedBackbone trait):");
    for desc in bgusttrainer::burn_unified::list_unified_backbones() {
        println!(
            "  - {} [{:?}] dim={} backend={} version={}",
            desc.name, desc.family, desc.dim, desc.backend, desc.version
        );
    }

    // 1. Connect to SurrealDB (endpoint + credentials fully externalized)
    let db = Surreal::new::<surrealdb::engine::remote::http::Http>(surreal_endpoint.as_str()).await?;
    db.signin(surrealdb::opt::auth::Root {
        username: surreal_user,
        password: surreal_pass,
    }).await?;
    db.use_ns(surreal_namespace.as_str()).use_db(surreal_database.as_str()).await?;
    println!("🏛️ Connected to SurrealDB.");

    let db_arc = Arc::new(db);
    let mlflow_arc = Arc::new(mlflow);

    // 2. Configure Redpanda Consumer (manual commits: offsets advance only
    //    after the training task succeeded).
    let group_id = "trainer_group";
    let topics = &["training_tasks"];

    let consumer: StreamConsumer = ClientConfig::new()
        .set("group.id", group_id)
        .set("bootstrap.servers", &redpanda_endpoint)
        .set("enable.auto.commit", "false")
        .create()?;

    consumer.subscribe(topics)?;

    let producer: FutureProducer = ClientConfig::new()
        .set("bootstrap.servers", &redpanda_endpoint)
        .set("message.timeout.ms", "5000")
        .create()?;

    let consumer = Arc::new(consumer);
    let semaphore = Arc::new(tokio::sync::Semaphore::new(max_concurrency));
    println!(
        "Listening for training tasks on Redpanda... (max concurrency: {})",
        max_concurrency
    );

    loop {
        match consumer.recv().await {
            Err(e) => eprintln!("Kafka error: {}", e),
            Ok(m) => {
                let topic = m.topic().to_string();
                let partition = m.partition();
                let offset = m.offset();
                let payload = m.payload_view::<str>().map(|res| res.map(|s| s.to_string()));

                match payload {
                    Some(Ok(payload_str)) => {
                        println!("Received training task payload.");
                        let db_clone = db_arc.clone();
                        let mlflow_clone = mlflow_arc.clone();
                        let device_clone = device.clone();
                        let producer_clone = producer.clone();
                        let consumer_clone = consumer.clone();
                        let semaphore_clone = semaphore.clone();

                        // Process training task concurrently in a background task,
                        // bounded by the training semaphore.
                        tokio::spawn(async move {
                            let _permit = match semaphore_clone.acquire_owned().await {
                                Ok(permit) => permit,
                                Err(_) => {
                                    eprintln!("Training semaphore closed; dropping task.");
                                    return;
                                }
                            };

                            let training = execute_training(
                                db_clone,
                                mlflow_clone,
                                device_clone,
                                producer_clone,
                                payload_str,
                            )
                            .await;

                            match training {
                                Ok(()) => {
                                    if let Err(e) =
                                        commit_offset(&consumer_clone, &topic, partition, offset)
                                    {
                                        eprintln!("Kafka manual commit failed: {:?}", e);
                                    }
                                }
                                Err(e) => {
                                    eprintln!("Error during training execution: {:?}", e);
                                }
                            }
                        });
                    }
                    Some(Err(e)) => eprintln!("Error decoding payload: {}", e),
                    None => {}
                }
            }
        }
    }
}

/// Manual Kafka commit: advance the offset only after successful training.
fn commit_offset(
    consumer: &StreamConsumer,
    topic: &str,
    partition: i32,
    offset: i64,
) -> Result<()> {
    let mut tpl = TopicPartitionList::new();
    tpl.add_partition_offset(topic, partition, Offset::Offset(offset + 1))
        .map_err(|e| anyhow!("Failed to build Kafka commit offset: {}", e))?;
    consumer
        .commit(&tpl, CommitMode::Sync)
        .map_err(|e| anyhow!("Kafka manual commit failed: {}", e))?;
    Ok(())
}

async fn fetch_project_blocks(db: &Surreal<Client>, project_id: &str) -> Result<Vec<serde_json::Value>> {
    let mut query_res = db.query("SELECT active_blocks FROM project_modules WHERE project_id = $project_id")
        .bind(("project_id", project_id))
        .await?;

    let val: Option<serde_json::Value> = query_res.take(0)?;
    if let Some(v) = val {
        if let Some(blocks) = v["active_blocks"].as_array() {
            return Ok(blocks.clone());
        }
    }

    // Default LEGO blocks if not configured in SurrealDB
    println!("⚠️ [TRAINER] No modules found in SurrealDB for project: '{}'. Initializing defaults.", project_id);
    let defaults = vec![
        serde_json::json!({
            "block_type": "BERT",
            "config": { "epochs": 3, "domain": "general" }
        }),
        serde_json::json!({
            "block_type": "Mamba",
            "config": { "epochs": 3 }
        })
    ];
    Ok(defaults)
}

async fn execute_training(
    db: Arc<Surreal<Client>>,
    mlflow: Arc<MlflowClient>,
    device: WgpuDevice,
    producer: FutureProducer,
    payload: String,
) -> Result<()> {
    // 1. Parse JSON payload
    let req: serde_json::Value = serde_json::from_str(&payload)?;
    let id = req["id"].as_str().ok_or_else(|| anyhow!("Missing field 'id'"))?;
    let _ = id;
    let client_id = req["client_id"].as_str().unwrap_or("client_default");
    let project_id = req["project_id"].as_str().unwrap_or("project_default");
    let domain = req["domain"].as_str().unwrap_or("general");
    let parquet_raw = req["parquet_path"].as_str().ok_or_else(|| anyhow!("Missing field 'parquet_path'"))?;
    let sha256_hash = req["sha256"].as_str().ok_or_else(|| anyhow!("Missing field 'sha256'"))?;
    let url = req["url"].as_str().unwrap_or("unknown_url");
    let pointer = req["pointer"].as_str().unwrap_or("unknown_pointer");

    // 2. Path confinement (fail-closed): datasets inside DATA_DIR, model
    //    artifacts (weights / tokenizer) inside MODELS_DIR.
    let data_dir = bgust_common::config::data_dir();
    let models_dir = bgust_common::config::models_dir();
    std::fs::create_dir_all(&data_dir)?;
    std::fs::create_dir_all(&models_dir)?;

    let parquet_path = resolve_confined_path(&data_dir, parquet_raw)?;
    if let Some(weights_path) = req["weights_path"].as_str() {
        resolve_confined_path(&models_dir, weights_path)?;
    }
    if let Some(tokenizer_path) = req["tokenizer_path"].as_str() {
        resolve_confined_path(&models_dir, tokenizer_path)?;
    }

    println!("🚀 [TRAINER] Resolving active LEGO blocks for project: {}, client: {}", project_id, client_id);

    // 3. Fetch configured blocks from SurrealDB
    let active_blocks = fetch_project_blocks(&db, project_id).await?;
    println!("🧱 [TRAINER] Instantiating {} active LEGO modules...", active_blocks.len());

    // 4. Load dataset from Parquet using Polars (blocking I/O off the runtime)
    println!("📖 [TRAINER] Reading dataset from Parquet: {}", parquet_path.display());
    let parquet_for_task = parquet_path.clone();
    let df = tokio::task::spawn_blocking(move || -> Result<DataFrame> {
        let file = File::open(&parquet_for_task).map_err(|e| {
            anyhow!(
                "Cannot open Parquet dataset {}: {}",
                parquet_for_task.display(),
                e
            )
        })?;
        Ok(ParquetReader::new(file).finish()?)
    })
    .await
    .map_err(|e| anyhow!("Parquet read task failed: {}", e))??;

    // 5. Initialize MLflow run with auditing tags (Data Lineage)
    let run_id = mlflow.create_run("0").await?;
    println!("🚀 [TRAINER] MLflow Run created: {}", run_id);

    mlflow.set_tag(&run_id, "client_id", client_id).await?;
    mlflow.set_tag(&run_id, "project_id", project_id).await?;
    mlflow.set_tag(&run_id, "domain", domain).await?;
    mlflow.set_tag(&run_id, "sha256_hash", sha256_hash).await?;
    mlflow.set_tag(&run_id, "url", url).await?;
    mlflow.set_tag(&run_id, "pointer", pointer).await?;
    mlflow
        .log_parameter(&run_id, "parquet_path", parquet_path.to_string_lossy().as_ref())
        .await?;
    println!("🚀 [TRAINER] Lineage tags logged to MLflow.");

    // 6. Context for checkpoint persistence: MinIO upload under
    //    s3://{MINIO_MODELS_BUCKET}/{project_id}/{run_id}/ + registry event.
    let models_bucket =
        bgust_common::config::env_or("MINIO_MODELS_BUCKET", bgusttrainer::lego::DEFAULT_MODELS_BUCKET);
    let ctx = TrainingContext {
        project_id: project_id.to_string(),
        run_id: run_id.clone(),
        models_bucket,
        s3_endpoint: bgust_common::config::minio_endpoint().to_string(),
        producer,
    };

    // 7. Execute each LEGO block in parallel or sequence based on config
    for block_spec in active_blocks {
        let block_type = block_spec["block_type"].as_str().unwrap_or("");
        let config = &block_spec["config"];

        let block = match block_type {
            "BERT" => LegoBlock::BERT(BertBlock),
            "Mamba" => LegoBlock::Mamba(MambaBlock),
            "ISA" => LegoBlock::ISA(IsaBlock),
            "DQN" => LegoBlock::Dqn(DqnBlock),
            _ => {
                println!("⚠️ [TRAINER] Block type '{}' is not registered. Skipping.", block_type);
                continue;
            }
        };

        println!("🧱 [TRAINER] Running LEGO Block: '{}' for client: {}", block.block_type(), client_id);

        // Execute the block
        if let Err(e) = block.execute(config, &df, &mlflow, &ctx, &device).await {
            eprintln!("❌ [TRAINER] Error executing LEGO Block '{}': {:?}", block.block_type(), e);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_base() -> std::path::PathBuf {
        let base = std::env::temp_dir().join("bgust_trainer_confine_test");
        std::fs::create_dir_all(&base).expect("create test base dir");
        base.canonicalize().expect("canonicalize test base dir")
    }

    #[test]
    fn resolve_confined_path_rejects_traversal() {
        let base = test_base();
        assert!(resolve_confined_path(&base, "../../etc/passwd").is_err());
    }

    #[test]
    fn resolve_confined_path_rejects_foreign_absolute_paths() {
        let base = test_base();
        assert!(resolve_confined_path(&base, "/etc/shadow").is_err());
    }

    #[test]
    fn resolve_confined_path_accepts_confined_relative_paths() {
        let base = test_base();
        let resolved = resolve_confined_path(&base, "models/BERT/model.safetensors")
            .expect("confined relative path must resolve");
        assert!(resolved.starts_with(&base));
    }

    #[test]
    fn weights_endpoint_allowlist_rejects_metadata_service() {
        assert!(validate_s3_endpoint("http://169.254.169.254/latest/meta-data/").is_err());
    }

    #[test]
    fn require_env_is_fail_closed() {
        assert!(require_env("BGUST_DEFINITELY_UNSET_VAR").is_err());
    }
}
