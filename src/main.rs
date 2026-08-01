mod model;
mod mlflow;
mod lego;
mod s3;
mod burn_adapter;
mod burn_unified;

use anyhow::{Result, anyhow};
use rdkafka::consumer::{Consumer as KafkaConsumer, StreamConsumer};
use rdkafka::config::ClientConfig;
use rdkafka::message::Message;
use crate::mlflow::MlflowClient;
use crate::lego::{LegoBlock, BertBlock, MambaBlock, IsaBlock, MonteCarloBlock, LinearRegressionBlock, LogisticRegressionBlock, SentimentAnalysisBlock, CosineSimilarityBlock, DqnBlock};
use burn::backend::wgpu::WgpuDevice;
use polars::prelude::*;
use std::fs::File;
use std::sync::Arc;
use surrealdb::engine::remote::http::Client;
use surrealdb::Surreal;

#[tokio::main]
async fn main() -> Result<()> {
    println!("🚀 BGUST Trainer - Dynamic Multi-Functional ML Training & Fine-Tuning Service Starting...");
    
    let device = WgpuDevice::default();
    let mlflow = MlflowClient::new("http://localhost:5000");

    println!("🔩 Registering burn backbones via unified ForgedBackbone interface...");
    for handle in crate::burn_adapter::all_backbones() {
        println!("  - {} ({:?}, dim={})", handle.name, handle.family, handle.dim);
    }
    println!("🔬 Burn-unified descriptors (P2 — BurnForgedBackbone trait):");
    for desc in crate::burn_unified::list_unified_backbones() {
        println!(
            "  - {} [{:?}] dim={} backend={} version={}",
            desc.name, desc.family, desc.dim, desc.backend, desc.version
        );
    }

    // 1. Connect to SurrealDB
    let db = Surreal::new::<surrealdb::engine::remote::http::Http>("localhost:8000").await?;
    db.signin(surrealdb::opt::auth::Root {
        username: "root".into(),
        password: "root".into(),
    }).await?;
    db.use_ns("bgust").use_db("ecosystem").await?;
    println!("🏛️ Connected to SurrealDB.");
    
    let db_arc = Arc::new(db);
    let mlflow_arc = Arc::new(mlflow);

    // 2. Configure Redpanda Consumer
    let brokers = "localhost:9094";
    let group_id = "trainer_group";
    let topics = &["training_tasks"];

    let consumer: StreamConsumer = ClientConfig::new()
        .set("group.id", group_id)
        .set("bootstrap.servers", brokers)
        .set("enable.auto.commit", "true")
        .create()?;

    consumer.subscribe(topics)?;
    println!("Listening for training tasks on Redpanda...");

    loop {
        match consumer.recv().await {
            Err(e) => eprintln!("Kafka error: {}", e),
            Ok(m) => {
                if let Some(payload) = m.payload_view::<str>() {
                    match payload {
                        Ok(s) => {
                            println!("Received training task payload.");
                            let db_clone = db_arc.clone();
                            let mlflow_clone = mlflow_arc.clone();
                            let device_clone = device.clone();
                            let payload_str = s.to_string(); // Solve lifetime issue by copying data
                            
                            // Process training task concurrently in a background task
                            tokio::spawn(async move {
                                if let Err(e) = execute_training(db_clone, mlflow_clone, device_clone, payload_str).await {
                                    eprintln!("Error during training execution: {:?}", e);
                                }
                            });
                        }
                        Err(e) => eprintln!("Error decoding payload: {}", e),
                    }
                }
            }
        }
    }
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
            "block_type": "LinearRegression",
            "config": {}
        })
    ];
    Ok(defaults)
}

async fn execute_training(
    db: Arc<Surreal<Client>>,
    mlflow: Arc<MlflowClient>,
    device: WgpuDevice,
    payload: String,
) -> Result<()> {
    // 1. Parse JSON payload
    let req: serde_json::Value = serde_json::from_str(&payload)?;
    let id = req["id"].as_str().ok_or_else(|| anyhow!("Missing field 'id'"))?;
    let _ = id;
    let client_id = req["client_id"].as_str().unwrap_or("client_default");
    let project_id = req["project_id"].as_str().unwrap_or("project_default");
    let domain = req["domain"].as_str().unwrap_or("general");
    let parquet_path = req["parquet_path"].as_str().ok_or_else(|| anyhow!("Missing field 'parquet_path'"))?;
    let sha256_hash = req["sha256"].as_str().ok_or_else(|| anyhow!("Missing field 'sha256'"))?;
    let url = req["url"].as_str().unwrap_or("unknown_url");
    let pointer = req["pointer"].as_str().unwrap_or("unknown_pointer");

    println!("🚀 [TRAINER] Resolving active LEGO blocks for project: {}, client: {}", project_id, client_id);

    // 2. Fetch configured blocks from SurrealDB
    let active_blocks = fetch_project_blocks(&db, project_id).await?;
    println!("🧱 [TRAINER] Instantiating {} active LEGO modules...", active_blocks.len());

    // 3. Load dataset from Parquet using Polars
    println!("📖 [TRAINER] Reading dataset from Parquet: {}", parquet_path);
    let df = ParquetReader::new(File::open(parquet_path)?).finish()?;

    // 4. Initialize MLflow run with auditing tags (Data Lineage)
    let run_id = mlflow.create_run("0").await?;
    println!("🚀 [TRAINER] MLflow Run created: {}", run_id);
    
    mlflow.set_tag(&run_id, "client_id", client_id).await?;
    mlflow.set_tag(&run_id, "project_id", project_id).await?;
    mlflow.set_tag(&run_id, "domain", domain).await?;
    mlflow.set_tag(&run_id, "sha256_hash", sha256_hash).await?;
    mlflow.set_tag(&run_id, "url", url).await?;
    mlflow.set_tag(&run_id, "pointer", pointer).await?;
    mlflow.log_parameter(&run_id, "parquet_path", parquet_path).await?;
    println!("🚀 [TRAINER] Lineage tags logged to MLflow.");

    // 5. Execute each LEGO block in parallel or sequence based on config
    for block_spec in active_blocks {
        let block_type = block_spec["block_type"].as_str().unwrap_or("");
        let config = &block_spec["config"];

        let block = match block_type {
            "BERT" => LegoBlock::BERT(BertBlock),
            "Mamba" => LegoBlock::Mamba(MambaBlock),
            "ISA" => LegoBlock::ISA(IsaBlock),
            "MonteCarlo" => LegoBlock::MonteCarlo(MonteCarloBlock),
            "LinearRegression" => LegoBlock::LinearRegression(LinearRegressionBlock),
            "LogisticRegression" => LegoBlock::LogisticRegression(LogisticRegressionBlock),
            "SentimentAnalysis" => LegoBlock::SentimentAnalysis(SentimentAnalysisBlock),
            "CosineSimilarity" => LegoBlock::CosineSimilarity(CosineSimilarityBlock),
            "DQN" => LegoBlock::Dqn(DqnBlock),
            _ => {
                println!("⚠️ [TRAINER] Block type '{}' is not registered. Skipping.", block_type);
                continue;
            }
        };

        println!("🧱 [TRAINER] Running LEGO Block: '{}' for client: {}", block.block_type(), client_id);
        
        // Execute the block
        if let Err(e) = block.execute(config, &df, &mlflow, &run_id, &device).await {
            eprintln!("❌ [TRAINER] Error executing LEGO Block '{}': {:?}", block.block_type(), e);
        }
    }

    Ok(())
}
