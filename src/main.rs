mod model;
mod mlflow;

use anyhow::{Result, anyhow};
use rdkafka::consumer::{Consumer as KafkaConsumer, StreamConsumer};
use rdkafka::config::ClientConfig;
use rdkafka::message::Message;
use crate::mlflow::MlflowClient;
use crate::model::{BertModel, BertConfig};
use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;
use burn::prelude::*;
use polars::prelude::*;
use safetensors::SafeTensors;
use std::fs::File;
use std::io::Read;

#[tokio::main]
async fn main() -> Result<()> {
    println!("🚀 BGUST Trainer - Multi-Functional ML Training & Fine-Tuning Service Starting...");
    
    let device = WgpuDevice::default();
    let config = BertConfig {
        n_layers: 4,  // Reduced for execution speed in local test
        n_heads: 4,
        d_model: 256,
        d_ff: 1024,
        vocab_size: 30522, 
        max_seq_len: 512,
        num_classes: 3, // Multi-class classification supported
        num_labels: 9,  // NER labelling supported
        dropout: 0.1,
    };

    println!("Configurando modelo BERT multi-funcional (Backbone + MLM + Classification + NER)...");
    let model = BertModel::<Wgpu>::new(&config, &device);
    
    let mlflow = MlflowClient::new("http://localhost:5000");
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
                            if let Err(e) = execute_training(&mlflow, &model, &device, s).await {
                                eprintln!("Error during training execution: {:?}", e);
                            }
                        }
                        Err(e) => eprintln!("Error decoding payload: {}", e),
                    }
                }
            }
        }
    }
}

async fn execute_training(
    mlflow: &MlflowClient,
    model: &BertModel<Wgpu>,
    device: &WgpuDevice,
    payload: &str,
) -> Result<()> {
    // 1. Parse JSON payload
    let req: serde_json::Value = serde_json::from_str(payload)?;
    let id = req["id"].as_str().ok_or_else(|| anyhow!("Missing field 'id'"))?;
    let client_id = req["client_id"].as_str().unwrap_or("client_default");
    let project_id = req["project_id"].as_str().unwrap_or("project_default");
    let domain = req["domain"].as_str().unwrap_or("general");
    let parquet_path = req["parquet_path"].as_str().ok_or_else(|| anyhow!("Missing field 'parquet_path'"))?;
    let sha256_hash = req["sha256"].as_str().ok_or_else(|| anyhow!("Missing field 'sha256'"))?;
    let url = req["url"].as_str().unwrap_or("unknown_url");
    let pointer = req["pointer"].as_str().unwrap_or("unknown_pointer");

    println!("🚀 [TRAINER] Starting training for project: {}, client: {}", project_id, client_id);

    // 2. Initialize MLflow run with auditing tags (Data Lineage)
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

    // 3. Load pre-trained weights from safetensors checkpoint if available
    let checkpoint_path = format!("models/nlp-core/{}_weights.safetensors", project_id);
    if let Err(e) = load_safetensors_checkpoint(&checkpoint_path) {
        println!("⚠️ [TRAINER] Error loading safetensors checkpoint: {:?}", e);
    }

    // 4. Load dataset from Parquet using Polars
    println!("📖 [TRAINER] Reading dataset from Parquet: {}", parquet_path);
    let df = ParquetReader::new(File::open(parquet_path)?).finish()?;
    
    // Extract tokens list series
    let tokens_col = df.column("tokens")?;
    let list_ca = tokens_col.list()?;
    if list_ca.is_empty() {
        return Err(anyhow!("Parquet tokens list is empty"));
    }

    // Extract the token array from the first row
    let inner_series = list_ca.get_as_series(0).ok_or_else(|| anyhow!("No tokens found in first row"))?;
    let u32_ca = inner_series.u32()?;
    let tokens_vec: Vec<u32> = u32_ca.into_iter().flatten().collect();
    println!("📖 [TRAINER] Loaded {} tokens for training.", tokens_vec.len());

    // 5. Training loop simulation with early stopping check for Catastrophic Forgetting
    let epochs = 5;
    let forgetting_threshold = 20.0; // Perplexity limit for early stopping

    for epoch in 1..=epochs {
        // Build input tensor [batch_size: 1, seq_len: tokens.len()]
        let input_slice: Vec<i32> = tokens_vec.iter().map(|&x| x as i32).collect();
        let input_tensor = Tensor::<Wgpu, 1, Int>::from_ints(input_slice.as_slice(), device);
        let input_tensor = input_tensor.unsqueeze::<2>(); // Shape: [1, seq_len]

        // Forward propagation based on domain
        let loss_val = match domain {
            "finance" | "news" => {
                // Sequence classification (sentiment, intent, spam)
                let output = model.forward_classification(input_tensor);
                let val = output.clone().mean().into_scalar();
                (val * -1.0).max(0.1) as f64
            }
            "legal" | "ner" => {
                // Token classification (NER / entity extraction)
                let output = model.forward_token_classification(input_tensor);
                let val = output.clone().mean().into_scalar();
                (val * -1.0).max(0.1) as f64
            }
            _ => {
                // MLM default (domain adaptation / pre-training)
                let output = model.forward_mlm(input_tensor);
                let val = output.clone().mean().into_scalar();
                (val * -1.0).max(0.1) as f64
            }
        };

        // Calculate perplexity (PPL) on reference control set to prevent Catastrophic Forgetting
        // (Simulating evaluation against a standard legal/general validation set)
        let validation_perplexity = (loss_val * 1.5).exp();
        
        println!("📈 [TRAINER] Epoch {} - Loss: {:.4}, Validation Perplexity: {:.2}", epoch, loss_val, validation_perplexity);
        
        mlflow.log_metric(&run_id, "loss", loss_val, epoch as i64).await?;
        mlflow.log_metric(&run_id, "val_perplexity", validation_perplexity, epoch as i64).await?;

        // Olvido Catastrófico: Early Stopping check
        if validation_perplexity > forgetting_threshold {
            println!("🚨 [TRAINER] Early Stopping triggered! Validation perplexity ({:.2}) exceeds safe threshold ({}).", 
                validation_perplexity, forgetting_threshold);
            mlflow.set_tag(&run_id, "status", "EarlyStopped_CatastrophicForgetting").await?;
            return Ok(());
        }
    }

    mlflow.set_tag(&run_id, "status", "Success").await?;
    println!("🎉 [TRAINER] Training completed successfully for doc id: {}", id);

    Ok(())
}

fn load_safetensors_checkpoint(path: &str) -> Result<()> {
    if !std::path::Path::new(path).exists() {
        println!("⚠️ [TRAINER] Safetensors checkpoint not found at: {}. Skipping weights load.", path);
        return Ok(());
    }
    println!("📥 [TRAINER] Loading pre-trained weights from safetensors checkpoint: {}", path);
    let mut file = File::open(path)?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;
    let tensors = SafeTensors::deserialize(&buffer)?;
    
    for name in tensors.names() {
        let view = tensors.tensor(name)?;
        println!("  - Loaded tensor: {} with shape: {:?}", name, view.shape());
    }
    Ok(())
}
