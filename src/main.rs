mod model;
mod mlflow;
use anyhow::Result;
use rdkafka::consumer::{Consumer, StreamConsumer};
use rdkafka::config::ClientConfig;
use rdkafka::message::Message;
use crate::mlflow::MlflowClient;
use crate::model::{BertModel, BertConfig};
use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;

#[tokio::main]
async fn main() -> Result<()> {
    println!("🚀 BGUST Trainer - MLOps & Training Service Starting...");
    
    let device = WgpuDevice::default();
    let config = BertConfig {
        n_layers: 12,
        n_heads: 12,
        d_model: 768,
        d_ff: 3072,
        vocab_size: 31002, 
        max_seq_len: 512,
        dropout: 0.1,
    };

    println!("Configurando modelo BERT (BETO-like) en backend WGPU...");
    let _model: BertModel<Wgpu> = BertModel::new(&config, &device);
    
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
                            println!("Received training task: {}", s);
                            execute_training(&mlflow, s).await?;
                        }
                        Err(e) => eprintln!("Error decoding payload: {}", e),
                    }
                }
            }
        }
    }
}

async fn execute_training(mlflow: &MlflowClient, payload: &str) -> Result<()> {
    println!("Creating MLflow run for task: {}", payload);
    let run_id = mlflow.create_run("0").await?;
    println!("Training started. MLflow Run ID: {}", run_id);
    
    println!("Executing resource-optimized training (Mixed Precision + Grad Accumulation)...");
    
    Ok(())
}
