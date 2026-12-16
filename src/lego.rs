use anyhow::{Result, anyhow};
use polars::prelude::*;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Duration;

use burn::backend::wgpu::WgpuDevice;
use burn::backend::{Autodiff, Wgpu};
use burn::module::{AutodiffModule, Module};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor};
use rdkafka::producer::{FutureProducer, FutureRecord};

use crate::mlflow::MlflowClient;
use crate::model::{
    BertBackbone, BertBackboneConfig, IsaBackbone, IsaBackboneConfig, MaskedLMHead, MambaBackbone,
    MambaBackboneConfig,
};

/// Autodiff backend used for every real training run.
type TrainBackend = Autodiff<Wgpu>;
type TrainDevice = WgpuDevice;

/// Padding / masked target id (BERT `[PAD]`).
const PAD_TOKEN_ID: i32 = 0;
/// Redpanda topic announcing finished model artifacts.
pub const MODEL_REGISTRY_TOPIC: &str = "model_registry_updates";
/// Fallback bucket when `MINIO_MODELS_BUCKET` is not set.
pub const DEFAULT_MODELS_BUCKET: &str = "bgust-models";

// ==========================================
// Shared training data structures
// ==========================================

/// One padded batch for next-token language modeling.
#[derive(Debug, Clone)]
struct LmBatch {
    inputs: Vec<Vec<i32>>,
    targets: Vec<Vec<i32>>,
}

/// Real metrics measured on real batches (train + held-out validation).
#[derive(Debug, Clone)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub train_loss: f64,
    pub val_loss: f64,
    pub train_perplexity: f64,
    pub val_perplexity: f64,
}

/// Result of a full training run: metrics plus the persisted checkpoint.
#[derive(Debug, Clone)]
pub struct BlockTrainingResult {
    pub block_type: String,
    pub checkpoint_path: PathBuf,
    pub checkpoint_key: String,
    pub epochs: Vec<EpochMetrics>,
    pub best_val_loss: f64,
}

/// Runtime context needed to persist and publish a trained artifact.
pub struct TrainingContext {
    pub project_id: String,
    pub run_id: String,
    pub models_bucket: String,
    pub s3_endpoint: String,
    pub producer: FutureProducer,
}

#[derive(Debug, Clone)]
struct HyperParams {
    epochs: usize,
    lr: f64,
    weight_decay: f64,
    batch_size: usize,
    max_seq_len: usize,
    forgetting_threshold: f64,
}

fn hyperparams_from(config: &Value) -> HyperParams {
    HyperParams {
        epochs: config["epochs"].as_i64().unwrap_or(3).max(1) as usize,
        lr: config["learning_rate"].as_f64().unwrap_or(1e-4),
        weight_decay: config["weight_decay"].as_f64().unwrap_or(0.01),
        batch_size: config["batch_size"].as_i64().unwrap_or(2).max(1) as usize,
        max_seq_len: config["max_seq_len"].as_i64().unwrap_or(64).max(2) as usize,
        forgetting_threshold: config["forgetting_threshold"].as_f64().unwrap_or(20.0),
    }
}

// ==========================================
// LEGO block dispatch
// ==========================================

pub enum LegoBlock {
    BERT(BertBlock),
    Mamba(MambaBlock),
    ISA(IsaBlock),
    Dqn(DqnBlock),
}

impl LegoBlock {
    pub fn block_type(&self) -> &'static str {
        match self {
            LegoBlock::BERT(b) => b.block_type(),
            LegoBlock::Mamba(b) => b.block_type(),
            LegoBlock::ISA(b) => b.block_type(),
            LegoBlock::Dqn(b) => b.block_type(),
        }
    }

    pub async fn execute(
        &self,
        config: &Value,
        df: &DataFrame,
        mlflow: &MlflowClient,
        ctx: &TrainingContext,
        device: &WgpuDevice,
    ) -> Result<()> {
        match self {
            LegoBlock::BERT(b) => b.execute(config, df, mlflow, ctx, device).await,
            LegoBlock::Mamba(b) => b.execute(config, df, mlflow, ctx, device).await,
            LegoBlock::ISA(b) => b.execute(config, df, mlflow, ctx, device).await,
            LegoBlock::Dqn(b) => b.execute(config, df, mlflow, ctx, device).await,
        }
    }
}

// ==========================================
// Dataset helpers (deterministic 80/20 split, real batches)
// ==========================================

/// Extract the per-row token sequences from the `tokens` list column.
fn extract_token_sequences(df: &DataFrame) -> Result<Vec<Vec<i32>>> {
    let tokens_col = df.column("tokens")?;
    let list_ca = tokens_col.list()?;

    let mut sequences = Vec::new();
    for idx in 0..list_ca.len() {
        let series = list_ca
            .get_as_series(idx)
            .ok_or_else(|| anyhow!("Empty tokens row {}", idx))?;
        let u32_ca = series.u32()?;
        let sequence: Vec<i32> = u32_ca.into_iter().flatten().map(|v| v as i32).collect();
        if sequence.len() >= 2 {
            sequences.push(sequence);
        }
    }

    if sequences.is_empty() {
        return Err(anyhow!(
            "Dataset has no usable token sequences (need >= 2 tokens per row)"
        ));
    }
    Ok(sequences)
}

/// Deterministic 80/20 train/val split preserving dataset order.
fn split_train_val(sequences: Vec<Vec<i32>>) -> Result<(Vec<Vec<i32>>, Vec<Vec<i32>>)> {
    let total = sequences.len();
    if total < 2 {
        return Err(anyhow!(
            "At least 2 token sequences are required for the deterministic 80/20 train/val split"
        ));
    }
    let train_count = ((total * 4) / 5).clamp(1, total - 1);
    let mut iter = sequences.into_iter();
    let train: Vec<Vec<i32>> = iter.by_ref().take(train_count).collect();
    let val: Vec<Vec<i32>> = iter.collect();
    Ok((train, val))
}

/// Build real next-token batches: input `seq[..n-1]`, target `seq[1..n]`,
/// padded with `PAD_TOKEN_ID` (masked inside the loss).
fn build_lm_batches(sequences: &[Vec<i32>], batch_size: usize, max_seq_len: usize) -> Vec<LmBatch> {
    let mut batches = Vec::new();
    for chunk in sequences.chunks(batch_size) {
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        for sequence in chunk {
            let usable = (sequence.len() - 1).min(max_seq_len);
            let mut input = sequence[..usable].to_vec();
            let mut target = sequence[1..usable + 1].to_vec();
            input.resize(max_seq_len, PAD_TOKEN_ID);
            target.resize(max_seq_len, PAD_TOKEN_ID);
            inputs.push(input);
            targets.push(target);
        }
        batches.push(LmBatch { inputs, targets });
    }
    batches
}

fn batch_to_tensors(
    batch: &LmBatch,
    device: &TrainDevice,
) -> (Tensor<TrainBackend, 2, Int>, Tensor<TrainBackend, 1, Int>) {
    let batch_size = batch.inputs.len();
    let seq_len = batch.inputs[0].len();
    let mut flat_input: Vec<i32> = Vec::with_capacity(batch_size * seq_len);
    let mut flat_targets: Vec<i32> = Vec::with_capacity(batch_size * seq_len);
    for (input_row, target_row) in batch.inputs.iter().zip(batch.targets.iter()) {
        flat_input.extend_from_slice(input_row);
        flat_targets.extend_from_slice(target_row);
    }

    let input = Tensor::<TrainBackend, 1, Int>::from_ints(flat_input.as_slice(), device)
        .reshape([batch_size, seq_len]);
    let targets = Tensor::<TrainBackend, 1, Int>::from_ints(flat_targets.as_slice(), device);
    (input, targets)
}

// ==========================================
// Language-model wrappers (backbone + LM head)
// ==========================================

trait LmForward<B: Backend> {
    fn forward_lm(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3>;
}

#[derive(Module, Debug)]
struct BertLm<B: Backend> {
    backbone: BertBackbone<B>,
    lm_head: MaskedLMHead<B>,
}

impl<B: Backend> BertLm<B> {
    fn new(config: &BertBackboneConfig, device: &B::Device) -> Self {
        let backbone = BertBackbone::new(config, device);
        let lm_head = MaskedLMHead::new(config.d_model, config.vocab_size, device);
        Self { backbone, lm_head }
    }
}

impl<B: Backend> LmForward<B> for BertLm<B> {
    fn forward_lm(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.lm_head.forward(self.backbone.forward(input))
    }
}

#[derive(Module, Debug)]
struct MambaLm<B: Backend> {
    backbone: MambaBackbone<B>,
    lm_head: MaskedLMHead<B>,
}

impl<B: Backend> MambaLm<B> {
    fn new(config: &MambaBackboneConfig, device: &B::Device) -> Self {
        let backbone = MambaBackbone::new(config, device);
        let lm_head = MaskedLMHead::new(config.d_model, config.vocab_size, device);
        Self { backbone, lm_head }
    }
}

impl<B: Backend> LmForward<B> for MambaLm<B> {
    fn forward_lm(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.lm_head.forward(self.backbone.forward(input))
    }
}

#[derive(Module, Debug)]
struct IsaLm<B: Backend> {
    backbone: IsaBackbone<B>,
    lm_head: MaskedLMHead<B>,
}

impl<B: Backend> IsaLm<B> {
    fn new(config: &IsaBackboneConfig, device: &B::Device) -> Self {
        let backbone = IsaBackbone::new(config, device);
        let lm_head = MaskedLMHead::new(config.d_model, config.vocab_size, device);
        Self { backbone, lm_head }
    }
}

impl<B: Backend> LmForward<B> for IsaLm<B> {
    fn forward_lm(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.lm_head.forward(self.backbone.forward(input))
    }
}

// ==========================================
// Real training loop (autodiff + AdamW + cross-entropy)
// ==========================================

fn train_lm<M>(
    mut model: M,
    train_batches: &[LmBatch],
    val_batches: &[LmBatch],
    hp: &HyperParams,
    device: &TrainDevice,
) -> Result<(M, Vec<EpochMetrics>)>
where
    M: AutodiffModule<TrainBackend> + LmForward<TrainBackend>,
{
    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(hp.weight_decay as f32)
        .init();
    let criterion = CrossEntropyLossConfig::new()
        .with_pad_tokens(Some(vec![PAD_TOKEN_ID as usize]))
        .init(device);

    let mut history: Vec<EpochMetrics> = Vec::new();
    let mut initial_val_loss: Option<f64> = None;

    for epoch in 1..=hp.epochs {
        // --- Train pass over every real batch ---
        let mut train_loss_sum = 0.0;
        for batch in train_batches {
            let (input, targets) = batch_to_tensors(batch, device);
            let logits = model.forward_lm(input);
            let [batch_size, seq_len, vocab_size] = logits.dims();
            let loss = criterion.forward(
                logits.reshape([batch_size * seq_len, vocab_size]),
                targets,
            );
            let loss_val = loss.clone().into_scalar() as f64;
            train_loss_sum += loss_val;

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(hp.lr, model, grads);
        }
        let train_loss = train_loss_sum / train_batches.len() as f64;

        // --- Validation pass on the held-out 20% ---
        let mut val_loss_sum = 0.0;
        for batch in val_batches {
            let (input, targets) = batch_to_tensors(batch, device);
            let logits = model.forward_lm(input);
            let [batch_size, seq_len, vocab_size] = logits.dims();
            let loss = criterion.forward(
                logits.reshape([batch_size * seq_len, vocab_size]),
                targets,
            );
            val_loss_sum += loss.clone().into_scalar() as f64;
        }
        let val_loss = val_loss_sum / val_batches.len() as f64;

        history.push(EpochMetrics {
            epoch,
            train_loss,
            val_loss,
            train_perplexity: train_loss.exp(),
            val_perplexity: val_loss.exp(),
        });

        if initial_val_loss.is_none() {
            initial_val_loss = Some(val_loss);
        }
        if let Some(initial) = initial_val_loss {
            if val_loss > initial * (1.0 + hp.forgetting_threshold / 100.0) {
                println!(
                    "⚠️ [LEGO] Catastrophic forgetting alert on epoch {} — early stopping.",
                    epoch
                );
                break;
            }
        }
    }

    Ok((model, history))
}

/// Train the model on real batches, then persist a real checkpoint inside
/// `MODELS_DIR` using `NamedMpkFileRecorder`.
fn train_and_checkpoint<M>(
    model: M,
    train_batches: &[LmBatch],
    val_batches: &[LmBatch],
    hp: &HyperParams,
    checkpoint_path: &Path,
    checkpoint_key: &str,
    block_type: &str,
    device: &TrainDevice,
) -> Result<BlockTrainingResult>
where
    M: AutodiffModule<TrainBackend> + LmForward<TrainBackend>,
{
    let (model, epochs) = train_lm(model, train_batches, val_batches, hp, device)?;

    if let Some(parent) = checkpoint_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::default();
    model
        .save_file(checkpoint_path.to_path_buf(), &recorder)
        .map_err(|e| {
            anyhow!(
                "Failed to save checkpoint {}: {:?}",
                checkpoint_path.display(),
                e
            )
        })?;

    let best_val_loss = epochs
        .iter()
        .map(|metrics| metrics.val_loss)
        .fold(f64::INFINITY, f64::min);

    Ok(BlockTrainingResult {
        block_type: block_type.to_string(),
        checkpoint_path: checkpoint_path.to_path_buf(),
        checkpoint_key: checkpoint_key.to_string(),
        epochs,
        best_val_loss,
    })
}

// ==========================================
// Persistence + registry helpers
// ==========================================

/// Publish the finished artifact event to Redpanda.
pub async fn publish_registry_event(producer: &FutureProducer, event: &Value) -> Result<()> {
    let payload = serde_json::to_string(event)?;
    let key = event["run_id"].as_str().unwrap_or("unknown").to_string();
    let record = FutureRecord::to(MODEL_REGISTRY_TOPIC)
        .payload(payload.as_str())
        .key(key.as_str());

    producer
        .send(record, Duration::from_secs(5))
        .await
        .map_err(|(e, _)| {
            anyhow!(
                "Failed to publish {} event: {:?}",
                MODEL_REGISTRY_TOPIC,
                e
            )
        })?;
    Ok(())
}

async fn finalize_artifact(ctx: &TrainingContext, result: &BlockTrainingResult) -> Result<()> {
    // s3://{MINIO_MODELS_BUCKET}/{project_id}/{run_id}/<checkpoint>
    crate::s3::upload_artifact_to_s3(
        &ctx.models_bucket,
        &result.checkpoint_key,
        result.checkpoint_path.to_string_lossy().as_ref(),
        &ctx.s3_endpoint,
    )
    .await?;

    let event = serde_json::json!({
        "event": "model_registry_update",
        "project_id": ctx.project_id,
        "run_id": ctx.run_id,
        "block_type": result.block_type,
        "bucket": ctx.models_bucket,
        "key": result.checkpoint_key,
        "checkpoint_path": result.checkpoint_path.to_string_lossy(),
        "best_val_loss": result.best_val_loss,
        "train_loss": result.epochs.last().map(|m| m.train_loss),
        "val_loss": result.epochs.last().map(|m| m.val_loss),
        "epochs": result.epochs.iter().map(|m| m.epoch).collect::<Vec<_>>(),
    });

    publish_registry_event(&ctx.producer, &event).await
}

fn checkpoint_file_name(block_label: &str) -> String {
    format!("{}.mpk", block_label.to_ascii_lowercase())
}

fn checkpoint_key_for(ctx: &TrainingContext, block_label: &str) -> String {
    format!(
        "{}/{}/{}",
        ctx.project_id,
        ctx.run_id,
        checkpoint_file_name(block_label)
    )
}

fn checkpoint_path_for(ctx: &TrainingContext, block_label: &str) -> Result<PathBuf> {
    let models_dir = bgust_common::config::models_dir();
    std::fs::create_dir_all(&models_dir)?;
    crate::security::resolve_confined_path(&models_dir, &checkpoint_key_for(ctx, block_label))
}

/// Optional remote weights: anti-SSRF allowlist on the endpoint plus a
/// `MODELS_DIR`-confined download destination.
async fn setup_remote_weights(block_label: &str, config: &Value) -> Result<()> {
    let (bucket, key) = match (config["weights_bucket"].as_str(), config["weights_key"].as_str()) {
        (Some(bucket), Some(key)) => (bucket, key),
        _ => return Ok(()),
    };

    let endpoint = config["weights_endpoint"]
        .as_str()
        .map(|value| value.to_string())
        .unwrap_or_else(|| bgust_common::config::minio_endpoint().to_string());
    crate::security::validate_s3_endpoint(&endpoint)?;

    let models_dir = bgust_common::config::models_dir();
    std::fs::create_dir_all(&models_dir)?;
    let requested = config["weights_path"]
        .as_str()
        .map(|value| value.to_string())
        .unwrap_or_else(|| format!("{}/model.safetensors", block_label));
    let dest = crate::security::resolve_confined_path(&models_dir, &requested)?;

    println!(
        "📥 [LEGO: {}] Remote weights declared. Downloading from S3/MinIO...",
        block_label
    );
    crate::s3::download_weights_from_s3(
        bucket,
        key,
        dest.to_string_lossy().as_ref(),
        &endpoint,
    )
    .await
}

async fn log_epoch_metrics(
    mlflow: &MlflowClient,
    run_id: &str,
    block_label: &str,
    epochs: &[EpochMetrics],
) -> Result<()> {
    for metrics in epochs {
        mlflow
            .log_metric(
                run_id,
                &format!("{}_train_loss", block_label),
                metrics.train_loss,
                metrics.epoch as i64,
            )
            .await?;
        mlflow
            .log_metric(
                run_id,
                &format!("{}_val_loss", block_label),
                metrics.val_loss,
                metrics.epoch as i64,
            )
            .await?;
        mlflow
            .log_metric(
                run_id,
                &format!("{}_val_perplexity", block_label),
                metrics.val_perplexity,
                metrics.epoch as i64,
            )
            .await?;
    }
    Ok(())
}

async fn prepare_batches(
    df: &DataFrame,
    hp: &HyperParams,
) -> Result<(Vec<LmBatch>, Vec<LmBatch>)> {
    let df = df.clone();
    let batch_size = hp.batch_size;
    let max_seq_len = hp.max_seq_len;

    let (train, val) = tokio::task::spawn_blocking(move || -> Result<(Vec<LmBatch>, Vec<LmBatch>)> {
        let sequences = extract_token_sequences(&df)?;
        let (train_sequences, val_sequences) = split_train_val(sequences)?;
        let train = build_lm_batches(&train_sequences, batch_size, max_seq_len);
        let val = build_lm_batches(&val_sequences, batch_size, max_seq_len);
        Ok((train, val))
    })
    .await
    .map_err(|e| anyhow!("Dataset preparation task failed: {}", e))??;
    if train.is_empty() || val.is_empty() {
        return Err(anyhow!(
            "Empty train or val batches after the deterministic 80/20 split"
        ));
    }
    Ok((train, val))
}

/// Shared orchestration for every neural LEGO block: real training in a
/// blocking task, real metric logging, checkpoint upload + registry event.
async fn run_lm_training<F, M>(
    block_label: &str,
    config: &Value,
    df: &DataFrame,
    mlflow: &MlflowClient,
    ctx: &TrainingContext,
    device: &WgpuDevice,
    build_model: F,
) -> Result<()>
where
    F: FnOnce(&WgpuDevice) -> M + Send + 'static,
    M: AutodiffModule<TrainBackend> + LmForward<TrainBackend> + Send + 'static,
{
    setup_remote_weights(block_label, config).await?;

    let hp = hyperparams_from(config);
    mlflow
        .log_parameter(&ctx.run_id, &format!("{}_epochs", block_label), &hp.epochs.to_string())
        .await?;
    mlflow
        .log_parameter(&ctx.run_id, &format!("{}_lr", block_label), &hp.lr.to_string())
        .await?;

    let (train_batches, val_batches) = prepare_batches(df, &hp).await?;

    let checkpoint_path = checkpoint_path_for(ctx, block_label)?;
    let checkpoint_key = checkpoint_key_for(ctx, block_label);
    let device_for_task = device.clone();
    let hp_for_task = hp.clone();
    let path_for_task = checkpoint_path.clone();
    let key_for_task = checkpoint_key.clone();
    let label_for_task = block_label.to_string();

    // Heavy compute (tensor math + checkpoint serialization) stays off the
    // async runtime.
    let result = tokio::task::spawn_blocking(move || {
        let model = build_model(&device_for_task);
        train_and_checkpoint(
            model,
            &train_batches,
            &val_batches,
            &hp_for_task,
            &path_for_task,
            &key_for_task,
            &label_for_task,
            &device_for_task,
        )
    })
    .await
    .map_err(|e| anyhow!("Training task for '{}' failed: {}", block_label, e))??;

    log_epoch_metrics(mlflow, &ctx.run_id, block_label, &result.epochs).await?;
    finalize_artifact(ctx, &result).await?;

    println!(
        "🎉 [LEGO: {}] Training finished. Best val loss: {:.4}, checkpoint: {}",
        block_label,
        result.best_val_loss,
        result.checkpoint_path.display()
    );
    Ok(())
}

// ==========================================
// 1. Bloque LEGO: BERT (Deep Learning)
// ==========================================
pub struct BertBlock;

impl BertBlock {
    pub fn block_type(&self) -> &'static str {
        "BERT"
    }

    pub async fn execute(
        &self,
        config: &Value,
        df: &DataFrame,
        mlflow: &MlflowClient,
        ctx: &TrainingContext,
        device: &WgpuDevice,
    ) -> Result<()> {
        println!("🧱 [LEGO: BERT] Inicializando bloque de entrenamiento BERT...");

        let n_layers = config["n_layers"].as_i64().unwrap_or(4).max(1) as usize;
        let n_heads = config["n_heads"].as_i64().unwrap_or(4).max(1) as usize;
        let d_model = config["d_model"].as_i64().unwrap_or(256).max(1) as usize;
        let d_ff = config["d_ff"].as_i64().unwrap_or(1024).max(1) as usize;
        let vocab_size = config["vocab_size"].as_i64().unwrap_or(30522).max(1) as usize;
        let max_seq_len = config["max_seq_len"].as_i64().unwrap_or(512).max(1) as usize;
        let dropout = config["dropout"].as_f64().unwrap_or(0.1);

        run_lm_training("bert", config, df, mlflow, ctx, device, move |dev| {
            let model_config = BertBackboneConfig {
                n_layers,
                n_heads,
                d_model,
                d_ff,
                vocab_size,
                max_seq_len,
                dropout,
            };
            BertLm::<TrainBackend>::new(&model_config, dev)
        })
        .await
    }
}

// ==========================================
// 2. Bloque LEGO: Mamba (SSM)
// ==========================================
pub struct MambaBlock;

impl MambaBlock {
    pub fn block_type(&self) -> &'static str {
        "Mamba"
    }

    pub async fn execute(
        &self,
        config: &Value,
        df: &DataFrame,
        mlflow: &MlflowClient,
        ctx: &TrainingContext,
        device: &WgpuDevice,
    ) -> Result<()> {
        println!("🧱 [LEGO: Mamba] Inicializando bloque de entrenamiento Mamba (SSM)...");

        let n_layers = config["n_layers"].as_i64().unwrap_or(4).max(1) as usize;
        let d_model = config["d_model"].as_i64().unwrap_or(256).max(1) as usize;
        let d_state = config["d_state"].as_i64().unwrap_or(16).max(1) as usize;
        let vocab_size = config["vocab_size"].as_i64().unwrap_or(30522).max(1) as usize;

        run_lm_training("mamba", config, df, mlflow, ctx, device, move |dev| {
            let model_config = MambaBackboneConfig {
                n_layers,
                d_model,
                d_state,
                vocab_size,
            };
            MambaLm::<TrainBackend>::new(&model_config, dev)
        })
        .await
    }
}

// ==========================================
// 3. Bloque LEGO: ISA (Attention-Free Recurrent)
// ==========================================
pub struct IsaBlock;

impl IsaBlock {
    pub fn block_type(&self) -> &'static str {
        "ISA"
    }

    pub async fn execute(
        &self,
        config: &Value,
        df: &DataFrame,
        mlflow: &MlflowClient,
        ctx: &TrainingContext,
        device: &WgpuDevice,
    ) -> Result<()> {
        println!("🧱 [LEGO: ISA] Inicializando bloque de entrenamiento ISA (Attention-Free)...");

        let n_layers = config["n_layers"].as_i64().unwrap_or(4).max(1) as usize;
        let d_model = config["d_model"].as_i64().unwrap_or(256).max(1) as usize;
        let vocab_size = config["vocab_size"].as_i64().unwrap_or(30522).max(1) as usize;

        run_lm_training("isa", config, df, mlflow, ctx, device, move |dev| {
            let model_config = IsaBackboneConfig {
                n_layers,
                d_model,
                vocab_size,
            };
            IsaLm::<TrainBackend>::new(&model_config, dev)
        })
        .await
    }
}

// ==========================================
// 4. Bloque LEGO: DQN (Aprendizaje por Refuerzo)
// ==========================================
pub struct DqnBlock;

impl DqnBlock {
    pub fn block_type(&self) -> &'static str {
        "DQN"
    }

    pub async fn execute(
        &self,
        config: &Value,
        _df: &DataFrame,
        mlflow: &MlflowClient,
        ctx: &TrainingContext,
        _device: &WgpuDevice,
    ) -> Result<()> {
        println!("🧱 [LEGO: DQN] Optimizando agente de navegación (RL)...");

        let alpha = config["learning_rate"].as_f64().unwrap_or(0.1);
        let gamma = config["gamma"].as_f64().unwrap_or(0.9);
        let episodes = config["episodes"].as_i64().unwrap_or(100) as usize;

        let run_id = &ctx.run_id;
        mlflow.log_parameter(run_id, "dqn_alpha", &alpha.to_string()).await?;
        mlflow.log_parameter(run_id, "dqn_gamma", &gamma.to_string()).await?;

        let num_states = 5;
        let num_actions = 3;
        let mut q_table = vec![vec![0.0f64; num_actions]; num_states];
        let transitions = vec![
            (0, 0, 10.0, 1),
            (1, 0, -5.0, 2),
            (2, 2, 5.0, 0),
            (1, 1, 1.0, 0),
            (0, 1, -1.0, 0),
        ];

        for episode in 1..=episodes {
            let mut total_delta = 0.0;

            for &(s, a, r, s_next) in &transitions {
                let max_next_q = q_table[s_next].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let target = r + gamma * max_next_q;

                let old_q = q_table[s][a];
                let new_q = old_q + alpha * (target - old_q);
                q_table[s][a] = new_q;

                total_delta += (target - old_q).abs();
            }

            let epoch_loss = total_delta / transitions.len() as f64;

            if episode % 20 == 0 || episode == episodes {
                println!("📈 [LEGO: DQN] Episodio {}/{} - Pérdida Q: {:.6}", episode, episodes, epoch_loss);
                mlflow.log_metric(run_id, "dqn_q_loss", epoch_loss, episode as i64).await?;
            }
        }

        let avg_q = q_table.iter().flatten().sum::<f64>() / (num_states * num_actions) as f64;
        println!("🎉 [LEGO: DQN] Optimización de políticas completada. Promedio de tabla Q: {:.4}", avg_q);

        mlflow.log_metric(run_id, "dqn_average_q_value", avg_q, 1).await?;
        mlflow.set_tag(run_id, "dqn_status", "Success").await?;

        Ok(())
    }
}
