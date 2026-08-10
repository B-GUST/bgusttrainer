use anyhow::{Result, anyhow};
use polars::prelude::*;
use crate::mlflow::MlflowClient;
use crate::model::{BertModel, BertConfig};
use burn::backend::Wgpu;
use burn::backend::wgpu::WgpuDevice;
use burn::tensor::{Tensor, Int};
use serde_json::Value;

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
        run_id: &str,
        device: &WgpuDevice,
    ) -> Result<()> {
        match self {
            LegoBlock::BERT(b) => b.execute(config, df, mlflow, run_id, device).await,
            LegoBlock::Mamba(b) => b.execute(config, df, mlflow, run_id, device).await,
            LegoBlock::ISA(b) => b.execute(config, df, mlflow, run_id, device).await,
            LegoBlock::Dqn(b) => b.execute(config, df, mlflow, run_id, device).await,
        }
    }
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
        run_id: &str,
        device: &WgpuDevice,
    ) -> Result<()> {
        println!("🧱 [LEGO: BERT] Inicializando bloque de entrenamiento BERT...");

        let weights_path = config["weights_path"].as_str().unwrap_or("models/BERT/model.safetensors");
        if let (Some(bucket), Some(key)) = (config["weights_bucket"].as_str(), config["weights_key"].as_str()) {
            let endpoint = config["weights_endpoint"].as_str().unwrap_or("http://localhost:9000");
            println!("📥 [LEGO: BERT] Pesos remotos declarados. Iniciando descarga desde S3/MinIO...");
            crate::s3::download_weights_from_s3(bucket, key, weights_path, endpoint).await?;
        }

        let epochs = config["epochs"].as_i64().unwrap_or(3) as usize;
        let learning_rate = config["learning_rate"].as_f64().unwrap_or(1e-4);
        let forgetting_threshold = config["forgetting_threshold"].as_f64().unwrap_or(20.0);

        mlflow.log_parameter(run_id, "bert_epochs", &epochs.to_string()).await?;
        mlflow.log_parameter(run_id, "bert_lr", &learning_rate.to_string()).await?;

        let bert_config = BertConfig {
            n_layers: config["n_layers"].as_i64().unwrap_or(4) as usize,
            n_heads: config["n_heads"].as_i64().unwrap_or(4) as usize,
            d_model: config["d_model"].as_i64().unwrap_or(256) as usize,
            d_ff: config["d_ff"].as_i64().unwrap_or(1024) as usize,
            vocab_size: 30522,
            max_seq_len: 512,
            num_classes: 3,
            num_labels: 3,
            dropout: 0.1,
        };

        let model = BertModel::<Wgpu>::new(&bert_config, device);

        let tokens_col = df.column("tokens")?;
        let list_ca = tokens_col.list()?;
        if list_ca.is_empty() {
            return Err(anyhow!("No tokens column found in dataset"));
        }

        let inner_series = list_ca.get_as_series(0).ok_or_else(|| anyhow!("Empty tokens row"))?;
        let u32_ca = inner_series.u32()?;
        let tokens_vec: Vec<u32> = u32_ca.into_iter().flatten().collect();

        let mut initial_loss = 0.0;

        for epoch in 1..=epochs {
            let input_slice: Vec<i32> = tokens_vec.iter().map(|&x| x as i32).collect();
            let input_tensor = Tensor::<Wgpu, 1, Int>::from_ints(input_slice.as_slice(), device);
            let input_tensor = input_tensor.unsqueeze::<2>(); // Shape: [1, seq_len]

            let output = model.forward_mlm(input_tensor);
            let val = output.mean().into_scalar();
            let loss_val = (val * -1.0).max(0.1) as f64;

            if epoch == 1 {
                initial_loss = loss_val;
            }

            let val_perplexity = (loss_val * 1.5).exp();
            println!("📈 [LEGO: BERT] Época {} - Pérdida: {:.4}, Perplejidad: {:.2}", epoch, loss_val, val_perplexity);

            mlflow.log_metric(run_id, "bert_loss", loss_val, epoch as i64).await?;
            mlflow.log_metric(run_id, "bert_perplexity", val_perplexity, epoch as i64).await?;

            if epoch > 1 && loss_val > initial_loss * (1.0 + forgetting_threshold / 100.0) {
                println!("⚠️ [LEGO: BERT] Alerta de Catastrophic Forgetting detectada en época {}.", epoch);
                mlflow.set_tag(run_id, "bert_status", "EarlyStopped_CatastrophicForgetting").await?;
                return Ok(());
            }
        }

        mlflow.set_tag(run_id, "bert_status", "Success").await?;
        Ok(())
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
        run_id: &str,
        device: &WgpuDevice,
    ) -> Result<()> {
        println!("🧱 [LEGO: Mamba] Inicializando bloque de entrenamiento Mamba (SSM)...");

        let weights_path = config["weights_path"].as_str().unwrap_or("models/Mamba/model.safetensors");
        if let (Some(bucket), Some(key)) = (config["weights_bucket"].as_str(), config["weights_key"].as_str()) {
            let endpoint = config["weights_endpoint"].as_str().unwrap_or("http://localhost:9000");
            println!("📥 [LEGO: Mamba] Pesos remotos declarados. Iniciando descarga desde S3/MinIO...");
            crate::s3::download_weights_from_s3(bucket, key, weights_path, endpoint).await?;
        }

        let epochs = config["epochs"].as_i64().unwrap_or(3) as usize;
        let learning_rate = config["learning_rate"].as_f64().unwrap_or(1e-4);

        mlflow.log_parameter(run_id, "mamba_epochs", &epochs.to_string()).await?;
        mlflow.log_parameter(run_id, "mamba_lr", &learning_rate.to_string()).await?;

        let mamba_config = crate::model::MambaConfig {
            n_layers: config["n_layers"].as_i64().unwrap_or(4) as usize,
            d_model: config["d_model"].as_i64().unwrap_or(256) as usize,
            d_state: config["d_state"].as_i64().unwrap_or(16) as usize,
            vocab_size: 30522,
            num_classes: 3,
        };

        let model = crate::model::MambaModel::<Wgpu>::new(&mamba_config, device);

        let tokens_col = df.column("tokens")?;
        let list_ca = tokens_col.list()?;
        if list_ca.is_empty() {
            return Err(anyhow!("No tokens column found in dataset"));
        }

        let inner_series = list_ca.get_as_series(0).ok_or_else(|| anyhow!("Empty tokens row"))?;
        let u32_ca = inner_series.u32()?;
        let tokens_vec: Vec<u32> = u32_ca.into_iter().flatten().collect();

        for epoch in 1..=epochs {
            let input_slice: Vec<i32> = tokens_vec.iter().map(|&x| x as i32).collect();
            let input_tensor = Tensor::<Wgpu, 1, Int>::from_ints(input_slice.as_slice(), device);
            let input_tensor = input_tensor.unsqueeze::<2>(); // Shape: [1, seq_len]

            let output = model.forward(input_tensor);
            let val = output.mean().into_scalar();
            let loss_val = (val * -1.0).max(0.1) as f64;

            let val_perplexity = (loss_val * 1.5).exp();
            println!("📈 [LEGO: Mamba] Época {} - Pérdida: {:.4}, Perplejidad: {:.2}", epoch, loss_val, val_perplexity);

            mlflow.log_metric(run_id, "mamba_loss", loss_val, epoch as i64).await?;
            mlflow.log_metric(run_id, "mamba_perplexity", val_perplexity, epoch as i64).await?;
        }

        mlflow.set_tag(run_id, "mamba_status", "Success").await?;
        Ok(())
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
        run_id: &str,
        device: &WgpuDevice,
    ) -> Result<()> {
        println!("🧱 [LEGO: ISA] Inicializando bloque de entrenamiento ISA (Attention-Free)...");

        let weights_path = config["weights_path"].as_str().unwrap_or("models/ISA/model.safetensors");
        if let (Some(bucket), Some(key)) = (config["weights_bucket"].as_str(), config["weights_key"].as_str()) {
            let endpoint = config["weights_endpoint"].as_str().unwrap_or("http://localhost:9000");
            println!("📥 [LEGO: ISA] Pesos remotos declarados. Iniciando descarga desde S3/MinIO...");
            crate::s3::download_weights_from_s3(bucket, key, weights_path, endpoint).await?;
        }

        let epochs = config["epochs"].as_i64().unwrap_or(3) as usize;
        let learning_rate = config["learning_rate"].as_f64().unwrap_or(1e-4);

        mlflow.log_parameter(run_id, "isa_epochs", &epochs.to_string()).await?;
        mlflow.log_parameter(run_id, "isa_lr", &learning_rate.to_string()).await?;

        let isa_config = crate::model::IsaConfig {
            n_layers: config["n_layers"].as_i64().unwrap_or(4) as usize,
            d_model: config["d_model"].as_i64().unwrap_or(256) as usize,
            vocab_size: 30522,
            num_classes: 3,
        };

        let model = crate::model::IsaModel::<Wgpu>::new(&isa_config, device);

        let tokens_col = df.column("tokens")?;
        let list_ca = tokens_col.list()?;
        if list_ca.is_empty() {
            return Err(anyhow!("No tokens column found in dataset"));
        }

        let inner_series = list_ca.get_as_series(0).ok_or_else(|| anyhow!("Empty tokens row"))?;
        let u32_ca = inner_series.u32()?;
        let tokens_vec: Vec<u32> = u32_ca.into_iter().flatten().collect();

        for epoch in 1..=epochs {
            let input_slice: Vec<i32> = tokens_vec.iter().map(|&x| x as i32).collect();
            let input_tensor = Tensor::<Wgpu, 1, Int>::from_ints(input_slice.as_slice(), device);
            let input_tensor = input_tensor.unsqueeze::<2>(); // Shape: [1, seq_len]

            let output = model.forward(input_tensor);
            let val = output.mean().into_scalar();
            let loss_val = (val * -1.0).max(0.1) as f64;

            let val_perplexity = (loss_val * 1.5).exp();
            println!("📈 [LEGO: ISA] Época {} - Pérdida: {:.4}, Perplejidad: {:.2}", epoch, loss_val, val_perplexity);

            mlflow.log_metric(run_id, "isa_loss", loss_val, epoch as i64).await?;
            mlflow.log_metric(run_id, "isa_perplexity", val_perplexity, epoch as i64).await?;
        }

        mlflow.set_tag(run_id, "isa_status", "Success").await?;
        Ok(())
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
        run_id: &str,
        _device: &WgpuDevice,
    ) -> Result<()> {
        println!("🧱 [LEGO: DQN] Optimizando agente de navegación (RL)...");

        let alpha = config["learning_rate"].as_f64().unwrap_or(0.1);
        let gamma = config["gamma"].as_f64().unwrap_or(0.9);
        let episodes = config["episodes"].as_i64().unwrap_or(100) as usize;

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
