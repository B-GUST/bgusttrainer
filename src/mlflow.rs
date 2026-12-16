use serde::Serialize;
use anyhow::Result;
use reqwest::Client;
use std::time::Duration;

/// Hard timeout for every MLflow HTTP call.
const MLFLOW_REQUEST_TIMEOUT_SECS: u64 = 15;

pub struct MlflowClient {
    client: Client,
    base_url: String,
}

#[derive(Serialize)]
struct CreateRun {
    experiment_id: String,
    start_time: i64,
}

impl MlflowClient {
    pub fn new(url: &str) -> Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(MLFLOW_REQUEST_TIMEOUT_SECS))
            .build()?;
        Ok(Self {
            client,
            base_url: url.to_string(),
        })
    }

    pub async fn create_run(&self, experiment_id: &str) -> Result<String> {
        let url = format!("{}/api/2.0/mlflow/runs/create", self.base_url);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_millis() as i64;
        
        let body = CreateRun {
            experiment_id: experiment_id.to_string(),
            start_time: now,
        };

        let res = self.client.post(&url)
            .json(&body)
            .send().await?
            .json::<serde_json::Value>().await?;

        Ok(res["run"]["info"]["run_id"].as_str().unwrap_or_default().to_string())
    }

    pub async fn log_parameter(&self, run_id: &str, key: &str, value: &str) -> Result<()> {
        let url = format!("{}/api/2.0/mlflow/runs/log-parameter", self.base_url);
        let body = serde_json::json!({
            "run_id": run_id,
            "key": key,
            "value": value,
        });

        self.client.post(&url)
            .json(&body)
            .send().await?
            .error_for_status()?;
        Ok(())
    }

    pub async fn set_tag(&self, run_id: &str, key: &str, value: &str) -> Result<()> {
        let url = format!("{}/api/2.0/mlflow/runs/set-tag", self.base_url);
        let body = serde_json::json!({
            "run_id": run_id,
            "key": key,
            "value": value,
        });

        self.client.post(&url)
            .json(&body)
            .send().await?
            .error_for_status()?;
        Ok(())
    }

    pub async fn log_metric(&self, run_id: &str, key: &str, value: f64, step: i64) -> Result<()> {
        let url = format!("{}/api/2.0/mlflow/runs/log-metric", self.base_url);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_millis() as i64;

        let body = serde_json::json!({
            "run_id": run_id,
            "key": key,
            "value": value,
            "timestamp": now,
            "step": step,
        });

        self.client.post(&url)
            .json(&body)
            .send().await?
            .error_for_status()?;
        Ok(())
    }
}
