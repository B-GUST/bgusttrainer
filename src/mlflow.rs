use serde::{Serialize, Deserialize};
use anyhow::Result;
use reqwest::Client;

pub struct MlflowClient {
    client: Client,
    base_url: String,
}

#[derive(Serialize)]
struct CreateRun {
    experiment_id: String,
    start_time: i64,
}

#[derive(Deserialize)]
struct RunResponse {
    run: RunInfo,
}

#[derive(Deserialize)]
struct RunInfo {
    info: Info,
}

#[derive(Deserialize)]
struct Info {
    run_id: String,
}

impl MlflowClient {
    pub fn new(url: &str) -> Self {
        Self {
            client: Client::new(),
            base_url: url.to_string(),
        }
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
}
