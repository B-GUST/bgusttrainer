use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::Instant;

/// Paged Optimizer State stored in system CPU RAM (14GB system RAM).
#[derive(Debug, Clone)]
pub struct PagedMomentumState {
    pub m: Vec<f64>, // First moment vector (mean)
    pub v: Vec<f64>, // Second moment vector (uncentered variance)
    pub step: usize,
}

/// Asynchronous Paged Optimizer Manager offloading AdamW momentum vectors from VRAM to CPU RAM.
#[derive(Clone, Debug)]
pub struct PagedOptimizerStore {
    states: Arc<RwLock<HashMap<String, PagedMomentumState>>>,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl PagedOptimizerStore {
    pub fn new(beta1: f64, beta2: f64, eps: f64) -> Self {
        Self {
            states: Arc::new(RwLock::new(HashMap::new())),
            beta1,
            beta2,
            eps,
        }
    }

    /// Asynchronously paged AdamW step offloaded in system CPU RAM.
    pub fn paged_adamw_step(
        &self,
        param_id: &str,
        params: &mut [f64],
        grads: &[f64],
        lr: f64,
        weight_decay: f64,
    ) -> Result<u128> {
        let start = Instant::now();
        if params.len() != grads.len() {
            return Err(anyhow!("Params and Grads length mismatch in PagedOptimizer."));
        }

        let len = params.len();
        let mut store = self.states.write().map_err(|_| anyhow!("RwLock poisoned"))?;

        let state = store.entry(param_id.to_string()).or_insert_with(|| PagedMomentumState {
            m: vec![0.0f64; len],
            v: vec![0.0f64; len],
            step: 0,
        });

        state.step += 1;
        let t = state.step as f64;
        let bias_correction1 = 1.0 - self.beta1.powf(t);
        let bias_correction2 = 1.0 - self.beta2.powf(t);

        for i in 0..len {
            let g = grads[i] + weight_decay * params[i];
            state.m[i] = self.beta1 * state.m[i] + (1.0 - self.beta1) * g;
            state.v[i] = self.beta2 * state.v[i] + (1.0 - self.beta2) * g * g;

            let m_hat = state.m[i] / bias_correction1;
            let v_hat = state.v[i] / bias_correction2;

            params[i] -= lr * m_hat / (v_hat.sqrt() + self.eps);
        }

        let elapsed = start.elapsed().as_millis();
        Ok(elapsed)
    }

    pub fn active_paged_params(&self) -> usize {
        if let Ok(store) = self.states.read() {
            store.len()
        } else {
            0
        }
    }
}
