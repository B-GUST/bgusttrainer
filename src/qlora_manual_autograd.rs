use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// QLoRA adapter matrices representation (Rank `r`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QLoraAdapter {
    pub matrix_a: Vec<Vec<f64>>, // Shape: [in_features, rank]
    pub matrix_b: Vec<Vec<f64>>, // Shape: [rank, out_features]
    pub rank: usize,
    pub alpha: f64,
    pub scale: f64,
}

impl QLoraAdapter {
    pub fn new(in_features: usize, out_features: usize, rank: usize, alpha: f64) -> Self {
        let scale = alpha / (rank as f64);
        // Initialization: A ~ N(0, 1/r), B = 0
        let matrix_a = vec![vec![0.01f64; rank]; in_features];
        let matrix_b = vec![vec![0.0f64; out_features]; rank];
        Self {
            matrix_a,
            matrix_b,
            rank,
            alpha,
            scale,
        }
    }

    /// Unsloth-style manual forward pass: Y = X * W0 + scale * (X * A * B)
    pub fn forward(&self, input: &[Vec<f64>], base_weight: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let batch_size = input.len();
        let in_features = base_weight.len();
        let out_features = base_weight[0].len();

        let mut output = vec![vec![0.0f64; out_features]; batch_size];

        // 1. Base model projection: X * W0
        for b in 0..batch_size {
            for o in 0..out_features {
                let mut sum = 0.0;
                for i in 0..in_features {
                    sum += input[b][i] * base_weight[i][o];
                }
                output[b][o] = sum;
            }
        }

        // 2. LoRA Adapter forward pass: scale * (X * A * B)
        for b in 0..batch_size {
            // Intermediate = X * A [rank]
            let mut x_a = vec![0.0f64; self.rank];
            for r in 0..self.rank {
                let mut sum = 0.0;
                for i in 0..in_features {
                    sum += input[b][i] * self.matrix_a[i][r];
                }
                x_a[r] = sum;
            }

            // Delta = x_a * B [out_features]
            for o in 0..out_features {
                let mut sum = 0.0;
                for r in 0..self.rank {
                    sum += x_a[r] * self.matrix_b[r][o];
                }
                output[b][o] += self.scale * sum;
            }
        }

        output
    }

    /// Unsloth-style manual backward pass: Derives analytical gradients dL/dA and dL/dB directly
    pub fn manual_backward(
        &mut self,
        input: &[Vec<f64>],
        grad_output: &[Vec<f64>],
        learning_rate: f64,
    ) -> (f64, u128) {
        let start = Instant::now();
        let batch_size = input.len();
        let in_features = self.matrix_a.len();
        let out_features = self.matrix_b[0].len();

        let mut grad_a = vec![vec![0.0f64; self.rank]; in_features];
        let mut grad_b = vec![vec![0.0f64; out_features]; self.rank];
        let mut loss_sum = 0.0;

        for b in 0..batch_size {
            // Compute X * A [rank]
            let mut x_a = vec![0.0f64; self.rank];
            for r in 0..self.rank {
                let mut sum = 0.0;
                for i in 0..in_features {
                    sum += input[b][i] * self.matrix_a[i][r];
                }
                x_a[r] = sum;
            }

            // Accumulate grad_B = (X * A)^T * grad_output * scale
            for r in 0..self.rank {
                for o in 0..out_features {
                    let g = grad_output[b][o];
                    grad_b[r][o] += self.scale * x_a[r] * g;
                    loss_sum += g * g;
                }
            }

            // Accumulate grad_A = X^T * (grad_output * B^T) * scale
            for i in 0..in_features {
                for r in 0..self.rank {
                    let mut b_grad_sum = 0.0;
                    for o in 0..out_features {
                        b_grad_sum += grad_output[b][o] * self.matrix_b[r][o];
                    }
                    grad_a[i][r] += self.scale * input[b][i] * b_grad_sum;
                }
            }
        }

        // Apply gradient descent update to adapter matrices A and B (base model remains frozen)
        for i in 0..in_features {
            for r in 0..self.rank {
                self.matrix_a[i][r] -= learning_rate * (grad_a[i][r] / batch_size as f64);
            }
        }
        for r in 0..self.rank {
            for o in 0..out_features {
                self.matrix_b[r][o] -= learning_rate * (grad_b[r][o] / batch_size as f64);
            }
        }

        let elapsed = start.elapsed().as_millis();
        (loss_sum / (batch_size * out_features) as f64, elapsed)
    }
}

pub fn run_qlora_step(
    input: &[Vec<f64>],
    base_weight: &[Vec<f64>],
    target: &[Vec<f64>],
    adapter: &mut QLoraAdapter,
    learning_rate: f64,
) -> Result<(f64, u128)> {
    if input.is_empty() || base_weight.is_empty() {
        return Err(anyhow!("Empty input or base weights for QLoRA."));
    }

    let predictions = adapter.forward(input, base_weight);
    let mut grad_output = vec![vec![0.0f64; target[0].len()]; target.len()];

    for b in 0..target.len() {
        for o in 0..target[0].len() {
            grad_output[b][o] = predictions[b][o] - target[b][o];
        }
    }

    let (loss, duration) = adapter.manual_backward(input, &grad_output, learning_rate);
    Ok((loss, duration))
}
