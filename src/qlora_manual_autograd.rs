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
        assert!(rank > 0, "QLoRA rank must be > 0");
        assert!(in_features > 0, "QLoRA in_features must be > 0");
        assert!(out_features > 0, "QLoRA out_features must be > 0");

        let scale = alpha / (rank as f64);
        // Deterministic asymmetric initialization centered on 0 and scaled by
        // 1/sqrt(in_features). Each (i, r) cell gets its own value so every rank
        // column receives an independent gradient (a constant matrix would make
        // all columns collapse to the same gradient).
        let init_scale = 1.0 / (in_features as f64).sqrt();
        let matrix_a = (0..in_features)
            .map(|i| {
                (0..rank)
                    .map(|r| deterministic_noise(i, r) * init_scale)
                    .collect()
            })
            .collect();
        // B is kept at exactly 0 so the adapter starts as an identity mapping.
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

/// Deterministic pseudo-random value in (-1, 1) derived from `(i, r)`.
///
/// No RNG state is involved: the same indices always yield the same value,
/// which keeps unit tests reproducible while destroying the column symmetry of
/// the adapter initialization.
fn deterministic_noise(i: usize, r: usize) -> f64 {
    const MASK: u64 = u64::MAX;
    let hi = ((i as u64) ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let lo = ((r as u64) ^ 0xC2B2_AE3D_27D4_EB4F).wrapping_mul(0x94D0_49BB_1331_11EB);
    let mut x = (hi ^ lo) & MASK;
    x ^= x >> 31;
    x = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    let unit = ((x >> 11) as f64) / ((1u64 << 53) as f64); // [0, 1)
    unit * 2.0 - 1.0 // (-1, 1)
}

pub fn run_qlora_step(
    input: &[Vec<f64>],
    base_weight: &[Vec<f64>],
    target: &[Vec<f64>],
    adapter: &mut QLoraAdapter,
    learning_rate: f64,
) -> Result<(f64, u128)> {
    // Fail-closed validation before any `base_weight[0]` / `matrix_b[0]` indexing.
    if input.is_empty() || base_weight.is_empty() || target.is_empty() {
        return Err(anyhow!("Empty input, base weights or target for QLoRA."));
    }
    if adapter.rank == 0 {
        return Err(anyhow!("QLoRA rank must be > 0."));
    }
    let in_features = base_weight.len();
    let out_features = base_weight[0].len();
    if out_features == 0 {
        return Err(anyhow!("Empty base weight rows for QLoRA."));
    }
    if adapter.matrix_a.len() != in_features
        || adapter.matrix_a.iter().any(|row| row.len() != adapter.rank)
    {
        return Err(anyhow!(
            "QLoRA matrix_a shape mismatch: expected [{}, {}].",
            in_features,
            adapter.rank
        ));
    }
    if adapter.matrix_b.len() != adapter.rank
        || adapter.matrix_b.iter().any(|row| row.len() != out_features)
    {
        return Err(anyhow!(
            "QLoRA matrix_b shape mismatch: expected [{}, {}].",
            adapter.rank,
            out_features
        ));
    }
    if input.len() != target.len() {
        return Err(anyhow!("Input and target batch sizes differ for QLoRA."));
    }
    for (b, (input_row, target_row)) in input.iter().zip(target.iter()).enumerate() {
        if input_row.len() != in_features {
            return Err(anyhow!(
                "Input row {} has {} features, expected {}.",
                b,
                input_row.len(),
                in_features
            ));
        }
        if target_row.len() != out_features {
            return Err(anyhow!(
                "Target row {} has {} outputs, expected {}.",
                b,
                target_row.len(),
                out_features
            ));
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_input() -> Vec<Vec<f64>> {
        vec![
            vec![1.0, 0.5, 0.2, 0.1],
            vec![0.2, 0.8, 0.1, 0.4],
            vec![0.6, 0.1, 0.9, 0.3],
        ]
    }

    fn fixture_base_weight() -> Vec<Vec<f64>> {
        vec![
            vec![0.1, 0.2, 0.3],
            vec![0.4, 0.3, 0.2],
            vec![0.2, 0.2, 0.2],
            vec![0.1, 0.1, 0.1],
        ]
    }

    fn fixture_target() -> Vec<Vec<f64>> {
        vec![
            vec![0.5, 0.4, 0.3],
            vec![0.8, 0.2, 0.1],
            vec![0.1, 0.7, 0.2],
        ]
    }

    #[test]
    fn matrix_a_columns_are_asymmetric() {
        let adapter = QLoraAdapter::new(5, 3, 4, 2.0);
        assert!(adapter.rank >= 2);

        for r0 in 0..adapter.rank {
            for r1 in (r0 + 1)..adapter.rank {
                let col0: Vec<f64> = adapter.matrix_a.iter().map(|row| row[r0]).collect();
                let col1: Vec<f64> = adapter.matrix_a.iter().map(|row| row[r1]).collect();
                assert_ne!(
                    col0, col1,
                    "rank columns {} and {} must not collapse to the same gradient",
                    r0, r1
                );
            }
        }
    }

    #[test]
    fn matrix_b_starts_at_zero() {
        let adapter = QLoraAdapter::new(5, 3, 4, 2.0);
        for row in &adapter.matrix_b {
            for value in row {
                assert_eq!(*value, 0.0);
            }
        }
    }

    #[test]
    fn run_qlora_step_reduces_loss_over_20_steps() {
        let mut adapter = QLoraAdapter::new(4, 3, 2, 2.0);
        let input = fixture_input();
        let base_weight = fixture_base_weight();
        let target = fixture_target();

        let mut first_loss = 0.0f64;
        let mut last_loss = 0.0f64;
        for step in 0..20 {
            let (loss, _duration_ms) =
                run_qlora_step(&input, &base_weight, &target, &mut adapter, 0.05)
                    .expect("QLoRA step must succeed");
            if step == 0 {
                first_loss = loss;
            }
            last_loss = loss;
        }

        assert!(
            last_loss < first_loss,
            "loss must strictly decrease over 20 steps: initial={:.6}, final={:.6}",
            first_loss,
            last_loss
        );
    }

    #[test]
    fn run_qlora_step_rejects_empty_and_invalid_shapes() {
        let mut adapter = QLoraAdapter::new(4, 3, 2, 2.0);
        let input = fixture_input();
        let base_weight = fixture_base_weight();
        let target = fixture_target();

        assert!(run_qlora_step(&[], &base_weight, &target, &mut adapter, 0.05).is_err());
        assert!(run_qlora_step(&input, &[], &target, &mut adapter, 0.05).is_err());
        assert!(run_qlora_step(&input, &base_weight, &[], &mut adapter, 0.05).is_err());

        let bad_base = vec![vec![0.1, 0.2, 0.3], vec![0.1, 0.2, 0.3]]; // 2 rows != 4 features
        assert!(run_qlora_step(&input, &bad_base, &target, &mut adapter, 0.05).is_err());
    }

    #[test]
    fn deterministic_noise_is_asymmetric_and_centered() {
        let mut sum = 0.0f64;
        let mut values = Vec::new();
        for i in 0..32 {
            for r in 0..4 {
                let v = deterministic_noise(i, r);
                assert!(v > -1.0 && v < 1.0);
                sum += v;
                values.push(v);
            }
        }
        // Centered around 0.
        assert!(sum.abs() < values.len() as f64 * 0.25);
        // Not constant.
        assert!(values.iter().any(|v| *v != values[0]));
    }
}
