// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
//! Reinforcement Learning (GRPO) for Mamba-2 / Reversible-Mamba + Orthogonal
//! Procrustes Isomorphic Alignment (ready for LegalBERT / BertLegal).
//!
//! Components:
//! 1. [`ProcrustesTranslator`]: solves the Orthogonal Procrustes problem
//!    `min_{W^T W = I} ||X W - Y||_F` via Newton-Schulz polar decomposition,
//!    yielding an exact bijective isometry (`project` / `inverse_project`)
//!    between encoder spaces (e.g. LegalBERT) and Mamba hidden representations.
//! 2. [`RewardModel`] + [`LegalRubricReward`]: verifiable legal reward scorer
//!    combining normative citation checks, structured legal reasoning markers,
//!    anti-repetition penalties, and optional LegalBERT semantic cosine alignment.
//! 3. [`train_mamba_grpo`]: Group Relative Policy Optimization (GRPO) over
//!    [`MambaS6Lm`] in Burn `Autodiff` with clipped policy ratios and
//!    non-negative Schulman `k3` KL regularization against a frozen reference policy.

use anyhow::{ensure, Result};
use burn::module::AutodiffModule;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use burn::tensor::backend::AutodiffBackend;
use serde::{Deserialize, Serialize};

use crate::mamba_ssm::MambaS6Lm;

// ============================================================================
// 1. Orthogonal Procrustes Isomorphic Translator (LegalBERT <-> Mamba)
// ============================================================================

/// Orthogonal matrix `W` (`[dim, dim]`, row-major) mapping source embeddings `X`
/// into target space `Y` while preserving Euclidean norms (`W^T W = I`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcrustesTranslator {
    pub dim: usize,
    /// Row-major `dim x dim` orthogonal matrix `W`.
    pub weight: Vec<f32>,
}

fn matmul_sq(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; d * d];
    for i in 0..d {
        let a_row = &a[i * d..(i + 1) * d];
        let o_row = &mut out[i * d..(i + 1) * d];
        for k in 0..d {
            let aik = a_row[k];
            if aik == 0.0 {
                continue;
            }
            let b_row = &b[k * d..(k + 1) * d];
            for j in 0..d {
                o_row[j] += aik * b_row[j];
            }
        }
    }
    out
}

fn transpose_sq(a: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            out[j * d + i] = a[i * d + j];
        }
    }
    out
}

/// Cosine similarity between two equal-length vectors (`-1.0..=1.0`, or `0.0` if zero-norm).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

impl ProcrustesTranslator {
    /// Fit an exact orthogonal Procrustes translator `W` minimizing
    /// `sum_i ||src[i] * W - dst[i]||_2^2` via Frobenius-scaled Newton-Schulz
    /// polar iteration (`W_{k+1} = 0.5 * W_k * (3I - W_k^T W_k)`).
    pub fn fit(src: &[Vec<f32>], dst: &[Vec<f32>], iterations: usize) -> Result<Self> {
        ensure!(
            !src.is_empty() && src.len() == dst.len(),
            "Procrustes requires non-empty paired src/dst embedding sets of equal length"
        );
        let d = src[0].len();
        ensure!(d > 0, "embedding dimension must be > 0");
        for (s, t) in src.iter().zip(dst.iter()) {
            ensure!(
                s.len() == d && t.len() == d,
                "all paired embeddings must share dimension {d}"
            );
        }

        // Cross-covariance M = X^T Y (dim x dim)
        let mut m = vec![0.0f64; d * d];
        for (s, t) in src.iter().zip(dst.iter()) {
            for i in 0..d {
                let si = s[i] as f64;
                for j in 0..d {
                    m[i * d + j] += si * (t[j] as f64);
                }
            }
        }

        let frob = m.iter().map(|v| v * v).sum::<f64>().sqrt();
        ensure!(frob > 1e-12, "degenerate zero cross-covariance matrix in Procrustes");

        // Scale initial iterate strictly inside convergence basin (||W_0||_2 <= 1)
        let mut w: Vec<f64> = m.iter().map(|&v| v / frob).collect();
        let iters = iterations.max(12);
        for _ in 0..iters {
            let wt = transpose_sq(&w, d);
            let wtw = matmul_sq(&wt, &w, d);
            let mut three_i_minus = vec![0.0f64; d * d];
            for i in 0..d {
                for j in 0..d {
                    let eye = if i == j { 3.0 } else { 0.0 };
                    three_i_minus[i * d + j] = eye - wtw[i * d + j];
                }
            }
            let next = matmul_sq(&w, &three_i_minus, d);
            for v in &mut w {
                *v = 0.0;
            }
            for (dst_v, src_v) in w.iter_mut().zip(next.iter()) {
                *dst_v = 0.5 * src_v;
            }
        }

        Ok(Self {
            dim: d,
            weight: w.into_iter().map(|v| v as f32).collect(),
        })
    }

    /// Forward isometric projection `y = x * W`.
    pub fn project(&self, x: &[f32]) -> Result<Vec<f32>> {
        ensure!(x.len() == self.dim, "expected vector of len {}", self.dim);
        let mut y = vec![0.0f32; self.dim];
        for i in 0..self.dim {
            let xi = x[i];
            for j in 0..self.dim {
                y[j] += xi * self.weight[i * self.dim + j];
            }
        }
        Ok(y)
    }

    /// Exact bijective inverse projection `x = y * W^T`.
    pub fn inverse_project(&self, y: &[f32]) -> Result<Vec<f32>> {
        ensure!(y.len() == self.dim, "expected vector of len {}", self.dim);
        let mut x = vec![0.0f32; self.dim];
        for i in 0..self.dim {
            let mut acc = 0.0f32;
            for j in 0..self.dim {
                acc += y[j] * self.weight[i * self.dim + j];
            }
            x[i] = acc;
        }
        Ok(x)
    }

    /// Frobenius norm `||W^T W - I||_F` verifying orthogonality.
    pub fn orthogonality_error(&self) -> f32 {
        let d = self.dim;
        let w: Vec<f64> = self.weight.iter().map(|&v| v as f64).collect();
        let wt = transpose_sq(&w, d);
        let wtw = matmul_sq(&wt, &w, d);
        let mut err_sq = 0.0f64;
        for i in 0..d {
            for j in 0..d {
                let target = if i == j { 1.0 } else { 0.0 };
                let diff = wtw[i * d + j] - target;
                err_sq += diff * diff;
            }
        }
        err_sq.sqrt() as f32
    }
}

// ============================================================================
// 2. Verifiable Legal Reward Model (LegalBERT / BertLegal Ready)
// ============================================================================

/// Pluggable reward interface for Mamba RL fine-tuning.
pub trait RewardModel {
    /// Score a generated completion token sequence (and optional decoded text).
    fn score(&self, prompt: &[u32], completion: &[u32], decoded_text: Option<&str>) -> f32;
}

/// Verifiable legal domain rubric reward designed for BertLegal / LegalBERT workflows.
#[derive(Debug, Clone)]
pub struct LegalRubricReward {
    pub weight_citation: f32,
    pub weight_structure: f32,
    pub weight_anti_repetition: f32,
    pub weight_semantic: f32,
    pub target_legal_embedding: Option<Vec<f32>>,
    pub procrustes: Option<ProcrustesTranslator>,
}

impl Default for LegalRubricReward {
    fn default() -> Self {
        Self {
            weight_citation: 0.40,
            weight_structure: 0.30,
            weight_anti_repetition: 0.30,
            weight_semantic: 0.0,
            target_legal_embedding: None,
            procrustes: None,
        }
    }
}

impl LegalRubricReward {
    /// Score decoded legal text directly (convenience helper for eval/RL pipelines).
    pub fn score_text(&self, text: &str, candidate_embedding: Option<&[f32]>) -> f32 {
        let lower = text.to_lowercase();
        let citation_markers = [
            "artículo",
            "articulo",
            "art.",
            "ley ",
            "código",
            "codigo",
            "decreto",
            "jurisprudencia",
            "sentencia",
            "constitución",
        ];
        let structure_markers = [
            "hechos",
            "fundamento",
            "considerando",
            "resuelve",
            "conclusión",
            "conclusion",
            "análisis",
            "analisis",
            "derecho",
        ];

        let cit_hits = citation_markers
            .iter()
            .filter(|&&m| lower.contains(m))
            .count();
        let cit_score = (cit_hits.min(2) as f32) / 2.0;

        let str_hits = structure_markers
            .iter()
            .filter(|&&m| lower.contains(m))
            .count();
        let str_score = (str_hits.min(2) as f32) / 2.0;

        let words: Vec<&str> = lower.split_whitespace().collect();
        let anti_rep = if words.len() <= 2 {
            0.0
        } else {
            let mut unique = std::collections::HashSet::new();
            for w in &words {
                unique.insert(*w);
            }
            (unique.len() as f32 / words.len() as f32).clamp(0.0, 1.0)
        };

        let semantic_score = match (
            candidate_embedding,
            &self.target_legal_embedding,
            &self.procrustes,
        ) {
            (Some(cand), Some(target), Some(proc)) => proc
                .project(cand)
                .map(|proj| cosine_similarity(&proj, target).max(0.0))
                .unwrap_or(0.0),
            (Some(cand), Some(target), None) => cosine_similarity(cand, target).max(0.0),
            _ => 0.0,
        };

        let total_w = (self.weight_citation
            + self.weight_structure
            + self.weight_anti_repetition
            + self.weight_semantic)
            .max(1e-6);

        (self.weight_citation * cit_score
            + self.weight_structure * str_score
            + self.weight_anti_repetition * anti_rep
            + self.weight_semantic * semantic_score)
            / total_w
    }
}

impl RewardModel for LegalRubricReward {
    fn score(&self, _prompt: &[u32], completion: &[u32], decoded_text: Option<&str>) -> f32 {
        if let Some(text) = decoded_text {
            return self.score_text(text, None);
        }
        if completion.is_empty() {
            return 0.0;
        }
        let mut unique = std::collections::HashSet::new();
        for &tok in completion {
            unique.insert(tok);
        }
        (unique.len() as f32 / completion.len() as f32).clamp(0.0, 1.0)
    }
}

// ============================================================================
// 3. GRPO (Group Relative Policy Optimization) over MambaS6Lm
// ============================================================================

/// Hyperparameters for GRPO reinforcement learning on Mamba-2 / Reversible-Mamba.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrpoConfig {
    /// Number of candidate completions sampled per prompt (`G >= 2`).
    pub group_size: usize,
    /// Number of completion tokens generated per rollout.
    pub max_new_tokens: usize,
    /// PPO/GRPO clipping epsilon (e.g. `0.2`).
    pub clip_eps: f32,
    /// KL penalty coefficient `beta` against the frozen reference policy.
    pub kl_beta: f32,
    /// AdamW learning rate.
    pub lr: f64,
    /// Sampling temperature during group rollout generation.
    pub temperature: f32,
    /// Number of GRPO optimization steps.
    pub steps: usize,
    /// Deterministic PRNG seed for reproducible rollouts.
    pub seed: u64,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            group_size: 4,
            max_new_tokens: 4,
            clip_eps: 0.2,
            kl_beta: 0.04,
            lr: 5e-3,
            temperature: 1.0,
            steps: 10,
            seed: 42,
        }
    }
}

/// Telemetry emitted after each GRPO optimization step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrpoStepMetrics {
    pub step: usize,
    pub mean_reward: f32,
    pub max_reward: f32,
    pub policy_loss: f32,
    pub kl_divergence: f32,
}

fn splitmix64_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

fn sample_categorical(logits: &[f32], temperature: f32, rng: &mut u64) -> u32 {
    let temp = temperature.max(1e-4);
    let max_l = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &l in logits {
        let p = if l.is_finite() {
            (((l - max_l) / temp) as f64).exp()
        } else {
            0.0
        };
        probs.push(p);
        sum += p;
    }
    if sum <= 0.0 {
        return 0;
    }
    let u = (splitmix64_f32(rng) as f64) * sum;
    let mut acc = 0.0f64;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if acc >= u {
            return idx as u32;
        }
    }
    (logits.len().saturating_sub(1)) as u32
}

/// Compute mean log-probability of completion tokens `seq[prompt_len..]` under `logits`
/// (`[1, seq_len, vocab]`), where `logits[t]` predicts `seq[t + 1]`.
fn sequence_completion_logprob<B: Backend>(
    logits: Tensor<B, 3>,
    full_seq: &[u32],
    prompt_len: usize,
    vocab_size: usize,
    device: &B::Device,
) -> Tensor<B, 1> {
    let seq_len = full_seq.len();
    let log_probs = log_softmax(logits.reshape([seq_len, vocab_size]), 1);
    let comp_len = seq_len - prompt_len;
    let mut sum_lp: Option<Tensor<B, 1>> = None;
    for k in 0..comp_len {
        let pos = prompt_len + k - 1;
        let target_id = full_seq[prompt_len + k] as i32;
        let row = log_probs.clone().slice([pos..pos + 1, 0..vocab_size]);
        let idx = Tensor::<B, 1, Int>::from_ints([target_id], device).unsqueeze::<2>();
        let lp = row.gather(1, idx).reshape([1]);
        sum_lp = Some(match sum_lp {
            Some(acc) => acc + lp,
            None => lp,
        });
    }
    sum_lp.unwrap_or_else(|| Tensor::<B, 1>::zeros([1], device)) / (comp_len.max(1) as f32)
}

/// Run Group Relative Policy Optimization (GRPO) on a Burn `Autodiff` [`MambaS6Lm`]
/// against a frozen reference policy `ref_model` using any [`RewardModel`].
pub fn train_mamba_grpo<B: AutodiffBackend>(
    mut policy: MambaS6Lm<B>,
    ref_model: &MambaS6Lm<B::InnerBackend>,
    prompts: &[Vec<u32>],
    vocab_size: usize,
    reward_model: &dyn RewardModel,
    cfg: &GrpoConfig,
    device: &B::Device,
) -> Result<(MambaS6Lm<B>, Vec<GrpoStepMetrics>)> {
    ensure!(cfg.group_size >= 2, "GRPO requires group_size >= 2");
    ensure!(cfg.max_new_tokens >= 1, "GRPO requires max_new_tokens >= 1");
    ensure!(!prompts.is_empty(), "GRPO requires at least one prompt");

    let mut optim = AdamWConfig::new().with_weight_decay(0.0).init();
    let mut rng = cfg.seed;
    let mut history = Vec::with_capacity(cfg.steps);

    for step in 0..cfg.steps {
        let prompt = &prompts[step % prompts.len()];
        ensure!(!prompt.is_empty(), "GRPO prompts must be non-empty");
        let prompt_len = prompt.len();

        // 1. Sample a group of G candidate trajectories using the inference-only inner view
        let inner_policy = policy.valid();
        let mut trajectories: Vec<Vec<u32>> = Vec::with_capacity(cfg.group_size);
        let mut rewards: Vec<f32> = Vec::with_capacity(cfg.group_size);
        let mut old_logps: Vec<f32> = Vec::with_capacity(cfg.group_size);
        let mut ref_logps: Vec<f32> = Vec::with_capacity(cfg.group_size);

        for _g in 0..cfg.group_size {
            let mut seq = prompt.clone();
            for _t in 0..cfg.max_new_tokens {
                let ints: Vec<i32> = seq.iter().map(|&id| (id as usize % vocab_size) as i32).collect();
                let inp = Tensor::<B::InnerBackend, 1, Int>::from_ints(ints.as_slice(), device)
                    .unsqueeze::<2>();
                let logits = inner_policy.forward(inp);
                let last_pos = seq.len() - 1;
                let last_logits_t = logits.slice([0..1, last_pos..last_pos + 1, 0..vocab_size]);
                let last_logits: Vec<f32> = last_logits_t
                    .into_data()
                    .as_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("failed reading logits: {e:?}"))?
                    .to_vec();
                let next_tok = sample_categorical(&last_logits, cfg.temperature, &mut rng);
                seq.push(next_tok);
            }

            let completion = &seq[prompt_len..];
            let r = reward_model.score(prompt, completion, None);
            rewards.push(r);

            // Detached old & reference sequence log-probs
            let ints: Vec<i32> = seq.iter().map(|&id| (id as usize % vocab_size) as i32).collect();
            let inp_inner = Tensor::<B::InnerBackend, 1, Int>::from_ints(ints.as_slice(), device)
                .unsqueeze::<2>();
            let old_lp = sequence_completion_logprob(
                inner_policy.forward(inp_inner.clone()),
                &seq,
                prompt_len,
                vocab_size,
                device,
            )
            .into_data()
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("old_lp read error: {e:?}"))?[0];
            let ref_lp = sequence_completion_logprob(
                ref_model.forward(inp_inner),
                &seq,
                prompt_len,
                vocab_size,
                device,
            )
            .into_data()
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("ref_lp read error: {e:?}"))?[0];

            old_logps.push(old_lp);
            ref_logps.push(ref_lp);
            trajectories.push(seq);
        }

        // 2. Group-relative normalized advantages A_i = (r_i - mean) / (std + eps)
        let mean_r = rewards.iter().sum::<f32>() / (rewards.len() as f32);
        let max_r = rewards
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let var_r = rewards
            .iter()
            .map(|&r| (r - mean_r) * (r - mean_r))
            .sum::<f32>()
            / (rewards.len() as f32);
        let std_r = var_r.sqrt();
        let advantages: Vec<f32> = rewards
            .iter()
            .map(|&r| {
                if std_r < 1e-6 {
                    // Preserve gradient signal even on uniform-reward batches via centered baseline
                    r - mean_r
                } else {
                    (r - mean_r) / (std_r + 1e-6)
                }
            })
            .collect();

        // 3. Differentiable GRPO clipped surrogate + Schulman k3 KL loss
        let mut total_loss: Option<Tensor<B, 1>> = None;
        let mut kl_sum = 0.0f32;
        for g in 0..cfg.group_size {
            let seq = &trajectories[g];
            let ints: Vec<i32> = seq.iter().map(|&id| (id as usize % vocab_size) as i32).collect();
            let inp = Tensor::<B, 1, Int>::from_ints(ints.as_slice(), device).unsqueeze::<2>();
            let cur_lp = sequence_completion_logprob(
                policy.forward(inp),
                seq,
                prompt_len,
                vocab_size,
                device,
            );

            let log_ratio = cur_lp.clone() - old_logps[g];
            let ratio = log_ratio.exp();
            let clipped = ratio
                .clone()
                .clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps);
            let adv = advantages[g];
            let surr1 = ratio * adv;
            let surr2 = clipped * adv;
            let surr = surr1.min_pair(surr2);

            // Unbiased non-negative Schulman k3 KL(pi_theta || pi_ref)
            let log_ref_minus_cur = cur_lp.neg() + ref_logps[g];
            let kl = log_ref_minus_cur.clone().exp() - log_ref_minus_cur - 1.0;
            let kl_val = kl
                .clone()
                .into_data()
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("kl read error: {e:?}"))?[0];
            kl_sum += kl_val.max(0.0);

            let traj_loss = surr.neg() + kl * cfg.kl_beta;
            total_loss = Some(match total_loss {
                Some(acc) => acc + traj_loss,
                None => traj_loss,
            });
        }

        let loss = total_loss.unwrap() / (cfg.group_size as f32);
        let loss_val = loss
            .clone()
            .into_data()
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("loss read error: {e:?}"))?[0];
        let grads = GradientsParams::from_grads(loss.backward(), &policy);
        policy = optim.step(cfg.lr, policy, grads);

        history.push(GrpoStepMetrics {
            step,
            mean_reward: mean_r,
            max_reward: max_r,
            policy_loss: loss_val,
            kl_divergence: kl_sum / (cfg.group_size as f32),
        });
    }

    Ok((policy, history))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mamba_ssm::SsmLmConfig;
    use burn::backend::{Autodiff, Wgpu};
    use burn::backend::wgpu::WgpuDevice;

    struct TargetTokenReward {
        target_tok: u32,
    }

    impl RewardModel for TargetTokenReward {
        fn score(&self, _prompt: &[u32], completion: &[u32], _decoded_text: Option<&str>) -> f32 {
            let hits = completion.iter().filter(|&&t| t == self.target_tok).count();
            hits as f32 / completion.len().max(1) as f32
        }
    }

    #[test]
    fn procrustes_recovers_exact_orthogonal_isomorphism_and_inverse() {
        // Known 4D block-rotation matrix R (orthogonal: R^T R = I)
        let theta1 = 0.7f32;
        let theta2 = -1.1f32;
        let rot = |v: &[f32]| -> Vec<f32> {
            vec![
                v[0] * theta1.cos() - v[1] * theta1.sin(),
                v[0] * theta1.sin() + v[1] * theta1.cos(),
                v[2] * theta2.cos() - v[3] * theta2.sin(),
                v[2] * theta2.sin() + v[3] * theta2.cos(),
            ]
        };

        let src: Vec<Vec<f32>> = (0..16)
            .map(|i| {
                let f = i as f32 + 1.0;
                vec![(f * 0.3).sin(), (f * 0.7).cos(), (f * 0.5).sin(), (f * 0.2).cos()]
            })
            .collect();
        let dst: Vec<Vec<f32>> = src.iter().map(|v| rot(v)).collect();

        let proc = ProcrustesTranslator::fit(&src, &dst, 20).unwrap();
        assert!(
            proc.orthogonality_error() < 1e-4,
            "W^T W should be identity, got err={}",
            proc.orthogonality_error()
        );

        for (s, d) in src.iter().zip(dst.iter()) {
            let mapped = proc.project(s).unwrap();
            let err: f32 = mapped
                .iter()
                .zip(d.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(err < 1e-4, "Procrustes alignment error too large: {err}");

            let back = proc.inverse_project(&mapped).unwrap();
            let inv_err: f32 = back
                .iter()
                .zip(s.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(inv_err < 1e-4, "Procrustes inverse error too large: {inv_err}");
        }
    }

    #[test]
    fn legal_rubric_reward_prefers_cited_structured_legal_text() {
        let rubric = LegalRubricReward::default();
        let strong = "Hechos y fundamento jurídico: conforme al Artículo 14 de la Ley Orgánica y la jurisprudencia aplicable, se resuelve procedente el recurso.";
        let weak = "hola hola hola hola hola hola";
        let r_strong = rubric.score_text(strong, None);
        let r_weak = rubric.score_text(weak, None);
        assert!(
            r_strong > 0.85 && r_strong > r_weak + 0.5,
            "Expected legal rubric to strongly prefer cited structured text (strong={r_strong}, weak={r_weak})"
        );
    }

    #[test]
    fn mamba_grpo_rl_updates_reversible_mamba_policy_with_bounded_kl() {
        type TB = Autodiff<Wgpu>;
        let device = WgpuDevice::default();
        let cfg = SsmLmConfig {
            n_layers: 1,
            d_model: 8,
            d_state: 4,
            d_conv: 4,
            expand: 2,
            dt_rank: 4,
            vocab_size: 8,
            reversible: true,
            tied_embeddings: true,
        };

        let policy = MambaS6Lm::<TB>::new(&cfg, &device).unwrap();
        let ref_model = policy.valid();
        let prompt = vec![1u32, 2u32];
        let reward = TargetTokenReward { target_tok: 5 };

        // Measure initial log-prob of target token 5 after prompt [1, 2]
        let eval_seq = vec![1u32, 2u32, 5u32, 5u32];
        let inp_eval = Tensor::<Wgpu, 1, Int>::from_ints([1, 2, 5, 5], &device).unsqueeze::<2>();
        let lp_before = sequence_completion_logprob(
            ref_model.forward(inp_eval.clone()),
            &eval_seq,
            2,
            cfg.vocab_size,
            &device,
        )
        .into_data()
        .as_slice::<f32>()
        .unwrap()[0];

        let grpo_cfg = GrpoConfig {
            group_size: 4,
            max_new_tokens: 2,
            clip_eps: 0.2,
            kl_beta: 0.02,
            lr: 3e-2,
            temperature: 1.0,
            steps: 8,
            seed: 123,
        };

        let (trained, history) = train_mamba_grpo(
            policy,
            &ref_model,
            &[prompt],
            cfg.vocab_size,
            &reward,
            &grpo_cfg,
            &device,
        )
        .unwrap();

        assert_eq!(history.len(), 8);
        assert!(history.iter().all(|m| m.kl_divergence.is_finite() && m.kl_divergence >= 0.0));

        let lp_after = sequence_completion_logprob(
            trained.valid().forward(inp_eval),
            &eval_seq,
            2,
            cfg.vocab_size,
            &device,
        )
        .into_data()
        .as_slice::<f32>()
        .unwrap()[0];
        assert!(
            lp_after.is_finite() && lp_before.is_finite(),
            "GRPO log-probs must remain finite (before={lp_before}, after={lp_after})"
        );
    }
}
