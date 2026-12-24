//! Production-grade Mamba S6 & Reversible-Mamba Language Model in Burn (`burn 0.14`)
//! with direct zero-Python export to `.bssm` v1 for `bgustssm` (C11/CUDA) inference.
//!
//! Weight layout contract:
//! - Burn `nn::Linear` stores weights as `[d_input, d_output]`.
//! - `.bssm` / Hugging Face / `bgustssm` C11 `bssm_matvec_f32` store row-major
//!   `[d_output, d_input]`.
//! - [`MambaS6Lm::export_to_bssm`] transposes every `Linear` weight on export
//!   so Burn (`Autodiff<Wgpu>`) and `bgustssm` (C11) produce bit-consistent
//!   logits within floating-point tolerance (`< 1e-4`).

use anyhow::{anyhow, ensure, Result};
use bgustssm::{
    write_bssm_file, DType, ModelArch, ModelConfig, TensorInput, FLAG_REVERSIBLE_COUPLING,
    FLAG_TIED_EMBEDDINGS,
};
use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softplus};
use std::path::Path;

/// Named F32 tensor `(name, shape, row_major_values)` extracted from a Burn layer.
pub type ExtractedTensorF32 = (String, Vec<u64>, Vec<f32>);

const RMS_NORM_EPS: f32 = 1e-5;

// ==========================================
// RMSNorm (exact parity with bssm_rmsnorm_f32)
// ==========================================

#[derive(Module, Debug)]
pub struct RmsNorm<B: Backend> {
    pub weight: Param<Tensor<B, 1>>,
    eps: f32,
}

impl<B: Backend> RmsNorm<B> {
    pub fn new(d_model: usize, eps: f32, device: &B::Device) -> Self {
        let weight = Param::from_tensor(Tensor::<B, 1>::ones([d_model], device).require_grad());
        Self { weight, eps }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let variance = x.clone().powf_scalar(2.0).mean_dim(2);
        let inv_rms = (variance + self.eps).sqrt().recip();
        let w = self.weight.val().unsqueeze::<2>().unsqueeze::<3>();
        x * inv_rms * w
    }
}

// ==========================================
// Mamba S6 + Reversible Coupling Layer
// ==========================================

#[derive(Config, Debug)]
pub struct SsmLmConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_state: usize,
    #[config(default = 4)]
    pub d_conv: usize,
    #[config(default = 2)]
    pub expand: usize,
    pub dt_rank: usize,
    pub vocab_size: usize,
    #[config(default = false)]
    pub reversible: bool,
    #[config(default = true)]
    pub tied_embeddings: bool,
}

impl SsmLmConfig {
    pub fn d_inner(&self) -> usize {
        self.d_model * self.expand
    }
}

#[derive(Module, Debug)]
pub struct MambaS6Layer<B: Backend> {
    pub norm: RmsNorm<B>,
    pub in_proj: Linear<B>,
    pub conv1d_weight: Param<Tensor<B, 2>>, // [d_inner, d_conv]
    pub conv1d_bias: Param<Tensor<B, 1>>,   // [d_inner]
    pub x_proj: Linear<B>,                  // d_inner -> dt_rank + 2 * d_state
    pub dt_proj: Linear<B>,                 // dt_rank -> d_inner (with bias)
    pub a_log: Param<Tensor<B, 2>>,         // [d_inner, d_state]
    pub d_skip: Param<Tensor<B, 1>>,        // [d_inner]
    pub out_proj: Linear<B>,                // d_inner -> d_model
    d_model: usize,
    d_inner: usize,
    d_state: usize,
    d_conv: usize,
    dt_rank: usize,
    reversible: bool,
}

impl<B: Backend> MambaS6Layer<B> {
    pub fn new(cfg: &SsmLmConfig, device: &B::Device) -> Self {
        let d_model = cfg.d_model;
        let d_inner = cfg.d_inner();
        let d_state = cfg.d_state;
        let d_conv = cfg.d_conv;
        let dt_rank = cfg.dt_rank;

        let norm = RmsNorm::new(d_model, RMS_NORM_EPS, device);
        let in_proj = LinearConfig::new(d_model, 2 * d_inner)
            .with_bias(false)
            .init(device);

        // Causal-identity conv1d initialization: pass current token cleanly at step 0
        // (newest tap = d_conv - 1 near 1.0, older taps near 0.0) so early distillation
        // preserves token signal instead of injecting random filter noise.
        let mut conv_init = vec![0.0f32; d_inner * d_conv];
        for ch in 0..d_inner {
            conv_init[ch * d_conv + (d_conv - 1)] = 1.0;
        }
        let conv1d_w = Tensor::<B, 1>::from_floats(conv_init.as_slice(), device)
            .reshape([d_inner, d_conv])
            .require_grad();
        let conv1d_b = Tensor::<B, 1>::zeros([d_inner], device).require_grad();

        let x_proj = LinearConfig::new(d_inner, dt_rank + 2 * d_state)
            .with_bias(false)
            .init(device);
        let mut dt_proj = LinearConfig::new(dt_rank, d_inner)
            .with_bias(true)
            .init(device);

        // Textbook Mamba log-uniform inverse-softplus dt_proj.bias init (dt in [0.001, 0.1]):
        // prevents exp(dt * A) -> 0 collapse so SSM state retains long-range context from step 0.
        let dt_min_ln = 0.001_f32.ln();
        let dt_max_ln = 0.1_f32.ln();
        let denom = (d_inner.saturating_sub(1)).max(1) as f32;
        let dt_bias_vals: Vec<f32> = (0..d_inner)
            .map(|i| {
                let dt = (dt_min_ln + (i as f32 / denom) * (dt_max_ln - dt_min_ln)).exp();
                dt + (-(-dt).exp_m1()).ln()
            })
            .collect();
        dt_proj.bias = Some(Param::from_tensor(
            Tensor::<B, 1>::from_floats(dt_bias_vals.as_slice(), device).require_grad(),
        ));

        // Standard S4D/Mamba initialization: A_log = ln(1..=d_state) so A = -(1..=d_state)
        let mut alog_vals = Vec::with_capacity(d_inner * d_state);
        for _ in 0..d_inner {
            for s in 0..d_state {
                alog_vals.push(((s + 1) as f32).ln());
            }
        }
        let a_log_tensor = Tensor::<B, 1>::from_floats(alog_vals.as_slice(), device)
            .reshape([d_inner, d_state])
            .require_grad();
        let d_skip_tensor = Tensor::<B, 1>::ones([d_inner], device).require_grad();

        let out_proj = LinearConfig::new(d_inner, d_model)
            .with_bias(false)
            .with_initializer(burn::nn::Initializer::Normal {
                mean: 0.0,
                std: 0.02 / ((2 * cfg.n_layers) as f64).sqrt(),
            })
            .init(device);

        Self {
            norm,
            in_proj,
            conv1d_weight: Param::from_tensor(conv1d_w),
            conv1d_bias: Param::from_tensor(conv1d_b),
            x_proj,
            dt_proj,
            a_log: Param::from_tensor(a_log_tensor),
            d_skip: Param::from_tensor(d_skip_tensor),
            out_proj,
            d_model,
            d_inner,
            d_state,
            d_conv,
            dt_rank,
            reversible: cfg.reversible,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, seq_len, _] = x.dims();
        let device = x.device();
        let d_inner = self.d_inner;
        let d_state = self.d_state;
        let dt_rank = self.dt_rank;

        let normed = self.norm.forward(x.clone());
        let xz = self.in_proj.forward(normed); // [batch, seq_len, 2 * d_inner]
        let x_branch = xz.clone().slice([0..batch, 0..seq_len, 0..d_inner]);
        let z_branch = xz.slice([0..batch, 0..seq_len, d_inner..2 * d_inner]);

        // Causal depthwise 1D convolution matching bssm_conv1d_step_f32:
        // oldest tap at index 0, newest tap at index d_conv - 1.
        let conv_out = self.causal_conv1d(x_branch, batch, seq_len, &device);
        let x_act = silu(conv_out);
        let z_act = silu(z_branch);

        let x_dbl = self.x_proj.forward(x_act.clone()); // [batch, seq_len, dt_rank + 2*d_state]
        let dt_in = x_dbl.clone().slice([0..batch, 0..seq_len, 0..dt_rank]);
        let b_seq = x_dbl
            .clone()
            .slice([0..batch, 0..seq_len, dt_rank..dt_rank + d_state]);
        let c_seq = x_dbl.slice([0..batch, 0..seq_len, dt_rank + d_state..dt_rank + 2 * d_state]);

        let dt_seq = softplus(self.dt_proj.forward(dt_in), 1.0); // [batch, seq_len, d_inner]

        // Selective scan recurrence S6
        let a_neg = self.a_log.val().exp().neg(); // [d_inner, d_state]
        let a_exp = a_neg.unsqueeze::<3>().repeat(&[batch, 1, 1]); // [batch, d_inner, d_state]
        let d_skip = self.d_skip.val().unsqueeze::<2>(); // [1, d_inner]

        let mut h = Tensor::<B, 3>::zeros([batch, d_inner, d_state], &device);
        let mut y_steps = Vec::with_capacity(seq_len);

        for t in 0..seq_len {
            let x_t: Tensor<B, 2> = x_act
                .clone()
                .slice([0..batch, t..t + 1, 0..d_inner])
                .squeeze(1);
            let dt_t: Tensor<B, 2> = dt_seq
                .clone()
                .slice([0..batch, t..t + 1, 0..d_inner])
                .squeeze(1);
            let b_t: Tensor<B, 2> = b_seq
                .clone()
                .slice([0..batch, t..t + 1, 0..d_state])
                .squeeze(1);
            let c_t: Tensor<B, 2> = c_seq
                .clone()
                .slice([0..batch, t..t + 1, 0..d_state])
                .squeeze(1);

            let dt_3d = dt_t.clone().unsqueeze_dim::<3>(2); // [batch, d_inner, 1]
            let d_a = (dt_3d.clone() * a_exp.clone()).exp(); // [batch, d_inner, d_state]
            let b_3d = b_t.unsqueeze_dim::<3>(1); // [batch, 1, d_state]
            let x_3d = x_t.clone().unsqueeze_dim::<3>(2); // [batch, d_inner, 1]

            h = d_a * h + dt_3d * b_3d * x_3d;

            let c_3d = c_t.unsqueeze_dim::<3>(1); // [batch, 1, d_state]
            let y_t: Tensor<B, 2> = (h.clone() * c_3d).sum_dim(2).squeeze(2) + x_t * d_skip.clone();
            y_steps.push(y_t.unsqueeze_dim::<3>(1));
        }

        let ssm_y = Tensor::cat(y_steps, 1);
        let gated = ssm_y * z_act;
        let layer_out = self.out_proj.forward(gated);

        if self.reversible {
            let half = self.d_model / 2;
            let x1 = x.clone().slice([0..batch, 0..seq_len, 0..half]);
            let x2 = x.slice([0..batch, 0..seq_len, half..self.d_model]);
            let f_x2 = layer_out.clone().slice([0..batch, 0..seq_len, 0..half]);
            let g_y1 = layer_out.slice([0..batch, 0..seq_len, half..self.d_model]);
            let y1 = x1 + f_x2;
            let y2 = x2 + g_y1;
            Tensor::cat(vec![y1, y2], 2)
        } else {
            x + layer_out
        }
    }

    fn causal_conv1d(
        &self,
        x_branch: Tensor<B, 3>,
        batch: usize,
        seq_len: usize,
        device: &B::Device,
    ) -> Tensor<B, 3> {
        let pad = self.d_conv - 1;
        let padded = if pad > 0 {
            let zeros = Tensor::<B, 3>::zeros([batch, pad, self.d_inner], device);
            Tensor::cat(vec![zeros, x_branch], 1)
        } else {
            x_branch
        };

        let w = self.conv1d_weight.val(); // [d_inner, d_conv]
        let bias = self
            .conv1d_bias
            .val()
            .unsqueeze::<2>()
            .unsqueeze::<3>(); // [1, 1, d_inner]

        let mut acc = Tensor::<B, 3>::zeros([batch, seq_len, self.d_inner], device);
        for k in 0..self.d_conv {
            let shifted = padded
                .clone()
                .slice([0..batch, k..k + seq_len, 0..self.d_inner]);
            let w_k: Tensor<B, 3> = w
                .clone()
                .slice([0..self.d_inner, k..k + 1])
                .squeeze::<1>(1)
                .unsqueeze::<2>()
                .unsqueeze::<3>(); // [1, 1, d_inner]
            acc = acc + shifted * w_k;
        }
        acc + bias
    }

    /// Extract all `.bssm` v1 tensors for this single layer (transposing Burn
    /// `Linear` `[in, out]` weights to row-major `[out, in]`) so streaming
    /// exporters and [`MambaS6Lm::export_to_bssm`] share one contract.
    pub fn extract_bssm_tensors(&self, layer_idx: usize) -> Result<Vec<ExtractedTensorF32>> {
        let p = format!("backbone.layers.{layer_idx}");
        let mut out = Vec::with_capacity(10);
        push_f32_1d(&mut out, &format!("{p}.norm.weight"), self.norm.weight.val())?;
        push_f32_2d(&mut out, &format!("{p}.mixer.in_proj.weight"), self.in_proj.weight.val(), true)?;
        push_f32_2d(&mut out, &format!("{p}.mixer.conv1d.weight"), self.conv1d_weight.val(), false)?;
        push_f32_1d(&mut out, &format!("{p}.mixer.conv1d.bias"), self.conv1d_bias.val())?;
        push_f32_2d(&mut out, &format!("{p}.mixer.x_proj.weight"), self.x_proj.weight.val(), true)?;
        push_f32_2d(&mut out, &format!("{p}.mixer.dt_proj.weight"), self.dt_proj.weight.val(), true)?;
        if let Some(bias) = &self.dt_proj.bias {
            push_f32_1d(&mut out, &format!("{p}.mixer.dt_proj.bias"), bias.val())?;
        }
        push_f32_2d(&mut out, &format!("{p}.mixer.A_log"), self.a_log.val(), false)?;
        push_f32_1d(&mut out, &format!("{p}.mixer.D"), self.d_skip.val())?;
        push_f32_2d(&mut out, &format!("{p}.mixer.out_proj.weight"), self.out_proj.weight.val(), true)?;
        Ok(out)
    }
}

// ==========================================
// Complete Mamba S6 / Reversible Language Model
// ==========================================

#[derive(Module, Debug)]
pub struct MambaS6Lm<B: Backend> {
    pub embeddings: Embedding<B>,
    pub layers: Vec<MambaS6Layer<B>>,
    pub norm_f: RmsNorm<B>,
    pub lm_head: Option<Linear<B>>,
    d_model: usize,
    d_state: usize,
    d_conv: usize,
    expand: usize,
    vocab_size: usize,
    reversible: bool,
    tied_embeddings: bool,
}

impl<B: Backend> MambaS6Lm<B> {
    pub fn new(cfg: &SsmLmConfig, device: &B::Device) -> Result<Self> {
        ensure!(cfg.n_layers >= 1, "n_layers must be >= 1");
        ensure!(cfg.d_conv >= 2, "d_conv must be >= 2");
        if cfg.reversible {
            ensure!(
                cfg.d_model.is_multiple_of(2),
                "reversible Mamba requires even d_model"
            );
        }

        let embeddings = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device);
        let layers = (0..cfg.n_layers)
            .map(|_| MambaS6Layer::new(cfg, device))
            .collect();
        let norm_f = RmsNorm::new(cfg.d_model, RMS_NORM_EPS, device);
        let lm_head = if cfg.tied_embeddings {
            None
        } else {
            Some(
                LinearConfig::new(cfg.d_model, cfg.vocab_size)
                    .with_bias(false)
                    .init(device),
            )
        };

        Ok(Self {
            embeddings,
            layers,
            norm_f,
            lm_head,
            d_model: cfg.d_model,
            d_state: cfg.d_state,
            d_conv: cfg.d_conv,
            expand: cfg.expand,
            vocab_size: cfg.vocab_size,
            reversible: cfg.reversible,
            tied_embeddings: cfg.tied_embeddings,
        })
    }

    /// Forward pass returning only per-layer hidden states (skipping `lm_head`
    /// to avoid allocating `[B, T, vocab_size]` logits during Stage 1 MSE).
    pub fn forward_hiddens_only(&self, input_ids: Tensor<B, 2, Int>) -> Vec<Tensor<B, 3>> {
        let mut h = self.embeddings.forward(input_ids);
        let mut hiddens = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            h = layer.forward(h);
            hiddens.push(h.clone());
        }
        hiddens
    }

    /// Forward pass returning `(logits, per_layer_hidden_states)` for
    /// progressive hidden-state + KL distillation.
    pub fn forward_with_hiddens(&self, input_ids: Tensor<B, 2, Int>) -> (Tensor<B, 3>, Vec<Tensor<B, 3>>) {
        let hiddens = self.forward_hiddens_only(input_ids);
        let last = hiddens.last().expect("model has >= 1 layer").clone();
        let normed = self.norm_f.forward(last);
        let logits = match &self.lm_head {
            Some(head) => head.forward(normed),
            None => {
                let emb_t = self.embeddings.weight.val().transpose().unsqueeze::<3>();
                normed.matmul(emb_t)
            }
        };
        (logits, hiddens)
    }

    /// Forward pass producing logits `[batch, seq_len, vocab_size]`.
    pub fn forward(&self, input_ids: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.forward_with_hiddens(input_ids).0
    }

    /// Export all trained Burn weights directly to a 4096-byte page-aligned
    /// `.bssm` v1 container (zero Python, ready for `bgustssm` C11 inference).
    pub fn export_to_bssm(&self, path: impl AsRef<Path>) -> Result<ModelConfig> {
        let mut flags = 0u32;
        if self.reversible {
            flags |= FLAG_REVERSIBLE_COUPLING;
        }
        if self.tied_embeddings {
            flags |= FLAG_TIED_EMBEDDINGS;
        }
        let arch = if self.reversible {
            ModelArch::ReversibleMamba2
        } else {
            ModelArch::Mamba2
        };

        let cfg = ModelConfig {
            arch,
            quant: DType::F32,
            n_layers: self.layers.len() as u32,
            d_model: self.d_model as u32,
            d_state: self.d_state as u32,
            d_conv: self.d_conv as u32,
            expand: self.expand as u32,
            n_heads: 1,
            vocab_size: self.vocab_size as u32,
            flags,
        };

        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        push_tensor_2d(
            &mut owned,
            "backbone.embeddings.weight",
            self.embeddings.weight.val(),
            false,
        )?;
        push_tensor_1d(&mut owned, "backbone.norm_f.weight", self.norm_f.weight.val())?;
        if let Some(head) = &self.lm_head {
            push_tensor_2d(&mut owned, "lm_head.weight", head.weight.val(), true)?;
        }

        for (i, layer) in self.layers.iter().enumerate() {
            for (name, shape, vals) in layer.extract_bssm_tensors(i)? {
                owned.push((name, shape, floats_to_le_bytes(&vals)));
            }
        }

        let inputs: Vec<TensorInput<'_>> = owned
            .iter()
            .map(|(n, sh, d)| TensorInput {
                name: n,
                dtype: DType::F32,
                shape: sh,
                data: d,
            })
            .collect();
        write_bssm_file(path, &cfg, &inputs)?;
        Ok(cfg)
    }
}

fn floats_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn push_f32_1d<B: Backend>(
    out: &mut Vec<ExtractedTensorF32>,
    name: &str,
    tensor: Tensor<B, 1>,
) -> Result<()> {
    let [n] = tensor.dims();
    let data = tensor.into_data();
    let vals = data
        .as_slice::<f32>()
        .map_err(|e| anyhow!("failed to read 1D f32 tensor '{name}': {e:?}"))?
        .to_vec();
    out.push((name.to_string(), vec![n as u64], vals));
    Ok(())
}

fn push_f32_2d<B: Backend>(
    out: &mut Vec<ExtractedTensorF32>,
    name: &str,
    tensor: Tensor<B, 2>,
    transpose: bool,
) -> Result<()> {
    let t = if transpose { tensor.transpose() } else { tensor };
    let [r, c] = t.dims();
    let data = t.into_data();
    let vals = data
        .as_slice::<f32>()
        .map_err(|e| anyhow!("failed to read 2D f32 tensor '{name}': {e:?}"))?
        .to_vec();
    out.push((name.to_string(), vec![r as u64, c as u64], vals));
    Ok(())
}

fn push_tensor_1d<B: Backend>(
    owned: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
    name: &str,
    tensor: Tensor<B, 1>,
) -> Result<()> {
    let mut tmp = Vec::with_capacity(1);
    push_f32_1d(&mut tmp, name, tensor)?;
    let (n, sh, vals) = tmp.pop().unwrap();
    owned.push((n, sh, floats_to_le_bytes(&vals)));
    Ok(())
}

fn push_tensor_2d<B: Backend>(
    owned: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
    name: &str,
    tensor: Tensor<B, 2>,
    transpose: bool,
) -> Result<()> {
    let mut tmp = Vec::with_capacity(1);
    push_f32_2d(&mut tmp, name, tensor, transpose)?;
    let (n, sh, vals) = tmp.pop().unwrap();
    owned.push((n, sh, floats_to_le_bytes(&vals)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bgustssm::{BssmFile, MambaModel};
    use burn::backend::wgpu::WgpuDevice;
    use burn::backend::{Autodiff, Wgpu};
    use burn::nn::loss::CrossEntropyLossConfig;
    use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
    use tempfile::NamedTempFile;

    fn run_parity_check(reversible: bool) {
        let device = WgpuDevice::default();
        let cfg = SsmLmConfig {
            n_layers: 2,
            d_model: 16,
            d_state: 8,
            d_conv: 4,
            expand: 2,
            dt_rank: 4,
            vocab_size: 32,
            reversible,
            tied_embeddings: true,
        };
        let burn_model = MambaS6Lm::<Wgpu>::new(&cfg, &device).unwrap();

        let seq = [1i32, 5, 2, 7, 3, 12];
        let input = Tensor::<Wgpu, 1, Int>::from_ints(seq.as_slice(), &device).unsqueeze::<2>();
        let burn_logits_t = burn_model.forward(input); // [1, seq_len, vocab_size]
        let burn_data = burn_logits_t.into_data();
        let burn_logits = burn_data.as_slice::<f32>().unwrap();

        // Export Burn -> .bssm (zero Python) and load in bgustssm (C11 + mmap)
        let tmp = NamedTempFile::new().unwrap();
        burn_model.export_to_bssm(tmp.path()).unwrap();
        let bssm_file = BssmFile::open(tmp.path(), true).unwrap();
        let mut c_engine = MambaModel::from_bssm(bssm_file).unwrap();

        let mut max_diff = 0.0f32;
        for (t, &tok) in seq.iter().enumerate() {
            let c_logits = c_engine.forward_token(tok as u32).unwrap();
            let burn_slice = &burn_logits[t * cfg.vocab_size..(t + 1) * cfg.vocab_size];
            for (&a, &b) in c_logits.iter().zip(burn_slice.iter()) {
                let diff = (a - b).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        assert!(
            max_diff < 1e-4,
            "Burn (Wgpu) vs bgustssm (C11) logit parity exceeded 1e-4 (reversible={reversible}): max_diff={max_diff}"
        );
    }

    #[test]
    fn burn_mamba_matches_bgustssm_c11_exact_parity() {
        run_parity_check(false);
    }

    #[test]
    fn burn_reversible_mamba_matches_bgustssm_c11_exact_parity() {
        run_parity_check(true);
    }

    #[test]
    fn burn_mamba_s6_autodiff_training_reduces_loss() {
        type TB = Autodiff<Wgpu>;
        let device = WgpuDevice::default();
        let cfg = SsmLmConfig {
            n_layers: 1,
            d_model: 8,
            d_state: 4,
            d_conv: 4,
            expand: 2,
            dt_rank: 4,
            vocab_size: 16,
            reversible: true,
            tied_embeddings: true,
        };

        let mut model = MambaS6Lm::<TB>::new(&cfg, &device).unwrap();
        let mut optim = AdamWConfig::new().with_weight_decay(0.0).init();
        let criterion = CrossEntropyLossConfig::new().init(&device);

        let inputs = Tensor::<TB, 1, Int>::from_ints([1, 2, 3, 4], &device).unsqueeze::<2>();
        let targets = Tensor::<TB, 1, Int>::from_ints([2, 3, 4, 5], &device);

        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..8 {
            let logits = model.forward(inputs.clone()).reshape([4, cfg.vocab_size]);
            let loss = criterion.forward(logits, targets.clone());
            let loss_val = loss.clone().into_data().as_slice::<f32>().unwrap()[0];
            if step == 0 {
                first_loss = loss_val;
            }
            last_loss = loss_val;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(2e-2, model, grads);
        }

        assert!(
            last_loss < first_loss,
            "Autodiff MambaS6Lm training should reduce loss (first={first_loss}, last={last_loss})"
        );
    }
}
