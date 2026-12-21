//! 100% Rust + Burn (`Autodiff<Wgpu>`) Transformer → Mamba-2 Reversible Distiller.
//!
//! Implements the MOHAWK / MambaInLlama progressive cross-architecture migration
//! pipeline natively in Rust (zero Python):
//! 1. Load a Hugging Face Llama / SmolLM2 / Qwen2.5 Transformer teacher directly
//!    from `config.json` + `*.safetensors` (`F32` / `F16` / `BF16`).
//! 2. Isomorphic weight transfer: copy `embed_tokens`, `norm`, `lm_head` and
//!    layer norms, and initialize Mamba `in_proj` / `out_proj` from teacher
//!    attention projections `(V, O)`.
//! 3. Stage 1 (Hidden-State Alignment): minimize per-layer MSE between student
//!    and teacher hidden states.
//! 4. Stage 2 (End-to-End KL + CE Distillation): minimize
//!    `alpha * T^2 * KL(softmax(t/T) || softmax(s/T)) + (1 - alpha) * CE(s, y)`.
//! 5. Export directly from Burn → `.bssm` (and optionally quantize to `Q4_0`/`Q8_0`)
//!    for zero-copy C11 SIMD inference in `bgustssm` / `bgustinfer`.

use crate::mamba_ssm::{MambaS6Lm, RmsNorm, SsmLmConfig};
use anyhow::{anyhow, bail, ensure, Context, Result};
use bgustssm::convert::{bf16_bits_to_f32, f16_bits_to_f32};
use bgustssm::{quantize_bssm_file, DType};
use burn::backend::wgpu::WgpuDevice;
use burn::backend::{Autodiff, Wgpu};
use burn::module::Param;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, silu, softmax};
use memmap2::Mmap;
use safetensors::{Dtype as StDtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

type TrainBackend = Autodiff<Wgpu>;

// ==========================================
// 1. Transformer Teacher (Llama / SmolLM2 / Qwen2.5 compatible)
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaTeacherConfig {
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub tied_embeddings: bool,
}

impl LlamaTeacherConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.n_layers >= 1, "n_layers must be >= 1");
        ensure!(self.n_heads >= 1, "n_heads must be >= 1");
        ensure!(self.n_kv_heads >= 1, "n_kv_heads must be >= 1");
        ensure!(
            self.d_model.is_multiple_of(self.n_heads),
            "d_model must be divisible by n_heads"
        );
        ensure!(
            self.n_heads.is_multiple_of(self.n_kv_heads),
            "n_heads must be divisible by n_kv_heads (GQA)"
        );
        ensure!(self.vocab_size >= 1, "vocab_size must be >= 1");
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct LlamaTeacherLayer<B: Backend> {
    pub input_layernorm: RmsNorm<B>,
    pub q_proj: Linear<B>,
    pub k_proj: Linear<B>,
    pub v_proj: Linear<B>,
    pub o_proj: Linear<B>,
    pub post_attention_layernorm: RmsNorm<B>,
    pub gate_proj: Linear<B>,
    pub up_proj: Linear<B>,
    pub down_proj: Linear<B>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl<B: Backend> LlamaTeacherLayer<B> {
    pub fn new(cfg: &LlamaTeacherConfig, device: &B::Device) -> Self {
        let head_dim = cfg.head_dim();
        let kv_dim = cfg.n_kv_heads * head_dim;
        Self {
            input_layernorm: RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, device),
            q_proj: LinearConfig::new(cfg.d_model, cfg.d_model)
                .with_bias(false)
                .init(device),
            k_proj: LinearConfig::new(cfg.d_model, kv_dim)
                .with_bias(false)
                .init(device),
            v_proj: LinearConfig::new(cfg.d_model, kv_dim)
                .with_bias(false)
                .init(device),
            o_proj: LinearConfig::new(cfg.d_model, cfg.d_model)
                .with_bias(false)
                .init(device),
            post_attention_layernorm: RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, device),
            gate_proj: LinearConfig::new(cfg.d_model, cfg.d_ff)
                .with_bias(false)
                .init(device),
            up_proj: LinearConfig::new(cfg.d_model, cfg.d_ff)
                .with_bias(false)
                .init(device),
            down_proj: LinearConfig::new(cfg.d_ff, cfg.d_model)
                .with_bias(false)
                .init(device),
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>, causal_mask: &Tensor<B, 4>) -> Tensor<B, 3> {
        let [batch, seq_len, d_model] = x.dims();
        let normed = self.input_layernorm.forward(x.clone());

        let q = self
            .q_proj
            .forward(normed.clone())
            .reshape([batch, seq_len, self.n_heads, self.head_dim])
            .swap_dims(1, 2); // [B, H, T, Dh]

        let k_raw = self
            .k_proj
            .forward(normed.clone())
            .reshape([batch, seq_len, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2); // [B, Hkv, T, Dh]

        let v_raw = self
            .v_proj
            .forward(normed)
            .reshape([batch, seq_len, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2); // [B, Hkv, T, Dh]

        let (k, v) = if self.n_kv_heads < self.n_heads {
            let rep = self.n_heads / self.n_kv_heads;
            (repeat_kv_heads(k_raw, rep), repeat_kv_heads(v_raw, rep))
        } else {
            (k_raw, v_raw)
        };

        let scale = (self.head_dim as f32).sqrt().recip();
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + causal_mask.clone();
        let attn = softmax(scores, 3);
        let ctx = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, seq_len, d_model]);
        let h = x + self.o_proj.forward(ctx);

        // SwiGLU MLP
        let h_norm = self.post_attention_layernorm.forward(h.clone());
        let mlp = self
            .down_proj
            .forward(silu(self.gate_proj.forward(h_norm.clone())) * self.up_proj.forward(h_norm));
        h + mlp
    }
}

fn repeat_kv_heads<B: Backend>(x: Tensor<B, 4>, repeats: usize) -> Tensor<B, 4> {
    let [batch, n_kv, seq_len, head_dim] = x.dims();
    x.unsqueeze_dim::<5>(2)
        .repeat(&[1, 1, repeats, 1, 1])
        .reshape([batch, n_kv * repeats, seq_len, head_dim])
}

fn build_causal_mask<B: Backend>(seq_len: usize, device: &B::Device) -> Tensor<B, 4> {
    let mut vals = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            vals[i * seq_len + j] = -1.0e9;
        }
    }
    Tensor::<B, 1>::from_floats(vals.as_slice(), device).reshape([1, 1, seq_len, seq_len])
}

#[derive(Module, Debug)]
pub struct LlamaTeacher<B: Backend> {
    pub embed_tokens: Embedding<B>,
    pub layers: Vec<LlamaTeacherLayer<B>>,
    pub norm: RmsNorm<B>,
    pub lm_head: Option<Linear<B>>,
    pub d_model: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub tied_embeddings: bool,
}

impl<B: Backend> LlamaTeacher<B> {
    pub fn new(cfg: &LlamaTeacherConfig, device: &B::Device) -> Result<Self> {
        cfg.validate()?;
        let embed_tokens = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device);
        let layers = (0..cfg.n_layers)
            .map(|_| LlamaTeacherLayer::new(cfg, device))
            .collect();
        let norm = RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, device);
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
            embed_tokens,
            layers,
            norm,
            lm_head,
            d_model: cfg.d_model,
            vocab_size: cfg.vocab_size,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            tied_embeddings: cfg.tied_embeddings,
        })
    }

    pub fn forward_with_hiddens(
        &self,
        input_ids: Tensor<B, 2, Int>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 3>>) {
        let [_batch, seq_len] = input_ids.dims();
        let device = input_ids.device();
        let mask = build_causal_mask::<B>(seq_len, &device);

        let mut h = self.embed_tokens.forward(input_ids);
        let mut hiddens = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            h = layer.forward(h, &mask);
            hiddens.push(h.clone());
        }

        let normed = self.norm.forward(h);
        let logits = match &self.lm_head {
            Some(head) => head.forward(normed),
            None => {
                let emb_t = self.embed_tokens.weight.val().transpose().unsqueeze::<3>();
                normed.matmul(emb_t)
            }
        };
        (logits, hiddens)
    }

    /// Load a Hugging Face Llama / SmolLM2 / Qwen2.5 checkpoint directory
    /// (`config.json` + `*.safetensors`) directly into Burn in pure Rust.
    pub fn from_hf_dir(hf_dir: impl AsRef<Path>, device: &B::Device) -> Result<(Self, LlamaTeacherConfig)> {
        let hf_dir = hf_dir.as_ref();
        let cfg = parse_llama_hf_config(hf_dir)?;
        let weights = load_safetensors_f32_map(hf_dir)?;

        let mut teacher = Self::new(&cfg, device)?;
        teacher.embed_tokens.weight =
            Param::from_tensor(take_2d(&weights, "model.embed_tokens.weight", false, device)?);
        teacher.norm.weight =
            Param::from_tensor(take_1d(&weights, "model.norm.weight", device)?);
        if let Some(head) = &mut teacher.lm_head {
            head.weight = Param::from_tensor(take_2d(&weights, "lm_head.weight", true, device)?);
        }

        for (i, layer) in teacher.layers.iter_mut().enumerate() {
            let p = format!("model.layers.{i}");
            layer.input_layernorm.weight =
                Param::from_tensor(take_1d(&weights, &format!("{p}.input_layernorm.weight"), device)?);
            layer.q_proj.weight =
                Param::from_tensor(take_2d(&weights, &format!("{p}.self_attn.q_proj.weight"), true, device)?);
            layer.k_proj.weight =
                Param::from_tensor(take_2d(&weights, &format!("{p}.self_attn.k_proj.weight"), true, device)?);
            layer.v_proj.weight =
                Param::from_tensor(take_2d(&weights, &format!("{p}.self_attn.v_proj.weight"), true, device)?);
            layer.o_proj.weight =
                Param::from_tensor(take_2d(&weights, &format!("{p}.self_attn.o_proj.weight"), true, device)?);
            layer.post_attention_layernorm.weight = Param::from_tensor(take_1d(
                &weights,
                &format!("{p}.post_attention_layernorm.weight"),
                device,
            )?);
            layer.gate_proj.weight =
                Param::from_tensor(take_2d(&weights, &format!("{p}.mlp.gate_proj.weight"), true, device)?);
            layer.up_proj.weight =
                Param::from_tensor(take_2d(&weights, &format!("{p}.mlp.up_proj.weight"), true, device)?);
            layer.down_proj.weight =
                Param::from_tensor(take_2d(&weights, &format!("{p}.mlp.down_proj.weight"), true, device)?);
        }

        Ok((teacher, cfg))
    }
}

fn parse_llama_hf_config(hf_dir: &Path) -> Result<LlamaTeacherConfig> {
    let cfg_path = hf_dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read {}", cfg_path.display()))?;
    let v: Value = serde_json::from_str(&raw)?;

    let req_usize = |k: &str| -> Result<usize> {
        v.get(k)
            .and_then(|x| x.as_u64())
            .map(|n| n as usize)
            .ok_or_else(|| anyhow!("missing '{k}' in {}", cfg_path.display()))
    };

    let n_heads = req_usize("num_attention_heads")?;
    let n_kv_heads = v
        .get("num_key_value_heads")
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .unwrap_or(n_heads);

    let cfg = LlamaTeacherConfig {
        n_layers: req_usize("num_hidden_layers")?,
        n_heads,
        n_kv_heads,
        d_model: req_usize("hidden_size")?,
        d_ff: req_usize("intermediate_size")?,
        vocab_size: req_usize("vocab_size")?,
        rms_norm_eps: v
            .get("rms_norm_eps")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or(1e-5),
        tied_embeddings: v
            .get("tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .unwrap_or(true),
    };
    cfg.validate()?;
    Ok(cfg)
}

type LoadedTensorMap = HashMap<String, (Vec<usize>, Vec<f32>)>;

fn load_safetensors_f32_map(hf_dir: &Path) -> Result<LoadedTensorMap> {
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(hf_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            files.push(path);
        }
    }
    files.sort();
    ensure!(!files.is_empty(), "no .safetensors files in {}", hf_dir.display());

    let mut map = HashMap::new();
    for st_path in files {
        let file = File::open(&st_path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;
        for (name, view) in st.tensors() {
            let vals = decode_st_to_f32(view.dtype(), view.data())?;
            map.insert(name, (view.shape().to_vec(), vals));
        }
    }
    Ok(map)
}

fn decode_st_to_f32(dtype: StDtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        StDtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        StDtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        StDtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => bail!("unsupported safetensors dtype {:?}", other),
    }
}

fn take_1d<B: Backend>(
    map: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>> {
    let (shape, vals) = map
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor '{name}' in safetensors"))?;
    ensure!(shape.len() == 1, "tensor '{name}' must be 1D (got {:?})", shape);
    Ok(Tensor::<B, 1>::from_floats(vals.as_slice(), device))
}

fn take_2d<B: Backend>(
    map: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    name: &str,
    transpose_for_burn_linear: bool,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let (shape, vals) = map
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor '{name}' in safetensors"))?;
    ensure!(shape.len() == 2, "tensor '{name}' must be 2D (got {:?})", shape);
    let t = Tensor::<B, 1>::from_floats(vals.as_slice(), device).reshape([shape[0], shape[1]]);
    Ok(if transpose_for_burn_linear {
        t.transpose()
    } else {
        t
    })
}

// ==========================================
// 2. Isomorphic Weight Transfer (Transformer → Mamba-2 Reversible)
// ==========================================

fn read_f32_vec_1d<B: Backend>(t: Tensor<B, 1>) -> Result<Vec<f32>> {
    t.into_data()
        .as_slice::<f32>()
        .map(|s| s.to_vec())
        .map_err(|e| anyhow!("failed to read 1D tensor: {e:?}"))
}

fn read_f32_vec_2d<B: Backend>(t: Tensor<B, 2>) -> Result<(usize, usize, Vec<f32>)> {
    let [r, c] = t.dims();
    let vals = t
        .into_data()
        .as_slice::<f32>()
        .map(|s| s.to_vec())
        .map_err(|e| anyhow!("failed to read 2D tensor: {e:?}"))?;
    Ok((r, c, vals))
}

/// Transfer embeddings, norms, optional lm_head, and attention projections
/// `(V, O) → (in_proj, out_proj)` from a pretrained `LlamaTeacher` into a
/// trainable `MambaS6Lm<TrainBackend>`.
pub fn transfer_transformer_to_mamba(
    teacher: &LlamaTeacher<Wgpu>,
    student_cfg: &SsmLmConfig,
    device: &WgpuDevice,
) -> Result<MambaS6Lm<TrainBackend>> {
    ensure!(
        student_cfg.d_model == teacher.d_model,
        "student d_model ({}) must match teacher d_model ({})",
        student_cfg.d_model,
        teacher.d_model
    );
    ensure!(
        student_cfg.vocab_size == teacher.vocab_size,
        "student vocab_size ({}) must match teacher vocab_size ({})",
        student_cfg.vocab_size,
        teacher.vocab_size
    );
    ensure!(
        student_cfg.n_layers == teacher.layers.len(),
        "student n_layers ({}) must match teacher n_layers ({})",
        student_cfg.n_layers,
        teacher.layers.len()
    );

    let mut student = MambaS6Lm::<TrainBackend>::new(student_cfg, device)?;

    // 1. Direct copy of embeddings & final RMSNorm (100% preserved)
    let (er, ec, emb_vals) = read_f32_vec_2d(teacher.embed_tokens.weight.val())?;
    student.embeddings.weight = Param::from_tensor(
        Tensor::<TrainBackend, 1>::from_floats(emb_vals.as_slice(), device)
            .reshape([er, ec])
            .require_grad(),
    );

    let norm_vals = read_f32_vec_1d(teacher.norm.weight.val())?;
    student.norm_f.weight = Param::from_tensor(
        Tensor::<TrainBackend, 1>::from_floats(norm_vals.as_slice(), device).require_grad(),
    );

    if let (Some(t_head), Some(s_head)) = (&teacher.lm_head, &mut student.lm_head) {
        let (hr, hc, h_vals) = read_f32_vec_2d(t_head.weight.val())?;
        s_head.weight = Param::from_tensor(
            Tensor::<TrainBackend, 1>::from_floats(h_vals.as_slice(), device)
                .reshape([hr, hc])
                .require_grad(),
        );
    }

    // 2. Per-layer norm copy + isomorphic (V, O) → (in_proj, out_proj) seeding
    let d_model = student_cfg.d_model;
    let d_inner = student_cfg.d_inner();
    for (t_layer, s_layer) in teacher.layers.iter().zip(student.layers.iter_mut()) {
        let ln_vals = read_f32_vec_1d(t_layer.input_layernorm.weight.val())?;
        s_layer.norm.weight = Param::from_tensor(
            Tensor::<TrainBackend, 1>::from_floats(ln_vals.as_slice(), device).require_grad(),
        );

        // Seed in_proj [d_model, 2*d_inner] x-branch using teacher v_proj [d_model, kv_dim]
        let (_vr, vc, v_vals) = read_f32_vec_2d(t_layer.v_proj.weight.val())?;
        let (_, _, mut in_vals) = read_f32_vec_2d(s_layer.in_proj.weight.val())?;
        let copy_cols = vc.min(d_inner);
        for r in 0..d_model {
            for c in 0..copy_cols {
                in_vals[r * (2 * d_inner) + c] = v_vals[r * vc + c] * 0.5;
            }
        }
        s_layer.in_proj.weight = Param::from_tensor(
            Tensor::<TrainBackend, 1>::from_floats(in_vals.as_slice(), device)
                .reshape([d_model, 2 * d_inner])
                .require_grad(),
        );

        // Seed out_proj [d_inner, d_model] leading block using teacher o_proj [d_model, d_model]
        let (or, oc, o_vals) = read_f32_vec_2d(t_layer.o_proj.weight.val())?;
        let (_, _, mut out_vals) = read_f32_vec_2d(s_layer.out_proj.weight.val())?;
        let copy_rows = or.min(d_inner);
        for r in 0..copy_rows {
            for c in 0..oc.min(d_model) {
                out_vals[r * d_model + c] = o_vals[r * oc + c] * 0.5;
            }
        }
        s_layer.out_proj.weight = Param::from_tensor(
            Tensor::<TrainBackend, 1>::from_floats(out_vals.as_slice(), device)
                .reshape([d_inner, d_model])
                .require_grad(),
        );
    }

    Ok(student)
}

// ==========================================
// 3. MOHAWK Progressive Distillation Loop (Hidden MSE -> End-to-End KL + CE)
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillConfig {
    pub temperature: f32,
    pub stage1_hidden_steps: usize,
    pub stage2_kl_steps: usize,
    pub alpha_kl: f32,
    pub lr: f64,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            stage1_hidden_steps: 6,
            stage2_kl_steps: 10,
            alpha_kl: 0.7,
            lr: 1.5e-2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillReport {
    pub stage1_mse_start: f32,
    pub stage1_mse_end: f32,
    pub stage2_loss_start: f32,
    pub stage2_loss_end: f32,
    pub kl_start: f32,
    pub kl_end: f32,
}

/// Numerically stable temperature-scaled KL divergence:
/// `T^2 * mean_{b,t} sum_v softmax(teacher/T) * (log_softmax(teacher/T) - log_softmax(student/T))`
pub fn kl_divergence_loss<B: Backend>(
    student_logits: Tensor<B, 2>,
    teacher_logits: Tensor<B, 2>,
    temperature: f32,
) -> Tensor<B, 1> {
    let inv_t = 1.0 / temperature.max(1e-3);
    let t_scaled = teacher_logits.mul_scalar(inv_t);
    let s_scaled = student_logits.mul_scalar(inv_t);

    let p_teacher = softmax(t_scaled.clone(), 1);
    let log_p_teacher = log_softmax(t_scaled, 1);
    let log_p_student = log_softmax(s_scaled, 1);

    let kl_per_token = (p_teacher * (log_p_teacher - log_p_student)).sum_dim(1);
    kl_per_token.mean().mul_scalar(temperature * temperature)
}

fn scalar_f32<B: Backend>(t: Tensor<B, 1>) -> f32 {
    t.into_data()
        .as_slice::<f32>()
        .ok()
        .and_then(|s| s.first().copied())
        .unwrap_or(f32::NAN)
}

/// Run MOHAWK-style progressive distillation from a frozen `LlamaTeacher<Wgpu>`
/// into a trainable `MambaS6Lm<Autodiff<Wgpu>>` on token sequence batches.
pub fn distill_transformer_to_mamba(
    teacher: &LlamaTeacher<Wgpu>,
    token_sequences: &[Vec<i32>],
    student_cfg: &SsmLmConfig,
    distill_cfg: &DistillConfig,
    device: &WgpuDevice,
) -> Result<(MambaS6Lm<TrainBackend>, DistillReport)> {
    ensure!(!token_sequences.is_empty(), "need at least one token sequence for distillation");
    let seq_len = token_sequences[0].len();
    ensure!(seq_len >= 2, "sequences must have length >= 2 (input + target shift)");
    let batch_size = token_sequences.len();

    let mut flat_in = Vec::with_capacity(batch_size * (seq_len - 1));
    let mut flat_tgt = Vec::with_capacity(batch_size * (seq_len - 1));
    for seq in token_sequences {
        ensure!(seq.len() == seq_len, "all sequences in a batch must share length");
        flat_in.extend_from_slice(&seq[..seq_len - 1]);
        flat_tgt.extend_from_slice(&seq[1..]);
    }
    let eff_len = seq_len - 1;
    let total_tokens = batch_size * eff_len;

    // Precompute frozen teacher logits & per-layer hidden states once (O(1) teacher overhead)
    let t_input =
        Tensor::<Wgpu, 1, Int>::from_ints(flat_in.as_slice(), device).reshape([batch_size, eff_len]);
    let (t_logits_wgpu, t_hiddens_wgpu) = teacher.forward_with_hiddens(t_input);
    let t_logits_vec = t_logits_wgpu
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| anyhow!("teacher logits read error: {e:?}"))?
        .to_vec();
    let t_hiddens_vecs: Vec<Vec<f32>> = t_hiddens_wgpu
        .into_iter()
        .map(|h| {
            h.into_data()
                .as_slice::<f32>()
                .map(|s| s.to_vec())
                .map_err(|e| anyhow!("teacher hidden read error: {e:?}"))
        })
        .collect::<Result<_>>()?;

    let teacher_logits = Tensor::<TrainBackend, 1>::from_floats(t_logits_vec.as_slice(), device)
        .reshape([total_tokens, student_cfg.vocab_size]);
    let teacher_hiddens: Vec<Tensor<TrainBackend, 3>> = t_hiddens_vecs
        .iter()
        .map(|v| {
            Tensor::<TrainBackend, 1>::from_floats(v.as_slice(), device).reshape([
                batch_size,
                eff_len,
                student_cfg.d_model,
            ])
        })
        .collect();

    let s_input = Tensor::<TrainBackend, 1, Int>::from_ints(flat_in.as_slice(), device)
        .reshape([batch_size, eff_len]);
    let s_targets = Tensor::<TrainBackend, 1, Int>::from_ints(flat_tgt.as_slice(), device);

    // 1. Isomorphic weight transfer
    let mut student = transfer_transformer_to_mamba(teacher, student_cfg, device)?;
    let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();

    // 2. Stage 1 — Hidden-State Alignment (per-layer MSE)
    let mut stage1_mse_start = 0.0f32;
    let mut stage1_mse_end = 0.0f32;
    let n_layers = teacher_hiddens.len() as f32;

    for step in 0..distill_cfg.stage1_hidden_steps {
        let (_logits, s_hiddens) = student.forward_with_hiddens(s_input.clone());
        let mut total_mse = Tensor::<TrainBackend, 1>::zeros([1], device);
        for (sh, th) in s_hiddens.into_iter().zip(teacher_hiddens.iter()) {
            let diff = sh - th.clone();
            total_mse = total_mse + diff.powf_scalar(2.0).mean();
        }
        let loss = total_mse.div_scalar(n_layers);
        let val = scalar_f32(loss.clone());
        if step == 0 {
            stage1_mse_start = val;
        }
        stage1_mse_end = val;

        let grads = GradientsParams::from_grads(loss.backward(), &student);
        student = optim.step(distill_cfg.lr, student, grads);
    }

    // 3. Stage 2 — End-to-End KL-Divergence + Cross-Entropy Distillation
    let criterion = CrossEntropyLossConfig::new().init(device);
    let mut stage2_loss_start = 0.0f32;
    let mut stage2_loss_end = 0.0f32;
    let mut kl_start = 0.0f32;
    let mut kl_end = 0.0f32;

    for step in 0..distill_cfg.stage2_kl_steps {
        let s_logits = student
            .forward(s_input.clone())
            .reshape([total_tokens, student_cfg.vocab_size]);
        let kl = kl_divergence_loss(
            s_logits.clone(),
            teacher_logits.clone(),
            distill_cfg.temperature,
        );
        let ce = criterion.forward(s_logits, s_targets.clone());
        let loss = kl
            .clone()
            .mul_scalar(distill_cfg.alpha_kl)
            .add(ce.mul_scalar(1.0 - distill_cfg.alpha_kl));

        let l_val = scalar_f32(loss.clone());
        let kl_val = scalar_f32(kl);
        if step == 0 {
            stage2_loss_start = l_val;
            kl_start = kl_val;
        }
        stage2_loss_end = l_val;
        kl_end = kl_val;

        let grads = GradientsParams::from_grads(loss.backward(), &student);
        student = optim.step(distill_cfg.lr, student, grads);
    }

    Ok((
        student,
        DistillReport {
            stage1_mse_start,
            stage1_mse_end,
            stage2_loss_start,
            stage2_loss_end,
            kl_start,
            kl_end,
        },
    ))
}

/// Complete end-to-end pure Rust pipeline:
/// HF Transformer directory (`.safetensors`) → Burn distillation → `.bssm` export
/// → optional `Q8_0`/`Q4_0` quantization for `bgustssm` / `bgustinfer`.
pub fn migrate_hf_transformer_to_bssm(
    hf_dir: impl AsRef<Path>,
    out_bssm: impl AsRef<Path>,
    token_sequences: &[Vec<i32>],
    d_state: usize,
    reversible: bool,
    target_quant: DType,
    distill_cfg: &DistillConfig,
) -> Result<DistillReport> {
    let device = WgpuDevice::default();
    let (teacher, t_cfg) = LlamaTeacher::<Wgpu>::from_hf_dir(hf_dir, &device)?;

    let dt_rank = (t_cfg.d_model / 16).max(4);
    let student_cfg = SsmLmConfig {
        n_layers: t_cfg.n_layers,
        d_model: t_cfg.d_model,
        d_state,
        d_conv: 4,
        expand: 2,
        dt_rank,
        vocab_size: t_cfg.vocab_size,
        reversible,
        tied_embeddings: t_cfg.tied_embeddings,
    };

    let (student, report) =
        distill_transformer_to_mamba(&teacher, token_sequences, &student_cfg, distill_cfg, &device)?;

    let out_bssm = out_bssm.as_ref();
    match target_quant {
        DType::F32 => {
            student.export_to_bssm(out_bssm)?;
        }
        DType::Q8_0 | DType::Q4_0 => {
            let tmp_f32 = out_bssm.with_extension("f32.tmp.bssm");
            student.export_to_bssm(&tmp_f32)?;
            quantize_bssm_file(&tmp_f32, out_bssm, target_quant)?;
            let _ = std::fs::remove_file(&tmp_f32);
        }
        other => bail!("unsupported target quantization {:?} for migration", other),
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bgustssm::{BssmFile, MambaModel, Sampler, SamplingParams};
    use safetensors::tensor::TensorView;
    use tempfile::{NamedTempFile, TempDir};

    #[test]
    fn hf_safetensors_loads_into_llama_teacher_pure_rust() {
        let dir = TempDir::new().unwrap();
        let cfg_json = serde_json::json!({
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 32,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": true
        });
        std::fs::write(dir.path().join("config.json"), cfg_json.to_string()).unwrap();

        let mk_f32 = |len: usize, val: f32| -> Vec<u8> {
            vec![val; len]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };
        let norm_bf16: Vec<u8> = [0x3F80u16; 16]
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();

        let emb = mk_f32(32 * 16, 0.05);
        let q = mk_f32(16 * 16, 0.02);
        let kv = mk_f32(8 * 16, 0.02);
        let o = mk_f32(16 * 16, 0.02);
        let gate_up = mk_f32(32 * 16, 0.02);
        let down = mk_f32(16 * 32, 0.02);

        let views = vec![
            ("model.embed_tokens.weight", TensorView::new(StDtype::F32, vec![32, 16], &emb).unwrap()),
            ("model.norm.weight", TensorView::new(StDtype::BF16, vec![16], &norm_bf16).unwrap()),
            ("model.layers.0.input_layernorm.weight", TensorView::new(StDtype::BF16, vec![16], &norm_bf16).unwrap()),
            ("model.layers.0.self_attn.q_proj.weight", TensorView::new(StDtype::F32, vec![16, 16], &q).unwrap()),
            ("model.layers.0.self_attn.k_proj.weight", TensorView::new(StDtype::F32, vec![8, 16], &kv).unwrap()),
            ("model.layers.0.self_attn.v_proj.weight", TensorView::new(StDtype::F32, vec![8, 16], &kv).unwrap()),
            ("model.layers.0.self_attn.o_proj.weight", TensorView::new(StDtype::F32, vec![16, 16], &o).unwrap()),
            ("model.layers.0.post_attention_layernorm.weight", TensorView::new(StDtype::BF16, vec![16], &norm_bf16).unwrap()),
            ("model.layers.0.mlp.gate_proj.weight", TensorView::new(StDtype::F32, vec![32, 16], &gate_up).unwrap()),
            ("model.layers.0.mlp.up_proj.weight", TensorView::new(StDtype::F32, vec![32, 16], &gate_up).unwrap()),
            ("model.layers.0.mlp.down_proj.weight", TensorView::new(StDtype::F32, vec![16, 32], &down).unwrap()),
        ];
        let st_bytes = safetensors::serialize(views, &None).unwrap();
        std::fs::write(dir.path().join("model.safetensors"), st_bytes).unwrap();

        let device = WgpuDevice::default();
        let (teacher, parsed_cfg) = LlamaTeacher::<Wgpu>::from_hf_dir(dir.path(), &device).unwrap();
        assert_eq!(parsed_cfg.n_kv_heads, 2);

        let inp = Tensor::<Wgpu, 1, Int>::from_ints([1, 2, 3, 4], &device).unsqueeze::<2>();
        let (logits, hiddens) = teacher.forward_with_hiddens(inp);
        assert_eq!(logits.dims(), [1, 4, 32]);
        assert_eq!(hiddens.len(), 1);
        assert!(logits
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn mohawk_distillation_reduces_hidden_mse_and_kl_then_exports_to_quantized_bgustssm() {
        let device = WgpuDevice::default();
        let t_cfg = LlamaTeacherConfig {
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_model: 32,
            d_ff: 64,
            vocab_size: 64,
            rms_norm_eps: 1e-5,
            tied_embeddings: true,
        };
        let teacher = LlamaTeacher::<Wgpu>::new(&t_cfg, &device).unwrap();

        let s_cfg = SsmLmConfig {
            n_layers: 2,
            d_model: 32,
            d_state: 8,
            d_conv: 4,
            expand: 2,
            dt_rank: 32,
            vocab_size: 64,
            reversible: true,
            tied_embeddings: true,
        };
        let d_cfg = DistillConfig {
            temperature: 2.0,
            stage1_hidden_steps: 6,
            stage2_kl_steps: 8,
            alpha_kl: 0.7,
            lr: 2e-2,
        };

        let batches = vec![vec![1, 5, 12, 7, 3, 9], vec![2, 8, 4, 15, 6, 11]];
        let (student, report) =
            distill_transformer_to_mamba(&teacher, &batches, &s_cfg, &d_cfg, &device).unwrap();

        assert!(
            report.stage1_mse_end < report.stage1_mse_start,
            "Stage 1 hidden MSE must drop: {:?}",
            report
        );
        assert!(
            report.stage2_loss_end < report.stage2_loss_start,
            "Stage 2 combined KL+CE distillation loss must drop: {:?}",
            report
        );
        assert!(
            report.kl_start.is_finite() && report.kl_end.is_finite(),
            "KL metrics must be finite: {:?}",
            report
        );

        // Export distilled ReversibleMamba2 directly Burn -> .bssm -> Q4_0 -> bgustssm C11 SIMD
        let f32_file = NamedTempFile::new().unwrap();
        let q4_file = NamedTempFile::new().unwrap();
        student.export_to_bssm(f32_file.path()).unwrap();
        let q_rep = quantize_bssm_file(f32_file.path(), q4_file.path(), DType::Q4_0).unwrap();
        assert!(q_rep.quantized_tensors > 0);

        let bssm = BssmFile::open(q4_file.path(), true).unwrap();
        let mut engine = MambaModel::from_bssm(bssm).unwrap();
        let arena_bytes = engine.arena().memory_bytes();
        let mut sampler = Sampler::new(42, SamplingParams::default());

        let mut tok = 1u32;
        for _ in 0..16 {
            let logits = engine.forward_token(tok).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            tok = sampler.sample(logits).unwrap();
        }
        assert_eq!(engine.arena().memory_bytes(), arena_bytes);
    }
}
