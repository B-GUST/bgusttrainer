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

use crate::checkpoint::{CheckpointSignature, CheckpointStore};
use crate::mamba_ssm::{ExtractedTensorF32, MambaS6Layer, MambaS6Lm, RmsNorm, SsmLmConfig};
use anyhow::{anyhow, bail, ensure, Context, Result};
use bgustssm::convert::{bf16_bits_to_f32, f16_bits_to_f32};
use bgustssm::{
    encode_f32_tensor_for_bssm, quantize_q4_0, quantize_q8_0, should_quantize_tensor,
    BssmStreamWriter, DType, ModelArch, ModelConfig, FLAG_HAS_HYBRID_ATTN, FLAG_HAS_MLP,
    FLAG_REVERSIBLE_COUPLING, FLAG_TIED_EMBEDDINGS,
};
use burn::backend::wgpu::WgpuDevice;
use burn::backend::{Autodiff, Wgpu};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::{AutodiffModule, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::record::{BinBytesRecorder, FullPrecisionSettings, Recorder};
use burn::tensor::activation::{log_softmax, silu, softmax};
use burn::tensor::backend::SyncType;
use memmap2::Mmap;
use safetensors::{Dtype as StDtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;

type TrainBackend = Autodiff<Wgpu>;

/// Flush queued Wgpu compute passes, wait for GPU completion, and execute
/// deferred Vulkan buffer deallocations (`buffer.destroy()`) so VRAM never
/// spills unboundedly into host `shmem-rss` across steps/layers.
#[inline]
fn sync_gpu_wait(device: &WgpuDevice) {
    <Wgpu as Backend>::sync(device, SyncType::Wait);
}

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
    pub rope_theta: f32,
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
            self.head_dim().is_multiple_of(2),
            "head_dim must be even for RoPE"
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

    pub fn forward_attn_only(
        &self,
        x: Tensor<B, 3>,
        causal_mask: &Tensor<B, 4>,
        rope_cos: &Tensor<B, 4>,
        rope_sin: &Tensor<B, 4>,
    ) -> Tensor<B, 3> {
        let [batch, seq_len, d_model] = x.dims();
        let normed = self.input_layernorm.forward(x.clone());

        let q_raw = self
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

        // Exact HuggingFace Llama / Qwen2 Rotary Position Embeddings (RoPE)
        let q = apply_rope(q_raw, rope_cos, rope_sin);
        let k_rot = apply_rope(k_raw, rope_cos, rope_sin);

        let (k, v) = if self.n_kv_heads < self.n_heads {
            let rep = self.n_heads / self.n_kv_heads;
            (repeat_kv_heads(k_rot, rep), repeat_kv_heads(v_raw, rep))
        } else {
            (k_rot, v_raw)
        };

        let scale = (self.head_dim as f32).sqrt().recip();
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + causal_mask.clone();
        let attn = softmax(scores, 3);
        let ctx = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, seq_len, d_model]);
        x + self.o_proj.forward(ctx)
    }

    pub fn forward_mlp_only(&self, h: Tensor<B, 3>) -> Tensor<B, 3> {
        let h_norm = self.post_attention_layernorm.forward(h.clone());
        let mlp = self
            .down_proj
            .forward(silu(self.gate_proj.forward(h_norm.clone())) * self.up_proj.forward(h_norm));
        h + mlp
    }

    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        causal_mask: &Tensor<B, 4>,
        rope_cos: &Tensor<B, 4>,
        rope_sin: &Tensor<B, 4>,
    ) -> Tensor<B, 3> {
        let h = self.forward_attn_only(x, causal_mask, rope_cos, rope_sin);
        self.forward_mlp_only(h)
    }
}

/// Precompute Llama/Qwen2 RoPE `(cos, sin)` tables of shape `[1, 1, seq_len, head_dim]`.
fn build_rope_tables<B: Backend>(
    seq_len: usize,
    head_dim: usize,
    rope_theta: f32,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let half = head_dim / 2;
    let theta = rope_theta.max(1.0) as f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    let mut cos_vals = Vec::with_capacity(seq_len * head_dim);
    let mut sin_vals = Vec::with_capacity(seq_len * head_dim);
    for pos in 0..seq_len {
        let p = pos as f64;
        for &freq in &inv_freq {
            cos_vals.push((p * freq).cos() as f32);
        }
        for &freq in &inv_freq {
            cos_vals.push((p * freq).cos() as f32);
        }
        for &freq in &inv_freq {
            sin_vals.push((p * freq).sin() as f32);
        }
        for &freq in &inv_freq {
            sin_vals.push((p * freq).sin() as f32);
        }
    }
    let cos = Tensor::<B, 1>::from_floats(cos_vals.as_slice(), device)
        .reshape([1, 1, seq_len, head_dim]);
    let sin = Tensor::<B, 1>::from_floats(sin_vals.as_slice(), device)
        .reshape([1, 1, seq_len, head_dim]);
    (cos, sin)
}

/// Apply rotate-half RoPE to `x` of shape `[batch, heads, seq_len, head_dim]`.
fn apply_rope<B: Backend>(
    x: Tensor<B, 4>,
    cos: &Tensor<B, 4>,
    sin: &Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [batch, heads, seq_len, head_dim] = x.dims();
    let half = head_dim / 2;
    let x1 = x.clone().slice([0..batch, 0..heads, 0..seq_len, 0..half]);
    let x2 = x
        .clone()
        .slice([0..batch, 0..heads, 0..seq_len, half..head_dim]);
    let rot = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos.clone() + rot * sin.clone()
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
    pub rope_theta: f32,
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
            rope_theta: cfg.rope_theta,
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
        let head_dim = self.d_model / self.n_heads;
        let (rope_cos, rope_sin) = build_rope_tables::<B>(seq_len, head_dim, self.rope_theta, &device);

        let mut h = self.embed_tokens.forward(input_ids);
        let mut hiddens = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            h = layer.forward(h, &mask, &rope_cos, &rope_sin);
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
    /// (`config.json` + `*.safetensors`) directly into Burn in pure Rust using
    /// lazy `mmap` reads (no global F32 HashMap copy in CPU RAM).
    pub fn from_hf_dir(hf_dir: impl AsRef<Path>, device: &B::Device) -> Result<(Self, LlamaTeacherConfig)> {
        let hf_dir = hf_dir.as_ref();
        let cfg = parse_llama_hf_config(hf_dir)?;
        let store = LazySafetensorsStore::open(hf_dir)?;

        let mut teacher = Self::new(&cfg, device)?;
        teacher.embed_tokens.weight =
            Param::from_tensor(store.read_tensor_2d("model.embed_tokens.weight", false, device)?);
        teacher.norm.weight =
            Param::from_tensor(store.read_tensor_1d("model.norm.weight", device)?);
        if let Some(head) = &mut teacher.lm_head {
            head.weight = Param::from_tensor(store.read_tensor_2d("lm_head.weight", true, device)?);
        }

        for (i, layer) in teacher.layers.iter_mut().enumerate() {
            let raw = load_raw_teacher_layer(&store, i)?;
            *layer = LlamaTeacherLayer::from_raw_weights(&cfg, &raw, device)?;
        }

        Ok((teacher, cfg))
    }
}

/// Decoded F32 weights for a single Transformer teacher layer (`O(1 layer)` RAM).
struct RawTeacherLayerWeights {
    input_layernorm: Vec<f32>,
    q_proj_shape: [usize; 2],
    q_proj: Vec<f32>,
    q_bias: Option<Vec<f32>>,
    k_proj_shape: [usize; 2],
    k_proj: Vec<f32>,
    k_bias: Option<Vec<f32>>,
    v_proj_shape: [usize; 2],
    v_proj: Vec<f32>,
    v_bias: Option<Vec<f32>>,
    o_proj_shape: [usize; 2],
    o_proj: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    gate_proj_shape: [usize; 2],
    gate_proj: Vec<f32>,
    up_proj_shape: [usize; 2],
    up_proj: Vec<f32>,
    down_proj_shape: [usize; 2],
    down_proj: Vec<f32>,
}

impl<B: Backend> LlamaTeacherLayer<B> {
    fn from_raw_weights(
        cfg: &LlamaTeacherConfig,
        raw: &RawTeacherLayerWeights,
        device: &B::Device,
    ) -> Result<Self> {
        let mut layer = Self::new(cfg, device);
        layer.input_layernorm.weight =
            Param::from_tensor(Tensor::<B, 1>::from_floats(raw.input_layernorm.as_slice(), device));
        layer.q_proj.weight = Param::from_tensor(
            Tensor::<B, 1>::from_floats(raw.q_proj.as_slice(), device)
                .reshape(raw.q_proj_shape)
                .transpose(),
        );
        if let Some(b) = &raw.q_bias {
            layer.q_proj.bias = Some(Param::from_tensor(Tensor::<B, 1>::from_floats(
                b.as_slice(),
                device,
            )));
        }
        layer.k_proj.weight = Param::from_tensor(
            Tensor::<B, 1>::from_floats(raw.k_proj.as_slice(), device)
                .reshape(raw.k_proj_shape)
                .transpose(),
        );
        if let Some(b) = &raw.k_bias {
            layer.k_proj.bias = Some(Param::from_tensor(Tensor::<B, 1>::from_floats(
                b.as_slice(),
                device,
            )));
        }
        layer.v_proj.weight = Param::from_tensor(
            Tensor::<B, 1>::from_floats(raw.v_proj.as_slice(), device)
                .reshape(raw.v_proj_shape)
                .transpose(),
        );
        if let Some(b) = &raw.v_bias {
            layer.v_proj.bias = Some(Param::from_tensor(Tensor::<B, 1>::from_floats(
                b.as_slice(),
                device,
            )));
        }
        layer.o_proj.weight = Param::from_tensor(
            Tensor::<B, 1>::from_floats(raw.o_proj.as_slice(), device)
                .reshape(raw.o_proj_shape)
                .transpose(),
        );
        layer.post_attention_layernorm.weight = Param::from_tensor(Tensor::<B, 1>::from_floats(
            raw.post_attention_layernorm.as_slice(),
            device,
        ));
        layer.gate_proj.weight = Param::from_tensor(
            Tensor::<B, 1>::from_floats(raw.gate_proj.as_slice(), device)
                .reshape(raw.gate_proj_shape)
                .transpose(),
        );
        layer.up_proj.weight = Param::from_tensor(
            Tensor::<B, 1>::from_floats(raw.up_proj.as_slice(), device)
                .reshape(raw.up_proj_shape)
                .transpose(),
        );
        layer.down_proj.weight = Param::from_tensor(
            Tensor::<B, 1>::from_floats(raw.down_proj.as_slice(), device)
                .reshape(raw.down_proj_shape)
                .transpose(),
        );
        Ok(layer)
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
        rope_theta: v
            .get("rope_theta")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or(10_000.0),
        tied_embeddings: v
            .get("tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .unwrap_or(true),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Zero-copy `mmap` index over one or more `.safetensors` shards.
/// Decodes only the single tensor or row slice requested (`O(0)` RAM at open).
struct LazySafetensorsStore {
    mmaps: Vec<Mmap>,
    index: HashMap<String, usize>,
}

struct TopKSubproblem {
    active_vocab_len: usize,
    sub_lm_head_t: Vec<f32>,
    teacher_sub_logits: Vec<f32>,
    sub_targets: Vec<i32>,
}

impl LazySafetensorsStore {
    fn open(hf_dir: &Path) -> Result<Self> {
        let mut files: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(hf_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                files.push(path);
            }
        }
        files.sort();
        ensure!(!files.is_empty(), "no .safetensors files in {}", hf_dir.display());

        let mut mmaps = Vec::with_capacity(files.len());
        let mut index = HashMap::new();
        for (shard_idx, st_path) in files.iter().enumerate() {
            let file = File::open(st_path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            {
                let st = SafeTensors::deserialize(&mmap)?;
                for name in st.names() {
                    index.insert(name.to_string(), shard_idx);
                }
            }
            mmaps.push(mmap);
        }
        Ok(Self { mmaps, index })
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let &shard_idx = self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in safetensors"))?;
        let st = SafeTensors::deserialize(&self.mmaps[shard_idx])?;
        let view = st.tensor(name)?;
        let shape = view.shape().to_vec();
        let vals = decode_st_to_f32(view.dtype(), view.data())?;
        Ok((shape, vals))
    }

    fn read_1d_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (shape, vals) = self.read_f32(name)?;
        ensure!(shape.len() == 1, "tensor '{name}' must be 1D (got {:?})", shape);
        Ok(vals)
    }

    fn read_2d_f32(&self, name: &str) -> Result<([usize; 2], Vec<f32>)> {
        let (shape, vals) = self.read_f32(name)?;
        ensure!(shape.len() == 2, "tensor '{name}' must be 2D (got {:?})", shape);
        Ok(([shape[0], shape[1]], vals))
    }

    fn read_tensor_1d<B: Backend>(&self, name: &str, device: &B::Device) -> Result<Tensor<B, 1>> {
        let vals = self.read_1d_f32(name)?;
        Ok(Tensor::<B, 1>::from_floats(vals.as_slice(), device))
    }

    fn read_tensor_2d<B: Backend>(
        &self,
        name: &str,
        transpose_for_burn_linear: bool,
        device: &B::Device,
    ) -> Result<Tensor<B, 2>> {
        let (shape, vals) = self.read_2d_f32(name)?;
        let t = Tensor::<B, 1>::from_floats(vals.as_slice(), device).reshape(shape);
        Ok(if transpose_for_burn_linear {
            t.transpose()
        } else {
            t
        })
    }

    /// Decode ONLY the requested `row_ids` from a 2D `[rows, cols]` tensor directly
    /// from `mmap` — avoids ever loading a 544 MiB–2 GiB embedding matrix into RAM.
    fn read_2d_rows_f32(&self, name: &str, row_ids: &[usize]) -> Result<(usize, Vec<f32>)> {
        let &shard_idx = self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in safetensors"))?;
        let st = SafeTensors::deserialize(&self.mmaps[shard_idx])?;
        let view = st.tensor(name)?;
        let shape = view.shape();
        ensure!(shape.len() == 2, "tensor '{name}' must be 2D (got {:?})", shape);
        let (rows, cols) = (shape[0], shape[1]);
        let elem_bytes = st_dtype_bytes(view.dtype())?;
        let row_bytes = cols * elem_bytes;
        let raw = view.data();

        let mut out = Vec::with_capacity(row_ids.len() * cols);
        for &r in row_ids {
            ensure!(r < rows, "row id {r} out of bounds for '{name}' ({rows} rows)");
            let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
            decode_st_into_f32(view.dtype(), slice, &mut out)?;
        }
        Ok((cols, out))
    }

    /// Stream a large 2D weight matrix (`embed_tokens` / `lm_head`) from `mmap`
    /// directly into `BssmStreamWriter` in 4096-row chunks (quantizing on the fly
    /// with ~14 MiB decode scratch instead of holding the full F32 matrix in RAM).
    fn stream_2d_to_bssm(
        &self,
        src_name: &str,
        dst_name: &str,
        target: DType,
        writer: &mut BssmStreamWriter,
    ) -> Result<()> {
        let &shard_idx = self
            .index
            .get(src_name)
            .ok_or_else(|| anyhow!("missing tensor '{src_name}' in safetensors"))?;
        let st = SafeTensors::deserialize(&self.mmaps[shard_idx])?;
        let view = st.tensor(src_name)?;
        let shape = view.shape();
        ensure!(shape.len() == 2, "tensor '{src_name}' must be 2D (got {:?})", shape);
        let (rows, cols) = (shape[0], shape[1]);
        let shape_u64 = [rows as u64, cols as u64];
        let elem_bytes = st_dtype_bytes(view.dtype())?;
        let row_bytes = cols * elem_bytes;
        let raw = view.data();

        let quantize = matches!(target, DType::Q8_0 | DType::Q4_0)
            && should_quantize_tensor(dst_name, &shape_u64);

        const CHUNK_ROWS: usize = 4096;
        let mut scratch = Vec::with_capacity(CHUNK_ROWS.min(rows) * cols);

        if quantize {
            let block_bytes = match target {
                DType::Q8_0 => 34usize,
                DType::Q4_0 => 18usize,
                _ => unreachable!(),
            };
            let row_q_bytes = (cols / 32) * block_bytes;
            let mut q_out = Vec::with_capacity(rows * row_q_bytes);

            for start_r in (0..rows).step_by(CHUNK_ROWS) {
                let end_r = (start_r + CHUNK_ROWS).min(rows);
                scratch.clear();
                decode_st_into_f32(view.dtype(), &raw[start_r * row_bytes..end_r * row_bytes], &mut scratch)?;
                let chunk_q = match target {
                    DType::Q8_0 => quantize_q8_0(&scratch)?,
                    DType::Q4_0 => quantize_q4_0(&scratch)?,
                    _ => unreachable!(),
                };
                q_out.extend_from_slice(&chunk_q);
            }
            writer.write_tensor(dst_name, target, &shape_u64, &q_out)?;
        } else {
            let mut f32_bytes = Vec::with_capacity(rows * cols * 4);
            for start_r in (0..rows).step_by(CHUNK_ROWS) {
                let end_r = (start_r + CHUNK_ROWS).min(rows);
                scratch.clear();
                decode_st_into_f32(view.dtype(), &raw[start_r * row_bytes..end_r * row_bytes], &mut scratch)?;
                for &v in &scratch {
                    f32_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            writer.write_tensor(dst_name, DType::F32, &shape_u64, &f32_bytes)?;
        }
        Ok(())
    }

    /// Out-of-core chunked Top-K teacher logit extraction directly from `mmap`.
    /// Scans `weight_name` (`[vocab, d_model]`) in 2048-row blocks across CPU threads
    /// (~8 MiB peak scratch) to build a compact Stage 2 sub-vocabulary problem.
    fn compute_topk_teacher_subproblem(
        &self,
        weight_name: &str,
        h_normed: &[f32],
        total_tokens: usize,
        d_model: usize,
        targets: &[i32],
        top_k: usize,
    ) -> Result<TopKSubproblem> {
        let &shard_idx = self
            .index
            .get(weight_name)
            .ok_or_else(|| anyhow!("missing tensor '{weight_name}' in safetensors"))?;
        let st = SafeTensors::deserialize(&self.mmaps[shard_idx])?;
        let view = st.tensor(weight_name)?;
        let shape = view.shape();
        ensure!(
            shape.len() == 2 && shape[1] == d_model,
            "lm_head '{weight_name}' shape {:?} mismatch d_model={d_model}",
            shape
        );
        let vocab = shape[0];
        let k = top_k.min(vocab).max(1);
        let elem_bytes = st_dtype_bytes(view.dtype())?;
        let row_bytes = d_model * elem_bytes;
        let raw = view.data();

        // Maintain top-K (logit, vocab_id) per token while streaming vocab rows in chunks
        let mut per_tok_top: Vec<Vec<(f32, usize)>> =
            vec![Vec::with_capacity(k + 1); total_tokens];

        const CHUNK_ROWS: usize = 2048;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);

        let mut chunk_f32 = Vec::with_capacity(CHUNK_ROWS.min(vocab) * d_model);
        for start_v in (0..vocab).step_by(CHUNK_ROWS) {
            let end_v = (start_v + CHUNK_ROWS).min(vocab);
            let n_rows = end_v - start_v;
            chunk_f32.clear();
            decode_st_into_f32(
                view.dtype(),
                &raw[start_v * row_bytes..end_v * row_bytes],
                &mut chunk_f32,
            )?;

            // Compute dots in parallel over vocab rows -> partial top-K per thread, then merge
            let rows_per_t = n_rows.div_ceil(n_threads);
            let partials: Vec<Vec<Vec<(f32, usize)>>> = std::thread::scope(|s| {
                let mut handles = Vec::new();
                for t_idx in 0..n_threads {
                    let r0 = t_idx * rows_per_t;
                    if r0 >= n_rows {
                        break;
                    }
                    let r1 = (r0 + rows_per_t).min(n_rows);
                    let w_slice = &chunk_f32[r0 * d_model..r1 * d_model];
                    let v_base = start_v + r0;
                    handles.push(s.spawn(move || {
                        let mut local: Vec<Vec<(f32, usize)>> =
                            vec![Vec::with_capacity(k + 1); total_tokens];
                        for (rel_v, w_row) in w_slice.chunks_exact(d_model).enumerate() {
                            let vid = v_base + rel_v;
                            for tok in 0..total_tokens {
                                let h_row = &h_normed[tok * d_model..(tok + 1) * d_model];
                                let dot: f32 =
                                    h_row.iter().zip(w_row.iter()).map(|(a, b)| a * b).sum();
                                insert_topk(&mut local[tok], dot, vid, k);
                            }
                        }
                        local
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            for local in partials {
                for tok in 0..total_tokens {
                    for &(val, vid) in &local[tok] {
                        insert_topk(&mut per_tok_top[tok], val, vid, k);
                    }
                }
            }
        }

        // Union of all per-token top-K IDs + true ground-truth targets
        let mut active_set = BTreeSet::new();
        for top in &per_tok_top {
            for &(_, vid) in top {
                active_set.insert(vid);
            }
        }
        for &tgt in targets {
            let tid = tgt as usize;
            ensure!(tid < vocab, "target token id {tid} out of vocab {vocab}");
            active_set.insert(tid);
        }
        let active_ids: Vec<usize> = active_set.into_iter().collect();
        let u = active_ids.len();

        let id_to_sub: HashMap<usize, i32> = active_ids
            .iter()
            .enumerate()
            .map(|(i, &vid)| (vid, i as i32))
            .collect();
        let sub_targets: Vec<i32> = targets.iter().map(|&t| id_to_sub[&(t as usize)]).collect();

        // Decode ONLY the U active rows from mmap (`U * d_model`, typically < 4 MiB)
        let (_, sub_rows) = self.read_2d_rows_f32(weight_name, &active_ids)?;

        // Transpose [U, d_model] -> [d_model, U] for GPU matmul + compute exact teacher sub-logits
        let mut sub_lm_head_t = vec![0.0f32; d_model * u];
        for r in 0..u {
            for c in 0..d_model {
                sub_lm_head_t[c * u + r] = sub_rows[r * d_model + c];
            }
        }

        let mut teacher_sub_logits = vec![0.0f32; total_tokens * u];
        for tok in 0..total_tokens {
            let h_row = &h_normed[tok * d_model..(tok + 1) * d_model];
            for col in 0..u {
                let w_row = &sub_rows[col * d_model..(col + 1) * d_model];
                teacher_sub_logits[tok * u + col] =
                    h_row.iter().zip(w_row.iter()).map(|(a, b)| a * b).sum();
            }
        }

        Ok(TopKSubproblem {
            active_vocab_len: u,
            sub_lm_head_t,
            teacher_sub_logits,
            sub_targets,
        })
    }
}

fn insert_topk(buf: &mut Vec<(f32, usize)>, val: f32, vid: usize, k: usize) {
    if buf.len() < k {
        buf.push((val, vid));
        if buf.len() == k {
            buf.sort_by(|a, b| b.0.total_cmp(&a.0));
        }
        return;
    }
    if val > buf[k - 1].0 {
        buf[k - 1] = (val, vid);
        let mut i = k - 1;
        while i > 0 && buf[i].0 > buf[i - 1].0 {
            buf.swap(i, i - 1);
            i -= 1;
        }
    }
}

fn st_dtype_bytes(dtype: StDtype) -> Result<usize> {
    match dtype {
        StDtype::F32 => Ok(4),
        StDtype::F16 | StDtype::BF16 => Ok(2),
        other => bail!("unsupported safetensors dtype {:?}", other),
    }
}

fn decode_st_into_f32(dtype: StDtype, raw: &[u8], out: &mut Vec<f32>) -> Result<()> {
    match dtype {
        StDtype::F32 => {
            out.reserve(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(())
        }
        StDtype::F16 => {
            out.reserve(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(())
        }
        StDtype::BF16 => {
            out.reserve(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(())
        }
        other => bail!("unsupported safetensors dtype {:?}", other),
    }
}

fn decode_st_to_f32(dtype: StDtype, raw: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    decode_st_into_f32(dtype, raw, &mut out)?;
    Ok(out)
}

fn load_raw_teacher_layer(
    store: &LazySafetensorsStore,
    layer_idx: usize,
) -> Result<RawTeacherLayerWeights> {
    let p = format!("model.layers.{layer_idx}");
    let input_layernorm = store.read_1d_f32(&format!("{p}.input_layernorm.weight"))?;
    let (q_proj_shape, q_proj) = store.read_2d_f32(&format!("{p}.self_attn.q_proj.weight"))?;
    let q_bias_name = format!("{p}.self_attn.q_proj.bias");
    let q_bias = if store.has_tensor(&q_bias_name) {
        Some(store.read_1d_f32(&q_bias_name)?)
    } else {
        None
    };
    let (k_proj_shape, k_proj) = store.read_2d_f32(&format!("{p}.self_attn.k_proj.weight"))?;
    let k_bias_name = format!("{p}.self_attn.k_proj.bias");
    let k_bias = if store.has_tensor(&k_bias_name) {
        Some(store.read_1d_f32(&k_bias_name)?)
    } else {
        None
    };
    let (v_proj_shape, v_proj) = store.read_2d_f32(&format!("{p}.self_attn.v_proj.weight"))?;
    let v_bias_name = format!("{p}.self_attn.v_proj.bias");
    let v_bias = if store.has_tensor(&v_bias_name) {
        Some(store.read_1d_f32(&v_bias_name)?)
    } else {
        None
    };
    let (o_proj_shape, o_proj) = store.read_2d_f32(&format!("{p}.self_attn.o_proj.weight"))?;
    let post_attention_layernorm =
        store.read_1d_f32(&format!("{p}.post_attention_layernorm.weight"))?;
    let (gate_proj_shape, gate_proj) = store.read_2d_f32(&format!("{p}.mlp.gate_proj.weight"))?;
    let (up_proj_shape, up_proj) = store.read_2d_f32(&format!("{p}.mlp.up_proj.weight"))?;
    let (down_proj_shape, down_proj) = store.read_2d_f32(&format!("{p}.mlp.down_proj.weight"))?;

    Ok(RawTeacherLayerWeights {
        input_layernorm,
        q_proj_shape,
        q_proj,
        q_bias,
        k_proj_shape,
        k_proj,
        k_bias,
        v_proj_shape,
        v_proj,
        v_bias,
        o_proj_shape,
        o_proj,
        post_attention_layernorm,
        gate_proj_shape,
        gate_proj,
        up_proj_shape,
        up_proj,
        down_proj_shape,
        down_proj,
    })
}

fn rmsnorm_cpu(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let d = weight.len();
    let mut out = vec![0.0f32; x.len()];
    for (src, dst) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mean_sq: f32 = src.iter().map(|v| v * v).sum::<f32>() / (d as f32);
        let inv_rms = (mean_sq + eps).sqrt().recip();
        for i in 0..d {
            dst[i] = src[i] * inv_rms * weight[i];
        }
    }
    out
}

/// Seed a single `MambaS6Layer<TrainBackend>` directly from raw HF teacher weights
/// using GQA-aware head expansion (`v_proj` repeated across `n_heads / n_kv_heads`)
/// and gentle residual-safe scaling so every layer starts with high cosine similarity.
fn seed_student_layer_from_raw(
    raw: &RawTeacherLayerWeights,
    t_cfg: &LlamaTeacherConfig,
    student_cfg: &SsmLmConfig,
    device: &WgpuDevice,
) -> Result<MambaS6Layer<TrainBackend>> {
    let mut s_layer = MambaS6Layer::<TrainBackend>::new(student_cfg, device);
    s_layer.norm.weight = Param::from_tensor(
        Tensor::<TrainBackend, 1>::from_floats(raw.input_layernorm.as_slice(), device)
            .require_grad(),
    );

    let d_model = student_cfg.d_model;
    let d_inner = student_cfg.d_inner();
    let head_dim = t_cfg.head_dim();
    let kv_rep = (t_cfg.n_heads / t_cfg.n_kv_heads).max(1);

    // raw.v_proj has HF shape [kv_dim, d_model]; raw.q_proj has [q_dim, d_model].
    // Burn Linear `in_proj` expects [d_model, 2*d_inner] = [x_branch(d_inner) | z_branch(d_inner)].
    //
    // Antisymmetric SiLU-identity transfer (d_inner = 2 * d_model):
    //   x_branch[0..d_model]        = +V  (GQA-expanded)
    //   x_branch[d_model..2*d_model]= -V  => SiLU(+v) - SiLU(-v) == v exactly!
    //   z_branch[0..d_model]        = +Q  (data-dependent active gate, MambaInLlama)
    //   z_branch[d_model..2*d_model]= +Q
    //   out_proj[0..d_model]        = +0.25 * O
    //   out_proj[d_model..2*d_model]= -0.25 * O
    // Zero random Kaiming noise in the expanded half and full O(1) gradient flow from step 0.
    let kv_dim = raw.v_proj_shape[0];
    let q_dim = raw.q_proj_shape[0];
    let mut in_vals = vec![0.0f32; d_model * (2 * d_inner)];
    for r in 0..d_model {
        for kv_h in 0..t_cfg.n_kv_heads {
            for g in 0..kv_rep {
                let dst_head = kv_h * kv_rep + g;
                for d in 0..head_dim {
                    let src_c = kv_h * head_dim + d;
                    let dst_c = dst_head * head_dim + d;
                    if src_c < kv_dim && dst_c < d_model {
                        let v_val = raw.v_proj[src_c * d_model + r];
                        in_vals[r * (2 * d_inner) + dst_c] = v_val;
                        if dst_c + d_model < d_inner {
                            in_vals[r * (2 * d_inner) + (dst_c + d_model)] = -v_val;
                        }
                    }
                }
            }
        }
        for c in 0..q_dim.min(d_model) {
            let q_val = raw.q_proj[c * d_model + r];
            in_vals[r * (2 * d_inner) + d_inner + c] = q_val;
            if c + d_model < d_inner {
                in_vals[r * (2 * d_inner) + d_inner + c + d_model] = q_val;
            }
        }
    }
    s_layer.in_proj.weight = Param::from_tensor(
        Tensor::<TrainBackend, 1>::from_floats(in_vals.as_slice(), device)
            .reshape([d_model, 2 * d_inner])
            .require_grad(),
    );

    // raw.o_proj has HF shape [d_model, d_model]; Burn Linear expects [d_inner, d_model].
    let o_rows = raw.o_proj_shape[1];
    let o_cols = raw.o_proj_shape[0];
    let mut out_vals = vec![0.0f32; d_inner * d_model];
    let copy_rows = o_rows.min(d_model);
    let copy_cols = o_cols.min(d_model);
    for r in 0..copy_rows {
        for c in 0..copy_cols {
            let o_val = raw.o_proj[c * o_rows + r] * 0.25;
            out_vals[r * d_model + c] = o_val;
            if r + d_model < d_inner {
                out_vals[(r + d_model) * d_model + c] = -o_val;
            }
        }
    }
    s_layer.out_proj.weight = Param::from_tensor(
        Tensor::<TrainBackend, 1>::from_floats(out_vals.as_slice(), device)
            .reshape([d_inner, d_model])
            .require_grad(),
    );

    Ok(s_layer)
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

/// Strategy for choosing which layers preserve exact GQA Sliding-Window Attention
/// (`FLAG_HAS_HYBRID_ATTN`) vs distilling to Mamba-2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum HybridSelectionMode {
    /// Uniform stride (`layer_idx % hybrid_attn_every == 0`, preserving Layer 0 anchor).
    #[default]
    Uniform,
    /// Mini-PostNAS (Jet-Nemotron / Granite-4 inspired): measures per-layer relative
    /// teacher attention energy (`||t_attn - h||_rms / ||h||_rms`) in O(1 layer) VRAM,
    /// locks Layer 0 as anchor, and allocates remaining budget to the highest-energy layers.
    PostNas,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillConfig {
    pub temperature: f32,
    pub stage1_hidden_steps: usize,
    pub stage2_kl_steps: usize,
    pub alpha_kl: f32,
    pub lr: f64,
    #[serde(default = "default_mini_batch_size")]
    pub mini_batch_size: usize,
    #[serde(default = "default_stage2_layers")]
    pub stage2_layers: usize,
    #[serde(default = "default_top_k_vocab")]
    pub top_k_vocab: usize,
    #[serde(default)]
    pub stage2_lr: Option<f64>,
    /// Preserve 1 exact GQA Sliding-Window Attention layer every `N` layers
    /// (`0` = pure Mamba-2; e.g. `8` = 1:8 Hybrid Mamba-2 + GQA SWA).
    #[serde(default)]
    pub hybrid_attn_every: usize,
    /// Layer selection policy (`Uniform` stride vs `PostNas` attention-energy ranking).
    #[serde(default)]
    pub hybrid_selection: HybridSelectionMode,
    /// Optional explicit budget of hybrid attention layers (overrides count implied by `hybrid_attn_every`).
    #[serde(default)]
    pub hybrid_budget: Option<usize>,
    /// Fixed O(1) circular sliding-window KV cache length for preserved hybrid layers.
    #[serde(default = "default_attn_window_size")]
    pub attn_window_size: usize,
    /// Gradient accumulation micro-steps per AdamW update (`>= 1`; simulates larger
    /// effective batch sizes in strict O(1) GPU VRAM).
    #[serde(default = "default_grad_accum_steps")]
    pub grad_accum_steps: usize,
    /// Optional directory for atomic per-layer resumable checkpoints (`--resume-dir`).
    #[serde(default)]
    pub resume_dir: Option<PathBuf>,
    /// Optional corpus SHA-256 fingerprint verified when resuming from `resume_dir`.
    #[serde(default)]
    pub corpus_sha256: Option<String>,
    /// Progressive Stage 2 sequence-length curriculum (RADLADS-inspired: first half
    /// of Stage 2 steps train on `eff_len / 2`, second half on full `eff_len`).
    #[serde(default)]
    pub stage2_curriculum: bool,
}

fn default_mini_batch_size() -> usize {
    4
}
fn default_stage2_layers() -> usize {
    3
}
fn default_top_k_vocab() -> usize {
    128
}
fn default_attn_window_size() -> usize {
    512
}
fn default_grad_accum_steps() -> usize {
    1
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            stage1_hidden_steps: 24,
            stage2_kl_steps: 40,
            alpha_kl: 0.7,
            lr: 3.0e-3,
            mini_batch_size: default_mini_batch_size(),
            stage2_layers: default_stage2_layers(),
            top_k_vocab: default_top_k_vocab(),
            stage2_lr: None,
            hybrid_attn_every: 0,
            hybrid_selection: HybridSelectionMode::Uniform,
            hybrid_budget: None,
            attn_window_size: default_attn_window_size(),
            grad_accum_steps: default_grad_accum_steps(),
            resume_dir: None,
            corpus_sha256: None,
            stage2_curriculum: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillReport {
    pub stage1_mse_start: f32,
    pub stage1_mse_end: f32,
    pub stage1_cos_sim_start: f32,
    pub stage1_cos_sim_end: f32,
    pub stage2_loss_start: f32,
    pub stage2_loss_end: f32,
    pub kl_start: f32,
    pub kl_end: f32,
    pub teacher_top1_agreement: f32,
    pub teacher_top5_agreement: f32,
    #[serde(default)]
    pub hybrid_layers: Vec<usize>,
}

fn cosine_lr(base_lr: f64, step: usize, total_steps: usize) -> f64 {
    if total_steps <= 1 {
        return base_lr;
    }
    let min_lr = base_lr * 0.1;
    let progress = (step as f64) / ((total_steps - 1) as f64);
    min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

/// Outlier-immune per-token RMS-normalized hidden-state alignment loss.
///
/// Matches `RMSNorm(student)` against `RMSNorm(teacher)` token-by-token so
/// Llama/SmolLM2/Qwen2 "massive activations" on token 0 (~500x spikes) never
/// drown out gradients for content tokens, plus a gentle log-RMS magnitude term.
/// Residual-free MOHAWK Stage 1 training loss: aligns BOTH the pure mixer delta
/// (`s_out - s_in` vs `t_target - t_in`) normalized by teacher attention-delta
/// energy AND the total post-attention hidden state (`s_out` vs `t_target`).
/// Performs zero GPU->CPU readbacks during training steps.
fn delta_alignment_loss<B: Backend>(
    s_in: Tensor<B, 3>,
    s_out: Tensor<B, 3>,
    t_in: Tensor<B, 3>,
    t_target: Tensor<B, 3>,
) -> Tensor<B, 1> {
    let total_loss = layer_alignment_loss_tensor(s_out.clone(), t_target.clone());

    let s_delta = s_out.clone() - s_in;
    let t_delta = t_target.clone() - t_in;

    // Normalize error by batch-mean teacher attention-delta energy (immune to
    // single-token near-zero-delta division spikes while preventing deep residual
    // streams from hiding mixer errors behind the identity skip).
    let mean_delta_energy = t_delta.clone().powf_scalar(2.0).mean().add_scalar(1e-2);
    let err_sq_mean = (s_out - t_target).powf_scalar(2.0).mean();
    let rel_delta_mse = err_sq_mean.div(mean_delta_energy);

    let s_d_rms = s_delta
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(1e-5)
        .sqrt();
    let t_d_rms = t_delta
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(1e-5)
        .sqrt();
    let delta_cos = (s_delta.div(s_d_rms) * t_delta.div(t_d_rms))
        .mean_dim(2)
        .mean();
    let delta_cos_loss = delta_cos.neg().add_scalar(1.0);

    rel_delta_mse + delta_cos_loss.mul_scalar(0.5) + total_loss.mul_scalar(0.5)
}

fn layer_alignment_loss_tensor<B: Backend>(
    student: Tensor<B, 3>,
    teacher: Tensor<B, 3>,
) -> Tensor<B, 1> {
    let s_rms = student
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(1e-6)
        .sqrt();
    let t_rms = teacher
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(1e-6)
        .sqrt();

    let s_unit = student.div(s_rms.clone());
    let t_unit = teacher.div(t_rms.clone());

    // Per-token unit-RMS MSE in [0, 4]; equals 2 * (1 - cosine_similarity)
    let unit_mse = (s_unit - t_unit).powf_scalar(2.0).mean();
    let scale_loss = (s_rms.log() - t_rms.log()).powf_scalar(2.0).mean();
    unit_mse + scale_loss.mul_scalar(0.1)
}

/// Evaluate unit-RMS MSE and cosine similarity strictly on the non-autodiff
/// `Wgpu` backend so evaluation passes never allocate Autodiff graph nodes.
fn eval_layer_alignment(student: Tensor<Wgpu, 3>, teacher: Tensor<Wgpu, 3>) -> (f32, f32) {
    let s_rms = student
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(1e-6)
        .sqrt();
    let t_rms = teacher
        .clone()
        .powf_scalar(2.0)
        .mean_dim(2)
        .add_scalar(1e-6)
        .sqrt();

    let s_unit = student.div(s_rms);
    let t_unit = teacher.div(t_rms);

    let unit_mse = (s_unit.clone() - t_unit.clone()).powf_scalar(2.0).mean();
    let cos_sim = (s_unit * t_unit).mean_dim(2).mean();
    (scalar_f32(unit_mse), scalar_f32(cos_sim))
}

/// Compute Top-1 and Top-5 argmax agreement between student and teacher logits
/// over `[total_tokens, vocab_sub]`.
fn compute_teacher_agreement(
    student_logits: &[f32],
    teacher_logits: &[f32],
    total_tokens: usize,
    vocab_sub: usize,
) -> (f32, f32) {
    if total_tokens == 0 || vocab_sub == 0 {
        return (0.0, 0.0);
    }
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;
    for tok in 0..total_tokens {
        let s_row = &student_logits[tok * vocab_sub..(tok + 1) * vocab_sub];
        let t_row = &teacher_logits[tok * vocab_sub..(tok + 1) * vocab_sub];

        let t_best = t_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);

        let mut s_ranked: Vec<(usize, f32)> = s_row.iter().copied().enumerate().collect();
        s_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        if s_ranked.first().map(|&(i, _)| i) == Some(t_best) {
            top1_hits += 1;
        }
        if s_ranked.iter().take(5).any(|&(i, _)| i == t_best) {
            top5_hits += 1;
        }
    }
    (
        top1_hits as f32 / total_tokens as f32,
        top5_hits as f32 / total_tokens as f32,
    )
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
    let prepared = prepare_distillation(teacher, token_sequences, student_cfg, distill_cfg, device)?;
    run_mohawk_stages(prepared, student_cfg, distill_cfg, device)
}

struct PreparedDistillation {
    student: MambaS6Lm<TrainBackend>,
    flat_in: Vec<i32>,
    flat_tgt: Vec<i32>,
    batch_size: usize,
    eff_len: usize,
    t_logits_vec: Option<Vec<f32>>,
    t_hiddens_vecs: Vec<Vec<f32>>,
}

fn prepare_distillation(
    teacher: &LlamaTeacher<Wgpu>,
    token_sequences: &[Vec<i32>],
    student_cfg: &SsmLmConfig,
    distill_cfg: &DistillConfig,
    device: &WgpuDevice,
) -> Result<PreparedDistillation> {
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

    // 1. Precompute frozen teacher logits & per-layer hidden states once (only if needed)
    let (t_logits_vec, t_hiddens_vecs) =
        if distill_cfg.stage1_hidden_steps > 0 || distill_cfg.stage2_kl_steps > 0 {
            let t_input = Tensor::<Wgpu, 1, Int>::from_ints(flat_in.as_slice(), device)
                .reshape([batch_size, eff_len]);
            let (t_logits_wgpu, t_hiddens_wgpu) = teacher.forward_with_hiddens(t_input);
            let logits = if distill_cfg.stage2_kl_steps > 0 {
                Some(
                    t_logits_wgpu
                        .into_data()
                        .as_slice::<f32>()
                        .map_err(|e| anyhow!("teacher logits read error: {e:?}"))?
                        .to_vec(),
                )
            } else {
                None
            };
            let hiddens: Vec<Vec<f32>> = if distill_cfg.stage1_hidden_steps > 0 {
                t_hiddens_wgpu
                    .into_iter()
                    .map(|h| {
                        h.into_data()
                            .as_slice::<f32>()
                            .map(|s| s.to_vec())
                            .map_err(|e| anyhow!("teacher hidden read error: {e:?}"))
                    })
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            };
            (logits, hiddens)
        } else {
            (None, Vec::new())
        };

    // 2. Isomorphic weight transfer (before caller drops teacher to reclaim GPU VRAM)
    let student = transfer_transformer_to_mamba(teacher, student_cfg, device)?;

    Ok(PreparedDistillation {
        student,
        flat_in,
        flat_tgt,
        batch_size,
        eff_len,
        t_logits_vec,
        t_hiddens_vecs,
    })
}

fn run_mohawk_stages(
    prep: PreparedDistillation,
    student_cfg: &SsmLmConfig,
    distill_cfg: &DistillConfig,
    device: &WgpuDevice,
) -> Result<(MambaS6Lm<TrainBackend>, DistillReport)> {
    let mut student = prep.student;
    let total_tokens = prep.batch_size * prep.eff_len;
    let s_input = Tensor::<TrainBackend, 1, Int>::from_ints(prep.flat_in.as_slice(), device)
        .reshape([prep.batch_size, prep.eff_len]);
    let s_targets = Tensor::<TrainBackend, 1, Int>::from_ints(prep.flat_tgt.as_slice(), device);

    let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();

    // Stage 1 — Hidden-State Alignment (per-layer MSE)
    let mut stage1_mse_start = 0.0f32;
    let mut stage1_mse_end = 0.0f32;
    if distill_cfg.stage1_hidden_steps > 0 {
        let teacher_hiddens: Vec<Tensor<TrainBackend, 3>> = prep
            .t_hiddens_vecs
            .iter()
            .map(|v| {
                Tensor::<TrainBackend, 1>::from_floats(v.as_slice(), device).reshape([
                    prep.batch_size,
                    prep.eff_len,
                    student_cfg.d_model,
                ])
            })
            .collect();
        let n_layers = teacher_hiddens.len() as f32;

        for step in 0..distill_cfg.stage1_hidden_steps {
            let s_hiddens = student.forward_hiddens_only(s_input.clone());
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
    }

    // Stage 2 — End-to-End KL-Divergence + Cross-Entropy Distillation
    let mut stage2_loss_start = 0.0f32;
    let mut stage2_loss_end = 0.0f32;
    let mut kl_start = 0.0f32;
    let mut kl_end = 0.0f32;
    if distill_cfg.stage2_kl_steps > 0 {
        let t_logits_vec = prep
            .t_logits_vec
            .ok_or_else(|| anyhow!("missing precomputed teacher logits for Stage 2"))?;
        let teacher_logits =
            Tensor::<TrainBackend, 1>::from_floats(t_logits_vec.as_slice(), device)
                .reshape([total_tokens, student_cfg.vocab_size]);
        let criterion = CrossEntropyLossConfig::new().init(device);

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
    }

    Ok((
        student,
        DistillReport {
            stage1_mse_start,
            stage1_mse_end,
            stage1_cos_sim_start: 0.0,
            stage1_cos_sim_end: 0.0,
            stage2_loss_start,
            stage2_loss_end,
            kl_start,
            kl_end,
            teacher_top1_agreement: 0.0,
            teacher_top5_agreement: 0.0,
            hybrid_layers: Vec::new(),
        },
    ))
}

/// CPU-resident SwiGLU MLP weights kept out of GPU VRAM during Stage 1 training
/// and uploaded only when needed for inference propagation or Stage 2.
struct RawMlpWeights {
    post_attention_layernorm: Vec<f32>,
    gate_proj: Vec<f32>,
    gate_proj_shape: [usize; 2],
    up_proj: Vec<f32>,
    up_proj_shape: [usize; 2],
    down_proj: Vec<f32>,
    down_proj_shape: [usize; 2],
}

impl RawMlpWeights {
    fn from_teacher(raw: &RawTeacherLayerWeights) -> Self {
        Self {
            post_attention_layernorm: raw.post_attention_layernorm.clone(),
            gate_proj: raw.gate_proj.clone(),
            gate_proj_shape: raw.gate_proj_shape,
            up_proj: raw.up_proj.clone(),
            up_proj_shape: raw.up_proj_shape,
            down_proj: raw.down_proj.clone(),
            down_proj_shape: raw.down_proj_shape,
        }
    }
}

/// Frozen pretrained SwiGLU MLP block preserved verbatim from the Transformer teacher
/// (MOHAWK / MambaInLlama): passes exact gradients backward through the MLP into the
/// trainable `MambaS6Layer` with zero MLP parameter gradients and zero AdamW overhead.
#[derive(Clone, Debug)]
struct FrozenSwiGluMlp<B: Backend> {
    post_norm_w: Tensor<B, 1>,
    gate_w: Tensor<B, 2>, // [d_model, d_ff]
    up_w: Tensor<B, 2>,   // [d_model, d_ff]
    down_w: Tensor<B, 2>, // [d_ff, d_model]
    eps: f32,
}

impl<B: Backend> FrozenSwiGluMlp<B> {
    fn from_raw_mlp(raw: &RawMlpWeights, eps: f32, device: &B::Device) -> Self {
        let post_norm_w =
            Tensor::<B, 1>::from_floats(raw.post_attention_layernorm.as_slice(), device);
        let gate_w = Tensor::<B, 1>::from_floats(raw.gate_proj.as_slice(), device)
            .reshape(raw.gate_proj_shape)
            .transpose();
        let up_w = Tensor::<B, 1>::from_floats(raw.up_proj.as_slice(), device)
            .reshape(raw.up_proj_shape)
            .transpose();
        let down_w = Tensor::<B, 1>::from_floats(raw.down_proj.as_slice(), device)
            .reshape(raw.down_proj_shape)
            .transpose();
        Self {
            post_norm_w,
            gate_w,
            up_w,
            down_w,
            eps,
        }
    }

    fn forward(&self, h: Tensor<B, 3>) -> Tensor<B, 3> {
        let variance = h.clone().powf_scalar(2.0).mean_dim(2);
        let inv_rms = (variance + self.eps).sqrt().recip();
        let w = self.post_norm_w.clone().unsqueeze::<2>().unsqueeze::<3>();
        let h_norm = h.clone() * inv_rms * w;

        let gate = silu(h_norm.clone().matmul(self.gate_w.clone().unsqueeze::<3>()));
        let up = h_norm.matmul(self.up_w.clone().unsqueeze::<3>());
        let mlp = (gate * up).matmul(self.down_w.clone().unsqueeze::<3>());
        h + mlp
    }
}

impl FrozenSwiGluMlp<TrainBackend> {
    fn valid(&self) -> FrozenSwiGluMlp<Wgpu> {
        FrozenSwiGluMlp {
            post_norm_w: self.post_norm_w.clone().inner(),
            gate_w: self.gate_w.clone().inner(),
            up_w: self.up_w.clone().inner(),
            down_w: self.down_w.clone().inner(),
            eps: self.eps,
        }
    }
}

#[derive(Module, Debug)]
struct Stage2Tail<B: Backend> {
    layers: Vec<MambaS6Layer<B>>,
    norm_f: RmsNorm<B>,
}

impl<B: Backend> Stage2Tail<B> {
    fn forward(&self, mut h: Tensor<B, 3>, mlps: &[FrozenSwiGluMlp<B>]) -> Tensor<B, 3> {
        for (layer, mlp) in self.layers.iter().zip(mlps.iter()) {
            h = mlp.forward(layer.forward(h));
        }
        self.norm_f.forward(h)
    }
}

fn extract_raw_mlp_tensors(
    layer_idx: usize,
    raw: &RawTeacherLayerWeights,
) -> Vec<ExtractedTensorF32> {
    let p = format!("backbone.layers.{layer_idx}.mlp");
    vec![
        (
            format!("{p}.post_norm.weight"),
            vec![raw.post_attention_layernorm.len() as u64],
            raw.post_attention_layernorm.clone(),
        ),
        (
            format!("{p}.gate_proj.weight"),
            vec![raw.gate_proj_shape[0] as u64, raw.gate_proj_shape[1] as u64],
            raw.gate_proj.clone(),
        ),
        (
            format!("{p}.up_proj.weight"),
            vec![raw.up_proj_shape[0] as u64, raw.up_proj_shape[1] as u64],
            raw.up_proj.clone(),
        ),
        (
            format!("{p}.down_proj.weight"),
            vec![raw.down_proj_shape[0] as u64, raw.down_proj_shape[1] as u64],
            raw.down_proj.clone(),
        ),
    ]
}

fn extract_raw_hybrid_attn_tensors(
    layer_idx: usize,
    raw: &RawTeacherLayerWeights,
    t_cfg: &LlamaTeacherConfig,
    window_size: usize,
) -> Vec<ExtractedTensorF32> {
    let p = format!("backbone.layers.{layer_idx}");
    let mut out = Vec::with_capacity(9);
    out.push((
        format!("{p}.norm.weight"),
        vec![raw.input_layernorm.len() as u64],
        raw.input_layernorm.clone(),
    ));
    out.push((
        format!("{p}.attn.meta"),
        vec![4],
        vec![
            t_cfg.n_heads as f32,
            t_cfg.n_kv_heads as f32,
            window_size.max(1) as f32,
            t_cfg.rope_theta,
        ],
    ));
    out.push((
        format!("{p}.attn.q_proj.weight"),
        vec![raw.q_proj_shape[0] as u64, raw.q_proj_shape[1] as u64],
        raw.q_proj.clone(),
    ));
    if let Some(qb) = &raw.q_bias {
        out.push((format!("{p}.attn.q_proj.bias"), vec![qb.len() as u64], qb.clone()));
    }
    out.push((
        format!("{p}.attn.k_proj.weight"),
        vec![raw.k_proj_shape[0] as u64, raw.k_proj_shape[1] as u64],
        raw.k_proj.clone(),
    ));
    if let Some(kb) = &raw.k_bias {
        out.push((format!("{p}.attn.k_proj.bias"), vec![kb.len() as u64], kb.clone()));
    }
    out.push((
        format!("{p}.attn.v_proj.weight"),
        vec![raw.v_proj_shape[0] as u64, raw.v_proj_shape[1] as u64],
        raw.v_proj.clone(),
    ));
    if let Some(vb) = &raw.v_bias {
        out.push((format!("{p}.attn.v_proj.bias"), vec![vb.len() as u64], vb.clone()));
    }
    out.push((
        format!("{p}.attn.o_proj.weight"),
        vec![raw.o_proj_shape[0] as u64, raw.o_proj_shape[1] as u64],
        raw.o_proj.clone(),
    ));
    out
}

#[inline]
fn is_hybrid_attn_layer(
    layer_idx: usize,
    stage2_start_layer: usize,
    hybrid_attn_every: usize,
) -> bool {
    if hybrid_attn_every == 0 {
        return false;
    }
    if hybrid_attn_every == 1 {
        return layer_idx < stage2_start_layer;
    }
    // Preserve Layer 0 (critical embedding -> attention-sink anchor, as in Jamba/Nemotron-H)
    // and every N-th layer strictly before the Stage 2 Mamba refinement tail.
    layer_idx.is_multiple_of(hybrid_attn_every) && layer_idx < stage2_start_layer
}

/// Deterministic mini-PostNAS layer selector: locks Layer 0 as mandatory anchor
/// (when `budget >= 1`) and assigns the remaining `budget - 1` slots to the layers
/// with the highest measured teacher attention-energy / induction sensitivity scores.
pub fn pick_topk_hybrid_layers(scores: &[(usize, f32)], budget: usize) -> BTreeSet<usize> {
    let mut selected = BTreeSet::new();
    if budget == 0 || scores.is_empty() {
        return selected;
    }
    if scores.iter().any(|&(idx, _)| idx == 0) {
        selected.insert(0);
    }
    let remaining = budget.saturating_sub(selected.len());
    if remaining == 0 {
        return selected;
    }
    let mut candidates: Vec<(usize, f32)> = scores
        .iter()
        .copied()
        .filter(|(idx, _)| !selected.contains(idx))
        .collect();
    candidates.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.cmp(&b.0))
    });
    for (idx, _) in candidates.into_iter().take(remaining) {
        selected.insert(idx);
    }
    selected
}

/// Compute per-layer teacher relative attention energy (`||t_attn - h||_rms / ||h||_rms`)
/// in strict `O(1 layer)` VRAM over a small probe subset (`<= 4` sequences) for mini-PostNAS.
#[allow(clippy::too_many_arguments)]
fn probe_teacher_attention_energy(
    store: &LazySafetensorsStore,
    t_cfg: &LlamaTeacherConfig,
    h_init: &[f32],
    num_seqs: usize,
    eff_len: usize,
    stage2_start_layer: usize,
    causal_mask: &Tensor<Wgpu, 4>,
    rope_cos: &Tensor<Wgpu, 4>,
    rope_sin: &Tensor<Wgpu, 4>,
    device: &WgpuDevice,
) -> Result<Vec<(usize, f32)>> {
    let probe_seqs = num_seqs.min(4).max(1);
    let seq_stride = eff_len * t_cfg.d_model;
    let mut h_probe = h_init[..probe_seqs * seq_stride].to_vec();
    let mut scores = Vec::with_capacity(stage2_start_layer);

    for layer_idx in 0..stage2_start_layer {
        let raw_teacher = load_raw_teacher_layer(store, layer_idx)?;
        let t_layer = LlamaTeacherLayer::<Wgpu>::from_raw_weights(t_cfg, &raw_teacher, device)?;

        let h_in = Tensor::<Wgpu, 1>::from_floats(h_probe.as_slice(), device)
            .reshape([probe_seqs, eff_len, t_cfg.d_model]);
        let t_attn = t_layer.forward_attn_only(h_in.clone(), causal_mask, rope_cos, rope_sin);

        let delta_rms: f32 = (t_attn.clone() - h_in.clone())
            .powf_scalar(2.0)
            .mean()
            .sqrt()
            .into_scalar()
            .elem();
        let in_rms: f32 = h_in
            .powf_scalar(2.0)
            .mean()
            .sqrt()
            .into_scalar()
            .elem();
        let energy = if delta_rms.is_finite() && in_rms.is_finite() {
            delta_rms / (in_rms + 1e-5)
        } else {
            0.0
        };
        scores.push((layer_idx, energy));

        if layer_idx + 1 < stage2_start_layer {
            let h_next = t_layer.forward_mlp_only(t_attn);
            h_probe = h_next
                .into_data()
                .as_slice::<f32>()
                .map_err(|e| anyhow!("postnas probe layer {layer_idx} readback error: {e:?}"))?
                .to_vec();
        }
        drop(t_layer);
        sync_gpu_wait(device);
    }

    Ok(scores)
}

/// Complete end-to-end pure Rust **Out-of-Core Layer-Wise Streaming MOHAWK** pipeline:
/// HF Transformer directory (`.safetensors` mmap) → bounded 3-thread pipeline
/// (`Prefetcher -> GPU Layer-Wise Stage 1 + Multi-Layer Top-K Stage 2 -> Streaming Quantizer/Writer`)
/// → page-aligned `.bssm` (`F32`/`Q8_0`/`Q4_0`) in **`O(1 layer)` VRAM & RAM**.
///
/// Scales cleanly from 135M → 0.5B → 7B+ teachers on 6 GiB consumer GPUs without OOM.
pub fn migrate_hf_transformer_to_bssm(
    hf_dir: impl AsRef<Path>,
    out_bssm: impl AsRef<Path>,
    token_sequences: &[Vec<i32>],
    d_state: usize,
    reversible: bool,
    target_quant: DType,
    distill_cfg: &DistillConfig,
) -> Result<DistillReport> {
    ensure!(!token_sequences.is_empty(), "need at least one token sequence for distillation");
    let seq_len = token_sequences[0].len();
    ensure!(seq_len >= 2, "sequences must have length >= 2 (input + target shift)");
    let num_seqs = token_sequences.len();
    let eff_len = seq_len - 1;
    let total_tokens = num_seqs * eff_len;
    let mini_bs = distill_cfg.mini_batch_size.clamp(1, num_seqs);

    let mut flat_in: Vec<usize> = Vec::with_capacity(total_tokens);
    let mut flat_tgt: Vec<i32> = Vec::with_capacity(total_tokens);
    for seq in token_sequences {
        ensure!(seq.len() == seq_len, "all sequences in a batch must share length");
        for &tok in &seq[..eff_len] {
            ensure!(tok >= 0, "negative token id {tok}");
            flat_in.push(tok as usize);
        }
        flat_tgt.extend_from_slice(&seq[1..]);
    }

    if !matches!(
        target_quant,
        DType::F32 | DType::Q8_0 | DType::Q4_0 | DType::Iq4Xs
    ) {
        bail!("unsupported target quantization {:?} for migration", target_quant);
    }

    let hf_dir = hf_dir.as_ref();
    let out_bssm = out_bssm.as_ref();
    let t_cfg = parse_llama_hf_config(hf_dir)?;
    let store = LazySafetensorsStore::open(hf_dir)?;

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

    let n_layers = t_cfg.n_layers;
    let stage2_window = if distill_cfg.stage2_kl_steps > 0 {
        distill_cfg.stage2_layers.clamp(1, n_layers)
    } else {
        0
    };
    let stage2_start_layer = n_layers.saturating_sub(stage2_window);
    let attn_window = distill_cfg.attn_window_size.max(1);

    // 1. Lookup ONLY the calibration token rows from mmap (< few MiB, never loads full vocab to GPU)
    let (emb_cols, h_init) = store.read_2d_rows_f32("model.embed_tokens.weight", &flat_in)?;
    ensure!(
        emb_cols == t_cfg.d_model,
        "embed_tokens cols ({emb_cols}) != d_model ({})",
        t_cfg.d_model
    );

    let device = WgpuDevice::default();
    let causal_mask = build_causal_mask::<Wgpu>(eff_len, &device);
    let (rope_cos, rope_sin) =
        build_rope_tables::<Wgpu>(eff_len, t_cfg.head_dim(), t_cfg.rope_theta, &device);

    // Resolve exact hybrid attention layer set (Uniform stride vs mini-PostNAS attention-energy probe)
    let uniform_hybrid_layers: BTreeSet<usize> = (0..stage2_start_layer)
        .filter(|&idx| is_hybrid_attn_layer(idx, stage2_start_layer, distill_cfg.hybrid_attn_every))
        .collect();
    let target_hybrid_budget = distill_cfg
        .hybrid_budget
        .map(|b| b.min(stage2_start_layer))
        .unwrap_or_else(|| uniform_hybrid_layers.len());

    let hybrid_layer_set: BTreeSet<usize> = match distill_cfg.hybrid_selection {
        HybridSelectionMode::Uniform => {
            if distill_cfg.hybrid_budget.is_some() && target_hybrid_budget != uniform_hybrid_layers.len() {
                // Evenly spaced layers with Layer 0 anchor matching explicit budget
                let mut set = BTreeSet::new();
                if target_hybrid_budget > 0 && stage2_start_layer > 0 {
                    for slot in 0..target_hybrid_budget {
                        let idx = (slot * stage2_start_layer) / target_hybrid_budget;
                        set.insert(idx);
                    }
                }
                set
            } else {
                uniform_hybrid_layers
            }
        }
        HybridSelectionMode::PostNas => {
            if target_hybrid_budget == 0 {
                BTreeSet::new()
            } else if target_hybrid_budget >= stage2_start_layer {
                (0..stage2_start_layer).collect()
            } else {
                let scores = probe_teacher_attention_energy(
                    &store,
                    &t_cfg,
                    &h_init,
                    num_seqs,
                    eff_len,
                    stage2_start_layer,
                    &causal_mask,
                    &rope_cos,
                    &rope_sin,
                    &device,
                )?;
                let chosen = pick_topk_hybrid_layers(&scores, target_hybrid_budget);
                eprintln!(
                    "[bgust-distill] mini-PostNAS selected {} hybrid layers: {:?} (top scores: {:?})",
                    chosen.len(),
                    chosen,
                    scores
                        .iter()
                        .filter(|(idx, _)| chosen.contains(idx))
                        .map(|(idx, sc)| (*idx, (sc * 1000.0).round() / 1000.0))
                        .collect::<Vec<_>>()
                );
                chosen
            }
        }
    };
    let has_hybrid_attn = !hybrid_layer_set.is_empty();

    let mut flags = FLAG_HAS_MLP;
    if reversible {
        flags |= FLAG_REVERSIBLE_COUPLING;
    }
    if t_cfg.tied_embeddings {
        flags |= FLAG_TIED_EMBEDDINGS;
    }
    if has_hybrid_attn {
        flags |= FLAG_HAS_HYBRID_ATTN;
    }
    let out_cfg = ModelConfig {
        arch: if has_hybrid_attn {
            ModelArch::HybridMamba2
        } else if reversible {
            ModelArch::ReversibleMamba2
        } else {
            ModelArch::Mamba2
        },
        quant: target_quant,
        n_layers: t_cfg.n_layers as u32,
        d_model: t_cfg.d_model as u32,
        d_state: d_state as u32,
        d_conv: 4,
        expand: 2,
        n_heads: if has_hybrid_attn {
            t_cfg.n_heads as u32
        } else {
            1
        },
        vocab_size: t_cfg.vocab_size as u32,
        flags,
    };

    // 2 global tensors (embeddings + norm_f) + optional untied lm_head + up to 14 tensors/layer
    let max_tensors = 3 + t_cfg.n_layers * 14;
    let mut writer = BssmStreamWriter::create(out_bssm, &out_cfg, max_tensors)?;

    // 2. Stream embeddings (and optional untied lm_head) directly mmap -> quantize -> disk,
    //    then immediately drop the buffer before starting GPU distillation.
    store.stream_2d_to_bssm(
        "model.embed_tokens.weight",
        "backbone.embeddings.weight",
        target_quant,
        &mut writer,
    )?;
    if !t_cfg.tied_embeddings && store.has_tensor("lm_head.weight") {
        store.stream_2d_to_bssm("lm_head.weight", "lm_head.weight", target_quant, &mut writer)?;
    }

    let seq_stride = eff_len * t_cfg.d_model;

    let mut stage1_mse_start_sum = 0.0f32;
    let mut stage1_mse_end_sum = 0.0f32;
    let mut stage1_cos_start_sum = 0.0f32;
    let mut stage1_cos_end_sum = 0.0f32;
    let mut stage2_loss_start = 0.0f32;
    let mut stage2_loss_end = 0.0f32;
    let mut kl_start = 0.0f32;
    let mut kl_end = 0.0f32;
    let mut teacher_top1_agreement = 0.0f32;
    let mut teacher_top5_agreement = 0.0f32;

    let mut ckpt_store = if let Some(dir) = &distill_cfg.resume_dir {
        let sig = CheckpointSignature {
            corpus_sha256: distill_cfg
                .corpus_sha256
                .clone()
                .unwrap_or_else(|| "unspecified".to_string()),
            n_layers,
            d_model: t_cfg.d_model,
            d_state,
            reversible,
            hybrid_attn_every: distill_cfg.hybrid_attn_every,
            num_seqs,
            eff_len,
        };
        Some(CheckpointStore::open_or_create(dir, sig)?)
    } else {
        None
    };
    let resume_from = ckpt_store
        .as_ref()
        .map(|s| s.completed_prefix_layers().min(stage2_start_layer))
        .unwrap_or(0);
    if resume_from > 0 {
        eprintln!(
            "[bgust-distill] resuming from verified checkpoint: skipping layers 0..{resume_from}/{n_layers}"
        );
    }

    // 3. Bounded 3-thread streaming pipeline (`sync_channel(1)` = strict O(1 layer) RAM/VRAM):
    //    - Thread 1 (Prefetcher): decodes layer L+1 from mmap while GPU trains layer L
    //    - Thread 2 (GPU main): teacher[L] forward (RoPE) -> drop teacher -> student[L] Stage 1
    //      (+ multi-layer Top-K Stage 2 on the final window) -> drop student
    //    - Thread 3 (Quantizer/Writer): parallel-quantizes layer L-1 and streams to `.bssm`
    let (tx_teacher, rx_teacher) = sync_channel::<Result<(usize, RawTeacherLayerWeights)>>(1);
    let (tx_export, rx_export) = sync_channel::<Vec<(String, Vec<u64>, Vec<f32>)>>(1);

    let pipeline_res: Result<()> = std::thread::scope(|scope| {
        let store_ref = &store;
        let prefetcher = scope.spawn(move || {
            for layer_idx in resume_from..n_layers {
                let res = load_raw_teacher_layer(store_ref, layer_idx).map(|w| (layer_idx, w));
                if tx_teacher.send(res).is_err() {
                    break;
                }
            }
        });

        let writer_handle = scope.spawn(move || -> Result<()> {
            for tensor_batch in rx_export {
                for (name, shape, vals) in tensor_batch {
                    let (dtype, bytes) =
                        encode_f32_tensor_for_bssm(&name, &shape, &vals, target_quant)?;
                    writer.write_tensor(&name, dtype, &shape, &bytes)?;
                }
            }
            writer.finish()?;
            Ok(())
        });

        let (mut h_teacher_in, mut h_student_in) = if resume_from > 0 {
            let ckpt = ckpt_store
                .as_ref()
                .ok_or_else(|| anyhow!("checkpoint store missing during resume"))?;
            for l_idx in 0..resume_from {
                let batch = ckpt.load_layer(l_idx)?;
                tx_export
                    .send(batch)
                    .map_err(|_| anyhow!("writer thread terminated early during resume"))?;
            }
            ckpt.load_hidden_states()?
        } else {
            (h_init.clone(), h_init)
        };
        let mut stage2_in_cache: Option<Vec<f32>> = None;
        let mut stage2_held_layers: Vec<(usize, MambaS6Layer<TrainBackend>)> =
            Vec::with_capacity(stage2_window);
        let mut stage2_held_raw_mlps: Vec<RawMlpWeights> = Vec::with_capacity(stage2_window);

        let gpu_res: Result<()> = (|| {
            let n_mbs = num_seqs.div_ceil(mini_bs);
            let grad_accum = distill_cfg.grad_accum_steps.max(1);
            let recorder = BinBytesRecorder::<FullPrecisionSettings>::new();
            for expected_idx in resume_from..n_layers {
                let (layer_idx, raw_teacher) = rx_teacher
                    .recv()
                    .map_err(|_| anyhow!("prefetcher channel closed at layer {expected_idx}"))??;
                ensure!(layer_idx == expected_idx, "layer order mismatch");

                // Save student input right before the Stage 2 refinement window begins
                if stage2_window > 0 && layer_idx == stage2_start_layer {
                    stage2_in_cache = Some(h_student_in.clone());
                }

                // Hybrid GQA Sliding-Window Attention anchor layer (FLAG_HAS_HYBRID_ATTN):
                // preserve the exact pretrained Transformer self-attention + SwiGLU MLP with
                // zero distillation error, advance both teacher and student hidden states on
                // non-autodiff Wgpu, and stream weights directly to `.bssm`.
                if hybrid_layer_set.contains(&layer_idx) {
                    if distill_cfg.stage1_hidden_steps > 0 || distill_cfg.stage2_kl_steps > 0 {
                        let t_layer = LlamaTeacherLayer::<Wgpu>::from_raw_weights(
                            &t_cfg,
                            &raw_teacher,
                            &device,
                        )?;
                        let mut next_teacher = Vec::with_capacity(num_seqs * seq_stride);
                        let mut next_student = Vec::with_capacity(num_seqs * seq_stride);
                        for s0 in (0..num_seqs).step_by(mini_bs) {
                            let s1 = (s0 + mini_bs).min(num_seqs);
                            let cur_b = s1 - s0;
                            let t_in = Tensor::<Wgpu, 1>::from_floats(
                                &h_teacher_in[s0 * seq_stride..s1 * seq_stride],
                                &device,
                            )
                            .reshape([cur_b, eff_len, t_cfg.d_model]);
                            let t_out = t_layer.forward(t_in, &causal_mask, &rope_cos, &rope_sin);
                            next_teacher.extend_from_slice(
                                t_out
                                    .into_data()
                                    .as_slice::<f32>()
                                    .map_err(|e| anyhow!("hybrid teacher {layer_idx} read error: {e:?}"))?,
                            );
                            if layer_idx + 1 < n_layers {
                                let s_in = Tensor::<Wgpu, 1>::from_floats(
                                    &h_student_in[s0 * seq_stride..s1 * seq_stride],
                                    &device,
                                )
                                .reshape([cur_b, eff_len, t_cfg.d_model]);
                                let s_out =
                                    t_layer.forward(s_in, &causal_mask, &rope_cos, &rope_sin);
                                next_student.extend_from_slice(
                                    s_out
                                        .into_data()
                                        .as_slice::<f32>()
                                        .map_err(|e| anyhow!("hybrid student {layer_idx} read error: {e:?}"))?,
                                );
                            }
                        }
                        drop(t_layer);
                        sync_gpu_wait(&device);
                        h_teacher_in = next_teacher;
                        if layer_idx + 1 < n_layers {
                            h_student_in = next_student;
                        }
                    }

                    let mut batch =
                        extract_raw_hybrid_attn_tensors(layer_idx, &raw_teacher, &t_cfg, attn_window);
                    batch.extend(extract_raw_mlp_tensors(layer_idx, &raw_teacher));
                    if layer_idx == n_layers - 1 {
                        let teacher_norm_w = store.read_1d_f32("model.norm.weight")?;
                        batch.push((
                            "backbone.norm_f.weight".to_string(),
                            vec![t_cfg.d_model as u64],
                            teacher_norm_w,
                        ));
                    }
                    if let Some(ckpt) = ckpt_store.as_mut() {
                        if layer_idx < stage2_start_layer {
                            ckpt.save_layer(layer_idx, &batch, &h_teacher_in, &h_student_in)?;
                        }
                    }
                    drop(raw_teacher);
                    tx_export
                        .send(batch)
                        .map_err(|_| anyhow!("writer thread terminated early"))?;
                    stage1_cos_start_sum += 1.0;
                    stage1_cos_end_sum += 1.0;
                    eprintln!(
                        "[bgust-distill] layer {}/{n_layers} | HYBRID GQA-SWA (preserved exact teacher, W={attn_window}, cos=1.0000)",
                        layer_idx + 1
                    );
                    continue;
                }

                // 3a. Teacher single-layer forward in mini-batches (with exact RoPE),
                //     capturing BOTH post-attention target (for Mamba mixer Stage 1) AND
                //     post-MLP hidden state (for next layer / Stage 2 logits).
                let (h_teacher_after_attn, h_teacher_out): (Vec<f32>, Vec<f32>) =
                    if distill_cfg.stage1_hidden_steps > 0 || distill_cfg.stage2_kl_steps > 0 {
                        let t_layer = LlamaTeacherLayer::<Wgpu>::from_raw_weights(
                            &t_cfg,
                            &raw_teacher,
                            &device,
                        )?;
                        let mut attn_all = Vec::with_capacity(num_seqs * seq_stride);
                        let mut out_all = Vec::with_capacity(num_seqs * seq_stride);
                        for s0 in (0..num_seqs).step_by(mini_bs) {
                            let s1 = (s0 + mini_bs).min(num_seqs);
                            let cur_b = s1 - s0;
                            let slice = &h_teacher_in[s0 * seq_stride..s1 * seq_stride];
                            let t_in = Tensor::<Wgpu, 1>::from_floats(slice, &device)
                                .reshape([cur_b, eff_len, t_cfg.d_model]);
                            let t_attn =
                                t_layer.forward_attn_only(t_in, &causal_mask, &rope_cos, &rope_sin);
                            let t_out = t_layer.forward_mlp_only(t_attn.clone());
                            let attn_chunk = t_attn
                                .into_data()
                                .as_slice::<f32>()
                                .map_err(|e| anyhow!("teacher attn {layer_idx} read error: {e:?}"))?
                                .to_vec();
                            let out_chunk = t_out
                                .into_data()
                                .as_slice::<f32>()
                                .map_err(|e| anyhow!("teacher layer {layer_idx} read error: {e:?}"))?
                                .to_vec();
                            attn_all.extend_from_slice(&attn_chunk);
                            out_all.extend_from_slice(&out_chunk);
                        }
                        drop(t_layer);
                        sync_gpu_wait(&device);
                        (attn_all, out_all)
                    } else {
                        (Vec::new(), Vec::new())
                    };

                // 3b. Preserve exact pretrained SwiGLU MLP (streamed directly to Q4_0/Q8_0 .bssm
                //     and kept in CPU RAM until after Stage 1 so it consumes 0 VRAM during training),
                //     then GQA-seed the student Mamba mixer and immediately drop raw_teacher.
                let mlp_export_batch = extract_raw_mlp_tensors(layer_idx, &raw_teacher);
                let needs_mlp_on_gpu = (layer_idx + 1 < n_layers
                    && (distill_cfg.stage1_hidden_steps > 0 || distill_cfg.stage2_kl_steps > 0))
                    || (stage2_window > 0 && layer_idx >= stage2_start_layer);
                let raw_mlp = needs_mlp_on_gpu.then(|| RawMlpWeights::from_teacher(&raw_teacher));
                let mut s_layer =
                    seed_student_layer_from_raw(&raw_teacher, &t_cfg, &student_cfg, &device)?;
                drop(raw_teacher);

                // Stream the frozen pretrained MLP tensors immediately to Thread 3
                // (keep a clone only when checkpointing this layer for resume).
                let mlp_ckpt_clone = if ckpt_store.is_some() && layer_idx < stage2_start_layer {
                    Some(mlp_export_batch.clone())
                } else {
                    None
                };
                tx_export
                    .send(mlp_export_batch)
                    .map_err(|_| anyhow!("writer thread terminated early"))?;

                // 3c. Stage 1 — Align Mamba mixer ONLY to Teacher Self-Attention (`h_teacher_after_attn`)
                //     with delta-normalized MOHAWK loss + teacher-forced warmup -> student-input
                //     exposure-bias alignment + cosine LR decay.
                //     All evaluation forwards execute on non-autodiff `Wgpu` via `.valid()` and
                //     best-layer checkpoints live in CPU RAM to prevent VRAM/shmem-rss spills.
                let mut l_mse_start = 0.0f32;
                let mut l_mse_end = 0.0f32;
                let mut l_cos_start = 0.0f32;
                let mut l_cos_end = 0.0f32;
                if distill_cfg.stage1_hidden_steps > 0 {
                    let eval_b = mini_bs.min(num_seqs);
                    let eval_in = Tensor::<Wgpu, 1>::from_floats(
                        &h_student_in[..eval_b * seq_stride],
                        &device,
                    )
                    .reshape([eval_b, eff_len, t_cfg.d_model]);
                    let eval_tgt = Tensor::<Wgpu, 1>::from_floats(
                        &h_teacher_after_attn[..eval_b * seq_stride],
                        &device,
                    )
                    .reshape([eval_b, eff_len, t_cfg.d_model]);
                    let (m0, c0) =
                        eval_layer_alignment(s_layer.valid().forward(eval_in.clone()), eval_tgt.clone());
                    l_mse_start = m0;
                    l_cos_start = c0;
                    sync_gpu_wait(&device);

                    let mut optim = AdamWConfig::new()
                        .with_weight_decay(1e-4)
                        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
                        .init();

                    let mut best_record_bytes: Vec<u8> = recorder
                        .record(s_layer.valid().into_record(), ())
                        .map_err(|e| anyhow!("failed to snapshot initial student layer: {e}"))?;
                    let mut best_mse = l_mse_start;
                    let mut best_cos = l_cos_start;
                    let mut best_is_latest = true;
                    let check_interval = (distill_cfg.stage1_hidden_steps / 4).max(4);
                    let tf_cutoff = distill_cfg.stage1_hidden_steps / 2;
                    for step in 0..distill_cfg.stage1_hidden_steps {
                        let step_lr =
                            cosine_lr(distill_cfg.lr, step, distill_cfg.stage1_hidden_steps);
                        if grad_accum <= 1 {
                            let mb_idx = step % n_mbs;
                            let s0 = mb_idx * mini_bs;
                            let s1 = (s0 + mini_bs).min(num_seqs);
                            let cur_b = s1 - s0;
                            let src_buf = if step < tf_cutoff {
                                &h_teacher_in[s0 * seq_stride..s1 * seq_stride]
                            } else {
                                &h_student_in[s0 * seq_stride..s1 * seq_stride]
                            };
                            let s_in_t = Tensor::<TrainBackend, 1>::from_floats(src_buf, &device)
                                .reshape([cur_b, eff_len, t_cfg.d_model]);
                            let t_in_t = Tensor::<TrainBackend, 1>::from_floats(
                                &h_teacher_in[s0 * seq_stride..s1 * seq_stride],
                                &device,
                            )
                            .reshape([cur_b, eff_len, t_cfg.d_model]);
                            let t_target = Tensor::<TrainBackend, 1>::from_floats(
                                &h_teacher_after_attn[s0 * seq_stride..s1 * seq_stride],
                                &device,
                            )
                            .reshape([cur_b, eff_len, t_cfg.d_model]);

                            let s_out = s_layer.forward(s_in_t.clone());
                            let loss = delta_alignment_loss(s_in_t, s_out, t_in_t, t_target);
                            let grads = GradientsParams::from_grads(loss.backward(), &s_layer);
                            s_layer = optim.step(step_lr, s_layer, grads);
                            sync_gpu_wait(&device);
                        } else {
                            let mut acc = GradientsAccumulator::<MambaS6Layer<TrainBackend>>::new();
                            for micro in 0..grad_accum {
                                let mb_idx = (step * grad_accum + micro) % n_mbs;
                                let s0 = mb_idx * mini_bs;
                                let s1 = (s0 + mini_bs).min(num_seqs);
                                let cur_b = s1 - s0;
                                let src_buf = if step < tf_cutoff {
                                    &h_teacher_in[s0 * seq_stride..s1 * seq_stride]
                                } else {
                                    &h_student_in[s0 * seq_stride..s1 * seq_stride]
                                };
                                let s_in_t =
                                    Tensor::<TrainBackend, 1>::from_floats(src_buf, &device)
                                        .reshape([cur_b, eff_len, t_cfg.d_model]);
                                let t_in_t = Tensor::<TrainBackend, 1>::from_floats(
                                    &h_teacher_in[s0 * seq_stride..s1 * seq_stride],
                                    &device,
                                )
                                .reshape([cur_b, eff_len, t_cfg.d_model]);
                                let t_target = Tensor::<TrainBackend, 1>::from_floats(
                                    &h_teacher_after_attn[s0 * seq_stride..s1 * seq_stride],
                                    &device,
                                )
                                .reshape([cur_b, eff_len, t_cfg.d_model]);

                                let s_out = s_layer.forward(s_in_t.clone());
                                let loss = delta_alignment_loss(s_in_t, s_out, t_in_t, t_target)
                                    .div_scalar(grad_accum as f32);
                                let grads = GradientsParams::from_grads(loss.backward(), &s_layer);
                                acc.accumulate(&s_layer, grads);
                                sync_gpu_wait(&device);
                            }
                            s_layer = optim.step(step_lr, s_layer, acc.grads());
                            sync_gpu_wait(&device);
                        }
                        best_is_latest = false;

                        if (step + 1) % check_interval == 0
                            || step + 1 == distill_cfg.stage1_hidden_steps
                        {
                            let (m_cur, c_cur) = eval_layer_alignment(
                                s_layer.valid().forward(eval_in.clone()),
                                eval_tgt.clone(),
                            );
                            if m_cur.is_finite() && m_cur < best_mse {
                                best_mse = m_cur;
                                best_cos = c_cur;
                                best_record_bytes = recorder
                                    .record(s_layer.valid().into_record(), ())
                                    .map_err(|e| anyhow!("failed to snapshot best student layer: {e}"))?;
                                best_is_latest = true;
                            }
                            sync_gpu_wait(&device);
                        }
                    }

                    drop(optim);
                    drop(eval_in);
                    drop(eval_tgt);
                    if !best_is_latest {
                        let best_rec = recorder
                            .load(best_record_bytes, &device)
                            .map_err(|e| anyhow!("failed to restore best student layer: {e}"))?;
                        s_layer = s_layer.load_record(best_rec);
                    }
                    sync_gpu_wait(&device);

                    l_mse_end = best_mse;
                    l_cos_end = best_cos;
                    stage1_mse_start_sum += l_mse_start;
                    stage1_mse_end_sum += l_mse_end;
                    stage1_cos_start_sum += l_cos_start;
                    stage1_cos_end_sum += l_cos_end;
                }

                // Advance detached hidden states through Mamba mixer + preserved SwiGLU MLP
                // strictly on non-autodiff `Wgpu` (ZERO Autodiff graph allocation).
                if layer_idx + 1 < n_layers
                    && (distill_cfg.stage1_hidden_steps > 0 || distill_cfg.stage2_kl_steps > 0)
                {
                    let s_valid = s_layer.valid();
                    let mlp_ref = raw_mlp
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing raw MLP weights for layer {layer_idx}"))?;
                    let mlp_wgpu =
                        FrozenSwiGluMlp::<Wgpu>::from_raw_mlp(mlp_ref, t_cfg.rms_norm_eps, &device);
                    let mut next_student = Vec::with_capacity(num_seqs * seq_stride);
                    for s0 in (0..num_seqs).step_by(mini_bs) {
                        let s1 = (s0 + mini_bs).min(num_seqs);
                        let cur_b = s1 - s0;
                        let s_in_eval = Tensor::<Wgpu, 1>::from_floats(
                            &h_student_in[s0 * seq_stride..s1 * seq_stride],
                            &device,
                        )
                        .reshape([cur_b, eff_len, t_cfg.d_model]);
                        let s_after_attn = s_valid.forward(s_in_eval);
                        let s_next = mlp_wgpu.forward(s_after_attn);
                        let chunk = s_next
                            .into_data()
                            .as_slice::<f32>()
                            .map_err(|e| anyhow!("student layer {layer_idx} read error: {e:?}"))?
                            .to_vec();
                        next_student.extend_from_slice(&chunk);
                    }
                    drop(s_valid);
                    drop(mlp_wgpu);
                    sync_gpu_wait(&device);
                    h_student_in = next_student;
                }
                if distill_cfg.stage1_hidden_steps > 0 || distill_cfg.stage2_kl_steps > 0 {
                    h_teacher_in = h_teacher_out;
                }

                // 3d. Export Mamba mixer immediately unless held inside the final Stage 2 window
                if stage2_window > 0 && layer_idx >= stage2_start_layer {
                    stage2_held_layers.push((layer_idx, s_layer));
                    if let Some(mlp) = raw_mlp {
                        stage2_held_raw_mlps.push(mlp);
                    }
                } else {
                    let mut batch = s_layer.extract_bssm_tensors(layer_idx)?;
                    if let Some(ckpt) = ckpt_store.as_mut() {
                        if layer_idx < stage2_start_layer {
                            let mut full_ckpt_batch = mlp_ckpt_clone.unwrap_or_default();
                            full_ckpt_batch.extend(batch.iter().cloned());
                            ckpt.save_layer(
                                layer_idx,
                                &full_ckpt_batch,
                                &h_teacher_in,
                                &h_student_in,
                            )?;
                        }
                    }
                    if layer_idx == n_layers - 1 {
                        let teacher_norm_w = store.read_1d_f32("model.norm.weight")?;
                        batch.push((
                            "backbone.norm_f.weight".to_string(),
                            vec![t_cfg.d_model as u64],
                            teacher_norm_w,
                        ));
                    }
                    tx_export
                        .send(batch)
                        .map_err(|_| anyhow!("writer thread terminated early"))?;
                    drop(s_layer);
                    drop(raw_mlp);
                    sync_gpu_wait(&device);
                }

                eprintln!(
                    "[bgust-distill] layer {}/{n_layers} | rel_mse {l_mse_start:.4}->{l_mse_end:.4} | cos {l_cos_start:.4}->{l_cos_end:.4}",
                    layer_idx + 1
                );

                // 3e. After last layer: run Multi-Layer Stage 2 Top-K Sparse KL + CE + Agreement eval
                if layer_idx == n_layers - 1 && stage2_window > 0 {
                    let teacher_norm_w = store.read_1d_f32("model.norm.weight")?;
                    let h_teacher_normed =
                        rmsnorm_cpu(&h_teacher_in, &teacher_norm_w, t_cfg.rms_norm_eps);
                    let head_name = if !t_cfg.tied_embeddings && store.has_tensor("lm_head.weight")
                    {
                        "lm_head.weight"
                    } else {
                        "model.embed_tokens.weight"
                    };
                    let sub = store.compute_topk_teacher_subproblem(
                        head_name,
                        &h_teacher_normed,
                        total_tokens,
                        t_cfg.d_model,
                        &flat_tgt,
                        distill_cfg.top_k_vocab.max(16),
                    )?;
                    let u = sub.active_vocab_len;

                    // Upload frozen Stage 2 MLPs only now that all Stage 1 loops have finished
                    let stage2_held_mlps: Vec<FrozenSwiGluMlp<TrainBackend>> = stage2_held_raw_mlps
                        .drain(..)
                        .map(|raw| {
                            FrozenSwiGluMlp::<TrainBackend>::from_raw_mlp(
                                &raw,
                                t_cfg.rms_norm_eps,
                                &device,
                            )
                        })
                        .collect();

                    let mut norm_f = RmsNorm::<TrainBackend>::new(
                        t_cfg.d_model,
                        t_cfg.rms_norm_eps,
                        &device,
                    );
                    norm_f.weight = Param::from_tensor(
                        Tensor::<TrainBackend, 1>::from_floats(teacher_norm_w.as_slice(), &device)
                            .require_grad(),
                    );

                    let held_indices: Vec<usize> =
                        stage2_held_layers.iter().map(|(idx, _)| *idx).collect();
                    let held_mods: Vec<MambaS6Layer<TrainBackend>> =
                        stage2_held_layers.into_iter().map(|(_, m)| m).collect();
                    let mut tail = Stage2Tail {
                        layers: held_mods,
                        norm_f,
                    };

                    let stage2_in_all = stage2_in_cache
                        .take()
                        .ok_or_else(|| anyhow!("missing Stage 2 cached input hidden state"))?;
                    // Frozen sub-vocab projection [d_model, U] (< few MiB even on 152k vocab!)
                    let sub_head = Tensor::<TrainBackend, 1>::from_floats(
                        sub.sub_lm_head_t.as_slice(),
                        &device,
                    )
                    .reshape([t_cfg.d_model, u]);
                    let sub_head_wgpu = sub_head.clone().inner();

                    let criterion = CrossEntropyLossConfig::new().init(&device);
                    let criterion_wgpu = CrossEntropyLossConfig::new().init(&device);
                    let mut optim = AdamWConfig::new()
                        .with_weight_decay(1e-4)
                        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
                        .init();
                    let s2_base_lr = distill_cfg.stage2_lr.unwrap_or(distill_cfg.lr * 0.5);

                    // Apples-to-apples Stage 2 start evaluation on mini-batch 0 (non-autodiff `Wgpu`)
                    let eval_b = mini_bs.min(num_seqs);
                    let eval_toks = eval_b * eff_len;
                    let eval_s2_in = Tensor::<Wgpu, 1>::from_floats(
                        &stage2_in_all[..eval_b * seq_stride],
                        &device,
                    )
                    .reshape([eval_b, eff_len, t_cfg.d_model]);
                    let eval_t_logits = Tensor::<Wgpu, 1>::from_floats(
                        &sub.teacher_sub_logits[..eval_toks * u],
                        &device,
                    )
                    .reshape([eval_toks, u]);
                    let eval_targets = Tensor::<Wgpu, 1, Int>::from_ints(
                        &sub.sub_targets[..eval_toks],
                        &device,
                    );
                    let stage2_held_mlps_valid: Vec<FrozenSwiGluMlp<Wgpu>> =
                        stage2_held_mlps.iter().map(FrozenSwiGluMlp::valid).collect();
                    {
                        let s0_logits = tail
                            .valid()
                            .forward(eval_s2_in.clone(), &stage2_held_mlps_valid)
                            .reshape([eval_toks, t_cfg.d_model])
                            .matmul(sub_head_wgpu.clone());
                        let kl0 = kl_divergence_loss(
                            s0_logits.clone(),
                            eval_t_logits.clone(),
                            distill_cfg.temperature,
                        );
                        let ce0 = criterion_wgpu.forward(s0_logits, eval_targets.clone());
                        let loss0 = kl0
                            .clone()
                            .mul_scalar(distill_cfg.alpha_kl)
                            .add(ce0.mul_scalar(1.0 - distill_cfg.alpha_kl));
                        stage2_loss_start = scalar_f32(loss0);
                        kl_start = scalar_f32(kl0);
                        sync_gpu_wait(&device);
                    }

                    for step in 0..distill_cfg.stage2_kl_steps {
                        let step_lr = cosine_lr(s2_base_lr, step, distill_cfg.stage2_kl_steps);
                        let use_short_len = distill_cfg.stage2_curriculum
                            && eff_len >= 8
                            && step < distill_cfg.stage2_kl_steps / 2;
                        let step_len = if use_short_len {
                            (eff_len / 2).max(2)
                        } else {
                            eff_len
                        };

                        let run_s2_micro = |micro_step: usize, tail_ref: &Stage2Tail<TrainBackend>| {
                            let mb_idx = micro_step % n_mbs;
                            let s0 = mb_idx * mini_bs;
                            let s1 = (s0 + mini_bs).min(num_seqs);
                            let cur_b = s1 - s0;
                            let cur_toks = cur_b * step_len;

                            let (s_in_t, teacher_logits, s_targets) = if step_len == eff_len {
                                let tok0 = s0 * eff_len;
                                let tok1 = s1 * eff_len;
                                (
                                    Tensor::<TrainBackend, 1>::from_floats(
                                        &stage2_in_all[s0 * seq_stride..s1 * seq_stride],
                                        &device,
                                    )
                                    .reshape([cur_b, eff_len, t_cfg.d_model]),
                                    Tensor::<TrainBackend, 1>::from_floats(
                                        &sub.teacher_sub_logits[tok0 * u..tok1 * u],
                                        &device,
                                    )
                                    .reshape([cur_toks, u]),
                                    Tensor::<TrainBackend, 1, Int>::from_ints(
                                        &sub.sub_targets[tok0..tok1],
                                        &device,
                                    ),
                                )
                            } else {
                                let mut in_buf = Vec::with_capacity(cur_toks * t_cfg.d_model);
                                let mut tl_buf = Vec::with_capacity(cur_toks * u);
                                let mut tg_buf = Vec::with_capacity(cur_toks);
                                for seq_i in s0..s1 {
                                    let h_off = seq_i * seq_stride;
                                    in_buf.extend_from_slice(
                                        &stage2_in_all[h_off..h_off + step_len * t_cfg.d_model],
                                    );
                                    let t_off = seq_i * eff_len;
                                    tl_buf.extend_from_slice(
                                        &sub.teacher_sub_logits[t_off * u..(t_off + step_len) * u],
                                    );
                                    tg_buf.extend_from_slice(
                                        &sub.sub_targets[t_off..t_off + step_len],
                                    );
                                }
                                (
                                    Tensor::<TrainBackend, 1>::from_floats(
                                        in_buf.as_slice(),
                                        &device,
                                    )
                                    .reshape([cur_b, step_len, t_cfg.d_model]),
                                    Tensor::<TrainBackend, 1>::from_floats(
                                        tl_buf.as_slice(),
                                        &device,
                                    )
                                    .reshape([cur_toks, u]),
                                    Tensor::<TrainBackend, 1, Int>::from_ints(
                                        tg_buf.as_slice(),
                                        &device,
                                    ),
                                )
                            };

                            let h_out = tail_ref.forward(s_in_t, &stage2_held_mlps);
                            let s_logits = h_out
                                .reshape([cur_toks, t_cfg.d_model])
                                .matmul(sub_head.clone());
                            let kl = kl_divergence_loss(
                                s_logits.clone(),
                                teacher_logits,
                                distill_cfg.temperature,
                            );
                            let ce = criterion.forward(s_logits, s_targets);
                            kl.mul_scalar(distill_cfg.alpha_kl)
                                .add(ce.mul_scalar(1.0 - distill_cfg.alpha_kl))
                        };

                        if grad_accum <= 1 {
                            let loss = run_s2_micro(step, &tail);
                            let grads = GradientsParams::from_grads(loss.backward(), &tail);
                            tail = optim.step(step_lr, tail, grads);
                            sync_gpu_wait(&device);
                        } else {
                            let mut acc = GradientsAccumulator::<Stage2Tail<TrainBackend>>::new();
                            for micro in 0..grad_accum {
                                let loss = run_s2_micro(step * grad_accum + micro, &tail)
                                    .div_scalar(grad_accum as f32);
                                let grads = GradientsParams::from_grads(loss.backward(), &tail);
                                acc.accumulate(&tail, grads);
                                sync_gpu_wait(&device);
                            }
                            tail = optim.step(step_lr, tail, acc.grads());
                            sync_gpu_wait(&device);
                        }
                    }

                    drop(optim);
                    drop(stage2_held_mlps);
                    drop(sub_head);
                    sync_gpu_wait(&device);

                    // Apples-to-apples Stage 2 end evaluation on mini-batch 0 (non-autodiff `Wgpu`)
                    let tail_valid = tail.valid();
                    {
                        let s1_logits = tail_valid
                            .forward(eval_s2_in, &stage2_held_mlps_valid)
                            .reshape([eval_toks, t_cfg.d_model])
                            .matmul(sub_head_wgpu.clone());
                        let kl1 = kl_divergence_loss(
                            s1_logits.clone(),
                            eval_t_logits,
                            distill_cfg.temperature,
                        );
                        let ce1 = criterion_wgpu.forward(s1_logits, eval_targets);
                        let loss1 = kl1
                            .clone()
                            .mul_scalar(distill_cfg.alpha_kl)
                            .add(ce1.mul_scalar(1.0 - distill_cfg.alpha_kl));
                        stage2_loss_end = scalar_f32(loss1);
                        kl_end = scalar_f32(kl1);
                        sync_gpu_wait(&device);
                    }

                    // Evaluate Teacher-vs-Student Top-1 & Top-5 agreement across all calibration tokens
                    // strictly on non-autodiff `Wgpu`.
                    let mut student_all_sub_logits = Vec::with_capacity(total_tokens * u);
                    for s0 in (0..num_seqs).step_by(mini_bs) {
                        let s1 = (s0 + mini_bs).min(num_seqs);
                        let cur_b = s1 - s0;
                        let cur_toks = cur_b * eff_len;
                        let s_in_eval = Tensor::<Wgpu, 1>::from_floats(
                            &stage2_in_all[s0 * seq_stride..s1 * seq_stride],
                            &device,
                        )
                        .reshape([cur_b, eff_len, t_cfg.d_model]);
                        let s_logits = tail_valid
                            .forward(s_in_eval, &stage2_held_mlps_valid)
                            .reshape([cur_toks, t_cfg.d_model])
                            .matmul(sub_head_wgpu.clone());
                        let chunk = s_logits
                            .into_data()
                            .as_slice::<f32>()
                            .map_err(|e| anyhow!("stage2 eval read error: {e:?}"))?
                            .to_vec();
                        student_all_sub_logits.extend_from_slice(&chunk);
                    }
                    drop(tail_valid);
                    drop(stage2_held_mlps_valid);
                    drop(sub_head_wgpu);
                    sync_gpu_wait(&device);

                    let (top1, top5) = compute_teacher_agreement(
                        &student_all_sub_logits,
                        &sub.teacher_sub_logits,
                        total_tokens,
                        u,
                    );
                    teacher_top1_agreement = top1;
                    teacher_top5_agreement = top5;
                    eprintln!(
                        "[bgust-distill] stage2 ({stage2_window} layers + frozen MLP, U={u} vocab) | loss {stage2_loss_start:.4}->{stage2_loss_end:.4} | kl {kl_start:.4}->{kl_end:.4} | top1={:.1}% top5={:.1}%",
                        top1 * 100.0,
                        top5 * 100.0
                    );

                    // Stream all refined Stage 2 Mamba mixers + norm_f to writer
                    let final_norm_w = read_f32_vec_1d(tail.norm_f.weight.val())?;
                    let mut refined_layers = tail.layers.into_iter();
                    for idx in held_indices {
                        let layer_mod = refined_layers.next().expect("held layer count matches");
                        let mut batch = layer_mod.extract_bssm_tensors(idx)?;
                        if idx == n_layers - 1 {
                            batch.push((
                                "backbone.norm_f.weight".to_string(),
                                vec![t_cfg.d_model as u64],
                                final_norm_w.clone(),
                            ));
                        }
                        tx_export
                            .send(batch)
                            .map_err(|_| anyhow!("writer thread terminated early"))?;
                    }
                    sync_gpu_wait(&device);
                    break;
                }
            }
            Ok(())
        })();

        drop(tx_export);
        drop(rx_teacher);
        let _ = prefetcher.join();
        let writer_res = writer_handle
            .join()
            .map_err(|_| anyhow!("streaming writer thread panicked"))?;

        gpu_res?;
        writer_res?;
        Ok(())
    });

    pipeline_res?;

    let inv_layers = 1.0 / (n_layers as f32);
    Ok(DistillReport {
        stage1_mse_start: stage1_mse_start_sum * inv_layers,
        stage1_mse_end: stage1_mse_end_sum * inv_layers,
        stage1_cos_sim_start: stage1_cos_start_sum * inv_layers,
        stage1_cos_sim_end: stage1_cos_end_sum * inv_layers,
        stage2_loss_start,
        stage2_loss_end,
        kl_start,
        kl_end,
        teacher_top1_agreement,
        teacher_top5_agreement,
        hybrid_layers: hybrid_layer_set.into_iter().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bgustssm::{quantize_bssm_file, BssmFile, MambaModel, Sampler, SamplingParams};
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
            rope_theta: 10_000.0,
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
            ..DistillConfig::default()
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

    #[test]
    fn layerwise_streaming_migration_exports_valid_q4_bssm_with_bounded_memory() {
        let dir = TempDir::new().unwrap();
        let cfg_json = serde_json::json!({
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": true
        });
        std::fs::write(dir.path().join("config.json"), cfg_json.to_string()).unwrap();

        let mk_f32 = |len: usize, seed: f32| -> Vec<u8> {
            (0..len)
                .map(|i| (((i as f32) * 0.13 + seed).sin()) * 0.15)
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };
        let norm_bf16: Vec<u8> = [0x3F80u16; 32]
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();

        let emb = mk_f32(64 * 32, 0.1);
        let q0 = mk_f32(32 * 32, 0.2);
        let qb0 = mk_f32(32, 0.25);
        let kv0 = mk_f32(16 * 32, 0.3);
        let kb0 = mk_f32(16, 0.35);
        let o0 = mk_f32(32 * 32, 0.4);
        let gu0 = mk_f32(64 * 32, 0.5);
        let dn0 = mk_f32(32 * 64, 0.6);

        let q1 = mk_f32(32 * 32, 1.2);
        let kv1 = mk_f32(16 * 32, 1.3);
        let o1 = mk_f32(32 * 32, 1.4);
        let gu1 = mk_f32(64 * 32, 1.5);
        let dn1 = mk_f32(32 * 64, 1.6);

        let views = vec![
            ("model.embed_tokens.weight", TensorView::new(StDtype::F32, vec![64, 32], &emb).unwrap()),
            ("model.norm.weight", TensorView::new(StDtype::BF16, vec![32], &norm_bf16).unwrap()),
            ("model.layers.0.input_layernorm.weight", TensorView::new(StDtype::BF16, vec![32], &norm_bf16).unwrap()),
            ("model.layers.0.self_attn.q_proj.weight", TensorView::new(StDtype::F32, vec![32, 32], &q0).unwrap()),
            ("model.layers.0.self_attn.q_proj.bias", TensorView::new(StDtype::F32, vec![32], &qb0).unwrap()),
            ("model.layers.0.self_attn.k_proj.weight", TensorView::new(StDtype::F32, vec![16, 32], &kv0).unwrap()),
            ("model.layers.0.self_attn.k_proj.bias", TensorView::new(StDtype::F32, vec![16], &kb0).unwrap()),
            ("model.layers.0.self_attn.v_proj.weight", TensorView::new(StDtype::F32, vec![16, 32], &kv0).unwrap()),
            ("model.layers.0.self_attn.v_proj.bias", TensorView::new(StDtype::F32, vec![16], &kb0).unwrap()),
            ("model.layers.0.self_attn.o_proj.weight", TensorView::new(StDtype::F32, vec![32, 32], &o0).unwrap()),
            ("model.layers.0.post_attention_layernorm.weight", TensorView::new(StDtype::BF16, vec![32], &norm_bf16).unwrap()),
            ("model.layers.0.mlp.gate_proj.weight", TensorView::new(StDtype::F32, vec![64, 32], &gu0).unwrap()),
            ("model.layers.0.mlp.up_proj.weight", TensorView::new(StDtype::F32, vec![64, 32], &gu0).unwrap()),
            ("model.layers.0.mlp.down_proj.weight", TensorView::new(StDtype::F32, vec![32, 64], &dn0).unwrap()),
            ("model.layers.1.input_layernorm.weight", TensorView::new(StDtype::BF16, vec![32], &norm_bf16).unwrap()),
            ("model.layers.1.self_attn.q_proj.weight", TensorView::new(StDtype::F32, vec![32, 32], &q1).unwrap()),
            ("model.layers.1.self_attn.k_proj.weight", TensorView::new(StDtype::F32, vec![16, 32], &kv1).unwrap()),
            ("model.layers.1.self_attn.v_proj.weight", TensorView::new(StDtype::F32, vec![16, 32], &kv1).unwrap()),
            ("model.layers.1.self_attn.o_proj.weight", TensorView::new(StDtype::F32, vec![32, 32], &o1).unwrap()),
            ("model.layers.1.post_attention_layernorm.weight", TensorView::new(StDtype::BF16, vec![32], &norm_bf16).unwrap()),
            ("model.layers.1.mlp.gate_proj.weight", TensorView::new(StDtype::F32, vec![64, 32], &gu1).unwrap()),
            ("model.layers.1.mlp.up_proj.weight", TensorView::new(StDtype::F32, vec![64, 32], &gu1).unwrap()),
            ("model.layers.1.mlp.down_proj.weight", TensorView::new(StDtype::F32, vec![32, 64], &dn1).unwrap()),
        ];
        let st_bytes = safetensors::serialize(views, &None).unwrap();
        std::fs::write(dir.path().join("model.safetensors"), st_bytes).unwrap();

        let out_bssm = NamedTempFile::new().unwrap();
        let d_cfg = DistillConfig {
            temperature: 2.0,
            stage1_hidden_steps: 6,
            stage2_kl_steps: 8,
            alpha_kl: 0.7,
            lr: 2e-2,
            mini_batch_size: 2,
            stage2_layers: 2,
            top_k_vocab: 32,
            stage2_lr: Some(1e-2),
            ..DistillConfig::default()
        };
        let batches = vec![vec![1, 5, 12, 7, 3, 9], vec![2, 8, 4, 15, 6, 11]];
        let report = migrate_hf_transformer_to_bssm(
            dir.path(),
            out_bssm.path(),
            &batches,
            8,
            true,
            DType::Q4_0,
            &d_cfg,
        )
        .unwrap();

        assert!(
            report.stage1_mse_end < report.stage1_mse_start,
            "Layer-wise Stage 1 relative MSE must drop: {:?}",
            report
        );
        assert!(
            report.stage1_cos_sim_end >= report.stage1_cos_sim_start,
            "Layer-wise Stage 1 cosine similarity must improve: {:?}",
            report
        );
        assert!(
            report.stage2_loss_end < report.stage2_loss_start,
            "Multi-layer Top-K Stage 2 loss must drop: {:?}",
            report
        );
        assert!(
            report.kl_start.is_finite() && report.kl_end.is_finite(),
            "Multi-layer Top-K Stage 2 KL must be finite: {:?}",
            report
        );
        assert!(
            (0.0..=1.0).contains(&report.teacher_top1_agreement)
                && (0.0..=1.0).contains(&report.teacher_top5_agreement),
            "Teacher agreement metrics must be valid probabilities: {:?}",
            report
        );

        let bssm = BssmFile::open(out_bssm.path(), true).unwrap();
        assert_eq!(bssm.config.n_layers, 2);
        assert_eq!(bssm.config.quant, DType::Q4_0);
        let mut engine = MambaModel::from_bssm(bssm).unwrap();
        let logits = engine.forward_token(1).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rope_preserves_vector_norms_and_encodes_position() {
        let device = WgpuDevice::default();
        let (cos, sin) = build_rope_tables::<Wgpu>(4, 8, 10_000.0, &device);
        let base = vec![0.5f32; 4 * 8];
        let x = Tensor::<Wgpu, 1>::from_floats(base.as_slice(), &device).reshape([1, 1, 4, 8]);
        let rot = apply_rope(x.clone(), &cos, &sin);

        let orig_vals = x.into_data().as_slice::<f32>().unwrap().to_vec();
        let rot_vals = rot.into_data().as_slice::<f32>().unwrap().to_vec();

        // Position 0 has angle 0 => unchanged; later positions rotated with exact L2 norm preservation
        for pos in 0..4 {
            let o_sq: f32 = orig_vals[pos * 8..(pos + 1) * 8].iter().map(|v| v * v).sum();
            let r_sq: f32 = rot_vals[pos * 8..(pos + 1) * 8].iter().map(|v| v * v).sum();
            assert!((o_sq - r_sq).abs() < 1e-4, "RoPE must preserve L2 norm at pos {pos}");
        }
        let pos0 = &rot_vals[0..8];
        let pos3 = &rot_vals[24..32];
        let diff: f32 = pos0.iter().zip(pos3.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 0.5, "RoPE must differentiate token positions (diff={diff})");
    }

    #[test]
    fn postnas_locks_layer_zero_and_picks_highest_energy_layers() {
        let scores = vec![
            (0, 0.10),
            (1, 0.25),
            (2, 0.95),
            (3, 0.40),
            (4, 0.85),
            (5, 0.15),
        ];
        let picked = pick_topk_hybrid_layers(&scores, 3);
        let picked_vec: Vec<usize> = picked.into_iter().collect();
        assert_eq!(picked_vec, vec![0, 2, 4]);

        assert!(pick_topk_hybrid_layers(&scores, 0).is_empty());
        assert_eq!(
            pick_topk_hybrid_layers(&scores, 1).into_iter().collect::<Vec<_>>(),
            vec![0]
        );
    }
}
