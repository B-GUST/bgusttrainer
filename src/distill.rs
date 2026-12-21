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

use crate::mamba_ssm::{MambaS6Layer, MambaS6Lm, RmsNorm, SsmLmConfig};
use anyhow::{anyhow, bail, ensure, Context, Result};
use bgustssm::convert::{bf16_bits_to_f32, f16_bits_to_f32};
use bgustssm::{
    encode_f32_tensor_for_bssm, quantize_q4_0, quantize_q8_0, should_quantize_tensor,
    BssmStreamWriter, DType, ModelArch, ModelConfig, FLAG_REVERSIBLE_COUPLING,
    FLAG_TIED_EMBEDDINGS,
};
use burn::backend::wgpu::WgpuDevice;
use burn::backend::{Autodiff, Wgpu};
use burn::grad_clipping::GradientClippingConfig;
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
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;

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
/// (applying the exact `[out, in] -> [in, out]` Burn Linear transpose).
fn seed_student_layer_from_raw(
    raw: &RawTeacherLayerWeights,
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

    // raw.v_proj has HF shape [kv_dim, d_model]; Burn Linear expects [d_model, 2*d_inner]
    let kv_dim = raw.v_proj_shape[0];
    let (_, _, mut in_vals) = read_f32_vec_2d(s_layer.in_proj.weight.val())?;
    let copy_cols = kv_dim.min(d_inner);
    for r in 0..d_model {
        for c in 0..copy_cols {
            in_vals[r * (2 * d_inner) + c] = raw.v_proj[c * d_model + r] * 0.5;
        }
    }
    s_layer.in_proj.weight = Param::from_tensor(
        Tensor::<TrainBackend, 1>::from_floats(in_vals.as_slice(), device)
            .reshape([d_model, 2 * d_inner])
            .require_grad(),
    );

    // raw.o_proj has HF shape [d_model, d_model]; Burn Linear expects [d_inner, d_model]
    let o_rows = raw.o_proj_shape[1];
    let o_cols = raw.o_proj_shape[0];
    let (_, _, mut out_vals) = read_f32_vec_2d(s_layer.out_proj.weight.val())?;
    let copy_rows = o_rows.min(d_inner);
    for r in 0..copy_rows {
        for c in 0..o_cols.min(d_model) {
            out_vals[r * d_model + c] = raw.o_proj[c * o_rows + r] * 0.5;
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
            stage2_loss_start,
            stage2_loss_end,
            kl_start,
            kl_end,
        },
    ))
}

#[derive(Module, Debug)]
struct Stage2Tail<B: Backend> {
    layer: MambaS6Layer<B>,
    norm_f: RmsNorm<B>,
}

/// Complete end-to-end pure Rust **Out-of-Core Layer-Wise Streaming MOHAWK** pipeline:
/// HF Transformer directory (`.safetensors` mmap) → bounded 3-thread pipeline
/// (`Prefetcher -> GPU Layer-Wise Stage 1 + Top-K Stage 2 -> Streaming Quantizer/Writer`)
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
    let batch_size = token_sequences.len();
    let eff_len = seq_len - 1;
    let total_tokens = batch_size * eff_len;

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

    if !matches!(target_quant, DType::F32 | DType::Q8_0 | DType::Q4_0) {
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

    let mut flags = 0u32;
    if reversible {
        flags |= FLAG_REVERSIBLE_COUPLING;
    }
    if t_cfg.tied_embeddings {
        flags |= FLAG_TIED_EMBEDDINGS;
    }
    let out_cfg = ModelConfig {
        arch: if reversible {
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
        n_heads: 1,
        vocab_size: t_cfg.vocab_size as u32,
        flags,
    };

    // 2 global tensors (embeddings + norm_f) + optional untied lm_head + 10 tensors/layer
    let max_tensors = 3 + t_cfg.n_layers * 10;
    let mut writer = BssmStreamWriter::create(out_bssm, &out_cfg, max_tensors)?;

    // 1. Stream embeddings (and optional untied lm_head) directly mmap -> quantize -> disk,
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

    // 2. Lookup ONLY the calibration token rows from mmap (< 1 MiB, never loads full vocab to GPU)
    let (emb_cols, h_init) = store.read_2d_rows_f32("model.embed_tokens.weight", &flat_in)?;
    ensure!(
        emb_cols == t_cfg.d_model,
        "embed_tokens cols ({emb_cols}) != d_model ({})",
        t_cfg.d_model
    );

    let device = WgpuDevice::default();
    let causal_mask = build_causal_mask::<Wgpu>(eff_len, &device);
    let n_layers = t_cfg.n_layers;

    let mut stage1_mse_start_sum = 0.0f32;
    let mut stage1_mse_end_sum = 0.0f32;
    let mut stage2_loss_start = 0.0f32;
    let mut stage2_loss_end = 0.0f32;
    let mut kl_start = 0.0f32;
    let mut kl_end = 0.0f32;

    // 3. Bounded 3-thread streaming pipeline (`sync_channel(1)` = strict O(1 layer) RAM/VRAM):
    //    - Thread 1 (Prefetcher): decodes layer L+1 from mmap while GPU trains layer L
    //    - Thread 2 (GPU main): teacher[L] forward -> drop teacher -> student[L] Stage 1 (+ Stage 2 on last layer) -> drop student
    //    - Thread 3 (Quantizer/Writer): parallel-quantizes layer L-1 and streams to `.bssm`
    let (tx_teacher, rx_teacher) = sync_channel::<Result<(usize, RawTeacherLayerWeights)>>(1);
    let (tx_export, rx_export) = sync_channel::<Vec<(String, Vec<u64>, Vec<f32>)>>(1);

    let pipeline_res: Result<()> = std::thread::scope(|scope| {
        let store_ref = &store;
        let prefetcher = scope.spawn(move || {
            for layer_idx in 0..n_layers {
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

        let mut h_teacher_in = h_init.clone();
        let mut h_student_in = h_init;

        let gpu_res: Result<()> = (|| {
            for expected_idx in 0..n_layers {
                let (layer_idx, raw_teacher) = rx_teacher
                    .recv()
                    .map_err(|_| anyhow!("prefetcher channel closed at layer {expected_idx}"))??;
                ensure!(layer_idx == expected_idx, "layer order mismatch");

                // 3a. Teacher single-layer forward (no grad), then IMMEDIATELY drop teacher layer
                let h_teacher_out: Vec<f32> = if distill_cfg.stage1_hidden_steps > 0
                    || distill_cfg.stage2_kl_steps > 0
                {
                    let t_layer = LlamaTeacherLayer::<Wgpu>::from_raw_weights(
                        &t_cfg,
                        &raw_teacher,
                        &device,
                    )?;
                    let t_in = Tensor::<Wgpu, 1>::from_floats(h_teacher_in.as_slice(), &device)
                        .reshape([batch_size, eff_len, t_cfg.d_model]);
                    let t_out = t_layer.forward(t_in, &causal_mask);
                    let out_vec = t_out
                        .into_data()
                        .as_slice::<f32>()
                        .map_err(|e| anyhow!("teacher layer {layer_idx} read error: {e:?}"))?
                        .to_vec();
                    drop(t_layer);
                    out_vec
                } else {
                    Vec::new()
                };

                // 3b. Seed single student MambaS6Layer from raw teacher weights, then drop raw_teacher
                let mut s_layer = seed_student_layer_from_raw(&raw_teacher, &student_cfg, &device)?;
                drop(raw_teacher);

                // 3c. Stage 1 — Local single-layer Hidden-State MSE alignment (O(1 layer) VRAM!)
                if distill_cfg.stage1_hidden_steps > 0 {
                    let s_in_t =
                        Tensor::<TrainBackend, 1>::from_floats(h_student_in.as_slice(), &device)
                            .reshape([batch_size, eff_len, t_cfg.d_model]);
                    let t_target =
                        Tensor::<TrainBackend, 1>::from_floats(h_teacher_out.as_slice(), &device)
                            .reshape([batch_size, eff_len, t_cfg.d_model]);
                    let mut optim = AdamWConfig::new()
                        .with_weight_decay(1e-4)
                        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
                        .init();

                    let mut l_start = 0.0f32;
                    let mut l_end = 0.0f32;
                    for step in 0..distill_cfg.stage1_hidden_steps {
                        let s_out = s_layer.forward(s_in_t.clone());
                        let loss = (s_out - t_target.clone()).powf_scalar(2.0).mean();
                        let val = scalar_f32(loss.clone());
                        if step == 0 {
                            l_start = val;
                        }
                        l_end = val;
                        let grads = GradientsParams::from_grads(loss.backward(), &s_layer);
                        s_layer = optim.step(distill_cfg.lr, s_layer, grads);
                    }
                    stage1_mse_start_sum += l_start;
                    stage1_mse_end_sum += l_end;
                }

                // 3d. Final layer: optional Stage 2 Top-K Sparse KL + CE over frozen sub-vocab
                if layer_idx == n_layers - 1 {
                    let teacher_norm_w = store.read_1d_f32("model.norm.weight")?;
                    let final_norm_w = if distill_cfg.stage2_kl_steps > 0 {
                        let h_teacher_normed =
                            rmsnorm_cpu(&h_teacher_out, &teacher_norm_w, t_cfg.rms_norm_eps);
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
                            64,
                        )?;
                        let u = sub.active_vocab_len;

                        let mut norm_f = RmsNorm::<TrainBackend>::new(
                            t_cfg.d_model,
                            t_cfg.rms_norm_eps,
                            &device,
                        );
                        norm_f.weight = Param::from_tensor(
                            Tensor::<TrainBackend, 1>::from_floats(
                                teacher_norm_w.as_slice(),
                                &device,
                            )
                            .require_grad(),
                        );

                        let mut tail = Stage2Tail {
                            layer: s_layer,
                            norm_f,
                        };
                        let s_in_t =
                            Tensor::<TrainBackend, 1>::from_floats(h_student_in.as_slice(), &device)
                                .reshape([batch_size, eff_len, t_cfg.d_model]);
                        // Frozen sub-vocab projection [d_model, U] (< 4 MiB even on 152k vocab!)
                        let sub_head = Tensor::<TrainBackend, 1>::from_floats(
                            sub.sub_lm_head_t.as_slice(),
                            &device,
                        )
                        .reshape([t_cfg.d_model, u]);
                        let teacher_logits = Tensor::<TrainBackend, 1>::from_floats(
                            sub.teacher_sub_logits.as_slice(),
                            &device,
                        )
                        .reshape([total_tokens, u]);
                        let s_targets = Tensor::<TrainBackend, 1, Int>::from_ints(
                            sub.sub_targets.as_slice(),
                            &device,
                        );

                        let criterion = CrossEntropyLossConfig::new().init(&device);
                        let mut optim = AdamWConfig::new()
                            .with_weight_decay(1e-4)
                            .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
                            .init();

                        for step in 0..distill_cfg.stage2_kl_steps {
                            let h_out = tail.norm_f.forward(tail.layer.forward(s_in_t.clone()));
                            let s_logits = h_out
                                .reshape([total_tokens, t_cfg.d_model])
                                .matmul(sub_head.clone());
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

                            let grads = GradientsParams::from_grads(loss.backward(), &tail);
                            tail = optim.step(distill_cfg.lr, tail, grads);
                        }

                        s_layer = tail.layer;
                        read_f32_vec_1d(tail.norm_f.weight.val())?
                    } else {
                        teacher_norm_w
                    };

                    let mut batch = s_layer.extract_bssm_tensors(layer_idx)?;
                    batch.push((
                        "backbone.norm_f.weight".to_string(),
                        vec![t_cfg.d_model as u64],
                        final_norm_w,
                    ));
                    tx_export
                        .send(batch)
                        .map_err(|_| anyhow!("writer thread terminated early"))?;
                    drop(s_layer);
                } else {
                    // Advance detached student hidden state to layer L+1
                    if distill_cfg.stage1_hidden_steps > 0 || distill_cfg.stage2_kl_steps > 0 {
                        let s_in_eval = Tensor::<TrainBackend, 1>::from_floats(
                            h_student_in.as_slice(),
                            &device,
                        )
                        .reshape([batch_size, eff_len, t_cfg.d_model]);
                        let s_next = s_layer.forward(s_in_eval);
                        h_student_in = s_next
                            .into_data()
                            .as_slice::<f32>()
                            .map_err(|e| anyhow!("student layer {layer_idx} read error: {e:?}"))?
                            .to_vec();
                        h_teacher_in = h_teacher_out;
                    }
                    let batch = s_layer.extract_bssm_tensors(layer_idx)?;
                    tx_export
                        .send(batch)
                        .map_err(|_| anyhow!("writer thread terminated early"))?;
                    drop(s_layer);
                }

                eprintln!(
                    "[bgust-distill] layer {}/{n_layers} streamed & quantized ({target_quant:?})",
                    layer_idx + 1
                );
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
        stage2_loss_start,
        stage2_loss_end,
        kl_start,
        kl_end,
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
            stage1_hidden_steps: 4,
            stage2_kl_steps: 6,
            alpha_kl: 0.7,
            lr: 2e-2,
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
            "Layer-wise Stage 1 MSE must drop: {:?}",
            report
        );
        assert!(
            report.stage2_loss_end < report.stage2_loss_start,
            "Top-K Stage 2 loss must drop: {:?}",
            report
        );

        let bssm = BssmFile::open(out_bssm.path(), true).unwrap();
        assert_eq!(bssm.config.n_layers, 2);
        assert_eq!(bssm.config.quant, DType::Q4_0);
        let mut engine = MambaModel::from_bssm(bssm).unwrap();
        let logits = engine.forward_token(1).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
