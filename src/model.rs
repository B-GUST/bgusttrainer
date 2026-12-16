use burn::prelude::*;
use burn::nn::transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::module::Param;
use bgust_common::forged_backbone::BackboneFamily;

// ==========================================
// Trait Común de la Forja (Backbones) — burn-side
// ==========================================
// Note: bgust-common provides the canonical ForgedBackbone trait (high-level,
// text → Vec<f32>). This burn-side trait provides the low-level forward pass
// interface and is generic over the burn Backend. It implements the burn half
// of the unified architecture: bgust-common::ForgedBackbone (API surface) +
// BurnForgedBackboneOps<B> (training/inference) are bridged through
// BurnToForgedBridge in bgust-common.
#[allow(dead_code)]
pub trait BurnForgedBackboneOps<B: Backend> {
    fn forward_backbone(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3>;
    fn d_model(&self) -> usize;
    fn family() -> BackboneFamily;
    fn display_name() -> &'static str;
}

// ==========================================
// 1. BERT Backbone
// ==========================================
#[derive(Config)]
pub struct BertBackboneConfig {
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct BertBackbone<B: Backend> {
    embedding: Embedding<B>,
    pos_embedding: Embedding<B>,
    encoder: TransformerEncoder<B>,
    d_model: usize,
}

impl<B: Backend> BertBackbone<B> {
    pub fn new(config: &BertBackboneConfig, device: &B::Device) -> Self {
        let embedding = EmbeddingConfig::new(config.vocab_size, config.d_model).init(device);
        let pos_embedding = EmbeddingConfig::new(config.max_seq_len, config.d_model).init(device);
        let encoder = TransformerEncoderConfig::new(config.d_model, config.d_ff, config.n_heads, config.n_layers)
            .with_dropout(config.dropout)
            .init(device);
        Self {
            embedding,
            pos_embedding,
            encoder,
            d_model: config.d_model,
        }
    }

    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [batch_size, seq_len] = input.dims();
        let device = input.device();

        let x = self.embedding.forward(input);
        
        let pos_indices = Tensor::<B, 1, Int>::arange(0..seq_len as i64, &device)
            .unsqueeze::<2>()
            .repeat(&[batch_size, 1]);
        let pos = self.pos_embedding.forward(pos_indices);

        let x = x + pos;
        self.encoder.forward(TransformerEncoderInput::new(x))
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }
}

impl<B: Backend> BurnForgedBackboneOps<B> for BertBackbone<B> {
    fn forward_backbone(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.forward(input)
    }
    fn d_model(&self) -> usize {
        self.d_model
    }
    fn family() -> BackboneFamily {
        BackboneFamily::Transformer
    }
    fn display_name() -> &'static str {
        "BertBackbone"
    }
}

// ==========================================
// 2. Mamba Backbone
// ==========================================
#[derive(Config)]
pub struct MambaBackboneConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_state: usize,
    pub vocab_size: usize,
}

/// Single Mamba (SSM) layer: discretized state-space recurrence over the
/// sequence, followed by an output projection.
#[derive(Module, Debug)]
pub struct MambaLayer<B: Backend> {
    out_proj: Linear<B>,
    dt_proj: Linear<B>,
    a_parameter: Param<Tensor<B, 2>>, // Shape: [d_model, d_state]
    d_state: usize,
}

impl<B: Backend> MambaLayer<B> {
    fn new(d_model: usize, d_state: usize, device: &B::Device) -> Self {
        let out_proj = LinearConfig::new(d_model, d_model).init(device);
        let dt_proj = LinearConfig::new(d_model, d_model).init(device);

        let a_tensor = Tensor::<B, 2>::zeros([d_model, d_state], device) - 1.0;
        let a_parameter = Param::from_tensor(a_tensor);

        Self {
            out_proj,
            dt_proj,
            a_parameter,
            d_state,
        }
    }

    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch_size, seq_len, d_model] = x.dims();
        let device = x.device();
        let d_state = self.d_state;
        let mut h = Tensor::<B, 3>::zeros([batch_size, d_model, d_state], &device);
        let mut y_seq = Vec::new();

        for t in 0..seq_len {
            let x_t: Tensor<B, 2> = x.clone().slice([0..batch_size, t..t+1, 0..d_model]).squeeze(1);

            let dt: Tensor<B, 2> = (self.dt_proj.forward(x_t.clone()).exp() + 1.0).log();

            let a_expanded: Tensor<B, 3> = self.a_parameter.val().unsqueeze::<3>().repeat(&[batch_size, 1, 1]);
            let dt_expanded: Tensor<B, 3> = dt.unsqueeze::<3>().repeat(&[1, 1, d_state]);
            let a_bar: Tensor<B, 3> = (a_expanded * dt_expanded).exp();

            let x_t_expanded: Tensor<B, 3> = x_t.unsqueeze::<3>().repeat(&[1, 1, d_state]);
            h = h.clone() * a_bar + x_t_expanded;

            let y_t: Tensor<B, 2> = h.clone().mean_dim(2).squeeze(2); // [batch, d_model]
            let projected = self.out_proj.forward(y_t);
            y_seq.push(projected.unsqueeze_dim(1));
        }

        Tensor::cat(y_seq, 1)
    }
}

#[derive(Module, Debug)]
pub struct MambaBackbone<B: Backend> {
    embedding: Embedding<B>,
    layers: Vec<MambaLayer<B>>,
    d_model: usize,
}

impl<B: Backend> MambaBackbone<B> {
    pub fn new(config: &MambaBackboneConfig, device: &B::Device) -> Self {
        let n_layers = config.n_layers.max(1);
        let embedding = EmbeddingConfig::new(config.vocab_size, config.d_model).init(device);
        let layers = (0..n_layers)
            .map(|_| MambaLayer::new(config.d_model, config.d_state, device))
            .collect();

        Self {
            embedding,
            layers,
            d_model: config.d_model,
        }
    }

    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let mut x = self.embedding.forward(input); // [batch, seq_len, d_model]
        for layer in &self.layers {
            x = layer.forward(x);
        }
        x
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }
}

impl<B: Backend> BurnForgedBackboneOps<B> for MambaBackbone<B> {
    fn forward_backbone(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.forward(input)
    }
    fn d_model(&self) -> usize {
        self.d_model
    }
    fn family() -> BackboneFamily {
        BackboneFamily::SSM
    }
    fn display_name() -> &'static str {
        "MambaBackbone"
    }
}

// ==========================================
// 3. ISA Backbone (Attention-Free / Gated Recurrent)
// ==========================================
#[derive(Config)]
pub struct IsaBackboneConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub vocab_size: usize,
}

/// Single ISA (gated recurrent) layer.
#[derive(Module, Debug)]
pub struct IsaLayer<B: Backend> {
    gate: Linear<B>,
    value: Linear<B>,
    output: Linear<B>,
    d_model: usize,
}

impl<B: Backend> IsaLayer<B> {
    fn new(d_model: usize, device: &B::Device) -> Self {
        let gate = LinearConfig::new(d_model, d_model).init(device);
        let value = LinearConfig::new(d_model, d_model).init(device);
        let output = LinearConfig::new(d_model, d_model).init(device);

        Self {
            gate,
            value,
            output,
            d_model,
        }
    }

    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch_size, seq_len, d_model] = x.dims();
        let device = x.device();
        let mut h = Tensor::<B, 2>::zeros([batch_size, self.d_model], &device);
        let mut y_seq = Vec::new();

        for t in 0..seq_len {
            let x_t: Tensor<B, 2> = x.clone().slice([0..batch_size, t..t+1, 0..d_model]).squeeze(1);
            let gate_val = self.gate.forward(x_t.clone());
            let exp_gate = gate_val.exp();
            let g_t = exp_gate.clone() / (exp_gate + 1.0);
            let v_t = self.value.forward(x_t);

            // h_t = g_t * v_t + (1 - g_t) * h_prev
            let one_minus_g = g_t.clone().mul_scalar(-1.0).add_scalar(1.0);
            h = g_t * v_t + one_minus_g * h.clone();

            let y_t = self.output.forward(h.clone());
            y_seq.push(y_t.unsqueeze_dim(1));
        }

        Tensor::cat(y_seq, 1)
    }
}

#[derive(Module, Debug)]
pub struct IsaBackbone<B: Backend> {
    embedding: Embedding<B>,
    layers: Vec<IsaLayer<B>>,
    d_model: usize,
}

impl<B: Backend> IsaBackbone<B> {
    pub fn new(config: &IsaBackboneConfig, device: &B::Device) -> Self {
        let n_layers = config.n_layers.max(1);
        let embedding = EmbeddingConfig::new(config.vocab_size, config.d_model).init(device);
        let layers = (0..n_layers)
            .map(|_| IsaLayer::new(config.d_model, device))
            .collect();

        Self {
            embedding,
            layers,
            d_model: config.d_model,
        }
    }

    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let mut x = self.embedding.forward(input); // [batch, seq_len, d_model]
        for layer in &self.layers {
            x = layer.forward(x);
        }
        x
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }
}

impl<B: Backend> BurnForgedBackboneOps<B> for IsaBackbone<B> {
    fn forward_backbone(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.forward(input)
    }
    fn d_model(&self) -> usize {
        self.d_model
    }
    fn family() -> BackboneFamily {
        BackboneFamily::SSM
    }
    fn display_name() -> &'static str {
        "IsaBackbone"
    }
}

// ==========================================
// Cabezales Modulares (Heads)
// ==========================================

#[derive(Module, Debug)]
pub struct MaskedLMHead<B: Backend> {
    head: Linear<B>,
}

impl<B: Backend> MaskedLMHead<B> {
    pub fn new(d_model: usize, vocab_size: usize, device: &B::Device) -> Self {
        let head = LinearConfig::new(d_model, vocab_size).init(device);
        Self { head }
    }
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.head.forward(x)
    }
}

#[derive(Module, Debug)]
pub struct ClassificationHead<B: Backend> {
    head: Linear<B>,
}

impl<B: Backend> ClassificationHead<B> {
    pub fn new(d_model: usize, num_classes: usize, device: &B::Device) -> Self {
        let head = LinearConfig::new(d_model, num_classes).init(device);
        Self { head }
    }
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 2> {
        let [batch_size, _seq_len, d_model] = x.dims();
        let cls_token = x.slice([0..batch_size, 0..1, 0..d_model]).squeeze(1);
        self.head.forward(cls_token)
    }
}

#[derive(Module, Debug)]
pub struct TokenClassificationHead<B: Backend> {
    head: Linear<B>,
}

impl<B: Backend> TokenClassificationHead<B> {
    pub fn new(d_model: usize, num_labels: usize, device: &B::Device) -> Self {
        let head = LinearConfig::new(d_model, num_labels).init(device);
        Self { head }
    }
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.head.forward(x)
    }
}

// ==========================================
// Modelos Completos (Wrappers Compatibles)
// ==========================================

#[derive(Config)]
pub struct BertConfig {
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub num_classes: usize,
    pub num_labels: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct BertModel<B: Backend> {
    backbone: BertBackbone<B>,
    masked_lm_head: MaskedLMHead<B>,
    classification_head: ClassificationHead<B>,
    token_classification_head: TokenClassificationHead<B>,
}

impl<B: Backend> BertModel<B> {
    pub fn new(config: &BertConfig, device: &B::Device) -> Self {
        let backbone_config = BertBackboneConfig {
            n_layers: config.n_layers,
            n_heads: config.n_heads,
            d_model: config.d_model,
            d_ff: config.d_ff,
            vocab_size: config.vocab_size,
            max_seq_len: config.max_seq_len,
            dropout: config.dropout,
        };
        let backbone = BertBackbone::new(&backbone_config, device);
        let masked_lm_head = MaskedLMHead::new(config.d_model, config.vocab_size, device);
        let classification_head = ClassificationHead::new(config.d_model, config.num_classes, device);
        let token_classification_head = TokenClassificationHead::new(config.d_model, config.num_labels, device);

        Self {
            backbone,
            masked_lm_head,
            classification_head,
            token_classification_head,
        }
    }

    pub fn forward_encoder(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.backbone.forward(input)
    }

    pub fn forward_mlm(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let encoded = self.forward_encoder(input);
        self.masked_lm_head.forward(encoded)
    }

    pub fn forward_classification(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let encoded = self.forward_encoder(input);
        self.classification_head.forward(encoded)
    }

    pub fn forward_token_classification(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let encoded = self.forward_encoder(input);
        self.token_classification_head.forward(encoded)
    }
}

#[derive(Config)]
pub struct MambaConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_state: usize,
    pub vocab_size: usize,
    pub num_classes: usize,
}

#[derive(Module, Debug)]
pub struct MambaModel<B: Backend> {
    backbone: MambaBackbone<B>,
    classification_head: ClassificationHead<B>,
}

impl<B: Backend> MambaModel<B> {
    pub fn new(config: &MambaConfig, device: &B::Device) -> Self {
        let backbone_config = MambaBackboneConfig {
            n_layers: config.n_layers,
            d_model: config.d_model,
            d_state: config.d_state,
            vocab_size: config.vocab_size,
        };
        let backbone = MambaBackbone::new(&backbone_config, device);
        let classification_head = ClassificationHead::new(config.d_model, config.num_classes, device);
        Self {
            backbone,
            classification_head,
        }
    }

    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let encoded = self.backbone.forward(input);
        self.classification_head.forward(encoded)
    }
}

// ==========================================
// 4. ISA Model (Gated Recurrent Wrapper)
// ==========================================
#[derive(Config)]
pub struct IsaConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub vocab_size: usize,
    pub num_classes: usize,
}

#[derive(Module, Debug)]
pub struct IsaModel<B: Backend> {
    backbone: IsaBackbone<B>,
    classification_head: ClassificationHead<B>,
}

impl<B: Backend> IsaModel<B> {
    pub fn new(config: &IsaConfig, device: &B::Device) -> Self {
        let backbone_config = IsaBackboneConfig {
            n_layers: config.n_layers,
            d_model: config.d_model,
            vocab_size: config.vocab_size,
        };
        let backbone = IsaBackbone::new(&backbone_config, device);
        let classification_head = ClassificationHead::new(config.d_model, config.num_classes, device);
        Self {
            backbone,
            classification_head,
        }
    }
    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let encoded = self.backbone.forward(input);
        self.classification_head.forward(encoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::Wgpu;
    use burn::backend::wgpu::WgpuDevice;

    #[test]
    fn mamba_backbone_respects_n_layers() {
        let device = WgpuDevice::default();
        let cfg = MambaBackboneConfig {
            n_layers: 3,
            d_model: 8,
            d_state: 4,
            vocab_size: 16,
        };
        let backbone = MambaBackbone::<Wgpu>::new(&cfg, &device);
        assert_eq!(backbone.n_layers(), 3);
        assert_eq!(backbone.d_model(), 8);
    }

    #[test]
    fn mamba_backbone_has_at_least_one_layer() {
        let device = WgpuDevice::default();
        let cfg = MambaBackboneConfig {
            n_layers: 0,
            d_model: 8,
            d_state: 4,
            vocab_size: 16,
        };
        let backbone = MambaBackbone::<Wgpu>::new(&cfg, &device);
        assert_eq!(backbone.n_layers(), 1);
    }

    #[test]
    fn isa_backbone_respects_n_layers() {
        let device = WgpuDevice::default();
        let cfg = IsaBackboneConfig {
            n_layers: 2,
            d_model: 8,
            vocab_size: 16,
        };
        let backbone = IsaBackbone::<Wgpu>::new(&cfg, &device);
        assert_eq!(backbone.n_layers(), 2);
        assert_eq!(backbone.d_model(), 8);
    }

    #[test]
    fn isa_backbone_has_at_least_one_layer() {
        let device = WgpuDevice::default();
        let cfg = IsaBackboneConfig {
            n_layers: 0,
            d_model: 8,
            vocab_size: 16,
        };
        let backbone = IsaBackbone::<Wgpu>::new(&cfg, &device);
        assert_eq!(backbone.n_layers(), 1);
    }
}
