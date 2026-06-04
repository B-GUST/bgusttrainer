use burn::prelude::*;
use burn::nn::transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::module::Param;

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
    embedding: Embedding<B>,
    pos_embedding: Embedding<B>,
    encoder: TransformerEncoder<B>,
    masked_lm_head: Linear<B>,
    classification_head: Linear<B>,
    token_classification_head: Linear<B>,
}

impl<B: Backend> BertModel<B> {
    pub fn new(config: &BertConfig, device: &B::Device) -> Self {
        let embedding = EmbeddingConfig::new(config.vocab_size, config.d_model)
            .init(device);
        let pos_embedding = EmbeddingConfig::new(config.max_seq_len, config.d_model)
            .init(device);
        let encoder = TransformerEncoderConfig::new(config.d_model, config.d_ff, config.n_heads, config.n_layers)
            .with_dropout(config.dropout)
            .init(device);
        
        let masked_lm_head = LinearConfig::new(config.d_model, config.vocab_size)
            .init(device);
        let classification_head = LinearConfig::new(config.d_model, config.num_classes)
            .init(device);
        let token_classification_head = LinearConfig::new(config.d_model, config.num_labels)
            .init(device);

        Self {
            embedding,
            pos_embedding,
            encoder,
            masked_lm_head,
            classification_head,
            token_classification_head,
        }
    }

    pub fn forward_encoder(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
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

    pub fn forward_mlm(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let encoded = self.forward_encoder(input);
        self.masked_lm_head.forward(encoded)
    }

    pub fn forward_classification(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let encoded = self.forward_encoder(input);
        let [batch_size, _seq_len, d_model] = encoded.dims();
        
        let cls_token = encoded.slice([0..batch_size, 0..1, 0..d_model]);
        let cls_token = cls_token.squeeze(1);
        
        self.classification_head.forward(cls_token)
    }

    pub fn forward_token_classification(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let encoded = self.forward_encoder(input);
        self.token_classification_head.forward(encoded)
    }
}

// =====================================================================
// Mamba SSM (State Space Model) Architecture - 100% Positional-free
// =====================================================================

#[derive(Config)]
pub struct MambaConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_state: usize, // N (Hidden SSM dimension)
    pub vocab_size: usize,
    pub num_classes: usize,
}

#[derive(Module, Debug)]
pub struct MambaModel<B: Backend> {
    embedding: Embedding<B>,
    out_proj: Linear<B>,
    dt_proj: Linear<B>,
    a_parameter: Param<Tensor<B, 2>>, // Shape: [d_model, d_state]
    classification_head: Linear<B>,
}

impl<B: Backend> MambaModel<B> {
    pub fn new(config: &MambaConfig, device: &B::Device) -> Self {
        let embedding = EmbeddingConfig::new(config.vocab_size, config.d_model)
            .init(device);
        let out_proj = LinearConfig::new(config.d_model, config.d_model)
            .init(device);
        let dt_proj = LinearConfig::new(config.d_model, config.d_model)
            .init(device);
        
        // Inicializar parámetro A estructurado con valores negativos
        let a_tensor = Tensor::<B, 2>::zeros([config.d_model, config.d_state], device) - 1.0;
        let a_parameter = Param::from_tensor(a_tensor);
        
        let classification_head = LinearConfig::new(config.d_model, config.num_classes)
            .init(device);

        Self {
            embedding,
            out_proj,
            dt_proj,
            a_parameter,
            classification_head,
        }
    }

    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let [batch_size, seq_len] = input.dims();
        let device = input.device();

        // 1. Embedding sin inyección de posición (Positional-Free)
        let x = self.embedding.forward(input); // [batch, seq_len, d_model]

        // 2. Recurrent SSM scan over sequence length
        let d_model = self.a_parameter.dims()[0];
        let d_state = self.a_parameter.dims()[1];
        let mut h = Tensor::<B, 3>::zeros([batch_size, d_model, d_state], &device); // [batch, d_model, d_state]
        let mut y_seq = Vec::new();

        for t in 0..seq_len {
            // Extraer token en paso temporal t: [batch, d_model]
            let x_t: Tensor<B, 2> = x.clone().slice([0..batch_size, t..t+1, 0..d_model]).squeeze(1);

            // dt_t = Softplus(dt_proj(x_t)) -> log(exp(x) + 1)
            let dt: Tensor<B, 2> = (self.dt_proj.forward(x_t.clone()).exp() + 1.0).log(); // [batch, d_model]

            // A_bar = exp(dt * A) -> [batch, d_model, d_state]
            let a_expanded: Tensor<B, 3> = self.a_parameter.val().unsqueeze::<3>().repeat(&[batch_size, 1, 1]); 
            let dt_expanded: Tensor<B, 3> = dt.unsqueeze::<3>().repeat(&[1, 1, d_state]); 
            let a_bar: Tensor<B, 3> = (a_expanded * dt_expanded).exp();

            // h_t = A_bar * h_{t-1} + dt_expanded * x_t_expanded
            let x_t_expanded: Tensor<B, 3> = x_t.unsqueeze::<3>().repeat(&[1, 1, d_state]);
            h = h.clone() * a_bar + x_t_expanded;

            // Output y_t = Mean(h_t) along hidden state dim N
            let y_t: Tensor<B, 2> = h.clone().mean_dim(2).squeeze(2); // [batch, d_model]
            y_seq.push(y_t);
        }

        // 3. Proyección de salida del último paso y clasificación
        let last_y = y_seq.last().unwrap().clone();
        let projected = self.out_proj.forward(last_y);
        self.classification_head.forward(projected)
    }
}
