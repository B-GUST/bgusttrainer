use burn::prelude::*;
use burn::nn::transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};

#[derive(Config)]
pub struct BertConfig {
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
pub struct BertModel<B: Backend> {
    embedding: Embedding<B>,
    pos_embedding: Embedding<B>,
    encoder: TransformerEncoder<B>,
    masked_lm_head: Linear<B>,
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

        Self {
            embedding,
            pos_embedding,
            encoder,
            masked_lm_head,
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
        let encoded = self.encoder.forward(TransformerEncoderInput::new(x));
        
        self.masked_lm_head.forward(encoded)
    }
}
