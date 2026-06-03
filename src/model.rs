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
    pub num_classes: usize, // For Sequence Classification (e.g. Sentiment/Intents)
    pub num_labels: usize,  // For Token Classification (e.g. NER)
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

    /// Forward pass through the Transformer backbone/encoder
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

    /// Task 1: Masked Language Modeling (MLM / Pretraining)
    pub fn forward_mlm(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let encoded = self.forward_encoder(input);
        self.masked_lm_head.forward(encoded)
    }

    /// Task 2: Sequence Classification (Sentiment / Intent / Spam)
    pub fn forward_classification(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let encoded = self.forward_encoder(input);
        let [batch_size, _seq_len, d_model] = encoded.dims();
        
        // Extract CLS token at index 0 along the sequence dimension
        let cls_token = encoded.slice([0..batch_size, 0..1, 0..d_model]);
        let cls_token = cls_token.squeeze(1);
        
        self.classification_head.forward(cls_token)
    }

    /// Task 3: Token Classification (NER / Entity Extraction)
    pub fn forward_token_classification(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let encoded = self.forward_encoder(input);
        self.token_classification_head.forward(encoded)
    }
}
