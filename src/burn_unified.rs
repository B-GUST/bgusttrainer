use bgust_common::forged_backbone::{BackboneFamily, ForgedBackboneMetadata};
use bgust_common::forged_backbone_burn::{
    Backend, BurnAdapterDescriptor, BurnForgedBackbone, BurnTensorLike,
};
use burn::backend::wgpu::{Wgpu, WgpuDevice};
use burn::tensor::{Int, Tensor};

#[derive(Debug, Clone, Copy)]
pub struct WgpuBackend;

impl Backend for WgpuBackend {
    fn name() -> &'static str {
        "wgpu"
    }
}

#[allow(dead_code)]
pub struct BurnTensorWrapper {
    inner: Tensor<Wgpu, 3>,
    d_model: usize,
}

#[allow(dead_code)]
impl BurnTensorWrapper {
    pub fn new(inner: Tensor<Wgpu, 3>) -> Self {
        let d_model = inner.dims()[2];
        Self { inner, d_model }
    }
    pub fn inner(&self) -> &Tensor<Wgpu, 3> {
        &self.inner
    }
    pub fn d_model(&self) -> usize {
        self.d_model
    }
}

impl BurnTensorLike for BurnTensorWrapper {
    type Backend = WgpuBackend;
    fn to_mean_f32(&self, _backend: &WgpuBackend) -> Vec<f32> {
        let [_batch, _seq_len, d_model] = self.inner.dims();
        let data = self.inner.clone().into_data();
        let vec: Vec<f32> = data
            .as_slice::<f32>()
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let n = vec.len() / d_model.max(1);
        let mut mean = vec![0.0f32; d_model];
        if n == 0 {
            return mean;
        }
        for (i, v) in vec.iter().enumerate() {
            mean[i % d_model] += v;
        }
        for m in mean.iter_mut() {
            *m /= n as f32;
        }
        mean
    }
}

#[allow(dead_code)]
pub struct BertUnified {
    pub inner: crate::model::BertBackbone<Wgpu>,
}

#[allow(dead_code)]
impl BertUnified {
    pub fn new(inner: crate::model::BertBackbone<Wgpu>) -> Self {
        Self { inner }
    }
    pub fn d_model(&self) -> usize {
        self.inner.d_model()
    }
}

impl BurnForgedBackbone for BertUnified {
    type B = WgpuBackend;
    type Tensor = BurnTensorWrapper;
    fn dim(&self) -> usize {
        self.inner.d_model()
    }
    fn name(&self) -> &str {
        "BertBackbone"
    }
    fn family(&self) -> BackboneFamily {
        BackboneFamily::Transformer
    }
    fn forward_backbone(
        &self,
        tokens: &[i32],
        _backend: &WgpuBackend,
    ) -> anyhow::Result<Self::Tensor> {
        let device = WgpuDevice::default();
        let input = Tensor::<Wgpu, 1, Int>::from_ints(tokens, &device).unsqueeze::<2>();
        let output = self.inner.forward(input);
        Ok(BurnTensorWrapper::new(output))
    }
}

#[allow(dead_code)]
pub struct MambaUnified {
    pub inner: crate::model::MambaBackbone<Wgpu>,
}

#[allow(dead_code)]
impl MambaUnified {
    pub fn new(inner: crate::model::MambaBackbone<Wgpu>) -> Self {
        Self { inner }
    }
    pub fn d_model(&self) -> usize {
        self.inner.d_model()
    }
}

impl BurnForgedBackbone for MambaUnified {
    type B = WgpuBackend;
    type Tensor = BurnTensorWrapper;
    fn dim(&self) -> usize {
        self.inner.d_model()
    }
    fn name(&self) -> &str {
        "MambaBackbone"
    }
    fn family(&self) -> BackboneFamily {
        BackboneFamily::SSM
    }
    fn forward_backbone(
        &self,
        tokens: &[i32],
        _backend: &WgpuBackend,
    ) -> anyhow::Result<Self::Tensor> {
        let device = WgpuDevice::default();
        let input = Tensor::<Wgpu, 1, Int>::from_ints(tokens, &device).unsqueeze::<2>();
        let output = self.inner.forward(input);
        Ok(BurnTensorWrapper::new(output))
    }
}

#[allow(dead_code)]
pub struct IsaUnified {
    pub inner: crate::model::IsaBackbone<Wgpu>,
}

#[allow(dead_code)]
impl IsaUnified {
    pub fn new(inner: crate::model::IsaBackbone<Wgpu>) -> Self {
        Self { inner }
    }
    pub fn d_model(&self) -> usize {
        self.inner.d_model()
    }
}

impl BurnForgedBackbone for IsaUnified {
    type B = WgpuBackend;
    type Tensor = BurnTensorWrapper;
    fn dim(&self) -> usize {
        self.inner.d_model()
    }
    fn name(&self) -> &str {
        "IsaBackbone"
    }
    fn family(&self) -> BackboneFamily {
        BackboneFamily::SSM
    }
    fn forward_backbone(
        &self,
        tokens: &[i32],
        _backend: &WgpuBackend,
    ) -> anyhow::Result<Self::Tensor> {
        let device = WgpuDevice::default();
        let input = Tensor::<Wgpu, 1, Int>::from_ints(tokens, &device).unsqueeze::<2>();
        let output = self.inner.forward(input);
        Ok(BurnTensorWrapper::new(output))
    }
}

pub fn bert_descriptor() -> BurnAdapterDescriptor {
    BurnAdapterDescriptor {
        name: "BertBackbone".into(),
        family: BackboneFamily::Transformer,
        dim: 256,
        backend: WgpuBackend::name().to_string(),
        version: bgust_common::forged_backbone::FORGED_BACKBONE_VERSION.to_string(),
    }
}

pub fn mamba_descriptor() -> BurnAdapterDescriptor {
    BurnAdapterDescriptor {
        name: "MambaBackbone".into(),
        family: BackboneFamily::SSM,
        dim: 256,
        backend: WgpuBackend::name().to_string(),
        version: bgust_common::forged_backbone::FORGED_BACKBONE_VERSION.to_string(),
    }
}

pub fn isa_descriptor() -> BurnAdapterDescriptor {
    BurnAdapterDescriptor {
        name: "IsaBackbone".into(),
        family: BackboneFamily::SSM,
        dim: 256,
        backend: WgpuBackend::name().to_string(),
        version: bgust_common::forged_backbone::FORGED_BACKBONE_VERSION.to_string(),
    }
}

pub fn list_unified_backbones() -> Vec<BurnAdapterDescriptor> {
    vec![bert_descriptor(), mamba_descriptor(), isa_descriptor()]
}

#[allow(dead_code)]
pub fn list_unified_metadata() -> Vec<ForgedBackboneMetadata> {
    vec![
        ForgedBackboneMetadata {
            name: "BertBackbone".into(),
            family: BackboneFamily::Transformer,
            dim: 256,
        },
        ForgedBackboneMetadata {
            name: "MambaBackbone".into(),
            family: BackboneFamily::SSM,
            dim: 256,
        },
        ForgedBackboneMetadata {
            name: "IsaBackbone".into(),
            family: BackboneFamily::SSM,
            dim: 256,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgpu_backend_name() {
        assert_eq!(WgpuBackend::name(), "wgpu");
    }

    #[test]
    fn bert_descriptor_metadata() {
        let d = bert_descriptor();
        assert_eq!(d.name, "BertBackbone");
        assert_eq!(d.family, BackboneFamily::Transformer);
        assert_eq!(d.backend, "wgpu");
        assert_eq!(d.dim, 256);
    }

    #[test]
    fn mamba_descriptor_metadata() {
        let d = mamba_descriptor();
        assert_eq!(d.family, BackboneFamily::SSM);
    }

    #[test]
    fn isa_descriptor_metadata() {
        let d = isa_descriptor();
        assert_eq!(d.family, BackboneFamily::SSM);
    }

    #[test]
    fn list_unified_backbones_returns_three() {
        let list = list_unified_backbones();
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].name, "BertBackbone");
        assert_eq!(list[1].name, "MambaBackbone");
        assert_eq!(list[2].name, "IsaBackbone");
    }

    #[test]
    fn list_unified_metadata_has_three() {
        let m = list_unified_metadata();
        assert_eq!(m.len(), 3);
        assert_eq!(m[0].family, BackboneFamily::Transformer);
        assert_eq!(m[1].family, BackboneFamily::SSM);
    }

    #[test]
    fn burn_tensor_wrapper_stores_d_model() {
        let cfg = crate::model::BertBackboneConfig {
            n_layers: 1,
            n_heads: 1,
            d_model: 8,
            d_ff: 16,
            vocab_size: 32,
            max_seq_len: 16,
            dropout: 0.0,
        };
        let device = WgpuDevice::default();
        let backbone = crate::model::BertBackbone::<Wgpu>::new(&cfg, &device);
        let unified = BertUnified::new(backbone);
        assert_eq!(unified.dim(), 8);
        assert_eq!(unified.family(), BackboneFamily::Transformer);
        assert_eq!(unified.name(), "BertBackbone");
    }

    #[test]
    fn mamba_unified_dim() {
        let cfg = crate::model::MambaBackboneConfig {
            n_layers: 1,
            d_model: 16,
            d_state: 4,
            vocab_size: 32,
        };
        let device = WgpuDevice::default();
        let backbone = crate::model::MambaBackbone::<Wgpu>::new(&cfg, &device);
        let unified = MambaUnified::new(backbone);
        assert_eq!(unified.dim(), 16);
        assert_eq!(unified.family(), BackboneFamily::SSM);
    }

    #[test]
    fn isa_unified_dim() {
        let cfg = crate::model::IsaBackboneConfig {
            n_layers: 1,
            d_model: 32,
            vocab_size: 32,
        };
        let device = WgpuDevice::default();
        let backbone = crate::model::IsaBackbone::<Wgpu>::new(&cfg, &device);
        let unified = IsaUnified::new(backbone);
        assert_eq!(unified.dim(), 32);
        assert_eq!(unified.family(), BackboneFamily::SSM);
    }
}
