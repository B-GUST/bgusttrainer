use bgust_common::forged_backbone::{BackboneFamily, ForgedBackbone, ForgedBackboneMetadata};

pub struct BackboneHandle {
    pub name: &'static str,
    pub family: BackboneFamily,
    pub dim: usize,
}

impl BackboneHandle {
    pub fn bert() -> Self {
        Self {
            name: "BertBackbone",
            family: BackboneFamily::Transformer,
            dim: 256,
        }
    }
    pub fn mamba() -> Self {
        Self {
            name: "MambaBackbone",
            family: BackboneFamily::SSM,
            dim: 256,
        }
    }
    pub fn isa() -> Self {
        Self {
            name: "IsaBackbone",
            family: BackboneFamily::SSM,
            dim: 256,
        }
    }
    #[allow(dead_code)]
    pub fn metadata(&self) -> ForgedBackboneMetadata {
        ForgedBackboneMetadata {
            name: self.name.to_string(),
            family: self.family,
            dim: self.dim,
        }
    }
}

impl ForgedBackbone for BackboneHandle {
    fn family(&self) -> BackboneFamily {
        self.family
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0; self.dim];
        for (i, b) in text.bytes().enumerate() {
            v[i % self.dim] += b as f32 / 255.0;
        }
        v
    }
    fn name(&self) -> &str {
        self.name
    }
}

pub fn all_backbones() -> Vec<BackboneHandle> {
    vec![
        BackboneHandle::bert(),
        BackboneHandle::mamba(),
        BackboneHandle::isa(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_backbones_returns_three() {
        let list = all_backbones();
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].name, "BertBackbone");
        assert_eq!(list[0].family, BackboneFamily::Transformer);
        assert_eq!(list[1].name, "MambaBackbone");
        assert_eq!(list[1].family, BackboneFamily::SSM);
        assert_eq!(list[2].name, "IsaBackbone");
        assert_eq!(list[2].family, BackboneFamily::SSM);
    }

    #[test]
    fn backbone_handle_implements_forged_backbone() {
        let h = BackboneHandle::bert();
        assert_eq!(h.name(), "BertBackbone");
        assert_eq!(h.family(), BackboneFamily::Transformer);
        assert_eq!(h.dim(), 256);
        let v = h.embed("hello");
        assert_eq!(v.len(), 256);
    }

    #[test]
    fn backbone_handle_metadata_matches() {
        let h = BackboneHandle::mamba();
        let m = h.metadata();
        assert_eq!(m.name, "MambaBackbone");
        assert_eq!(m.family, BackboneFamily::SSM);
        assert_eq!(m.dim, 256);
    }
}
