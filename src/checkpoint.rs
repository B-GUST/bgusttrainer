//! Resumable per-layer checkpointing for long MOHAWK distillation runs (3B–14B+
//! teachers on consumer 6 GiB GPUs).
//!
//! Each completed layer `< stage2_start_layer` is persisted atomically (`tmp -> rename`)
//! as `layer_XXXX.bin`, accompanied by the detached teacher/student hidden states
//! (`state_h.bin`) and a SHA-256 verified manifest (`meta.json`). On resume,
//! [`CheckpointStore`] verifies the model/corpus signature and every file's SHA-256
//! before streaming already-distilled layers directly into `.bssm` and continuing
//! GPU distillation at the next incomplete layer.
//!
//! SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial

use crate::mamba_ssm::ExtractedTensorF32;
use crate::surreal_mlops::sha256_hex;
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const LAYER_MAGIC: &[u8; 8] = b"BGCKPL01";
const STATE_MAGIC: &[u8; 8] = b"BGCKPH01";

/// Immutable fingerprint of a distillation job; prevents accidentally resuming
/// checkpoints produced for a different teacher, architecture, or corpus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSignature {
    pub corpus_sha256: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub d_state: usize,
    pub reversible: bool,
    pub hybrid_attn_every: usize,
    pub num_seqs: usize,
    pub eff_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointMeta {
    signature: CheckpointSignature,
    /// Highest contiguous layer index completed (`None` if zero layers saved).
    last_completed_layer: Option<usize>,
    /// Per-layer payload SHA-256 checksums (`layer_idx -> hex`).
    layer_sha256: BTreeMap<usize, String>,
    /// SHA-256 of `state_h.bin` corresponding to `last_completed_layer`.
    state_sha256: Option<String>,
}

/// Persistent atomic checkpoint directory manager.
pub struct CheckpointStore {
    dir: PathBuf,
    meta: CheckpointMeta,
}

impl CheckpointStore {
    /// Open an existing checkpoint directory (validating `expected` signature) or
    /// initialize a new empty one.
    pub fn open_or_create(dir: impl AsRef<Path>, expected: CheckpointSignature) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create checkpoint dir {}", dir.display()))?;

        let meta_path = dir.join("meta.json");
        if meta_path.is_file() {
            let text = fs::read_to_string(&meta_path)
                .with_context(|| format!("failed to read {}", meta_path.display()))?;
            let meta: CheckpointMeta = serde_json::from_str(&text)
                .with_context(|| format!("corrupted checkpoint manifest {}", meta_path.display()))?;
            ensure!(
                meta.signature == expected,
                "checkpoint signature mismatch in {}: existing {:?} != requested {:?}",
                dir.display(),
                meta.signature,
                expected
            );
            Ok(Self { dir, meta })
        } else {
            let meta = CheckpointMeta {
                signature: expected,
                last_completed_layer: None,
                layer_sha256: BTreeMap::new(),
                state_sha256: None,
            };
            let store = Self { dir, meta };
            store.write_meta()?;
            Ok(store)
        }
    }

    /// Number of contiguous layers `0..N` already completed and indexed in `meta.json`.
    pub fn completed_prefix_layers(&self) -> usize {
        let mut count = 0usize;
        while self.meta.layer_sha256.contains_key(&count) {
            count += 1;
        }
        match self.meta.last_completed_layer {
            Some(last) => count.min(last + 1),
            None => 0,
        }
    }

    /// Atomically persist one distilled layer's F32 tensors plus the post-layer
    /// detached teacher/student hidden states (`h_teacher`, `h_student`) and update
    /// `meta.json` with SHA-256 checksums.
    pub fn save_layer(
        &mut self,
        layer_idx: usize,
        tensors: &[ExtractedTensorF32],
        h_teacher: &[f32],
        h_student: &[f32],
    ) -> Result<()> {
        let layer_bytes = encode_tensor_batch(tensors);
        let layer_hash = sha256_hex(&layer_bytes);
        write_atomic(&self.layer_path(layer_idx), &layer_bytes)?;

        let state_bytes = encode_hidden_pair(h_teacher, h_student);
        let state_hash = sha256_hex(&state_bytes);
        write_atomic(&self.state_path(), &state_bytes)?;

        self.meta.layer_sha256.insert(layer_idx, layer_hash);
        self.meta.last_completed_layer = Some(layer_idx);
        self.meta.state_sha256 = Some(state_hash);
        self.write_meta()?;
        Ok(())
    }

    /// Load and SHA-256 verify the tensor batch for `layer_idx`.
    pub fn load_layer(&self, layer_idx: usize) -> Result<Vec<ExtractedTensorF32>> {
        let expected = self
            .meta
            .layer_sha256
            .get(&layer_idx)
            .ok_or_else(|| anyhow!("layer {layer_idx} not recorded in checkpoint manifest"))?;
        let path = self.layer_path(layer_idx);
        let raw =
            fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        let actual = sha256_hex(&raw);
        ensure!(
            &actual == expected,
            "SHA-256 integrity failure on {}: expected {expected}, got {actual}",
            path.display()
        );
        decode_tensor_batch(&raw)
    }

    /// Load and SHA-256 verify the saved `(h_teacher, h_student)` hidden states
    /// corresponding to `last_completed_layer`.
    pub fn load_hidden_states(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let expected = self
            .meta
            .state_sha256
            .as_deref()
            .ok_or_else(|| anyhow!("no hidden state snapshot in checkpoint manifest"))?;
        let path = self.state_path();
        let raw =
            fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        let actual = sha256_hex(&raw);
        ensure!(
            actual == expected,
            "SHA-256 integrity failure on {}: expected {expected}, got {actual}",
            path.display()
        );
        decode_hidden_pair(&raw)
    }

    fn layer_path(&self, layer_idx: usize) -> PathBuf {
        self.dir.join(format!("layer_{layer_idx:04}.bin"))
    }

    fn state_path(&self) -> PathBuf {
        self.dir.join("state_h.bin")
    }

    fn write_meta(&self) -> Result<()> {
        let json = serde_json::to_vec_pretty(&self.meta)?;
        write_atomic(&self.dir.join("meta.json"), &json)
    }
}

fn write_atomic(target: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = target.with_extension("tmp");
    fs::write(&tmp, bytes).with_context(|| format!("failed to write {}", tmp.display()))?;
    fs::rename(&tmp, target)
        .with_context(|| format!("failed to rename {} -> {}", tmp.display(), target.display()))?;
    Ok(())
}

fn encode_tensor_batch(tensors: &[ExtractedTensorF32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(LAYER_MAGIC);
    out.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    for (name, shape, vals) in tensors {
        let nb = name.as_bytes();
        out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn decode_tensor_batch(raw: &[u8]) -> Result<Vec<ExtractedTensorF32>> {
    ensure!(raw.len() >= 12 && &raw[..8] == LAYER_MAGIC, "invalid layer checkpoint magic");
    let mut cur = 8usize;
    let take_u32 = |c: &mut usize| -> Result<u32> {
        ensure!(*c + 4 <= raw.len(), "truncated layer checkpoint u32");
        let v = u32::from_le_bytes([raw[*c], raw[*c + 1], raw[*c + 2], raw[*c + 3]]);
        *c += 4;
        Ok(v)
    };
    let take_u64 = |c: &mut usize| -> Result<u64> {
        ensure!(*c + 8 <= raw.len(), "truncated layer checkpoint u64");
        let v = u64::from_le_bytes([
            raw[*c],
            raw[*c + 1],
            raw[*c + 2],
            raw[*c + 3],
            raw[*c + 4],
            raw[*c + 5],
            raw[*c + 6],
            raw[*c + 7],
        ]);
        *c += 8;
        Ok(v)
    };

    let n_tensors = take_u32(&mut cur)? as usize;
    let mut out = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name_len = take_u32(&mut cur)? as usize;
        ensure!(cur + name_len <= raw.len(), "truncated tensor name");
        let name = std::str::from_utf8(&raw[cur..cur + name_len])
            .context("invalid UTF-8 tensor name in checkpoint")?
            .to_string();
        cur += name_len;

        let ndim = take_u32(&mut cur)? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(take_u64(&mut cur)?);
        }

        let n_vals = take_u64(&mut cur)? as usize;
        let byte_len = n_vals
            .checked_mul(4)
            .ok_or_else(|| anyhow!("tensor length overflow in checkpoint"))?;
        ensure!(cur + byte_len <= raw.len(), "truncated tensor floats");
        let mut vals = Vec::with_capacity(n_vals);
        for chunk in raw[cur..cur + byte_len].chunks_exact(4) {
            vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        cur += byte_len;
        out.push((name, shape, vals));
    }
    if cur != raw.len() {
        bail!("trailing bytes in layer checkpoint ({cur} != {})", raw.len());
    }
    Ok(out)
}

fn encode_hidden_pair(h_teacher: &[f32], h_student: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + (h_teacher.len() + h_student.len()) * 4);
    out.extend_from_slice(STATE_MAGIC);
    out.extend_from_slice(&(h_teacher.len() as u64).to_le_bytes());
    out.extend_from_slice(&(h_student.len() as u64).to_le_bytes());
    for &v in h_teacher {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in h_student {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_hidden_pair(raw: &[u8]) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(raw.len() >= 24 && &raw[..8] == STATE_MAGIC, "invalid hidden state checkpoint magic");
    let t_len = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let s_len = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let expected_bytes = 24 + (t_len + s_len) * 4;
    ensure!(
        raw.len() == expected_bytes,
        "hidden state checkpoint size mismatch ({} != {expected_bytes})",
        raw.len()
    );
    let mut h_t = Vec::with_capacity(t_len);
    for chunk in raw[24..24 + t_len * 4].chunks_exact(4) {
        h_t.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let mut h_s = Vec::with_capacity(s_len);
    for chunk in raw[24 + t_len * 4..].chunks_exact(4) {
        h_s.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((h_t, h_s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_sig(corpus: &str) -> CheckpointSignature {
        CheckpointSignature {
            corpus_sha256: corpus.to_string(),
            n_layers: 4,
            d_model: 32,
            d_state: 8,
            reversible: true,
            hybrid_attn_every: 0,
            num_seqs: 2,
            eff_len: 5,
        }
    }

    #[test]
    fn checkpoint_roundtrip_persists_and_resumes_layers_with_sha256() {
        let dir = TempDir::new().unwrap();
        let sig = sample_sig("abc123");
        let mut store = CheckpointStore::open_or_create(dir.path(), sig.clone()).unwrap();
        assert_eq!(store.completed_prefix_layers(), 0);

        let batch0 = vec![(
            "backbone.layers.0.norm.weight".to_string(),
            vec![4],
            vec![1.0, 2.0, -3.5, 4.25],
        )];
        let ht = vec![0.1f32, 0.2, 0.3];
        let hs = vec![-0.1f32, -0.2, -0.3];
        store.save_layer(0, &batch0, &ht, &hs).unwrap();
        assert_eq!(store.completed_prefix_layers(), 1);

        // Re-open simulating crash recovery
        let reopened = CheckpointStore::open_or_create(dir.path(), sig).unwrap();
        assert_eq!(reopened.completed_prefix_layers(), 1);
        assert_eq!(reopened.load_layer(0).unwrap(), batch0);
        assert_eq!(reopened.load_hidden_states().unwrap(), (ht, hs));
    }

    #[test]
    fn checkpoint_rejects_corrupted_payload_and_corpus_mismatch() {
        let dir = TempDir::new().unwrap();
        let sig = sample_sig("corpus-v1");
        let mut store = CheckpointStore::open_or_create(dir.path(), sig.clone()).unwrap();
        store
            .save_layer(0, &[("w".into(), vec![2], vec![1.0, 2.0])], &[0.5], &[0.5])
            .unwrap();

        // Different corpus hash must fail loudly
        assert!(CheckpointStore::open_or_create(dir.path(), sample_sig("corpus-v2")).is_err());

        // Bit-flip corruption must fail SHA-256 verification
        let layer_file = dir.path().join("layer_0000.bin");
        let mut bytes = fs::read(&layer_file).unwrap();
        *bytes.last_mut().unwrap() ^= 0xFF;
        fs::write(&layer_file, bytes).unwrap();
        let reopened = CheckpointStore::open_or_create(dir.path(), sig).unwrap();
        assert!(reopened.load_layer(0).is_err());
    }
}
