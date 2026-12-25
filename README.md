# `bgusttrainer`

[![Crates.io](https://img.shields.io/crates/v/bgusttrainer.svg)](https://crates.io/crates/bgusttrainer) [![Docs.rs](https://docs.rs/bgusttrainer/badge.svg)](https://docs.rs/bgusttrainer) [![License](https://img.shields.io/badge/license-AGPL--3.0%20%7C%20Commercial-orange.svg)](./LICENSE) [![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org) [![GitHub](https://img.shields.io/badge/github-B--GUST%2Fbgusttrainer-181717.svg)](https://github.com/B-GUST/bgusttrainer) [![Showcase](https://img.shields.io/badge/showcase-bgustops.com-f97316.svg)](https://bgustops.com/portfolio/bgusttrainer) [![Docs](https://img.shields.io/badge/docs-mdBook-blue.svg)](https://bgustops.com/docs)

**Zero-Python Native Rust MOHAWK Distillation, `IQ4_XS` Quantized Export, GRPO Reinforcement Learning, and Isomorphic Alignment Engine built on Burn (`0.14` Wgpu).**

---

## Features

- **MOHAWK 3-Stage Distillation (100% Rust)** — Converts Hugging Face Transformer checkpoints (`*.safetensors` in F32/F16/BF16) into Hybrid Mamba-2 / Reversible-Mamba `.bssm` models directly on consumer GPUs (6 GiB VRAM) with $O(1)$ layer-wise memory streaming (**147.8 MiB** peak `RssShmem`, **-55.1×** reduction).
- **Direct Quantized `.bssm` Export** — Exports directly from Burn tensors to `IQ4_XS` (4.25 bpw), `Q4_0`, `Q8_0`, or `F32` with verified numerical parity (`< 1e-4`) against `bgustssm` C11/CUDA kernels.
- **GRPO Reinforcement Learning (`rl_grpo.rs`)** — Group Relative Policy Optimization tailored for domain reasoning and specialized legal/NLP adaptation (e.g., BertLegal).
- **Orthogonal Procrustes Alignment** — Embedding space alignment for cross-architecture distillation and teacher-student isomorphism.
- **QLoRA & Paged Optimizer** — NF4 manual autograd adapters and paged AdamW state offloading for low-VRAM fine-tuning.
- **Native MLOps Tracking** — Logs runs, metrics, and checkpoints to SurrealDB, MinIO/S3, and MLflow-compatible endpoints.

## Installation & Quickstart

```bash
cargo install bgusttrainer
# Or add as a Rust dependency
cargo add bgusttrainer
```

Run MOHAWK distillation from a local Hugging Face checkpoint:

```bash
bgust_distill \
  --hf-dir ./models/Qwen2.5-0.5B-Instruct \
  --out ./models/qwen2.5-0.5b-hybrid12-iq4xs.bssm \
  --quant iq4xs
```

## Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `SURREALDB_ENDPOINT` | `127.0.0.1:8000` | SurrealDB endpoint for MLOps experiment tracking |
| `SURREALDB_NS` / `SURREALDB_DB` | `bgust` / `trainer` | Namespace and database name |
| `MINIO_ENDPOINT` | `http://localhost:9000` | S3-compatible artifact storage endpoint |
| `MLFLOW_ENDPOINT` | `http://localhost:5000` | Optional MLflow tracking server |
| `MODELS_DIR` / `DATA_DIR` | `./models` / `./data` | Local checkpoint and dataset directories |
| `RUST_LOG` | `info,bgusttrainer=debug` | Log verbosity filter |

## Attributions & Credits

- [`MOHAWK`](https://github.com/goombalab/MOHAWK) (Bick et al., arXiv:2408.10189, Apache-2.0) — Progressive 3-stage Transformer-to-SSM distillation recipe
- [`MambaInLlama`](https://github.com/jxiw/MambaInLlama) (Wang et al., Apache-2.0) — `(Q, K, V) -> (C, B, X)` projection transfer & hybrid distillation design
- [`Burn`](https://github.com/tracel-ai/burn) (Tracel AI, MIT / Apache-2.0) — Native Rust deep learning & Wgpu autodiff backend
- [`Unsloth`](https://github.com/unslothai/unsloth) (Apache-2.0) — Inspiration for QLoRA NF4 manual backward pass & paged optimizer offloading
- **DeepSeek-R1 GRPO** (MIT) — Algorithmic reference for Group Relative Policy Optimization
- [`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) (MIT) — `IQ4_XS` quantization format reference
- [`safetensors`](https://github.com/huggingface/safetensors), [`tokenizers`](https://github.com/huggingface/tokenizers), [`polars`](https://github.com/pola-rs/polars), [`surrealdb`](https://github.com/surrealdb/surrealdb) — Upstream Rust dependencies

---

## Contributing

Contributions from the open-source community are warmly welcome!

1. Fork this repository and create a branch (`git checkout -b feat/your-improvement`).
2. Run formatting, linting, and tests before opening a PR:
   ```bash
   cargo fmt --check
   CARGO_BUILD_JOBS=2 cargo clippy -j 2 --all-targets
   CARGO_BUILD_JOBS=2 cargo test -j 2
   ```
3. Follow the guidelines in [`CONTRIBUTING.md`](./CONTRIBUTING.md) and never commit `.env` files, credentials, or binary model weights.
4. Open a Pull Request describing **why** the change matters, **what** changed, and **how** it was tested.

---

## License

Dual-licensed under **AGPL-3.0-only** ([`LICENSE`](./LICENSE)) and the optional **B-GUST Commercial License** ([`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)).
