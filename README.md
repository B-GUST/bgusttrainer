# `bgusttrainer` (`bgustrainer`)

**Zero-Python Native Rust Distillation, Quantized Export, Reinforcement Learning (GRPO) & Isomorphic Alignment Engine built on Burn (`0.14` Wgpu).**

`bgusttrainer` converts Hugging Face Transformer checkpoints (`*.safetensors`) into constant-$O(1)$-memory Hybrid Mamba-2 / Reversible-Mamba `.bssm` models on consumer GPUs (6 GiB VRAM), tracks every experiment natively in SurrealDB, and provides GRPO reinforcement learning + Orthogonal Procrustes embedding alignment for specialized domains such as LegalBERT / BertLegal.

---

## Core Capabilities

1. **Streaming Layer-Wise MOHAWK Distillation (`bgust_distill`)**:
   - Processes 1 Transformer layer at a time in `O(1 layer)` VRAM (~1.3 GiB peak VRAM, ~148 MiB shmem-rss on RTX 4050 6 GiB) using `.valid()` inference views and explicit Wgpu buffer sync/cleanup.
   - **Hybrid Attention Anchor Preservation (`--hybrid-attn-every`, `--attn-window`)**: preserves exact GQA Sliding-Window Attention layers (always locking critical **Layer 0** estilo Jamba/Nemotron-H) alongside Reversible Mamba-2 layers.
   - **mini-PostNAS Layer Selection (`--hybrid-selection postnas`, `--hybrid-budget K`)**: probes teacher attention energy (`||t_after_attn - t_in||`) and assigns the attention budget to the highest-impact layers.
   - **Resumable SHA-256 Checkpointing (`--resume-dir`)**, **O(1)-VRAM Gradient Accumulation (`--grad-accum`)**, **Stage 2 Progressive Length Curriculum (`--stage2-curriculum`)**, streaming `.txt`/`.md`/`.jsonl` corpus loader (`src/corpus.rs`), and direct export to `F32`, `Q8_0`, `Q4_0`, or `IQ4_XS` (`--quant iq4-xs`).
2. **Mamba GRPO Reinforcement Learning & Orthogonal Procrustes (`src/mamba_rl.rs`)**:
   - **`train_mamba_grpo`**: Group Relative Policy Optimization over `MambaS6Lm<Autodiff<B>>` (including Reversible Mamba-2) with group-normalized advantages, clipped policy ratios, and unbiased non-negative Schulman `k3` KL regularization against a frozen reference policy.
   - **`RewardModel` & `LegalRubricReward`**: verifiable reward interface scoring normative citations, legal structure, anti-repetition, and optional LegalBERT semantic cosine similarity.
   - **`ProcrustesTranslator`**: exact orthogonal Procrustes solver (`min_{W^T W = I} ||XW - Y||_F` via Newton-Schulz polar decomposition, `||W^T W - I||_F < 1e-4`) providing bijective `project` / `inverse_project` between BERT/LegalBERT and Mamba spaces.
3. **Additional Low-Memory Training Primitives**:
   - `QLoraAdapter` manual autograd (`src/qlora_manual_autograd.rs`) and CPU-offloaded `PagedOptimizerStore` (`src/paged_optimizer.rs`).
4. **Native SurrealDB MLOps Tracking (`--surrealdb-url`, `--experiment`)**:
   - Persists `mlops_runs`, `mlops_metrics` and `mlops_model_versions` directly into SurrealDB (`--mlflow-url` preserved as optional connector).

---

## Quickstart (`bgust_distill`)

```bash
# Build release distiller (use -j 2 on <=16 GiB RAM systems)
CARGO_BUILD_JOBS=2 cargo build -j 2 --release -p bgustrainer --bin bgust_distill

# Distill Qwen2.5-0.5B-Instruct into Hybrid 1:2 (PostNAS) Q8_0 .bssm with SurrealDB tracking
./target/release/bgust_distill \
  --hf-dir ./models/Qwen2.5-0.5B-Instruct \
  --out ./models/qwen2.5-0.5b-hybrid12-q8.bssm \
  --corpus-dir ./corpus \
  --hybrid-attn-every 2 \
  --hybrid-selection postnas \
  --attn-window 512 \
  --grad-accum 2 \
  --stage2-curriculum \
  --resume-dir /tmp/mohawk_ckpt \
  --quant q8-0 \
  --surrealdb-url http://127.0.0.1:8000 \
  --experiment mohawk-hybrid12

# Run unit tests (MOHAWK, PostNAS, Checkpoint, Corpus, GRPO RL, Procrustes, License Hygiene)
CARGO_BUILD_JOBS=2 cargo test -j 2 -p bgustrainer -- --test-threads=1
```

---

## Verified Result (Qwen2.5-0.5B-Instruct, RTX 4050 6 GiB)

- **Hybrid 1:2 (Layer 0 anchor, 3m31s on RTX 4050):** `cos = 0.9840`, `kl = 0.3409`, **Top-1 = 74.1%**, **Top-5 = 95.7%**, **PPL = 13.45** (`Q8_0`, 133.7 tok/s) and **PPL = 16.72** (`IQ4_XS` + `imatrix`, 291 MiB, 134.9 tok/s).

---

## License (Dual Open Source + Commercial)

`bgusttrainer` is dual-licensed under:
1. **GNU AGPL-3.0-only** — see [LICENSE](./LICENSE).
2. **B-GUST Commercial License** — see [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) (`services@bgustops.com` · <https://bgustops.com>).

Third-party attributions are documented in [NOTICE](./NOTICE).
