# Contributing to `bgusttrainer`

Thank you for your interest in contributing to **bgusttrainer**, part of the open-source **B-GUST Ecosystem**!

## How to Contribute

1. **Fork & Clone** the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. **Run tests locally** with bounded memory/jobs:
   ```bash
   CARGO_BUILD_JOBS=2 cargo test -j 2
   CARGO_BUILD_JOBS=2 cargo clippy -j 2 --all-targets
   cargo fmt --check
   ```
3. **Keep commits clean and focused** — explain *why* the change was made, *what* changed, and *how* you verified it.
4. **Never commit secrets, `.env` files, or binary model weights** (`*.bssm`, `*.gguf`, `*.safetensors`).
5. **Open a Pull Request** targeting `main` with a concise summary and test evidence.

## Reporting Bugs & Feature Requests

Please open a GitHub Issue including:
- Your OS, CPU/GPU architecture, and Rust toolchain version (`rustc --version`).
- Minimal reproduction steps or failing test case.
- Expected vs. actual behavior.

## Licensing

By submitting a Pull Request, you agree that your contributions will be licensed under the same open-source license as this repository (see [`LICENSE`](./LICENSE)).
