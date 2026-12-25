use anyhow::{anyhow, Result};
use bgusttrainer::corpus::{load_corpus_from_path, CorpusConfig, LoadedCorpus};
use bgusttrainer::distill::{
    distill_transformer_to_mamba, migrate_hf_transformer_to_bssm, DistillConfig, DistillReport,
    HybridSelectionMode, LlamaTeacher, LlamaTeacherConfig,
};
use bgusttrainer::mamba_ssm::SsmLmConfig;
use bgusttrainer::mlflow::MlflowClient;
use bgusttrainer::s3::upload_artifact_to_s3;
use bgusttrainer::surreal_mlops::{
    git_sha_from_env, sha256_hex, DistillRunInput, SurrealMlopsClient,
};
use bgustssm::{quantize_bssm_file, BssmFile, DType, MambaModel};
use burn::backend::wgpu::{Wgpu, WgpuDevice};
use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum HybridSelectionArg {
    Uniform,
    Postnas,
}

impl From<HybridSelectionArg> for HybridSelectionMode {
    fn from(v: HybridSelectionArg) -> Self {
        match v {
            HybridSelectionArg::Uniform => HybridSelectionMode::Uniform,
            HybridSelectionArg::Postnas => HybridSelectionMode::PostNas,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum QuantArg {
    F32,
    Q8_0,
    Q4_0,
    Iq4Xs,
}

impl From<QuantArg> for DType {
    fn from(v: QuantArg) -> Self {
        match v {
            QuantArg::F32 => DType::F32,
            QuantArg::Q8_0 => DType::Q8_0,
            QuantArg::Q4_0 => DType::Q4_0,
            QuantArg::Iq4Xs => DType::Iq4Xs,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "bgust-distill",
    version,
    about = "100% Rust + Burn Transformer -> Mamba-2 Reversible distiller exporting directly to .bssm"
)]
struct Cli {
    /// Hugging Face Transformer directory (`config.json` + `*.safetensors`).
    #[arg(long)]
    hf_dir: Option<PathBuf>,

    /// Output `.bssm` file path.
    #[arg(long)]
    out: PathBuf,

    /// Run a self-contained offline synthetic Transformer -> ReversibleMamba2 demo.
    #[arg(long, default_value_t = false)]
    demo: bool,

    /// Optional calibration text file (`.txt`, one or more paragraphs) to tokenize into batches.
    #[arg(long)]
    calibration_file: Option<PathBuf>,

    /// Optional custom single calibration prompt (overrides built-in multi-domain corpus if set).
    #[arg(long)]
    calibration_text: Option<String>,

    /// Optional multi-domain corpus path (a single `.txt`/`.md`/`.jsonl`/`.rs`/`.py` file or a
    /// directory walked deterministically) loaded in streaming mode. Takes priority over
    /// `--calibration-file` and `--calibration-text`.
    #[arg(long)]
    corpus_dir: Option<PathBuf>,

    /// Stride between packed corpus windows (defaults to `--seq-len`; 0 also means `--seq-len`).
    #[arg(long)]
    corpus_stride: Option<usize>,

    /// Deterministic seed for the corpus window shuffle.
    #[arg(long, default_value_t = 42)]
    corpus_seed: u64,

    /// JSONL field holding the corpus text (fallbacks: `content`, then `prompt`).
    #[arg(long, default_value = "text")]
    jsonl_field: String,

    /// Token sequence length per calibration window.
    #[arg(long, default_value_t = 32)]
    seq_len: usize,

    /// Maximum number of calibration sequences to pack from the corpus.
    #[arg(long, default_value_t = 16)]
    max_seqs: usize,

    /// GPU mini-batch size per gradient step (bounds VRAM independent of `--max-seqs`).
    #[arg(long, default_value_t = 4)]
    mini_batch_size: usize,

    /// Mamba SSM state dimension (`d_state`).
    #[arg(long, default_value_t = 16)]
    d_state: usize,

    /// Enable Reversible (RevNet) coupling layers in the student model.
    #[arg(long, default_value_t = true)]
    reversible: bool,

    /// Output weight quantization (`f32`, `q8_0`, or `q4_0`).
    #[arg(long, value_enum, default_value_t = QuantArg::Q4_0)]
    quant: QuantArg,

    /// Stage 1 hidden-state alignment steps per layer (scale-invariant MSE + Cosine).
    #[arg(long, default_value_t = 24)]
    stage1_steps: usize,

    /// Stage 2 end-to-end Top-K Sparse KL + CE distillation steps.
    #[arg(long, default_value_t = 16)]
    stage2_steps: usize,

    /// Number of final student layers jointly refined in Stage 2 (plus `norm_f`).
    #[arg(long, default_value_t = 4)]
    stage2_layers: usize,

    /// Top-K teacher vocabulary logits retained per token for Sparse Stage 2 KL.
    #[arg(long, default_value_t = 64)]
    topk: usize,

    /// Weight of soft teacher KL vs hard CE in Stage 2 (`0.95` prevents overfitting small corpora).
    #[arg(long, default_value_t = 0.95)]
    alpha_kl: f32,

    /// Learning rate for Stage 1 AdamW (defaults to `2e-3` for HF models and `1.5e-2` for `--demo`).
    #[arg(long)]
    lr: Option<f64>,

    /// Optional learning rate for Stage 2 AdamW (defaults to `3e-4` for HF models).
    #[arg(long)]
    stage2_lr: Option<f64>,

    /// Preserve 1 exact GQA Sliding-Window Attention layer every N layers (`0` = pure Mamba-2, `8` = 1:8 hybrid).
    #[arg(long, default_value_t = 0)]
    hybrid_attn_every: usize,

    /// Hybrid attention layer selection strategy (`uniform` stride vs `postnas` attention-energy ranking).
    #[arg(long, value_enum, default_value_t = HybridSelectionArg::Uniform)]
    hybrid_selection: HybridSelectionArg,

    /// Optional explicit count of hybrid attention layers to preserve (overrides count implied by `--hybrid-attn-every`).
    #[arg(long)]
    hybrid_budget: Option<usize>,

    /// Fixed O(1) sliding-window KV cache size for preserved hybrid attention layers.
    #[arg(long, default_value_t = 512)]
    attn_window: usize,

    /// Gradient accumulation micro-steps per optimizer step (`>= 1`) for O(1) VRAM scaling.
    #[arg(long, default_value_t = 1)]
    grad_accum: usize,

    /// Optional directory for atomic SHA-256 per-layer resumable checkpoints.
    #[arg(long)]
    resume_dir: Option<PathBuf>,

    /// Enable RADLADS-style progressive sequence-length curriculum during Stage 2.
    #[arg(long, default_value_t = false)]
    stage2_curriculum: bool,

    /// Optional MinIO/S3 bucket to upload the generated `.bssm` artifact (e.g. `bgust-models`).
    #[arg(long)]
    minio_bucket: Option<String>,

    /// Optional MinIO/S3 object key (defaults to `bssm/<output-filename>`).
    #[arg(long)]
    minio_key: Option<String>,

    /// Optional MinIO/S3 endpoint URL (defaults to `MINIO_ENDPOINT` / `http://localhost:9000`).
    #[arg(long)]
    minio_endpoint: Option<String>,

    /// Optional MLflow tracking server URL (e.g. `http://127.0.0.1:5000`) to version parameters, metrics, and S3 lineage.
    #[arg(long)]
    mlflow_url: Option<String>,

    /// MLflow experiment ID when `--mlflow-url` is provided.
    #[arg(long, default_value = "0")]
    mlflow_experiment: String,

    /// Optional SurrealDB MLOps tracker URL (e.g. `http://127.0.0.1:8000`) to persist run, metric, and model-version lineage.
    #[arg(long)]
    surrealdb_url: Option<String>,

    /// SurrealDB MLOps experiment name used when `--surrealdb-url` is provided.
    #[arg(long, default_value = "mohawk-distill")]
    experiment: String,
}

/// Built-in diverse multi-domain calibration corpus (English technical/prose,
/// Rust/Python code, math/logic, Spanish, and Q&A instruction patterns) so
/// real HF distillation covers broad token distributions even without an external dataset.
const DEFAULT_CALIBRATION_CORPUS: &[&str] = &[
    "Rust is a systems programming language focused on memory safety, concurrency, and zero-cost abstractions without a garbage collector.",
    "State space models like Mamba-2 process long sequences in linear O(N) time and constant O(1) memory on consumer GPUs.",
    "Question: What is the capital of France? Answer: The capital of France is Paris, located on the Seine River.",
    "fn fibonacci(n: u64) -> u64 { let (mut a, mut b) = (0, 1); for _ in 0..n { let next = a + b; a = b; b = next; } a }",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])",
    "In linear algebra, matrix multiplication combines rows of the first matrix with columns of the second matrix to produce inner products.",
    "La inteligencia artificial local permite ejecutar modelos de lenguaje en hardware doméstico con privacidad total y latencia predecible.",
    "To solve 3x + 7 = 22, subtract 7 from both sides to obtain 3x = 15, then divide by 3 to find x = 5.",
    "HTTP status code 200 means OK, 404 means Not Found, and 500 indicates an Internal Server Error on the backend service.",
    "The solar system consists of the Sun and eight planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune.",
    "User: Explain how quantization reduces model size.\nAssistant: Quantization maps 32-bit floating-point weights to compact 8-bit or 4-bit integers with per-block scale factors.",
    "Memory-mapped files allow applications to read large binary containers directly from NVMe storage without duplicating pages in heap RAM.",
    "Question: Why do reversible neural networks save memory during training? Answer: Because layer inputs can be recomputed from outputs during backpropagation.",
    "SELECT id, name, created_at FROM users WHERE active = true ORDER BY created_at DESC LIMIT 10;",
    "El compilador de Rust verifica las reglas de préstamo y propiedad en tiempo de compilación para prevenir carreras de datos y punteros colgantes.",
    "A binary search tree maintains sorted keys so lookup, insertion, and deletion run in O(log n) average time.",
];

fn build_calibration_sequences(
    tok_path: &std::path::Path,
    calibration_file: Option<&std::path::Path>,
    calibration_text: Option<&str>,
    seq_len: usize,
    max_seqs: usize,
) -> Result<Vec<Vec<i32>>> {
    let target_len = seq_len.max(4);
    let max_n = max_seqs.max(1);

    let combined_text = calibration_corpus_text(calibration_file, calibration_text)?;

    let all_ids: Vec<i32> = if tok_path.is_file() {
        let tok = Tokenizer::from_file(tok_path)
            .map_err(|e| anyhow!("failed to load tokenizer {}: {e}", tok_path.display()))?;
        tok.encode(combined_text.as_str(), true)
            .map_err(|e| anyhow!("tokenizer encode error: {e}"))?
            .get_ids()
            .iter()
            .map(|&id| id as i32)
            .collect()
    } else {
        combined_text.bytes().map(|b| b as i32).collect()
    };

    if all_ids.len() < 2 {
        return Err(anyhow!("calibration corpus produced fewer than 2 tokens"));
    }

    if all_ids.len() < target_len {
        return Ok(vec![all_ids]);
    }

    let mut seqs = Vec::with_capacity(max_n);
    let stride = (target_len / 2).max(1);
    let mut start = 0usize;
    while start + target_len <= all_ids.len() && seqs.len() < max_n {
        seqs.push(all_ids[start..start + target_len].to_vec());
        start += stride;
    }
    if seqs.is_empty() {
        seqs.push(all_ids[..target_len].to_vec());
    }
    Ok(seqs)
}

/// Combined calibration text used for tokenization and `corpus_sha256` lineage
/// (single-space join keeps newline tokens from dominating CE/KL).
fn calibration_corpus_text(
    calibration_file: Option<&std::path::Path>,
    calibration_text: Option<&str>,
) -> Result<String> {
    if let Some(path) = calibration_file {
        std::fs::read_to_string(path)
            .map_err(|e| anyhow!("failed to read calibration file {}: {e}", path.display()))
    } else if let Some(txt) = calibration_text {
        Ok(txt.to_string())
    } else {
        Ok(DEFAULT_CALIBRATION_CORPUS.join(" "))
    }
}

/// Calibration sequences for the HF path: `--corpus-dir` streaming
/// multi-domain loading (priority), or the legacy `--calibration-file` /
/// `--calibration-text` / built-in corpus. Returns the `LoadedCorpus`
/// lineage when the streaming loader was used.
fn build_distillation_sequences(
    cli: &Cli,
    tok_path: &std::path::Path,
) -> Result<(Vec<Vec<i32>>, Option<LoadedCorpus>)> {
    if let Some(corpus_path) = cli.corpus_dir.as_deref() {
        let tokenizer = Tokenizer::from_file(tok_path).map_err(|e| {
            anyhow!(
                "--corpus-dir requires a tokenizer: failed to load {}: {e}",
                tok_path.display()
            )
        })?;
        let cfg = CorpusConfig {
            seq_len: cli.seq_len,
            stride: cli.corpus_stride.unwrap_or(cli.seq_len),
            max_seqs: cli.max_seqs,
            seed: cli.corpus_seed,
            jsonl_field: cli.jsonl_field.clone(),
        };
        let loaded = load_corpus_from_path(corpus_path, &tokenizer, &cfg)?;
        eprintln!(
            "[bgust-distill] corpus: {} sequences x {} tokens from {} files ({} source bytes, {} tokens, stride={}, seed={}, sha256={})",
            loaded.sequences.len(),
            cli.seq_len,
            loaded.total_source_files,
            loaded.total_source_bytes,
            loaded.total_tokens,
            cfg.stride,
            cfg.seed,
            loaded.corpus_sha256
        );
        let seqs: Vec<Vec<i32>> = loaded
            .sequences
            .iter()
            .map(|seq| seq.iter().map(|&token| token as i32).collect())
            .collect();
        return Ok((seqs, Some(loaded)));
    }
    let seqs = build_calibration_sequences(
        tok_path,
        cli.calibration_file.as_deref(),
        cli.calibration_text.as_deref(),
        cli.seq_len,
        cli.max_seqs,
    )?;
    Ok((seqs, None))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let lr = cli.lr.unwrap_or(if cli.demo { 1.5e-2 } else { 2.0e-3 });
    let stage2_lr = cli
        .stage2_lr
        .or(if cli.demo { None } else { Some(3.0e-4) });
    let mut d_cfg = DistillConfig {
        temperature: 2.0,
        stage1_hidden_steps: cli.stage1_steps,
        stage2_kl_steps: cli.stage2_steps,
        alpha_kl: if cli.demo { 0.7 } else { cli.alpha_kl },
        lr,
        mini_batch_size: cli.mini_batch_size,
        stage2_layers: cli.stage2_layers,
        top_k_vocab: cli.topk,
        stage2_lr,
        hybrid_attn_every: cli.hybrid_attn_every,
        hybrid_selection: cli.hybrid_selection.into(),
        hybrid_budget: cli.hybrid_budget,
        attn_window_size: cli.attn_window,
        grad_accum_steps: cli.grad_accum.max(1),
        resume_dir: cli.resume_dir.clone(),
        corpus_sha256: None,
        stage2_curriculum: cli.stage2_curriculum,
    };
    let target_quant: DType = cli.quant.into();
    let t0 = Instant::now();

    if cli.demo {
        let device = WgpuDevice::default();
        let t_cfg = LlamaTeacherConfig {
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_model: 32,
            d_ff: 64,
            vocab_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tied_embeddings: true,
        };
        let teacher = LlamaTeacher::<Wgpu>::new(&t_cfg, &device)?;
        let s_cfg = SsmLmConfig {
            n_layers: 2,
            d_model: 32,
            d_state: cli.d_state.min(16),
            d_conv: 4,
            expand: 2,
            dt_rank: 32,
            vocab_size: 64,
            reversible: cli.reversible,
            tied_embeddings: true,
        };
        let batches = vec![vec![1, 5, 12, 7, 3, 9], vec![2, 8, 4, 15, 6, 11]];
        let (student, report) =
            distill_transformer_to_mamba(&teacher, &batches, &s_cfg, &d_cfg, &device)?;

        if target_quant == DType::F32 {
            student.export_to_bssm(&cli.out)?;
        } else {
            let tmp_f32 = cli.out.with_extension("f32.tmp.bssm");
            student.export_to_bssm(&tmp_f32)?;
            quantize_bssm_file(&tmp_f32, &cli.out, target_quant)?;
            let _ = std::fs::remove_file(&tmp_f32);
        }

        let bssm = BssmFile::open(&cli.out, true)?;
        let mut engine = MambaModel::from_bssm(bssm)?;
        let _ = engine.forward_token(1)?;

        let elapsed_secs = t0.elapsed().as_secs_f64();
        let peak_rss_mib = read_proc_status_mib("VmHWM:");
        let anon_rss_mib = read_proc_status_mib("RssAnon:");
        let output_bytes = std::fs::metadata(&cli.out).map(|m| m.len()).unwrap_or(0);
        let demo_corpus_sha = sha256_hex(b"demo_synthetic_batches");
        let (minio_uri, mlflow_run_id, surreal_run_id) = publish_artifacts_and_lineage(
            &cli,
            std::path::Path::new("demo://synthetic-llama"),
            target_quant,
            lr,
            batches.len(),
            batches[0].len(),
            elapsed_secs,
            peak_rss_mib,
            anon_rss_mib,
            output_bytes,
            &demo_corpus_sha,
            None,
            &report,
        )?;

        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "mode": "demo",
                "elapsed_secs": elapsed_secs,
                "out": cli.out,
                "quant": target_quant,
                "minio_uri": minio_uri,
                "mlflow_run_id": mlflow_run_id,
                "surreal_run_id": surreal_run_id,
                "o1_state_arena_bytes": engine.arena().memory_bytes(),
                "distill_report": report,
            }))?
        );
        return Ok(());
    }

    let hf_dir = cli
        .hf_dir
        .as_deref()
        .ok_or_else(|| anyhow!("specify either --hf-dir <DIR> or --demo"))?;

    let tok_path = hf_dir.join("tokenizer.json");
    let (seqs, corpus_lineage) = build_distillation_sequences(&cli, &tok_path)?;
    let n_seqs = seqs.len();
    let actual_seq_len = seqs.first().map(|seq| seq.len()).unwrap_or(cli.seq_len);
    let corpus_sha256 = match &corpus_lineage {
        Some(loaded) => loaded.corpus_sha256.clone(),
        None => sha256_hex(
            calibration_corpus_text(cli.calibration_file.as_deref(), cli.calibration_text.as_deref())?
                .as_bytes(),
        ),
    };
    if corpus_lineage.is_none() {
        eprintln!(
            "[bgust-distill] calibration: {n_seqs} sequences x {actual_seq_len} tokens (mini_batch={}, stage1={}, stage2={}, stage2_layers={}, topk={})",
            cli.mini_batch_size, cli.stage1_steps, cli.stage2_steps, cli.stage2_layers, cli.topk
        );
    }

    d_cfg.corpus_sha256 = Some(corpus_sha256.clone());

    let report = migrate_hf_transformer_to_bssm(
        hf_dir,
        &cli.out,
        &seqs,
        cli.d_state,
        cli.reversible,
        target_quant,
        &d_cfg,
    )?;

    let elapsed_secs = t0.elapsed().as_secs_f64();
    let peak_rss_mib = read_proc_status_mib("VmHWM:");
    let anon_rss_mib = read_proc_status_mib("RssAnon:");
    let output_bytes = std::fs::metadata(&cli.out).map(|m| m.len()).unwrap_or(0);

    let (minio_uri, mlflow_run_id, surreal_run_id) = publish_artifacts_and_lineage(
        &cli,
        hf_dir,
        target_quant,
        lr,
        n_seqs,
        actual_seq_len,
        elapsed_secs,
        peak_rss_mib,
        anon_rss_mib,
        output_bytes,
        &corpus_sha256,
        corpus_lineage.as_ref(),
        &report,
    )?;

    let mut summary = serde_json::json!({
        "mode": "hf_layerwise_streaming",
        "elapsed_secs": elapsed_secs,
        "lr": lr,
        "calibration_sequences": n_seqs,
        "calibration_seq_len": actual_seq_len,
        "peak_rss_mib": peak_rss_mib,
        "anon_rss_mib": anon_rss_mib,
        "output_bytes": output_bytes,
        "hf_dir": hf_dir,
        "out": cli.out,
        "quant": target_quant,
        "minio_uri": minio_uri,
        "mlflow_run_id": mlflow_run_id,
        "surreal_run_id": surreal_run_id,
        "distill_report": report,
    });
    if let Some(loaded) = &corpus_lineage {
        summary["corpus_sha256"] = serde_json::json!(loaded.corpus_sha256);
        summary["corpus_total_tokens"] = serde_json::json!(loaded.total_tokens);
        summary["corpus_source_files"] = serde_json::json!(loaded.total_source_files);
    }
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn publish_artifacts_and_lineage(
    cli: &Cli,
    hf_dir: &std::path::Path,
    target_quant: DType,
    lr: f64,
    n_seqs: usize,
    actual_seq_len: usize,
    elapsed_secs: f64,
    peak_rss_mib: Option<f64>,
    anon_rss_mib: Option<f64>,
    output_bytes: u64,
    corpus_sha256: &str,
    corpus: Option<&LoadedCorpus>,
    report: &DistillReport,
) -> Result<(Option<String>, Option<String>, Option<String>)> {
    if cli.minio_bucket.is_none() && cli.mlflow_url.is_none() && cli.surrealdb_url.is_none() {
        return Ok((None, None, None));
    }
    let mut params = vec![
        ("quant", format!("{target_quant:?}")),
        ("d_state", cli.d_state.to_string()),
        ("reversible", cli.reversible.to_string()),
        ("stage1_steps", cli.stage1_steps.to_string()),
        ("stage2_steps", cli.stage2_steps.to_string()),
        ("stage2_layers", cli.stage2_layers.to_string()),
        ("topk", cli.topk.to_string()),
        ("alpha_kl", cli.alpha_kl.to_string()),
        ("lr", lr.to_string()),
        ("calibration_sequences", n_seqs.to_string()),
        ("calibration_seq_len", actual_seq_len.to_string()),
    ];
    // Streaming-corpus lineage in params (legacy runs stay byte-identical).
    if let Some(loaded) = corpus {
        params.push(("corpus_total_tokens", loaded.total_tokens.to_string()));
        params.push(("corpus_source_files", loaded.total_source_files.to_string()));
    }
    let metrics = [
        ("stage1_mse_start", report.stage1_mse_start as f64),
        ("stage1_mse_end", report.stage1_mse_end as f64),
        ("stage1_cos_sim_start", report.stage1_cos_sim_start as f64),
        ("stage1_cos_sim_end", report.stage1_cos_sim_end as f64),
        ("stage2_loss_start", report.stage2_loss_start as f64),
        ("stage2_loss_end", report.stage2_loss_end as f64),
        ("kl_start", report.kl_start as f64),
        ("kl_end", report.kl_end as f64),
        ("teacher_top1_agreement", report.teacher_top1_agreement as f64),
        ("teacher_top5_agreement", report.teacher_top5_agreement as f64),
        ("elapsed_secs", elapsed_secs),
        ("output_bytes", output_bytes as f64),
    ];
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async {
        let minio_uri = if let Some(bucket) = &cli.minio_bucket {
            let endpoint = cli
                .minio_endpoint
                .clone()
                .unwrap_or_else(|| bgust_common::config::minio_endpoint().to_string());
            let file_name = cli
                .out
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model.bssm");
            let key = cli
                .minio_key
                .clone()
                .unwrap_or_else(|| format!("bssm/{file_name}"));
            upload_artifact_to_s3(
                bucket,
                &key,
                cli.out.to_string_lossy().as_ref(),
                &endpoint,
            )
            .await?;
            Some(format!("s3://{bucket}/{key}"))
        } else {
            None
        };

        let mlflow_run_id = if let Some(url) = &cli.mlflow_url {
            let mlflow = MlflowClient::new(url)?;
            let run_id = mlflow.create_run(&cli.mlflow_experiment).await?;
            mlflow.set_tag(&run_id, "pipeline", "layerwise_true_mohawk").await?;
            mlflow
                .set_tag(&run_id, "teacher_dir", &hf_dir.display().to_string())
                .await?;
            mlflow
                .set_tag(&run_id, "bssm_local_path", &cli.out.display().to_string())
                .await?;
            if let Some(uri) = &minio_uri {
                mlflow.set_tag(&run_id, "bssm_s3_uri", uri).await?;
            }
            if let Some(loaded) = corpus {
                mlflow
                    .set_tag(&run_id, "corpus_sha256", &loaded.corpus_sha256)
                    .await?;
            }

            for (k, v) in params.iter() {
                mlflow.log_parameter(&run_id, k, v).await?;
            }

            for (k, v) in metrics.iter() {
                if v.is_finite() {
                    mlflow.log_metric(&run_id, k, *v, 1).await?;
                }
            }
            if let Some(v) = peak_rss_mib {
                mlflow.log_metric(&run_id, "peak_rss_mib", v, 1).await?;
            }
            if let Some(v) = anon_rss_mib {
                mlflow.log_metric(&run_id, "anon_rss_mib", v, 1).await?;
            }
            eprintln!("📊 [MLFLOW] Logged True MOHAWK run_id={run_id} at {url}");
            Some(run_id)
        } else {
            None
        };

        let surreal_run_id = if let Some(url) = &cli.surrealdb_url {
            let tracker = SurrealMlopsClient::new(url)?;
            let mut summary_metrics: Vec<(String, f64)> =
                metrics.iter().map(|(k, v)| (k.to_string(), *v)).collect();
            if let Some(v) = peak_rss_mib {
                summary_metrics.push(("peak_rss_mib".to_string(), v));
            }
            if let Some(v) = anon_rss_mib {
                summary_metrics.push(("anon_rss_mib".to_string(), v));
            }
            let input = DistillRunInput {
                experiment: cli.experiment.clone(),
                pipeline: "layerwise_true_mohawk".to_string(),
                teacher_dir: hf_dir.display().to_string(),
                bssm_local_path: cli.out.display().to_string(),
                minio_uri: minio_uri.clone(),
                quant: format!("{target_quant:?}"),
                git_sha: git_sha_from_env(),
                corpus_sha256: corpus_sha256.to_string(),
                params: params.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
                summary_metrics,
                metric_step: 1,
                model_name: cli
                    .out
                    .file_stem()
                    .and_then(|n| n.to_str())
                    .unwrap_or("model")
                    .to_string(),
                artifact_path: cli.out.display().to_string(),
                output_bytes,
            };
            let run_id = tracker.track_distill_run(&input).await?;
            eprintln!("📊 [SURREALDB] Logged MLOps run_id={run_id} at {url}");
            Some(run_id)
        } else {
            None
        };

        Ok((minio_uri, mlflow_run_id, surreal_run_id))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_surrealdb_flags_defaults_and_existing_flags_still_parse() {
        let cli = Cli::try_parse_from([
            "bgust-distill",
            "--out",
            "/tmp/model.bssm",
            "--surrealdb-url",
            "http://127.0.0.1:8000",
        ])
        .unwrap();
        assert_eq!(cli.surrealdb_url.as_deref(), Some("http://127.0.0.1:8000"));
        assert_eq!(cli.experiment, "mohawk-distill");

        let cli = Cli::try_parse_from([
            "bgust-distill",
            "--out",
            "/tmp/model.bssm",
            "--minio-bucket",
            "bgust-models",
            "--mlflow-url",
            "http://127.0.0.1:5000",
            "--experiment",
            "exp-1",
        ])
        .unwrap();
        assert_eq!(cli.surrealdb_url, None);
        assert_eq!(cli.experiment, "exp-1");
        assert_eq!(cli.minio_bucket.as_deref(), Some("bgust-models"));
        assert_eq!(cli.mlflow_url.as_deref(), Some("http://127.0.0.1:5000"));
    }

    #[test]
    fn test_calibration_corpus_text_prefers_file_then_text_then_default() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("corpus.txt");
        std::fs::write(&file, "file corpus").unwrap();
        assert_eq!(
            calibration_corpus_text(Some(file.as_path()), Some("ignored")).unwrap(),
            "file corpus"
        );
        assert_eq!(
            calibration_corpus_text(None, Some("inline corpus")).unwrap(),
            "inline corpus"
        );
        assert_eq!(
            calibration_corpus_text(None, None).unwrap(),
            DEFAULT_CALIBRATION_CORPUS.join(" ")
        );
    }

    #[test]
    fn test_corpus_flags_parse_with_defaults_and_priority_over_legacy() {
        let cli = Cli::try_parse_from([
            "bgust-distill",
            "--out",
            "/tmp/model.bssm",
            "--corpus-dir",
            "/data/corpus",
        ])
        .unwrap();
        assert_eq!(
            cli.corpus_dir.as_deref(),
            Some(std::path::Path::new("/data/corpus"))
        );
        assert_eq!(cli.corpus_stride, None);
        assert_eq!(cli.corpus_seed, 42);
        assert_eq!(cli.jsonl_field, "text");

        let cli = Cli::try_parse_from([
            "bgust-distill",
            "--out",
            "/tmp/model.bssm",
            "--corpus-dir",
            "/data/corpus",
            "--corpus-stride",
            "8",
            "--corpus-seed",
            "7",
            "--jsonl-field",
            "content",
        ])
        .unwrap();
        assert_eq!(cli.corpus_stride, Some(8));
        assert_eq!(cli.corpus_seed, 7);
        assert_eq!(cli.jsonl_field, "content");

        // Legacy-only invocation still parses identically (no corpus flags).
        let cli = Cli::try_parse_from([
            "bgust-distill",
            "--out",
            "/tmp/model.bssm",
            "--calibration-file",
            "/tmp/calib.txt",
            "--calibration-text",
            "inline",
        ])
        .unwrap();
        assert_eq!(cli.corpus_dir, None);
        assert!(cli.calibration_file.is_some());
        assert!(cli.calibration_text.is_some());
    }

    #[test]
    fn test_build_distillation_sequences_corpus_dir_overrides_calibration_file() {
        let hf = tempfile::tempdir().unwrap();
        let corpus = tempfile::tempdir().unwrap();
        let legacy = tempfile::tempdir().unwrap();

        // In-memory WordLevel tokenizer spec written as tokenizer.json
        // (canonical tokenizer.json schema, 100% offline).
        let mut vocab = serde_json::Map::new();
        for i in 0..16u32 {
            vocab.insert(format!("w{i}"), serde_json::json!(i));
        }
        vocab.insert("<unk>".to_string(), serde_json::json!(9999u32));
        let spec = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<unk>",
            },
        });
        let tok_path = hf.path().join("tokenizer.json");
        std::fs::write(&tok_path, spec.to_string()).unwrap();

        // Corpus directory (a.txt only) + a legacy calibration file that
        // must be ignored because --corpus-dir takes priority.
        std::fs::write(corpus.path().join("a.txt"), "w0 w1 w2 w3 w4 w5 w6 w7").unwrap();
        let legacy_file = legacy.path().join("legacy.txt");
        std::fs::write(&legacy_file, "w8 w9 w10 w11 w12 w13 w14 w15").unwrap();

        let cli = Cli::try_parse_from([
            "bgust-distill",
            "--out",
            "/tmp/model.bssm",
            "--hf-dir",
            hf.path().to_str().unwrap(),
            "--corpus-dir",
            corpus.path().to_str().unwrap(),
            "--calibration-file",
            legacy_file.to_str().unwrap(),
            "--seq-len",
            "4",
            "--corpus-stride",
            "2",
            "--corpus-seed",
            "9",
        ])
        .unwrap();

        let (seqs, lineage) = build_distillation_sequences(&cli, &tok_path).unwrap();
        let loaded = lineage.expect("corpus lineage must be Some with --corpus-dir");
        assert_eq!(loaded.total_source_files, 1);
        assert_eq!(loaded.total_tokens, 8);
        // 8 tokens, seq_len 4, stride 2 -> windows at 0, 2, 4 -> 3 windows.
        assert_eq!(seqs.len(), 3);
        for seq in &seqs {
            assert_eq!(seq.len(), 4);
            assert!(seq.iter().all(|&token| (token as u32) < 8));
        }
        // The fingerprint covers exactly the raw corpus file bytes.
        assert_eq!(
            loaded.corpus_sha256,
            sha256_hex(&std::fs::read(corpus.path().join("a.txt")).unwrap())
        );
    }
}

fn read_proc_status_mib(prefix: &str) -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kb / 1024.0 * 100.0).round() / 100.0);
        }
    }
    None
}
