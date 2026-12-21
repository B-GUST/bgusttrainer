use anyhow::{anyhow, Result};
use bgustrainer::distill::{
    distill_transformer_to_mamba, migrate_hf_transformer_to_bssm, DistillConfig, LlamaTeacher,
    LlamaTeacherConfig,
};
use bgustrainer::mamba_ssm::SsmLmConfig;
use bgustssm::{quantize_bssm_file, BssmFile, DType, MambaModel};
use burn::backend::wgpu::{Wgpu, WgpuDevice};
use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum QuantArg {
    F32,
    Q8_0,
    Q4_0,
}

impl From<QuantArg> for DType {
    fn from(v: QuantArg) -> Self {
        match v {
            QuantArg::F32 => DType::F32,
            QuantArg::Q8_0 => DType::Q8_0,
            QuantArg::Q4_0 => DType::Q4_0,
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

    /// Optional prompt text to tokenize (requires `tokenizer.json` inside `--hf-dir`).
    #[arg(long, default_value = "State space models run in constant O(1) memory on consumer GPUs.")]
    calibration_text: String,

    /// Mamba SSM state dimension (`d_state`).
    #[arg(long, default_value_t = 16)]
    d_state: usize,

    /// Enable Reversible (RevNet) coupling layers in the student model.
    #[arg(long, default_value_t = true)]
    reversible: bool,

    /// Output weight quantization (`f32`, `q8_0`, or `q4_0`).
    #[arg(long, value_enum, default_value_t = QuantArg::Q4_0)]
    quant: QuantArg,

    /// Stage 1 hidden-state MSE alignment steps.
    #[arg(long, default_value_t = 6)]
    stage1_steps: usize,

    /// Stage 2 end-to-end KL + CE distillation steps.
    #[arg(long, default_value_t = 10)]
    stage2_steps: usize,

    /// Learning rate for AdamW (defaults to `3e-4` for HF models and `1.5e-2` for `--demo`).
    #[arg(long)]
    lr: Option<f64>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let lr = cli.lr.unwrap_or(if cli.demo { 1.5e-2 } else { 3.0e-4 });
    let d_cfg = DistillConfig {
        temperature: 2.0,
        stage1_hidden_steps: cli.stage1_steps,
        stage2_kl_steps: cli.stage2_steps,
        alpha_kl: 0.7,
        lr,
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

        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "mode": "demo",
                "elapsed_secs": t0.elapsed().as_secs_f64(),
                "out": cli.out,
                "quant": target_quant,
                "o1_state_arena_bytes": engine.arena().memory_bytes(),
                "distill_report": report,
            }))?
        );
        return Ok(());
    }

    let hf_dir = cli
        .hf_dir
        .ok_or_else(|| anyhow!("specify either --hf-dir <DIR> or --demo"))?;

    let tok_path = hf_dir.join("tokenizer.json");
    let seq: Vec<i32> = if tok_path.is_file() {
        let tok = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("failed to load tokenizer {}: {e}", tok_path.display()))?;
        tok.encode(cli.calibration_text.as_str(), true)
            .map_err(|e| anyhow!("tokenizer encode error: {e}"))?
            .get_ids()
            .iter()
            .map(|&id| id as i32)
            .collect()
    } else {
        cli.calibration_text.bytes().map(|b| b as i32).collect()
    };

    let report = migrate_hf_transformer_to_bssm(
        &hf_dir,
        &cli.out,
        &[seq],
        cli.d_state,
        cli.reversible,
        target_quant,
        &d_cfg,
    )?;

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "mode": "hf_layerwise_streaming",
            "elapsed_secs": t0.elapsed().as_secs_f64(),
            "lr": lr,
            "peak_rss_mib": read_proc_status_mib("VmHWM:"),
            "anon_rss_mib": read_proc_status_mib("RssAnon:"),
            "hf_dir": hf_dir,
            "out": cli.out,
            "quant": target_quant,
            "distill_report": report,
        }))?
    );
    Ok(())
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
