use anyhow::Result;
use athanor::commands::{
    CliBackend, bench_cmd, doctor_cmd, kernel_check_cmd, parity_cmd, probe_hardware, run_once,
    tune_cmd,
};
use athanor::config::{ServeOverrides, load_and_resolve_config};
use athanor::lifecycle::{LiveModelLoader, ModelSupervisor, ModelTarget};
use athanor::pull::{PullOptions, pull_hf_files, validate_rel_path};
use athanor::qwen4_cli::Qwen4CliArgs;
use athanor::server::{AppState, ServerConfig, serve_listener};
use athanor_ir::model::ArchitectureKind;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tracing_subscriber::EnvFilter;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(name = "athanor", version, about = "Athanor local LLM inference engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Run {
        model: String,
        #[arg(long, default_value = "Hello")]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long)]
        schema: Option<String>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Serve {
        model: Option<String>,
        #[arg(long, env = "ATHANOR_HOST")]
        host: Option<String>,
        #[arg(long, env = "ATHANOR_PORT")]
        port: Option<u16>,
        #[arg(long, env = "ATHANOR_IDLE_UNLOAD_SEC")]
        idle_unload_sec: Option<u64>,
        #[arg(long, env = "ATHANOR_CONFIG")]
        config: Option<PathBuf>,
        #[arg(long)]
        synthetic: bool,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Pull {
        repo_id: String,
        #[arg(long, default_value = "main")]
        revision: String,
        #[arg(long = "file")]
        files: Vec<String>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    Bench {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        trace_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Parity {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long)]
        reference_dir: Option<PathBuf>,
        #[arg(long)]
        dump_layers: Option<PathBuf>,
        #[arg(long)]
        geometry: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long)]
        compare_cpu_gpu: bool,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    KernelCheck {
        #[arg(long)]
        fast: bool,
        #[arg(long)]
        only: Option<String>,
        #[arg(long)]
        require_manifest: bool,
    },
    Tune {
        model_or_config_dir: String,
        #[arg(long)]
        vram_gb: Option<u64>,
    },
    Doctor,
}

#[tokio::main]
async fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init(); // ignore: subscriber may already be installed.

    let cli = Cli::parse();
    match cli.command {
        Command::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            schema,
            synthetic,
            backend,
            qwen4,
        } => run_once(
            &model,
            &prompt,
            max_tokens,
            temperature,
            schema.as_deref(),
            synthetic,
            backend,
            &qwen4,
        ),
        Command::Serve {
            model,
            host,
            port,
            idle_unload_sec,
            config,
            synthetic,
            qwen4,
        } => {
            let hw = probe_hardware(synthetic);
            let cli_layer = ServeOverrides {
                model,
                host,
                port,
                idle_unload_sec,
                synthetic: synthetic.then_some(true),
            };
            let resolved = load_and_resolve_config(config.as_deref(), &cli_layer, &hw)?;
            let loader = Arc::new(LiveModelLoader::with_qwen4_options(qwen4.to_options()));
            let supervisor = if let Some(spec) = &resolved.model {
                let target = ModelTarget::parse(spec, resolved.synthetic);
                ModelSupervisor::start_with(loader, hw, target.display_id(), target).await?
            } else if resolved.synthetic {
                let target = ModelTarget::Synthetic(ArchitectureKind::DenseTransformer);
                ModelSupervisor::start_with(loader, hw, target.display_id(), target).await?
            } else {
                ModelSupervisor::new_unloaded(loader, hw, None)
            };

            let srv_cfg = ServerConfig {
                ws_idle_timeout: Duration::from_secs(resolved.ws_idle_timeout_sec),
                idle_unload_after: Duration::from_secs(resolved.idle_unload_sec),
                ..ServerConfig::default()
            };
            let state = AppState::new(supervisor, srv_cfg);
            let bind_addr = format!("{}:{}", resolved.host, resolved.port);
            let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
            tracing::info!(
                addr = %listener.local_addr()?,
                card_class = ?resolved.card_class,
                idle_unload_sec = resolved.idle_unload_sec,
                "athanor HTTP/WS server listening"
            );
            serve_listener(listener, state).await
        }
        Command::Pull {
            repo_id,
            revision,
            files,
            out_dir,
        } => {
            validate_rel_path(&repo_id)?;
            let dir = out_dir.unwrap_or_else(|| {
                let sanitized = repo_id.replace('/', "--");
                PathBuf::from("models").join(sanitized)
            });
            let outcomes =
                pull_hf_files(&repo_id, &revision, &files, &dir, &PullOptions::default()).await?;
            let summary: Vec<serde_json::Value> = outcomes
                .iter()
                .map(|o| {
                    serde_json::json!({
                        "path": o.dest_path.display().to_string(),
                        "total_bytes": o.total_bytes,
                        "bytes_downloaded": o.bytes_downloaded,
                        "segments_total": o.segments_total,
                        "segments_resumed": o.segments_resumed,
                        "sha256": o.sha256_hex,
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
        Command::Bench {
            model,
            synthetic,
            reps,
            out,
            csv,
            trace_dir,
            backend,
            qwen4,
        } => bench_cmd(
            model.as_deref(),
            synthetic,
            reps,
            out.as_deref(),
            csv.as_deref(),
            trace_dir.as_deref(),
            backend,
            &qwen4,
        ),
        Command::Parity {
            model,
            synthetic,
            reference_dir,
            dump_layers,
            geometry,
            backend,
            compare_cpu_gpu,
            qwen4,
        } => parity_cmd(
            model.as_deref(),
            synthetic,
            reference_dir.as_deref(),
            dump_layers.as_deref(),
            geometry.as_deref(),
            backend,
            compare_cpu_gpu,
            &qwen4,
        ),
        Command::KernelCheck {
            fast,
            only,
            require_manifest,
        } => kernel_check_cmd(fast, only.as_deref(), require_manifest),
        Command::Tune {
            model_or_config_dir,
            vram_gb,
        } => tune_cmd(&model_or_config_dir, vram_gb),
        Command::Doctor => doctor_cmd(),
    }
}
