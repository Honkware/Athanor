use anyhow::Result;
use athanor::commands::{
    CliBackend, CliModelOptions, CliUnifiedQuant, bench_cmd, cache_list_cmd, cache_rm_cmd,
    chat_cmd, doctor_cmd, kernel_check_cmd, parity_cmd, probe_hardware, pull_cmd, run_once,
    tune_cmd,
};
use athanor::config::{ServeOverrides, load_and_resolve_config};
use athanor::lifecycle::{LiveModelLoader, ModelSupervisor, ModelTarget};
use athanor::pull::ResolveHfOptions;
use athanor::qwen4_cli::Qwen4CliArgs;
use athanor::server::{AppState, ServerConfig, serve_listener};
use athanor_ir::model::ArchitectureKind;
use athanor_runtime::{BackendPreference, UnifiedOptions};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "athanor", version, about = "Athanor local LLM inference engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum CacheCommand {
    List {
        #[arg(long)]
        json: bool,
    },
    Rm {
        target: String,
    },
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
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        strict_vram: bool,
        #[arg(long)]
        no_loop_guard: bool,
        #[arg(long)]
        thinking_budget: Option<usize>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Chat {
        model: String,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 2048)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.6)]
        temperature: f32,
        #[arg(long)]
        no_thinking: bool,
        #[arg(long)]
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        strict_vram: bool,
        #[arg(long)]
        no_loop_guard: bool,
        #[arg(long)]
        thinking_budget: Option<usize>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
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
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
        #[arg(long)]
        strict_vram: bool,
        #[arg(long)]
        no_loop_guard: bool,
        #[arg(long)]
        thinking_budget: Option<usize>,
        #[arg(long, env = "ATHANOR_API_KEY")]
        api_key: Option<String>,
        #[arg(long)]
        cors: bool,
        #[arg(long = "cors-origin")]
        cors_origin: Vec<String>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 4)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Pull {
        spec: String,
        #[arg(long)]
        revision: Option<String>,
        #[arg(long = "file")]
        files: Vec<String>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
    },
    Cache {
        #[command(subcommand)]
        action: CacheCommand,
    },
    Bench {
        #[arg(value_name = "MODEL_POS", conflicts_with = "model")]
        model_pos: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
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
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
        #[command(flatten)]
        qwen4: Qwen4CliArgs,
    },
    Parity {
        #[arg(value_name = "MODEL_POS", conflicts_with = "model")]
        model_pos: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        draft: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        refresh: bool,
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
        #[arg(long, value_enum, default_value_t = CliUnifiedQuant::Auto)]
        quant: CliUnifiedQuant,
        #[arg(long, default_value_t = 1)]
        max_slots: usize,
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
            draft,
            offline,
            refresh,
            strict_vram,
            no_loop_guard,
            thinking_budget,
            synthetic,
            backend,
            quant,
            max_slots,
            qwen4,
        } => run_once(
            &model,
            &prompt,
            max_tokens,
            temperature,
            schema.as_deref(),
            synthetic,
            backend,
            quant,
            max_slots,
            &qwen4,
            &CliModelOptions {
                draft,
                offline,
                refresh,
                strict_vram,
                no_loop_guard,
                thinking_budget,
            },
        ),
        Command::Chat {
            model,
            system,
            max_tokens,
            temperature,
            no_thinking,
            draft,
            offline,
            refresh,
            strict_vram,
            no_loop_guard,
            thinking_budget,
            synthetic,
            backend,
            quant,
            max_slots,
            qwen4,
        } => chat_cmd(
            &model,
            system,
            max_tokens,
            temperature,
            !no_thinking,
            synthetic,
            backend,
            quant,
            max_slots,
            &qwen4,
            &CliModelOptions {
                draft,
                offline,
                refresh,
                strict_vram,
                no_loop_guard,
                thinking_budget,
            },
        ),
        Command::Serve {
            model,
            host,
            port,
            idle_unload_sec,
            config,
            draft,
            offline,
            refresh,
            strict_vram,
            no_loop_guard,
            thinking_budget,
            api_key,
            cors,
            cors_origin,
            synthetic,
            quant,
            max_slots,
            qwen4,
        } => {
            let hw = probe_hardware(synthetic);
            let cli_layer = ServeOverrides {
                model,
                host,
                port,
                idle_unload_sec,
                synthetic: synthetic.then_some(true),
                draft,
                offline: offline.then_some(true),
                refresh: refresh.then_some(true),
                strict_vram: strict_vram.then_some(true),
                no_loop_guard: no_loop_guard.then_some(true),
                thinking_budget,
                api_key,
                cors: cors.then_some(true),
                cors_origins: (!cors_origin.is_empty()).then_some(cors_origin),
            };
            let resolved = load_and_resolve_config(config.as_deref(), &cli_layer, &hw)?;
            let unified_opts = UnifiedOptions {
                device_ordinal: 0,
                max_seq_len: qwen4.max_seq,
                max_slots: max_slots.clamp(1, 32),
                quant: quant.to_pref(),
                use_graphs: !qwen4.no_graphs,
                use_pdl: !qwen4.no_pdl,
            };
            let resolve_opts = ResolveHfOptions {
                offline: resolved.offline,
                refresh: resolved.refresh,
                ..ResolveHfOptions::default()
            };
            let loader = Arc::new(LiveModelLoader {
                qwen4_opts: qwen4.to_options(),
                unified_opts,
                backend: BackendPreference::Auto,
                resolve_opts,
                strict_vram: resolved.strict_vram,
            });
            let supervisor = if let Some(spec) = &resolved.model {
                let target = ModelTarget::parse_with_draft(
                    spec,
                    resolved.draft.as_deref(),
                    resolved.synthetic,
                );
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
                api_key: resolved.api_key,
                cors_enabled: resolved.cors,
                cors_origins: resolved.cors_origins,
                default_loop_guard: !resolved.no_loop_guard,
                default_thinking_budget: resolved.thinking_budget,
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
            spec,
            revision,
            files,
            out_dir,
            offline,
            refresh,
        } => {
            pull_cmd(
                &spec,
                revision.as_deref(),
                &files,
                out_dir.as_deref(),
                offline,
                refresh,
            )
            .await
        }
        Command::Cache { action } => match action {
            CacheCommand::List { json } => cache_list_cmd(json),
            CacheCommand::Rm { target } => cache_rm_cmd(&target),
        },
        Command::Bench {
            model_pos,
            model,
            draft,
            offline,
            refresh,
            synthetic,
            reps,
            out,
            csv,
            trace_dir,
            backend,
            quant,
            max_slots,
            qwen4,
        } => {
            let model = model.or(model_pos);
            bench_cmd(
                model.as_deref(),
                synthetic,
                reps,
                out.as_deref(),
                csv.as_deref(),
                trace_dir.as_deref(),
                backend,
                quant,
                max_slots,
                &qwen4,
                &CliModelOptions {
                    draft,
                    offline,
                    refresh,
                    ..CliModelOptions::default()
                },
            )
        }
        Command::Parity {
            model_pos,
            model,
            draft,
            offline,
            refresh,
            synthetic,
            reference_dir,
            dump_layers,
            geometry,
            backend,
            compare_cpu_gpu,
            quant,
            max_slots,
            qwen4,
        } => {
            let model = model.or(model_pos);
            parity_cmd(
                model.as_deref(),
                synthetic,
                reference_dir.as_deref(),
                dump_layers.as_deref(),
                geometry.as_deref(),
                backend,
                compare_cpu_gpu,
                quant,
                max_slots,
                &qwen4,
                &CliModelOptions {
                    draft,
                    offline,
                    refresh,
                    ..CliModelOptions::default()
                },
            )
        }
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
