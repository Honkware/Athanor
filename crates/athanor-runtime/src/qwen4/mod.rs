use crate::engine::RuntimeError;
use athanor_ir::model::ModelConfig;
use athanor_quant::{
    CudaBuffer, CudaDriverContext, CudaGraphExec, CudaStream, HostPleStore, PtxTarget, Tokenizer,
};
use athanor_sched::voi::BayesianVoiArbiter;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub mod dflash;
pub mod forward;
pub mod prefix_cache;
pub mod sampling;
pub mod weights;

pub use dflash::DFlash2Module;
pub use forward::Qwen4State;
pub use prefix_cache::{PrefixMatch, PrefixSnapshotStore};
pub use sampling::Qwen4SamplingParams;
pub use weights::{
    AttnBranchWeights, GpuQuantScratch, QuantLinear, Qwen4Kernels, Qwen4Weights,
    build_rademacher_signs, dequant_nvfp4_row_f32, quantize_bf16_matrix_gpu, upload_slice,
};

pub const QWEN4_T_MAX: usize = 16;
pub const QWEN4_HC_STREAMS: usize = 4;
pub const QWEN4_DEFAULT_HOT_VOCAB: usize = 4096;
pub const QWEN4_DEFAULT_CONES: usize = 512;
pub const QWEN4_QSA_SPLITS: usize = 16;
pub const QWEN4_GPU_TOPK: usize = 128;
pub const QWEN4_MAX_TOPK_PARTS: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseQuantMode {
    Bf16,
    Fp8,
    #[default]
    Nvfp4,
    Nvfp4NoHad,
}

impl DenseQuantMode {
    pub const fn use_hadamard(self) -> u32 {
        match self {
            Self::Nvfp4 => 1,
            Self::Bf16 | Self::Fp8 | Self::Nvfp4NoHad => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LmHeadMode {
    #[default]
    HyperCone,
    Full,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GdnStateMode {
    #[default]
    ChronoState16,
    Fp32,
}

impl GdnStateMode {
    pub const fn is_fp16(self) -> bool {
        matches!(self, Self::ChronoState16)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheMode {
    Bf16,
    #[default]
    Int8,
}

impl KvCacheMode {
    pub const fn is_int8(self) -> bool {
        matches!(self, Self::Int8)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecMode {
    Off,
    DFlash2,
    #[default]
    BayesianCascade,
}

#[derive(Clone, Debug)]
pub struct Qwen4Options {
    pub device_ordinal: i32,
    pub max_seq_len: usize,
    pub dense_quant: DenseQuantMode,
    pub draft_quant: DenseQuantMode,
    pub gr_quant: DenseQuantMode,
    pub lm_head_quant: DenseQuantMode,
    pub lm_head_mode: LmHeadMode,
    pub gdn_state: GdnStateMode,
    pub kv_cache: KvCacheMode,
    pub use_graphs: bool,
    pub use_pdl: bool,
    pub spec_mode: SpecMode,
    pub dflash_dir: Option<PathBuf>,
    pub dflash_block_size: usize,
    pub dflash_tap_scale: f32,
    pub ple_host: bool,
    pub ple_post_mlp: bool,
    pub l2_cap_mb: usize,
    pub hot_vocab_size: usize,
    pub hypercone_count: usize,
    pub norm_topk_prob: bool,
    pub profile: bool,
}

impl Default for Qwen4Options {
    fn default() -> Self {
        Self {
            device_ordinal: 0,
            max_seq_len: 16384,
            dense_quant: DenseQuantMode::Nvfp4,
            draft_quant: DenseQuantMode::Nvfp4,
            gr_quant: DenseQuantMode::Bf16,
            lm_head_quant: DenseQuantMode::Bf16,
            lm_head_mode: LmHeadMode::HyperCone,
            gdn_state: GdnStateMode::Fp32,
            kv_cache: KvCacheMode::Int8,
            use_graphs: true,
            use_pdl: true,
            spec_mode: SpecMode::BayesianCascade,
            dflash_dir: None,
            dflash_block_size: 4,
            dflash_tap_scale: 0.25,
            ple_host: true,
            ple_post_mlp: false,
            l2_cap_mb: 96,
            hot_vocab_size: QWEN4_DEFAULT_HOT_VOCAB,
            hypercone_count: QWEN4_DEFAULT_CONES,
            norm_topk_prob: true,
            profile: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Qwen4Profile {
    pub embed_ple_ms: f64,
    pub gr_mix_ms: f64,
    pub gdn_ms: f64,
    pub qsa_ms: f64,
    pub moe_ms: f64,
    pub lm_head_ms: f64,
    pub dflash_ms: f64,
    pub commit_ms: f64,
    pub steps: usize,
    pub accepted_tokens: usize,
    pub drafted_tokens: usize,
    pub hypercone_surviving_pct: f64,
}

#[derive(Clone, Debug)]
pub struct Qwen4RunStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub active_bytes_per_token: u64,
    pub effective_bw_gb_s: f64,
    pub vram_used_bytes: usize,
    pub vram_total_bytes: usize,
    pub device_name: String,
    pub sm_count: i32,
    pub measured_d2d_gb_s: f64,
    pub theoretical_bw_gb_s: f64,
    pub mean_accept_len: f64,
    pub decode_rounds: usize,
    pub true_round_ms: f64,
    pub profile: Option<Qwen4Profile>,
}

#[derive(Clone, Debug)]
pub struct Qwen4Dims {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub idx_q_heads: usize,
    pub idx_kv_heads: usize,
    pub idx_head_dim: usize,
    pub idx_compress_ratio: usize,
    pub idx_budget: usize,
    pub gdn_qk_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_head_dim: usize,
    pub gdn_conv_w: usize,
    pub gdn_d_tot: usize,
    pub gdn_layer_count: usize,
    pub qsa_layer_count: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub is_qsa: Vec<bool>,
    pub gdn_index_of_layer: Vec<Option<usize>>,
    pub qsa_index_of_layer: Vec<Option<usize>>,
}

impl Qwen4Dims {
    pub fn from_model_config(cfg: &ModelConfig) -> Result<Self, RuntimeError> {
        let hc = cfg.qwen4_hc.ok_or_else(|| {
            RuntimeError::InvalidArgument("model config lacks qwen4_hc metadata".into())
        })?;
        let qsa = cfg.qsa.ok_or_else(|| {
            RuntimeError::InvalidArgument("model config lacks qsa metadata".into())
        })?;
        let gdn = cfg.gdn_defaults.ok_or_else(|| {
            RuntimeError::InvalidArgument("model config lacks gdn_defaults metadata".into())
        })?;
        let moe = cfg.moe.as_ref().ok_or_else(|| {
            RuntimeError::InvalidArgument("model config lacks moe metadata".into())
        })?;

        let num_layers = cfg.num_layers as usize;
        let mut is_qsa = Vec::with_capacity(num_layers);
        let mut gdn_index_of_layer = Vec::with_capacity(num_layers);
        let mut qsa_index_of_layer = Vec::with_capacity(num_layers);
        let mut g_idx = 0usize;
        let mut q_idx = 0usize;
        for l in 0..num_layers {
            let full = matches!(
                cfg.layer_kinds.get(l),
                Some(athanor_ir::model::LayerKind::FullAttention)
            );
            is_qsa.push(full);
            if full {
                qsa_index_of_layer.push(Some(q_idx));
                gdn_index_of_layer.push(None);
                q_idx += 1;
            } else {
                qsa_index_of_layer.push(None);
                gdn_index_of_layer.push(Some(g_idx));
                g_idx += 1;
            }
        }

        let head_dim = cfg.head_dim as usize;
        let rotary_dim = ((head_dim as f32) * qsa.partial_rotary_factor).round() as usize;
        let gdn_d_tot =
            (2 * gdn.qk_heads + gdn.value_heads) as usize * (gdn.state_dim as usize);

        Ok(Self {
            num_layers,
            hidden_size: cfg.hidden_size as usize,
            vocab_size: cfg.vocab_size as usize,
            hc_count: hc.hc_count as usize,
            hc_lowrank: hc.hc_lowrank as usize,
            num_heads: cfg.num_heads as usize,
            num_kv_heads: cfg.num_kv_heads as usize,
            head_dim,
            rotary_dim,
            idx_q_heads: qsa.indexer_n_heads as usize,
            idx_kv_heads: qsa.indexer_kv_heads as usize,
            idx_head_dim: qsa.indexer_head_dim as usize,
            idx_compress_ratio: qsa.indexer_compress_ratio as usize,
            idx_budget: qsa.indexer_budget as usize,
            gdn_qk_heads: gdn.qk_heads as usize,
            gdn_v_heads: gdn.value_heads as usize,
            gdn_head_dim: gdn.state_dim as usize,
            gdn_conv_w: (gdn.conv_width as usize) + 1,
            gdn_d_tot,
            gdn_layer_count: g_idx,
            qsa_layer_count: q_idx,
            num_experts: moe.num_experts as usize,
            top_k: moe.num_experts_per_tok as usize,
            moe_inter: moe.moe_intermediate_size as usize,
            shared_inter: moe
                .shared_expert_intermediate_size
                .unwrap_or(moe.moe_intermediate_size) as usize,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            eos_token_id: cfg.eos_token_ids.first().copied().unwrap_or(248044),
            bos_token_id: cfg.bos_token_id.unwrap_or(248044),
            is_qsa,
            gdn_index_of_layer,
            qsa_index_of_layer,
        })
    }
}

pub struct CapturedRoundGraph {
    pub exec: CudaGraphExec,
}

pub struct Qwen4Engine {
    pub target: PtxTarget,
    pub stream: CudaStream,
    pub kernels: Qwen4Kernels,
    pub config: ModelConfig,
    pub dims: Qwen4Dims,
    pub opts: Qwen4Options,
    pub weights: Qwen4Weights,
    pub state: Qwen4State,
    pub dflash: Option<DFlash2Module>,
    pub ple_store: Option<HostPleStore>,
    pub tokenizer: Tokenizer,
    pub arbiter: BayesianVoiArbiter,
    pub measured_d2d_gb_s: f64,
    pub seq_pos: usize,
    pub graphed_t1: Option<CapturedRoundGraph>,
    pub graphed_t1_topk: Option<CapturedRoundGraph>,
    pub graphed_spec: HashMap<usize, CapturedRoundGraph>,
    pub logits_dev: Option<CudaBuffer>,
    pub logits_nvfp4_scale: Option<f32>,
    pub last_prefix_tokens: Vec<u32>,
    pub last_prefix_pred: Option<u32>,
    pub scb_next_tok_cached: Option<u32>,
    pub ctx: Arc<CudaDriverContext>,
}

impl Qwen4Engine {
    pub fn open(model_dir: impl AsRef<Path>, opts: Qwen4Options) -> Result<Self, RuntimeError> {
        let dir = model_dir.as_ref();
        let cfg_path = dir.join("config.json");
        let cfg_raw = std::fs::read_to_string(&cfg_path)?;
        let config = ModelConfig::from_hf_config_json(&cfg_raw)?;
        let dims = Qwen4Dims::from_model_config(&config)?;
        let tokenizer = Tokenizer::open_model_dir(dir)?
            .ok_or_else(|| RuntimeError::InvalidArgument("missing tokenizer in model dir".into()))?;

        let ctx = CudaDriverContext::open(opts.device_ordinal)?;
        ctx.make_current()?;
        let target = PtxTarget::from_device(&ctx.info);
        let stream = ctx.new_stream()?;

        let measured_d2d_gb_s = ctx.measure_d2d_bandwidth_gb_s(64 << 20, 20).unwrap_or(0.0);
        let kernels = Qwen4Kernels::compile_and_load(&ctx, target)?;

        let (weights, ple_store, dflash) =
            weights::load_qwen4_and_dflash(dir, &ctx, &stream, &kernels, &dims, &opts)?;

        let state = forward::Qwen4State::allocate(&ctx, &stream, &weights, &dims, &opts)?;

        Ok(Self {
            target,
            stream,
            kernels,
            config,
            dims,
            opts,
            weights,
            state,
            dflash,
            ple_store,
            tokenizer,
            arbiter: BayesianVoiArbiter::default(),
            measured_d2d_gb_s,
            seq_pos: 0,
            graphed_t1: None,
            graphed_t1_topk: None,
            graphed_spec: HashMap::new(),
            logits_dev: None,
            logits_nvfp4_scale: None,
            last_prefix_tokens: Vec::new(),
            last_prefix_pred: None,
            scb_next_tok_cached: None,
            ctx,
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn dims(&self) -> &Qwen4Dims {
        &self.dims
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info.name
    }

    pub fn active_bytes_per_token(&self) -> u64 {
        self.weights.active_bytes_per_token(&self.dims, &self.opts)
    }

    pub fn reset(&mut self) -> Result<(), RuntimeError> {
        self.seq_pos = 0;
        self.last_prefix_tokens.clear();
        self.last_prefix_pred = None;
        self.scb_next_tok_cached = None;
        self.arbiter = BayesianVoiArbiter::default();
        self.state.reset(&self.ctx, &self.stream, &self.dims)?;
        if let Some(df) = &mut self.dflash {
            df.reset(&self.stream)?;
        }
        self.stream.sync()?;
        Ok(())
    }

    pub fn reconfigure_mode(
        &mut self,
        use_graphs: bool,
        use_pdl: bool,
        lm_head_mode: LmHeadMode,
        gdn_state: GdnStateMode,
        spec_mode: SpecMode,
    ) -> Result<(), RuntimeError> {
        self.graphed_t1 = None;
        self.graphed_t1_topk = None;
        self.graphed_spec.clear();
        let gdn_changed = self.opts.gdn_state != gdn_state;
        self.opts.use_graphs = use_graphs;
        self.opts.use_pdl = use_pdl;
        self.opts.lm_head_mode = lm_head_mode;
        self.opts.gdn_state = gdn_state;
        self.opts.spec_mode = spec_mode;
        if gdn_changed {
            self.ctx.make_current()?;
            self.state =
                forward::Qwen4State::allocate(&self.ctx, &self.stream, &self.weights, &self.dims, &self.opts)?;
        }
        self.reset()
    }
}
