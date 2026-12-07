<div align="center">

# Athanor

<b>Fast local LLM inference and serving in Rust</b>

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](Cargo.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/Honkware/Athanor/ci.yml?branch=main&label=CI)](https://github.com/Honkware/Athanor/actions/workflows/ci.yml)

| <a href="#about"><b>About</b></a> | <a href="#getting-started"><b>Getting Started</b></a> | <a href="#contributing"><b>Contributing</b></a> |

</div>

---

## About

Athanor is a fast, single-binary Rust engine for local LLM inference and serving, with runtime-emitted CUDA PTX kernels and a CPU fallback.

Athanor is built for speed with:

- Runtime CUDA PTX code generation targeting NVIDIA Ampere through Blackwell (`sm_80`, `sm_89`, `sm_90a`, `sm_120a`) with no `nvcc` build dependency
- Full CUDA Graph capture, Tensor Core MMA quantized GEMM and MoE kernels, and Programmatic Dependent Launch (`PDL`) on Hopper and Blackwell
- Runs GGUF (`Q4_0`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `F16`, `BF16`, `F32`) and Hugging Face Safetensors (`BF16`, with on-the-fly `FP8` and `NVFP4` load-time quantization), plus Int8 and BF16 KV caches
- Speculative decoding (`--draft` for standalone draft models and external DFlash2 heads), paged radix prefix caching, and exact vocabulary screening for greedy decode

Athanor is simple to run and deploy with:

- Single Rust binary with no Python runtime, dynamically loading `libcuda.so.1` on NVIDIA GPUs or running on x86_64 CPUs (`AVX2`+`FMA` / scalar)
- Support for dense Transformers, Mixture-of-Experts, and hybrid attention / state-space architectures, with direct Hugging Face resolution (`org/repo`, `:Q4_K_M`, or URLs) into the shared hub cache
- Native Jinja chat templates, interactive `athanor chat`, and built-in anti-looping (DRY-C, thinking-block loop breaking, and cycle stopping)
- OpenAI, Anthropic, WebSocket, and Prometheus (`/metrics`) serving with constrained JSON Schema output, multi-format tool-call streaming (`tool_choice`), opt-in API key auth and CORS, and live model switching

## Getting Started

Clone and build from source with Rust (1.85+):

```bash
git clone https://github.com/Honkware/Athanor
cd Athanor
cargo build --release
```

Run single-shot generation, interactive chat, or constrained JSON output from a local path or Hugging Face repo:

```bash
./target/release/athanor run Qwen/Qwen3-4B --prompt "Hello" --max-tokens 128

./target/release/athanor chat Qwen/Qwen3-4B --draft Qwen/Qwen3-0.6B

./target/release/athanor run /path/to/model \
  --prompt "Return status ok as JSON." \
  --schema '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}'
```

Start the OpenAI/Anthropic-compatible API server (`127.0.0.1:8080` by default):

```bash
./target/release/athanor serve Qwen/Qwen3-4B --host 127.0.0.1 --port 8080
```

You can also pull or manage cached checkpoints (`athanor pull <owner>/<repo>:Q4_K_M`, `athanor cache list`, `athanor cache rm`), inspect VRAM layout (`athanor tune /path/to/model`), probe local hardware (`athanor doctor`), or run local speed and parity checks (`athanor bench`, `athanor parity`).

## Contributing

Contributions and pull requests are welcome. Run the workspace tests and kernel checks before opening a PR:

```bash
cargo test --workspace
cargo test -p athanor-quant --test ptx_oracle
./target/release/athanor kernel-check
```

Licensed under the [Apache-2.0 License](Cargo.toml).
