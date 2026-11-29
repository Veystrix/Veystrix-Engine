# Changelog

## Veystrix 0.2.0

Linux NVIDIA CUDA backend (`sm_75..sm_120`) and one-command terminal OpenAI/Anthropic endpoint for coding agents:

- **Native C++20 + CUDA inference backend (`cpp/engine/src/cuda/`):**
  - Supports Turing (`sm_75`, FP16) through Blackwell (`sm_120`, BF16/FP16), single-GPU and multi-GPU Pipeline Parallelism (`PP=2`) & Expert Parallelism (`EP=2`).
  - Zero-sync GPU-side fused MoE decode via device-resident pointer tables (`ResidentExpertPtrs`), vectorized NVFP4 (`__hfma2`) / Q4 / Q8 GEMV & dequant, cached `cublasLt` matmul plans, and 256-thread GPU argmax / top-1 probability kernels.
  - Turing+ FP16 WMMA Tensor Core FlashAttention-2 prefill (`16×16×16` tiles), 8-warp FlashDecoding for long contexts, 32-thread warp-per-token MoE routing, and 2D-parallel `short_conv4` / `dynamic_short_conv4` prefill kernels.
  - Two-pass layer-by-layer MoE VRAM streaming with automatic host-RAM release (`~1.2 GiB` peak host RAM vs 14.4 GiB) and `VramSlab` KV-headroom budgeting.
  - Verified on Kaggle 2× Tesla T4 (`sm_75`, 70W): **847.9 tok/s** end-to-end prefill (1,150 tok/s C++), **30.5 tok/s** decode, **100% pass** on multi-turn APPEND & 2,767-token Needle-in-a-Haystack with `cpu_misses=0`.
- **One-command Linux NVIDIA terminal installer & coding-agent endpoint (`install.sh`, `veystrix start`):**
  - `curl -fsSL https://raw.githubusercontent.com/Veystrix/Veystrix-Engine/main/install.sh | bash` auto-detects NVIDIA GPU compute capability (`sm_XX`), builds `libveystrix_c.so`, sets up `~/.veystrix/venv`, and installs `veystrix` into `~/.local/bin`.
  - Native Linux `/proc/meminfo` memory accounting (zero macOS `sysctl` warnings) and automatic `libveystrix_c.so` discovery for `veystrix start` (OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`) and `veystrix run <harness>`.

## Veystrix 0.1.0

Initial public release of Veystrix for Apple Silicon Macs (`arm64`, macOS 14+):

- **Generic recipe-driven C++20 + MLX Metal inference engine (`cpp/engine/`):**
  - Recipe-driven execution supporting **Inkling 2 Mini** (`Inkling-2-Mini-oQ4e-mtp`) in native 4-bit precision with zero quality loss, 48-visit looped MoE graph, 0.29 GiB native DSpark speculative drafter, and day-1 extensibility for future architectures.
  - Stage-major looped-graph prefill (150+ tok/s on 16 GB M4 Air; up to 1,900+ tok/s on M-Max/Ultra) with dynamic core residency and strict 5 GiB swap ceiling enforcement.
- **VXKV2 compressed KV-cache disk storage (`kv_snapshot_store.{hpp,cpp}`, `kv_store.cpp`, `veystrix/kv_policy.py`):**
  - Bit-exact 256-token page-level SHA-256 content-addressed storage (CAS) deduplicating shared pages across sessions, turns, and branches with automatic garbage collection.
  - Byte-plane and bit-plane shuffling with Apple `libcompression` (LZFSE / LZ4) and 4-thread parallel zero-temp-file restore (`< 35 ms` cached prompt TTFT).
  - Extreme low-bit and asymmetric KV modes (`k4v2`, `k3v2`, `int2`, `sparse-paged-k4v2`, `sparse-paged-k2v2`) alongside 1M-token Quest `sparse-paged` KV cache.
- **Curated terminal coding agent & harness integrations (`veystrix/tool/`):**
  - Built-in terminal TUI (`veystrix`), auto-launching wrappers for `opencode`, `pi`, and `hermes` (`veystrix run <harness>`), and local OpenAI/Anthropic loopback APIs.
  - SSD prompt-cache storage manager (`veystrix storage`, `veystrix storage claim`, `veystrix storage clear`) with CAS-aware accounting and LRU eviction.
