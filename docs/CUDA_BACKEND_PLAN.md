# Veystrix Generic Linux CUDA Backend — Implementation Plan

## 1. Objective & Scope

Add a **second, MLX-free, recipe-driven C++20/CUDA backend** (`libveystrix_cuda`) to `Veystrix-Engine` for **Linux (Tier 1)** and **Windows via WSL2 (Tier 2)** while leaving the existing macOS/Metal/MLX engine (`libveystrix_c.dylib`) completely untouched and bit-exact.

### Hard Scope Decisions
- **OS target:** Native Linux (`x86_64`, Ubuntu 24.04+, glibc >= 2.35) + WSL2. No native Windows / MSVC / WDDM port.
- **Memory model:** **RAM + GPU only** (resident VRAM on 24 GB+ GPUs; hybrid Host RAM + VRAM co-execution on 8–16 GB GPUs). **No SSD/NVMe expert streaming.**
- **Generic, not single-model:** Drive execution from the existing JSON recipe emitted by `veystrix models inspect --emit-recipe` (`veystrix/recipe.py`), supporting `inkling2_loop` (Inkling 2 Mini) first and remaining open to `linear.gdn`, `attn.gated_gqa`, `moe.softmax_topk`, `mlp.swiglu`, and future MoE/hybrid models.
- **Preserved Veystrix differentiators:**
  1. Single recipe-driven binary (no per-model engine forks).
  2. Sparse-paged 1M context with asymmetric precision (`k4v2`, `k3v2`, `int2`, `sparse-paged-k4v2`, `sparse-paged-k2v2`) from `cpp/engine/src/generic/kv_store.hpp`.
  3. `VXKV2` 256-token SHA-256 CAS byte-plane KV snapshots (`cpp/engine/src/generic/kv_snapshot_store.{hpp,cpp}`) ported from Apple `libcompression` to `liblz4` on Linux.
  4. Lossless `temperature > 0` DSpark / MTP speculative drafting (`cpp/engine/src/generic/inkling_dspark.{hpp,cpp}`).

### Verified Development Hardware & Budget
- **Kaggle (`GPU T4 x2`, 45 hrs/wk quota):** 2x NVIDIA Tesla T4 (`15,360 MiB` each, Turing `sm_75`, PCIe, no NVLink, no native BF16 Tensor Cores), Driver `580.178.04`, CUDA `13.0` (`V13.0.88`), Ubuntu 24.04, `g++ 13.3.0`, `CMake 3.31.10`, CPU SIMD `avx2 + avx512f`, 29 GB RAM, `/tmp` overlay scratch (large) + `/kaggle/working` (20 GB persistent).
- **Google Colab (200 Compute Units):** Primary CUDA verification target is **L4** (`24 GB VRAM`, Ada `sm_89`, native BF16/FP8, 12 CPU cores, 52 GiB RAM, ~1.5–1.94 CU/hr = ~103–133 hrs). Use A100 40 GB (~5.3–5.4 CU/hr) sparingly for final HBM throughput checks only.
- **Hard invariants:** Zero macOS/MLX regressions; keep repo under 1,000 files; no benchmarks/sweeps without explicit approval.

---

## 2. Architecture ("Best of All Worlds")

Combines proven consumer RAM+GPU MoE techniques into `Veystrix-Engine`'s existing recipe architecture:

1. **Kernel Foundation (`ggml` MIT + narrow custom `.cu`):**
   - Vendor a pinned MIT `ggml` submodule/subtree (CPU `avx2`/`avx512f` + `ggml-cuda` / cuBLASLt) for standard quantized GEMV/GEMM and fast CPU cold-expert execution.
   - Keep custom CUDA C++ kernels small and surgical (~6–8 `.cu` files) for ops `ggml` does not cover natively:
     - `rel_sink_k` (Inkling relative-position bias + zero-value sink attention, mirroring `generic/kv_store.cpp`).
     - Asymmetric `k4v2` / `k3v2` / `int2` quantized paged KV write & attention kernels.
     - 4-tap `dynamic_short_conv` and `apply_loop_msg_qkv_shared` (Inkling looped residual gates).
     - Fused RoPE / MRoPE (optional fallback to standard CUDA math; note 0-ULP vs Metal is not expected across vendors).
     - GDN delta-rule and Mamba-2 step kernels (Phase 4+ for non-Inkling generic recipes).
2. **Unified Dynamic VRAM Slab:**
   - Allocate one managed VRAM budget partitioned dynamically across:
     - **Resident Core:** Embeddings, norms, routers, attention projections, shared experts, output head, and DSpark/MTP drafter.
     - **Elastic Paged KV Pool:** Starts small (256-token pages, growing on demand) using asymmetric quantized KV (`k4v2`/`k3v2`/`int2`), maximizing VRAM left for experts.
     - **Adaptive Hot-Expert VRAM Cache:** Fills all remaining VRAM using S3-FIFO / EMA locality tracking. Reclaims temporary prefill scratchpad VRAM immediately after prefill finishes and yields slots back to the KV pool as context grows.
3. **Hybrid CPU + GPU MoE Co-Execution & Per-Layer CUDA Graphs:**
   - **All routed experts reside in Host RAM** (loaded once from safetensors/GGUF via `st_index.cpp`, no SSD paging).
   - **Decode:** Cached experts execute on GPU while an `avx2`/`avx512f` CPU worker pool computes cache-miss experts **in place** in RAM concurrently.
   - **Per-Layer CUDA Graphs + Doorbell Overlap:** Capture one CUDA graph per layer using fixed-address device scratch buffers. A lightweight host-device doorbell signals the CPU expert pool for layer `N` while the GPU finishes layer `N-1`.
   - **Chunked Prefill:** Stream layer experts over PCIe into VRAM overlapped with the current layer's GEMM compute.
   - **Multi-GPU Layer Split (for Kaggle `2x T4` and dual-GPU rigs):** Partition contiguous layer ranges across `cuda:0` and `cuda:1` so only the hidden state crosses PCIe once per split boundary.
4. **WSL2 Auto-Guard:**
   - Detect WSL2 at startup (`/proc/sys/fs/binfmt_misc/WSLInterop`).
   - Under WSL2: **never** rely on `cudaMallocManaged` (which silently falls back to PCIe-bound host access on WDDM/WSL2), cap pinned host memory (`cudaHostAlloc`) to `<= 1 GiB`, fall back to `cudaHostRegister`/unpinned staging for bulk expert copies, and keep KV resident in VRAM.

---

## 3. Codebase Seam & File Layout

Keep all macOS/MLX files untouched. Introduce a clean Linux/CUDA directory alongside `cpp/engine/src/generic/`:

```text
cpp/engine/
├── CMakeLists.txt                     # Add option(VEYSTRIX_BACKEND "mlx|cuda" ...)
├── src/
│   ├── generic/                       # Existing macOS/MLX generic runtime (unchanged)
│   │   ├── json_lite.{hpp,cpp}        # REUSE directly (pure C++20, zero MLX)
│   │   ├── st_index.{hpp,cpp}         # REUSE (guard any macOS-only fcntl hints)
│   │   ├── sha256.hpp                 # REUSE directly
│   │   └── kv_snapshot_store.{hpp,cpp}# Port #ifdef __APPLE__ compression -> liblz4 on Linux
│   └── cuda/                          # NEW: MLX-free generic CUDA backend
│       ├── backend_ops.hpp            # Coarse-grained C++20 backend interface
│       ├── cuda_context.{hpp,cpp}     # Device init, arch detect (sm_75..sm_120), WSL2 guard
│       ├── vram_slab.{hpp,cpp}        # Unified VRAM pool (core + elastic KV + hot experts + prefill reclaim)
│       ├── weight_loader.{hpp,cpp}    # Loads safetensors (oQ4e/BF16/FP16) & GGUF into RAM/VRAM
│       ├── expert_cache.{hpp,cpp}     # Host-RAM expert store + VRAM S3-FIFO/EMA cache + CPU AVX2/512 pool
│       ├── kv_store_cuda.{hpp,cpp}    # 256-tok paged KV, sparse-paged min/max index, k4v2/k3v2/int2
│       ├── layer_graph.{hpp,cpp}      # Fixed-buffer per-layer CUDA graph capture + host doorbell
│       ├── generic_model_cuda.{hpp,cpp}# Recipe interpreter matching generic_model.hpp semantics
│       ├── dspark_cuda.{hpp,cpp}      # Lossless temperature > 0 speculative drafter + verify window
│       ├── cuda_runtime_capi.cpp      # Exports same narrow C ABI (capi/veystrix_c.h) as libveystrix_c.so
│       └── kernels/
│           ├── norm_rope.cu           # RMSNorm (+1 shift), fused RoPE/MRoPE
│           ├── quant_gemv.cu          # oQ4e / affine 4-bit GEMV + cuBLASLt wrapper
│           ├── kv_attn_sparse.cu      # Paged attention, rel_sink_k, asymmetric k4v2/k3v2/int2
│           ├── inkling_ops.cu         # 4-tap dynamic_short_conv, apply_loop_msg_qkv_shared
│           └── moe_dispatch.cu        # Top-k softmax router, gather/scatter, CPU+GPU result combine
```

### Existing macOS-Only Sites to Guard When Sharing Utility Files
- `cpp/engine/CMakeLists.txt`: Gate `CMAKE_OSX_DEPLOYMENT_TARGET`, `find_package(MLX)`, `metal_cpp` include on `gpu_gate.cpp`, `-Wl,-exported_symbols_list`, and `compression` library behind `if(APPLE)` / `if(VEYSTRIX_BACKEND STREQUAL "mlx")`.
- `cpp/engine/src/generic/kv_snapshot_store.cpp`: Already uses `#ifdef __APPLE__` for `<compression.h>`. Add `#else` branch using `liblz4` (`LZ4_compress_default` / `LZ4_decompress_safe`) with a versioned/codec tag in the `VXKV2` header so Linux snapshots round-trip cleanly.
- `cpp/engine/src/cpp_profile.hpp`: Already `#if defined(__APPLE__)`-guarded; verify Linux `clock_gettime` / `/proc/self/status` RSS fallback compiles cleanly under `g++ 13.3`.
- `veystrix/backends/cpp_engine.py`: Load `libveystrix_c.so` on Linux (`sys.platform == "linux"`) in addition to `libveystrix_c.dylib` on macOS, using the identical C ABI (`capi/veystrix_c.h`).

---

## 4. Phased Implementation Roadmap

### Phase 1 — Linux CMake Build, Shared Utilities & CPU Reference (Mac + Kaggle CPU/T4, ~0 Colab CUs)
**Goal:** Configure and compile a clean Linux C++20 library + unit tests with zero MLX dependency.
1. Add `VEYSTRIX_BACKEND` (`mlx` default on macOS, `cuda` default on Linux) to `cpp/engine/CMakeLists.txt` and create `cpp/engine/cmake/cuda_backend.cmake`.
2. Make `json_lite`, `st_index`, `sha256`, and `kv_snapshot_store` (with `liblz4` Linux codec) compile and pass `test_kv_snapshot_store` on Linux (`g++ 13.3`, CMake `3.31`, no MLX headers).
3. Define `src/cuda/backend_ops.hpp` with coarse-grained block-level ops (`rms_norm`, `qlinear`, `paged_attn`, `rel_sink_attn`, `short_conv4`, `loop_msg_qkv`, `moe_hybrid_forward`, `sample`).
4. Implement `cuda_context.{hpp,cpp}` (device enumeration, `sm_75` vs `sm_80+` BF16 capability detection, automatic FP16 fallback on `sm_75` T4 where native BF16 Tensor Cores are absent, and WSL2 detection).
5. **Gate:** `ctest` passes `kv_snapshot_store`, `st_index`, `cuda_context`, and synthetic `BackendOps` unit tests on Kaggle `2x T4`.

### Phase 2 — Resident CUDA Bring-Up for Inkling 2 Mini (Colab L4 24 GB `sm_89`, ~25–35 CUs)
**Goal:** Run Inkling 2 Mini (`inkling2_loop`) end-to-end 100% resident in L4's 24 GB VRAM and verify numerical parity against macOS.
1. Implement `weight_loader.{hpp,cpp}` to load Veystrix's existing safetensors (`oQ4e` affine 4-bit + BF16/FP16) directly into VRAM (plus optional GGUF reader via pinned `ggml` for broader model support).
2. Implement core kernels: `norm_rope.cu`, `quant_gemv.cu` (4-bit affine dequant GEMV for decode + cuBLASLt BF16/FP16 GEMM for prefill), `inkling_ops.cu` (4-tap `dynamic_short_conv`, `apply_loop_msg_qkv_shared`), and `kv_attn_sparse.cu` (BF16 + `rel_sink_k` first).
3. Wire `generic_model_cuda.{hpp,cpp}` to interpret the `inkling2_loop` recipe (24 layers, looped core passes, attention residual bank) and export via `cuda_runtime_capi.cpp` (`libveystrix_c.so`).
4. Wire `veystrix/backends/cpp_engine.py` on Linux to load `libveystrix_c.so` and run `veystrix` CLI/server on loopback `127.0.0.1:8080`.
5. **Gate:** End-to-end greedy decode of Inkling 2 Mini on Colab L4 matches macOS reference logits within BF16 tolerance (note: cross-vendor Metal vs. CUDA will not be 0-ULP bit-identical; record separate CUDA golden digests per `sm`).

### Phase 3 — RAM + GPU Hybrid MoE, Dynamic VRAM Slab & Asymmetric KV (Kaggle `2x T4` + Colab L4, ~30–40 CUs)
**Goal:** Run Inkling 2 Mini and larger MoEs on 8–16 GB GPUs with Host RAM holding all experts, plus 2x T4 layer-split.
1. Implement `vram_slab.{hpp,cpp}`: unified VRAM allocator with prefill-workspace reclamation and dynamic KV <-> hot-expert slot handoff.
2. Implement `expert_cache.{hpp,cpp}`:
   - Load all routed experts into Host RAM (respecting WSL2 `<= 1 GiB` pinned cap).
   - Maintain adaptive VRAM hot-expert cache (S3-FIFO / EMA) in remaining VRAM.
   - Add `avx2`/`avx512f` CPU worker thread pool (via pinned `ggml` CPU kernels or custom AVX2/AVX-512 4-bit dot kernels) to compute cache-miss experts in place in RAM concurrently with GPU cached experts.
   - Add chunked-prefill async PCIe expert streaming (`cudaMemcpyAsync` double-buffered on a dedicated H2D stream).
3. Complete `kv_store_cuda.{hpp,cpp}` with `k4v2`, `k3v2`, `int2`, and 1M `sparse-paged` Quest-style min/max page selection, plus `dspark_cuda.{hpp,cpp}` lossless speculative drafting.
4. Add multi-GPU contiguous layer-split (`--gpu-split` / auto-split) so Kaggle's `2x T4` can span 30 GiB VRAM across `cuda:0` and `cuda:1`.
5. **Gate:** Pass VRAM-capped tests (simulating 8 GB and 12 GB VRAM on L4 + native 15 GB single-T4 RAM+GPU hybrid + 2x T4 layer-split on Kaggle) with zero OOMs and verified `VXKV2` snapshot save/restore.

### Phase 4 — Per-Layer CUDA Graphs, Doorbell Overlap & Release Packaging (Colab L4, ~20–30 CUs)
**Goal:** Eliminate host launch overhead and package a clean Linux CUDA 12/13 release.
1. Implement `layer_graph.{hpp,cpp}`: fixed-address device scratch buffers, per-layer `cudaStreamBeginCapture` / `cudaGraphInstantiate`, and host-device doorbell synchronization overlapping layer `N` CPU cold experts with layer `N-1` GPU execution.
2. Compile fatbin/PTX targeting `sm_75;sm_80;sm_86;sm_89;sm_90;sm_120` (CUDA 12 + CUDA 13 builds) with PTX forward-compatibility.
3. Add Linux install/packaging support (`install.sh` Linux path, `pyproject.toml` optional Linux extras without forcing `mlx` on Linux).
4. **Gate:** Verify CUDA graph decode matches eager CUDA decode bit-for-bit on L4 and T4; tag experimental Linux CUDA preview and solicit community validation on RTX 30xx (`sm_86`), 40xx (`sm_89`), 50xx (`sm_120`), and WSL2.

---

## 5. Development Workflow (Zero-Waste Quota Hygiene)

- **Source of truth:** Edit on macOS (`/Users/vincent/Documents/Veystrix-Projects/Veystrix-Engine`) on branch `cuda-backend`; push commits to GitHub and `git pull` on Kaggle/Colab.
- **Kaggle (`2x T4`, 45 hrs/wk):** Use for Phase 1 builds, C++ unit tests, AVX-512 CPU expert kernel testing, 15 GB VRAM-tight RAM offload, and 2-GPU layer-split. Clone and build in `/tmp/work` (large scratch); persist only `ccache` (`export CCACHE_DIR=/kaggle/working/.ccache`) in `/kaggle/working`. Power off immediately when idle.
- **Colab (`L4 24 GB`, 200 CUs):** Reserve strictly for native BF16 (`sm_89`) parity, resident Inkling 2 Mini bring-up, CUDA Graph capture, and profiling. Mount Google Drive for `ccache` + checkpoint caching so VM resets never re-download weights or rebuild from scratch.
- **Precision policy on T4 (`sm_75`):** Because T4 lacks native BF16 Tensor Cores, keep FP32 accumulation in custom kernels and allow FP16 matmul path on `sm_75` while running native BF16 on `sm_80+` (L4/RTX 30xx/40xx/50xx).
