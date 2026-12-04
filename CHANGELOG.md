# Changelog

## Veystrix 0.1.8

- **Cross-level prompt caching for Qwen 4 35B & Cyber-Tiel Coder 35B (`veystrix/server.py`, `veystrix/backends/cpp_engine.py`):**
  - Relocated Qwen 4's leading `Reasoning effort is set to {off|low|high|xhigh}.` sentence out of the system header into a post-system effort turn (matching `effort_slot`'s `late` layout) so all 4 reasoning levels share the exact same system prompt + tools KV/GDN prefix anchor.
  - Lowered `_system_prefix_boundary()` anchor floor from `512` to `128` tokens and added `tokenize_segment` fallback for `<|im_end|>` so compact system prompts and `Qwen4Tokenizer` always persist system anchors.
  - Guarded `CppEngineBackend.truncate()` against GDN/Mamba recurrent families (`qwen4`, `cybertiel-coder`, `flashnext`, `nemotron35-lightning`) so switching reasoning levels restores the bit-exact SSD system anchor instead of truncating KV over stale recurrent state.

## Veystrix 0.1.7

- **Qwen 4 35B & Cyber-Tiel Coder 35B C++ engine support (`cpp/engine/`, `veystrix/`):**
  - Added native C++20/MLX support for **Qwen 4 35B** (`qwen4`) and **Cyber-Tiel Coder 35B** (`cybertiel-coder`), including Qwen MTP speculative decoding (`qwen_mtp.{hpp,cpp}`) and `tiktoken` tokenizer support.
- **Accurate per-model reasoning levels across Pi, Hermes, and OpenCode (`veystrix/pi_extension.py`, `veystrix/harness_models.py`, `veystrix/model_router.py`, `veystrix/reasoning.py`, `veystrix/server.py`):**
  - Switched Pi provider `compat.thinkingFormat` from `"qwen"` to `"openai"` with exact per-model `thinkingLevelMap` (`off`/`low`/`high`/`xhigh` for `qwen4`; `off`/`low`/`medium`/`high`/`xhigh` for `cybertiel-coder` and `inkling2-mini`).
  - Added per-model `variants` to OpenCode config and family-aware `reasoning_efforts` to `/v1/models`.
  - Scoped router default-effort injection to direct TUI requests (`X-Veystrix-Client: direct`) so external harnesses omitting `reasoning_effort` (for `off`) are never overridden with the global default effort.
  - Updated `ModelService.complete()` to call `Qwen4Tokenizer.apply_chat_template(..., tokenize=True)` natively so Qwen 4 reasoning effort levels (`off`, `low`, `high`, `xhigh`) encode properly.

## Veystrix 0.1.6

- **Fix `/health` GIL starvation & 300% CPU hang (`veystrix/backends/cpp_engine.py`):**
  - Replaced repeated per-entry `parent.rglob("*")` walks inside `prefix_cache_diagnostics()` (called on every `GET /health`) with a deduplicated, bounded `os.scandir` walk cached for 30s behind a non-blocking lock. Prevents `/health` probes from piling up and starving the Python GIL as prefix-cache snapshots accumulate.

## Veystrix 0.1.5

- **Resilient worker readiness & health probe fix (`veystrix/model_process.py`, `veystrix/model_coordinator.py`, `veystrix/server.py`):**
  - Increased `/health` and `/veystrix/status` probe timeout from `2s` to `8s` and added 3-attempt retry while the worker OS process is still alive.
  - Raised retryable `ModelBusy` instead of permanent `LifecycleFault` ("loaded model is no longer verified; refusing to route") when a live resident worker is temporarily saturated by heavy prefill/generation.
  - Suppressed `BrokenPipeError` / `ConnectionResetError` tracebacks on client-aborted JSON responses in `_json()`.

## Veystrix 0.1.4

- **Inkling tool-call streaming leak fix (`veystrix/text.py`):**
  - Added `<|message_tool|>` (`INKLING_MESSAGE_TOOL`) and `<|content_invoke_tool_text|>` (`INKLING_TOOL_TEXT_OPEN`) to Inkling's tool-call markers so tool invocation headers and payloads never leak into visible `content`.
  - Aligned `InklingSegmentFilter` with `extract_inkling_parts` by resetting segment kind to `None` on `<|end_message|>`, `<|message_model|>`, and `<|content_model_end_sampling|>`, preventing tool-call recipient headers (e.g. `<|message_model|>bash<|content_invoke_tool_json|>`) from streaming into `delta.content`.

## Veystrix 0.1.3

- **Supervisor state-file race fix (`veystrix/tool/supervisor.py`):**
  - Replaced the fixed `supervisor.tmp` path in `_write_state` with `tempfile.mkstemp` so `veystrix start --background` and the detached `_watch` process never race on `os.chmod` / `os.replace`.

## Veystrix 0.1.2

- **Anti-repetition sampling defaults & token-level penalties (`veystrix/sampling.py`, `veystrix/server.py`, `cpp/engine/`):**
  - Enforced anti-repetition defaults (`temperature=0.65`, `top_p=0.9`, `top_k=20`, `presence_penalty=0.2`, `frequency_penalty=0.1`, `repetition_penalty=1.12`, `repetition_context_size=512`) across CLI (`veystrix start` / `veystrix run`), server schemas, and `/v1/chat/completions` requests when omitted.
  - Wired `repetition_penalty`, `presence_penalty`, and `frequency_penalty` over the recent 512-token window into both the Python and C++ samplers (including speculative verification fallback).
  - Registered `<|im_end|>`, `<|eot_id|>`, `</tool_call>`, and `tokenizer.eos_token_id` in stop-token criteria for clean turn and tool-call termination.

## Veystrix 0.1.1

- **GGUF support & zero-loss Metal repacking (`cpp/engine/src/generic/`, `veystrix/gguf.py`):**
  - Native GGUF v2/v3 loading for `inkling2_loop` checkpoints (`nokeepai/Inkling-2-Mini-Unbound-GGUF`, `AtomicChat/Inkling-2-Mini-Uncensored-GGUF`) with automatic DSpark (`mtp.safetensors`) sidecar detection and embedded BPE tokenizer extraction.
  - Direct zero-loss Metal GPU repacking for `Q4_K` -> `affine(4-bit, gs=32)`, `Q5_0` -> `affine(5-bit, gs=32)`, and `Q8_0` -> `affine(8-bit, gs=32)` enabling native `gather_qmm`, `gpu_gate`, and `spec_fetch` pipelining.
  - Added `scripts/convert_inkling_gguf_to_mlx.py` to convert `inkling2_loop` GGUF checkpoints into native MLX safetensors checkpoints on Metal GPU (~22s on Apple M4) for 10+ tok/s decode and 160+ tok/s prefill on 16 GB Macs.
- **16 GB memory budgeting & prompt caching reliability (`memory_budget.cpp`, `generic_model.cpp`, `cpp_engine.py`, `kv_snapshot_store.cpp`):**
  - Fixed `load_vxkv2_snapshot` raw-byte `mx::array` reconstruction so compressed SSD prompt-cache restores work reliably.
  - Prevented stale idle macOS swap from collapsing 16 GB dynamic core residency to 0–2 layers, capping cleanly at 10 core layers (~7.34 GiB resident) without 6 GB swap spikes.
  - Lowered prompt-cache system-anchor threshold (`128` tokens) and live RAM truncation threshold (`32` tokens) so short and long multi-turn chats reuse cached prefixes automatically.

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
