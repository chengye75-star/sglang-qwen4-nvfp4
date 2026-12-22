# SGLang Qwen4-35B-A3B-NVFP4 Low-VRAM Fork (RTX 5090 / 2×RTX 5060 Ti 16G)

A fork of [sgl-project/sglang](https://github.com/sgl-project/sglang) **v1.0.1** focused on consumer SM120 GPUs. It runs `RadixArk/Qwen4-35B-A3B-NVFP4` (Qwen4Exp architecture) on **2×RTX 5060 Ti 16GB (TP2)** or a **single RTX 5090 32GB (TP1)** with:

- **320K context (327,680 tokens)**
- **NEXTN speculative decoding** with an online NVFP4 draft MoE
- **HiCache L2 host caching** for `fp4_e4m3_block16` KV cache
- **Vision input enabled**
- VRAM conserved for KV cache and runtime without sacrificing decode speed

> Development and benchmarks were done on 2×RTX 5060 Ti 16GB (development host codenamed G40, hence some `g40` identifiers and environment variables). All changes use generic SGLang/PyTorch/Triton paths and do not depend on a specific GPU count.
> The RTX 5090 configuration is the recommended setup for the same SM120 architecture, but **it has not been benchmarked on a 5090 by the author**. Tune `--max-total-tokens` / `--context-length` based on your actual free VRAM.

For SGLang documentation, installation options, and community links, see the upstream repository at <https://github.com/sgl-project/sglang>. Installation for this fork follows the upstream procedure (see below).

---

## Why this fork exists

Running `Qwen4-35B-A3B-NVFP4` on stock SGLang v1.0.1 with 256K context + NEXTN + vision + HiCache on 16GB×2 hits several compounding issues:

1. **Long-context OOM (the main blocker)**
   - With `fp4_e4m3_block16` KV cache, QSA sparse-attention prefill goes through `pack_qsa_prefill_kv`: for every chunk and every layer, the **entire prefix** is dequantized into a temporary bf16 packed buffer (~**1 KiB/token**, about 268 MB at 262K tokens), which the regular sparse-attention kernel then reads.
   - With vision enabled, a 256K pool has only a few hundred MiB of headroom. A long prompt's prefill needs that ~268 MB transient allocation and runs out of memory. Reducing the chunk size only makes prefill slower; it does not fix the root cause.
   - In addition, stock HiCache host pools do not support the TOKEN scale layout (`KVScaleLayout.TOKEN`) used by FP4 KV, and the `qwen4_exp` override explicitly disables `enable_hierarchical_cache`.

2. **Draft, vision, and warmup memory pressure on SM120**
   - The NEXTN draft head with `nvfp4_online` selects an SM100-only online NVFP4 configuration in stock code and cannot run directly on SM120. Routing it to `_ModelOptFp4OnlineConfig` (per-tensor activation scales, `flashinfer_cutlass`) makes it work.
   - The vision tower in bf16 takes about 0.446 GB/rank; enabling vision also introduces GPU image preprocessing and VLM cache memory overhead.
   - Several Triton kernels (GDN chunk/conv, PLE varlen conv, QSA sparse kernels) are device-loaded only on first use. When VRAM is nearly full, this post-startup load can crash the process, so they must be prewarmed.
   - The draft model's dummy lm_head/embedding shard is not released before the KV pool is sized, consuming additional scarce memory.
   - `Qwen4ExpForConditionalGeneration` is missing from the `--language-model-only` architecture allowlist.

---

## What changed in this fork

### 1. FP4 paged QSA prefill kernel (no packed copy, no 1 KiB/token scratch)

- `python/sglang/srt/layers/attention/qsa/sparse_attn.py`
  - Extends `sparse_gqa_paged_prefill_triton` and `_sparse_gqa_chunk_prefill` with an `FP4` constexpr, `k_scales`/`v_scales` pointers, and scale strides.
  - The kernel reads packed E2M1 nibbles (`(slots, heads, head_dim/2)` uint8) and E4M3 block-16 scales (`(slots, heads, head_dim/16)` uint8) directly from the FP4 KV pool and dequantizes them in registers before attention.
  - Fast decoder `_dq_fp4_fast`: each packed byte and scale is loaded **once**, nibbles are decoded low/high with a branchless `tl.where` table (no per-element `exp2`), and even/odd dimensions are interleaved back with `tl.join` + `tl.reshape` (`tl.permute` for K's orientation). A naive per-element implementation is ~1.55× slower.
- `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`
  - The fp4 branch of `_forward_extend` calls the paged kernel directly instead of `pack_qsa_prefill_kv + sparse_gqa_fwd_interface_triton_ck`.
- Result: the context-sized bf16 packing buffer is **completely eliminated** (~300 MB transient peak saved at 300K), removing the direct root cause of long-prompt OOM. Prefill is only about **2–4% slower** than the pack path; decode is unaffected.

### 2. HiCache L2 host pool for `fp4_e4m3_block16` KV

- New `python/sglang/srt/mem_cache/pool_host/mha_fp4_block16.py`
  - `MHATokenToKVPoolFP4Block16Host`: feeds the stock MHA host pool a packed payload geometry of `head_dim/2`, stores K/V TOKEN block-16 scales in two extra pinned host buffers, and transfers them per page with `transfer_embedding_ranges_direct`.
  - Supports `page_first` / `page_first_direct` / `layer_first`; L3 storage hooks explicitly raise `NotImplementedError`.
  - Overrides `get_size_per_token` / `get_mapping_lengths` / `get_hybrid_pool_buffer` / `destroy` etc. to keep host sizing and pinned-memory registration correct.
- `python/sglang/srt/mem_cache/pool_host/mha.py`
  - `get_mha_host_pool_cls` returns the new class when `is_fp4_block16_token_scales(buffer_info)` matches.
- `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py`
  - Removes `cfg.enable_hierarchical_cache` from `fp4_kv_unsupported_features`, allowing FP4 KV and HiCache host tiers together.
- **Use `--hicache-write-policy write_back`**: `write_through_selective` only backs up selected prefixes; in practice many real documents never get backed up and host hit rate stays at zero. `write_back` copies on every eviction and makes host hits effective.

### 3. Weight-only int4 vision tower (group-16 + E4M3 block scale + per-row fp32 global scale)

- New `python/sglang/srt/layers/quantization/g40_vision_int4.py`
  - Quantizes every `LinearBase` linear layer in the vision tower to weight-only int4: one block scale per 16 weights stored in E4M3, plus one fp32 global scale per output row. This is **4.5 bits/weight**, the same footprint as int4 g32 + fp16 scale, with higher SQNR (~**20.6 dB** vs ~19.3 dB for g32+fp16 on Qwen4 vision weights).
  - Forward dequantizes the weight to bf16 and calls the original `F.linear`; activations stay bf16 and no new FP4 GEMM kernel is required.
  - Saves about **0.31 GB/rank** on the test setup. Disable with `G40_VISION_INT4=0` (useful on a 32GB RTX 5090 if you prefer a full-bf16 vision tower).
- `python/sglang/srt/models/qwen4_exp.py`
  - Hooks vision int4 quantization into `precompile_kernels_after_loading`, and adds `_g40_prewarm_triton_kernels()` to prewarm GDN chunk/conv and PLE varlen conv Triton kernels after weight loading and before KV pool allocation, avoiding post-startup device-load OOM.

### 4. Draft online NVFP4 and NEXTN on SM120

- `python/sglang/srt/model_loader/weight_utils.py`
  - Routes `nvfp4_online` for draft models (`is_draft_model=True`) to `_ModelOptFp4OnlineConfig` (per-tensor activation scales, `flashinfer_cutlass`, SM120 compatible) instead of the SM100-only runner.
- `python/sglang/srt/speculative/eagle_worker_v2.py`
  - Calls `_share_target_embed_and_head()` unconditionally so the target's embed/lm_head are shared before the scheduler sizes the KV pool, freeing the draft's dummy lm_head shard earlier.
- `python/sglang/srt/server_args.py`
  - Adds `Qwen4ExpForConditionalGeneration` to `LANGUAGE_MODEL_ONLY_ARCHITECTURES`, allowing `--language-model-only` when you want to trade vision memory for longer context.

### 5. Launch scripts and image preprocessing

- Example scripts: `examples/launch_2x5060ti16g.sh`, `examples/launch_5090.sh`
  - With vision enabled, use `--image-processor-backend pil` (disables the GPU fast image processor) and set `SGLANG_VLM_CACHE_SIZE_MB=0` to reduce runtime VRAM use.
  - Keep the draft-extend CUDA graph enabled (do **not** set `SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH=1`; decode throughput drops from ~120 to ~102 t/s).
  - `max-running-requests 1`, `chunked-prefill-size 512`, `max-prefill-tokens 4096`, `max-mamba-cache-size 5`, and `cuda-graph-max-bs-decode 1` are a steady-state combination that leaves VRAM for KV on 16GB cards.

---

## Measured results (2×RTX 5060 Ti 16GB, TP2)

**Test environment**

| Item | Value |
|---|---|
| GPU | 2 × NVIDIA GeForce RTX 5060 Ti 16GB (SM120) |
| CPU | AMD Ryzen 5 5600X (6 physical cores, `OMP_NUM_THREADS=6`) |
| RAM | 125 GB |
| Model | `RadixArk/Qwen4-35B-A3B-NVFP4` (Qwen4Exp architecture) |
| SGLang | This fork (based on v1.0.1, commit `48602b700b00aab999a28a1925c8012bec4c604a`) |
| Python / PyTorch / CUDA | 3.12.14 / 2.15.0+cu132 / CUDA 13.2 |
| Triton / Driver | 3.9.0 / 610.57.04 |

**Key numbers**

| Item | Result |
|---|---|
| Production context | **327,680 tokens (320K)**; `context-length` and `max-total-tokens` set together |
| Long-context test | 325,266-token request succeeded, needle `COBALT-7777` found, 72.1 s (~4.5K tok/s prefill) |
| VRAM at 320K startup | Idle after startup: TP0 192 MiB / TP1 325 MiB; during the 325K request TP0 minimum 108 MiB; after request TP0 88 MiB / TP1 221 MiB |
| Idle VRAM comparison at 256K | Old pack path: TP0 184 MiB / TP1 317 MiB; new paged path: TP0 308 MiB / TP1 441 MiB (~120–150 MiB more per GPU) |
| Prefill (cold, unique prefix, chunk=512) | 135.8K tokens: 28.5–28.7 s (~4.75K tok/s); 248.9K tokens: 55.1 s (~4.5K tok/s) |
| Prefill vs pack path | Pack path: 27.7 s at 135.8K and 54.2 s at 248.9K; paged path is ~1.7–3.6% slower but removes the ~1 KB/token scratch buffer |
| Decode | Short output ~**124 t/s**; 150-token benchmark 123–138 t/s; long-context streaming 300-token benchmark 113 t/s (after first inference) |
| HiCache host | Host pool 7,891,392 tokens / 25.00 GB; eviction write-back followed by a host hit: ~5.84 s → 0.39 s |
| Vision | Vision int4 active; 256/1024-pixel image color/shape/count/digit checks passed; needle hit in a 55,614-token prompt |
| Stability | `systemd` service `active`, `NRestarts=0`; no new `Scheduler hit an exception` after the 325K request |

> Long-context needle tests use a fresh random prefix each time so prefix caching cannot disguise a hit as a real prefill.

---

## Usage

### 1. Install

Prepare an environment the same way as SGLang v1.0.1 (a dedicated venv is recommended; CUDA 13.2 / PyTorch 2.15 / Triton 3.9 is the combination verified on RTX 5060 Ti):

```bash
git clone https://github.com/chengye75-star/sglang-qwen4-nvfp4.git
cd sglang-qwen4-nvfp4
# If the default branch is not the feature branch:
# git checkout qwen4-nvfp4-32k
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e "python"
```

Point `MODEL_PATH` at a local snapshot of `RadixArk/Qwen4-35B-A3B-NVFP4`.

### 2. Dual RTX 5060 Ti 16GB (TP2, 320K)

```bash
export MODEL_PATH=/path/to/Qwen4-35B-A3B-NVFP4
export PORT=8080
# Optional: export API_KEY=sk-xxx
export SGLANG_VLM_CACHE_SIZE_MB=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=6   # set to your CPU's physical core count
bash examples/launch_2x5060ti16g.sh
```

Key flags: `--tp-size 2`, `--context-length 327680`, `--max-total-tokens 327680`, `--kv-cache-dtype fp4_e4m3_block16`, `--qsa-indexer-dtype fp8_e4m3`, `--enable-hierarchical-cache --hicache-size 32 --hicache-write-policy write_back --hicache-io-backend direct --hicache-mem-layout page_first`, NEXTN speculative decoding, `--image-processor-backend pil`.

If VRAM is tighter or you do not need the full 320K, lower `--max-total-tokens` / `--context-length` together (keep them equal and page-size 64 aligned). On 16GB×2, start around 256K–288K and raise gradually while watching `available_gpu_mem` and free VRAM in the logs.

### 3. Single RTX 5090 32GB (TP1)

```bash
export MODEL_PATH=/path/to/Qwen4-35B-A3B-NVFP4
export PORT=8080
export SGLANG_VLM_CACHE_SIZE_MB=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash examples/launch_5090.sh
```

- The 5090 example defaults to `--tp-size 1`, `CONTEXT_LENGTH=262144`, and `MAX_TOTAL_TOKENS=262144` (override via environment variables). All other features (FP4 KV, HiCache host, NEXTN, vision) stay enabled.
- A 5090 has more VRAM, so raise `CONTEXT_LENGTH` / `MAX_TOTAL_TOKENS` gradually. The `available_gpu_mem` line and `KV Cache is allocated ... #tokens:` in the startup log are the direct signals for how much more fits.
- On a 5090 you can `export G40_VISION_INT4=0` to keep the vision tower in bf16 for higher precision (uses more VRAM).
- **The 5090 configuration has not been benchmarked on the author's RTX 5060 Ti machine**; validate startup and long-context behavior on your own card.

### 4. Minimal verification

```bash
curl -s http://127.0.0.1:8080/v1/models
# Then send a long-context needle request (use a unique prefix to avoid prefix caching)
```

---

## Limitations and notes

- **HiCache L2 (host memory) only**: L3 storage hooks (`file`/`nixl`/`mooncake`, etc.) in `MHATokenToKVPoolFP4Block16Host` are not implemented and raise `NotImplementedError`.
- **HiCache write policy**: `write_back` is required. `write_through_selective` never backed up real business documents in testing and produced zero host hits.
- **FP4 KV precision**: `fp4_e4m3_block16` can lose accuracy compared with bf16/fp8 KV (stock SGLang also logs a warning at startup). This fork was validated with needle tests, vision recognition, and normal chat, but that is not a full evaluation suite. For accuracy-critical workloads, use fp8/bf16 KV with a lower context length.
- **Vision memory requirements**: enabling vision requires `--image-processor-backend pil` and `SGLANG_VLM_CACHE_SIZE_MB=0`; otherwise 16GB cards run out of headroom. If vision is not needed, `--language-model-only` is allowed for Qwen4Exp by this fork.
- **Do not disable the draft-extend CUDA graph**: setting `SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH=1` drops decode from ~120 to ~102 t/s.
- **`g40` naming in code**: `g40_vision_int4.py`, `G40_VISION_INT4`, and `_g40_prewarm_triton_kernels` refer to the development host G40; they are labels only and are GPU-count agnostic. `G40_VISION_INT4=0` disables vision int4.
- **Based on v1.0.1**: changes touch internal interfaces of `qwen4_exp`, QSA sparse attention, and HiCache host pools; newer upstream versions may require adaptation if those modules are refactored.
