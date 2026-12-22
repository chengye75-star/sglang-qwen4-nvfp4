# SGLang Qwen4-35B-A3B-NVFP4 Low-VRAM Fork（RTX 5090 / 2×RTX 5060 Ti 16G）

这是 [sgl-project/sglang](https://github.com/sgl-project/sglang) **v1.0.1** 的一个面向消费级 SM120 显卡的 fork，目标是在 **2×RTX 5060 Ti 16GB（TP2）** 或 **单张 RTX 5090 32GB（TP1）** 上，把 `RadixArk/Qwen4-35B-A3B-NVFP4`（Qwen4Exp 架构）跑成：

- **320K（327,680 token）上下文**
- **NEXTN 投机解码（draft 为在线 NVFP4 MoE）**
- **HiCache L2 host 缓存（fp4_e4m3_block16 KV）**
- **视觉输入开启**
- 显存尽量留给 KV/运行时，不牺牲 decode 速度

> 开发和实测硬件是双 RTX 5060 Ti 16GB（开发机代号 G40，所以代码里部分符号/环境变量保留了 `g40` 字样）；
> 所有改动都走 SGLang/PyTorch/Triton 的通用路径，不依赖特定显卡数量。
> 5090 配置是同架构（SM120）的推荐配置，**尚未在 5090 上实测**，请按机器实际空闲显存微调 `--max-total-tokens` / `--context-length`。

上游 SGLang 的完整文档、安装说明和社区入口见 <https://github.com/sgl-project/sglang>；本 fork 的安装方式与原版一致（见下文）。

---

## 为什么做这个 fork

在原版 SGLang v1.0.1 上直接用 `Qwen4-35B-A3B-NVFP4`，在 16GB×2 上跑 256K + NEXTN + 视觉 + HiCache 会遇到一串互相叠加的问题：

1. **长上下文 OOM（最直接的痛点）**
   - QSA 稀疏注意力层在 `fp4_e4m3_block16` KV 下，prefill 会走 `pack_qsa_prefill_kv`：每个 chunk、每一层都把**整段前缀**反量化成 bf16 打包缓冲（约 **1 KiB/token**，262K 上下文约 268 MB），再由普通 sparse attention kernel 读取。
   - 视觉开启后 256K 池的显存余量本来只有几百 MiB，长 prompt prefill 把这 ~268 MB 挤进去就 OOM；缩小小 chunk 只会变慢，不能根治。
   - 同时 fp4 KV 的 HiCache host pool 在原版里不支持 TOKEN scale layout（`KVScaleLayout.TOKEN`），`qwen4_exp` 的 override 又显式禁用了 `enable_hierarchical_cache`。

2. **SM120 上的 draft / 视觉 / 预热水位问题**
   - NEXTN 草稿头 `nvfp4_online` 原版会走 SM100 专属的 online NVFP4 配置，在 SM120 上不能直接用；改成 `_ModelOptFp4OnlineConfig`（per-tensor activation scales、走 flashinfer_cutlass）后可用。
   - 视觉塔 bf16 约占 0.446 GB/rank；视觉开启还引入了 GPU 图像预处理和 VLM 缓存的额外显存占用。
   - 若干 Triton kernel（GDN chunk/conv、PLE varlen conv、QSA sparse kernel）首次运行才 device-load，在显存已接近满时会直接压垮进程；需要提前预热。
   - draft 的假 lm_head/embedding 分片在 KV 池 sizing 前没有释放，进一步吃掉本就不多的余量。
   - `--language-model-only` 架构白名单里没有 `Qwen4ExpForConditionalGeneration`。

---

## 这个 fork 改了什么

### 1. FP4 paged QSA prefill kernel（不打包、不用 1 KiB/token 临时缓冲）

- `python/sglang/srt/layers/attention/qsa/sparse_attn.py`
  - 扩展 `sparse_gqa_paged_prefill_triton` 与 `_sparse_gqa_chunk_prefill`：新增 `FP4` constexpr、`k_scales/v_scales` 指针与 scale stride。
  - kernel 内直接从 fp4 KV pool 读取 packed E2M1 nibble（`(slots, heads, head_dim/2)` uint8）和 E4M3 block-16 scale（`(slots, heads, head_dim/16)` uint8），在寄存器内反量化后做 attention。
  - 快速解码 `_dq_fp4_fast`：**每个 packed byte / scale 只 load 一次**，用无 `exp2` 的 `tl.where` 码表解低/高 nibble，再 `tl.join + reshape`（K 侧 `permute`）拼回偶/奇维度；避免逐元素 load 重复字节/scale 和逐元素 `exp2`（朴素版会慢 ~1.55×）。
- `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`
  - `_forward_extend` 的 fp4 分支改为直接走 paged kernel，不再 `pack_qsa_prefill_kv + sparse_gqa_fwd_interface_triton_ck`。
- 效果：**彻底去掉 context 级 bf16 打包缓冲**（300K 时可省 ~300 MB 瞬时峰值），长 prompt OOM 根因消失；代价只是 prefill 比打包路径慢约 **2–4%**，decode 不受影响。

### 2. fp4_e4m3_block16 KV 的 HiCache L2 host pool

- 新增 `python/sglang/srt/mem_cache/pool_host/mha_fp4_block16.py`
  - `MHATokenToKVPoolFP4Block16Host`：把 packed payload 以 `head_dim/2` 的几何交给原版 MHA host pool，K/V 的 TOKEN block-16 scale 另存两块 pinned host buffer，按页用 `transfer_embedding_ranges_direct` 搬运。
  - 支持 `page_first` / `page_first_direct` / `layer_first`；L3 存储 hook 明确拒绝。
  - 覆写 `get_size_per_token` / `get_mapping_lengths` / `get_hybrid_pool_buffer` / `destroy` 等，确保 host sizing 与内存注册正确。
- `python/sglang/srt/mem_cache/pool_host/mha.py`
  - `get_mha_host_pool_cls` 命中 `is_fp4_block16_token_scales(buffer_info)` 时返回新类。
- `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py`
  - 移除 `fp4_kv_unsupported_features` 里的 `cfg.enable_hierarchical_cache` 守卫，允许 fp4 KV + HiCache host 同开。
- **必须用 `--hicache-write-policy write_back`**：`write_through_selective` 只会备份被选中前缀，实测很多业务文档 host 命中率是 0；`write_back` 每次驱逐都回写，host hit 才生效。

### 3. 视觉塔 weight-only int4（group-16 + E4M3 block scale + 行级 fp32 global scale）

- 新增 `python/sglang/srt/layers/quantization/g40_vision_int4.py`
  - 对视觉塔所有 `LinearBase` 线性层做 weight-only int4：每 16 个权重一个 block scale，用 E4M3 存 block scale，每输出行再加一个 fp32 global scale；等效 **4.5 bit/weight**，与 int4 g32+fp16 scale 占用相同，但 SQNR 更高（在 Qwen4 视觉权重上实测约 **20.6 dB**，g32+fp16 约 19.3 dB）。
  - 前向只反量化权重成 bf16，再调用原 `F.linear`，不依赖新的 FP4 GEMM kernel，激活保持 bf16。
  - 在实测机器上约省 **0.31 GB/rank**；可用 `G40_VISION_INT4=0` 关闭（5090 32G 显存宽裕时也可以关闭，换取视觉塔全 bf16 精度）。
- `python/sglang/srt/models/qwen4_exp.py`
  - `precompile_kernels_after_loading` 中挂载视觉 int4 量化，并增加 `_g40_prewarm_triton_kernels()`：权重加载完、KV 池分配前，预热 GDN chunk/conv 与 PLE varlen conv 等 Triton kernel，避免首次请求时 device-load 抢显存导致 OOM。

### 4. SM120 上的 draft online NVFP4 与 NEXTN

- `python/sglang/srt/model_loader/weight_utils.py`
  - draft 模型（`is_draft_model=True`）的 `nvfp4_online` 统一路由到 `_ModelOptFp4OnlineConfig`（per-tensor activation scale，走 flashinfer_cutlass，SM120 可用），不再落到 SM100 专属 runner。
- `python/sglang/srt/speculative/eagle_worker_v2.py`
  - `_share_target_embed_and_head()` 改为无条件调用：在 scheduler 给 KV 池 sizing 之前就共享 target 的 embed/lm_head，提前释放 draft 自己的 dummy lm_head 分片。
- `python/sglang/srt/server_args.py`
  - `LANGUAGE_MODEL_ONLY_ARCHITECTURES` 加入 `Qwen4ExpForConditionalGeneration`，需要纯文本模式（省视觉塔显存换更长上下文）时可正常使用 `--language-model-only`。

### 5. 运行脚本与图像预处理

- 示例脚本：`examples/launch_2x5060ti16g.sh`、`examples/launch_5090.sh`
  - 视觉开启时使用 `--image-processor-backend pil`（关闭 GPU fast image processor），并设置 `SGLANG_VLM_CACHE_SIZE_MB=0`，降低运行时显存占用。
  - 保留 draft-extend CUDA graph（不要设置 `SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH=1`，否则 decode tg 会从 ~120 掉到 ~102 t/s）。
  - `max-running-requests 1`、`chunked-prefill-size 512`、`max-prefill-tokens 4096`、`max-mamba-cache-size 5`、`cuda-graph-max-bs-decode 1` 是针对 16GB 卡把显存留给 KV 的稳态参数组合。

---

## 实测结果（2×RTX 5060 Ti 16GB，TP2）

**测试环境**

| 项目 | 值 |
|---|---|
| GPU | 2 × NVIDIA GeForce RTX 5060 Ti 16GB（SM120） |
| CPU | AMD Ryzen 5 5600X（只用 6 个物理核：`OMP_NUM_THREADS=6`） |
| 内存 | 125 GB |
| 模型 | `RadixArk/Qwen4-35B-A3B-NVFP4`（Qwen4Exp 架构） |
| SGLang | 本 fork（基于 v1.0.1，commit `48602b700b00aab999a28a1925c8012bec4c604a`） |
| Python / PyTorch / CUDA | 3.12.14 / 2.15.0+cu132 / CUDA 13.2 |
| Triton / 驱动 | 3.9.0 / 610.57.04 |

**关键数据**

| 项目 | 结果 |
|---|---|
| 生产上下文配置 | **327,680 tokens（320K）**；`context-length` 与 `max-total-tokens` 同步改 |
| 长上下文实测 | 32.5 万 token 级请求（325,266 token）成功，needle 命中 `COBALT-7777`，耗时 72.1 s（约 4.5K tok/s prefill） |
| 320K 启动显存 | 启动后空闲 TP0 192 MiB / TP1 325 MiB；325K 请求期间最低 TP0 108 MiB；请求结束 TP0 88 MiB / TP1 221 MiB |
| 256K 空闲显存对比 | 旧 pack 路径：TP0 184 MiB / TP1 317 MiB；新 paged 路径：TP0 308 MiB / TP1 441 MiB（多出约 120–150 MiB/卡） |
| Prefill（唯一前缀冷启动，chunk=512） | 135.8K token：28.5–28.7 s（约 4.75K tok/s）；248.9K token：55.1 s（约 4.5K tok/s） |
| 与 pack 路径 prefill 对比 | pack 路径 135.8K 为 27.7 s、248.9K 为 54.2 s；paged 方案慢约 1.7–3.6%，但去掉 ~1 KB/token 临时缓冲 |
| Decode | 短输出约 **124 t/s**；150-token 基准 123–138 t/s；长上下文流式 300-token 基准 113 t/s（首次推理后） |
| HiCache host | host pool 7,891,392 tokens / 25.00 GB；驱逐回写后再次命中：约 5.84 s → 0.39 s |
| 视觉 | 视觉塔 int4 生效；256/1024 图颜色/形状/计数/数字识别正确；55,614 token 长文本 needle 命中 |
| 稳定性 | `systemd` 服务 `active`、`NRestarts=0`；325K 请求后无新增 `Scheduler hit an exception` |

> 长上下文 needle 测试使用每次随机前缀，避免 prefix cache 把 prefill 时间伪装成命中。

---

## 使用方式

### 1. 安装

按 SGLang v1.0.1 的方式准备环境（推荐独立 venv，CUDA 13.2 / PyTorch 2.15 与 Triton 3.9 组合已在 5060 Ti 上验证）：

```bash
git clone https://github.com/chengye75-star/sglang-qwen4-nvfp4.git
cd sglang-qwen4-nvfp4
# 如仓库默认分支不是功能分支，可切到：
# git checkout qwen4-nvfp4-32k
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e "python"
```

模型权重目录（示例里用 `MODEL_PATH` 指定）指向 `RadixArk/Qwen4-35B-A3B-NVFP4` 的本地快照即可。

### 2. 双 RTX 5060 Ti 16GB（TP2，320K）

```bash
export MODEL_PATH=/path/to/Qwen4-35B-A3B-NVFP4
export PORT=8080
# 可选：export API_KEY=sk-xxx
export SGLANG_VLM_CACHE_SIZE_MB=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=6   # 改成你的 CPU 物理核数
bash examples/launch_2x5060ti16g.sh
```

关键参数：`--tp-size 2`、`--context-length 327680`、`--max-total-tokens 327680`、`--kv-cache-dtype fp4_e4m3_block16`、`--qsa-indexer-dtype fp8_e4m3`、`--enable-hierarchical-cache --hicache-size 32 --hicache-write-policy write_back --hicache-io-backend direct --hicache-mem-layout page_first`、NEXTN 投机解码、`--image-processor-backend pil`。

如果显存更紧（或不想跑满 320K），改小 `--max-total-tokens` / `--context-length`（要保持一致，page size 64 对齐）；16GB×2 上建议从 256K~288K 起逐步加，观察日志里 `available_gpu_mem` 与空闲显存后调整。

### 3. 单张 RTX 5090 32GB（TP1）

```bash
export MODEL_PATH=/path/to/Qwen4-35B-A3B-NVFP4
export PORT=8080
export SGLANG_VLM_CACHE_SIZE_MB=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash examples/launch_5090.sh
```

- 5090 示例默认 `--tp-size 1`、`CONTEXT_LENGTH=262144`、`MAX_TOTAL_TOKENS=262144`（可用环境变量覆盖），其余特性（fp4 KV、HiCache host、NEXTN、视觉）保持一致。
- 5090 显存更大，可把 `CONTEXT_LENGTH` / `MAX_TOTAL_TOKENS` 逐步往上加；启动日志里 `available_gpu_mem` 与 `KV Cache is allocated ... #tokens:` 是判断能否继续加的直接依据。
- 5090 上如果更看重视觉塔精度，可以 `export G40_VISION_INT4=0` 关闭视觉 int4（会多占一点显存）。
- **5090 配置未在作者的 5060 Ti 机器上实测**，请以实际启动/长上下文测试结果为准。

### 4. 最小验证

```bash
curl -s http://127.0.0.1:8080/v1/models
# 再发一条长文本 needle 测试（建议唯一前缀，避免 prefix cache 干扰）
```

---

## 已知限制与注意事项

- **仅支持 HiCache L2（host memory）**：`MHATokenToKVPoolFP4Block16Host` 的 L3 存储接口（file/nixl/mooncake 等）未实现，会抛 `NotImplementedError`。
- **HiCache 写入策略**：必须 `write_back`；`write_through_selective` 在业务文档上实测 host 命中率为 0（不会回写没被选中的前缀）。
- **fp4 KV 精度**：`fp4_e4m3_block16` 相比 bf16/fp8 KV 有精度损失风险（原版启动日志也会警告）；本 fork 验证了 needle、视觉识别和常规对话，但不代表所有评测集无损。对精度极敏感可改回 fp8/bf16 并降低上下文长度。
- **视图形状/显存**：视觉开启需要 `--image-processor-backend pil` 且 `SGLANG_VLM_CACHE_SIZE_MB=0`，否则 16GB 卡余量不足；如果不需要视觉，使用 `--language-model-only`（已在 `server_args.py` 放行 Qwen4Exp）。
- **不要关闭 draft-extend CUDA graph**：`SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH=1` 会让 decode 从 ~120 掉到 ~102 t/s。
- **代码中的 `g40` 命名**：`g40_vision_int4.py`、`G40_VISION_INT4`、`_g40_prewarm_triton_kernels` 等来自开发机 G40，仅作标识，功能与卡数无关；`G40_VISION_INT4=0` 可关闭视觉 int4。
- **基于 v1.0.1**：改动触及 `qwen4_exp`、QSA sparse attention 和 HiCache host 的内部接口；上游后续版本重构这些模块时需要重新适配。
