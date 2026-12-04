# 分析方法与复现笔记

本文记录 `/workspace/LLM-Analysis` 里每个数字**是怎么来的**，以及如何把它升级成实测。

---

## 1. 数据采集链

### 1.1 Checkpoint 普查（`Checkpoint Exact`）

远端脚本 `/home/zzzzwwjj/dsv41_weights2.py`：读 `model.safetensors.index.json`，再逐个分片读
safetensors header（8 字节长度 + JSON），按前缀归族求和。输出落到 `raw/dsv41_weights.json`。

得到的关键事实：

| 事实 | 证据 |
|---|---|
| 总量 475.241 GiB / 96,085 tensors / 48 分片 | index + header 求和 |
| routed expert 是 **FP4** | `w1.weight` 为 `I8 [2304, 2560]`（= 逻辑 `[2304, 5120]` 的打包），`w1.scale` 为 `F8_E8M0 [2304, 160]` ⇒ K 方向 block=32 |
| attention / shared 是 **FP8 E4M3** | `wq_a.weight F8_E4M3 [1280, 5120]` + `scale [40, 160]` ⇒ 32×32 block |
| Engram 表 2 层各 384M×256 | `[384006168, 256]` + `[384016682, 256]`，FP8 + E8M0 scale[·,8] |

> 为什么必须看 header 而不是只看 config：`config.quantization_config.expert_dtype = "fp4"`，
> 但 tensor 的 `dtype` 写的是 `I8`。只有把 `shape` 和 `weight_block_size` 对起来，才能确认
> 这不是 int8 量化，而是 2 个 fp4 打包进 1 字节。

### 1.2 算子链（读源码，不是猜）

- `vllm/vllm/models/deepseek_v41/`：`attention.py`、`compressor.py`、`sparse_mla.py`、`quant_config.py`。
- `vllm-ascend/vllm_ascend/models/deepseek_v41/`：`model.py`(2044 行)、`cache_config.py`、`indexer.py`、`dspark.py`。
- 层角色由 `build_layer_plan()` 从 `compress_ratios` + `kv_source_layer_ids` + `index_source_layer_ids` 推出：
  `[0,0] + [2]×18 + [1]×20`，KV 源层 `[2,8,14,20]`，index 源层 `[2,8,14,20,24,28,32,36]`。

### 1.3 KV 页几何（`Checkpoint Exact`）

`cache_config.py` 里三处关键换算（A5 打包缓存）：

```text
MLA 主缓存:  head_size = 512/2 + (512/16)*2      = 320 B   (FP4 值 + bf16 scale/16)
index K:     head_size = 128/2 + 4               =  68 B   (FP4 值 + uint8 scale/32)
SWA:         head_size = 512 + (512/32)*2        = 544 B   (FP8 值 + bf16 scale/32)
```

`make_mla_cache_spec` 用 `tokens_per_state=compress_ratio` 让 `storage_block_size = 128/ratio`，
所以 ratio=2 的源层每逻辑 token 只占 160 B，ratio=1 的占 320 B。

### 1.4 运行时锚点（`Runtime Captured`）

从 `npu-memtest/logs/run_1tb_cold/server.log`（1 TiB 冷 cache 那次拉起）：

```text
Model loading took 45.26 GiB memory and 648.849175 seconds
Available KV cache memory: 32.13 GiB
NPU KV cache size: 2,663,784 tokens, Maximum concurrency for 32,768 tokens per request: 81.29x
```

→ **12,951 B/token**。这个数同时被 site 的 `kvModel()` 复现：
`floor(32.13 GiB / 1,657,728 B) = 20,811 block × 128 token = 2,663,808 token`（与日志差 24 token，
即 0.0009%，差异来自各 rank 的 block 数抖动：日志中 8 个 rank 在 2,662,748–2,663,820 之间）。

### 1.5 硬件微基准（`Runtime Captured`）

`/home/zzzzwwjj/dsv41_hwbench.py`，在 `npu:0` 上跑：

| 项 | 实测 | 方法 |
|---|---|---|
| HBM copy | 3,273.6 GB/s | 1 GiB `b.copy_(a)`，记 2× 流量 |
| HBM triad | 4,948.4 GB/s | `torch.add(a,1,out=b)`，记 3× 流量 |
| Cube BF16 | 430.3 TFLOPS | 8192³ matmul（4096³ 也有 416.6） |
| Cube FP16 | 429.0 TFLOPS | 同上 |
| Vector FP32 | 0.404 TOPS | 1<<26 元素 `mul` —— **这实际是 HBM 受限值，不是 Vector 峰值** |

FP8 / FP4 / INT8 matmul 在本栈上不可用（`torch.npu.npu_quant_matmul` 不存在，
`aclnnMatmul` 对 int8 直接报 161002），所以 Roofline 统一按 BF16 430 TFLOPS 计。

---

## 2. 模型里的公式

```text
每 rank 权重 = Attn(40 层)/TP + Experts·ceil(E/EP)/E + Shared/TP + Router/TP
             + Embed/TP + Head/TP + MTP·ceil(128/EP)/128 + Vision + Engram(若未 offload)

KV 容量    = floor( max(0, HBM·util − weights − reserve) / pagePerBlock ) × 128
pagePerBlock = Σ_{4 个 KV 源层元组} max(kv + index + folded, state_ring, swa_page)

Decode 单步 = Σ_operator max( compute/Peak_cube·η_c , bytes/BW·η_m ) + launches·8µs
TPOT       = ITL / 接受 token 数
D_QPS      = DP·batch / ((O−1)·TPOT)        O=1 时为 null
```

`η_c = 0.72`、`η_m = 0.82` 是保守的调度折扣；`video`/`Vector` 算子按 25 TOPS 估。

---

## 3. 校验

```bash
node skill/llm-analysis-site/scripts/build_and_verify.cjs .
node scripts/smoke_dom.cjs
```

- `tests/audit.test.cjs`：13 类不变量（字节对账、单位、`O=1`、短输出截断、闭式积分、
  前缀共享守恒、KV dtype 一致、显存单调、硬件下界、非法输入、统计口径、框图几何）。
- `scripts/smoke_dom.cjs`：自带最小 DOM，执行构建产物里的引擎，确认 7 个页签都真的产出了节点。

---

## 4. 下一步：把 `Analytic` 升级成 `Runtime Captured`

1. 拉起服务（约 12 分钟冷加载）：
   ```bash
   docker exec v030-dsv41-bigshm bash -lc \
     'cd /home/zzzzwwjj/dsv41_memtest && RUN_DIR=logs/bench nohup setsid bash run_dp8_ep8.sh > logs/bench/server.log 2>&1 &'
   ```
2. 定长请求压测（固定 input/output，扫 batch / request-rate）：
   ```bash
   curl -s http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"dsv41","messages":[{"role":"user","content":"<4096 token 提示>"}],"max_tokens":512}'
   ```
   记录 TTFT / ITL / TPOT 与 DSpark 实际接受率，替换 `runtime_anchors` 与 `p-acceptor` 默认值。
3. 采一次 `msprof` / `nsys`，拿到 `kernel_details.csv` 后：
   - Tab 6 换成真实 PipeTimeline（把 `renderTimeline` 的数据源从 Roofline 换成 trace）；
   - Tab 5 增加算子级 ITL 占比排序与 MFU/MBU（注意 Cube 与 Vector 分开算）。
4. 回归：`build_and_verify.cjs` + 更新 `provenance` 页签的 `Analytic` → `Runtime` 标签。
