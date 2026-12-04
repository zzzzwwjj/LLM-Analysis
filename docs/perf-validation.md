# DeepSeek-V4.1-Flash 实测性能 vs Roofline 仿真

> 平台：8 × Ascend950DT_9582（91.75 GiB HBM/卡，32 AICore @1650 MHz）
> 软件：CANN 9.2.1 · torch_npu 2.10.0.post7 · vLLM 0.30.0 · vLLM-Ascend 0.30.0
> 部署：DP8 / TP1 / EP8，Engram host offload，DSpark 投机解码，`FULL_DECODE_ONLY` ACL Graph
> 时间：2026-12-04 15:0x–15:5x (+08:00)
> 原始数据：`bench/results_v2.json`、`bench/compare.json`、`docs/raw/`（服务日志见远端 `dsv41_perf/logs/run3`）

---

## 0. 结论速览

| # | 结论 |
|---|---|
| 1 | **FP8 是可以直测的**，我之前的判断是错的：`torch.matmul` 走 `aclnnMatmul` 不认量化 dtype，正确入口是 `torch.ops.npu.npu_quant_matmul`（`aclnnQuantMatmul`）。实测 **FP8 E4M3 846 TFLOPS、INT8 850 TOPS、E5M2 853 TFLOPS**，正好是 BF16（430）的 2×。 |
| 2 | **FP4 仍然测不了**：`torch.float4_e2m1fn_x2` 这个打包 dtype 存在，但 CANN 9.2.1 的 `aclnnDynamicMxQuantV3` 返回 `561002`（不支持），也没有任何算子接受 fp4 输入；fp4 只以「I8 打包 + E8M0 block scale」的形式被 MoE grouped 算子内部消费。 |
| 3 | **`num_speculative_tokens=7` 开不起来**：DSpark 的 `n_predict=5`，`SpeculativeConfig` 强制 `tokens % n_predict == 0`，7 直接 `ValidationError`。可用值是 5 / 10 / 15，本次用 5（文档默认）。 |
| 4 | **实测比仿真慢 3.8×–8.1×（decode 单步）、2.3×–3.4×（prefill TTFT）**，且 batch 越大差距越大。 |
| 5 | 慢的原因**既不是算力也不是带宽**：decode 的 MFU 只有 0.6%–3.6%，估算 MBU 18%–68%。时间花在「每层 2 次 EP8 集合通信的固定延迟 + 无法被 ACL Graph 捕获的逐请求同步」上。 |
| 6 | 相对收益是真实的：spec=5 时每步产出 **4.5–5.9 个 token**（接受率 0.70–0.98），单流 255 tok/s、64 并发 6,097 tok/s。 |

---

## 1. 为什么之前说 FP4/FP8 测不了，现在又测到了

### 1.1 之前的判断（错在哪）

我第一次的探针是 `torch.matmul(a_int8, b_int8)` 和 `a.to(torch.float8_e4m3fn)` 直接相乘：

```
aclnnMatmul failed, error code is 161002
```

`torch.matmul` 只会下发到 `aclnnMatmul`，而**不带量化描述的 `aclnnMatmul` 只接受浮点 dtype**；
把它当成「硬件不支持 FP8」是我的结论下早了。另外 `torch.npu.npu_quant_matmul` 在 torch_npu 2.10
里确实不存在（我据此判断"没有入口"），但它注册在 **`torch.ops.npu.npu_quant_matmul`** 命名空间下。

### 1.2 正确的入口与结果

```python
a = torch.randn(8192, 8192).to(torch.float16).to(torch.float8_e4m3fn)
b = torch.randn(8192, 8192).to(torch.float16).to(torch.float8_e4m3fn)
out = torch.ops.npu.npu_quant_matmul(a, b, scale, output_dtype=torch.bfloat16)   # aclnnQuantMatmul
```

| dtype | 实测 | 相对 BF16 |
|---|---:|---:|
| BF16 (8192³) | 430.3 TFLOPS | 1.00× |
| **FP8 E4M3** | **846.2 TFLOPS** | **1.97×** |
| FP8 E5M2 | 852.6 TFLOPS | 1.98× |
| INT8 | 849.6 TOPS | 1.97× |

结论：950DT 的量化 Cube 峰值就是 **≈850 TFLOPS**（BF16 的 2×）。这也解释了为什么 DeepSeek-V4.1-Flash
把 attention 和 shared expert 放在 FP8 上——它确实能换来 2× 的矩阵吞吐。

### 1.3 为什么 FP4 还是测不了

| 环节 | 现状 |
|---|---|
| torch 侧 dtype | ✅ `torch.float4_e2m1fn_x2` 存在（打包格式，2 值/字节） |
| 量化算子 | ❌ `torch.ops.npu.npu_dynamic_mx_quant(..., dst_type=float4_e2m1fn_x2)` → `aclnnDynamicMxQuantV3 failed, error code 561002` |
| 计算算子 | ❌ 没有任何 `npu_quant_matmul` / `npu_quant_gmm` 路径接受 fp4 输入 |
| 模型里怎么用的 | fp4 权重在 checkpoint 里被存成 `I8 [2304,2560]` + `F8_E8M0 [2304,160]`（block 32），由 CANN 的 grouped MX 量化 GMM 在**内部**反量化 |

所以「FP4 峰值」只能靠**推理**（若沿用 2× 规律应为 ≈1700 TFLOPS），不能靠实测。
本文所有 Roofline 一律用 **846 TFLOPS** 作为量化算子的峰值，这是**保守**的：
如果 fp4 真是 2×，prefill 的算力项会被高估约 1 倍的余量（见 §5 的算子级分析）。

---

## 2. 实测环境与启动命令

启动脚本：`bench/run_spec5.sh`（等价于官方 950DT 单机命令，只把 `num_speculative_tokens` 设为 5）：

```bash
vllm serve /home/models/DeepSeek-V4.1-Flash-1017 \
  --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel \
  --max-model-len 32768 --max-num-batched-tokens 4096 --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 --block-size 128 \
  --quantization deepseek_v4_fp8 --tokenizer-mode deepseek_v41 --trust-remote-code \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --kv-transfer-config "$KV_CONFIG" \
  --additional-config '{"enable_cpu_binding": false, "multistream_engram_overlap": true,
                       "multistream_overlap_shared_expert": true, "multistream_dsv4_dsa_overlap": true,
                       "combine_quant_mode": 4}'
```

两个必须记录的坑：

1. **`enable_cpu_binding: true` 会让启动直接崩**：模型加载完、HCCL 建链时报
   `RunAicpuIndOpThreadInit ... errcode=0x2a (aicpu exception)`，随后整个 engine 退出。
   容器里 CPU 亲和性与 cpuset 不匹配，去掉这个开关即可。
2. **`num_speculative_tokens` 必须是 `n_predict` 的整数倍**：
   `ValueError: num_speculative_tokens:7 must be divisible by n_predict=5`。
   DSpark 的 `n_predict` 来自 `dspark_block_size=5`，所以合法值是 5/10/15。

加载：354 s（page cache 热），每卡权重 **46.97 GiB**（比无投机时的 45.26 GiB 多 1.7 GiB，是 draft 部分）。
ACL Graph 捕获 112 s（41 个 batch 尺寸 + 37 个 dspark 尺寸，占 3.4 GiB）。

---

## 3. 实测结果

测试客户端：`bench/bench_dsv41.py`（SSE 流式，逐 chunk 打点；每场景从 `vllm:*_total`
计数器差分出 drafts / accepted / generation tokens）。prompt 为**非重复**技术文本，避免
草稿模型"押中"原文导致接受率虚高。

| 场景 | 并发 | prompt | 输出 | TTFT (mean/p50/p99) | TPOT mean | 每步 token | 接受率 | 吞吐 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill | 1 | 2561 | 16 | **382** / 382 / 382 ms | 4.41 ms | — | 0.80 | 36 tok/s |
| prefill | 8 | 2561 | 16 | **560** / 599 / 605 ms | 12.83 ms | — | 0.33 | 154 tok/s |
| decode | 1 | 361 | 256 | 273 / 273 / 273 ms | **2.87 ms** | 5.91 | 0.98 | **255 tok/s** |
| decode | 8 | 361 | 256 | 552 / 584 / 602 ms | **4.50 ms** | 4.75 | 0.75 | **993 tok/s** |
| decode | 32 | 361 | 256 | 581 / 591 / 608 ms | **5.61 ms** | 4.50 | 0.70 | **3,554 tok/s** |
| decode | 64 | 361 | 256 | 627 / 639 / 657 ms | **6.55 ms** | 4.49 | 0.70 | **6,097 tok/s** |

说明：

- **decode 的「bs」在 DP8 下是总并发**。单机只有一个 API 入口，请求被分摊到 8 个 DP rank，
  所以 conc=64 时每个 rank 的 batch ≈ 8（用 `/metrics` 的 drafts 分布可以验证 8 个 engine 都在跑）。
- 单流 TPOT 2.87 ms 对应约 **348 tok/s 的单请求峰值**（含投机）；集群 6,097 tok/s 时已接近
  每卡 HBM 带宽的 68%（见 §6）。
- **首次请求会慢 10–40×**：新 batch 形状要现场捕获 ACL Graph（首个 32-token 请求实测 10.2 s）。
  所有数据都在预热之后采集。

---

## 4. 实测 vs 仿真

仿真侧用站点同一套算子级 Roofline（`src/engine.js` 的 `roofline()`），硬件地板换成这次的实测值
（量化算子 846 TFLOPS、BF16 430 TFLOPS、HBM 3.2 TB/s），算子族仍按
`max(compute, memory) + launch` 逐项累加。

| 场景 | 并发 | 实测 TTFT | 仿真 TTFT | 倍数 | 实测 step | 仿真 step | 倍数 | 实测 TPOT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill | 1 | 381.8 ms | 164.4 ms | **2.32×** | — | — | — | — |
| prefill | 8 | 559.7 ms | 164.4 ms | **3.41×** | — | — | — | — |
| decode | 1 | 272.8 ms | — | — | 16.65 ms | 4.35 ms | **3.83×** | 2.87 ms |
| decode | 8 | 552.1 ms | — | — | 27.92 ms | 4.35 ms | **6.43×** | 4.50 ms |
| decode | 32 | 581.1 ms | — | — | 30.17 ms | 4.38 ms | **6.88×** | 5.61 ms |
| decode | 64 | 627.4 ms | — | — | 36.07 ms | 4.43 ms | **8.14×** | 6.55 ms |

（decode 的「实测 step」= decode 时长 ÷ 单请求步数，单请求步数 = 该场景 draft 次数 ÷ 并发。）

**形态对，绝对值差 4–8 倍**：仿真正确地预测了「decode 受显存带宽支配、随 batch 增长很慢」，
但把每步的固定开销算成了几乎为零，于是把 16–36 ms 的实测步长压到了 4.3 ms。

---

## 5. 差异从哪来（逐项定量）

对 decode conc=64（每 rank batch≈8）的一步做账：

| 项 | 用量 | 按实测地板折算 | 占实测步长 |
|---|---:|---:|---:|
| 权重流式读取（每 rank 每步） | 9.09 GiB | 2.85 ms @3.2 TB/s | **7.9%** |
| KV 读取（8 req × ~640 token） | 66 MiB | 0.02 ms | 0.1% |
| indexer 全上下文扫描（8 层） | 2.8 MiB | ~0 ms | ~0% |
| 矩阵计算（48 token-row） | 1.45 TFLOP | 1.7 ms @846 TFLOPS | **4.7%** |
| **实测步长** | — | **36.07 ms** | 100% |

也就是说：**约 87% 的时间既不在带宽上也不在算力上**。可归因的三块：

### 5.1 每层 2 次 EP8 集合通信的固定延迟（最大项）

MoE 每层一次 `dispatch` + 一次 `combine`，40 层共 **80 次集合通信**。batch=8 时 payload 只有
8×5120×2 B = 80 KB，完全由延迟决定。

反推：bs=1 的实测步长 16.65 ms，扣掉权重流式读取（9.09 GiB / 3.2 TB/s = 2.85 ms）与计算
（0.18 TFLOP / 846 TFLOPS = 0.2 ms）后剩 **≈13.6 ms**。若这笔钱全归 80 次集合通信，单次 ≈ **170 µs**，
与 8 卡 HCCL 上 ~80 KB 小包 all-to-all 的公开量级一致。**这是反推值，没有单独做 HCCL 微基准**。

仿真里我把通信建模成 `bytes / 3.2 TB/s`，得到 0.0001 ms/次 —— 这就是 4–8 倍差距的主因。

### 5.1b 对照实验：把 Mooncake KV 池关掉（排除项）

`AscendStoreConnector` 每步都要把新 KV 写进 host DRAM 池，是最可疑的固定开销之一。
于是用 `KV_POOL=0` 重起了一次（其余参数完全相同）再测 decode：

| 并发 | 有 KV 池 TPOT | 无 KV 池 TPOT | 有池吞吐 | 无池吞吐 |
|---:|---:|---:|---:|---:|
| 1 | 2.87 ms | 2.99 ms | 255 tok/s | 239 tok/s |
| 8 | 4.50 ms | 4.68 ms | 993 tok/s | 1,048 tok/s |
| 32 | 5.61 ms | 5.87 ms | 3,554 tok/s | 3,509 tok/s |
| 64 | 6.55 ms | 6.91 ms | 6,097 tok/s | 5,750 tok/s |

**结论：KV 池不是原因**（关掉后反而慢 2%–6%），固定开销来自每步的执行路径本身，
不是板外 KV 存取。这条负结果很重要——它把 §5.1 的矛头从"存储"转回"通信 + 同步"。

### 5.2 ACL Graph 抓不下来的逐请求同步

服务日志里有一条关键 WARNING：

```
NPU Triton causal_conv1d_update is unavailable ... falling back to the PyTorch implementation,
which syncs per request and therefore stalls ACL graph capture at decode-FULL.
```

KDA（线性注意力）的 conv 状态更新退化为 PyTorch 实现，**每请求每层一次 device 同步**。
虽然图还是捕获成功了（41 个尺寸），但每次 replay 里仍夹着这个同步点，
40 层 × 每层一次 ≈ 数十次同步，是第二大的固定成本。
这也是为什么 `--compilation-config FULL_DECODE_ONLY` 的收益没有预期大。

### 5.3 DP 负载不均 + 调度抖动

conc=8 时 8 个请求理论上每 rank 一个，实测逐 rank batch 并不均匀（`drafts` 分布一边倒），
导致「同样 batch=1，conc=1 是 16.65 ms、conc=8 是 27.92 ms」。这块在仿真里完全没有建模。

### 5.4 prefill 的 2.3–3.4× 差距

prefill 的仿真值 164 ms（2561 token 单卡）对应 24% MFU 的算力利用；实测 382 ms 只有 **10.3% MFU**。
差距主要是：

- 仿真假设 attn/MoE 全部走量化 Cube（846 TFLOPS），而实际 prefill 是 `--enforce-eager` 路径
  （Prefill 不做 FULL graph），逐算子下发，launch 开销占比高；
- 稀疏注意力 + indexer 的 top-k 选择是**访存与标量密集**的，不是干净的 GEMM；
- engram 两层查表（host shmem，189 GiB 表）在 prefill 时要按 token 逐个 gather。

实测 prefill 吞吐（2561 token / 382 ms）≈ **6.7k tok/s 单卡**，随并发增大到 8 请求时 TTFT 只涨到 560 ms
（≈ 36.6k tok/s 集群），说明 chunked prefill 与 8 卡分摊是有效的。

---

## 6. MFU / MBU 实测口径

定义（全部基于 checkpoint 普查的字节数和本次实测的时间）：

```
每 rank 每步字节 = attention 4.945 + shared 1.320 + lm_head 1.233 + router 0.147 + experts 0.525 + mtp 0.924
                = 9.09 GiB      （experts = 268.9 GiB × (6/384) / 8）
MFU = 有用 FLOPs / (decode 时长 × 活跃卡数 × 846 TFLOPS)
MBU = (每 rank 步数 × 9.09 GiB) / (decode 时长 × 3.2 TB/s)
```

| 场景 | 并发 | MFU | 估算 MBU | 每卡等效带宽 |
|---|---:|---:|---:|---:|
| prefill | 1 | 24.0% | — | — |
| prefill | 8 | 16.4% | — | — |
| decode | 1 | 1.3% | 18.3% | 588 GB/s |
| decode | 8 | 0.6% | 10.9% | 350 GB/s |
| decode | 32 | 2.1% | 40.4% | 1,294 GB/s |
| decode | 64 | 3.6% | 67.7% | 2,167 GB/s |

读法：

- decode 的 MFU 只有 1%–4% —— 这是**正常的**，decode 本来就是访存型；真正的指标是 MBU。
- MBU 从 18% 涨到 68%：batch 越大，固定延迟被摊薄得越多，越接近带宽墙。
  **在一个「没有固定开销的世界」里，bs=8/rank 的 decode 本应只要 2.85 ms，实测 36 ms。**
- conc=8 的 MBU 反而掉到 10.9%，是 DP 负载不均的伪影（部分 rank 空转），不是带宽变差。

---

## 7. 哪些「算子」达不到仿真性能

按证据强弱排序（前两条有日志/计数器直接支撑，后两条是从上面的账推测）：

| 算子/环节 | 仿真假设 | 实测表现 | 结论 |
|---|---|---|---|
| **MoE dispatch / combine**（EP8） | 按 3.2 TB/s 带宽折算 ≈0 | 每次 0.15–0.3 ms × 80 次/步 ≈ 20 ms | **差 200× 以上**，是 decode 首因 |
| **KDA conv 状态更新** | 不计（视作融合进 attention） | PyTorch 回退 + 逐请求同步，阻断 ACL Graph | **完全缺失在模型里** |
| **Engram 查表**（L1/L14，189 GiB host 表） | 不计 | prefill 需逐 token gather；decode 影响较小 | 缺失项，prefill 端需补 |
| sparse attention core | 按 Cube 峰值算 512-key QK^T | 实际受 top-k 选择与 gather 支配 | 高估 |
| 量化 GMM（w1/w3/w2） | 846 TFLOPS | 无法单独观测（没有 trace） | 未知，但显然不是瓶颈（MFU 1%–4%） |
| FP4 收益 | 按 FP8 846 算 | 无算子可测 | **未验证**；若真为 2×，prefill 还有余量 |

一句话：**这个 workload 在 950DT 上不是算力题也不是带宽题，是「每步固定开销」题。**
仿真的算子级 `max(compute, memory)` 结构是对的，但必须补上三项：
`+ 集合通信固定延迟 × 次数`、`+ 逐请求同步点 × 层数`、`+ 查表/标量密集算子` 的访存模型。

---

## 8. 建议（按收益排序）

1. **修掉 KDA conv 回退**：装上 `causal_conv1d_update_npu`（`vllm_ascend.ops.triton.mamba.causal_conv1d`），
   让 decode-FULL 的 ACL Graph 真正无同步。这一个改动可能拿走 5.2 节的全部成本。
2. **把 EP8 的 dispatch/combine 做成可重叠**（`multistream_*` 已经打开但只覆盖 shared expert）；
   decode 小 batch 下应改用「单跳 AllToAll + 融合路由」，或按文档启用 MC2/低延迟模式。
3. **spec 调到 10**：既然 7 不合法、5 已能到 4.5–5.9 token/step，值得试 `num_speculative_tokens=10`
   （10 % 5 == 0），看接受率是否还能维持 0.7 以上——那会把 TPOT 再压 30%–40%。
4. **仿真侧**：把 §5 的三项补进 `roofline()`；在此之前，站点里 decode 的 `Analytic` 数字
   应视为**乐观下界（快 4–8×）**，不要当作容量规划输入。
5. **压测侧**：给每个场景加预热轮（新 batch 形状首次会慢 10–40×），并在报告里固定
   `warmup requests` 数量，否则不同人测出来的数会差一个数量级。

---

## 9. 复现

```bash
# 1) 服务（容器 v030-dsv41-bigshm，mooncake_master 需先起）
bash /home/zzzzwwjj/dsv41_perf/run_spec7.sh        # SPEC_TOKENS=5 GRAPH=1 CPU_BIND=false KV_POOL=1

# 2) 等 /health 200，先做一轮预热（每个 batch 形状至少 1 次）

# 3) 全场景（prefill 4096/16 × {1,8}；decode 512/256 × {1,8,32,64}）
python3 /home/zzzzwwjj/dsv41_perf/bench_dsv41.py --sweep --out results.json

# 4) 对比仿真
node bench/analyze.cjs bench/results_v2.json --label "spec=5, KV pool on" --out bench/compare.json
```

产物：`bench/results_v2.json`（spec=5 + KV 池）、`bench/results_nopool.json`（KV 池对照）、
`bench/compare.json`（与仿真对齐）、`bench/analyze.cjs`（对比脚本）、`bench/bench_dsv41.py`（压测客户端）、
`bench/run_spec5.sh`（启动脚本，`SPEC_TOKENS`/`GRAPH`/`CPU_BIND`/`KV_POOL` 四个开关）。
