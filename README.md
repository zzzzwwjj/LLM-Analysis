# LLM-Analysis · DeepSeek-V4.1-Flash 架构 / 显存 / 性能深分析

一个**零依赖、可离线双击打开**的交互式技术分析站点（单文件 HTML + 内联 SVG），把一个
762 B 参数、15.2 B 活跃参数的 MoE 模型从 **算子数据流 → 物理 KV cache → 每 rank 显存 →
纯 P / 纯 D Roofline 仿真 → 实测曲线 → 流水线** 逐层拆开，并且每个数字都带权威级别标注。

同时，本仓库收录了这个站点背后的**方法论 skill**（`skill/llm-analysis-site/`），
并把它从"只能在某个 harness 里跑"改造成了**路径无关、工具无关、CLI 无关**的通用版本。

```
浏览器打开  dsv41_analysis.html   （或 index.html 会自动跳转）
本地重建    node skill/llm-analysis-site/scripts/build_and_verify.cjs .
重新发布    node skill/llm-analysis-site/scripts/publish_github_pages.cjs . \
              --repo <owner>/LLM-Analysis --token-file ../.gh_token.txt
```

---

## 1. 分析对象与实测环境

| 项 | 值 |
|---|---|
| 模型 | **DeepSeek-V4.1-Flash-1017**（`DeepseekV41ForCausalLM`，48 个 safetensors 分片，475.24 GiB） |
| 权重 | 96,085 个 tensor；routed expert **FP4**（2 值/字节 + block32 E8M0），attention/shared **FP8 E4M3** 32×32 |
| 硬件 | 8 × **Ascend950DT_9582**，91.75 GiB HBM/卡，32 AICore @ 1650 MHz |
| 软件 | CANN 9.2.1 · torch_npu 2.10.0.post7 · vLLM 0.30.0 + vllm-ascend 0.30.0 |
| 部署 | **DP8 / TP1 / EP8**（该模型目前唯一可用拓扑；TP4/TP8 会报 shape 错） |
| 容器 | `v030-dsv41-bigshm`（`--shm-size=512g`，1 TiB cgroup 内存限额） |
| 采样时间 | 2026-12-04 |

## 2. 站点的 7 个页签

| # | 页签 | 你会看到什么 |
|---|---|---|
| 1 | **算子框图** | 单层完整数据流（含 40 层共享 4 份 KV 的 source-share、indexer 选 top-512、mHC 残差、DSpark MTP、Engram）。点任意算子看精确 shape / 公式 / 权重分片 |
| 2 | **KV cache 分组** | 逻辑缓存组 → 物理页；`B/token`、block 128 的页预算条、容量换算器（实测 12,951 B/token） |
| 3 | **每 rank 显存** | `DP×TP×EP` 可调的最坏 rank 账本，含 Engram offload 开关，并与实测 45.26 GiB 对账（偏差 −2.1%） |
| 4 | **纯 P / 纯 D 仿真** | 算子级 Roofline + batch 扫描，受 TTFT / ITL / TPOT / HBM 约束；首 token 契约、`O=1` 无 Decode |
| 5 | **实测与曲线** | 8 卡拉起全过程的 host DRAM 1 s 采样曲线（page cache / shmem / anon / free）+ npu:0 微基准 |
| 6 | **核内流水线** | 7 lane `PipeTimeline`（MTE2 / Cube / Vector / HCCL …）——**明确标注为模型推导，非 msprof 实测** |
| 7 | **口径与来源** | 每个数字的权威级别、证据位置、以及 5 条已知局限 |

## 3. 端到端实测（2026-12-04，spec=5）

> 完整报告：[docs/perf-validation.md](docs/perf-validation.md)

| 场景 | 并发 | 实测 | 与仿真对比 |
|---|---:|---|---:|
| prefill TTFT | 1 / 8 | 381.8 / 559.7 ms | 慢 2.3× / 3.4× |
| decode TPOT | 1 / 8 / 32 / 64 | 2.87 / 4.50 / 5.61 / 6.55 ms | 单步慢 3.8× → 8.1× |
| decode 吞吐 | 64 | **6,097 tok/s** | 每步产出 4.49 token，接受率 0.70 |
| MFU / 估算 MBU | decode | 0.6%–3.6% / 11%–68% | 既非算力瓶颈也非带宽瓶颈 |

三个必须先说的口径：

1. **`speculative_tokens=7` 开不起来**：DSpark 的 `n_predict=5`，引擎强制 `tokens % 5 == 0`，实跑用 5。
2. **FP8 已实测**（846 TFLOPS，`torch.ops.npu.npu_quant_matmul`）；**FP4 仍无算子可测**
   （`aclnnDynamicMxQuantV3` 返回 561002）。
3. 差距的 ~87% 不在计算也不在带宽，而在**每层 2 次 EP8 dispatch/combine 的固定延迟**
   与 **KDA conv 回退导致的逐请求同步**（服务日志有明确 WARNING）。

## 4. 关键结论（都有出处）

- **权重账**：routed experts 268.9 GiB、Engram 表 188.8 GiB、MTP 7.4 GiB、attention 4.8 GiB。
  EP8 + Engram offload 后每卡只需 **44.3 GiB**（实测 `Model loading took 45.26 GiB`，偏差 −2.1%）。
- **KV 是"稀疏 + 共享 + 别名页"的产物**：4 个 KV 源层（L2/8/14/20）持有长上下文缓存，
  8 个 indexer 源层共享选择结果。实测 **32.13 GiB → 2,663,784 token（12,951 B/token，32K 并发 81.29×）**，
  页预算里绝大部分是 SWA/state 的别名页，而不是"每层一份 MLA"。
- **硬件地板（本机实测）**：HBM copy **3.27 TB/s**、triad **4.95 TB/s**、Cube BF16 **430 TFLOPS**。
  FP8/FP4 峰值在本栈上无法直测（`aclnnMatmul` 不支持），Roofline 一律按 430 TFLOPS 算，结论偏保守。
- **Roofline 形态**：单 token ≈ **30.3 GFLOPs**、活跃权重读取 ≈ **10.9 GB**。
  batch < ~48 时 decode 完全被 HBM 带宽支配（≈3.4 ms/step），再往上才轮到 Cube；
  prefill 则反过来被 Cube 支配（4K prompt 单卡 ≈ 477 ms，约 68% 算力利用率）。
- **长上下文的真实成本在 indexer**：8 个 indexer 每个都要扫全部上下文（68 B/token/层），
  32K 上下文时 KV 读 ≈ 17.8 MB/token-step，是短上下文时的 20 倍以上。

## 5. 目录结构

```
bench/bench_dsv41.py       流式压测客户端（SSE 打点 + /metrics 差分）
bench/analyze.cjs          实测 vs 仿真对比（输出 markdown + compare.json）
bench/results_v2.json      本次实测原始数据
docs/perf-validation.md    实测性能报告（差异归因、MFU/MBU、建议）
docs/analysis-notes.md     建模方法与复现笔记
dsv41_analysis.html        构建产物（唯一需要分发的文件，88 KiB）
index.html                 ?v= / #hash 保留的跳转页
src/custom.css, src/engine.js   可编辑源码（构建时注入 master html）
data/model-spec.json       模型/硬件/实测锚点（所有数字的唯一来源）
data/mem-trace.bundle.json 实测 DRAM 曲线（→ 构建生成 data/mem-trace.js）
tests/audit.test.cjs       13 类 node:vm 不变量（含算子框图几何）
scripts/smoke_dom.cjs      无浏览器渲染冒烟测试（自建最小 DOM）
skill/llm-analysis-site/   通用化后的方法论 skill（SKILL.md + 4 参考 + 4 脚本）
raw/dsv41_weights.json     checkpoint 逐 tensor 统计的原始输出
docs/                      方法论笔记与通用化变更记录
```

## 6. 目录结构之外：bench/ 与 docs/

```bash
node skill/llm-analysis-site/scripts/build_and_verify.cjs .     # 同步源码 → 校验语法/体积 → 布局审计 → 跑测试
node scripts/smoke_dom.cjs                                      # 渲染冒烟（不需要浏览器/jsdom）
node skill/llm-analysis-site/scripts/build_and_verify.cjs . --check   # CI 模式下确认产物与源码一致
```

`build_and_verify.cjs` 会拒绝发布：语法错误的 `<script>`、超过 1 MiB 的文件、
`<text>` 包围盒重叠、以及任何一条测试失败。

## 7. 口径纪律（重要）

| 标签 | 含义 | 本站例子 |
|---|---|---|
| `Checkpoint Exact` | 由 config / safetensors header 直接对账 | 权重构成、量化 block、KV 元素几何 |
| `Runtime Captured` | 由日志或微基准实测 | 45.26 GiB 加载、12,951 B/token、3.27 TB/s、430 TFLOPS |
| `Calibrated Transfer` | 少量实测锚点 + 解析模型 | KV 页密度对账 |
| `Analytic Planning` | 纯算子级 Roofline | **TTFT / ITL / TPOT、PipeTimeline** |
| `Unverified` | 未测且不假装测过 | FP8/FP4 Cube 峰值、msprof trace |

**没有做端到端压测**：服务当时未拉起，因此 TTFT/ITL 是预测值。要把它升级成 `Runtime Captured`，
按 `docs/analysis-notes.md` 的"下一步"跑一次 `run_dp8_ep8.sh` + 定长请求压测即可。

## 8. Skill 的通用化改造

`skill/llm-analysis-site/` 相对上游版本的主要变化（详见 `docs/generalization-changelog.md`）：

- 去掉所有 `$HOME/.gemini/config/skills/...` 硬编码，统一走 `$SKILL_DIR` / `__dirname`。
- 脚本全部参数化：`--entry` / `--spec` / `--css` / `--engine` / `--max-bytes` / `--no-tests` / `--no-layout`。
- 发布器不再依赖 `gh` CLI：`--token-file` / `GITHUB_TOKEN` / REST Git Data API 三条路径。
- 脚手架幂等、跨平台（bash + PowerShell 等价命令），并生成可跑通的最小 deck。
- 审计清单从 12 点扩到 13 点，新增"运行时生成的框图几何"不变量。

## 9. 局限

1. **仍无 kernel trace**：MFU/MBU 是「checkpoint 字节 + 实测时间 + 实测峰值」的估算，不是 PMU 读数；
   Tab 6 的 PipeTimeline 仍是模型推导。
2. **FP4 峰值不可测**：Roofline 用 FP8 的 846 TFLOPS，若 fp4 真为 2×，prefill 侧仍有 2× 余量。
3. **仿真缺固定开销项**：算子级 Roofline 少算了集合通信延迟与逐请求同步，导致 decode 单步乐观 4–8×。
4. KV 别名页的具体合并由分配器内部完成，逐元素几何只解释了约 40%，其余按实测密度校准。
5. 接受率随 prompt 分布变化很大（本次 0.70–0.98），容量规划必须用真实流量标定。
