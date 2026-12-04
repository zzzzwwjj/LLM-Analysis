# Author's Real Prompt Engineering & Human-AI Co-Design Playbook (Distilled from 258 Prompts in `S1–S7`)

Distilled directly from the 5 surviving public Codex/ChatGPT sessions (`S1`: 29 turns, `S4`: 93 turns, `S5`: 13 turns, `S6`: 54 turns, `S7`: 69 turns; `S2` expired with HTTP 404, while its outputs live in Pages 2–4 of the repository).

> **Core Insight**: The original site took **258 human turns** because the human systems expert repeatedly caught subtle LLM-Infra, profiling, and SVG layout bugs made by the agent. By internalizing all **11 First-Time-Right Guardrails** below, you (the agent) must proactively apply these checks **on the first pass** without waiting for the user to correct you.

---

## Part 1: The 11 "First-Time-Right" Systems & Visualization Guardrails

### 1. Hard Execution Constraints: `< 1 MB` Per File & Programmatic Visual QA (`不准上传超过1M，不准读取图片`)
- **Origin** (`S4#57, S6#1`): Corporate gateways and GitHub proxies often drop pushes or payloads `> 1 MB`, and loading screenshots into LLM context wastes tokens and misses small text collisions.
- **Rule**:
  - Keep every HTML, SVG, CSV, and `.js` data bundle **strictly `< 1 MB`**. Split bulky JSON into synchronous `data/*.js` loaders.
  - Never rely on visual guesswork alone: run `scripts/verify_svg_layout.cjs` to check `<text>` / box bounding-box overlaps (`S4#54, S7#43`), annotation-vs-curve collisions (`S7#36`), `.deck-bar` centered tab symmetry (`S7#66`), and `.model-facts` width alignment with the `1600:960` SVG stage (`S7#69`).

### 2. Source Code is Primary Authority; Profiler Trace is Completeness Cross-Check (`以代码为准，prof参考`)
- **Origin** (`S1#14–27`): Profiler traces miss unexecuted branches (e.g., `SP` `ReduceScatter/AllGather` when captured on a different config), while naive code reading misses auxiliary kernels (`Sigmoid`, `l2norm`, `layer_norm_gated`, `Contiguous`, `TransposeBatchMatMul`, `HcPre/HcPost`).
- **Rule**:
  - Trace model source (`modeling_*.py`, `sequence_parallel.py`, `sfa_cp.py`) for exact logical topology and conditional collective paths.
  - Cross-check per-stream `kernel_details.csv` to ensure zero omitted helper ops and match displayed operator titles/tooltips to real profiler kernel names (`S1#16–17`).
  - Explicitly check **hybrid parallelism transitions**: e.g., when sparse attention uses `DSA-CP` (`PCP`) while linear attention (`KDA`) uses `TP8`, draw the boundary `AllGather → KDA → OProj partial → ReduceScatter` explicitly (`S1#22–24`).
  - Show **duration % share** (not raw call counts) inside operator boxes, `[B, S/T, H, N, D]` tensor shapes on wires, and a top-right symbol legend (`S1#18, S1#27`).

### 3. Hardware Theory + Few-Point Calibration — Never Cap Search at Max Measured Batch
- **Origin** (`S4#20–21`: *"你应该从硬件理论仿真出来最佳性能，不能因为没测试就约束住了，要给仿真数据，这才是仿真系统的价值，根据少量测试数据，和仿真建模方法来做"*).
- **Rule**: Measured points (`B1..B5` or `B28`) are **calibration anchors**, never artificial batch ceilings. Search integer batches all the way up to the modeled HBM budget or `TTFT / ITL / TPOT` SLO wall, clamping predictions with `T = max(T_ideal, scale * T_analytic + overhead)` and labeling whether each stage stopped at `Latency SLO`, `Model HBM Limit`, or `Scan Limit` (`S4#23`).

### 4. Reduced-Layer Sweep + Full-Layer Steady-State Anchor Calibration (`减层扫描 + 满层锚点校准`)
- **Origin** (`S5#10–11, S6#17–32`): Sweeping `B1–B100` on a full 45-layer 322B model is prohibitively slow and memory-heavy; naive MatMul `(M,K,N)` FLOP interpolation has 13–14% mean error and >50% tiling-jump outliers (`S4#80–84`).
- **Rule**:
  - Collapse repeated backbone blocks into a minimal structural unit (e.g., `1 KDA + 1 SFA + MoE + 1 MTP`) to capture real `B1–B100` operator curves across 8 ranks × 20 steady-state cycles (discarding warmup cycle 1, `S6#4`).
  - Anchor the projected full-layer curve against 3–4 **unprofiled/steady-state full-layer anchors** (`B1, B28, B60, B100`).
  - Audit the **4 depth-projection discrepancy sources** (`S6#31`): (1) sampling temperature (`temp=0` greedy vs `temp>0` `Cumsum`), (2) single-layer MoE routing skew amplified `×L_moe`, (3) Dense FFN layers (`L0–2`) vs MoE layers, and (4) profiler overhead vs unprofiled steady-state.

### 5. Straggler-Free Collective Timing (`快慢卡相互等待：通信算子取8卡最短 + 多周期中位数`)
- **Origin** (`S6#46–49, S7#40, S7#45–46`): *"allgather使用的数据不准，因为有快慢卡导致卡间相互等待，你使用8个卡里面最短的allgather耗时来统计就对了"*.
- **Rule**:
  - For **collective/communication kernels** (`AllGather`, `AllToAll`, `ReduceScatter`, `MoeDistributeDispatch`, `MoeDistributeCombine`): in each cycle/call, take **`min` across all ranks first** (stripping straggler arrival wait), then take the **median across cycles** (rejecting slow-tail jitter spikes that otherwise make `B28 > B60`, `S6#48–49`).
  - For **pure compute kernels** (`MatMul`, `GMM`, `KDA`, `SFA`, `Norm`): use the **all-rank × steady-state-cycle mean**.

### 6. Per-Call vs Per-Forward Normalization & Backend Kernel-Switch Cliffs
- **Origin** (`S7#44, S7#49–51`):
  - Shared ops (`GMM`, `Dispatch`, `Combine`) invoked multiple times per layer/forward must state `×N 次/forward` in subplot titles (`S7#50`) and normalize to **per-call average** when requested (`S7#51`), while keeping **full-layer ITL share %** referenced to full 45-layer + MTP total round latency!
  - When an operator curve shows a sudden cliff (e.g., `Combine` plunging at `B85 → B86`, `S7#44`), **immediately check `kernel_details.csv` for backend kernel dispatch switches** (e.g., `MoeDistributeCombineV3` switching to `MoeFinalizeRoutingV2` + separate `hcom_reduceScatter`) and break/annotate the curve!

### 7. PMU Active Ratio ≠ HBM Bandwidth Saturation; Check Chip Engine Counts!
- **Origin** (`S5#13, S7#3–6, S7#48`):
  - High `MTE2`/`MTE3` PMU activity on `Dispatch`/`Combine` or small transfers does **not** mean HBM bandwidth is saturated—latency, small-packet overhead, or inter-rank sync can dominate, causing `1.4 TB/s` and `4.0 TB/s` chips to have overlapping curves (`S7#48`). Label PMU tags honestly as `流水线活跃度推断（非已证实瓶颈）`.
  - When two SKUs overlap on a compute/state kernel (e.g., `RecurrentKda` under `Replay SSM`, `S7#3–6`), inspect `device_*/info.json` (`aiv_num`, `ai_core_num`, `frequency`): identical Vector core counts (`64 AIV @ 1650 MHz`) + `0% Cube / ~80% Vector` immediately proves Vector-core bound!

### 8. Strict `MFU` (Split Cube `C` vs Vector `V`) & Balanced `MBU` (`>100%` Suppression)
- **Origin** (`S7#13–15, S7#24–39, S7#57`):
  - **Cube MFU (`C`)**: Only count effective matrix FLOPs (`2 * M_eff * N * K`) over full kernel duration against dense Cube peak. For MoE `GMM`, `M_eff` is active routed tokens (`group_list[-1]`, e.g., `1344`), **never** pre-allocated buffer rows (`10752`)!
  - **CV-Fused Operators**: Report Cube MFU (`C`) and Vector arithmetic utilization (`V`, divided by FP32 Vector peak) **separately** (`S7#30–31, S7#57`).
  - **Theoretical `MBU`**: Use balanced active-expert read/write bytes over `T_kernel * Peak_HBM_BW` (decimal `TB/s`). Hide unphysical `>100%` cold-read artifacts caused by L2 cache hits at small batch (`S7#37–39`) and document the rule in notes.

### 9. Physically Valid Communication-Compute Overlap Formula
- **Origin** (`S6#50–51`: *"是allgather和matmul谁更短就谁被掩盖90%"*):
  - When estimating $\alpha$ (e.g., `90%`) comm-compute fusion overlap between communication $T_{\text{comm}}$ and compute $T_{\text{comp}}$:
    $$T_{\text{overlapped}} = \max(T_{\text{comm}}, T_{\text{comp}}) + (1 - \alpha)\min(T_{\text{comm}}, T_{\text{comp}})$$
  - Never multiply `T_comm` by `(1 - α)` blindly when `T_comm > T_comp`!

### 10. `ITL` vs `TPOT` & Request-Rate Benchmarking Discipline
- **Origin** (`S4#75, S6#18–20`):
  - `ITL` on decode curves is **full decode/MTP round latency (`ms / round`) without dividing by accepted tokens `r`** (`S6#20`). Only `TPOT = ITL / r` divides by `r`.
  - Steady-state SLO throughput (`TTFT ≤ 2s` or `ITL ≤ 100ms` waterline, `S7#62`) must be measured under constant request-rate arrival (not fixed closed-loop concurrency, `S4#75`), and ranked by target-batch full-layer ITL share descending (`S7#63`).

### 11. Unified Calibration Across Parallel Topologies (`EP8 / EP16 / EP32`)
- **Origin** (`S4#37–42, S4#51–52`):
  - Never apply an empirical latency factor (e.g., `0.844`) to `EP8` while leaving `EP16/EP32` at uncalibrated `1.0`—that creates fake negative/positive scaling jumps! Either run a unified multi-stream analytical baseline across all `EP` levels or apply consistent hardware-level calibration factors while explicitly noting cross-node communication is uncalibrated.

---

## Part 2: Canonical User Prompt Templates (Absorbed Workflow)

When steering subagents or executing a full build autonomously, mirror the author's high-leverage prompt decomposition:

1. **Code-First Operator Block Diagram**:
   > "对照模型源码（含 SP / CP / EP 分支）与 profiling `kernel_details.csv` 核对 Prefill 与 Decode+MTP 的完整算子链路（以代码为准、prof 补漏），做成单页 16:9 连接框图：框内显示简化算子名与耗时占比，悬停保留完整 kernel 名，连线标注 `[B, T, H, N, D]` shape 并在右上角配符号说明，显式画出跨并行域（如 CP↔TP、EP Dispatch/Combine）通信算子。"
2. **Cross-Engine Mathematical Self-Audit**:
   > "全面审计显存计算器与纯 P / 纯 D 仿真内核：检查首 token 计数契约（`O=1` 无 Decode）、短输出投机截断、共享前缀与命中率解耦、KV 精度一致性、MoE 多流资源下界、`TB/s` 十进制与 `GiB` 二进制单位、以及不同拓扑下校准系数连续性，并编写 `node:vm` 回归测试覆盖全部边界。"
3. **Multi-SKU Top-N Curve & Bound/MFU/MBU Suite**:
   > "基于减层 B1–80/100 多周期实测（通信算子取 8 卡最短耗时再求 20 周期中位数，计算算子取均值）与满层稳态锚点校准，生成按满层 B28 耗时占比降序排列的 `2×8+1` 矢量曲线图：标明序列长度与每 forward 调用次数，在 5 个代表性 batch 标注 PMU 流水活跃推断、Cube MFU / Vector 利用率及平衡态 MBU（隐藏 `>100%` 异常并注明口径），满层 ITL 图突出 `100ms` 水位线并附 EP8/16/32 曲线及可下载 CSV/JSON，严禁文字或标注框遮挡曲线。"
