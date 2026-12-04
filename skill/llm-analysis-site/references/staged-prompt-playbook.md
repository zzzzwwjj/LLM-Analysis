# Staged Prompt & Iterative Execution Playbook (`S1–S7` Methodology)

High-caliber LLM analysis sites are **never** built in a single shallow prompt. They are constructed through **7 code-grounded, test-verified stages** (modeled after the `S1–S7` session lineage in `Biuapha/LLM-Analysis` and enhanced for Antigravity).

When the user asks for a full site in one request, execute these stages sequentially in your workflow (using `update_steps`), verifying each layer before stacking the next.

---

## Stage Blueprints & Steering Prompts

### Stage S1: Code-Audited Operator Block Diagram & Comm Paths
- **Goal**: Read actual model implementation (`modeling_*.py`, `vllm` / `vllm-ascend` ops) and `config.json`; map exact layer types, residual streams (e.g., standard Pre-Norm vs `mHC`), attention variants (MLA / SFA / GQA / Linear KDA / SWA), MoE routing + `Dispatch/Combine`, and `TP / SP / EP / PCP` collectives.
- **Self-Check**:
  - Did you verify whether `Embedding` and `LM Head` tie weights?
  - Did you check exact collective placement (`AllReduce` vs `ReduceScatter + AllGather` under `SP`, `AllToAll` vs `MC2` under `EP`)?
  - Does every operator node display exact `[B, T, H]` / `[tokens, heads, dim]` shapes and link to source file + line range?

### Stage S2: Tensor Dataflow Formulas + KV Cache Groups + Memory Calculator + Base PD Simulator
- **Goal**:
  1. Add mathematical equations and checkpoint weight breakdowns (`OperatorWeightDetails` modal) to every operator node in Tab 1.
  2. Build Tab 2 (`KV cache 分组`) from actual cache manager specs or exact per-layer tensor layouts (`bytes/token`, page alignment padding, `GiB / 1M tokens`).
  3. Build Tab 3 (`每 rank 显存计算器`) reconciling all checkpoint tensor headers across `DP / TP / EP`, quantization metadata, and runtime `FP32` promotions.
  4. Build Tab 4 (`纯 P / 纯 D 仿真`) using operator-level Roofline + batch scan.
- **Self-Check**: Run `tests/audit.test.cjs` to confirm checkpoint byte totals and cache page math reconcile to the exact byte.

### Stage S3: Pure-P / Pure-D Disaggregation Contract & Cross-Engine Audit
- **Goal**: Decouple Prefill pool and Decode pool completely (no hidden P:D ratio assumptions); enforce first-token accounting (`D` computes `O - 1` tokens; `O = 1` disables `D`); unify `ITL` and `TPOT` constraint modes (`both`, `tpot`, `itl`); audit all boundary cases (`O = 1, 2, 6, 7`, `NaN` inputs, `TB/s` vs `TiB/s`).

### Stage S4: Prefix Cache (`APC`), Context Parallelism (`PCP`), Multi-Stream MoE & Hardware Profiles
- **Goal**: Add Prefill Prefix Cache hit-rate (`0–100%`, keeping final-token recompute at `100%`), `PCP` (`world = DP * TP * PCP`, sequence gather/reduce rules), MoE shared-expert multi-stream critical-path overlap (with Cube/HBM resource conservation floors), and hardware calibration transfer (`T = max(T_ideal, scale * T_analytic + overhead)`).

### Stage S5: Multi-Batch Empirical Sweeps & Reduced-to-Full Layer Calibration
- **Goal**: Ingest hardware profiling sweeps (`B1–B80/B100` across SKUs, e.g., `850` vs `850E` or `H20` vs `H800`), reconcile 8-rank aggregation rules (`min-across-ranks` for collective kernel wait stripping vs `mean-across-ranks` for compute kernels), and anchor reduced-layer sweeps to steady-state full-layer `ITL` measurements.

### Stage S6: Ablation Tradeoffs (`QKV TP`, `EP8/16/32`) & Intra-Kernel `PipeTimeline`
- **Goal**: Quantify communication vs compute tradeoffs (e.g., why `TP8` reduces latency at `B1` but explodes at `B28+` due to `AllGather + AllToAll`), annotate `Cube / Vector / MTE2` pipeline activity bounds and `MFU / MBU` at 5 representative batch points, and add Tab 6 (`TileLang` / fused kernel curves + 7-lane `PipeTimeline` microsecond viewer).

### Stage S7: Top-N Ranking Polish, Waterline Annotations & Provenance Index
- **Goal**: Sort operator subplots by full-model `ITL` share at target batch (e.g., `B28`), add SLO waterlines (`100 ms ITL`), verify every CSV/JSON download link, add Tab 1 `model-facts` parameter summary ribbon, and compile Tab 7 (`口径与会话来源索引`).

---

## Upgrading with Verbatim User Session Transcripts

> Note: In `Biuapha/LLM-Analysis`, Tab 7 links to 6 external ChatGPT/Codex shared snapshots (`S1, S2, S4, S5, S6, S7` at `https://chatgpt.com/s/cx_...`). If the user provides exported text/HTML/PDF of those snapshots (or their own research notes), append distilled domain-specific prompt snippets to a `references/user-session-library.md` file and link it from `SKILL.md`.
