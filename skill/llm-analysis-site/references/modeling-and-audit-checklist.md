# Mathematical Modeling & 13-Point Audit Checklist

Use these exact formulations and regression checks so every calculator and simulator in the generated site holds up to systems-research peer review.

---

## 1. Per-Rank Weight & Physical KV-Cache Budget

### Weight Sharding Across `world = DP × TP × PCP`
For each weight family $f$ in the checkpoint header catalog:
- **Replicated (`rep`)**: Norms, router gates, score correction biases, MLA low-rank `q_a`/`kv_a` (when not sharded), replicated indexer projections.
- **TP-Sharded (`tp / TP`)**: Column/row-parallel QKV, `o_proj`, Embedding, LM Head.
  - *Quantization metadata nuance*: Column-parallel (`axis=0`) shards output channels so per-channel `scale/offset` divides by `TP`; Row-parallel (`axis=1`) reduces along `K`, so output-channel `FP32` scales **replicate** across `TP` while block-wise scales (e.g., `MXFP8` E8M0 `block32`) shard along `K / TP` (verify `K / TP` is a multiple of block size 32!).
- **Dense / Shared Expert MLP**: Replicated across `TP` when Sequence Parallelism / FlashComm (`SP`) is enabled; divided by `TP` when `SP` is off.
- **Routed Experts (`E` experts)**:
  - `EP > 1` (`EP = world`): Worst rank holds `localMax = ceil(E / EP)` whole experts (`expertTP = 1`); also track `localMin = floor(E / EP)` and warn if `E % EP != 0`.
  - `EP = 1`: Every rank holds all `E` experts with intermediate dimension sharded by `expertTP = world`.
- **MTP / Speculative Draft**: Check whether `q` draft steps reuse **1 physical MTP layer** (like GLM-5.3) or `L_draft` dedicated layers (like DeepSeek DSpark), and **deduplicate shared Embedding / LM Head**!
- **Runtime Dtype Promotions**: Explicitly account for weights stored as `BF16/FP8` on disk that the runtime promotes to `FP32` in HBM (e.g., SSM `conv1d`/`A_log`/`dt_bias`, `mHC` mixing weights, RoPE/APE tables, router bias).

### Physical Page Pool & KV Capacity
Let each global block ID span `block_size` tokens across `mainSlots` main pages (`Pm` bytes) and `smallSlots` auxiliary pages (`Ps` bytes), so `poolBytes = mainSlots * Pm + smallSlots * Ps`:
```text
limitBytes   = totalGiB * 2^30 * (utilPercent / 100)
rawKvBudget  = limitBytes - worstRankWeightBytes - reserveGiB * 2^30
numBlockIds  = Math.floor(Math.max(0, rawKvBudget) / poolBytes)
allocKvBytes = numBlockIds * poolBytes
```
- **Shared Prefix vs Hit Rate Independence**: Prefill Prefix-Cache hit rate (`APC`) reduces **Prefill compute** (`computed = input - min(input - 1, floor(input * hitRate / 100))`; 100% hit still computes the final token + LM Head!). Decode **physical prefix sharing** reduces **Decode KV block count** (`sharedBlocks + batch * privateBlocks`), NOT Decode attention read traffic! Never conflate the two.

---

## 2. Operator-Level Roofline & Multi-Stream Scheduling

### Never Take a Global Graph Max
Compute `computeSeconds`, `memorySeconds`, and `launchSeconds` **per operator family** $k$, then sum operator durations:
$$t_k = \max\left(\frac{\text{FLOPs}_k}{\text{Peak}_{\text{dtype}} \cdot \eta_{\text{comp}} \cdot \text{occ}(M_k)} + \frac{\text{VecOps}_k}{\text{Peak}_{\text{vec}} \cdot \eta_{\text{comp}}},\; \frac{\text{Bytes}_k}{\text{BW}_{\text{HBM}} \cdot \eta_{\text{mem}}}\right) + \text{Launches}_k \cdot t_{\text{launch}}$$
- **Small-Batch GEMM Occupancy**: $\text{occ}(M) = \min(1, \max(0.12, M / 128))$, where $M$ is effective token rows per GEMM (for grouped MoE GEMM, $M_{\text{cond}} = \text{tokensPerExpert} / \max(p_{\text{active}}, 10^{-12})$).
- **Expected Active Routed Experts**: Under uniform routing of $T_{\text{global}} = \text{batch} \cdot q \cdot \text{DP}$ tokens choosing Top-$K$ out of $E$ experts:
  $$p_{\text{active}} = 1 - \left(1 - \frac{K}{E}\right)^{T_{\text{global}}} = -\text{expm1}\!\left(T_{\text{global}} \cdot \text{log1p}(-K/E)\right)$$
  Active weight HBM read per layer scales by `localExperts * p_active`, while token compute/IO scales by an `imbalance` factor (default `1.1`).

### Collective Communication (Hierarchical Intra-Node + Inter-Node)
For group size $S$, payload $B$ bytes, `ranksPerNode` $R$:
- `local = min(S, R)`, `nodes = ceil(S / R)`, `factor = (kind === 'allreduce' ? 2 : 1)`
- `linkCost(n, bw) = factor * ((n - 1) / n * B / bw + (n - 1) * commLatency)`
- `totalComm = linkCost(local, innerBw) + (nodes > 1 ? linkCost(nodes, outerBw) : 0)`

### MoE Shared-Expert Multi-Stream Critical Path
When shared-expert stream overlaps with `Dispatch → Routed GMM1 → Act → Routed GMM2 → Combine`:
1. Respect event milestones (e.g., `sharedUp` waits for `router` or runs parallel with `topk + dispatch`; `sharedDown` joins after `combineStart`).
2. **Hardware Resource Conservation Floor (Mandatory)**: Concurrent streams share physical Cube/TensorCores and HBM! Clamp the critical path:
   $$t_{\text{MoE}} = \max\left(t_{\text{routedPath}},\; t_{\text{sharedPath}},\; \sum_{i \in \text{MoE}} t_{i,\text{compute}},\; \sum_{i \in \text{MoE}} t_{i,\text{HBM}}\right)$$
   Never grant parallel streams a second copy of chip FLOPs or HBM bandwidth!

### Bounded Hardware Calibration
When fitting analytic predictions $T_{\text{analytic}}$ to measured anchors (`scale >= 0, overhead >= 0`):
- Fit **training anchors only** (keep held-out validation points isolated and report their relative `%` error).
- Clamp every candidate by the ideal hardware lower bound: $T = \max(T_{\text{ideal}}, \text{scale} \cdot T_{\text{analytic}} + \text{overhead})$.
- Do **not** artificially cap batch search at the largest measured batch—allow hardware-modeled search up to memory/SLO boundaries, and clearly label points beyond measured batch range as `Extrapolated`.

---

## 3. First-Token & Disaggregated PD QPS Contracts

- **Pure Prefill (`P`)**: Produces the 1st output token. `P_QPS = DP_P * batch_P / TTFT(batch_P)`.
- **Pure Decode (`D`)**: Prompt KV is assumed ready. Remaining tokens to generate = `O - 1`.
  - If `O === 1`: Decode is `notApplicable` (`D_QPS = null`, `candidates = []`, UI displays `"无需 Decode"`).
  - If `O > 1`: Under speculative cycle `ITL` with average accepted tokens `r = min(O - 1, r_user)` (and verification positions truncated to `min(q_max, O - 1)` for short outputs!):
    $$\text{TPOT} = \frac{\text{ITL}}{r}, \qquad D_{\text{duration}} = (O - 1) \cdot \text{TPOT}, \qquad D_{\text{QPS}} = \frac{\text{DP}_D \cdot \text{batch}_D}{(O - 1) \cdot \text{TPOT}}$$
  - Integrate context growth across `[input, input + O - 1]` using exact closed-form arithmetic series or 3-point Simpson quadrature `(1/6, 4/6, 1/6)`.

---

## 4. The 13-Point `node:vm` Pre-Publish Audit Checklist

Every `tests/*.test.cjs` suite must verify these invariants directly against the built HTML:
1. **Zero Syntax Errors**: Every `<script>` parses cleanly via `new vm.Script(code)` and every `<script type="application/json">` parses via `JSON.parse`.
2. **Checkpoint Byte Reconciliation**: At `DP=1, TP=1, EP=1, casts=false`, summed component bytes match exact checkpoint tensor header totals.
3. **Unit Discipline**: `1.4 TB/s == 1.4e12` (decimal), `1 GiB == 2**30` (binary).
4. **`O = 1` Boundary**: Pure Decode returns `notApplicable: true` with no positive QPS or batch candidates.
5. **Short-Output Speculative Truncation**: At `O = 2`, verification tokens = 1 and draft overhead = 0.
6. **Exact Context Integration**: At `MTP0 / AR`, integrated Decode duration for `O = 1..16` matches explicit token-by-token loop summation to `< 1e-9` relative error.
7. **Prefix Sharing Conservation**: Switching `shared` vs `independent` D prefix changes `kvBytes` by `(B - 1) * sharedBlocks * poolBytes` while keeping `duration` identical.
8. **KV Dtype Consistency**: Memory budget and operator HBM read traffic use the exact same effective `kvDtype`.
9. **Monotonic Peak Memory**: Within any topology, `peakBytes(batch)` is strictly non-decreasing with `batch`, and `peakBytes == weight + reserve + kvBytes + workspace`.
10. **Hardware Floor Invariant**: Calibrated latency is never faster than `ideal` latency (`T_calibrated >= T_ideal`) under identical topology and dtype.
11. **Invalid Input Rejection**: `NaN`, `null`, `Infinity`, `0`, negative numbers, or non-divisible `TP/EP` return `{valid: false, errors: [...]}` cleanly without throwing uncaught exceptions or silently coerced defaults (`|| 0`).
12. **UI Statistical Consistency**: Card headline, candidate table, and SVG plot tooltips display the exact same selected statistic (`mean` vs `worst`) and unit (`ms` vs `s`).
13. **Diagram Geometry**: every node rectangle in the operator graph is disjoint (`w>0, h>0`, no pairwise overlap > 1 px) and stays inside its declared `viewBox`; a runtime-drawn SVG is checked here because the static layout auditor cannot see it.
