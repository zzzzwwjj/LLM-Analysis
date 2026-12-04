# Architecture, Visual System & UI Specification

Reference manual for crafting publication-grade LLM systems interactive HTML+SVG decks at or above the `LLM-Analysis` standard.

---

## 1. Viewport Shell & Hybrid SVG/`foreignObject` Layout

Use a full-viewport `deck-shell` with a persistent top navigation bar (`deck-bar`) and switchable `.deck-slide` panels controlled by `hidden` attributes and `location.hash`:

```html
<main class="deck-shell">
  <nav class="deck-bar" aria-label="文档页签">
    <label class="model-choice">模型
      <select id="simulation-model"><option value="primary">Model A</option></select>
    </label>
    <div class="deck-tabs" role="tablist">
      <button role="tab" aria-selected="true" data-page="operators">1 · 算子框图</button>
      <button role="tab" aria-selected="false" data-page="cache">2 · KV cache 分组</button>
      <button role="tab" aria-selected="false" data-page="weights">3 · 显存计算器</button>
      <button role="tab" aria-selected="false" data-page="performance">4 · 纯 P / 纯 D 仿真</button>
      <button role="tab" aria-selected="false" data-page="curves">5 · 实测曲线对比</button>
      <button role="tab" aria-selected="false" data-page="timeline">6 · 核内流水线</button>
      <button role="tab" aria-selected="false" data-page="provenance">7 · 口径与来源</button>
    </div>
    <div id="page-Contextual-controls"><!-- Per-tab presets / view toggles / JSON export --></div>
  </nav>
  <div class="deck-stage">
    <!-- Fixed-aspect 1600x960 SVG slides OR scrollable document slides -->
  </div>
</main>
```

### Two Slide Modes (Choose Per Tab)
1. **Fixed-Ratio Systems Canvas (`1600 × 960` SVG)**:
   - Ideal for **Tab 1 (Operators)**, **Tab 2 (KV Cache Matrix)**, **Tab 3 (Memory Calculator)**, and **Tab 4 (PD Simulator)**.
   - Wrap dense forms/cards inside `<svg viewBox="0 0 1600 960"><foreignObject x="24" y="16" width="1552" height="928">...</foreignObject></svg>`. This guarantees crisp proportional scaling across 13" laptops, 4K monitors, and landscape PDF prints without layout reflow bugs.
2. **Scrollable Long-Form Figure Deck (`overflow: auto; max-width: 1500px`)**:
   - Ideal for **Tab 5 (Multi-Batch Top-16 Operator & ITL Curves)**, **Tab 6 (Kernel Benchmarks + PipeTimeline)**, and **Tab 7 (Provenance Index)**.
   - Set `#curves-page { display: block; overflow: auto; padding: 24px 28px; scrollbar-gutter: stable; }`.

### Landscape PDF Print Support (Mandatory)
Always include `@media print` rules so researchers can `Ctrl+P` the entire interactive deck into a multi-page landscape slide PDF:
```css
@media print {
  @page { size: landscape; margin: 0; }
  html, body { height: auto; overflow: visible; background: #07111b; }
  .deck-shell { position: static; display: block; }
  .deck-bar, dialog { display: none !important; }
  .deck-stage { position: static; }
  .deck-slide, .deck-slide[hidden] {
    position: relative; display: block !important;
    width: 100vw; height: 100vh; padding: 0;
    break-after: page; page-break-after: always;
  }
}
```

---

## 2. Scientific Dark Palette & Semantic Color Coding

Maintain strict semantic consistency across every diagram, wire, badge, and chart:

```css
:root {
  --bg: #07111b;       /* Deep abyssal background */
  --panel: #0c1a26;    /* Elevated card/panel fill */
  --stroke: #29445a;   /* Hairline panel border */
  --text: #edf6fb;     /* Primary high-contrast ink */
  --muted: #8ea7b9;    /* Secondary captions & units */
  --cyan: #36d8d2;     /* Prefill / Active selection / KV headroom */
  --blue: #58aaff;     /* Activation tensors / Linear attention (KDA/SSM) */
  --violet: #a77bff;   /* KV Cache / State tensors / Sparse or MLA attention */
  --amber: #ffc066;    /* Weights / Gates / MoE routed experts / Highlighted numbers */
  --pink: #ff73aa;     /* Decode / Speculative MTP or DSpark loop */
  --green: #62d993;    /* Collective communication (AllReduce/AllToAll/SP) / Indices / Audit links */
  --bad: #ff8c8c;      /* Out-of-memory / Violated SLO / Unverified warning */
}
```

### Typography Rules
- **Prose & Labels**: `"Segoe UI", "Microsoft YaHei", system-ui, sans-serif`
- **Shapes, Byte Counts, Latency, Formulas & SHA Hashes**: `Consolas, "Cascadia Code", ui-monospace, monospace` with `font-variant-numeric: tabular-nums` so numbers align vertically in tables and live calculators.

---

## 3. Interactive Component Patterns (Equal or Higher Level)

1. **Disjoint Orthogonal Wire Routing with Halo & Continuation Ports (Tab 1)**:
   - Draw a dark `<path class="df-halo" stroke="#07111b" stroke-width="4"/>` underneath every `<path class="df-wire"/>` so crossing wires remain visually distinct.
   - Use dashed strokes for conditional edges (`stroke-dasharray: 7 3`), metadata (`2 4`), and state/residual bypasses (`8 3`).
   - Avoid spaghetti crossings on complex graphs by using numbered continuation ports (`[1] → [1]`) and collision-checked label bounding boxes.
   - Bottom detail drawer (`df-detail`) uses a 4-column grid when weights exist: **Inputs | Outputs/Consumers | Weight Matrices (with `<dialog>` expander) | Mathematical Formula + Source Link**.

2. **Model Facts Ribbon (Top of Tab 1)**:
   - Place a compact 4-KPI `.model-facts` bar above the diagram (`Backbone Params`, `Active Params / Token`, `Layer & Hidden Topology`, `MoE & Max Context`), with an expandable `<details>` table reconciling exact checkpoint tensor counts, quantization dtypes, and shared-weight deduplication.

3. **Interactive SVG Curve Inspector (Upgrade over Static `<img>` SVGs on Tab 5)**:
   - Whenever raw curve series data is available, render interactive inline `<svg>` charts (or attach a synchronized hover crosshair overlay + legend series toggle + batch slider inspector) in addition to offering standalone vector `.svg` and `.csv` download links.
   - Always draw horizontal/vertical constraint waterlines (e.g., `ITL = 100 ms` or `TPOT = 20 ms` dashed amber line, memory ceiling vertical marker) and star markers (`★`) on measured calibration anchors vs extrapolated points.

4. **7-Lane Hardware `PipeTimeline` Viewer (Tab 6)**:
   - Plot hardware execution engines on a shared microsecond (`µs`) horizontal axis (e.g., Ascend `AIC·MTE2`, `AIC·MTE1`, `AIC·Cube`, `AIC·FIX`, `AIV·MTE2`, `AIV·Vector`, `AIV·MTE3`, or NVIDIA `TMA/Copy`, `WGMMA/TensorCore`, `CUDA/SIMT`, `NVLink`).
   - Provide preset zoom buttons (`Full Kernel`, `Input Proj`, `Compute/Memory Overlap`, `Output Proj`) + a `<input type="range">` pan slider + click-to-inspect interval details (`start µs`, `end µs`, `duration`, `source operation`).

---

## 4. Offline `file://` Synchronous Data Asset Pattern

Browsers block `fetch('./data/foo.json')` on `file://` URLs. Use two mechanisms only:
1. **Inline JSON (`< 100 KB`)**:
   ```html
   <script id="pd-data" type="application/json">{"devices":[...]}</script>
   ```
2. **External Synchronous JS Wrapper (`100 KB – 950 KB`)**:
   Generated automatically by `scripts/build_and_verify.cjs` from `data/*.bundle.json`:
   ```js
   (() => {
     const node = document.createElement('script');
     node.id = "cache-data";
     node.type = "application/json";
     node.textContent = JSON.stringify({...});
     document.currentScript.before(node);
   })();
   ```
   Loaded via `<script id="cache-data-loader" src="data/cache-data.js"></script>` before the runtime script. Works identically on `https://*.github.io` and local `file://` double-click, with zero async race conditions and every file kept `< 1 MB`.
