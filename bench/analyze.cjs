#!/usr/bin/env node
/**
 * Compare measured DSV4.1 serving numbers against the deck's analytic Roofline.
 *
 *   node bench/analyze.cjs bench/results_v2.json [--label "spec5 + kv pool"]
 *
 * Emits a markdown comparison table plus the JSON block the deck embeds.
 * MFU/MBU are *estimated*: FLOPs/bytes come from the checkpoint census, time
 * comes from the measurement, peak comes from the micro-benchmarks.
 */
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const specJson = fs.readFileSync(path.join(root, 'data/model-spec.json'), 'utf8');
const engineSrc = fs.readFileSync(path.join(root, 'src', 'engine.js'), 'utf8');

const sandbox = {
  console,
  document: { getElementById: (id) => (id === 'model-spec-data' ? { textContent: specJson } : null) },
  window: {}
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
new vm.Script(engineSrc).runInContext(sandbox);
const DSA = sandbox.__DSA__;
const SPEC = DSA.SPEC;
const D = DSA.derived;
const HW = SPEC.hardware;
const GiB = 2 ** 30;

const CUBE = HW.peak.cube_fp8_TFLOPS * 1e12;   // 846 TFLOPS measured
const BW = HW.peak.hbm_TBps * 1e12;            // 3.2 TB/s measured sustained copy
const RANKS = SPEC.hardware.count;

// ---- per-rank bytes streamed per decode step (checkpoint census, not guesses)
const fam = SPEC.checkpoint.families;
const sum = (keys) => keys.reduce((a, k) => a + (fam[k] || 0), 0);
const attnBytes = Object.entries(fam)
  .filter(([k]) => k.startsWith('attn.') || k === 'norms' || k === 'mhc')
  .reduce((a, [, v]) => a + v, 0);
const bytesPerStep = {
  attention: attnBytes,
  sharedExpert: fam['moe.shared'],
  lmHead: fam['head'],
  router: fam['moe.gate'],
  experts: fam['moe.experts'] * (D.K / D.E) / 8,
  mtp: fam.mtp / 8
};
const stepBytes = Object.values(bytesPerStep).reduce((a, b) => a + b, 0);

function predict(sc) {
  const B = sc.concurrency;
  const P = sc.prompt_tokens_actual || sc.prompt_tokens_requested;
  const O = sc.output_tokens;
  const busy = Math.min(RANKS, B);
  if (sc.mode === 'prefill') {
    // DP8 spreads concurrent requests over ranks: each rank prefills ceil(B/8) prompts
    const perRankReqs = Math.max(1, Math.ceil(B / RANKS));
    const r = DSA.roofline({ mode: 'prefill', tokens: P * perRankReqs, context: P });
    return { kind: 'prefill', simSeconds: r.seconds + 0.003, busy, perRankReqs };
  }
  const perRank = Math.max(1, Math.ceil(B / RANKS));
  const r = DSA.roofline({ mode: 'decode', tokens: perRank, context: P + O / 2 });
  return { kind: 'decode', simStep: r.seconds, perRank, busy };
}

function pct(x) { return x == null ? '—' : (100 * x).toFixed(1) + '%'; }
function ms(x) { return x == null ? '—' : x.toFixed(2); }

const rows = [];
const json = [];
for (const sc of JSON.parse(fs.readFileSync(process.argv[2], 'utf8'))) {
  const p = predict(sc);
  const ttft = sc.ttft_ms.mean;
  const tpot = sc.tpot_ms.mean;
  const drafts = sc.spec.drafts || 0;
  const tps = sc.spec.accepted_per_draft != null ? sc.spec.accepted_per_draft + 1 : 1;
  const stepsPerReq = drafts > 0 ? drafts / sc.concurrency : null;
  const wall = sc.wall_s * 1000;
  const decodeMs = Math.max(1, wall - ttft);   // exclude TTFT: MFU/MBU describe the decode loop only
  const stepMs = stepsPerReq ? (wall - ttft) / stepsPerReq : null;
  const outTokens = sc.concurrency * sc.output_tokens;

  const entry = {
    mode: sc.mode, concurrency: sc.concurrency, prompt: sc.prompt_tokens_actual || sc.prompt_tokens_requested,
    output: sc.output_tokens,
    measured: {
      ttftMs: ttft, tpotMs: tpot, stepMs,
      tokensPerStep: tps,
      outputTokPerS: sc.output_tokens_per_s,
      acceptance: sc.spec.acceptance_rate,
      acceptedPerDraft: sc.spec.accepted_per_draft
    },
    simulated: {
      ttftMs: p.kind === 'prefill' ? p.simSeconds * 1e3 : null,
      stepMs: p.kind === 'decode' ? p.simStep * 1e3 : null,
      perRankBatch: p.perRank || null
    }
  };

  // MFU / MBU
  const usefulFlops = outTokens * D.flopsPerToken;
  const peakFlops = CUBE * p.busy;
  if (sc.mode === 'decode' && stepsPerReq) {
    const stepsPerRank = drafts / p.busy;
    const bytes = stepsPerRank * stepBytes;          // per active rank
    entry.mfu = usefulFlops / (decodeMs / 1000) / peakFlops;
    entry.mbu = bytes / (decodeMs / 1000) / BW;      // per-rank bandwidth vs per-rank peak
    entry.bytesPerStepGiB = stepBytes / GiB;
    entry.bandwidthGBps = bytes / (decodeMs / 1000) / 1e9;
  } else {
    const prefillFlops = (sc.prompt_tokens_actual || sc.prompt_tokens_requested) * sc.concurrency * D.flopsPerToken;
    entry.mfu = prefillFlops / (ttft / 1000) / peakFlops;
    entry.mbu = null;
  }
  entry.ratio = {
    ttft: entry.simulated.ttftMs ? ttft / entry.simulated.ttftMs : null,
    step: entry.simulated.stepMs && stepMs ? stepMs / entry.simulated.stepMs : null,
    tpot: entry.simulated.stepMs && stepMs ? tpot / (entry.simulated.stepMs / tps) : null
  };
  rows.push(entry);
  json.push(entry);
}

const label = (() => {
  const i = process.argv.indexOf('--label');
  return i > 0 ? process.argv[i + 1] : '';
})();

console.log(`\n### 实测 vs 仿真 ${label ? '— ' + label : ''}\n`);
console.log('| 场景 | conc | 实测 TTFT | 仿真 TTFT | 倍数 | 实测 step | 仿真 step | 倍数 | tok/step | 实测 TPOT | MFU | 估算 MBU |');
console.log('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
for (const r of rows) {
  const isP = r.mode === 'prefill';
  console.log([
    isP ? 'prefill' : 'decode',
    r.concurrency,
    ms(r.measured.ttftMs) + ' ms',
    isP ? ms(r.simulated.ttftMs) + ' ms' : '—',
    isP ? r.ratio.ttft.toFixed(2) + '×' : '—',
    isP ? '—' : ms(r.measured.stepMs) + ' ms',
    isP ? '—' : ms(r.simulated.stepMs) + ' ms',
    isP ? '—' : r.ratio.step.toFixed(2) + '×',
    isP ? '—' : r.measured.tokensPerStep.toFixed(2),
    isP ? '—' : ms(r.measured.tpotMs) + ' ms',
    pct(r.mfu),
    r.mbu == null ? '—' : pct(r.mbu)
  ].join(' | ').replace(/^/, '| ').replace(/$/, ' |'));
}
console.log('\nper-rank bytes streamed per decode step: ' + (stepBytes / GiB).toFixed(2) + ' GiB');
for (const [k, v] of Object.entries(bytesPerStep)) console.log(`  ${k.padEnd(14)} ${(v / GiB).toFixed(3)} GiB`);

const out = process.argv[process.argv.indexOf('--out') + 1];
if (out && out !== 'undefined') {
  fs.writeFileSync(path.resolve(out), JSON.stringify(json, null, 1));
  console.log('\nwrote ' + out);
}
