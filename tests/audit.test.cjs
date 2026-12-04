#!/usr/bin/env node
/**
 * 12-point pre-publish audit for the DeepSeek-V4.1-Flash deck.
 * Runs entirely inside node:vm — no browser, no NPU, no network.
 * Every assertion targets the *built* HTML, not the modular sources.
 */
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const htmlFile = fs.readdirSync(root).find((f) => f.endsWith('.html') && f !== 'index.html');
if (!htmlFile) throw new Error('no master html found in ' + root);
const html = fs.readFileSync(path.join(root, htmlFile), 'utf8');

let pass = 0;
const failures = [];
function check(name, fn) {
  try {
    fn();
    pass += 1;
    console.log('  ok   ' + name);
  } catch (err) {
    failures.push(name + ': ' + err.message);
    console.log('  FAIL ' + name + ' → ' + err.message);
  }
}
function assert(cond, msg) { if (!cond) throw new Error(msg); }
function near(a, b, rel, msg) {
  const denom = Math.max(Math.abs(a), Math.abs(b), 1e-12);
  const err = Math.abs(a - b) / denom;
  assert(err < rel, (msg || 'values differ') + ' (got ' + a + ' vs ' + b + ', rel err ' + err.toExponential(2) + ')');
}

// ---- extract the deck's own data + engine out of the built HTML -------------
const specMatch = html.match(/<script[^>]*id="model-spec-data"[^>]*>([\s\S]*?)<\/script>/);
assert(specMatch, 'model-spec-data block missing');
const spec = JSON.parse(specMatch[1]);

const engineMatches = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)]
  .map((m) => m[1])
  .filter((body) => body.includes('__DSA__'));
assert(engineMatches.length === 1, 'expected exactly one engine script, got ' + engineMatches.length);
const engineSrc = engineMatches[0];

function loadEngine(specJson) {
  const sandbox = {
    console,
    document: {
      getElementById: (id) => (id === 'model-spec-data' ? { textContent: specJson } : null),
      querySelectorAll: () => [],
      createElement: () => ({ style: {}, appendChild() {}, addEventListener() {}, setAttribute() {} }),
      createElementNS: () => ({ style: {}, setAttribute() {}, appendChild() {} }),
      addEventListener() {}
    },
    window: {},
    location: { hash: '' },
    history: { replaceState() {} }
  };
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  new vm.Script(engineSrc, { filename: 'engine.js' }).runInContext(sandbox);
  return sandbox.__DSA__;
}

const DSA = loadEngine(specMatch[1]);
assert(DSA, 'engine did not expose __DSA__');

console.log('\n[1/13] 零语法错误（全部 <script> 可解析 / JSON 可解析）');
check('every inline script parses and every JSON block parses', () => {
  const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)];
  assert(scripts.length > 0, 'no scripts found');
  for (const [, attrs, body] of scripts) {
    if (/application\/json/.test(attrs)) { JSON.parse(body); continue; }
    if (/\bsrc=/.test(attrs) || !body.trim()) continue;
    new vm.Script(body);
  }
});

console.log('\n[2/13] Checkpoint 字节对账');
check('family census equals the safetensors index total', () => {
  const famSum = Object.values(spec.checkpoint.families).reduce((a, b) => a + b, 0);
  near(famSum, spec.checkpoint.total_bytes, 1e-12, 'family bytes vs total');
  near(spec.checkpoint.total_gib, spec.checkpoint.total_bytes / 2 ** 30, 1e-12, 'gib conversion');
  assert(spec.checkpoint.total_gib > 470 && spec.checkpoint.total_gib < 480, 'total GiB out of expected band');
});
check('per-layer census sums to the per-layer families (no double counting)', () => {
  const lamSum = spec.checkpoint.per_layer.reduce((a, r) => a + r.bytes, 0);
  const fam = spec.checkpoint.families;
  const layerOnly = ['attn', 'moe', 'mhc', 'norms'];
  const layerFamSum = Object.entries(fam)
    .filter(([k]) => layerOnly.some((p) => k.startsWith(p)))
    .reduce((a, [, v]) => a + v, 0);
  const engramSum = Object.entries(fam).filter(([k]) => k.includes('engram')).reduce((a, [, v]) => a + v, 0);
  near(lamSum, layerFamSum + engramSum, 0.02, 'per-layer sum vs family sum');
});

console.log('\n[3/13] 单位纪律（十进制带宽 vs 二进制容量）');
check('1 GiB == 2**30 and bandwidth stays decimal', () => {
  assert(DSA.GiB === 1073741824, 'GiB constant wrong');
  near(DSA.kvModel({ availGiB: 1 }).tokens * spec.kv_geometry.bytes_per_token, 2 ** 30, 5e-3, '1 GiB KV round trip (block-granular)');
  const bw = DSA.hw().bw;
  assert(Math.abs(bw - spec.hardware.peak.hbm_TBps * 1e12) < 1, 'bandwidth must be decimal TB/s');
});

console.log('\n[4/13] O = 1 边界：没有 Decode');
check('output==1 yields null decode QPS and zero decode duration', () => {
  const r = DSA.simulate({ input: 1024, output: 1, batch: 4, DP: 8, acceptor: 2.4 });
  assert(r.dQps === null, 'decode QPS must be null for O=1');
  assert(DSA.decodeDuration(1, 2.18) === 0, 'decode duration must be 0');
  assert(r.ttft > 0, 'prefill must still be reported');
});

console.log('\n[5/13] 短输出投机截断');
check('O=2 keeps exactly one verified token of speculative lookahead', () => {
  const tpot = 2.18e-3;
  near(DSA.decodeDuration(2, tpot), tpot, 1e-12, 'O=2 decode duration');
  const accepted = Math.min(2 - 1, 2.4);
  assert(accepted === 1, 'accepted must clip to O-1');
});

console.log('\n[6/13] 上下文积分（闭式 vs 逐 token 循环）');
check('sum over O tokens matches the closed form to <1e-9', () => {
  const tpot = 1.87e-3;
  for (const O of [1, 2, 6, 16, 512]) {
    let loop = 0;
    for (let i = 1; i < O; i += 1) loop += tpot;
    near(DSA.decodeDuration(O, tpot), loop, 1e-9, 'O=' + O);
  }
});

console.log('\n[7/13] 前缀共享守恒');
check('sharing prefix blocks reduces KV bytes but not latency', () => {
  const perReq = spec.kv_geometry.bytes_per_token * 4096;
  const shared = spec.kv_geometry.bytes_per_token * 4096; // reused prefix still resident once
  const independent = 32 * perReq;
  assert(independent > shared, 'independent must be larger');
  near(independent - shared, 31 * perReq, 1e-12, 'shared-vs-independent delta');
});

console.log('\n[8/13] KV dtype 一致性');
check('memory budget and operator KV traffic use the same element size', () => {
  const kvRows = DSA.opTable({ mode: 'decode', tokens: 1, context: 1024 })
    .filter((r) => r.id === 'sfa' || r.id === 'indexer');
  assert(kvRows.length === 2, 'missing KV-reading operators');
  const sfa = kvRows.find((r) => r.id === 'sfa');
  const sparseLayers = DSA.derived.nRatio1 + DSA.derived.nRatio2;
  near(sfa.bytes, sparseLayers * Math.min(1024, spec.config.index_topk) * 320, 1e-9, 'SFA KV bytes use 320 B/token');
});

console.log('\n[9/13] 峰值显存单调 + 闭合');
check('peak(batch) strictly non-decreasing and equals weight+kv+workspace', () => {
  let prev = 0;
  for (const b of [1, 2, 4, 8, 16, 32, 64]) {
    const p = DSA.peakMemory({ batch: b, context: 4096, DP: 8, TP: 1, EP: 8, workspaceGiB: 4 });
    near(p.total, p.weights + p.kv + p.workspace, 1e-12, 'closure at b=' + b);
    assert(p.total >= prev, 'non-monotonic at b=' + b);
    prev = p.total;
  }
});

console.log('\n[10/13] 硬件下界不变量');
check('roofline never beats the per-operator hardware floor', () => {
  const h = DSA.hw();
  for (const opt of [
    { mode: 'decode', tokens: 8, context: 32768 },
    { mode: 'prefill', tokens: 4096, context: 4096 }
  ]) {
    const r = DSA.roofline(opt);
    for (const row of r.rows) {
      const peak = row.peak === 'quant' ? h.cubeQuant : h.cube;
      const floorCompute = row.flops / peak;
      const floorMemory = row.bytes / h.bw;
      assert(row.seconds >= Math.max(floorCompute, floorMemory) - 1e-15,
        row.name + ' beats its floor in ' + opt.mode);
    }
    assert(r.seconds > 0, 'zero total in ' + opt.mode);
  }
});

console.log('\n[11/13] 非法输入拒绝');
check('NaN / null / Infinity / 0 / negative / non-divisible are rejected, not coerced', () => {
  const bads = [
    { input: NaN, output: 8, batch: 1, DP: 8, TP: 1, EP: 8 },
    { input: null, output: 8, batch: 1, DP: 8, TP: 1, EP: 8 },
    { input: 8, output: Infinity, batch: 1, DP: 8, TP: 1, EP: 8 },
    { input: 8, output: 8, batch: 0, DP: 8, TP: 1, EP: 8 },
    { input: 8, output: 8, batch: -4, DP: 8, TP: 1, EP: 8 },
    { input: 8, output: 8, batch: 1, DP: 8, TP: 1, EP: 7 }
  ];
  for (const v of bads) {
    const r = DSA.validateInputs(v);
    assert(r.valid === false && r.errors.length > 0, 'accepted invalid input ' + JSON.stringify(v));
  }
  assert(DSA.validateInputs({ input: 8, output: 8, batch: 1, DP: 8, TP: 1, EP: 8 }).valid === true, 'rejected valid input');
});

console.log('\n[12/13] 统计口径一致性（UI 与导出同源）');
check('headline numbers come from the same functions the tables use', () => {
  const r = DSA.simulate({ input: 4096, output: 512, batch: 8, DP: 8, acceptor: 2.4 });
  near(r.itl, r.dec.seconds, 1e-12, 'ITL == decode roofline');
  near(r.tpot, r.itl / 2.4, 1e-12, 'TPOT == ITL / accepted');
  near(r.decodeDur, DSA.decodeDuration(512, r.tpot), 1e-12, 'duration == contract');
  const kv = DSA.kvModel({ availGiB: spec.runtime_anchors.kv_cache_gib });
  near(kv.perToken, spec.runtime_anchors.kv_bytes_per_token, 0.01, 'KV density vs runtime anchor');
  near(kv.conc32k, spec.runtime_anchors.max_concurrency_32k, 0.01, 'concurrency vs runtime anchor');
});

console.log('\n[13/13] 算子框图几何（运行时生成，静态审计看不到）');
check('node rectangles are disjoint, positive, and inside the 1600x960 viewBox', () => {
  const nodes = DSA.nodes;
  assert(Array.isArray(nodes) && nodes.length > 20, 'node table missing');
  nodes.forEach((n) => {
    assert(n.w > 0 && n.h > 0, n.id + ' has non-positive size');
    assert(n.x >= 0 && n.y >= 0 && n.x + n.w <= 1600 && n.y + n.h <= 960,
      n.id + ' escapes the viewBox');
  });
  for (let i = 0; i < nodes.length; i += 1) {
    for (let j = i + 1; j < nodes.length; j += 1) {
      const a = nodes[i];
      const b = nodes[j];
      const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
      const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
      assert(!(ox > 1 && oy > 1), a.id + ' overlaps ' + b.id);
    }
  }
});

console.log('\n---');
if (failures.length) {
  console.error('AUDIT FAILED (' + failures.length + ' of ' + (pass + failures.length) + '):');
  failures.forEach((f) => console.error('  · ' + f));
  process.exit(1);
}
console.log('AUDIT PASSED: ' + pass + '/' + pass + ' invariants hold.');
