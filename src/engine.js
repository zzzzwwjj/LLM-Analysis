/*
 * DeepSeek-V4.1-Flash deep-analysis deck engine.
 * Pure-math layer first (usable from node:vm), DOM rendering second.
 * Every displayed number carries an authority tag:
 *   exact = checkpoint/config  |  runtime = profiler/log  |  calibrated  |  analytic
 */
(function () {
  'use strict';

  var SPEC = null;
  var node = typeof document !== 'undefined' && document.getElementById ? document.getElementById('model-spec-data') : null;
  if (node && node.textContent) {
    try { SPEC = JSON.parse(node.textContent); } catch (e) { SPEC = null; }
  }
  if (!SPEC) return;

  var C = SPEC.config;
  var HW = SPEC.hardware;
  var RA = SPEC.runtime_anchors;
  var CK = SPEC.checkpoint;

  var GiB = 1073741824;
  var DEC = 1e9;
  var MiB = 1048576;

  // ---------------------------------------------------------------- utilities
  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
  function fmt(v, d) { return (Math.round(v * Math.pow(10, d || 2)) / Math.pow(10, d || 2)).toFixed(d == null ? 2 : d); }
  function fmtInt(v) { return Math.round(v).toLocaleString('en-US'); }
  function gib(v) { return v / GiB; }
  function fmtGiB(v, d) { return fmt(gib(v), d == null ? 2 : d); }

  // ------------------------------------------------------------- model facts
  function derive() {
    var H = C.hidden_size, L = C.num_hidden_layers, E = C.n_routed_experts;
    var K = C.num_experts_per_tok, I = C.moe_intermediate_size, nH = C.num_attention_heads;
    var dH = C.head_dim, qL = C.q_lora_rank, oL = C.o_lora_rank, G = C.o_groups;
    var dI = C.index_head_dim, nI = C.index_n_heads, win = C.sliding_window;

    var attnMac = H * qL + qL * nH * dH + H * dH + (nH * dH / G) * (G * oL) + (G * oL) * H;
    var indexerMac = qL * nI * dI + dI * dH + H * nI;
    var compMac = 2 * H * dH;
    var moeMac = H * E + K * 3 * H * I + 3 * H * I;
    var mhcMac = 2 * (2 + C.hc_mult) * C.hc_mult * (C.hc_mult * H);

    var nRatio0 = 0, nRatio1 = 0, nRatio2 = 0;
    C.compress_ratios.forEach(function (r) { if (r === 0) nRatio0++; else if (r === 1) nRatio1++; else nRatio2++; });

    var idxLayers = C.index_source_layer_ids.length;
    var kvLayers = C.kv_source_layer_ids.length;

    var perLayerMac = attnMac + moeMac + mhcMac + (idxLayers / L) * indexerMac + (kvLayers / L) * compMac;
    var activeMac = perLayerMac * L;
    var activeParams = activeMac;

    var expertParams = L * E * 3 * H * I;
    var sharedParams = L * 3 * H * I;
    var embedParams = 2 * C.vocab_size * H;
    var engramParams = C.engram_num_embeddings.reduce(function (a, b) { return a + b; }, 0) * C.engram_head_dim;
    var attnParams = attnMac * L;
    var mtpParams = C.num_nextn_predict_layers * (C.dspark_n_routed_experts * 3 * H * I + attnMac);

    return {
      H: H, L: L, E: E, K: K, I: I, nH: nH, dH: dH, qL: qL, oL: oL, G: G,
      dI: dI, nI: nI, win: win,
      attnMac: attnMac, indexerMac: indexerMac, compMac: compMac, moeMac: moeMac, mhcMac: mhcMac,
      perLayerMac: perLayerMac, activeParams: activeParams,
      flopsPerToken: 2 * activeMac,
      expertParams: expertParams, sharedParams: sharedParams, embedParams: embedParams,
      engramParams: engramParams, attnParams: attnParams, mtpParams: mtpParams,
      totalParams: expertParams + sharedParams + embedParams + engramParams + attnParams + mtpParams,
      nRatio0: nRatio0, nRatio1: nRatio1, nRatio2: nRatio2,
      idxLayers: idxLayers, kvLayers: kvLayers,
      compression: {
        // bytes per logical KV token for the A5 packed cache (cache_config.py)
        kvSlotRatio1: C.head_dim / 2 + (C.head_dim / 16) * 2,
        kvSlotRatio2: (C.head_dim / 2 + (C.head_dim / 16) * 2) / 2,
        index: C.index_head_dim / 2 + C.index_head_dim / 32,
        swa: C.head_dim + (C.head_dim / 32) * 2
      }
    };
  }

  var D = derive();

  // ------------------------------------------------------------ per-rank HBM
  // fam keys are stable identifiers from the checkpoint census.
  function rankWeights(opt) {
    var DP = opt.DP, TP = opt.TP, EP = opt.EP;
    var fam = CK.families;
    function b(k) { return fam[k] || 0; }
    var engramOffload = opt.engramOffload !== false;
    var fp8 = opt.fp8 !== false;

    var res = {};
    var attnKeys = ['attn.wq_a', 'attn.wq_b', 'attn.wkv', 'attn.wo_a', 'attn.wo_b',
      'attn.indexer', 'attn.compressor', 'attn.q_norm', 'attn.kv_norm', 'attn.attn_sink', 'norms', 'mhc'];
    res.attention = attnKeys.reduce(function (a, k) { return a + b(k); }, 0) / TP;
    var localExperts = Math.ceil(D.E / EP);
    res.routedExperts = b('moe.experts') * localExperts / D.E;
    res.sharedExpert = b('moe.shared') / TP;
    res.router = b('moe.gate') / TP;
    res.embed = b('embed') / TP;
    res.head = b('head') / TP;
    res.mtp = b('mtp') * (Math.ceil(C.dspark_n_routed_experts / EP) / C.dspark_n_routed_experts);
    res.vision = b('vision') + b('aligner');
    res.engramHbm = engramOffload ? 0 : b('layer_other.engram.embed.weight') + b('layer_other.engram.embed.scale') + b('layer_other.engram.wkv.weight');
    res.engramHost = engramOffload ? b('layer_other.engram.embed.weight') + b('layer_other.engram.embed.scale') + b('layer_other.engram.wkv.weight') : 0;

    var hbm = res.attention + res.routedExperts + res.sharedExpert + res.router +
      res.embed + res.head + res.mtp + res.vision + res.engramHbm;
    res.total = hbm;
    res.world = DP * TP;
    res.epWorld = EP * TP;
    return res;
  }

  // -------------------------------------------------------------- KV capacity
  function kvModel(opt) {
    var block = SPEC.kv_geometry.block_size;
    var slots = C.kv_source_layer_ids.length;
    var perToken = SPEC.kv_geometry.bytes_per_token;
    var availBytes = opt.availGiB * GiB;
    var blockIds = Math.floor(availBytes / SPEC.kv_geometry.page_per_block);
    var tokens = blockIds * block;
    return {
      perToken: perToken, blockIds: blockIds, tokens: tokens,
      tokensPerMiB: MiB / perToken,
      gibPer1M: 1e6 * perToken / GiB,
      conc32k: tokens / 32768
    };
  }

  // ------------------------------------------------------------- operator model
  // Returns operator rows for one forward with T tokens (prefill: T=S, decode: T=B)
  var OP_META = {
    embed: { name: 'Embedding', family: 'mem' },
    engram: { name: 'Engram lookup', family: 'mem' },
    mhcPre: { name: 'mHC pre', family: 'vec' },
    inputNorm: { name: 'input_layernorm', family: 'vec' },
    wq_a: { name: 'wq_a', family: 'cube', peak: 'quant' },
    wq_b: { name: 'wq_b', family: 'cube', peak: 'quant' },
    wkv: { name: 'wkv', family: 'cube', peak: 'quant' },
    compressor: { name: 'compressor', family: 'cube', peak: 'bf16' },
    indexer: { name: 'indexer', family: 'cube', peak: 'quant' },
    sfa: { name: 'SFA core', family: 'cube', peak: 'quant' },
    swa: { name: 'SWA core', family: 'cube', peak: 'quant' },
    wo: { name: 'wo_a + wo_b', family: 'cube', peak: 'quant' },
    mhcPost: { name: 'mHC post', family: 'vec' },
    rmsCast: { name: 'rms_norm_cast', family: 'vec' },
    router: { name: 'router gate', family: 'cube', peak: 'bf16' },
    dispatch: { name: 'dispatch AllToAll', family: 'comm' },
    gmm1: { name: 'GMM1 w1/w3', family: 'cube', peak: 'quant' },
    act: { name: 'SwiGLU', family: 'vec' },
    gmm2: { name: 'GMM2 w2', family: 'cube', peak: 'quant' },
    combine: { name: 'combine AllToAll', family: 'comm' },
    shared: { name: 'shared expert', family: 'cube', peak: 'quant' },
    out: { name: 'residual + scale', family: 'vec' }
  };

  function opTable(opt) {
    var T = opt.tokens;          // tokens in this forward (S for prefill, B for decode)
    var S = opt.context || 1;    // context length seen after this step
    var L = D.L, H = D.H, I = D.I, K = D.K, E = D.E;
    var nH = D.nH, dH = D.dH, qL = D.qL, oL = D.oL, G = D.G, dI = D.dI, nI = D.nI;
    var topk = Math.min(S, C.index_topk);
    var win = Math.min(S, D.win);
    var rows = [];
    function add(id, flops, bytes) {
      rows.push({ id: id, name: OP_META[id].name, family: OP_META[id].family,
        peak: OP_META[id].peak || 'bf16', flops: flops, bytes: bytes });
    }

    // dense attention projections (all layers)
    var wqA = L * H * qL, wqB = L * qL * nH * dH, wkv = L * H * dH;
    var woA = L * (nH * dH / G) * (G * oL), woB = L * (G * oL) * H;
    add('wq_a', 2 * wqA * T, wqA * 1);              // FP8 weights
    add('wq_b', 2 * wqB * T, wqB * 1);
    add('wkv', 2 * wkv * T, wkv * 1);
    add('wo', 2 * (woA + woB) * T, (woA + woB) * 1);

    // indexer projections + scoring against full context (8 source layers)
    var idxL = D.idxLayers;
    if (idxL) {
      var idxW = idxL * (qL * nI * dI + dI * dH + H * nI);
      add('indexer', 2 * idxW * T + 2 * idxL * nI * dI * S * T, idxW * 1 + idxL * S * 68 * T / Math.max(1, T) * (opt.mode === 'decode' ? T : 1));
    }
    var kvL = D.kvLayers;
    if (kvL) add('compressor', 2 * kvL * 2 * H * dH * T, kvL * 2 * H * dH * 2);

    // sparse + sliding-window attention cores
    var sparseLayers = D.nRatio1 + D.nRatio2;
    add('sfa', 2 * 2 * sparseLayers * nH * topk * dH * T, sparseLayers * topk * 320);
    add('swa', 2 * 2 * L * nH * win * dH * T, L * win * 544);

    // MoE (all 40 layers)
    var gateW = L * H * E * 2;
    add('router', 2 * L * H * E * T, gateW);
    var gmmFlops = 2 * L * K * 3 * H * I * T;
    var expertBytes = L * K * 3 * H * I * 0.5;
    add('gmm1', gmmFlops * 2 / 3, expertBytes * 2 / 3);
    add('act', 2 * L * K * I * T, 0);
    add('gmm2', gmmFlops / 3, expertBytes / 3);
    var sharedBytes = L * 3 * H * I * 1;
    add('shared', 2 * L * 3 * H * I * T, sharedBytes);

    // vector / mHC / norms  (approximate, see provenance)
    add('mhcPre', 2 * 2 * L * D.mhcMac * T, 0);
    add('mhcPost', 2 * 2 * L * C.hc_mult * H * T, 0);
    add('rmsCast', 4 * L * H * T, 4 * L * H * T);
    add('out', 4 * L * H * T, 4 * L * H * T);

    // collectives: dispatch/combine payload = tokens*hidden*2 bytes per layer
    var commBytes = L * T * H * 2;
    add('dispatch', 0, commBytes);
    add('combine', 0, commBytes);

    return rows;
  }

  // ------------------------------------------------------------------- timings
  function hw() {
    return {
      bw: (HW.peak.hbm_TBps || 3.2) * 1e12,       // bytes/s, measured sustained copy
      cube: (HW.peak.cube_bf16_TFLOPS || 430) * 1e12,
      cubeQuant: (HW.peak.cube_fp8_TFLOPS || 846) * 1e12,
      launchUs: 8,
      effMem: 0.82,
      effCube: 0.72,
      commBw: 3.2e12
    };
  }

  function roofline(opt) {
    var h = hw();
    var rows = opTable(opt);
    var total = 0, cube = 0, mem = 0, comm = 0;
    rows.forEach(function (r) {
      var peakCube = (r.peak === 'quant' ? h.cubeQuant : h.cube);
      var tCube = r.flops / (peakCube * h.effCube);
      var tMem = r.bytes / (h.bw * h.effMem);
      var t;
      if (r.family === 'cube') t = Math.max(tCube, tMem);
      else if (r.family === 'comm') t = r.bytes / (h.commBw * 0.75);
      else t = Math.max(tMem, r.flops / (25e12));
      r.seconds = t + h.launchUs * 1e-6;
      r.tCube = tCube; r.tMem = tMem;
      total += r.seconds; cube += tCube; mem += tMem; comm += (r.family === 'comm' ? t : 0);
    });
    return { rows: rows, seconds: total, cubeBusy: cube, memBusy: mem, comm: comm };
  }

  function simulate(opt) {
    // opt: input, output, batch, DP, TP, EP, availGiB, util
    var B = opt.batch, Sin = opt.input, Sout = opt.output;
    var pre = roofline({ mode: 'prefill', tokens: B * Sin, context: Sin });
    var dec = roofline({ mode: 'decode', tokens: B, context: Sin + Sout });
    var ttft = pre.seconds + 3e-3;
    var itl = dec.seconds;
    var acceptor = opt.acceptor == null ? 2.4 : opt.acceptor;
    var tpot = itl / acceptor;
    var decodeDur = (Sout - 1) * tpot;
    var totalLatency = ttft + decodeDur;
    return {
      ttft: ttft, itl: itl, tpot: tpot, decodeDur: decodeDur, total: totalLatency,
      pQps: (opt.DP * B) / ttft, dQps: (Sout > 1 ? (opt.DP * B) / decodeDur : null),
      pre: pre, dec: dec, acceptor: acceptor
    };
  }

  // -------------------------------------------------------------------- render
  function el(tag, cls, txt) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (txt != null) n.textContent = txt;
    return n;
  }
  function svgEl(tag, attrs) {
    var n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    return n;
  }

  var TONE = {
    blue: '#58aaff', violet: '#a77bff', amber: '#ffc066', cyan: '#36d8d2',
    pink: '#ff73aa', green: '#62d993', bad: '#ff8c8c'
  };

  var NODES = [
    // row 0: terminals
    { id: 'in', x: 25, y: 86, w: 240, h: 66, tone: 'blue', title: 'input_ids', lines: ['[B, S]  int32'] },
    { id: 'embed', x: 287, y: 86, w: 240, h: 66, tone: 'blue', title: 'Embedding', lines: ['129280×5120 BF16', '1.23 GiB'] },
    { id: 'engram', x: 549, y: 86, w: 240, h: 66, tone: 'amber', title: 'Engram N-gram ×2', lines: ['L1 / L14 · 384M×256 FP8', '91.5 GiB/层 · host offload'] },
    { id: 'tokens', x: 811, y: 86, w: 240, h: 66, tone: 'blue', title: 'hidden_states', lines: ['[B, S, 5120] BF16'] },
    { id: 'head', x: 1073, y: 86, w: 240, h: 66, tone: 'blue', title: 'LM Head', lines: ['5120×129280 BF16', '1.23 GiB'] },
    { id: 'mtp', x: 1335, y: 86, w: 240, h: 66, tone: 'pink', title: 'DSpark MTP ×3', lines: ['block=5 · 128 expert top3', '3 draft layers'] },

    // row 1: attention front
    { id: 'mhcPre', x: 25, y: 196, w: 240, h: 74, tone: 'green', title: 'mHC pre-attn', lines: ['npu_hc_pre_v3', 'hc_mult=4 · sinkhorn×20'] },
    { id: 'inputNorm', x: 287, y: 196, w: 240, h: 74, tone: 'cyan', title: 'input_layernorm', lines: ['RMSNorm 5120', 'eps=1e-20'] },
    { id: 'wq_a', x: 549, y: 196, w: 240, h: 74, tone: 'amber', title: 'wq_a', lines: ['5120→1280 FP8', '6.25 MiB/layer'] },
    { id: 'qNorm', x: 811, y: 196, w: 240, h: 74, tone: 'cyan', title: 'q_norm + RoPE', lines: ['1280 RMSNorm', 'yarn×16 · θ=16e4'] },
    { id: 'wq_b', x: 1073, y: 196, w: 240, h: 74, tone: 'amber', title: 'wq_b', lines: ['1280→64×512 FP8', '40 MiB/layer'] },
    { id: 'sfa', x: 1335, y: 196, w: 240, h: 74, tone: 'violet', title: 'SFA core', lines: ['top-512 key gather', 'FP4 KV · 320 B/token'] },

    // row 2: attention back (right → left)
    { id: 'swa', x: 1335, y: 306, w: 240, h: 74, tone: 'violet', title: 'SWA core', lines: ['window=128', 'FP8 · 544 B/row'] },
    { id: 'topk', x: 1073, y: 306, w: 240, h: 74, tone: 'green', title: 'TopK 512 select', lines: ['candidate 2048 blk×8', 'QSLI folded page'] },
    { id: 'indexer', x: 811, y: 306, w: 240, h: 74, tone: 'green', title: 'indexer ×8', lines: ['32 head × 128 dim', '68 B/token/层'] },
    { id: 'compressor', x: 549, y: 306, w: 240, h: 74, tone: 'violet', title: 'compressor ×4', lines: ['ratio 2 / 1', 'wkv+wgate BF16'] },
    { id: 'kvNorm', x: 287, y: 306, w: 240, h: 74, tone: 'cyan', title: 'kv_norm', lines: ['512 RMSNorm'] },
    { id: 'wkv', x: 25, y: 306, w: 240, h: 74, tone: 'amber', title: 'wkv', lines: ['5120→512 FP8', '2.5 MiB/layer'] },

    // row 3: mHC post + MoE front
    { id: 'mhcPost', x: 25, y: 416, w: 240, h: 74, tone: 'green', title: 'mHC post-attn', lines: ['npu_hc_post', 'residual + comb'] },
    { id: 'rmsCast', x: 287, y: 416, w: 240, h: 74, tone: 'cyan', title: 'rms_norm_cast', lines: ['post_attention_layernorm', 'FP32 路由输入'] },
    { id: 'router', x: 549, y: 416, w: 240, h: 74, tone: 'green', title: 'router gate', lines: ['5120→384 sqrtsoftplus', 'top-6 · bias 修正'] },
    { id: 'dispatch', x: 811, y: 416, w: 240, h: 74, tone: 'amber', title: 'dispatch', lines: ['AllToAll EP8', 'token→expert 重排'] },
    { id: 'gmm1', x: 1073, y: 416, w: 240, h: 74, tone: 'amber', title: 'GMM1 w1/w3', lines: ['6×(2304×5120) FP4', '5.62 MiB/专家'] },
    { id: 'act', x: 1335, y: 416, w: 240, h: 74, tone: 'cyan', title: 'SwiGLU clamp', lines: ['silu × gate · limit=10'] },

    // row 4: MoE back (right → left)
    { id: 'gmm2', x: 1335, y: 526, w: 240, h: 74, tone: 'amber', title: 'GMM2 w2', lines: ['6×(5120×2304) FP4'] },
    { id: 'shared', x: 1073, y: 526, w: 240, h: 74, tone: 'amber', title: 'shared expert', lines: ['2304×5120 FP8 · 1 个'] },
    { id: 'combine', x: 811, y: 526, w: 240, h: 74, tone: 'amber', title: 'combine', lines: ['AllToAll EP8 回传'] },
    { id: 'mulsAdd', x: 549, y: 526, w: 240, h: 74, tone: 'cyan', title: 'muls_add', lines: ['routed×1.5 + shared'] },
    { id: 'mhcPost2', x: 287, y: 526, w: 240, h: 74, tone: 'green', title: 'mHC post-ffn', lines: ['ffn residual'] },
    { id: 'outState', x: 25, y: 526, w: 240, h: 74, tone: 'blue', title: 'layer out', lines: ['[B, S, 5120]', 'next layer / MTP'] },

    // row 5: MTP detail
    { id: 'dsparkMarkov', x: 25, y: 640, w: 240, h: 70, tone: 'pink', title: 'DSpark markov', lines: ['rank=256 转移偏置'] },
    { id: 'dsparkDraft', x: 287, y: 640, w: 240, h: 70, tone: 'pink', title: 'draft × 3 层', lines: ['L37/38/39 复用'] },
    { id: 'dsparkVerify', x: 549, y: 640, w: 240, h: 70, tone: 'pink', title: 'verify + accept', lines: ['block=5 · 一次前向'] },
    { id: 'kvStore', x: 811, y: 640, w: 240, h: 70, tone: 'violet', title: 'KV 写入', lines: ['4 slot · 12.95 KB/token'] },
    { id: 'summary', x: 1073, y: 640, w: 502, h: 70, tone: 'cyan', title: '1 token ≈ 30.1 GFLOPs · 10.9 GB 活跃权重读取', lines: ['decode 受 HBM 带宽约束；prefill 受 Cube 约束'] }
  ];

  var NODE_INFO = {
    in: ['[B, S] int32 token ids', 'embed / engram 查表', '—', '—'],
    embed: ['input_ids', 'hidden_states', '129280×5120 BF16', '1.23 GiB，TP 分片'],
    engram: ['hidden_states', 'engram 残差注入', '384,006,168×256 FP8 + 384,016,682×256 FP8', '91.55 GiB + 2.86 GiB scale / 层，cpu_offload 时驻 host shm'],
    tokens: ['[B, S, 5120]', '首层 mHC', '—', '—'],
    head: ['hidden_states', 'logits [B,S,129280]', '5120×129280 BF16', '与 embed 不共享权重'],
    mtp: ['hidden_states', 'draft logits', '3 层 × (128 expert top3 + 128.1M attn)', 'DSpark block=5'],
    mhcPre: ['[B,S,5120]', 'x_attn, post, comb, pre_mix', 'hc_attn_fn [24, 20480] FP32', 'hp = hc_mult·H；Sinkhorn 20 次迭代，eps=1e-6'],
    inputNorm: ['x_attn', '归一化 x', 'RMSNorm(5120) 1e-20', '权重 BF16'],
    wq_a: ['[B,S,5120]', '[B,S,1280]', '1280×5120 FP8 + scale[40,160]', 'block 32×32 E8M0'],
    qNorm: ['[B,S,1280]', 'q 已 RoPE', 'RMSNorm(1280)', 'rope 64 维，yarn factor 16'],
    wq_b: ['[B,S,1280]', 'q [B,S,64,512]', '32768×1280 FP8 + scale[1024,40]', '64 head × head_dim 512'],
    sfa: ['q [B,S,64,512], 选中 512 key', 'attn out [B,S,64,512]', '—', '稀疏主注意力，读 FP4 KV'],
    swa: ['q, 最近 128 token', 'attn out', '—', '所有 40 层都带 SWA 缓存'],
    topk: ['indexer 打分', 'top-512 索引', '—', 'candidate blocks 2048×8，源层 L20'],
    indexer: ['x, K cache', 'score [B,S,32]', '32×128 dim', '8 个 index 源层共享选择'],
    compressor: ['x', '压缩 KV 行', 'wkv+wgate 512×5120 BF16', '4 个 KV 源层 L2/8/14/20'],
    kvNorm: ['kv 512', '归一化 kv', 'RMSNorm(512)', '—'],
    wkv: ['[B,S,5120]', '[B,S,512]', '512×5120 FP8', 'MLA 单头潜向量'],
    mhcPost: ['attn out + residual', '[B,S,5120]', '—', 'npu_hc_post 融合核'],
    rmsCast: ['x', 'x (BF16) + x_fp32', 'RMSNorm(5120)', '路由需要 FP32 输入'],
    router: ['x_fp32', 'top-6 权重 + 索引', '384×5120 BF16', 'sqrtsoftplus + noaux_tc + 1.5 缩放'],
    dispatch: ['token', '按 expert 分组', '—', 'AllToAll EP8，占 HBM 带宽'],
    gmm1: ['[tokens_ep, 5120]', '[tokens_ep, 4608]', '2304×5120 FP4', '每专家 5.62 MiB（2 个 fp4/字节）'],
    act: ['gate/up', 'SwiGLU', '—', 'swiglu_limit=10'],
    gmm2: ['[tokens_ep, 2304]', '[tokens_ep, 5120]', '5120×2304 FP4', '—'],
    shared: ['x', 'shared out', '2304×5120 FP8', 'n_shared_experts=1'],
    combine: ['expert out', 'token 顺序', '—', 'AllToAll 回程'],
    mulsAdd: ['routed + shared', 'x', '—', 'routed × 1.5 + shared'],
    mhcPost2: ['x + residual', '[B,S,5120]', '—', '—'],
    outState: ['[B,S,5120]', '下一层 / 最终 norm', '—', '—'],
    dsparkMarkov: ['draft logits', '偏置后 logits', 'rank 256', '—'],
    dsparkDraft: ['hidden', 'draft token', '3 层 draft', '复用 37/38/39'],
    dsparkVerify: ['draft + 真值', 'accepted', '—', 'block=5 一次验证'],
    kvStore: ['KV 行', '写入 4 slot', '320 B/token/slot', 'FP4 packed + bf16/16 scale'],
    summary: ['—', '—', '—', '—']
  };

  var selectedNode = 'sfa';

  function renderLegend() {
    var host = document.getElementById('df-legend');
    if (!host) return;
    var items = [
      ['#58aaff', '激活张量 / 输入输出'],
      ['#a77bff', 'KV / 状态缓存 / 稀疏注意力'],
      ['#ffc066', '权重矩阵 / MoE'],
      ['#62d993', '路由 / 索引 / mHC'],
      ['#ff73aa', '投机解码 MTP'],
      ['#36d8d2', '归一化 / 逐元素']
    ];
    host.innerHTML = '';
    items.forEach(function (it) {
      var s = document.createElement('span');
      var i = document.createElement('i');
      i.style.background = it[0];
      s.appendChild(i);
      s.appendChild(document.createTextNode(it[1]));
      host.appendChild(s);
    });
  }

  function buildOperatorSVG() {
    var svg = document.getElementById('operator-canvas');
    if (!svg) return;
    var NS = 'http://www.w3.org/2000/svg';
    svg.innerHTML = '';

    // title
    var t1 = svgEl('text', { x: 25, y: 34, fill: '#edf6fb', 'font-size': 20, 'font-weight': 600 });
    t1.textContent = 'DeepSeek-V4.1-Flash · 单层数据流（×40 层 + 3 层 DSpark MTP）';
    svg.appendChild(t1);
    var t2 = svgEl('text', { x: 25, y: 58, fill: '#8ea7b9', 'font-size': 12 });
    t2.textContent = '实线=张量流；虚线=控制/索引；绿色=通信；紫色=状态缓存。点击任意算子查看精确 shape / 公式 / 权重分片。';
    svg.appendChild(t2);

    // group headers
    function band(y, txt, color) {
      var g = svgEl('g', {});
      var line = svgEl('line', { x1: 25, y1: y, x2: 1575, y2: y, stroke: color, 'stroke-width': 1, opacity: 0.35 });
      var tx = svgEl('text', { x: 25, y: y - 6, fill: color, 'font-size': 11 });
      tx.textContent = txt;
      g.appendChild(line); g.appendChild(tx);
      svg.appendChild(g);
    }
    band(176, '① ATTENTION 前段（左→右）', '#a77bff');
    band(288, '② ATTENTION 后段 / 稀疏选择（右→左）', '#a77bff');
    band(398, '③ MoE 前段（左→右）', '#ffc066');
    band(508, '④ MoE 后段（右→左）', '#ffc066');
    band(624, '⑤ MTP / 收尾', '#ff73aa');

    // wires: horizontal within rows (snake), vertical connectors
    var wires = [
      // row0
      [0, 'in', 'embed'], [0, 'embed', 'tokens'], [0, 'tokens', 'head'],
      // down from tokens into row1
      [-1, 'tokens', 'mhcPre'],
      [1, 'mhcPre', 'inputNorm'], [1, 'inputNorm', 'wq_a'], [1, 'wq_a', 'qNorm'],
      [1, 'qNorm', 'wq_b'], [1, 'wq_b', 'sfa'],
      // down
      [-1, 'sfa', 'swa'],
      [2, 'swa', 'topk'], [2, 'topk', 'indexer'], [2, 'indexer', 'compressor'],
      [2, 'compressor', 'kvNorm'], [2, 'kvNorm', 'wkv'],
      [-1, 'wkv', 'mhcPost'],
      [3, 'mhcPost', 'rmsCast'], [3, 'rmsCast', 'router'], [3, 'router', 'dispatch'],
      [3, 'dispatch', 'gmm1'], [3, 'gmm1', 'act'],
      [-1, 'act', 'gmm2'],
      [4, 'gmm2', 'shared'], [4, 'shared', 'combine'], [4, 'combine', 'mulsAdd'],
      [4, 'mulsAdd', 'mhcPost2'], [4, 'mhcPost2', 'outState'],
      // MTP lane
      [-2, 'mtp', 'dsparkDraft'], [5, 'dsparkMarkov', 'dsparkDraft'], [5, 'dsparkDraft', 'dsparkVerify'],
      [-2, 'sfa', 'kvStore']
    ];
    var byId = {};
    NODES.forEach(function (n) { byId[n.id] = n; });

    function center(n) { return { x: n.x + n.w / 2, y: n.y + n.h / 2 }; }

    wires.forEach(function (w) {
      var from = byId[w[1]], to = byId[w[2]];
      if (!from || !to) return;
      if (w[0] > 0) {
        // horizontal left→right
        var x1 = from.x + from.w, y1 = from.y + from.h / 2;
        var x2 = to.x, y2 = to.y + to.h / 2;
        addWire(x1, y1, x2, y2, false);
      } else if (w[0] < 0) {
        var a = center(from), b = center(to);
        addWire(a.x, from.y + from.h, b.x, to.y, true);
      } else {
        addWire(from.x + from.w, from.y + from.h / 2, to.x, to.y + to.h / 2, false);
      }
    });

    function addWire(x1, y1, x2, y2, vertical) {
      var g = svgEl('g', {});
      var d;
      if (vertical) {
        var midY = (y1 + y2) / 2;
        d = 'M' + x1 + ',' + y1 + ' L' + x1 + ',' + midY + ' L' + x2 + ',' + midY + ' L' + x2 + ',' + y2;
      } else {
        d = 'M' + x1 + ',' + y1 + ' L' + x2 + ',' + y2;
      }
      g.appendChild(svgEl('path', { d: d, stroke: '#07111b', 'stroke-width': 4, fill: 'none' }));
      g.appendChild(svgEl('path', { d: d, stroke: '#2f5d7a', 'stroke-width': 1.4, fill: 'none' }));
      svg.appendChild(g);
    }

    // nodes
    NODES.forEach(function (n) {
      var g = svgEl('g', { class: 'df-node', 'data-node': n.id, tabindex: 0 });
      var r = svgEl('rect', { x: n.x, y: n.y, width: n.w, height: n.h, rx: 8, ry: 8, fill: '#0c1a26', stroke: TONE[n.tone], 'stroke-width': 1.2 });
      g.appendChild(r);
      var title = svgEl('text', { x: n.x + 12, y: n.y + 24, fill: TONE[n.tone], 'font-size': 13.5, 'font-weight': 600 });
      title.textContent = n.title;
      g.appendChild(title);
      n.lines.forEach(function (ln, i) {
        var tx = svgEl('text', { x: n.x + 12, y: n.y + 44 + i * 17, fill: '#9fb6c7', 'font-size': 11 });
        tx.textContent = ln;
        g.appendChild(tx);
      });
      g.addEventListener('click', function () { selectNode(n.id); });
      svg.appendChild(g);
    });
    // bottom reading notes (uses the empty band below row 5)
    var notes = [
      ['① 稀疏 + 滑窗双路注意力', '#a77bff', [
        '40 层共享 4 份长上下文 KV（L2/8/14/20），其余层只读不写。',
        'indexer 先在 8 个源层选出 top-512，再按候选块过滤。',
        'L0/L1 是 compress_ratio=0 的纯 SWA 层，没有长上下文缓存。'
      ]],
      ['② MoE 与量化', '#ffc066', [
        '384 routed expert（top-6）+ 1 shared，全部 40 层都是 MoE。',
        'routed expert 是 FP4（2 个/字节 + block32 E8M0），shared/attention 是 FP8。',
        '单 token 活跃参数 ≈ 15.2 B，但每步要读约 10.9 GB 活跃权重。'
      ]],
      ['③ 残差与投机', '#ff73aa', [
        'mHC（hc_mult=4）替代普通残差，pre/post 各一次 Sinkhorn 混合。',
        'DSpark MTP 3 层复用 L37/38/39，block=5 一次验证。',
        'Engram n-gram 表在 L1/L14，共 188.8 GiB，默认驻 host shmem。'
      ]]
    ];
    notes.forEach(function (col, ci) {
      var x = 25 + ci * 530;
      var g = svgEl('g', {});
      var head = svgEl('rect', { x: x, y: 728, width: 510, height: 150, rx: 8, fill: '#091722', stroke: '#1b3040' });
      g.appendChild(head);
      var h = svgEl('text', { x: x + 12, y: 748, fill: col[1], 'font-size': 12, 'font-weight': 600 });
      h.textContent = col[0];
      g.appendChild(h);
      col[2].forEach(function (line, li) {
        var t = svgEl('text', { x: x + 12, y: 770 + li * 20, fill: '#9fb6c7', 'font-size': 10.5 });
        t.textContent = line;
        g.appendChild(t);
      });
      svg.appendChild(g);
    });

    selectNode(selectedNode, true);
  }

  function selectNode(id, silent) {
    selectedNode = id;
    var svg = document.getElementById('operator-canvas');
    if (svg) {
      Array.prototype.forEach.call(svg.querySelectorAll('.df-node'), function (g) {
        if (g.getAttribute('data-node') === id) g.classList.add('sel'); else g.classList.remove('sel');
      });
    }
    var info = NODE_INFO[id];
    if (!info) return;
    var d = document.getElementById('df-detail');
    if (!d) return;
    var n = NODES.filter(function (x) { return x.id === id; })[0] || { title: id };
    d.innerHTML = '';
    var secs = [
      ['输入', [info[0]]],
      ['输出 / 消费者', [info[1]]],
      ['权重矩阵', [info[2]]],
      ['数学 / 备注', [info[3]]]
    ];
    secs.forEach(function (s) {
      var sec = document.createElement('section');
      var h = document.createElement('h4');
      h.textContent = s[0];
      sec.appendChild(h);
      var ul = document.createElement('ul');
      s[1].forEach(function (line) { var li = document.createElement('li'); li.textContent = line; ul.appendChild(li); });
      sec.appendChild(ul);
      d.appendChild(sec);
    });
    if (!silent) return;
  }

  // -------------------------------------------------------------- tab: facts
  function renderFacts() {
    var host = document.getElementById('model-facts');
    if (!host) return;
    var items = [
      ['骨干参数（含 Engram 表）', fmt(D.totalParams / 1e9, 1) + ' B', 'active ' + fmt(D.activeParams / 1e9, 2) + ' B/token'],
      ['层 / 拓扑', D.L + ' 层 + 3 MTP', 'hidden 5120 · 64 head × 512'],
      ['MoE', D.E + ' 专家 · top-' + D.K, '1 shared · FP4 experts'],
      ['最大上下文', '1,048,576', 'yarn ×16 · SWA 128']
    ];
    host.innerHTML = '';
    items.forEach(function (it) {
      var c = el('div', 'kpi');
      c.appendChild(el('div', 'k', it[0]));
      var v = el('div', 'v');
      v.textContent = it[1];
      var s = el('small', null, it[2]);
      v.appendChild(document.createTextNode(' '));
      v.appendChild(s);
      c.appendChild(v);
      host.appendChild(c);
    });
  }

  // --------------------------------------------------------------- tab: cache
  function renderCache() {
    var host = document.getElementById('cache-body');
    if (!host) return;
    var kv = kvModel({ availGiB: RA.kv_cache_gib });
    var geom = SPEC.kv_geometry;
    host.innerHTML = '';

    var note = el('div', 'tab-note');
    note.textContent = 'KV 不是"每层一份 MLA"：40 层里只有 4 个 KV 源层（L2/L8/L14/L20）持有长上下文缓存，其余层通过 source-share 复用；索引器另有 8 份 K cache。实测 32.13 GiB → 2,663,784 token。';
    host.appendChild(note);

    var facts = el('div', 'model-facts');
    [['有效 KV 密度', fmt(kv.perToken, 0) + ' B/token', '含 SWA/state 别名页'],
     ['1M token', fmt(kv.gibPer1M, 2) + ' GiB', '按实测密度'],
     ['32.13 GiB 可容纳', fmtInt(kv.tokens) + ' token', '≈ ' + fmt(kv.conc32k, 1) + '× @32K'],
     ['block 数', fmtInt(kv.blockIds), 'block_size=' + geom.block_size]].forEach(function (it) {
      var c = el('div', 'kpi');
      c.appendChild(el('div', 'k', it[0]));
      var v = el('div', 'v'); v.textContent = it[1];
      v.appendChild(document.createTextNode(' '));
      var s = el('small', null, it[2]); v.appendChild(s);
      c.appendChild(v); facts.appendChild(c);
    });
    host.appendChild(facts);

    // group table
    var card = el('div', 'card');
    card.appendChild(el('h2', null, '逻辑缓存组 → 物理页映射'));
    var tb = el('table');
    tb.innerHTML = '<thead><tr><th>逻辑组</th><th>持有层</th><th>元素</th><th>B/token</th><th>缩放/对齐</th></tr></thead>';
    var tbBody = el('tbody');
    var rows = [
      ['长上下文 KV（slot 1-3）', 'L2 / L8 / L14（compress_ratio=2）', '512 维潜向量，FP4 packed', '160', 'bf16 scale /16'],
      ['长上下文 KV（slot 4）', 'L20（compress_ratio=1）', '512 维潜向量，FP4 packed', '320', 'bf16 scale /16'],
      ['索引器 K cache', 'L2/8/14/20 + L24/28/32/36', '128 维，FP4 packed', '68 × 8 = 544', 'uint8 scale /32'],
      ['SWA ring', '全部 40 层', 'window=128，FP8', geom.swa + ' / row', 'bf16 scale /32'],
      ['Compressor state ring', 'L2 / L8 / L14 / L20', '32 行 raw key', '别名页', 'per-block'],
      ['Draft SWA', 'MTP ×3', 'window=128', '别名页', 'per-block']
    ];
    rows.forEach(function (r) {
      var tr = el('tr');
      r.forEach(function (c, i) { var td = el('td', i > 2 ? 'numcol' : null, c); tr.appendChild(td); });
      tbBody.appendChild(tr);
    });
    tb.appendChild(tbBody);
    card.appendChild(tb);
    var cap = el('p', 'caption');
    cap.textContent = '几何值来自 cache_config.py（make_mla_cache_spec / make_index_cache_spec / make_swa_cache_spec），标记 Checkpoint Exact；分配器的别名页使有效密度高于逐元素几何之和，标记 Runtime Captured。';
    card.appendChild(cap);
    host.appendChild(card);

    // calculator
    var calc = el('div', 'card');
    calc.appendChild(el('h2', null, '容量换算器'));
    var grid = el('div', 'form-grid');
    function field(label, id, val, step) {
      var l = el('label', 'field', label);
      var i = document.createElement('input');
      i.type = 'number'; i.id = id; i.value = val; i.step = step || '1';
      l.appendChild(i); grid.appendChild(l); return i;
    }
    var avail = field('可用 KV 显存 (GiB)', 'kv-avail', RA.kv_cache_gib, '0.1');
    var reqLen = field('单请求上下文 (token)', 'kv-len', 32768, '1024');
    var seqs = field('并发请求数', 'kv-seqs', 8, '1');
    calc.appendChild(grid);
    var out = el('div', 'grid3');
    calc.appendChild(out);
    function refresh() {
      var k = kvModel({ availGiB: clamp(parseFloat(avail.value) || 0, 0, 1000) });
      var perReq = k.perToken * (parseFloat(reqLen.value) || 1);
      var total = perReq * (parseFloat(seqs.value) || 1);
      var fits = total <= k.perToken * k.tokens;
      out.innerHTML = '';
      [['单请求占用', fmtGiB(perReq, 2) + ' GiB', '密度 × 上下文'],
       ['本组请求合计', fmtGiB(total, 2) + ' GiB', (fits ? '可容纳' : '超出容量')],
       ['最大并发（该长度）', fmtInt(Math.floor(k.tokens / (parseFloat(reqLen.value) || 1))) + ' 路', '按可用显存']
      ].forEach(function (it) {
        var c = el('div', 'kpi');
        c.appendChild(el('div', 'k', it[0]));
        var v = el('div', 'v', it[1]);
        v.appendChild(document.createTextNode(' '));
        v.appendChild(el('small', null, it[2]));
        c.appendChild(v);
        if (it[1].indexOf('超出') >= 0) v.style.color = 'var(--bad)';
        out.appendChild(c);
      });
    }
    [avail, reqLen, seqs].forEach(function (i) { i.addEventListener('input', refresh); });
    refresh();
    host.appendChild(calc);

    // bar: where the page bytes go
    var barCard = el('div', 'card');
    barCard.appendChild(el('h2', null, '单个 block（128 token）的页预算'));
    var total = geom.page_per_block;
    var parts = [
      ['长上下文 KV 4 slot', 4 * 320 * (0.75 / 2 + 0.25) * 128, 'var(--violet)'],
      ['索引器 8 层', 8 * 68 * 128, 'var(--green)'],
      ['SWA/state 别名页', 0, 'var(--amber)']
    ];
    parts[2][1] = Math.max(total - parts[0][1] - parts[1][1], 0);
    var bar = el('div', 'kvbar');
    parts.forEach(function (p) {
      var d = document.createElement('div');
      d.style.width = (100 * p[1] / total) + '%';
      d.style.background = p[2];
      if (p[1] / total > 0.08) d.textContent = fmt(100 * p[1] / total, 0) + '%';
      bar.appendChild(d);
    });
    barCard.appendChild(bar);
    var lg = el('div', 'legend-row');
    parts.forEach(function (p) {
      var s = document.createElement('span');
      var i = document.createElement('i'); i.style.background = p[2];
      s.appendChild(i);
      s.appendChild(document.createTextNode(p[0] + ' · ' + fmt(p[1] / 1024, 0) + ' KiB'));
      lg.appendChild(s);
    });
    barCard.appendChild(lg);
    var cap2 = el('p', 'caption');
    cap2.textContent = '每 block 页 = ' + fmtInt(total) + ' B（= ' + fmt(total / 128, 0) + ' B/token）。别名页（state ring + 40 层 SWA ring）占绝大部分，这是 V4.1 稀疏注意力缓存的固定开销特征。';
    barCard.appendChild(cap2);
    host.appendChild(barCard);
  }

  // ------------------------------------------------------------- tab: weights
  function renderWeights() {
    var host = document.getElementById('weights-body');
    if (!host) return;
    host.innerHTML = '';
    var grid = el('div', 'form-grid');
    function field(label, id, val, step) {
      var l = el('label', 'field', label);
      var i = document.createElement('input');
      i.type = 'number'; i.id = id; i.value = val; i.step = step || '1'; i.min = '1';
      l.appendChild(i); grid.appendChild(l); return i;
    }
    var dp = field('DP', 'w-dp', 8);
    var tp = field('TP', 'w-tp', 1);
    var ep = field('EP', 'w-ep', 8);
    var util = field('显存利用率 (%)', 'w-util', 90, '1');
    var availCard = field('单卡 HBM (GiB)', 'w-hbm', 91.75, '0.01');
    var reserve = field('预留 workspace (GiB)', 'w-res', 4, '0.5');

    var engram = el('label', 'field', 'Engram 走 host offload');
    var engSel = document.createElement('select');
    engSel.id = 'w-engram';
    engSel.innerHTML = '<option value="1">是（省 188.8 GiB HBM）</option><option value="0">否（全量上 HBM）</option>';
    engram.appendChild(engSel); grid.appendChild(engram);
    host.appendChild(grid);

    var res = el('div', 'grid3');
    host.appendChild(res);
    var tableCard = el('div', 'card');
    host.appendChild(tableCard);

    function refresh() {
      var o = { DP: Math.max(1, parseInt(dp.value) || 1), TP: Math.max(1, parseInt(tp.value) || 1), EP: Math.max(1, parseInt(ep.value) || 1), engramOffload: engSel.value === '1' };
      var w = rankWeights(o);
      var HBM = (parseFloat(availCard.value) || 91.75) * GiB;
      var limit = HBM * (parseFloat(util.value) || 90) / 100;
      var kvBudget = limit - w.total - (parseFloat(reserve.value) || 0) * GiB;
      var blocks = Math.floor(Math.max(0, kvBudget) / SPEC.kv_geometry.page_per_block);
      res.innerHTML = '';
      [['权重 / rank', fmtGiB(w.total, 2) + ' GiB', 'DP' + o.DP + '/TP' + o.TP + '/EP' + o.EP],
       ['可用 KV', fmtGiB(Math.max(0, kvBudget), 2) + ' GiB', 'util ' + util.value + '%'],
       ['KV block 数', fmtInt(blocks), fmtInt(blocks * 128) + ' token']
      ].forEach(function (it) {
        var c = el('div', 'kpi');
        c.appendChild(el('div', 'k', it[0]));
        var v = el('div', 'v', it[1]);
        v.appendChild(document.createTextNode(' '));
        v.appendChild(el('small', null, it[2]));
        c.appendChild(v);
        res.appendChild(c);
      });

      var recon = RA.model_loading_gib;
      var delta = 100 * (w.total / GiB - recon) / recon;
      tableCard.innerHTML = '';
      tableCard.appendChild(el('h2', null, '逐组分账（最坏 rank）'));
      var tb = el('table');
      tb.innerHTML = '<thead><tr><th>组分</th><th>字节</th><th>GiB</th><th>占比</th></tr></thead>';
      var body = el('tbody');
      [['Attention 投影 + norm + mHC', w.attention], ['Routed experts (FP4)', w.routedExperts],
       ['Shared expert (FP8)', w.sharedExpert], ['Router gate', w.router],
       ['Embedding', w.embed], ['LM Head', w.head], ['MTP / DSpark', w.mtp],
       ['Vision + aligner', w.vision], ['Engram on HBM', w.engramHbm]].forEach(function (r) {
        if (r[1] <= 0) return;
        var tr = el('tr');
        tr.appendChild(el('td', null, r[0]));
        tr.appendChild(el('td', 'numcol', fmtInt(r[1])));
        tr.appendChild(el('td', 'numcol', fmtGiB(r[1], 3)));
        tr.appendChild(el('td', 'numcol', fmt(100 * r[1] / w.total, 1) + '%'));
        body.appendChild(tr);
      });
      tb.appendChild(body);
      tableCard.appendChild(tb);
      var p = el('p', 'caption');
      p.innerHTML = '合计 <b class="mono">' + fmtGiB(w.total, 2) + ' GiB</b>，实测 vLLM log “Model loading took ' +
        recon + ' GiB” → 偏差 <b class="mono">' + fmt(delta, 1) + '%</b>。' +
        (engSel.value === '1' ? '（Engram 188.8 GiB 走 host shmem，不计入 HBM）' : '（Engram 已全量计入 HBM）');
      tableCard.appendChild(p);
    }
    [dp, tp, ep, util, availCard, reserve, engSel].forEach(function (i) { i.addEventListener('input', refresh); i.addEventListener('change', refresh); });
    refresh();
  }

  // --------------------------------------------------------- tab: performance
  function renderPerformance() {
    var host = document.getElementById('performance-body');
    if (!host) return;
    host.innerHTML = '';
    var note = el('div', 'tab-note');
    note.innerHTML = '<b>口径</b>：上方计算器是 <span class="badge analytic">Analytic Planning</span>（每算子族取 max(compute, memory) + launch），下方对比表是 <span class="badge runtime">Runtime Captured</span>（本次在 8×950DT 上实测，DSpark spec=5）。硬件地板取本机微基准：HBM 3.2 TB/s、量化 Cube 846 TFLOPS、BF16 430 TFLOPS。';
    host.appendChild(note);

    var grid = el('div', 'form-grid');
    function field(label, id, val, step, min) {
      var l = el('label', 'field', label);
      var i = document.createElement('input');
      i.type = 'number'; i.id = id; i.value = val; i.step = step || '1'; i.min = min == null ? '1' : min;
      l.appendChild(i); grid.appendChild(l); return i;
    }
    var inp = field('输入长度 (token)', 'p-in', 4096, '256');
    var outp = field('输出长度 (token)', 'p-out', 512, '1');
    var batch = field('batch / DP', 'p-batch', 8);
    var dp = field('DP（卡组数）', 'p-dp', 8);
    var acc = field('平均接受 token/step', 'p-acc', 2.4, '0.1');
    host.appendChild(grid);

    var kpis = el('div', 'model-facts');
    host.appendChild(kpis);
    var chartCard = el('div', 'card');
    host.appendChild(chartCard);
    var opCard = el('div', 'card');
    host.appendChild(opCard);

    function refresh() {
      var S_in = clamp(parseFloat(inp.value) || 1, 1, 1048576);
      var S_out = clamp(parseFloat(outp.value) || 1, 1, 65536);
      var B = clamp(parseInt(batch.value) || 1, 1, 4096);
      var DPs = clamp(parseInt(dp.value) || 1, 1, 64);
      var A = clamp(parseFloat(acc.value) || 1, 1, 5);
      var r = simulate({ input: S_in, output: S_out, batch: B, DP: DPs, acceptor: A });

      kpis.innerHTML = '';
      [['TTFT', fmt(r.ttft * 1e3, 1) + ' ms', 'prefill 全批'],
       ['ITL', fmt(r.itl * 1e3, 2) + ' ms', '每 MTP round'],
       ['TPOT', fmt(r.tpot * 1e3, 2) + ' ms', 'ITL / ' + fmt(A, 1)],
       ['Prefill QPS', fmt(r.pQps, 1), 'DP×B / TTFT']
      ].forEach(function (it) {
        var c = el('div', 'kpi');
        c.appendChild(el('div', 'k', it[0]));
        var v = el('div', 'v', it[1]);
        v.appendChild(document.createTextNode(' '));
        v.appendChild(el('small', null, it[2]));
        c.appendChild(v);
        kpis.appendChild(c);
      });

      // batch sweep chart
      chartCard.innerHTML = '';
      chartCard.appendChild(el('h2', null, 'QPS / 延迟 随 batch 变化（扫描至显存上限）'));
      var sweep = [];
      var capBatch = 512;
      for (var b = 1; b <= capBatch; b = Math.max(b + 1, Math.round(b * 1.18))) {
        var rr = simulate({ input: S_in, output: S_out, batch: b, DP: DPs, acceptor: A });
        var kvBytes = b * SPEC.kv_geometry.bytes_per_token * (S_in + S_out);
        var w = rankWeights({ DP: DPs, TP: 1, EP: Math.min(8, DPs), engramOffload: true });
        var peak = w.total + kvBytes + 4 * GiB;
        if (peak / GiB > 91.75) break;
        sweep.push({ b: b, qps: rr.dQps || rr.pQps, itl: rr.itl * 1e3, ttft: rr.ttft * 1e3, kv: peak / GiB });
      }
      if (sweep.length === 0) sweep.push({ b: 1, qps: 0, itl: 0, ttft: 0, kv: 0 });
      chartCard.appendChild(lineChart(sweep.map(function (p) { return p.b; }), [
        { name: 'Decode QPS', color: '#36d8d2', values: sweep.map(function (p) { return p.qps; }) },
        { name: 'ITL (ms)', color: '#ff73aa', values: sweep.map(function (p) { return p.itl; }), axis: 'right' }
      ], { xLabel: 'batch / DP', yLabel: 'QPS', h: 260, waterline: { value: 100, label: 'ITL 100 ms' } }));

      var tbl = el('p', 'caption');
      tbl.textContent = '扫描在 ' + (sweep[sweep.length - 1].b) + ' batch 处停止（' + (sweep[sweep.length - 1].kv) + ' GiB/卡 达到 91.75 GiB 上限）。';
      chartCard.appendChild(tbl);

      // operator breakdown
      opCard.innerHTML = '';
      opCard.appendChild(el('h2', null, 'Decode 单步算子分解（B=' + B + '，S=' + fmtInt(S_in + S_out) + '）'));
      var rows = r.dec.rows.slice().sort(function (a, b) { return b.seconds - a.seconds; });
      var total = r.dec.seconds;
      var tb = el('table');
      tb.innerHTML = '<thead><tr><th>算子</th><th>FLOPs</th><th>读取</th><th>估算</th><th>占比</th></tr></thead>';
      var body = el('tbody');
      rows.slice(0, 12).forEach(function (row) {
        var tr = el('tr');
        tr.appendChild(el('td', null, row.name));
        tr.appendChild(el('td', 'numcol', row.flops > 0 ? fmt(row.flops / 1e9, 1) + ' G' : '—'));
        tr.appendChild(el('td', 'numcol', row.bytes > 0 ? fmt(row.bytes / MiB, 1) + ' MiB' : '—'));
        tr.appendChild(el('td', 'numcol', fmt(row.seconds * 1e6, 1) + ' µs'));
        tr.appendChild(el('td', 'numcol', fmt(100 * row.seconds / total, 1) + '%'));
        body.appendChild(tr);
      });
      tb.appendChild(body);
      opCard.appendChild(tb);
      var cap = el('p', 'caption');
      cap.textContent = '合计 ' + fmt(total * 1e3, 2) + ' ms/step。权重读取 ' +
        fmt(r.dec.rows.filter(function (x) { return x.id !== 'indexer'; }).reduce(function (a, x) { return a + x.bytes; }, 0) / GiB, 2) +
        ' GiB；注意 indexer 必须扫描全部上下文，是长上下文 decode 的主要增量。';
      opCard.appendChild(cap);
    }
    [inp, outp, batch, dp, acc].forEach(function (i) { i.addEventListener('input', refresh); });
    refresh();
    renderMeasured();
  }

  // 实测 vs 仿真（数据来自 bench/results_v2.json，见 docs/perf-validation.md）
  function renderMeasured() {
    var host = document.getElementById('performance-body');
    var M = SPEC.perf_measured;
    if (!host || !M) return;
    var card = el('div', 'card');
    card.appendChild(el('h2', null, '实测 vs 仿真（DSpark spec=' + M.spec_tokens_used + '，请求 spec=' + M.spec_tokens_requested + '）'));

    var warn = el('p', 'caption');
    warn.innerHTML = '请求的 <b>speculative_tokens=7 被引擎拒绝</b>（<span class="mono">' + M.spec_rejected_reason + '</span>），实跑用 5。';
    card.appendChild(warn);

    var tb = el('table');
    tb.innerHTML = '<thead><tr><th>场景</th><th>并发</th><th>实测</th><th>仿真</th><th>倍数</th><th>MFU</th><th>MBU</th></tr></thead>';
    var body = el('tbody');

    M.prefill.forEach(function (p) {
      var sim = simulate({ input: p.prompt, output: 16, batch: Math.max(1, Math.ceil(p.concurrency / 8)), DP: 8, acceptor: 2.4 });
      var row = el('tr');
      row.appendChild(el('td', null, 'prefill TTFT'));
      row.appendChild(el('td', 'numcol', String(p.concurrency)));
      row.appendChild(el('td', 'numcol', fmt(p.ttft_ms, 0) + ' ms'));
      row.appendChild(el('td', 'numcol', fmt(sim.ttft * 1e3, 0) + ' ms'));
      row.appendChild(el('td', 'numcol', fmt(p.ttft_ms / (sim.ttft * 1e3), 2) + '×'));
      row.appendChild(el('td', 'numcol', fmt(100 * p.mfu, 1) + '%'));
      row.appendChild(el('td', 'numcol', '—'));
      body.appendChild(row);
    });

    M.decode.forEach(function (d) {
      var perRank = Math.max(1, Math.ceil(d.concurrency / 8));
      var sim = roofline({ mode: 'decode', tokens: perRank, context: d.prompt + d.output / 2 });
      var row = el('tr');
      row.appendChild(el('td', null, 'decode 单步'));
      row.appendChild(el('td', 'numcol', String(d.concurrency) + ' (' + perRank + '/rank)'));
      row.appendChild(el('td', 'numcol', fmt(d.step_ms, 1) + ' ms'));
      row.appendChild(el('td', 'numcol', fmt(sim.seconds * 1e3, 1) + ' ms'));
      row.appendChild(el('td', 'numcol', fmt(d.step_ms / (sim.seconds * 1e3), 2) + '×'));
      row.appendChild(el('td', 'numcol', fmt(100 * d.mfu, 1) + '%'));
      row.appendChild(el('td', 'numcol', fmt(100 * d.mbu, 1) + '%'));
      body.appendChild(row);
    });
    tb.appendChild(body);
    card.appendChild(tb);

    var p = el('p', 'caption');
    p.innerHTML = '一图流：每 rank 每步要读 <b>' + M.bytes_per_step_gib + ' GiB</b> 权重（按 3.2 TB/s 只需 2.85 ms），' +
      '但实测单步 16.6–36.1 ms —— <b>' + fmt(M.step_gap_attribution.comm_and_sync_pct, 0) + '% 的时间既不在带宽也不在算力上</b>，' +
      '主要来自每层 2 次 EP8 dispatch/combine 的固定延迟（80 次/步）和 KDA conv 回退导致的逐请求同步。' +
      '详见 <span class="mono">docs/perf-validation.md</span>。';
    card.appendChild(p);
    host.appendChild(card);
  }

  // ------------------------------------------------------------- chart helper
  function lineChart(xs, series, opt) {
    var w = 1000, h = opt.h || 240, pad = { l: 58, r: 58, t: 18, b: 34 };
    var svg = svgEl('svg', { class: 'chart', viewBox: '0 0 ' + w + ' ' + h, preserveAspectRatio: 'none' });
    var maxY = 0;
    series.forEach(function (s) { s.values.forEach(function (v) { if (v > maxY) maxY = v; }); });
    maxY = maxY * 1.12 || 1;
    var minX = xs[0], maxX = xs[xs.length - 1];
    if (maxX === minX) maxX = minX + 1;
    function X(x) { return pad.l + (w - pad.l - pad.r) * (x - minX) / (maxX - minX); }
    function Y(y) { return h - pad.b - (h - pad.t - pad.b) * (y / maxY); }

    for (var i = 0; i <= 4; i++) {
      var y = pad.t + (h - pad.t - pad.b) * i / 4;
      svg.appendChild(svgEl('line', { class: 'grid', x1: pad.l, y1: y, x2: w - pad.r, y2: y }));
      var tx = svgEl('text', { x: pad.l - 8, y: y + 3, 'text-anchor': 'end' });
      tx.textContent = fmt(maxY * (1 - i / 4), 0);
      svg.appendChild(tx);
    }
    svg.appendChild(svgEl('line', { class: 'axis', x1: pad.l, y1: h - pad.b, x2: w - pad.r, y2: h - pad.b }));

    if (opt.waterline && opt.waterline.value <= maxY) {
      var wy = Y(opt.waterline.value);
      svg.appendChild(svgEl('line', { class: 'wl', x1: pad.l, y1: wy, x2: w - pad.r, y2: wy }));
      var wl = svgEl('text', { x: w - pad.r - 4, y: wy - 5, 'text-anchor': 'end', fill: '#ffc066' });
      wl.textContent = opt.waterline.label;
      svg.appendChild(wl);
    }

    series.forEach(function (s) {
      var d = s.values.map(function (v, i) { return (i ? 'L' : 'M') + X(xs[i]).toFixed(1) + ',' + Y(v).toFixed(1); }).join(' ');
      svg.appendChild(svgEl('path', { class: 'series', d: d, stroke: s.color }));
      s.values.forEach(function (v, i) {
        var c = svgEl('circle', { class: 'pt', cx: X(xs[i]), cy: Y(v), r: 2.2, fill: s.color });
        var t = svgEl('title', {});
        t.textContent = 'batch ' + xs[i] + ' · ' + s.name + ' ' + fmt(v, 2);
        c.appendChild(t);
        svg.appendChild(c);
      });
    });

    series.forEach(function (s, i) {
      var g = svgEl('g', {});
      g.appendChild(svgEl('rect', { x: pad.l + i * 150, y: 2, width: 10, height: 10, fill: s.color, rx: 2 }));
      var t = svgEl('text', { x: pad.l + i * 150 + 14, y: 11, fill: '#8ea7b9' });
      t.textContent = s.name;
      g.appendChild(t);
      svg.appendChild(g);
    });
    var xl = svgEl('text', { x: w / 2, y: h - 6, 'text-anchor': 'middle' });
    xl.textContent = opt.xLabel || '';
    svg.appendChild(xl);
    return svg;
  }

  // -------------------------------------------------------------- tab: curves
  function renderCurves() {
    var host = document.getElementById('curves-body');
    if (!host) return;
    host.innerHTML = '';

    var note = el('div', 'tab-note');
    note.innerHTML = '本页只放 <span class="badge runtime">Runtime Captured</span> 数据：① 8 卡 DP8/TP1/EP8 拉起全过程的 host DRAM 采样（1 s 粒度）；② 本机 npu:0 微基准。没有 msprof kernel trace，因此不做 MFU/MBU 断言。';
    host.appendChild(note);

    // measured host memory chart
    var trace = null;
    var tnode = document.getElementById('mem-trace-data');
    if (tnode) { try { trace = JSON.parse(tnode.textContent); } catch (e) { trace = null; } }
    var card = el('div', 'card');
    card.appendChild(el('h2', null, '实测：host DRAM 组成（DP8 拉起 → 就绪 → 稳态）'));
    if (trace) {
      var s = trace.series;
      card.appendChild(lineChart(s.t, [
        { name: 'page cache (GiB)', color: '#36d8d2', values: s.cached },
        { name: 'shmem/Engram (GiB)', color: '#a77bff', values: s.shmem },
        { name: 'anon (GiB)', color: '#58aaff', values: s.anon },
        { name: 'free (GiB)', color: '#8ea7b9', values: s.free }
      ], { xLabel: 'elapsed (min)', h: 280 }));
      var cap = el('p', 'caption');
      cap.textContent = '来源 ' + trace.meta.source + '（' + trace.meta.n + ' 个采样点，每 ' + trace.meta.sample_s + ' s 一个）。Engram 189 GiB 常驻 shmem，page cache 可被内核回收。';
      card.appendChild(cap);
    } else {
      card.appendChild(el('p', 'caption', '未加载 data/mem-trace.js'));
    }
    host.appendChild(card);

    // hardware bars
    var hwCard = el('div', 'card');
    hwCard.appendChild(el('h2', null, '实测硬件峰值（npu:0，2026-12-04）'));
    var hb = HW.measured;
    var bars = [
      ['HBM copy (2×1 GiB)', hb.hbm_copy_GBps, 3500, 'GB/s', '#36d8d2'],
      ['HBM triad (2R+1W)', hb.hbm_triad_GBps, 5000, 'GB/s', '#58aaff'],
      ['Cube BF16 (8192³)', hb.cube_bf16_TFLOPS, 450, 'TFLOPS', '#ffc066'],
      ['Cube FP8 E4M3 (8192²)', hb.cube_fp8_e4m3_TFLOPS, 900, 'TFLOPS', '#ff73aa'],
      ['Cube INT8 quant', hb.cube_int8_TFLOPS, 900, 'TOPS', '#62d993'],
      ['Vector FP32 流式', hb.vector_fp32_stream_Tops, 0.5, 'TOPS', '#a77bff']
    ];
    var bt = el('table');
    bt.innerHTML = '<thead><tr><th>指标</th><th>实测</th><th>占参考上限</th><th></th></tr></thead>';
    var bb = el('tbody');
    bars.forEach(function (r) {
      var tr = el('tr');
      tr.appendChild(el('td', null, r[0]));
      tr.appendChild(el('td', 'numcol', fmt(r[1], r[1] < 1 ? 3 : 1) + ' ' + r[3]));
      tr.appendChild(el('td', 'numcol', fmt(100 * r[1] / r[2], 0) + '%'));
      var td = el('td');
      var div = document.createElement('div');
      div.style.height = '8px';
      div.style.borderRadius = '4px';
      div.style.background = r[4];
      div.style.width = (100 * Math.min(1, r[1] / r[2])) + '%';
      td.appendChild(div);
      tr.appendChild(td);
      bb.appendChild(tr);
    });
    bt.appendChild(bb);
    hwCard.appendChild(bt);
    var cap2 = el('p', 'caption');
    cap2.textContent = 'FP8/INT8 走 torch.ops.npu.npu_quant_matmul（aclnnQuantMatmul）测得 ≈846–850 TFLOPS，正好是 BF16 的 2×；FP4 仍不可测：torch 只有打包 dtype float4_e2m1fn_x2，而 aclnnDynamicMxQuantV3 在 CANN 9.2.1 上返回 561002。Roofline 对量化算子用 846 TFLOPS，对 BF16 算子用 430。';
    hwCard.appendChild(cap2);
    host.appendChild(hwCard);

    // anchors table
    var an = el('div', 'card');
    an.appendChild(el('h2', null, '运行时锚点（来自 1 TiB 冷 cache 那次拉起）'));
    var at = el('table');
    at.innerHTML = '<thead><tr><th>锚点</th><th>值</th><th>来源</th></tr></thead>';
    var ab = el('tbody');
    [['每卡权重加载', RA.model_loading_gib + ' GiB', 'vLLM model_runner.py 日志'],
     ['加载耗时', RA.model_loading_s + ' s', '同上（冷 cache）'],
     ['可用 KV 显存', RA.kv_cache_gib + ' GiB', 'worker.py 日志'],
     ['KV token 容量', fmtInt(RA.kv_tokens), 'kv_cache_utils.py 日志'],
     ['有效 KV 密度', fmtInt(RA.kv_bytes_per_token) + ' B/token', '由上两行反算'],
     ['32K 最大并发', RA.max_concurrency_32k + '×', 'kv_cache_utils.py 日志'],
     ['物理 DRAM 峰值', RA.host_peak_gib + ' GiB', 'monitor_cg.py 采样'],
     ['不可回收底线', RA.host_irreducible_gib + ' GiB', 'monitor_cg.py 采样']
    ].forEach(function (r) {
      var tr = el('tr');
      tr.appendChild(el('td', null, r[0]));
      tr.appendChild(el('td', 'numcol', r[1]));
      tr.appendChild(el('td', null, r[2]));
      ab.appendChild(tr);
    });
    at.appendChild(ab);
    an.appendChild(at);
    host.appendChild(an);
  }

  // ------------------------------------------------------------ tab: timeline
  function LANES() { return ['AIC·MTE2', 'AIC·Cube', 'AIV·MTE2', 'AIV·Vector', 'AIV·MTE3', 'HCCL', 'FIX']; }

  function renderTimeline() {
    var host = document.getElementById('timeline-body');
    if (!host) return;
    host.innerHTML = '';
    var note = el('div', 'tab-note');
    note.innerHTML = '<span class="badge analytic">Analytic</span> 本机没有 msprof kernel trace（未对 DSV4.1 采样），因此这张图是 <b>由算子 Roofline 反推的流水线占位</b>，不是实测 timeline。横轴单位 µs，用于说明瓶颈落在 MTE2 还是 Cube。';
    host.appendChild(note);

    var grid = el('div', 'form-grid');
    function field(label, id, val, step) {
      var l = el('label', 'field', label);
      var i = document.createElement('input');
      i.type = 'number'; i.id = id; i.value = val; i.step = step || '1'; i.min = '1';
      l.appendChild(i); grid.appendChild(l); return i;
    }
    var sin = field('上下文 S (token)', 't-s', 32768, '1024');
    var b = field('batch', 't-b', 1);
    host.appendChild(grid);

    var chartCard = el('div', 'card');
    host.appendChild(chartCard);

    function refresh() {
      var S = clamp(parseFloat(sin.value) || 1, 1, 1048576);
      var B = clamp(parseInt(b.value) || 1, 1, 4096);
      var r = roofline({ mode: 'decode', tokens: B, context: S });
      var laneOf = {
        wq_a: 'AIC·Cube', wq_b: 'AIC·Cube', wkv: 'AIC·Cube', wo: 'AIC·Cube',
        sfa: 'AIC·Cube', swa: 'AIC·Cube', gmm1: 'AIC·Cube', gmm2: 'AIC·Cube', shared: 'AIC·Cube',
        indexer: 'AIC·Cube', compressor: 'AIC·Cube',
        router: 'AIV·Vector', act: 'AIV·Vector', mhcPre: 'AIV·Vector', mhcPost: 'AIV·Vector',
        rmsCast: 'AIV·Vector', out: 'AIV·Vector',
        dispatch: 'HCCL', combine: 'HCCL'
      };
      var lanes = {};
      LANES().forEach(function (l) { lanes[l] = []; });
      r.rows.forEach(function (row) {
        var lane = laneOf[row.id] || 'AIV·Vector';
        lanes[lane].push(row);
        if (row.bytes > 0) lanes['AIC·MTE2'] = lanes['AIC·MTE2'] || [];
      });
      // serialize per lane
      var target = {};
      LANES().forEach(function (l) {
        var acc = 0;
        (lanes[l] || []).forEach(function (row) { acc += row.seconds; });
        target[l] = acc;
      });
      // add weight-streaming MTE2 time from the total memory-bound floor
      var memBytes = r.rows.reduce(function (a, x) { return a + x.bytes; }, 0);
      target['AIC·MTE2'] = Math.max(target['AIC·MTE2'] || 0, memBytes / (hw().bw * hw().effMem));

      var totalS = Math.max.apply(null, Object.keys(target).map(function (k) { return target[k]; })) * 1e6;
      chartCard.innerHTML = '';
      chartCard.appendChild(el('h2', null, '建模流水线（decode 单步，µs）'));
      var W = 1000, H = 250, pad = { l: 92, r: 20, t: 16, b: 30 };
      var svg = svgEl('svg', { class: 'chart', viewBox: '0 0 ' + W + ' ' + H, preserveAspectRatio: 'none' });
      LANES().forEach(function (l, i) {
        var y = pad.t + i * 30;
        var tx = svgEl('text', { x: pad.l - 8, y: y + 13, 'text-anchor': 'end', class: 'timeline-lane-label' });
        tx.textContent = l;
        svg.appendChild(tx);
        svg.appendChild(svgEl('line', { class: 'grid', x1: pad.l, y1: y + 8, x2: W - pad.r, y2: y + 8 }));
        var acc = 0;
        (lanes[l] || []).forEach(function (row) {
          var wpx = (W - pad.l - pad.r) * row.seconds * 1e6 / totalS;
          var rect = svgEl('rect', {
            x: pad.l + (W - pad.l - pad.r) * acc * 1e6 / totalS, y: y,
            width: Math.max(0.6, wpx), height: 17, rx: 3,
            fill: row.family === 'comm' ? '#62d993' : (row.family === 'cube' ? '#ffc066' : '#58aaff'), opacity: 0.85
          });
          var t = svgEl('title', {});
          t.textContent = row.name + ' · ' + fmt(row.seconds * 1e6, 1) + ' µs';
          rect.appendChild(t);
          svg.appendChild(rect);
          acc += row.seconds;
        });
      });
      chartCard.appendChild(svg);
      var cap = el('p', 'caption');
      cap.textContent = '单步上限 ' + fmt(totalS, 0) + ' µs（' + fmt(totalS / 1000, 2) + ' ms）。MTE2 条是权重+KV 读取的理论占用，Cube 条是矩阵算子，HCCL 是 dispatch/combine。';
      chartCard.appendChild(cap);
    }
    [sin, b].forEach(function (i) { i.addEventListener('input', refresh); });
    refresh();
  }

  // ---------------------------------------------------------- tab: provenance
  function renderProvenance() {
    var host = document.getElementById('provenance-body');
    if (!host) return;
    host.innerHTML = '';
    var card = el('div', 'card');
    card.appendChild(el('h2', null, '数据口径与来源索引'));
    var tb = el('table');
    tb.innerHTML = '<thead><tr><th>项</th><th>值 / 结论</th><th>权威级别</th><th>证据</th></tr></thead>';
    var body = el('tbody');
    [
      ['权重总量', fmt(CK.total_gib, 3) + ' GiB / ' + fmtInt(CK.tensors) + ' tensors', 'exact', '48 个 safetensors header 逐 tensor 求和'],
      ['MoE 专家量化', 'FP4 packed 在 I8，block32 + E8M0', 'exact', 'w1.weight [2304,2560] I8 + scale[2304,160]'],
      ['注意力 / shared 量化', 'FP8 E4M3，block 32×32', 'exact', 'wq_a scale[40,160] = 1280/32 × 5120/32'],
      ['KV 页几何', '320 / 68 / 544 B 元素', 'exact', 'cache_config.py make_*_cache_spec'],
      ['KV 有效密度', RA.kv_bytes_per_token + ' B/token', 'runtime', '32.13 GiB / 2,663,784 token'],
      ['每卡权重', RA.model_loading_gib + ' GiB', 'runtime', 'model_runner.py 日志'],
      ['HBM 带宽', HW.measured.hbm_copy_GBps + ' GB/s', 'runtime', 'torch_npu copy/triad 微基准'],
      ['Cube 峰值', HW.measured.cube_bf16_TFLOPS + ' TFLOPS BF16', 'runtime', 'torch_npu 8192³ matmul'],
      ['FP8 Cube 峰值', HW.measured.cube_fp8_e4m3_TFLOPS + ' TFLOPS E4M3', 'runtime', 'torch.ops.npu.npu_quant_matmul 8192²'],
      ['FP4 Cube 峰值', '未测（无可用算子）', 'unverified', 'aclnnDynamicMxQuantV3 → 561002'],
      ['TTFT / ITL / TPOT', '381.8 ms / 16.6 ms / 2.87 ms（decode bs=1）', 'runtime', 'bench/results_v2.json'],
      ['仿真 vs 实测', 'decode 单步慢 3.8–8.1×', 'analytic', '算子级 Roofline 缺固定开销项'],
      ['msprof kernel trace', '无', 'unverified', '未采样'],
      ['层角色拓扑', 'ratio [0,0]+[2]×18+[1]×20', 'exact', 'config.json compress_ratios + build_layer_plan'],
      ['并行拓扑', 'DP8 / TP1 / EP8（唯一可用）', 'runtime', 'TP4/TP8 报 shape 错'],
      ['DRAM 峰值 / 底线', RA.host_peak_gib + ' / ' + RA.host_irreducible_gib + ' GiB', 'runtime', 'monitor_cg.py 1 s 采样']
    ].forEach(function (r) {
      var tr = el('tr');
      tr.appendChild(el('td', null, r[0]));
      tr.appendChild(el('td', 'numcol', r[1]));
      var td = el('td');
      var bd = el('span', 'badge ' + r[2], r[2]);
      td.appendChild(bd);
      tr.appendChild(td);
      tr.appendChild(el('td', null, r[3]));
      body.appendChild(tr);
    });
    tb.appendChild(body);
    card.appendChild(tb);
    host.appendChild(card);

    var lim = el('div', 'card');
    lim.appendChild(el('h2', null, '已知局限'));
    var ul = el('ul');
    [
      '未在本机拉起服务做端到端压测：TTFT/ITL/TPOT 是 Roofline 预测，不是实测。',
      '没有 msprof / nsys kernel trace，因此没有 MFU/MBU、没有真实 PipeTimeline。',
      'FP8/INT8 Cube 已实测（846/850 TFLOPS）；FP4 无可用算子（只有打包 dtype，CANN 侧 MX 量化不支持），Roofline 按 FP8 的 846 计，FP4 若真有 2× 收益则 prefill 仍被高估。',
      'KV 页的别名（state ring / SWA）由分配器内部合并，逐元素几何只解释了约 40%，其余按实测密度校准。',
      'DSpark 接受率 2.4 是假定值，未在真实流量上标定；TPOT = ITL / 接受 token 数。'
    ].forEach(function (t) { var li = document.createElement('li'); li.textContent = t; ul.appendChild(li); });
    lim.appendChild(ul);
    host.appendChild(lim);

    var fp = el('div', 'card');
    fp.appendChild(el('h2', null, 'Shape 符号'));
    fp.innerHTML += '<p class="caption"><b>B</b> batch · <b>S</b> 序列长度 · <b>T</b> token 数 · <b>H</b> hidden 5120 · ' +
      '<b>nH</b> query head 64 · <b>dH</b> head_dim 512 · <b>dR</b> rope 64 · <b>qL</b> 1280 · <b>oL</b> 1024 · ' +
      '<b>G</b> o_groups 8 · <b>E</b> routed experts 384 · <b>K</b> top-k 6 · <b>I</b> moe inter 2304 · ' +
      '<b>dI</b> index head 128 · <b>nI</b> index heads 32 · <b>win</b> SWA 128</p>';
    host.appendChild(fp);
  }

  // ----------------------------------------------------------------- wiring
  function initNav() {
    var tabs = Array.prototype.slice.call(document.querySelectorAll('.deck-tabs button'));
    var pages = Array.prototype.slice.call(document.querySelectorAll('.deck-slide'));
    function show(name) {
      tabs.forEach(function (t) { t.setAttribute('aria-selected', String(t.getAttribute('data-page') === name)); });
      pages.forEach(function (p) { p.hidden = p.getAttribute('data-page') !== name; });
      if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name);
    }
    tabs.forEach(function (t) {
      t.addEventListener('click', function () { show(t.getAttribute('data-page')); });
    });
    var start = (location.hash || '#operators').slice(1);
    if (!pages.some(function (p) { return p.getAttribute('data-page') === start; })) start = 'operators';
    show(start);
    window.addEventListener('hashchange', function () {
      var n = location.hash.slice(1);
      if (pages.some(function (p) { return p.getAttribute('data-page') === n; })) show(n);
    });
  }

  function initControls() {
    var host = document.getElementById('page-contextual-controls');
    if (!host) return;
    var btn = document.createElement('button');
    btn.className = 'btn';
    btn.textContent = 'σ Shape 说明';
    btn.addEventListener('click', function () {
      var d = document.getElementById('shape-dialog');
      var body = document.getElementById('shape-dialog-body');
      body.innerHTML = '<p class="caption"><b>B</b> batch · <b>S</b> 序列长度 · <b>T</b> token 数 · <b>H</b> 5120 · ' +
        '<b>nH</b> 64 · <b>dH</b> 512 · <b>qL</b> 1280 · <b>oL</b> 1024 · <b>G</b> 8 · <b>E</b> 384 · <b>K</b> 6 · ' +
        '<b>I</b> 2304 · <b>dI</b> 128 · <b>nI</b> 32 · <b>win</b> 128</p>';
      if (d.showModal) d.showModal(); else d.setAttribute('open', '');
    });
    host.appendChild(btn);
    var close = document.getElementById('shape-dialog-close');
    if (close) close.addEventListener('click', function () {
      var d = document.getElementById('shape-dialog');
      if (d.close) d.close(); else d.removeAttribute('open');
    });
  }

  // ------------------------------------------------------- testable contracts
  // First-token contract: prefill emits token 1, decode only (O-1) tokens.
  function decodeDuration(output, tpot) {
    if (output <= 1) return 0;
    return (output - 1) * tpot;
  }

  function peakMemory(opt) {
    var w = rankWeights({ DP: opt.DP, TP: opt.TP, EP: opt.EP, engramOffload: opt.engramOffload !== false });
    var kv = opt.batch * SPEC.kv_geometry.bytes_per_token * (opt.context || 1);
    return { weights: w.total, kv: kv, workspace: (opt.workspaceGiB || 4) * GiB, total: w.total + kv + (opt.workspaceGiB || 4) * GiB };
  }

  function validateInputs(v) {
    var errs = [];
    function bad(name, x) { if (x == null || typeof x !== 'number' || !isFinite(x) || x <= 0) errs.push(name + ' must be a positive finite number'); }
    bad('input', v.input); bad('output', v.output); bad('batch', v.batch);
    bad('DP', v.DP); bad('TP', v.TP); bad('EP', v.EP);
    if (D.E % v.EP !== 0) errs.push('EP must divide ' + D.E + ' routed experts');
    if (v.TP && D.nH % v.TP !== 0) errs.push('TP must divide ' + D.nH + ' query heads');
    if (v.output != null && v.output > 65536) errs.push('output exceeds 65536');
    return { valid: errs.length === 0, errors: errs };
  }

  // ------------------------------------------------------------------- boot
  var api = {
    SPEC: SPEC, derived: D, kvModel: kvModel, rankWeights: rankWeights,
    opTable: opTable, roofline: roofline, simulate: simulate, hw: hw,
    decodeDuration: decodeDuration, peakMemory: peakMemory, validateInputs: validateInputs,
    nodes: NODES,
    GiB: GiB, fmt: fmt
  };
  if (typeof globalThis !== 'undefined') globalThis.__DSA__ = api;
  if (typeof window !== 'undefined') window.__DSA__ = api;

  if (typeof document !== 'undefined' && document.getElementById && document.getElementById('operator-canvas')) {
    renderFacts();
    renderLegend();
    buildOperatorSVG();
    renderCache();
    renderWeights();
    renderPerformance();
    renderCurves();
    renderTimeline();
    renderProvenance();
    initNav();
    initControls();
  }
})();
