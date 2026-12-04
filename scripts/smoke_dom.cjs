#!/usr/bin/env node
/**
 * Headless render smoke test — no browser, no jsdom, no screenshots.
 * Provides the minimal DOM surface the deck engine touches, then executes the
 * built HTML's scripts and asserts that every tab actually produced nodes.
 *
 * Usage: node scripts/smoke_dom.cjs [entry.html]
 */
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const entry = process.argv[2]
  || fs.readdirSync(root).find((f) => f.endsWith('.html') && f !== 'index.html');
const html = fs.readFileSync(path.join(root, entry), 'utf8');

class ClassList {
  constructor() { this.set = new Set(); }
  add(...c) { c.forEach((x) => this.set.add(x)); }
  remove(...c) { c.forEach((x) => this.set.delete(x)); }
  contains(c) { return this.set.has(c); }
  toggle(c) { if (this.set.has(c)) this.set.delete(c); else this.set.add(c); }
}

let nodeCount = 0;
class El {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.children = [];
    this.attrs = {};
    this.style = {};
    this.classList = new ClassList();
    this._text = '';
    this.dataset = {};
    this.listeners = {};
    nodeCount += 1;
  }
  get textContent() { return this._text; }
  set textContent(v) { this._text = String(v); this.children = []; }
  set innerHTML(v) { this._html = String(v); this.children = []; }
  get innerHTML() { return this._html || ''; }
  appendChild(child) { this.children.push(child); child.parentNode = this; return child; }
  insertBefore(child) { this.children.unshift(child); return child; }
  removeChild(child) { this.children = this.children.filter((c) => c !== child); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] == null ? null : this.attrs[k]; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  dispatch(type, ev) { (this.listeners[type] || []).forEach((f) => f(ev || { target: this })); }
  querySelectorAll(sel) {
    const out = [];
    (function walk(n) {
      n.children.forEach((c) => {
        if (sel.startsWith('.') ? c.classList.contains(sel.slice(1)) : c.tagName === sel.toUpperCase()) out.push(c);
        walk(c);
      });
    })(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  showModal() { this.open = true; }
  close() { this.open = false; }
}

const registry = new Map();
function mk(id, tag) {
  const n = new El(tag || 'div');
  if (id) { n.attrs.id = id; registry.set(id, n); }
  return n;
}

// seed every id the engine asks for
[
  'model-facts', 'df-legend', 'operator-canvas', 'df-detail', 'cache-body', 'weights-body',
  'performance-body', 'curves-body', 'timeline-body', 'provenance-body',
  'page-contextual-controls', 'shape-dialog', 'shape-dialog-body', 'shape-dialog-close',
  'simulation-model'
].forEach((id) => mk(id, id.includes('canvas') ? 'svg' : 'div'));

// data blocks
for (const m of html.matchAll(/<script[^>]*id="([^"]+)"[^>]*type="application\/json"[^>]*>([\s\S]*?)<\/script>/g)) {
  const n = mk(m[1], 'script');
  n.textContent = m[2];
}

const tabs = ['operators', 'cache', 'weights', 'performance', 'curves', 'timeline', 'provenance'].map((p) => {
  const b = new El('button');
  b.setAttribute('data-page', p);
  return b;
});
const slides = tabs.map((b) => {
  const s = new El('section');
  s.setAttribute('data-page', b.getAttribute('data-page'));
  return s;
});

const document = {
  getElementById: (id) => registry.get(id) || null,
  createElement: (tag) => new El(tag),
  createElementNS: (ns, tag) => new El(tag),
  querySelectorAll: (sel) => {
    if (sel === '.deck-tabs button') return tabs;
    if (sel === '.deck-slide') return slides;
    return [];
  },
  addEventListener() {},
  currentScript: null,
  body: new El('body'),
  createTextNode: (t) => { const n = new El('#text'); n.textContent = t; return n; }
};

const sandbox = {
  console,
  document,
  window: { addEventListener() {} },
  location: { hash: '' },
  history: { replaceState() {} },
  requestAnimationFrame: (fn) => fn(),
  setTimeout,
  fetch: undefined
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);

const scripts = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)]
  .map((m) => m[1])
  .filter((b) => b.trim() && !/^\s*\{/.test(b));

let executed = 0;
for (const body of scripts) {
  if (!body.includes('__DSA__')) continue;
  new vm.Script(body, { filename: entry }).runInContext(sandbox);
  executed += 1;
}

const api = sandbox.__DSA__;
if (!api) {
  console.error('FAIL: engine did not expose __DSA__');
  process.exit(1);
}

const expectations = [
  ['model-facts', 4, 'KPI ribbon'],
  ['operator-canvas', 40, 'operator SVG (nodes + wires)'],
  ['df-detail', 4, 'detail drawer sections'],
  ['cache-body', 4, 'cache tab cards'],
  ['weights-body', 3, 'weights tab'],
  ['performance-body', 3, 'performance tab'],
  ['curves-body', 2, 'curves tab'],
  ['timeline-body', 3, 'timeline tab'],
  ['provenance-body', 3, 'provenance tab']
];

let failed = 0;
for (const [id, min, label] of expectations) {
  const n = registry.get(id);
  const count = n ? n.children.length : 0;
  const ok = count >= min;
  console.log(`${ok ? '  ok  ' : '  FAIL'} ${id.padEnd(22)} ${String(count).padStart(4)} children (need ≥${min}) — ${label}`);
  if (!ok) failed += 1;
}

// exercise the interactive paths: input events + tab switches + node clicks
function fire(id, type) {
  const n = registry.get(id);
  const input = n && n.querySelector('input');
  if (input) input.dispatch('input');
}
['kv-avail', 'w-dp', 'p-batch', 't-s'].forEach((id) => fire(id, 'input'));
tabs.forEach((t) => t.dispatch('click'));
const svg = registry.get('operator-canvas');
const clickable = svg.querySelectorAll('.df-node');
console.log(`  info  interactive nodes: ${clickable.length}, tab clicks: ${tabs.length}`);

// text-collision audit over the *runtime* SVG (the static auditor cannot see it)
const svgRoot = registry.get('operator-canvas');
const textBoxes = [];
(function collect(n) {
  n.children.forEach((c) => {
    if (c.tagName === 'TEXT') {
      const x = parseFloat(c.getAttribute('x'));
      const y = parseFloat(c.getAttribute('y'));
      const content = (c.textContent || '').trim();
      const fs2 = parseFloat(c.getAttribute('font-size') || '12');
      const anchor = c.getAttribute('text-anchor') || 'start';
      if (Number.isFinite(x) && Number.isFinite(y) && content) {
        let em = 0;
        for (const ch of content) em += ch.charCodeAt(0) > 255 ? 1.0 : 0.58;
        const w = em * fs2;
        const h = fs2 * 1.1;
        const left = anchor === 'middle' ? x - w / 2 : anchor === 'end' ? x - w : x;
        textBoxes.push({ left, top: y - h * 0.82, right: left + w, bottom: y - h * 0.82 + h, content: content.slice(0, 24), x, y });
      }
    }
    collect(c);
  });
})(svgRoot);

let collisions = 0;
for (let i = 0; i < textBoxes.length; i += 1) {
  for (let j = i + 1; j < textBoxes.length; j += 1) {
    const a = textBoxes[i];
    const b = textBoxes[j];
    const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
    const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    if (ox > 6 && oy > 4) {
      console.warn(`  WARN text overlap: "${a.content}" (${a.x},${a.y}) x "${b.content}" (${b.x},${b.y})`);
      collisions += 1;
    }
  }
}
console.log(`  info  operator SVG text boxes: ${textBoxes.length}, overlaps: ${collisions}`);
if (collisions > 0) failed += 1;

const total = [...registry.values()].reduce((a, n) => a + countAll(n), 0);
function countAll(n) { return 1 + n.children.reduce((a, c) => a + countAll(c), 0); }
console.log(`\nDOM smoke: ${executed} engine script(s), ${total} nodes materialised, ${failed} failed tab(s)`);
if (failed) process.exit(1);
console.log('RENDER OK');
