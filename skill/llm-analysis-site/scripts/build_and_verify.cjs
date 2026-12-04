#!/usr/bin/env node
/**
 * Idempotent builder / synchroniser / verifier for a single-file analysis deck.
 *
 * Contract (override any of it with flags):
 *   src/custom.css        -> <style id="custom-style">
 *   src/engine.js         -> <script id="engine-script">
 *   data/model-spec.json  -> <script id="model-spec-data" type="application/json">
 *   data/*.bundle.json    -> data/<name>.js synchronous loaders, id="<name>-data"
 *   tests/*.test.cjs      -> executed with node
 *
 * Usage:
 *   node build_and_verify.cjs [project-dir] [options]
 *     --entry <file.html>    entry deck (default: first *.html except index.html)
 *     --css <rel>            default src/custom.css
 *     --engine <rel>         default src/engine.js
 *     --spec <rel>           default data/model-spec.json
 *     --max-bytes <n>        per-file ceiling (default 1048576)
 *     --check                fail if the master html is out of sync (CI mode)
 *     --no-tests             skip tests/*.test.cjs
 *     --no-layout            skip the SVG/layout auditor
 */
'use strict';

const crypto = require('node:crypto');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function parseArgs(argv) {
  const o = {
    dir: process.cwd(), entry: null, css: 'src/custom.css', engine: 'src/engine.js',
    spec: 'data/model-spec.json', maxBytes: 1024 * 1024, check: false, tests: true, layout: true
  };
  for (let i = 2; i < argv.length; i += 1) {
    const a = argv[i];
    const next = () => argv[++i];
    if (a === '--entry') o.entry = next();
    else if (a === '--css') o.css = next();
    else if (a === '--engine') o.engine = next();
    else if (a === '--spec') o.spec = next();
    else if (a === '--max-bytes') o.maxBytes = Number(next());
    else if (a === '--check') o.check = true;
    else if (a === '--no-tests') o.tests = false;
    else if (a === '--no-layout') o.layout = false;
    else if (!a.startsWith('--')) o.dir = a;
  }
  return o;
}

const opts = parseArgs(process.argv);
const root = path.resolve(opts.dir);
const readUtf8 = (p) => fs.readFileSync(p, 'utf8').replace(/^\uFEFF/, '');

function findEntry() {
  if (opts.entry) return path.resolve(root, opts.entry);
  const cands = fs.readdirSync(root).filter((f) => f.endsWith('.html') && f !== 'index.html');
  if (!cands.length) throw new Error('no entry *.html found in ' + root);
  return path.join(root, cands[0]);
}

const htmlPath = findEntry();
const original = readUtf8(htmlPath);
const newline = original.includes('\r\n') ? '\r\n' : '\n';
let html = original.replace(/\r\n/g, '\n');

function replaceTagById(tag, id, body, attrs = '') {
  const block = `<${tag} id="${id}"${attrs}>\n${body.trim()}\n</${tag}>`;
  const re = new RegExp(`<${tag}\\b[^>]*\\bid="${id}"[^>]*>[\\s\\S]*?<\\/${tag}>`);
  if (re.test(html)) {
    html = html.replace(re, () => block);
  } else {
    const marker = tag === 'style' ? '</head>' : '</body>';
    if (!html.includes(marker)) throw new Error(`marker ${marker} missing in ${htmlPath}`);
    html = html.replace(marker, `${block}\n${marker}`);
  }
}

const cssPath = path.join(root, opts.css);
if (fs.existsSync(cssPath)) replaceTagById('style', 'custom-style', readUtf8(cssPath));

const specPath = path.join(root, opts.spec);
if (fs.existsSync(specPath)) {
  const id = path.basename(opts.spec).replace(/\.json$/, '');
  const compact = JSON.stringify(JSON.parse(readUtf8(specPath))).replace(/</g, '\\u003c');
  const block = `<script id="${id}-data" type="application/json">${compact}</script>`;
  const re = new RegExp(`<script\\b[^>]*\\bid="${id}-data"[^>]*>[\\s\\S]*?<\\/script>`);
  if (re.test(html)) html = html.replace(re, () => block);
  else html = html.replace('</body>', `${block}\n</body>`);
}

const enginePath = path.join(root, opts.engine);
if (fs.existsSync(enginePath)) replaceTagById('script', 'engine-script', readUtf8(enginePath));

// data/*.bundle.json -> file:// safe synchronous loaders
const dataDir = path.join(root, 'data');
if (fs.existsSync(dataDir)) {
  for (const file of fs.readdirSync(dataDir).filter((f) => f.endsWith('.bundle.json'))) {
    const baseName = file.slice(0, -'.bundle.json'.length);
    const scriptId = `${baseName}-data`;
    const outRel = `data/${baseName}.js`;
    const payload = JSON.stringify(JSON.parse(readUtf8(path.join(dataDir, file)))).replace(/</g, '\\u003c');
    const loader =
      `(() => {\n` +
      `  const node = document.createElement('script');\n` +
      `  node.id = ${JSON.stringify(scriptId)}; node.type = 'application/json';\n` +
      `  node.textContent = JSON.stringify(${payload});\n` +
      `  document.currentScript.before(node);\n` +
      `})();\n`;
    if (!opts.check) fs.writeFileSync(path.join(root, outRel), loader, 'utf8');
    const tag = `<script id="${scriptId}-loader" src="${outRel}"></script>`;
    const re = new RegExp(`<script\\b[^>]*\\bid="${scriptId}(?:-loader)?"[^>]*>[\\s\\S]*?<\\/script>`);
    if (re.test(html)) html = html.replace(re, () => tag);
    else html = html.replace('<script id="engine-script">', `${tag}\n<script id="engine-script">`);
  }
}

if (opts.check) {
  if (html !== original.replace(/\r\n/g, '\n')) {
    console.error('FAIL: master html is out of sync with src/ or data/. Re-run without --check.');
    process.exit(1);
  }
  console.log('CHECK OK: master html in sync.');
} else {
  fs.writeFileSync(htmlPath, html.replace(/\n/g, newline), 'utf8');
}

// syntax + size validation
for (const [, attrs, body] of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)) {
  if (/\bsrc=/.test(attrs)) {
    const src = attrs.match(/src=["']([^"']+)["']/);
    if (src && !src[1].startsWith('http') && !fs.existsSync(path.join(root, src[1].split('?')[0]))) {
      throw new Error('missing local script asset: ' + src[1]);
    }
  } else if (/application\/json/.test(attrs)) {
    JSON.parse(body);
  } else if (body.trim()) {
    new vm.Script(body);
  }
}

const size = Buffer.byteLength(html, 'utf8');
const sha = crypto.createHash('sha256').update(html, 'utf8').digest('hex').slice(0, 8);
console.log(`validated ${path.basename(htmlPath)}: ${(size / 1024).toFixed(1)} KiB (sha256=${sha})`);
if (size > opts.maxBytes) {
  console.warn(`WARN: entry exceeds ${(opts.maxBytes / 1024).toFixed(0)} KiB; move bulky JSON into data/*.bundle.json`);
}

if (opts.layout) {
  const auditor = path.join(__dirname, 'verify_svg_layout.cjs');
  if (fs.existsSync(auditor)) {
    execFileSync(process.execPath, [auditor, root, '--max-bytes', String(opts.maxBytes)], { stdio: 'inherit', cwd: root });
  }
}

if (opts.tests) {
  const testsDir = path.join(root, 'tests');
  if (fs.existsSync(testsDir)) {
    const files = fs.readdirSync(testsDir).filter((f) => f.endsWith('.test.cjs')).sort();
    for (const f of files) {
      console.log(`\n== tests/${f} ==`);
      execFileSync(process.execPath, [path.join(testsDir, f)], { stdio: 'inherit', cwd: root });
    }
  }
}

console.log(`\nSUCCESS: build & verification complete. cache-buster: ?v=${sha}`);
