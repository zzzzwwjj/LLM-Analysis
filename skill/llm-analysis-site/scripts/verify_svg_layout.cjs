#!/usr/bin/env node
/**
 * Zero-vision layout auditor: file-size ceiling + SVG text collision check +
 * deck-bar centred-tab symmetry. Catches the regressions that are invisible to
 * a text-only review bot but obvious to a human opening the deck.
 *
 * Usage:
 *   node verify_svg_layout.cjs <project-dir> [--max-bytes n] [--quiet]
 *
 * A <text> element carrying data-nocheck="1" is skipped (use ONLY for labels
 * that intentionally sit on top of another label, e.g. value-on-bar).
 */
'use strict';

const fs = require('node:fs');
const path = require('node:path');

const argv = process.argv.slice(2);
const dir = path.resolve(argv.find((a) => !a.startsWith('--')) || '.');
const flag = (name, dflt) => {
  const i = argv.indexOf(name);
  return i >= 0 && argv[i + 1] ? argv[i + 1] : dflt;
};
const MAX_FILE_BYTES = Number(flag('--max-bytes', 1024 * 1024));
const QUIET = argv.includes('--quiet');

let warnings = 0;
let errors = 0;
const skipDirs = new Set(['.git', 'node_modules', '__pycache__', 'raw']);

function walk(current, relBase = '') {
  const out = [];
  for (const ent of fs.readdirSync(current, { withFileTypes: true })) {
    const rel = relBase ? `${relBase}/${ent.name}` : ent.name;
    const full = path.join(current, ent.name);
    if (ent.isDirectory()) {
      if (!skipDirs.has(ent.name)) out.push(...walk(full, rel));
    } else if (ent.isFile()) {
      out.push({ rel, full, size: fs.statSync(full).size });
    }
  }
  return out;
}

const allFiles = walk(dir);

// 1. per-file ceiling (GitHub / corporate proxy safety)
for (const f of allFiles) {
  if (/\.(html|svg|js|json|css|csv)$/i.test(f.rel) && !f.rel.endsWith('.bundle.json') && f.size > MAX_FILE_BYTES) {
    console.warn(`WARN [size]: ${f.rel} is ${(f.size / 1024).toFixed(1)} KiB > ${(MAX_FILE_BYTES / 1024).toFixed(0)} KiB`);
    warnings += 1;
  }
}

// 2. text bounding-box collisions inside inline / standalone SVG
function estimateTextBoxes(markup, label) {
  const cleaned = markup
    .replace(/<(defs|title|desc|foreignObject|script|style)\b[\s\S]*?<\/\1>/gi, '')
    .replace(/<g\b[^>]*\bhidden\b[^>]*>[\s\S]*?<\/g>/gi, '');

  const texts = [];
  const re = /<text\b([^>]*)>([\s\S]*?)<\/text>/gi;
  let m;
  while ((m = re.exec(cleaned)) !== null) {
    const attrs = m[1];
    if (/data-nocheck/.test(attrs)) continue;
    const content = m[2].replace(/<[^>]+>/g, '').trim();
    if (!content) continue;
    const num = (k) => {
      const mm = attrs.match(new RegExp(`\\b${k}=["'](-?\\d+(?:\\.\\d+)?)["']`));
      return mm ? parseFloat(mm[1]) : NaN;
    };
    const x = num('x');
    const y = num('y');
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    const fs2 = parseFloat((attrs.match(/font-size[:=]["']?(\d+(?:\.\d+)?)/) || [])[1] || '12');
    const anchor = (attrs.match(/text-anchor[:=]["']?(start|middle|end)/) || [])[1] || 'start';
    let em = 0;
    for (const ch of content) em += ch.charCodeAt(0) > 255 ? 1.0 : 0.58;
    const w = em * fs2;
    const h = fs2 * 1.1;
    const left = anchor === 'middle' ? x - w / 2 : anchor === 'end' ? x - w : x;
    const top = y - h * 0.82;
    texts.push({ left, top, right: left + w, bottom: top + h, content: content.slice(0, 26), x, y });
  }

  let collisions = 0;
  for (let i = 0; i < texts.length; i += 1) {
    for (let j = i + 1; j < texts.length; j += 1) {
      const a = texts[i];
      const b = texts[j];
      const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (ox > 6 && oy > 4) {
        console.warn(`WARN [text-overlap] ${label}: "${a.content}" (${a.x},${a.y}) × "${b.content}" (${b.x},${b.y})`);
        collisions += 1;
        warnings += 1;
      }
    }
  }
  return collisions;
}

for (const hf of allFiles.filter((f) => f.rel.endsWith('.html') && f.rel !== 'index.html' && !f.rel.includes('/'))) {
  const html = fs.readFileSync(hf.full, 'utf8');
  let idx = 0;
  for (const match of html.matchAll(/<svg\b([^>]*)>([\s\S]*?)<\/svg>/gi)) {
    idx += 1;
    const id = (match[1].match(/\bid=["']([^"']+)["']/) || [])[1] || `svg#${idx}`;
    estimateTextBoxes(match[2], `${hf.rel}#${id}`);
  }
}
for (const sf of allFiles.filter((f) => f.rel.endsWith('.svg'))) {
  estimateTextBoxes(fs.readFileSync(sf.full, 'utf8'), sf.rel);
}

// 3. deck-bar must keep 3 columns so the tab strip never drifts when controls hide
const entry = allFiles.find((f) => f.rel.endsWith('.html') && f.rel !== 'index.html' && !f.rel.includes('/'));
if (entry) {
  const html = fs.readFileSync(entry.full, 'utf8');
  const bar = html.match(/\.deck-bar\s*\{([\s\S]*?)\}/);
  if (bar && !/grid-template-columns/.test(bar[1])) {
    console.warn('WARN [deck-bar]: .deck-bar has no grid-template-columns; tab strip may drift');
    warnings += 1;
  }
}

if (!QUIET) {
  console.log(`layout audit: ${allFiles.length} files, ${warnings} warning(s), ${errors} error(s)`);
}
if (errors > 0) process.exit(1);
