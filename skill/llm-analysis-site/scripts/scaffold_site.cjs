#!/usr/bin/env node
/**
 * Zero-dependency scaffolder for an interactive LLM analysis deck.
 *
 * Usage:
 *   node scaffold_site.cjs <target-dir> --slug <model-slug> --title "<Display Name>"
 *        [--entry <slug>_analysis.html] [--lang zh-CN] [--force]
 *
 * Creates (never overwrites unless --force):
 *   .nojekyll, index.html (hash/query preserving redirect), <entry>.html,
 *   src/custom.css, src/engine.js, data/model-spec.json, tests/audit.test.cjs
 */
'use strict';

const fs = require('node:fs');
const path = require('node:path');

function parseArgs(argv) {
  const o = { dir: null, slug: 'model', title: 'LLM Architecture & PD Analysis', entry: null, lang: 'zh-CN', force: false };
  for (let i = 2; i < argv.length; i += 1) {
    const a = argv[i];
    const next = () => argv[++i];
    if (a === '--slug') o.slug = next().toLowerCase().replace(/[^a-z0-9_-]/g, '-');
    else if (a === '--title') o.title = next();
    else if (a === '--entry') o.entry = next();
    else if (a === '--lang') o.lang = next();
    else if (a === '--force') o.force = true;
    else if (!a.startsWith('--') && !o.dir) o.dir = a;
  }
  if (!o.dir) {
    console.error('Usage: node scaffold_site.cjs <target-dir> --slug <slug> --title "<Name>"');
    process.exit(1);
  }
  o.entry = o.entry || `${o.slug}_analysis.html`;
  return o;
}

const o = parseArgs(process.argv);
const root = path.resolve(o.dir);
for (const sub of ['src', 'data', 'tests', 'docs', 'assets']) fs.mkdirSync(path.join(root, sub), { recursive: true });

function write(rel, body) {
  const full = path.join(root, rel);
  if (fs.existsSync(full) && !o.force) {
    console.log(`skip (exists) ${rel}`);
    return;
  }
  fs.writeFileSync(full, body.endsWith('\n') ? body : `${body}\n`, 'utf8');
  console.log(`write ${rel}`);
}

write('.nojekyll', '');

write('index.html', `<!doctype html>
<html lang="${o.lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${o.title}</title>
<meta http-equiv="refresh" content="0;url=./${o.entry}">
<script>location.replace('./${o.entry}' + location.search + location.hash);</script>
</head>
<body><p><a href="./${o.entry}">open deck</a></p></body>
</html>`);

write(o.entry, `<!doctype html>
<html lang="${o.lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${o.title}</title>
<style id="custom-style">/* build injects src/custom.css */</style>
</head>
<body>
<main class="deck-shell">
  <nav class="deck-bar" aria-label="tabs">
    <label class="model-choice">模型
      <select id="simulation-model"><option value="${o.slug}">${o.title}</option></select>
    </label>
    <div class="deck-tabs" role="tablist">
      <button role="tab" aria-selected="true" data-page="operators">1 · 算子框图</button>
      <button role="tab" aria-selected="false" data-page="cache">2 · KV cache</button>
      <button role="tab" aria-selected="false" data-page="weights">3 · 显存</button>
      <button role="tab" aria-selected="false" data-page="performance">4 · P/D 仿真</button>
      <button role="tab" aria-selected="false" data-page="curves">5 · 曲线</button>
      <button role="tab" aria-selected="false" data-page="timeline">6 · 流水线</button>
      <button role="tab" aria-selected="false" data-page="provenance">7 · 口径</button>
    </div>
    <div class="deck-controls" id="page-contextual-controls"></div>
  </nav>
  <div class="deck-stage">
    ${['operators: operator canvas', 'cache: KV cache groups', 'weights: per-rank HBM', 'performance: P/D simulator', 'curves: measured curves', 'timeline: kernel pipeline', 'provenance: provenance index']
      .map((p, i) => {
        const [page, label] = p.split(': ');
        return `<section class="deck-slide" id="${page}-page" data-page="${page}"${i ? ' hidden' : ''}>\n      <div class="wrap" id="${page}-body">${label}</div>\n    </section>`;
      }).join('\n    ')}
  </div>
</main>
<script id="model-spec-data" type="application/json">{"placeholder":true}</script>
<script id="engine-script">/* build injects src/engine.js */</script>
</body>
</html>`);

write('src/custom.css', `:root{--bg:#07111b;--panel:#0c1a26;--stroke:#29445a;--text:#edf6fb;--muted:#8ea7b9;--cyan:#36d8d2;--amber:#ffc066;--bad:#ff8c8c}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif;font-size:14px}
.deck-shell{position:fixed;inset:0;display:flex;flex-direction:column}
.deck-bar{display:grid;grid-template-columns:260px 1fr 300px;align-items:center;gap:12px;padding:8px 16px;background:#0d1e2c;border-bottom:1px solid var(--stroke)}
.deck-tabs{display:flex;justify-content:center;gap:6px;flex-wrap:wrap}
.deck-tabs button{background:var(--panel);color:var(--muted);border:1px solid var(--stroke);border-radius:999px;padding:6px 12px;font-size:12px;cursor:pointer}
.deck-tabs button[aria-selected="true"]{color:#04121a;background:var(--cyan);border-color:var(--cyan);font-weight:600}
.deck-stage{position:relative;flex:1;min-height:0}
.deck-slide{position:absolute;inset:0;overflow:auto;padding:16px 20px 32px}
.deck-slide[hidden]{display:none}
.wrap{max-width:1500px;margin:0 auto}
.mono,.num{font-family:Consolas,ui-monospace,monospace;font-variant-numeric:tabular-nums}
caption,.caption{color:var(--muted);font-size:12px}
svg text{font-family:Consolas,ui-monospace,monospace}
@media print{@page{size:landscape;margin:0}.deck-bar{display:none!important}.deck-slide,.deck-slide[hidden]{position:relative;display:block!important;width:100vw;height:100vh;break-after:page;page-break-after:always}}`);

write('src/engine.js', `(function(){
  'use strict';
  var node=typeof document!=='undefined'&&document.getElementById?document.getElementById('model-spec-data'):null;
  var SPEC=node&&node.textContent?JSON.parse(node.textContent):null;
  if(!SPEC) return;
  var api={SPEC:SPEC};
  globalThis.__DSA__=api;
  if(typeof document!=='undefined'&&document.getElementById&&document.getElementById('operators-canvas')){
    /* render tabs here */
  }
})();`);

write('data/model-spec.json', JSON.stringify({
  meta: { model: o.title, slug: o.slug },
  config: { hidden_size: 0, num_hidden_layers: 0 },
  checkpoint: { total_bytes: 0, families: {} },
  hardware: { peak: { hbm_TBps: 0, cube_bf16_TFLOPS: 0 } },
  runtime_anchors: {}
}, null, 1));

write('tests/audit.test.cjs', `#!/usr/bin/env node
'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const root=path.resolve(__dirname,'..');
const entry=fs.readdirSync(root).find(f=>f.endsWith('.html')&&f!=='index.html');
const html=fs.readFileSync(path.join(root,entry),'utf8');
let ok=0;
function check(name,fn){try{fn();ok++;console.log('  ok   '+name);}catch(e){console.error('  FAIL '+name+': '+e.message);process.exitCode=1;}}
check('every inline script parses',()=>{
  for(const [,attrs,body] of html.matchAll(/<script\\b([^>]*)>([\\s\\S]*?)<\\/script>/g)){
    if(/application\\/json/.test(attrs)){JSON.parse(body);continue;}
    if(/\\bsrc=/.test(attrs)||!body.trim())continue;
    new vm.Script(body);
  }
});
check('model spec embedded',()=>{ if(!/id="model-spec-data"/.test(html)) throw new Error('missing model-spec-data'); });
console.log('\\n'+ok+' check(s) passed');
`);

console.log(`\nscaffolded ${root} (entry=${o.entry})`);
console.log(`next: edit data/model-spec.json + src/engine.js, then run`);
console.log(`  node ${path.join(__dirname, 'build_and_verify.cjs')} ${root}`);
