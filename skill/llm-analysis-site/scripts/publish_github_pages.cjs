#!/usr/bin/env node
/**
 * Publish a static analysis deck to GitHub Pages — dependency-free.
 *
 * Auth (first match wins):
 *   --token-file <path>   file containing a token (one line)
 *   GITHUB_TOKEN / GH_TOKEN env var
 *   `gh auth token`
 *
 * Usage:
 *   node publish_github_pages.cjs <site-dir> --repo <owner/name|name> [--entry <file.html>]
 *        [--token-file .gh_token.txt] [--message "..."] [--branch main]
 *        [--max-bytes 1048576] [--private] [--dry-run]
 *
 * Behind a TLS-inspecting proxy (corporate CA), Node's bundled trust store may
 * reject GitHub with SELF_SIGNED_CERT_IN_CHAIN. Point Node at the system bundle:
 *   NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt node publish_github_pages.cjs ...
 */
'use strict';

const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

function parseArgs(argv) {
  const o = {
    dir: null, repo: null, entry: null, tokenFile: null, message: null,
    branch: 'main', maxBytes: 1024 * 1024, privateRepo: false, dryRun: false,
    exclude: ['node_modules', '.git', '__pycache__']
  };
  for (let i = 2; i < argv.length; i += 1) {
    const a = argv[i];
    const next = () => argv[++i];
    if (a === '--repo') o.repo = next();
    else if (a === '--entry') o.entry = next();
    else if (a === '--token-file') o.tokenFile = next();
    else if (a === '--message') o.message = next();
    else if (a === '--branch') o.branch = next();
    else if (a === '--max-bytes') o.maxBytes = Number(next());
    else if (a === '--exclude') o.exclude.push(next());
    else if (a === '--private') o.privateRepo = true;
    else if (a === '--dry-run') o.dryRun = true;
    else if (!a.startsWith('--') && !o.dir) o.dir = a;
  }
  if (!o.dir || !o.repo) {
    console.error('Usage: node publish_github_pages.cjs <site-dir> --repo <owner/name|name> [options]');
    process.exit(1);
  }
  return o;
}

function resolveToken(o) {
  if (o.tokenFile && fs.existsSync(o.tokenFile)) {
    const t = fs.readFileSync(o.tokenFile, 'utf8').trim();
    if (t) return t;
  }
  if (process.env.GITHUB_TOKEN) return process.env.GITHUB_TOKEN.trim();
  if (process.env.GH_TOKEN) return process.env.GH_TOKEN.trim();
  const res = spawnSync('gh', ['auth', 'token'], { encoding: 'utf8' });
  if (res.status === 0 && res.stdout.trim()) return res.stdout.trim();
  return null;
}

function walk(dir, relBase, skip, out) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ent.name === '.DS_Store') continue;
    const rel = relBase ? `${relBase}/${ent.name}` : ent.name;
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      if (!skip.has(ent.name)) walk(full, rel, skip, out);
    } else if (ent.isFile()) {
      out.push({ rel, full, size: fs.statSync(full).size });
    }
  }
  return out;
}

async function api(token, method, endpoint, body) {
  const res = await fetch(`https://api.github.com${endpoint}`, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: 'application/vnd.github+json',
      'X-GitHub-Api-Version': '2022-11-28',
      'User-Agent': 'llm-analysis-site-publisher',
      ...(body ? { 'Content-Type': 'application/json' } : {})
    },
    body: body ? JSON.stringify(body) : undefined
  });
  const text = await res.text();
  let json = null;
  try { json = text ? JSON.parse(text) : null; } catch { json = null; }
  return { ok: res.ok, status: res.status, json, text };
}

async function main() {
  const o = parseArgs(process.argv);
  const root = path.resolve(o.dir);
  if (!fs.existsSync(root)) throw new Error('site dir not found: ' + root);

  const htmls = fs.readdirSync(root).filter((f) => f.endsWith('.html') && f !== 'index.html');
  const entryHtml = o.entry || htmls[0];
  if (!entryHtml || !fs.existsSync(path.join(root, entryHtml))) {
    throw new Error('no entry html in ' + root);
  }

  // .nojekyll + index.html redirector (GitHub Pages needs both for raw static serving)
  if (!fs.existsSync(path.join(root, '.nojekyll'))) fs.writeFileSync(path.join(root, '.nojekyll'), '', 'utf8');
  if (!fs.existsSync(path.join(root, 'index.html'))) {
    fs.writeFileSync(path.join(root, 'index.html'),
      `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">` +
      `<meta http-equiv="refresh" content="0;url=./${entryHtml}">` +
      `<script>location.replace('./${entryHtml}'+location.search+location.hash);</script>` +
      `</head><body><a href="./${entryHtml}">open deck</a></body></html>\n`, 'utf8');
  }

  const skip = new Set(o.exclude);
  const files = walk(root, '', skip, []);
  const oversized = files.filter((f) => f.size > o.maxBytes);
  if (oversized.length) {
    console.error('Refusing to publish: files exceed --max-bytes:');
    oversized.forEach((f) => console.error(`  ${(f.size / 1024).toFixed(0)} KiB  ${f.rel}`));
    process.exit(1);
  }

  const rev = crypto.createHash('sha256').update(fs.readFileSync(path.join(root, entryHtml))).digest('hex').slice(0, 7);

  if (o.dryRun) {
    console.log(`[dry-run] ${files.length} files, entry=${entryHtml}, rev=${rev}`);
    console.log(`[dry-run] target repo ${o.repo}, branch ${o.branch}`);
    return;
  }

  const token = resolveToken(o);
  if (!token) throw new Error('no GitHub token (use --token-file, GITHUB_TOKEN, or gh auth login)');

  const who = await api(token, 'GET', '/user');
  if (!who.ok) throw new Error(`token rejected (${who.status}): ${who.text.slice(0, 200)}`);
  const login = who.json.login;
  const fullRepo = o.repo.includes('/') ? o.repo : `${login}/${o.repo}`;
  const [owner, name] = fullRepo.split('/');
  const message = o.message || `Publish ${entryHtml}`;

  const repoInfo = await api(token, 'GET', `/repos/${fullRepo}`);
  if (!repoInfo.ok) {
    console.log(`creating ${fullRepo}…`);
    const created = await api(token, 'POST', '/user/repos', {
      name, private: o.privateRepo, description: 'Interactive LLM architecture / memory / performance analysis'
    });
    if (!created.ok) throw new Error(`create repo failed (${created.status}): ${created.text.slice(0, 300)}`);
  }

  // base commit (repository may be brand new / empty)
  let baseCommit = null;
  let baseTree = null;
  const ref = await api(token, 'GET', `/repos/${fullRepo}/git/ref/heads/${o.branch}`);
  if (ref.ok && ref.json && ref.json.object) {
    baseCommit = ref.json.object.sha;
    const commit = await api(token, 'GET', `/repos/${fullRepo}/git/commits/${baseCommit}`);
    if (commit.ok) baseTree = commit.json.tree.sha;
  } else {
    const init = await api(token, 'PUT', `/repos/${fullRepo}/contents/.nojekyll`, {
      message: 'initialise repository', content: Buffer.from('').toString('base64'), branch: o.branch
    });
    if (!init.ok && init.status !== 422) {
      throw new Error(`initialise failed (${init.status}): ${init.text.slice(0, 300)}`);
    }
    const ref2 = await api(token, 'GET', `/repos/${fullRepo}/git/ref/heads/${o.branch}`);
    if (ref2.ok) {
      baseCommit = ref2.json.object.sha;
      const commit = await api(token, 'GET', `/repos/${fullRepo}/git/commits/${baseCommit}`);
      if (commit.ok) baseTree = commit.json.tree.sha;
    }
  }

  console.log(`uploading ${files.length} files as blobs…`);
  const tree = [];
  const concurrency = 6;
  for (let i = 0; i < files.length; i += concurrency) {
    const batch = files.slice(i, i + concurrency);
    const shas = await Promise.all(batch.map(async (f) => {
      const blob = await api(token, 'POST', `/repos/${fullRepo}/git/blobs`, {
        content: fs.readFileSync(f.full).toString('base64'), encoding: 'base64'
      });
      if (!blob.ok) throw new Error(`blob ${f.rel} failed (${blob.status}): ${blob.text.slice(0, 200)}`);
      return blob.json.sha;
    }));
    batch.forEach((f, k) => tree.push({ path: f.rel, mode: '100644', type: 'blob', sha: shas[k] }));
  }

  const treeRes = await api(token, 'POST', `/repos/${fullRepo}/git/trees`, { tree, ...(baseTree ? { base_tree: baseTree } : {}) });
  if (!treeRes.ok) throw new Error(`tree failed (${treeRes.status}): ${treeRes.text.slice(0, 300)}`);

  const commitRes = await api(token, 'POST', `/repos/${fullRepo}/git/commits`, {
    message, tree: treeRes.json.sha, parents: baseCommit ? [baseCommit] : []
  });
  if (!commitRes.ok) throw new Error(`commit failed (${commitRes.status}): ${commitRes.text.slice(0, 300)}`);
  const sha = commitRes.json.sha;

  const refUpdate = baseCommit
    ? await api(token, 'PATCH', `/repos/${fullRepo}/git/refs/heads/${o.branch}`, { sha, force: true })
    : await api(token, 'POST', `/repos/${fullRepo}/git/refs`, { ref: `refs/heads/${o.branch}`, sha });
  if (!refUpdate.ok) throw new Error(`ref update failed (${refUpdate.status}): ${refUpdate.text.slice(0, 300)}`);

  const pages = await api(token, 'POST', `/repos/${fullRepo}/pages`, {
    build_type: 'legacy', source: { branch: o.branch, path: '/' }
  });
  if (!pages.ok && pages.status !== 409) {
    console.warn(`warn: enabling Pages returned ${pages.status}: ${pages.text.slice(0, 200)}`);
  }

  const baseUrl = `https://${owner.toLowerCase()}.github.io/${name}`;
  const out = {
    repo: fullRepo, commit: sha, rev,
    root: `${baseUrl}/`,
    entry: `${baseUrl}/${entryHtml}?v=${sha.slice(0, 7)}`,
    entryHash: `${baseUrl}/${entryHtml}?v=${sha.slice(0, 7)}#operators`
  };
  fs.writeFileSync(path.join(root, '.published.json'), JSON.stringify(out, null, 1), 'utf8');
  console.log('\n=== published ===');
  console.log(`repo      : ${fullRepo}@${o.branch} (${sha.slice(0, 7)})`);
  console.log(`root      : ${out.root}`);
  console.log(`direct    : ${out.entry}`);
  console.log(`cache-bust: ${out.entryHash}`);
  return out;
}

main().catch((err) => {
  const msg = String(err && err.message || err);
  const cause = err && err.cause && (err.cause.code || err.cause.message);
  console.error('publish failed:', msg, cause ? '(' + cause + ')' : '');
  if (/SELF_SIGNED_CERT|UNABLE_TO_VERIFY_LEAF|certificate/i.test(msg + ' ' + (cause || ''))) {
    console.error('hint: TLS chain is intercepted. Retry with');
    console.error('  NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt node <this script> ...');
  }
  process.exit(1);
});
