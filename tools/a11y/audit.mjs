// Accessibility audit for the built BackpropBytes site: axe-core in a real Chrome,
// dark and light theme, plus the checks axe cannot make (SVG names, keyboard focus).
//
// Usage: node tools/a11y/audit.mjs <site-dir> [options]
//   --sample N       audit N pages spread across the site (default 20, 0 or --all = every page)
//   --pages a,b,c    audit exactly these pages (paths from the site root)
//   --themes dark,light   themes to audit (default both)
//   --fail-on LEVEL  fail on this impact or worse: minor|moderate|serious|critical (default serious)
//   --json FILE      write the full report as JSON
//   --tabs N         keyboard focus stops checked per page (default 12, 0 = skip)
//   --base PATH      URL prefix the site is served under (default /BackpropBytes/)
//   --width PX       viewport width (default 1440)
//   --quiet          only the summary
//
// Exit code 1 if a violation at --fail-on or worse is found, 0 otherwise.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import puppeteer from 'puppeteer-core';

const require = createRequire(import.meta.url);
const AXE = require('axe-core').source;
const IMPACTS = ['minor', 'moderate', 'serious', 'critical'];
const TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'];
const MIME = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.woff': 'font/woff',
  '.ttf': 'font/ttf', '.otf': 'font/otf', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.webp': 'image/webp', '.ico': 'image/x-icon', '.txt': 'text/plain', '.md': 'text/plain',
};

function args(argv) {
  const o = { site: argv[0], sample: 20, pages: null, themes: ['dark', 'light'], failOn: 'serious', json: null, tabs: 12, base: '/BackpropBytes/', width: 1440, quiet: false };
  for (let i = 1; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--all') o.sample = 0;
    else if (a === '--quiet') o.quiet = true;
    else if (a === '--sample') o.sample = Number(argv[++i]);
    else if (a === '--pages') o.pages = argv[++i].split(',').map(s => s.trim()).filter(Boolean);
    else if (a === '--themes') o.themes = argv[++i].split(',').map(s => s.trim()).filter(Boolean);
    else if (a === '--fail-on') o.failOn = argv[++i];
    else if (a === '--json') o.json = argv[++i];
    else if (a === '--tabs') o.tabs = Number(argv[++i]);
    else if (a === '--base') o.base = argv[++i];
    else if (a === '--width') o.width = Number(argv[++i]);
    else throw new Error(`unknown option ${a}`);
  }
  if (!o.site || !fs.existsSync(o.site)) throw new Error('usage: node tools/a11y/audit.mjs <site-dir> [--sample N]');
  if (!IMPACTS.includes(o.failOn)) throw new Error(`--fail-on must be one of ${IMPACTS.join(', ')}`);
  if (!Number.isFinite(o.sample) || o.sample < 0) throw new Error('--sample must be a number >= 0');
  if (!Number.isFinite(o.tabs) || o.tabs < 0) throw new Error('--tabs must be a number >= 0');
  if (!Number.isFinite(o.width) || o.width < 320) throw new Error('--width must be a number >= 320');
  o.themes = o.themes.filter(t => t === 'dark' || t === 'light');
  if (!o.themes.length) throw new Error('--themes must include dark or light');
  return o;
}

function chromePath() {
  const candidates = [
    process.env.CHROME_PATH,
    '/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/usr/bin/chromium', '/usr/bin/chromium-browser',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  ].filter(Boolean);
  const hit = candidates.find(p => fs.existsSync(p));
  if (!hit) throw new Error('no Chrome found: set CHROME_PATH to the browser executable');
  return hit;
}

function allHtml(root) {
  const out = [];
  (function walk(dir) {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, e.name);
      if (e.isDirectory()) walk(p);
      else if (e.name.endsWith('.html')) out.push(path.relative(root, p).split(path.sep).join('/'));
    }
  })(root);
  return out.sort();
}

// One page per site area first, then fill by area size: a 20 page sample still sees
// every kind of page (topic, long read, guide, syllabus, part, home, 404).
function pickSample(files, n) {
  if (n <= 0 || n >= files.length) return files;
  const groups = new Map();
  for (const f of files) {
    const g = f.includes('/') ? f.split('/')[0] : 'root';
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(f);
  }
  const lists = [...groups.values()];
  if (n <= lists.length) return Array.from({ length: n }, (_, i) => files[Math.round(i * (files.length - 1) / Math.max(1, n - 1))]);
  const quota = lists.map(() => 1);
  let left = n - lists.length;
  while (left > 0) {
    let grew = false;
    for (let i = 0; i < lists.length && left > 0; i++) {
      if (quota[i] < lists[i].length) { quota[i]++; left--; grew = true; }
    }
    if (!grew) break;
  }
  const picked = new Set();
  lists.forEach((list, i) => {
    const q = Math.min(quota[i], list.length);
    for (let j = 0; j < q; j++) picked.add(list[Math.round(j * (list.length - 1) / Math.max(1, q - 1))]);
  });
  for (const f of files) { if (picked.size >= n) break; picked.add(f); }
  return [...picked].sort();
}

async function serve(root, prefix) {
  const rootAbs = path.resolve(root);
  const server = http.createServer((req, res) => {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (prefix !== '/' && p.startsWith(prefix)) p = p.slice(prefix.length - 1);
    if (p.endsWith('/')) p += 'index.html';
    const f = path.normalize(path.join(rootAbs, p));
    if (!f.startsWith(rootAbs) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) {
      res.writeHead(404); res.end('not found');
      return;
    }
    res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' });
    res.end(fs.readFileSync(f));
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  return { server, origin: `http://127.0.0.1:${server.address().port}/` };
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function load(page, url, theme) {
  const handle = await page.evaluateOnNewDocument(t => { try { localStorage.setItem('bb-theme', t); } catch (e) {} }, theme);
  await page.goto(url, { waitUntil: 'networkidle0' });
  await page.removeScriptToEvaluateOnNewDocument(handle.identifier ?? handle);
  // no half-finished theme transitions while axe reads colors
  await page.addStyleTag({ content: '*,*::before,*::after{transition:none!important;animation:none!important;scroll-behavior:auto!important}' });
  await page.waitForFunction(() => !document.querySelector('pre.mermaid:not([data-processed])'), { timeout: 8000 }).catch(() => {});
  await sleep(80);
}

async function axe(page) {
  await page.addScriptTag({ content: AXE });
  return page.evaluate(async tags => {
    const res = await window.axe.run(document, { runOnly: { type: 'tag', values: tags } });
    const out = [];
    for (const v of res.violations) {
      for (const n of v.nodes) out.push({
        id: v.id, impact: v.impact, help: v.help,
        target: n.target, html: n.html.replace(/\s+/g, ' ').slice(0, 300),
        summary: (n.failureSummary || '').split('\n').filter(Boolean).slice(1, 3).join(' ').trim(),
      });
    }
    return out;
  }, TAGS);
}

// axe has no rule for these two.
async function custom(page, tabs) {
  const out = await page.evaluate(() => {
    const bad = [];
    for (const g of document.querySelectorAll('svg')) {
      if (g.closest('[aria-hidden="true"]') || g.getAttribute('aria-hidden') === 'true') continue;
      const title = [...g.children].find(c => c.tagName.toLowerCase() === 'title');
      const labelled = g.getAttribute('aria-label') || g.getAttribute('aria-labelledby') || (title && title.textContent.trim());
      if (!labelled) bad.push({ id: 'svg-name', impact: 'serious', help: 'SVG needs a title or aria-label', target: [g.outerHTML.slice(0, 120)], html: g.outerHTML.slice(0, 200), summary: 'no title, aria-label or aria-labelledby' });
    }
    return bad;
  });
  if (tabs > 0) {
    let prev = null, stuck = 0;
    for (let i = 0; i < tabs; i++) {
      await page.keyboard.press('Tab');
      const f = await page.evaluate(() => {
        const el = document.activeElement;
        if (!el || el === document.body) return null;
        const c = getComputedStyle(el);
        const visible = el.getClientRects().length > 0 && el.getBoundingClientRect().width > 0;
        const indicator = (c.outlineStyle !== 'none' && parseFloat(c.outlineWidth) > 0) || c.boxShadow !== 'none';
        return { tag: el.tagName, html: el.outerHTML.slice(0, 160), visible, indicator };
      });
      if (!f) break;
      const key = f.tag + f.html;
      if (key === prev) stuck++;
      prev = key;
      if (!f.visible || !f.indicator) out.push({ id: 'focus-visible', impact: 'serious', help: 'Keyboard focus must be visible', target: [f.html], html: f.html, summary: !f.visible ? 'focused element is not visible' : 'no outline or shadow on focus' });
      if (stuck > 1) { out.push({ id: 'focus-trap', impact: 'serious', help: 'Keyboard focus must move forward', target: [f.html], html: f.html, summary: 'focus did not move after Tab' }); break; }
    }
  }
  return out;
}

async function main() {
  const o = args(process.argv.slice(2));
  const files = allHtml(o.site);
  const pages = o.pages || pickSample(files, o.sample);
  const { server, origin } = await serve(o.site, o.base);
  const browser = await puppeteer.launch({ executablePath: chromePath(), headless: 'new', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
  const page = await browser.newPage();
  await page.setViewport({ width: o.width, height: 900 });
  const failures = [];
  let checked = 0;
  try {
    for (const p of pages) {
      if (!fs.existsSync(path.join(o.site, p))) throw new Error(`no such page: ${p}`);
      for (const theme of o.themes) {
        await load(page, origin + p, theme);
        const found = await axe(page);
        if (theme === o.themes[0]) found.push(...await custom(page, o.tabs));
        checked++;
        for (const f of found) failures.push({ ...f, page: p, theme });
        if (found.length && !o.quiet) {
          for (const f of found) {
            console.log(`${p} [${theme}] ${f.impact || ''} ${f.id}: ${f.help}`);
            console.log(`  ${[].concat(f.target).join(' ')}`);
            if (f.summary) console.log(`  ${f.summary}`);
          }
        }
      }
      if (!o.quiet) console.log(`checked ${checked}/${pages.length * o.themes.length} · ${p}`);
    }
  } finally {
    await browser.close();
    server.close();
  }
  const failIdx = IMPACTS.indexOf(o.failOn);
  const blocking = failures.filter(f => IMPACTS.indexOf(f.impact || 'minor') >= failIdx);
  if (process.env.GITHUB_ACTIONS) for (const f of blocking) console.log(`::error title=a11y ${f.id} (${f.impact})::${f.page} [${f.theme}] ${f.help}: ${[].concat(f.target).join(' ')}`);
  const counts = {};
  for (const f of failures) counts[f.id] = (counts[f.id] || 0) + 1;
  console.log(`\n${pages.length} pages · ${o.themes.join('+')} · ${failures.length} violations · ${blocking.length} at ${o.failOn} or worse`);
  if (failures.length) console.log(Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${v} ${k}`).join(', '));
  if (o.json) {
    fs.writeFileSync(o.json, JSON.stringify({ date: new Date().toISOString(), failOn: o.failOn, pages, themes: o.themes, violations: failures }, null, 2));
    console.log(`report: ${o.json}`);
  }
  process.exit(blocking.length ? 1 : 0);
}

main().catch(e => { console.error(e.message); process.exit(1); });
