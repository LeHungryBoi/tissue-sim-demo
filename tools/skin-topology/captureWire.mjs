#!/usr/bin/env node
/*
 * Wireframe capture for tools/skin-topology/viewer.html using a throwaway static server.
 *   node tools/skin-topology/captureWire.mjs --shots-file shots.json --out .playwright-cli/skin-topology/wire
 * Shot: { name, src, wire, hideDiag, wireOnly, target, radius, polar, azimuth, bg, color, line, centerX, width, height }
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const requireFromInspector = createRequire(new URL('../visual-inspector/package.json', import.meta.url));
const { chromium } = requireFromInspector('playwright');

const repoDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
let shotsFile = null, outDir = '.playwright-cli/skin-topology/wire';
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--shots-file') shotsFile = args[++i];
  else if (args[i] === '--out') outDir = args[++i];
}
if (!shotsFile) throw new Error('--shots-file required');
const shots = JSON.parse(fs.readFileSync(path.resolve(repoDir, shotsFile), 'utf8').replace(/^\uFEFF/, ''));
const absOut = path.resolve(repoDir, outDir);
fs.mkdirSync(absOut, { recursive: true });

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json', '.glb': 'model/gltf-binary', '.png': 'image/png', '.wasm': 'application/wasm',
};
const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent(req.url.split('?')[0]);
  if (urlPath === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  const filePath = path.join(repoDir, urlPath);
  if (!filePath.startsWith(repoDir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    res.writeHead(404); res.end('not found'); return;
  }
  res.writeHead(200, {
    'Content-Type': MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream',
    'Cache-Control': 'no-store',
  });
  fs.createReadStream(filePath).pipe(res);
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;

const chromeCandidates = [
  process.env.CHROME_PATH,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
].filter(Boolean);
let executablePath = chromium.executablePath();
if (!fs.existsSync(executablePath)) {
  const found = chromeCandidates.find((p) => fs.existsSync(p));
  if (found) executablePath = found;
}
const browser = await chromium.launch({
  headless: true,
  executablePath,
  args: ['--enable-webgl', '--ignore-gpu-blocklist', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-dev-shm-usage'],
});
const errors = [];
try {
  for (const shot of shots) {
    const width = shot.width || 1100, height = shot.height || 1100;
    const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
    page.on('pageerror', (e) => errors.push(`${shot.name}: ${e.message}`));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(`${shot.name} console: ${m.text()}`); });
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(shot)) {
      if (k === 'name' || k === 'width' || k === 'height') continue;
      if (typeof v === 'boolean') params.set(k, v ? '1' : '0');
      else if (Array.isArray(v)) params.set(k, v.join(','));
      else params.set(k, String(v));
    }
    const url = `http://127.0.0.1:${port}/tools/skin-topology/viewer.html?${params.toString()}`;
    await page.goto(url, { waitUntil: 'load', timeout: 60000 });
    await page.waitForFunction(() => window.__viewerReady === true || window.__viewerError, { timeout: 60000 });
    const err = await page.evaluate(() => window.__viewerError || null);
    if (err) throw new Error(`${shot.name}: ${err}`);
    const file = path.join(absOut, `${shot.name}.png`);
    await page.screenshot({ path: file });
    console.log(`[wire] ${shot.name} -> ${file}`);
    await page.close();
  }
} finally {
  await browser.close().catch(() => {});
  server.close();
}
if (errors.length) {
  console.error('[wire] errors:', errors.slice(0, 10).join('\n'));
  process.exitCode = 1;
}
