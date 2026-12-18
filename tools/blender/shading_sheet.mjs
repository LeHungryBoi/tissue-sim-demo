#!/usr/bin/env node
/**
 * Capture the same Blender viewport view under many solid-shading modes
 * (Studio lights, MatCaps, Flat, cavity/shadow variants) and build a labeled
 * contact sheet for judging depth readability.
 *
 * Config: .playwright-cli/blender/shade_lab.json
 *   { targets, loc, dist, persp, rot, color, maxSize, out, columns, cellW, cellH,
 *     modes: [{ id, label, group, params }] }
 * Params in each mode merge over the base view params passed to focus_view.py.
 *
 * Usage: node tools/blender/shading_sheet.mjs [--config path] [--only id1,id2] [--no-capture]
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
let configPath = '.playwright-cli/blender/shade_lab.json';
let only = null;
let noCapture = false;
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--config') configPath = args[++i];
  else if (args[i] === '--only') only = new Set(args[++i].split(','));
  else if (args[i] === '--no-capture') noCapture = true;
}
const cfg = JSON.parse(fs.readFileSync(path.resolve(repo, configPath), 'utf8'));
const outDir = path.resolve(repo, cfg.out || '.playwright-cli/blender/shading');
fs.mkdirSync(outDir, { recursive: true });
const viewParamsPath = path.resolve(repo, '.playwright-cli/blender/view_params.json');
const backup = fs.existsSync(viewParamsPath) ? fs.readFileSync(viewParamsPath, 'utf8') : null;

const rpc = path.join(repo, 'tools/blender/blender-rpc.mjs');
function runRpc(args) {
  return execFileSync(process.execPath, [rpc, ...args], { cwd: repo, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
}

const base = {};
for (const k of ['targets', 'loc', 'dist', 'persp', 'rot', 'matcolor', 'color', 'light', 'studio_light', 'color_type', 'wire']) {
  if (k in cfg) base[k] = cfg[k];
}

const modes = cfg.modes.filter((m) => !only || only.has(m.id));
if (!noCapture) {
  try {
    for (const m of modes) {
      const params = { ...base, ...m.params };
      fs.writeFileSync(viewParamsPath, JSON.stringify(params));
      runRpc(['exec', '--file', 'tools/blender/focus_view.py']);
      const out = path.join(outDir, `${m.id}.png`);
      const raw = runRpc(['shot', out, '--max', String(cfg.maxSize || 720)]);
      let warning = '';
      if (raw.includes('BAD_STUDIO_LIGHT')) warning = ' (bad studio light)';
      process.stdout.write(`${m.id.padEnd(28)} ${m.label}${warning}\n`);
    }
  } finally {
    if (backup !== null) fs.writeFileSync(viewParamsPath, backup);
  }
}

// Contact sheet via headless Chromium (same Playwright install as visual-inspector)
const requireFromInspector = createRequire(new URL('../visual-inspector/package.json', import.meta.url));
const { chromium } = requireFromInspector('playwright');
const cols = cfg.columns || 5;
const cellW = cfg.cellW || 420;
const cellH = cfg.cellH || 300;
const gap = 14;
const pad = 26;
const htmlRows = modes
  .map((m) => {
    const rel = path.relative(repo, path.join(outDir, `${m.id}.png`)).replace(/\\/g, '/');
    return `<figure class="tile"><img src="${pathToFileURL(path.join(outDir, `${m.id}.png`)).href}"><figcaption><b>${m.label}</b><span>${m.group || ''}</span></figcaption></figure>`;
  })
  .join('\n');
const totalW = pad * 2 + cols * cellW + (cols - 1) * gap;
const html = `<!doctype html><meta charset="utf8"><style>
  *{box-sizing:border-box} body{margin:0;background:#15171b;color:#e6e6e6;font:14px/1.35 "Segoe UI",system-ui,sans-serif}
  .wrap{padding:${pad}px;width:${totalW}px}
  h1{font-size:20px;margin:0 0 6px;font-weight:650} .sub{opacity:.62;font-size:12.5px;margin-bottom:18px}
  .grid{display:grid;grid-template-columns:repeat(${cols},${cellW}px);gap:${gap}px}
  .tile{margin:0;background:#1e2127;border:1px solid #2d323b;border-radius:8px;overflow:hidden}
  .tile img{display:block;width:${cellW}px;height:${cellH}px;object-fit:cover;object-position:50% 45%;background:#3f3f3f}
  figcaption{display:flex;justify-content:space-between;align-items:baseline;gap:8px;padding:7px 9px;font-size:12.5px}
  figcaption b{font-weight:600} figcaption span{opacity:.55;font-size:11px;white-space:nowrap}
</style><div class="wrap"><h1>${cfg.title || 'Blender solid shading comparison'}</h1><div class="sub">${cfg.subtitle || ''}</div><div class="grid">${htmlRows}</div></div>`;
const htmlPath = path.join(outDir, 'sheet.html');
fs.writeFileSync(htmlPath, html);

const candidates = ['C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'];
const executablePath = candidates.find((p) => fs.existsSync(p));
const browser = await chromium.launch(executablePath ? { executablePath } : {});
const page = await browser.newPage({ viewport: { width: totalW, height: 900 }, deviceScaleFactor: 1 });
await page.goto(pathToFileURL(htmlPath).href, { waitUntil: 'load' });
await page.waitForTimeout(300);
const sheetPath = path.join(outDir, 'contact_sheet.png');
await page.screenshot({ path: sheetPath, fullPage: true });
await browser.close();
console.log('wrote', sheetPath);
