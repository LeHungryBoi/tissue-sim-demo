#!/usr/bin/env node
/**
 * Fast batch visual capture for the anatomy diagnostic pages (visual.html / main editor).
 *
 * One browser session, many states, no external `playwright-cli` binary required:
 *   node tools/visual-inspector/capture.mjs --shots '[{"name":"a","view":"skin","region":"fullFront"}]'
 *   node tools/visual-inspector/capture.mjs --shots-file shots.json --out .playwright-cli/cap
 *
 * Each shot is a JSON object:
 *   visual page: { name, view, opacity, fat, muscle, skeleton, fatRounding, quality, relief,
 *                  smoothing, greySkin, wireframe, bump, fatVoxels, fatOpacity, selectedMuscleId,
 *                  pose, phase, frame, camera, region, target:[x,y,z], radius, polar, azimuth }
 *   main page:   { name, mode, pose, animation, armDeg, armRaiseL, armRaiseR, armForwardL,
 *                  armForwardR, elbowFlexL, elbowFlexR, phase, speed, running, bodyFat, muscleMass,
 *                  skinOpacity, fatOpacity, greySkin, layers:{skin,fat,muscles,fascia,skeleton},
 *                  region, camera, target, radius, polar, azimuth }
 *   common:      { waitMs, clip: 'canvas'|'page'|'full', width, height }
 *
 * Flags: --url <base> (default http://127.0.0.1:3000) --boot --port <n> --out <dir>
 *        --page visual|main --shots <json> --shots-file <path> --width <px> --height <px>
 *        --settle-ms <ms> --hide-ui --keep-sidebar --real-gpu
 */
import { chromium } from 'playwright';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const toolDir = path.dirname(fileURLToPath(import.meta.url));
const repoDir = path.resolve(toolDir, '../..');

function parseArgs(argv) {
  const opts = {
    url: 'http://127.0.0.1:3000',
    boot: false,
    port: 3110,
    out: '.playwright-cli/capture',
    page: 'visual',
    shots: null,
    shotsFile: null,
    width: 1100,
    height: 1100,
    settleMs: 350,
    hideUi: true,
    keepSidebar: false,
    realGpu: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    switch (a) {
      case '--url': opts.url = next(); break;
      case '--boot': opts.boot = true; break;
      case '--port': opts.port = Number(next()); break;
      case '--out': opts.out = next(); break;
      case '--page': opts.page = next(); break;
      case '--shots': opts.shots = next(); break;
      case '--shots-file': opts.shotsFile = next(); break;
      case '--width': opts.width = Number(next()); break;
      case '--height': opts.height = Number(next()); break;
      case '--settle-ms': opts.settleMs = Number(next()); break;
      case '--hide-ui': opts.hideUi = true; break;
      case '--show-ui': opts.hideUi = false; break;
      case '--keep-sidebar': opts.keepSidebar = true; break;
      case '--real-gpu': opts.realGpu = true; break;
      case '-h':
      case '--help':
        console.log(
          'Usage: node tools/visual-inspector/capture.mjs [--url URL] [--page visual|main] ' +
          '--shots \'[{...}]\' | --shots-file file.json [--out DIR] [--width N] [--height N]',
        );
        process.exit(0);
        break;
      default:
        throw new Error(`Unknown flag: ${a}`);
    }
  }
  return opts;
}

async function reachable(url) {
  try {
    const res = await fetch(url);
    return res.ok;
  } catch {
    return false;
  }
}

async function bootServer(port) {
  const proc = spawn('npx', ['vite', '--host=127.0.0.1', `--port=${port}`, '--strictPort'], {
    cwd: repoDir,
    env: { ...process.env, CI: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const url = `http://127.0.0.1:${port}`;
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) throw new Error(`Vite exited with ${proc.exitCode}`);
    if (await reachable(url)) return { proc, url };
    await delay(300);
  }
  proc.kill('SIGTERM');
  throw new Error(`Timed out waiting for Vite on ${url}`);
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  let raw = opts.shots;
  if (opts.shotsFile) raw = await readFile(opts.shotsFile, 'utf8');
  if (!raw) throw new Error('Provide --shots or --shots-file');
  const shots = JSON.parse(raw.replace(/^\uFEFF/, ''));
  if (!Array.isArray(shots)) throw new Error('Shots must be a JSON array');

  let server = null;
  let baseUrl = opts.url;
  if (opts.boot) {
    server = await bootServer(opts.port);
    baseUrl = server.url;
  }
  const outDir = path.resolve(repoDir, opts.out);
  await mkdir(outDir, { recursive: true });

  const useRealGpu = opts.realGpu || process.env.SOMA_REAL_GPU === '1';
  const chromeCandidates = [
    process.env.CHROME_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  ].filter(Boolean);
  let executablePath = chromium.executablePath();
  if (useRealGpu || !existsSync(executablePath)) {
    const found = chromeCandidates.find((p) => existsSync(p));
    if (found) executablePath = found;
  }
  const browser = await chromium.launch({
    headless: !useRealGpu,
    executablePath,
    args: useRealGpu
      ? ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--no-sandbox']
      : ['--enable-webgl', '--ignore-gpu-blocklist', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-dev-shm-usage'],
  });

  const results = [];
  const errors = [];
  try {
    const page = await browser.newPage({
      viewport: { width: opts.width, height: opts.height },
      deviceScaleFactor: 1,
    });
    page.on('pageerror', (e) => errors.push('PAGE: ' + (e.stack || e.message)));
    page.on('console', (m) => { if (m.type() === 'error') errors.push('CONSOLE: ' + m.text()); });

    const targetPath = opts.page === 'main' ? '/' : '/visual.html';
    await page.goto(baseUrl + targetPath, { waitUntil: 'domcontentloaded', timeout: 90_000 });
    await page.waitForSelector('canvas', { timeout: 90_000 });
    await page.waitForFunction(
      (name) => Boolean(window[name] && document.querySelector('canvas')?.width > 0),
      opts.page === 'main' ? '__somaEditor' : '__somaVisual',
      { timeout: 90_000 },
    );

    // Compact the viewport to the canvas: hide the sidebar / top HUD unless requested.
    if (opts.page === 'visual' && !opts.keepSidebar) {
      await page.evaluate(() => {
        const root = document.querySelector('[data-testid="visual-test-root"]');
        const aside = document.querySelector('aside');
        if (aside) aside.style.display = 'none';
        if (root) root.style.gridTemplateColumns = '1fr';
      });
    }
    if (opts.hideUi && opts.page === 'main') {
      // The editor overlays its panels on top of the canvas; hide every sibling of the canvas
      // ancestor chain so the screenshot shows only the 3D viewport.
      await page.evaluate(() => {
        const canvas = document.querySelector('canvas');
        if (!canvas) return;
        const keep = new Set();
        let el = canvas;
        while (el) {
          keep.add(el);
          el = el.parentElement;
        }
        for (const parent of Array.from(keep)) {
          if (!parent.children) continue;
          for (const child of Array.from(parent.children)) {
            if (!keep.has(child)) child.style.display = 'none';
          }
        }
      });
    }

    let first = true;
    for (const shot of shots) {
      const { name = `shot-${results.length}`, waitMs, clip = 'canvas', width, height, ...params } = shot;
      if (width && height) await page.setViewportSize({ width, height });
      const { layers, ...rawParams } = params;
      const bridgeParams = { ...rawParams };
      if (bridgeParams.polar !== undefined && bridgeParams.polarDeg === undefined) {
        bridgeParams.polarDeg = bridgeParams.polar;
        delete bridgeParams.polar;
      }
      if (bridgeParams.azimuth !== undefined && bridgeParams.azimuthDeg === undefined) {
        bridgeParams.azimuthDeg = bridgeParams.azimuth;
        delete bridgeParams.azimuth;
      }
      if (opts.page === 'visual') {
        await page.evaluate((p) => window.__somaVisual.setParams(p), bridgeParams);
        // Wait for rebuild to finish when body parameters were touched.
        const rebuilt = ['fat', 'bodyFat', 'muscle', 'muscleMass', 'skeletonScale', 'fatRounding', 'quality', 'smoothing', 'muscleRelief']
          .some((k) => k in bridgeParams);
        if (rebuilt) {
          await page.waitForFunction(() => {
            const root = document.querySelector('[data-testid="visual-test-root"]');
            return root?.getAttribute('data-status') === 'Rebuilt';
          }, { timeout: 180_000 });
        }
        if (typeof bridgeParams.selectedMuscleId === 'string') {
          await page.evaluate((m) => window.__somaVisual.setParams({ selectedMuscleId: m }), bridgeParams.selectedMuscleId);
        }
      } else {
        const patch = { ...bridgeParams };
        if (layers) patch.layers = layers;
        await page.evaluate((p) => window.__somaEditor.setParams(p), patch);
      }
      if (first) {
        await delay(Math.max(opts.settleMs * 3, 1200));
        first = false;
      }
      await delay(waitMs ?? opts.settleMs);

      const file = path.join(outDir, `${name}.png`);
      if (clip === 'canvas') {
        const el = await page.$('canvas');
        await el.screenshot({ path: file });
      } else {
        await page.screenshot({ path: file, fullPage: clip === 'full' });
      }
      const state = await page.evaluate((p) => {
        const b = window[p === 'main' ? '__somaEditor' : '__somaVisual'];
        return b && (p === 'main' ? b.getState() : b.getStats());
      }, opts.page);
      results.push({ name, file, state });
      console.log(`[capture] ${name} -> ${file}`);
    }
  } finally {
    await writeFile(path.join(outDir, 'capture-report.json'), JSON.stringify({ shots: results, errors }, null, 2));
    await browser.close().catch(() => {});
    if (server) server.proc.kill('SIGTERM');
  }
  if (errors.length) {
    console.error(`[capture] ${errors.length} browser error(s):`);
    for (const e of errors.slice(0, 12)) console.error('  ' + e);
  }
}

main().catch((err) => {
  console.error(err?.stack || String(err));
  process.exit(1);
});
