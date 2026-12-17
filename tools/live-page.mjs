#!/usr/bin/env node
/**
 * Persistent browser session bridge for agent/developer inspection.
 *
 * Keeps ONE Chrome/Edge window alive and exposes a tiny localhost HTTP command channel so
 * repeated checks do not pay browser launch/teardown cost per screenshot. If the agent Shell
 * kills detached children when a command exits, start the daemon as a background command:
 *   node tools/live-page.mjs __serve --url URL --port 9333   (run_in_background: true)
 *   node tools/live-page.mjs start [--url URL] [--port 9333] [--headless] [--width 1440] [--height 960]
 *   node tools/live-page.mjs goto "http://127.0.0.1:3000/?fat=1&muscle=1&solver=nedo"
 *   node tools/live-page.mjs params '{"fat":0,"muscle":0}'        # in-place setParams, no reload
 *   node tools/live-page.mjs eval "() => window.__somaEditor.getState().nedo"
 *   node tools/live-page.mjs shot .playwright-cli/live/shot.png --hide-ui
 *   node tools/live-page.mjs errors | clear | resize 1200 900 | wait 500 | reload | status | stop
 *
 * Default launch is headed installed Chrome/Edge with hardware WebGPU/WebGL (NeDO-capable);
 * pass --headless for headless Chromium + SwiftShader WebGL. Vite HMR refreshes the same page
 * after code edits; `goto`/`reload` reuse the same browser process. Daemon state lives in
 * .playwright-cli/live-page/daemon.json; override the port with SOMA_LIVE_PAGE=http://127.0.0.1:9333.
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import http from 'node:http';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

const requireFromInspector = createRequire(new URL('./visual-inspector/package.json', import.meta.url));
const { chromium } = requireFromInspector('playwright');

const TOOL_PATH = fileURLToPath(import.meta.url);
const REPO_DIR = path.resolve(path.dirname(TOOL_PATH), '..');
const STATE_DIR = path.join(REPO_DIR, '.playwright-cli', 'live-page');
const STATE_FILE = path.join(STATE_DIR, 'daemon.json');

function parseServeArgs(argv) {
  const opts = {
    port: 9333,
    url: 'http://127.0.0.1:3000/',
    width: 1440,
    height: 960,
    headless: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i];
    if (a === '--port') opts.port = Number(next());
    else if (a === '--url') opts.url = next();
    else if (a === '--width') opts.width = Number(next());
    else if (a === '--height') opts.height = Number(next());
    else if (a === '--headless') opts.headless = true;
  }
  return opts;
}

function chromePath() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  ].filter(Boolean);
  const found = candidates.find((p) => existsSync(p));
  return found || chromium.executablePath();
}

// ---------------------------------------------------------------------------------------------
// Daemon: owns the persistent browser + page and serves the command API on 127.0.0.1:<port>.
// ---------------------------------------------------------------------------------------------
async function runDaemon(argv) {
  const opts = parseServeArgs(argv);
  const errors = [];
  const pushError = (kind, text) => {
    errors.push({ t: Date.now(), kind, text: String(text) });
    if (errors.length > 80) errors.shift();
  };

  const browser = await chromium.launch({
    headless: opts.headless,
    executablePath: opts.headless ? chromium.executablePath() : chromePath(),
    args: opts.headless
      ? [
          '--enable-webgl',
          '--ignore-gpu-blocklist',
          '--use-gl=angle',
          '--use-angle=swiftshader',
          '--enable-unsafe-swiftshader',
          '--disable-dev-shm-usage',
        ]
      : ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--no-sandbox'],
  });
  const context = await browser.newContext({
    viewport: { width: opts.width, height: opts.height },
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();
  page.on('pageerror', (e) => pushError('pageerror', e.stack || e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') pushError('console', m.text());
  });

  const bridgeFor = (url) => (url.includes('visual.html') ? '__somaVisual' : '__somaEditor');

  async function waitReady(timeoutMs = 90_000) {
    const name = bridgeFor(page.url());
    await page.waitForSelector('canvas', { timeout: timeoutMs });
    await page.waitForFunction(
      (n) => Boolean(window[n] && document.querySelector('canvas')?.width > 0),
      name,
      { timeout: timeoutMs },
    );
    return name;
  }

  async function gotoUrl(url, waitReadyAfter = true) {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 90_000 });
    const bridge = waitReadyAfter ? await waitReady() : bridgeFor(url);
    return { url: page.url(), bridge };
  }

  await gotoUrl(opts.url, opts.url !== 'about:blank').catch((err) => pushError('goto', err.message));

  const routes = {
    'GET /status': async () => ({
      pid: process.pid,
      url: page.url(),
      headless: opts.headless,
      chrome: opts.headless ? 'chromium-headless-swiftshader' : chromePath(),
      errors: errors.slice(-20),
    }),
    'POST /goto': async (body) => {
      if (!body.url) throw new Error('goto requires { url }');
      return gotoUrl(body.url, body.waitReady !== false);
    },
    'POST /reload': async (body) => {
      await page.reload({ waitUntil: 'domcontentloaded', timeout: 90_000 });
      return gotoUrl(page.url(), body.waitReady !== false);
    },
    'POST /wait': async (body) => {
      if (body.ms !== undefined) {
        await delay(Number(body.ms));
        return { waited: Number(body.ms) };
      }
      if (body.selector) {
        await page.waitForSelector(body.selector, { timeout: body.timeoutMs ?? 60_000 });
        return { selector: body.selector };
      }
      if (body.fn) {
        await page.waitForFunction(`(${body.fn})()`, null, { timeout: body.timeoutMs ?? 60_000 });
        return { fn: true };
      }
      throw new Error('wait requires { ms } | { selector } | { fn }');
    },
    'POST /eval': async (body) => {
      if (typeof body.expr !== 'string') throw new Error('eval requires { expr }');
      const result = await page.evaluate((src) => {
        const value = (0, eval)(`(${src})`);
        return typeof value === 'function' ? value() : value;
      }, body.expr);
      return { result: result === undefined ? null : result };
    },
    'POST /params': async (body) => {
      const target =
        body.target || (page.url().includes('visual.html') ? 'visual' : 'main');
      const name = target === 'visual' ? '__somaVisual' : '__somaEditor';
      const ok = await page.evaluate(
        ([n, p]) => {
          const bridge = window[n];
          if (!bridge || typeof bridge.setParams !== 'function') return false;
          bridge.setParams(p);
          return true;
        },
        [name, body.params ?? {}],
      );
      return { target, applied: ok };
    },
    'POST /shot': async (body) => {
      if (!body.path) throw new Error('shot requires { path }');
      const file = path.resolve(REPO_DIR, body.path);
      await mkdir(path.dirname(file), { recursive: true });
      if (body.hideUi && !page.url().includes('visual.html')) {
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
      await page.screenshot({ path: file, fullPage: Boolean(body.fullPage) });
      return { path: file };
    },
    'POST /resize': async (body) => {
      await page.setViewportSize({ width: Number(body.width), height: Number(body.height) });
      return { width: Number(body.width), height: Number(body.height) };
    },
    'GET /errors': async () => ({ errors }),
    'POST /clear-errors': async () => {
      errors.length = 0;
      return { cleared: true };
    },
    'POST /shutdown': async () => {
      setTimeout(async () => {
        await browser.close().catch(() => {});
        process.exit(0);
      }, 50);
      return { shutdown: true };
    },
  };

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    const key = `${req.method} ${url.pathname}`;
    const handler = routes[key];
    res.setHeader('Content-Type', 'application/json');
    if (!handler) {
      res.statusCode = 404;
      res.end(JSON.stringify({ ok: false, error: `unknown route ${key}` }));
      return;
    }
    let raw = '';
    for await (const chunk of req) raw += chunk;
    let body = {};
    if (raw.trim()) {
      try {
        body = JSON.parse(raw);
      } catch {
        res.statusCode = 400;
        res.end(JSON.stringify({ ok: false, error: 'invalid JSON body' }));
        return;
      }
    }
    try {
      const data = await handler(body);
      res.end(JSON.stringify({ ok: true, ...data }));
    } catch (err) {
      res.statusCode = 500;
      res.end(JSON.stringify({ ok: false, error: err?.message || String(err) }));
    }
  });

  await mkdir(STATE_DIR, { recursive: true });
  server.listen(opts.port, '127.0.0.1', async () => {
    await writeFile(
      STATE_FILE,
      JSON.stringify({ pid: process.pid, port: opts.port, url: page.url() }, null, 2),
    );
  });
  const shutdown = async () => {
    await browser.close().catch(() => {});
    process.exit(0);
  };
  process.on('SIGTERM', shutdown);
  process.on('SIGINT', shutdown);
}

// ---------------------------------------------------------------------------------------------
// Client CLI
// ---------------------------------------------------------------------------------------------
function daemonUrl(port = 9333) {
  return process.env.SOMA_LIVE_PAGE || `http://127.0.0.1:${port}`;
}

async function api(base, method, route, body) {
  const res = await fetch(`${base}${route}`, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    data = { ok: false, error: text };
  }
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

async function isAlive(base) {
  try {
    await api(base, 'GET', '/status');
    return true;
  } catch {
    return false;
  }
}

async function startDaemon(flags) {
  const port = flags.port ?? 9333;
  const base = daemonUrl(port);
  if (await isAlive(base)) return { alreadyRunning: true, status: await api(base, 'GET', '/status') };
  const serveArgs = [TOOL_PATH, '__serve'];
  if (flags.url) serveArgs.push('--url', flags.url);
  if (flags.port) serveArgs.push('--port', String(flags.port));
  if (flags.width) serveArgs.push('--width', String(flags.width));
  if (flags.height) serveArgs.push('--height', String(flags.height));
  if (flags.headless) serveArgs.push('--headless');
  const child = spawn(process.execPath, serveArgs, {
    cwd: REPO_DIR,
    detached: true,
    stdio: 'ignore',
  });
  child.unref();
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    if (await isAlive(base)) return { started: true, status: await api(base, 'GET', '/status') };
    await delay(250);
  }
  throw new Error(`Timed out waiting for live-page daemon on ${base}`);
}

/** Accepts JSON or shell-friendly `key=value,key=value` (values parsed as JSON when possible). */
function parseParams(positional) {
  const raw = positional.join(' ').trim();
  if (!raw) return {};
  if (raw.startsWith('{')) return JSON.parse(raw);
  const out = {};
  for (const pair of raw.split(/[,\s]+/).filter(Boolean)) {
    const eq = pair.indexOf('=');
    if (eq < 0) throw new Error(`Invalid params token "${pair}" (expected key=value or JSON)`);
    const key = pair.slice(0, eq).replace(/^['"]|['"]$/g, '');
    let value = pair.slice(eq + 1).replace(/^['"]|['"]$/g, '');
    try {
      value = JSON.parse(value);
    } catch {
      // keep as string
    }
    out[key] = value;
  }
  return out;
}

function parseClientArgs(argv) {
  const flags = {};
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const take = () => argv[++i];
    if (a === '--url') flags.url = take();
    else if (a === '--port') flags.port = Number(take());
    else if (a === '--width') flags.width = Number(take());
    else if (a === '--height') flags.height = Number(take());
    else if (a === '--headless') flags.headless = true;
    else if (a === '--hide-ui') flags.hideUi = true;
    else if (a === '--visual') flags.target = 'visual';
    else if (a === '--main') flags.target = 'main';
    else if (a === '--no-wait') flags.waitReady = false;
    else if (a === '--fn') flags.fn = take();
    else if (a === '--selector') flags.selector = take();
    else positional.push(a);
  }
  return { flags, positional };
}

async function runClient(argv) {
  const [cmd, ...rest] = argv;
  const { flags, positional } = parseClientArgs(rest);
  const base = daemonUrl(flags.port);

  if (!cmd || cmd === 'help' || cmd === '--help' || cmd === '-h') {
    console.log(
      'Usage: node tools/live-page.mjs <start|stop|status|goto|reload|params|eval|shot|wait|resize|errors|clear> [args]\n' +
        '  start [--url URL] [--port 9333] [--width W] [--height H] [--headless]\n' +
        '  goto <url>            navigate the persistent page (waits for canvas + bridge)\n' +
        '  params <json | k=v,k=v>  setParams on the editor (or --visual) without reload\n' +
        '  eval <js>             evaluate a function source / expression in the page\n' +
        '  shot <path> [--hide-ui] [--full]  save a screenshot\n' +
        '  wait <ms> | --fn <js> | --selector <css>\n' +
        '  resize <w> <h> | reload | status | errors | clear | stop',
    );
    return;
  }

  if (cmd === 'start') {
    console.log(JSON.stringify(await startDaemon(flags), null, 2));
    return;
  }

  let out;
  switch (cmd) {
    case 'status':
      out = await api(base, 'GET', '/status');
      break;
    case 'stop':
      out = await api(base, 'POST', '/shutdown');
      break;
    case 'goto':
      out = await api(base, 'POST', '/goto', { url: positional[0], waitReady: flags.waitReady !== false });
      break;
    case 'reload':
      out = await api(base, 'POST', '/reload', { waitReady: flags.waitReady !== false });
      break;
    case 'params': {
      out = await api(base, 'POST', '/params', { params: parseParams(positional), target: flags.target });
      break;
    }
    case 'eval':
      out = await api(base, 'POST', '/eval', { expr: positional.join(' ') });
      break;
    case 'shot':
      out = await api(base, 'POST', '/shot', {
        path: positional[0],
        hideUi: Boolean(flags.hideUi),
      });
      break;
    case 'resize':
      out = await api(base, 'POST', '/resize', { width: positional[0], height: positional[1] });
      break;
    case 'wait':
      if (flags.fn) out = await api(base, 'POST', '/wait', { fn: flags.fn });
      else if (flags.selector) out = await api(base, 'POST', '/wait', { selector: flags.selector });
      else out = await api(base, 'POST', '/wait', { ms: positional[0] ?? 250 });
      break;
    case 'errors':
      out = await api(base, 'GET', '/errors');
      break;
    case 'clear':
      out = await api(base, 'POST', '/clear-errors', {});
      break;
    default:
      throw new Error(`Unknown command: ${cmd}`);
  }
  console.log(JSON.stringify(out, null, 2));
}

if (process.argv[2] === '__serve') {
  runDaemon(process.argv.slice(3)).catch((err) => {
    console.error(err?.stack || String(err));
    process.exit(1);
  });
} else {
  runClient(process.argv.slice(2)).catch((err) => {
    console.error(err?.message || String(err));
    process.exit(1);
  });
}
