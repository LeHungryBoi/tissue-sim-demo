#!/usr/bin/env node
/**
 * Granular CLI simulation & pose inspection tool driven directly by Playwright.
 * Allows inspecting any body proportion, layer opacity/visibility, camera region/orbit,
 * static pose, or multi-angle arm sweep (e.g. 0,45,90,135,180) in a single command.
 * Use --real-gpu (or SOMA_REAL_GPU=1) to launch installed Chrome/Edge headed with hardware
 * WebGPU/WebGL for NeDO solver checks; otherwise runs headless Chromium with SwiftShader WebGL.
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

// Playwright is installed under tools/visual-inspector (package.json devDependency).
const requireFromInspector = createRequire(new URL('./visual-inspector/package.json', import.meta.url));
const { chromium } = requireFromInspector('playwright');

function parseArgs(argv) {
  const opts = {
    url: process.env.SIM_URL || 'http://127.0.0.1:3000',
    boot: false,
    bootPort: 4174,
    page: 'main',
    session: `inspect-${process.pid}`,
    out: '.playwright-cli/inspect-sim',
    name: 'inspect',
    mode: null,
    pose: null,
    animation: null,
    speed: null,
    phases: null,
    armDeg: null,
    armAngles: null,
    armRaiseL: null,
    armRaiseR: null,
    armForwardL: null,
    armForwardR: null,
    elbowFlexL: null,
    elbowFlexR: null,
    phase: null,
    fat: null,
    muscle: null,
    skeleton: null,
    fatRounding: null,
    skinOpacity: null,
    fatOpacity: null,
    hide: null,
    show: null,
    grey: false,
    wireframe: false,
    running: null,
    camera: null,
    region: null,
    target: null,
    radius: null,
    polar: null,
    azimuth: null,
    hideUi: false,
    settleMs: 900,
    width: 1440,
    height: 960,
    view: null,
    frame: null,
    inspectBone: null,
    solver: null,
    nedoStatus: false,
    realGpu: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    switch (a) {
      case '-h':
      case '--help':
        opts.help = true;
        break;
      case '--url':
        opts.url = next();
        break;
      case '--boot':
        opts.boot = true;
        break;
      case '--boot-port':
        opts.bootPort = Number(next());
        break;
      case '--page':
        opts.page = next();
        break;
      case '--session':
        opts.session = next();
        break;
      case '--out':
        opts.out = next();
        break;
      case '--name':
        opts.name = next();
        break;
      case '--mode':
        opts.mode = next();
        break;
      case '--pose':
        opts.pose = next();
        break;
      case '--animation':
        opts.animation = next();
        break;
      case '--speed':
        opts.speed = Number(next());
        break;
      case '--phases':
        opts.phases = next()
          .split(',')
          .map((s) => Number(s.trim()))
          .filter((n) => Number.isFinite(n));
        break;
      case '--arm-deg':
        opts.armDeg = Number(next());
        break;
      case '--arm-raise-l':
        opts.armRaiseL = Number(next());
        break;
      case '--arm-raise-r':
        opts.armRaiseR = Number(next());
        break;
      case '--arm-forward-l':
        opts.armForwardL = Number(next());
        break;
      case '--arm-forward-r':
        opts.armForwardR = Number(next());
        break;
      case '--elbow-flex-l':
        opts.elbowFlexL = Number(next());
        break;
      case '--elbow-flex-r':
        opts.elbowFlexR = Number(next());
        break;
      case '--arm-angles':
        opts.armAngles = next()
          .split(',')
          .map((s) => Number(s.trim()))
          .filter((n) => Number.isFinite(n));
        break;
      case '--phase':
        opts.phase = Number(next());
        break;
      case '--fat':
        opts.fat = Number(next());
        break;
      case '--muscle':
        opts.muscle = Number(next());
        break;
      case '--skeleton':
        opts.skeleton = Number(next());
        break;
      case '--fat-rounding':
        opts.fatRounding = Number(next());
        break;
      case '--skin-opacity':
        opts.skinOpacity = Number(next());
        break;
      case '--fat-opacity':
        opts.fatOpacity = Number(next());
        break;
      case '--hide':
        opts.hide = next()
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        break;
      case '--show':
        opts.show = next()
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        break;
      case '--grey':
        opts.grey = true;
        break;
      case '--wireframe':
        opts.wireframe = true;
        break;
      case '--running':
        opts.running = true;
        break;
      case '--no-running':
        opts.running = false;
        break;
      case '--camera':
        opts.camera = next();
        break;
      case '--region':
        opts.region = next();
        break;
      case '--target':
        opts.target = next();
        break;
      case '--radius':
        opts.radius = Number(next());
        break;
      case '--polar':
        opts.polar = Number(next());
        break;
      case '--azimuth':
        opts.azimuth = Number(next());
        break;
      case '--hide-ui':
        opts.hideUi = true;
        break;
      case '--settle-ms':
        opts.settleMs = Number(next());
        break;
      case '--width':
        opts.width = Number(next());
        break;
      case '--height':
        opts.height = Number(next());
        break;
      case '--view':
        opts.view = next();
        break;
      case '--frame':
        opts.frame = Number(next());
        break;
      case '--inspect-bone':
        opts.inspectBone = next();
        break;
      case '--solver': {
        const solver = next();
        if (!['xpbd', 'legacy', 'nedo'].includes(solver)) {
          throw new Error(`Invalid --solver ${solver} (expected xpbd|legacy|nedo)`);
        }
        opts.solver = solver;
        break;
      }
      case '--nedo-status':
        opts.nedoStatus = true;
        break;
      case '--real-gpu':
        opts.realGpu = true;
        break;
      default:
        throw new Error(`Unknown flag: ${a}`);
    }
  }
  return opts;
}

function printHelp() {
  console.log(`Usage: node tools/inspect-sim.mjs [options]

Options:
  --url <url>             Running app URL (default http://127.0.0.1:3000)
  --boot                  Spawn Vite dev server on --boot-port if not using --url
  --page main|visual      Target page (default main)
  --mode <mode>           preview|poseCheck|armature|muscle|skin|paint|inspect
  --inspect-bone <id>     Bone id for inspect heatmap (e.g. b_upperArmL, b_clavL)
  --solver <mode>         Tissue solver: xpbd|legacy|nedo (default: persisted choice)
  --nedo-status           Print solver + NeDO capability/runtime status JSON (waits for cold start)
  --real-gpu              Use installed Chrome/Edge headed with hardware GPU (required for NeDO WebGPU)
  --pose <poseId>         armUpBack|legsDown|armSweep|manualArms|strideLeft|strideRight|armReachBack|legLiftAbduct|customPhase
  --arm-raise-l <deg>     Manual left-arm lateral raise (0 down, 90 horizontal, 180 overhead)
  --arm-raise-r <deg>     Manual right-arm lateral raise (0 down, 90 horizontal, 180 overhead)
  --arm-forward-l <deg>   Manual left shoulder flexion (negative back, positive forward)
  --arm-forward-r <deg>   Manual right shoulder flexion (negative back, positive forward)
  --elbow-flex-l <deg>    Manual left elbow bend (0 straight)
  --elbow-flex-r <deg>    Manual right elbow bend (0 straight)
  --animation <id>        static|run|walk|shoulderFlex|armFlex|armRaise|tripleSpinKick|aerialSplitJump|airSplitDescent
  --speed <0..2.5>        Animation speed multiplier (0 freezes frame cleanly at --phase)
  --arm-deg <0..180>      Single arm elevation angle (armSweep)
  --arm-angles <list>     Comma-separated sweep angles, e.g. 0,45,90,135,180
  --phase <rad>           Animation cycle phase in radians
  --phases <list>         Comma-separated phases to capture in sequence, e.g. 0,1.15,2.7,4.4
  --fat <0..2>            Body fat scale (e.g. 1.9 = 190%)
  --muscle <0..2>         Muscle mass scale (e.g. 0.8 = 80%)
  --skeleton <0.8..1.35>  Skeleton scale
  --fat-rounding <0..1>   Subcutaneous fat rounding
  --skin-opacity <0..1>   Skin mesh opacity (0.08..1)
  --fat-opacity <0..1>    Fat voxel opacity (0..1)
  --hide <layers>         Hide layers: skin,fat,muscles,fascia,skeleton
  --show <layers>         Force-show layers: skin,fat,muscles,fascia,skeleton
  --grey                  Enable clay/grey skin shading
  --wireframe             Enable wireframe overlay
  --running / --no-running Toggle animation
  --camera <preset>       front|threeQuarter|right|top
  --region <preset>       bellyFront|bellySide|armShoulderL|armOverheadL|shoulderAxilla|torsoFront|...
  --target x,y,z          Custom orbit target
  --radius <m>            Custom camera orbit distance
  --polar <deg>           Custom camera polar angle (8..172)
  --azimuth <deg>         Custom camera azimuth (-360..360)
  --hide-ui               Hide HUD controls during capture
  --settle-ms <ms>        Wait time for geometry/physics settle (default 900)
  --out <dir>             Output directory (default .playwright-cli/inspect-sim)
  --name <prefix>         Screenshot prefix (default inspect)
`);
}

async function launchBrowser(realGpu) {
  const chromeCandidates = [
    process.env.CHROME_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  ].filter(Boolean);
  let executablePath = chromium.executablePath();
  if (realGpu || !existsSync(executablePath)) {
    const found = chromeCandidates.find((p) => existsSync(p));
    if (found) executablePath = found;
  }
  return chromium.launch({
    headless: !realGpu,
    executablePath,
    args: realGpu
      ? ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--no-sandbox']
      : [
          '--enable-webgl',
          '--ignore-gpu-blocklist',
          '--use-gl=angle',
          '--use-angle=swiftshader',
          '--enable-unsafe-swiftshader',
          '--disable-dev-shm-usage',
        ],
  });
}

async function isReachable(url) {
  try {
    const res = await fetch(url);
    return res.ok;
  } catch {
    return false;
  }
}

async function startBootServer(port) {
  // Spawn the project's local Vite CLI with the current Node binary (no shell/npx on Windows).
  // --bypass-lock lets this tool start beside an already-running dev server.
  const repoDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const viteBin = path.join(repoDir, 'node_modules', 'vite', 'bin', 'vite.js');
  const proc = spawn(
    process.execPath,
    [viteBin, '--host=127.0.0.1', `--port=${port}`, '--strictPort', '--bypass-lock'],
    { cwd: repoDir, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, CI: '1' } },
  );
  const url = `http://127.0.0.1:${port}`;
  const deadline = Date.now() + 45_000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Vite exited early with code ${proc.exitCode}`);
    }
    if (await isReachable(url)) return { proc, url };
    await delay(300);
  }
  proc.kill('SIGTERM');
  throw new Error(`Timed out waiting for Vite on ${url}`);
}

function buildInitialUrl(baseUrl, opts) {
  const u = new URL(opts.page === 'visual' ? '/visual.html' : '/', baseUrl);
  const q = u.searchParams;
  if (opts.page === 'main') {
    if (opts.mode) q.set('mode', opts.mode);
    if (opts.pose) q.set('pose', opts.pose);
    if (opts.animation) q.set('animation', opts.animation);
    if (opts.speed !== null) q.set('speed', String(opts.speed));
    if (opts.armDeg !== null) q.set('armDeg', String(opts.armDeg));
    else if (opts.armAngles?.length) q.set('armDeg', String(opts.armAngles[0]));
    if (opts.armRaiseL !== null) q.set('armRaiseL', String(opts.armRaiseL));
    if (opts.armRaiseR !== null) q.set('armRaiseR', String(opts.armRaiseR));
    if (opts.armForwardL !== null) q.set('armForwardL', String(opts.armForwardL));
    if (opts.armForwardR !== null) q.set('armForwardR', String(opts.armForwardR));
    if (opts.elbowFlexL !== null) q.set('elbowFlexL', String(opts.elbowFlexL));
    if (opts.elbowFlexR !== null) q.set('elbowFlexR', String(opts.elbowFlexR));
    if (opts.phase !== null) q.set('phase', String(opts.phase));
    else if (opts.phases?.length) q.set('phase', String(opts.phases[0]));
    if (opts.running !== null) q.set('running', opts.running ? '1' : '0');
    if (opts.skinOpacity !== null) q.set('skinOpacity', String(opts.skinOpacity));
    if (opts.hide?.length) q.set('hide', opts.hide.join(','));
    if (opts.solver) q.set('solver', opts.solver);
  } else {
    if (opts.view) q.set('view', opts.view);
    if (opts.frame !== null) q.set('frame', String(opts.frame));
    if (opts.skinOpacity !== null) q.set('opacity', String(opts.skinOpacity));
  }
  if (opts.fat !== null) q.set('fat', String(opts.fat));
  if (opts.muscle !== null) q.set('muscle', String(opts.muscle));
  if (opts.skeleton !== null) q.set('skeletonScale', String(opts.skeleton));
  if (opts.fatRounding !== null) q.set('fatRounding', String(opts.fatRounding));
  if (opts.fatOpacity !== null) q.set('fatOpacity', String(opts.fatOpacity));
  if (opts.grey) q.set('grey', '1');
  if (opts.wireframe) q.set('wireframe', '1');
  if (opts.camera) q.set('camera', opts.camera);
  if (opts.region) q.set('region', opts.region);
  if (opts.target) q.set('target', opts.target);
  if (opts.radius !== null) q.set('radius', String(opts.radius));
  if (opts.polar !== null) q.set('polar', String(opts.polar));
  if (opts.azimuth !== null) q.set('azimuth', String(opts.azimuth));
  return u.toString();
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }

  let server = null;
  let targetUrl = opts.url;
  if (opts.boot) {
    server = await startBootServer(opts.bootPort);
    targetUrl = server.url;
  }

  const outDir = path.resolve(opts.out);
  await mkdir(outDir, { recursive: true });
  const initialUrl = buildInitialUrl(targetUrl, opts);

  const report = {
    url: initialUrl,
    page: opts.page,
    screenshots: [],
    samples: [],
    errors: [],
  };

  let browser = null;
  try {
    const realGpu = opts.realGpu || process.env.SOMA_REAL_GPU === '1';
    browser = await launchBrowser(realGpu);
    const page = await browser.newPage({
      viewport: { width: opts.width, height: opts.height },
      deviceScaleFactor: 1,
    });
    const errors = [];
    page.on('pageerror', (e) => errors.push(`PAGE: ${e.stack || e.message}`));
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(`CONSOLE: ${m.text()}`);
    });
    const evalJs = (expr) => page.evaluate(`(${expr})()`);

    await page.goto(initialUrl, { waitUntil: 'domcontentloaded', timeout: 90_000 });
    await page.waitForSelector('canvas', { timeout: 90_000 });

    // Wait for bridge + canvas render readiness
    const bridgeName = opts.page === 'visual' ? '__somaVisual' : '__somaEditor';
    await page.waitForFunction(
      (name) => Boolean(window[name] && document.querySelector('canvas')?.width > 0),
      bridgeName,
      { timeout: 90_000 },
    );

    if (opts.page === 'main' && opts.show?.length) {
      const patch = Object.fromEntries(opts.show.map((k) => [k, true]));
      await evalJs(`() => window.__somaEditor.setParams({ layers: ${JSON.stringify(patch)} })`);
    }
    if (opts.page === 'main' && opts.inspectBone) {
      await evalJs(
        `() => window.__somaEditor.setParams({ inspectBoneId: ${JSON.stringify(opts.inspectBone)} })`,
      );
    }

    if (opts.hideUi && opts.page === 'main') {
      await evalJs(`() => {
          document
            .querySelectorAll('header, aside, [data-testid="bottom-control-bar"]')
            .forEach(el => { el.style.display = 'none'; });
          return true;
        }`);
    }

    const captureStep = async (suffix, waitMs) => {
      await delay(waitMs);
      const state = await evalJs(
        `() => window['${bridgeName}'].${opts.page === 'visual' ? 'getStats' : 'getState'}()`,
      );
      const file = path.join(outDir, `${opts.name}${suffix}.png`);
      await page.screenshot({ path: file });
      report.screenshots.push(file);
      report.samples.push({ suffix: suffix || 'default', state, screenshot: file });
    };

    if (opts.armAngles?.length && opts.page === 'main') {
      for (let idx = 0; idx < opts.armAngles.length; idx++) {
        const deg = opts.armAngles[idx];
        if (idx > 0) {
          await evalJs(
            `() => window.__somaEditor.setParams({ mode: 'poseCheck', poseId: 'armSweep', armDeg: ${deg} })`,
          );
        }
        await captureStep(`-arm${deg}`, idx === 0 ? opts.settleMs : Math.min(opts.settleMs, 600));
      }
    } else if (opts.phases?.length && opts.page === 'main') {
      // Paused scrub replays forward motion in fixed 120 Hz steps; run it at high
      // speed so each requested phase lands deterministically inside the wait window.
      for (let idx = 0; idx < opts.phases.length; idx++) {
        const ph = opts.phases[idx];
        await evalJs(
          `() => window.__somaEditor.setParams({ phase: ${ph}, running: false, speed: 2.5 })`,
        );
        await captureStep(`-ph${ph.toFixed(2)}`, idx === 0 ? Math.max(opts.settleMs, 1400) : 1400);
      }
    } else {
      await captureStep('', opts.settleMs);
    }

    if (opts.nedoStatus) {
      const readNedo = () =>
        evalJs(
          `() => { const s = window['${bridgeName}'].${opts.page === 'visual' ? 'getStats' : 'getState'}(); return { solver: s.solver, nedo: s.nedo }; }`,
        );
      let nedoState = await readNedo();
      // NeDO cold start compiles WebGPU pipelines; give the runtime a bounded window to report.
      if (opts.page === 'main' && opts.solver === 'nedo') {
        const deadline = Date.now() + 20_000;
        while (Date.now() < deadline) {
          const nedo = nedoState?.nedo;
          if (!nedo) break;
          if (!nedo.supported || nedo.mode === 'active' || nedo.mode === 'fallback') break;
          await delay(500);
          nedoState = await readNedo();
        }
      }
      report.nedo = nedoState;
    }

    report.errors = errors;

    await writeFile(path.join(outDir, `${opts.name}-report.json`), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));
  } finally {
    if (browser) {
      try {
        await browser.close();
      } catch {
        // ignore close failure on cleanup
      }
    }
    if (server) server.proc.kill('SIGTERM');
  }
}

main().catch((err) => {
  console.error(err?.stack || String(err));
  process.exit(1);
});
