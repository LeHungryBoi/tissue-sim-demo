import { chromium } from 'playwright';
import { spawn } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const toolDir = path.dirname(fileURLToPath(import.meta.url));
const repoDir = path.resolve(toolDir, '../..');
const outputDir = path.resolve(repoDir, 'artifacts/visual-inspector');
const port = Number(process.env.VITE_PORT || 4173);
const baseUrl = 'http://127.0.0.1:' + port;

await mkdir(outputDir, { recursive: true });

const server = spawn('bun', [
  'run', 'dev', '--', '--host=127.0.0.1', '--port=' + port, '--strictPort',
], {
  cwd: repoDir,
  env: { ...process.env, CI: '1' },
  stdio: ['ignore', 'pipe', 'pipe'],
});

let serverOutput = '';
server.stdout.on('data', chunk => { serverOutput += chunk.toString(); });
server.stderr.on('data', chunk => { serverOutput += chunk.toString(); });

let browser;
const report = {
  baseUrl,
  screenshots: [],
  pages: [],
  browserErrors: [],
  browserWarnings: [],
  serverOutput: '',
  startedAt: new Date().toISOString(),
};

async function waitForServer() {
  const deadline = Date.now() + 90_000;
  let lastError;
  while (Date.now() < deadline) {
    if (server.exitCode !== null) {
      throw new Error('Vite exited (' + server.exitCode + ').\n' + serverOutput);
    }
    try {
      const response = await fetch(baseUrl);
      if (response.ok) return;
    } catch (error) {
      lastError = error;
    }
    await delay(500);
  }
  throw new Error('Timed out waiting for Vite at ' + baseUrl + ': ' + lastError + '\n' + serverOutput);
}

async function inspectPage(page, name, url, waitForCanvas = true) {
  const errorsBefore = report.browserErrors.length;
  const warningsBefore = report.browserWarnings.length;

  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 90_000 });
  if (waitForCanvas) {
    await page.waitForSelector('canvas', { timeout: 90_000 });
    await page.waitForFunction(() => {
      const canvas = document.querySelector('canvas');
      return canvas && canvas.width > 0 && canvas.height > 0;
    }, { timeout: 90_000 });
    await page.waitForTimeout(8_000);
  } else {
    await page.waitForTimeout(2_000);
  }

  const details = await page.evaluate(() => {
    const canvas = document.querySelector('canvas');
    const gl = canvas?.getContext('webgl2') || canvas?.getContext('webgl');
    let renderer = null;
    let version = null;
    if (gl) {
      version = gl.getParameter(gl.VERSION);
      const debug = gl.getExtension('WEBGL_debug_renderer_info');
      renderer = debug
        ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL)
        : gl.getParameter(gl.RENDERER);
    }
    return {
      title: document.title,
      bodyText: (document.body?.innerText || '').slice(0, 6000),
      canvasCount: document.querySelectorAll('canvas').length,
      canvas: canvas ? {
        width: canvas.width,
        height: canvas.height,
        cssWidth: Math.round(canvas.getBoundingClientRect().width),
        cssHeight: Math.round(canvas.getBoundingClientRect().height),
        webgl: Boolean(gl),
        webglVersion: version,
        renderer,
      } : null,
      pageSize: { width: document.documentElement.scrollWidth, height: document.documentElement.scrollHeight },
    };
  });

  const fullPath = path.join(outputDir, name + '.png');
  await page.screenshot({ path: fullPath, fullPage: true, animations: 'disabled' });
  report.screenshots.push(fullPath);
  report.pages.push({
    name,
    url,
    ...details,
    newErrors: report.browserErrors.length - errorsBefore,
    newWarnings: report.browserWarnings.length - warningsBefore,
  });
  return details;
}

try {
  await waitForServer();

  // Default is deterministic SwiftShader for screenshot stability. For WebGPU / physics
  // checks (NeDO timings, frame-rate-sensitive motion) run with SOMA_REAL_GPU=1 so the
  // captures use a real headed Chrome + GPU instead of the ~7 FPS software renderer.
  const useRealGpu = process.env.SOMA_REAL_GPU === '1';
  browser = await chromium.launch({
    headless: !useRealGpu,
    executablePath: useRealGpu
      ? (process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe')
      : undefined,
    args: useRealGpu
      ? [
          '--enable-unsafe-webgpu',
          '--enable-features=Vulkan,UseSkiaRenderer',
          '--ignore-gpu-blocklist',
          '--no-sandbox',
          '--disable-gpu-sandbox',
        ]
      : [
          '--enable-webgl',
          '--ignore-gpu-blocklist',
          '--use-gl=angle',
          '--use-angle=swiftshader',
          '--enable-unsafe-swiftshader',
          '--disable-dev-shm-usage',
        ],
  });

  const page = await browser.newPage({
    viewport: { width: 1920, height: 1200 },
    deviceScaleFactor: 1,
  });
  page.on('pageerror', error => report.browserErrors.push('PAGE: ' + (error.stack || error.message)));
  page.on('console', message => {
    if (message.type() === 'error') report.browserErrors.push('CONSOLE: ' + message.text());
    else if (message.type() === 'warning') report.browserWarnings.push(message.text());
  });
  page.on('requestfailed', request => {
    const url = request.url();
    if (!/fonts\.googleapis\.com|fonts\.gstatic\.com/.test(url)) {
      report.browserErrors.push('REQUEST FAILED: ' + url + ' :: ' + (request.failure()?.errorText || 'unknown'));
    }
  });

  await inspectPage(
    page,
    '01-main-app-arm-down-100-100',
    baseUrl + '/?fat=1&muscle=1&mode=poseCheck&pose=manualArms&armRaiseL=0&armRaiseR=0&running=0&region=fullFront&grey=1',
  );

  // Bilateral manual-arm deformation at the requested 100% fat / 100% muscle setting.
  // Every pose uses the same body composition, camera, skin-only view, and straight elbows.
  const armPoseCases = [
    { id: 'straight-down', angle: 0 },
    { id: 't-pose', angle: 90 },
    { id: 'overhead', angle: 180 },
  ];

  for (const pose of armPoseCases) {
    await page.evaluate((angle) => {
      window.__somaEditor?.setParams({
        bodyFat: 1,
        muscleMass: 1,
        mode: 'poseCheck',
        poseId: 'manualArms',
        armRaiseLDeg: angle,
        armRaiseRDeg: angle,
        armForwardLDeg: 0,
        armForwardRDeg: 0,
        elbowFlexLDeg: 0,
        elbowFlexRDeg: 0,
        running: false,
        greySkin: true,
        layers: { skin: true, fat: false, muscles: false, fascia: false, skeleton: false },
        region: 'fullFront',
      });
    }, pose.angle);

    await page.waitForFunction((angle) => {
      const state = window.__somaEditor?.getState();
      return Boolean(
        state &&
        state.mode === 'poseCheck' &&
        Math.abs(state.bodyFat - 1) < 1e-3 &&
        Math.abs(state.muscleMass - 1) < 1e-3 &&
        state.staticPose.poseId === 'manualArms' &&
        state.staticPose.armRaiseLDeg === angle &&
        state.staticPose.armRaiseRDeg === angle &&
        state.staticPose.armForwardLDeg === 0 &&
        state.staticPose.armForwardRDeg === 0 &&
        state.staticPose.elbowFlexLDeg === 0 &&
        state.staticPose.elbowFlexRDeg === 0
      );
    }, pose.angle, { timeout: 30_000 });
    await page.waitForTimeout(2_000);

    const state = await page.evaluate(() => window.__somaEditor?.getState() ?? null);
    const fullBodyFile = path.join(outputDir, 'arm-pose-100-100-' + pose.id + '.png');
    await page.screenshot({ path: fullBodyFile, fullPage: true, animations: 'disabled' });
    report.screenshots.push(fullBodyFile);
    report.pages.push({
      name: 'arm-pose-100-100-' + pose.id,
      state: state ? {
        mode: state.mode,
        bodyFat: state.bodyFat,
        muscleMass: state.muscleMass,
        staticPose: state.staticPose,
        layers: state.layers,
      } : null,
    });

    // A second close view makes shoulder-cap and axilla deformation inspectable.
    await page.evaluate(() => window.__somaEditor?.setRegionView('armShoulderL'));
    await page.waitForTimeout(900);
    const shoulderFile = path.join(outputDir, 'arm-shoulder-100-100-' + pose.id + '.png');
    await page.screenshot({ path: shoulderFile, fullPage: true, animations: 'disabled' });
    report.screenshots.push(shoulderFile);
    await page.evaluate(() => window.__somaEditor?.setRegionView('fullFront'));
    await page.waitForTimeout(500);
  }

  const visual = await browser.newPage({
    viewport: { width: 1920, height: 1200 },
    deviceScaleFactor: 1,
  });
  visual.on('pageerror', error => report.browserErrors.push('VISUAL PAGE: ' + (error.stack || error.message)));
  visual.on('console', message => {
    if (message.type() === 'error') report.browserErrors.push('VISUAL CONSOLE: ' + message.text());
    else if (message.type() === 'warning') report.browserWarnings.push(message.text());
  });
  visual.on('requestfailed', request => {
    const url = request.url();
    if (!/fonts\.googleapis\.com|fonts\.gstatic\.com/.test(url)) {
      report.browserErrors.push('VISUAL REQUEST FAILED: ' + url + ' :: ' + (request.failure()?.errorText || 'unknown'));
    }
  });

  const visualDetails = await inspectPage(visual, '02-visual-test-skin', baseUrl + '/visual.html');
  if (!visualDetails.canvas?.webgl) {
    throw new Error('The visual inspection page did not create a WebGL context.');
  }

  const captureVisualState = async (name, settleMs = 1_000) => {
    await visual.waitForTimeout(settleMs);
    const file = path.join(outputDir, name + '.png');
    await visual.screenshot({ path: file, fullPage: true, animations: 'disabled' });
    report.screenshots.push(file);
  };

  // Capture the actual editable control cage separately from the final shaded skin.
  const cageButton = visual.getByRole('button', { name: 'cage', exact: true });
  if (await cageButton.count()) {
    await cageButton.click();
    await captureVisualState('03-visual-test-cage');

    const wireframeToggle = visual.getByLabel('Wireframe');
    if (await wireframeToggle.count()) {
      await wireframeToggle.check();
      await captureVisualState('04-visual-test-cage-wireframe');
      await wireframeToggle.uncheck();
    }
  }

  const cameraButton = visual.getByRole('button', { name: 'threeQuarter', exact: true });
  if (await cameraButton.count()) {
    await cameraButton.click();
    await captureVisualState('05-visual-test-three-quarter', 800);
  }

  for (const view of ['muscles', 'skeleton', 'combined']) {
    const button = visual.getByRole('button', { name: view, exact: true });
    if (await button.count()) {
      await button.click();
      await captureVisualState('06-visual-test-' + view);
    }
  }

  // Anatomical shape matrix: rebuild the same topology at benchmark body-composition tiers.
  // Values use the app's normalized 0..2 bodyFat/muscleMass controls.
  const skinViewButton = visual.getByRole('button', { name: 'skin', exact: true });
  if (await skinViewButton.count()) await skinViewButton.click();

  const bodyFatSlider = visual.locator('label').filter({ hasText: 'Body fat:' }).locator('input[type="range"]');
  const muscleSlider = visual.locator('label').filter({ hasText: 'Muscle mass:' }).locator('input[type="range"]');
  const rebuildButton = visual.getByRole('button', { name: 'Rebuild anatomy', exact: true });

  const shapeCases = [
    { id: 'baseline-10fat-10muscle', fat: 0.10, muscle: 0.10 },
    { id: 'low-5fat-5muscle', fat: 0.05, muscle: 0.05 },
    { id: 'high-65fat-5muscle', fat: 0.65, muscle: 0.05 },
    { id: 'extra-80fat-5muscle', fat: 0.80, muscle: 0.05 },
    { id: 'extreme-100fat-5muscle', fat: 1.00, muscle: 0.05 },
    { id: 'low-5fat-65muscle', fat: 0.05, muscle: 0.65 },
    { id: 'low-5fat-80muscle', fat: 0.05, muscle: 0.80 },
    { id: 'low-5fat-100muscle', fat: 0.05, muscle: 1.00 },
  ];

  if (await bodyFatSlider.count() && await muscleSlider.count() && await rebuildButton.count()) {
    for (const shape of shapeCases) {
      await bodyFatSlider.evaluate((input, value) => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
        setter?.call(input, String(value));
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.dispatchEvent(new Event('change', { bubbles: true }));
      }, shape.fat);
      await muscleSlider.evaluate((input, value) => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
        setter?.call(input, String(value));
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.dispatchEvent(new Event('change', { bubbles: true }));
      }, shape.muscle);

      await rebuildButton.click();
      await visual.waitForFunction(() => document.body.innerText.includes('Rebuilt'), { timeout: 120_000 });
      await visual.waitForTimeout(2_000);

      const file = path.join(outputDir, '07-body-type-' + shape.id + '.png');
      await visual.screenshot({ path: file, fullPage: true, animations: 'disabled' });
      report.screenshots.push(file);

      const shapeStats = await visual.evaluate(() => {
        const text = document.body?.innerText || '';
        return {
          status: text.includes('Rebuilt') ? 'Rebuilt' : 'Unknown',
          statistics: text.split('\n').filter(line => /Vertices:|Triangles:|Fat voxels:|Voxelizer:/.test(line)),
          controls: text.split('\n').filter(line => /^Body fat:|^Muscle mass:/.test(line)),
        };
      });
      report.pages.push({ name: 'body-type-' + shape.id, ...shapeStats });
    }
  } else {
    report.browserWarnings.push('Body-type matrix skipped: could not resolve labeled body-fat/muscle sliders or rebuild button.');
  }

  report.status = report.browserErrors.length === 0 ? 'success' : 'completed-with-browser-errors';
} catch (error) {
  report.status = 'failed';
  report.fatalError = error.stack || error.message;
  throw error;
} finally {
  report.serverOutput = serverOutput.slice(-20_000);
  report.finishedAt = new Date().toISOString();
  await writeFile(path.join(outputDir, 'report.json'), JSON.stringify(report, null, 2));
  if (browser) await browser.close().catch(() => {});
  server.kill('SIGTERM');
}
