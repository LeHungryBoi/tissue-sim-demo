/*
 * Purpose: Generates procedural canvas textures (muscle fibers, plinth, shadow, skin bump).
 * Inputs: Renderer max anisotropy.
 * Outputs: THREE.CanvasTexture instances; no scene or material assignment.
 * To change how textures are applied to meshes, edit viewportSceneSetup.ts; not this file.
 */
import * as THREE from 'three';

/**
 * Generates a tileable procedural striated muscle fiber bump/roughness texture
 * and subtle warm-crimson fiber albedo texture (zero external file dependencies).
 */
export function createMuscleTextures(maxAnisotropy: number): {
  map: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
} {
  const size = 256;
  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const cCtx = colorCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;

  cCtx.fillStyle = '#9e3834';
  cCtx.fillRect(0, 0, size, size);
  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, size, size);

  // Longitudinal myofibril striations along V (vertical on UV)
  for (let x = 0; x < size; x += 2) {
    const wave = Math.sin((x / size) * Math.PI * 36) * 0.5 + 0.5;
    const shade = Math.floor(135 + wave * 42);
    cCtx.fillStyle = `rgb(${shade}, ${Math.floor(42 + wave * 18)}, ${Math.floor(40 + wave * 16)})`;
    cCtx.fillRect(x, 0, 2, size);

    const bVal = Math.floor(90 + wave * 80);
    bCtx.fillStyle = `rgb(${bVal}, ${bVal}, ${bVal})`;
    bCtx.fillRect(x, 0, 2, size);
  }

  // Subtle fascia cross-bands
  for (let y = 0; y < size; y += 16) {
    cCtx.fillStyle = 'rgba(235, 200, 195, 0.07)';
    cCtx.fillRect(0, y, size, 2);
  }

  const map = new THREE.CanvasTexture(colorCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.anisotropy = maxAnisotropy;

  return { map, bumpMap };
}

/**
 * Generates a soft radial studio plinth grid + contact shadow texture.
 */
export function createPlinthTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#181c24';
  ctx.fillRect(0, 0, size, size);

  const cx = size / 2;
  const cy = size / 2;

  // Radial vignette
  const grad = ctx.createRadialGradient(cx, cy, 20, cx, cy, size * 0.5);
  grad.addColorStop(0, 'rgba(42, 49, 62, 0.55)');
  grad.addColorStop(0.6, 'rgba(26, 30, 38, 0.4)');
  grad.addColorStop(1, 'rgba(20, 23, 29, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Concentric calibration rings
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
  ctx.lineWidth = 1.5;
  for (const r of [70, 130, 190, 240]) {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Orthogonal anatomical axes
  ctx.strokeStyle = 'rgba(229, 138, 60, 0.18)';
  ctx.beginPath();
  ctx.moveTo(cx - 240, cy);
  ctx.lineTo(cx + 240, cy);
  ctx.moveTo(cx, cy - 240);
  ctx.lineTo(cx, cy + 240);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

/**
 * Soft radial contact shadow disc texture beneath the ankle cutoffs.
 */
export function createContactShadowTexture(): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 62);
  g.addColorStop(0, 'rgba(0, 0, 0, 0.72)');
  g.addColorStop(0.55, 'rgba(0, 0, 0, 0.3)');
  g.addColorStop(1, 'rgba(0, 0, 0, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Generates a subtle tileable micro-grain bump texture for realistic human skin shading.
 */
export function createSkinBumpTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, size, size);

  // Soft organic low-frequency variation for supple human skin pores, zero paper wrinkles
  for (let i = 0; i < 48; i++) {
    const x = Math.random() * size;
    const y = Math.random() * size;
    const r = 16 + Math.random() * 32;
    const grad = ctx.createRadialGradient(x, y, 0, x, y, r);
    grad.addColorStop(0, 'rgba(138, 138, 138, 0.12)');
    grad.addColorStop(1, 'rgba(128, 128, 128, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(4, 4);
  tex.anisotropy = maxAnisotropy;
  return tex;
}

