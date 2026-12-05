import fs from 'node:fs';
import zlib from 'node:zlib';

const FONT_5X7 = {
  ' ': [0, 0, 0, 0, 0, 0, 0],
  '-': [0, 0, 0, 31, 0, 0, 0],
  '.': [0, 0, 0, 0, 0, 12, 12],
  ':': [0, 12, 12, 0, 12, 12, 0],
  '/': [1, 2, 4, 8, 16, 0, 0],
  '+': [0, 4, 4, 31, 4, 4, 0],
  '0': [14, 17, 19, 21, 25, 17, 14],
  '1': [4, 12, 4, 4, 4, 4, 14],
  '2': [14, 17, 1, 2, 4, 8, 31],
  '3': [31, 2, 4, 2, 1, 17, 14],
  '4': [2, 6, 10, 18, 31, 2, 2],
  '5': [31, 16, 30, 1, 1, 17, 14],
  '6': [6, 8, 16, 30, 17, 17, 14],
  '7': [31, 1, 2, 4, 8, 8, 8],
  '8': [14, 17, 17, 14, 17, 17, 14],
  '9': [14, 17, 17, 15, 1, 2, 12],
  A: [14, 17, 17, 31, 17, 17, 17],
  B: [30, 17, 17, 30, 17, 17, 30],
  C: [14, 17, 16, 16, 16, 17, 14],
  D: [28, 18, 17, 17, 17, 18, 28],
  E: [31, 16, 16, 30, 16, 16, 31],
  F: [31, 16, 16, 30, 16, 16, 16],
  G: [14, 17, 16, 23, 17, 17, 14],
  H: [17, 17, 17, 31, 17, 17, 17],
  I: [14, 4, 4, 4, 4, 4, 14],
  J: [7, 2, 2, 2, 18, 18, 12],
  K: [17, 18, 20, 24, 20, 18, 17],
  L: [16, 16, 16, 16, 16, 16, 31],
  M: [17, 27, 21, 21, 17, 17, 17],
  N: [17, 25, 21, 19, 17, 17, 17],
  O: [14, 17, 17, 17, 17, 17, 14],
  P: [30, 17, 17, 30, 16, 16, 16],
  Q: [14, 17, 17, 17, 21, 18, 13],
  R: [30, 17, 17, 30, 20, 18, 17],
  S: [15, 16, 16, 14, 1, 1, 30],
  T: [31, 4, 4, 4, 4, 4, 4],
  U: [17, 17, 17, 17, 17, 17, 14],
  V: [17, 17, 17, 17, 17, 10, 4],
  W: [17, 17, 17, 21, 21, 27, 17],
  X: [17, 17, 10, 4, 10, 17, 17],
  Y: [17, 17, 10, 4, 4, 4, 4],
  Z: [31, 1, 2, 4, 8, 16, 31],
};

function crc32(buf) {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc ^= buf[i];
    for (let k = 0; k < 8; k++) {
      crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function makeChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const tBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([tBuf, data])), 0);
  return Buffer.concat([len, tBuf, data, crcBuf]);
}

export function writePng(filePath, width, height, rgb) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = width * 3 + 1;
  const raw = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const rowOff = y * stride;
    raw[rowOff] = 0;
    const srcOff = y * width * 3;
    rgb.copy(raw, rowOff + 1, srcOff, srcOff + width * 3);
  }
  const idat = zlib.deflateSync(raw, { level: 6 });
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const png = Buffer.concat([
    sig,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', idat),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
  fs.writeFileSync(filePath, png);
}

function drawText(rgb, imgW, imgH, x0, y0, text, color, scale = 2) {
  const str = String(text).toUpperCase();
  let cx = x0;
  for (const ch of str) {
    const glyph = FONT_5X7[ch] || FONT_5X7[' '];
    for (let r = 0; r < 7; r++) {
      const bits = glyph[r];
      for (let c = 0; c < 5; c++) {
        if ((bits >> (4 - c)) & 1) {
          for (let sy = 0; sy < scale; sy++) {
            const py = y0 + r * scale + sy;
            if (py < 0 || py >= imgH) continue;
            for (let sx = 0; sx < scale; sx++) {
              const px = cx + c * scale + sx;
              if (px < 0 || px >= imgW) continue;
              const off = (py * imgW + px) * 3;
              rgb[off] = color[0];
              rgb[off + 1] = color[1];
              rgb[off + 2] = color[2];
            }
          }
        }
      }
    }
    cx += 6 * scale;
  }
}

function projectPoint(x, y, z, view) {
  if (view === 'front') return [x, y, z]; // +X right on screen (anatomical left), +Y up, +Z toward camera
  if (view === 'back') return [-x, y, -z]; // -X right on screen, +Y up, -Z toward camera
  if (view === 'side' || view === 'left') return [-z, y, x]; // +Z anterior facing left, -Z posterior right, +X toward cam
  if (view === 'right') return [z, y, -x]; // +Z anterior facing right, -X toward cam
  if (view === 'top') return [x, -z, y]; // +Y toward cam, +Z down on screen (anterior)
  return [x, y, z];
}

export function renderOrthographicViews({
  layers,
  views = ['front', 'side', 'back'],
  width = 1200,
  height = 800,
  padMeters = 0.04,
  outPath,
  focusBounds = null,
}) {
  const rgb = Buffer.alloc(width * height * 3);
  // Dark slate background (#0e131b)
  for (let i = 0; i < width * height; i++) {
    rgb[i * 3] = 14;
    rgb[i * 3 + 1] = 19;
    rgb[i * 3 + 2] = 27;
  }

  // Compute global bounds across focus (or all layers if no focus)
  let min = [Infinity, Infinity, Infinity];
  let max = [-Infinity, -Infinity, -Infinity];
  if (focusBounds) {
    min = [...focusBounds.min];
    max = [...focusBounds.max];
  } else {
    for (const layer of layers) {
      for (const m of layer.meshes) {
        const p = m.positions;
        for (let i = 0; i < p.length; i += 3) {
          if (p[i] < min[0]) min[0] = p[i];
          if (p[i] > max[0]) max[0] = p[i];
          if (p[i + 1] < min[1]) min[1] = p[i + 1];
          if (p[i + 1] > max[1]) max[1] = p[i + 1];
          if (p[i + 2] < min[2]) min[2] = p[i + 2];
          if (p[i + 2] > max[2]) max[2] = p[i + 2];
        }
      }
    }
  }
  min = min.map((v) => v - padMeters);
  max = max.map((v) => v + padMeters);

  const nViews = views.length;
  const panelW = Math.floor(width / nViews);
  const panelH = height;
  const zBuf = new Float32Array(panelW * panelH);

  const corners = [];
  for (const x of [min[0], max[0]]) {
    for (const y of [min[1], max[1]]) {
      for (const z of [min[2], max[2]]) corners.push([x, y, z]);
    }
  }

  for (let vi = 0; vi < nViews; vi++) {
    const view = views[vi];
    const xStart = vi * panelW;
    zBuf.fill(-Infinity);

    let pMinU = Infinity, pMaxU = -Infinity, pMinV = Infinity, pMaxV = -Infinity;
    for (const [cx, cy, cz] of corners) {
      const [u, v] = projectPoint(cx, cy, cz, view);
      if (u < pMinU) pMinU = u;
      if (u > pMaxU) pMaxU = u;
      if (v < pMinV) pMinV = v;
      if (v > pMaxV) pMaxV = v;
    }

    const margin = 36;
    const spanU = Math.max(1e-4, pMaxU - pMinU);
    const spanV = Math.max(1e-4, pMaxV - pMinV);
    const scale = Math.min((panelW - margin * 2) / spanU, (panelH - margin * 2) / spanV);
    const midU = (pMinU + pMaxU) * 0.5;
    const midV = (pMinV + pMaxV) * 0.5;
    const panelCx = panelW * 0.5;
    const panelCy = panelH * 0.52;

    // Subtle 10cm/20cm horizontal guide lines for non-top views (drawn behind geometry)
    const tickLabels = [];
    if (view !== 'top') {
      const yStep = spanV < 0.5 ? 0.05 : 0.2;
      const yStartTick = Math.ceil(pMinV / yStep) * yStep;
      for (let yTick = yStartTick; yTick <= pMaxV; yTick += yStep) {
        const py = Math.round(panelCy - (yTick - midV) * scale);
        if (py >= 28 && py < panelH - 8) {
          for (let px = 8; px < panelW - 8; px++) {
            const off = (py * width + xStart + px) * 3;
            rgb[off] = 28;
            rgb[off + 1] = 36;
            rgb[off + 2] = 48;
          }
          tickLabels.push([py - 8, `${yTick.toFixed(2)}M`]);
        }
      }
    }

    // Panel divider
    if (vi > 0) {
      for (let py = 0; py < panelH; py++) {
        const off = (py * width + xStart) * 3;
        rgb[off] = 48;
        rgb[off + 1] = 60;
        rgb[off + 2] = 76;
      }
    }

    // Rasterize layers
    for (const layer of layers) {
      const baseCol = layer.color;
      const dim = layer.dim ?? 1.0;
      for (const m of layer.meshes) {
        const pos = m.positions;
        const idx = m.indices;
        const nT = idx.length / 3;
        for (let f = 0; f < nT; f++) {
          const i0 = idx[f * 3] * 3;
          const i1 = idx[f * 3 + 1] * 3;
          const i2 = idx[f * 3 + 2] * 3;
          const [u0, v0, d0] = projectPoint(pos[i0], pos[i0 + 1], pos[i0 + 2], view);
          const [u1, v1, d1] = projectPoint(pos[i1], pos[i1 + 1], pos[i1 + 2], view);
          const [u2, v2, d2] = projectPoint(pos[i2], pos[i2 + 1], pos[i2 + 2], view);

          const x0 = panelCx + (u0 - midU) * scale;
          const y0 = panelCy - (v0 - midV) * scale;
          const x1 = panelCx + (u1 - midU) * scale;
          const y1 = panelCy - (v1 - midV) * scale;
          const x2 = panelCx + (u2 - midU) * scale;
          const y2 = panelCy - (v2 - midV) * scale;

          const minPx = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
          const maxPx = Math.min(panelW - 1, Math.ceil(Math.max(x0, x1, x2)));
          const minPy = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
          const maxPy = Math.min(panelH - 1, Math.ceil(Math.max(y0, y1, y2)));
          if (minPx > maxPx || minPy > maxPy) continue;

          const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
          if (Math.abs(area) < 1e-4) continue;

          // Compute projected face normal for Lambert + headlight shading
          const e1u = u1 - u0, e1v = v1 - v0, e1d = d1 - d0;
          const e2u = u2 - u0, e2v = v2 - v0, e2d = d2 - d0;
          const nx = e1v * e2d - e1d * e2v;
          const ny = e1d * e2u - e1u * e2d;
          const nz = e1u * e2v - e1v * e2u;
          const nLen = Math.hypot(nx, ny, nz) || 1;
          const ndotl = Math.max(0, (nx * 0.28 + ny * 0.48 + Math.abs(nz) * 0.83) / nLen);
          const shade = (0.28 + 0.72 * ndotl) * dim;
          const rCol = Math.min(255, Math.round(baseCol[0] * shade));
          const gCol = Math.min(255, Math.round(baseCol[1] * shade));
          const bCol = Math.min(255, Math.round(baseCol[2] * shade));

          const invArea = 1 / area;
          for (let py = minPy; py <= maxPy; py++) {
            const pcy = py + 0.5;
            for (let px = minPx; px <= maxPx; px++) {
              const pcx = px + 0.5;
              const w0 = ((x1 - pcx) * (y2 - pcy) - (y1 - pcy) * (x2 - pcx)) * invArea;
              const w1 = ((x2 - pcx) * (y0 - pcy) - (y2 - pcy) * (x0 - pcx)) * invArea;
              const w2 = 1 - w0 - w1;
              if (w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4) continue;
              const z = w0 * d0 + w1 * d1 + w2 * d2;
              const zIdx = py * panelW + px;
              if (z > zBuf[zIdx]) {
                zBuf[zIdx] = z;
                const off = (py * width + xStart + px) * 3;
                rgb[off] = rCol;
                rgb[off + 1] = gCol;
                rgb[off + 2] = bCol;
              }
            }
          }
        }
      }
    }

    for (const [ly, label] of tickLabels) {
      drawText(rgb, width, height, xStart + 10, ly, label, [130, 152, 180], 1);
    }
    drawText(rgb, width, height, xStart + 12, 10, view, [226, 232, 240], 2);
  }

  writePng(outPath, width, height, rgb);
}
