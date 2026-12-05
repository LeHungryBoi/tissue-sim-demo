import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const ANATOMY_ROOT = path.resolve(__dirname, '..');
export const ATLAS_PUBLIC = path.join(ANATOMY_ROOT, '3d-anatomy', 'public');
export const MODELS_DIR = path.join(ATLAS_PUBLIC, 'models');
export const DATA_DIR = path.join(ATLAS_PUBLIC, 'data');
export const DRACO_DIR = path.join(ATLAS_PUBLIC, 'draco');

export const ALL_SYSTEMS = [
  'skeletal',
  'muscular',
  'joints',
  'cardiovascular',
  'nervous',
  'lymphatic',
  'visceral',
];

let dracoPromise = null;

export function getDraco() {
  if (dracoPromise) return dracoPromise;
  const wrapperPath = path.join(DRACO_DIR, 'draco_wasm_wrapper.js');
  const wrapperCode = fs.readFileSync(wrapperPath, 'utf8');
  const wasmBinary = fs.readFileSync(path.join(DRACO_DIR, 'draco_decoder.wasm'));
  const req = createRequire(import.meta.url);
  const mod = { exports: {} };
  const fn = new Function('module', 'exports', 'require', '__filename', '__dirname', wrapperCode);
  fn(mod, mod.exports, req, wrapperPath, DRACO_DIR);
  dracoPromise = mod.exports({ wasmBinary });
  return dracoPromise;
}

export function loadCatalogData() {
  const systems = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'systems.json'), 'utf8'));
  const lexicon = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'lexicon.json'), 'utf8'));
  let translationsEn = {};
  try {
    translationsEn = JSON.parse(
      fs.readFileSync(path.join(DATA_DIR, 'translations', 'en.json'), 'utf8'),
    );
  } catch {
    translationsEn = {};
  }
  return { systems, lexicon, translationsEn };
}

function mat4Mul(a, b) {
  const out = new Float64Array(16);
  for (let c = 0; c < 4; c++) {
    const c4 = c * 4;
    for (let r = 0; r < 4; r++) {
      out[c4 + r] =
        a[r] * b[c4] +
        a[4 + r] * b[c4 + 1] +
        a[8 + r] * b[c4 + 2] +
        a[12 + r] * b[c4 + 3];
    }
  }
  return out;
}

function nodeLocalMat(node) {
  if (node.matrix) return Float64Array.from(node.matrix);
  const t = node.translation || [0, 0, 0];
  const q = node.rotation || [0, 0, 0, 1];
  const s = node.scale || [1, 1, 1];
  const [x, y, z, w] = q;
  const x2 = x + x;
  const y2 = y + y;
  const z2 = z + z;
  const xx = x * x2;
  const xy = x * y2;
  const xz = x * z2;
  const yy = y * y2;
  const yz = y * z2;
  const zz = z * z2;
  const wx = w * x2;
  const wy = w * y2;
  const wz = w * z2;
  return Float64Array.from([
    (1 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0,
    (xy - wz) * s[1], (1 - (xx + zz)) * s[1], (yz + wx) * s[1], 0,
    (xz + wy) * s[2], (yz - wx) * s[2], (1 - (xx + yy)) * s[2], 0,
    t[0], t[1], t[2], 1,
  ]);
}

function mat3Det(m) {
  return (
    m[0] * (m[5] * m[10] - m[6] * m[9]) -
    m[4] * (m[1] * m[10] - m[2] * m[9]) +
    m[8] * (m[1] * m[6] - m[2] * m[5])
  );
}

export function parseGLB(systemId) {
  const filePath = path.join(MODELS_DIR, `${systemId}.glb`);
  const buf = fs.readFileSync(filePath);
  const magic = buf.toString('ascii', 0, 4);
  if (magic !== 'glTF') throw new Error(`Invalid GLB magic in ${filePath}`);
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.toString('utf8', 20, 20 + jsonLen));
  const binOffset = 20 + jsonLen + 8;
  const binBuf = buf.subarray(binOffset);

  const nodes = gltf.nodes || [];
  const parents = new Array(nodes.length).fill(-1);
  for (let i = 0; i < nodes.length; i++) {
    for (const c of nodes[i].children || []) parents[c] = i;
  }
  const worldMats = new Array(nodes.length);
  const getWorldMat = (i) => {
    if (worldMats[i]) return worldMats[i];
    const local = nodeLocalMat(nodes[i]);
    worldMats[i] = parents[i] >= 0 ? mat4Mul(getWorldMat(parents[i]), local) : local;
    return worldMats[i];
  };
  const findAncestorPartId = (nodeIdx) => {
    let cur = nodeIdx;
    while (cur >= 0) {
      const za = nodes[cur].extras?.za_name;
      if (za) return za;
      cur = parents[cur];
    }
    return null;
  };

  const structures = new Map();
  for (let i = 0; i < nodes.length; i++) {
    const partId = nodes[i].extras?.za_name;
    if (!partId) continue;
    const parentId = parents[i] >= 0 ? findAncestorPartId(parents[i]) : null;
    structures.set(partId, {
      partId,
      systemId,
      nodeIdx: i,
      parentId,
      childIds: [],
      ownNodeIndices: [],
    });
  }
  for (const s of structures.values()) {
    if (s.parentId && structures.has(s.parentId)) {
      structures.get(s.parentId).childIds.push(s.partId);
    }
  }
  for (let i = 0; i < nodes.length; i++) {
    if (nodes[i].mesh === undefined) continue;
    const ownerId = findAncestorPartId(i);
    if (ownerId && structures.has(ownerId)) {
      structures.get(ownerId).ownNodeIndices.push(i);
    }
  }
  return { gltf, binBuf, nodes, getWorldMat, structures };
}

export async function decodeStructureMeshes(parsed, partId, includeChildren = false) {
  const draco = await getDraco();
  const decoder = new draco.Decoder();
  const { gltf, binBuf, nodes, getWorldMat, structures } = parsed;

  const targetIds = [partId];
  if (includeChildren) {
    const queue = [partId];
    while (queue.length) {
      const cur = queue.shift();
      const entry = structures.get(cur);
      if (!entry) continue;
      for (const cid of entry.childIds) {
        targetIds.push(cid);
        queue.push(cid);
      }
    }
  }

  const meshes = [];
  for (const id of targetIds) {
    const entry = structures.get(id);
    if (!entry) continue;
    for (const ni of entry.ownNodeIndices) {
      const node = nodes[ni];
      const m = getWorldMat(ni);
      const flipWinding = mat3Det(m) < 0;
      const meshDef = gltf.meshes[node.mesh];
      for (const prim of meshDef.primitives || []) {
        const ext = prim.extensions?.KHR_draco_mesh_compression;
        if (!ext) continue;
        const bv = gltf.bufferViews[ext.bufferView];
        const offset = bv.byteOffset || 0;
        const slice = binBuf.subarray(offset, offset + bv.byteLength);
        const buf = new draco.DecoderBuffer();
        buf.Init(new Int8Array(slice), slice.length);
        const geom = new draco.Mesh();
        const st = decoder.DecodeBufferToMesh(buf, geom);
        if (st.ok()) {
          const posAttr = decoder.GetAttributeByUniqueId(geom, ext.attributes.POSITION);
          const posArr = new draco.DracoFloat32Array();
          decoder.GetAttributeFloatForAllPoints(geom, posAttr, posArr);
          const nPts = geom.num_points();
          const positions = new Float32Array(nPts * 3);
          for (let i = 0; i < nPts; i++) {
            const lx = posArr.GetValue(i * 3);
            const ly = posArr.GetValue(i * 3 + 1);
            const lz = posArr.GetValue(i * 3 + 2);
            positions[i * 3] = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
            positions[i * 3 + 1] = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
            positions[i * 3 + 2] = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
          }
          const nFaces = geom.num_faces();
          const indices = new Uint32Array(nFaces * 3);
          const faceArr = new draco.DracoInt32Array();
          for (let f = 0; f < nFaces; f++) {
            decoder.GetFaceFromMesh(geom, f, faceArr);
            const i0 = faceArr.GetValue(0);
            const i1 = faceArr.GetValue(1);
            const i2 = faceArr.GetValue(2);
            if (flipWinding) {
              indices[f * 3] = i0;
              indices[f * 3 + 1] = i2;
              indices[f * 3 + 2] = i1;
            } else {
              indices[f * 3] = i0;
              indices[f * 3 + 1] = i1;
              indices[f * 3 + 2] = i2;
            }
          }
          draco.destroy(faceArr);
          draco.destroy(posArr);
          meshes.push({ partId: id, positions, indices });
        }
        draco.destroy(geom);
        draco.destroy(buf);
      }
    }
  }
  draco.destroy(decoder);
  return meshes;
}

export function computeMeshStats(meshes) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  let sumX = 0;
  let sumY = 0;
  let sumZ = 0;
  let vertices = 0;
  let triangles = 0;
  let signedVol6 = 0;

  for (const { positions, indices } of meshes) {
    const nV = positions.length / 3;
    vertices += nV;
    for (let i = 0; i < nV; i++) {
      const x = positions[i * 3];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];
      if (x < min[0]) min[0] = x;
      if (y < min[1]) min[1] = y;
      if (z < min[2]) min[2] = z;
      if (x > max[0]) max[0] = x;
      if (y > max[1]) max[1] = y;
      if (z > max[2]) max[2] = z;
      sumX += x;
      sumY += y;
      sumZ += z;
    }
    const nT = indices.length / 3;
    triangles += nT;
    for (let f = 0; f < nT; f++) {
      const i0 = indices[f * 3] * 3;
      const i1 = indices[f * 3 + 1] * 3;
      const i2 = indices[f * 3 + 2] * 3;
      const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
      const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
      const cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];
      signedVol6 +=
        ax * (by * cz - bz * cy) -
        ay * (bx * cz - bz * cx) +
        az * (bx * cy - by * cx);
    }
  }

  if (vertices === 0) return null;
  const round4 = (v) => Math.round(v * 10000) / 10000;
  return {
    vertices,
    triangles,
    min: min.map(round4),
    max: max.map(round4),
    size: [round4(max[0] - min[0]), round4(max[1] - min[1]), round4(max[2] - min[2])],
    centroid: [round4(sumX / vertices), round4(sumY / vertices), round4(sumZ / vertices)],
    volumeCm3: Math.round((Math.abs(signedVol6) / 6) * 1e6 * 100) / 100,
  };
}

export function sliceMeshesAtY(meshes, y, numRays = 16, centerX = 0, centerZ = 0, xRange = null) {
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  const maxR = new Float64Array(numRays).fill(0);
  const sectorStep = (2 * Math.PI) / numRays;
  let hits = 0;

  const checkEdge = (ax, ay, az, bx, by, bz) => {
    if ((ay <= y && by >= y) || (by <= y && ay >= y)) {
      const dy = by - ay;
      if (Math.abs(dy) < 1e-9) return;
      const t = (y - ay) / dy;
      if (t < 0 || t > 1) return;
      const x = ax + (bx - ax) * t;
      if (xRange && (x < xRange[0] || x > xRange[1])) return;
      const z = az + (bz - az) * t;
      hits++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      const dx = x - centerX;
      const dz = z - centerZ;
      const r = Math.hypot(dx, dz);
      // Angle 0 = +Z (anterior), pi/2 = +X (left), pi = -Z (posterior), 3pi/2 = -X (right)
      let ang = Math.atan2(dx, dz);
      if (ang < 0) ang += 2 * Math.PI;
      const bin = Math.floor((ang + sectorStep * 0.5) / sectorStep) % numRays;
      if (r > maxR[bin]) maxR[bin] = r;
    }
  };

  for (const { positions, indices } of meshes) {
    const nT = indices.length / 3;
    for (let f = 0; f < nT; f++) {
      const i0 = indices[f * 3] * 3;
      const i1 = indices[f * 3 + 1] * 3;
      const i2 = indices[f * 3 + 2] * 3;
      const ay = positions[i0 + 1], by = positions[i1 + 1], cy = positions[i2 + 1];
      if (Math.min(ay, by, cy) > y || Math.max(ay, by, cy) < y) continue;
      checkEdge(positions[i0], ay, positions[i0 + 2], positions[i1], by, positions[i1 + 2]);
      checkEdge(positions[i1], by, positions[i1 + 2], positions[i2], cy, positions[i2 + 2]);
      checkEdge(positions[i2], cy, positions[i2 + 2], positions[i0], ay, positions[i0 + 2]);
    }
  }

  if (hits === 0) return null;
  const r4 = (v) => Math.round(v * 10000) / 10000;
  return {
    y: r4(y),
    hits,
    xMin: r4(minX),
    xMax: r4(maxX),
    zMin: r4(minZ),
    zMax: r4(maxZ),
    widthX: r4(maxX - minX),
    depthZ: r4(maxZ - minZ),
    rays: Array.from(maxR, r4),
  };
}
