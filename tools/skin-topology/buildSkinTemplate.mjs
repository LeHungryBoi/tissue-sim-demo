#!/usr/bin/env node
/*
 * Builds the in-house quad-flow skin topology template from the project-owned
 * reference body model (`research/body-reference/*.glb`, authored by the project owner).
 *
 * Pipeline:
 *   1. Evaluate each reference GLB's morph-target weights so the four body states
 *      (lean, muscular, fat-muscular, fat) are represented by their actual shapes.
 *   2. Extract the largest connected body component and crop to SomaForge's body domain
 *      (neck / wrist / ankle cut planes).
 *   3. Keep whole quad pairs (two triangles per quad) and cap the five cut boundary loops
 *      with all-quad a×b Coons grids so the result is a closed watertight genus-0 mesh
 *      whose interior cap vertices stay valence-4.
 *   4. Emit `src/anatomy/skinTopologyTemplateData.ts` with Float32 state positions and
 *      Uint16 indices, base64-packed for synchronous runtime decode.
 *
 * Usage: node tools/skin-topology/buildSkinTemplate.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { readGlb, extractLargestComponent, computeMeshMetrics, summarizeMetrics, weldByPosition } from './meshTopology.mjs';

const repoDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const refDir = path.join(repoDir, 'research/body-reference');
const states = [
  { key: 'lean', file: '0% Fat 0% Muscle.glb' },
  { key: 'muscular', file: '15% Fat 100% Muscle.glb' },
  { key: 'fatMuscular', file: '45% Fat 110% Muscle.glb' },
  { key: 'fat', file: '100% Fat 110% Muscle.glb' },
];
// yMax=1.55: reference neckLower joint sits at y=1.542; 1.50 cuts through the trapezius
// tops and produces a ~0.45 m wide boundary loop whose Coons cap has to span the shoulders.
const cropPlanes = { yMax: 1.55, yMin: 0.15, absXMax: 0.525 };

function loadMorphedGlb(file) {
  const buf = fs.readFileSync(file);
  if (buf.readUInt32LE(0) !== 0x46546c67) throw new Error('Not a GLB: ' + file);
  const jsonLen = buf.readUInt32LE(12);
  const json = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8'));
  let off = 20 + jsonLen;
  let bin = null;
  while (off < buf.length) {
    const len = buf.readUInt32LE(off);
    const type = buf.readUInt32LE(off + 4);
    if (type === 0x004e4942) bin = buf.subarray(off + 8, off + 8 + len);
    off += 8 + len;
  }
  if (!bin) throw new Error('Missing BIN chunk: ' + file);
  const COMP = {
    5120: [1, (b, o) => b.readInt8(o)],
    5121: [1, (b, o) => b.readUInt8(o)],
    5122: [2, (b, o) => b.readInt16LE(o)],
    5123: [2, (b, o) => b.readUInt16LE(o)],
    5125: [4, (b, o) => b.readUInt32LE(o)],
    5126: [4, (b, o) => b.readFloatLE(o)],
  };
  const NUM = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
  const readAcc = (idx) => {
    const acc = json.accessors[idx];
    const [cs, get] = COMP[acc.componentType];
    const n = NUM[acc.type];
    const out = new Float64Array(acc.count * n);
    if (acc.bufferView !== undefined) {
      const view = json.bufferViews[acc.bufferView];
      const start = (view.byteOffset || 0) + (acc.byteOffset || 0);
      const stride = view.byteStride || cs * n;
      for (let i = 0; i < acc.count; i++) {
        const base = start + i * stride;
        for (let c = 0; c < n; c++) out[i * n + c] = get(bin, base + c * cs);
      }
    }
    if (acc.sparse) {
      const sp = acc.sparse;
      const iv = json.bufferViews[sp.indices.bufferView];
      const vv = json.bufferViews[sp.values.bufferView];
      const [ics, ig] = COMP[sp.indices.componentType];
      const iStart = (iv.byteOffset || 0) + (sp.indices.byteOffset || 0);
      const vStart = (vv.byteOffset || 0) + (sp.values.byteOffset || 0);
      for (let k = 0; k < sp.count; k++) {
        const index = ig(bin, iStart + k * ics);
        for (let c = 0; c < n; c++) out[index * n + c] = get(bin, vStart + (k * n + c) * cs);
      }
    }
    return out;
  };
  const prim = json.meshes[0].primitives[0];
  const pos = readAcc(prim.attributes.POSITION);
  const weights = json.meshes[0].weights || [];
  const targets = prim.targets || [];
  for (let ti = 0; ti < targets.length; ti++) {
    const w = weights[ti] || 0;
    if (Math.abs(w) < 1e-6) continue;
    const d = readAcc(targets[ti].POSITION);
    for (let i = 0; i < pos.length; i++) pos[i] += d[i] * w;
  }
  return { pos, indices: Uint32Array.from(readAcc(prim.indices)) };
}

function loadCenteredComponent(file) {
  const g = loadMorphedGlb(file);
  const comp = extractLargestComponent(g.pos, g.indices);
  const pos = Float64Array.from(comp.positions);
  let mn = Infinity, mx = -Infinity;
  for (let v = 0; v < pos.length / 3; v++) { const x = pos[v * 3]; if (x < mn) mn = x; if (x > mx) mx = x; }
  const cx = 0.5 * (mn + mx);
  for (let v = 0; v < pos.length / 3; v++) pos[v * 3] -= cx;
  return { pos, indices: comp.indices };
}

function buildCanonicalCrop(ref) {
  const inside = (v) => {
    const x = Math.abs(ref.pos[v * 3]);
    const y = ref.pos[v * 3 + 1];
    return y <= cropPlanes.yMax && y >= cropPlanes.yMin && x <= cropPlanes.absXMax;
  };
  const vCount = ref.pos.length / 3, triCount = ref.indices.length / 3;
  const keepVert = new Uint8Array(vCount);
  for (let v = 0; v < vCount; v++) keepVert[v] = inside(v) ? 1 : 0;
  const remap = new Int32Array(vCount).fill(-1);
  const keptSourceIds = [], outIdx = [];
  const mapVert = (v) => { if (remap[v] < 0) { remap[v] = keptSourceIds.length; keptSourceIds.push(v); } return remap[v]; };
  for (let t = 0; t + 1 < triCount; t += 2) {
    const a0 = ref.indices[t * 3], b0 = ref.indices[t * 3 + 1], c0 = ref.indices[t * 3 + 2];
    const a1 = ref.indices[(t + 1) * 3], b1 = ref.indices[(t + 1) * 3 + 1], c1 = ref.indices[(t + 1) * 3 + 2];
    const s0 = new Set([a0, b0, c0]);
    let shared = 0;
    for (const x of [a1, b1, c1]) if (s0.has(x)) shared++;
    if (shared !== 2) continue;
    if (!keepVert[a0] || !keepVert[b0] || !keepVert[c0] || !keepVert[a1] || !keepVert[b1] || !keepVert[c1]) continue;
    outIdx.push(mapVert(a0), mapVert(b0), mapVert(c0), mapVert(a1), mapVert(b1), mapVert(c1));
  }
  const directed = new Set();
  const key = (a, b) => a * 1000003 + b;
  for (let t = 0; t < outIdx.length; t += 3) {
    directed.add(key(outIdx[t], outIdx[t + 1]));
    directed.add(key(outIdx[t + 1], outIdx[t + 2]));
    directed.add(key(outIdx[t + 2], outIdx[t]));
  }
  const nextOf = new Map();
  for (let t = 0; t < outIdx.length; t += 3) {
    for (const [a, b] of [[outIdx[t], outIdx[t + 1]], [outIdx[t + 1], outIdx[t + 2]], [outIdx[t + 2], outIdx[t]]]) {
      if (!directed.has(key(b, a))) nextOf.set(a, b);
    }
  }
  const loops = [];
  const visited = new Set();
  for (const start of nextOf.keys()) {
    if (visited.has(start)) continue;
    const loop = [];
    let cur = start, guard = 0;
    while (!visited.has(cur) && nextOf.has(cur) && guard++ < 100000) {
      visited.add(cur);
      loop.push(cur);
      cur = nextOf.get(cur);
    }
    if (loop.length >= 3) loops.push(loop);
  }
  return { keptSourceIds, outIdx, loops };
}

/**
 * Quad-grid cap layout for a boundary loop of even length L: an a x b grid of quads mapped
 * onto the loop perimeter (2*(a+b) boundary vertices), filled with a Coons patch. Interior
 * grid vertices stay valence-4 instead of a triangle-fan pole.
 */
function capGridDims(L) {
  if (L < 8 || L % 2 !== 0) throw new Error('loop length must be even and >= 8, got ' + L);
  const a = Math.floor(L / 4);
  const b = L / 2 - a;
  return { a, b };
}

function buildStateMesh(ref, crop, capLayout, origEdges) {
  const pos = [];
  for (const id of crop.keptSourceIds) pos.push(ref.pos[id * 3], ref.pos[id * 3 + 1], ref.pos[id * 3 + 2]);
  const idx = crop.outIdx.slice();
  for (let c = 0; c < crop.loops.length; c++) {
    const loop = crop.loops[c];
    const { a, b } = capLayout[c];
    const L = loop.length;
    const gid = new Array((a + 1) * (b + 1));
    // Perimeter of the (a x b)-cell vertex grid mapped to loop order.
    for (let i = 0; i <= a; i++) gid[i] = loop[i];
    for (let j = 1; j <= b; j++) gid[j * (a + 1) + a] = loop[a + j];
    for (let i = a - 1; i >= 0; i--) gid[b * (a + 1) + i] = loop[2 * a + b - i];
    for (let j = b - 1; j >= 1; j--) gid[j * (a + 1)] = loop[L - j];
    // Boundary gid entries hold cropped vertex indices; read their already-filled positions.
    const P = (i, j, k) => pos[gid[j * (a + 1) + i] * 3 + k];
    const P00x = P(0, 0, 0), P00y = P(0, 0, 1), P00z = P(0, 0, 2);
    const Pa0x = P(a, 0, 0), Pa0y = P(a, 0, 1), Pa0z = P(a, 0, 2);
    const Pabx = P(a, b, 0), Paby = P(a, b, 1), Pabz = P(a, b, 2);
    const P0bx = P(0, b, 0), P0by = P(0, b, 1), P0bz = P(0, b, 2);
    // Interior vertices (sequential order matches capLayout start offsets): Coons patch blend.
    for (let j = 1; j < b; j++) {
      for (let i = 1; i < a; i++) {
        const vi = pos.length / 3;
        gid[j * (a + 1) + i] = vi;
        const u = i / a, v = j / b;
        const Cbx = P(i, 0, 0), Cby = P(i, 0, 1), Cbz = P(i, 0, 2);
        const Ctx = P(i, b, 0), Cty = P(i, b, 1), Ctz = P(i, b, 2);
        const Clx = P(0, j, 0), Cly = P(0, j, 1), Clz = P(0, j, 2);
        const Crx = P(a, j, 0), Cry = P(a, j, 1), Crz = P(a, j, 2);
        const bx = (1 - u) * (1 - v), ax = u * (1 - v), ab = u * v, lx = (1 - u) * v;
        pos.push(
          (1 - v) * Cbx + v * Ctx + (1 - u) * Clx + u * Crx - (bx * P00x + ax * Pa0x + ab * Pabx + lx * P0bx),
          (1 - v) * Cby + v * Cty + (1 - u) * Cly + u * Cry - (bx * P00y + ax * Pa0y + ab * Paby + lx * P0by),
          (1 - v) * Cbz + v * Ctz + (1 - u) * Clz + u * Crz - (bx * P00z + ax * Pa0z + ab * Pabz + lx * P0bz),
        );
      }
    }
    // All-quad cap cells; winding matches the reference surface quads (boundary edges reversed).
    for (let j = 0; j < b; j++) {
      for (let i = 0; i < a; i++) {
        const A = gid[j * (a + 1) + i];
        const D = gid[(j + 1) * (a + 1) + i];
        const C = gid[(j + 1) * (a + 1) + i + 1];
        const B = gid[j * (a + 1) + i + 1];
        // Two triangles per quad; avoid a diagonal that duplicates an existing surface edge
        // (a cropped corner cell can sit right against a surface quad diagonal).
        const kAC = A < C ? A * 100003 + C : C * 100003 + A;
        const kBD = B < D ? B * 100003 + D : D * 100003 + B;
        if (origEdges.has(kAC) && !origEdges.has(kBD)) idx.push(A, D, B, D, C, B);
        else idx.push(A, D, C, A, C, B);
      }
    }
  }
  return { positions: Float32Array.from(pos), indices: idx };
}

const loaded = states.map((s) => ({ ...s, ref: loadCenteredComponent(path.join(refDir, s.file)) }));
const crop = buildCanonicalCrop(loaded[0].ref);
const capLayout = [];
{
  let next = crop.keptSourceIds.length;
  for (const loop of crop.loops) {
    const { a, b } = capGridDims(loop.length);
    const count = (a - 1) * (b - 1);
    capLayout.push({ a, b, start: next, count });
    next += count;
  }
}
const origEdges = new Set();
for (let t = 0; t < crop.outIdx.length; t += 3) {
  const tri = [crop.outIdx[t], crop.outIdx[t + 1], crop.outIdx[t + 2]];
  for (let e = 0; e < 3; e++) {
    const a = tri[e], b = tri[(e + 1) % 3];
    origEdges.add(a < b ? a * 100003 + b : b * 100003 + a);
  }
}
const stateMeshes = loaded.map((s) => buildStateMesh(s.ref, crop, capLayout, origEdges));
if (process.env.SKIN_TEMPLATE_DEBUG) {
  const tp = stateMeshes[0].positions;
  const bbox = (ids) => { let mn=[1e9,1e9,1e9], mx=[-1e9,-1e9,-1e9]; for (const v of ids) for (let k=0;k<3;k++){ const x=tp[v*3+k]; if(x<mn[k])mn[k]=x; if(x>mx[k])mx[k]=x;} return mn.map((x)=>+x.toFixed(3)).join(',')+' .. '+mx.map((x)=>+x.toFixed(3)).join(','); };
  for (let c=0;c<crop.loops.length;c++) {
    const {a,b,start,count}=capLayout[c];
    const ids=[]; for(let v=start;v<start+count;v++) ids.push(v);
    console.log('cap',c,'L',crop.loops[c].length,'grid',a,'x',b,'loop bbox',bbox(crop.loops[c]),'| cap interior bbox',bbox(ids));
  }
}
const template = stateMeshes[0];
const vertexCount = template.positions.length / 3;
const triangleCount = template.indices.length / 3;

// ---------- skeleton-aligned LBS metadata (baked segment weights + reference segment endpoints) ----------
function matMul(a, b) {
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}
function nodeLocal(n) {
  if (n.matrix) return n.matrix;
  const t = n.translation || [0, 0, 0], q = n.rotation || [0, 0, 0, 1], s = n.scale || [1, 1, 1];
  const [x, y, z, w] = q;
  return [
    (1 - 2 * y * y - 2 * z * z) * s[0], (2 * x * y + 2 * z * w) * s[0], (2 * x * z - 2 * y * w) * s[0], 0,
    (2 * x * y - 2 * z * w) * s[1], (1 - 2 * x * x - 2 * z * z) * s[1], (2 * y * z + 2 * x * w) * s[1], 0,
    (2 * x * z + 2 * y * w) * s[2], (2 * y * z - 2 * x * w) * s[2], (1 - 2 * x * x - 2 * y * y) * s[2], 0,
    t[0], t[1], t[2], 1,
  ];
}
function computeRefJointPositions(json) {
  const world = new Map();
  function walk(id, parent) {
    const n = json.nodes[id];
    const m = parent ? matMul(parent, nodeLocal(n)) : nodeLocal(n);
    world.set(id, m);
    for (const c of n.children || []) walk(c, m);
  }
  for (const r of json.scenes[json.scene || 0].nodes) walk(r, null);
  const out = new Map();
  for (const jid of json.skins[0].joints) {
    const name = json.nodes[jid].name;
    if (!name) continue;
    const m = world.get(jid);
    out.set(name, [m[12], m[13], m[14]]);
  }
  return out;
}
const refGlb = readGlb(path.join(refDir, states[0].file));
const refJoints = computeRefJointPositions(refGlb.json);
const jointNames = refGlb.json.skins[0].joints.map((jid) => refGlb.json.nodes[jid].name || '');

/** Segment ids: 0 torso, 1 collarL, 2 upperArmL, 3 forearmL, 4 thighL, 5 shinL, 6-10 mirrored right. */
function segmentForJoint(name) {
  if (/^l/i.test(name)) {
    if (name.startsWith('lCollar')) return 1;
    if (/^l(Shldr|ForeArm)/i.test(name)) {
      if (name.startsWith('lShldr')) return 2;
      return 3;
    }
    if (/^l(Hand|Carpal)/i.test(name) || /^l(Forearm)/.test(name)) return 3;
    if (name.startsWith('lThigh')) return 4;
    if (/^l(Shin|Foot|Toe)/i.test(name)) return 5;
  }
  if (/^r/i.test(name)) {
    if (name.startsWith('rCollar')) return 6;
    if (name.startsWith('rShldr')) return 7;
    if (/^(rForearm|rHand|rCarpal)/i.test(name)) return 8;
    if (name.startsWith('rThigh')) return 9;
    if (/^(rShin|rFoot|rToe)/i.test(name)) return 10;
  }
  return 0;
}
// compress weights aligned with the reference component (morph-evaluated A)
const rawPosFull = Float64Array.from(refGlb.attributes.POSITION);
const glbAMorphed = loadMorphedGlb(path.join(refDir, states[0].file));
const compA = extractLargestComponent(glbAMorphed.pos, glbAMorphed.indices);
const { remap: weldMap } = weldByPosition(rawPosFull, rawPosFull.length / 3, 1e-6);
const compJoint = new Float64Array(compA.vertexCount * 4);
const compWeight = new Float64Array(compA.vertexCount * 4);
const compFilled = new Uint8Array(compA.vertexCount);
{
  const J = refGlb.attributes.JOINTS_0, W = refGlb.attributes.WEIGHTS_0;
  for (let v = 0; v < rawPosFull.length / 3; v++) {
    const cid = compA.weldedToComp[weldMap[v]];
    if (cid < 0 || compFilled[cid]) continue;
    compFilled[cid] = 1;
    for (let k = 0; k < 4; k++) {
      compJoint[cid * 4 + k] = J[v * 4 + k];
      compWeight[cid * 4 + k] = W[v * 4 + k];
    }
  }
}
function sourceSegmentWeights(srcId) {
  const acc = new Float64Array(11);
  for (let k = 0; k < 4; k++) {
    const w = compWeight[srcId * 4 + k];
    if (w <= 1e-5) continue;
    const seg = segmentForJoint(jointNames[compJoint[srcId * 4 + k]]);
    acc[seg] += w;
  }
  let sum = 0;
  for (let i = 0; i < 11; i++) sum += acc[i];
  if (sum < 1e-6) acc[0] = 1;
  else for (let i = 0; i < 11; i++) acc[i] /= sum;
  return acc;
}
const segIndexOut = new Uint8Array(vertexCount * 4);
const segWeightOut = new Float32Array(vertexCount * 4);
for (let v = 0; v < crop.keptSourceIds.length; v++) {
  const sw = sourceSegmentWeights(crop.keptSourceIds[v]);
  const pairs = [];
  for (let s = 0; s < 11; s++) if (sw[s] > 0.005) pairs.push([s, sw[s]]);
  pairs.sort((a, b) => b[1] - a[1]);
  const kept = pairs.slice(0, 4);
  let sum = 0;
  for (const [, w] of kept) sum += w;
  for (let k = 0; k < 4; k++) {
    const p = kept[k];
    segIndexOut[v * 4 + k] = p ? p[0] : 0;
    segWeightOut[v * 4 + k] = p ? p[1] / sum : 0;
  }
}
// Quad-cap interior vertices inherit averaged segment weights of their boundary loop.
for (let c = 0; c < crop.loops.length; c++) {
  const loop = crop.loops[c];
  const { start, count } = capLayout[c];
  const acc = new Float64Array(11);
  for (const lv of loop) {
    for (let k = 0; k < 4; k++) acc[segIndexOut[lv * 4 + k]] += segWeightOut[lv * 4 + k];
  }
  let sum = 0;
  for (let s = 0; s < 11; s++) sum += acc[s];
  // keep dominant 4 segments
  const pairs = [];
  for (let s = 0; s < 11; s++) if (acc[s] > 0) pairs.push([s, acc[s] / Math.max(1e-9, sum)]);
  pairs.sort((a, b) => b[1] - a[1]);
  const kept = pairs.slice(0, 4);
  let sum2 = 0;
  for (const [, w] of kept) sum2 += w;
  for (let v = start; v < start + count; v++) {
    for (let k = 0; k < 4; k++) {
      const p = kept[k];
      segIndexOut[v * 4 + k] = p ? p[0] : 0;
      segWeightOut[v * 4 + k] = p ? p[1] / sum2 : 0;
    }
  }
}
// Reference segment endpoints in order [torso, collarL, upperArmL, forearmL, thighL, shinL, collarR, upperArmR, forearmR, thighR, shinR]
const refSegDefs = [
  null,
  ['lCollar', 'lShldrBend'],
  ['lShldrBend', 'lForearmBend'],
  ['lForearmBend', 'lHand'],
  ['lThighBend', 'lShin'],
  ['lShin', 'lFoot'],
  ['rCollar', 'rShldrBend'],
  ['rShldrBend', 'rForearmBend'],
  ['rForearmBend', 'rHand'],
  ['rThighBend', 'rShin'],
  ['rShin', 'rFoot'],
];
const refSegments = refSegDefs.map((d) => (d ? [refJoints.get(d[0]), refJoints.get(d[1])] : null));
const refTorso = {
  pelvis: refJoints.get('pelvis'),
  chest: refJoints.get('chestUpper'),
  neck: refJoints.get('neckLower'),
  shoulderW: refJoints.get('lShldrBend')[0],
  hipW: refJoints.get('lThighBend')[0],
};

// Pack LE binary: 4 states positions Float32 + Uint16 indices.
const posBytes = new Uint8Array(stateMeshes.length * template.positions.length * 4);
const posView = new DataView(posBytes.buffer);
let offset = 0;
for (const mesh of stateMeshes) {
  for (let i = 0; i < mesh.positions.length; i++) posView.setFloat32(offset, mesh.positions[i], true), offset += 4;
}
const idxBytes = new Uint8Array(template.indices.length * 2);
const idxView = new DataView(idxBytes.buffer);
for (let i = 0; i < template.indices.length; i++) idxView.setUint16(i * 2, template.indices[i], true);

const posB64 = Buffer.from(posBytes).toString('base64');
const idxB64 = Buffer.from(idxBytes).toString('base64');
const segIdxBytes = Uint8Array.from(segIndexOut);
const segWeightBytes = new Uint8Array(segWeightOut.buffer, segWeightOut.byteOffset, segWeightOut.byteLength);
const segIdxB64 = Buffer.from(segIdxBytes).toString('base64');
const segWeightB64 = Buffer.from(segWeightBytes).toString('base64');
const outFile = path.join(repoDir, 'src/anatomy/skinTopologyTemplateData.ts');
const out = `/* eslint-disable */
// AUTO-GENERATED by tools/skin-topology/buildSkinTemplate.mjs — do not edit by hand.
// Source: project-owned reference body model (research/body-reference/*.glb),
// cropped to the SomaForge body domain with 5 boundary-loop caps.
// States: ${states.map((s) => s.key).join(', ')}
// Vertices: ${vertexCount}, triangles: ${triangleCount} (quad pairs preserved).

export const SKIN_TOPOLOGY_TEMPLATE_META = {
  vertexCount: ${vertexCount},
  triangleCount: ${triangleCount},
  stateKeys: [${states.map((s) => `'${s.key}'`).join(', ')}] as const,
};

export const SKIN_TOPOLOGY_TEMPLATE_POSITIONS_B64 = '${posB64}';
export const SKIN_TOPOLOGY_TEMPLATE_INDICES_B64 = '${idxB64}';
export const SKIN_TOPOLOGY_TEMPLATE_SEG_INDEX_B64 = '${segIdxB64}';
export const SKIN_TOPOLOGY_TEMPLATE_SEG_WEIGHT_B64 = '${segWeightB64}';

/** Reference segment endpoints in segment-id order (index 0 is torso; endpoints unused). */
export const SKIN_TOPOLOGY_REF_SEGMENTS: ReadonlyArray<readonly [[number, number, number], [number, number, number]] | null> = ${JSON.stringify(refSegments)};
export const SKIN_TOPOLOGY_REF_TORSO = ${JSON.stringify(refTorso)};
`;
fs.writeFileSync(outFile, out);
const metrics = summarizeMetrics('template', computeMeshMetrics(template.positions, new Uint32Array(template.indices)));
console.log(JSON.stringify({
  outFile,
  vertexCount,
  triangleCount,
  quads: triangleCount,
  boundaryLoops: crop.loops.length,
  boundaryLoopLengths: crop.loops.map((l) => l.length),
  dataUrlsBytes: Buffer.byteLength(posB64) + Buffer.byteLength(idxB64) + Buffer.byteLength(segIdxB64) + Buffer.byteLength(segWeightB64),
  metrics: {
    weldedVertices: metrics.weldedVertices,
    duplicateVertices: metrics.duplicateVertices,
    nonManifoldEdges: metrics.nonManifoldEdges,
    boundaryEdges: metrics.boundaryEdges,
    misorientedEdges: metrics.misorientedEdges,
    degenerateTriangles: metrics.degenerateTriangles,
    quadValenceHist: metrics.quadGraphValenceHistogram,
    quad4: metrics.quadGraphValence4Fraction,
    edgeMm: metrics.edgeLengthMm.mean,
    minAngleDegMedian: metrics.angles.minAngleDegMedian,
    under15Pct: metrics.angles.fractionUnder15Deg,
  },
}, null, 1));
