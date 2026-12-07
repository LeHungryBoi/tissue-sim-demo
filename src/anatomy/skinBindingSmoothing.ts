/*
 * Purpose: Laplacian smoothing of skin bone weights and fat mobility per vertex.
 * Inputs: Vertex count, triangle indices, bone count, zone masks, bindings, fat mobility.
 * Outputs: Rewrites boneIndices/boneWeights/fatMobility arrays in place.
 * To change zone masks or binding rules, edit skinMeshVertexBindings.ts; not this file.
 */
import { areSkinZonesBoneSmoothable, getSkinZoneCompartment } from './skinZoneRules';

export function smoothSkinBindingsLaplacian(
  vCount: number,
  indices: Uint16Array | Uint32Array,
  boneCount: number,
  zoneBoneMask: Int32Array,
  skinZones: Uint8Array,
  boneIndices: Uint16Array,
  boneWeights: Float32Array,
  fatMobility: Float32Array,
  restPositions?: Float32Array,
): void {
  const triCount = indices.length;
  const mobAccum = new Float32Array(vCount);
  const mobCounts = new Uint16Array(vCount);

  for (let pass = 0; pass < 8; pass++) {
    mobAccum.fill(0);
    mobCounts.fill(0);
    for (let t = 0; t < triCount; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      if (areSkinZonesBoneSmoothable(skinZones[a], skinZones[b])) {
        mobAccum[a] += fatMobility[b];
        mobCounts[a] += 1;
        mobAccum[b] += fatMobility[a];
        mobCounts[b] += 1;
      }
      if (areSkinZonesBoneSmoothable(skinZones[a], skinZones[c])) {
        mobAccum[a] += fatMobility[c];
        mobCounts[a] += 1;
        mobAccum[c] += fatMobility[a];
        mobCounts[c] += 1;
      }
      if (areSkinZonesBoneSmoothable(skinZones[b], skinZones[c])) {
        mobAccum[b] += fatMobility[c];
        mobCounts[b] += 1;
        mobAccum[c] += fatMobility[b];
        mobCounts[c] += 1;
      }
    }
    for (let v = 0; v < vCount; v++) {
      if (mobCounts[v] > 0) {
        fatMobility[v] = fatMobility[v] * 0.42 + (mobAccum[v] / mobCounts[v]) * 0.58;
      }
    }
  }

  // 26-pass collar-aware Laplacian feathering eliminates stair-step cliffs while enforcing ipsilateral & glute boundaries
  const denseW = new Float32Array(vCount * boneCount);
  for (let v = 0; v < vCount; v++) {
    const vOff = v * boneCount;
    for (let k = 0; k < 4; k++) {
      denseW[vOff + boneIndices[v * 4 + k]] += boneWeights[v * 4 + k];
    }
  }

  // Build side/anatomical guard mask per vertex so left/right limb weights never cross x = 0 or contaminate upper glutes
  const vertexBoneMask = new Int32Array(vCount);
  const torsoMask = zoneBoneMask[0] & zoneBoneMask[1];
  for (let v = 0; v < vCount; v++) {
    let m = zoneBoneMask[skinZones[v]];
    if (restPositions && restPositions.length >= v * 3 + 3) {
      const x = restPositions[v * 3];
      const y = restPositions[v * 3 + 1];
      const z = restPositions[v * 3 + 2];
      // Prevent any contralateral limb leak across midline in Pelvis/Chest zones
      if (x < 0.025 && (skinZones[v] <= 3)) {
        m &= ~(zoneBoneMask[5] | zoneBoneMask[11]); // strip armL / legL
        m |= torsoMask;
      }
      if (x > -0.025 && (skinZones[v] <= 3)) {
        m &= ~(zoneBoneMask[8] | zoneBoneMask[14]); // strip armR / legR
        m |= torsoMask;
      }
      // Keep upper glutes well above infragluteal fold/collar out of thigh bone pull without creating a fold cliff
      if (z < -0.18 && y > 0.965 && (skinZones[v] <= 3)) {
        m &= ~(zoneBoneMask[11] & ~torsoMask);
        m &= ~(zoneBoneMask[14] & ~torsoMask);
      }
    }
    vertexBoneMask[v] = m;
  }

  const denseAccum = new Float32Array(vCount * boneCount);
  for (let pass = 0; pass < 48; pass++) {
    denseAccum.fill(0);
    mobCounts.fill(0);
    for (let t = 0; t < triCount; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      const zA = skinZones[a];
      const zB = skinZones[b];
      const zC = skinZones[c];
      const maskA = vertexBoneMask[a];
      const maskB = vertexBoneMask[b];
      const maskC = vertexBoneMask[c];
      const aOff = a * boneCount;
      const bOff = b * boneCount;
      const cOff = c * boneCount;
      if (areSkinZonesBoneSmoothable(zA, zB)) {
        for (let bi = 0; bi < boneCount; bi++) {
          const bit = 1 << bi;
          if ((maskA & bit) !== 0) denseAccum[aOff + bi] += denseW[bOff + bi];
          if ((maskB & bit) !== 0) denseAccum[bOff + bi] += denseW[aOff + bi];
        }
        mobCounts[a] += 1;
        mobCounts[b] += 1;
      }
      if (areSkinZonesBoneSmoothable(zA, zC)) {
        for (let bi = 0; bi < boneCount; bi++) {
          const bit = 1 << bi;
          if ((maskA & bit) !== 0) denseAccum[aOff + bi] += denseW[cOff + bi];
          if ((maskC & bit) !== 0) denseAccum[cOff + bi] += denseW[aOff + bi];
        }
        mobCounts[a] += 1;
        mobCounts[c] += 1;
      }
      if (areSkinZonesBoneSmoothable(zB, zC)) {
        for (let bi = 0; bi < boneCount; bi++) {
          const bit = 1 << bi;
          if ((maskB & bit) !== 0) denseAccum[bOff + bi] += denseW[cOff + bi];
          if ((maskC & bit) !== 0) denseAccum[cOff + bi] += denseW[bOff + bi];
        }
        mobCounts[b] += 1;
        mobCounts[c] += 1;
      }
    }
    for (let v = 0; v < vCount; v++) {
      const cnt = mobCounts[v];
      if (cnt === 0) continue;
      const vOff = v * boneCount;
      const mask = vertexBoneMask[v];
      const invCnt = 1 / cnt;
      let sum = 0;
      for (let bi = 0; bi < boneCount; bi++) {
        if ((mask & (1 << bi)) === 0) {
          denseW[vOff + bi] = 0;
          continue;
        }
        const next = denseW[vOff + bi] * 0.40 + denseAccum[vOff + bi] * invCnt * 0.60;
        denseW[vOff + bi] = next;
        sum += next;
      }
      if (sum > 1e-8) {
        for (let bi = 0; bi < boneCount; bi++) {
          denseW[vOff + bi] /= sum;
        }
      }
    }
  }

  for (let v = 0; v < vCount; v++) {
    const vOff = v * boneCount;
    const mask = vertexBoneMask[v];
    const topBIdx = [0, 0, 0, 0];
    const topBW = [0, 0, 0, 0];
    let wFifth = 0;
    for (let bi = 0; bi < boneCount; bi++) {
      if ((mask & (1 << bi)) === 0) continue;
      const w = denseW[vOff + bi];
      if (w > topBW[3]) {
        wFifth = topBW[3];
        topBW[3] = w;
        topBIdx[3] = bi;
        for (let k = 3; k > 0 && topBW[k] > topBW[k - 1]; k--) {
          const tw = topBW[k - 1];
          topBW[k - 1] = topBW[k];
          topBW[k] = tw;
          const ti = topBIdx[k - 1];
          topBIdx[k - 1] = topBIdx[k];
          topBIdx[k] = ti;
        }
      } else if (w > wFifth) {
        wFifth = w;
      }
    }
    // Soft-threshold by 5th weight so rank-4 swaps vanish smoothly to 0 instead of snapping across edges
    const cut = topBW[0] > wFifth + 1e-4 ? wFifth : 0;
    for (let k = 0; k < 4; k++) {
      topBW[k] = Math.max(0, topBW[k] - cut);
    }
    const topSum = topBW[0] + topBW[1] + topBW[2] + topBW[3] || 1;
    for (let k = 0; k < 4; k++) {
      boneIndices[v * 4 + k] = topBIdx[k];
      boneWeights[v * 4 + k] = topBW[k] / topSum;
    }
  }
}
