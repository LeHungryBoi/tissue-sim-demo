/*
 * Purpose: Laplacian smoothing of skin bone weights and fat mobility per vertex.
 * Inputs: Vertex count, triangle indices, bone count, zone masks, bindings, fat mobility.
 * Outputs: Rewrites boneIndices/boneWeights/fatMobility arrays in place.
 * To change zone masks or binding rules, edit skinMeshVertexBindings.ts; not this file.
 */
export function smoothSkinBindingsLaplacian(
  vCount: number,
  indices: Uint16Array | Uint32Array,
  boneCount: number,
  zoneBoneMask: Int32Array,
  skinZones: Uint8Array,
  boneIndices: Uint16Array,
  boneWeights: Float32Array,
  fatMobility: Float32Array,
): void {
  const triCount = indices.length;
  const mobAccum = new Float32Array(vCount);
  const mobCounts = new Uint16Array(vCount);

  for (let pass = 0; pass < 4; pass++) {
    mobAccum.fill(0);
    mobCounts.fill(0);
    for (let t = 0; t < triCount; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      mobAccum[a] += fatMobility[b] + fatMobility[c];
      mobCounts[a] += 2;
      mobAccum[b] += fatMobility[a] + fatMobility[c];
      mobCounts[b] += 2;
      mobAccum[c] += fatMobility[a] + fatMobility[b];
      mobCounts[c] += 2;
    }
    for (let v = 0; v < vCount; v++) {
      if (mobCounts[v] > 0) {
        fatMobility[v] = fatMobility[v] * 0.45 + (mobAccum[v] / mobCounts[v]) * 0.55;
      }
    }
  }

  // Zone-masked 8-pass Laplacian feathering: smooths hip/glute & shoulder transitions inside zone allowlists
  const denseW = new Float32Array(vCount * boneCount);
  for (let v = 0; v < vCount; v++) {
    const vOff = v * boneCount;
    for (let k = 0; k < 4; k++) {
      denseW[vOff + boneIndices[v * 4 + k]] += boneWeights[v * 4 + k];
    }
  }

  const denseAccum = new Float32Array(vCount * boneCount);
  for (let pass = 0; pass < 8; pass++) {
    denseAccum.fill(0);
    mobCounts.fill(0);
    for (let t = 0; t < triCount; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      const maskA = zoneBoneMask[skinZones[a]];
      const maskB = zoneBoneMask[skinZones[b]];
      const maskC = zoneBoneMask[skinZones[c]];
      const aOff = a * boneCount;
      const bOff = b * boneCount;
      const cOff = c * boneCount;
      for (let bi = 0; bi < boneCount; bi++) {
        const bit = 1 << bi;
        const wa = denseW[aOff + bi];
        const wb = denseW[bOff + bi];
        const wc = denseW[cOff + bi];
        if ((maskA & bit) !== 0) denseAccum[aOff + bi] += wb + wc;
        if ((maskB & bit) !== 0) denseAccum[bOff + bi] += wa + wc;
        if ((maskC & bit) !== 0) denseAccum[cOff + bi] += wa + wb;
      }
      mobCounts[a] += 2;
      mobCounts[b] += 2;
      mobCounts[c] += 2;
    }
    for (let v = 0; v < vCount; v++) {
      const cnt = mobCounts[v];
      if (cnt === 0) continue;
      const vOff = v * boneCount;
      const mask = zoneBoneMask[skinZones[v]];
      const invCnt = 1 / cnt;
      let sum = 0;
      for (let bi = 0; bi < boneCount; bi++) {
        if ((mask & (1 << bi)) === 0) {
          denseW[vOff + bi] = 0;
          continue;
        }
        const next = denseW[vOff + bi] * 0.65 + denseAccum[vOff + bi] * invCnt * 0.35;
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
    const mask = zoneBoneMask[skinZones[v]];
    const topBIdx = [0, 0, 0, 0];
    const topBW = [0, 0, 0, 0];
    for (let bi = 0; bi < boneCount; bi++) {
      if ((mask & (1 << bi)) === 0) continue;
      const w = denseW[vOff + bi];
      if (w > topBW[3]) {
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
      }
    }
    const topSum = topBW[0] + topBW[1] + topBW[2] + topBW[3] || 1;
    for (let k = 0; k < 4; k++) {
      boneIndices[v * 4 + k] = topBIdx[k];
      boneWeights[v * 4 + k] = topBW[k] / topSum;
    }
  }
}
