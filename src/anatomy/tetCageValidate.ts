/*
 * Purpose: 离线校验 tetCage —— 逐条复刻 NeDO `validateTetMesh` 的拒收条件，并额外给出
 *          形状质量、体积分布、每层梯度范数与翻面防护标定建议。
 * Inputs: TetCage、可选逆质量、可选阈值。
 * Outputs: CageValidation（可判 valid）、CageCalibration（alpha 缩放与 guard 建议）。
 * To change the cage construction, edit tetCage.ts; not this file.
 */
import { NEDO_TET_VOLUME_EPS, TET_FAMILY, type TetCage } from './tetCage';

export interface CageValidationIssue {
  kind: string;
  elementIndex: number;
  message: string;
}

export interface CageFamilyStats {
  family: number;
  familyName: string;
  count: number;
  minVolume: number;
  medianVolume: number;
  maxVolume: number;
  minHeightRatio: number;
  medianHeightRatio: number;
  /** 静止构型下 Σ w_i ||∂V/∂x_i||²，XPBD 体约束的分母量级。 */
  medianGradNorm: number;
}

export interface CageValidation {
  valid: boolean;
  issues: CageValidationIssue[];
  counts: {
    vertices: number;
    ghostVertices: number;
    tets: number;
    unreferenced: number;
    inverted: number;
    degenerate: number;
    duplicateTets: number;
    indexOutOfBounds: number;
    nonFinite: number;
  };
  volumes: { min: number; median: number; max: number; total: number };
  minHeightRatio: number;
  medianHeightRatio: number;
  boundaryTriangles: number;
  families: CageFamilyStats[];
}

const FAMILY_NAMES = ['interior', 'shell', 'shard'];

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/** 四面体体积对 4 个顶点的梯度：|∇V|² 之和（除以 6 的叉积形式）。 */
function tetGradNormSq(
  positions: Float32Array, i0: number, i1: number, i2: number, i3: number,
): [number, number, number, number] {
  const ax = positions[i1 * 3] - positions[i0 * 3];
  const ay = positions[i1 * 3 + 1] - positions[i0 * 3 + 1];
  const az = positions[i1 * 3 + 2] - positions[i0 * 3 + 2];
  const bx = positions[i2 * 3] - positions[i0 * 3];
  const by = positions[i2 * 3 + 1] - positions[i0 * 3 + 1];
  const bz = positions[i2 * 3 + 2] - positions[i0 * 3 + 2];
  const cx = positions[i3 * 3] - positions[i0 * 3];
  const cy = positions[i3 * 3 + 1] - positions[i0 * 3 + 1];
  const cz = positions[i3 * 3 + 2] - positions[i0 * 3 + 2];
  const inv6 = 1 / 6;
  // g0 = -(g1+g2+g3)
  const g1x = (by * cz - bz * cy) * inv6;
  const g1y = (bz * cx - bx * cz) * inv6;
  const g1z = (bx * cy - by * cx) * inv6;
  const g2x = (cy * az - cz * ay) * inv6;
  const g2y = (cz * ax - cx * az) * inv6;
  const g2z = (cx * ay - cy * ax) * inv6;
  const g3x = (ay * bz - az * by) * inv6;
  const g3y = (az * bx - ax * bz) * inv6;
  const g3z = (ax * by - ay * bx) * inv6;
  const g0x = -(g1x + g2x + g3x);
  const g0y = -(g1y + g2y + g3y);
  const g0z = -(g1z + g2z + g3z);
  return [
    g0x * g0x + g0y * g0y + g0z * g0z,
    g1x * g1x + g1y * g1y + g1z * g1z,
    g2x * g2x + g2y * g2y + g2z * g2z,
    g3x * g3x + g3y * g3y + g3z * g3z,
  ];
}

export interface ValidateCageOptions {
  /** 每个顶点的逆质量；缺省按 1 处理（只用于梯度范数的相对比较）。 */
  invMass?: Float32Array;
  /** 体积阈值，默认与 NeDO 一致 1e-14。 */
  volumeEps?: number;
  /** issues 采集上限，默认 64。 */
  maxIssues?: number;
}

/** 离线校验：与 NeDO `validateTetMesh` 判定一致，另附形状/标定诊断。 */
export function validateCage(cage: TetCage, options: ValidateCageOptions = {}): CageValidation {
  const eps = options.volumeEps ?? NEDO_TET_VOLUME_EPS;
  const maxIssues = options.maxIssues ?? 64;
  const { positions, tets, restVolumes, family, vertexVoxel } = cage;
  const vertexCount = positions.length / 3;
  const tetCount = tets.length / 4;
  const issues: CageValidationIssue[] = [];
  const pushIssue = (kind: string, elementIndex: number, message: string) => {
    if (issues.length < maxIssues) issues.push({ kind, elementIndex, message });
  };

  let nonFinite = 0;
  for (let v = 0; v < vertexCount; v++) {
    const x = positions[v * 3];
    const y = positions[v * 3 + 1];
    const z = positions[v * 3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      nonFinite++;
      pushIssue('non_finite', v, `Vertex ${v} has non-finite coordinates.`);
    }
  }

  const used = new Uint8Array(vertexCount);
  const seen = new Set<string>();
  let inverted = 0;
  let degenerate = 0;
  let duplicateTets = 0;
  let indexOutOfBounds = 0;

  const allVolumes: number[] = [];
  const allHeights: number[] = [];
  let totalVolume = 0;
  const dupFaces = new Map<string, number>();

  const famVolumes: number[][] = [[], [], []];
  const famHeights: number[][] = [[], [], []];
  const famGrad: number[][] = [[], [], []];

  for (let t = 0; t < tetCount; t++) {
    const i0 = tets[t * 4];
    const i1 = tets[t * 4 + 1];
    const i2 = tets[t * 4 + 2];
    const i3 = tets[t * 4 + 3];
    const inBounds = i0 < vertexCount && i1 < vertexCount && i2 < vertexCount && i3 < vertexCount;
    if (!inBounds) {
      indexOutOfBounds++;
      pushIssue('index_out_of_bounds', t, `Tet ${t} references vertex >= ${vertexCount}.`);
      continue;
    }
    if (i0 === i1 || i0 === i2 || i0 === i3 || i1 === i2 || i1 === i3 || i2 === i3) {
      pushIssue('duplicate_vertex_index', t, `Tet ${t} has duplicate vertex indices.`);
      continue;
    }
    const key = [i0, i1, i2, i3].sort((a, b) => a - b).join(',');
    if (seen.has(key)) {
      duplicateTets++;
      pushIssue('duplicate_tetrahedron', t, `Tet ${t} duplicates an earlier volume element.`);
      continue;
    }
    seen.add(key);

    const volume = restVolumes[t];
    if (volume < -eps) {
      inverted++;
      pushIssue('inverted_tetrahedron', t, `Tet ${t} has negative rest volume ${volume.toExponential(3)}.`);
    } else if (!(volume > eps)) {
      degenerate++;
      pushIssue('degenerate_tetrahedron', t, `Tet ${t} has near-zero rest volume ${volume.toExponential(3)}.`);
    }

    used[i0] = 1; used[i1] = 1; used[i2] = 1; used[i3] = 1;
    allVolumes.push(volume);
    totalVolume += volume;

    const idx = [i0, i1, i2, i3];
    let maxEdgeSq = 0;
    for (let a = 0; a < 4; a++) {
      for (let b = a + 1; b < 4; b++) {
        const dx = positions[idx[a] * 3] - positions[idx[b] * 3];
        const dy = positions[idx[a] * 3 + 1] - positions[idx[b] * 3 + 1];
        const dz = positions[idx[a] * 3 + 2] - positions[idx[b] * 3 + 2];
        const d = dx * dx + dy * dy + dz * dz;
        if (d > maxEdgeSq) maxEdgeSq = d;
      }
    }
    const maxEdge = Math.sqrt(maxEdgeSq);
    const hRatio = maxEdge > 0 ? (3 * Math.abs(volume)) / (0.5 * maxEdgeSq * maxEdge) : 0;
    allHeights.push(hRatio);

    const fam = family[t] ?? TET_FAMILY.interior;
    famVolumes[fam]?.push(volume);
    famHeights[fam]?.push(hRatio);

    const g = tetGradNormSq(positions, i0, i1, i2, i3);
    let d = 0;
    for (let k = 0; k < 4; k++) {
      const vi = idx[k];
      const w = options.invMass ? options.invMass[vi] ?? 1 : 1;
      d += w * g[k];
    }
    famGrad[fam]?.push(d);

    // 边界三角形：只出现一次的面向即为边界
    const faces: [number, number, number][] = [
      [i0, i2, i1], [i0, i3, i2], [i0, i1, i3], [i1, i2, i3],
    ];
    for (const f of faces) {
      const lo = Math.min(f[0], f[1], f[2]);
      const hi = Math.max(f[0], f[1], f[2]);
      const mid = f[0] + f[1] + f[2] - lo - hi;
      const fk = `${lo},${mid},${hi}`;
      dupFaces.set(fk, (dupFaces.get(fk) ?? 0) + 1);
    }
  }

  let unreferenced = 0;
  for (let v = 0; v < vertexCount; v++) {
    if (used[v] === 0) {
      unreferenced++;
      pushIssue(
        'unreferenced_vertex',
        v,
        `Vertex ${v} (voxel ${vertexVoxel[v]}) does not belong to any tetrahedron.`,
      );
    }
  }

  let boundaryTriangles = 0;
  for (const count of dupFaces.values()) if (count === 1) boundaryTriangles++;

  const families: CageFamilyStats[] = famVolumes.map((vols, fam) => ({
    family: fam,
    familyName: FAMILY_NAMES[fam] ?? `family${fam}`,
    count: vols.length,
    minVolume: vols.length ? Math.min(...vols) : 0,
    medianVolume: median(vols),
    maxVolume: vols.length ? Math.max(...vols) : 0,
    minHeightRatio: famHeights[fam].length ? Math.min(...famHeights[fam]) : 0,
    medianHeightRatio: median(famHeights[fam]),
    medianGradNorm: median(famGrad[fam]),
  }));

  return {
    valid: issues.length === 0,
    issues,
    counts: {
      vertices: vertexCount,
      ghostVertices: cage.stats.ghostVertices,
      tets: tetCount,
      unreferenced,
      inverted,
      degenerate,
      duplicateTets,
      indexOutOfBounds,
      nonFinite,
    },
    volumes: {
      min: allVolumes.length ? Math.min(...allVolumes) : 0,
      median: median(allVolumes),
      max: allVolumes.length ? Math.max(...allVolumes) : 0,
      total: totalVolume,
    },
    minHeightRatio: allHeights.length ? Math.min(...allHeights) : 0,
    medianHeightRatio: median(allHeights),
    boundaryTriangles,
    families,
  };
}

export interface CageCalibration {
  /** 以 interior 层为基准时，各层的 alpha 乘法因子（∝ 梯度范数，保持 alpha/D 比一致）。 */
  alphaScaleByFamily: number[];
  /** 建议的 per-tet stiffFactor 覆盖值（写进 tetStiffFactor，无需改内核）。 */
  stiffFactorByFamily: number[];
  /** 翻面/塌陷防护建议（当前内核使用绝对 sixVol 阈值 + ±0.65 相对体积钳制）。 */
  guard: {
    currentAbsoluteSixVolumeEps: number;
    recommendedRelativeJMin: number;
    recommendedAbsoluteSixVolumeEps: number;
    minRestSixVolume: number;
    minRestVolumeRatio: number;
    cClampLow: number;
    cClampHigh: number;
    note: string;
  };
}

/**
 * 依据静止构型的体积梯度范数，给出与现有 stella 标定等价的 per-family alpha 缩放。
 * 依据：XPBD 体约束的校正是 C/(Σw‖∇C‖² + α̃)，固定 α̃/D 比才能保持同一等效软硬。
 */
export function calibrateCage(
  cage: TetCage,
  options: ValidateCageOptions & { baselineFamily?: number } = {},
): CageCalibration {
  const v = validateCage(cage, options);
  // 基准层：显式指定 > 内部体（若有）> 元素最多的层
  const baseline = options.baselineFamily
    ?? (v.families[TET_FAMILY.interior].count > 0
      ? TET_FAMILY.interior
      : v.families.reduce((best, f) => (f.count > v.families[best].count ? f.family : best), 0));
  const baseStats = v.families[baseline];
  const baseGrad = baseStats && baseStats.count > 0 ? baseStats.medianGradNorm : 1;
  const alphaScaleByFamily = v.families.map((f) =>
    f.count === 0 || !(baseGrad > 0) ? 1 : f.medianGradNorm / baseGrad,
  );
  const minSix = v.volumes.min * 6;
  return {
    alphaScaleByFamily,
    stiffFactorByFamily: alphaScaleByFamily.map((s) => +s.toFixed(6)),
    guard: {
      currentAbsoluteSixVolumeEps: 6e-10,
      recommendedRelativeJMin: 0.1,
      recommendedAbsoluteSixVolumeEps: Math.max(1e-14, minSix * 0.05),
      minRestSixVolume: minSix,
      minRestVolumeRatio: v.volumes.median > 0 ? v.volumes.min / v.volumes.median : 0,
      cClampLow: -0.65,
      cClampHigh: 0.65,
      note: '绝对 sixVol 阈值对多层混合体积不具可比性；建议改为相对 J=V/V_rest 判据，并对被冻结的四面体计数上报。',
    },
  };
}
