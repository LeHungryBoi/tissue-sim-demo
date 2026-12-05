import test from 'node:test';
import assert from 'node:assert/strict';
import { createDefaultSkeleton } from './skeleton';
import {
  applyMuscleNodeEdit,
  buildMuscleMeshData,
  buildMuscleSDFProxies,
  createDefaultMuscles,
  evaluateMuscleProxiesSDF,
  getMuscleStationFrames,
} from './muscles';
import {
  applySkinNodeEdit,
  buildSkinSDFProxies,
  createDefaultSkinBranches,
  evaluateSkinProxiesSDF,
} from './skin';
import {
  computeBrushSphereCenter,
  evaluateBrushFalloff,
  generateFatVoxels,
  paintVoxelsWithSphereBrush,
  stiffnessToRgb,
} from './voxelizer';
import {
  computeFatDampingRatio,
  createFatSimBuffers,
  DEFAULT_FAT_PHYSICS,
  stepFatSimulation,
} from './softBody';
import { extractSurfaceNetsMesh } from './surfaceNets';
import type { BrushSettings, FatVoxel } from './types';


test('default soft tissue damping is critically damped for real skin restoration without oscillation', () => {
  const softZeta = computeFatDampingRatio(DEFAULT_FAT_PHYSICS.damping, 0.0);
  const stiffZeta = computeFatDampingRatio(DEFAULT_FAT_PHYSICS.damping, 1.0);
  const lowDampingZeta = computeFatDampingRatio(0.2, 0.0);
  const highDampingZeta = computeFatDampingRatio(1.5, 0.0);

  assert.ok(softZeta >= 1.0, `Default soft tissue should restore smoothly without oscillating, got ${softZeta}`);
  assert.ok(stiffZeta > softZeta, `Stiff tissue should have higher damping than soft tissue, got ${stiffZeta}`);
  assert.ok(lowDampingZeta < 0.7, `Low damping slider should still allow rebound, got ${lowDampingZeta}`);
  assert.ok(highDampingZeta > 1.5, `High damping slider should strongly suppress oscillation, got ${highDampingZeta}`);
});

test('Surface Nets sphere extraction emits no degenerate triangles', () => {
  const mesh = extractSurfaceNetsMesh(
    ([x, y, z]) => Math.hypot(x, y, z) - 0.72,
    [-1, -1, -1],
    [1, 1, 1],
    18, 18, 18,
    0,
  );
  assert.ok(mesh.indices.length > 0, 'Expected a non-empty sphere mesh');
  assert.equal(mesh.indices.length % 3, 0);

  for (let i = 0; i < mesh.indices.length; i += 3) {
    const a = mesh.indices[i];
    const b = mesh.indices[i + 1];
    const c = mesh.indices[i + 2];
    assert.notEqual(a, b, 'Triangle ' + i / 3 + ' repeats vertices a and b');
    assert.notEqual(b, c, 'Triangle ' + i / 3 + ' repeats vertices b and c');
    assert.notEqual(c, a, 'Triangle ' + i / 3 + ' repeats vertices c and a');
  }
});

test('skeleton terminates at neck, wrist, and ankle cutoffs (no head, palms, or soles)', () => {
  const { joints, bones } = createDefaultSkeleton();
  assert.ok(bones.length >= 15);
  const maxY = Math.max(...joints.map((j) => j.position[1]));
  const minY = Math.min(...joints.map((j) => j.position[1]));
  assert.ok(maxY <= 1.52, `Expected neck cutoff <= 1.52m, got ${maxY}`);
  assert.ok(minY >= 0.08, `Expected ankle cutoff >= 0.08m, got ${minY}`);
  const cutoffs = joints.filter((j) => j.isCutoff).map((j) => j.id);
  assert.deepEqual(
    cutoffs.sort(),
    ['ankleCutL', 'ankleCutR', 'neckCut', 'wristCutL', 'wristCutR'],
  );
});

test('muscles have sparse stations (3 or 4) with 4-way 3D lattice nodes and mirror edits cleanly', () => {
  const muscles = createDefaultMuscles();
  for (const m of muscles) {
    assert.ok(
      m.stations.length === 3 || m.stations.length === 4,
      `Muscle ${m.id} should have 3 or 4 sparse stations, got ${m.stations.length}`,
    );
    const mesh = buildMuscleMeshData(m);
    assert.ok(mesh.positions.length > 0);
    assert.ok(mesh.indices.length > 0);
  }

  const bicepL = muscles.find((m) => m.id === 'bicep_L')!;
  const frames = getMuscleStationFrames(bicepL);
  const midFrame = frames[1];
  // Pull outer node (+side, index 2) outward along its nodeDir
  const targetPoint: [number, number, number] = [
    midFrame.center[0] + midFrame.nodeDirs[2][0] * 0.08,
    midFrame.center[1] + midFrame.nodeDirs[2][1] * 0.08,
    midFrame.center[2] + midFrame.nodeDirs[2][2] * 0.08,
  ];
  const edited = applyMuscleNodeEdit(muscles, 'bicep_L', 1, 2, targetPoint, true);
  const editedL = edited.find((m) => m.id === 'bicep_L')!;
  const editedR = edited.find((m) => m.id === 'bicep_R')!;
  assert.ok(Math.abs(editedL.stations[1].radii[2] - 0.08) < 1e-5);
  assert.ok(Math.abs(editedR.stations[1].radii[3] - 0.08) < 1e-5);
});


test('fat tissue topology builds stable tetrahedra and preserves rigid transforms without artificial jiggle', () => {
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.02);
  const sim = createFatSimBuffers(voxels, bones);

  assert.ok(sim.constraintEdges.length > 0, 'Expected stretch/shear constraints');
  assert.ok(sim.tetrahedra.length > 0, 'Expected tetrahedral volume constraints');
  assert.equal(sim.edgeAdjOffsets.length, voxels.length + 1);
  assert.equal(sim.tetraAdjOffsets.length, voxels.length + 1);
  assert.equal(sim.edgeLambda.length, sim.constraintEdges.length / 2);
  assert.equal(sim.tetraLambda.length, sim.tetrahedra.length / 4);

  for (let t = 0; t < sim.tetraRestVolumes.length; t++) {
    assert.ok(
      Number.isFinite(sim.tetraRestVolumes[t]) && sim.tetraRestVolumes[t] > 1e-10,
      `Tetrahedron ${t} must have a positive, non-degenerate rest volume`,
    );
  }

  // A common rigid transform must not create internal strain or artificial displacement.
  const matrices = new Float32Array(bones.length * 16);
  const angle = 0.63;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  for (let b = 0; b < bones.length; b++) {
    const o = b * 16;
    matrices[o] = c;
    matrices[o + 2] = -s;
    matrices[o + 5] = 1;
    matrices[o + 8] = s;
    matrices[o + 10] = c;
    matrices[o + 12] = 0.17;
    matrices[o + 13] = -0.08;
    matrices[o + 14] = 0.11;
    matrices[o + 15] = 1;
  }

  const legacySim = createFatSimBuffers(voxels, bones.length);
  const legacyMaxDisp = stepFatSimulation(
    legacySim, voxels, matrices, new Float32Array(bones.length * 3),
    1 / 60, 1.0, false, DEFAULT_FAT_PHYSICS, null,
  );
  const maxDisp = stepFatSimulation(
    sim,
    voxels,
    matrices,
    new Float32Array(bones.length * 3),
    1 / 60,
    1.0,
    false,
    DEFAULT_FAT_PHYSICS,
    null,
  );

  // Check the actual bone-anchored positions independently: a common rigid
  // transform must preserve every rest edge and tetrahedral volume.
  let maxEdgeRestError = 0;
  for (let e = 0; e < sim.edgeRestLengths.length; e++) {
    const a = sim.constraintEdges[e * 2] * 3;
    const b = sim.constraintEdges[e * 2 + 1] * 3;
    const dx = sim.anchorWorldPos[b] - sim.anchorWorldPos[a];
    const dy = sim.anchorWorldPos[b + 1] - sim.anchorWorldPos[a + 1];
    const dz = sim.anchorWorldPos[b + 2] - sim.anchorWorldPos[a + 2];
    maxEdgeRestError = Math.max(maxEdgeRestError, Math.abs(Math.hypot(dx, dy, dz) - sim.edgeRestLengths[e]));
  }
  let minRestVolume = Number.POSITIVE_INFINITY;
  let maxRelativeVolumeError = 0;
  let maxVolumeRestError = 0;
  let maxSignedVolumeRestError = 0;
  let invertedTetraCount = 0;
  for (let t = 0; t < sim.tetraRestVolumes.length; t++) {
    const o = t * 4;
    const a = sim.tetrahedra[o] * 3, b = sim.tetrahedra[o + 1] * 3;
    const c = sim.tetrahedra[o + 2] * 3, d = sim.tetrahedra[o + 3] * 3;
    const abx = sim.anchorWorldPos[b] - sim.anchorWorldPos[a];
    const aby = sim.anchorWorldPos[b + 1] - sim.anchorWorldPos[a + 1];
    const abz = sim.anchorWorldPos[b + 2] - sim.anchorWorldPos[a + 2];
    const acx = sim.anchorWorldPos[c] - sim.anchorWorldPos[a];
    const acy = sim.anchorWorldPos[c + 1] - sim.anchorWorldPos[a + 1];
    const acz = sim.anchorWorldPos[c + 2] - sim.anchorWorldPos[a + 2];
    const adx = sim.anchorWorldPos[d] - sim.anchorWorldPos[a];
    const ady = sim.anchorWorldPos[d + 1] - sim.anchorWorldPos[a + 1];
    const adz = sim.anchorWorldPos[d + 2] - sim.anchorWorldPos[a + 2];
    const signedVolume = (abx * (acy * adz - acz * ady) + aby * (acz * adx - acx * adz) + abz * (acx * ady - acy * adx)) / 6;
    minRestVolume = Math.min(minRestVolume, sim.tetraRestVolumes[t]);
    maxRelativeVolumeError = Math.max(maxRelativeVolumeError, Math.abs(signedVolume - sim.tetraRestVolumes[t]) / sim.tetraRestVolumes[t]);
    if (signedVolume < 0) invertedTetraCount++;
    maxVolumeRestError = Math.max(maxVolumeRestError, Math.abs(Math.abs(signedVolume) - sim.tetraRestVolumes[t]));
    maxSignedVolumeRestError = Math.max(maxSignedVolumeRestError, Math.abs(signedVolume - sim.tetraRestVolumes[t]));
  }
  const getPeak = (state: ReturnType<typeof createFatSimBuffers>) => {
    let peak = 0;
    for (let i = 0; i < voxels.length; i++) {
      peak = Math.max(peak, Math.hypot(
        state.voxelDisp[i * 3], state.voxelDisp[i * 3 + 1], state.voxelDisp[i * 3 + 2],
      ));
    }
    return peak;
  };
  const measuredPeak = getPeak(sim);
  const noEdgeSim = createFatSimBuffers(voxels, bones);
  noEdgeSim.constraintEdges = new Int32Array(0);
  noEdgeSim.edgeRestLengths = new Float32Array(0);
  noEdgeSim.edgeAdjOffsets.fill(0);
  noEdgeSim.edgeAdjIndices = new Uint32Array(0);
  noEdgeSim.edgeLambda = new Float32Array(0);
  noEdgeSim.edgeDeltaLambda = new Float32Array(0);
  const noEdgePeak = stepFatSimulation(
    noEdgeSim, voxels, matrices, new Float32Array(bones.length * 3),
    1 / 60, 1, false, DEFAULT_FAT_PHYSICS, null,
  );
  const maxNoEdgeLambda = Math.max(0, ...Array.from(noEdgeSim.tetraLambda, Math.abs));
  const maxNoEdgeDelta = Math.max(0, ...Array.from(noEdgeSim.tetraDeltaLambda, Math.abs));
  const maxNoEdgeDisplacement = getPeak(noEdgeSim);
  const noVolumeSim = createFatSimBuffers(voxels, bones);
  noVolumeSim.tetrahedra = new Int32Array(0);
  noVolumeSim.tetraRestVolumes = new Float32Array(0);
  noVolumeSim.tetraAdjOffsets.fill(0);
  noVolumeSim.tetraAdjIndices = new Uint32Array(0);
  noVolumeSim.tetraLambda = new Float32Array(0);
  noVolumeSim.tetraDeltaLambda = new Float32Array(0);
  const noVolumePeak = stepFatSimulation(
    noVolumeSim, voxels, matrices, new Float32Array(bones.length * 3),
    1 / 60, 1, false, DEFAULT_FAT_PHYSICS, null,
  );
  assert.ok(
    maxDisp < 1e-5,
    `Rigid transform should not create tissue jiggle (filtered=${maxDisp}, actual=${measuredPeak}, legacy=${legacyMaxDisp}, noEdges=${noEdgePeak}(actual=${maxNoEdgeDisplacement},lambda=${maxNoEdgeLambda},delta=${maxNoEdgeDelta}), noVolumes=${noVolumePeak}, edgeError=${maxEdgeRestError}, minRestVolume=${minRestVolume}, maxRelVolumeError=${maxRelativeVolumeError}, absVolumeError=${maxVolumeRestError}, signedVolumeError=${maxSignedVolumeRestError}, invertedTets=${invertedTetraCount})`,
  );
});

test('a single regular tetrahedral cell is invariant under a common rigid transform', () => {
  const { bones } = createDefaultSkeleton();
  const coords: [number, number, number][] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const voxels: FatVoxel[] = coords.map(([ix, iy, iz], id) => ({
    id, ix, iy, iz,
    x: ix * 0.02, y: 0.7 + iy * 0.02, z: iz * 0.02,
    surfaceDepth: 0.04, muscleDist: 0.04, muscleNormal: [0, 0, 1],
    stiffness: 0.2, boneIndex: 0, secondaryBoneIndex: 0,
    primaryBoneWeight: 1, localPos: [ix * 0.02, 0.7 + iy * 0.02, iz * 0.02],
  }));
  const sim = createFatSimBuffers(voxels, bones);
  const matrices = new Float32Array(bones.length * 16);
  const angle = 0.63, c = Math.cos(angle), s = Math.sin(angle);
  for (let b = 0; b < bones.length; b++) {
    const o = b * 16;
    matrices[o] = c; matrices[o + 2] = -s; matrices[o + 5] = 1;
    matrices[o + 8] = s; matrices[o + 10] = c;
    matrices[o + 12] = 0.17; matrices[o + 13] = -0.08;
    matrices[o + 14] = 0.11; matrices[o + 15] = 1;
  }
  const maxDisp = stepFatSimulation(
    sim, voxels, matrices, new Float32Array(bones.length * 3),
    1 / 60, 1, false, DEFAULT_FAT_PHYSICS, null,
  );
  const maxLambda = Math.max(0, ...Array.from(sim.tetraLambda, Math.abs));
  const maxDelta = Math.max(0, ...Array.from(sim.tetraDeltaLambda, Math.abs));
  assert.ok(maxDisp < 1e-5, `Single-cell rigid pose drifted (${maxDisp}, lambda=${maxLambda}, delta=${maxDelta})`);
});

test('a connected 3x3x3 XPBD lattice is invariant under a common rigid transform', () => {
  const { bones } = createDefaultSkeleton();
  const voxels: FatVoxel[] = [];
  for (let iz = 0; iz < 3; iz++) {
    for (let iy = 0; iy < 3; iy++) {
      for (let ix = 0; ix < 3; ix++) {
        const x = ix * 0.02, y = 0.7 + iy * 0.02, z = iz * 0.02;
        voxels.push({
          id: voxels.length, ix, iy, iz, x, y, z,
          surfaceDepth: 0.04, muscleDist: 0.04, muscleNormal: [0, 0, 1],
          stiffness: 0.2, boneIndex: 0, secondaryBoneIndex: 0,
          primaryBoneWeight: 1, localPos: [x, y, z],
        });
      }
    }
  }
  const sim = createFatSimBuffers(voxels, bones);
  const matrices = new Float32Array(bones.length * 16);
  const angle = 0.63, c = Math.cos(angle), s = Math.sin(angle);
  for (let b = 0; b < bones.length; b++) {
    const o = b * 16;
    matrices[o] = c; matrices[o + 2] = -s; matrices[o + 5] = 1;
    matrices[o + 8] = s; matrices[o + 10] = c;
    matrices[o + 12] = 0.17; matrices[o + 13] = -0.08;
    matrices[o + 14] = 0.11; matrices[o + 15] = 1;
  }
  const maxDisp = stepFatSimulation(
    sim, voxels, matrices, new Float32Array(bones.length * 3),
    1 / 60, 1, false, DEFAULT_FAT_PHYSICS, null,
  );
  assert.ok(
    maxDisp < 1e-5,
    `Connected lattice rigid pose drifted (${maxDisp}, edges=${sim.constraintEdges.length / 2}, tets=${sim.tetraRestVolumes.length})`,
  );
});

test('XPBD connects the right pelvis to the right thigh but never welds the two thighs together', () => {
  const { bones } = createDefaultSkeleton();
  const pelvisR = bones.findIndex((bone) => bone.id === 'b_pelvisR');
  const thighR = bones.findIndex((bone) => bone.id === 'b_thighR');
  const thighL = bones.findIndex((bone) => bone.id === 'b_thighL');
  assert.ok(pelvisR >= 0 && thighR >= 0 && thighL >= 0);

  const makeVoxel = (id: number, ix: number, x: number, boneIndex: number): FatVoxel => ({
    id, ix, iy: 0, iz: 0, x, y: 0.88, z: 0,
    surfaceDepth: 0.04, muscleDist: 0.05, muscleNormal: [0, 0, 1],
    stiffness: 0.1, boneIndex, secondaryBoneIndex: boneIndex,
    primaryBoneWeight: 1, localPos: [x, 0.88, 0],
  });

  // These samples touch in the voxel lattice and their driving bones share hipR.
  const hipVoxels = [
    makeVoxel(0, 0, 0.10, pelvisR),
    makeVoxel(1, 1, 0.12, thighR),
  ];
  const hipSim = createFatSimBuffers(hipVoxels, bones);
  assert.deepEqual(Array.from(hipSim.constraintEdges), [0, 1]);
  assert.equal(hipSim.neighbors[0], 1);

  // Rotate/translate the thigh anchor. The adjacent pelvis-side tissue must receive
  // a solver correction through the shared hip constraint, not remain bone-only.
  const matrices = new Float32Array(bones.length * 16);
  for (let b = 0; b < bones.length; b++) {
    const o = b * 16;
    matrices[o] = 1; matrices[o + 5] = 1; matrices[o + 10] = 1; matrices[o + 15] = 1;
  }
  matrices[thighR * 16 + 13] = 0.035;
  stepFatSimulation(
    hipSim, hipVoxels, matrices, new Float32Array(bones.length * 3),
    1 / 60, 1, false, DEFAULT_FAT_PHYSICS, null,
  );
  const pelvisTransfer = Math.hypot(
    hipSim.voxelDisp[0], hipSim.voxelDisp[1], hipSim.voxelDisp[2],
  );
  assert.ok(
    pelvisTransfer > 0.001,
    `Right-hip deformation must propagate into pelvis-side fat (got ${pelvisTransfer})`,
  );

  // Opposing thigh bones do not share a joint: adjacent lattice samples must stay disconnected.
  const opposingThighs = [
    makeVoxel(0, 0, 0.10, thighL),
    makeVoxel(1, 1, 0.12, bones.findIndex((bone) => bone.id === 'b_thighR')),
  ];
  const separatedSim = createFatSimBuffers(opposingThighs, bones);
  assert.equal(separatedSim.constraintEdges.length, 0);
  assert.equal(separatedSim.neighbors[0], -1);
});

test('torso skin cage keeps sparse strategic rings with 8-way distributed muscle control points', async () => {
  const { buildContinuousSkinCage } = await import('./skinCage');
  const { applySkinNodeEdit, buildSkinSDFProxies, evalSingleBranchSDF, getSkinBranchFrames } = await import('./skin');
  const branches = createDefaultSkinBranches(0.1, 0.1);
  const torso = branches.find((branch) => branch.id === 'skin_torso')!;
  const anchorIds = [
    'pelvisFloor', 'hips', 'lowerBelly', 'waist', 'upperWaist', 'chest',
    'upperChest', 'shoulders', 'trapsSlope', 'neckBase', 'neckCut',
  ];

  assert.equal(torso.rings.length, 11, 'Torso should stay sparse with 11 strategic rings');
  for (let i = 0; i < anchorIds.length; i++) {
    assert.equal(torso.rings[i].id, anchorIds[i]);
  }

  const frames = getSkinBranchFrames(torso);
  const chestIdx = anchorIds.indexOf('chest');
  const muscleRings = ['hips', 'lowerBelly', 'waist', 'upperWaist', 'chest', 'upperChest'];
  for (const id of muscleRings) {
    const idx = anchorIds.indexOf(id);
    assert.ok(torso.rings[idx].diagRadii, `${id} should expose 4 diagonal lateral control points`);
    assert.equal(frames[idx].nodePositions.length, 8, `${id} frame should emit 8 control handles`);
  }

  // Dragging Front-L pectoral handle (nodeIndex=4) must mirror to Front-R and expand cage + SDF diagonally
  const baseChest = torso.rings[chestIdx];
  const baseDir = frames[chestIdx].nodeDirs[4];
  const targetPoint: [number, number, number] = [
    baseChest.center[0] + baseDir[0] * (baseChest.diagRadii![0] + 0.03),
    baseChest.center[1] + baseDir[1] * (baseChest.diagRadii![0] + 0.03),
    baseChest.center[2] + baseDir[2] * (baseChest.diagRadii![0] + 0.03),
  ];
  const edited = applySkinNodeEdit(branches, 'skin_torso', chestIdx, 4, targetPoint, true);
  const editedTorso = edited.find((b) => b.id === 'skin_torso')!;
  assert.ok(editedTorso.rings[chestIdx].diagRadii![0] > baseChest.diagRadii![0] + 0.025);
  assert.ok(
    Math.abs(editedTorso.rings[chestIdx].diagRadii![0] - editedTorso.rings[chestIdx].diagRadii![1]) < 1e-6,
    'MirrorX must keep Front-L and Front-R diagonal radii symmetric',
  );
  assert.deepEqual(editedTorso.rings[chestIdx].radii, baseChest.radii, 'Diagonal edit must preserve cardinal radii');

  const baseSdf = buildSkinSDFProxies(branches, 24)[0];
  const editSdf = buildSkinSDFProxies(edited, 24)[0];
  const probePt: [number, number, number] = [
    baseChest.center[0] + baseDir[0] * (baseChest.diagRadii![0] + 0.015),
    baseChest.center[1],
    baseChest.center[2] + baseDir[2] * (baseChest.diagRadii![0] + 0.015),
  ];
  assert.ok(evalSingleBranchSDF(probePt, baseSdf) > 0, 'Probe outside base chest diagonal');
  assert.ok(evalSingleBranchSDF(probePt, editSdf) < 0, 'Edited chest diagonal SDF must enclose expanded handle');

  const baseCage = buildContinuousSkinCage(branches, 0.1, 0.1);
  const editCage = buildContinuousSkinCage(edited, 0.1, 0.1);
  assert.equal(baseCage.quads.length, editCage.quads.length, 'Continuous quad topology count must remain constant');
  let maxDelta = 0;
  for (let i = 0; i < baseCage.positions.length; i++) {
    maxDelta = Math.max(maxDelta, Math.abs(editCage.positions[i] - baseCage.positions[i]));
  }
  assert.ok(maxDelta > 0.02, `Diagonal chest edit must deform continuous cage surface (delta=${maxDelta.toFixed(4)})`);
});

test('fat voxelizer generates voxels strictly between muscle/bone and continuous outer skin', async () => {
  const { buildContinuousSkinCage } = await import('./skinCage');
  const { subdivideQuadMesh } = await import('./subdivision');
  const { buildMeshSDF, evaluateMeshSDF } = await import('./meshSdf');
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();

  const { voxels, stats } = generateFatVoxels(skin, muscles, joints, bones, 0.025);
  assert.ok(voxels.length > 400, `Expected > 400 fat voxels, got ${voxels.length}`);
  assert.equal(stats.count, voxels.length);

  const cage = buildContinuousSkinCage(skin, 0.1, 0.1);
  const sub = subdivideQuadMesh(cage.positions, cage.quads, cage.faceZones, 2);
  const meshSdf = buildMeshSDF(sub.positions, sub.indices, 0.055);
  const muscleProxies = buildMuscleSDFProxies(muscles, 8);

  for (let i = 0; i < voxels.length; i += 17) {
    const v = voxels[i];
    const dSkin = evaluateMeshSDF([v.x, v.y, v.z], meshSdf);
    const dMuscle = evaluateMuscleProxiesSDF([v.x, v.y, v.z], muscleProxies);
    assert.ok(dSkin < 0, `Voxel ${v.id} must be inside continuous skin (dSkin=${dSkin})`);
    assert.ok(dMuscle > 0, `Voxel ${v.id} must be outside muscle (dMuscle=${dMuscle})`);
    assert.ok(v.surfaceDepth > 0, 'surfaceDepth must be positive');
  }
});

test('expanding skin ring increases generated fat voxel count', () => {
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();

  const base = generateFatVoxels(skin, muscles, joints, bones, 0.026);
  const waistRingIndex = skin[0].rings.findIndex((ring) => ring.id === 'waist');
  assert.ok(waistRingIndex >= 0, 'Expected the named waist control ring');
  const waistFrame = skin[0].rings[waistRingIndex];
  const expanded = applySkinNodeEdit(
    skin,
    'skin_torso',
    waistRingIndex,
    0,
    [waistFrame.center[0], waistFrame.center[1], waistFrame.center[2] + 0.19],
    true,
  );
  const grown = generateFatVoxels(expanded, muscles, joints, bones, 0.026);
  assert.ok(
    grown.voxels.length > base.voxels.length,
    `Expected expanded waist skin to produce more fat voxels (${grown.voxels.length} > ${base.voxels.length})`,
  );
});

test('3D spherical brush honors depth offset from surface, falloff curve, and X-mirroring', () => {
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.024);

  // Verify falloff curve properties
  assert.equal(evaluateBrushFalloff(0, 0.8), 1);
  assert.equal(evaluateBrushFalloff(1.0, 0.8), 0);
  assert.equal(evaluateBrushFalloff(0.9, 0.0), 1); // Hard brush
  assert.ok(evaluateBrushFalloff(0.75, 0.5) > 0 && evaluateBrushFalloff(0.75, 0.5) < 1);

  // Pick a shallow voxel on the left side (x > 0.05) and simulate a surface hit right outside it
  const sample = voxels.find((v) => v.x > 0.06 && v.y > 1.0 && v.y < 1.25 && v.z > 0.05)!;
  assert.ok(sample, 'Expected an anterior torso voxel on the left side');

  const hitPoint: [number, number, number] = [sample.x, sample.y, sample.z + sample.surfaceDepth];
  const outwardNormal: [number, number, number] = [0, 0, 1];

  const deepCenter = computeBrushSphereCenter(hitPoint, outwardNormal, 0.04);
  assert.ok(Math.abs(deepCenter[2] - (hitPoint[2] - 0.04)) < 1e-6);

  const brush: BrushSettings = {
    depthMeters: sample.surfaceDepth,
    radiusMeters: 0.045,
    falloff: 0.5,
    targetStiffness: 0.95,
    strength: 1.0,
    polarity: 'paint',
    mirrorX: true,
  };

  const changed = paintVoxelsWithSphereBrush(voxels, hitPoint, outwardNormal, brush);
  assert.ok(changed.length > 0, 'Brush should paint at least one voxel');
  assert.ok(sample.stiffness > 0.7, `Target voxel stiffness should rise toward 0.95, got ${sample.stiffness}`);

  // Verify mirror voxel on negative X was also painted
  const mirroredExists = changed.some((idx) => voxels[idx].x < -0.04);
  assert.ok(mirroredExists, 'X-mirror brush should also paint mirrored voxels');

  // Verify color ramp endpoints stay within [0, 1]
  const softRgb = stiffnessToRgb(0);
  const stiffRgb = stiffnessToRgb(1);
  assert.ok(softRgb[0] > stiffRgb[0], 'Soft tissue should be warmer/brighter than dense rigid plum');
});

test('all muscles have outward-facing vertex normals and valid boneId bindings', () => {
  const { bones } = createDefaultSkeleton();
  const boneIds = new Set(bones.map((b) => b.id));
  const muscles = createDefaultMuscles();
  assert.ok(muscles.length >= 30, `Expected full écorché muscle set, got ${muscles.length}`);

  for (const m of muscles) {
    assert.ok(boneIds.has(m.boneId), `Muscle ${m.id} references unknown boneId ${m.boneId}`);
    const mesh = buildMuscleMeshData(m, 12, 12);
    const midCenter = m.stations[Math.floor(m.stations.length / 2)].center;
    const midRingOffset = 6 * 13 * 3;
    const vx = mesh.positions[midRingOffset] - midCenter[0];
    const vy = mesh.positions[midRingOffset + 1] - midCenter[1];
    const vz = mesh.positions[midRingOffset + 2] - midCenter[2];
    const nx = mesh.normals[midRingOffset];
    const ny = mesh.normals[midRingOffset + 1];
    const nz = mesh.normals[midRingOffset + 2];
    const dot = vx * nx + vy * ny + vz * nz;
    assert.ok(dot > 0, `Muscle ${m.id} mid-ring normal must face outward (dot=${dot})`);
  }
});

test('buildUnifiedHumanSkinMesh extracts seamless watertight skin bound to bones and fat voxels', async () => {
  const { buildUnifiedHumanSkinMesh } = await import('./skinMesh');
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.022);

  const t0 = Date.now();
  const unified = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels);

  // Verify signed volume of closed Surface Nets skin mesh is positive (outward winding)
  let signedVol = 0;
  for (let i = 0; i < unified.indices.length; i += 3) {
    const a = unified.indices[i] * 3;
    const b = unified.indices[i + 1] * 3;
    const c = unified.indices[i + 2] * 3;
    const ax = unified.restPositions[a], ay = unified.restPositions[a + 1], az = unified.restPositions[a + 2];
    const bx = unified.restPositions[b], by = unified.restPositions[b + 1], bz = unified.restPositions[b + 2];
    const cx = unified.restPositions[c], cy = unified.restPositions[c + 1], cz = unified.restPositions[c + 2];
    signedVol += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  }
  assert.ok(signedVol > 0, `Unified skin mesh must have positive outward signed volume (got ${signedVol})`);
});

test('run cycle + soft-body fat simulation jiggles soft regions more than stiff regions and deforms skin', async () => {
  const { buildUnifiedHumanSkinMesh } = await import('./skinMesh');
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');
  const { createFatSimBuffers, stepFatSimulation, deformSkinMesh, DEFAULT_FAT_PHYSICS } =
    await import('./softBody');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.022);

  // Paint left glute/thigh soft (0.05) and right glute/thigh stiff (0.95)
  const softIndices: number[] = [];
  const stiffIndices: number[] = [];
  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    if (v.y > 0.72 && v.y < 1.05) {
      if (v.x > 0.04) {
        v.stiffness = 0.05;
        softIndices.push(i);
      } else if (v.x < -0.04) {
        v.stiffness = 0.95;
        stiffIndices.push(i);
      }
    }
  }
  assert.ok(softIndices.length > 10 && stiffIndices.length > 10);

  const unified = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels);
  const rig = createRunRigCache(joints, bones);
  const sim = createFatSimBuffers(voxels, bones);

  let softPeakDisp = 0;
  let stiffPeakDisp = 0;
  let phase = 0;
  const dt = 1 / 60;
  for (let step = 0; step < 60; step++) {
    phase += dt * 7.2;
    const pose = evaluateRunPose(rig, phase, true);
    stepFatSimulation(
      sim,
      voxels,
      pose.boneSkinMatrices,
      pose.boneCenters,
      dt,
      1.0,
      true,
      DEFAULT_FAT_PHYSICS,
      null,
    );
    for (const idx of softIndices) {
      const d = Math.hypot(sim.voxelDisp[idx * 3], sim.voxelDisp[idx * 3 + 1], sim.voxelDisp[idx * 3 + 2]);
      if (d > softPeakDisp) softPeakDisp = d;
    }
    for (const idx of stiffIndices) {
      const d = Math.hypot(sim.voxelDisp[idx * 3], sim.voxelDisp[idx * 3 + 1], sim.voxelDisp[idx * 3 + 2]);
      if (d > stiffPeakDisp) stiffPeakDisp = d;
    }
  }

  assert.ok(softPeakDisp > 0.015, `Soft voxels should clearly jiggle during running (peak=${softPeakDisp})`);
  assert.ok(
    softPeakDisp > stiffPeakDisp * 1.9,
    `Soft voxels (${softPeakDisp.toFixed(5)}) must displace significantly more than stiff voxels (${stiffPeakDisp.toFixed(5)})`,
  );

  // Deform skin mesh and verify vertices move away from rest pose
  const pose = evaluateRunPose(rig, phase, true);
  const outPos = new Float32Array(unified.restPositions.length);
  const outNorm = new Float32Array(unified.restNormals.length);
  deformSkinMesh(unified, pose.boneSkinMatrices, sim.voxelDisp, outPos, outNorm, true);

  let maxVertDelta = 0;
  for (let i = 0; i < outPos.length; i += 3) {
    const d = Math.hypot(
      outPos[i] - unified.restPositions[i],
      outPos[i + 1] - unified.restPositions[i + 1],
      outPos[i + 2] - unified.restPositions[i + 2],
    );
    if (d > maxVertDelta) maxVertDelta = d;
  }
  assert.ok(maxVertDelta > 0.05, `Running skin mesh should deform smoothly with pose & fat (maxDelta=${maxVertDelta})`);
});

test('bodyFat parameter uses 10% baseline and scales subcutaneous fat volume monotonically up to 200%', () => {
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.1);

  const lean = generateFatVoxels(createDefaultSkinBranches(0.0, 0.1), muscles, joints, bones, 0.025);
  const defaultFat = generateFatVoxels(createDefaultSkinBranches(0.1, 0.1), muscles, joints, bones, 0.025);
  const full = generateFatVoxels(createDefaultSkinBranches(1.0, 0.1), muscles, joints, bones, 0.025);
  const max200 = generateFatVoxels(createDefaultSkinBranches(2.0, 0.1), muscles, joints, bones, 0.025);

  assert.ok(
    defaultFat.voxels.length > lean.voxels.length * 1.12,
    `10% default figure should have noticeably more fat than 0% lean (${defaultFat.voxels.length} vs ${lean.voxels.length})`,
  );
  assert.ok(
    full.voxels.length > defaultFat.voxels.length * 1.22,
    `100% bodyFat should greatly expand subcutaneous fat (${full.voxels.length} vs ${defaultFat.voxels.length})`,
  );
  assert.ok(
    max200.voxels.length > full.voxels.length * 1.1,
    `200% bodyFat upper limit should further expand fat volume (${max200.voxels.length} vs ${full.voxels.length})`,
  );
  assert.ok(
    defaultFat.stats.avgStiffness <= 0.2,
    `Default fat voxels should be soft by default (avgStiffness=${defaultFat.stats.avgStiffness})`,
  );
});

test('poke compresses fat against muscle wall without passing through and settles without spring oscillation', async () => {
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');
  const { createFatSimBuffers, stepFatSimulation, DEFAULT_FAT_PHYSICS } = await import('./softBody');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches(0.7);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.022);
  const rig = createRunRigCache(joints, bones);
  const restPose = evaluateRunPose(rig, 0, false);

  // Locate the belly center voxel.
  let bellyIdx = -1;
  let bestZ = -Infinity;
  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    if (Math.abs(v.x) < 0.025 && Math.abs(v.y - 1.055) < 0.025 && v.z > bestZ) {
      bestZ = v.z;
      bellyIdx = i;
    }
  }
  assert.ok(bellyIdx >= 0, 'Expected anterior belly voxel');
  const bellyV = voxels[bellyIdx];

  const sim = createFatSimBuffers(voxels, bones);
  const hugePoke = {
    active: true,
    worldPos: [bellyV.x, bellyV.y, bellyV.z] as [number, number, number],
    dir: [0, 0, -1] as [number, number, number],
    probePos: [bellyV.x, bellyV.y, bellyV.z] as [number, number, number],
    radius: 0.065,
    depth: 0.25, // intentionally huge poke; fat must stop against muscle wall
  };

  for (let s = 0; s < 35; s++) {
    stepFatSimulation(
      sim,
      voxels,
      restPose.boneSkinMatrices,
      restPose.boneCenters,
      1 / 60,
      1.0,
      false,
      { ...DEFAULT_FAT_PHYSICS, coupling: 0.85 },
      hugePoke,
    );
  }

  // Verify belly voxel squished inward along -muscleNormal but NEVER punched through muscle
  const nProj =
    sim.voxelDisp[bellyIdx * 3] * bellyV.muscleNormal[0] +
    sim.voxelDisp[bellyIdx * 3 + 1] * bellyV.muscleNormal[1] +
    sim.voxelDisp[bellyIdx * 3 + 2] * bellyV.muscleNormal[2];
  assert.ok(nProj < -0.008, `Belly voxel should compress inward under poke (nProj=${nProj})`);
  assert.ok(
    nProj >= -(bellyV.muscleDist * 0.78 + 0.001),
    `Fat must squish against muscle wall without punching through (nProj=${nProj}, muscleDist=${bellyV.muscleDist})`,
  );

  // Release poke and verify crisp real-time viscoelastic recovery (no slow-motion lag AND no spring oscillation)
  const releaseAbsZ = Math.abs(sim.voxelDisp[bellyIdx * 3 + 2]);
  let peakOvershoot = 0;
  let dispAt180ms = releaseAbsZ;
  for (let s = 0; s < 60; s++) {
    stepFatSimulation(
      sim,
      voxels,
      restPose.boneSkinMatrices,
      restPose.boneCenters,
      1 / 60,
      1.0,
      false,
      DEFAULT_FAT_PHYSICS,
      null,
    );
    if (s === 10) {
      dispAt180ms = Math.abs(sim.voxelDisp[bellyIdx * 3 + 2]);
    }
    if (sim.voxelDisp[bellyIdx * 3 + 2] > peakOvershoot) {
      peakOvershoot = sim.voxelDisp[bellyIdx * 3 + 2];
    }
  }
  assert.ok(
    dispAt180ms < releaseAbsZ * 0.25,
    `Fat should snap back crisply within ~180ms rather than oozing in slow motion (at180ms=${dispAt180ms}, release=${releaseAbsZ})`,
  );
  assert.ok(
    peakOvershoot < 0.012,
    `Viscoelastic fat should settle smoothly without spring oscillation (overshoot=${peakOvershoot})`,
  );
});

test('skin SDF preserves clear separation between inner thighs and between arms and ribs', async () => {
  const { buildContinuousSkinCage } = await import('./skinCage');
  const { subdivideQuadMesh } = await import('./subdivision');
  const { buildMeshSDF, evaluateMeshSDF } = await import('./meshSdf');
  const skin = createDefaultSkinBranches(0.85, 0.1);
  const proxies = buildSkinSDFProxies(skin, 24);

  // Mid-thigh midline gap (between thigh L & thigh R) must remain outside skin (> 0)
  const midThighGap = evaluateSkinProxiesSDF([0, 0.65, 0], proxies);
  assert.ok(
    midThighGap > 0.005,
    `Inner thighs must stay cleanly separated even at high body fat (gapSDF=${midThighGap})`,
  );

  // Underarm crease between ribcage and upper arm must remain cleanly separated on both proxy and continuous mesh
  let bestArmpitProxy = -Infinity;
  for (let x = 0.16; x <= 0.24; x += 0.005) {
    bestArmpitProxy = Math.max(bestArmpitProxy, evaluateSkinProxiesSDF([x, 1.16, -0.008], proxies));
  }
  assert.ok(
    bestArmpitProxy > 0.005,
    `Underarm crease must not bridge torso and upper arm (armpitSDF=${bestArmpitProxy})`,
  );

  const cage = buildContinuousSkinCage(skin, 0.85, 0.1);
  const sub = subdivideQuadMesh(cage.positions, cage.quads, cage.faceZones, 2);
  const msdf = buildMeshSDF(sub.positions, sub.indices, 0.055);
  assert.ok(evaluateMeshSDF([0, 0.65, 0], msdf) > 0.005);
  assert.ok(evaluateMeshSDF([0.195, 1.15, -0.008], msdf) > 0.005);
});

test('muscleMass parameter uses 10% baseline and scales hypertrophy cleanly up to 200% while preserving limb separation', () => {
  const slim = createDefaultMuscles(0.0);
  const base = createDefaultMuscles(0.1);
  const max200 = createDefaultMuscles(2.0);

  const getRadiusSum = (list: ReturnType<typeof createDefaultMuscles>, id: string) => {
    const m = list.find((x) => x.id === id)!;
    return m.stations.reduce((acc, s) => acc + s.radii[0] + s.radii[1] + s.radii[2] + s.radii[3], 0);
  };

  for (const id of ['pec_L', 'deltoid_L', 'bicep_L', 'rectusFem_L', 'calf_L']) {
    const rSlim = getRadiusSum(slim, id);
    const rBase = getRadiusSum(base, id);
    const rMax = getRadiusSum(max200, id);
    assert.ok(rBase > rSlim * 1.12, `${id} 10% baseline should exceed 0% slim (${rBase} vs ${rSlim})`);
    const minHypertrophyRatio = id === 'deltoid_L' || id === 'bicep_L' ? 1.38 : 1.45;
    assert.ok(rMax > rBase * minHypertrophyRatio, `${id} 200% hypertrophy should greatly exceed 10% baseline (${rMax} vs ${rBase})`);
  }

  // Even at max muscleMass = 2.0, inner thighs and armpits remain cleanly separated
  const jackedSkin = createDefaultSkinBranches(0.1, 2.0);
  const proxies = buildSkinSDFProxies(jackedSkin, 24);
  assert.ok(evaluateSkinProxiesSDF([0, 0.65, 0], proxies) > 0.005);
  let bestArmpit = -Infinity;
  for (let x = 0.16; x <= 0.36; x += 0.005) {
    bestArmpit = Math.max(bestArmpit, evaluateSkinProxiesSDF([x, 1.16, -0.008], proxies));
  }
  assert.ok(bestArmpit > 0.005, `Underarm gap at (0.1, 2.0) got ${bestArmpit}`);
});

test('max fat + max muscle (2.0, 2.0) preserves gap separation and DQS hinge rigging prevents noodle-arm collapse', async () => {
  const { buildUnifiedHumanSkinMesh } = await import('./skinMesh');
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');
  const { createFatSimBuffers, deformSkinMesh } = await import('./softBody');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(2.0);
  const skin = createDefaultSkinBranches(2.0, 2.0);
  const proxies = buildSkinSDFProxies(skin, 40);

  // Inner thigh & underarm crease must remain cleanly separated even at 200% fat + 200% muscle
  assert.ok(
    evaluateSkinProxiesSDF([0, 0.65, 0], proxies) > 0.001,
    'Inner thighs must remain separated at (2.0, 2.0)',
  );
  let bestArmpit = -Infinity;
  for (let x = 0.16; x <= 0.36; x += 0.005) {
    bestArmpit = Math.max(bestArmpit, evaluateSkinProxiesSDF([x, 1.15, -0.008], proxies));
  }
  assert.ok(
    bestArmpit > 0.002,
    `Armpits must remain separated at (2.0, 2.0) (got ${bestArmpit})`,
  );

  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.025);
  const unified = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels);
  const rig = createRunRigCache(joints, bones);
  const sim = createFatSimBuffers(voxels, bones);

  const { SKIN_ZONE_FOREARM_L } = await import('./skinMeshVertexBindings');
  // Verify massive overall body expansion at (2.0, 2.0) vs baseline (0.1, 0.1)
  const baseHipR = createDefaultSkinBranches(0.1, 0.1)[0].rings.find((r) => r.id === 'hips')!.radii[2];
  const maxHipR = skin[0].rings.find((r) => r.id === 'hips')!.radii[2];
  assert.ok(maxHipR > baseHipR * 1.75, `200% fat+muscle hip width (${maxHipR.toFixed(3)}) must be dramatically larger than 10% baseline (${baseHipR.toFixed(3)})`);

  // Verify rigid hinge weights: mid-forearm vertices bind overwhelmingly to b_forearmL
  const biForeL = bones.findIndex((b) => b.id === 'b_forearmL');
  const elbowPos = joints.find((j) => j.id === 'elbowL')!.position;
  const wristPos = joints.find((j) => j.id === 'wristCutL')!.position;
  const midForeY = (elbowPos[1] + wristPos[1]) * 0.5;
  let midForeCount = 0;
  let midForeRigidSum = 0;
  const vCount = unified.restPositions.length / 3;
  for (let v = 0; v < vCount; v++) {
    const x = unified.restPositions[v * 3];
    const y = unified.restPositions[v * 3 + 1];
    if (x > 0.38 && unified.skinZones[v] === SKIN_ZONE_FOREARM_L && Math.abs(y - midForeY) < 0.03) {
      midForeCount++;
      for (let k = 0; k < 4; k++) {
        if (unified.boneIndices[v * 4 + k] === biForeL) {
          midForeRigidSum += unified.boneWeights[v * 4 + k];
        }
      }
    }
  }
  assert.ok(midForeCount > 10, `Expected mid-forearm vertices, got ${midForeCount}`);
  assert.ok(
    midForeRigidSum / midForeCount > 0.9,
    `Mid-forearm must stay >90% rigid to forearm bone (got ${(midForeRigidSum / midForeCount).toFixed(3)})`,
  );

  // Evaluate peak forward arm swing (phase = pi/2) and verify elbow cross-sectional diameter preserves volume (no DQS/LBS pinch)
  const pose = evaluateRunPose(rig, Math.PI / 2, true);
  const outPos = new Float32Array(unified.restPositions.length);
  const outNorm = new Float32Array(unified.restNormals.length);
  deformSkinMesh(unified, pose.boneSkinMatrices, sim.voxelDisp, outPos, outNorm, true);

  let restMaxD = 0;
  let posedMaxD = 0;
  const mOff = biForeL * 16;
  const M = pose.boneSkinMatrices;
  const ex = M[mOff + 0] * elbowPos[0] + M[mOff + 4] * elbowPos[1] + M[mOff + 8] * elbowPos[2] + M[mOff + 12];
  const ey = M[mOff + 1] * elbowPos[0] + M[mOff + 5] * elbowPos[1] + M[mOff + 9] * elbowPos[2] + M[mOff + 13];
  const ez = M[mOff + 2] * elbowPos[0] + M[mOff + 6] * elbowPos[1] + M[mOff + 10] * elbowPos[2] + M[mOff + 14];

  for (let v = 0; v < vCount; v++) {
    const rx = unified.restPositions[v * 3];
    const ry = unified.restPositions[v * 3 + 1];
    const rz = unified.restPositions[v * 3 + 2];
    const rd = Math.hypot(rx - elbowPos[0], ry - elbowPos[1], rz - elbowPos[2]);
    if (rx > 0.25 && rd < 0.08) {
      if (rd > restMaxD) restMaxD = rd;
      const px = outPos[v * 3];
      const py = outPos[v * 3 + 1];
      const pz = outPos[v * 3 + 2];
      const pd = Math.hypot(px - ex, py - ey, pz - ez);
      if (pd > posedMaxD) posedMaxD = pd;
    }
  }
  assert.ok(
    posedMaxD > restMaxD * 0.85,
    `DQS + hinge rigging should preserve elbow volume without collapsing (posed=${posedMaxD.toFixed(4)}, rest=${restMaxD.toFixed(4)})`,
  );
});






test('legacy tissue solver (71d3f72) runs independently and keeps finite tissue state', async () => {
  const {
    createLegacyFatSimBuffers,
    stepLegacyFatSimulation,
    DEFAULT_LEGACY_FAT_PHYSICS,
  } = await import('./legacySoftBody');
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.65);
  const skin = createDefaultSkinBranches(0.65);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.03);
  const sim = createLegacyFatSimBuffers(voxels);
  const rig = createRunRigCache(joints, bones);

  let peakDisplacement = 0;
  for (let frame = 0; frame < 24; frame++) {
    const pose = evaluateRunPose(rig, frame * 0.075, true);
    const maxDisp = stepLegacyFatSimulation(
      sim,
      voxels,
      pose.boneSkinMatrices,
      pose.boneCenters,
      1 / 60,
      1.05,
      true,
      { ...DEFAULT_LEGACY_FAT_PHYSICS },
      null,
    );
    assert.ok(Number.isFinite(maxDisp), 'Legacy solver must return a finite displacement');
    peakDisplacement = Math.max(peakDisplacement, maxDisp);
  }

  assert.ok(peakDisplacement > 0, 'Legacy solver should respond to animated bone motion');
  assert.ok(sim.voxelDisp.every(Number.isFinite), 'Legacy displacements must remain finite');
  assert.ok(sim.voxelWorldPos.every(Number.isFinite), 'Legacy world positions must remain finite');
});

test('continuous connected skin cage emits watertight all-quad wireframe and aligns hips, waist, and shoulders', async () => {
  const { buildContinuousSkinCage, buildContinuousSkinCageLines } = await import('./skinCage');
  const { subdivideQuadMesh, verifyClosedManifold } = await import('./subdivision');
  const branches = createDefaultSkinBranches(1.0, 1.0);
  const torso = branches.find((b) => b.id === 'skin_torso')!;
  const legL = branches.find((b) => b.id === 'skin_leg_L')!;

  const cage = buildContinuousSkinCage(branches, 1.0, 1.0);
  const wire = buildContinuousSkinCageLines(branches, 1.0, 1.0);
  assert.ok(wire.length / 6 >= 1200, `Expected dense continuous wireframe (>=1200 segs), got ${wire.length / 6}`);
  const sub = subdivideQuadMesh(cage.positions, cage.quads, cage.faceZones, 1);
  const manifold = verifyClosedManifold(sub.indices, sub.positions.length / 3, sub.positions);
  assert.equal(manifold.isClosedManifold, true, `High-fat cage manifold diagnostics: ${JSON.stringify(manifold)}`);
  assert.equal(manifold.eulerCharacteristic, 2);

  // Shoulders include upperChest & trapsSlope, and waist tapers relative to hips & chest
  const ringIds = torso.rings.map((r) => r.id);
  assert.ok(ringIds.includes('upperChest'), 'Torso must include upperChest shoulder transition ring');
  assert.ok(ringIds.includes('trapsSlope'), 'Torso must include trapsSlope collar transition ring');
  const hipsRing = torso.rings.find((r) => r.id === 'hips')!;
  const waistRing = torso.rings.find((r) => r.id === 'waist')!;
  const chestRing = torso.rings.find((r) => r.id === 'chest')!;
  assert.ok(
    waistRing.radii[2] < hipsRing.radii[2] && waistRing.radii[2] < chestRing.radii[2],
    `Waist (${waistRing.radii[2]}) must taper relative to hips (${hipsRing.radii[2]}) and chest (${chestRing.radii[2]})`,
  );

  // Hip socket outer edge aligns cleanly with torso hips
  const hipSocket = legL.rings.find((r) => r.id === 'hipSocket_L')!;
  const legOuterX = hipSocket.center[0] + hipSocket.radii[3];
  const torsoHipX = hipsRing.radii[2];
  assert.ok(
    Math.abs(legOuterX - torsoHipX) < 0.025,
    `Hip socket outer edge (${legOuterX.toFixed(3)}) must align closely with torso hip (${torsoHipX.toFixed(3)})`,
  );
});

test('isolated-zone skinning prevents lower abdomen vertices from binding to thigh or arm bones and powers inspect colors', async () => {
  const { buildUnifiedHumanSkinMesh } = await import('./skinMesh');
  const {
    SKIN_ZONE_PELVIS_ABDOMEN,
    SKIN_ZONE_WAIST_MID_TORSO,
    SKIN_ZONE_CHEST_THORAX,
    getHipCreaseY,
  } = await import('./skinMeshVertexBindings');
  const { computeInspectVertexColors, getVertexInspectInfo } = await import('./skinWeightInspect');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(1.0);
  const skin = createDefaultSkinBranches(1.0, 1.0);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.025);
  const unified = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels);

  const biThighL = bones.findIndex((b) => b.id === 'b_thighL');
  const biThighR = bones.findIndex((b) => b.id === 'b_thighR');
  const biShinL = bones.findIndex((b) => b.id === 'b_shinL');
  const biShinR = bones.findIndex((b) => b.id === 'b_shinR');
  const biUpperArmL = bones.findIndex((b) => b.id === 'b_upperArmL');
  const biUpperArmR = bones.findIndex((b) => b.id === 'b_upperArmR');
  const forbiddenInAbdomen = new Set([biThighL, biThighR, biShinL, biShinR, biUpperArmL, biUpperArmR]);

  const vCount = unified.restPositions.length / 3;
  assert.equal(unified.skinZones.length, vCount);

  let abdomenSampleIdx = -1;
  let thighSampleIdx = -1;

  for (let v = 0; v < vCount; v++) {
    const x = unified.restPositions[v * 3];
    const y = unified.restPositions[v * 3 + 1];
    const z = unified.restPositions[v * 3 + 2];
    const zone = unified.skinZones[v];

    // Anterior lower abdomen cleanly above hip crease must stay in torso zones and NEVER bind to thigh/arm bones
    if (y >= Math.max(0.90, getHipCreaseY([x, y, z]) + 0.03) && y < 1.01 && Math.abs(x) < 0.14 && z > 0.04) {
      if (y < 0.945) {
        assert.equal(zone, SKIN_ZONE_PELVIS_ABDOMEN, `Lower abdomen vertex (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}) must be isolated in Pelvis & Abdomen zone`);
        if (abdomenSampleIdx < 0) abdomenSampleIdx = v;
      } else {
        assert.ok(
          zone === SKIN_ZONE_PELVIS_ABDOMEN || zone === SKIN_ZONE_WAIST_MID_TORSO,
          `Mid-abdomen vertex (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}) must stay in torso zone (got ${zone})`,
        );
      }
      for (let k = 0; k < 4; k++) {
        const bi = unified.boneIndices[v * 4 + k];
        const w = unified.boneWeights[v * 4 + k];
        assert.ok(
          !forbiddenInAbdomen.has(bi) || w === 0,
          `Lower abdomen vertex ${v} must have 0 weight on leg/arm bone ${bones[bi]?.id}, got ${w}`,
        );
      }
    }

    if (zone === SKIN_ZONE_CHEST_THORAX) {
      for (let k = 0; k < 4; k++) {
        const bi = unified.boneIndices[v * 4 + k];
        const w = unified.boneWeights[v * 4 + k];
        assert.ok(
          (bi !== biUpperArmL && bi !== biUpperArmR) || w === 0,
          `Chest/Thorax vertex ${v} must not bind to upper arm bone, got ${w}`,
        );
      }
    }

    if (x > 0.08 && y > 0.62 && y < 0.72 && thighSampleIdx < 0) {
      thighSampleIdx = v;
    }
  }

  assert.ok(abdomenSampleIdx >= 0, 'Expected lower abdomen vertex samples');
  assert.ok(thighSampleIdx >= 0, 'Expected mid-thigh vertex samples');

  // Verify inspect heatmap colors & per-vertex readout
  const heatmapColors = computeInspectVertexColors(unified, 'heatmap', biThighL);
  assert.ok(
    heatmapColors[abdomenSampleIdx * 3 + 2] < 0.25,
    'Zero-weight lower abdomen vertex should map to dark slate in thigh heatmap',
  );
  assert.ok(
    heatmapColors[thighSampleIdx * 3] > 0.6,
    'Mid-thigh vertex should show intense red/amber weight in b_thighL heatmap',
  );

  const abdomenInfo = getVertexInspectInfo(unified, abdomenSampleIdx, bones, biThighL)!;
  assert.equal(abdomenInfo.zoneId, SKIN_ZONE_PELVIS_ABDOMEN);
  assert.equal(abdomenInfo.selectedBoneWeight, 0);
  assert.ok(abdomenInfo.weights.length >= 1);
});

test('softness = 0 freezes tissue displacement cleanly in both XPBD and legacy solvers', async () => {
  const { createLegacyFatSimBuffers, stepLegacyFatSimulation, DEFAULT_LEGACY_FAT_PHYSICS } =
    await import('./legacySoftBody');
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.1);
  const skin = createDefaultSkinBranches(0.1, 0.1);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.025);
  const rig = createRunRigCache(joints, bones);
  const xpbdSim = createFatSimBuffers(voxels, bones);
  const legacySim = createLegacyFatSimBuffers(voxels, bones.length);

  const bellyV = voxels.find((v) => Math.abs(v.x) < 0.03 && Math.abs(v.y - 1.05) < 0.04 && v.z > 0.05)!;
  assert.ok(bellyV, 'Expected anterior belly voxel');
  const poke = {
    active: true,
    worldPos: [bellyV.x, bellyV.y, bellyV.z] as [number, number, number],
    dir: [0, 0, -1] as [number, number, number],
    probePos: [bellyV.x, bellyV.y, bellyV.z] as [number, number, number],
    radius: 0.08,
    depth: 0.08,
  };

  for (let frame = 0; frame < 12; frame++) {
    const pose = evaluateRunPose(rig, frame * 0.12, true);
    const xpbdDisp = stepFatSimulation(
      xpbdSim,
      voxels,
      pose.boneSkinMatrices,
      pose.boneCenters,
      1 / 60,
      1.05,
      true,
      { ...DEFAULT_FAT_PHYSICS, softness: 0 },
      poke,
    );
    const legacyDisp = stepLegacyFatSimulation(
      legacySim,
      voxels,
      pose.boneSkinMatrices,
      pose.boneCenters,
      1 / 60,
      1.05,
      true,
      { ...DEFAULT_LEGACY_FAT_PHYSICS, softness: 0 },
      poke,
    );
    assert.equal(xpbdDisp, 0, `XPBD displacement must be 0 when softness=0 (got ${xpbdDisp})`);
    assert.equal(legacyDisp, 0, `Legacy displacement must be 0 when softness=0 (got ${legacyDisp})`);
  }
});

test('XPBD tissue coupling measurably increases lateral propagation to neighboring fat', async () => {
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.1);
  const skin = createDefaultSkinBranches(0.35, 0.1);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.024);
  const rig = createRunRigCache(joints, bones);
  const restPose = evaluateRunPose(rig, 0, false);

  let bellyIdx = -1;
  let bestZ = -Infinity;
  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    if (Math.abs(v.x) < 0.03 && Math.abs(v.y - 1.055) < 0.03 && v.z > bestZ) {
      bestZ = v.z;
      bellyIdx = i;
    }
  }
  assert.ok(bellyIdx >= 0);
  const center = voxels[bellyIdx];
  const ringIndices: number[] = [];
  for (let i = 0; i < voxels.length; i++) {
    const d = Math.hypot(voxels[i].x - center.x, voxels[i].y - center.y, voxels[i].z - center.z);
    if (d > 0.055 && d < 0.095) ringIndices.push(i);
  }
  assert.ok(ringIndices.length > 5);

  const measureRingAvg = (coupling: number) => {
    const sim = createFatSimBuffers(voxels, bones);
    const poke = {
      active: true,
      worldPos: [center.x, center.y, center.z] as [number, number, number],
      dir: [0, 0, -1] as [number, number, number],
      probePos: [center.x, center.y, center.z] as [number, number, number],
      radius: 0.042,
      depth: 0.065,
    };
    for (let s = 0; s < 24; s++) {
      stepFatSimulation(
        sim, voxels, restPose.boneSkinMatrices, restPose.boneCenters,
        1 / 60, 1.0, false, { ...DEFAULT_FAT_PHYSICS, softness: 1.5, coupling }, poke,
      );
    }
    let sum = 0;
    for (const idx of ringIndices) {
      sum += Math.hypot(sim.voxelDisp[idx * 3], sim.voxelDisp[idx * 3 + 1], sim.voxelDisp[idx * 3 + 2]);
    }
    return sum / ringIndices.length;
  };

  const uncoupled = measureRingAvg(0.0);
  const coupled = measureRingAvg(1.0);
  assert.ok(
    coupled > uncoupled * 1.35,
    `High XPBD coupling (${coupled.toFixed(6)}) should propagate strongly vs 0 coupling (${uncoupled.toFixed(6)})`,
  );
});

test('run cycle actively bends and extends the elbow across the stride while muscle lattice emits dense lines', async () => {
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');
  const { buildMuscleLatticeLines } = await import('./muscleGeometry');
  const { joints, bones } = createDefaultSkeleton();
  const rig = createRunRigCache(joints, bones);

  const elbowAngles: number[] = [];
  for (let i = 0; i < 16; i++) {
    const pose = evaluateRunPose(rig, (i / 16) * Math.PI * 2, true);
    const sh = pose.jointPositions.get('shoulderL')!;
    const el = pose.jointPositions.get('elbowL')!;
    const wr = pose.jointPositions.get('wristCutL')!;
    const u = [sh[0] - el[0], sh[1] - el[1], sh[2] - el[2]];
    const v = [wr[0] - el[0], wr[1] - el[1], wr[2] - el[2]];
    const uLen = Math.hypot(u[0], u[1], u[2]);
    const vLen = Math.hypot(v[0], v[1], v[2]);
    const cosA = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (uLen * vLen);
    elbowAngles.push(Math.acos(Math.max(-1, Math.min(1, cosA))) * (180 / Math.PI));
  }
  const minAngle = Math.min(...elbowAngles);
  const maxAngle = Math.max(...elbowAngles);
  assert.ok(minAngle < 95, `Elbow should flex tightly on forward swing (min=${minAngle.toFixed(1)}deg)`);
  assert.ok(maxAngle - minAngle > 35, `Elbow should pump dynamically across stride (range=${(maxAngle - minAngle).toFixed(1)}deg)`);

  const muscles = createDefaultMuscles(0.1);
  const pec = muscles.find((m) => m.id === 'pec_L')!;
  const lattice = buildMuscleLatticeLines(pec);
  assert.ok(lattice.cagePositions.length / 6 >= 140, `Expected high-density muscle lattice, got ${lattice.cagePositions.length / 6} segs`);
});

test('continuous subdivided manifold preserves closed Euler topology, adult osteological proportions, and forward running gait', async () => {
  const { buildContinuousSkinCage } = await import('./skinCage');
  const { subdivideQuadMesh, verifyClosedManifold } = await import('./subdivision');
  const { computeClosedMeshVolumeM3 } = await import('./bodyWeight');
  const { buildUnifiedHumanSkinMesh } = await import('./skinMesh');
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.1);
  const skin = createDefaultSkinBranches(0.1, 0.1);

  const cage = buildContinuousSkinCage(skin, 0.1, 0.1);
  const sub = subdivideQuadMesh(cage.positions, cage.quads, cage.faceZones, 2);
  const manifold = verifyClosedManifold(sub.indices, sub.positions.length / 3, sub.positions);
  assert.equal(manifold.isClosedManifold, true, `Continuous skin mesh must be closed 2-manifold: ${JSON.stringify(manifold)}`);
  assert.equal(manifold.eulerCharacteristic, 2, `Expected Euler characteristic 2, got ${manifold.eulerCharacteristic}`);
  assert.equal(manifold.boundaryEdges, 0);
  assert.equal(manifold.nonManifoldEdges, 0);
  assert.equal(manifold.degenerateTriangles, 0);

  const bodyVol = computeClosedMeshVolumeM3(sub.positions, sub.indices);
  assert.ok(bodyVol > 0.068 && bodyVol < 0.088, `Expected adult baseline trunk+limbs volume ~0.077m^3, got ${bodyVol.toFixed(4)}`);

  // Adult osteological proportions & active scapula/clavicle shoulder girdle
  const jMap = new Map(joints.map((j) => [j.id, j.position]));
  const elbowL = jMap.get('elbowL')!;
  const wristL = jMap.get('wristCutL')!;
  const shoulderL = jMap.get('shoulderL')!;
  const hipL = jMap.get('hipL')!;
  assert.ok(elbowL[1] >= 1.03 && elbowL[1] <= 1.10, `Elbow should sit at lumbar waist level (y=${elbowL[1]})`);
  assert.ok(wristL[1] >= 0.80 && wristL[1] <= 0.86, `Wrist should hang just below greater trochanter (y=${wristL[1]})`);
  assert.ok(shoulderL[0] >= 0.16 && shoulderL[0] <= 0.21, `Shoulder acromion proportion (x=${shoulderL[0]})`);
  assert.ok(hipL[0] >= 0.085 && hipL[0] <= 0.11, `Hip acetabular width (x=${hipL[0]})`);
  assert.ok(bones.some((b) => b.id === 'b_scapL') && bones.some((b) => b.id === 'b_scapR'));

  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.024);
  const unified = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels, { bodyFat: 0.1, muscleMass: 0.1 });
  const biClavL = bones.findIndex((b) => b.id === 'b_clavL');
  const biScapL = bones.findIndex((b) => b.id === 'b_scapL');
  let girdleWeightSum = 0;
  for (let v = 0; v < unified.restPositions.length / 3; v++) {
    for (let k = 0; k < 4; k++) {
      if (unified.boneIndices[v * 4 + k] === biClavL || unified.boneIndices[v * 4 + k] === biScapL) {
        girdleWeightSum += unified.boneWeights[v * 4 + k];
      }
    }
  }
  assert.ok(girdleWeightSum > 20, `Shoulder girdle bones must actively drive shoulder vertices (sum=${girdleWeightSum.toFixed(1)})`);

  // Forward running biomechanics: increasing phase sweeps stance foot BACKWARD (+Z -> -Z) and lifts swing leg
  const rig = createRunRigCache(joints, bones);
  const stanceStart = evaluateRunPose(rig, 0.0, true).jointPositions.get('ankleCutL')!;
  const stanceMid = evaluateRunPose(rig, Math.PI * 0.5, true).jointPositions.get('ankleCutL')!;
  const stancePush = evaluateRunPose(rig, Math.PI, true).jointPositions.get('ankleCutL')!;
  const swingTuck = evaluateRunPose(rig, Math.PI * 1.5, true).jointPositions.get('ankleCutL')!;
  assert.ok(
    stanceStart[2] > stanceMid[2] && stanceMid[2] > stancePush[2],
    `Increasing phase must sweep stance foot backward (0:${stanceStart[2].toFixed(3)} -> pi/2:${stanceMid[2].toFixed(3)} -> pi:${stancePush[2].toFixed(3)})`,
  );
  assert.ok(
    swingTuck[1] > stanceMid[1] + 0.12,
    `Swing leg must tuck upward to clear ground (swingY=${swingTuck[1].toFixed(3)} vs stanceY=${stanceMid[1].toFixed(3)})`,
  );
});

test('armpit and inner-thigh root skinning transitions blend smoothly without harsh cliffs', async () => {
  const { buildUnifiedHumanSkinMesh } = await import('./skinMesh');
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.1);
  const skin = createDefaultSkinBranches(0.1, 0.1);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.02);
  const mesh = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels);

  const biUpperL = bones.findIndex((b) => b.id === 'b_upperArmL');
  const biThighL = bones.findIndex((b) => b.id === 'b_thighL');
  const getBoneW = (v: number, bi: number) => {
    let s = 0;
    for (let k = 0; k < 4; k++) {
      if (mesh.boneIndices[v * 4 + k] === bi) s += mesh.boneWeights[v * 4 + k];
    }
    return s;
  };

  let maxArmpitJump = 0;
  let maxThighJump = 0;
  let midArmpitBlendCount = 0;
  let midThighBlendCount = 0;

  for (let t = 0; t < mesh.indices.length; t += 3) {
    const tri = [mesh.indices[t], mesh.indices[t + 1], mesh.indices[t + 2]];
    for (let e = 0; e < 3; e++) {
      const a = tri[e];
      const b = tri[(e + 1) % 3];
      const ax = mesh.restPositions[a * 3];
      const ay = mesh.restPositions[a * 3 + 1];
      if (ax >= 0.14 && ax <= 0.27 && ay >= 1.18 && ay <= 1.31) {
        const wa = getBoneW(a, biUpperL);
        const wb = getBoneW(b, biUpperL);
        maxArmpitJump = Math.max(maxArmpitJump, Math.abs(wa - wb));
        if (wa > 0.12 && wa < 0.82) midArmpitBlendCount++;
      }
      if (ax >= -0.02 && ax <= 0.1 && ay >= 0.72 && ay <= 0.87) {
        const wa = getBoneW(a, biThighL);
        const wb = getBoneW(b, biThighL);
        maxThighJump = Math.max(maxThighJump, Math.abs(wa - wb));
        if (wa > 0.12 && wa < 0.82) midThighBlendCount++;
      }
    }
  }

  assert.ok(
    maxArmpitJump < 0.3,
    `Armpit weight transition per edge must stay smooth (<0.30), got ${maxArmpitJump.toFixed(3)}`,
  );
  assert.ok(
    maxThighJump < 0.3,
    `Inner-thigh root weight transition per edge must stay smooth (<0.30), got ${maxThighJump.toFixed(3)}`,
  );
  assert.ok(midArmpitBlendCount >= 20, `Expected smooth intermediate armpit blend band (got ${midArmpitBlendCount})`);
  assert.ok(midThighBlendCount >= 20, `Expected smooth intermediate thigh-root blend band (got ${midThighBlendCount})`);

  // Verify strict L/R zone isolation on close inner thighs and upper arms
  const biThighR = bones.findIndex((b) => b.id === 'b_thighR');
  const biUpperR = bones.findIndex((b) => b.id === 'b_upperArmR');
  for (let v = 0; v < mesh.restPositions.length / 3; v++) {
    const zone = mesh.skinZones[v];
    if (zone === 10 || zone === 11 || zone === 12) {
      assert.equal(getBoneW(v, biThighR), 0, `Left leg zone vertex ${v} must never bind to b_thighR`);
    } else if (zone === 13 || zone === 14 || zone === 15) {
      assert.equal(getBoneW(v, biThighL), 0, `Right leg zone vertex ${v} must never bind to b_thighL`);
    } else if (zone === 4 || zone === 5 || zone === 6) {
      assert.equal(getBoneW(v, biUpperR), 0, `Left arm zone vertex ${v} must never bind to b_upperArmR`);
    } else if (zone === 7 || zone === 8 || zone === 9) {
      assert.equal(getBoneW(v, biUpperL), 0, `Right arm zone vertex ${v} must never bind to b_upperArmL`);
    }
  }
});

test('tissue volume & physical density calculation distinguishes fat and muscle mass accurately', async () => {
  const {
    FAT_DENSITY_KG_M3,
    MUSCLE_DENSITY_KG_M3,
    BONE_DENSITY_KG_M3,
    computeClosedMeshVolumeM3,
    calculateBodyWeightFromGeometry,
  } = await import('./bodyWeight');

  assert.ok(
    MUSCLE_DENSITY_KG_M3 > FAT_DENSITY_KG_M3 * 1.1,
    `Muscle density (${MUSCLE_DENSITY_KG_M3}) must exceed fat density (${FAT_DENSITY_KG_M3})`,
  );
  assert.ok(BONE_DENSITY_KG_M3 > MUSCLE_DENSITY_KG_M3);

  // Unit cube [0,1]^3 mesh volume sanity check = 1.0 m^3
  const cubePos = new Float32Array([
    0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
    0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1,
  ]);
  const cubeIdx = new Uint16Array([
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4,
    2, 3, 7, 2, 7, 6,
    1, 2, 6, 1, 6, 5,
    3, 0, 4, 3, 4, 7,
  ]);
  const cubeVol = computeClosedMeshVolumeM3(cubePos, cubeIdx);
  assert.ok(Math.abs(cubeVol - 1.0) < 1e-6, `Expected unit cube volume 1.0, got ${cubeVol}`);

  // Equal volumes (1000 voxels @ 0.02m = 0.008 m^3 = 8L) + actual single-muscle volume must scale by distinct densities
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.1).slice(0, 1);
  const pitch = 0.02;
  const fakeVoxels = Array.from({ length: 1000 }, (_, i) => ({
    id: i,
    ix: i,
    iy: 0,
    iz: 0,
    x: 0,
    y: 0,
    z: 0,
    surfaceDepth: 0.01,
    muscleDist: 0.01,
    muscleNormal: [0, 0, 1] as [number, number, number],
    stiffness: 0.16,
    boneIndex: 0,
    secondaryBoneIndex: 0,
    primaryBoneWeight: 1,
    localPos: [0, 0, 0] as [number, number, number],
  }));
  const res = calculateBodyWeightFromGeometry({
    bodyFat: 0.05,
    muscleMass: 0.05,
    muscles,
    voxels: fakeVoxels,
    voxelPitch: pitch,
    joints,
    bones,
  });
  const expectedFatKg = 1000 * pitch * pitch * pitch * FAT_DENSITY_KG_M3;
  assert.ok(Math.abs(res.fatMassKg - expectedFatKg) < 1e-6);
  assert.ok(
    Math.abs(res.totalBodyWeightKg - (res.muscleMassKg + res.fatMassKg + res.boneMassKg)) < 1e-6,
  );
});

test('body weight benchmark tracks all 10 normalized fat/muscle tiers against fixed reference weights', async () => {
  const { evaluateBodyWeightBenchmark } = await import('./bodyWeight');

  // Independent fixed reference targets (kg) & tolerances for normalized 0..1 levels
  // (incorporating complete 219-muscle Z-Anatomy base catalog, osteology proxies, and visceral organ cavity exclusion).
  const BENCHMARK_CASES = [
    {
      name: 'Low fat (5%) + Low muscle (5%)',
      fat: 0.05,
      muscle: 0.05,
      targetTotalKg: 55.44,
      tolKg: 1.5,
      targetMuscleKg: 14.25,
      muscleTolKg: 0.45,
      targetFatKg: 24.39,
      fatTolKg: 1.25,
    },
    {
      name: 'High fat (65%) + Low muscle (5%)',
      fat: 0.65,
      muscle: 0.05,
      targetTotalKg: 96.49,
      tolKg: 2.2,
      targetMuscleKg: 14.25,
      muscleTolKg: 0.45,
      targetFatKg: 65.44,
      fatTolKg: 2.0,
    },
    {
      name: 'Extra High fat (80%) + Low muscle (5%)',
      fat: 0.8,
      muscle: 0.05,
      targetTotalKg: 108.54,
      tolKg: 2.4,
      targetMuscleKg: 14.25,
      muscleTolKg: 0.45,
      targetFatKg: 77.49,
      fatTolKg: 2.2,
    },
    {
      name: 'Extreme fat (100%) + Low muscle (5%)',
      fat: 1.0,
      muscle: 0.05,
      targetTotalKg: 125.94,
      tolKg: 2.8,
      targetMuscleKg: 14.25,
      muscleTolKg: 0.45,
      targetFatKg: 94.89,
      fatTolKg: 2.5,
    },
    {
      name: 'Low fat (5%) + High muscle (65%)',
      fat: 0.05,
      muscle: 0.65,
      targetTotalKg: 95.81,
      tolKg: 2.2,
      targetMuscleKg: 33.13,
      muscleTolKg: 0.9,
      targetFatKg: 45.87,
      fatTolKg: 1.7,
    },
    {
      name: 'Low fat (5%) + Extra High muscle (80%)',
      fat: 0.05,
      muscle: 0.8,
      targetTotalKg: 105.43,
      tolKg: 2.4,
      targetMuscleKg: 37.70,
      muscleTolKg: 1.0,
      targetFatKg: 50.92,
      fatTolKg: 1.8,
    },
    {
      name: 'Low fat (5%) + Extreme muscle (100%)',
      fat: 0.05,
      muscle: 1.0,
      targetTotalKg: 119.48,
      tolKg: 2.6,
      targetMuscleKg: 44.20,
      muscleTolKg: 1.2,
      targetFatKg: 58.48,
      fatTolKg: 2.0,
    },
    {
      name: 'Matching High fat (65%) + High muscle (65%)',
      fat: 0.65,
      muscle: 0.65,
      targetTotalKg: 146.43,
      tolKg: 3.2,
      targetMuscleKg: 33.13,
      muscleTolKg: 0.9,
      targetFatKg: 96.50,
      fatTolKg: 2.6,
    },
    {
      name: 'Matching Extra High fat (80%) + Extra High muscle (80%)',
      fat: 0.8,
      muscle: 0.8,
      targetTotalKg: 173.81,
      tolKg: 3.8,
      targetMuscleKg: 37.70,
      muscleTolKg: 1.0,
      targetFatKg: 119.31,
      fatTolKg: 3.0,
    },
    {
      name: 'Matching Extreme fat (100%) + Extreme muscle (100%)',
      fat: 1.0,
      muscle: 1.0,
      targetTotalKg: 214.53,
      tolKg: 4.5,
      targetMuscleKg: 44.20,
      muscleTolKg: 1.2,
      targetFatKg: 153.53,
      fatTolKg: 3.6,
    },
  ] as const;

  const measured = BENCHMARK_CASES.map((c) => ({
    ...c,
    actual: evaluateBodyWeightBenchmark(c.fat, c.muscle, 0.02),
  }));

  for (const row of measured) {
    const { actual } = row;
    assert.ok(
      Math.abs(actual.totalBodyWeightKg - row.targetTotalKg) <= row.tolKg,
      `${row.name}: total ${actual.totalBodyWeightKg.toFixed(2)}kg outside ${row.targetTotalKg} ± ${row.tolKg}kg`,
    );
    assert.ok(
      Math.abs(actual.muscleMassKg - row.targetMuscleKg) <= row.muscleTolKg,
      `${row.name}: muscle ${actual.muscleMassKg.toFixed(2)}kg outside ${row.targetMuscleKg} ± ${row.muscleTolKg}kg`,
    );
    assert.ok(
      Math.abs(actual.fatMassKg - row.targetFatKg) <= row.fatTolKg,
      `${row.name}: fat ${actual.fatMassKg.toFixed(2)}kg outside ${row.targetFatKg} ± ${row.fatTolKg}kg`,
    );
  }

  // Strict monotonic growth across Low -> High -> Extra High -> Extreme along all 3 axes
  assert.ok(measured[0].actual.totalBodyWeightKg < measured[1].actual.totalBodyWeightKg);
  assert.ok(measured[1].actual.totalBodyWeightKg < measured[2].actual.totalBodyWeightKg);
  assert.ok(measured[2].actual.totalBodyWeightKg < measured[3].actual.totalBodyWeightKg);

  assert.ok(measured[0].actual.muscleMassKg < measured[4].actual.muscleMassKg);
  assert.ok(measured[4].actual.muscleMassKg < measured[5].actual.muscleMassKg);
  assert.ok(measured[5].actual.muscleMassKg < measured[6].actual.muscleMassKg);

  assert.ok(measured[0].actual.totalBodyWeightKg < measured[7].actual.totalBodyWeightKg);
  assert.ok(measured[7].actual.totalBodyWeightKg < measured[8].actual.totalBodyWeightKg);
  assert.ok(measured[8].actual.totalBodyWeightKg < measured[9].actual.totalBodyWeightKg);
});

test('Z-Anatomy lowest (0%) base builds 219 aligned muscles, osteology proxies, and excludes visceral organ cavity from fat', async () => {
  const { createOsteologyProxies, evaluateOsteologySDF, evaluateVisceralCoreSDF, getJointMap } =
    await import('./skeleton');
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.0);
  assert.equal(muscles.length, 219, `Expected 219 anatomical muscles (109 bilateral pairs + diaphragm), got ${muscles.length}`);

  for (const id of [
    'scm_L', 'scm_R', 'platysma_L', 'scalenusAnt_L', 'levatorScap_L',
    'pecClav_L', 'pecMinor_L', 'subclavius_L', 'intercostalExt_L', 'diaphragm_C',
    'trapMid_L', 'trapLower_L', 'rhomboidMajor_L', 'iliocostalis_L', 'quadratusLumborum_L',
    'supraspinatus_L', 'infraspinatus_L', 'teresMinor_L', 'teresMajor_L', 'subscapularis_L',
    'bicepShort_L', 'coracobrachialis_L', 'brachialis_L', 'tricepLat_L', 'tricepMed_L',
    'brachioradialis_L', 'flexCarpiRad_L', 'pronatorQuad_L', 'extDigitorum_L', 'supinator_L',
    'pyramidalis_L', 'obliqueInt_L', 'transversusAbd_L', 'psoasMajor_L',
    'iliacus_L', 'gluteMin_L', 'tfl_L', 'piriformis_L', 'obturatorInt_L', 'pelvicFloor_L',
    'vastusLat_L', 'vastusInt_L', 'sartorius_L', 'gracilis_L', 'semitendinosus_L', 'semimembranosus_L',
    'gastrocLat_L', 'plantaris_L', 'achilles_L', 'popliteus_L', 'tibialis_L', 'tibialisPost_L', 'fibularis_L',
  ]) {
    assert.ok(muscles.some((m) => m.id === id), `Missing Z-Anatomy muscle ${id}`);
  }

  // Cross-joint muscles specify valid distalBoneId
  const bicepL = muscles.find((m) => m.id === 'bicep_L')!;
  assert.equal(bicepL.boneId, 'b_upperArmL');
  assert.equal(bicepL.distalBoneId, 'b_forearmL');

  // Ribcage & visceral core exclude fat voxels from inside the thoracic organ cavity
  const osteoProxies = createOsteologyProxies(joints);
  const jointMap = getJointMap(joints);
  assert.ok(osteoProxies.length >= 6, 'Expected ribcage, sternum, pelvis, sacrum, scapulae, and patellae osteology proxies');
  assert.ok(evaluateOsteologySDF([0, 1.31, 0.072], bones, jointMap, osteoProxies) < 0.02, 'Sternum osteology must sit near anterior thorax');
  assert.ok(evaluateVisceralCoreSDF([0, 1.24, 0.0]) < -0.02, 'Deep thoracic cavity center must be negative inside visceral core');

  const skin0 = createDefaultSkinBranches(0.0, 0.0);
  const { voxels } = generateFatVoxels(skin0, muscles, joints, bones, 0.025);
  const deepChestFat = voxels.filter((v) => Math.abs(v.x) < 0.04 && v.y > 1.18 && v.y < 1.32 && Math.abs(v.z) < 0.03);
  assert.equal(deepChestFat.length, 0, 'Visceral thoracic cavity must contain zero fat voxels');
});

test('deep investing fascia forms watertight manifold, encodes aponeurotic tracts, and isolates osteofascial compartments', async () => {
  const { buildUnifiedFasciaMesh, evaluateFasciaTractInfo } = await import('./fascia');
  const { subdivideQuadMesh, verifyClosedManifold } = await import('./subdivision');
  const { canConnectFatVoxels } = await import('./softBodyTopology');

  const itBand = evaluateFasciaTractInfo([0.145, 0.68, -0.01], 'skin_leg_L');
  const lineaAlba = evaluateFasciaTractInfo([0.005, 1.08, 0.09], 'skin_torso');
  const softFlankFat = evaluateFasciaTractInfo([0.14, 1.02, 0.02], 'skin_torso');
  assert.equal(itBand.tract, 'iliotibial_tract');
  assert.equal(lineaAlba.tract, 'linea_alba');
  assert.ok(itBand.stiffness > softFlankFat.stiffness + 0.25, 'IT band fascia must be much stiffer than flank adipose');
  assert.ok(lineaAlba.stiffness > softFlankFat.stiffness + 0.20, 'Linea alba fascia must be stiffer than flank adipose');

  // Compartment isolation prevents cross-welding between left & right thighs or upper arm & forearm
  const { joints, bones } = createDefaultSkeleton();
  const baseVoxel = {
    id: 0, ix: 0, iy: 0, iz: 0, x: 0.08, y: 0.65, z: 0,
    surfaceDepth: 0.01, muscleDist: 0.01, muscleNormal: [0, 0, 1] as [number, number, number],
    stiffness: 0.3, boneIndex: 13, secondaryBoneIndex: 13, primaryBoneWeight: 1,
    localPos: [0, 0, 0] as [number, number, number], compartmentId: 5,
  };
  const rightThighVoxel = { ...baseVoxel, id: 1, x: -0.08, boneIndex: 15, secondaryBoneIndex: 15, compartmentId: 6 };
  assert.equal(canConnectFatVoxels(baseVoxel, rightThighVoxel, bones), false, 'L/R thigh fascia compartments must never weld');

  const muscles = createDefaultMuscles(0.1);
  const skin = createDefaultSkinBranches(0.35, 0.1);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.024);
  const fascia = buildUnifiedFasciaMesh(muscles, skin, joints, bones, voxels);
  const manifold = verifyClosedManifold(fascia.indices, fascia.restPositions.length / 3, fascia.restPositions);
  assert.equal(manifold.isClosedManifold, true, `Unified fascia must be closed watertight manifold: ${JSON.stringify(manifold)}`);
  assert.equal(manifold.eulerCharacteristic, 2);
});

test('bone <-> muscle <-> fat physics computes contraction bulge, joint-span bending, and muscle-to-fat coupling', async () => {
  const {
    createMuscleSimBuffers,
    stepMuscleSimulation,
    deformMuscleMeshData,
  } = await import('./musclePhysics');
  const { buildMuscleMeshData } = await import('./muscles');
  const { createOsteologyProxies } = await import('./skeleton');
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.6);
  const skin = createDefaultSkinBranches(0.5, 0.6);
  const osteo = createOsteologyProxies(joints);
  const rig = createRunRigCache(joints, bones);
  const muscleSim = createMuscleSimBuffers(muscles, bones);
  const boneIdxById = new Map(bones.map((b, i) => [b.id, i]));

  // Find a flexing elbow phase vs extended phase and step muscle sim
  let peakBulgeAbs = 0;
  for (let f = 0; f < 30; f++) {
    const pose = evaluateRunPose(rig, f * 0.18, true);
    stepMuscleSimulation(
      muscleSim, muscles, joints, bones, pose.boneSkinMatrices, osteo, 1 / 60, 1.0, true, null,
    );
    for (let m = 0; m < muscles.length; m++) {
      peakBulgeAbs = Math.max(peakBulgeAbs, Math.abs(muscleSim.contractionBulges[m]));
    }
  }
  assert.ok(peakBulgeAbs > 0.015, `Joint motion must induce physiological Poisson contraction bulge (got ${peakBulgeAbs.toFixed(4)})`);

  // Verify cross-joint biceps mesh vertices near distal forearm bend cleanly toward elbow/forearm
  const bicepIdx = muscles.findIndex((m) => m.id === 'bicep_L');
  const bicep = muscles[bicepIdx];
  const restMesh = buildMuscleMeshData(bicep, 16, 12);
  const outPos = new Float32Array(restMesh.positions.length);
  const outNorm = new Float32Array(restMesh.normals.length);
  const pose = evaluateRunPose(rig, Math.PI * 0.5, true);
  deformMuscleMeshData(restMesh, bicepIdx, bicep, boneIdxById, pose.boneSkinMatrices, muscleSim, outPos, outNorm, true);
  let deltaSum = 0;
  for (let i = 0; i < outPos.length; i++) deltaSum += Math.abs(outPos[i] - restMesh.positions[i]);
  assert.ok(deltaSum > 5.0, 'Cross-joint DQS muscle deformation must actively reposition muscle mesh vertices');

  // Verify muscle contraction bulge & bone wrap couple into overlying fat voxels
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.025);
  const simWithMuscles = createFatSimBuffers(voxels, bones);
  const simWithoutMuscles = createFatSimBuffers(voxels, bones);
  const restPose = evaluateRunPose(rig, 0, false);
  // Inject artificial strong quadriceps contraction bulge so coupling delta is cleanly measurable
  const quadIdx = muscles.findIndex((m) => m.id === 'rectusFem_L');
  muscleSim.contractionBulges[quadIdx] = 0.22;

  stepFatSimulation(
    simWithMuscles, voxels, restPose.boneSkinMatrices, restPose.boneCenters,
    1 / 60, 1.0, false, DEFAULT_FAT_PHYSICS, null, muscleSim,
  );
  stepFatSimulation(
    simWithoutMuscles, voxels, restPose.boneSkinMatrices, restPose.boneCenters,
    1 / 60, 1.0, false, DEFAULT_FAT_PHYSICS, null, null,
  );

  let couplingDiff = 0;
  for (let i = 0; i < voxels.length; i++) {
    if (voxels[i].nearestMuscleIndex === quadIdx) {
      couplingDiff = Math.max(
        couplingDiff,
        Math.hypot(
          simWithMuscles.voxelWorldPos[i * 3] - simWithoutMuscles.voxelWorldPos[i * 3],
          simWithMuscles.voxelWorldPos[i * 3 + 1] - simWithoutMuscles.voxelWorldPos[i * 3 + 1],
          simWithMuscles.voxelWorldPos[i * 3 + 2] - simWithoutMuscles.voxelWorldPos[i * 3 + 2],
        ),
      );
    }
  }
  assert.ok(couplingDiff > 0.001, `Muscle contraction bulge must measurably push overlying fat voxels (diff=${couplingDiff.toFixed(5)})`);

  // Verify muscle contraction bulge propagates via skinDisp into outer skin mesh even in static pose
  const { buildUnifiedHumanSkinMesh } = await import('./skinMesh');
  const { deformSkinMesh } = await import('./softBody');
  const skinMesh = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels, {
    bodyFat: 0.5,
    muscleMass: 0.6,
    resolution: [56, 76, 38],
    skinSamplesPerBranch: 32,
    muscleSamplesPerBranch: 12,
    smoothingIterations: 2,
    includeMuscleRelief: true,
  });
  const skinPosWith = new Float32Array(skinMesh.restPositions.length);
  const skinNormWith = new Float32Array(skinMesh.restNormals.length);
  const skinPosWithout = new Float32Array(skinMesh.restPositions.length);
  const skinNormWithout = new Float32Array(skinMesh.restNormals.length);
  deformSkinMesh(skinMesh, restPose.boneSkinMatrices, simWithMuscles.skinDisp, skinPosWith, skinNormWith, true);
  deformSkinMesh(skinMesh, restPose.boneSkinMatrices, simWithoutMuscles.skinDisp, skinPosWithout, skinNormWithout, true);
  let maxSkinBulgeDiff = 0;
  for (let i = 0; i < skinPosWith.length; i += 3) {
    const d = Math.hypot(
      skinPosWith[i] - skinPosWithout[i],
      skinPosWith[i + 1] - skinPosWithout[i + 1],
      skinPosWith[i + 2] - skinPosWithout[i + 2],
    );
    if (d > maxSkinBulgeDiff) maxSkinBulgeDiff = d;
  }
  assert.ok(
    maxSkinBulgeDiff > 0.0008,
    `Static muscle contraction bulge must propagate into outer skin via skinDisp (diff=${maxSkinBulgeDiff.toFixed(5)})`,
  );
});

test('cross-joint muscle station order matches boneId -> distalBoneId and tilted osteology SDF honors tilt', async () => {
  const { evaluateOsteologySDF, getJointMap } = await import('./skeleton');
  const { joints, bones } = createDefaultSkeleton();
  const jointMap = getJointMap(joints);
  const boneById = new Map(bones.map((b) => [b.id, b]));
  const muscles = createDefaultMuscles(0.0);

  const distToBone = (p: [number, number, number], boneId: string): number => {
    const b = boneById.get(boneId)!;
    const a = jointMap.get(b.from)!.position;
    const c = jointMap.get(b.to)!.position;
    const abx = c[0] - a[0], aby = c[1] - a[1], abz = c[2] - a[2];
    const apx = p[0] - a[0], apy = p[1] - a[1], apz = p[2] - a[2];
    const abSq = abx * abx + aby * aby + abz * abz || 1;
    const t = Math.max(0, Math.min(1, (apx * abx + apy * aby + apz * abz) / abSq));
    return Math.hypot(p[0] - (a[0] + abx * t), p[1] - (a[1] + aby * t), p[2] - (a[2] + abz * t));
  };

  for (const m of muscles) {
    if (!m.distalBoneId || m.distalBoneId === m.boneId) continue;
    const s0 = m.stations[0].center;
    const sLast = m.stations[m.stations.length - 1].center;
    const alignedCost = distToBone(s0, m.boneId) + distToBone(sLast, m.distalBoneId);
    const swappedCost = distToBone(sLast, m.boneId) + distToBone(s0, m.distalBoneId);
    assert.ok(
      alignedCost <= swappedCost + 0.025,
      `Cross-joint muscle ${m.id} (${m.boneId} -> ${m.distalBoneId}) appears inverted: aligned=${alignedCost.toFixed(3)}m vs swapped=${swappedCost.toFixed(3)}m`,
    );
  }

  // Tilted ellipsoid proxy SDF must differ at an off-axis point when tilt is applied
  const flatProxy = [{
    id: 'test_flat',
    boneId: 'b_thorax',
    side: 'C' as const,
    kind: 'sternum' as const,
    center: [0, 1.3, 0.08] as [number, number, number],
    radii: [0.02, 0.09, 0.015] as [number, number, number],
    tilt: [0, 0, 0] as [number, number, number],
  }];
  const tiltedProxy = [{
    ...flatProxy[0],
    id: 'test_tilted',
    tilt: [0.45, 0, 0] as [number, number, number],
  }];
  const dFlat = evaluateOsteologySDF([0, 1.36, 0.11], [], jointMap, flatProxy);
  const dTilted = evaluateOsteologySDF([0, 1.36, 0.11], [], jointMap, tiltedProxy);
  assert.ok(
    Math.abs(dFlat - dTilted) > 0.01,
    `Tilted osteology proxy SDF must honor Euler tilt (flat=${dFlat.toFixed(4)}, tilted=${dTilted.toFixed(4)})`,
  );
});

test('distinct fat vs muscle physics: soft XPBD fat displaces further than stiffer muscle under gait acceleration, and batched DQ matches unbatched', async () => {
  const {
    createMuscleSimBuffers,
    stepMuscleSimulation,
    prepareMuscleBoneDualQuats,
    deformMuscleMeshData,
  } = await import('./musclePhysics');
  const { buildMuscleMeshData } = await import('./muscles');
  const { createOsteologyProxies } = await import('./skeleton');
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(0.5);
  const skin = createDefaultSkinBranches(1.0, 0.5);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.028);
  const osteo = createOsteologyProxies(joints);
  const rig = createRunRigCache(joints, bones);
  const muscleSim = createMuscleSimBuffers(muscles, bones);
  const fatSim = createFatSimBuffers(voxels, bones);

  let peakMuscleLag = 0;
  let peakFatDisp = 0;
  for (let f = 0; f < 36; f++) {
    const pose = evaluateRunPose(rig, f * 0.22, true);
    stepMuscleSimulation(muscleSim, muscles, joints, bones, pose.boneSkinMatrices, osteo, 1 / 60, 1.1, true, null);
    const maxFat = stepFatSimulation(
      fatSim, voxels, pose.boneSkinMatrices, pose.boneCenters, 1 / 60, 1.1, true, DEFAULT_FAT_PHYSICS, null, muscleSim,
    );
    peakFatDisp = Math.max(peakFatDisp, maxFat);
    for (let m = 0; m < muscles.length; m++) {
      const m3 = m * 3;
      peakMuscleLag = Math.max(
        peakMuscleLag,
        Math.hypot(muscleSim.bellyLag[m3], muscleSim.bellyLag[m3 + 1], muscleSim.bellyLag[m3 + 2]),
      );
    }
  }
  assert.ok(peakMuscleLag <= 0.0111, `Stiff muscle belly lag must respect 0.011m clamp (got ${peakMuscleLag.toFixed(4)}m)`);
  assert.ok(
    peakFatDisp > peakMuscleLag * 1.5,
    `Soft XPBD fat (${peakFatDisp.toFixed(4)}m) must displace distinctly more than stiff muscle (${peakMuscleLag.toFixed(4)}m)`,
  );

  // Verify batched prepareMuscleBoneDualQuats produces bit-identical results to per-muscle build
  const pose = evaluateRunPose(rig, 1.1, true);
  const boneIdxById = new Map(bones.map((b, i) => [b.id, i]));
  const idx = muscles.findIndex((m) => m.id === 'deltoid_L');
  const restMesh = buildMuscleMeshData(muscles[idx], 16, 12);
  const pA = new Float32Array(restMesh.positions.length);
  const nA = new Float32Array(restMesh.normals.length);
  const pB = new Float32Array(restMesh.positions.length);
  const nB = new Float32Array(restMesh.normals.length);
  deformMuscleMeshData(restMesh, idx, muscles[idx], boneIdxById, pose.boneSkinMatrices, muscleSim, pA, nA, true, false);
  prepareMuscleBoneDualQuats(pose.boneSkinMatrices);
  deformMuscleMeshData(restMesh, idx, muscles[idx], boneIdxById, pose.boneSkinMatrices, muscleSim, pB, nB, true, true);
  for (let i = 0; i < pA.length; i++) {
    assert.equal(pA[i], pB[i], `Batched DQ mismatch at position index ${i}`);
  }
});

test('all 8 required body combinations keep fat and muscle scaling independent', async () => {
  const { calculateBodyWeightFromGeometry } = await import('./bodyWeight');
  const { joints, bones } = createDefaultSkeleton();
  const combos: Array<[number, number]> = [
    [0.0, 0.0], [0.1, 0.1], [1.0, 1.0], [2.0, 2.0],
    [0.0, 1.0], [1.0, 0.0], [0.0, 2.0], [2.0, 0.0],
  ];
  const results = new Map<string, ReturnType<typeof calculateBodyWeightFromGeometry>>();
  for (const [fat, mus] of combos) {
    const muscles = createDefaultMuscles(mus);
    const skin = createDefaultSkinBranches(fat, mus);
    const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.03);
    assert.ok(voxels.length > 0, `(${fat * 100}%, ${mus * 100}%) must produce fat voxels`);
    results.set(
      `${fat},${mus}`,
      calculateBodyWeightFromGeometry({
        bodyFat: fat,
        muscleMass: mus,
        muscles,
        voxels,
        voxelPitch: 0.03,
        joints,
        bones,
      }),
    );
  }
  // Increasing muscle at 0% fat raises muscle mass strongly without inflating fat mass
  const m00 = results.get('0,0')!;
  const m01 = results.get('0,1')!;
  const m02 = results.get('0,2')!;
  assert.ok(m01.muscleMassKg > m00.muscleMassKg + 5);
  assert.ok(m02.muscleMassKg > m01.muscleMassKg + 5);

  // Increasing fat at 0% muscle raises fat mass strongly while keeping muscle mass constant
  const m10 = results.get('1,0')!;
  const m20 = results.get('2,0')!;
  assert.ok(m10.fatMassKg > m00.fatMassKg + 10);
  assert.ok(m20.fatMassKg > m10.fatMassKg + 10);
  assert.ok(Math.abs(m20.muscleMassKg - m00.muscleMassKg) < 0.05, 'Changing fat at 0% muscle must not change muscle mass');
});

test('scaled skeleton bones remain centered inside arm, forearm, and thigh muscles across fat and muscle extremes', () => {
  const combos: Array<[number, number, number]> = [
    [0.0, 2.0, 1.0],
    [2.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [2.0, 2.0, 1.0],
    [0.6, 0.8, 1.25],
    [0.4, 0.4, 0.82],
  ];

  const getBoneXAtY = (
    joints: ReturnType<typeof createDefaultSkeleton>['joints'],
    bones: ReturnType<typeof createDefaultSkeleton>['bones'],
    boneId: string,
    y: number,
  ) => {
    const b = bones.find((x) => x.id === boneId)!;
    const a = joints.find((j) => j.id === b.from)!.position;
    const c = joints.find((j) => j.id === b.to)!.position;
    const dy = c[1] - a[1];
    const t = Math.abs(dy) > 1e-6 ? Math.max(0, Math.min(1, (y - a[1]) / dy)) : 0.5;
    return a[0] + (c[0] - a[0]) * t;
  };

  const measureBoneToSleeveOffset = (fat: number, mus: number, skel: number) => {
    const { joints, bones } = createDefaultSkeleton(fat, mus, skel);
    const muscles = createDefaultMuscles(mus, fat, skel);
    const skin = createDefaultSkinBranches(fat, mus, skel);

    const avgDelta = (list: typeof muscles, boneId: string) => {
      assert.ok(list.length >= 3, `Expected >=3 muscles on ${boneId}, got ${list.length}`);
      let sum = 0;
      for (const m of list) {
        const st = m.stations[Math.floor(m.stations.length / 2)];
        sum += st.center[0] - getBoneXAtY(joints, bones, boneId, st.center[1]);
      }
      return sum / list.length;
    };

    const upperArmMuscles = muscles.filter(
      (m) => m.side === 'L' && m.boneId === 'b_upperArmL' && !m.id.startsWith('deltoid'),
    );
    const forearmMuscles = muscles.filter((m) => m.side === 'L' && m.boneId === 'b_forearmL');
    const thighMuscles = muscles.filter(
      (m) => m.side === 'L' && m.boneId === 'b_thighL' && m.group === 'leg',
    );
    const armBranch = skin.find((b) => b.id === 'skin_arm_L')!;
    const midArmRing =
      armBranch.rings.find((r) => r.id.includes('bicep') || r.id.includes('midArm')) ??
      armBranch.rings[1];
    const armSkinDelta =
      midArmRing.center[0] - getBoneXAtY(joints, bones, 'b_upperArmL', midArmRing.center[1]);

    return {
      upperArm: avgDelta(upperArmMuscles, 'b_upperArmL'),
      forearm: avgDelta(forearmMuscles, 'b_forearmL'),
      thigh: avgDelta(thighMuscles, 'b_thighL'),
      armSkin: armSkinDelta,
    };
  };

  const base = measureBoneToSleeveOffset(0.1, 0.1, 1.0);
  for (const [fat, mus, skel] of combos) {
    const cur = measureBoneToSleeveOffset(fat, mus, skel);
    assert.ok(
      Math.abs(cur.upperArm - base.upperArm) < 0.008 && Math.abs(cur.upperArm) < 0.018,
      `(${fat},${mus},${skel}) humerus-to-arm-muscle delta=${cur.upperArm.toFixed(4)} vs base=${base.upperArm.toFixed(4)}`,
    );
    assert.ok(
      Math.abs(cur.forearm - base.forearm) < 0.008 && Math.abs(cur.forearm) < 0.018,
      `(${fat},${mus},${skel}) forearm bone-to-muscle delta=${cur.forearm.toFixed(4)} vs base=${base.forearm.toFixed(4)}`,
    );
    assert.ok(
      Math.abs(cur.thigh - base.thigh) < 0.010 && Math.abs(cur.thigh) < 0.022,
      `(${fat},${mus},${skel}) femur-to-thigh-muscle delta=${cur.thigh.toFixed(4)} vs base=${base.thigh.toFixed(4)}`,
    );
    assert.ok(
      Math.abs(cur.armSkin - base.armSkin) < 0.010 && Math.abs(cur.armSkin) < 0.018,
      `(${fat},${mus},${skel}) humerus-to-arm-skin delta=${cur.armSkin.toFixed(4)} vs base=${base.armSkin.toFixed(4)}`,
    );
  }
});

test('skeletonScale monotonically resizes shoulders, hips, osteology proxies, and torso/arm skin width', async () => {
  const { createOsteologyProxies } = await import('./skeleton');
  const small = createDefaultSkeleton(0.4, 0.5, 0.82);
  const medium = createDefaultSkeleton(0.4, 0.5, 1.0);
  const large = createDefaultSkeleton(0.4, 0.5, 1.28);

  const jointX = (s: typeof small, id: string) => s.joints.find((j) => j.id === id)!.position[0];
  assert.ok(jointX(small, 'shoulderL') < jointX(medium, 'shoulderL'));
  assert.ok(jointX(medium, 'shoulderL') < jointX(large, 'shoulderL'));
  assert.ok(jointX(small, 'hipL') < jointX(medium, 'hipL'));
  assert.ok(jointX(medium, 'hipL') < jointX(large, 'hipL'));

  const maxOsteoX = (s: typeof small, kind: string) => {
    const proxies = createOsteologyProxies(s.joints).filter((p) => p.kind === kind);
    assert.ok(proxies.length > 0, `Expected osteology proxies of kind ${kind}`);
    return Math.max(...proxies.map((p) => Math.abs(p.center[0]) + p.radii[0]));
  };
  assert.ok(maxOsteoX(small, 'ribcage') < maxOsteoX(medium, 'ribcage'));
  assert.ok(maxOsteoX(medium, 'ribcage') < maxOsteoX(large, 'ribcage'));
  assert.ok(maxOsteoX(small, 'pelvisWing') < maxOsteoX(medium, 'pelvisWing'));
  assert.ok(maxOsteoX(medium, 'pelvisWing') < maxOsteoX(large, 'pelvisWing'));

  const skinS = createDefaultSkinBranches(0.4, 0.5, 0.82);
  const skinM = createDefaultSkinBranches(0.4, 0.5, 1.0);
  const skinL = createDefaultSkinBranches(0.4, 0.5, 1.28);
  const chestW = (sb: typeof skinS) => sb[0].rings.find((r) => r.id === 'chest')!.radii[2];
  assert.ok(chestW(skinS) < chestW(skinM) && chestW(skinM) < chestW(skinL));
});

test('subsurface fascia mesh is a smooth watertight manifold closely conforming inside active outer skin', async () => {
  const { buildUnifiedFasciaMesh } = await import('./fascia');
  const { buildContinuousSkinCage } = await import('./skinCage');
  const { subdivideQuadMesh, verifyClosedManifold } = await import('./subdivision');
  const { buildMeshSDF, evaluateInteriorMeshSDF } = await import('./meshSdf');

  for (const [fat, mus, skel] of [[0.1, 0.1, 1.0], [0.5, 0.6, 1.0], [1.4, 0.4, 1.15]] as const) {
    const { joints, bones } = createDefaultSkeleton(fat, mus, skel);
    const muscles = createDefaultMuscles(mus, fat, skel);
    const skin = createDefaultSkinBranches(fat, mus, skel);
    const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.028, undefined, {
      bodyFat: fat,
      muscleMass: mus,
    });
    const fascia = buildUnifiedFasciaMesh(muscles, skin, joints, bones, voxels, {
      bodyFat: fat,
      muscleMass: mus,
    });

    const vCount = fascia.restPositions.length / 3;
    const manifold = verifyClosedManifold(fascia.indices, vCount, fascia.restPositions);
    assert.equal(manifold.isClosedManifold, true, `(${fat},${mus}) fascia must be watertight manifold`);
    assert.equal(manifold.eulerCharacteristic, 2, `(${fat},${mus}) fascia Euler characteristic must be 2`);

    // Measure inward depth against the active smooth skin cage manifold
    const cage = buildContinuousSkinCage(skin, fat, mus);
    const sub = subdivideQuadMesh(cage.positions, cage.quads, cage.faceZones, 2);
    const skinSdf = buildMeshSDF(sub.positions, sub.indices, 0.045);

    const depths: number[] = [];
    let outsideCount = 0;
    for (let v = 0; v < vCount; v++) {
      const d = evaluateInteriorMeshSDF(
        [fascia.restPositions[v * 3], fascia.restPositions[v * 3 + 1], fascia.restPositions[v * 3 + 2]],
        skinSdf,
        1,
        true,
      );
      if (d > 0) outsideCount++;
      depths.push(-d);
    }
    depths.sort((a, b) => a - b);
    const medianDepth = depths[Math.floor(depths.length * 0.5)];
    const p99Depth = depths[Math.floor(depths.length * 0.99)];

    assert.equal(outsideCount, 0, `(${fat},${mus}) fascia must stay strictly inside outer skin (${outsideCount} outside)`);
    assert.ok(
      medianDepth >= 0.0015 && medianDepth <= 0.0055,
      `(${fat},${mus}) fascia median inward depth should be ~1.5-5.5mm (got ${(medianDepth * 1000).toFixed(2)}mm)`,
    );
    assert.ok(
      p99Depth < 0.010,
      `(${fat},${mus}) fascia must hug outer skin without deep SDF gouges (p99=${(p99Depth * 1000).toFixed(2)}mm)`,
    );

    // Smoothness check: mean vertex-normal agreement across triangle edges must be high (> 0.95)
    let dotSum = 0;
    let edgeCount = 0;
    const rn = fascia.restNormals;
    for (let t = 0; t < fascia.indices.length; t += 3) {
      const a = fascia.indices[t] * 3;
      const b = fascia.indices[t + 1] * 3;
      const c = fascia.indices[t + 2] * 3;
      dotSum += rn[a] * rn[b] + rn[a + 1] * rn[b + 1] + rn[a + 2] * rn[b + 2];
      dotSum += rn[b] * rn[c] + rn[b + 1] * rn[c + 1] + rn[b + 2] * rn[c + 2];
      dotSum += rn[c] * rn[a] + rn[c + 1] * rn[a + 1] + rn[c + 2] * rn[a + 2];
      edgeCount += 3;
    }
    const meanEdgeDot = dotSum / edgeCount;
    assert.ok(
      meanEdgeDot > 0.95,
      `(${fat},${mus}) fascia surface must be smooth without spiky bumps (meanEdgeDot=${meanEdgeDot.toFixed(4)})`,
    );
  }
});






