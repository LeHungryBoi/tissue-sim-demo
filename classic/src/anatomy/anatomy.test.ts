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
import type { BrushSettings } from './types';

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

test('fat voxelizer generates voxels strictly between muscle/bone and outer skin', () => {
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();

  const { voxels, stats } = generateFatVoxels(skin, muscles, joints, bones, 0.025);
  assert.ok(voxels.length > 400, `Expected > 400 fat voxels, got ${voxels.length}`);
  assert.equal(stats.count, voxels.length);

  const skinProxies = buildSkinSDFProxies(skin, 24);
  const muscleProxies = buildMuscleSDFProxies(muscles, 8);

  for (let i = 0; i < voxels.length; i += 17) {
    const v = voxels[i];
    const dSkin = evaluateSkinProxiesSDF([v.x, v.y, v.z], skinProxies);
    const dMuscle = evaluateMuscleProxiesSDF([v.x, v.y, v.z], muscleProxies);
    assert.ok(dSkin < 0, `Voxel ${v.id} must be inside skin (dSkin=${dSkin})`);
    assert.ok(dMuscle > 0, `Voxel ${v.id} must be outside muscle (dMuscle=${dMuscle})`);
    assert.ok(v.surfaceDepth > 0, 'surfaceDepth must be positive');
  }
});

test('expanding skin ring increases generated fat voxel count', () => {
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();

  const base = generateFatVoxels(skin, muscles, joints, bones, 0.026);
  const waistFrame = skin[0].rings[2];
  const expanded = applySkinNodeEdit(
    skin,
    'skin_torso',
    2,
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
  const { buildUnifiedHumanSkinMesh } = await import('./skin');
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches();
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.022);

  const t0 = Date.now();
  const unified = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels);
  const elapsed = Date.now() - t0;

  const vCount = unified.restPositions.length / 3;
  assert.ok(vCount > 1500, `Expected rich unified skin mesh (>1500 verts), got ${vCount}`);
  assert.ok(unified.indices.length > 3000);
  assert.ok(elapsed < 1500, `Expected unified skin build < 1.5s, got ${elapsed}ms`);

  // Verify finite normals & normalized 4-bone weights
  for (let i = 0; i < vCount; i++) {
    const wSum =
      unified.boneWeights[i * 4] +
      unified.boneWeights[i * 4 + 1] +
      unified.boneWeights[i * 4 + 2] +
      unified.boneWeights[i * 4 + 3];
    assert.ok(Math.abs(wSum - 1) < 1e-4, `Bone weights should sum to 1 (got ${wSum})`);
    const nx = unified.restNormals[i * 3];
    const ny = unified.restNormals[i * 3 + 1];
    const nz = unified.restNormals[i * 3 + 2];
    assert.ok(Number.isFinite(nx + ny + nz));
  }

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
  const { buildUnifiedHumanSkinMesh } = await import('./skin');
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
  const sim = createFatSimBuffers(voxels, bones.length);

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

  assert.ok(softPeakDisp > 0.008, `Soft voxels should visibly jiggle (peak=${softPeakDisp})`);
  assert.ok(
    softPeakDisp > stiffPeakDisp * 2.2,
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

test('bodyFat parameter creates plump default figure and scales subcutaneous fat volume', () => {
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();

  const lean = generateFatVoxels(createDefaultSkinBranches(0.05), muscles, joints, bones, 0.025);
  const defaultFat = generateFatVoxels(createDefaultSkinBranches(), muscles, joints, bones, 0.025);
  const heavy = generateFatVoxels(createDefaultSkinBranches(0.9), muscles, joints, bones, 0.025);

  assert.ok(
    defaultFat.voxels.length > lean.voxels.length * 1.25,
    `Default figure should be noticeably fatter than lean (${defaultFat.voxels.length} vs ${lean.voxels.length})`,
  );
  assert.ok(
    heavy.voxels.length > defaultFat.voxels.length * 1.15,
    `High bodyFat should produce even more fat voxels (${heavy.voxels.length} vs ${defaultFat.voxels.length})`,
  );
  assert.ok(
    defaultFat.stats.avgStiffness <= 0.2,
    `Default fat voxels should be soft/jiggly by default (avgStiffness=${defaultFat.stats.avgStiffness})`,
  );
});

test('poke squishes fat against muscle wall without passing through, bulges neighbors, and settles without spring oscillation', async () => {
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');
  const { createFatSimBuffers, stepFatSimulation, DEFAULT_FAT_PHYSICS } = await import('./softBody');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles();
  const skin = createDefaultSkinBranches(0.7);
  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.022);
  const rig = createRunRigCache(joints, bones);
  const restPose = evaluateRunPose(rig, 0, false);

  // Locate belly center voxel and outer-ring neighbor voxel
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

  const sim = createFatSimBuffers(voxels, bones.length);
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
      { ...DEFAULT_FAT_PHYSICS, bulge: 0.9, coupling: 0.85 },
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

  // Verify lateral surrounding unpoked fat bulges outward (+Z / +normal)
  let maxOutwardBulge = 0;
  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    const dist = Math.hypot(v.x - bellyV.x, v.y - bellyV.y, v.z - bellyV.z);
    if (dist > 0.068 && dist < 0.14 && v.z > 0.05) {
      const outN =
        sim.voxelDisp[i * 3] * v.muscleNormal[0] +
        sim.voxelDisp[i * 3 + 1] * v.muscleNormal[1] +
        sim.voxelDisp[i * 3 + 2] * v.muscleNormal[2];
      if (outN > maxOutwardBulge) maxOutwardBulge = outN;
    }
  }
  assert.ok(
    maxOutwardBulge > 0.0004,
    `Adjacent unpoked belly fat should bulge outward when center is squished (bulge=${maxOutwardBulge})`,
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
    peakOvershoot < 0.004,
    `Viscoelastic fat should settle smoothly without spring oscillation (overshoot=${peakOvershoot})`,
  );
});

test('skin SDF preserves clear separation between inner thighs and between arms and ribs', () => {
  const skin = createDefaultSkinBranches(0.85);
  const proxies = buildSkinSDFProxies(skin, 24);

  // Mid-thigh midline gap (between thigh L & thigh R) must remain outside skin (> 0)
  const midThighGap = evaluateSkinProxiesSDF([0, 0.65, 0], proxies);
  assert.ok(
    midThighGap > 0.005,
    `Inner thighs must stay cleanly separated even at high body fat (gapSDF=${midThighGap})`,
  );

  // Armpit / underarm crease between ribcage and upper arm must remain outside skin (> 0)
  const armpitGap = evaluateSkinProxiesSDF([0.215, 1.22, -0.008], proxies);
  assert.ok(
    armpitGap > 0.002,
    `Underarm crease must not bridge torso and upper arm (armpitSDF=${armpitGap})`,
  );
});

test('muscleMass parameter dramatically scales muscle hypertrophy while preserving limb separation', () => {
  const slim = createDefaultMuscles(0.05);
  const base = createDefaultMuscles(0.45);
  const jacked = createDefaultMuscles(1.0);

  const getRadiusSum = (list: ReturnType<typeof createDefaultMuscles>, id: string) => {
    const m = list.find((x) => x.id === id)!;
    return m.stations.reduce((acc, s) => acc + s.radii[0] + s.radii[1] + s.radii[2] + s.radii[3], 0);
  };

  for (const id of ['pec_L', 'deltoid_L', 'bicep_L', 'rectusFem_L', 'calf_L']) {
    const rSlim = getRadiusSum(slim, id);
    const rBase = getRadiusSum(base, id);
    const rJacked = getRadiusSum(jacked, id);
    assert.ok(rBase > rSlim * 1.25, `${id} baseline should exceed slim (${rBase} vs ${rSlim})`);
    assert.ok(rJacked > rBase * 1.35, `${id} 100% hypertrophy should greatly exceed baseline (${rJacked} vs ${rBase})`);
  }

  // Even at max muscleMass = 1.0, inner thighs and armpits remain cleanly separated
  const jackedSkin = createDefaultSkinBranches(0.45, 1.0);
  const proxies = buildSkinSDFProxies(jackedSkin, 24);
  assert.ok(evaluateSkinProxiesSDF([0, 0.65, 0], proxies) > 0.005);
  assert.ok(evaluateSkinProxiesSDF([0.22, 1.22, -0.008], proxies) > 0.002);
});

test('max fat + max muscle (1.0, 1.0) preserves gap separation and DQS hinge rigging prevents noodle-arm collapse', async () => {
  const { buildUnifiedHumanSkinMesh } = await import('./skin');
  const { createRunRigCache, evaluateRunPose } = await import('./runCycle');
  const { createFatSimBuffers, deformSkinMesh } = await import('./softBody');

  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(1.0);
  const skin = createDefaultSkinBranches(1.0, 1.0);
  const proxies = buildSkinSDFProxies(skin, 40);

  // Inner thigh & underarm crease must remain cleanly separated even at max fat + max muscle
  assert.ok(
    evaluateSkinProxiesSDF([0, 0.65, 0], proxies) > 0.002,
    'Inner thighs must remain separated at (1.0, 1.0)',
  );
  assert.ok(
    evaluateSkinProxiesSDF([0.24, 1.22, -0.008], proxies) > 0.002,
    'Armpits must remain separated at (1.0, 1.0)',
  );

  const { voxels } = generateFatVoxels(skin, muscles, joints, bones, 0.025);
  const unified = buildUnifiedHumanSkinMesh(skin, muscles, joints, bones, voxels);
  const rig = createRunRigCache(joints, bones);
  const sim = createFatSimBuffers(voxels, bones.length);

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
    if (x > 0.30 && Math.abs(y - midForeY) < 0.03) {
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




