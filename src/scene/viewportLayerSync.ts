/*
 * Purpose: Applies layer visibility/materials and rebuilds muscle, skin, fascia, and fat meshes.
 * Inputs: AnatomyViewportSceneRuntime, Viewport3DProps (mode, layer flags, inspect settings).
 * Outputs: Updated scene object visibility, materials, and rebuilt geometry buffers.
 * To change the per-frame simulation step, edit viewportFrameStep.ts; not this file.
 */
import * as THREE from 'three';
import { deformFasciaMesh } from '../anatomy/fascia';
import { buildMuscleLatticeLines, buildMuscleMeshData } from '../anatomy/muscles';
import { createMuscleSimBuffers, deformMuscleMeshData } from '../anatomy/musclePhysics';
import { evaluateAnimationPose, type RigPoseResult } from '../anatomy/animations';
import { evaluateStaticPose } from '../anatomy/staticPoses';
import { buildAdhesionPreviewLines } from '../anatomy/fatDistribution';
import { writeSwingHeatmapLinearRgb } from '../anatomy/skinSwingHeatmap';
import { createFatSimBuffers, deformSkinMesh } from '../anatomy/softBody';
import { stiffnessToRgb } from '../anatomy/voxelizer';
import { buildQuadWireSegmentIndices } from './skinQuadWire';
import {
  syncSkinMaterialForMode,
  updateSkinInspectColorBuffer,
} from '../components/viewportInspectHelpers';
import type { AnatomyViewportSceneRuntime } from '../components/viewportRuntimeTypes';
import {
  rebuildSimulationsForRuntime,
  syncInstancedVoxelsFromBuffers,
} from '../components/viewportSimLifecycle';
import type { Viewport3DProps } from '../components/viewportTypes';

function getModeDefaultFatOpacity(mode: Viewport3DProps['mode']): number {
  if (mode === 'armature') return 0.14;
  if (mode === 'muscle') return 0.18;
  if (mode === 'skin') return 0.36;
  return 0.92;
}

function evaluateActivePoseForRuntime(
  sr: AnatomyViewportSceneRuntime,
  p: Pick<Viewport3DProps, 'mode' | 'runSettings' | 'staticPose'>,
): RigPoseResult | null {
  if (p.mode === 'poseCheck') {
    return evaluateStaticPose(sr.rigCache, p.staticPose ?? { poseId: 'armUpBack', phase: 0 });
  }
  if (
    p.runSettings.playing &&
    (p.mode === 'preview' || p.mode === 'swing' || p.mode === 'armature' || p.mode === 'inspect')
  ) {
    return evaluateAnimationPose(sr.rigCache, p.runSettings.animationId ?? 'run', sr.runPhase, true);
  }
  return null;
}

export function syncVisibilityAndInspectForRuntime(
  sr: AnatomyViewportSceneRuntime,
  props: Viewport3DProps,
): void {
  const effectiveSkinOpacity = props.skinOpacity;
  const opaqueSkin = props.layers.skin && effectiveSkinOpacity >= 0.98;
  const isInspect = props.mode === 'inspect';
  const isSwing = props.mode === 'swing';
  const useVertexColors = isInspect || isSwing;
  const hideInteriorUnderOpaqueSkin =
    opaqueSkin && (props.mode === 'preview' || isSwing || isInspect || props.mode === 'poseCheck');
  sr.armatureGroup.visible = props.layers.skeleton && !hideInteriorUnderOpaqueSkin;
  sr.muscleGroup.visible = props.layers.muscles && !hideInteriorUnderOpaqueSkin;
  sr.fasciaGroup.visible = props.layers.fascia && !hideInteriorUnderOpaqueSkin;

  const fatOpacity = props.fatOpacity ?? getModeDefaultFatOpacity(props.mode);
  sr.voxelGroup.visible =
    props.layers.fat && !opaqueSkin && !isInspect && fatOpacity > 0.01;
  sr.skinGroup.visible = props.layers.skin;

  const showWireframe = Boolean(props.skinWireframe || (isInspect && props.inspectWireframe));
  syncSkinMaterialForMode(
    sr.skinMat,
    sr.skinWireMat,
    sr.skinWireMesh,
    useVertexColors,
    Boolean(props.greySkin),
    effectiveSkinOpacity,
    props.skinBumpScale,
    showWireframe,
  );
  if (sr.voxelInstanced) sr.voxelInstanced.renderOrder = 1;
  if (sr.fasciaMesh) sr.fasciaMesh.renderOrder = 2;
  if (sr.skinMesh) sr.skinMesh.renderOrder = effectiveSkinOpacity < 0.99 ? 4 : 0;
  if (sr.skinWireMesh) sr.skinWireMesh.renderOrder = 5;

  sr.muscleLatticeGroup.visible =
    props.mode === 'muscle' || props.layers.showAllLattices;
  sr.skinCageGroup.visible = props.mode === 'skin';
  sr.handleGroup.visible = props.mode === 'muscle' || props.mode === 'skin';

  for (const bm of sr.boneMeshes) {
    bm.cyl.material =
      isInspect && bm.bone.id === props.inspectBoneId ? sr.boneMatSelected : sr.boneMatBase;
  }

  if (
    isInspect &&
    props.inspectedVertexIdx !== null &&
    props.inspectedVertexIdx !== undefined &&
    sr.skinPosBuffer
  ) {
    const vi = props.inspectedVertexIdx;
    if (vi >= 0 && vi * 3 + 2 < sr.skinPosBuffer.length) {
      sr.inspectMarker.position.set(
        sr.skinPosBuffer[vi * 3],
        sr.skinPosBuffer[vi * 3 + 1],
        sr.skinPosBuffer[vi * 3 + 2],
      );
      sr.inspectMarker.visible = true;
    } else {
      sr.inspectMarker.visible = false;
    }
  } else {
    sr.inspectMarker.visible = false;
  }

  if (sr.voxelInstanced) {
    const mat = sr.voxelInstanced.material as THREE.MeshStandardMaterial;
    mat.transparent = fatOpacity < 0.99;
    mat.opacity = fatOpacity;
    mat.depthWrite = fatOpacity >= 0.95;
    mat.needsUpdate = true;

    if (sr.voxelGroup.visible) {
      const activeBuf =
        props.fatSolver === 'legacy' && sr.legacySimBuffers ? sr.legacySimBuffers : sr.simBuffers;
      syncInstancedVoxelsFromBuffers(
        sr.voxelInstanced,
        activeBuf.voxelWorldPos,
        activeBuf.voxelCount,
        new THREE.Matrix4(),
      );
    }
  }
}

export function rebuildMuscleMeshesForRuntime(
  sr: AnatomyViewportSceneRuntime,
  props: Viewport3DProps,
): void {
  const { muscleMatBase, muscleMatSelected, isSoftwareGl } = sr.muscleGroup.userData as {
    muscleMatBase: THREE.MeshStandardMaterial;
    muscleMatSelected: THREE.MeshStandardMaterial;
    isSoftwareGl: boolean;
  };

  sr.muscleMeshes.forEach(({ mesh }) => {
    mesh.geometry.dispose();
    sr.muscleGroup.remove(mesh);
  });
  sr.muscleMeshes.clear();
  sr.muscleSimBuffers = createMuscleSimBuffers(props.muscles, props.bones);

  props.muscles.forEach((m, muscleIndex) => {
    const data = buildMuscleMeshData(m, 14, 10);
    const posBuffer = new Float32Array(data.positions);
    const normBuffer = new Float32Array(data.normals);
    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(posBuffer, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const normAttr = new THREE.BufferAttribute(normBuffer, 3);
    normAttr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', posAttr);
    geo.setAttribute('normal', normAttr);
    geo.setAttribute('uv', new THREE.BufferAttribute(data.uvs, 2));
    geo.setIndex(new THREE.BufferAttribute(data.indices, 1));

    const isSel = props.mode === 'muscle' && m.id === props.selectedMuscleId;
    const mesh = new THREE.Mesh(geo, isSel ? muscleMatSelected : muscleMatBase);
    mesh.userData = { muscleId: m.id };
    mesh.castShadow = !isSoftwareGl;
    mesh.receiveShadow = !isSoftwareGl;
    mesh.frustumCulled = false;
    const boneIndex = sr.boneIndexById.get(m.boneId) ?? 0;
    sr.muscleGroup.add(mesh);
    sr.muscleMeshes.set(m.id, {
      mesh,
      restData: data,
      posBuffer,
      normBuffer,
      muscleIndex,
      boneIndex,
    });
  });

  const activePose = evaluateActivePoseForRuntime(sr, props);
  if (activePose) {
    props.muscles.forEach((m, muscleIndex) => {
      const entry = sr.muscleMeshes.get(m.id);
      if (!entry) return;
      deformMuscleMeshData(
        entry.restData,
        muscleIndex,
        m,
        sr.boneIndexById,
        activePose.boneSkinMatrices,
        sr.muscleSimBuffers,
        entry.posBuffer,
        entry.normBuffer,
        true,
      );
      (entry.mesh.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      (entry.mesh.geometry.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
    });
  }

  while (sr.muscleLatticeGroup.children.length > 0) {
    const ch = sr.muscleLatticeGroup.children[0] as THREE.LineSegments;
    ch.geometry.dispose();
    (ch.material as THREE.Material).dispose();
    sr.muscleLatticeGroup.remove(ch);
  }

  for (const m of props.muscles) {
    const isSelected = m.id === props.selectedMuscleId;
    if (!isSelected && !props.layers.showAllLattices) continue;
    const { cagePositions, spinePositions } = buildMuscleLatticeLines(m);
    const cageGeo = new THREE.BufferGeometry();
    cageGeo.setAttribute('position', new THREE.BufferAttribute(cagePositions, 3));
    sr.muscleLatticeGroup.add(
      new THREE.LineSegments(
        cageGeo,
        new THREE.LineBasicMaterial({
          color: isSelected ? 0xf59e0b : 0x64748b,
          transparent: true,
          opacity: isSelected ? 0.92 : 0.35,
        }),
      ),
    );
    const spineGeo = new THREE.BufferGeometry();
    spineGeo.setAttribute('position', new THREE.BufferAttribute(spinePositions, 3));
    sr.muscleLatticeGroup.add(
      new THREE.LineSegments(
        spineGeo,
        new THREE.LineBasicMaterial({
          color: isSelected ? 0xfef3c7 : 0x94a3b8,
          transparent: true,
          opacity: isSelected ? 0.95 : 0.45,
        }),
      ),
    );
  }
}

export function rebuildSkinMeshForRuntime(
  sr: AnatomyViewportSceneRuntime,
  props: Viewport3DProps,
): void {
  if (sr.skinWireMesh) {
    sr.skinGroup.remove(sr.skinWireMesh);
    sr.skinWireMesh.geometry.dispose();
    sr.skinWireMesh = null;
  }
  if (sr.skinMesh) {
    sr.skinMesh.geometry.dispose();
    sr.skinGroup.remove(sr.skinMesh);
    sr.skinMesh = null;
  }

  const { restPositions, restNormals, indices } = props.unifiedSkin;
  const posBuf = new Float32Array(restPositions);
  const normBuf = new Float32Array(restNormals);
  const vCount = restPositions.length / 3;
  const uvs = new Float32Array(vCount * 2);
  for (let i = 0; i < vCount; i++) {
    const x = restPositions[i * 3];
    const y = restPositions[i * 3 + 1];
    const z = restPositions[i * 3 + 2];
    uvs[i * 2] = Math.atan2(x, z) / (Math.PI * 2) + 0.5;
    uvs[i * 2 + 1] = y;
  }

  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(posBuf, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(normBuf, 3);
  normAttr.setUsage(THREE.DynamicDrawUsage);
  const colorAttr = new THREE.BufferAttribute(new Float32Array(vCount * 3).fill(1), 3);
  colorAttr.setUsage(THREE.DynamicDrawUsage);

  geo.setAttribute('position', posAttr);
  geo.setAttribute('normal', normAttr);
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('color', colorAttr);
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingSphere();

  const mesh = new THREE.Mesh(geo, sr.skinMat);
  const { isSoftwareGl } = sr.muscleGroup.userData as { isSoftwareGl: boolean };
  mesh.castShadow = !isSoftwareGl;
  mesh.receiveShadow = !isSoftwareGl;
  mesh.renderOrder = props.skinOpacity < 0.99 ? 3 : 0;
  mesh.frustumCulled = false;

  // Quad-only wireframe: share the dynamic position attribute with the skin surface, with
  // line-segment indices that skip each paired triangle's shared diagonal.
  const wireGeo = new THREE.BufferGeometry();
  wireGeo.setAttribute('position', posAttr);
  wireGeo.setIndex(new THREE.BufferAttribute(buildQuadWireSegmentIndices(indices), 1));
  wireGeo.computeBoundingSphere();
  const wireMesh = new THREE.LineSegments(wireGeo, sr.skinWireMat);
  wireMesh.renderOrder = 4;
  wireMesh.frustumCulled = false;
  wireMesh.visible = Boolean(
    props.skinWireframe || (props.mode === 'inspect' && props.inspectWireframe),
  );

  const activePose = evaluateActivePoseForRuntime(sr, props);
  if (activePose) {
    deformSkinMesh(
      props.unifiedSkin,
      activePose.boneSkinMatrices,
      sr.simBuffers.voxelDisp,
      posBuf,
      normBuf,
      true,
    );
    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
  }

  sr.skinGroup.add(mesh);
  sr.skinGroup.add(wireMesh);
  sr.skinMesh = mesh;
  sr.skinWireMesh = wireMesh;
  sr.skinPosBuffer = posBuf;
  sr.skinNormBuffer = normBuf;
  sr.skinColorAttr = colorAttr;

  if (props.mode === 'inspect') {
    const boneIdx = Math.max(0, sr.boneIndexById.get(props.inspectBoneId ?? 'b_thighL') ?? 0);
    updateSkinInspectColorBuffer(
      props.unifiedSkin,
      props.inspectMode ?? 'heatmap',
      boneIdx,
      colorAttr,
    );
  } else if (props.mode === 'swing') {
    const activeBuf =
      props.fatSolver === 'legacy' && sr.legacySimBuffers ? sr.legacySimBuffers : sr.simBuffers;
    const effectiveJiggle =
      sr.variant === 'runner'
        ? props.runSettings.jiggleScale * Math.pow(1 / Math.max(1, props.runSettings.speed), 1.25)
        : props.runSettings.jiggleScale;
    writeSwingHeatmapLinearRgb(
      props.unifiedSkin,
      activeBuf.voxelDisp,
      props.voxels,
      props.fatPhysics,
      effectiveJiggle,
      props.swingMetric ?? 'displacement',
      props.swingScaleMaxMm ?? 80,
      colorAttr.array as Float32Array,
      false,
    );
    colorAttr.needsUpdate = true;
  }
}

export function rebuildFasciaMeshForRuntime(
  sr: AnatomyViewportSceneRuntime,
  props: Viewport3DProps,
): void {
  if (sr.fasciaMesh) {
    sr.fasciaMesh.geometry.dispose();
    sr.fasciaGroup.remove(sr.fasciaMesh);
    sr.fasciaMesh = null;
    sr.fasciaPosBuffer = null;
    sr.fasciaNormBuffer = null;
  }

  const fasciaData = props.unifiedFascia;
  if (!fasciaData) return;

  const posBuf = new Float32Array(fasciaData.restPositions);
  const normBuf = new Float32Array(fasciaData.restNormals);
  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(posBuf, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(normBuf, 3);
  normAttr.setUsage(THREE.DynamicDrawUsage);

  geo.setAttribute('position', posAttr);
  geo.setAttribute('normal', normAttr);
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(fasciaData.colors), 3));
  geo.setIndex(new THREE.BufferAttribute(fasciaData.indices, 1));
  geo.computeBoundingSphere();

  const mesh = new THREE.Mesh(geo, sr.fasciaMat);
  mesh.renderOrder = 2;
  mesh.frustumCulled = false;

  const activePose = evaluateActivePoseForRuntime(sr, props);
  if (activePose) {
    deformFasciaMesh(
      fasciaData,
      activePose.boneSkinMatrices,
      sr.muscleSimBuffers,
      null,
      posBuf,
      normBuf,
      true,
    );
    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
  }

  sr.fasciaGroup.add(mesh);
  sr.fasciaMesh = mesh;
  sr.fasciaPosBuffer = posBuf;
  sr.fasciaNormBuffer = normBuf;
}

export function syncSkinCageTransforms(
  group: THREE.Group,
  boneSkinMatrices: Float32Array | null,
): void {
  for (let i = 0; i < group.children.length; i++) {
    const ch = group.children[i];
    const boneIdx = ch.userData.boneIndex as number | undefined;
    if (boneSkinMatrices && boneIdx !== undefined && boneIdx >= 0) {
      ch.matrix.fromArray(boneSkinMatrices, boneIdx * 16);
    } else {
      ch.matrix.identity();
    }
    ch.matrixWorldNeedsUpdate = true;
  }
}

export function rebuildSkinCageLinesForRuntime(
  sr: AnatomyViewportSceneRuntime,
  props: Pick<Viewport3DProps, 'joints' | 'bodyFat' | 'mode' | 'runSettings' | 'staticPose'>,
): void {
  while (sr.skinCageGroup.children.length > 0) {
    const ch = sr.skinCageGroup.children[0] as THREE.Mesh | THREE.LineSegments;
    ch.geometry.dispose();
    if (Array.isArray(ch.material)) {
      ch.material.forEach((m) => m.dispose());
    } else {
      (ch.material as THREE.Material).dispose();
    }
    sr.skinCageGroup.remove(ch);
  }

  const adhesionLines = buildAdhesionPreviewLines(props.joints, props.bodyFat);
  if (adhesionLines.length > 0) {
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute('position', new THREE.BufferAttribute(adhesionLines, 3));
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
    });
    const lines = new THREE.LineSegments(lineGeo, lineMat);
    lines.renderOrder = 4;
    lines.matrixAutoUpdate = false;
    lines.userData.boneIndex = sr.boneIndexById.get('b_pelvisL') ?? 0;
    sr.skinCageGroup.add(lines);
  }

  const activePose = evaluateActivePoseForRuntime(sr, props);
  syncSkinCageTransforms(sr.skinCageGroup, activePose ? activePose.boneSkinMatrices : null);
}

export function rebuildFatVoxelsForRuntime(
  sr: AnatomyViewportSceneRuntime,
  props: Viewport3DProps,
): void {
  if (sr.voxelInstanced) {
    sr.voxelInstanced.geometry.dispose();
    (sr.voxelInstanced.material as THREE.Material).dispose();
    sr.voxelGroup.remove(sr.voxelInstanced);
    sr.voxelInstanced = null;
  }

  const voxels = props.voxels;
  sr.simBuffers = createFatSimBuffers(voxels, props.bones);
  rebuildSimulationsForRuntime(sr, voxels, props.fatSolver);
  sr.tissueSettling = false;
  if (voxels.length === 0) return;

  const boxSize = props.voxelPitch * 0.76;
  const geo = new THREE.BoxGeometry(boxSize, boxSize, boxSize);
  const fatOpacity = props.fatOpacity ?? getModeDefaultFatOpacity(props.mode);
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.44,
    metalness: 0.04,
    transparent: fatOpacity < 0.99,
    opacity: fatOpacity,
    depthWrite: fatOpacity >= 0.95,
  });
  const inst = new THREE.InstancedMesh(geo, mat, voxels.length);
  inst.renderOrder = 1;
  inst.frustumCulled = false;

  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  const pose = evaluateActivePoseForRuntime(sr, props);

  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    let wx = v.x;
    let wy = v.y;
    let wz = v.z;
    if (pose) {
      const b1 = v.boneIndex * 16;
      const m = pose.boneSkinMatrices;
      const lx = v.localPos[0], ly = v.localPos[1], lz = v.localPos[2];
      const x1 = m[b1] * lx + m[b1 + 4] * ly + m[b1 + 8] * lz + m[b1 + 12];
      const y1 = m[b1 + 1] * lx + m[b1 + 5] * ly + m[b1 + 9] * lz + m[b1 + 13];
      const z1 = m[b1 + 2] * lx + m[b1 + 6] * ly + m[b1 + 10] * lz + m[b1 + 14];
      if (v.primaryBoneWeight < 0.999 && v.secondaryBoneIndex !== v.boneIndex) {
        const b2 = v.secondaryBoneIndex * 16;
        const w1 = v.primaryBoneWeight;
        const w2 = 1 - w1;
        wx = x1 * w1 + (m[b2] * lx + m[b2 + 4] * ly + m[b2 + 8] * lz + m[b2 + 12]) * w2;
        wy = y1 * w1 + (m[b2 + 1] * lx + m[b2 + 5] * ly + m[b2 + 9] * lz + m[b2 + 13]) * w2;
        wz = z1 * w1 + (m[b2 + 2] * lx + m[b2 + 6] * ly + m[b2 + 10] * lz + m[b2 + 14]) * w2;
      } else {
        wx = x1;
        wy = y1;
        wz = z1;
      }
      sr.simBuffers.voxelWorldPos[i * 3] = wx;
      sr.simBuffers.voxelWorldPos[i * 3 + 1] = wy;
      sr.simBuffers.voxelWorldPos[i * 3 + 2] = wz;
      if (sr.legacySimBuffers) {
        sr.legacySimBuffers.voxelWorldPos[i * 3] = wx;
        sr.legacySimBuffers.voxelWorldPos[i * 3 + 1] = wy;
        sr.legacySimBuffers.voxelWorldPos[i * 3 + 2] = wz;
      }
    }
    dummy.position.set(wx, wy, wz);
    dummy.updateMatrix();
    inst.setMatrixAt(i, dummy.matrix);

    const [r, g, b] = stiffnessToRgb(v.stiffness);
    color.setRGB(r, g, b, THREE.SRGBColorSpace);
    inst.setColorAt(i, color);
  }

  inst.instanceMatrix.needsUpdate = true;
  if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  inst.computeBoundingSphere();

  sr.voxelGroup.add(inst);
  sr.voxelInstanced = inst;
}
