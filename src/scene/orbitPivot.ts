/*
 * Purpose: Resolves a Blender-style dynamic orbit pivot from the pointer against the visible body.
 * Inputs: AnatomyViewportSceneRuntime and pointer client coordinates.
 * Outputs: World-space pivot point (model hit or current body center); no scene mutation.
 * To change how orbit deltas are applied, edit blenderControls.ts / RunnerViewportControls.ts.
 */
import * as THREE from 'three';
import type { AnatomyViewportSceneRuntime } from '../components/viewportRuntimeTypes';

export interface OrbitPivotResult {
  point: THREE.Vector3;
  /** True when the pointer ray hit visible model geometry rather than empty space. */
  hitModel: boolean;
}

export type OrbitPivotResolver = (
  clientX: number,
  clientY: number,
) => OrbitPivotResult | null;

const FALLBACK_BODY_CENTER_Y = { editor: 0.64, runner: 0.7 } as const;

function isEffectivelyVisible(object: THREE.Object3D): boolean {
  let current: THREE.Object3D | null = object;
  while (current) {
    if (!current.visible) return false;
    current = current.parent;
  }
  return true;
}

function isRenderableMesh(mesh: THREE.Mesh): boolean {
  if (!isEffectivelyVisible(mesh)) return false;
  const material = mesh.material;
  if (Array.isArray(material)) {
    return material.some((m) => m.visible !== false && m.opacity > 0.01);
  }
  return material.visible !== false && material.opacity > 0.01;
}

/** Visible model layers only (no helper gizmos, grid, floor, shadow disc, or wire overlays). */
function collectModelTargets(sr: AnatomyViewportSceneRuntime): THREE.Object3D[] {
  const targets: THREE.Object3D[] = [];
  if (sr.fasciaMesh && isRenderableMesh(sr.fasciaMesh)) targets.push(sr.fasciaMesh);
  sr.muscleMeshes.forEach(({ mesh }) => {
    if (isRenderableMesh(mesh)) targets.push(mesh);
  });
  for (const child of sr.armatureGroup.children) {
    const mesh = child as THREE.Mesh;
    if ((mesh as unknown as { isMesh?: boolean }).isMesh && isRenderableMesh(mesh)) {
      targets.push(mesh);
    }
  }
  if (sr.voxelInstanced && isRenderableMesh(sr.voxelInstanced)) targets.push(sr.voxelInstanced);
  return targets;
}

/** Body center in world space, derived from the current skin bounds so proportions/root motion apply. */
function computeBodyCenter(sr: AnatomyViewportSceneRuntime, out: THREE.Vector3): THREE.Vector3 {
  const positions = sr.skinPosBuffer;
  if (positions && positions.length >= 3) {
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i + 2 < positions.length; i += 3) {
      const x = positions[i];
      const y = positions[i + 1];
      const z = positions[i + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    if (Number.isFinite(minX)) {
      out.set((minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5);
      const transformSource = sr.skinMesh ?? sr.skinGroup;
      transformSource.updateWorldMatrix(true, false);
      out.applyMatrix4(transformSource.matrixWorld);
      return out;
    }
  }

  out.set(0, FALLBACK_BODY_CENTER_Y[sr.variant], 0);
  if (sr.characterRoot) {
    sr.characterRoot.updateWorldMatrix(true, false);
    out.applyMatrix4(sr.characterRoot.matrixWorld);
  }
  return out;
}

export function createOrbitPivotResolver(sr: AnatomyViewportSceneRuntime): OrbitPivotResolver {
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();

  return (clientX: number, clientY: number): OrbitPivotResult | null => {
    const rect = sr.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    sr.camera.updateMatrixWorld();
    raycaster.setFromCamera(pointerNdc, sr.camera);

    const skinMesh = sr.skinMesh;
    if (skinMesh && isRenderableMesh(skinMesh)) {
      const skinHits = raycaster.intersectObject(skinMesh, false);
      if (skinHits.length > 0) return { point: skinHits[0].point.clone(), hitModel: true };
    }

    const modelHits = raycaster.intersectObjects(collectModelTargets(sr), false);
    if (modelHits.length > 0) return { point: modelHits[0].point.clone(), hitModel: true };

    return { point: computeBodyCenter(sr, new THREE.Vector3()), hitModel: false };
  };
}
