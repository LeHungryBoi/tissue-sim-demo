import * as THREE from 'three';
import {
  computeInspectVertexColors,
  findClosestVertexInTriangle,
  type SkinInspectMode,
  type UnifiedSkinMeshData,
  type Vec3,
} from '../anatomy';

/** Write inspect vertex colors into a Three.js BufferAttribute using linear RGB conversion. */
export function updateSkinInspectColorBuffer(
  skinData: UnifiedSkinMeshData,
  inspectMode: SkinInspectMode,
  selectedBoneIndex: number,
  colorAttr: THREE.BufferAttribute,
): void {
  const srgb = computeInspectVertexColors(skinData, inspectMode, selectedBoneIndex);
  const arr = colorAttr.array as Float32Array;
  const count = Math.min(arr.length, srgb.length);
  const c = new THREE.Color();
  for (let i = 0; i < count; i += 3) {
    c.setRGB(srgb[i], srgb[i + 1], srgb[i + 2], THREE.SRGBColorSpace);
    arr[i] = c.r;
    arr[i + 1] = c.g;
    arr[i + 2] = c.b;
  }
  colorAttr.needsUpdate = true;
}

/** Synchronize skin material appearance between natural PBR skin, grey clay skin, Weight Inspect, and wireframe overlay. */
export function syncSkinMaterialForMode(
  skinMat: THREE.MeshPhysicalMaterial,
  skinWireMat: THREE.LineBasicMaterial,
  skinWireMesh: THREE.LineSegments | null,
  isInspect: boolean,
  greySkin: boolean,
  skinOpacity: number,
  skinBumpScale?: number,
  showWireframe?: boolean,
): void {
  skinMat.vertexColors = isInspect;
  skinMat.wireframe = false;
  if (isInspect) {
    skinMat.color.setHex(0xffffff);
    skinMat.roughness = 0.68;
    skinMat.clearcoat = 0.0;
    skinMat.sheen = 0.0;
    skinMat.bumpScale = 0.0;
  } else if (greySkin) {
    skinMat.color.set('#8c93a0');
    skinMat.roughness = 0.66;
    skinMat.clearcoat = 0.0;
    skinMat.sheen = 0.0;
    skinMat.bumpScale = 0.0;
  } else {
    skinMat.color.set('#bc876e');
    skinMat.roughness = 0.38;
    skinMat.clearcoat = 0.12;
    skinMat.sheen = 0.25;
    skinMat.bumpScale = skinBumpScale ?? 0.0004;
  }
  skinMat.transparent = skinOpacity < 0.99;
  skinMat.opacity = skinOpacity;
  skinMat.depthWrite = skinOpacity >= 0.95;
  skinMat.needsUpdate = true;

  skinWireMat.color.set(isInspect ? '#e2e8f0' : greySkin ? '#1e293b' : '#0f172a');
  skinWireMat.opacity = isInspect ? 0.24 : 0.30;
  skinWireMat.needsUpdate = true;
  if (skinWireMesh) {
    skinWireMesh.visible = Boolean(showWireframe);
  }
}

/** Raycast against deformed skinMesh in NDC and return the closest triangle vertex index. */
export function pickClosestSkinVertexAtClientPos(
  clientX: number,
  clientY: number,
  domElement: HTMLElement,
  camera: THREE.Camera,
  skinMesh: THREE.Mesh | null,
  skinPosBuffer: Float32Array | null,
  raycaster: THREE.Raycaster,
  characterRoot?: THREE.Object3D,
): number | null {
  if (!skinMesh || !skinPosBuffer) return null;
  const rect = domElement.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const ndc = new THREE.Vector2(
    ((clientX - rect.left) / rect.width) * 2 - 1,
    -((clientY - rect.top) / rect.height) * 2 + 1,
  );
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObject(skinMesh, false);
  if (hits.length === 0) return null;

  const h = hits[0];
  const face = h.face;
  if (!face) return null;
  const localPt = characterRoot ? characterRoot.worldToLocal(h.point.clone()) : h.point;
  const hitPos: Vec3 = [localPt.x, localPt.y, localPt.z];
  return findClosestVertexInTriangle(hitPos, skinPosBuffer, [face.a, face.b, face.c]);
}
