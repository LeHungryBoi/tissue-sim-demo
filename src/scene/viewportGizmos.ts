/*
 * Purpose: Creates the brush gizmo and poke-probe 3D helper groups.
 * Inputs: None at creation; materials/geometry are built procedurally.
 * Outputs: BrushGizmoGroup and the poke probe THREE.Group.
 * To move or animate these helpers per frame, edit viewportHandles.ts; not this file.
 */
import * as THREE from 'three';

export interface BrushGizmoGroup {
  brushGroup: THREE.Group;
  brushOuterSphere: THREE.Mesh;
  brushWireSphere: THREE.Mesh;
  brushInnerSphere: THREE.Mesh;
  brushMirrorSphere: THREE.Mesh;
  brushSurfaceRing: THREE.Mesh;
  brushDepthLine: THREE.Line;
}

export function createBrushGizmoGroup(): BrushGizmoGroup {
  const brushGroup = new THREE.Group();
  brushGroup.visible = false;

  const sphereGeo = new THREE.SphereGeometry(1, 22, 16);
  const brushOuterSphere = new THREE.Mesh(
    sphereGeo,
    new THREE.MeshBasicMaterial({
      color: 0xe58a3c,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
      depthTest: false,
    }),
  );
  brushOuterSphere.renderOrder = 20;

  const brushWireSphere = new THREE.Mesh(
    new THREE.SphereGeometry(1, 14, 10),
    new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      wireframe: true,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
      depthTest: false,
    }),
  );
  brushWireSphere.renderOrder = 21;

  const brushInnerSphere = new THREE.Mesh(
    sphereGeo,
    new THREE.MeshBasicMaterial({
      color: 0xe58a3c,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      depthTest: false,
    }),
  );
  brushInnerSphere.renderOrder = 22;

  const brushMirrorSphere = new THREE.Mesh(
    new THREE.SphereGeometry(1, 12, 8),
    new THREE.MeshBasicMaterial({
      color: 0x94a3b8,
      wireframe: true,
      transparent: true,
      opacity: 0.32,
      depthWrite: false,
      depthTest: false,
    }),
  );
  brushMirrorSphere.renderOrder = 20;

  const brushSurfaceRing = new THREE.Mesh(
    new THREE.RingGeometry(0.011, 0.016, 24),
    new THREE.MeshBasicMaterial({
      color: 0xfef3c7,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
      depthTest: false,
    }),
  );
  brushSurfaceRing.renderOrder = 23;

  const depthLineGeo = new THREE.BufferGeometry();
  depthLineGeo.setAttribute(
    'position',
    new THREE.BufferAttribute(new Float32Array([0, 0, 0, 0, 0, 0]), 3),
  );
  const brushDepthLine = new THREE.Line(
    depthLineGeo,
    new THREE.LineBasicMaterial({
      color: 0xfef3c7,
      transparent: true,
      opacity: 0.9,
      depthTest: false,
    }),
  );
  brushDepthLine.renderOrder = 23;

  brushGroup.add(
    brushOuterSphere,
    brushWireSphere,
    brushInnerSphere,
    brushMirrorSphere,
    brushSurfaceRing,
    brushDepthLine,
  );

  return {
    brushGroup,
    brushOuterSphere,
    brushWireSphere,
    brushInnerSphere,
    brushMirrorSphere,
    brushSurfaceRing,
    brushDepthLine,
  };
}

export function createPokeProbeGroup(): THREE.Group {
  const pokeProbeGroup = new THREE.Group();
  pokeProbeGroup.visible = false;
  const probeSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.025, 20, 16),
    new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      roughness: 0.25,
      metalness: 0.35,
      emissive: new THREE.Color('#7c2d12'),
      emissiveIntensity: 0.4,
    }),
  );
  const probeRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.038, 0.0035, 10, 28),
    new THREE.MeshBasicMaterial({
      color: 0xfef3c7,
      transparent: true,
      opacity: 0.85,
    }),
  );
  const probeShaft = new THREE.Mesh(
    new THREE.CylinderGeometry(0.008, 0.01, 0.08, 12),
    new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.3,
      metalness: 0.65,
    }),
  );
  probeShaft.rotation.x = Math.PI / 2;
  probeShaft.position.z = -0.055;
  pokeProbeGroup.add(probeSphere, probeRing, probeShaft);
  return pokeProbeGroup;
}
