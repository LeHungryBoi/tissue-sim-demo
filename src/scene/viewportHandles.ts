/*
 * Purpose: Positions brush/poke gizmos and rebuilds editable handle meshes at runtime.
 * Inputs: AnatomyViewportSceneRuntime, Viewport3DProps, BrushSettings, hit point/normal.
 * Outputs: Mutated handle mesh transforms/material colors in the live scene.
 * To change gizmo geometry itself, edit viewportGizmos.ts; not this file.
 */
import * as THREE from 'three';
import { getMuscleStationFrames } from '../anatomy/muscles';
import { getSkinBranchFrames } from '../anatomy/skin';
import type { BrushSettings, EditMode, Vec3 } from '../anatomy/types';
import { computeBrushSphereCenter, stiffnessToRgb } from '../anatomy/voxelizer';
import type { AnatomyViewportSceneRuntime, HandleMeta } from '../components/viewportRuntimeTypes';
import type { Viewport3DProps } from '../components/viewportTypes';

export function updateBrushGizmoForRuntime(
  sr: AnatomyViewportSceneRuntime,
  mode: EditMode,
  brush: BrushSettings,
  hit: { point: Vec3; normal: Vec3 } | null,
): void {
  if (mode !== 'paint' || !hit) {
    sr.brushGroup.visible = false;
    return;
  }

  sr.brushGroup.visible = true;
  const center = computeBrushSphereCenter(hit.point, hit.normal, brush.depthMeters);
  const r = Math.max(0.008, brush.radiusMeters);
  const coreR = Math.max(0.003, r * (1 - brush.falloff));

  sr.brushOuterSphere.position.set(center[0], center[1], center[2]);
  sr.brushOuterSphere.scale.setScalar(r);

  sr.brushWireSphere.position.set(center[0], center[1], center[2]);
  sr.brushWireSphere.scale.setScalar(r);

  sr.brushInnerSphere.position.set(center[0], center[1], center[2]);
  sr.brushInnerSphere.scale.setScalar(coreR);
  sr.brushInnerSphere.visible = brush.falloff < 0.98;

  const [cr, cg, cb] =
    brush.polarity === 'reset'
      ? [0.45, 0.72, 0.92]
      : brush.polarity === 'smooth'
        ? [0.42, 0.85, 0.68]
        : stiffnessToRgb(brush.targetStiffness);
  (sr.brushOuterSphere.material as THREE.MeshBasicMaterial).color.setRGB(
    cr,
    cg,
    cb,
    THREE.SRGBColorSpace,
  );
  (sr.brushWireSphere.material as THREE.MeshBasicMaterial).color.setRGB(
    Math.min(1, cr + 0.18),
    Math.min(1, cg + 0.18),
    Math.min(1, cb + 0.18),
    THREE.SRGBColorSpace,
  );
  (sr.brushInnerSphere.material as THREE.MeshBasicMaterial).color.setRGB(
    cr,
    cg,
    cb,
    THREE.SRGBColorSpace,
  );

  sr.brushMirrorSphere.visible = brush.mirrorX;
  if (brush.mirrorX) {
    sr.brushMirrorSphere.position.set(-center[0], center[1], center[2]);
    sr.brushMirrorSphere.scale.setScalar(r);
  }

  sr.brushSurfaceRing.position.set(
    hit.point[0] + hit.normal[0] * 0.002,
    hit.point[1] + hit.normal[1] * 0.002,
    hit.point[2] + hit.normal[2] * 0.002,
  );
  sr.brushSurfaceRing.lookAt(
    new THREE.Vector3(
      hit.point[0] + hit.normal[0],
      hit.point[1] + hit.normal[1],
      hit.point[2] + hit.normal[2],
    ),
  );

  const linePos = sr.brushDepthLine.geometry.attributes.position as THREE.BufferAttribute;
  linePos.setXYZ(0, hit.point[0], hit.point[1], hit.point[2]);
  linePos.setXYZ(1, center[0], center[1], center[2]);
  linePos.needsUpdate = true;
  sr.brushDepthLine.visible = brush.depthMeters > 0.002;
}

export function rebuildHandleMeshesForRuntime(
  sr: AnatomyViewportSceneRuntime,
  props: Pick<Viewport3DProps, 'mode' | 'muscles' | 'skinBranches' | 'selectedMuscleId' | 'selection'>,
): void {
  while (sr.handleGroup.children.length > 0) {
    const ch = sr.handleGroup.children[0] as THREE.Mesh;
    ch.geometry.dispose();
    (ch.material as THREE.Material).dispose();
    sr.handleGroup.remove(ch);
  }
  sr.handleMeshes = [];

  const sphereGeo = new THREE.SphereGeometry(1, 10, 8);

  if (props.mode === 'muscle') {
    const targetMuscle = props.muscles.find((m) => m.id === props.selectedMuscleId);
    if (targetMuscle) {
      const frames = getMuscleStationFrames(targetMuscle);
      frames.forEach((f, sIdx) => {
        const isCenterSel =
          props.selection?.kind === 'muscle' &&
          props.selection.ownerId === targetMuscle.id &&
          props.selection.stationIndex === sIdx &&
          props.selection.nodeIndex === -1;

        const cMesh = new THREE.Mesh(
          sphereGeo,
          new THREE.MeshBasicMaterial({ color: isCenterSel ? 0xffffff : 0xfef08a }),
        );
        cMesh.position.set(f.center[0], f.center[1], f.center[2]);
        cMesh.scale.setScalar(isCenterSel ? 0.014 : 0.011);
        cMesh.userData = {
          kind: 'muscle',
          ownerId: targetMuscle.id,
          stationIndex: sIdx,
          nodeIndex: -1,
        } satisfies HandleMeta;
        sr.handleGroup.add(cMesh);
        sr.handleMeshes.push(cMesh);

        for (let nIdx = 0; nIdx < 4; nIdx++) {
          const isNodeSel =
            props.selection?.kind === 'muscle' &&
            props.selection.ownerId === targetMuscle.id &&
            props.selection.stationIndex === sIdx &&
            props.selection.nodeIndex === nIdx;

          const nPos = f.nodePositions[nIdx];
          const nMesh = new THREE.Mesh(
            sphereGeo,
            new THREE.MeshBasicMaterial({ color: isNodeSel ? 0xffffff : 0xe58a3c }),
          );
          nMesh.position.set(nPos[0], nPos[1], nPos[2]);
          nMesh.scale.setScalar(isNodeSel ? 0.012 : 0.0085);
          nMesh.userData = {
            kind: 'muscle',
            ownerId: targetMuscle.id,
            stationIndex: sIdx,
            nodeIndex: nIdx,
          } satisfies HandleMeta;
          sr.handleGroup.add(nMesh);
          sr.handleMeshes.push(nMesh);
        }
      });
    }
  } else if (props.mode === 'skin') {
    for (const branch of props.skinBranches) {
      const frames = getSkinBranchFrames(branch);
      frames.forEach((f, rIdx) => {
        f.nodePositions.forEach((nPos, nIdx) => {
          const isSel =
            props.selection?.kind === 'skin' &&
            props.selection.ownerId === branch.id &&
            props.selection.stationIndex === rIdx &&
            props.selection.nodeIndex === nIdx;
          const nMesh = new THREE.Mesh(
            sphereGeo,
            new THREE.MeshBasicMaterial({
              color: isSel ? 0xffffff : nIdx >= 4 ? 0x7dd3fc : 0x38bdf8,
            }),
          );
          nMesh.position.set(nPos[0], nPos[1], nPos[2]);
          nMesh.scale.setScalar(isSel ? 0.0155 : 0.0115);
          nMesh.userData = {
            kind: 'skin',
            ownerId: branch.id,
            stationIndex: rIdx,
            nodeIndex: nIdx,
          } satisfies HandleMeta;
          sr.handleGroup.add(nMesh);
          sr.handleMeshes.push(nMesh);
        });
      });
    }
  }
}
