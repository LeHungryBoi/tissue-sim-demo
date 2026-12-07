import * as THREE from 'three';
import type { MutableRefObject } from 'react';
import {
  paintVoxelsWithSphereBrush,
  stiffnessToRgb,
  type ActivePokeInput,
  type Vec3,
} from '../anatomy';
import type { Viewport3DProps } from './viewportTypes';

interface PaintAtHitOptions<
  TScene extends { voxelInstanced: THREE.InstancedMesh | null; voxelStiffnessDirty?: boolean },
> {
  propsRef: MutableRefObject<Viewport3DProps>;
  sceneRefs: MutableRefObject<TScene | null>;
  hit: { point: Vec3; normal: Vec3 };
  requestRender: () => void;
  lastPaintStatsTimeRef: { current: number };
}

export function paintVoxelsAtHit<
  TScene extends { voxelInstanced: THREE.InstancedMesh | null; voxelStiffnessDirty?: boolean },
>({
  propsRef, sceneRefs, hit, requestRender, lastPaintStatsTimeRef,
}: PaintAtHitOptions<TScene>): void {
  const sr = sceneRefs.current;
  if (!sr?.voxelInstanced) return;
  const { voxels, brush, stiffnessMemoryRef, onBrushPainted } = propsRef.current;
  const changed = paintVoxelsWithSphereBrush(voxels, hit.point, hit.normal, brush, stiffnessMemoryRef.current);
  if (changed.length === 0) return;
  sr.voxelStiffnessDirty = true;
  const tmpColor = new THREE.Color();
  for (const index of changed) {
    const [r, g, b] = stiffnessToRgb(voxels[index].stiffness);
    tmpColor.setRGB(r, g, b, THREE.SRGBColorSpace);
    sr.voxelInstanced.setColorAt(index, tmpColor);
  }
  if (sr.voxelInstanced.instanceColor) sr.voxelInstanced.instanceColor.needsUpdate = true;
  requestRender();
  const now = performance.now();
  if (now - lastPaintStatsTimeRef.current > 110) {
    lastPaintStatsTimeRef.current = now;
    onBrushPainted();
  }
}

export function setInteractivePoke<TScene extends { tissueSettling: boolean }>(
  hit: { point: Vec3; normal: Vec3 },
  force: number,
  interactivePokeRef: MutableRefObject<ActivePokeInput | null>,
  sceneRefs: MutableRefObject<TScene | null>,
  requestRender: () => void,
): void {
  const dir: Vec3 = [-hit.normal[0], -hit.normal[1], -hit.normal[2]];
  interactivePokeRef.current = {
    active: true, worldPos: hit.point, dir,
    probePos: [
      hit.point[0] + dir[0] * force * 0.75,
      hit.point[1] + dir[1] * force * 0.75,
      hit.point[2] + dir[2] * force * 0.75,
    ],
    radius: 0.085, depth: force,
  };
  if (sceneRefs.current) sceneRefs.current.tissueSettling = true;
  requestRender();
}
