/*
 * Purpose: Shared helpers for authoring muscle presets (mirroring, bilateral pairs).
 * Inputs: MuscleStation[] and left-side MuscleDef templates.
 * Outputs: Mirrored/bilateral MuscleDef values used by the preset modules.
 * To compose the full template list, edit musclePresets.ts; not this helper file.
 */
import type { MuscleDef, MuscleRegion, MuscleStation } from './types';

export function mirrorStations(stations: MuscleStation[]): MuscleStation[] {
  return stations.map((s) => ({
    center: [-s.center[0], s.center[1], s.center[2]],
    frontRef: [-s.frontRef[0], s.frontRef[1], s.frontRef[2]],
    radii: [s.radii[0], s.radii[1], s.radii[3], s.radii[2]],
  }));
}

export function makeBilateralPair(
  baseId: string,
  baseName: string,
  group: 'torso' | 'arm' | 'leg',
  region: MuscleRegion,
  boneIdL: string,
  boneIdR: string,
  leftStations: MuscleStation[],
  distalBoneIdL?: string,
  distalBoneIdR?: string,
): [MuscleDef, MuscleDef] {
  return [
    {
      id: `${baseId}_L`,
      name: `Left ${baseName}`,
      side: 'L',
      mirrorId: `${baseId}_R`,
      group,
      region,
      boneId: boneIdL,
      ...(distalBoneIdL ? { distalBoneId: distalBoneIdL } : {}),
      stations: leftStations,
    },
    {
      id: `${baseId}_R`,
      name: `Right ${baseName}`,
      side: 'R',
      mirrorId: `${baseId}_L`,
      group,
      region,
      boneId: boneIdR,
      ...(distalBoneIdR ? { distalBoneId: distalBoneIdR } : {}),
      stations: mirrorStations(leftStations),
    },
  ];
}

export function makeMidlineMuscle(
  id: string,
  name: string,
  group: 'torso' | 'arm' | 'leg',
  region: MuscleRegion,
  boneId: string,
  stations: MuscleStation[],
  distalBoneId?: string,
): MuscleDef {
  return {
    id,
    name,
    side: 'C',
    group,
    region,
    boneId,
    ...(distalBoneId ? { distalBoneId } : {}),
    stations,
  };
}
