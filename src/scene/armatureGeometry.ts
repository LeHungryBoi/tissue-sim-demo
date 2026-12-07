/*
 * Purpose: Builds osteological long-bone/plate geometries and the full armature mesh set.
 * Inputs: Radial segment counts, SkeletonJoint[]/SkeletonBone[] dimensions.
 * Outputs: THREE.LatheGeometry/BufferGeometry parts and merged osteology meshes.
 * To change ribcage/pelvis/spine builders, edit osteologyBuilders.ts; not this file.
 */
import * as THREE from 'three';
import {
  BASE_SHOULDER_Y,
  BASE_SPINE_THORAX_Z,
  inferSkeletonFrameFromJoints,
} from '../anatomy/skeleton';
import type { SkeletonJoint, Vec3 } from '../anatomy/types';
import {
  createCervicalOsteologyGeometry,
  createLumbarOsteologyGeometry,
  createPelvisOsteologyGeometry,
  createRibcageOsteologyGeometry,
  mergeOsteologyGeometries,
  scaleZAround,
} from './osteologyBuilders';

export {
  createCervicalOsteologyGeometry,
  createLumbarOsteologyGeometry,
  createPelvisOsteologyGeometry,
  createRibcageOsteologyGeometry,
};

/**
 * Creates a unit-height (`y in [-0.5, 0.5]`, nominal shaft radius 1.0) osteological long-bone
 * LatheGeometry profile with flared proximal/distal epiphyses and a tapered diaphysis shaft.
 * Directly drop-in compatible with `(position = midpoint, scale = [bone.radius, len, bone.radius])`.
 */
export function createOsteologicalBoneGeometry(radialSegments = 14): THREE.LatheGeometry {
  const profile: THREE.Vector2[] = [
    new THREE.Vector2(0.0, -0.5),
    new THREE.Vector2(0.85, -0.49),
    new THREE.Vector2(1.38, -0.43),
    new THREE.Vector2(1.24, -0.36),
    new THREE.Vector2(0.86, -0.26),
    new THREE.Vector2(0.76, -0.10),
    new THREE.Vector2(0.74, 0.0),
    new THREE.Vector2(0.76, 0.10),
    new THREE.Vector2(0.86, 0.26),
    new THREE.Vector2(1.26, 0.36),
    new THREE.Vector2(1.40, 0.43),
    new THREE.Vector2(0.85, 0.49),
    new THREE.Vector2(0.0, 0.5),
  ];
  const geo = new THREE.LatheGeometry(profile, radialSegments);
  geo.computeVertexNormals();
  return geo;
}

/** Anatomical S-curved clavicle in REST BODY SPACE (`b_clavL/R`). */
export function createClavicleOsteologyGeometry(
  side: 'L' | 'R',
  sternumPos: Vec3,
  acPos: Vec3,
  rScale = 1.0,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const sc = 0.55 + 0.45 * rScale;
  const spanX = Math.abs(acPos[0] - sternumPos[0]);
  const startX = sternumPos[0] + sign * 0.016 * sc;
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(startX, sternumPos[1] + 0.008, sternumPos[2] - 0.002),
    new THREE.Vector3(sternumPos[0] + sign * spanX * 0.37, sternumPos[1] + 0.020, sternumPos[2] + 0.006),
    new THREE.Vector3(sternumPos[0] + sign * spanX * 0.68, acPos[1] + 0.002, (sternumPos[2] + acPos[2]) * 0.5 - 0.014),
    new THREE.Vector3(acPos[0], acPos[1], acPos[2]),
  ]);
  const shaft = new THREE.TubeGeometry(curve, 12, 0.0072 * sc, 7, false);
  const sternalEnd = new THREE.SphereGeometry(0.010 * sc, 8, 6);
  sternalEnd.translate(startX, sternumPos[1] + 0.008, sternumPos[2] - 0.002);
  const acEnd = new THREE.SphereGeometry(0.0095 * sc, 8, 6);
  acEnd.translate(acPos[0], acPos[1], acPos[2]);
  return mergeOsteologyGeometries([shaft, sternalEnd, acEnd]);
}

/**
 * Unilateral scapula plate with scapular spine, acromion shelf, glenoid rim, and anterior
 * coracoid process in REST BODY SPACE (`b_scapL/R`), anchored directly to `clavicle` & `shoulder` joints.
 */
export function createScapulaOsteologyGeometry(
  side: 'L' | 'R',
  clavPos?: Vec3,
  shoulderPos?: Vec3,
  ribScaleX = 1.0,
  ribScaleZ = 1.0,
  rScale = 1.0,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const parts: THREE.BufferGeometry[] = [];
  const sc = 0.55 + 0.45 * rScale;

  const acX = clavPos ? Math.abs(clavPos[0]) : 0.150;
  const shX = shoulderPos ? Math.abs(shoulderPos[0]) : 0.176;
  const shY = shoulderPos ? shoulderPos[1] : BASE_SHOULDER_Y;
  const shZ = shoulderPos ? shoulderPos[2] : -0.024;
  const yOff = shY - BASE_SHOULDER_Y;
  const zBack = scaleZAround(-0.072, BASE_SPINE_THORAX_Z, ribScaleZ);
  const zSpineMed = scaleZAround(-0.088, BASE_SPINE_THORAX_Z, ribScaleZ);

  const medX = Math.max(0.048, 0.064 * ribScaleX);
  const glenoidX = Math.max(medX + 0.04, shX - 0.016 * sc);
  const bladeCenterX = medX * 0.48 + glenoidX * 0.52;
  const bladeWidthScale = Math.max(0.75, (glenoidX - medX) / (0.160 - 0.064));

  const blade = new THREE.ConeGeometry(0.056, 0.136, 8);
  blade.scale(0.95 * bladeWidthScale, 1.0, 0.22 * sc);
  blade.rotateX(Math.PI + 0.15);
  blade.rotateZ(sign * 0.16);
  blade.rotateY(sign * -0.26);
  blade.translate(sign * bladeCenterX, 1.338 + yOff, zBack);
  parts.push(blade);

  // Scapular spine -> acromion shelf bridging medial border directly onto AC/glenohumeral joint
  const spine = new THREE.CatmullRomCurve3([
    new THREE.Vector3(sign * medX, 1.384 + yOff, zSpineMed),
    new THREE.Vector3(sign * acX, 1.408 + yOff, clavPos ? clavPos[2] - 0.006 : -0.036),
    new THREE.Vector3(sign * shX, 1.392 + yOff, shZ + 0.004),
  ]);
  parts.push(new THREE.TubeGeometry(spine, 8, 0.0082 * sc, 6, false));

  // Anterior coracoid process (origin for short head biceps, coracobrachialis, pec minor)
  const corX = Math.max(medX + 0.03, shX - 0.030 * sc);
  const coracoid = new THREE.CatmullRomCurve3([
    new THREE.Vector3(sign * corX, 1.388 + yOff, shZ - 0.008),
    new THREE.Vector3(sign * corX, 1.390 + yOff, shZ + 0.016),
    new THREE.Vector3(sign * (corX + 0.006), 1.378 + yOff, shZ + 0.028),
  ]);
  parts.push(new THREE.TubeGeometry(coracoid, 6, 0.0058 * sc, 6, false));

  // Glenoid neck / socket rim aligned to humeral head
  const glenoid = new THREE.CylinderGeometry(0.015 * sc, 0.013 * sc, 0.016 * sc, 8);
  glenoid.rotateZ(sign * Math.PI * 0.48);
  glenoid.translate(sign * glenoidX, shY, shZ - 0.004);
  parts.push(glenoid);

  return mergeOsteologyGeometries(parts);
}

/**
 * Paired forearm osteology: lateral Radius (head + bowed shaft + distal styloid) and
 * medial Ulna (olecranon process + coronoid + shaft + distal head) (`b_forearmL/R`).
 */
export function createForearmRadiusUlnaGeometry(
  side: 'L' | 'R',
  elbowPos: Vec3,
  wristPos: Vec3,
  rScale = 1.0,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const sc = 0.55 + 0.45 * rScale;
  const parts: THREE.BufferGeometry[] = [];
  const ex = elbowPos[0], ey = elbowPos[1], ez = elbowPos[2];
  const wx = wristPos[0], wy = wristPos[1], wz = wristPos[2];
  const mx = (ex + wx) * 0.5;
  const my = (ey + wy) * 0.5;
  const mz = (ez + wz) * 0.5;

  // Lateral Radius (thinner proximally at radial head, flared distally at wrist)
  const radCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(ex + sign * 0.011 * sc, ey - 0.008, ez + 0.004),
    new THREE.Vector3(mx + sign * 0.015 * sc, my, mz + 0.006),
    new THREE.Vector3(wx + sign * 0.013 * sc, wy + 0.004, wz + 0.006),
  ]);
  parts.push(new THREE.TubeGeometry(radCurve, 10, 0.0058 * sc, 7, false));

  const radHead = new THREE.CylinderGeometry(0.009 * sc, 0.008 * sc, 0.012, 8);
  radHead.translate(ex + sign * 0.011 * sc, ey - 0.008, ez + 0.004);
  parts.push(radHead);

  const radDistal = new THREE.SphereGeometry(0.0105 * sc, 8, 6);
  radDistal.scale(1.15, 0.9, 0.85);
  radDistal.translate(wx + sign * 0.013 * sc, wy + 0.004, wz + 0.006);
  parts.push(radDistal);

  // Medial Ulna (flared proximally at olecranon hook, thinner distally at ulnar head)
  const ulnaCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(ex - sign * 0.009 * sc, ey + 0.016, ez - 0.012 * sc),
    new THREE.Vector3(ex - sign * 0.011 * sc, ey - 0.012, ez - 0.006 * sc),
    new THREE.Vector3(mx - sign * 0.012 * sc, my, mz - 0.006 * sc),
    new THREE.Vector3(wx - sign * 0.012 * sc, wy + 0.006, wz - 0.004 * sc),
  ]);
  parts.push(new THREE.TubeGeometry(ulnaCurve, 11, 0.0056 * sc, 7, false));

  const olecranon = new THREE.SphereGeometry(0.0115 * sc, 8, 6);
  olecranon.scale(0.95, 1.25, 1.1);
  olecranon.translate(ex - sign * 0.009 * sc, ey + 0.012, ez - 0.012 * sc);
  parts.push(olecranon);

  const ulnaHead = new THREE.SphereGeometry(0.0075 * sc, 8, 6);
  ulnaHead.translate(wx - sign * 0.012 * sc, wy + 0.006, wz - 0.004 * sc);
  parts.push(ulnaHead);

  return mergeOsteologyGeometries(parts);
}

/** Proximal femur greater trochanter & femoral neck contour (`b_thighL/R`). */
export function createFemurProximalGeometry(
  side: 'L' | 'R',
  hipPos: Vec3,
  rScale = 1.0,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const sc = 0.55 + 0.45 * rScale;
  const hx = hipPos[0], hy = hipPos[1], hz = hipPos[2];
  const neck = new THREE.CatmullRomCurve3([
    new THREE.Vector3(hx, hy, hz),
    new THREE.Vector3(hx + sign * 0.022 * sc, hy - 0.014, hz - 0.004),
    new THREE.Vector3(hx + sign * 0.032 * sc, hy - 0.026, hz - 0.008),
  ]);
  const neckMesh = new THREE.TubeGeometry(neck, 6, 0.011 * sc, 7, false);
  const trochanter = new THREE.SphereGeometry(0.017 * sc, 8, 7);
  trochanter.scale(0.9, 1.25, 0.95);
  trochanter.translate(hx + sign * 0.032 * sc, hy - 0.022, hz - 0.008);
  const lesser = new THREE.SphereGeometry(0.009 * sc, 7, 5);
  lesser.translate(hx + sign * 0.006 * sc, hy - 0.056, hz - 0.012);
  return mergeOsteologyGeometries([neckMesh, trochanter, lesser]);
}

/** Translucent pearlescent hyaline articular cartilage & meniscus material. */
export function createCartilageMaterial(): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: 0xcde3ef,
    roughness: 0.24,
    metalness: 0.04,
    transparent: true,
    opacity: 0.94,
  });
}

const _upAxis = new THREE.Vector3(0, 1, 0);

function computeUpAxisVec(from: Vec3, to: Vec3): Vec3 {
  const dx = from[0] - to[0];
  const dy = from[1] - to[1];
  const dz = from[2] - to[2];
  const len = Math.hypot(dx, dy, dz) || 1;
  return [dx / len, dy / len, dz / len];
}

function orientAndTranslateLocalParts(
  parts: THREE.BufferGeometry[],
  origin: Vec3,
  upAxis?: Vec3,
): THREE.BufferGeometry {
  const merged = mergeOsteologyGeometries(parts);
  if (upAxis) {
    const dir = new THREE.Vector3(upAxis[0], upAxis[1], upAxis[2]);
    if (dir.lengthSq() > 1e-8) {
      dir.normalize();
      merged.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(_upAxis, dir));
    }
  }
  merged.translate(origin[0], origin[1], origin[2]);
  return merged;
}

/** Procedural anatomical patella (inverted-shield sesamoid kneecap) in REST BODY SPACE (`b_thighL/R`). */
export function createPatellaOsteologyGeometry(
  kneePos: Vec3,
  rScale = 1.0,
  thighUpDir?: Vec3,
): THREE.BufferGeometry {
  const sc = 0.55 + 0.45 * rScale;
  const pz = 0.021 * sc;

  const baseBody = new THREE.SphereGeometry(0.0165 * sc, 12, 9);
  baseBody.scale(1.04, 0.98, 0.48);
  baseBody.translate(0, 0.003, pz);

  const apex = new THREE.ConeGeometry(0.0145 * sc, 0.022 * sc, 10);
  apex.scale(1.0, 1.0, 0.44);
  apex.rotateX(Math.PI + 0.08);
  apex.translate(0, -0.009, pz - 0.001 * sc);

  const anteriorRidge = new THREE.SphereGeometry(0.0105 * sc, 8, 6);
  anteriorRidge.scale(0.65, 1.32, 0.42);
  anteriorRidge.translate(0, 0, pz + 0.0038 * sc);

  return orientAndTranslateLocalParts([baseBody, apex, anteriorRidge], kneePos, thighUpDir);
}

/** Distal femur medial/lateral condyles, epicondylar flare & trochlear bridge (`b_thighL/R`). */
export function createKneeOsteologyGeometry(
  side: 'L' | 'R',
  kneePos: Vec3,
  rScale = 1.0,
  thighUpDir?: Vec3,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const sc = 0.55 + 0.45 * rScale;
  const parts: THREE.BufferGeometry[] = [];

  const medialCondyle = new THREE.SphereGeometry(0.0155 * sc, 10, 8);
  medialCondyle.scale(0.84, 1.06, 1.24);
  medialCondyle.translate(-sign * 0.0125 * sc, 0.010, -0.003 * sc);
  parts.push(medialCondyle);

  const lateralCondyle = new THREE.SphereGeometry(0.0160 * sc, 10, 8);
  lateralCondyle.scale(0.84, 1.10, 1.28);
  lateralCondyle.translate(sign * 0.0132 * sc, 0.011, -0.002 * sc);
  parts.push(lateralCondyle);

  const epicondylarFlare = new THREE.CylinderGeometry(0.0148 * sc, 0.0255 * sc, 0.030 * sc, 12);
  epicondylarFlare.scale(1.06, 1.0, 0.68);
  epicondylarFlare.translate(0, 0.024, -0.002 * sc);
  parts.push(epicondylarFlare);

  return orientAndTranslateLocalParts(parts, kneePos, thighUpDir);
}

/** Proximal tibia flared plateau, intercondylar eminence & tibial tuberosity (`b_shinL/R`). */
export function createTibialPlateauGeometry(
  side: 'L' | 'R',
  kneePos: Vec3,
  rScale = 1.0,
  shinUpDir?: Vec3,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const sc = 0.55 + 0.45 * rScale;
  const parts: THREE.BufferGeometry[] = [];

  const plateau = new THREE.CylinderGeometry(0.0265 * sc, 0.0145 * sc, 0.030 * sc, 12);
  plateau.scale(1.05, 1.0, 0.72);
  plateau.translate(0, -0.026, -0.002 * sc);
  parts.push(plateau);

  const medRim = new THREE.SphereGeometry(0.013 * sc, 8, 6);
  medRim.scale(1.0, 0.65, 1.12);
  medRim.translate(-sign * 0.0125 * sc, -0.016, -0.001 * sc);
  parts.push(medRim);

  const latRim = new THREE.SphereGeometry(0.013 * sc, 8, 6);
  latRim.scale(1.0, 0.65, 1.12);
  latRim.translate(sign * 0.0125 * sc, -0.016, -0.001 * sc);
  parts.push(latRim);

  const eminence = new THREE.CylinderGeometry(0.004 * sc, 0.007 * sc, 0.009 * sc, 6);
  eminence.translate(0, -0.010, -0.002 * sc);
  parts.push(eminence);

  const tuberosity = new THREE.SphereGeometry(0.0095 * sc, 8, 6);
  tuberosity.scale(0.85, 1.25, 0.85);
  tuberosity.translate(0, -0.032, 0.0115 * sc);
  parts.push(tuberosity);

  return orientAndTranslateLocalParts(parts, kneePos, shinUpDir);
}

/** Hyaline articular cartilage caps on distal femoral condyles, trochlea & posterior patella (`b_thighL/R`). */
export function createKneeFemoralCartilageGeometry(
  side: 'L' | 'R',
  kneePos: Vec3,
  rScale = 1.0,
  thighUpDir?: Vec3,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const sc = 0.55 + 0.45 * rScale;
  const parts: THREE.BufferGeometry[] = [];

  const medCap = new THREE.SphereGeometry(0.0154 * sc, 10, 8);
  medCap.scale(0.76, 0.86, 1.20);
  medCap.translate(-sign * 0.0125 * sc, 0.005, -0.0005 * sc);
  parts.push(medCap);

  const latCap = new THREE.SphereGeometry(0.0158 * sc, 10, 8);
  latCap.scale(0.76, 0.88, 1.24);
  latCap.translate(sign * 0.0132 * sc, 0.0055, 0.0005 * sc);
  parts.push(latCap);

  const trochlea = new THREE.CylinderGeometry(0.012 * sc, 0.012 * sc, 0.021 * sc, 10);
  trochlea.rotateZ(Math.PI / 2);
  trochlea.scale(1.0, 0.85, 0.72);
  trochlea.translate(0, 0.009, 0.009 * sc);
  parts.push(trochlea);

  const patellarFacet = new THREE.SphereGeometry(0.0125 * sc, 8, 6);
  patellarFacet.scale(0.92, 0.96, 0.24);
  patellarFacet.translate(0, -0.001, 0.015 * sc);
  parts.push(patellarFacet);

  return orientAndTranslateLocalParts(parts, kneePos, thighUpDir);
}

/** Medial & lateral C-shaped fibrocartilage menisci and tibial plateau articular pads (`b_shinL/R`). */
export function createKneeMenisciCartilageGeometry(
  side: 'L' | 'R',
  kneePos: Vec3,
  rScale = 1.0,
  shinUpDir?: Vec3,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const sc = 0.55 + 0.45 * rScale;
  const parts: THREE.BufferGeometry[] = [];

  // Medial C-shaped meniscus (open toward central intercondylar eminence)
  const medialMeniscus = new THREE.TorusGeometry(0.0124 * sc, 0.0034 * sc, 8, 16, Math.PI * 1.46);
  medialMeniscus.rotateX(Math.PI / 2);
  medialMeniscus.rotateY(sign > 0 ? Math.PI * 0.27 : -Math.PI * 0.73);
  medialMeniscus.scale(0.95, 0.78, 1.14);
  medialMeniscus.translate(-sign * 0.0126 * sc, -0.0085, -0.001 * sc);
  parts.push(medialMeniscus);

  // Lateral C-shaped meniscus (tighter O/C arc on lateral tibial plateau)
  const lateralMeniscus = new THREE.TorusGeometry(0.0120 * sc, 0.0036 * sc, 8, 16, Math.PI * 1.62);
  lateralMeniscus.rotateX(Math.PI / 2);
  lateralMeniscus.rotateY(sign > 0 ? -Math.PI * 0.81 : Math.PI * 0.19);
  lateralMeniscus.scale(0.96, 0.80, 1.12);
  lateralMeniscus.translate(sign * 0.0132 * sc, -0.0085, -0.001 * sc);
  parts.push(lateralMeniscus);

  // Thin hyaline articular cartilage discs beneath each meniscus
  for (const dir of [-1, 1]) {
    const pad = new THREE.CylinderGeometry(0.0124 * sc, 0.0124 * sc, 0.0030 * sc, 10);
    pad.scale(0.92, 1.0, 1.12);
    pad.translate(dir * sign * 0.0128 * sc, -0.0115, -0.0015 * sc);
    parts.push(pad);
  }

  return orientAndTranslateLocalParts(parts, kneePos, shinUpDir);
}

/** Procedural lateral fibula shaft, head & lateral malleolus (`b_shinL/R`). */
export function createFibulaOsteologyGeometry(
  side: 'L' | 'R',
  kneePos: Vec3,
  anklePos: Vec3,
  rScale = 1.0,
): THREE.BufferGeometry {
  const sign = side === 'L' ? 1 : -1;
  const sc = 0.55 + 0.45 * rScale;
  const shinUp = computeUpAxisVec(kneePos, anklePos);
  const shinLen = Math.hypot(
    kneePos[0] - anklePos[0],
    kneePos[1] - anklePos[1],
    kneePos[2] - anklePos[2],
  );
  const latX = sign * 0.022 * sc;
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(latX, -0.032, -0.012 * sc),
    new THREE.Vector3(latX * 0.92, -shinLen * 0.5, -0.012 * sc),
    new THREE.Vector3(latX * 0.85, -shinLen + 0.002, -0.007 * sc),
  ]);
  const shaft = new THREE.TubeGeometry(curve, 10, 0.0052 * sc, 6, false);
  const head = new THREE.SphereGeometry(0.0088 * sc, 8, 6);
  head.translate(latX, -0.032, -0.012 * sc);
  const malleolus = new THREE.SphereGeometry(0.0085 * sc, 8, 6);
  malleolus.translate(latX * 0.85, -shinLen + 0.002, -0.007 * sc);
  return orientAndTranslateLocalParts([shaft, head, malleolus], kneePos, shinUp);
}

/** Bone IDs represented by detailed osteology meshes instead of single stick cylinders. */
export const DETAILED_OSTEOLOGY_REPLACED_BONES = new Set<string>([
  'b_sternum',
  'b_clavL',
  'b_clavR',
  'b_forearmL',
  'b_forearmR',
  'b_neckCut',
]);

/** Shared helper building and attaching all anatomical osteology and cartilage meshes scaled to the active skeleton joints. */
export function buildAllOsteologyMeshes(
  joints: readonly SkeletonJoint[],
  boneIndexById: Map<string, number>,
  boneMat: THREE.Material,
  armatureGroup: THREE.Group,
  castShadow: boolean,
  cartilageMat?: THREE.Material,
): Array<{ mesh: THREE.Mesh; boneIndex: number }> {
  const entries: Array<{ mesh: THREE.Mesh; boneIndex: number }> = [];
  const jPos = (id: string, fallback: Vec3): Vec3 =>
    joints.find((j) => j.id === id)?.position ?? fallback;

  const sf = inferSkeletonFrameFromJoints(joints);
  const resolvedCartilageMat = cartilageMat ?? boneMat;

  const add = (
    geo: THREE.BufferGeometry,
    boneId: string,
    mat: THREE.Material = boneMat,
  ) => {
    const boneIndex = boneIndexById.get(boneId) ?? 0;
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = castShadow;
    mesh.receiveShadow = castShadow;
    mesh.matrixAutoUpdate = false;
    mesh.frustumCulled = false;
    armatureGroup.add(mesh);
    entries.push({ mesh, boneIndex });
  };

  const sternumTop = jPos('sternumTop', [0, 1.385, 0.056]);
  const clavL = jPos('clavicleL', [0.150, 1.410, -0.030]);
  const clavR = jPos('clavicleR', [-0.150, 1.410, -0.030]);
  const shL = jPos('shoulderL', [0.176, 1.372, -0.024]);
  const shR = jPos('shoulderR', [-0.176, 1.372, -0.024]);
  const elbowL = jPos('elbowL', [0.252, 1.088, -0.032]);
  const elbowR = jPos('elbowR', [-0.252, 1.088, -0.032]);
  const wristL = jPos('wristCutL', [0.304, 0.848, 0.014]);
  const wristR = jPos('wristCutR', [-0.304, 0.848, 0.014]);
  const hipL = jPos('hipL', [0.094, 0.868, -0.008]);
  const hipR = jPos('hipR', [-0.094, 0.868, -0.008]);
  const kneeL = jPos('kneeL', [0.084, 0.468, -0.012]);
  const kneeR = jPos('kneeR', [-0.084, 0.468, -0.012]);
  const ankleL = jPos('ankleCutL', [0.082, 0.086, -0.024]);
  const ankleR = jPos('ankleCutR', [-0.082, 0.086, -0.024]);

  const thighUpL = computeUpAxisVec(hipL, kneeL);
  const thighUpR = computeUpAxisVec(hipR, kneeR);
  const shinUpL = computeUpAxisVec(kneeL, ankleL);
  const shinUpR = computeUpAxisVec(kneeR, ankleR);

  add(createRibcageOsteologyGeometry(sf.ribScaleX, sf.ribScaleZ, sf.boneRadiusScale), 'b_thorax');
  add(createCervicalOsteologyGeometry(sf.boneRadiusScale), 'b_neckBase');
  add(createLumbarOsteologyGeometry(0.5 * (sf.ribScaleX + sf.pelvisScaleX), sf.boneRadiusScale), 'b_lumbar');
  add(createPelvisOsteologyGeometry(sf.pelvisScaleX, sf.pelvisScaleZ, sf.boneRadiusScale), 'b_pelvisL');
  add(createClavicleOsteologyGeometry('L', sternumTop, clavL, sf.boneRadiusScale), 'b_clavL');
  add(createClavicleOsteologyGeometry('R', sternumTop, clavR, sf.boneRadiusScale), 'b_clavR');
  add(createScapulaOsteologyGeometry('L', clavL, shL, sf.ribScaleX, sf.ribScaleZ, sf.boneRadiusScale), 'b_scapL');
  add(createScapulaOsteologyGeometry('R', clavR, shR, sf.ribScaleX, sf.ribScaleZ, sf.boneRadiusScale), 'b_scapR');
  add(createForearmRadiusUlnaGeometry('L', elbowL, wristL, sf.boneRadiusScale), 'b_forearmL');
  add(createForearmRadiusUlnaGeometry('R', elbowR, wristR, sf.boneRadiusScale), 'b_forearmR');
  add(createFemurProximalGeometry('L', hipL, sf.boneRadiusScale), 'b_thighL');
  add(createFemurProximalGeometry('R', hipR, sf.boneRadiusScale), 'b_thighR');
  add(createKneeOsteologyGeometry('L', kneeL, sf.boneRadiusScale, thighUpL), 'b_thighL');
  add(createKneeOsteologyGeometry('R', kneeR, sf.boneRadiusScale, thighUpR), 'b_thighR');
  add(createPatellaOsteologyGeometry(kneeL, sf.boneRadiusScale, thighUpL), 'b_thighL');
  add(createPatellaOsteologyGeometry(kneeR, sf.boneRadiusScale, thighUpR), 'b_thighR');
  add(createTibialPlateauGeometry('L', kneeL, sf.boneRadiusScale, shinUpL), 'b_shinL');
  add(createTibialPlateauGeometry('R', kneeR, sf.boneRadiusScale, shinUpR), 'b_shinR');
  add(createKneeFemoralCartilageGeometry('L', kneeL, sf.boneRadiusScale, thighUpL), 'b_thighL', resolvedCartilageMat);
  add(createKneeFemoralCartilageGeometry('R', kneeR, sf.boneRadiusScale, thighUpR), 'b_thighR', resolvedCartilageMat);
  add(createKneeMenisciCartilageGeometry('L', kneeL, sf.boneRadiusScale, shinUpL), 'b_shinL', resolvedCartilageMat);
  add(createKneeMenisciCartilageGeometry('R', kneeR, sf.boneRadiusScale, shinUpR), 'b_shinR', resolvedCartilageMat);
  add(createFibulaOsteologyGeometry('L', kneeL, ankleL, sf.boneRadiusScale), 'b_shinL');
  add(createFibulaOsteologyGeometry('R', kneeR, ankleR, sf.boneRadiusScale), 'b_shinR');

  return entries;
}
