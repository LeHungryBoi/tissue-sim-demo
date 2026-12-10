/*
 * Purpose: Re-synchronizes armature meshes, osteology proxies, and the run rig cache.
 * Inputs: ArmatureSyncTarget (armature group, joint/bone meshes, run pose state).
 * Outputs: Mutated THREE object transforms/materials inside the scene runtime.
 * To change layer visibility or mesh rebuilds, edit viewportLayerSync.ts; not this file.
 */
import * as THREE from 'three';
import {
  createRunRigCache,
  evaluateAnimationPose,
  type AnimationId,
  type RunRigCache,
} from '../anatomy/animations';
import { evaluateStaticPose } from '../anatomy/staticPoses';
import { createOsteologyProxies } from '../anatomy/skeleton';
import type {
  OsteologyProxy,
  SkeletonBone,
  SkeletonJoint,
  StaticPoseSettings,
} from '../anatomy/types';
import { buildAllOsteologyMeshes } from './armatureGeometry';
import type { OsteoMeshRuntimeEntry } from '../components/viewportRuntimeTypes';

export interface ArmatureSyncTarget {
  armatureGroup: THREE.Group;
  jointMeshes: Map<string, { sphere: THREE.Mesh; cuff?: THREE.Mesh }>;
  boneMeshes: { bone: SkeletonBone; cyl: THREE.Mesh }[];
  osteoMeshes: OsteoMeshRuntimeEntry[];
  osteoProxies: OsteologyProxy[];
  boneIndexById: Map<string, number>;
  boneMatBase: THREE.MeshStandardMaterial;
  cartilageMat?: THREE.MeshStandardMaterial;
  rigCache: RunRigCache;
  runPhase: number;
}

const _upVec = new THREE.Vector3(0, 1, 0);
const _vecA = new THREE.Vector3();
const _vecB = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _mid = new THREE.Vector3();

/**
 * Re-synchronizes joint spheres, long-bone shafts, detailed osteology meshes, osteology SDF proxies,
 * and the kinematic `RunRigCache` whenever `joints` or `bones` scale/resize.
 */
export function syncArmatureRuntime(
  sr: ArmatureSyncTarget,
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
  poseActive: boolean,
  castShadow: boolean,
  staticPose?: StaticPoseSettings | null,
  animationId: AnimationId = 'run',
): void {
  sr.boneIndexById.clear();
  const boneById = new Map<string, SkeletonBone>();
  bones.forEach((b, idx) => {
    sr.boneIndexById.set(b.id, idx);
    boneById.set(b.id, b);
  });

  // Dispose & rebuild detailed osteology meshes in the new rest-space frame
  for (const om of sr.osteoMeshes) {
    om.mesh.geometry.dispose();
    sr.armatureGroup.remove(om.mesh);
  }
  sr.osteoMeshes = buildAllOsteologyMeshes(
    joints,
    sr.boneIndexById,
    sr.boneMatBase,
    sr.armatureGroup,
    castShadow,
    sr.cartilageMat,
  );

  sr.osteoProxies = createOsteologyProxies(joints);
  sr.rigCache = createRunRigCache(joints, bones);

  const pose = staticPose
    ? evaluateStaticPose(sr.rigCache, staticPose)
    : poseActive
      ? evaluateAnimationPose(sr.rigCache, animationId, sr.runPhase, true)
      : null;
  const restById = new Map<string, SkeletonJoint>();
  for (const j of joints) restById.set(j.id, j);

  for (const j of joints) {
    const jm = sr.jointMeshes.get(j.id);
    if (!jm) continue;
    const p = pose?.jointPositions.get(j.id) ?? j.position;
    jm.sphere.position.set(p[0], p[1], p[2]);
    jm.sphere.scale.setScalar(j.isCutoff ? j.radius * 0.58 : j.radius * 0.88);
    if (jm.cuff) {
      jm.cuff.position.set(p[0], p[1], p[2]);
      jm.cuff.scale.setScalar(j.radius / 0.014);
    }
  }

  for (const bm of sr.boneMeshes) {
    const updatedBone = boneById.get(bm.bone.id);
    if (updatedBone) bm.bone = updatedBone;
    const a = pose?.jointPositions.get(bm.bone.from) ?? restById.get(bm.bone.from)?.position;
    const c = pose?.jointPositions.get(bm.bone.to) ?? restById.get(bm.bone.to)?.position;
    if (!a || !c) continue;
    _vecA.set(a[0], a[1], a[2]);
    _vecB.set(c[0], c[1], c[2]);
    _dir.subVectors(_vecB, _vecA);
    const len = _dir.length();
    if (len > 1e-5) {
      _mid.addVectors(_vecA, _vecB).multiplyScalar(0.5);
      bm.cyl.position.copy(_mid);
      bm.cyl.scale.set(bm.bone.radius, len, bm.bone.radius);
      _dir.multiplyScalar(1 / len);
      bm.cyl.quaternion.setFromUnitVectors(_upVec, _dir);
    }
  }

  for (const om of sr.osteoMeshes) {
    if (pose) {
      om.mesh.matrix.fromArray(pose.boneSkinMatrices, om.boneIndex * 16);
    } else {
      om.mesh.matrix.identity();
    }
    om.mesh.matrixWorldNeedsUpdate = true;
  }
}
