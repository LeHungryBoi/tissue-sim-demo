/*
 * Purpose: WebAssembly v128 SIMD + f32 kernels for the fat viscoelastic soft-body stage:
 *          fused DQS anchor evaluation + muscle coupling + inertial acceleration + 2x implicit-Euler
 *          integration, plus post-XPBD velocity writeback + capsule self-collision + safety envelope.
 * Inputs: Pre-packed linear-memory buffers inside FatJacobiCache's SimWasmArena.
 * Outputs: WasmFn definitions registered into the shared simulation WebAssembly module.
 * To modify XPBD edge/tet constraint projection, edit simWasmKernels.ts; not this file.
 */
import { F32, I32, WasmFn } from './wasmEmit';

/** Byte stride of per-voxel static record in linear memory (16-byte aligned). */
export const FAT_STATIC_STRIDE = 80;
/** Byte stride of per-voxel dynamic state record in linear memory (16-byte aligned, 8x v128). */
export const FAT_STATE_STRIDE = 128;
/** Byte stride of per-muscle packed state record in linear memory. */
export const FAT_MUS_STRIDE = 20;

/**
 * Emits 3D dot product `dot3(a, b)` returning scalar f32 (safe when lane 3 of a or b is 0, or pre-masked).
 * Leaves 1 f32 on stack.
 */
function emitDot3(f: WasmFn, a: number, b: number, tmp: number): void {
  f.get(a).get(b).f32x4Mul().set(tmp);
  f.get(tmp).get(tmp).get(tmp).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(tmp);
  f.get(tmp).get(tmp).get(tmp).f32x4Shuffle(1, 0, 3, 2).f32x4Add().f32x4ExtractLane(0);
}

/**
 * Emits 3D dot product `dot3(a, b)` splatted into all 4 lanes of `outV128`.
 */
function emitDot3Splat(f: WasmFn, a: number, b: number, outV128: number): void {
  f.get(a).get(b).f32x4Mul().set(outV128);
  f.get(outV128).get(outV128).get(outV128).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(outV128);
  f.get(outV128).get(outV128).get(outV128).f32x4Shuffle(1, 0, 3, 2).f32x4Add().set(outV128);
  f.get(outV128).get(outV128).f32x4Shuffle(0, 0, 0, 0).set(outV128);
}

/**
 * Emits quaternion vector rotation `out = v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)`.
 * Assumes `v` has lane 3 == 0. Output has lane 3 == 0.
 */
function emitQuatRotate(
  f: WasmFn,
  q: number,
  v: number,
  out: number,
  u: number,
  t0: number,
  t1: number,
  vTwo: number,
): void {
  // u = cross(q, v) + q.w * v
  f.get(q).get(q).f32x4Shuffle(1, 2, 0, 3).set(t0); // q_yzx
  f.get(q).get(q).f32x4Shuffle(2, 0, 1, 3).set(t1); // q_zxy
  f.get(t0).get(v).get(v).f32x4Shuffle(2, 0, 1, 3).f32x4Mul()
    .get(t1).get(v).get(v).f32x4Shuffle(1, 2, 0, 3).f32x4Mul().f32x4Sub()
    .get(v).get(q).get(q).f32x4Shuffle(3, 3, 3, 3).f32x4Mul().f32x4Add().set(u);
  // out = v + 2 * cross(q, u)
  f.get(v).get(vTwo)
    .get(t0).get(u).get(u).f32x4Shuffle(2, 0, 1, 3).f32x4Mul()
    .get(t1).get(u).get(u).f32x4Shuffle(1, 2, 0, 3).f32x4Mul().f32x4Sub()
    .f32x4Mul().f32x4Add().set(out);
}

/**
 * Fused Stage 1 (DQS anchors, rotated muscle normals, muscle coupling, inertial accel)
 * + Stage 2a (`repeatCount` implicit-Euler viscoelastic sub-integrations with floor clamp)
 * + direct writeout of predicted world positions into 16B-strided XPBD `worldPosPtr` (`[x,y,z,0]`).
 *
 * Static record (80B/voxel):
 *   +0:rx +4:ry +8:rz +12:mnx +16:mny +20:mnz +24:w1
 *   +28:b1(u8) +29:b2(u8) +30:compId(u8) +31:pad
 *   +32:envInf +36:mIdx(i32) +40:mInf +44:stiffness +48:fasciaBias
 *   +52:thickScale +56:depthGain +60:floorClearScaled +64:muscleDist
 *
 * State record (128B/voxel = 8x v128):
 *   +0:prevAnch(16) +16:prevVel(16) +32:disp(16) +48:vel(16)
 *   +64:anch(16) +80:wNorm(16) +96:musOff(16) +112:minProj(4)
 */
export function buildFatStage1AndIntegrate(): WasmFn {
  // Params: 0:staticPtr, 1:statePtr, 2:dqPtr, 3:musStatePtr, 4:pullPtr,
  //         5:worldPosPtr (stride 16B), 6:paramsPtr, 7:vCount, 8:mCount, 9:flags
  const f = new WasmFn(
    'fatStage1AndIntegrate',
    [I32, I32, I32, I32, I32, I32, I32, I32, I32, I32],
    [],
  );

  const i = f.i32(), stP = f.i32(), dyP = f.i32(), plP = f.i32(), wpP = f.i32();
  const b1 = f.i32(), b2 = f.i32(), d1P = f.i32(), d2P = f.i32(), mIdx = f.i32(), mp = f.i32();
  const resetMotion = f.i32(), hasMuscle = f.i32(), repCount = f.i32(), rep = f.i32();

  const invDt = f.f32(), subDt = f.f32(), subDtSq = f.f32();
  const velAlpha = f.f32(), oneMinusVelAlpha = f.f32();
  const fasciaBiasScale = f.f32(), jScale = f.f32(), omegaScale = f.f32();
  const dampRatioBase = f.f32(), runDampScale = f.f32(), pullCoupling = f.f32();
  const accelLimXZ = f.f32(), accelLimY = f.f32();
  const inertiaXZ = f.f32(), inertiaY = f.f32(), depthSwing = f.f32(), depthAnchorDrop = f.f32();
  const tNorm = f.f32(), w1 = f.f32(), s2 = f.f32(), rLen = f.f32(), normR = f.f32();
  const envInf = f.f32(), bulgeOut = f.f32(), floorScaled = f.f32(), minProj = f.f32();
  const stiff = f.f32(), compGain = f.f32(), omega = f.f32(), omegaSq = f.f32();
  const damping = f.f32(), pullGain = f.f32(), invDenom = f.f32();
  const nOff = f.f32(), corr = f.f32(), vn = f.f32();

  const vZero = f.v128(), vTwo = f.v128(), vMaskXYZ = f.v128();
  const vInvDt = f.v128(), vVelAlpha = f.v128(), vOneMinusAlpha = f.v128();
  const vAccelLim = f.v128(), vAccelLimSq = f.v128(), vInertia = f.v128();
  const vSubDt = f.v128(), vOmegaSq = f.v128(), vInvDenom = f.v128();
  const vZero96 = f.v128();

  const vbr = f.v128(), vbd = f.v128(), vq1 = f.v128(), vq2 = f.v128(), vqtmp = f.v128();
  const vr = f.v128(), vmn = f.v128(), vwn = f.v128(), vb = f.v128(), vmo = f.v128();
  const vt = f.v128(), vu = f.v128(), vt0 = f.v128(), vt1 = f.v128();
  const vpv = f.v128(), vsv = f.v128(), vrawA = f.v128(), va = f.v128();
  const vbaseF = f.v128(), vd = f.v128(), vv = f.v128(), vpull = f.v128();

  // Hoist scalar + SIMD params
  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(2, 2, 2, 2).set(vTwo);
  f.v128Const(0.96, 0.96, 0.96, 0).set(vZero96);
  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);

  f.get(6).f32Load(0).tee(invDt).f32x4Splat().set(vInvDt);
  f.get(6).f32Load(4).tee(subDt).f32x4Splat().set(vSubDt);
  f.get(6).f32Load(8).set(subDtSq);
  f.get(6).f32Load(12).tee(velAlpha).f32x4Splat().set(vVelAlpha);
  f.get(6).f32Load(16).tee(oneMinusVelAlpha).f32x4Splat().set(vOneMinusAlpha);
  f.get(6).f32Load(20).set(fasciaBiasScale);
  f.get(6).f32Load(24).set(jScale);
  f.get(6).f32Load(28).set(omegaScale);
  f.get(6).f32Load(32).set(dampRatioBase);
  f.get(6).f32Load(36).set(runDampScale);
  f.get(6).f32Load(40).set(pullCoupling);
  f.get(6).i32Load(44).set(repCount);
  f.get(6).f32Load(48).set(accelLimXZ);
  f.get(6).f32Load(52).set(accelLimY);
  f.get(6).f32Load(56).set(inertiaXZ);
  f.get(6).f32Load(60).set(inertiaY);
  f.get(6).f32Load(64).set(depthSwing);
  f.get(6).f32Load(68).set(depthAnchorDrop);

  f.v128Const(0, 0, 0, 0)
    .get(accelLimXZ).f32x4ReplaceLane(0)
    .get(accelLimY).f32x4ReplaceLane(1)
    .get(accelLimXZ).f32x4ReplaceLane(2)
    .f32Const(1).f32x4ReplaceLane(3)
    .tee(vAccelLim)
    .get(vAccelLim).f32x4Mul().set(vAccelLimSq);

  f.v128Const(0, 0, 0, 0)
    .get(inertiaXZ).f32x4ReplaceLane(0)
    .get(inertiaY).f32x4ReplaceLane(1)
    .get(inertiaXZ).f32x4ReplaceLane(2)
    .set(vInertia);

  f.get(9).i32Const(1).i32And().set(resetMotion);
  f.get(9).i32Const(1).i32ShrU().i32Const(1).i32And().set(hasMuscle);

  f.i32Const(0).set(i);
  f.get(0).set(stP);
  f.get(1).set(dyP);
  f.get(4).set(plP);
  f.get(5).set(wpP);

  f.block().loop();
  f.get(i).get(7).i32GeS().brIf(1);

  f.get(stP).u8Load(28).set(b1);
  f.get(stP).u8Load(29).set(b2);
  f.get(2).get(b1).i32Const(5).i32Shl().i32Add().set(d1P);

  f.get(b1).get(b2).i32Eq().if_();
    f.get(d1P).v128Load(0).set(vbr);
    f.get(d1P).v128Load(16).set(vbd);
  f.else_();
    f.get(stP).f32Load(24).set(w1);
    f.get(2).get(b2).i32Const(5).i32Shl().i32Add().set(d2P);
    f.get(d1P).v128Load(0).set(vq1);
    f.get(d2P).v128Load(0).set(vq2);
    // s2 = dot4(vq1, vq2) < 0 ? -(1 - w1) : (1 - w1)
    f.f32Const(1.0).get(w1).f32Sub().set(s2);
    f.get(vq1).get(vq2).f32x4Mul().set(vqtmp);
    f.get(vqtmp).get(vqtmp).get(vqtmp).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(vqtmp);
    f.get(vqtmp).get(vqtmp).get(vqtmp).f32x4Shuffle(1, 0, 3, 2).f32x4Add().f32x4ExtractLane(0)
      .f32Const(0.0).f32Lt().if_();
      f.get(s2).f32Neg().set(s2);
    f.end();
    f.get(vq1).get(w1).f32x4Splat().f32x4Mul()
      .get(vq2).get(s2).f32x4Splat().f32x4Mul().f32x4Add().set(vbr);
    f.get(d1P).v128Load(16).get(w1).f32x4Splat().f32x4Mul()
      .get(d2P).v128Load(16).get(s2).f32x4Splat().f32x4Mul().f32x4Add().set(vbd);

    f.get(vbr).get(vbr).f32x4Mul().set(vqtmp);
    f.get(vqtmp).get(vqtmp).get(vqtmp).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(vqtmp);
    f.get(vqtmp).get(vqtmp).get(vqtmp).f32x4Shuffle(1, 0, 3, 2).f32x4Add().f32x4ExtractLane(0)
      .f32Sqrt().set(rLen);
    f.get(rLen).f32Const(0.0).f32Gt().if_();
      f.f32Const(1.0).get(rLen).f32Div().f32x4Splat().set(vqtmp);
      f.get(vbr).get(vqtmp).f32x4Mul().set(vbr);
      f.get(vbd).get(vqtmp).f32x4Mul().set(vbd);
    f.end();
  f.end();

  // Translation from dual quaternion: t = 2 * (cross(br.xyz, bd.xyz) + br.w * bd.xyz - bd.w * br.xyz)
  f.get(vbr).get(vbr).f32x4Shuffle(1, 2, 0, 3).set(vt0); // br_yzx
  f.get(vbr).get(vbr).f32x4Shuffle(2, 0, 1, 3).set(vt1); // br_zxy
  f.get(vTwo)
    .get(vt0).get(vbd).get(vbd).f32x4Shuffle(2, 0, 1, 3).f32x4Mul()
    .get(vt1).get(vbd).get(vbd).f32x4Shuffle(1, 2, 0, 3).f32x4Mul().f32x4Sub()
    .get(vbd).get(vbr).get(vbr).f32x4Shuffle(3, 3, 3, 3).f32x4Mul().f32x4Add()
    .get(vbr).get(vbd).get(vbd).f32x4Shuffle(3, 3, 3, 3).f32x4Mul().f32x4Sub()
    .f32x4Mul().get(vMaskXYZ).v128And().set(vt);

  // Rotate rest position + translate
  f.get(stP).v128Load(0).get(vMaskXYZ).v128And().set(vr);
  emitQuatRotate(f, vbr, vr, vb, vu, vt0, vt1, vTwo);
  f.get(vb).get(vt).f32x4Add().set(vb);

  // Rotate unit muscle normal
  f.get(stP).v128Load(12).get(vMaskXYZ).v128And().set(vmn);
  emitQuatRotate(f, vbr, vmn, vwn, vu, vt0, vt1, vTwo);
  f.get(dyP).get(vwn).v128Store(80);

  // Muscle coupling offset + floor clearance
  f.get(vZero).set(vmo);
  f.get(stP).f32Load(60).set(floorScaled);
  f.get(hasMuscle).if_();
    f.get(stP).i32Load(36).set(mIdx);
    f.get(mIdx).i32Const(0).i32GeS().get(mIdx).get(8).i32LtS().i32And().if_();
      f.get(3).get(mIdx).i32Const(FAT_MUS_STRIDE).i32Mul().i32Add().set(mp);
      f.get(stP).f32Load(32).set(envInf);
      f.get(envInf).f32Const(0.0).f32Gt().if_();
        f.get(mp).f32Load(0).get(envInf).f32Mul().set(bulgeOut);
        f.get(vwn).get(bulgeOut).f32x4Splat().f32x4Mul()
          .get(mp).v128Load(4).get(vMaskXYZ).v128And().get(envInf).f32x4Splat().f32x4Mul()
          .f32x4Add().set(vmo);
        f.get(vb).get(vmo).f32x4Add().set(vb);
      f.end();
      f.get(floorScaled).get(mp).f32Load(16).get(stP).f32Load(40).f32Mul().f32Add().set(floorScaled);
    f.end();
  f.end();

  f.get(dyP).get(vmo).v128Store(96);
  f.get(dyP).get(vb).v128Store(64);
  f.get(floorScaled).f32Const(0.003).f32Max().f32Neg().set(minProj);
  f.get(dyP).get(minProj).f32Store(112);

  // Low-pass filtered anchor velocity and soft-clamped inertial acceleration in v128
  f.get(resetMotion).if_();
    f.get(vZero).set(va);
    f.get(dyP).get(vb).v128Store(0);
    f.get(dyP).get(vZero).v128Store(16);
  f.else_();
    f.get(dyP).v128Load(16).set(vpv);
    f.get(vpv).get(vOneMinusAlpha).f32x4Mul()
      .get(vb).get(dyP).v128Load(0).f32x4Sub().get(vInvDt).f32x4Mul().get(vVelAlpha).f32x4Mul()
      .f32x4Add().set(vsv);
    f.get(vsv).get(vpv).f32x4Sub().get(vInvDt).f32x4Mul().set(vrawA);
    f.get(vrawA).get(vAccelLim).f32x4Mul()
      .get(vAccelLimSq).get(vrawA).get(vrawA).f32x4Mul().f32x4Add().f32x4Sqrt()
      .f32x4Div().set(va);
    f.get(dyP).get(vb).v128Store(0);
    f.get(dyP).get(vsv).v128Store(16);
  f.end();

  // Stage 2a: Fused repeatCount implicit-Euler viscoelastic integration
  f.get(stP).f32Load(64).f32Const(0.004).f32Sub().f32Const(0.11).f32Div()
    .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(tNorm);
  f.get(stP).f32Load(44).get(stP).f32Load(48).get(fasciaBiasScale).f32Mul().f32Add()
    .f32Const(0.96).f32Min().set(stiff);
  f.f32Const(1.0).get(stiff).f32Const(0.88).f32Mul().f32Sub()
    .get(jScale).f32Mul()
    .f32Const(0.18).get(depthSwing).get(tNorm).f32Mul().f32Add().f32Mul().set(compGain);
  f.f32Const(28.0).get(stiff).f32Const(48.0).f32Mul().f32Add()
    .get(omegaScale).f32Mul()
    .f32Const(1.0).get(depthAnchorDrop).get(tNorm).f32Mul().f32Sub().f32Mul().set(omega);
  f.get(omega).get(omega).f32Mul().tee(omegaSq).f32x4Splat().set(vOmegaSq);
  f.f32Const(2.0)
    .get(dampRatioBase)
    .f32Const(1.13).get(stiff).f32Const(0.0).f32Max().f32Const(1.0).f32Min().f32Const(0.32).f32Mul().f32Add()
    .f32Mul().get(runDampScale).f32Mul().f32Mul().get(omega).f32Mul().set(damping);
  f.get(omegaSq).get(pullCoupling).f32Mul()
    .f32Const(1.0).get(stiff).f32Const(0.68).f32Mul().f32Sub().f32Mul().set(pullGain);

  f.get(plP).v128Load(0).get(vMaskXYZ).v128And().set(vpull);
  f.get(va).f32x4Neg().get(compGain).f32x4Splat().f32x4Mul().get(vInertia).f32x4Mul()
    .get(vpull).get(pullGain).f32x4Splat().f32x4Mul().f32x4Add().set(vbaseF);

  f.f32Const(1.0)
    .f32Const(1.0).get(damping).get(subDt).f32Mul().f32Add()
    .get(omegaSq).get(subDtSq).f32Mul().f32Add().f32Div().f32x4Splat().set(vInvDenom);

  f.get(dyP).v128Load(32).set(vd);
  f.get(dyP).v128Load(48).set(vv);

  f.i32Const(0).set(rep);
  f.block().loop();
    f.get(rep).get(repCount).i32GeS().brIf(1);
    f.get(vv)
      .get(vbaseF).get(vOmegaSq).get(vd).f32x4Mul().f32x4Sub().get(vSubDt).f32x4Mul()
      .f32x4Add().get(vInvDenom).f32x4Mul().set(vv);
    f.get(vd).get(vv).get(vSubDt).f32x4Mul().f32x4Add().set(vd);

    emitDot3(f, vd, vwn, vqtmp);
    f.set(nOff);
    f.get(nOff).get(minProj).f32Lt().if_();
      f.get(minProj).get(nOff).f32Sub().set(corr);
      f.get(vd).get(vwn).get(corr).f32x4Splat().f32x4Mul().f32x4Add().set(vd);
      emitDot3(f, vv, vwn, vqtmp);
      f.set(vn);
      f.get(vn).f32Const(0.0).f32Lt().if_();
        f.get(vv).get(vwn).get(vn).f32x4Splat().get(vZero96).f32x4Mul().f32x4Mul().f32x4Sub().set(vv);
      f.end();
    f.end();

    f.get(rep).i32Const(1).i32Add().set(rep);
    f.br(0);
  f.end().end();

  f.get(dyP).get(vd).v128Store(32);
  f.get(dyP).get(vv).v128Store(48);

  // Predicted world position into 16B-strided XPBD posPtr ([x, y, z, 0])
  f.get(wpP).get(vb).get(vd).f32x4Add().v128Store(0);

  f.get(i).i32Const(1).i32Add().set(i);
  f.get(stP).i32Const(FAT_STATIC_STRIDE).i32Add().set(stP);
  f.get(dyP).i32Const(FAT_STATE_STRIDE).i32Add().set(dyP);
  f.get(plP).i32Const(12).i32Add().set(plP);
  f.get(wpP).i32Const(16).i32Add().set(wpP);
  f.br(0);
  f.end().end();

  return f;
}

/**
 * Fused post-XPBD velocity writeback + optional capsule self-collision (`resolveFatVoxelSelfCollisions`)
 * + Stage 3 muscle-wall floor clamp, safety displacement cap, and writeout of `voxelDisp`, `skinDisp`,
 * and tight 12B `voxelWorldPos` packed in-place into `worldPosPtr`. Returns `maxDispSq` (f32).
 */
export function buildFatPostXpbdAndFinish(): WasmFn {
  // Params: 0:staticPtr, 1:statePtr, 2:worldPosPtr (16B in -> 12B packed out), 3:skinDispPtr,
  //         4:dispOutPtr, 5:capPtr, 6:partOffPtr, 7:partListPtr, 8:jointsPtr, 9:paramsPtr, 10:vCount
  const f = new WasmFn(
    'fatPostXpbdAndFinish',
    [I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32],
    [F32],
  );

  const i = f.i32(), stP = f.i32(), dyP = f.i32(), wpP = f.i32(), wpOut = f.i32();
  const sdP = f.i32(), doP = f.i32();
  const doXpbd = f.i32(), doSelfCol = f.i32(), partA = f.i32(), li = f.i32(), liEnd = f.i32();
  const cPtr = f.i32(), capPart = f.i32();

  const maxStepCorr = f.f32(), maxStepCorrSq = f.f32(), invSubDtTransfer = f.f32();
  const stiffScale = f.f32(), fasciaClampScale = f.f32(), reachScale = f.f32();
  const rawInnerCap = f.f32(), maxSwingCap = f.f32(), tetherKnee = f.f32();
  const maxDispSq = f.f32();

  const cSq = f.f32(), s = f.f32(), t = f.f32();
  const dSq = f.f32(), minR = f.f32(), d = f.f32(), fade = f.f32(), limbPad = f.f32();
  const pen = f.f32(), tmp = f.f32();
  const minProj = f.f32(), effStiff = f.f32(), localMax = f.f32();
  const px = f.f32(), py = f.f32(), pz = f.f32();
  const cax = f.f32(), cay = f.f32(), caz = f.f32();
  const abx = f.f32(), aby = f.f32(), abz = f.f32();
  const rx = f.f32(), ry = f.f32(), rz = f.f32();
  const nx = f.f32(), ny = f.f32(), nz = f.f32();

  const va = f.v128(), vd = f.v128(), vv = f.v128(), vwn = f.v128(), vc = f.v128();
  const vp = f.v128(), vtmp = f.v128(), vMaskXYZ = f.v128();
  const vInvTrans = f.v128(), vVelCapDamp = f.v128();

  const emitJointFade = (jOff: number, baseR: number, addLimbPad: boolean, invSpan: number) => {
    f.get(vp).get(8).v128Load(jOff).get(vMaskXYZ).v128And().f32x4Sub().set(vtmp);
    emitDot3(f, vtmp, vtmp, vc);
    f.f32Sqrt();
    if (addLimbPad) {
      f.f32Const(baseR).get(limbPad).f32Add().f32Sub();
    } else {
      f.f32Const(baseR).f32Sub();
    }
    f.f32Const(invSpan).f32Mul().f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(fade);
  };

  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);
  f.v128Const(0.72, 0.72, 0.72, 0).set(vVelCapDamp);

  f.get(9).f32Load(0).set(maxStepCorr);
  f.get(maxStepCorr).get(maxStepCorr).f32Mul().set(maxStepCorrSq);
  f.get(9).f32Load(4).tee(invSubDtTransfer).f32x4Splat().set(vInvTrans);
  f.get(9).f32Load(8).set(stiffScale);
  f.get(9).f32Load(12).set(fasciaClampScale);
  f.get(9).f32Load(16).set(reachScale);
  f.get(9).i32Load(20).set(doXpbd);
  f.get(9).i32Load(24).set(doSelfCol);
  f.get(9).f32Load(28).set(rawInnerCap);
  f.get(9).f32Load(32).set(maxSwingCap);
  f.get(9).f32Load(36).set(tetherKnee);

  f.f32Const(0.0).set(maxDispSq);
  f.i32Const(0).set(i);
  f.get(0).set(stP);
  f.get(1).set(dyP);
  f.get(2).set(wpP);
  f.get(2).set(wpOut);
  f.get(3).set(sdP);
  f.get(4).set(doP);

  f.block().loop();
  f.get(i).get(10).i32GeS().brIf(1);

  f.get(dyP).v128Load(64).set(va);
  f.get(dyP).v128Load(32).set(vd);
  f.get(dyP).v128Load(48).set(vv);
  f.get(dyP).v128Load(80).set(vwn);

  // XPBD position/velocity writeback
  f.get(doXpbd).if_();
    f.get(wpP).v128Load(0).get(va).f32x4Sub().get(vd).f32x4Sub().get(vMaskXYZ).v128And().set(vc);
    emitDot3(f, vc, vc, vtmp);
    f.set(cSq);
    f.get(cSq).get(maxStepCorrSq).f32Gt().if_();
      f.get(vc).get(maxStepCorr).get(cSq).f32Sqrt().f32Div().f32x4Splat().f32x4Mul().set(vc);
    f.end();
    f.get(vd).get(vc).f32x4Add().set(vd);
    f.get(vv).get(vc).get(vInvTrans).f32x4Mul().f32x4Add().set(vv);
  f.end();

  // Optional non-adjacent capsule self-collision (`voxelPad = 0.011`)
  f.get(doSelfCol).if_();
    f.get(stP).u8Load(30).set(partA);
    f.get(6).get(partA).i32Add().u8Load(0).set(li);
    f.get(6).get(partA).i32Add().u8Load(1).set(liEnd);
    f.get(va).get(vd).f32x4Add().get(vMaskXYZ).v128And().set(vp);
    f.get(vp).f32x4ExtractLane(0).set(px);
    f.get(vp).f32x4ExtractLane(1).set(py);
    f.get(vp).f32x4ExtractLane(2).set(pz);

    f.block().loop();
      f.get(li).get(liEnd).i32GeS().brIf(1);
      f.block();
        f.get(5).get(7).get(li).i32Add().u8Load(0).i32Const(2).i32Shl().i32Add().set(cPtr);
        f.get(px).get(cPtr).f32Load(32).f32Const(0.011).f32Sub().f32Lt().brIf(0);
        f.get(px).get(cPtr).f32Load(36).f32Const(0.011).f32Add().f32Gt().brIf(0);
        f.get(py).get(cPtr).f32Load(40).f32Const(0.011).f32Sub().f32Lt().brIf(0);
        f.get(py).get(cPtr).f32Load(44).f32Const(0.011).f32Add().f32Gt().brIf(0);
        f.get(pz).get(cPtr).f32Load(48).f32Const(0.011).f32Sub().f32Lt().brIf(0);
        f.get(pz).get(cPtr).f32Load(52).f32Const(0.011).f32Add().f32Gt().brIf(0);

        f.get(cPtr).f32Load(56).f32Const(0.011).f32Add().set(minR);
        f.get(cPtr).f32Load(4).set(cax);
        f.get(cPtr).f32Load(8).set(cay);
        f.get(cPtr).f32Load(12).set(caz);
        f.get(cPtr).f32Load(16).set(abx);
        f.get(cPtr).f32Load(20).set(aby);
        f.get(cPtr).f32Load(24).set(abz);
        f.get(px).get(cax).f32Sub().get(abx).f32Mul()
          .get(py).get(cay).f32Sub().get(aby).f32Mul().f32Add()
          .get(pz).get(caz).f32Sub().get(abz).f32Mul().f32Add()
          .get(cPtr).f32Load(28).f32Mul()
          .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(t);
        f.get(px).get(cax).get(abx).get(t).f32Mul().f32Add().f32Sub().set(rx);
        f.get(py).get(cay).get(aby).get(t).f32Mul().f32Add().f32Sub().set(ry);
        f.get(pz).get(caz).get(abz).get(t).f32Mul().f32Add().f32Sub().set(rz);
        f.get(rx).get(rx).f32Mul()
          .get(ry).get(ry).f32Mul().f32Add()
          .get(rz).get(rz).f32Mul().f32Add().set(dSq);
        f.get(dSq).get(minR).get(minR).f32Mul().f32Ge().brIf(0);

        f.get(cPtr).f32Load(0).i32TruncF32S().set(capPart);
        f.get(cPtr).f32Load(60).set(limbPad);
        f.f32Const(1.0).set(fade);
        f.get(capPart).i32Eqz().if_();
          f.get(partA).i32Const(5).i32Eq().if_(); emitJointFade(0, 0.15, true, 1 / 0.12);
          f.else_(); f.get(partA).i32Const(6).i32Eq().if_(); emitJointFade(12, 0.15, true, 1 / 0.12);
          f.else_(); f.get(partA).i32Const(1).i32Eq().if_(); emitJointFade(24, 0.145, true, 1 / 0.10);
          f.else_(); f.get(partA).i32Const(2).i32Eq().if_(); emitJointFade(36, 0.145, true, 1 / 0.10);
          f.end().end().end().end();
        f.else_();
          f.get(partA).i32Eqz().if_();
            f.get(capPart).i32Const(5).i32Eq().if_(); emitJointFade(0, 0.16, false, 1 / 0.14);
            f.else_(); f.get(capPart).i32Const(6).i32Eq().if_(); emitJointFade(12, 0.16, false, 1 / 0.14);
            f.else_(); f.get(capPart).i32Const(1).i32Eq().if_(); emitJointFade(24, 0.15, false, 1 / 0.13);
            f.else_(); f.get(capPart).i32Const(2).i32Eq().if_(); emitJointFade(36, 0.15, false, 1 / 0.13);
            f.end().end().end().end();
          f.end();
        f.end();
        f.get(fade).f32Const(1e-4).f32Le().brIf(0);

        f.get(dSq).f32Sqrt().set(d);
        f.get(minR).get(d).f32Sub().get(stiffScale).f32Mul().get(fade).f32Mul()
          .f32Const(0.026).f32Min().set(pen);
        f.get(pen).f32Const(1e-5).f32Le().brIf(0);

        f.get(d).f32Const(1e-5).f32Gt().if_();
          f.f32Const(1.0).get(d).f32Div().set(tmp);
          f.get(rx).get(tmp).f32Mul().set(nx);
          f.get(ry).get(tmp).f32Mul().set(ny);
          f.get(rz).get(tmp).f32Mul().set(nz);
        f.else_();
          f.get(vwn).f32x4ExtractLane(0).f32Neg().set(nx);
          f.get(vwn).f32x4ExtractLane(1).f32Neg().set(ny);
          f.get(vwn).f32x4ExtractLane(2).f32Neg().set(nz);
        f.end();

        f.get(partA).i32Eqz().if_();
          f.get(nx).get(vwn).f32x4ExtractLane(0).f32Mul()
            .get(ny).get(vwn).f32x4ExtractLane(1).f32Mul().f32Add()
            .get(nz).get(vwn).f32x4ExtractLane(2).f32Mul().f32Add().set(tmp);
          f.get(tmp).f32Const(-0.15).f32Gt().if_();
            f.get(tmp).f32Const(0.15).f32Add().f32Const(1.35).f32Mul().set(tmp);
            f.get(nx).get(vwn).f32x4ExtractLane(0).get(tmp).f32Mul().f32Sub().set(nx);
            f.get(ny).get(vwn).f32x4ExtractLane(1).get(tmp).f32Mul().f32Sub().set(ny);
            f.get(nz).get(vwn).f32x4ExtractLane(2).get(tmp).f32Mul().f32Sub().set(nz);
            f.get(nx).get(nx).f32Mul().get(ny).get(ny).f32Mul().f32Add().get(nz).get(nz).f32Mul().f32Add().set(tmp);
            f.get(tmp).f32Const(1e-10).f32Gt().if_();
              f.f32Const(1.0).get(tmp).f32Sqrt().f32Div().set(tmp);
              f.get(nx).get(tmp).f32Mul().set(nx);
              f.get(ny).get(tmp).f32Mul().set(ny);
              f.get(nz).get(tmp).f32Mul().set(nz);
            f.else_();
              f.get(vwn).f32x4ExtractLane(0).f32Neg().set(nx);
              f.get(vwn).f32x4ExtractLane(1).f32Neg().set(ny);
              f.get(vwn).f32x4ExtractLane(2).f32Neg().set(nz);
            f.end();
          f.end();
        f.end();

        f.v128Const(0, 0, 0, 0)
          .get(nx).f32x4ReplaceLane(0)
          .get(ny).f32x4ReplaceLane(1)
          .get(nz).f32x4ReplaceLane(2)
          .set(vtmp);
        f.get(vtmp).get(pen).f32x4Splat().f32x4Mul().set(vc);
        f.get(vd).get(vc).f32x4Add().set(vd);
        f.get(vp).get(vc).f32x4Add().set(vp);
        f.get(vp).f32x4ExtractLane(0).set(px);
        f.get(vp).f32x4ExtractLane(1).set(py);
        f.get(vp).f32x4ExtractLane(2).set(pz);

        emitDot3(f, vv, vtmp, vc);
        f.set(tmp);
        f.get(tmp).f32Const(0.0).f32Lt().if_();
          f.get(vv).get(vtmp).get(tmp).f32Const(0.85).f32Mul().f32x4Splat().f32x4Mul().f32x4Sub().set(vv);
        f.end();
      f.end();
      f.get(li).i32Const(1).i32Add().set(li);
      f.br(0);
    f.end().end();
  f.end();

  // Stage 3: Final muscle-wall floor clamp & reach safety envelope
  f.get(dyP).f32Load(112).set(minProj);
  emitDot3(f, vd, vwn, vtmp);
  f.set(tmp);
  f.get(tmp).get(minProj).f32Lt().if_();
    f.get(vd).get(vwn).get(minProj).get(tmp).f32Sub().f32x4Splat().f32x4Mul().f32x4Add().set(vd);
  f.end();

  f.get(stP).f32Load(44).get(stP).f32Load(48).get(fasciaClampScale).f32Mul().f32Add()
    .f32Const(0.96).f32Min().set(effStiff);
  f.f32Const(0.006).get(stP).f32Load(64).f32Const(0.78).f32Mul().f32Add()
    .get(rawInnerCap).f32Min()
    .get(reachScale).f32Mul()
    .f32Const(1.0).get(effStiff).f32Const(0.85).f32Mul().f32Sub().f32Mul()
    .get(maxSwingCap).f32Min().set(localMax);

  f.get(localMax).get(tetherKnee).f32Mul().set(tmp);
  emitDot3(f, vd, vd, vtmp);
  f.set(dSq);
  f.get(dSq).get(tmp).get(tmp).f32Mul().f32Gt().if_();
    f.get(dSq).f32Sqrt().set(d);
    f.get(localMax).get(tmp).f32Sub().set(cax); // span
    f.get(d).get(tmp).f32Sub().set(cay);        // over
    f.get(cax).f32Const(1e-6).f32Gt().if_();
      f.get(tmp)
        .get(cay).get(cax).f32Mul()
        .get(cax).get(cax).f32Mul().get(cay).get(cay).f32Mul().f32Add().f32Sqrt()
        .f32Div().f32Add()
        .get(localMax).f32Min().set(tmp);
    f.else_();
      f.get(localMax).set(tmp);
    f.end();
    f.get(tmp).get(d).f32Const(1e-8).f32Max().f32Div().set(s);
    f.get(vd).get(s).f32x4Splat().f32x4Mul().set(vd);
    f.get(tmp).get(tmp).f32Mul().set(dSq);
    f.get(d).get(localMax).f32Gt().if_();
      f.get(vv).get(vVelCapDamp).f32x4Mul().set(vv);
    f.end();
  f.end();
  f.get(dSq).get(maxDispSq).f32Max().set(maxDispSq);

  f.get(dyP).get(vd).v128Store(32);
  f.get(dyP).get(vv).v128Store(48);

  // dispOut (12B), skinDisp (12B), packed voxelWorldPos (12B in-place into worldPosPtr)
  f.get(doP).get(vd).v128Store32Lane(0, 0);
  f.get(doP).get(vd).v128Store32Lane(1, 4);
  f.get(doP).get(vd).v128Store32Lane(2, 8);

  f.get(vd).get(dyP).v128Load(96).f32x4Add().set(vc);
  f.get(sdP).get(vc).v128Store32Lane(0, 0);
  f.get(sdP).get(vc).v128Store32Lane(1, 4);
  f.get(sdP).get(vc).v128Store32Lane(2, 8);

  f.get(va).get(vd).f32x4Add().set(vc);
  f.get(wpOut).get(vc).v128Store32Lane(0, 0);
  f.get(wpOut).get(vc).v128Store32Lane(1, 4);
  f.get(wpOut).get(vc).v128Store32Lane(2, 8);

  f.get(i).i32Const(1).i32Add().set(i);
  f.get(stP).i32Const(FAT_STATIC_STRIDE).i32Add().set(stP);
  f.get(dyP).i32Const(FAT_STATE_STRIDE).i32Add().set(dyP);
  f.get(wpP).i32Const(16).i32Add().set(wpP);
  f.get(wpOut).i32Const(12).i32Add().set(wpOut);
  f.get(sdP).i32Const(12).i32Add().set(sdP);
  f.get(doP).i32Const(12).i32Add().set(doP);
  f.br(0);
  f.end().end();

  f.get(maxDispSq);
  return f;
}
