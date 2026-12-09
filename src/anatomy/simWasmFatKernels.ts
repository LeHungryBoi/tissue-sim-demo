/*
 * Purpose: WebAssembly f32 kernels for the fat viscoelastic soft-body stage:
 *          fused DQS anchor evaluation + muscle coupling + inertial acceleration + 2x implicit-Euler
 *          integration, plus post-XPBD velocity writeback + capsule self-collision + safety envelope.
 * Inputs: Pre-packed linear-memory buffers inside FatJacobiCache's SimWasmArena.
 * Outputs: WasmFn definitions registered into the shared simulation WebAssembly module.
 * To modify XPBD edge/tet constraint projection, edit simWasmKernels.ts; not this file.
 */
import { F32, I32, WasmFn } from './wasmEmit';

/** Byte stride of per-voxel static record in linear memory (16-byte aligned). */
export const FAT_STATIC_STRIDE = 80;
/** Byte stride of per-voxel dynamic state record in linear memory (16-byte aligned). */
export const FAT_STATE_STRIDE = 96;
/** Byte stride of per-muscle packed state record in linear memory. */
export const FAT_MUS_STRIDE = 20;

/**
 * Fused Stage 1 (DQS anchors, rotated muscle normals, muscle coupling, inertial accel)
 * + Stage 2a (`repeatCount` implicit-Euler viscoelastic sub-integrations with floor clamp)
 * + direct writeout of predicted world positions into XPBD's `worldPosPtr`.
 *
 * Static record (80B/voxel):
 *   +0:rx +4:ry +8:rz +12:mnx +16:mny +20:mnz +24:w1
 *   +28:b1(u8) +29:b2(u8) +30:compId(u8) +31:pad
 *   +32:envInf +36:mIdx(i32) +40:mInf +44:stiffness +48:fasciaBias
 *   +52:thickScale +56:depthGain +60:floorClearScaled +64:muscleDist
 *
 * State record (96B/voxel):
 *   +0:prevAnch(12) +12:prevVel(12) +24:disp(12) +36:vel(12)
 *   +48:anch(12) +60:wNorm(12) +72:musOff(12) +84:minProj(4)
 *
 * Muscle record (20B/muscle):
 *   +0:bulge*0.024 +4:lagX+wrapX +8:lagY+wrapY +12:lagZ+wrapZ +16:poke*0.55
 *
 * Params (f32[18]):
 *   +0:invDt +4:subDt +8:subDtSq +12:velAlpha +16:oneMinusVelAlpha
 *   +20:fasciaBiasScale +24:jScale +28:omegaScale +32:dampRatioBase
 *   +36:runDampScale +40:pullCoupling +44:repeatCount(i32)
 *   +48:accelLimitXZ +52:accelLimitY +56:inertiaXZ +60:inertiaY
 *   +64:depthSwing +68:depthAnchorDrop
 */
export function buildFatStage1AndIntegrate(): WasmFn {
  // Params: 0:staticPtr, 1:statePtr, 2:dqPtr, 3:musStatePtr, 4:pullPtr,
  //         5:worldPosPtr, 6:paramsPtr, 7:vCount, 8:mCount, 9:flags
  // flags: bit0=resetMotion, bit1=hasMuscle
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
  const accelLimXZ = f.f32(), accelLimY = f.f32(), accelLimXZSq = f.f32(), accelLimYSq = f.f32();
  const inertiaXZ = f.f32(), inertiaY = f.f32(), depthSwing = f.f32(), depthAnchorDrop = f.f32();
  const tNorm = f.f32();

  const rx = f.f32(), ry = f.f32(), rz = f.f32();
  const brx = f.f32(), bry = f.f32(), brz = f.f32(), brw = f.f32();
  const bdx = f.f32(), bdy = f.f32(), bdz = f.f32(), bdw = f.f32();
  const q1x = f.f32(), q1y = f.f32(), q1z = f.f32(), q1w = f.f32();
  const q2x = f.f32(), q2y = f.f32(), q2z = f.f32(), q2w = f.f32();
  const w1 = f.f32(), s2 = f.f32(), rLen = f.f32(), normR = f.f32();
  const tx = f.f32(), ty = f.f32(), tz = f.f32();
  const ux = f.f32(), uy = f.f32(), uz = f.f32();
  const bx = f.f32(), by = f.f32(), bz = f.f32();
  const mnx = f.f32(), mny = f.f32(), mnz = f.f32();
  const wnx = f.f32(), wny = f.f32(), wnz = f.f32();
  const mox = f.f32(), moy = f.f32(), moz = f.f32();
  const envInf = f.f32(), bulgeOut = f.f32(), floorScaled = f.f32(), minProj = f.f32();
  const ax = f.f32(), ay = f.f32(), az = f.f32();
  const pvx = f.f32(), pvy = f.f32(), pvz = f.f32();
  const svx = f.f32(), svy = f.f32(), svz = f.f32();
  const rawA = f.f32();

  const stiff = f.f32(), compGain = f.f32(), omega = f.f32(), omegaSq = f.f32();
  const damping = f.f32(), pullGain = f.f32(), invDenom = f.f32();
  const baseFx = f.f32(), baseFy = f.f32(), baseFz = f.f32();
  const dx = f.f32(), dy = f.f32(), dz = f.f32();
  const vx = f.f32(), vy = f.f32(), vz = f.f32();
  const nOff = f.f32(), corr = f.f32(), vn = f.f32();

  // Hoist scalar params once outside the voxel loop
  f.get(6).f32Load(0).set(invDt);
  f.get(6).f32Load(4).set(subDt);
  f.get(6).f32Load(8).set(subDtSq);
  f.get(6).f32Load(12).set(velAlpha);
  f.get(6).f32Load(16).set(oneMinusVelAlpha);
  f.get(6).f32Load(20).set(fasciaBiasScale);
  f.get(6).f32Load(24).set(jScale);
  f.get(6).f32Load(28).set(omegaScale);
  f.get(6).f32Load(32).set(dampRatioBase);
  f.get(6).f32Load(36).set(runDampScale);
  f.get(6).f32Load(40).set(pullCoupling);
  f.get(6).i32Load(44).set(repCount);
  f.get(6).f32Load(48).set(accelLimXZ);
  f.get(6).f32Load(52).set(accelLimY);
  f.get(accelLimXZ).get(accelLimXZ).f32Mul().set(accelLimXZSq);
  f.get(accelLimY).get(accelLimY).f32Mul().set(accelLimYSq);
  f.get(6).f32Load(56).set(inertiaXZ);
  f.get(6).f32Load(60).set(inertiaY);
  f.get(6).f32Load(64).set(depthSwing);
  f.get(6).f32Load(68).set(depthAnchorDrop);

  f.get(9).i32Const(1).i32And().set(resetMotion);
  f.get(9).i32Const(1).i32ShrU().i32Const(1).i32And().set(hasMuscle);

  f.i32Const(0).set(i);
  f.get(0).set(stP);
  f.get(1).set(dyP);
  f.get(4).set(plP);
  f.get(5).set(wpP);

  f.block().loop();
  f.get(i).get(7).i32GeS().brIf(1);

  f.get(stP).f32Load(0).set(rx);
  f.get(stP).f32Load(4).set(ry);
  f.get(stP).f32Load(8).set(rz);
  f.get(stP).u8Load(28).set(b1);
  f.get(stP).u8Load(29).set(b2);
  f.get(2).get(b1).i32Const(5).i32Shl().i32Add().set(d1P);

  f.get(b1).get(b2).i32Eq().if_();
    f.get(d1P).f32Load(0).set(brx);
    f.get(d1P).f32Load(4).set(bry);
    f.get(d1P).f32Load(8).set(brz);
    f.get(d1P).f32Load(12).set(brw);
    f.get(d1P).f32Load(16).set(bdx);
    f.get(d1P).f32Load(20).set(bdy);
    f.get(d1P).f32Load(24).set(bdz);
    f.get(d1P).f32Load(28).set(bdw);
  f.else_();
    f.get(stP).f32Load(24).set(w1);
    f.get(2).get(b2).i32Const(5).i32Shl().i32Add().set(d2P);
    f.get(d1P).f32Load(0).set(q1x);
    f.get(d1P).f32Load(4).set(q1y);
    f.get(d1P).f32Load(8).set(q1z);
    f.get(d1P).f32Load(12).set(q1w);
    f.get(d2P).f32Load(0).set(q2x);
    f.get(d2P).f32Load(4).set(q2y);
    f.get(d2P).f32Load(8).set(q2z);
    f.get(d2P).f32Load(12).set(q2w);
    // s2 = dot(q1, q2) < 0 ? -(1 - w1) : (1 - w1)
    f.f32Const(1.0).get(w1).f32Sub().set(s2);
    f.get(q1x).get(q2x).f32Mul()
      .get(q1y).get(q2y).f32Mul().f32Add()
      .get(q1z).get(q2z).f32Mul().f32Add()
      .get(q1w).get(q2w).f32Mul().f32Add()
      .f32Const(0.0).f32Lt().if_();
      f.get(s2).f32Neg().set(s2);
    f.end();
    f.get(q1x).get(w1).f32Mul().get(q2x).get(s2).f32Mul().f32Add().set(brx);
    f.get(q1y).get(w1).f32Mul().get(q2y).get(s2).f32Mul().f32Add().set(bry);
    f.get(q1z).get(w1).f32Mul().get(q2z).get(s2).f32Mul().f32Add().set(brz);
    f.get(q1w).get(w1).f32Mul().get(q2w).get(s2).f32Mul().f32Add().set(brw);
    f.get(d1P).f32Load(16).get(w1).f32Mul().get(d2P).f32Load(16).get(s2).f32Mul().f32Add().set(bdx);
    f.get(d1P).f32Load(20).get(w1).f32Mul().get(d2P).f32Load(20).get(s2).f32Mul().f32Add().set(bdy);
    f.get(d1P).f32Load(24).get(w1).f32Mul().get(d2P).f32Load(24).get(s2).f32Mul().f32Add().set(bdz);
    f.get(d1P).f32Load(28).get(w1).f32Mul().get(d2P).f32Load(28).get(s2).f32Mul().f32Add().set(bdw);
    f.get(brx).get(brx).f32Mul()
      .get(bry).get(bry).f32Mul().f32Add()
      .get(brz).get(brz).f32Mul().f32Add()
      .get(brw).get(brw).f32Mul().f32Add().f32Sqrt().set(rLen);
    f.get(rLen).f32Const(0.0).f32Gt().if_();
      f.f32Const(1.0).get(rLen).f32Div().set(normR);
      f.get(brx).get(normR).f32Mul().set(brx);
      f.get(bry).get(normR).f32Mul().set(bry);
      f.get(brz).get(normR).f32Mul().set(brz);
      f.get(brw).get(normR).f32Mul().set(brw);
      f.get(bdx).get(normR).f32Mul().set(bdx);
      f.get(bdy).get(normR).f32Mul().set(bdy);
      f.get(bdz).get(normR).f32Mul().set(bdz);
      f.get(bdw).get(normR).f32Mul().set(bdw);
    f.end();
  f.end();

  // Translation from dual quaternion
  f.f32Const(2.0)
    .get(bdw).f32Neg().get(brx).f32Mul()
    .get(bdx).get(brw).f32Mul().f32Add()
    .get(bdy).get(brz).f32Mul().f32Sub()
    .get(bdz).get(bry).f32Mul().f32Add()
    .f32Mul().set(tx);
  f.f32Const(2.0)
    .get(bdw).f32Neg().get(bry).f32Mul()
    .get(bdx).get(brz).f32Mul().f32Add()
    .get(bdy).get(brw).f32Mul().f32Add()
    .get(bdz).get(brx).f32Mul().f32Sub()
    .f32Mul().set(ty);
  f.f32Const(2.0)
    .get(bdw).f32Neg().get(brz).f32Mul()
    .get(bdx).get(bry).f32Mul().f32Sub()
    .get(bdy).get(brx).f32Mul().f32Add()
    .get(bdz).get(brw).f32Mul().f32Add()
    .f32Mul().set(tz);

  // Rotate rest position
  f.get(bry).get(rz).f32Mul().get(brz).get(ry).f32Mul().f32Sub().get(brw).get(rx).f32Mul().f32Add().set(ux);
  f.get(brz).get(rx).f32Mul().get(brx).get(rz).f32Mul().f32Sub().get(brw).get(ry).f32Mul().f32Add().set(uy);
  f.get(brx).get(ry).f32Mul().get(bry).get(rx).f32Mul().f32Sub().get(brw).get(rz).f32Mul().f32Add().set(uz);
  f.get(rx).f32Const(2.0).get(bry).get(uz).f32Mul().get(brz).get(uy).f32Mul().f32Sub().f32Mul().f32Add().get(tx).f32Add().set(bx);
  f.get(ry).f32Const(2.0).get(brz).get(ux).f32Mul().get(brx).get(uz).f32Mul().f32Sub().f32Mul().f32Add().get(ty).f32Add().set(by);
  f.get(rz).f32Const(2.0).get(brx).get(uy).f32Mul().get(bry).get(ux).f32Mul().f32Sub().f32Mul().f32Add().get(tz).f32Add().set(bz);

  // Rotate unit muscle normal
  f.get(stP).f32Load(12).set(mnx);
  f.get(stP).f32Load(16).set(mny);
  f.get(stP).f32Load(20).set(mnz);
  f.get(bry).get(mnz).f32Mul().get(brz).get(mny).f32Mul().f32Sub().get(brw).get(mnx).f32Mul().f32Add().set(ux);
  f.get(brz).get(mnx).f32Mul().get(brx).get(mnz).f32Mul().f32Sub().get(brw).get(mny).f32Mul().f32Add().set(uy);
  f.get(brx).get(mny).f32Mul().get(bry).get(mnx).f32Mul().f32Sub().get(brw).get(mnz).f32Mul().f32Add().set(uz);
  f.get(mnx).f32Const(2.0).get(bry).get(uz).f32Mul().get(brz).get(uy).f32Mul().f32Sub().f32Mul().f32Add().set(wnx);
  f.get(mny).f32Const(2.0).get(brz).get(ux).f32Mul().get(brx).get(uz).f32Mul().f32Sub().f32Mul().f32Add().set(wny);
  f.get(mnz).f32Const(2.0).get(brx).get(uy).f32Mul().get(bry).get(ux).f32Mul().f32Sub().f32Mul().f32Add().set(wnz);
  f.get(dyP).get(wnx).f32Store(60);
  f.get(dyP).get(wny).f32Store(64);
  f.get(dyP).get(wnz).f32Store(68);

  // Muscle coupling offset + floor clearance
  f.f32Const(0.0).set(mox);
  f.f32Const(0.0).set(moy);
  f.f32Const(0.0).set(moz);
  f.get(stP).f32Load(60).set(floorScaled);
  f.get(hasMuscle).if_();
    f.get(stP).i32Load(36).set(mIdx);
    f.get(mIdx).i32Const(0).i32GeS().get(mIdx).get(8).i32LtS().i32And().if_();
      f.get(3).get(mIdx).i32Const(FAT_MUS_STRIDE).i32Mul().i32Add().set(mp);
      f.get(stP).f32Load(32).set(envInf);
      f.get(envInf).f32Const(0.0).f32Gt().if_();
        f.get(mp).f32Load(0).get(envInf).f32Mul().set(bulgeOut);
        f.get(wnx).get(bulgeOut).f32Mul().get(mp).f32Load(4).get(envInf).f32Mul().f32Add().set(mox);
        f.get(wny).get(bulgeOut).f32Mul().get(mp).f32Load(8).get(envInf).f32Mul().f32Add().set(moy);
        f.get(wnz).get(bulgeOut).f32Mul().get(mp).f32Load(12).get(envInf).f32Mul().f32Add().set(moz);
        f.get(bx).get(mox).f32Add().set(bx);
        f.get(by).get(moy).f32Add().set(by);
        f.get(bz).get(moz).f32Add().set(bz);
      f.end();
      f.get(floorScaled).get(mp).f32Load(16).get(stP).f32Load(40).f32Mul().f32Add().set(floorScaled);
    f.end();
  f.end();

  f.get(dyP).get(mox).f32Store(72);
  f.get(dyP).get(moy).f32Store(76);
  f.get(dyP).get(moz).f32Store(80);
  f.get(dyP).get(bx).f32Store(48);
  f.get(dyP).get(by).f32Store(52);
  f.get(dyP).get(bz).f32Store(56);
  f.get(floorScaled).f32Const(0.003).f32Max().f32Neg().set(minProj);
  f.get(dyP).get(minProj).f32Store(84);

  // Low-pass filtered anchor velocity and soft-clamped inertial acceleration
  f.get(resetMotion).if_();
    f.f32Const(0.0).set(ax);
    f.f32Const(0.0).set(ay);
    f.f32Const(0.0).set(az);
    f.get(dyP).get(bx).f32Store(0);
    f.get(dyP).get(by).f32Store(4);
    f.get(dyP).get(bz).f32Store(8);
    f.get(dyP).f32Const(0.0).f32Store(12);
    f.get(dyP).f32Const(0.0).f32Store(16);
    f.get(dyP).f32Const(0.0).f32Store(20);
  f.else_();
    f.get(dyP).f32Load(12).set(pvx);
    f.get(dyP).f32Load(16).set(pvy);
    f.get(dyP).f32Load(20).set(pvz);
    f.get(pvx).get(oneMinusVelAlpha).f32Mul()
      .get(bx).get(dyP).f32Load(0).f32Sub().get(invDt).f32Mul().get(velAlpha).f32Mul()
      .f32Add().set(svx);
    f.get(pvy).get(oneMinusVelAlpha).f32Mul()
      .get(by).get(dyP).f32Load(4).f32Sub().get(invDt).f32Mul().get(velAlpha).f32Mul()
      .f32Add().set(svy);
    f.get(pvz).get(oneMinusVelAlpha).f32Mul()
      .get(bz).get(dyP).f32Load(8).f32Sub().get(invDt).f32Mul().get(velAlpha).f32Mul()
      .f32Add().set(svz);

    f.get(svx).get(pvx).f32Sub().get(invDt).f32Mul().set(rawA);
    f.get(rawA).get(accelLimXZ).f32Mul()
      .get(accelLimXZSq).get(rawA).get(rawA).f32Mul().f32Add().f32Sqrt().f32Div().set(ax);
    f.get(svy).get(pvy).f32Sub().get(invDt).f32Mul().set(rawA);
    f.get(rawA).get(accelLimY).f32Mul()
      .get(accelLimYSq).get(rawA).get(rawA).f32Mul().f32Add().f32Sqrt().f32Div().set(ay);
    f.get(svz).get(pvz).f32Sub().get(invDt).f32Mul().set(rawA);
    f.get(rawA).get(accelLimXZ).f32Mul()
      .get(accelLimXZSq).get(rawA).get(rawA).f32Mul().f32Add().f32Sqrt().f32Div().set(az);

    f.get(dyP).get(bx).f32Store(0);
    f.get(dyP).get(by).f32Store(4);
    f.get(dyP).get(bz).f32Store(8);
    f.get(dyP).get(svx).f32Store(12);
    f.get(dyP).get(svy).f32Store(16);
    f.get(dyP).get(svz).f32Store(20);
  f.end();

  // Stage 2a: Fused repeatCount implicit-Euler viscoelastic integration
  // tNorm = clamp((muscleDist - 0.004) / 0.11, 0, 1)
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
  f.get(omega).get(omega).f32Mul().set(omegaSq);
  // computeFatDampingRatio(dampRatioBase, stiff) * runDampScale
  f.f32Const(2.0)
    .get(dampRatioBase)
    .f32Const(1.13).get(stiff).f32Const(0.0).f32Max().f32Const(1.0).f32Min().f32Const(0.32).f32Mul().f32Add()
    .f32Mul().get(runDampScale).f32Mul().f32Mul().get(omega).f32Mul().set(damping);
  f.get(omegaSq).get(pullCoupling).f32Mul()
    .f32Const(1.0).get(stiff).f32Const(0.68).f32Mul().f32Sub().f32Mul().set(pullGain);

  f.get(ax).f32Neg().get(compGain).f32Mul().get(inertiaXZ).f32Mul()
    .get(plP).f32Load(0).get(pullGain).f32Mul().f32Add().set(baseFx);
  f.get(ay).f32Neg().get(compGain).f32Mul().get(inertiaY).f32Mul()
    .get(plP).f32Load(4).get(pullGain).f32Mul().f32Add().set(baseFy);
  f.get(az).f32Neg().get(compGain).f32Mul().get(inertiaXZ).f32Mul()
    .get(plP).f32Load(8).get(pullGain).f32Mul().f32Add().set(baseFz);

  f.f32Const(1.0)
    .f32Const(1.0).get(damping).get(subDt).f32Mul().f32Add()
    .get(omegaSq).get(subDtSq).f32Mul().f32Add().f32Div().set(invDenom);

  f.get(dyP).f32Load(24).set(dx);
  f.get(dyP).f32Load(28).set(dy);
  f.get(dyP).f32Load(32).set(dz);
  f.get(dyP).f32Load(36).set(vx);
  f.get(dyP).f32Load(40).set(vy);
  f.get(dyP).f32Load(44).set(vz);

  f.i32Const(0).set(rep);
  f.block().loop();
    f.get(rep).get(repCount).i32GeS().brIf(1);
    f.get(vx).get(baseFx).get(omegaSq).get(dx).f32Mul().f32Sub().get(subDt).f32Mul().f32Add().get(invDenom).f32Mul().set(vx);
    f.get(vy).get(baseFy).get(omegaSq).get(dy).f32Mul().f32Sub().get(subDt).f32Mul().f32Add().get(invDenom).f32Mul().set(vy);
    f.get(vz).get(baseFz).get(omegaSq).get(dz).f32Mul().f32Sub().get(subDt).f32Mul().f32Add().get(invDenom).f32Mul().set(vz);
    f.get(dx).get(vx).get(subDt).f32Mul().f32Add().set(dx);
    f.get(dy).get(vy).get(subDt).f32Mul().f32Add().set(dy);
    f.get(dz).get(vz).get(subDt).f32Mul().f32Add().set(dz);

    f.get(dx).get(wnx).f32Mul()
      .get(dy).get(wny).f32Mul().f32Add()
      .get(dz).get(wnz).f32Mul().f32Add().set(nOff);
    f.get(nOff).get(minProj).f32Lt().if_();
      f.get(minProj).get(nOff).f32Sub().set(corr);
      f.get(dx).get(corr).get(wnx).f32Mul().f32Add().set(dx);
      f.get(dy).get(corr).get(wny).f32Mul().f32Add().set(dy);
      f.get(dz).get(corr).get(wnz).f32Mul().f32Add().set(dz);
      f.get(vx).get(wnx).f32Mul()
        .get(vy).get(wny).f32Mul().f32Add()
        .get(vz).get(wnz).f32Mul().f32Add().set(vn);
      f.get(vn).f32Const(0.0).f32Lt().if_();
        f.get(vn).f32Const(0.96).f32Mul().set(vn);
        f.get(vx).get(vn).get(wnx).f32Mul().f32Sub().set(vx);
        f.get(vy).get(vn).get(wny).f32Mul().f32Sub().set(vy);
        f.get(vz).get(vn).get(wnz).f32Mul().f32Sub().set(vz);
      f.end();
    f.end();

    f.get(rep).i32Const(1).i32Add().set(rep);
    f.br(0);
  f.end().end();

  f.get(dyP).get(dx).f32Store(24);
  f.get(dyP).get(dy).f32Store(28);
  f.get(dyP).get(dz).f32Store(32);
  f.get(dyP).get(vx).f32Store(36);
  f.get(dyP).get(vy).f32Store(40);
  f.get(dyP).get(vz).f32Store(44);

  // Predicted world position directly into XPBD posPtr
  f.get(wpP).get(bx).get(dx).f32Add().f32Store(0);
  f.get(wpP).get(by).get(dy).f32Add().f32Store(4);
  f.get(wpP).get(bz).get(dz).f32Add().f32Store(8);

  f.get(i).i32Const(1).i32Add().set(i);
  f.get(stP).i32Const(FAT_STATIC_STRIDE).i32Add().set(stP);
  f.get(dyP).i32Const(FAT_STATE_STRIDE).i32Add().set(dyP);
  f.get(plP).i32Const(12).i32Add().set(plP);
  f.get(wpP).i32Const(12).i32Add().set(wpP);
  f.br(0);
  f.end().end();

  return f;
}

/**
 * Fused post-XPBD velocity writeback + optional capsule self-collision (`resolveFatVoxelSelfCollisions`)
 * + Stage 3 muscle-wall floor clamp, safety displacement cap, and writeout of `voxelDisp`, `skinDisp`,
 * and `voxelWorldPos` (in-place into `worldPosPtr`). Returns `maxDispSq` (f32).
 *
 * Params (f32/i32[7]):
 *   +0:maxStepCorr(f32) +4:invSubDtTransfer(f32) +8:stiffnessScale(f32)
 *   +12:fasciaClampScale(f32) +16:reachScale(f32)
 *   +20:doXpbdWriteback(i32) +24:doSelfCol(i32)
 *
 * jointsPtr floats: 0:hipL(3), 12:hipR(3), 24:shL(3), 36:shR(3)
 */
export function buildFatPostXpbdAndFinish(): WasmFn {
  // Params: 0:staticPtr, 1:statePtr, 2:worldPosPtr, 3:skinDispPtr, 4:dispOutPtr,
  //         5:capPtr, 6:partOffPtr, 7:partListPtr, 8:jointsPtr, 9:paramsPtr, 10:vCount
  const f = new WasmFn(
    'fatPostXpbdAndFinish',
    [I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32],
    [F32],
  );

  const i = f.i32(), stP = f.i32(), dyP = f.i32(), wpP = f.i32(), sdP = f.i32(), doP = f.i32();
  const doXpbd = f.i32(), doSelfCol = f.i32(), partA = f.i32(), li = f.i32(), liEnd = f.i32();
  const cPtr = f.i32(), capPart = f.i32();

  const maxStepCorr = f.f32(), maxStepCorrSq = f.f32(), invSubDtTransfer = f.f32();
  const stiffScale = f.f32(), fasciaClampScale = f.f32(), reachScale = f.f32();
  const rawInnerCap = f.f32(), maxSwingCap = f.f32(), tetherKnee = f.f32();
  const maxDispSq = f.f32();

  const ax = f.f32(), ay = f.f32(), az = f.f32();
  const dx = f.f32(), dy = f.f32(), dz = f.f32();
  const vx = f.f32(), vy = f.f32(), vz = f.f32();
  const wnx = f.f32(), wny = f.f32(), wnz = f.f32();
  const cx = f.f32(), cy = f.f32(), cz = f.f32(), cSq = f.f32(), s = f.f32();
  const px = f.f32(), py = f.f32(), pz = f.f32();
  const cax = f.f32(), cay = f.f32(), caz = f.f32();
  const abx = f.f32(), aby = f.f32(), abz = f.f32();
  const t = f.f32(), rx = f.f32(), ry = f.f32(), rz = f.f32();
  const dSq = f.f32(), minR = f.f32(), d = f.f32(), fade = f.f32(), limbPad = f.f32();
  const jx = f.f32(), jy = f.f32(), jz = f.f32(), pen = f.f32();
  const nx = f.f32(), ny = f.f32(), nz = f.f32(), tmp = f.f32();
  const minProj = f.f32(), effStiff = f.f32(), localMax = f.f32();

  const emitJointFade = (jOff: number, baseR: number, addLimbPad: boolean, invSpan: number) => {
    f.get(px).get(8).f32Load(jOff).f32Sub().set(jx);
    f.get(py).get(8).f32Load(jOff + 4).f32Sub().set(jy);
    f.get(pz).get(8).f32Load(jOff + 8).f32Sub().set(jz);
    f.get(jx).get(jx).f32Mul()
      .get(jy).get(jy).f32Mul().f32Add()
      .get(jz).get(jz).f32Mul().f32Add().f32Sqrt();
    if (addLimbPad) {
      f.f32Const(baseR).get(limbPad).f32Add().f32Sub();
    } else {
      f.f32Const(baseR).f32Sub();
    }
    f.f32Const(invSpan).f32Mul().f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(fade);
  };

  f.get(9).f32Load(0).set(maxStepCorr);
  f.get(maxStepCorr).get(maxStepCorr).f32Mul().set(maxStepCorrSq);
  f.get(9).f32Load(4).set(invSubDtTransfer);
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
  f.get(3).set(sdP);
  f.get(4).set(doP);

  f.block().loop();
  f.get(i).get(10).i32GeS().brIf(1);

  f.get(dyP).f32Load(48).set(ax);
  f.get(dyP).f32Load(52).set(ay);
  f.get(dyP).f32Load(56).set(az);
  f.get(dyP).f32Load(24).set(dx);
  f.get(dyP).f32Load(28).set(dy);
  f.get(dyP).f32Load(32).set(dz);
  f.get(dyP).f32Load(36).set(vx);
  f.get(dyP).f32Load(40).set(vy);
  f.get(dyP).f32Load(44).set(vz);
  f.get(dyP).f32Load(60).set(wnx);
  f.get(dyP).f32Load(64).set(wny);
  f.get(dyP).f32Load(68).set(wnz);

  // XPBD position/velocity writeback
  f.get(doXpbd).if_();
    f.get(wpP).f32Load(0).get(ax).f32Sub().get(dx).f32Sub().set(cx);
    f.get(wpP).f32Load(4).get(ay).f32Sub().get(dy).f32Sub().set(cy);
    f.get(wpP).f32Load(8).get(az).f32Sub().get(dz).f32Sub().set(cz);
    f.get(cx).get(cx).f32Mul()
      .get(cy).get(cy).f32Mul().f32Add()
      .get(cz).get(cz).f32Mul().f32Add().set(cSq);
    f.get(cSq).get(maxStepCorrSq).f32Gt().if_();
      f.get(maxStepCorr).get(cSq).f32Sqrt().f32Div().set(s);
      f.get(cx).get(s).f32Mul().set(cx);
      f.get(cy).get(s).f32Mul().set(cy);
      f.get(cz).get(s).f32Mul().set(cz);
    f.end();
    f.get(dx).get(cx).f32Add().set(dx);
    f.get(dy).get(cy).f32Add().set(dy);
    f.get(dz).get(cz).f32Add().set(dz);
    f.get(vx).get(cx).get(invSubDtTransfer).f32Mul().f32Add().set(vx);
    f.get(vy).get(cy).get(invSubDtTransfer).f32Mul().f32Add().set(vy);
    f.get(vz).get(cz).get(invSubDtTransfer).f32Mul().f32Add().set(vz);
  f.end();

  // Optional non-adjacent capsule self-collision (`voxelPad = 0.011`)
  f.get(doSelfCol).if_();
    f.get(stP).u8Load(30).set(partA);
    f.get(6).get(partA).i32Add().u8Load(0).set(li);
    f.get(6).get(partA).i32Add().u8Load(1).set(liEnd);
    f.get(ax).get(dx).f32Add().set(px);
    f.get(ay).get(dy).f32Add().set(py);
    f.get(az).get(dz).f32Add().set(pz);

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
          f.get(wnx).f32Neg().set(nx);
          f.get(wny).f32Neg().set(ny);
          f.get(wnz).f32Neg().set(nz);
        f.end();

        f.get(partA).i32Eqz().if_();
          f.get(nx).get(wnx).f32Mul().get(ny).get(wny).f32Mul().f32Add().get(nz).get(wnz).f32Mul().f32Add().set(tmp);
          f.get(tmp).f32Const(-0.15).f32Gt().if_();
            f.get(tmp).f32Const(0.15).f32Add().f32Const(1.35).f32Mul().set(tmp);
            f.get(nx).get(wnx).get(tmp).f32Mul().f32Sub().set(nx);
            f.get(ny).get(wny).get(tmp).f32Mul().f32Sub().set(ny);
            f.get(nz).get(wnz).get(tmp).f32Mul().f32Sub().set(nz);
            f.get(nx).get(nx).f32Mul().get(ny).get(ny).f32Mul().f32Add().get(nz).get(nz).f32Mul().f32Add().set(tmp);
            f.get(tmp).f32Const(1e-10).f32Gt().if_();
              f.f32Const(1.0).get(tmp).f32Sqrt().f32Div().set(tmp);
              f.get(nx).get(tmp).f32Mul().set(nx);
              f.get(ny).get(tmp).f32Mul().set(ny);
              f.get(nz).get(tmp).f32Mul().set(nz);
            f.else_();
              f.get(wnx).f32Neg().set(nx);
              f.get(wny).f32Neg().set(ny);
              f.get(wnz).f32Neg().set(nz);
            f.end();
          f.end();
        f.end();

        f.get(nx).get(pen).f32Mul().set(cx);
        f.get(ny).get(pen).f32Mul().set(cy);
        f.get(nz).get(pen).f32Mul().set(cz);
        f.get(dx).get(cx).f32Add().set(dx);
        f.get(dy).get(cy).f32Add().set(dy);
        f.get(dz).get(cz).f32Add().set(dz);
        f.get(px).get(cx).f32Add().set(px);
        f.get(py).get(cy).f32Add().set(py);
        f.get(pz).get(cz).f32Add().set(pz);

        f.get(vx).get(nx).f32Mul().get(vy).get(ny).f32Mul().f32Add().get(vz).get(nz).f32Mul().f32Add().set(tmp);
        f.get(tmp).f32Const(0.0).f32Lt().if_();
          f.get(tmp).f32Const(0.85).f32Mul().set(tmp);
          f.get(vx).get(tmp).get(nx).f32Mul().f32Sub().set(vx);
          f.get(vy).get(tmp).get(ny).f32Mul().f32Sub().set(vy);
          f.get(vz).get(tmp).get(nz).f32Mul().f32Sub().set(vz);
        f.end();
      f.end();
      f.get(li).i32Const(1).i32Add().set(li);
      f.br(0);
    f.end().end();
  f.end();

  // Stage 3: Final muscle-wall floor clamp & reach safety envelope
  f.get(dyP).f32Load(84).set(minProj);
  f.get(dx).get(wnx).f32Mul().get(dy).get(wny).f32Mul().f32Add().get(dz).get(wnz).f32Mul().f32Add().set(tmp);
  f.get(tmp).get(minProj).f32Lt().if_();
    f.get(minProj).get(tmp).f32Sub().set(tmp);
    f.get(dx).get(tmp).get(wnx).f32Mul().f32Add().set(dx);
    f.get(dy).get(tmp).get(wny).f32Mul().f32Add().set(dy);
    f.get(dz).get(tmp).get(wnz).f32Mul().f32Add().set(dz);
  f.end();

  f.get(stP).f32Load(44).get(stP).f32Load(48).get(fasciaClampScale).f32Mul().f32Add()
    .f32Const(0.96).f32Min().set(effStiff);
  f.f32Const(0.006).get(stP).f32Load(64).f32Const(0.78).f32Mul().f32Add()
    .get(rawInnerCap).f32Min()
    .get(reachScale).f32Mul()
    .f32Const(1.0).get(effStiff).f32Const(0.85).f32Mul().f32Sub().f32Mul()
    .get(maxSwingCap).f32Min().set(localMax);

  // Progressive soft-knee tether above tetherKnee * localMax (hard clamp when span <= 1e-6)
  f.get(localMax).get(tetherKnee).f32Mul().set(cx);
  f.get(dx).get(dx).f32Mul().get(dy).get(dy).f32Mul().f32Add().get(dz).get(dz).f32Mul().f32Add().set(dSq);
  f.get(dSq).get(cx).get(cx).f32Mul().f32Gt().if_();
    f.get(dSq).f32Sqrt().set(d);
    f.get(localMax).get(cx).f32Sub().set(cy);
    f.get(d).get(cx).f32Sub().set(cz);
    f.get(cy).f32Const(1e-6).f32Gt().if_();
      f.get(cx)
        .get(cz).get(cy).f32Mul()
        .get(cy).get(cy).f32Mul().get(cz).get(cz).f32Mul().f32Add().f32Sqrt()
        .f32Div().f32Add()
        .get(localMax).f32Min().set(tmp);
    f.else_();
      f.get(localMax).set(tmp);
    f.end();
    f.get(tmp).get(d).f32Const(1e-8).f32Max().f32Div().set(s);
    f.get(dx).get(s).f32Mul().set(dx);
    f.get(dy).get(s).f32Mul().set(dy);
    f.get(dz).get(s).f32Mul().set(dz);
    f.get(tmp).get(tmp).f32Mul().set(dSq);
    f.get(d).get(localMax).f32Gt().if_();
      f.get(vx).f32Const(0.72).f32Mul().set(vx);
      f.get(vy).f32Const(0.72).f32Mul().set(vy);
      f.get(vz).f32Const(0.72).f32Mul().set(vz);
    f.end();
  f.end();
  f.get(dSq).get(maxDispSq).f32Max().set(maxDispSq);

  f.get(dyP).get(dx).f32Store(24);
  f.get(dyP).get(dy).f32Store(28);
  f.get(dyP).get(dz).f32Store(32);
  f.get(dyP).get(vx).f32Store(36);
  f.get(dyP).get(vy).f32Store(40);
  f.get(dyP).get(vz).f32Store(44);

  f.get(doP).get(dx).f32Store(0);
  f.get(doP).get(dy).f32Store(4);
  f.get(doP).get(dz).f32Store(8);

  f.get(sdP).get(dx).get(dyP).f32Load(72).f32Add().f32Store(0);
  f.get(sdP).get(dy).get(dyP).f32Load(76).f32Add().f32Store(4);
  f.get(sdP).get(dz).get(dyP).f32Load(80).f32Add().f32Store(8);

  f.get(wpP).get(ax).get(dx).f32Add().f32Store(0);
  f.get(wpP).get(ay).get(dy).f32Add().f32Store(4);
  f.get(wpP).get(az).get(dz).f32Add().f32Store(8);

  f.get(i).i32Const(1).i32Add().set(i);
  f.get(stP).i32Const(FAT_STATIC_STRIDE).i32Add().set(stP);
  f.get(dyP).i32Const(FAT_STATE_STRIDE).i32Add().set(dyP);
  f.get(wpP).i32Const(12).i32Add().set(wpP);
  f.get(sdP).i32Const(12).i32Add().set(sdP);
  f.get(doP).i32Const(12).i32Add().set(doP);
  f.br(0);
  f.end().end();

  f.get(maxDispSq);
  return f;
}
