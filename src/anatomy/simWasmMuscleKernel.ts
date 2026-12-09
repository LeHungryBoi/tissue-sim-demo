/*
 * Purpose: WebAssembly f32 muscle mesh dual-quaternion skinning kernel with belly radial bulge,
 *          contraction flex-bias shifting (Bhaskara rational sine), and inertial/wrap shift.
 * Inputs: Interleaved 36-byte vertex descriptors and a 96-byte per-muscle parameter block.
 * Outputs: Deformed world positions and rotated unit normals written into linear memory.
 * To change muscle physics dynamics, edit musclePhysics.ts; not this kernel.
 */
import { F32, I32, WasmFn } from './wasmEmit';

/** 36 bytes per muscle vertex: [rx, ry, rz, nx, ny, nz, axialT, sinPiAxialT, distalWeight]. */
export const MUSCLE_VERT_STRIDE = 36;

/**
 * Emits `deformMuscle(vertsPtr, posOutPtr, normOutPtr, paramsPtr, vCount, flags)`.
 * `paramsPtr` (96B = 24 f32):
 *   0..28:  proximal dual-quat (r0x, r0y, r0z, r0w, d0x, d0y, d0z, d0w)
 *   32..60: distal dual-quat pre-multiplied by hemisphere sign `dqSign`
 *   64: flexBiasShift, 68: radialScale, 72: shiftX, 76: shiftY, 80: shiftZ
 * `flags`: bit 0 = crossJoint, bit 1 = hasBias, bit 2 = hasRadial.
 */
export function buildDeformMuscle(): WasmFn {
  const f = new WasmFn('deformMuscle', [I32, I32, I32, I32, I32, I32], []);
  const vPtr = f.i32(), endPtr = f.i32(), pPtr = f.i32(), nPtr = f.i32();
  const isCross = f.i32(), hasBias = f.i32(), hasRadial = f.i32();

  const r0x = f.f32(), r0y = f.f32(), r0z = f.f32(), r0w = f.f32();
  const d0x = f.f32(), d0y = f.f32(), d0z = f.f32(), d0w = f.f32();
  const r1x = f.f32(), r1y = f.f32(), r1z = f.f32(), r1w = f.f32();
  const d1x = f.f32(), d1y = f.f32(), d1z = f.f32(), d1w = f.f32();

  const m00 = f.f32(), m01 = f.f32(), m02 = f.f32();
  const m10 = f.f32(), m11 = f.f32(), m12 = f.f32();
  const m20 = f.f32(), m21 = f.f32(), m22 = f.f32();
  const t0x = f.f32(), t0y = f.f32(), t0z = f.f32();

  const xx = f.f32(), yy = f.f32(), zz = f.f32();
  const xy = f.f32(), xz = f.f32(), yz = f.f32();
  const wx0 = f.f32(), wy0 = f.f32(), wz0 = f.f32();

  const flexBias = f.f32(), radScale = f.f32(), sx = f.f32(), sy = f.f32(), sz = f.f32();
  const rx = f.f32(), ry = f.f32(), rz = f.f32();
  const nx = f.f32(), ny = f.f32(), nz = f.f32();
  const wx = f.f32(), wy = f.f32(), wz = f.f32();
  const rnx = f.f32(), rny = f.f32(), rnz = f.f32();

  const wD = f.f32(), wP = f.f32(), invLen = f.f32();
  const brx = f.f32(), bry = f.f32(), brz = f.f32(), brw = f.f32();
  const bdx = f.f32(), bdy = f.f32(), bdz = f.f32(), bdw = f.f32();
  const ux = f.f32(), uy = f.f32(), uz = f.f32();
  const sEnv = f.f32(), env = f.f32(), ts = f.f32(), u = f.f32(), ro = f.f32();

  f.get(5).i32Const(1).i32And().set(isCross);
  f.get(5).i32Const(2).i32And().set(hasBias);
  f.get(5).i32Const(4).i32And().set(hasRadial);

  // Load proximal dual-quat and precompute 3x3 rotation matrix + translation
  f.get(3).f32Load(0).set(r0x);
  f.get(3).f32Load(4).set(r0y);
  f.get(3).f32Load(8).set(r0z);
  f.get(3).f32Load(12).set(r0w);
  f.get(3).f32Load(16).set(d0x);
  f.get(3).f32Load(20).set(d0y);
  f.get(3).f32Load(24).set(d0z);
  f.get(3).f32Load(28).set(d0w);

  f.get(r0x).get(r0x).f32Mul().set(xx);
  f.get(r0y).get(r0y).f32Mul().set(yy);
  f.get(r0z).get(r0z).f32Mul().set(zz);
  f.get(r0x).get(r0y).f32Mul().set(xy);
  f.get(r0x).get(r0z).f32Mul().set(xz);
  f.get(r0y).get(r0z).f32Mul().set(yz);
  f.get(r0w).get(r0x).f32Mul().set(wx0);
  f.get(r0w).get(r0y).f32Mul().set(wy0);
  f.get(r0w).get(r0z).f32Mul().set(wz0);

  f.f32Const(1.0).f32Const(2.0).get(yy).get(zz).f32Add().f32Mul().f32Sub().set(m00);
  f.f32Const(2.0).get(xy).get(wz0).f32Sub().f32Mul().set(m01);
  f.f32Const(2.0).get(xz).get(wy0).f32Add().f32Mul().set(m02);
  f.f32Const(2.0).get(xy).get(wz0).f32Add().f32Mul().set(m10);
  f.f32Const(1.0).f32Const(2.0).get(xx).get(zz).f32Add().f32Mul().f32Sub().set(m11);
  f.f32Const(2.0).get(yz).get(wx0).f32Sub().f32Mul().set(m12);
  f.f32Const(2.0).get(xz).get(wy0).f32Sub().f32Mul().set(m20);
  f.f32Const(2.0).get(yz).get(wx0).f32Add().f32Mul().set(m21);
  f.f32Const(1.0).f32Const(2.0).get(xx).get(yy).f32Add().f32Mul().f32Sub().set(m22);

  f.f32Const(2.0)
    .get(d0w).f32Neg().get(r0x).f32Mul()
    .get(d0x).get(r0w).f32Mul().f32Add()
    .get(d0y).get(r0z).f32Mul().f32Sub()
    .get(d0z).get(r0y).f32Mul().f32Add()
    .f32Mul().set(t0x);
  f.f32Const(2.0)
    .get(d0w).f32Neg().get(r0y).f32Mul()
    .get(d0x).get(r0z).f32Mul().f32Add()
    .get(d0y).get(r0w).f32Mul().f32Add()
    .get(d0z).get(r0x).f32Mul().f32Sub()
    .f32Mul().set(t0y);
  f.f32Const(2.0)
    .get(d0w).f32Neg().get(r0z).f32Mul()
    .get(d0x).get(r0y).f32Mul().f32Sub()
    .get(d0y).get(r0x).f32Mul().f32Add()
    .get(d0z).get(r0w).f32Mul().f32Add()
    .f32Mul().set(t0z);

  f.get(isCross).if_();
    f.get(3).f32Load(32).set(r1x);
    f.get(3).f32Load(36).set(r1y);
    f.get(3).f32Load(40).set(r1z);
    f.get(3).f32Load(44).set(r1w);
    f.get(3).f32Load(48).set(d1x);
    f.get(3).f32Load(52).set(d1y);
    f.get(3).f32Load(56).set(d1z);
    f.get(3).f32Load(60).set(d1w);
  f.end();

  f.get(3).f32Load(64).set(flexBias);
  f.get(3).f32Load(68).set(radScale);
  f.get(3).f32Load(72).set(sx);
  f.get(3).f32Load(76).set(sy);
  f.get(3).f32Load(80).set(sz);

  f.get(0).set(vPtr);
  f.get(0).get(4).i32Const(MUSCLE_VERT_STRIDE).i32Mul().i32Add().set(endPtr);
  f.get(1).set(pPtr);
  f.get(2).set(nPtr);

  const emitRigid = () => {
    f.get(m00).get(rx).f32Mul().get(m01).get(ry).f32Mul().f32Add().get(m02).get(rz).f32Mul().f32Add().get(t0x).f32Add().set(wx);
    f.get(m10).get(rx).f32Mul().get(m11).get(ry).f32Mul().f32Add().get(m12).get(rz).f32Mul().f32Add().get(t0y).f32Add().set(wy);
    f.get(m20).get(rx).f32Mul().get(m21).get(ry).f32Mul().f32Add().get(m22).get(rz).f32Mul().f32Add().get(t0z).f32Add().set(wz);
    f.get(m00).get(nx).f32Mul().get(m01).get(ny).f32Mul().f32Add().get(m02).get(nz).f32Mul().f32Add().set(rnx);
    f.get(m10).get(nx).f32Mul().get(m11).get(ny).f32Mul().f32Add().get(m12).get(nz).f32Mul().f32Add().set(rny);
    f.get(m20).get(nx).f32Mul().get(m21).get(ny).f32Mul().f32Add().get(m22).get(nz).f32Mul().f32Add().set(rnz);
  };

  f.block().loop();
    f.get(vPtr).get(endPtr).i32GeS().brIf(1);

    f.get(vPtr).f32Load(0).set(rx);
    f.get(vPtr).f32Load(4).set(ry);
    f.get(vPtr).f32Load(8).set(rz);
    f.get(vPtr).f32Load(12).set(nx);
    f.get(vPtr).f32Load(16).set(ny);
    f.get(vPtr).f32Load(20).set(nz);

    f.get(isCross).if_();
      f.get(vPtr).f32Load(32).set(wD);
      f.get(wD).f32Const(1e-6).f32Le().if_();
        emitRigid();
      f.else_();
        f.f32Const(1.0).get(wD).f32Sub().set(wP);
        f.get(r0x).get(wP).f32Mul().get(r1x).get(wD).f32Mul().f32Add().set(brx);
        f.get(r0y).get(wP).f32Mul().get(r1y).get(wD).f32Mul().f32Add().set(bry);
        f.get(r0z).get(wP).f32Mul().get(r1z).get(wD).f32Mul().f32Add().set(brz);
        f.get(r0w).get(wP).f32Mul().get(r1w).get(wD).f32Mul().f32Add().set(brw);
        f.get(d0x).get(wP).f32Mul().get(d1x).get(wD).f32Mul().f32Add().set(bdx);
        f.get(d0y).get(wP).f32Mul().get(d1y).get(wD).f32Mul().f32Add().set(bdy);
        f.get(d0z).get(wP).f32Mul().get(d1z).get(wD).f32Mul().f32Add().set(bdz);
        f.get(d0w).get(wP).f32Mul().get(d1w).get(wD).f32Mul().f32Add().set(bdw);

        f.get(brx).get(brx).f32Mul()
          .get(bry).get(bry).f32Mul().f32Add()
          .get(brz).get(brz).f32Mul().f32Add()
          .get(brw).get(brw).f32Mul().f32Add().f32Sqrt().set(invLen);
        f.get(invLen).f32Const(0.0).f32Gt().if_();
          f.f32Const(1.0).get(invLen).f32Div().set(invLen);
        f.else_();
          f.f32Const(1.0).set(invLen);
        f.end();
        f.get(brx).get(invLen).f32Mul().set(brx);
        f.get(bry).get(invLen).f32Mul().set(bry);
        f.get(brz).get(invLen).f32Mul().set(brz);
        f.get(brw).get(invLen).f32Mul().set(brw);
        f.get(bdx).get(invLen).f32Mul().set(bdx);
        f.get(bdy).get(invLen).f32Mul().set(bdy);
        f.get(bdz).get(invLen).f32Mul().set(bdz);
        f.get(bdw).get(invLen).f32Mul().set(bdw);

        f.get(bry).get(rz).f32Mul().get(brz).get(ry).f32Mul().f32Sub().get(brw).get(rx).f32Mul().f32Add().set(ux);
        f.get(brz).get(rx).f32Mul().get(brx).get(rz).f32Mul().f32Sub().get(brw).get(ry).f32Mul().f32Add().set(uy);
        f.get(brx).get(ry).f32Mul().get(bry).get(rx).f32Mul().f32Sub().get(brw).get(rz).f32Mul().f32Add().set(uz);

        f.get(rx).f32Const(2.0).get(bry).get(uz).f32Mul().get(brz).get(uy).f32Mul().f32Sub().f32Mul().f32Add()
          .f32Const(2.0)
          .get(bdw).f32Neg().get(brx).f32Mul()
          .get(bdx).get(brw).f32Mul().f32Add()
          .get(bdy).get(brz).f32Mul().f32Sub()
          .get(bdz).get(bry).f32Mul().f32Add()
          .f32Mul().f32Add().set(wx);
        f.get(ry).f32Const(2.0).get(brz).get(ux).f32Mul().get(brx).get(uz).f32Mul().f32Sub().f32Mul().f32Add()
          .f32Const(2.0)
          .get(bdw).f32Neg().get(bry).f32Mul()
          .get(bdx).get(brz).f32Mul().f32Add()
          .get(bdy).get(brw).f32Mul().f32Add()
          .get(bdz).get(brx).f32Mul().f32Sub()
          .f32Mul().f32Add().set(wy);
        f.get(rz).f32Const(2.0).get(brx).get(uy).f32Mul().get(bry).get(ux).f32Mul().f32Sub().f32Mul().f32Add()
          .f32Const(2.0)
          .get(bdw).f32Neg().get(brz).f32Mul()
          .get(bdx).get(bry).f32Mul().f32Sub()
          .get(bdy).get(brx).f32Mul().f32Add()
          .get(bdz).get(brw).f32Mul().f32Add()
          .f32Mul().f32Add().set(wz);

        f.get(bry).get(nz).f32Mul().get(brz).get(ny).f32Mul().f32Sub().get(brw).get(nx).f32Mul().f32Add().set(ux);
        f.get(brz).get(nx).f32Mul().get(brx).get(nz).f32Mul().f32Sub().get(brw).get(ny).f32Mul().f32Add().set(uy);
        f.get(brx).get(ny).f32Mul().get(bry).get(nx).f32Mul().f32Sub().get(brw).get(nz).f32Mul().f32Add().set(uz);
        f.get(nx).f32Const(2.0).get(bry).get(uz).f32Mul().get(brz).get(uy).f32Mul().f32Sub().f32Mul().f32Add().set(rnx);
        f.get(ny).f32Const(2.0).get(brz).get(ux).f32Mul().get(brx).get(uz).f32Mul().f32Sub().f32Mul().f32Add().set(rny);
        f.get(nz).f32Const(2.0).get(brx).get(uy).f32Mul().get(bry).get(ux).f32Mul().f32Sub().f32Mul().f32Add().set(rnz);
      f.end();
    f.else_();
      emitRigid();
    f.end();

    f.get(nPtr).get(rnx).f32Store(0);
    f.get(nPtr).get(rny).f32Store(4);
    f.get(nPtr).get(rnz).f32Store(8);

    f.get(vPtr).f32Load(28).set(sEnv);
    f.get(hasBias).if_();
      f.get(vPtr).f32Load(24).get(flexBias).get(sEnv).f32Mul().f32Sub()
        .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(ts);
      f.get(ts).f32Const(1.0).get(ts).f32Sub().f32Mul().set(u);
      f.f32Const(16.0).get(u).f32Mul()
        .f32Const(5.0).f32Const(4.0).get(u).f32Mul().f32Sub()
        .f32Div().set(env);
    f.else_();
      f.get(sEnv).set(env);
    f.end();

    f.get(hasRadial).if_();
      f.get(env).get(radScale).f32Mul().set(ro);
      f.get(wx).get(rnx).get(ro).f32Mul().f32Add().set(wx);
      f.get(wy).get(rny).get(ro).f32Mul().f32Add().set(wy);
      f.get(wz).get(rnz).get(ro).f32Mul().f32Add().set(wz);
    f.end();

    f.get(pPtr).get(wx).get(sx).get(env).f32Mul().f32Add().f32Store(0);
    f.get(pPtr).get(wy).get(sy).get(env).f32Mul().f32Add().f32Store(4);
    f.get(pPtr).get(wz).get(sz).get(env).f32Mul().f32Add().f32Store(8);

    f.get(vPtr).i32Const(MUSCLE_VERT_STRIDE).i32Add().set(vPtr);
    f.get(pPtr).i32Const(12).i32Add().set(pPtr);
    f.get(nPtr).i32Const(12).i32Add().set(nPtr);
    f.br(0);
  f.end().end();
  return f;
}
