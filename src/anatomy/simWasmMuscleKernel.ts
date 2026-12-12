/*
 * Purpose: WebAssembly v128 f32x4 SIMD muscle mesh dual-quaternion skinning kernel with belly radial bulge,
 *          contraction flex-bias shifting (Bhaskara rational sine), and inertial/wrap shift.
 * Inputs: 4-vertex AoSoA-4 144-byte blocks and a 96-byte per-muscle parameter block.
 * Outputs: Deformed world positions and rotated unit normals written into linear memory.
 * To change muscle physics dynamics, edit musclePhysics.ts; not this kernel.
 */
import { I32, WasmFn } from './wasmEmit';

/** 36 bytes per muscle vertex in AoSoA-4 layout (144 bytes per 4-vertex SIMD block). */
export const MUSCLE_VERT_STRIDE = 36;

/**
 * Emits `deformMuscle(vertsPtr, posOutPtr, normOutPtr, paramsPtr, vCount, flags)`.
 * AoSoA-4 block (144B = 9 v128):
 *   +0:rx[4], +16:ry[4], +32:rz[4], +48:nx[4], +64:ny[4], +80:nz[4],
 *   +96:axialT[4], +112:sinPiAxialT[4], +128:distalWeight[4]
 * `paramsPtr` (96B = 24 f32):
 *   0..28:  proximal dual-quat (r0x, r0y, r0z, r0w, d0x, d0y, d0z, d0w)
 *   32..60: distal dual-quat pre-multiplied by hemisphere sign `dqSign`
 *   64: flexBiasShift, 68: radialScale, 72: shiftX, 76: shiftY, 80: shiftZ
 * `flags`: bit 0 = crossJoint, bit 1 = hasBias, bit 2 = hasRadial.
 */
export function buildDeformMuscle(): WasmFn {
  const f = new WasmFn('deformMuscle', [I32, I32, I32, I32, I32, I32], []);
  const vPtr = f.i32(), fullEndPtr = f.i32(), rem = f.i32(), pPtr = f.i32(), nPtr = f.i32();
  const isCross = f.i32(), hasBias = f.i32(), hasRadial = f.i32();

  const r0x = f.f32(), r0y = f.f32(), r0z = f.f32(), r0w = f.f32();
  const d0x = f.f32(), d0y = f.f32(), d0z = f.f32(), d0w = f.f32();
  const xx = f.f32(), yy = f.f32(), zz = f.f32();
  const xy = f.f32(), xz = f.f32(), yz = f.f32();
  const wx0 = f.f32(), wy0 = f.f32(), wz0 = f.f32();

  const vm00 = f.v128(), vm01 = f.v128(), vm02 = f.v128();
  const vm10 = f.v128(), vm11 = f.v128(), vm12 = f.v128();
  const vm20 = f.v128(), vm21 = f.v128(), vm22 = f.v128();
  const vt0x = f.v128(), vt0y = f.v128(), vt0z = f.v128();

  const vr0x = f.v128(), vr0y = f.v128(), vr0z = f.v128(), vr0w = f.v128();
  const vd0x = f.v128(), vd0y = f.v128(), vd0z = f.v128(), vd0w = f.v128();
  const vr1x = f.v128(), vr1y = f.v128(), vr1z = f.v128(), vr1w = f.v128();
  const vd1x = f.v128(), vd1y = f.v128(), vd1z = f.v128(), vd1w = f.v128();

  const vFlexBias = f.v128(), vRadScale = f.v128(), vsx = f.v128(), vsy = f.v128(), vsz = f.v128();
  const vOne = f.v128(), vTwo = f.v128(), vZero = f.v128(), vEps = f.v128();
  const vC4 = f.v128(), vC5 = f.v128(), vC16 = f.v128();

  const vrx = f.v128(), vry = f.v128(), vrz = f.v128();
  const vnx = f.v128(), vny = f.v128(), vnz = f.v128();
  const vwx = f.v128(), vwy = f.v128(), vwz = f.v128();
  const vrnx = f.v128(), vrny = f.v128(), vrnz = f.v128();

  const vwD = f.v128(), vwP = f.v128(), vInv = f.v128();
  const vbrx = f.v128(), vbry = f.v128(), vbrz = f.v128(), vbrw = f.v128();
  const vbdx = f.v128(), vbdy = f.v128(), vbdz = f.v128(), vbdw = f.v128();
  const vux = f.v128(), vuy = f.v128(), vuz = f.v128();
  const vsEnv = f.v128(), venv = f.v128(), vts = f.v128(), vu = f.v128(), vro = f.v128();

  f.get(5).i32Const(1).i32And().set(isCross);
  f.get(5).i32Const(2).i32And().set(hasBias);
  f.get(5).i32Const(4).i32And().set(hasRadial);

  f.v128Const(1, 1, 1, 1).set(vOne);
  f.v128Const(2, 2, 2, 2).set(vTwo);
  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1e-6, 1e-6, 1e-6, 1e-6).set(vEps);
  f.v128Const(4, 4, 4, 4).set(vC4);
  f.v128Const(5, 5, 5, 5).set(vC5);
  f.v128Const(16, 16, 16, 16).set(vC16);

  // Load proximal dual-quat and splat 3x3 rotation matrix + translation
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

  f.f32Const(1.0).f32Const(2.0).get(yy).get(zz).f32Add().f32Mul().f32Sub().f32x4Splat().set(vm00);
  f.f32Const(2.0).get(xy).get(wz0).f32Sub().f32Mul().f32x4Splat().set(vm01);
  f.f32Const(2.0).get(xz).get(wy0).f32Add().f32Mul().f32x4Splat().set(vm02);
  f.f32Const(2.0).get(xy).get(wz0).f32Add().f32Mul().f32x4Splat().set(vm10);
  f.f32Const(1.0).f32Const(2.0).get(xx).get(zz).f32Add().f32Mul().f32Sub().f32x4Splat().set(vm11);
  f.f32Const(2.0).get(yz).get(wx0).f32Sub().f32Mul().f32x4Splat().set(vm12);
  f.f32Const(2.0).get(xz).get(wy0).f32Sub().f32Mul().f32x4Splat().set(vm20);
  f.f32Const(2.0).get(yz).get(wx0).f32Add().f32Mul().f32x4Splat().set(vm21);
  f.f32Const(1.0).f32Const(2.0).get(xx).get(yy).f32Add().f32Mul().f32Sub().f32x4Splat().set(vm22);

  f.f32Const(2.0)
    .get(d0w).f32Neg().get(r0x).f32Mul()
    .get(d0x).get(r0w).f32Mul().f32Add()
    .get(d0y).get(r0z).f32Mul().f32Sub()
    .get(d0z).get(r0y).f32Mul().f32Add()
    .f32Mul().f32x4Splat().set(vt0x);
  f.f32Const(2.0)
    .get(d0w).f32Neg().get(r0y).f32Mul()
    .get(d0x).get(r0z).f32Mul().f32Add()
    .get(d0y).get(r0w).f32Mul().f32Add()
    .get(d0z).get(r0x).f32Mul().f32Sub()
    .f32Mul().f32x4Splat().set(vt0y);
  f.f32Const(2.0)
    .get(d0w).f32Neg().get(r0z).f32Mul()
    .get(d0x).get(r0y).f32Mul().f32Sub()
    .get(d0y).get(r0x).f32Mul().f32Add()
    .get(d0z).get(r0w).f32Mul().f32Add()
    .f32Mul().f32x4Splat().set(vt0z);

  f.get(isCross).if_();
    f.get(r0x).f32x4Splat().set(vr0x); f.get(r0y).f32x4Splat().set(vr0y);
    f.get(r0z).f32x4Splat().set(vr0z); f.get(r0w).f32x4Splat().set(vr0w);
    f.get(d0x).f32x4Splat().set(vd0x); f.get(d0y).f32x4Splat().set(vd0y);
    f.get(d0z).f32x4Splat().set(vd0z); f.get(d0w).f32x4Splat().set(vd0w);
    f.get(3).v128Load32Splat(32).set(vr1x); f.get(3).v128Load32Splat(36).set(vr1y);
    f.get(3).v128Load32Splat(40).set(vr1z); f.get(3).v128Load32Splat(44).set(vr1w);
    f.get(3).v128Load32Splat(48).set(vd1x); f.get(3).v128Load32Splat(52).set(vd1y);
    f.get(3).v128Load32Splat(56).set(vd1z); f.get(3).v128Load32Splat(60).set(vd1w);
  f.end();

  f.get(3).v128Load32Splat(64).set(vFlexBias);
  f.get(3).v128Load32Splat(68).set(vRadScale);
  f.get(3).v128Load32Splat(72).set(vsx);
  f.get(3).v128Load32Splat(76).set(vsy);
  f.get(3).v128Load32Splat(80).set(vsz);

  f.get(0).set(vPtr);
  f.get(0).get(4).i32Const(2).i32ShrU().i32Const(144).i32Mul().i32Add().set(fullEndPtr);
  f.get(4).i32Const(3).i32And().set(rem);
  f.get(1).set(pPtr);
  f.get(2).set(nPtr);

  const emitRigid4 = () => {
    f.get(vm00).get(vrx).f32x4Mul()
      .get(vm01).get(vry).f32x4Mul().f32x4Add()
      .get(vm02).get(vrz).f32x4Mul().f32x4Add()
      .get(vt0x).f32x4Add().set(vwx);
    f.get(vm10).get(vrx).f32x4Mul()
      .get(vm11).get(vry).f32x4Mul().f32x4Add()
      .get(vm12).get(vrz).f32x4Mul().f32x4Add()
      .get(vt0y).f32x4Add().set(vwy);
    f.get(vm20).get(vrx).f32x4Mul()
      .get(vm21).get(vry).f32x4Mul().f32x4Add()
      .get(vm22).get(vrz).f32x4Mul().f32x4Add()
      .get(vt0z).f32x4Add().set(vwz);

    f.get(vm00).get(vnx).f32x4Mul()
      .get(vm01).get(vny).f32x4Mul().f32x4Add()
      .get(vm02).get(vnz).f32x4Mul().f32x4Add().set(vrnx);
    f.get(vm10).get(vnx).f32x4Mul()
      .get(vm11).get(vny).f32x4Mul().f32x4Add()
      .get(vm12).get(vnz).f32x4Mul().f32x4Add().set(vrny);
    f.get(vm20).get(vnx).f32x4Mul()
      .get(vm21).get(vny).f32x4Mul().f32x4Add()
      .get(vm22).get(vnz).f32x4Mul().f32x4Add().set(vrnz);
  };

  const emitBlockCompute = () => {
    f.get(vPtr).v128Load(0).set(vrx);
    f.get(vPtr).v128Load(16).set(vry);
    f.get(vPtr).v128Load(32).set(vrz);
    f.get(vPtr).v128Load(48).set(vnx);
    f.get(vPtr).v128Load(64).set(vny);
    f.get(vPtr).v128Load(80).set(vnz);

    f.get(isCross).if_();
      f.get(vPtr).v128Load(128).set(vwD);
      f.get(vwD).get(vEps).f32x4Gt().v128AnyTrue().i32Eqz().if_();
        emitRigid4();
      f.else_();
        f.get(vOne).get(vwD).f32x4Sub().set(vwP);
        f.get(vr0x).get(vwP).f32x4Mul().get(vr1x).get(vwD).f32x4Mul().f32x4Add().set(vbrx);
        f.get(vr0y).get(vwP).f32x4Mul().get(vr1y).get(vwD).f32x4Mul().f32x4Add().set(vbry);
        f.get(vr0z).get(vwP).f32x4Mul().get(vr1z).get(vwD).f32x4Mul().f32x4Add().set(vbrz);
        f.get(vr0w).get(vwP).f32x4Mul().get(vr1w).get(vwD).f32x4Mul().f32x4Add().set(vbrw);
        f.get(vd0x).get(vwP).f32x4Mul().get(vd1x).get(vwD).f32x4Mul().f32x4Add().set(vbdx);
        f.get(vd0y).get(vwP).f32x4Mul().get(vd1y).get(vwD).f32x4Mul().f32x4Add().set(vbdy);
        f.get(vd0z).get(vwP).f32x4Mul().get(vd1z).get(vwD).f32x4Mul().f32x4Add().set(vbdz);
        f.get(vd0w).get(vwP).f32x4Mul().get(vd1w).get(vwD).f32x4Mul().f32x4Add().set(vbdw);

        f.get(vOne).get(
          f.get(vbrx).get(vbrx).f32x4Mul()
            .get(vbry).get(vbry).f32x4Mul().f32x4Add()
            .get(vbrz).get(vbrz).f32x4Mul().f32x4Add()
            .get(vbrw).get(vbrw).f32x4Mul().f32x4Add().f32x4Sqrt()
            .get(vOne).f32x4Max(),
        );
        // Wait: keep stack clean: compute len first, then inv = 1 / max(len, 1e-20)
        // Pop dummy vOne? Don't push extra! Rewrite cleanly below.
      f.end();
    f.end();
  };
  void emitBlockCompute;

  const emitCompute4 = () => {
    f.get(vPtr).v128Load(0).set(vrx);
    f.get(vPtr).v128Load(16).set(vry);
    f.get(vPtr).v128Load(32).set(vrz);
    f.get(vPtr).v128Load(48).set(vnx);
    f.get(vPtr).v128Load(64).set(vny);
    f.get(vPtr).v128Load(80).set(vnz);

    f.get(isCross).if_();
      f.get(vPtr).v128Load(128).set(vwD);
      f.get(vwD).get(vEps).f32x4Gt().v128AnyTrue().i32Eqz().if_();
        emitRigid4();
      f.else_();
        f.get(vOne).get(vwD).f32x4Sub().set(vwP);
        f.get(vr0x).get(vwP).f32x4Mul().get(vr1x).get(vwD).f32x4Mul().f32x4Add().set(vbrx);
        f.get(vr0y).get(vwP).f32x4Mul().get(vr1y).get(vwD).f32x4Mul().f32x4Add().set(vbry);
        f.get(vr0z).get(vwP).f32x4Mul().get(vr1z).get(vwD).f32x4Mul().f32x4Add().set(vbrz);
        f.get(vr0w).get(vwP).f32x4Mul().get(vr1w).get(vwD).f32x4Mul().f32x4Add().set(vbrw);
        f.get(vd0x).get(vwP).f32x4Mul().get(vd1x).get(vwD).f32x4Mul().f32x4Add().set(vbdx);
        f.get(vd0y).get(vwP).f32x4Mul().get(vd1y).get(vwD).f32x4Mul().f32x4Add().set(vbdy);
        f.get(vd0z).get(vwP).f32x4Mul().get(vd1z).get(vwD).f32x4Mul().f32x4Add().set(vbdz);
        f.get(vd0w).get(vwP).f32x4Mul().get(vd1w).get(vwD).f32x4Mul().f32x4Add().set(vbdw);

        f.get(vOne)
          .get(vbrx).get(vbrx).f32x4Mul()
          .get(vbry).get(vbry).f32x4Mul().f32x4Add()
          .get(vbrz).get(vbrz).f32x4Mul().f32x4Add()
          .get(vbrw).get(vbrw).f32x4Mul().f32x4Add()
          .f32x4Sqrt().get(vEps).f32x4Max().f32x4Div().set(vInv);
        f.get(vbrx).get(vInv).f32x4Mul().set(vbrx);
        f.get(vbry).get(vInv).f32x4Mul().set(vbry);
        f.get(vbrz).get(vInv).f32x4Mul().set(vbrz);
        f.get(vbrw).get(vInv).f32x4Mul().set(vbrw);
        f.get(vbdx).get(vInv).f32x4Mul().set(vbdx);
        f.get(vbdy).get(vInv).f32x4Mul().set(vbdy);
        f.get(vbdz).get(vInv).f32x4Mul().set(vbdz);
        f.get(vbdw).get(vInv).f32x4Mul().set(vbdw);

        f.get(vbry).get(vrz).f32x4Mul().get(vbrz).get(vry).f32x4Mul().f32x4Sub()
          .get(vbrw).get(vrx).f32x4Mul().f32x4Add().set(vux);
        f.get(vbrz).get(vrx).f32x4Mul().get(vbrx).get(vrz).f32x4Mul().f32x4Sub()
          .get(vbrw).get(vry).f32x4Mul().f32x4Add().set(vuy);
        f.get(vbrx).get(vry).f32x4Mul().get(vbry).get(vrx).f32x4Mul().f32x4Sub()
          .get(vbrw).get(vrz).f32x4Mul().f32x4Add().set(vuz);

        f.get(vrx).get(vTwo).get(vbry).get(vuz).f32x4Mul().get(vbrz).get(vuy).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add()
          .get(vTwo)
          .get(vbdw).f32x4Neg().get(vbrx).f32x4Mul()
          .get(vbdx).get(vbrw).f32x4Mul().f32x4Add()
          .get(vbdy).get(vbrz).f32x4Mul().f32x4Sub()
          .get(vbdz).get(vbry).f32x4Mul().f32x4Add()
          .f32x4Mul().f32x4Add().set(vwx);
        f.get(vry).get(vTwo).get(vbrz).get(vux).f32x4Mul().get(vbrx).get(vuz).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add()
          .get(vTwo)
          .get(vbdw).f32x4Neg().get(vbry).f32x4Mul()
          .get(vbdx).get(vbrz).f32x4Mul().f32x4Add()
          .get(vbdy).get(vbrw).f32x4Mul().f32x4Add()
          .get(vbdz).get(vbrx).f32x4Mul().f32x4Sub()
          .f32x4Mul().f32x4Add().set(vwy);
        f.get(vrz).get(vTwo).get(vbrx).get(vuy).f32x4Mul().get(vbry).get(vux).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add()
          .get(vTwo)
          .get(vbdw).f32x4Neg().get(vbrz).f32x4Mul()
          .get(vbdx).get(vbry).f32x4Mul().f32x4Sub()
          .get(vbdy).get(vbrx).f32x4Mul().f32x4Add()
          .get(vbdz).get(vbrw).f32x4Mul().f32x4Add()
          .f32x4Mul().f32x4Add().set(vwz);

        f.get(vbry).get(vnz).f32x4Mul().get(vbrz).get(vny).f32x4Mul().f32x4Sub()
          .get(vbrw).get(vnx).f32x4Mul().f32x4Add().set(vux);
        f.get(vbrz).get(vnx).f32x4Mul().get(vbrx).get(vnz).f32x4Mul().f32x4Sub()
          .get(vbrw).get(vny).f32x4Mul().f32x4Add().set(vuy);
        f.get(vbrx).get(vny).f32x4Mul().get(vbry).get(vnx).f32x4Mul().f32x4Sub()
          .get(vbrw).get(vnz).f32x4Mul().f32x4Add().set(vuz);

        f.get(vnx).get(vTwo).get(vbry).get(vuz).f32x4Mul().get(vbrz).get(vuy).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add().set(vrnx);
        f.get(vny).get(vTwo).get(vbrz).get(vux).f32x4Mul().get(vbrx).get(vuz).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add().set(vrny);
        f.get(vnz).get(vTwo).get(vbrx).get(vuy).f32x4Mul().get(vbry).get(vux).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add().set(vrnz);
      f.end();
    f.else_();
      emitRigid4();
    f.end();

    f.get(vPtr).v128Load(112).set(vsEnv);
    f.get(hasBias).if_();
      f.get(vPtr).v128Load(96).get(vFlexBias).get(vsEnv).f32x4Mul().f32x4Sub()
        .get(vZero).f32x4Max().get(vOne).f32x4Min().set(vts);
      f.get(vts).get(vOne).get(vts).f32x4Sub().f32x4Mul().set(vu);
      f.get(vC16).get(vu).f32x4Mul()
        .get(vC5).get(vC4).get(vu).f32x4Mul().f32x4Sub()
        .f32x4Div().set(venv);
    f.else_();
      f.get(vsEnv).set(venv);
    f.end();

    f.get(hasRadial).if_();
      f.get(venv).get(vRadScale).f32x4Mul().set(vro);
      f.get(vwx).get(vrnx).get(vro).f32x4Mul().f32x4Add().set(vwx);
      f.get(vwy).get(vrny).get(vro).f32x4Mul().f32x4Add().set(vwy);
      f.get(vwz).get(vrnz).get(vro).f32x4Mul().f32x4Add().set(vwz);
    f.end();

    f.get(vwx).get(vsx).get(venv).f32x4Mul().f32x4Add().set(vwx);
    f.get(vwy).get(vsy).get(venv).f32x4Mul().f32x4Add().set(vwy);
    f.get(vwz).get(vsz).get(venv).f32x4Mul().f32x4Add().set(vwz);
  };

  const emitStoreLane = (lane: number, byteOff: number) => {
    f.get(pPtr).get(vwx).v128Store32Lane(lane, byteOff);
    f.get(pPtr).get(vwy).v128Store32Lane(lane, byteOff + 4);
    f.get(pPtr).get(vwz).v128Store32Lane(lane, byteOff + 8);
    f.get(nPtr).get(vrnx).v128Store32Lane(lane, byteOff);
    f.get(nPtr).get(vrny).v128Store32Lane(lane, byteOff + 4);
    f.get(nPtr).get(vrnz).v128Store32Lane(lane, byteOff + 8);
  };

  f.block().loop();
    f.get(vPtr).get(fullEndPtr).i32GeS().brIf(1);
    emitCompute4();
    emitStoreLane(0, 0);
    emitStoreLane(1, 12);
    emitStoreLane(2, 24);
    emitStoreLane(3, 36);
    f.get(vPtr).i32Const(144).i32Add().set(vPtr);
    f.get(pPtr).i32Const(48).i32Add().set(pPtr);
    f.get(nPtr).i32Const(48).i32Add().set(nPtr);
    f.br(0);
  f.end().end();

  f.get(rem).i32Const(0).i32GtS().if_();
    emitCompute4();
    emitStoreLane(0, 0);
    f.get(rem).i32Const(1).i32GtS().if_();
      emitStoreLane(1, 12);
      f.get(rem).i32Const(2).i32GtS().if_();
        emitStoreLane(2, 24);
      f.end();
    f.end();
  f.end();

  return f;
}
