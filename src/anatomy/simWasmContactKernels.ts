/*
 * Purpose: WebAssembly f32 kernels for bilateral glute/inner-thigh contact, skin-to-fat pull
 *          scatter/normalization, fast v128 linear-memory buffer copy, and 16B<->12B vertex packing.
 * Inputs: Pre-packed vertex contact records and voxel scatter slots in SkinWasmCache.
 * Outputs: WasmFn builders (gluteThighContact, skinScatterPull, copyBytesV128, pack16To12, unpack12To16).
 * To modify low-level opcodes edit wasmEmit.ts; to modify contact rules check gluteThighContact.ts.
 */
import { F32, I32, WasmFn } from './wasmEmit';

/** Fast 16-byte SIMD linear-memory copy (4-byte aligned pointers/counts). */
export function buildCopyBytesV128(): WasmFn {
  // Params: 0:dstPtr, 1:srcPtr, 2:byteCount
  const f = new WasmFn('copyBytesV128', [I32, I32, I32], []);
  const dst = f.i32(), src = f.i32(), end16 = f.i32(), end = f.i32();

  f.get(0).set(dst);
  f.get(1).set(src);
  f.get(1).get(2).i32Add().set(end);
  f.get(end).i32Const(15).i32Sub().set(end16);

  f.block().loop();
    f.get(src).get(end16).i32GtS().brIf(1);
    f.get(dst).get(src).v128Load(0).v128Store(0);
    f.get(dst).i32Const(16).i32Add().set(dst);
    f.get(src).i32Const(16).i32Add().set(src);
    f.br(0);
  f.end().end();

  f.block().loop();
    f.get(src).get(end).i32GeS().brIf(1);
    f.get(dst).get(src).i32Load(0).i32Store(0);
    f.get(dst).i32Const(4).i32Add().set(dst);
    f.get(src).i32Const(4).i32Add().set(src);
    f.br(0);
  f.end().end();

  return f;
}

/**
 * In-place packs `vCount` vertices from 16B stride (`[x,y,z,0]`) to tight 12B stride (`[x,y,z]`).
 * Safe forward loop: for i >= 0, write [12i..12i+15] never overlaps next read at 16(i+1) = 16i+16.
 * Buffer must have at least `vCount * 16` bytes allocated.
 */
export function buildPack16To12(): WasmFn {
  // Params: 0:ptr, 1:vCount
  const f = new WasmFn('pack16To12', [I32, I32], []);
  const src = f.i32(), dst = f.i32(), srcEnd = f.i32();

  f.get(0).set(src);
  f.get(0).set(dst);
  f.get(0).get(1).i32Const(4).i32Shl().i32Add().set(srcEnd);

  f.block().loop();
    f.get(src).get(srcEnd).i32GeS().brIf(1);
    f.get(dst).get(src).v128Load(0).v128Store(0);
    f.get(src).i32Const(16).i32Add().set(src);
    f.get(dst).i32Const(12).i32Add().set(dst);
    f.br(0);
  f.end().end();

  return f;
}

/**
 * In-place unpacks `vCount` vertices from tight 12B stride (`[x,y,z]`) to 16B stride (`[x,y,z,0]`).
 * Safe backward loop: for i <= vCount-1, write [16i..16i+15] never overlaps prior read at 12(i-1).
 * Buffer must have at least `vCount * 16` bytes allocated.
 */
export function buildUnpack12To16(): WasmFn {
  // Params: 0:ptr, 1:vCount
  const f = new WasmFn('unpack12To16', [I32, I32], []);
  const src = f.i32(), dst = f.i32();
  const vMaskXYZ = f.v128();

  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);
  f.get(1).i32Const(0).i32GtS().if_();
    f.get(0).get(1).i32Const(1).i32Sub().i32Const(12).i32Mul().i32Add().set(src);
    f.get(0).get(1).i32Const(1).i32Sub().i32Const(4).i32Shl().i32Add().set(dst);
    f.block().loop();
      f.get(dst).get(0).i32LtS().brIf(1);
      f.get(dst).get(src).v128Load(0).get(vMaskXYZ).v128And().v128Store(0);
      f.get(src).i32Const(12).i32Sub().set(src);
      f.get(dst).i32Const(16).i32Sub().set(dst);
      f.br(0);
    f.end().end();
  f.end();

  return f;
}

/**
 * Exact WebAssembly f32 port of `applyGluteAndInnerThighContact` (gluteThighContact.ts).
 * `cleftVertsPtr` records (16B): [vByteOff:i32 (v*16), restX:f32, legFlag:i32 (0|1|2), pad:i32]
 * `paramsPtr` floats (72B = 18 f32):
 *   0..2:rX..Z, 3..5:uX..Z, 6..8:fX..Z, 9..11:midHipX..Z, 12..14:spAx..Z,
 *   15:gluteOpenL, 16:gluteOpenR, 17:medialReach
 */
export function buildGluteThighContact(): WasmFn {
  // Params: 0:posPtr, 1:cleftVertsPtr, 2:cvLen, 3:paramsPtr
  const f = new WasmFn('gluteThighContact', [I32, I32, I32, I32], []);
  const cp = f.i32(), cpEnd = f.i32(), pPtr = f.i32(), legFlag = f.i32(), isLeg = f.i32();

  const rX = f.f32(), rY = f.f32(), rZ = f.f32();
  const uX = f.f32(), uY = f.f32(), uZ = f.f32();
  const fX = f.f32(), fY = f.f32(), fZ = f.f32();
  const mhX = f.f32(), mhY = f.f32(), mhZ = f.f32();
  const spAx = f.f32(), spAy = f.f32(), spAz = f.f32();
  const openL = f.f32(), openR = f.f32(), medReach = f.f32();
  const rCleft = f.f32(), rRoot = f.f32(), fatScale = f.f32();
  const yLowA = f.f32(), yFloor = f.f32(), openPushK = f.f32(), tuckK = f.f32();

  const px = f.f32(), py = f.f32(), pz = f.f32();
  const dx = f.f32(), dy = f.f32(), dz = f.f32();
  const posedX = f.f32(), posedY = f.f32(), posedZ = f.f32();
  const restX = f.f32(), absRestX = f.f32(), restSign = f.f32(), signedX = f.f32();
  const openSide = f.f32(), openOther = f.f32(), cleftClose = f.f32();
  const pullA = f.f32(), openPushA = f.f32(), wallWeightA = f.f32();
  const pullB = f.f32(), wallWeightB = f.f32(), tuckY = f.f32();
  const env = f.f32(), closeV = f.f32(), d = f.f32(), k0 = f.f32(), u = f.f32();
  const t0 = f.f32(), t1 = f.f32(), absZ = f.f32();
  const targetSigned = f.f32(), minWall = f.f32(), deltaSigned = f.f32(), corr = f.f32();

  const emitSmooth = (xLocal: number, e0: number, invSpan: number, outLocal: number) => {
    f.get(xLocal).f32Const(e0).f32Sub().f32Const(invSpan).f32Mul()
      .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(t0);
    f.get(t0).get(t0).f32Mul().f32Const(3.0).f32Const(2.0).get(t0).f32Mul().f32Sub().f32Mul().set(outLocal);
  };
  const emitSmoothDyn = (xLocal: number, emitE0: () => void, invSpan: number, outLocal: number) => {
    f.get(xLocal);
    emitE0();
    f.f32Sub().f32Const(invSpan).f32Mul()
      .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(t0);
    f.get(t0).get(t0).f32Mul().f32Const(3.0).f32Const(2.0).get(t0).f32Mul().f32Sub().f32Mul().set(outLocal);
  };
  const emitSmoothDynE0 = (xLocal: number, e0Local: number, e1: number, outLocal: number) => {
    f.get(xLocal).get(e0Local).f32Sub().f32Const(e1).get(e0Local).f32Sub().f32Div()
      .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(t0);
    f.get(t0).get(t0).f32Mul().f32Const(3.0).f32Const(2.0).get(t0).f32Mul().f32Sub().f32Mul().set(outLocal);
  };

  f.get(3).f32Load(0).set(rX); f.get(3).f32Load(4).set(rY); f.get(3).f32Load(8).set(rZ);
  f.get(3).f32Load(12).set(uX); f.get(3).f32Load(16).set(uY); f.get(3).f32Load(20).set(uZ);
  f.get(3).f32Load(24).set(fX); f.get(3).f32Load(28).set(fY); f.get(3).f32Load(32).set(fZ);
  f.get(3).f32Load(36).set(mhX); f.get(3).f32Load(40).set(mhY); f.get(3).f32Load(44).set(mhZ);
  f.get(3).f32Load(48).set(spAx); f.get(3).f32Load(52).set(spAy); f.get(3).f32Load(56).set(spAz);
  f.get(3).f32Load(60).set(openL); f.get(3).f32Load(64).set(openR); f.get(3).f32Load(68).set(medReach);

  f.f32Const(0.044).get(medReach).f32Const(0.40).f32Mul().f32Add().set(rCleft);
  f.f32Const(0.042).get(medReach).f32Const(0.40).f32Mul().f32Add().set(rRoot);
  f.get(medReach).f32Const(0.016).f32Sub().f32Const(0.0).f32Max().set(fatScale);
  f.f32Const(-0.155).get(fatScale).f32Const(2.4).f32Mul().f32Sub().set(yLowA);
  f.f32Const(-0.132).get(fatScale).f32Const(2.95).f32Mul().f32Sub().set(yFloor);
  f.f32Const(0.024).get(medReach).f32Const(0.35).f32Mul().f32Add().set(openPushK);
  f.f32Const(0.006).get(fatScale).f32Const(1.25).f32Mul().f32Add().set(tuckK);

  f.get(1).set(cp);
  f.get(1).get(2).i32Const(4).i32Shl().i32Add().set(cpEnd);

  f.block().loop();
    f.get(cp).get(cpEnd).i32GeS().brIf(1);
    f.block();
      f.get(0).get(cp).i32Load(0).i32Add().set(pPtr);
      f.get(pPtr).f32Load(0).set(px);
      f.get(pPtr).f32Load(4).set(py);
      f.get(pPtr).f32Load(8).set(pz);

      f.get(px).get(spAx).f32Sub().get(uX).f32Mul()
        .get(py).get(spAy).f32Sub().get(uY).f32Mul().f32Add()
        .get(pz).get(spAz).f32Sub().get(uZ).f32Mul().f32Add().set(posedY);
      f.get(posedY).f32Const(-0.44).f32Le()
        .get(posedY).f32Const(0.080).f32Ge().i32Or().brIf(0);

      f.get(px).get(mhX).f32Sub().set(dx);
      f.get(py).get(mhY).f32Sub().set(dy);
      f.get(pz).get(mhZ).f32Sub().set(dz);
      f.get(dx).get(rX).f32Mul().get(dy).get(rY).f32Mul().f32Add().get(dz).get(rZ).f32Mul().f32Add().set(posedX);
      f.get(dx).get(fX).f32Mul().get(dy).get(fY).f32Mul().f32Add().get(dz).get(fZ).f32Mul().f32Add().set(posedZ);

      f.get(cp).f32Load(4).set(restX);
      f.get(restX).f32Abs().set(absRestX);
      f.f32Const(1.0).f32Const(-1.0).get(restX).f32Const(0.0).f32Ge().select().set(restSign);
      f.get(posedX).get(restSign).f32Mul().set(signedX);

      f.get(openL).get(openR).get(restSign).f32Const(0.0).f32Gt().select().set(openSide);
      f.get(openR).get(openL).get(restSign).f32Const(0.0).f32Gt().select().set(openOther);
      f.f32Const(1.0).get(openSide).f32Sub()
        .f32Const(1.0).f32Const(0.50).get(openOther).f32Mul().f32Sub()
        .f32Mul().set(cleftClose);

      f.f32Const(0.0).set(pullA);
      f.f32Const(0.0).set(openPushA);
      f.f32Const(0.0).set(wallWeightA);
      f.get(posedZ).f32Const(0.008).f32Lt()
        .get(posedY).get(yLowA).f32Gt().i32And()
        .get(posedY).f32Const(0.080).f32Lt().i32And().if_();
        emitSmoothDyn(posedY, () => f.get(yLowA), 1.0 / 0.050, t1);
        emitSmooth(posedY, 0.015, 1.0 / (0.078 - 0.015), env);
        f.get(t1).f32Const(1.0).get(env).f32Sub().f32Mul().set(t1);
        emitSmooth(posedZ, 0.008, 1.0 / (-0.030 - 0.008), env);
        f.get(t1).get(env).f32Mul().set(env);
        f.get(env).f32Const(1e-4).f32Gt().if_();
          emitSmooth(absRestX, 0.035, 1.0 / 0.050, t1);
          f.get(env).f32Const(1.0).get(t1).f32Sub().f32Mul().set(wallWeightA);
          f.get(cleftClose).get(env).f32Mul().set(closeV);
          f.get(closeV).f32Const(1e-4).f32Gt()
            .get(signedX).f32Const(0.0018).f32Gt().i32And()
            .get(signedX).f32Const(0.0018 + 0.142).f32Lt().i32And().if_();
            f.get(signedX).f32Const(0.0018).f32Sub().set(d);
            f.f32Const(1.0).f32Const(0.74).get(closeV).f32Mul().f32Sub().set(k0);
            f.get(d).get(rCleft).f32Le().if_();
              f.get(d).get(rCleft).f32Div().set(u);
              f.get(d).get(d).get(k0).f32Const(1.0).get(k0).f32Sub().f32Const(0.16).f32Mul().get(u).f32Mul().get(u).f32Mul().f32Add().f32Mul().f32Sub().set(pullA);
            f.else_();
              emitSmoothDynE0(d, rCleft, 0.142, t1);
              f.get(rCleft).f32Const(1.0).get(k0).f32Sub().f32Mul().f32Const(0.84).f32Mul()
                .f32Const(1.0).get(t1).f32Sub().f32Mul().set(pullA);
            f.end();
          f.end();
          f.get(openSide).f32Const(1e-4).f32Gt().get(absRestX).f32Const(0.138).f32Lt().i32And().if_();
            emitSmooth(absRestX, 0.0, 1.0 / 0.008, t1);
            emitSmooth(absRestX, 0.068, 1.0 / (0.138 - 0.068), k0);
            f.get(openPushK).get(openSide).f32Mul().get(t1).f32Mul().f32Const(1.0).get(k0).f32Sub().f32Mul().get(env).f32Mul().set(openPushA);
          f.end();
        f.end();
      f.end();

      f.f32Const(0.0).set(pullB);
      f.f32Const(0.0).set(wallWeightB);
      f.get(cp).i32Load(8).set(legFlag);
      f.get(legFlag).i32Const(1).i32Eq()
        .get(legFlag).i32Const(2).i32Eq().get(posedY).f32Const(-0.052).f32Lt().i32And()
        .i32Or().set(isLeg);
      f.get(isLeg).get(posedY).f32Const(-0.44).f32Gt().i32And()
        .get(posedY).f32Const(-0.045).f32Lt().i32And().if_();
        emitSmooth(posedY, -0.44, 1.0 / 0.10, t1);
        emitSmooth(posedY, -0.075, 1.0 / 0.030, env);
        f.f32Const(1.0).get(openSide).f32Const(0.20).f32Sub().f32Const(1.0 / 0.40).f32Mul().f32Sub()
          .f32Const(0.0).f32Max().f32Const(1.0).f32Min()
          .get(t1).f32Mul().f32Const(1.0).get(env).f32Sub().f32Mul().set(wallWeightB);
        f.get(posedZ).f32Abs().set(absZ);
        f.get(posedY).f32Const(-0.26).f32Gt().get(absZ).f32Const(0.12).f32Lt().i32And().if_();
          emitSmooth(posedY, -0.26, 1.0 / 0.12, t1);
          emitSmooth(posedY, -0.080, 1.0 / 0.035, env);
          f.get(t1).f32Const(1.0).get(env).f32Sub().f32Mul().set(t1);
          emitSmooth(absZ, 0.055, 1.0 / (0.12 - 0.055), env);
          f.get(cleftClose).get(t1).f32Mul().f32Const(1.0).get(env).f32Sub().f32Mul().set(closeV);
          f.get(closeV).f32Const(1e-4).f32Gt()
            .get(signedX).f32Const(0.0018).f32Gt().i32And()
            .get(signedX).f32Const(0.0018 + 0.130).f32Lt().i32And().if_();
            f.get(signedX).f32Const(0.0018).f32Sub().set(d);
            f.f32Const(1.0).f32Const(0.78).get(closeV).f32Mul().f32Sub().set(k0);
            f.get(d).get(rRoot).f32Le().if_();
              f.get(d).get(rRoot).f32Div().set(u);
              f.get(d).get(d).get(k0).f32Const(1.0).get(k0).f32Sub().f32Const(0.16).f32Mul().get(u).f32Mul().get(u).f32Mul().f32Add().f32Mul().f32Sub().set(pullB);
            f.else_();
              emitSmoothDynE0(d, rRoot, 0.130, t1);
              f.get(rRoot).f32Const(1.0).get(k0).f32Sub().f32Mul().f32Const(0.84).f32Mul()
                .f32Const(1.0).get(t1).f32Sub().f32Mul().set(pullB);
            f.end();
          f.end();
        f.end();
      f.end();

      f.f32Const(0.0).set(tuckY);
      f.get(cleftClose).f32Const(1e-4).f32Gt()
        .get(absRestX).f32Const(0.064).f32Lt().i32And()
        .get(posedY).get(yFloor).f32Const(0.055).f32Sub().f32Gt().i32And()
        .get(posedY).get(yFloor).f32Const(0.115).f32Add().f32Lt().i32And()
        .get(posedZ).f32Const(-0.195).f32Gt().i32And()
        .get(posedZ).f32Const(0.035).f32Lt().i32And().if_();
        emitSmooth(absRestX, 0.012, 1.0 / (0.064 - 0.012), env);
        f.f32Const(1.0).get(env).f32Sub().set(env);
        emitSmoothDyn(posedY, () => f.get(yFloor).f32Const(0.055).f32Sub(), 1.0 / 0.030, t1);
        emitSmoothDyn(posedY, () => f.get(yFloor).f32Const(0.020).f32Add(), 1.0 / 0.095, k0);
        f.get(env).get(t1).f32Mul().f32Const(1.0).get(k0).f32Sub().f32Mul().set(env);
        emitSmooth(posedZ, -0.195, 1.0 / 0.070, t1);
        emitSmooth(posedZ, -0.005, 1.0 / 0.040, k0);
        f.get(tuckK).get(cleftClose).f32Mul().get(env).f32Mul()
          .get(t1).f32Mul().f32Const(1.0).get(k0).f32Sub().f32Mul().set(tuckY);
      f.end();

      f.get(signedX).get(pullA).get(pullB).f32Max().f32Sub().get(openPushA).f32Add().set(targetSigned);
      f.get(wallWeightA).get(wallWeightB).f32Max().set(minWall);
      f.get(minWall).f32Const(1e-4).f32Gt().get(targetSigned).f32Const(0.0018).f32Lt().i32And().if_();
        f.get(targetSigned).f32Const(0.0018).get(targetSigned).f32Sub().get(minWall).f32Mul().f32Add().set(targetSigned);
      f.end();

      f.get(targetSigned).get(signedX).f32Sub().set(deltaSigned);
      f.get(deltaSigned).f32Const(-1e-6).f32Gt()
        .get(deltaSigned).f32Const(1e-6).f32Lt().i32And()
        .get(tuckY).f32Const(1e-6).f32Lt().i32And().brIf(0);

      f.get(deltaSigned).get(restSign).f32Mul().set(corr);
      f.get(pPtr).get(px).get(rX).get(corr).f32Mul().f32Add().get(uX).get(tuckY).f32Mul().f32Add().f32Store(0);
      f.get(pPtr).get(py).get(rY).get(corr).f32Mul().f32Add().get(uY).get(tuckY).f32Mul().f32Add().f32Store(4);
      f.get(pPtr).get(pz).get(rZ).get(corr).f32Mul().f32Add().get(uZ).get(tuckY).f32Mul().f32Add().f32Store(8);
    f.end();
    f.get(cp).i32Const(16).i32Add().set(cp);
    f.br(0);
  f.end().end();

  return f;
}

/**
 * Scatters 16B-strided vertex strain forces (`accumPtr = [fx,fy,fz,cnt]`) into 16B-strided
 * `skinPullPtr` (`[px,py,pz,w]`), normalizes/clamps per voxel in v128, and packs in-place 16B->12B.
 * `pullSlotsPtr` layout per vertex (`(1 + kVox * 2) * 4` bytes):
 *   +0: mob (f32, 0 if mob <= 0.01)
 *   +4 + k*8: [vi16Off (i32 = vi*16, or -1 terminator), vw (f32)]
 */
export function buildSkinScatterPull(): WasmFn {
  // Params: 0:accumPtr(16B), 1:pullSlotsPtr, 2:skinPullPtr((nVox+1)*16B -> 12B), 3:vCount, 4:nVox, 5:kVox
  const f = new WasmFn('skinScatterPull', [I32, I32, I32, I32, I32, I32], []);
  const p = f.i32(), pEnd = f.i32(), dst = f.i32(), ap = f.i32(), sp = f.i32(), slotStride = f.i32();
  const v = f.i32(), k = f.i32(), kp = f.i32(), vi16 = f.i32(), nVox16 = f.i32();
  const vp = f.i32();
  const cnt = f.f32(), mob = f.f32(), vw = f.f32(), w = f.f32(), inv = f.f32(), lenSq = f.f32(), s = f.f32();
  const z4 = f.v128(), vMaskXYZ = f.v128(), vAcc = f.v128(), vScaled = f.v128(), vP = f.v128();

  f.v128Const(0, 0, 0, 0).set(z4);
  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);
  f.get(4).i32Const(4).i32Shl().set(nVox16);

  // Zero skinPullPtr (nVox * 16 bytes)
  f.get(2).set(p);
  f.get(2).get(nVox16).i32Add().set(pEnd);
  f.block().loop();
    f.get(p).get(pEnd).i32GeS().brIf(1);
    f.get(p).get(z4).v128Store(0);
    f.get(p).i32Const(16).i32Add().set(p);
    f.br(0);
  f.end().end();

  // Scatter loop over vertices (accumPtr is [fx, fy, fz, cnt], skinPullPtr is [px, py, pz, w])
  f.i32Const(1).get(5).i32Const(1).i32Shl().i32Add().i32Const(2).i32Shl().set(slotStride);
  f.i32Const(0).set(v);
  f.get(0).set(ap);
  f.get(1).set(sp);

  f.block().loop();
    f.get(v).get(3).i32GeS().brIf(1);
    f.block();
      f.get(ap).v128Load(0).set(vAcc);
      f.get(vAcc).f32x4ExtractLane(3).set(cnt);
      f.get(cnt).f32Const(0.0).f32Eq().brIf(0);
      f.get(sp).f32Load(0).set(mob);
      f.get(mob).f32Const(0.0).f32Eq().brIf(0);

      // vScaled = [px, py, pz, 1.0]
      f.get(vAcc).get(mob).get(cnt).f32Div().f32x4Splat().f32x4Mul()
        .f32Const(1.0).f32x4ReplaceLane(3).set(vScaled);

      f.i32Const(0).set(k);
      f.get(sp).i32Const(4).i32Add().set(kp);
      f.block().loop();
        f.get(k).get(5).i32GeS().brIf(1);
        f.get(kp).i32Load(0).set(vi16);
        f.get(vi16).i32Const(0).i32LtS().get(vi16).get(nVox16).i32GeS().i32Or().brIf(1);
        f.get(kp).f32Load(4).set(vw);
        f.get(vw).f32Const(1e-5).f32Gt().if_();
          f.get(2).get(vi16).i32Add().tee(vp)
            .get(vp).v128Load(0)
            .get(vScaled).get(kp).v128Load32Splat(4).f32x4Mul()
            .f32x4Add().v128Store(0);
        f.end();
        f.get(k).i32Const(1).i32Add().set(k);
        f.get(kp).i32Const(8).i32Add().set(kp);
        f.br(0);
      f.end().end();
    f.end();
    f.get(v).i32Const(1).i32Add().set(v);
    f.get(ap).i32Const(16).i32Add().set(ap);
    f.get(sp).get(slotStride).i32Add().set(sp);
    f.br(0);
  f.end().end();

  // Normalize + clamp + pack 16B -> 12B in-place per voxel
  f.get(2).set(p);
  f.get(2).set(dst);
  f.get(2).get(nVox16).i32Add().set(pEnd);
  f.block().loop();
    f.get(p).get(pEnd).i32GeS().brIf(1);
    f.get(p).v128Load(0).set(vP);
    f.get(vP).f32x4ExtractLane(3).set(w);
    f.get(w).f32Const(1e-5).f32Gt().if_();
      f.f32Const(1.0).get(w).f32Div().f32Const(1.0).get(w).f32Const(1.0).f32Gt().select().set(inv);
      f.get(vP).get(vMaskXYZ).v128And().get(inv).f32x4Splat().f32x4Mul().set(vP);
      f.get(vP).get(vP).f32x4Mul().set(vAcc);
      f.get(vAcc).get(vAcc).get(vAcc).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(vAcc);
      f.get(vAcc).get(vAcc).get(vAcc).f32x4Shuffle(1, 0, 3, 2).f32x4Add().f32x4ExtractLane(0).set(lenSq);
      f.get(lenSq).f32Const(0.105 * 0.105).f32Gt().if_();
        f.f32Const(0.105).get(lenSq).f32Sqrt().f32Div().set(s);
        f.get(vP).get(s).f32x4Splat().f32x4Mul().set(vP);
      f.end();
      f.get(dst).get(vP).v128Store(0);
    f.else_();
      f.get(dst).get(z4).v128Store(0);
    f.end();
    f.get(p).i32Const(16).i32Add().set(p);
    f.get(dst).i32Const(12).i32Add().set(dst);
    f.br(0);
  f.end().end();

  return f;
}

/**
 * Bucketed 4-wide SIMD AABB rejection + per-hit capsule self-collision pushout over 16B `posPtr`.
 * Vertices are pre-grouped into `bucketCount` (18 = 2 crease * 9 parts) 4-padded byte-offset lists;
 * inactive trailing slots point to `[1e9, 1e9, 1e9, 0]` so AABB bounds naturally reject them.
 */
export function buildSurfaceCapsulePushout(): WasmFn {
  // Params: 0:posPtr(16B), 1:bucketMetaPtr, 2:capPtr, 3:partOffPtr, 4:partListPtr,
  //         5:creaseOffPtr, 6:creaseListPtr, 7:jointsPtr, 8:bucketCount, 9:surfPad
  // bucketMeta entry (16B): [0:vertsStartPtr, 4:vertsEndPtr, 8:partA, 12:isCrease]
  const f = new WasmFn(
    'surfaceCapsulePushout',
    [I32, I32, I32, I32, I32, I32, I32, I32, I32, F32],
    [],
  );
  const b = f.i32(), metaPtr = f.i32(), vCur = f.i32(), vEnd = f.i32();
  const partA = f.i32(), isCrease = f.i32();
  const liStart = f.i32(), li = f.i32(), liEnd = f.i32(), listBase = f.i32();
  const cPtr = f.i32(), capPart = f.i32(), bm = f.i32(), movedMask = f.i32(), laneMoved = f.i32();
  const p0 = f.i32(), p1 = f.i32(), p2 = f.i32(), p3 = f.i32();

  const t = f.f32(), dSq = f.f32(), minR = f.f32(), d = f.f32();
  const fade = f.f32(), push = f.f32(), maxPush = f.f32(), tmp = f.f32();

  const vMaskXYZ = f.v128(), vp = f.v128(), vva = f.v128(), vab = f.v128(), vr = f.v128(), vtmp = f.v128();
  const vw = f.v128(), vn = f.v128(), vspA = f.v128(), vspB = f.v128();
  const vp0 = f.v128(), vp1 = f.v128(), vp2 = f.v128(), vp3 = f.v128();
  const vx = f.v128(), vy = f.v128(), vz = f.v128(), vt0 = f.v128(), vt1 = f.v128(), vInBox = f.v128();
  const vZero = f.v128(), vOne = f.v128(), vrx = f.v128(), vry = f.v128(), vrz = f.v128();
  const vcx = f.v128(), vcy = f.v128(), vcz = f.v128();

  const emitDot3Stack = (a: number, bv: number) => {
    f.get(a).get(bv).f32x4Mul().set(vtmp);
    f.get(vtmp).get(vtmp).get(vtmp).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(vtmp);
    f.get(vtmp).get(vtmp).get(vtmp).f32x4Shuffle(1, 0, 3, 2).f32x4Add().f32x4ExtractLane(0);
  };

  const emitSocketDistFade = (jByteOff: number, r0: number, invSpan: number) => {
    f.get(vp).get(7).v128Load(jByteOff).get(vMaskXYZ).v128And().f32x4Sub().set(vw);
    emitDot3Stack(vw, vw);
    f.f32Sqrt()
      .f32Const(r0).f32Sub().f32Const(invSpan).f32Mul()
      .f32Const(0).f32Max().f32Const(1).f32Min().set(fade);
  };

  const emitPushLane = (lane: number, vpLocal: number) => {
    f.get(bm).i32Const(1 << lane).i32And().if_();
      f.get(vpLocal).set(vp);
      f.i32Const(0).set(laneMoved);

      f.get(cPtr).v128Load(0).get(vMaskXYZ).v128And().set(vva);
      f.get(cPtr).v128Load(16).get(vMaskXYZ).v128And().set(vab);
      f.get(vp).get(vva).f32x4Sub().set(vr);
      emitDot3Stack(vr, vab);
      f.get(cPtr).f32Load(12).f32Mul().f32Const(0).f32Max().f32Const(1).f32Min().set(t);

      f.get(vr).get(vab).get(t).f32x4Splat().f32x4Mul().f32x4Sub().get(vMaskXYZ).v128And().set(vr);
      emitDot3Stack(vr, vr);
      f.tee(dSq).get(cPtr).f32Load(44).f32Lt().if_();
        f.get(cPtr).f32Load(28).set(minR);
        f.get(dSq).f32Sqrt().set(d);

        f.get(isCrease).if_();
          f.get(d).f32Const(1e-5).f32Gt().if_();
            f.get(minR).get(d).f32Sub().f32Const(0.025).f32Min().get(d).f32Div().set(push);
            f.get(vp).get(vr).get(push).f32x4Splat().f32x4Mul().f32x4Add().set(vp);
            f.i32Const(1).set(laneMoved);
          f.end();
        f.else_();
          f.get(cPtr).f32Load(60).i32TruncF32S().set(capPart);
          f.f32Const(1.0).set(fade);
          f.get(capPart).i32Eqz().if_();
            f.get(partA).i32Const(5).i32Eq().if_(); emitSocketDistFade(0, 0.15, 1 / 0.12);
            f.else_(); f.get(partA).i32Const(6).i32Eq().if_(); emitSocketDistFade(12, 0.15, 1 / 0.12);
            f.else_(); f.get(partA).i32Const(1).i32Eq().if_(); emitSocketDistFade(24, 0.135, 1 / 0.10);
            f.else_(); f.get(partA).i32Const(2).i32Eq().if_(); emitSocketDistFade(36, 0.135, 1 / 0.10);
            f.end().end().end().end();
          f.else_();
            f.get(partA).i32Eqz().if_();
              f.get(capPart).i32Const(5).i32Eq().if_(); emitSocketDistFade(0, 0.18, 1 / 0.15);
              f.else_(); f.get(capPart).i32Const(6).i32Eq().if_(); emitSocketDistFade(12, 0.18, 1 / 0.15);
              f.else_(); f.get(capPart).i32Const(1).i32Eq().if_(); emitSocketDistFade(24, 0.13, 1 / 0.10);
              f.else_(); f.get(capPart).i32Const(2).i32Eq().if_(); emitSocketDistFade(36, 0.13, 1 / 0.10);
              f.end().end().end().end();
            f.end();
          f.end();

          f.get(fade).f32Const(1e-4).f32Gt().if_();
            f.get(partA).i32Eqz().if_();
              f.f32Const(0.032).f32Const(0.018)
                .get(capPart).i32Const(1).i32Eq().get(capPart).i32Const(2).i32Eq().i32Or()
                .select().set(maxPush);
              f.get(minR).get(d).f32Sub().get(maxPush).f32Min().get(fade).f32Mul().set(push);

              f.get(vp).get(vspA).f32x4Sub().set(vw);
              emitDot3Stack(vw, vspB);
              f.get(7).f32Load(72).f32Mul().f32Const(0).f32Max().f32Const(1).f32Min().set(tmp);
              f.get(vw).get(vspB).get(tmp).f32x4Splat().f32x4Mul().f32x4Sub().set(vw);
              emitDot3Stack(vw, vw);
              f.f32Sqrt().set(tmp);
              f.get(tmp).f32Const(1e-6).f32Gt().if_();
                f.get(vw).f32Const(1.0).get(tmp).f32Div().f32x4Splat().f32x4Mul().set(vw);
              f.end();

              f.get(d).f32Const(1e-5).f32Gt().if_();
                f.get(vr).f32Const(1.0).get(d).f32Div().f32x4Splat().f32x4Mul().set(vn);
              f.else_();
                f.get(vw).f32x4Neg().set(vn);
              f.end();

              emitDot3Stack(vn, vw);
              f.set(tmp);
              f.get(tmp).f32Const(-0.15).f32Gt().if_();
                f.get(vn).get(vw).get(tmp).f32Const(0.15).f32Add().f32Const(1.35).f32Mul().f32x4Splat().f32x4Mul()
                  .f32x4Sub().set(vn);
                emitDot3Stack(vn, vn);
                f.f32Sqrt().set(tmp);
                f.get(tmp).f32Const(1e-6).f32Gt().if_();
                  f.get(vn).f32Const(1.0).get(tmp).f32Div().f32x4Splat().f32x4Mul().set(vn);
                f.end();
              f.end();

              f.get(vp).get(vn).get(push).f32x4Splat().f32x4Mul().f32x4Add().set(vp);
              f.i32Const(1).set(laneMoved);
            f.else_();
              f.get(d).f32Const(1e-5).f32Gt().if_();
                f.f32Const(0.042).f32Const(0.026)
                  .get(capPart).i32Eqz()
                  .get(partA).i32Const(1).i32Eq().get(partA).i32Const(2).i32Eq().i32Or()
                  .i32And().select().set(maxPush);
                f.get(minR).get(d).f32Sub().get(maxPush).f32Min().get(fade).f32Mul().get(d).f32Div().set(push);
                f.get(vp).get(vr).get(push).f32x4Splat().f32x4Mul().f32x4Add().set(vp);
                f.i32Const(1).set(laneMoved);
              f.end();
            f.end();
          f.end();
        f.end();

        f.get(laneMoved).if_();
          f.get(vp).get(vMaskXYZ).v128And().set(vpLocal);
          f.get(vx).get(vp).f32x4ExtractLane(0).f32x4ReplaceLane(lane).set(vx);
          f.get(vy).get(vp).f32x4ExtractLane(1).f32x4ReplaceLane(lane).set(vy);
          f.get(vz).get(vp).f32x4ExtractLane(2).f32x4ReplaceLane(lane).set(vz);
          f.get(movedMask).i32Const(1 << lane).i32Or().set(movedMask);
        f.end();
      f.end();
    f.end();
  };

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1, 1, 1, 1).set(vOne);
  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);
  f.get(7).v128Load(48).get(vMaskXYZ).v128And().set(vspA);
  f.get(7).v128Load(60).get(vMaskXYZ).v128And().set(vspB);

  f.i32Const(0).set(b);
  f.get(1).set(metaPtr);

  f.block().loop();
    f.get(b).get(8).i32GeS().brIf(1);
    f.block();
      f.get(metaPtr).i32Load(0).set(vCur);
      f.get(metaPtr).i32Load(4).set(vEnd);
      f.get(vCur).get(vEnd).i32GeS().brIf(0);

      f.get(metaPtr).i32Load(8).set(partA);
      f.get(metaPtr).i32Load(12).set(isCrease);

      f.get(isCrease).if_();
        f.get(5).get(partA).i32Add().u8Load(0).set(liStart);
        f.get(5).get(partA).i32Add().u8Load(1).set(liEnd);
        f.get(6).set(listBase);
      f.else_();
        f.get(3).get(partA).i32Add().u8Load(0).set(liStart);
        f.get(3).get(partA).i32Add().u8Load(1).set(liEnd);
        f.get(4).set(listBase);
      f.end();
      f.get(liStart).get(liEnd).i32GeS().brIf(0);

      // Process 4 vertices per bucket chunk
      f.block().loop();
        f.get(vCur).get(vEnd).i32GeS().brIf(1);

        f.get(0).get(vCur).i32Load(0).i32Add().tee(p0).v128Load(0).get(vMaskXYZ).v128And().set(vp0);
        f.get(0).get(vCur).i32Load(4).i32Add().tee(p1).v128Load(0).get(vMaskXYZ).v128And().set(vp1);
        f.get(0).get(vCur).i32Load(8).i32Add().tee(p2).v128Load(0).get(vMaskXYZ).v128And().set(vp2);
        f.get(0).get(vCur).i32Load(12).i32Add().tee(p3).v128Load(0).get(vMaskXYZ).v128And().set(vp3);

        // Transpose 4x3 positions -> vx, vy, vz
        f.get(vp0).get(vp1).f32x4Shuffle(0, 4, 1, 5).set(vt0);
        f.get(vp2).get(vp3).f32x4Shuffle(0, 4, 1, 5).set(vt1);
        f.get(vt0).get(vt1).f32x4Shuffle(0, 1, 4, 5).set(vx);
        f.get(vt0).get(vt1).f32x4Shuffle(2, 3, 6, 7).set(vy);
        f.get(vp0).get(vp1).f32x4Shuffle(2, 6, 2, 6).set(vt0);
        f.get(vp2).get(vp3).f32x4Shuffle(2, 6, 2, 6).set(vt1);
        f.get(vt0).get(vt1).f32x4Shuffle(0, 1, 4, 5).set(vz);

        f.i32Const(0).set(movedMask);
        f.get(liStart).set(li);
        f.block().loop();
          f.get(li).get(liEnd).i32GeS().brIf(1);

          f.get(2).get(listBase).get(li).i32Add().u8Load(0).i32Const(2).i32Shl().i32Add().set(cPtr);
          // 4-wide SIMD AABB reject across all 4 vertices
          f.get(vx).get(cPtr).v128Load32Splat(32).f32x4Ge()
            .get(vx).get(cPtr).v128Load32Splat(48).f32x4Le().v128And()
            .get(vy).get(cPtr).v128Load32Splat(36).f32x4Ge().v128And()
            .get(vy).get(cPtr).v128Load32Splat(52).f32x4Le().v128And()
            .get(vz).get(cPtr).v128Load32Splat(40).f32x4Ge().v128And()
            .get(vz).get(cPtr).v128Load32Splat(56).f32x4Le().v128And()
            .set(vInBox);

          f.get(vInBox).i32x4Bitmask().if_();
            // 4-wide SIMD capsule dSq < minR^2 check across all 4 vertices before scalar pushout
            f.get(vx).get(cPtr).v128Load32Splat(0).f32x4Sub().set(vrx);
            f.get(vy).get(cPtr).v128Load32Splat(4).f32x4Sub().set(vry);
            f.get(vz).get(cPtr).v128Load32Splat(8).f32x4Sub().set(vrz);
            f.get(cPtr).v128Load32Splat(16).set(vcx);
            f.get(cPtr).v128Load32Splat(20).set(vcy);
            f.get(cPtr).v128Load32Splat(24).set(vcz);
            f.get(vrx).get(vcx).f32x4Mul()
              .get(vry).get(vcy).f32x4Mul().f32x4Add()
              .get(vrz).get(vcz).f32x4Mul().f32x4Add()
              .get(cPtr).v128Load32Splat(12).f32x4Mul()
              .get(vZero).f32x4Max().get(vOne).f32x4Min().set(vt0);
            f.get(vrx).get(vcx).get(vt0).f32x4Mul().f32x4Sub().set(vrx);
            f.get(vry).get(vcy).get(vt0).f32x4Mul().f32x4Sub().set(vry);
            f.get(vrz).get(vcz).get(vt0).f32x4Mul().f32x4Sub().set(vrz);
            f.get(vrx).get(vrx).f32x4Mul()
              .get(vry).get(vry).f32x4Mul().f32x4Add()
              .get(vrz).get(vrz).f32x4Mul().f32x4Add()
              .get(cPtr).v128Load32Splat(44).f32x4Lt()
              .get(vInBox).v128And()
              .i32x4Bitmask().tee(bm).if_();
              emitPushLane(0, vp0);
              emitPushLane(1, vp1);
              emitPushLane(2, vp2);
              emitPushLane(3, vp3);
            f.end();
          f.end();

          f.get(li).i32Const(1).i32Add().set(li);
          f.br(0);
        f.end().end();

        f.get(movedMask).if_();
          f.get(movedMask).i32Const(1).i32And().if_(); f.get(p0).get(vp0).v128Store(0); f.end();
          f.get(movedMask).i32Const(2).i32And().if_(); f.get(p1).get(vp1).v128Store(0); f.end();
          f.get(movedMask).i32Const(4).i32And().if_(); f.get(p2).get(vp2).v128Store(0); f.end();
          f.get(movedMask).i32Const(8).i32And().if_(); f.get(p3).get(vp3).v128Store(0); f.end();
        f.end();

        f.get(vCur).i32Const(16).i32Add().set(vCur);
        f.br(0);
      f.end().end();
    f.end();
    f.get(b).i32Const(1).i32Add().set(b);
    f.get(metaPtr).i32Const(16).i32Add().set(metaPtr);
    f.br(0);
  f.end().end();
  return f;
}

