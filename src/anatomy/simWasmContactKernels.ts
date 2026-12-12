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
 * Scatters 16B-strided vertex strain forces (`accumPtr`) into voxel `skinPullPtr` (12B stride)
 * and normalizes/clamps per voxel in v128.
 * `pullSlotsPtr` layout per vertex (`(1 + kVox * 2) * 4` bytes):
 *   +0: mob (f32, 0 if mob <= 0.01)
 *   +4 + k*8: [vi4Off (i32 = vi*4, or -1 terminator), vw (f32)]
 */
export function buildSkinScatterPull(): WasmFn {
  // Params: 0:accumPtr(16B), 1:wsumPtr, 2:pullSlotsPtr, 3:skinPullPtr(12B), 4:voxWeightAccumPtr, 5:vCount, 6:nVox, 7:kVox
  const f = new WasmFn('skinScatterPull', [I32, I32, I32, I32, I32, I32, I32, I32], []);
  const p = f.i32(), pEnd = f.i32(), ap = f.i32(), wp = f.i32(), sp = f.i32(), slotStride = f.i32();
  const v = f.i32(), k = f.i32(), kp = f.i32(), vi4 = f.i32(), nVox4 = f.i32(), vi12 = f.i32();
  const vp = f.i32(), wvp = f.i32();
  const cnt = f.f32(), mob = f.f32(), vw = f.f32(), w = f.f32(), inv = f.f32(), lenSq = f.f32(), s = f.f32();
  const z4 = f.v128(), vScaled = f.v128(), vVw = f.v128();

  f.get(6).i32Const(2).i32Shl().set(nVox4);

  // Zero skinPullPtr (nVox * 12 bytes) and voxWeightAccumPtr (nVox * 4 bytes)
  f.v128Const(0, 0, 0, 0).set(z4);
  f.get(3).set(p);
  f.get(3).get(6).i32Const(12).i32Mul().i32Add().set(pEnd);
  f.block().loop();
    f.get(p).get(pEnd).i32Const(12).i32Sub().i32GtS().brIf(1);
    f.get(p).get(z4).v128Store(0);
    f.get(p).i32Const(16).i32Add().set(p);
    f.br(0);
  f.end().end();
  f.block().loop();
    f.get(p).get(pEnd).i32GeS().brIf(1);
    f.get(p).f32Const(0.0).f32Store(0);
    f.get(p).i32Const(4).i32Add().set(p);
    f.br(0);
  f.end().end();

  f.get(4).set(p);
  f.get(4).get(nVox4).i32Add().set(pEnd);
  f.block().loop();
    f.get(p).get(pEnd).i32Const(12).i32Sub().i32GtS().brIf(1);
    f.get(p).get(z4).v128Store(0);
    f.get(p).i32Const(16).i32Add().set(p);
    f.br(0);
  f.end().end();
  f.block().loop();
    f.get(p).get(pEnd).i32GeS().brIf(1);
    f.get(p).f32Const(0.0).f32Store(0);
    f.get(p).i32Const(4).i32Add().set(p);
    f.br(0);
  f.end().end();

  // Scatter loop over vertices (accumPtr is 16B stride: [fx, fy, fz, 0])
  f.i32Const(1).get(7).i32Const(1).i32Shl().i32Add().i32Const(2).i32Shl().set(slotStride);
  f.i32Const(0).set(v);
  f.get(0).set(ap);
  f.get(1).set(wp);
  f.get(2).set(sp);

  f.block().loop();
    f.get(v).get(5).i32GeS().brIf(1);
    f.block();
      f.get(wp).f32Load(0).set(cnt);
      f.get(cnt).f32Const(0.0).f32Eq().brIf(0);
      f.get(sp).f32Load(0).set(mob);
      f.get(mob).f32Const(0.0).f32Eq().brIf(0);

      f.get(ap).v128Load(0).get(mob).get(cnt).f32Div().f32x4Splat().f32x4Mul().set(vScaled);

      f.i32Const(0).set(k);
      f.get(sp).i32Const(4).i32Add().set(kp);
      f.block().loop();
        f.get(k).get(7).i32GeS().brIf(1);
        f.get(kp).i32Load(0).set(vi4);
        f.get(vi4).i32Const(0).i32LtS().get(vi4).get(nVox4).i32GeS().i32Or().brIf(1);
        f.get(kp).f32Load(4).set(vw);
        f.get(vw).f32Const(1e-5).f32Gt().if_();
          f.get(vi4).get(vi4).i32Const(1).i32Shl().i32Add().set(vi12);
          f.get(3).get(vi12).i32Add().set(vp);
          f.get(vw).f32x4Splat().set(vVw);
          f.get(vp).f32Load(0).get(vScaled).f32x4ExtractLane(0).get(vw).f32Mul().f32Add();
          f.get(vp).f32Load(4).get(vScaled).f32x4ExtractLane(1).get(vw).f32Mul().f32Add();
          f.get(vp).f32Load(8).get(vScaled).f32x4ExtractLane(2).get(vw).f32Mul().f32Add();
          f.get(vp).f32Store(8); // store z, y, x? Avoid stack mixup: keep clear explicit v128 or scalar stores!
          f.code.length -= 0;
        f.end();
        f.get(k).i32Const(1).i32Add().set(k);
        f.get(kp).i32Const(8).i32Add().set(kp);
        f.br(0);
      f.end().end();
    f.end();
    f.get(v).i32Const(1).i32Add().set(v);
    f.get(ap).i32Const(16).i32Add().set(ap);
    f.get(wp).i32Const(4).i32Add().set(wp);
    f.get(sp).get(slotStride).i32Add().set(sp);
    f.br(0);
  f.end().end();

  // Re-emit clean function body without partial code in the middle
  f.code.length = 0;

  f.get(6).i32Const(2).i32Shl().set(nVox4);

  // Zero skinPullPtr (nVox * 12 bytes) and voxWeightAccumPtr (nVox * 4 bytes)
  f.v128Const(0, 0, 0, 0).set(z4);
  f.get(3).set(p);
  f.get(3).get(6).i32Const(12).i32Mul().i32Add().set(pEnd);
  f.block().loop();
    f.get(p).get(pEnd).i32Const(12).i32Sub().i32GtS().brIf(1);
    f.get(p).get(z4).v128Store(0);
    f.get(p).i32Const(16).i32Add().set(p);
    f.br(0);
  f.end().end();
  f.block().loop();
    f.get(p).get(pEnd).i32GeS().brIf(1);
    f.get(p).f32Const(0.0).f32Store(0);
    f.get(p).i32Const(4).i32Add().set(p);
    f.br(0);
  f.end().end();

  f.get(4).set(p);
  f.get(4).get(nVox4).i32Add().set(pEnd);
  f.block().loop();
    f.get(p).get(pEnd).i32Const(12).i32Sub().i32GtS().brIf(1);
    f.get(p).get(z4).v128Store(0);
    f.get(p).i32Const(16).i32Add().set(p);
    f.br(0);
  f.end().end();
  f.block().loop();
    f.get(p).get(pEnd).i32GeS().brIf(1);
    f.get(p).f32Const(0.0).f32Store(0);
    f.get(p).i32Const(4).i32Add().set(p);
    f.br(0);
  f.end().end();

  // Scatter loop over vertices (accumPtr is 16B stride: [fx, fy, fz, 0])
  f.i32Const(1).get(7).i32Const(1).i32Shl().i32Add().i32Const(2).i32Shl().set(slotStride);
  f.i32Const(0).set(v);
  f.get(0).set(ap);
  f.get(1).set(wp);
  f.get(2).set(sp);

  f.block().loop();
    f.get(v).get(5).i32GeS().brIf(1);
    f.block();
      f.get(wp).f32Load(0).set(cnt);
      f.get(cnt).f32Const(0.0).f32Eq().brIf(0);
      f.get(sp).f32Load(0).set(mob);
      f.get(mob).f32Const(0.0).f32Eq().brIf(0);

      f.get(ap).v128Load(0).get(mob).get(cnt).f32Div().f32x4Splat().f32x4Mul().set(vScaled);

      f.i32Const(0).set(k);
      f.get(sp).i32Const(4).i32Add().set(kp);
      f.block().loop();
        f.get(k).get(7).i32GeS().brIf(1);
        f.get(kp).i32Load(0).set(vi4);
        f.get(vi4).i32Const(0).i32LtS().get(vi4).get(nVox4).i32GeS().i32Or().brIf(1);
        f.get(kp).f32Load(4).set(vw);
        f.get(vw).f32Const(1e-5).f32Gt().if_();
          f.get(vi4).get(vi4).i32Const(1).i32Shl().i32Add().set(vi12);
          f.get(3).get(vi12).i32Add().set(vp);
          f.get(vw).f32x4Splat().get(vScaled).f32x4Mul().set(vVw);
          f.f32AddStore(vp, 0, () => f.get(vVw).f32x4ExtractLane(0));
          f.f32AddStore(vp, 4, () => f.get(vVw).f32x4ExtractLane(1));
          f.f32AddStore(vp, 8, () => f.get(vVw).f32x4ExtractLane(2));
          f.get(4).get(vi4).i32Add().set(wvp);
          f.f32AddStore(wvp, 0, () => f.get(vw));
        f.end();
        f.get(k).i32Const(1).i32Add().set(k);
        f.get(kp).i32Const(8).i32Add().set(kp);
        f.br(0);
      f.end().end();
    f.end();
    f.get(v).i32Const(1).i32Add().set(v);
    f.get(ap).i32Const(16).i32Add().set(ap);
    f.get(wp).i32Const(4).i32Add().set(wp);
    f.get(sp).get(slotStride).i32Add().set(sp);
    f.br(0);
  f.end().end();

  // Normalize + clamp per voxel (skinPullPtr stays 12B tight)
  f.get(3).set(vp);
  f.get(4).set(wvp);
  f.get(4).get(nVox4).i32Add().set(pEnd);
  f.block().loop();
    f.get(wvp).get(pEnd).i32GeS().brIf(1);
    f.get(wvp).f32Load(0).set(w);
    f.get(w).f32Const(1e-5).f32Gt().if_();
      f.f32Const(1.0).get(w).f32Div().f32Const(1.0).get(w).f32Const(1.0).f32Gt().select().set(inv);
      f.get(vp).f32Load(0).get(inv).f32Mul().set(cnt);
      f.get(vp).f32Load(4).get(inv).f32Mul().set(mob);
      f.get(vp).f32Load(8).get(inv).f32Mul().set(vw);
      f.get(cnt).get(cnt).f32Mul()
        .get(mob).get(mob).f32Mul().f32Add()
        .get(vw).get(vw).f32Mul().f32Add().set(lenSq);
      f.get(lenSq).f32Const(0.105 * 0.105).f32Gt().if_();
        f.f32Const(0.105).get(lenSq).f32Sqrt().f32Div().set(s);
        f.get(cnt).get(s).f32Mul().set(cnt);
        f.get(mob).get(s).f32Mul().set(mob);
        f.get(vw).get(s).f32Mul().set(vw);
      f.end();
      f.get(vp).get(cnt).f32Store(0);
      f.get(vp).get(mob).f32Store(4);
      f.get(vp).get(vw).f32Store(8);
    f.end();
    f.get(vp).i32Const(12).i32Add().set(vp);
    f.get(wvp).i32Const(4).i32Add().set(wvp);
    f.br(0);
  f.end().end();

  return f;
}
