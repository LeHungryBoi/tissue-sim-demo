/*
 * Purpose: Zero-dependency WebAssembly f32 simulation kernels for CPU hot paths (skin stretch,
 *          XPBD fat Jacobi edges/tets, skin-to-fat strain, surface capsule pushout, smooth normals).
 * Inputs: Pre-packed linear-memory arenas per mesh or fat simulation instance.
 * Outputs: Hardware-speed single-precision in-place updates; returns null when WebAssembly is unavailable.
 * To modify the low-level opcode emitter, edit wasmEmit.ts; not this file.
 */
import { buildFatPostXpbdAndFinish, buildFatStage1AndIntegrate } from './simWasmFatKernels';
import { buildAddFatDisp, buildCreaseRelax, buildEvalDqsBlend } from './simWasmMeshKernels';
import { buildDeformMuscle } from './simWasmMuscleKernel';
import { buildWasmModuleBytes, F32, I32, WasmFn } from './wasmEmit';

export interface SimWasmExports {
  skinStretchGs(
    posPtr: number,
    edgesPtr: number,
    activePtr: number,
    edgeCount: number,
    sHigh: number,
    sMid: number,
    sLow: number,
    sComp: number,
    iterations: number,
    collectHiSq: number,
    reuseCount: number,
  ): number;
  skinEdgeStrain(
    posPtr: number,
    edgesPtr: number,
    accumPtr: number,
    wsumPtr: number,
    edgeCount: number,
  ): void;
  xpbdEdgeJacobi(
    posPtr: number,
    edgesPtr: number,
    lambdaPtr: number,
    corrPtr: number,
    edgeCount: number,
    edgeAlpha: number,
    useLambda: number,
  ): void;
  xpbdTetJacobi(
    posPtr: number,
    tetsPtr: number,
    lambdaPtr: number,
    corrPtr: number,
    tetCount: number,
    volAlpha: number,
    tScale: number,
    useLambda: number,
  ): void;
  xpbdApplyJacobi(
    posPtr: number,
    corrPtr: number,
    jwPtr: number,
    vCount: number,
    maxIterCorr: number,
  ): void;
  computeNormals(
    posPtr: number,
    triByteIdxPtr: number,
    normPtr: number,
    vCount: number,
    triCount: number,
  ): void;
  surfaceCapsulePushout(
    posPtr: number,
    partFlagsPtr: number,
    capPtr: number,
    partOffPtr: number,
    partListPtr: number,
    creaseOffPtr: number,
    creaseListPtr: number,
    jointsPtr: number,
    vCount: number,
    surfPad: number,
  ): void;
  evalDqsBlend(
    dqsVertsPtr: number,
    dqPtr: number,
    outPosPtr: number,
    vCount: number,
    hasMuscle: number,
    musVertsPtr: number,
    musStatePtr: number,
    musCount: number,
  ): void;
  addFatDisp(
    posPtr: number,
    voxBindPtr: number,
    voxDispPtr: number,
    vCount: number,
    kVox: number,
  ): void;
  creaseRelax(
    posPtr: number,
    foldVertsPtr: number,
    foldFlagsPtr: number,
    fvLen: number,
    foldEdgesPtr: number,
    feLen: number,
    foldTrisPtr: number,
    ftLen: number,
    minRatioPtr: number,
    gainPtr: number,
    accumPtr: number,
    nCntPtr: number,
    activeTrisPtr: number,
    paramsPtr: number,
    maxMultiPasses: number,
  ): void;
  fatStage1AndIntegrate(
    staticPtr: number,
    statePtr: number,
    dqPtr: number,
    musStatePtr: number,
    pullPtr: number,
    worldPosPtr: number,
    paramsPtr: number,
    vCount: number,
    mCount: number,
    flags: number,
  ): void;
  fatPostXpbdAndFinish(
    staticPtr: number,
    statePtr: number,
    worldPosPtr: number,
    skinDispPtr: number,
    dispOutPtr: number,
    capPtr: number,
    partOffPtr: number,
    partListPtr: number,
    jointsPtr: number,
    paramsPtr: number,
    vCount: number,
  ): number;
  deformMuscle(
    vertsPtr: number,
    posOutPtr: number,
    normOutPtr: number,
    paramsPtr: number,
    vCount: number,
    flags: number,
  ): void;
}

/** 32-byte interleaved skin edge: [aByteOff, bByteOff, rest, restSq, invRest, fa, fb, aIdx|bIdx<<16] */
function buildSkinStretchGs(): WasmFn {
  // Params: 0:posPtr, 1:edgesPtr, 2:activePtr, 3:edgeCount, 4:sHigh, 5:sMid, 6:sLow, 7:sComp,
  //         8:iterations, 9:collectHiSq, 10:reuseCount
  // Returns: compacted active edge count when compact/reuse mode is used, otherwise moved count.
  const f = new WasmFn('skinStretchGs', [I32, I32, I32, I32, F32, F32, F32, F32, I32, F32, I32], [I32]);
  const iter = f.i32(), ptr = f.i32(), endPtr = f.i32(), step = f.i32();
  const aPtr = f.i32(), bPtr = f.i32(), moved = f.i32();
  const actCount = f.i32(), ap = f.i32(), apEnd = f.i32(), useCompact = f.i32(), useLow0 = f.i32();
  const dx = f.f32(), dy = f.f32(), dz = f.f32(), dSq = f.f32(), rSq = f.f32(), skipHi0 = f.f32();
  const curLen = f.f32(), rest = f.f32(), ratio = f.f32();
  const targetLen = f.f32(), stiff = f.f32(), corr = f.f32(), ca = f.f32(), cb = f.f32();
  const extra = f.f32();

  const emitSolveEdge = (allowLow: boolean) => {
    f.get(dSq).f32Sqrt().set(curLen);
    f.get(ptr).f32Load(8).set(rest);
    f.get(curLen).get(ptr).f32Load(16).f32Mul().set(ratio);

    f.get(ratio).f32Const(1.48).f32Gt().if_();
      f.get(ratio).f32Const(1.40).f32Sub().f32Const(0.04).f32Mul()
        .f32Const(0.16).f32Min().set(extra);
      f.get(rest).f32Const(1.40).get(extra).f32Add().f32Mul().set(targetLen);
      f.get(4).set(stiff);
    f.else_();
      f.get(ratio).f32Const(1.24).f32Gt().if_();
        f.get(rest).f32Const(1.20).get(ratio).f32Const(1.20).f32Sub().f32Const(0.25).f32Mul().f32Add().f32Mul().set(targetLen);
        f.get(5).set(stiff);
      f.else_();
        if (allowLow) {
          f.get(ratio).f32Const(1.03).f32Gt().get(useLow0).i32And().if_();
            f.get(rest).f32Const(1.0).get(ratio).f32Const(1.0).f32Sub().f32Const(0.45).f32Mul().f32Add().f32Mul().set(targetLen);
            f.get(6).set(stiff);
          f.else_();
            f.get(ratio).f32Const(0.48).f32Lt().if_();
              f.get(rest).f32Const(0.50).f32Mul().set(targetLen);
              f.get(7).set(stiff);
            f.else_();
              f.br(4);
            f.end();
          f.end();
        } else {
          f.get(ratio).f32Const(0.48).f32Lt().if_();
            f.get(rest).f32Const(0.50).f32Mul().set(targetLen);
            f.get(7).set(stiff);
          f.else_();
            f.br(3);
          f.end();
        }
      f.end();
    f.end();

    f.get(curLen).get(targetLen).f32Sub().get(curLen).f32Div().get(stiff).f32Mul().set(corr);
    f.get(corr).get(ptr).f32Load(20).f32Mul().set(ca);
    f.get(corr).get(ptr).f32Load(24).f32Mul().set(cb);

    f.f32AddStore(aPtr, 0, () => f.get(dx).get(ca).f32Mul());
    f.f32AddStore(aPtr, 4, () => f.get(dy).get(ca).f32Mul());
    f.f32AddStore(aPtr, 8, () => f.get(dz).get(ca).f32Mul());
    f.f32SubStore(bPtr, 0, () => f.get(dx).get(cb).f32Mul());
    f.f32SubStore(bPtr, 4, () => f.get(dy).get(cb).f32Mul());
    f.f32SubStore(bPtr, 8, () => f.get(dz).get(cb).f32Mul());
    f.get(moved).i32Const(1).i32Add().set(moved);
  };

  f.get(6).f32Const(0.0).f32Gt().set(useLow0);
  f.f32Const(1.08).f32Const(1.5376).get(useLow0).select().set(skipHi0);
  f.get(9).f32Const(0.0).f32Gt().get(8).i32Const(1).i32GtS().i32And()
    .get(10).i32Const(0).i32GtS().i32Or().set(useCompact);

  f.i32Const(0).set(moved);
  f.i32Const(0).set(actCount);
  f.get(8).i32Const(0).i32GtS().if_();
  f.get(useCompact).if_();
    f.get(10).i32Const(0).i32GtS().if_();
      // Reuse caller-supplied compacted active edge list (skip full-mesh pass 0 scan)
      f.get(10).set(actCount);
      f.i32Const(0).set(iter);
    f.else_();
      // Pass 0: full forward scan, solve + compact edges with dSq > collectHiSq*rSq || dSq < 0.28*rSq
      f.get(1).set(ptr);
      f.get(1).get(3).i32Const(5).i32Shl().i32Add().set(endPtr);
      f.get(2).set(ap);
      f.block().loop();
        f.get(ptr).get(endPtr).i32Eq().brIf(1);
        f.block();
          f.get(0).get(ptr).i32Load(0).i32Add().set(aPtr);
          f.get(0).get(ptr).i32Load(4).i32Add().set(bPtr);
          f.get(bPtr).f32Load(0).get(aPtr).f32Load(0).f32Sub().set(dx);
          f.get(bPtr).f32Load(4).get(aPtr).f32Load(4).f32Sub().set(dy);
          f.get(bPtr).f32Load(8).get(aPtr).f32Load(8).f32Sub().set(dz);
          f.get(dx).get(dx).f32Mul()
            .get(dy).get(dy).f32Mul().f32Add()
            .get(dz).get(dz).f32Mul().f32Add().set(dSq);
          f.get(dSq).f32Const(1e-12).f32Lt().brIf(0);

          f.get(ptr).f32Load(12).set(rSq);
          f.get(dSq).get(rSq).get(9).f32Mul().f32Gt()
            .get(dSq).get(rSq).f32Const(0.28).f32Mul().f32Lt()
            .i32Or().if_();
            f.get(ap).get(ptr).i32Store(0);
            f.get(ap).i32Const(4).i32Add().set(ap);
            f.get(actCount).i32Const(1).i32Add().set(actCount);
            f.get(dSq).get(rSq).get(skipHi0).f32Mul().f32Le()
              .get(dSq).get(rSq).f32Const(0.25).f32Mul().f32Ge()
              .i32And().brIf(1);
            emitSolveEdge(true);
          f.else_();
            f.get(useLow0).if_();
              f.get(dSq).get(rSq).get(skipHi0).f32Mul().f32Le().brIf(2);
              emitSolveEdge(true);
            f.end();
          f.end();
        f.end();
        f.get(ptr).i32Const(32).i32Add().set(ptr);
        f.br(0);
      f.end().end();
      f.i32Const(1).set(iter);
    f.end();

    // Passes iter..iterations-1: alternating sweeps over compacted active edges (mid/high + deep compression)
    f.block().loop();
      f.get(iter).get(8).i32GeS().brIf(1);
      f.get(actCount).i32Eqz().brIf(1);
      f.i32Const(0).set(moved);

      f.get(iter).i32Const(1).i32And().i32Eqz().if_();
        f.get(2).set(ap);
        f.get(2).get(actCount).i32Const(2).i32Shl().i32Add().set(apEnd);
        f.i32Const(4).set(step);
      f.else_();
        f.get(2).get(actCount).i32Const(1).i32Sub().i32Const(2).i32Shl().i32Add().set(ap);
        f.get(2).i32Const(4).i32Sub().set(apEnd);
        f.i32Const(-4).set(step);
      f.end();

      f.block().loop();
        f.get(ap).get(apEnd).i32Eq().brIf(1);
        f.block();
          f.get(ap).i32Load(0).set(ptr);
          f.get(0).get(ptr).i32Load(0).i32Add().set(aPtr);
          f.get(0).get(ptr).i32Load(4).i32Add().set(bPtr);
          f.get(bPtr).f32Load(0).get(aPtr).f32Load(0).f32Sub().set(dx);
          f.get(bPtr).f32Load(4).get(aPtr).f32Load(4).f32Sub().set(dy);
          f.get(bPtr).f32Load(8).get(aPtr).f32Load(8).f32Sub().set(dz);
          f.get(dx).get(dx).f32Mul()
            .get(dy).get(dy).f32Mul().f32Add()
            .get(dz).get(dz).f32Mul().f32Add().set(dSq);
          f.get(dSq).f32Const(1e-12).f32Lt().brIf(0);

          f.get(ptr).f32Load(12).set(rSq);
          f.get(dSq).get(rSq).f32Const(1.5376).f32Mul().f32Le()
            .get(dSq).get(rSq).f32Const(0.25).f32Mul().f32Ge()
            .i32And().brIf(0);
          emitSolveEdge(false);
        f.end();
        f.get(ap).get(step).i32Add().set(ap);
        f.br(0);
      f.end().end();

      f.get(moved).i32Eqz().brIf(1);
      f.get(iter).i32Const(1).i32Add().set(iter);
      f.br(0);
    f.end().end();
  f.else_();
    // Exact full-mesh alternating sweep
    f.i32Const(0).set(iter);
    f.block().loop();
      f.get(iter).get(8).i32GeS().brIf(1);
      f.i32Const(0).set(moved);

      f.get(iter).i32Const(1).i32And().i32Eqz().if_();
        f.get(1).set(ptr);
        f.get(1).get(3).i32Const(5).i32Shl().i32Add().set(endPtr);
        f.i32Const(32).set(step);
      f.else_();
        f.get(1).get(3).i32Const(1).i32Sub().i32Const(5).i32Shl().i32Add().set(ptr);
        f.get(1).i32Const(32).i32Sub().set(endPtr);
        f.i32Const(-32).set(step);
      f.end();

      f.block().loop();
        f.get(ptr).get(endPtr).i32Eq().brIf(1);
        f.block();
          f.get(0).get(ptr).i32Load(0).i32Add().set(aPtr);
          f.get(0).get(ptr).i32Load(4).i32Add().set(bPtr);
          f.get(bPtr).f32Load(0).get(aPtr).f32Load(0).f32Sub().set(dx);
          f.get(bPtr).f32Load(4).get(aPtr).f32Load(4).f32Sub().set(dy);
          f.get(bPtr).f32Load(8).get(aPtr).f32Load(8).f32Sub().set(dz);
          f.get(dx).get(dx).f32Mul()
            .get(dy).get(dy).f32Mul().f32Add()
            .get(dz).get(dz).f32Mul().f32Add().set(dSq);
          f.get(dSq).f32Const(1e-12).f32Lt().brIf(0);

          f.get(ptr).f32Load(12).set(rSq);
          f.get(dSq).get(rSq).get(skipHi0).f32Mul().f32Le()
            .get(dSq).get(rSq).f32Const(0.25).f32Mul().f32Ge()
            .i32And().brIf(0);
          emitSolveEdge(true);
        f.end();
        f.get(ptr).get(step).i32Add().set(ptr);
        f.br(0);
      f.end().end();

      f.get(moved).i32Eqz().brIf(1);
      f.get(iter).i32Const(1).i32Add().set(iter);
      f.br(0);
    f.end().end();
  f.end();
  f.end();

  f.get(actCount).get(moved).get(useCompact).select();
  return f;
}

/** Skin-to-fat edge strain accumulation over the same 32-byte skin edge buffer. */
function buildSkinEdgeStrain(): WasmFn {
  // Params: 0:posPtr, 1:edgesPtr, 2:accumPtr, 3:wsumPtr, 4:edgeCount
  const f = new WasmFn('skinEdgeStrain', [I32, I32, I32, I32, I32], []);
  const ptr = f.i32(), endPtr = f.i32(), aOff = f.i32(), bOff = f.i32();
  const aPos = f.i32(), bPos = f.i32(), aAcc = f.i32(), bAcc = f.i32();
  const aW = f.i32(), bW = f.i32();
  const dx = f.f32(), dy = f.f32(), dz = f.f32(), dSq = f.f32(), rSq = f.f32();
  const curLen = f.f32(), rest = f.f32(), strain = f.f32(), pull = f.f32();
  const fx = f.f32(), fy = f.f32(), fz = f.f32();

  f.get(1).set(ptr);
  f.get(1).get(4).i32Const(5).i32Shl().i32Add().set(endPtr);

  f.block().loop();
  f.get(ptr).get(endPtr).i32GeS().brIf(1);
  f.block();

  f.get(ptr).i32Load(0).set(aOff);
  f.get(ptr).i32Load(4).set(bOff);
  f.get(0).get(aOff).i32Add().set(aPos);
  f.get(0).get(bOff).i32Add().set(bPos);

  f.get(bPos).f32Load(0).get(aPos).f32Load(0).f32Sub().set(dx);
  f.get(bPos).f32Load(4).get(aPos).f32Load(4).f32Sub().set(dy);
  f.get(bPos).f32Load(8).get(aPos).f32Load(8).f32Sub().set(dz);
  f.get(dx).get(dx).f32Mul()
    .get(dy).get(dy).f32Mul().f32Add()
    .get(dz).get(dz).f32Mul().f32Add().set(dSq);
  f.get(dSq).f32Const(1e-12).f32Lt().brIf(0);

  f.get(ptr).f32Load(12).set(rSq);
  f.get(dSq).get(rSq).f32Const(0.964324).f32Mul().f32Gt()
    .get(dSq).get(rSq).f32Const(1.036324).f32Mul().f32Lt()
    .i32And().brIf(0);

  f.get(dSq).f32Sqrt().set(curLen);
  f.get(ptr).f32Load(8).set(rest);
  f.get(curLen).get(rest).f32Sub().get(ptr).f32Load(16).f32Mul().set(strain);
  f.get(strain).f32Const(-0.018).f32Gt()
    .get(strain).f32Const(0.018).f32Lt()
    .i32And().brIf(0);

  f.get(strain).f32Const(-0.55).f32Max().f32Const(1.35).f32Min()
    .f32Const(0.082).f32Mul().get(curLen).f32Div().set(pull);
  f.get(dx).get(pull).f32Mul().set(fx);
  f.get(dy).get(pull).f32Mul().set(fy);
  f.get(dz).get(pull).f32Mul().set(fz);

  f.get(2).get(aOff).i32Add().set(aAcc);
  f.get(2).get(bOff).i32Add().set(bAcc);
  f.f32AddStore(aAcc, 0, () => f.get(fx));
  f.f32AddStore(aAcc, 4, () => f.get(fy));
  f.f32AddStore(aAcc, 8, () => f.get(fz));
  f.f32SubStore(bAcc, 0, () => f.get(fx));
  f.f32SubStore(bAcc, 4, () => f.get(fy));
  f.f32SubStore(bAcc, 8, () => f.get(fz));

  // wsum index = vertex index * 4; stored as packed (aIdx | bIdx) avoided via byteOff / 3
  // Better: load pre-packed wsum byte offsets stored at +28? No, +28 holds aWOff and we derive b via /3?
  // Integer exact divide by 12 is cheap: multiply by 1? Actually compute wsum using accum slot directly:
  // Wait: `aOff` is `a * 12`, so `(aOff >>> 2) = a * 3`. Keep a separate wsum? Better: store `u16` aIdx, bIdx in +28!
  f.get(3).get(ptr).i32Load(28).i32Const(0xffff).i32And().i32Const(2).i32Shl().i32Add().set(aW);
  f.get(3).get(ptr).i32Load(28).i32Const(16).i32ShrU().i32Const(2).i32Shl().i32Add().set(bW);
  f.f32AddStore(aW, 0, () => f.f32Const(1.0));
  f.f32AddStore(bW, 0, () => f.f32Const(1.0));

  f.end();
  f.get(ptr).i32Const(32).i32Add().set(ptr);
  f.br(0);
  f.end().end();
  return f;
}

/** 24-byte interleaved XPBD fat edge: [aByteOff, bByteOff, restLen, wA, wB, stiffFactor] */
function buildXpbdEdgeJacobi(): WasmFn {
  // Params: 0:posPtr, 1:edgesPtr, 2:lambdaPtr, 3:corrPtr, 4:edgeCount, 5:edgeAlpha, 6:useLambda
  const f = new WasmFn('xpbdEdgeJacobi', [I32, I32, I32, I32, I32, F32, I32], []);
  const ptr = f.i32(), endPtr = f.i32(), lPtr = f.i32();
  const aOff = f.i32(), bOff = f.i32(), aPos = f.i32(), bPos = f.i32();
  const aCor = f.i32(), bCor = f.i32();
  const dx = f.f32(), dy = f.f32(), dz = f.f32(), lenSq = f.f32(), len = f.f32();
  const wA = f.f32(), wB = f.f32(), alpha = f.f32(), c = f.f32(), prev = f.f32();
  const scale = f.f32(), cx = f.f32(), cy = f.f32(), cz = f.f32();

  f.get(1).set(ptr);
  f.get(1).get(4).i32Const(24).i32Mul().i32Add().set(endPtr);
  f.get(2).set(lPtr);

  f.block().loop();
  f.get(ptr).get(endPtr).i32GeS().brIf(1);
  f.block();

  f.get(ptr).i32Load(0).set(aOff);
  f.get(ptr).i32Load(4).set(bOff);
  f.get(0).get(aOff).i32Add().set(aPos);
  f.get(0).get(bOff).i32Add().set(bPos);
  f.get(aPos).f32Load(0).get(bPos).f32Load(0).f32Sub().set(dx);
  f.get(aPos).f32Load(4).get(bPos).f32Load(4).f32Sub().set(dy);
  f.get(aPos).f32Load(8).get(bPos).f32Load(8).f32Sub().set(dz);
  f.get(dx).get(dx).f32Mul()
    .get(dy).get(dy).f32Mul().f32Add()
    .get(dz).get(dz).f32Mul().f32Add().set(lenSq);
  f.get(lenSq).f32Const(1e-14).f32Lt().if_();
    f.get(6).i32Const(2).i32Eq().if_();
      f.get(lPtr).f32Const(0.0).f32Store(0);
    f.end();
    f.br(1);
  f.end();

  f.get(lenSq).f32Sqrt().set(len);
  f.get(ptr).f32Load(12).set(wA);
  f.get(ptr).f32Load(16).set(wB);
  f.get(5).get(ptr).f32Load(20).f32Mul().set(alpha);
  f.get(len).get(ptr).f32Load(8).f32Sub().set(c);

  // Single f32Div via combined denominator ((wA + wB + alpha) * len)
  // useLambda: 0 = stateless single iter, 1 = accumulate existing lambda, 2 = iter-0 overwrite
  f.f32Const(1.0)
    .get(wA).get(wB).f32Add().get(alpha).f32Add().get(len).f32Mul()
    .f32Div().set(scale);
  f.get(6).i32Const(1).i32Eq().if_();
    f.get(lPtr).f32Load(0).set(prev);
    f.get(c).f32Neg().get(alpha).get(prev).f32Mul().f32Sub().get(scale).f32Mul().set(scale);
    f.get(lPtr).get(prev).get(scale).get(len).f32Mul().f32Add().f32Store(0);
  f.else_();
    f.get(c).f32Neg().get(scale).f32Mul().set(scale);
    f.get(6).i32Const(2).i32Eq().if_();
      f.get(lPtr).get(scale).get(len).f32Mul().f32Store(0);
    f.end();
  f.end();

  f.get(dx).get(scale).f32Mul().set(cx);
  f.get(dy).get(scale).f32Mul().set(cy);
  f.get(dz).get(scale).f32Mul().set(cz);

  f.get(3).get(aOff).i32Add().set(aCor);
  f.get(3).get(bOff).i32Add().set(bCor);
  f.f32AddStore(aCor, 0, () => f.get(wA).get(cx).f32Mul());
  f.f32AddStore(aCor, 4, () => f.get(wA).get(cy).f32Mul());
  f.f32AddStore(aCor, 8, () => f.get(wA).get(cz).f32Mul());
  f.f32SubStore(bCor, 0, () => f.get(wB).get(cx).f32Mul());
  f.f32SubStore(bCor, 4, () => f.get(wB).get(cy).f32Mul());
  f.f32SubStore(bCor, 8, () => f.get(wB).get(cz).f32Mul());

  f.end();
  f.get(ptr).i32Const(24).i32Add().set(ptr);
  f.get(lPtr).i32Const(4).i32Add().set(lPtr);
  f.br(0);
  f.end().end();
  return f;
}

/** 40-byte interleaved XPBD fat tet: [o0, o1, o2, o3, invSixRest, w0, w1, w2, w3, stiffFactor] */
function buildXpbdTetJacobi(): WasmFn {
  // Params: 0:posPtr, 1:tetsPtr, 2:lambdaPtr, 3:corrPtr, 4:tetCount, 5:volAlpha, 6:tScale, 7:useLambda
  const f = new WasmFn('xpbdTetJacobi', [I32, I32, I32, I32, I32, F32, F32, I32], []);
  const ptr = f.i32(), endPtr = f.i32(), lPtr = f.i32();
  const o0 = f.i32(), o1 = f.i32(), o2 = f.i32(), o3 = f.i32();
  const p0 = f.i32(), p1 = f.i32(), p2 = f.i32(), p3 = f.i32();
  const invSix = f.f32();
  const x0 = f.f32(), y0 = f.f32(), z0 = f.f32();
  const e1x = f.f32(), e1y = f.f32(), e1z = f.f32();
  const e2x = f.f32(), e2y = f.f32(), e2z = f.f32();
  const e3x = f.f32(), e3y = f.f32(), e3z = f.f32();
  const c23x = f.f32(), c23y = f.f32(), c23z = f.f32();
  const sixVol = f.f32(), c = f.f32();
  const g0x = f.f32(), g0y = f.f32(), g0z = f.f32();
  const g1x = f.f32(), g1y = f.f32(), g1z = f.f32();
  const g2x = f.f32(), g2y = f.f32(), g2z = f.f32();
  const g3x = f.f32(), g3y = f.f32(), g3z = f.f32();
  const w0 = f.f32(), w1 = f.f32(), w2 = f.f32(), w3 = f.f32();
  const denom = f.f32(), alpha = f.f32(), prev = f.f32(), dl = f.f32(), s = f.f32();

  f.get(1).set(ptr);
  f.get(1).get(4).i32Const(40).i32Mul().i32Add().set(endPtr);
  f.get(2).set(lPtr);

  f.block().loop();
  f.get(ptr).get(endPtr).i32GeS().brIf(1);
  f.block();

  f.get(ptr).f32Load(16).set(invSix);
  f.get(invSix).f32Const(0).f32Eq().if_();
    f.get(7).i32Const(2).i32Eq().if_(); f.get(lPtr).f32Const(0.0).f32Store(0); f.end();
    f.br(1);
  f.end();

  f.get(ptr).i32Load(0).set(o0);
  f.get(ptr).i32Load(4).set(o1);
  f.get(ptr).i32Load(8).set(o2);
  f.get(ptr).i32Load(12).set(o3);
  f.get(0).get(o0).i32Add().set(p0);
  f.get(0).get(o1).i32Add().set(p1);
  f.get(0).get(o2).i32Add().set(p2);
  f.get(0).get(o3).i32Add().set(p3);

  f.get(p0).f32Load(0).set(x0);
  f.get(p0).f32Load(4).set(y0);
  f.get(p0).f32Load(8).set(z0);
  f.get(p1).f32Load(0).get(x0).f32Sub().set(e1x);
  f.get(p1).f32Load(4).get(y0).f32Sub().set(e1y);
  f.get(p1).f32Load(8).get(z0).f32Sub().set(e1z);
  f.get(p2).f32Load(0).get(x0).f32Sub().set(e2x);
  f.get(p2).f32Load(4).get(y0).f32Sub().set(e2y);
  f.get(p2).f32Load(8).get(z0).f32Sub().set(e2z);
  f.get(p3).f32Load(0).get(x0).f32Sub().set(e3x);
  f.get(p3).f32Load(4).get(y0).f32Sub().set(e3y);
  f.get(p3).f32Load(8).get(z0).f32Sub().set(e3z);

  f.get(e2y).get(e3z).f32Mul().get(e2z).get(e3y).f32Mul().f32Sub().set(c23x);
  f.get(e2z).get(e3x).f32Mul().get(e2x).get(e3z).f32Mul().f32Sub().set(c23y);
  f.get(e2x).get(e3y).f32Mul().get(e2y).get(e3x).f32Mul().f32Sub().set(c23z);

  f.get(e1x).get(c23x).f32Mul()
    .get(e1y).get(c23y).f32Mul().f32Add()
    .get(e1z).get(c23z).f32Mul().f32Add().set(sixVol);
  f.get(sixVol).f32Const(6e-10).f32Le().if_();
    f.get(7).i32Const(2).i32Eq().if_(); f.get(lPtr).f32Const(0.0).f32Store(0); f.end();
    f.br(1);
  f.end();

  f.get(sixVol).get(invSix).f32Mul().f32Const(1.0).f32Sub()
    .f32Const(-0.65).f32Max().f32Const(0.65).f32Min().set(c);
  f.get(c).f32Const(-2e-5).f32Gt().get(c).f32Const(2e-5).f32Lt().i32And().if_();
    f.get(7).i32Const(2).i32Eq().if_(); f.get(lPtr).f32Const(0.0).f32Store(0); f.end();
    f.br(1);
  f.end();

  f.get(c23x).get(invSix).f32Mul().set(g1x);
  f.get(c23y).get(invSix).f32Mul().set(g1y);
  f.get(c23z).get(invSix).f32Mul().set(g1z);
  f.get(e3y).get(e1z).f32Mul().get(e3z).get(e1y).f32Mul().f32Sub().get(invSix).f32Mul().set(g2x);
  f.get(e3z).get(e1x).f32Mul().get(e3x).get(e1z).f32Mul().f32Sub().get(invSix).f32Mul().set(g2y);
  f.get(e3x).get(e1y).f32Mul().get(e3y).get(e1x).f32Mul().f32Sub().get(invSix).f32Mul().set(g2z);
  f.get(e1y).get(e2z).f32Mul().get(e1z).get(e2y).f32Mul().f32Sub().get(invSix).f32Mul().set(g3x);
  f.get(e1z).get(e2x).f32Mul().get(e1x).get(e2z).f32Mul().f32Sub().get(invSix).f32Mul().set(g3y);
  f.get(e1x).get(e2y).f32Mul().get(e1y).get(e2x).f32Mul().f32Sub().get(invSix).f32Mul().set(g3z);
  f.get(g1x).get(g2x).f32Add().get(g3x).f32Add().f32Neg().set(g0x);
  f.get(g1y).get(g2y).f32Add().get(g3y).f32Add().f32Neg().set(g0y);
  f.get(g1z).get(g2z).f32Add().get(g3z).f32Add().f32Neg().set(g0z);

  f.get(ptr).f32Load(20).set(w0);
  f.get(ptr).f32Load(24).set(w1);
  f.get(ptr).f32Load(28).set(w2);
  f.get(ptr).f32Load(32).set(w3);

  const dotSelf = (ax: number, ay: number, az: number) =>
    f.get(ax).get(ax).f32Mul().get(ay).get(ay).f32Mul().f32Add().get(az).get(az).f32Mul().f32Add();

  f.get(w0); dotSelf(g0x, g0y, g0z); f.f32Mul();
  f.get(w1); dotSelf(g1x, g1y, g1z); f.f32Mul().f32Add();
  f.get(w2); dotSelf(g2x, g2y, g2z); f.f32Mul().f32Add();
  f.get(w3); dotSelf(g3x, g3y, g3z); f.f32Mul().f32Add().set(denom);

  f.get(5).get(ptr).f32Load(36).f32Mul().set(alpha);
  f.get(7).i32Const(1).i32Eq().if_();
    f.get(lPtr).f32Load(0).set(prev);
    f.get(c).f32Neg().get(alpha).get(prev).f32Mul().f32Sub()
      .get(denom).get(alpha).f32Add().f32Div().set(dl);
    f.get(lPtr).get(prev).get(dl).f32Add().f32Store(0);
  f.else_();
    f.get(c).f32Neg().get(denom).get(alpha).f32Add().f32Div().set(dl);
    f.get(7).i32Const(2).i32Eq().if_();
      f.get(lPtr).get(dl).f32Store(0);
    f.end();
  f.end();

  f.get(dl).get(6).f32Mul().set(dl);

  const addCorner = (off: number, pTmp: number, w: number, gx: number, gy: number, gz: number) => {
    f.get(3).get(off).i32Add().set(pTmp);
    f.get(w).get(dl).f32Mul().set(s);
    f.f32AddStore(pTmp, 0, () => f.get(s).get(gx).f32Mul());
    f.f32AddStore(pTmp, 4, () => f.get(s).get(gy).f32Mul());
    f.f32AddStore(pTmp, 8, () => f.get(s).get(gz).f32Mul());
  };
  addCorner(o0, p0, w0, g0x, g0y, g0z);
  addCorner(o1, p1, w1, g1x, g1y, g1z);
  addCorner(o2, p2, w2, g2x, g2y, g2z);
  addCorner(o3, p3, w3, g3x, g3y, g3z);

  f.end();
  f.get(ptr).i32Const(40).i32Add().set(ptr);
  f.get(lPtr).i32Const(4).i32Add().set(lPtr);
  f.br(0);
  f.end().end();
  return f;
}

/** Applies degree-weighted Jacobi corrections to positions and zeroes the accumulator in-place. */
function buildXpbdApplyJacobi(): WasmFn {
  // Params: 0:posPtr, 1:corrPtr, 2:jwPtr, 3:vCount, 4:maxIterCorr
  const f = new WasmFn('xpbdApplyJacobi', [I32, I32, I32, I32, F32], []);
  const p = f.i32(), c = f.i32(), j = f.i32(), jEnd = f.i32();
  const w = f.f32(), cx = f.f32(), cy = f.f32(), cz = f.f32(), cSq = f.f32(), maxSq = f.f32(), s = f.f32();

  f.get(0).set(p);
  f.get(1).set(c);
  f.get(2).set(j);
  f.get(2).get(3).i32Const(2).i32Shl().i32Add().set(jEnd);
  f.get(4).get(4).f32Mul().set(maxSq);

  f.block().loop();
  f.get(j).get(jEnd).i32GeS().brIf(1);

  f.get(j).f32Load(0).set(w);
  f.get(c).f32Load(0).get(w).f32Mul().set(cx);
  f.get(c).f32Load(4).get(w).f32Mul().set(cy);
  f.get(c).f32Load(8).get(w).f32Mul().set(cz);
  f.get(c).f32Const(0).f32Store(0);
  f.get(c).f32Const(0).f32Store(4);
  f.get(c).f32Const(0).f32Store(8);

  f.get(cx).get(cx).f32Mul()
    .get(cy).get(cy).f32Mul().f32Add()
    .get(cz).get(cz).f32Mul().f32Add().set(cSq);
  f.get(cSq).get(maxSq).f32Gt().if_();
  f.get(4).get(cSq).f32Sqrt().f32Div().set(s);
  f.get(cx).get(s).f32Mul().set(cx);
  f.get(cy).get(s).f32Mul().set(cy);
  f.get(cz).get(s).f32Mul().set(cz);
  f.end();

  f.f32AddStore(p, 0, () => f.get(cx));
  f.f32AddStore(p, 4, () => f.get(cy));
  f.f32AddStore(p, 8, () => f.get(cz));

  f.get(p).i32Const(12).i32Add().set(p);
  f.get(c).i32Const(12).i32Add().set(c);
  f.get(j).i32Const(4).i32Add().set(j);
  f.br(0);
  f.end().end();
  return f;
}

/** Zeroes normals, accumulates unnormalized area-weighted face cross products, normalizes in f32. */
function buildComputeNormals(): WasmFn {
  // Params: 0:posPtr, 1:triByteIdxPtr (each index pre-multiplied by 12), 2:normPtr, 3:vCount, 4:triCount
  const f = new WasmFn('computeNormals', [I32, I32, I32, I32, I32], []);
  const p = f.i32(), end = f.i32();
  const ia = f.i32(), ib = f.i32(), ic = f.i32();
  const pa = f.i32(), pb = f.i32(), pc = f.i32();
  const ax = f.f32(), ay = f.f32(), az = f.f32();
  const e1x = f.f32(), e1y = f.f32(), e1z = f.f32();
  const e2x = f.f32(), e2y = f.f32(), e2z = f.f32();
  const nx = f.f32(), ny = f.f32(), nz = f.f32(), lSq = f.f32(), inv = f.f32();

  // Zero normPtr
  f.get(2).set(p);
  f.get(2).get(3).i32Const(12).i32Mul().i32Add().set(end);
  f.block().loop();
  f.get(p).get(end).i32GeS().brIf(1);
  f.get(p).f32Const(0).f32Store(0);
  f.get(p).f32Const(0).f32Store(4);
  f.get(p).f32Const(0).f32Store(8);
  f.get(p).i32Const(12).i32Add().set(p);
  f.br(0);
  f.end().end();

  // Accumulate face normals
  f.get(1).set(p);
  f.get(1).get(4).i32Const(12).i32Mul().i32Add().set(end);
  f.block().loop();
  f.get(p).get(end).i32GeS().brIf(1);

  f.get(p).i32Load(0).set(ia);
  f.get(p).i32Load(4).set(ib);
  f.get(p).i32Load(8).set(ic);
  f.get(0).get(ia).i32Add().set(pa);
  f.get(0).get(ib).i32Add().set(pb);
  f.get(0).get(ic).i32Add().set(pc);

  f.get(pa).f32Load(0).set(ax);
  f.get(pa).f32Load(4).set(ay);
  f.get(pa).f32Load(8).set(az);
  f.get(pb).f32Load(0).get(ax).f32Sub().set(e1x);
  f.get(pb).f32Load(4).get(ay).f32Sub().set(e1y);
  f.get(pb).f32Load(8).get(az).f32Sub().set(e1z);
  f.get(pc).f32Load(0).get(ax).f32Sub().set(e2x);
  f.get(pc).f32Load(4).get(ay).f32Sub().set(e2y);
  f.get(pc).f32Load(8).get(az).f32Sub().set(e2z);

  f.get(e1y).get(e2z).f32Mul().get(e1z).get(e2y).f32Mul().f32Sub().set(nx);
  f.get(e1z).get(e2x).f32Mul().get(e1x).get(e2z).f32Mul().f32Sub().set(ny);
  f.get(e1x).get(e2y).f32Mul().get(e1y).get(e2x).f32Mul().f32Sub().set(nz);

  f.get(2).get(ia).i32Add().set(pa);
  f.get(2).get(ib).i32Add().set(pb);
  f.get(2).get(ic).i32Add().set(pc);
  f.f32AddStore(pa, 0, () => f.get(nx));
  f.f32AddStore(pa, 4, () => f.get(ny));
  f.f32AddStore(pa, 8, () => f.get(nz));
  f.f32AddStore(pb, 0, () => f.get(nx));
  f.f32AddStore(pb, 4, () => f.get(ny));
  f.f32AddStore(pb, 8, () => f.get(nz));
  f.f32AddStore(pc, 0, () => f.get(nx));
  f.f32AddStore(pc, 4, () => f.get(ny));
  f.f32AddStore(pc, 8, () => f.get(nz));

  f.get(p).i32Const(12).i32Add().set(p);
  f.br(0);
  f.end().end();

  // Normalize
  f.get(2).set(p);
  f.get(2).get(3).i32Const(12).i32Mul().i32Add().set(end);
  f.block().loop();
  f.get(p).get(end).i32GeS().brIf(1);
  f.get(p).f32Load(0).set(nx);
  f.get(p).f32Load(4).set(ny);
  f.get(p).f32Load(8).set(nz);
  f.get(nx).get(nx).f32Mul()
    .get(ny).get(ny).f32Mul().f32Add()
    .get(nz).get(nz).f32Mul().f32Add().set(lSq);
  f.get(lSq).f32Const(1e-12).f32Gt().if_();
  f.f32Const(1.0).get(lSq).f32Sqrt().f32Div().set(inv);
  f.get(p).get(nx).get(inv).f32Mul().f32Store(0);
  f.get(p).get(ny).get(inv).f32Mul().f32Store(4);
  f.get(p).get(nz).get(inv).f32Mul().f32Store(8);
  f.else_();
  f.get(p).f32Const(0).f32Store(0);
  f.get(p).f32Const(1).f32Store(4);
  f.get(p).f32Const(0).f32Store(8);
  f.end();
  f.get(p).i32Const(12).i32Add().set(p);
  f.br(0);
  f.end().end();
  return f;
}

/** Per-vertex capsule self-collision pushout matching applySurfaceCreaseAndSelfCollision step 2. */
function buildSurfaceCapsulePushout(): WasmFn {
  // Params: 0:posPtr, 1:partFlagsPtr, 2:capPtr, 3:partOffPtr, 4:partListPtr,
  //         5:creaseOffPtr, 6:creaseListPtr, 7:jointsPtr, 8:vCount, 9:surfPad
  // jointsPtr floats: 0:hipL(3), 12:hipR(3), 24:shL(3), 36:shR(3), 48:spA(3), 60:spB(3), 72:invSpLenSq
  const f = new WasmFn('surfaceCapsulePushout', [I32, I32, I32, I32, I32, I32, I32, I32, I32, F32], []);
  const v = f.i32(), pPtr = f.i32(), pf = f.i32(), partA = f.i32(), isCrease = f.i32();
  const li = f.i32(), liEnd = f.i32(), listBase = f.i32(), cPtr = f.i32(), capPart = f.i32(), moved = f.i32();
  const px = f.f32(), py = f.f32(), pz = f.f32();
  const ax = f.f32(), ay = f.f32(), az = f.f32();
  const abx = f.f32(), aby = f.f32(), abz = f.f32();
  const t = f.f32(), rx = f.f32(), ry = f.f32(), rz = f.f32(), dSq = f.f32(), minR = f.f32(), d = f.f32();
  const fade = f.f32(), jx = f.f32(), jy = f.f32(), jz = f.f32(), push = f.f32(), maxPush = f.f32();
  const wx = f.f32(), wy = f.f32(), wz = f.f32(), nx = f.f32(), ny = f.f32(), nz = f.f32();
  const tmp = f.f32();

  const emitSocketDistFade = (jByteOff: number, r0: number, invSpan: number) => {
    f.get(px).get(7).f32Load(jByteOff).f32Sub().set(jx);
    f.get(py).get(7).f32Load(jByteOff + 4).f32Sub().set(jy);
    f.get(pz).get(7).f32Load(jByteOff + 8).f32Sub().set(jz);
    f.get(jx).get(jx).f32Mul()
      .get(jy).get(jy).f32Mul().f32Add()
      .get(jz).get(jz).f32Mul().f32Add().f32Sqrt()
      .f32Const(r0).f32Sub().f32Const(invSpan).f32Mul()
      .f32Const(0).f32Max().f32Const(1).f32Min().set(fade);
  };

  f.i32Const(0).set(v);
  f.get(0).set(pPtr);

  f.block().loop();
  f.get(v).get(8).i32GeS().brIf(1);

  f.get(1).get(v).i32Add().u8Load(0).set(pf);
  f.get(pf).i32Const(0x0f).i32And().set(partA);
  f.get(pf).i32Const(4).i32ShrU().set(isCrease);
  f.get(pPtr).f32Load(0).set(px);
  f.get(pPtr).f32Load(4).set(py);
  f.get(pPtr).f32Load(8).set(pz);
  f.i32Const(0).set(moved);

  f.get(isCrease).if_();
  f.get(5).get(partA).i32Add().u8Load(0).set(li);
  f.get(5).get(partA).i32Add().u8Load(1).set(liEnd);
  f.get(6).set(listBase);
  f.else_();
  f.get(3).get(partA).i32Add().u8Load(0).set(li);
  f.get(3).get(partA).i32Add().u8Load(1).set(liEnd);
  f.get(4).set(listBase);
  f.end();

  f.block().loop();
  f.get(li).get(liEnd).i32GeS().brIf(1);
  f.block();

  // capData offset is in floats (16 floats/cap), multiply by 4 for bytes
  f.get(2).get(listBase).get(li).i32Add().u8Load(0).i32Const(2).i32Shl().i32Add().set(cPtr);
  // Pre-padded AABB reject (caller pre-adds surfPad to bounds and radius)
  f.get(px).get(cPtr).f32Load(32).f32Lt().brIf(0);
  f.get(px).get(cPtr).f32Load(36).f32Gt().brIf(0);
  f.get(py).get(cPtr).f32Load(40).f32Lt().brIf(0);
  f.get(py).get(cPtr).f32Load(44).f32Gt().brIf(0);
  f.get(pz).get(cPtr).f32Load(48).f32Lt().brIf(0);
  f.get(pz).get(cPtr).f32Load(52).f32Gt().brIf(0);

  f.get(cPtr).f32Load(56).set(minR);
  f.get(cPtr).f32Load(4).set(ax);
  f.get(cPtr).f32Load(8).set(ay);
  f.get(cPtr).f32Load(12).set(az);
  f.get(cPtr).f32Load(16).set(abx);
  f.get(cPtr).f32Load(20).set(aby);
  f.get(cPtr).f32Load(24).set(abz);

  f.get(px).get(ax).f32Sub().get(abx).f32Mul()
    .get(py).get(ay).f32Sub().get(aby).f32Mul().f32Add()
    .get(pz).get(az).f32Sub().get(abz).f32Mul().f32Add()
    .get(cPtr).f32Load(28).f32Mul()
    .f32Const(0).f32Max().f32Const(1).f32Min().set(t);

  f.get(px).get(ax).get(abx).get(t).f32Mul().f32Add().f32Sub().set(rx);
  f.get(py).get(ay).get(aby).get(t).f32Mul().f32Add().f32Sub().set(ry);
  f.get(pz).get(az).get(abz).get(t).f32Mul().f32Add().f32Sub().set(rz);
  f.get(rx).get(rx).f32Mul()
    .get(ry).get(ry).f32Mul().f32Add()
    .get(rz).get(rz).f32Mul().f32Add().set(dSq);
  f.get(dSq).get(cPtr).f32Load(60).f32Ge().brIf(0);

  f.get(dSq).f32Sqrt().set(d);
  f.get(isCrease).if_();
  f.get(d).f32Const(1e-5).f32Gt().if_();
  f.get(minR).get(d).f32Sub().f32Const(0.025).f32Min().get(d).f32Div().set(push);
  f.get(px).get(rx).get(push).f32Mul().f32Add().set(px);
  f.get(py).get(ry).get(push).f32Mul().f32Add().set(py);
  f.get(pz).get(rz).get(push).f32Mul().f32Add().set(pz);
  f.i32Const(1).set(moved);
  f.end();
  f.else_();
  f.get(cPtr).f32Load(0).i32TruncF32S().set(capPart);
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

  f.get(fade).f32Const(1e-4).f32Le().brIf(1);

  // maxPush & pushout
  f.get(partA).i32Eqz().if_();
    // torso vertex
    f.f32Const(0.032).f32Const(0.018)
      .get(capPart).i32Const(1).i32Eq().get(capPart).i32Const(2).i32Eq().i32Or()
      .select().set(maxPush);
    f.get(minR).get(d).f32Sub().get(maxPush).f32Min().get(fade).f32Mul().set(push);

    f.get(px).get(7).f32Load(48).f32Sub().get(7).f32Load(60).f32Mul()
      .get(py).get(7).f32Load(52).f32Sub().get(7).f32Load(64).f32Mul().f32Add()
      .get(pz).get(7).f32Load(56).f32Sub().get(7).f32Load(68).f32Mul().f32Add()
      .get(7).f32Load(72).f32Mul()
      .f32Const(0).f32Max().f32Const(1).f32Min().set(tmp);
    f.get(px).get(7).f32Load(48).get(7).f32Load(60).get(tmp).f32Mul().f32Add().f32Sub().set(wx);
    f.get(py).get(7).f32Load(52).get(7).f32Load(64).get(tmp).f32Mul().f32Add().f32Sub().set(wy);
    f.get(pz).get(7).f32Load(56).get(7).f32Load(68).get(tmp).f32Mul().f32Add().f32Sub().set(wz);
    f.get(wx).get(wx).f32Mul().get(wy).get(wy).f32Mul().f32Add().get(wz).get(wz).f32Mul().f32Add().f32Sqrt().set(tmp);
    f.get(tmp).f32Const(1e-6).f32Gt().if_();
      f.f32Const(1.0).get(tmp).f32Div().set(tmp);
      f.get(wx).get(tmp).f32Mul().set(wx);
      f.get(wy).get(tmp).f32Mul().set(wy);
      f.get(wz).get(tmp).f32Mul().set(wz);
    f.end();

    f.get(d).f32Const(1e-5).f32Gt().if_();
      f.f32Const(1.0).get(d).f32Div().set(tmp);
      f.get(rx).get(tmp).f32Mul().set(nx);
      f.get(ry).get(tmp).f32Mul().set(ny);
      f.get(rz).get(tmp).f32Mul().set(nz);
    f.else_();
      f.get(wx).f32Neg().set(nx);
      f.get(wy).f32Neg().set(ny);
      f.get(wz).f32Neg().set(nz);
    f.end();

    f.get(nx).get(wx).f32Mul().get(ny).get(wy).f32Mul().f32Add().get(nz).get(wz).f32Mul().f32Add().set(tmp);
    f.get(tmp).f32Const(-0.15).f32Gt().if_();
      f.get(tmp).f32Const(0.15).f32Add().f32Const(1.35).f32Mul().set(tmp);
      f.get(nx).get(wx).get(tmp).f32Mul().f32Sub().set(nx);
      f.get(ny).get(wy).get(tmp).f32Mul().f32Sub().set(ny);
      f.get(nz).get(wz).get(tmp).f32Mul().f32Sub().set(nz);
      f.get(nx).get(nx).f32Mul().get(ny).get(ny).f32Mul().f32Add().get(nz).get(nz).f32Mul().f32Add().f32Sqrt().set(tmp);
      f.get(tmp).f32Const(1e-6).f32Gt().if_();
        f.f32Const(1.0).get(tmp).f32Div().set(tmp);
        f.get(nx).get(tmp).f32Mul().set(nx);
        f.get(ny).get(tmp).f32Mul().set(ny);
        f.get(nz).get(tmp).f32Mul().set(nz);
      f.end();
    f.end();
    f.get(px).get(nx).get(push).f32Mul().f32Add().set(px);
    f.get(py).get(ny).get(push).f32Mul().f32Add().set(py);
    f.get(pz).get(nz).get(push).f32Mul().f32Add().set(pz);
    f.i32Const(1).set(moved);
  f.else_();
    // limb vertex
    f.get(d).f32Const(1e-5).f32Gt().if_();
      f.f32Const(0.042).f32Const(0.026)
        .get(capPart).i32Eqz()
        .get(partA).i32Const(1).i32Eq().get(partA).i32Const(2).i32Eq().i32Or()
        .i32And().select().set(maxPush);
      f.get(minR).get(d).f32Sub().get(maxPush).f32Min().get(fade).f32Mul().get(d).f32Div().set(push);
      f.get(px).get(rx).get(push).f32Mul().f32Add().set(px);
      f.get(py).get(ry).get(push).f32Mul().f32Add().set(py);
      f.get(pz).get(rz).get(push).f32Mul().f32Add().set(pz);
      f.i32Const(1).set(moved);
    f.end();
  f.end();
  f.end(); // isCrease else

  f.end(); // continue target
  f.get(li).i32Const(1).i32Add().set(li);
  f.br(0);
  f.end().end(); // capsule loop

  f.get(moved).if_();
  f.get(pPtr).get(px).f32Store(0);
  f.get(pPtr).get(py).f32Store(4);
  f.get(pPtr).get(pz).f32Store(8);
  f.end();

  f.get(v).i32Const(1).i32Add().set(v);
  f.get(pPtr).i32Const(12).i32Add().set(pPtr);
  f.br(0);
  f.end().end();
  return f;
}

let _compiledModule: WebAssembly.Module | null | undefined;

function getCompiledModule(): WebAssembly.Module | null {
  if (_compiledModule !== undefined) return _compiledModule;
  if (typeof WebAssembly === 'undefined') {
    _compiledModule = null;
    return null;
  }
  try {
    const bytes = buildWasmModuleBytes(
      [
        buildSkinStretchGs(),
        buildSkinEdgeStrain(),
        buildXpbdEdgeJacobi(),
        buildXpbdTetJacobi(),
        buildXpbdApplyJacobi(),
        buildComputeNormals(),
        buildSurfaceCapsulePushout(),
        buildEvalDqsBlend(),
        buildAddFatDisp(),
        buildCreaseRelax(),
        buildFatStage1AndIntegrate(),
        buildFatPostXpbdAndFinish(),
        buildDeformMuscle(),
      ],
      1,
    );
    _compiledModule = new WebAssembly.Module(bytes as BufferSource);
  } catch {
    _compiledModule = null;
  }
  return _compiledModule;
}

/** Dedicated linear-memory WASM instance paired with one mesh or simulation buffer. */
export class SimWasmArena {
  readonly memory: WebAssembly.Memory;
  readonly exports: SimWasmExports;
  private cursor = 0;

  private constructor(memory: WebAssembly.Memory, exports: SimWasmExports) {
    this.memory = memory;
    this.exports = exports;
  }

  static create(totalBytes: number): SimWasmArena | null {
    const mod = getCompiledModule();
    if (!mod) return null;
    const pages = Math.max(1, Math.ceil((totalBytes + 4096) / 65536));
    const memory = new WebAssembly.Memory({ initial: pages });
    const instance = new WebAssembly.Instance(mod, { env: { mem: memory } });
    return new SimWasmArena(memory, instance.exports as unknown as SimWasmExports);
  }

  allocBytes(bytes: number, align = 16): number {
    const ptr = (this.cursor + (align - 1)) & ~(align - 1);
    this.cursor = ptr + bytes;
    return ptr;
  }

  f32(ptr: number, length: number): Float32Array {
    return new Float32Array(this.memory.buffer, ptr, length);
  }

  i32(ptr: number, length: number): Int32Array {
    return new Int32Array(this.memory.buffer, ptr, length);
  }

  u8(ptr: number, length: number): Uint8Array {
    return new Uint8Array(this.memory.buffer, ptr, length);
  }
}
