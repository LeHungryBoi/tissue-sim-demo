/*
 * Purpose: Zero-dependency WebAssembly f32 simulation kernels for CPU hot paths (skin stretch,
 *          XPBD fat Jacobi edges/tets, skin-to-fat strain, surface capsule pushout, smooth normals).
 * Inputs: Pre-packed linear-memory arenas per mesh or fat simulation instance.
 * Outputs: Hardware-speed single-precision in-place updates; returns null when WebAssembly is unavailable.
 * To modify the low-level opcode emitter, edit wasmEmit.ts; not this file.
 */
import {
  buildCopyBytesV128,
  buildGluteThighContact,
  buildPack16To12,
  buildSkinScatterPull,
  buildUnpack12To16,
} from './simWasmContactKernels';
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
  copyBytesV128(dstPtr: number, srcPtr: number, byteCount: number): void;
  pack16To12(ptr: number, vCount: number): void;
  unpack12To16(ptr: number, vCount: number): void;
  gluteThighContact(
    posPtr: number,
    cleftVertsPtr: number,
    cvLen: number,
    paramsPtr: number,
  ): void;
  skinScatterPull(
    accumPtr: number,
    wsumPtr: number,
    pullSlotsPtr: number,
    skinPullPtr: number,
    voxWeightAccumPtr: number,
    vCount: number,
    nVox: number,
    kVox: number,
  ): void;
}

/**
 * 128-byte AoSoA-4 skin edge block (4 edges; trailing padded lanes have aOff=0, bOff=0, rest=1, rSq=1, fa=0, fb=0):
 *   +0:aOff[4]*16, +16:bOff[4]*16, +32:rest[4], +48:rSq[4], +64:invRest[4], +80:fa[4], +96:fb[4], +112:packedIdx[4]
 * For any individual active edge pointer `ep = blockPtr + (lane << 2)`:
 *   ep+0:aOff, ep+16:bOff, ep+32:rest, ep+48:rSq, ep+64:invRest, ep+80:fa, ep+96:fb.
 * Expects 16-byte-strided `posPtr` (`[x,y,z,0]`).
 */
function buildSkinStretchGs(): WasmFn {
  // Params: 0:posPtr, 1:edgesPtr, 2:activePtr, 3:edgeCount, 4:sHigh, 5:sMid, 6:sLow, 7:sComp,
  //         8:iterations, 9:collectHiSq, 10:reuseCount
  // Returns: compacted active block count when compact/reuse mode is used, otherwise moved block count.
  const f = new WasmFn('skinStretchGs', [I32, I32, I32, I32, F32, F32, F32, F32, I32, F32, I32], [I32]);
  const iter = f.i32(), ptr = f.i32(), endPtr = f.i32(), step = f.i32();
  const moved = f.i32(), actCount = f.i32(), ap = f.i32(), apEnd = f.i32();
  const useCompact = f.i32(), useLow0 = f.i32();
  const aPtr0 = f.i32(), aPtr1 = f.i32(), aPtr2 = f.i32(), aPtr3 = f.i32();
  const bPtr0 = f.i32(), bPtr1 = f.i32(), bPtr2 = f.i32(), bPtr3 = f.i32();

  const vZero = f.v128(), vEps = f.v128(), vCollectHi = f.v128(), v0_28 = f.v128();
  const vSkipHi0 = f.v128(), vSkipHiIter = f.v128(), vCompLo = f.v128();
  const v0_48 = f.v128(), v0_50 = f.v128(), v1_0 = f.v128(), v0_45 = f.v128();
  const v1_20 = f.v128(), v1_24 = f.v128(), v0_25 = f.v128(), v1_40 = f.v128(), v1_48 = f.v128();
  const v0_04 = f.v128(), v0_16 = f.v128(), v1_03_0 = f.v128(), v1_03_off = f.v128();
  const vSHigh = f.v128(), vSMid = f.v128(), vSLow = f.v128(), vSComp = f.v128();

  const va0 = f.v128(), va1 = f.v128(), va2 = f.v128(), va3 = f.v128();
  const vb0 = f.v128(), vb1 = f.v128(), vb2 = f.v128(), vb3 = f.v128();
  const dd0 = f.v128(), dd1 = f.v128(), dd2 = f.v128(), dd3 = f.v128();
  const vDx = f.v128(), vDy = f.v128(), vDz = f.v128(), vt0 = f.v128(), vt1 = f.v128();
  const vDSq = f.v128(), vRSq = f.v128(), vValid = f.v128(), vSolveMask = f.v128(), vCollectMask = f.v128();
  const vCurLen = f.v128(), vRest = f.v128(), vRatio = f.v128(), vTarget = f.v128(), vStiff = f.v128();
  const vCorr = f.v128(), vCa = f.v128(), vCb = f.v128(), vMask = f.v128(), vAlt = f.v128();

  const emitLoadBlockAndScreen = (skipHiVec: number) => {
    const loadLane = (lane: number, aL: number, bL: number, vaL: number, vbL: number, ddL: number) => {
      const off = lane * 4;
      f.get(0).get(ptr).i32Load(off).i32Add().tee(aL).v128Load(0).set(vaL);
      f.get(0).get(ptr).i32Load(16 + off).i32Add().tee(bL).v128Load(0).set(vbL);
      f.get(vbL).get(vaL).f32x4Sub().set(ddL);
    };
    loadLane(0, aPtr0, bPtr0, va0, vb0, dd0);
    loadLane(1, aPtr1, bPtr1, va1, vb1, dd1);
    loadLane(2, aPtr2, bPtr2, va2, vb2, dd2);
    loadLane(3, aPtr3, bPtr3, va3, vb3, dd3);

    emitTranspose4x3In(f, dd0, dd1, dd2, dd3, vDx, vDy, vDz, vt0, vt1);
    f.get(vDx).get(vDx).f32x4Mul()
      .get(vDy).get(vDy).f32x4Mul().f32x4Add()
      .get(vDz).get(vDz).f32x4Mul().f32x4Add().set(vDSq);
    f.get(vDSq).get(vEps).f32x4Ge().set(vValid);
    f.get(ptr).v128Load(48).set(vRSq);

    f.get(vDSq).get(vRSq).get(skipHiVec).f32x4Mul().f32x4Gt()
      .get(vDSq).get(vRSq).get(vCompLo).f32x4Mul().f32x4Lt().v128Or()
      .get(vValid).v128And().set(vSolveMask);
  };

  const emitSolveBlock = (lowThreshVec: number) => {
    f.get(vSolveMask).v128AnyTrue().if_();
      f.get(vDSq).get(vEps).f32x4Max().f32x4Sqrt().set(vCurLen);
      f.get(ptr).v128Load(32).set(vRest);
      f.get(vCurLen).get(ptr).v128Load(64).f32x4Mul().set(vRatio);

      // Base: compression (< 0.48)
      f.get(vRatio).get(v0_48).f32x4Lt().set(vMask);
      f.get(vRest).get(v0_50).f32x4Mul().set(vTarget);
      f.get(vSComp).get(vMask).v128And().set(vStiff);

      // Low stretch (> 1.03 when enabled)
      f.get(vRatio).get(lowThreshVec).f32x4Gt().set(vMask);
      f.get(vRest)
        .get(v1_0).get(vRatio).get(v1_0).f32x4Sub().get(v0_45).f32x4Mul().f32x4Add()
        .f32x4Mul().set(vAlt);
      f.get(vAlt).get(vTarget).get(vMask).v128Bitselect().set(vTarget);
      f.get(vSLow).get(vStiff).get(vMask).v128Bitselect().set(vStiff);

      // Mid stretch (> 1.24)
      f.get(vRatio).get(v1_24).f32x4Gt().set(vMask);
      f.get(vRest)
        .get(v1_20).get(vRatio).get(v1_20).f32x4Sub().get(v0_25).f32x4Mul().f32x4Add()
        .f32x4Mul().set(vAlt);
      f.get(vAlt).get(vTarget).get(vMask).v128Bitselect().set(vTarget);
      f.get(vSMid).get(vStiff).get(vMask).v128Bitselect().set(vStiff);

      // High stretch (> 1.48)
      f.get(vRatio).get(v1_48).f32x4Gt().set(vMask);
      f.get(vRest)
        .get(v1_40)
        .get(vRatio).get(v1_40).f32x4Sub().get(v0_04).f32x4Mul().get(v0_16).f32x4Min()
        .f32x4Add().f32x4Mul().set(vAlt);
      f.get(vAlt).get(vTarget).get(vMask).v128Bitselect().set(vTarget);
      f.get(vSHigh).get(vStiff).get(vMask).v128Bitselect().set(vStiff);

      f.get(vStiff).get(vValid).v128And().set(vStiff);
      f.get(vCurLen).get(vTarget).f32x4Sub().get(vCurLen).f32x4Div().get(vStiff).f32x4Mul().set(vCorr);
      f.get(vCorr).get(ptr).v128Load(80).f32x4Mul().set(vCa);
      f.get(vCorr).get(ptr).v128Load(96).f32x4Mul().set(vCb);

      const storeLane = (lane: number, aL: number, bL: number, vaL: number, vbL: number, ddL: number) => {
        f.get(aL).get(vaL).get(ddL)
          .get(vCa).get(vCa).f32x4Shuffle(lane, lane, lane, lane).f32x4Mul()
          .f32x4Add().v128Store(0);
        f.get(bL).get(vbL).get(ddL)
          .get(vCb).get(vCb).f32x4Shuffle(lane, lane, lane, lane).f32x4Mul()
          .f32x4Sub().v128Store(0);
      };
      storeLane(0, aPtr0, bPtr0, va0, vb0, dd0);
      storeLane(1, aPtr1, bPtr1, va1, vb1, dd1);
      storeLane(2, aPtr2, bPtr2, va2, vb2, dd2);
      storeLane(3, aPtr3, bPtr3, va3, vb3, dd3);

      f.i32Const(1).set(moved);
    f.end();
  };

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1e-12, 1e-12, 1e-12, 1e-12).set(vEps);
  f.v128Const(0.28, 0.28, 0.28, 0.28).set(v0_28);
  f.v128Const(0.48, 0.48, 0.48, 0.48).set(v0_48);
  f.v128Const(0.50, 0.50, 0.50, 0.50).set(v0_50);
  f.v128Const(1.0, 1.0, 1.0, 1.0).set(v1_0);
  f.v128Const(0.45, 0.45, 0.45, 0.45).set(v0_45);
  f.v128Const(1.20, 1.20, 1.20, 1.20).set(v1_20);
  f.v128Const(1.24, 1.24, 1.24, 1.24).set(v1_24);
  f.v128Const(0.25, 0.25, 0.25, 0.25).set(v0_25);
  f.v128Const(1.40, 1.40, 1.40, 1.40).set(v1_40);
  f.v128Const(1.48, 1.48, 1.48, 1.48).set(v1_48);
  f.v128Const(0.04, 0.04, 0.04, 0.04).set(v0_04);
  f.v128Const(0.16, 0.16, 0.16, 0.16).set(v0_16);
  f.v128Const(1.5376, 1.5376, 1.5376, 1.5376).set(vSkipHiIter);
  f.v128Const(1e9, 1e9, 1e9, 1e9).set(v1_03_off);

  f.get(4).f32x4Splat().set(vSHigh);
  f.get(5).f32x4Splat().set(vSMid);
  f.get(6).f32x4Splat().set(vSLow);
  f.get(7).f32x4Splat().set(vSComp);
  f.get(9).f32x4Splat().set(vCollectHi);

  f.get(6).f32Const(0.0).f32Gt().set(useLow0);
  f.f32Const(1.08).f32Const(1.5376).get(useLow0).select().f32x4Splat().set(vSkipHi0);
  f.f32Const(1.03).f32Const(1e9).get(useLow0).select().f32x4Splat().set(v1_03_0);
  f.get(9).f32Const(0.0).f32Gt().get(8).i32Const(1).i32GtS().i32And()
    .get(10).i32Const(0).i32GtS().i32Or().set(useCompact);

  f.i32Const(0).set(moved);
  f.i32Const(0).set(actCount);
  f.get(8).i32Const(0).i32GtS().if_();
  f.get(useCompact).if_();
    f.v128Const(0.2304, 0.2304, 0.2304, 0.2304).set(vCompLo);
    f.get(10).i32Const(0).i32GtS().if_();
      f.get(10).set(actCount);
      f.i32Const(0).set(iter);
    f.else_();
      // Pass 0: pure 4-wide SIMD over graph-colored vertex-disjoint 128B blocks; compact active block ptrs
      f.get(1).set(ptr);
      f.get(1).get(3).i32Const(3).i32Add().i32Const(2).i32ShrU().i32Const(7).i32Shl().i32Add().set(endPtr);
      f.get(2).set(ap);
      f.block().loop();
        f.get(ptr).get(endPtr).i32GeS().brIf(1);
        emitLoadBlockAndScreen(vSkipHi0);

        f.get(vDSq).get(vRSq).get(vCollectHi).f32x4Mul().f32x4Gt()
          .get(vDSq).get(vRSq).get(v0_28).f32x4Mul().f32x4Lt().v128Or()
          .get(vValid).v128And().v128AnyTrue().if_();
          f.get(ap).get(ptr).i32Store(0);
          f.get(ap).i32Const(4).i32Add().set(ap);
          f.get(actCount).i32Const(1).i32Add().set(actCount);
        f.end();

        emitSolveBlock(v1_03_0);
        f.get(ptr).i32Const(128).i32Add().set(ptr);
        f.br(0);
      f.end().end();
      f.i32Const(1).set(iter);
    f.end();

    // Passes iter..iterations-1: alternating pure 4-wide SIMD sweeps over active 128B blocks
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
        f.get(ap).i32Load(0).set(ptr);
        emitLoadBlockAndScreen(vSkipHiIter);
        emitSolveBlock(v1_03_off);
        f.get(ap).get(step).i32Add().set(ap);
        f.br(0);
      f.end().end();

      f.get(moved).i32Eqz().brIf(1);
      f.get(iter).i32Const(1).i32Add().set(iter);
      f.br(0);
    f.end().end();
  f.else_();
    // Exact full-mesh alternating sweep in pure 4-wide SIMD over vertex-disjoint 128B blocks
    f.v128Const(0.25, 0.25, 0.25, 0.25).set(vCompLo);
    f.i32Const(0).set(iter);
    f.block().loop();
      f.get(iter).get(8).i32GeS().brIf(1);
      f.i32Const(0).set(moved);

      f.get(iter).i32Const(1).i32And().i32Eqz().if_();
        f.get(1).set(ptr);
        f.get(1).get(3).i32Const(3).i32Add().i32Const(2).i32ShrU().i32Const(7).i32Shl().i32Add().set(endPtr);
        f.block().loop();
          f.get(ptr).get(endPtr).i32GeS().brIf(1);
          emitLoadBlockAndScreen(vSkipHi0);
          emitSolveBlock(v1_03_0);
          f.get(ptr).i32Const(128).i32Add().set(ptr);
          f.br(0);
        f.end().end();
      f.else_();
        f.get(1).get(3).i32Const(3).i32Add().i32Const(2).i32ShrU().i32Const(1).i32Sub().i32Const(7).i32Shl().i32Add().set(ptr);
        f.block().loop();
          f.get(ptr).get(1).i32LtS().brIf(1);
          emitLoadBlockAndScreen(vSkipHi0);
          emitSolveBlock(v1_03_0);
          f.get(ptr).i32Const(128).i32Sub().set(ptr);
          f.br(0);
        f.end().end();
      f.end();

      f.get(moved).i32Eqz().brIf(1);
      f.get(iter).i32Const(1).i32Add().set(iter);
      f.br(0);
    f.end().end();
  f.end();
  f.end();

  f.get(actCount).get(moved).get(useCompact).select();
  return f;
}

/**
 * 4-wide AoSoA-4 v128 skin-to-fat edge strain accumulation over the 128-byte skin edge buffer.
 * Expects 16B `posPtr` and `accumPtr` (`[x,y,z,0]`), `wsumPtr`, and unpadded or 4-aligned `edgeCount`.
 */
function buildSkinEdgeStrain(): WasmFn {
  // Params: 0:posPtr(16B), 1:edgesPtr(128B AoSoA-4), 2:accumPtr(16B), 3:wsumPtr, 4:edgeCount
  const f = new WasmFn('skinEdgeStrain', [I32, I32, I32, I32, I32], []);
  const ptr = f.i32(), endPtr = f.i32(), ep = f.i32(), bm = f.i32(), pIdx = f.i32();
  const aAcc = f.i32(), bAcc = f.i32(), aW = f.i32(), bW = f.i32();

  const vEps = f.v128(), vLoSq = f.v128(), vHiSq = f.v128(), vNeg018 = f.v128(), vPos018 = f.v128();
  const vNeg55 = f.v128(), vPos135 = f.v128(), vK082 = f.v128(), vZero = f.v128();
  const dd0 = f.v128(), dd1 = f.v128(), dd2 = f.v128(), dd3 = f.v128();
  const vDx = f.v128(), vDy = f.v128(), vDz = f.v128(), vt0 = f.v128(), vt1 = f.v128();
  const vDSq = f.v128(), vRSq = f.v128(), vMask = f.v128();
  const vCurLen = f.v128(), vStrain = f.v128(), vPull = f.v128();
  const vFx = f.v128(), vFy = f.v128(), vFz = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1e-12, 1e-12, 1e-12, 1e-12).set(vEps);
  f.v128Const(0.964324, 0.964324, 0.964324, 0.964324).set(vLoSq);
  f.v128Const(1.036324, 1.036324, 1.036324, 1.036324).set(vHiSq);
  f.v128Const(-0.018, -0.018, -0.018, -0.018).set(vNeg018);
  f.v128Const(0.018, 0.018, 0.018, 0.018).set(vPos018);
  f.v128Const(-0.55, -0.55, -0.55, -0.55).set(vNeg55);
  f.v128Const(1.35, 1.35, 1.35, 1.35).set(vPos135);
  f.v128Const(0.082, 0.082, 0.082, 0.082).set(vK082);

  f.get(1).set(ptr);
  f.get(1).get(4).i32Const(3).i32Add().i32Const(2).i32ShrU().i32Const(7).i32Shl().i32Add().set(endPtr);

  f.block().loop();
  f.get(ptr).get(endPtr).i32GeS().brIf(1);
  f.block();

  const loadDiff = (lane: number, dst: number) => {
    const off = lane * 4;
    f.get(0).get(ptr).i32Load(16 + off).i32Add().v128Load(0)
      .get(0).get(ptr).i32Load(off).i32Add().v128Load(0)
      .f32x4Sub().set(dst);
  };
  loadDiff(0, dd0);
  loadDiff(1, dd1);
  loadDiff(2, dd2);
  loadDiff(3, dd3);

  emitTranspose4x3In(f, dd0, dd1, dd2, dd3, vDx, vDy, vDz, vt0, vt1);
  f.get(vDx).get(vDx).f32x4Mul()
    .get(vDy).get(vDy).f32x4Mul().f32x4Add()
    .get(vDz).get(vDz).f32x4Mul().f32x4Add().set(vDSq);

  f.get(ptr).v128Load(48).set(vRSq);
  f.get(vDSq).get(vEps).f32x4Ge()
    .get(vDSq).get(vRSq).get(vLoSq).f32x4Mul().f32x4Le()
    .get(vDSq).get(vRSq).get(vHiSq).f32x4Mul().f32x4Ge().v128Or()
    .v128And().set(vMask);
  f.get(vMask).v128AnyTrue().i32Eqz().brIf(0);

  f.get(vDSq).get(vEps).f32x4Max().f32x4Sqrt().set(vCurLen);
  f.get(vCurLen).get(ptr).v128Load(32).f32x4Sub().get(ptr).v128Load(64).f32x4Mul().set(vStrain);
  f.get(vStrain).get(vNeg018).f32x4Le()
    .get(vStrain).get(vPos018).f32x4Ge().v128Or()
    .get(vMask).v128And().set(vMask);
  f.get(vMask).v128AnyTrue().i32Eqz().brIf(0);

  f.get(vStrain).get(vNeg55).f32x4Max().get(vPos135).f32x4Min()
    .get(vK082).f32x4Mul().get(vCurLen).f32x4Div()
    .get(vMask).v128And().set(vPull);

  f.get(vDx).get(vPull).f32x4Mul().set(vFx);
  f.get(vDy).get(vPull).f32x4Mul().set(vFy);
  f.get(vDz).get(vPull).f32x4Mul().set(vFz);
  emitTranspose3x4Out(f, vFx, vFy, vFz, vZero, dd0, dd1, dd2, dd3, vt0, vt1);

  f.get(vMask).i32x4Bitmask().set(bm);
  const fVecs = [dd0, dd1, dd2, dd3];
  for (let lane = 0; lane < 4; lane++) {
    f.get(bm).i32Const(1 << lane).i32And().if_();
      f.get(ptr).i32Const(lane * 4).i32Add().set(ep);
      f.get(2).get(ep).i32Load(0).i32Add().tee(aAcc)
        .get(aAcc).v128Load(0).get(fVecs[lane]).f32x4Add().v128Store(0);
      f.get(2).get(ep).i32Load(16).i32Add().tee(bAcc)
        .get(bAcc).v128Load(0).get(fVecs[lane]).f32x4Sub().v128Store(0);
      f.get(ep).i32Load(112).set(pIdx);
      f.get(3).get(pIdx).i32Const(0xffff).i32And().i32Const(2).i32Shl().i32Add().set(aW);
      f.get(3).get(pIdx).i32Const(16).i32ShrU().i32Const(2).i32Shl().i32Add().set(bW);
      f.f32AddStore(aW, 0, () => f.f32Const(1.0));
      f.f32AddStore(bW, 0, () => f.f32Const(1.0));
    f.end();
  }

  f.end();
  f.get(ptr).i32Const(128).i32Add().set(ptr);
  f.br(0);
  f.end().end();
  return f;
}

function emitTranspose4x3In(
  f: WasmFn,
  r0: number,
  r1: number,
  r2: number,
  r3: number,
  ox: number,
  oy: number,
  oz: number,
  t0: number,
  t1: number,
): void {
  f.get(r0).get(r1).f32x4Shuffle(0, 4, 1, 5).set(t0);
  f.get(r2).get(r3).f32x4Shuffle(0, 4, 1, 5).set(t1);
  f.get(t0).get(t1).f32x4Shuffle(0, 1, 4, 5).set(ox);
  f.get(t0).get(t1).f32x4Shuffle(2, 3, 6, 7).set(oy);
  f.get(r0).get(r1).f32x4Shuffle(2, 6, 2, 6).set(t0);
  f.get(r2).get(r3).f32x4Shuffle(2, 6, 2, 6).set(t1);
  f.get(t0).get(t1).f32x4Shuffle(0, 1, 4, 5).set(oz);
}

function emitTranspose3x4Out(
  f: WasmFn,
  ix: number,
  iy: number,
  iz: number,
  vZero: number,
  o0: number,
  o1: number,
  o2: number,
  o3: number,
  t0: number,
  t1: number,
): void {
  f.get(ix).get(iy).f32x4Shuffle(0, 4, 1, 5).set(t0);
  f.get(iz).get(vZero).f32x4Shuffle(0, 4, 1, 5).set(t1);
  f.get(t0).get(t1).f32x4Shuffle(0, 1, 4, 5).set(o0);
  f.get(t0).get(t1).f32x4Shuffle(2, 3, 6, 7).set(o1);
  f.get(ix).get(iy).f32x4Shuffle(2, 6, 3, 7).set(t0);
  f.get(iz).get(vZero).f32x4Shuffle(2, 6, 3, 7).set(t1);
  f.get(t0).get(t1).f32x4Shuffle(0, 1, 4, 5).set(o2);
  f.get(t0).get(t1).f32x4Shuffle(2, 3, 6, 7).set(o3);
}

/**
 * 96-byte AoSoA-4 XPBD fat edge block (4 edges):
 *   +0:aOff[4] (pre-scaled *16), +16:bOff[4] (pre-scaled *16), +32:restLen[4],
 *   +48:wA[4], +64:wB[4], +80:stiffFactor[4].
 * Expects 16-byte-strided `posPtr` and `corrPtr` (`[x,y,z,0]`) and 4-aligned `edgeCount`.
 */
function buildXpbdEdgeJacobi(): WasmFn {
  // Params: 0:posPtr, 1:edgesPtr, 2:lambdaPtr, 3:corrPtr, 4:edgeCount, 5:edgeAlpha, 6:useLambda
  const f = new WasmFn('xpbdEdgeJacobi', [I32, I32, I32, I32, I32, F32, I32], []);
  const ptr = f.i32(), endPtr = f.i32(), lPtr = f.i32();
  const a0 = f.i32(), a1 = f.i32(), a2 = f.i32(), a3 = f.i32();
  const b0 = f.i32(), b1 = f.i32(), b2 = f.i32(), b3 = f.i32();
  const cPtr = f.i32();

  const vZero = f.v128(), vEps = f.v128(), vTiny = f.v128(), vEdgeAlpha = f.v128();
  const dd0 = f.v128(), dd1 = f.v128(), dd2 = f.v128(), dd3 = f.v128();
  const vDx = f.v128(), vDy = f.v128(), vDz = f.v128(), vt0 = f.v128(), vt1 = f.v128();
  const vLenSq = f.v128(), vLen = f.v128(), vMask = f.v128();
  const vWA = f.v128(), vWB = f.v128(), vAlpha = f.v128(), vC = f.v128();
  const vDenom = f.v128(), vPrev = f.v128(), vScale = f.v128(), vScA = f.v128(), vScB = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1e-14, 1e-14, 1e-14, 1e-14).set(vEps);
  f.v128Const(1e-20, 1e-20, 1e-20, 1e-20).set(vTiny);
  f.get(5).f32x4Splat().set(vEdgeAlpha);

  f.get(1).set(ptr);
  f.get(1).get(4).i32Const(24).i32Mul().i32Add().set(endPtr);
  f.get(2).set(lPtr);

  f.block().loop();
  f.get(ptr).get(endPtr).i32GeS().brIf(1);
  f.block();

  f.get(ptr).i32Load(0).tee(a0).get(0).i32Add();
  f.get(ptr).i32Load(16).tee(b0).get(0).i32Add();
  f.set(cPtr); f.v128Load(0); f.get(cPtr).v128Load(0); f.f32x4Sub().set(dd0);

  f.get(ptr).i32Load(4).tee(a1).get(0).i32Add();
  f.get(ptr).i32Load(20).tee(b1).get(0).i32Add();
  f.set(cPtr); f.v128Load(0); f.get(cPtr).v128Load(0); f.f32x4Sub().set(dd1);

  f.get(ptr).i32Load(8).tee(a2).get(0).i32Add();
  f.get(ptr).i32Load(24).tee(b2).get(0).i32Add();
  f.set(cPtr); f.v128Load(0); f.get(cPtr).v128Load(0); f.f32x4Sub().set(dd2);

  f.get(ptr).i32Load(12).tee(a3).get(0).i32Add();
  f.get(ptr).i32Load(28).tee(b3).get(0).i32Add();
  f.set(cPtr); f.v128Load(0); f.get(cPtr).v128Load(0); f.f32x4Sub().set(dd3);

  emitTranspose4x3In(f, dd0, dd1, dd2, dd3, vDx, vDy, vDz, vt0, vt1);

  f.get(vDx).get(vDx).f32x4Mul()
    .get(vDy).get(vDy).f32x4Mul().f32x4Add()
    .get(vDz).get(vDz).f32x4Mul().f32x4Add().set(vLenSq);
  f.get(vLenSq).get(vEps).f32x4Ge().set(vMask);
  f.get(vMask).v128AnyTrue().i32Eqz().if_();
    f.get(6).i32Const(2).i32Eq().if_();
      f.get(lPtr).get(vZero).v128Store(0);
    f.end();
    f.br(1);
  f.end();

  f.get(vLenSq).get(vEps).f32x4Max().f32x4Sqrt().set(vLen);
  f.get(ptr).v128Load(48).set(vWA);
  f.get(ptr).v128Load(64).set(vWB);
  f.get(vEdgeAlpha).get(ptr).v128Load(80).f32x4Mul().set(vAlpha);
  f.get(vLen).get(ptr).v128Load(32).f32x4Sub().set(vC);
  f.get(vWA).get(vWB).f32x4Add().get(vAlpha).f32x4Add().get(vLen).f32x4Mul()
    .get(vTiny).f32x4Max().set(vDenom);

  f.get(6).i32Const(1).i32Eq().if_();
    f.get(lPtr).v128Load(0).set(vPrev);
    f.get(vC).f32x4Neg().get(vAlpha).get(vPrev).f32x4Mul().f32x4Sub()
      .get(vDenom).f32x4Div().get(vMask).v128And().set(vScale);
    f.get(lPtr).get(vPrev).get(vScale).get(vLen).f32x4Mul().f32x4Add().v128Store(0);
  f.else_();
    f.get(vC).f32x4Neg().get(vDenom).f32x4Div().get(vMask).v128And().set(vScale);
    f.get(6).i32Const(2).i32Eq().if_();
      f.get(lPtr).get(vScale).get(vLen).f32x4Mul().v128Store(0);
    f.end();
  f.end();

  f.get(vScale).get(vWA).f32x4Mul().set(vScA);
  f.get(vScale).get(vWB).f32x4Mul().set(vScB);

  const emitScatterEdge = (lane: number, aOff: number, bOff: number, dd: number) => {
    f.get(3).get(aOff).i32Add().tee(cPtr)
      .get(cPtr).v128Load(0)
      .get(dd).get(vScA).get(vScA).f32x4Shuffle(lane, lane, lane, lane).f32x4Mul()
      .f32x4Add().v128Store(0);
    f.get(3).get(bOff).i32Add().tee(cPtr)
      .get(cPtr).v128Load(0)
      .get(dd).get(vScB).get(vScB).f32x4Shuffle(lane, lane, lane, lane).f32x4Mul()
      .f32x4Sub().v128Store(0);
  };
  emitScatterEdge(0, a0, b0, dd0);
  emitScatterEdge(1, a1, b1, dd1);
  emitScatterEdge(2, a2, b2, dd2);
  emitScatterEdge(3, a3, b3, dd3);

  f.end();
  f.get(ptr).i32Const(96).i32Add().set(ptr);
  f.get(lPtr).i32Const(16).i32Add().set(lPtr);
  f.br(0);
  f.end().end();
  return f;
}

/**
 * 160-byte AoSoA-4 XPBD fat tet block (4 tets):
 *   +0:o0[4], +16:o1[4], +32:o2[4], +48:o3[4] (pre-scaled *16),
 *   +64:invSixRest[4], +80:w0[4], +96:w1[4], +112:w2[4], +128:w3[4], +144:stiffFactor[4].
 * Expects 16-byte-strided `posPtr` and `corrPtr` (`[x,y,z,0]`) and 4-aligned `tetCount`.
 */
function buildXpbdTetJacobi(): WasmFn {
  // Params: 0:posPtr, 1:tetsPtr, 2:lambdaPtr, 3:corrPtr, 4:tetCount, 5:volAlpha, 6:tScale, 7:useLambda
  const f = new WasmFn('xpbdTetJacobi', [I32, I32, I32, I32, I32, F32, F32, I32], []);
  const ptr = f.i32(), endPtr = f.i32(), lPtr = f.i32(), cPtr = f.i32();
  const o0_0 = f.i32(), o0_1 = f.i32(), o0_2 = f.i32(), o0_3 = f.i32();
  const o1_0 = f.i32(), o1_1 = f.i32(), o1_2 = f.i32(), o1_3 = f.i32();
  const o2_0 = f.i32(), o2_1 = f.i32(), o2_2 = f.i32(), o2_3 = f.i32();
  const o3_0 = f.i32(), o3_1 = f.i32(), o3_2 = f.i32(), o3_3 = f.i32();

  const vZero = f.v128(), vOne = f.v128(), vVolAlpha = f.v128(), vTScale = f.v128();
  const vInvSix = f.v128(), vSixEps = f.v128(), vNeg65 = f.v128(), vPos65 = f.v128();
  const vNeg2e5 = f.v128(), vPos2e5 = f.v128(), vTiny = f.v128();

  const p0 = f.v128(), a0 = f.v128(), a1 = f.v128(), a2 = f.v128(), a3 = f.v128();
  const b0 = f.v128(), b1 = f.v128(), b2 = f.v128(), b3 = f.v128();
  const vt0 = f.v128(), vt1 = f.v128();
  const e1x = f.v128(), e1y = f.v128(), e1z = f.v128();
  const e2x = f.v128(), e2y = f.v128(), e2z = f.v128();
  const e3x = f.v128(), e3y = f.v128(), e3z = f.v128();
  const c23x = f.v128(), c23y = f.v128(), c23z = f.v128();
  const vSixVol = f.v128(), vC = f.v128(), vMask = f.v128();
  const g1x = f.v128(), g1y = f.v128(), g1z = f.v128();
  const g2x = f.v128(), g2y = f.v128(), g2z = f.v128();
  const g3x = f.v128(), g3y = f.v128(), g3z = f.v128();
  const g0x = f.v128(), g0y = f.v128(), g0z = f.v128();
  const w0 = f.v128(), w1 = f.v128(), w2 = f.v128(), w3 = f.v128();
  const vDenom = f.v128(), vAlpha = f.v128(), vPrev = f.v128(), vDl = f.v128();
  const s0 = f.v128(), s1 = f.v128(), s2 = f.v128(), s3 = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1, 1, 1, 1).set(vOne);
  f.v128Const(6e-10, 6e-10, 6e-10, 6e-10).set(vSixEps);
  f.v128Const(-0.65, -0.65, -0.65, -0.65).set(vNeg65);
  f.v128Const(0.65, 0.65, 0.65, 0.65).set(vPos65);
  f.v128Const(-2e-5, -2e-5, -2e-5, -2e-5).set(vNeg2e5);
  f.v128Const(2e-5, 2e-5, 2e-5, 2e-5).set(vPos2e5);
  f.v128Const(1e-20, 1e-20, 1e-20, 1e-20).set(vTiny);
  f.get(5).f32x4Splat().set(vVolAlpha);
  f.get(6).f32x4Splat().set(vTScale);

  f.get(1).set(ptr);
  f.get(1).get(4).i32Const(40).i32Mul().i32Add().set(endPtr);
  f.get(2).set(lPtr);

  f.block().loop();
  f.get(ptr).get(endPtr).i32GeS().brIf(1);
  f.block();

  f.get(ptr).v128Load(64).set(vInvSix);
  f.get(vInvSix).get(vZero).f32x4Ne().tee(vMask).v128AnyTrue().i32Eqz().if_();
    f.get(7).i32Const(2).i32Eq().if_();
      f.get(lPtr).get(vZero).v128Store(0);
    f.end();
    f.br(1);
  f.end();

  // Gather corners for 4 tets and form edge vectors relative to corner 0
  const loadTetEdgeSet = (k: number, o0: number, o1: number, o2: number, o3: number, oa: number, ob: number, oc: number) => {
    f.get(0).get(ptr).i32Load(k * 4).tee(o0).i32Add().v128Load(0).set(p0);
    f.get(0).get(ptr).i32Load(16 + k * 4).tee(o1).i32Add().v128Load(0).get(p0).f32x4Sub().set(oa);
    f.get(0).get(ptr).i32Load(32 + k * 4).tee(o2).i32Add().v128Load(0).get(p0).f32x4Sub().set(ob);
    f.get(0).get(ptr).i32Load(48 + k * 4).tee(o3).i32Add().v128Load(0).get(p0).f32x4Sub().set(oc);
  };
  loadTetEdgeSet(0, o0_0, o1_0, o2_0, o3_0, a0, b0, p0); // temporarily reuse p0? wait: we need separate e3 slots!
  // Hold e3 in s0..s3 cleanly before scatter reuses s0..s3
  f.get(p0).set(s0);
  loadTetEdgeSet(1, o0_1, o1_1, o2_1, o3_1, a1, b1, s1);
  loadTetEdgeSet(2, o0_2, o1_2, o2_2, o3_2, a2, b2, s2);
  loadTetEdgeSet(3, o0_3, o1_3, o2_3, o3_3, a3, b3, s3);

  emitTranspose4x3In(f, a0, a1, a2, a3, e1x, e1y, e1z, vt0, vt1);
  emitTranspose4x3In(f, b0, b1, b2, b3, e2x, e2y, e2z, vt0, vt1);
  emitTranspose4x3In(f, s0, s1, s2, s3, e3x, e3y, e3z, vt0, vt1);

  f.get(e2y).get(e3z).f32x4Mul().get(e2z).get(e3y).f32x4Mul().f32x4Sub().set(c23x);
  f.get(e2z).get(e3x).f32x4Mul().get(e2x).get(e3z).f32x4Mul().f32x4Sub().set(c23y);
  f.get(e2x).get(e3y).f32x4Mul().get(e2y).get(e3x).f32x4Mul().f32x4Sub().set(c23z);

  f.get(e1x).get(c23x).f32x4Mul()
    .get(e1y).get(c23y).f32x4Mul().f32x4Add()
    .get(e1z).get(c23z).f32x4Mul().f32x4Add().set(vSixVol);

  f.get(vSixVol).get(vInvSix).f32x4Mul().get(vOne).f32x4Sub()
    .get(vNeg65).f32x4Max().get(vPos65).f32x4Min().set(vC);

  // active = (invSix != 0) & (sixVol > 6e-10) & ((c <= -2e-5) | (c >= 2e-5))
  f.get(vMask)
    .get(vSixVol).get(vSixEps).f32x4Gt().v128And()
    .get(vC).get(vNeg2e5).f32x4Le().get(vC).get(vPos2e5).f32x4Ge().v128Or().v128And()
    .set(vMask);
  f.get(vMask).v128AnyTrue().i32Eqz().if_();
    f.get(7).i32Const(2).i32Eq().if_();
      f.get(lPtr).get(vZero).v128Store(0);
    f.end();
    f.br(1);
  f.end();

  f.get(c23x).get(vInvSix).f32x4Mul().set(g1x);
  f.get(c23y).get(vInvSix).f32x4Mul().set(g1y);
  f.get(c23z).get(vInvSix).f32x4Mul().set(g1z);
  f.get(e3y).get(e1z).f32x4Mul().get(e3z).get(e1y).f32x4Mul().f32x4Sub().get(vInvSix).f32x4Mul().set(g2x);
  f.get(e3z).get(e1x).f32x4Mul().get(e3x).get(e1z).f32x4Mul().f32x4Sub().get(vInvSix).f32x4Mul().set(g2y);
  f.get(e3x).get(e1y).f32x4Mul().get(e3y).get(e1x).f32x4Mul().f32x4Sub().get(vInvSix).f32x4Mul().set(g2z);
  f.get(e1y).get(e2z).f32x4Mul().get(e1z).get(e2y).f32x4Mul().f32x4Sub().get(vInvSix).f32x4Mul().set(g3x);
  f.get(e1z).get(e2x).f32x4Mul().get(e1x).get(e2z).f32x4Mul().f32x4Sub().get(vInvSix).f32x4Mul().set(g3y);
  f.get(e1x).get(e2y).f32x4Mul().get(e1y).get(e2x).f32x4Mul().f32x4Sub().get(vInvSix).f32x4Mul().set(g3z);
  f.get(g1x).get(g2x).f32x4Add().get(g3x).f32x4Add().f32x4Neg().set(g0x);
  f.get(g1y).get(g2y).f32x4Add().get(g3y).f32x4Add().f32x4Neg().set(g0y);
  f.get(g1z).get(g2z).f32x4Add().get(g3z).f32x4Add().f32x4Neg().set(g0z);

  f.get(ptr).v128Load(80).set(w0);
  f.get(ptr).v128Load(96).set(w1);
  f.get(ptr).v128Load(112).set(w2);
  f.get(ptr).v128Load(128).set(w3);

  const dotSelf4 = (gx: number, gy: number, gz: number) =>
    f.get(gx).get(gx).f32x4Mul().get(gy).get(gy).f32x4Mul().f32x4Add().get(gz).get(gz).f32x4Mul().f32x4Add();

  f.get(w0); dotSelf4(g0x, g0y, g0z); f.f32x4Mul();
  f.get(w1); dotSelf4(g1x, g1y, g1z); f.f32x4Mul().f32x4Add();
  f.get(w2); dotSelf4(g2x, g2y, g2z); f.f32x4Mul().f32x4Add();
  f.get(w3); dotSelf4(g3x, g3y, g3z); f.f32x4Mul().f32x4Add().set(vDenom);

  f.get(vVolAlpha).get(ptr).v128Load(144).f32x4Mul().set(vAlpha);
  f.get(vDenom).get(vAlpha).f32x4Add().get(vTiny).f32x4Max().set(vDenom);

  f.get(7).i32Const(1).i32Eq().if_();
    f.get(lPtr).v128Load(0).set(vPrev);
    f.get(vC).f32x4Neg().get(vAlpha).get(vPrev).f32x4Mul().f32x4Sub()
      .get(vDenom).f32x4Div().get(vMask).v128And().set(vDl);
    f.get(lPtr).get(vPrev).get(vDl).f32x4Add().v128Store(0);
  f.else_();
    f.get(vC).f32x4Neg().get(vDenom).f32x4Div().get(vMask).v128And().set(vDl);
    f.get(7).i32Const(2).i32Eq().if_();
      f.get(lPtr).get(vDl).v128Store(0);
    f.end();
  f.end();

  f.get(vDl).get(vTScale).f32x4Mul().set(vDl);
  f.get(w0).get(vDl).f32x4Mul().set(s0);
  f.get(w1).get(vDl).f32x4Mul().set(s1);
  f.get(w2).get(vDl).f32x4Mul().set(s2);
  f.get(w3).get(vDl).f32x4Mul().set(s3);

  // Scatter g1, g2, g3, g0 using a0..a3 (free now) and b0..b3
  const emitScatterCorner = (
    gx: number, gy: number, gz: number, sVec: number,
    off0: number, off1: number, off2: number, off3: number,
  ) => {
    emitTranspose3x4Out(f, gx, gy, gz, vZero, a0, a1, a2, a3, vt0, vt1);
    const scatterOne = (off: number, vec: number, lane: number) => {
      f.get(3).get(off).i32Add().tee(cPtr)
        .get(cPtr).v128Load(0)
        .get(vec).get(sVec).get(sVec).f32x4Shuffle(lane, lane, lane, lane).f32x4Mul()
        .f32x4Add().v128Store(0);
    };
    scatterOne(off0, a0, 0);
    scatterOne(off1, a1, 1);
    scatterOne(off2, a2, 2);
    scatterOne(off3, a3, 3);
  };
  emitScatterCorner(g0x, g0y, g0z, s0, o0_0, o0_1, o0_2, o0_3);
  emitScatterCorner(g1x, g1y, g1z, s1, o1_0, o1_1, o1_2, o1_3);
  emitScatterCorner(g2x, g2y, g2z, s2, o2_0, o2_1, o2_2, o2_3);
  emitScatterCorner(g3x, g3y, g3z, s3, o3_0, o3_1, o3_2, o3_3);

  f.end();
  f.get(ptr).i32Const(160).i32Add().set(ptr);
  f.get(lPtr).i32Const(16).i32Add().set(lPtr);
  f.br(0);
  f.end().end();
  return f;
}

/**
 * Applies degree-weighted Jacobi corrections to 16-byte-strided `posPtr` (`[x,y,z,0]`)
 * and zeroes 16-byte-strided `corrPtr` in-place using v128 SIMD.
 */
function buildXpbdApplyJacobi(): WasmFn {
  // Params: 0:posPtr, 1:corrPtr, 2:jwPtr, 3:vCount, 4:maxIterCorr
  const f = new WasmFn('xpbdApplyJacobi', [I32, I32, I32, I32, F32], []);
  const p = f.i32(), c = f.i32(), j = f.i32(), jEnd = f.i32();
  const cSq = f.f32(), maxSq = f.f32();
  const vZero = f.v128(), vc = f.v128(), vtmp = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.get(0).set(p);
  f.get(1).set(c);
  f.get(2).set(j);
  f.get(2).get(3).i32Const(2).i32Shl().i32Add().set(jEnd);
  f.get(4).get(4).f32Mul().set(maxSq);

  f.block().loop();
  f.get(j).get(jEnd).i32GeS().brIf(1);

  f.get(c).v128Load(0).get(j).v128Load32Splat(0).f32x4Mul().set(vc);
  f.get(c).get(vZero).v128Store(0);

  f.get(vc).get(vc).f32x4Mul().set(vtmp);
  f.get(vtmp).get(vtmp).get(vtmp).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(vtmp);
  f.get(vtmp).get(vtmp).get(vtmp).f32x4Shuffle(1, 0, 3, 2).f32x4Add().f32x4ExtractLane(0).set(cSq);
  f.get(cSq).get(maxSq).f32Gt().if_();
    f.get(vc).get(4).get(cSq).f32Sqrt().f32Div().f32x4Splat().f32x4Mul().set(vc);
  f.end();

  f.get(p).get(p).v128Load(0).get(vc).f32x4Add().v128Store(0);

  f.get(p).i32Const(16).i32Add().set(p);
  f.get(c).i32Const(16).i32Add().set(c);
  f.get(j).i32Const(4).i32Add().set(j);
  f.br(0);
  f.end().end();
  return f;
}

/**
 * Zeroes 16B `normPtr`, accumulates face cross products in v128 over 16B `posPtr`,
 * normalizes in v128, and packs BOTH `posPtr` and `normPtr` in-place from 16B to tight 12B.
 */
function buildComputeNormals(): WasmFn {
  // Params: 0:posPtr(16B->12B), 1:triByteIdxPtr(indices pre-multiplied by 16), 2:normPtr(16B->12B), 3:vCount, 4:triCount
  const f = new WasmFn('computeNormals', [I32, I32, I32, I32, I32], []);
  const p = f.i32(), end = f.i32(), dstN = f.i32(), dstP = f.i32(), srcP = f.i32();
  const ia = f.i32(), ib = f.i32(), ic = f.i32();
  const na = f.i32(), nb = f.i32(), nc = f.i32();

  const vZero = f.v128(), vMaskXYZ = f.v128(), vUp = f.v128(), vEps = f.v128();
  const va = f.v128(), e1 = f.v128(), e2 = f.v128(), fn = f.v128();
  const vn = f.v128(), vLenSq = f.v128(), vMask = f.v128(), vNorm = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);
  f.v128Const(0, 1, 0, 0).set(vUp);
  f.v128Const(1e-12, 1e-12, 1e-12, 1e-12).set(vEps);

  // Zero normPtr (vCount * 16 bytes)
  f.get(2).set(p);
  f.get(2).get(3).i32Const(4).i32Shl().i32Add().set(end);
  f.block().loop();
    f.get(p).get(end).i32GeS().brIf(1);
    f.get(p).get(vZero).v128Store(0);
    f.get(p).i32Const(16).i32Add().set(p);
    f.br(0);
  f.end().end();

  // Accumulate face cross products in v128
  f.get(1).set(p);
  f.get(1).get(4).i32Const(12).i32Mul().i32Add().set(end);
  f.block().loop();
    f.get(p).get(end).i32GeS().brIf(1);

    f.get(p).i32Load(0).set(ia);
    f.get(p).i32Load(4).set(ib);
    f.get(p).i32Load(8).set(ic);

    f.get(0).get(ia).i32Add().v128Load(0).set(va);
    f.get(0).get(ib).i32Add().v128Load(0).get(va).f32x4Sub().get(vMaskXYZ).v128And().set(e1);
    f.get(0).get(ic).i32Add().v128Load(0).get(va).f32x4Sub().get(vMaskXYZ).v128And().set(e2);

    f.get(e1).get(e1).f32x4Shuffle(1, 2, 0, 3)
      .get(e2).get(e2).f32x4Shuffle(2, 0, 1, 3).f32x4Mul()
      .get(e1).get(e1).f32x4Shuffle(2, 0, 1, 3)
      .get(e2).get(e2).f32x4Shuffle(1, 2, 0, 3).f32x4Mul()
      .f32x4Sub().set(fn);

    f.get(2).get(ia).i32Add().tee(na).get(na).v128Load(0).get(fn).f32x4Add().v128Store(0);
    f.get(2).get(ib).i32Add().tee(nb).get(nb).v128Load(0).get(fn).f32x4Add().v128Store(0);
    f.get(2).get(ic).i32Add().tee(nc).get(nc).v128Load(0).get(fn).f32x4Add().v128Store(0);

    f.get(p).i32Const(12).i32Add().set(p);
    f.br(0);
  f.end().end();

  // Normalize normals + pack pos & norm in-place 16B -> 12B
  f.get(2).set(p);
  f.get(2).set(dstN);
  f.get(0).set(srcP);
  f.get(0).set(dstP);
  f.get(2).get(3).i32Const(4).i32Shl().i32Add().set(end);
  f.block().loop();
    f.get(p).get(end).i32GeS().brIf(1);
    f.get(p).v128Load(0).get(vMaskXYZ).v128And().set(vn);
    f.get(vn).get(vn).f32x4Mul().set(vLenSq);
    f.get(vLenSq).get(vLenSq).get(vLenSq).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(vLenSq);
    f.get(vLenSq).get(vLenSq).get(vLenSq).f32x4Shuffle(1, 0, 3, 2).f32x4Add().set(vLenSq);
    f.get(vLenSq).get(vLenSq).f32x4Shuffle(0, 0, 0, 0).set(vLenSq);

    f.get(vLenSq).get(vEps).f32x4Gt().set(vMask);
    f.get(vn).get(vLenSq).get(vEps).f32x4Max().f32x4Sqrt().f32x4Div().set(vNorm);
    f.get(dstN).get(vNorm).get(vUp).get(vMask).v128Bitselect().v128Store(0);
    f.get(dstP).get(srcP).v128Load(0).v128Store(0);

    f.get(p).i32Const(16).i32Add().set(p);
    f.get(dstN).i32Const(12).i32Add().set(dstN);
    f.get(srcP).i32Const(16).i32Add().set(srcP);
    f.get(dstP).i32Const(12).i32Add().set(dstP);
    f.br(0);
  f.end().end();
  return f;
}

/**
 * Per-vertex v128 + f32 capsule self-collision pushout over 16B `posPtr` (`[x,y,z,0]`).
 * Packed `capPtr` layout (64B = 4x v128 per capsule, bounds pre-padded by surfPad):
 *   +0:[ax, ay, az, invAbSq], +16:[abx, aby, abz, minR],
 *   +32:[minX, minY, minZ, minRSq], +48:[maxX, maxY, maxZ, partId].
 */
function buildSurfaceCapsulePushout(): WasmFn {
  // Params: 0:posPtr(16B), 1:partFlagsPtr, 2:capPtr, 3:partOffPtr, 4:partListPtr,
  //         5:creaseOffPtr, 6:creaseListPtr, 7:jointsPtr, 8:vCount, 9:surfPad
  // jointsPtr floats: 0:hipL(3), 12:hipR(3), 24:shL(3), 36:shR(3), 48:spA(3), 60:spB(3), 72:invSpLenSq
  const f = new WasmFn('surfaceCapsulePushout', [I32, I32, I32, I32, I32, I32, I32, I32, I32, F32], []);
  const v = f.i32(), pPtr = f.i32(), pf = f.i32(), partA = f.i32(), isCrease = f.i32();
  const li = f.i32(), liEnd = f.i32(), listBase = f.i32(), cPtr = f.i32(), capPart = f.i32(), moved = f.i32();

  const t = f.f32(), dSq = f.f32(), minR = f.f32(), d = f.f32();
  const fade = f.f32(), push = f.f32(), maxPush = f.f32(), tmp = f.f32();

  const vMaskXYZ = f.v128(), vp = f.v128(), vva = f.v128(), vab = f.v128(), vr = f.v128(), vtmp = f.v128();
  const vw = f.v128(), vn = f.v128(), vspA = f.v128(), vspB = f.v128();

  const emitDot3Stack = (a: number, b: number) => {
    f.get(a).get(b).f32x4Mul().set(vtmp);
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

  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);
  f.get(7).v128Load(48).get(vMaskXYZ).v128And().set(vspA);
  f.get(7).v128Load(60).get(vMaskXYZ).v128And().set(vspB);

  f.i32Const(0).set(v);
  f.get(0).set(pPtr);

  f.block().loop();
  f.get(v).get(8).i32GeS().brIf(1);

  f.get(1).get(v).i32Add().u8Load(0).set(pf);
  f.get(pf).i32Const(0x0f).i32And().set(partA);
  f.get(pf).i32Const(4).i32ShrU().set(isCrease);
  f.get(pPtr).v128Load(0).get(vMaskXYZ).v128And().set(vp);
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

  f.get(2).get(listBase).get(li).i32Add().u8Load(0).i32Const(2).i32Shl().i32Add().set(cPtr);
  // 2-load v128 AABB reject
  f.get(vp).get(cPtr).v128Load(32).f32x4Lt()
    .get(vp).get(cPtr).v128Load(48).f32x4Gt().v128Or()
    .get(vMaskXYZ).v128And().v128AnyTrue().brIf(0);

  f.get(cPtr).v128Load(0).get(vMaskXYZ).v128And().set(vva);
  f.get(cPtr).v128Load(16).get(vMaskXYZ).v128And().set(vab);
  f.get(vp).get(vva).f32x4Sub().set(vr);
  emitDot3Stack(vr, vab);
  f.get(cPtr).f32Load(12).f32Mul().f32Const(0).f32Max().f32Const(1).f32Min().set(t);

  f.get(vr).get(vab).get(t).f32x4Splat().f32x4Mul().f32x4Sub().get(vMaskXYZ).v128And().set(vr);
  emitDot3Stack(vr, vr);
  f.tee(dSq).get(cPtr).f32Load(44).f32Ge().brIf(0);

  f.get(cPtr).f32Load(28).set(minR);
  f.get(dSq).f32Sqrt().set(d);

  f.get(isCrease).if_();
  f.get(d).f32Const(1e-5).f32Gt().if_();
  f.get(minR).get(d).f32Sub().f32Const(0.025).f32Min().get(d).f32Div().set(push);
  f.get(vp).get(vr).get(push).f32x4Splat().f32x4Mul().f32x4Add().set(vp);
  f.i32Const(1).set(moved);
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

  f.get(fade).f32Const(1e-4).f32Le().brIf(1);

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
    f.i32Const(1).set(moved);
  f.else_();
    f.get(d).f32Const(1e-5).f32Gt().if_();
      f.f32Const(0.042).f32Const(0.026)
        .get(capPart).i32Eqz()
        .get(partA).i32Const(1).i32Eq().get(partA).i32Const(2).i32Eq().i32Or()
        .i32And().select().set(maxPush);
      f.get(minR).get(d).f32Sub().get(maxPush).f32Min().get(fade).f32Mul().get(d).f32Div().set(push);
      f.get(vp).get(vr).get(push).f32x4Splat().f32x4Mul().f32x4Add().set(vp);
      f.i32Const(1).set(moved);
    f.end();
  f.end();
  f.end();

  f.end();
  f.get(li).i32Const(1).i32Add().set(li);
  f.br(0);
  f.end().end();

  f.get(moved).if_();
  f.get(pPtr).get(vp).get(vMaskXYZ).v128And().v128Store(0);
  f.end();

  f.get(v).i32Const(1).i32Add().set(v);
  f.get(pPtr).i32Const(16).i32Add().set(pPtr);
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
        buildCopyBytesV128(),
        buildPack16To12(),
        buildUnpack12To16(),
        buildGluteThighContact(),
        buildSkinScatterPull(),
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
