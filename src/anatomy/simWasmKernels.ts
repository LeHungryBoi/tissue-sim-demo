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
  buildSurfaceCapsulePushout,
  buildUnpack12To16,
} from './simWasmContactKernels';
import { buildFatPostXpbdAndFinish, buildFatStage1AndIntegrate } from './simWasmFatKernels';
import { buildAddFatDisp, buildComputeNormals, buildCreaseRelax, buildEvalDqsBlend } from './simWasmMeshKernels';
import { buildDeformMuscle } from './simWasmMuscleKernel';
import { buildWasmModuleBytes, F32, I32, WasmFn } from './wasmEmit';

export interface SimWasmExports {
  skinStretchGs(
    posPtr: number,
    edgeScreenPtr: number,
    edgePayloadPtr: number,
    denseEdgesPtr: number,
    colorEndsPtr: number,
    colorCount: number,
    overflowStartPtr: number,
    dummyByteOff: number,
    sHigh: number,
    sMid: number,
    sLow: number,
    sComp: number,
    iterations: number,
    collectHiSq: number,
    reuseDenseBytes: number,
  ): number;
  skinEdgeStrain(
    posPtr: number,
    edgeScreenPtr: number,
    edgePayloadPtr: number,
    accumPtr: number,
    edgeCount: number,
    vCount: number,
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
    bucketMetaPtr: number,
    capPtr: number,
    partOffPtr: number,
    partListPtr: number,
    creaseOffPtr: number,
    creaseListPtr: number,
    jointsPtr: number,
    bucketCount: number,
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
    creaseAuxPtr: number,
    accumPtr: number,
    activeTrisPtr: number,
    paramsPtr: number,
    maxMultiPasses: number,
    foldActiveVertsPtr: number,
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
    pullSlotsPtr: number,
    skinPullPtr: number,
    vCount: number,
    nVox: number,
    kVox: number,
  ): void;
}

/**
 * Split AoSoA-4 skin edge buffers (4 edges per block; trailing padded lanes have aOff=dummy, bOff=dummy, rest=1, rSq=1, fa=0, fb=0):
 *   - `edgeScreenPtr` (48B): +0:aOff[4]*16, +16:bOff[4]*16, +32:rSq[4]
 *   - `edgePayloadPtr` (64B): +0:rest[4], +16:invRest[4], +32:fa[4], +48:fb[4]
 *   - `denseEdgesPtr` (128B): +0:aOff[4]*16, +16:bOff[4]*16, +32:rest[4], +48:rSq[4], +64:invRest[4], +80:fa[4], +96:fb[4]
 * Expects 16-byte-strided `posPtr` (`[x,y,z,0]`).
 */
function buildSkinStretchGs(): WasmFn {
  // Params: 0:posPtr, 1:edgeScreenPtr, 2:edgePayloadPtr, 3:denseEdgesPtr, 4:colorEndsPtr, 5:colorCount,
  //         6:overflowStartPtr, 7:dummyByteOff, 8:sHigh, 9:sMid, 10:sLow, 11:sComp,
  //         12:iterations, 13:collectHiSq, 14:reuseDenseBytes
  // Returns: denseBytes (>=-1 when compact/reuse used) or moved flag in full-mesh mode.
  const f = new WasmFn(
    'skinStretchGs',
    [I32, I32, I32, I32, I32, I32, I32, I32, F32, F32, F32, F32, I32, F32, I32],
    [I32],
  );
  const iter = f.i32(), ptr = f.i32(), payPtr = f.i32(), endPtr = f.i32(), endPayPtr = f.i32();
  const colorEnd = f.i32(), ci = f.i32(), dp = f.i32(), denseEnd = f.i32(), sOff = f.i32();
  const bm = f.i32(), sBm = f.i32(), dst = f.i32(), moved = f.i32(), initDenseBytes = f.i32();
  const useCompact = f.i32(), useLow0 = f.i32();
  const aPtr0 = f.i32(), aPtr1 = f.i32(), aPtr2 = f.i32(), aPtr3 = f.i32();
  const bPtr0 = f.i32(), bPtr1 = f.i32(), bPtr2 = f.i32(), bPtr3 = f.i32();

  const vEps = f.v128(), vCollectHi = f.v128(), v0_28 = f.v128();
  const vSkipHi0 = f.v128(), vSkipHiIter = f.v128(), vCompLo = f.v128();
  const v0_48 = f.v128(), v0_50 = f.v128(), v1_0 = f.v128(), v0_45 = f.v128();
  const v1_20 = f.v128(), v1_24 = f.v128(), v0_25 = f.v128(), v1_40 = f.v128(), v1_48 = f.v128();
  const v0_04 = f.v128(), v0_16 = f.v128(), v1_03_0 = f.v128(), v1_03_off = f.v128();
  const vSHigh = f.v128(), vSMid = f.v128(), vSLow = f.v128(), vSComp = f.v128();

  const va0 = f.v128(), va1 = f.v128(), va2 = f.v128(), va3 = f.v128();
  const vb0 = f.v128(), vb1 = f.v128(), vb2 = f.v128(), vb3 = f.v128();
  const dd0 = f.v128(), dd1 = f.v128(), dd2 = f.v128(), dd3 = f.v128();
  const vDx = f.v128(), vDy = f.v128(), vDz = f.v128(), vt0 = f.v128(), vt1 = f.v128();
  const vDSq = f.v128(), vRSq = f.v128(), vValid = f.v128(), vSolveMask = f.v128();
  const vCurLen = f.v128(), vRest = f.v128(), vRatio = f.v128(), vTarget = f.v128(), vStiff = f.v128();
  const vCorr = f.v128(), vCa = f.v128(), vCb = f.v128(), vMask = f.v128(), vAlt = f.v128();

  const emitLoadScreenOnly = (srcPtr: number) => {
    const loadLane = (lane: number, aL: number, bL: number, vaL: number, vbL: number, ddL: number) => {
      const off = lane * 4;
      f.get(0).get(srcPtr).i32Load(off).i32Add().tee(aL).v128Load(0).set(vaL);
      f.get(0).get(srcPtr).i32Load(16 + off).i32Add().tee(bL).v128Load(0).set(vbL);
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
  };

  const emitComputeSolveMask = (skipHiVec: number) => {
    f.get(vDSq).get(vRSq).get(skipHiVec).f32x4Mul().f32x4Gt()
      .get(vDSq).get(vRSq).get(vCompLo).f32x4Mul().f32x4Lt().v128Or()
      .get(vValid).v128And().set(vSolveMask);
  };

  const emitSolveBlock = (lowThreshVec: number, payloadPtr: number, isDense128: boolean) => {
    const restOff = isDense128 ? 32 : 0;
    const invOff = isDense128 ? 64 : 16;
    const faOff = isDense128 ? 80 : 32;
    const fbOff = isDense128 ? 96 : 48;

    f.get(vSolveMask).i32x4Bitmask().tee(sBm).if_();
      f.get(vDSq).get(vEps).f32x4Max().f32x4Sqrt().set(vCurLen);
      f.get(payloadPtr).v128Load(restOff).set(vRest);
      f.get(vCurLen).get(payloadPtr).v128Load(invOff).f32x4Mul().set(vRatio);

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
      f.get(vCorr).get(payloadPtr).v128Load(faOff).f32x4Mul().set(vCa);
      f.get(vCorr).get(payloadPtr).v128Load(fbOff).f32x4Mul().set(vCb);

      const storeLane = (lane: number, aL: number, bL: number, vaL: number, vbL: number, ddL: number) => {
        f.get(aL).get(vaL).get(ddL)
          .get(vCa).get(vCa).f32x4Shuffle(lane, lane, lane, lane).f32x4Mul()
          .f32x4Add().v128Store(0);
        f.get(bL).get(vbL).get(ddL)
          .get(vCb).get(vCb).f32x4Shuffle(lane, lane, lane, lane).f32x4Mul()
          .f32x4Sub().v128Store(0);
      };
      f.get(sBm).i32Const(15).i32Eq().if_();
        storeLane(0, aPtr0, bPtr0, va0, vb0, dd0);
        storeLane(1, aPtr1, bPtr1, va1, vb1, dd1);
        storeLane(2, aPtr2, bPtr2, va2, vb2, dd2);
        storeLane(3, aPtr3, bPtr3, va3, vb3, dd3);
      f.else_();
        f.get(sBm).i32Const(1).i32And().if_(); storeLane(0, aPtr0, bPtr0, va0, vb0, dd0); f.end();
        f.get(sBm).i32Const(2).i32And().if_(); storeLane(1, aPtr1, bPtr1, va1, vb1, dd1); f.end();
        f.get(sBm).i32Const(4).i32And().if_(); storeLane(2, aPtr2, bPtr2, va2, vb2, dd2); f.end();
        f.get(sBm).i32Const(8).i32And().if_(); storeLane(3, aPtr3, bPtr3, va3, vb3, dd3); f.end();
      f.end();

      f.i32Const(1).set(moved);
    f.end();
  };

  const emitFlushPartial = () => {
    f.get(sOff).i32Const(0).i32GtS().if_();
      f.block().loop();
        f.get(sOff).i32Const(16).i32GeS().brIf(1);
        f.get(dp).get(sOff).i32Add().set(dst);
        f.get(dst).get(7).i32Store(0);
        f.get(dst).get(7).i32Store(16);
        f.get(dst).f32Const(1.0).f32Store(32);
        f.get(dst).f32Const(1.0).f32Store(48);
        f.get(dst).f32Const(1.0).f32Store(64);
        f.get(dst).f32Const(0.0).f32Store(80);
        f.get(dst).f32Const(0.0).f32Store(96);
        f.get(sOff).i32Const(4).i32Add().set(sOff);
        f.br(0);
      f.end().end();
      f.get(dp).i32Const(128).i32Add().set(dp);
      f.i32Const(0).set(sOff);
    f.end();
  };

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

  f.get(8).f32x4Splat().set(vSHigh);
  f.get(9).f32x4Splat().set(vSMid);
  f.get(10).f32x4Splat().set(vSLow);
  f.get(11).f32x4Splat().set(vSComp);
  f.get(13).f32x4Splat().set(vCollectHi);

  f.get(10).f32Const(0.0).f32Gt().set(useLow0);
  f.f32Const(1.08).f32Const(1.5376).get(useLow0).select().f32x4Splat().set(vSkipHi0);
  f.f32Const(1.03).f32Const(1e9).get(useLow0).select().f32x4Splat().set(v1_03_0);
  f.get(13).f32Const(0.0).f32Gt().get(12).i32Const(1).i32GtS().i32And()
    .get(14).i32Const(0).i32GeS().i32Or().set(useCompact);

  f.i32Const(0).set(moved);
  f.i32Const(0).set(initDenseBytes);

  f.get(12).i32Const(0).i32GtS().get(5).i32Const(0).i32GtS().i32And().if_();
  f.get(useCompact).if_();
    f.v128Const(0.2304, 0.2304, 0.2304, 0.2304).set(vCompLo);
    f.get(14).i32Const(0).i32GeS().if_();
      f.get(14).set(initDenseBytes);
      f.get(3).get(14).i32Add().set(denseEnd);
      f.i32Const(0).set(iter);
    f.else_();
      // Pass 0: color-grouped 4-wide SIMD over 48B edgeScreenPtr; only read 64B edgePayloadPtr
      // and compact/solve when an edge block passes screening.
      f.get(1).set(ptr);
      f.get(2).set(payPtr);
      f.get(3).set(dp);
      f.i32Const(0).set(sOff);
      f.i32Const(0).set(ci);

      f.block().loop();
        f.get(ci).get(5).i32GeS().brIf(1);
        f.get(4).get(ci).i32Const(2).i32Shl().i32Add().i32Load(0).set(colorEnd);

        f.block().loop();
          f.get(ptr).get(colorEnd).i32GeS().brIf(1);
          emitLoadScreenOnly(ptr);
          f.get(ptr).v128Load(32).set(vRSq);

          f.get(vDSq).get(vRSq).get(vCollectHi).f32x4Mul().f32x4Gt()
            .get(vDSq).get(vRSq).get(v0_28).f32x4Mul().f32x4Lt().v128Or()
            .get(vValid).v128And().i32x4Bitmask().set(bm);

          f.get(bm).if_();
            for (let lane = 0; lane < 4; lane++) {
              const sLane = lane * 4;
              f.get(bm).i32Const(1 << lane).i32And().if_();
                f.get(dp).get(sOff).i32Add().set(dst);
                f.get(dst).get(ptr).i32Load(sLane).i32Store(0);
                f.get(dst).get(ptr).i32Load(16 + sLane).i32Store(16);
                f.get(dst).get(ptr).i32Load(32 + sLane).i32Store(48);
                f.get(dst).get(payPtr).i32Load(sLane).i32Store(32);
                f.get(dst).get(payPtr).i32Load(16 + sLane).i32Store(64);
                f.get(dst).get(payPtr).i32Load(32 + sLane).i32Store(80);
                f.get(dst).get(payPtr).i32Load(48 + sLane).i32Store(96);
                f.get(sOff).i32Const(4).i32Add().set(sOff);
                f.get(sOff).i32Const(16).i32Eq().if_();
                  f.get(dp).i32Const(128).i32Add().set(dp);
                  f.i32Const(0).set(sOff);
                f.end();
              f.end();
            }
            f.get(ptr).get(6).i32GeS().if_();
              emitFlushPartial();
            f.end();

            emitComputeSolveMask(vSkipHi0);
            emitSolveBlock(v1_03_0, payPtr, false);
          f.end();

          f.get(ptr).i32Const(48).i32Add().set(ptr);
          f.get(payPtr).i32Const(64).i32Add().set(payPtr);
          f.br(0);
        f.end().end();

        emitFlushPartial();
        f.get(ci).i32Const(1).i32Add().set(ci);
        f.br(0);
      f.end().end();

      f.get(dp).set(denseEnd);
      f.get(dp).get(3).i32Sub().set(initDenseBytes);
      f.i32Const(1).set(iter);
    f.end();

    // Passes iter..iterations-1: sequential alternating forward/backward sweeps over 128B denseEdgesPtr
    f.block().loop();
      f.get(iter).get(12).i32GeS().brIf(1);
      f.get(denseEnd).get(3).i32LeS().brIf(1);
      f.i32Const(0).set(moved);

      f.get(iter).i32Const(1).i32And().i32Eqz().if_();
        f.get(3).set(ptr);
        f.block().loop();
          f.get(ptr).get(denseEnd).i32GeS().brIf(1);
          emitLoadScreenOnly(ptr);
          f.get(ptr).v128Load(48).set(vRSq);
          emitComputeSolveMask(vSkipHiIter);
          emitSolveBlock(v1_03_off, ptr, true);
          f.get(ptr).i32Const(128).i32Add().set(ptr);
          f.br(0);
        f.end().end();
      f.else_();
        f.get(denseEnd).i32Const(128).i32Sub().set(ptr);
        f.block().loop();
          f.get(ptr).get(3).i32LtS().brIf(1);
          emitLoadScreenOnly(ptr);
          f.get(ptr).v128Load(48).set(vRSq);
          emitComputeSolveMask(vSkipHiIter);
          emitSolveBlock(v1_03_off, ptr, true);
          f.get(ptr).i32Const(128).i32Sub().set(ptr);
          f.br(0);
        f.end().end();
      f.end();

      f.get(moved).i32Eqz().brIf(1);
      f.get(iter).i32Const(1).i32Add().set(iter);
      f.br(0);
    f.end().end();
  f.else_();
    // Exact full-mesh alternating sweep in pure 4-wide SIMD over split screen/payload blocks
    f.v128Const(0.25, 0.25, 0.25, 0.25).set(vCompLo);
    f.get(4).get(5).i32Const(1).i32Sub().i32Const(2).i32Shl().i32Add().i32Load(0).set(endPtr);
    f.get(2).get(endPtr).get(1).i32Sub().i32Const(3).i32DivU().i32Const(2).i32Shl().i32Add().set(endPayPtr);
    f.i32Const(0).set(iter);
    f.block().loop();
      f.get(iter).get(12).i32GeS().brIf(1);
      f.i32Const(0).set(moved);

      f.get(iter).i32Const(1).i32And().i32Eqz().if_();
        f.get(1).set(ptr);
        f.get(2).set(payPtr);
        f.block().loop();
          f.get(ptr).get(endPtr).i32GeS().brIf(1);
          emitLoadScreenOnly(ptr);
          f.get(ptr).v128Load(32).set(vRSq);
          emitComputeSolveMask(vSkipHi0);
          emitSolveBlock(v1_03_0, payPtr, false);
          f.get(ptr).i32Const(48).i32Add().set(ptr);
          f.get(payPtr).i32Const(64).i32Add().set(payPtr);
          f.br(0);
        f.end().end();
      f.else_();
        f.get(endPtr).i32Const(48).i32Sub().set(ptr);
        f.get(endPayPtr).i32Const(64).i32Sub().set(payPtr);
        f.block().loop();
          f.get(ptr).get(1).i32LtS().brIf(1);
          emitLoadScreenOnly(ptr);
          f.get(ptr).v128Load(32).set(vRSq);
          emitComputeSolveMask(vSkipHi0);
          emitSolveBlock(v1_03_0, payPtr, false);
          f.get(ptr).i32Const(48).i32Sub().set(ptr);
          f.get(payPtr).i32Const(64).i32Sub().set(payPtr);
          f.br(0);
        f.end().end();
      f.end();

      f.get(moved).i32Eqz().brIf(1);
      f.get(iter).i32Const(1).i32Add().set(iter);
      f.br(0);
    f.end().end();
  f.end();
  f.end();

  f.get(initDenseBytes).get(moved).get(useCompact).select();
  return f;
}

/**
 * 4-wide AoSoA-4 v128 skin-to-fat edge strain accumulation over split 48B screen + 64B payload buffers.
 * Zeroes `accumPtr` (`vCount * 16B`) in v128 and stores `[fx, fy, fz, count]` per vertex.
 */
function buildSkinEdgeStrain(): WasmFn {
  // Params: 0:posPtr(16B), 1:edgeScreenPtr(48B), 2:edgePayloadPtr(64B), 3:accumPtr(16B), 4:edgeCount, 5:vCount
  const f = new WasmFn('skinEdgeStrain', [I32, I32, I32, I32, I32, I32], []);
  const ptr = f.i32(), payPtr = f.i32(), endPtr = f.i32(), ep = f.i32(), bm = f.i32();
  const aAcc = f.i32(), bAcc = f.i32();

  const vZero = f.v128(), vOne = f.v128(), vNegXYZ = f.v128();
  const vEps = f.v128(), vLoSq = f.v128(), vHiSq = f.v128(), vNeg018 = f.v128(), vPos018 = f.v128();
  const vNeg55 = f.v128(), vPos135 = f.v128(), vK082 = f.v128();
  const dd0 = f.v128(), dd1 = f.v128(), dd2 = f.v128(), dd3 = f.v128();
  const vDx = f.v128(), vDy = f.v128(), vDz = f.v128(), vt0 = f.v128(), vt1 = f.v128();
  const vDSq = f.v128(), vRSq = f.v128(), vMask = f.v128();
  const vCurLen = f.v128(), vStrain = f.v128(), vPull = f.v128();
  const vFx = f.v128(), vFy = f.v128(), vFz = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1, 1, 1, 1).set(vOne);
  f.v128Const(-1, -1, -1, 1).set(vNegXYZ);
  f.v128Const(1e-12, 1e-12, 1e-12, 1e-12).set(vEps);
  f.v128Const(0.964324, 0.964324, 0.964324, 0.964324).set(vLoSq);
  f.v128Const(1.036324, 1.036324, 1.036324, 1.036324).set(vHiSq);
  f.v128Const(-0.018, -0.018, -0.018, -0.018).set(vNeg018);
  f.v128Const(0.018, 0.018, 0.018, 0.018).set(vPos018);
  f.v128Const(-0.55, -0.55, -0.55, -0.55).set(vNeg55);
  f.v128Const(1.35, 1.35, 1.35, 1.35).set(vPos135);
  f.v128Const(0.082, 0.082, 0.082, 0.082).set(vK082);

  // Zero accumPtr (vCount * 16 bytes)
  f.get(3).set(ptr);
  f.get(3).get(5).i32Const(4).i32Shl().i32Add().set(endPtr);
  f.block().loop();
    f.get(ptr).get(endPtr).i32GeS().brIf(1);
    f.get(ptr).get(vZero).v128Store(0);
    f.get(ptr).i32Const(16).i32Add().set(ptr);
    f.br(0);
  f.end().end();

  f.get(1).set(ptr);
  f.get(2).set(payPtr);
  // blocks = (edgeCount + 3) >> 2; endPtr = edgeScreenPtr + blocks * 48
  f.get(1).get(4).i32Const(3).i32Add().i32Const(2).i32ShrU().i32Const(48).i32Mul().i32Add().set(endPtr);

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

  f.get(ptr).v128Load(32).set(vRSq);
  f.get(vDSq).get(vEps).f32x4Ge()
    .get(vDSq).get(vRSq).get(vLoSq).f32x4Mul().f32x4Le()
    .get(vDSq).get(vRSq).get(vHiSq).f32x4Mul().f32x4Ge().v128Or()
    .v128And().set(vMask);
  f.get(vMask).v128AnyTrue().i32Eqz().brIf(0);

  f.get(vDSq).get(vEps).f32x4Max().f32x4Sqrt().set(vCurLen);
  f.get(vCurLen).get(payPtr).v128Load(0).f32x4Sub().get(payPtr).v128Load(16).f32x4Mul().set(vStrain);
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
  emitTranspose3x4Out(f, vFx, vFy, vFz, vOne, dd0, dd1, dd2, dd3, vt0, vt1);

  f.get(vMask).i32x4Bitmask().set(bm);
  const fVecs = [dd0, dd1, dd2, dd3];
  for (let lane = 0; lane < 4; lane++) {
    f.get(bm).i32Const(1 << lane).i32And().if_();
      f.get(ptr).i32Const(lane * 4).i32Add().set(ep);
      f.get(3).get(ep).i32Load(0).i32Add().tee(aAcc)
        .get(aAcc).v128Load(0).get(fVecs[lane]).f32x4Add().v128Store(0);
      f.get(3).get(ep).i32Load(16).i32Add().tee(bAcc)
        .get(bAcc).v128Load(0).get(fVecs[lane]).get(vNegXYZ).f32x4Mul().f32x4Add().v128Store(0);
    f.end();
  }

  f.end();
  f.get(ptr).i32Const(48).i32Add().set(ptr);
  f.get(payPtr).i32Const(64).i32Add().set(payPtr);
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
  const ptr = f.i32(), endPtr = f.i32(), lPtr = f.i32(), bm = f.i32();
  const a0 = f.i32(), a1 = f.i32(), a2 = f.i32(), a3 = f.i32();
  const b0 = f.i32(), b1 = f.i32(), b2 = f.i32(), b3 = f.i32();
  const cPtr = f.i32();

  const vZero = f.v128(), vEps = f.v128(), vTiny = f.v128(), vScaleEps = f.v128(), vEdgeAlpha = f.v128();
  const dd0 = f.v128(), dd1 = f.v128(), dd2 = f.v128(), dd3 = f.v128();
  const vDx = f.v128(), vDy = f.v128(), vDz = f.v128(), vt0 = f.v128(), vt1 = f.v128();
  const vLenSq = f.v128(), vLen = f.v128(), vMask = f.v128();
  const vWA = f.v128(), vWB = f.v128(), vAlpha = f.v128(), vC = f.v128();
  const vDenom = f.v128(), vPrev = f.v128(), vScale = f.v128(), vScA = f.v128(), vScB = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1e-14, 1e-14, 1e-14, 1e-14).set(vEps);
  f.v128Const(1e-20, 1e-20, 1e-20, 1e-20).set(vTiny);
  f.v128Const(1e-6, 1e-6, 1e-6, 1e-6).set(vScaleEps);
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

  f.get(vScale).f32x4Abs().get(vScaleEps).f32x4Gt().get(vMask).v128And().i32x4Bitmask().set(bm);
  f.get(bm).if_();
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
    f.get(bm).i32Const(15).i32Eq().if_();
      emitScatterEdge(0, a0, b0, dd0);
      emitScatterEdge(1, a1, b1, dd1);
      emitScatterEdge(2, a2, b2, dd2);
      emitScatterEdge(3, a3, b3, dd3);
    f.else_();
      f.get(bm).i32Const(1).i32And().if_(); emitScatterEdge(0, a0, b0, dd0); f.end();
      f.get(bm).i32Const(2).i32And().if_(); emitScatterEdge(1, a1, b1, dd1); f.end();
      f.get(bm).i32Const(4).i32And().if_(); emitScatterEdge(2, a2, b2, dd2); f.end();
      f.get(bm).i32Const(8).i32And().if_(); emitScatterEdge(3, a3, b3, dd3); f.end();
    f.end();
  f.end();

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
  const ptr = f.i32(), endPtr = f.i32(), lPtr = f.i32(), cPtr = f.i32(), bm = f.i32();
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
  loadTetEdgeSet(0, o0_0, o1_0, o2_0, o3_0, a0, b0, p0);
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

  // Scale gradients in SoA (12 muls instead of 16 shuffles + 16 muls)
  const scaleGrad = (gx: number, gy: number, gz: number, sv: number) => {
    f.get(gx).get(sv).f32x4Mul().set(gx);
    f.get(gy).get(sv).f32x4Mul().set(gy);
    f.get(gz).get(sv).f32x4Mul().set(gz);
  };
  scaleGrad(g0x, g0y, g0z, s0);
  scaleGrad(g1x, g1y, g1z, s1);
  scaleGrad(g2x, g2y, g2z, s2);
  scaleGrad(g3x, g3y, g3z, s3);

  // Transpose pre-scaled gradients into dead locals (a0..a3, b0..b3, e1..e2, c23) and branch per tet lane
  const k0 = [a0, a1, a2, a3];
  const k1 = [b0, b1, b2, b3];
  const k2 = [e1x, e1y, e1z, e2x];
  const k3 = [e2y, e2z, e3x, e3y];
  emitTranspose3x4Out(f, g0x, g0y, g0z, vZero, k0[0], k0[1], k0[2], k0[3], vt0, vt1);
  emitTranspose3x4Out(f, g1x, g1y, g1z, vZero, k1[0], k1[1], k1[2], k1[3], vt0, vt1);
  emitTranspose3x4Out(f, g2x, g2y, g2z, vZero, k2[0], k2[1], k2[2], k2[3], vt0, vt1);
  emitTranspose3x4Out(f, g3x, g3y, g3z, vZero, k3[0], k3[1], k3[2], k3[3], vt0, vt1);

  const oLanes = [
    [o0_0, o1_0, o2_0, o3_0],
    [o0_1, o1_1, o2_1, o3_1],
    [o0_2, o1_2, o2_2, o3_2],
    [o0_3, o1_3, o2_3, o3_3],
  ];
  const scatterTetLane = (lane: number) => {
    const offs = oLanes[lane];
    const vecs = [k0[lane], k1[lane], k2[lane], k3[lane]];
    for (let c = 0; c < 4; c++) {
      f.get(3).get(offs[c]).i32Add().tee(cPtr)
        .get(cPtr).v128Load(0).get(vecs[c]).f32x4Add().v128Store(0);
    }
  };

  f.get(vMask).i32x4Bitmask().set(bm);
  f.get(bm).i32Const(15).i32Eq().if_();
    scatterTetLane(0);
    scatterTetLane(1);
    scatterTetLane(2);
    scatterTetLane(3);
  f.else_();
    f.get(bm).i32Const(1).i32And().if_(); scatterTetLane(0); f.end();
    f.get(bm).i32Const(2).i32And().if_(); scatterTetLane(1); f.end();
    f.get(bm).i32Const(4).i32And().if_(); scatterTetLane(2); f.end();
    f.get(bm).i32Const(8).i32And().if_(); scatterTetLane(3); f.end();
  f.end();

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
