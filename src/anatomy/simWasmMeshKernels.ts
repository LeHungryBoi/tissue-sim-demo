/*
 * Purpose: WebAssembly f32 bytecode builders for surface mesh deformation hot paths:
 *          4-bone DQS (+ optional fascia muscle bulge/lag), K-voxel fat blend, and joint-crease relax.
 * Inputs: Compiled into the shared module in simWasmKernels.ts against a single linear memory arena.
 * Outputs: WasmFn builders (evalDqsBlend, addFatDisp, creaseRelax).
 * To change low-level opcodes edit wasmEmit.ts; to change XPBD/stretch kernels edit simWasmKernels.ts.
 */
import { F32, I32, WasmFn } from './wasmEmit';

/**
 * 4-bone Dual-Quaternion Skinning over interleaved 32-byte vertex records:
 *   [rx:f32, ry:f32, rz:f32, b0:u8, b1:u8, b2:u8, b3:u8, bw0:f32, bw1:f32, bw2:f32, bw3:f32]
 * When `hasMuscle != 0`, also applies rotated rest-normal contraction bulge/poke and belly lag from
 * 20-byte records [nx:f32, ny:f32, nz:f32, mIdx:i32, mw:f32] and 16-byte states [bulgeShift, lagX, lagY, lagZ].
 */
export function buildEvalDqsBlend(): WasmFn {
  // Params: 0:dqsVertsPtr, 1:dqPtr, 2:outPosPtr, 3:vCount, 4:hasMuscle, 5:musVertsPtr, 6:musStatePtr, 7:musCount
  const f = new WasmFn('evalDqsBlend', [I32, I32, I32, I32, I32, I32, I32, I32], []);
  const v = f.i32(), vp = f.i32(), op = f.i32(), mp = f.i32();
  const dp = f.i32(), mi = f.i32(), ms = f.i32();
  const rx = f.f32(), ry = f.f32(), rz = f.f32();
  const r0x = f.f32(), r0y = f.f32(), r0z = f.f32(), r0w = f.f32();
  const brx = f.f32(), bry = f.f32(), brz = f.f32(), brw = f.f32();
  const bdx = f.f32(), bdy = f.f32(), bdz = f.f32(), bdw = f.f32();
  const bw = f.f32(), qx = f.f32(), qy = f.f32(), qz = f.f32(), qw = f.f32(), s = f.f32();
  const rLen = f.f32(), inv = f.f32();
  const tx = f.f32(), ty = f.f32(), tz = f.f32();
  const ux = f.f32(), uy = f.f32(), uz = f.f32();
  const wx = f.f32(), wy = f.f32(), wz = f.f32();
  const mw = f.f32(), bulge = f.f32(), nx = f.f32(), ny = f.f32(), nz = f.f32();

  const emitAccumBone = (bOff: number) => {
    f.get(1).get(vp).u8Load(bOff).i32Const(5).i32Shl().i32Add().set(dp);
    f.get(dp).f32Load(0).set(qx);
    f.get(dp).f32Load(4).set(qy);
    f.get(dp).f32Load(8).set(qz);
    f.get(dp).f32Load(12).set(qw);
    f.get(bw).f32Neg().get(bw)
      .get(r0x).get(qx).f32Mul()
      .get(r0y).get(qy).f32Mul().f32Add()
      .get(r0z).get(qz).f32Mul().f32Add()
      .get(r0w).get(qw).f32Mul().f32Add()
      .f32Const(0).f32Lt()
      .select().set(s);
    f.get(brx).get(qx).get(s).f32Mul().f32Add().set(brx);
    f.get(bry).get(qy).get(s).f32Mul().f32Add().set(bry);
    f.get(brz).get(qz).get(s).f32Mul().f32Add().set(brz);
    f.get(brw).get(qw).get(s).f32Mul().f32Add().set(brw);
    f.get(bdx).get(dp).f32Load(16).get(s).f32Mul().f32Add().set(bdx);
    f.get(bdy).get(dp).f32Load(20).get(s).f32Mul().f32Add().set(bdy);
    f.get(bdz).get(dp).f32Load(24).get(s).f32Mul().f32Add().set(bdz);
    f.get(bdw).get(dp).f32Load(28).get(s).f32Mul().f32Add().set(bdw);
  };

  f.i32Const(0).set(v);
  f.get(0).set(vp);
  f.get(2).set(op);
  f.get(5).set(mp);

  f.block().loop();
  f.get(v).get(3).i32GeS().brIf(1);

  f.get(vp).f32Load(0).set(rx);
  f.get(vp).f32Load(4).set(ry);
  f.get(vp).f32Load(8).set(rz);

  f.get(1).get(vp).u8Load(12).i32Const(5).i32Shl().i32Add().set(dp);
  f.get(dp).f32Load(0).set(r0x);
  f.get(dp).f32Load(4).set(r0y);
  f.get(dp).f32Load(8).set(r0z);
  f.get(dp).f32Load(12).set(r0w);

  f.get(vp).f32Load(20).tee(bw).f32Const(0.0001).f32Gt().if_();
    f.get(vp).f32Load(16).set(s);
    f.get(r0x).get(s).f32Mul().set(brx);
    f.get(r0y).get(s).f32Mul().set(bry);
    f.get(r0z).get(s).f32Mul().set(brz);
    f.get(r0w).get(s).f32Mul().set(brw);
    f.get(dp).f32Load(16).get(s).f32Mul().set(bdx);
    f.get(dp).f32Load(20).get(s).f32Mul().set(bdy);
    f.get(dp).f32Load(24).get(s).f32Mul().set(bdz);
    f.get(dp).f32Load(28).get(s).f32Mul().set(bdw);
    emitAccumBone(13);
    f.get(vp).f32Load(24).tee(bw).f32Const(0.0001).f32Gt().if_();
      emitAccumBone(14);
      f.get(vp).f32Load(28).tee(bw).f32Const(0.0001).f32Gt().if_();
        emitAccumBone(15);
      f.end();
    f.end();
    f.get(brx).get(brx).f32Mul()
      .get(bry).get(bry).f32Mul().f32Add()
      .get(brz).get(brz).f32Mul().f32Add()
      .get(brw).get(brw).f32Mul().f32Add()
      .f32Sqrt().set(rLen);
    f.get(rLen).f32Const(0).f32Gt().if_();
      f.f32Const(1.0).get(rLen).f32Div().set(inv);
      f.get(brx).get(inv).f32Mul().set(brx);
      f.get(bry).get(inv).f32Mul().set(bry);
      f.get(brz).get(inv).f32Mul().set(brz);
      f.get(brw).get(inv).f32Mul().set(brw);
      f.get(bdx).get(inv).f32Mul().set(bdx);
      f.get(bdy).get(inv).f32Mul().set(bdy);
      f.get(bdz).get(inv).f32Mul().set(bdz);
      f.get(bdw).get(inv).f32Mul().set(bdw);
    f.end();
  f.else_();
    f.get(r0x).set(brx);
    f.get(r0y).set(bry);
    f.get(r0z).set(brz);
    f.get(r0w).set(brw);
    f.get(dp).f32Load(16).set(bdx);
    f.get(dp).f32Load(20).set(bdy);
    f.get(dp).f32Load(24).set(bdz);
    f.get(dp).f32Load(28).set(bdw);
  f.end();

  // tx = 2 * (-bdw*brx + bdx*brw - bdy*brz + bdz*bry)
  f.f32Const(2.0)
    .get(bdw).f32Neg().get(brx).f32Mul()
    .get(bdx).get(brw).f32Mul().f32Add()
    .get(bdy).get(brz).f32Mul().f32Sub()
    .get(bdz).get(bry).f32Mul().f32Add()
    .f32Mul().set(tx);
  // ty = 2 * (-bdw*bry + bdx*brz + bdy*brw - bdz*brx)
  f.f32Const(2.0)
    .get(bdw).f32Neg().get(bry).f32Mul()
    .get(bdx).get(brz).f32Mul().f32Add()
    .get(bdy).get(brw).f32Mul().f32Add()
    .get(bdz).get(brx).f32Mul().f32Sub()
    .f32Mul().set(ty);
  // tz = 2 * (-bdw*brz - bdx*bry + bdy*brx + bdz*brw)
  f.f32Const(2.0)
    .get(bdw).f32Neg().get(brz).f32Mul()
    .get(bdx).get(bry).f32Mul().f32Sub()
    .get(bdy).get(brx).f32Mul().f32Add()
    .get(bdz).get(brw).f32Mul().f32Add()
    .f32Mul().set(tz);

  f.get(bry).get(rz).f32Mul().get(brz).get(ry).f32Mul().f32Sub().get(brw).get(rx).f32Mul().f32Add().set(ux);
  f.get(brz).get(rx).f32Mul().get(brx).get(rz).f32Mul().f32Sub().get(brw).get(ry).f32Mul().f32Add().set(uy);
  f.get(brx).get(ry).f32Mul().get(bry).get(rx).f32Mul().f32Sub().get(brw).get(rz).f32Mul().f32Add().set(uz);

  f.get(rx).f32Const(2.0).get(bry).get(uz).f32Mul().get(brz).get(uy).f32Mul().f32Sub().f32Mul().f32Add().get(tx).f32Add().set(wx);
  f.get(ry).f32Const(2.0).get(brz).get(ux).f32Mul().get(brx).get(uz).f32Mul().f32Sub().f32Mul().f32Add().get(ty).f32Add().set(wy);
  f.get(rz).f32Const(2.0).get(brx).get(uy).f32Mul().get(bry).get(ux).f32Mul().f32Sub().f32Mul().f32Add().get(tz).f32Add().set(wz);

  f.get(4).if_();
    f.get(mp).i32Load(12).set(mi);
    f.get(mi).i32Const(0).i32GeS().get(mi).get(7).i32LtS().i32And().if_();
      f.get(mp).f32Load(16).set(mw);
      f.get(6).get(mi).i32Const(4).i32Shl().i32Add().set(ms);
      f.get(ms).f32Load(0).get(mw).f32Mul().set(bulge);
      f.get(bulge).f32Const(1e-6).f32Gt().get(bulge).f32Const(-1e-6).f32Lt().i32Or().if_();
        f.get(mp).f32Load(0).set(nx);
        f.get(mp).f32Load(4).set(ny);
        f.get(mp).f32Load(8).set(nz);
        f.get(bry).get(nz).f32Mul().get(brz).get(ny).f32Mul().f32Sub().get(brw).get(nx).f32Mul().f32Add().set(ux);
        f.get(brz).get(nx).f32Mul().get(brx).get(nz).f32Mul().f32Sub().get(brw).get(ny).f32Mul().f32Add().set(uy);
        f.get(brx).get(ny).f32Mul().get(bry).get(nx).f32Mul().f32Sub().get(brw).get(nz).f32Mul().f32Add().set(uz);
        f.get(wx).get(nx).f32Const(2.0).get(bry).get(uz).f32Mul().get(brz).get(uy).f32Mul().f32Sub().f32Mul().f32Add().get(bulge).f32Mul().f32Add().set(wx);
        f.get(wy).get(ny).f32Const(2.0).get(brz).get(ux).f32Mul().get(brx).get(uz).f32Mul().f32Sub().f32Mul().f32Add().get(bulge).f32Mul().f32Add().set(wy);
        f.get(wz).get(nz).f32Const(2.0).get(brx).get(uy).f32Mul().get(bry).get(ux).f32Mul().f32Sub().f32Mul().f32Add().get(bulge).f32Mul().f32Add().set(wz);
      f.end();
      f.get(mw).f32Const(0.14).f32Mul().set(s);
      f.get(wx).get(ms).f32Load(4).get(s).f32Mul().f32Add().set(wx);
      f.get(wy).get(ms).f32Load(8).get(s).f32Mul().f32Add().set(wy);
      f.get(wz).get(ms).f32Load(12).get(s).f32Mul().f32Add().set(wz);
    f.end();
    f.get(mp).i32Const(20).i32Add().set(mp);
  f.end();

  f.get(op).get(wx).f32Store(0);
  f.get(op).get(wy).f32Store(4);
  f.get(op).get(wz).f32Store(8);

  f.get(v).i32Const(1).i32Add().set(v);
  f.get(vp).i32Const(32).i32Add().set(vp);
  f.get(op).i32Const(12).i32Add().set(op);
  f.br(0);
  f.end().end();
  return f;
}

/**
 * Adds pre-scaled K-voxel viscoelastic fat displacements directly into `posPtr`.
 * Each binding slot is 8 bytes: [voxByteOff:i32 (vi * 12, or -1 terminator), scaledWeight:f32].
 */
export function buildAddFatDisp(): WasmFn {
  // Params: 0:posPtr, 1:voxBindPtr, 2:voxDispPtr, 3:vCount, 4:kVox
  const f = new WasmFn('addFatDisp', [I32, I32, I32, I32, I32], []);
  const v = f.i32(), pp = f.i32(), bp = f.i32(), sp = f.i32(), k = f.i32(), stride = f.i32();
  const vOff = f.i32(), dp = f.i32();
  const w = f.f32(), jx = f.f32(), jy = f.f32(), jz = f.f32();

  f.i32Const(0).set(v);
  f.get(0).set(pp);
  f.get(1).set(bp);
  f.get(4).i32Const(3).i32Shl().set(stride);

  f.block().loop();
  f.get(v).get(3).i32GeS().brIf(1);

  f.get(bp).i32Load(0).set(vOff);
  f.get(vOff).i32Const(0).i32GeS().if_();
    f.get(2).get(vOff).i32Add().set(dp);
    f.get(bp).f32Load(4).set(w);
    f.get(dp).f32Load(0).get(w).f32Mul().set(jx);
    f.get(dp).f32Load(4).get(w).f32Mul().set(jy);
    f.get(dp).f32Load(8).get(w).f32Mul().set(jz);

    f.i32Const(1).set(k);
    f.get(bp).i32Const(8).i32Add().set(sp);
    f.block().loop();
      f.get(k).get(4).i32GeS().brIf(1);
      f.get(sp).i32Load(0).set(vOff);
      f.get(vOff).i32Const(0).i32LtS().brIf(1);
      f.get(2).get(vOff).i32Add().set(dp);
      f.get(sp).f32Load(4).set(w);
      f.get(jx).get(dp).f32Load(0).get(w).f32Mul().f32Add().set(jx);
      f.get(jy).get(dp).f32Load(4).get(w).f32Mul().f32Add().set(jy);
      f.get(jz).get(dp).f32Load(8).get(w).f32Mul().f32Add().set(jz);
      f.get(k).i32Const(1).i32Add().set(k);
      f.get(sp).i32Const(8).i32Add().set(sp);
      f.br(0);
    f.end().end();

    f.f32AddStore(pp, 0, () => f.get(jx));
    f.f32AddStore(pp, 4, () => f.get(jy));
    f.f32AddStore(pp, 8, () => f.get(jz));
  f.end();

  f.get(v).i32Const(1).i32Add().set(v);
  f.get(pp).i32Const(12).i32Add().set(pp);
  f.get(bp).get(stride).i32Add().set(bp);
  f.br(0);
  f.end().end();
  return f;
}

/**
 * Exact WebAssembly f32 port of Step 1 of applySurfaceCreaseAndSelfCollision:
 * fold-edge compression ratio scan, shoulder-proximity gain calculation, and multi-pass
 * active-triangle Laplacian anti-pinch relaxation over the cached fold subgraph.
 *
 * `paramsPtr` f32 layout (40 bytes):
 *   [0:hasCtx, 4:shLx, 8:shLy, 12:shLz, 16:shRx, 20:shRy, 24:shRz,
 *    28:baseRelaxGain, 32:foldGainScale, 36:compRatioSqThresh]
 */
export function buildCreaseRelax(): WasmFn {
  // Params:
  //  0:posPtr, 1:foldVertsPtr, 2:foldFlagsPtr, 3:fvLen,
  //  4:foldEdgesPtr (12B: aIdx, bIdx, invRestSq), 5:feLen,
  //  6:foldTrisPtr (12B: aIdx, bIdx, cIdx), 7:ftLen,
  //  8:minRatioPtr, 9:gainPtr, 10:accumPtr, 11:nCntPtr,
  //  12:activeTrisPtr, 13:paramsPtr, 14:maxMultiPasses
  const f = new WasmFn(
    'creaseRelax',
    [I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32],
    [],
  );
  const i = f.i32(), v = f.i32(), fl = f.i32(), ptr = f.i32(), endPtr = f.i32();
  const a = f.i32(), b = f.i32(), c = f.i32();
  const pa = f.i32(), pb = f.i32(), pc = f.i32();
  const aa = f.i32(), ab = f.i32(), ac = f.i32();
  const activeCount = f.i32(), nextCount = f.i32(), pass = f.i32(), relaxPasses = f.i32();
  const cnt = f.i32(), hasCtx = f.i32(), tOff = f.i32();

  const baseGain = f.f32(), multiThresh = f.f32(), foldScale = f.f32(), compSqThresh = f.f32();
  const shLx = f.f32(), shLy = f.f32(), shLz = f.f32();
  const shRx = f.f32(), shRy = f.f32(), shRz = f.f32();
  const dx = f.f32(), dy = f.f32(), dz = f.f32(), ratioSq = f.f32(), mr = f.f32();
  const maxGain = f.f32(), localGain = f.f32(), comp = f.f32(), dL = f.f32(), dR = f.f32(), dSh = f.f32(), prox = f.f32();
  const thresh = f.f32(), inv = f.f32();
  const ax = f.f32(), ay = f.f32(), az = f.f32();
  const bx = f.f32(), by = f.f32(), bz = f.f32();
  const cx = f.f32(), cy = f.f32(), cz = f.f32();

  f.get(13).f32Load(0).f32Const(0.5).f32Gt().set(hasCtx);
  f.get(13).f32Load(4).set(shLx);
  f.get(13).f32Load(8).set(shLy);
  f.get(13).f32Load(12).set(shLz);
  f.get(13).f32Load(16).set(shRx);
  f.get(13).f32Load(20).set(shRy);
  f.get(13).f32Load(24).set(shRz);
  f.get(13).f32Load(28).set(baseGain);
  f.get(baseGain).f32Const(0.02).f32Add().set(multiThresh);
  f.get(13).f32Load(32).set(foldScale);
  f.get(13).f32Load(36).set(compSqThresh);

  // 1. minRatioSq[foldVerts[i]] = 1.0
  f.i32Const(0).set(i);
  f.block().loop();
    f.get(i).get(3).i32GeS().brIf(1);
    f.get(1).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(v);
    f.get(8).get(v).i32Const(2).i32Shl().i32Add().f32Const(1.0).f32Store(0);
    f.get(i).i32Const(1).i32Add().set(i);
    f.br(0);
  f.end().end();

  // 2. Fold-edge compression ratio scan
  f.get(4).set(ptr);
  f.get(4).get(5).i32Const(12).i32Mul().i32Add().set(endPtr);
  f.block().loop();
    f.get(ptr).get(endPtr).i32GeS().brIf(1);
    f.get(ptr).i32Load(0).set(a);
    f.get(ptr).i32Load(4).set(b);
    f.get(0).get(a).i32Const(12).i32Mul().i32Add().set(pa);
    f.get(0).get(b).i32Const(12).i32Mul().i32Add().set(pb);
    f.get(pb).f32Load(0).get(pa).f32Load(0).f32Sub().set(dx);
    f.get(pb).f32Load(4).get(pa).f32Load(4).f32Sub().set(dy);
    f.get(pb).f32Load(8).get(pa).f32Load(8).f32Sub().set(dz);
    f.get(dx).get(dx).f32Mul()
      .get(dy).get(dy).f32Mul().f32Add()
      .get(dz).get(dz).f32Mul().f32Add()
      .get(ptr).f32Load(8).f32Mul().set(ratioSq);

    f.get(8).get(a).i32Const(2).i32Shl().i32Add().set(aa);
    f.get(ratioSq).get(aa).f32Load(0).f32Lt().if_();
      f.get(aa).get(ratioSq).f32Store(0);
    f.end();
    f.get(8).get(b).i32Const(2).i32Shl().i32Add().set(ab);
    f.get(ratioSq).get(ab).f32Load(0).f32Lt().if_();
      f.get(ab).get(ratioSq).f32Store(0);
    f.end();

    f.get(ptr).i32Const(12).i32Add().set(ptr);
    f.br(0);
  f.end().end();

  // 3. Per-vertex crease gain
  f.f32Const(0.0).set(maxGain);
  f.i32Const(0).set(i);
  f.block().loop();
    f.get(i).get(3).i32GeS().brIf(1);
    f.get(1).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(v);
    f.get(2).get(i).i32Add().u8Load(0).set(fl);
    f.get(baseGain).f32Const(0.0).get(fl).i32Const(1).i32And().select().set(localGain);

    f.get(hasCtx).get(fl).i32Const(1).i32ShrU().i32And().if_();
      f.get(8).get(v).i32Const(2).i32Shl().i32Add().f32Load(0).set(mr);
      f.get(mr).get(compSqThresh).f32Lt().if_();
        f.f32Const(0.68).get(mr).f32Sqrt().f32Sub().f32Const(1.0 / 0.32).f32Mul()
          .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(comp);
        f.get(comp).f32Const(0.01).f32Gt().if_();
          f.get(0).get(v).i32Const(12).i32Mul().i32Add().set(pa);
          f.get(pa).f32Load(0).set(ax);
          f.get(pa).f32Load(4).set(ay);
          f.get(pa).f32Load(8).set(az);
          f.get(ax).get(shLx).f32Sub().set(dx);
          f.get(ay).get(shLy).f32Sub().set(dy);
          f.get(az).get(shLz).f32Sub().set(dz);
          f.get(dx).get(dx).f32Mul().get(dy).get(dy).f32Mul().f32Add().get(dz).get(dz).f32Mul().f32Add().set(dL);
          f.get(ax).get(shRx).f32Sub().set(dx);
          f.get(ay).get(shRy).f32Sub().set(dy);
          f.get(az).get(shRz).f32Sub().set(dz);
          f.get(dx).get(dx).f32Mul().get(dy).get(dy).f32Mul().f32Add().get(dz).get(dz).f32Mul().f32Add().set(dR);
          f.get(dL).get(dR).f32Min().set(dSh);
          f.get(dSh).f32Const(0.0625).f32Lt().if_();
            f.f32Const(0.25).get(dSh).f32Sqrt().f32Sub().f32Const(1.0 / 0.09).f32Mul()
              .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(prox);
            f.get(localGain).get(foldScale).get(comp).f32Mul().get(prox).f32Mul().f32Max().set(localGain);
          f.end();
        f.end();
      f.end();
    f.end();

    f.get(9).get(v).i32Const(2).i32Shl().i32Add().get(localGain).f32Store(0);
    f.get(maxGain).get(localGain).f32Max().set(maxGain);
    f.get(i).i32Const(1).i32Add().set(i);
    f.br(0);
  f.end().end();

  // 4. Collect initial active fold triangle byte pointers
  f.i32Const(0).set(activeCount);
  f.get(6).set(ptr);
  f.get(6).get(7).i32Const(12).i32Mul().i32Add().set(endPtr);
  f.block().loop();
    f.get(ptr).get(endPtr).i32GeS().brIf(1);
    f.get(9).get(ptr).i32Load(0).i32Const(2).i32Shl().i32Add().f32Load(0).f32Const(0.005).f32Gt()
      .get(9).get(ptr).i32Load(4).i32Const(2).i32Shl().i32Add().f32Load(0).f32Const(0.005).f32Gt().i32Or()
      .get(9).get(ptr).i32Load(8).i32Const(2).i32Shl().i32Add().f32Load(0).f32Const(0.005).f32Gt().i32Or()
      .if_();
      f.get(12).get(activeCount).i32Const(2).i32Shl().i32Add().get(ptr).i32Store(0);
      f.get(activeCount).i32Const(1).i32Add().set(activeCount);
    f.end();
    f.get(ptr).i32Const(12).i32Add().set(ptr);
    f.br(0);
  f.end().end();

  // 5. Multi-pass relaxation
  f.get(14).i32Const(1).get(maxGain).get(multiThresh).f32Gt().select().set(relaxPasses);
  f.i32Const(0).set(pass);
  f.block().loop();
    f.get(pass).get(relaxPasses).i32GeS().brIf(1);
    f.get(activeCount).i32Eqz().brIf(1);

    f.get(pass).i32Const(1).i32Eq().if_();
      f.i32Const(0).set(nextCount);
      f.i32Const(0).set(i);
      f.block().loop();
        f.get(i).get(activeCount).i32GeS().brIf(1);
        f.get(12).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(tOff);
        f.get(9).get(tOff).i32Load(0).i32Const(2).i32Shl().i32Add().f32Load(0).get(multiThresh).f32Gt()
          .get(9).get(tOff).i32Load(4).i32Const(2).i32Shl().i32Add().f32Load(0).get(multiThresh).f32Gt().i32Or()
          .get(9).get(tOff).i32Load(8).i32Const(2).i32Shl().i32Add().f32Load(0).get(multiThresh).f32Gt().i32Or()
          .if_();
          f.get(12).get(nextCount).i32Const(2).i32Shl().i32Add().get(tOff).i32Store(0);
          f.get(nextCount).i32Const(1).i32Add().set(nextCount);
        f.end();
        f.get(i).i32Const(1).i32Add().set(i);
        f.br(0);
      f.end().end();
      f.get(nextCount).set(activeCount);
      f.get(activeCount).i32Eqz().brIf(2);
    f.end();

    // Zero accum & nCnt for foldVerts
    f.i32Const(0).set(i);
    f.block().loop();
      f.get(i).get(3).i32GeS().brIf(1);
      f.get(1).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(v);
      f.get(10).get(v).i32Const(12).i32Mul().i32Add().set(aa);
      f.get(aa).f32Const(0.0).f32Store(0);
      f.get(aa).f32Const(0.0).f32Store(4);
      f.get(aa).f32Const(0.0).f32Store(8);
      f.get(11).get(v).i32Const(2).i32Shl().i32Add().i32Const(0).i32Store(0);
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
    f.end().end();

    f.get(multiThresh).f32Const(0.005).get(pass).i32Const(0).i32GtS().select().set(thresh);

    // Accumulate neighbor positions over active triangles
    f.i32Const(0).set(i);
    f.block().loop();
      f.get(i).get(activeCount).i32GeS().brIf(1);
      f.get(12).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(tOff);
      f.get(tOff).i32Load(0).set(a);
      f.get(tOff).i32Load(4).set(b);
      f.get(tOff).i32Load(8).set(c);
      f.get(0).get(a).i32Const(12).i32Mul().i32Add().set(pa);
      f.get(0).get(b).i32Const(12).i32Mul().i32Add().set(pb);
      f.get(0).get(c).i32Const(12).i32Mul().i32Add().set(pc);
      f.get(pa).f32Load(0).set(ax); f.get(pa).f32Load(4).set(ay); f.get(pa).f32Load(8).set(az);
      f.get(pb).f32Load(0).set(bx); f.get(pb).f32Load(4).set(by); f.get(pb).f32Load(8).set(bz);
      f.get(pc).f32Load(0).set(cx); f.get(pc).f32Load(4).set(cy); f.get(pc).f32Load(8).set(cz);

      const emitCorner = (
        vi: number,
        accTmp: number,
        x1: number, y1: number, z1: number,
        x2: number, y2: number, z2: number,
      ) => {
        f.get(9).get(vi).i32Const(2).i32Shl().i32Add().f32Load(0).get(thresh).f32Gt().if_();
          f.get(10).get(vi).i32Const(12).i32Mul().i32Add().set(accTmp);
          f.f32AddStore(accTmp, 0, () => f.get(x1).get(x2).f32Add());
          f.f32AddStore(accTmp, 4, () => f.get(y1).get(y2).f32Add());
          f.f32AddStore(accTmp, 8, () => f.get(z1).get(z2).f32Add());
          f.get(11).get(vi).i32Const(2).i32Shl().i32Add().set(accTmp);
          f.get(accTmp).get(accTmp).i32Load(0).i32Const(2).i32Add().i32Store(0);
        f.end();
      };
      emitCorner(a, aa, bx, by, bz, cx, cy, cz);
      emitCorner(b, ab, ax, ay, az, cx, cy, cz);
      emitCorner(c, ac, ax, ay, az, bx, by, bz);

      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
    f.end().end();

    // Apply vertex smoothing step
    f.i32Const(0).set(i);
    f.block().loop();
      f.get(i).get(3).i32GeS().brIf(1);
      f.block();
        f.get(1).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(v);
        f.get(9).get(v).i32Const(2).i32Shl().i32Add().f32Load(0).set(localGain);
        f.get(localGain).get(thresh).f32Le().brIf(0);
        f.get(11).get(v).i32Const(2).i32Shl().i32Add().i32Load(0).set(cnt);
        f.get(cnt).i32Eqz().brIf(0);
        f.get(pass).i32Const(0).i32GtS().if_();
          f.get(localGain).get(baseGain).f32Const(0.45).f32Mul().f32Sub().f32Const(0.72).f32Mul().set(localGain);
          f.get(localGain).f32Const(0.005).f32Le().brIf(1);
        f.end();
        f.get(0).get(v).i32Const(12).i32Mul().i32Add().set(pa);
        f.get(10).get(v).i32Const(12).i32Mul().i32Add().set(aa);
        f.f32Const(1.0).get(cnt).f32ConvertI32S().f32Div().set(inv);
        f.f32AddStore(pa, 0, () => f.get(aa).f32Load(0).get(inv).f32Mul().get(pa).f32Load(0).f32Sub().get(localGain).f32Mul());
        f.f32AddStore(pa, 4, () => f.get(aa).f32Load(4).get(inv).f32Mul().get(pa).f32Load(4).f32Sub().get(localGain).f32Mul());
        f.f32AddStore(pa, 8, () => f.get(aa).f32Load(8).get(inv).f32Mul().get(pa).f32Load(8).f32Sub().get(localGain).f32Mul());
      f.end();
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
    f.end().end();

    f.get(pass).i32Const(1).i32Add().set(pass);
    f.br(0);
  f.end().end();

  // Clear fold vertex gains
  f.i32Const(0).set(i);
  f.block().loop();
    f.get(i).get(3).i32GeS().brIf(1);
    f.get(1).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(v);
    f.get(9).get(v).i32Const(2).i32Shl().i32Add().f32Const(0.0).f32Store(0);
    f.get(i).i32Const(1).i32Add().set(i);
    f.br(0);
  f.end().end();

  return f;
}
