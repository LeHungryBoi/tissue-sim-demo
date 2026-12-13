/*
 * Purpose: WebAssembly v128 SIMD + f32 bytecode builders for surface mesh deformation hot paths:
 *          4-wide AoSoA-4 DQS (+ optional fascia muscle bulge/lag), v128 K-voxel fat blend, and
 *          v128 joint-crease relax over 16-byte-strided position buffers.
 * Inputs: Compiled into the shared module in simWasmKernels.ts against a single linear memory arena.
 * Outputs: WasmFn builders (evalDqsBlend, addFatDisp, creaseRelax).
 * To change low-level opcodes edit wasmEmit.ts; to change XPBD/stretch kernels edit simWasmKernels.ts.
 */
import { F32, I32, WasmFn } from './wasmEmit';

function emitTranspose4x4(
  f: WasmFn,
  r0: number, r1: number, r2: number, r3: number,
  ox: number, oy: number, oz: number, ow: number,
  t0: number, t1: number,
): void {
  f.get(r0).get(r1).f32x4Shuffle(0, 4, 1, 5).set(t0);
  f.get(r2).get(r3).f32x4Shuffle(0, 4, 1, 5).set(t1);
  f.get(t0).get(t1).f32x4Shuffle(0, 1, 4, 5).set(ox);
  f.get(t0).get(t1).f32x4Shuffle(2, 3, 6, 7).set(oy);
  f.get(r0).get(r1).f32x4Shuffle(2, 6, 3, 7).set(t0);
  f.get(r2).get(r3).f32x4Shuffle(2, 6, 3, 7).set(t1);
  f.get(t0).get(t1).f32x4Shuffle(0, 1, 4, 5).set(oz);
  f.get(t0).get(t1).f32x4Shuffle(2, 3, 6, 7).set(ow);
}

/**
 * 4-wide AoSoA-4 Dual-Quaternion Skinning over 176-byte 4-vertex blocks (`dqsVertsPtr`):
 *   +0:rx[4] +16:ry[4] +32:rz[4]
 *   +48:b0Off[4] +64:b1Off[4] +80:b2Off[4] +96:b3Off[4]  (pre-scaled byte offsets = bone * 32)
 *   +112:bw0[4] +128:bw1[4] +144:bw2[4] +160:bw3[4]
 * Outputs 16-byte-strided positions `[x,y,z,0]` into `outPosPtr` (padded to 4 vertices).
 * When `hasMuscle != 0`, applies rotated rest-normal contraction bulge/poke and belly lag from
 * 80-byte AoSoA-4 blocks (`+0:nx[4] +16:ny[4] +32:nz[4] +48:mOff[4] (*16 or -1) +64:mw[4]`).
 */
export function buildEvalDqsBlend(): WasmFn {
  // Params: 0:dqsVertsPtr, 1:dqPtr, 2:outPosPtr, 3:vCount, 4:hasMuscle, 5:musVertsPtr, 6:musStatePtr, 7:musCount
  const f = new WasmFn('evalDqsBlend', [I32, I32, I32, I32, I32, I32, I32, I32], []);
  const vp = f.i32(), vpEnd = f.i32(), op = f.i32(), mp = f.i32();
  const dp = f.i32(), mLim = f.i32(), mo = f.i32();

  const vZero = f.v128(), vTwo = f.v128(), vTiny = f.v128(), vBwEps = f.v128();
  const vLagW = f.v128(), vBulgeEps = f.v128();

  const vr0 = f.v128(), vr1 = f.v128(), vr2 = f.v128(), vr3 = f.v128();
  const vd0 = f.v128(), vd1 = f.v128(), vd2 = f.v128(), vd3 = f.v128();
  const vt0 = f.v128(), vt1 = f.v128();

  const r0x = f.v128(), r0y = f.v128(), r0z = f.v128(), r0w = f.v128();
  const d0x = f.v128(), d0y = f.v128(), d0z = f.v128(), d0w = f.v128();
  const brx = f.v128(), bry = f.v128(), brz = f.v128(), brw = f.v128();
  const bdx = f.v128(), bdy = f.v128(), bdz = f.v128(), bdw = f.v128();

  const qx = f.v128(), qy = f.v128(), qz = f.v128(), qw = f.v128();
  const dx = f.v128(), dy = f.v128(), dz = f.v128(), dw = f.v128();
  const vBw = f.v128(), vS = f.v128(), vMask = f.v128(), vLen = f.v128(), vInv = f.v128();

  const vrx = f.v128(), vry = f.v128(), vrz = f.v128();
  const vux = f.v128(), vuy = f.v128(), vuz = f.v128();
  const vwx = f.v128(), vwy = f.v128(), vwz = f.v128();
  const vnx = f.v128(), vny = f.v128(), vnz = f.v128();
  const vmw = f.v128(), vBulge = f.v128(), vLw = f.v128();

  const emitGatherDq = (offBase: number) => {
    const loadLane = (laneOff: number, rDst: number, dDst: number) => {
      f.get(1).get(vp).i32Load(laneOff).i32Add().tee(dp).v128Load(0).set(rDst);
      f.get(dp).v128Load(16).set(dDst);
    };
    loadLane(offBase, vr0, vd0);
    loadLane(offBase + 4, vr1, vd1);
    loadLane(offBase + 8, vr2, vd2);
    loadLane(offBase + 12, vr3, vd3);
  };

  const emitAccumBone = (boneOffByte: number, bwByte: number) => {
    emitGatherDq(boneOffByte);
    emitTranspose4x4(f, vr0, vr1, vr2, vr3, qx, qy, qz, qw, vt0, vt1);
    emitTranspose4x4(f, vd0, vd1, vd2, vd3, dx, dy, dz, dw, vt0, vt1);

    f.get(vp).v128Load(bwByte).set(vBw);
    f.get(vBw).get(vBw).get(vBwEps).f32x4Gt().v128And().set(vBw);

    // dot = r0 . q; s = dot < 0 ? -bw : bw
    f.get(r0x).get(qx).f32x4Mul()
      .get(r0y).get(qy).f32x4Mul().f32x4Add()
      .get(r0z).get(qz).f32x4Mul().f32x4Add()
      .get(r0w).get(qw).f32x4Mul().f32x4Add()
      .get(vZero).f32x4Lt().set(vMask);
    f.get(vBw).f32x4Neg().get(vBw).get(vMask).v128Bitselect().set(vS);

    f.get(brx).get(qx).get(vS).f32x4Mul().f32x4Add().set(brx);
    f.get(bry).get(qy).get(vS).f32x4Mul().f32x4Add().set(bry);
    f.get(brz).get(qz).get(vS).f32x4Mul().f32x4Add().set(brz);
    f.get(brw).get(qw).get(vS).f32x4Mul().f32x4Add().set(brw);
    f.get(bdx).get(dx).get(vS).f32x4Mul().f32x4Add().set(bdx);
    f.get(bdy).get(dy).get(vS).f32x4Mul().f32x4Add().set(bdy);
    f.get(bdz).get(dz).get(vS).f32x4Mul().f32x4Add().set(bdz);
    f.get(bdw).get(dw).get(vS).f32x4Mul().f32x4Add().set(bdw);
  };

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(2, 2, 2, 2).set(vTwo);
  f.v128Const(1e-20, 1e-20, 1e-20, 1e-20).set(vTiny);
  f.v128Const(0.0001, 0.0001, 0.0001, 0.0001).set(vBwEps);
  f.v128Const(0.14, 0.14, 0.14, 0.14).set(vLagW);
  f.v128Const(1e-6, 1e-6, 1e-6, 1e-6).set(vBulgeEps);

  f.get(0).set(vp);
  // blocks = (vCount + 3) >> 2; vpEnd = dqsVertsPtr + blocks * 176
  f.get(0).get(3).i32Const(3).i32Add().i32Const(2).i32ShrU().i32Const(176).i32Mul().i32Add().set(vpEnd);
  f.get(2).set(op);
  f.get(5).set(mp);
  f.get(7).i32Const(4).i32Shl().set(mLim);

  f.block().loop();
    f.get(vp).get(vpEnd).i32GeS().brIf(1);

    // Fast rigid check first: are all 4 lanes bw1 <= 0.0001?
    f.get(vp).v128Load(128).set(vBw);
    f.get(vBw).get(vBwEps).f32x4Gt().v128AnyTrue().if_();
      // Weighted path: gather bone 0 and blend up to 4 bones
      emitGatherDq(48);
      emitTranspose4x4(f, vr0, vr1, vr2, vr3, r0x, r0y, r0z, r0w, vt0, vt1);
      emitTranspose4x4(f, vd0, vd1, vd2, vd3, d0x, d0y, d0z, d0w, vt0, vt1);

      f.get(vp).v128Load(112).set(vS);
      f.get(r0x).get(vS).f32x4Mul().set(brx);
      f.get(r0y).get(vS).f32x4Mul().set(bry);
      f.get(r0z).get(vS).f32x4Mul().set(brz);
      f.get(r0w).get(vS).f32x4Mul().set(brw);
      f.get(d0x).get(vS).f32x4Mul().set(bdx);
      f.get(d0y).get(vS).f32x4Mul().set(bdy);
      f.get(d0z).get(vS).f32x4Mul().set(bdz);
      f.get(d0w).get(vS).f32x4Mul().set(bdw);

      emitAccumBone(64, 128);

      f.get(vp).v128Load(144).get(vBwEps).f32x4Gt().v128AnyTrue().if_();
        emitAccumBone(80, 144);
        f.get(vp).v128Load(160).get(vBwEps).f32x4Gt().v128AnyTrue().if_();
          emitAccumBone(96, 160);
        f.end();
      f.end();

      // Normalize (br, bd)
      f.get(brx).get(brx).f32x4Mul()
        .get(bry).get(bry).f32x4Mul().f32x4Add()
        .get(brz).get(brz).f32x4Mul().f32x4Add()
        .get(brw).get(brw).f32x4Mul().f32x4Add()
        .f32x4Sqrt().set(vLen);
      f.get(vLen).get(vZero).f32x4Gt().set(vMask);
      f.v128Const(1, 1, 1, 1).get(vLen).get(vTiny).f32x4Max().f32x4Div()
        .v128Const(1, 1, 1, 1).get(vMask).v128Bitselect().set(vInv);
      f.get(brx).get(vInv).f32x4Mul().set(brx);
      f.get(bry).get(vInv).f32x4Mul().set(bry);
      f.get(brz).get(vInv).f32x4Mul().set(brz);
      f.get(brw).get(vInv).f32x4Mul().set(brw);
      f.get(bdx).get(vInv).f32x4Mul().set(bdx);
      f.get(bdy).get(vInv).f32x4Mul().set(bdy);
      f.get(bdz).get(vInv).f32x4Mul().set(bdz);
      f.get(bdw).get(vInv).f32x4Mul().set(bdw);
    f.else_();
      // Rigid block: check if all 4 vertices share the exact same bone 0
      f.get(vp).v128Load(48).get(vp).v128Load32Splat(48).v128Xor().v128AnyTrue().i32Eqz().if_();
        f.get(1).get(vp).i32Load(48).i32Add().tee(dp).v128Load(0).set(vr0);
        f.get(dp).v128Load(16).set(vd0);
        f.get(vr0).get(vr0).f32x4Shuffle(0, 0, 0, 0).set(brx);
        f.get(vr0).get(vr0).f32x4Shuffle(1, 1, 1, 1).set(bry);
        f.get(vr0).get(vr0).f32x4Shuffle(2, 2, 2, 2).set(brz);
        f.get(vr0).get(vr0).f32x4Shuffle(3, 3, 3, 3).set(brw);
        f.get(vd0).get(vd0).f32x4Shuffle(0, 0, 0, 0).set(bdx);
        f.get(vd0).get(vd0).f32x4Shuffle(1, 1, 1, 1).set(bdy);
        f.get(vd0).get(vd0).f32x4Shuffle(2, 2, 2, 2).set(bdz);
        f.get(vd0).get(vd0).f32x4Shuffle(3, 3, 3, 3).set(bdw);
      f.else_();
        emitGatherDq(48);
        emitTranspose4x4(f, vr0, vr1, vr2, vr3, brx, bry, brz, brw, vt0, vt1);
        emitTranspose4x4(f, vd0, vd1, vd2, vd3, bdx, bdy, bdz, bdw, vt0, vt1);
      f.end();
    f.end();

    // Load restPositions (4 verts)
    f.get(vp).v128Load(0).set(vrx);
    f.get(vp).v128Load(16).set(vry);
    f.get(vp).v128Load(32).set(vrz);

    // Translation t in qx, qy, qz = 2 * (-bdw*br + bd*brw + cross(bd, br)...)
    f.get(vTwo)
      .get(bdw).f32x4Neg().get(brx).f32x4Mul()
      .get(bdx).get(brw).f32x4Mul().f32x4Add()
      .get(bdy).get(brz).f32x4Mul().f32x4Sub()
      .get(bdz).get(bry).f32x4Mul().f32x4Add()
      .f32x4Mul().set(qx);
    f.get(vTwo)
      .get(bdw).f32x4Neg().get(bry).f32x4Mul()
      .get(bdx).get(brz).f32x4Mul().f32x4Add()
      .get(bdy).get(brw).f32x4Mul().f32x4Add()
      .get(bdz).get(brx).f32x4Mul().f32x4Sub()
      .f32x4Mul().set(qy);
    f.get(vTwo)
      .get(bdw).f32x4Neg().get(brz).f32x4Mul()
      .get(bdx).get(bry).f32x4Mul().f32x4Sub()
      .get(bdy).get(brx).f32x4Mul().f32x4Add()
      .get(bdz).get(brw).f32x4Mul().f32x4Add()
      .f32x4Mul().set(qz);

    // u = cross(br, r) + brw * r
    f.get(bry).get(vrz).f32x4Mul().get(brz).get(vry).f32x4Mul().f32x4Sub()
      .get(brw).get(vrx).f32x4Mul().f32x4Add().set(vux);
    f.get(brz).get(vrx).f32x4Mul().get(brx).get(vrz).f32x4Mul().f32x4Sub()
      .get(brw).get(vry).f32x4Mul().f32x4Add().set(vuy);
    f.get(brx).get(vry).f32x4Mul().get(bry).get(vrx).f32x4Mul().f32x4Sub()
      .get(brw).get(vrz).f32x4Mul().f32x4Add().set(vuz);

    // w = r + 2 * cross(br, u) + t
    f.get(vrx).get(vTwo).get(bry).get(vuz).f32x4Mul().get(brz).get(vuy).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add().get(qx).f32x4Add().set(vwx);
    f.get(vry).get(vTwo).get(brz).get(vux).f32x4Mul().get(brx).get(vuz).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add().get(qy).f32x4Add().set(vwy);
    f.get(vrz).get(vTwo).get(brx).get(vuy).f32x4Mul().get(bry).get(vux).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add().get(qz).f32x4Add().set(vwz);

    // Optional fascia muscle bulge + lag
    f.get(4).if_();
      f.get(mp).v128Load(64).set(vmw);
      f.get(vmw).get(vBwEps).f32x4Gt().v128AnyTrue().if_();
        const loadMusLane = (laneOff: number, dst: number) => {
          f.get(mp).i32Load(laneOff).set(mo);
          f.get(mo).i32Const(0).i32GeS().get(mo).get(mLim).i32LtS().i32And().if_();
            f.get(6).get(mo).i32Add().v128Load(0).set(dst);
          f.else_();
            f.get(vZero).set(dst);
          f.end();
        };
        loadMusLane(48, vr0);
        loadMusLane(52, vr1);
        loadMusLane(56, vr2);
        loadMusLane(60, vr3);
        emitTranspose4x4(f, vr0, vr1, vr2, vr3, vBulge, qx, qy, qz, vt0, vt1);

        f.get(vBulge).get(vmw).f32x4Mul().set(vBulge);
        f.get(vBulge).f32x4Abs().get(vBulgeEps).f32x4Gt().set(vMask);
        f.get(vMask).v128AnyTrue().if_();
          f.get(vBulge).get(vMask).v128And().set(vBulge);
          f.get(mp).v128Load(0).set(vnx);
          f.get(mp).v128Load(16).set(vny);
          f.get(mp).v128Load(32).set(vnz);
          f.get(bry).get(vnz).f32x4Mul().get(brz).get(vny).f32x4Mul().f32x4Sub()
            .get(brw).get(vnx).f32x4Mul().f32x4Add().set(vux);
          f.get(brz).get(vnx).f32x4Mul().get(brx).get(vnz).f32x4Mul().f32x4Sub()
            .get(brw).get(vny).f32x4Mul().f32x4Add().set(vuy);
          f.get(brx).get(vny).f32x4Mul().get(bry).get(vnx).f32x4Mul().f32x4Sub()
            .get(brw).get(vnz).f32x4Mul().f32x4Add().set(vuz);
          f.get(vwx).get(vnx).get(vTwo).get(bry).get(vuz).f32x4Mul().get(brz).get(vuy).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add()
            .get(vBulge).f32x4Mul().f32x4Add().set(vwx);
          f.get(vwy).get(vny).get(vTwo).get(brz).get(vux).f32x4Mul().get(brx).get(vuz).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add()
            .get(vBulge).f32x4Mul().f32x4Add().set(vwy);
          f.get(vwz).get(vnz).get(vTwo).get(brx).get(vuy).f32x4Mul().get(bry).get(vux).f32x4Mul().f32x4Sub().f32x4Mul().f32x4Add()
            .get(vBulge).f32x4Mul().f32x4Add().set(vwz);
        f.end();

        f.get(vmw).get(vLagW).f32x4Mul().set(vLw);
        f.get(vwx).get(qx).get(vLw).f32x4Mul().f32x4Add().set(vwx);
        f.get(vwy).get(qy).get(vLw).f32x4Mul().f32x4Add().set(vwy);
        f.get(vwz).get(qz).get(vLw).f32x4Mul().f32x4Add().set(vwz);
      f.end();
      f.get(mp).i32Const(80).i32Add().set(mp);
    f.end();

    // Transpose (vwx, vwy, vwz, 0) -> 4x 16-byte stores
    emitTranspose4x4(f, vwx, vwy, vwz, vZero, vr0, vr1, vr2, vr3, vt0, vt1);
    f.get(op).get(vr0).v128Store(0);
    f.get(op).get(vr1).v128Store(16);
    f.get(op).get(vr2).v128Store(32);
    f.get(op).get(vr3).v128Store(48);

    f.get(vp).i32Const(176).i32Add().set(vp);
    f.get(op).i32Const(64).i32Add().set(op);
    f.br(0);
  f.end().end();
  return f;
}

/**
 * Zeroes 16B `normPtr`, accumulates face cross products in v128 over 16B `posPtr`,
 * normalizes 4 vertices at a time in 4-wide SIMD, and packs BOTH `posPtr` and `normPtr`
 * in-place from 16B to tight 12B.
 */
export function buildComputeNormals(): WasmFn {
  // Params: 0:posPtr(16B->12B), 1:triByteIdxPtr(indices pre-multiplied by 16), 2:normPtr(16B->12B), 3:vCount, 4:triCount
  const f = new WasmFn('computeNormals', [I32, I32, I32, I32, I32], []);
  const p = f.i32(), end = f.i32(), end4 = f.i32(), dstN = f.i32(), dstP = f.i32(), srcP = f.i32();
  const ia = f.i32(), ib = f.i32(), ic = f.i32();
  const na = f.i32(), nb = f.i32(), nc = f.i32();

  const vZero = f.v128(), vOne = f.v128(), vMaskXYZ = f.v128(), vUp = f.v128(), vEps = f.v128();
  const va = f.v128(), e1 = f.v128(), e2 = f.v128(), fn = f.v128();
  const vn = f.v128(), vLenSq = f.v128(), vMask = f.v128(), vNorm = f.v128();
  const n0 = f.v128(), n1 = f.v128(), n2 = f.v128(), n3 = f.v128();
  const nx = f.v128(), ny = f.v128(), nz = f.v128(), nw = f.v128(), vInv = f.v128();
  const t0 = f.v128(), t1 = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1, 1, 1, 1).set(vOne);
  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);
  f.v128Const(0, 1, 0, 0).set(vUp);
  f.v128Const(1e-12, 1e-12, 1e-12, 1e-12).set(vEps);

  // Zero normPtr (vCount * 16 bytes)
  f.get(2).set(p);
  f.get(2).get(3).i32Const(4).i32Shl().i32Add().set(end);
  f.get(end).i32Const(48).i32Sub().set(end4);
  f.block().loop();
    f.get(p).get(end4).i32GtS().brIf(1);
    f.get(p).get(vZero).v128Store(0);
    f.get(p).get(vZero).v128Store(16);
    f.get(p).get(vZero).v128Store(32);
    f.get(p).get(vZero).v128Store(48);
    f.get(p).i32Const(64).i32Add().set(p);
    f.br(0);
  f.end().end();
  f.block().loop();
    f.get(p).get(end).i32GeS().brIf(1);
    f.get(p).get(vZero).v128Store(0);
    f.get(p).i32Const(16).i32Add().set(p);
    f.br(0);
  f.end().end();

  // Accumulate face cross products in v128 (unrolled 2x)
  f.get(1).set(p);
  f.get(1).get(4).i32Const(12).i32Mul().i32Add().set(end);
  f.get(end).i32Const(12).i32Sub().set(end4);
  f.block().loop();
    f.get(p).get(end4).i32GtS().brIf(1);

    // Tri 0
    f.get(p).i32Load(0).set(ia);
    f.get(p).i32Load(4).set(ib);
    f.get(p).i32Load(8).set(ic);

    f.get(0).get(ia).i32Add().v128Load(0).set(va);
    f.get(0).get(ib).i32Add().v128Load(0).get(va).f32x4Sub().set(e1);
    f.get(0).get(ic).i32Add().v128Load(0).get(va).f32x4Sub().set(e2);

    f.get(e1).get(e1).f32x4Shuffle(1, 2, 0, 3)
      .get(e2).get(e2).f32x4Shuffle(2, 0, 1, 3).f32x4Mul()
      .get(e1).get(e1).f32x4Shuffle(2, 0, 1, 3)
      .get(e2).get(e2).f32x4Shuffle(1, 2, 0, 3).f32x4Mul()
      .f32x4Sub().set(fn);

    f.get(2).get(ia).i32Add().tee(na).get(na).v128Load(0).get(fn).f32x4Add().v128Store(0);
    f.get(2).get(ib).i32Add().tee(nb).get(nb).v128Load(0).get(fn).f32x4Add().v128Store(0);
    f.get(2).get(ic).i32Add().tee(nc).get(nc).v128Load(0).get(fn).f32x4Add().v128Store(0);

    // Tri 1
    f.get(p).i32Load(12).set(ia);
    f.get(p).i32Load(16).set(ib);
    f.get(p).i32Load(20).set(ic);

    f.get(0).get(ia).i32Add().v128Load(0).set(va);
    f.get(0).get(ib).i32Add().v128Load(0).get(va).f32x4Sub().set(e1);
    f.get(0).get(ic).i32Add().v128Load(0).get(va).f32x4Sub().set(e2);

    f.get(e1).get(e1).f32x4Shuffle(1, 2, 0, 3)
      .get(e2).get(e2).f32x4Shuffle(2, 0, 1, 3).f32x4Mul()
      .get(e1).get(e1).f32x4Shuffle(2, 0, 1, 3)
      .get(e2).get(e2).f32x4Shuffle(1, 2, 0, 3).f32x4Mul()
      .f32x4Sub().set(fn);

    f.get(2).get(ia).i32Add().tee(na).get(na).v128Load(0).get(fn).f32x4Add().v128Store(0);
    f.get(2).get(ib).i32Add().tee(nb).get(nb).v128Load(0).get(fn).f32x4Add().v128Store(0);
    f.get(2).get(ic).i32Add().tee(nc).get(nc).v128Load(0).get(fn).f32x4Add().v128Store(0);

    f.get(p).i32Const(24).i32Add().set(p);
    f.br(0);
  f.end().end();

  // Tail tri
  f.block().loop();
    f.get(p).get(end).i32GeS().brIf(1);

    f.get(p).i32Load(0).set(ia);
    f.get(p).i32Load(4).set(ib);
    f.get(p).i32Load(8).set(ic);

    f.get(0).get(ia).i32Add().v128Load(0).set(va);
    f.get(0).get(ib).i32Add().v128Load(0).get(va).f32x4Sub().set(e1);
    f.get(0).get(ic).i32Add().v128Load(0).get(va).f32x4Sub().set(e2);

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

  // 4-wide SIMD normalize + pack pos & norm in-place 16B -> 12B
  f.get(2).set(p);
  f.get(2).set(dstN);
  f.get(0).set(srcP);
  f.get(0).set(dstP);
  f.get(2).get(3).i32Const(4).i32Shl().i32Add().set(end);
  f.get(end).i32Const(48).i32Sub().set(end4);

  f.block().loop();
    f.get(p).get(end4).i32GtS().brIf(1);
    f.get(p).v128Load(0).set(n0);
    f.get(p).v128Load(16).set(n1);
    f.get(p).v128Load(32).set(n2);
    f.get(p).v128Load(48).set(n3);
    emitTranspose4x4(f, n0, n1, n2, n3, nx, ny, nz, nw, t0, t1);

    f.get(nx).get(nx).f32x4Mul()
      .get(ny).get(ny).f32x4Mul().f32x4Add()
      .get(nz).get(nz).f32x4Mul().f32x4Add().set(vLenSq);
    f.get(vLenSq).get(vEps).f32x4Gt().set(vMask);
    f.get(vOne).get(vLenSq).get(vEps).f32x4Max().f32x4Sqrt().f32x4Div().set(vInv);
    f.get(nx).get(vInv).f32x4Mul().get(vMask).v128And().set(nx);
    f.get(ny).get(vInv).f32x4Mul().get(vOne).get(vMask).v128Bitselect().set(ny);
    f.get(nz).get(vInv).f32x4Mul().get(vMask).v128And().set(nz);

    emitTranspose4x4(f, nx, ny, nz, vZero, n0, n1, n2, n3, t0, t1);
    f.get(dstN).get(n0).v128Store(0);
    f.get(dstN).get(n1).v128Store(12);
    f.get(dstN).get(n2).v128Store(24);
    f.get(dstN).get(n3).v128Store(36);

    f.get(dstP).get(srcP).v128Load(0).v128Store(0);
    f.get(dstP).get(srcP).v128Load(16).v128Store(12);
    f.get(dstP).get(srcP).v128Load(32).v128Store(24);
    f.get(dstP).get(srcP).v128Load(48).v128Store(36);

    f.get(p).i32Const(64).i32Add().set(p);
    f.get(dstN).i32Const(48).i32Add().set(dstN);
    f.get(srcP).i32Const(64).i32Add().set(srcP);
    f.get(dstP).i32Const(48).i32Add().set(dstP);
    f.br(0);
  f.end().end();

  // Tail 0..3 vertices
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
 * Adds pre-scaled K-voxel viscoelastic fat displacements directly into 16B-strided `posPtr` (`[x,y,z,0]`)
 * using unrolled v128 loads on 12B(+4 trailing pad) `voxDispPtr` (with dummy zero voxel for unused slots).
 * Each binding slot is 8 bytes: [voxByteOff:i32 (vi * 12), scaledWeight:f32]; slot 0 == -1 skips vertex.
 */
export function buildAddFatDisp(): WasmFn {
  // Params: 0:posPtr(16B), 1:voxBindPtr, 2:voxDispPtr(12B+dummy), 3:vCount, 4:kVox
  const f = new WasmFn('addFatDisp', [I32, I32, I32, I32, I32], []);
  const v = f.i32(), pp = f.i32(), bp = f.i32(), sp = f.i32(), k = f.i32(), stride = f.i32();
  const vOff = f.i32();
  const vMaskXYZ = f.v128(), vj = f.v128();

  const emitUnrolled = (count: number) => {
    f.block().loop();
    f.get(v).get(3).i32GeS().brIf(1);
    f.get(bp).i32Load(0).set(vOff);
    f.get(vOff).i32Const(0).i32GeS().if_();
      f.get(2).get(vOff).i32Add().v128Load(0).get(bp).v128Load32Splat(4).f32x4Mul().set(vj);
      for (let slot = 1; slot < count; slot++) {
        const bOff = slot * 8;
        f.get(vj)
          .get(2).get(bp).i32Load(bOff).i32Add().v128Load(0)
          .get(bp).v128Load32Splat(bOff + 4).f32x4Mul()
          .f32x4Add().set(vj);
      }
      f.get(pp).get(pp).v128Load(0)
        .get(vj).get(vMaskXYZ).v128And()
        .f32x4Add().v128Store(0);
    f.end();
    f.get(v).i32Const(1).i32Add().set(v);
    f.get(pp).i32Const(16).i32Add().set(pp);
    f.get(bp).i32Const(count * 8).i32Add().set(bp);
    f.br(0);
    f.end().end();
  };

  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);
  f.i32Const(0).set(v);
  f.get(0).set(pp);
  f.get(1).set(bp);

  f.get(4).i32Const(6).i32Eq().if_();
    emitUnrolled(6);
  f.else_();
    f.get(4).i32Const(4).i32Eq().if_();
      emitUnrolled(4);
    f.else_();
      f.get(4).i32Const(3).i32Shl().set(stride);
      f.block().loop();
      f.get(v).get(3).i32GeS().brIf(1);
      f.get(bp).i32Load(0).set(vOff);
      f.get(vOff).i32Const(0).i32GeS().if_();
        f.get(2).get(vOff).i32Add().v128Load(0).get(bp).v128Load32Splat(4).f32x4Mul().set(vj);
        f.i32Const(1).set(k);
        f.get(bp).i32Const(8).i32Add().set(sp);
        f.block().loop();
          f.get(k).get(4).i32GeS().brIf(1);
          f.get(sp).i32Load(0).set(vOff);
          f.get(vOff).i32Const(0).i32LtS().brIf(1);
          f.get(vj)
            .get(2).get(vOff).i32Add().v128Load(0)
            .get(sp).v128Load32Splat(4).f32x4Mul()
            .f32x4Add().set(vj);
          f.get(k).i32Const(1).i32Add().set(k);
          f.get(sp).i32Const(8).i32Add().set(sp);
          f.br(0);
        f.end().end();
        f.get(pp).get(pp).v128Load(0)
          .get(vj).get(vMaskXYZ).v128And()
          .f32x4Add().v128Store(0);
      f.end();
      f.get(v).i32Const(1).i32Add().set(v);
      f.get(pp).i32Const(16).i32Add().set(pp);
      f.get(bp).get(stride).i32Add().set(bp);
      f.br(0);
      f.end().end();
    f.end();
  f.end();
  return f;
}

/**
 * Exact WebAssembly v128 + f32 port of Step 1 of applySurfaceCreaseAndSelfCollision:
 * fold-edge compression ratio scan, shoulder-proximity gain calculation, and multi-pass
 * active-triangle Laplacian anti-pinch relaxation over the cached fold subgraph.
 *
 * Dense fold-local layout (`fvStride = ((fvLen + 3) & ~3) * 4`, keeping minRatio/gain/nCnt in L1 cache):
 *   - `foldVertsPtr`: i32 = `v * 16` (indexed by `loc4 = loc * 4`)
 *   - `foldEdgesPtr` (64B AoSoA-4): `[a16[4], b16[4], invRestSq[4], packedLoc[4] (aLoc | (bLoc << 16))]`
 *   - `foldTrisPtr` (12B): `[aLoc4:i32, bLoc4:i32, cLoc4:i32]`
 *   - `creaseAuxPtr` (`fvStride * 3`): `[minRatio[fvPadded], gain[fvPadded], nCnt[fvPadded]]`
 * `paramsPtr` f32 layout (40 bytes):
 *   [0:hasCtx, 4:shLx, 8:shLy, 12:shLz, 16:shRx, 20:shRy, 24:shRz,
 *    28:baseRelaxGain, 32:foldGainScale, 36:compRatioSqThresh]
 */
export function buildCreaseRelax(): WasmFn {
  // Params:
  //  0:posPtr(16B), 1:foldVertsPtr(v16), 2:foldFlagsPtr, 3:fvLen,
  //  4:foldEdgesPtr(64B AoSoA-4), 5:feLen,
  //  6:foldTrisPtr(12B: aLoc4, bLoc4, cLoc4), 7:ftLen,
  //  8:creaseAuxPtr(minRatio|gain|nCnt), 9:accumPtr(16B, indexed by loc16 = loc4 << 2),
  //  10:activeTrisPtr, 11:paramsPtr, 12:maxMultiPasses, 13:foldActiveVertsPtr
  const f = new WasmFn(
    'creaseRelax',
    [I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32],
    [],
  );
  const loc4 = f.i32(), loc16 = f.i32(), v16 = f.i32(), fl = f.i32(), ptr = f.i32(), endPtr = f.i32();
  const aLoc4 = f.i32(), bLoc4 = f.i32(), cLoc4 = f.i32(), packed = f.i32();
  const pa = f.i32(), aa = f.i32(), ab = f.i32(), ac = f.i32();
  const activeCount = f.i32(), nextCount = f.i32(), pass = f.i32(), relaxPasses = f.i32();
  const cnt = f.i32(), hasCtx = f.i32(), tOff = f.i32(), bm = f.i32();
  const initActV = f.i32(), actV = f.i32(), actVBase = f.i32(), actVNextBase = f.i32();
  const fvPtr = f.i32(), ffPtr = f.i32(), mrPtr = f.i32(), gPtr = f.i32();
  const fvStride = f.i32(), minRatioBase = f.i32(), gainBase = f.i32(), nCntBase = f.i32();
  const loc4End = f.i32(), i = f.i32();

  const baseGain = f.f32(), multiThresh = f.f32(), foldScale = f.f32(), compSqThresh = f.f32();
  const ratioSq = f.f32(), mr = f.f32(), maxGain = f.f32(), localGain = f.f32();
  const comp = f.f32(), dL = f.f32(), dR = f.f32(), dSh = f.f32(), prox = f.f32();
  const thresh = f.f32();

  const vZero = f.v128(), vOne = f.v128(), vMaskXYZ = f.v128(), vShL = f.v128(), vShR = f.v128(), vCompSq = f.v128();
  const va = f.v128(), vb = f.v128(), vc = f.v128(), vd = f.v128(), vtmp = f.v128();
  const dd0 = f.v128(), dd1 = f.v128(), dd2 = f.v128(), dd3 = f.v128();
  const vDx = f.v128(), vDy = f.v128(), vDz = f.v128(), vInv = f.v128(), vRSq = f.v128(), vMask = f.v128();

  f.v128Const(0, 0, 0, 0).set(vZero);
  f.v128Const(1, 1, 1, 1).set(vOne);
  f.v128ConstI32(-1, -1, -1, 0).set(vMaskXYZ);

  f.get(3).i32Const(3).i32Add().i32Const(-4).i32And().i32Const(2).i32Shl().set(fvStride);
  f.get(8).tee(minRatioBase).get(fvStride).i32Add().tee(gainBase).get(fvStride).i32Add().set(nCntBase);

  f.get(11).f32Load(0).f32Const(0.5).f32Gt().set(hasCtx);
  f.get(11).v128Load(4).get(vMaskXYZ).v128And().set(vShL); // shLx, shLy, shLz, 0
  // Note: paramsPtr+16 is [shRx, shRy, shRz, baseRelaxGain], mask lane 3 to 0!
  f.get(11).v128Load(16).get(vMaskXYZ).v128And().set(vShR);
  f.get(11).f32Load(28).set(baseGain);
  f.get(baseGain).f32Const(0.02).f32Add().set(multiThresh);
  f.get(11).f32Load(32).set(foldScale);
  f.get(11).f32Load(36).tee(compSqThresh).f32x4Splat().set(vCompSq);

  // 1. Sequentially fill minRatio[0..fvStride) = 1.0 in v128
  f.get(minRatioBase).set(ptr);
  f.get(minRatioBase).get(fvStride).i32Add().set(endPtr);
  f.block().loop();
    f.get(ptr).get(endPtr).i32GeS().brIf(1);
    f.get(ptr).get(vOne).v128Store(0);
    f.get(ptr).i32Const(16).i32Add().set(ptr);
    f.br(0);
  f.end().end();

  // 2. Fold-edge compression ratio scan (4-wide SIMD AoSoA-4 64B, scatter minRatio only on hits)
  f.get(4).set(ptr);
  f.get(4).get(5).i32Const(3).i32Add().i32Const(2).i32ShrU().i32Const(6).i32Shl().i32Add().set(endPtr);
  f.block().loop();
    f.get(ptr).get(endPtr).i32GeS().brIf(1);

    const loadFoldEdgeDiff = (lane: number, dst: number) => {
      const off = lane * 4;
      f.get(0).get(ptr).i32Load(16 + off).i32Add().v128Load(0)
        .get(0).get(ptr).i32Load(off).i32Add().v128Load(0)
        .f32x4Sub().set(dst);
    };
    loadFoldEdgeDiff(0, dd0);
    loadFoldEdgeDiff(1, dd1);
    loadFoldEdgeDiff(2, dd2);
    loadFoldEdgeDiff(3, dd3);

    // Transpose 4x3 edge diffs into vDx, vDy, vDz
    f.get(dd0).get(dd1).f32x4Shuffle(0, 4, 1, 5).set(vd);
    f.get(dd2).get(dd3).f32x4Shuffle(0, 4, 1, 5).set(vtmp);
    f.get(vd).get(vtmp).f32x4Shuffle(0, 1, 4, 5).set(vDx);
    f.get(vd).get(vtmp).f32x4Shuffle(2, 3, 6, 7).set(vDy);
    f.get(dd0).get(dd1).f32x4Shuffle(2, 6, 2, 6).set(vd);
    f.get(dd2).get(dd3).f32x4Shuffle(2, 6, 2, 6).set(vtmp);
    f.get(vd).get(vtmp).f32x4Shuffle(0, 1, 4, 5).set(vDz);

    f.get(ptr).v128Load(32).set(vInv);
    f.get(vDx).get(vDx).f32x4Mul()
      .get(vDy).get(vDy).f32x4Mul().f32x4Add()
      .get(vDz).get(vDz).f32x4Mul().f32x4Add()
      .get(vInv).f32x4Mul().set(vRSq);

    f.get(vRSq).get(vCompSq).f32x4Lt()
      .get(vInv).get(vZero).f32x4Gt().v128And()
      .set(vMask);

    f.get(vMask).v128AnyTrue().if_();
      f.get(vMask).i32x4Bitmask().set(bm);
      for (let lane = 0; lane < 4; lane++) {
        f.get(bm).i32Const(1 << lane).i32And().if_();
          f.get(vRSq).f32x4ExtractLane(lane).set(ratioSq);
          f.get(ptr).i32Load(48 + lane * 4).set(packed);
          f.get(minRatioBase).get(packed).i32Const(0xffff).i32And().i32Const(2).i32Shl().i32Add().set(aa);
          f.get(ratioSq).get(aa).f32Load(0).f32Lt().if_();
            f.get(aa).get(ratioSq).f32Store(0);
          f.end();
          f.get(minRatioBase).get(packed).i32Const(16).i32ShrU().i32Const(2).i32Shl().i32Add().set(ab);
          f.get(ratioSq).get(ab).f32Load(0).f32Lt().if_();
            f.get(ab).get(ratioSq).f32Store(0);
          f.end();
        f.end();
      }
    f.end();

    f.get(ptr).i32Const(64).i32Add().set(ptr);
    f.br(0);
  f.end().end();

  // 3. Sequential per-fold-vertex crease gain & compact active fold vertices (> 0.005)
  f.f32Const(0.0).set(maxGain);
  f.i32Const(0).set(initActV);
  f.i32Const(0).set(loc4);
  f.get(3).i32Const(2).i32Shl().set(loc4End);
  f.get(1).set(fvPtr);
  f.get(2).set(ffPtr);
  f.get(minRatioBase).set(mrPtr);
  f.get(gainBase).set(gPtr);
  f.block().loop();
    f.get(loc4).get(loc4End).i32GeS().brIf(1);
    f.get(ffPtr).u8Load(0).set(fl);
    f.get(baseGain).f32Const(0.0).get(fl).i32Const(1).i32And().select().set(localGain);

    f.get(hasCtx).get(fl).i32Const(1).i32ShrU().i32And().if_();
      f.get(mrPtr).f32Load(0).set(mr);
      f.get(mr).get(compSqThresh).f32Lt().if_();
        f.f32Const(0.76).get(mr).f32Sqrt().f32Sub().f32Const(1.0 / 0.34).f32Mul()
          .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(comp);
        f.get(comp).f32Const(0.01).f32Gt().if_();
          f.get(0).get(fvPtr).i32Load(0).i32Add().v128Load(0).get(vMaskXYZ).v128And().set(va);

          f.get(va).get(vShL).f32x4Sub().set(vd);
          f.get(vd).get(vd).f32x4Mul().set(vtmp);
          f.get(vtmp).get(vtmp).get(vtmp).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(vtmp);
          f.get(vtmp).get(vtmp).get(vtmp).f32x4Shuffle(1, 0, 3, 2).f32x4Add().f32x4ExtractLane(0).set(dL);

          f.get(va).get(vShR).f32x4Sub().set(vd);
          f.get(vd).get(vd).f32x4Mul().set(vtmp);
          f.get(vtmp).get(vtmp).get(vtmp).f32x4Shuffle(2, 3, 0, 1).f32x4Add().set(vtmp);
          f.get(vtmp).get(vtmp).get(vtmp).f32x4Shuffle(1, 0, 3, 2).f32x4Add().f32x4ExtractLane(0).set(dR);

          f.get(dL).get(dR).f32Min().set(dSh);
          f.get(dSh).f32Const(0.0841).f32Lt().if_();
            f.f32Const(0.29).get(dSh).f32Sqrt().f32Sub().f32Const(1.0 / 0.11).f32Mul()
              .f32Const(0.0).f32Max().f32Const(1.0).f32Min().set(prox);
            f.get(localGain).get(foldScale).get(comp).f32Mul().get(prox).f32Mul().f32Max().set(localGain);
          f.end();
        f.end();
      f.end();
    f.end();

    f.get(localGain).f32Const(0.005).f32Gt().if_();
      f.get(gPtr).get(localGain).f32Store(0);
      f.get(13).get(initActV).i32Const(2).i32Shl().i32Add().get(loc4).i32Store(0);
      f.get(initActV).i32Const(1).i32Add().set(initActV);
      f.get(maxGain).get(localGain).f32Max().set(maxGain);
    f.else_();
      f.get(gPtr).f32Const(0.0).f32Store(0);
    f.end();
    f.get(loc4).i32Const(4).i32Add().set(loc4);
    f.get(fvPtr).i32Const(4).i32Add().set(fvPtr);
    f.get(ffPtr).i32Const(1).i32Add().set(ffPtr);
    f.get(mrPtr).i32Const(4).i32Add().set(mrPtr);
    f.get(gPtr).i32Const(4).i32Add().set(gPtr);
    f.br(0);
  f.end().end();

  f.get(initActV).i32Const(0).i32GtS().if_();
    // 4. Collect initial active fold triangle byte pointers (gain reads stay in L1)
    f.i32Const(0).set(activeCount);
    f.get(6).set(ptr);
    f.get(6).get(7).i32Const(12).i32Mul().i32Add().set(endPtr);
    f.block().loop();
      f.get(ptr).get(endPtr).i32GeS().brIf(1);
      f.get(gainBase).get(ptr).i32Load(0).i32Add().f32Load(0).f32Const(0.005).f32Gt()
        .get(gainBase).get(ptr).i32Load(4).i32Add().f32Load(0).f32Const(0.005).f32Gt().i32Or()
        .get(gainBase).get(ptr).i32Load(8).i32Add().f32Load(0).f32Const(0.005).f32Gt().i32Or()
        .if_();
        f.get(10).get(activeCount).i32Const(2).i32Shl().i32Add().get(ptr).i32Store(0);
        f.get(activeCount).i32Const(1).i32Add().set(activeCount);
      f.end();
      f.get(ptr).i32Const(12).i32Add().set(ptr);
      f.br(0);
    f.end().end();

    // 5. Multi-pass relaxation over compacted active vertices & active tris
    f.get(13).set(actVBase);
    f.get(initActV).set(actV);
    f.get(13).get(3).i32Const(2).i32Shl().i32Add().set(actVNextBase);
    f.get(12).i32Const(1).get(maxGain).get(multiThresh).f32Gt().select().set(relaxPasses);
    f.i32Const(0).set(pass);
    f.block().loop();
      f.get(pass).get(relaxPasses).i32GeS().brIf(1);
      f.get(activeCount).i32Eqz().brIf(1);
      f.get(actV).i32Eqz().brIf(1);

      f.get(pass).i32Const(1).i32Eq().if_();
        f.i32Const(0).set(nextCount);
        f.i32Const(0).set(i);
        f.block().loop();
          f.get(i).get(activeCount).i32GeS().brIf(1);
          f.get(10).get(i).i32Const(2).i32Shl().i32Add().i32Load(0).set(tOff);
          f.get(gainBase).get(tOff).i32Load(0).i32Add().f32Load(0).get(multiThresh).f32Gt()
            .get(gainBase).get(tOff).i32Load(4).i32Add().f32Load(0).get(multiThresh).f32Gt().i32Or()
            .get(gainBase).get(tOff).i32Load(8).i32Add().f32Load(0).get(multiThresh).f32Gt().i32Or()
            .if_();
            f.get(10).get(nextCount).i32Const(2).i32Shl().i32Add().get(tOff).i32Store(0);
            f.get(nextCount).i32Const(1).i32Add().set(nextCount);
          f.end();
          f.get(i).i32Const(1).i32Add().set(i);
          f.br(0);
        f.end().end();
        f.get(nextCount).set(activeCount);
        f.get(activeCount).i32Eqz().brIf(2);

        // Compact active vertices into upper half (not strictly needed with sequential gain, kept small)
        f.i32Const(0).set(nextCount);
        f.get(actVBase).set(ptr);
        f.get(actVBase).get(actV).i32Const(2).i32Shl().i32Add().set(endPtr);
        f.block().loop();
          f.get(ptr).get(endPtr).i32GeS().brIf(1);
          f.get(ptr).i32Load(0).set(loc4);
          f.get(gainBase).get(loc4).i32Add().f32Load(0).get(multiThresh).f32Gt().if_();
            f.get(actVNextBase).get(nextCount).i32Const(2).i32Shl().i32Add().get(loc4).i32Store(0);
            f.get(nextCount).i32Const(1).i32Add().set(nextCount);
          f.end();
          f.get(ptr).i32Const(4).i32Add().set(ptr);
          f.br(0);
        f.end().end();
        f.get(actVNextBase).set(actVBase);
        f.get(nextCount).set(actV);
        f.get(actV).i32Eqz().brIf(2);
      f.end();

      // Zero accum[loc16] & nCnt[loc4] ONLY for active fold vertices
      f.get(actVBase).set(ptr);
      f.get(actVBase).get(actV).i32Const(2).i32Shl().i32Add().set(endPtr);
      f.block().loop();
        f.get(ptr).get(endPtr).i32GeS().brIf(1);
        f.get(ptr).i32Load(0).set(loc4);
        f.get(9).get(loc4).i32Const(2).i32Shl().i32Add().get(vZero).v128Store(0);
        f.get(nCntBase).get(loc4).i32Add().i32Const(0).i32Store(0);
        f.get(ptr).i32Const(4).i32Add().set(ptr);
        f.br(0);
      f.end().end();

      f.get(multiThresh).f32Const(0.005).get(pass).i32Const(0).i32GtS().select().set(thresh);

      // Accumulate neighbor positions over active triangles in v128
      f.get(10).set(ptr);
      f.get(10).get(activeCount).i32Const(2).i32Shl().i32Add().set(endPtr);
      f.block().loop();
        f.get(ptr).get(endPtr).i32GeS().brIf(1);
        f.get(ptr).i32Load(0).set(tOff);
        f.get(tOff).i32Load(0).set(aLoc4);
        f.get(tOff).i32Load(4).set(bLoc4);
        f.get(tOff).i32Load(8).set(cLoc4);
        f.get(0).get(1).get(aLoc4).i32Add().i32Load(0).i32Add().v128Load(0).set(va);
        f.get(0).get(1).get(bLoc4).i32Add().i32Load(0).i32Add().v128Load(0).set(vb);
        f.get(0).get(1).get(cLoc4).i32Add().i32Load(0).i32Add().v128Load(0).set(vc);

        const emitCorner = (viLoc4: number, accTmp: number, v1: number, v2: number) => {
          f.get(gainBase).get(viLoc4).i32Add().f32Load(0).get(thresh).f32Gt().if_();
            f.get(nCntBase).get(viLoc4).i32Add().tee(accTmp).get(accTmp).i32Load(0).i32Const(2).i32Add().i32Store(0);
            f.get(9).get(viLoc4).i32Const(2).i32Shl().i32Add().tee(accTmp)
              .get(accTmp).v128Load(0).get(v1).get(v2).f32x4Add().f32x4Add().v128Store(0);
          f.end();
        };
        emitCorner(aLoc4, aa, vb, vc);
        emitCorner(bLoc4, ab, va, vc);
        emitCorner(cLoc4, ac, va, vb);

        f.get(ptr).i32Const(4).i32Add().set(ptr);
        f.br(0);
      f.end().end();

      // Apply vertex smoothing step ONLY for active vertices
      f.get(actVBase).set(ptr);
      f.get(actVBase).get(actV).i32Const(2).i32Shl().i32Add().set(endPtr);
      f.block().loop();
        f.get(ptr).get(endPtr).i32GeS().brIf(1);
        f.block();
          f.get(ptr).i32Load(0).set(loc4);
          f.get(nCntBase).get(loc4).i32Add().i32Load(0).set(cnt);
          f.get(cnt).i32Eqz().brIf(0);
          f.get(gainBase).get(loc4).i32Add().f32Load(0).set(localGain);
          f.get(pass).i32Const(0).i32GtS().if_();
            f.get(localGain).get(baseGain).f32Const(0.45).f32Mul().f32Sub().f32Const(0.72).f32Mul().set(localGain);
            f.get(localGain).f32Const(0.005).f32Le().brIf(1);
          f.end();
          f.get(1).get(loc4).i32Add().i32Load(0).set(v16);
          f.get(0).get(v16).i32Add().set(pa);
          f.get(loc4).i32Const(2).i32Shl().set(loc16);
          f.get(9).get(loc16).i32Add().set(aa);
          f.get(pa).v128Load(0).set(va);
          f.get(pa)
            .get(va)
            .get(aa).v128Load(0)
            .f32Const(1.0).get(cnt).f32ConvertI32S().f32Div().f32x4Splat().f32x4Mul()
            .get(va).f32x4Sub()
            .get(localGain).f32x4Splat().f32x4Mul()
            .f32x4Add().get(vMaskXYZ).v128And().v128Store(0);
        f.end();
        f.get(ptr).i32Const(4).i32Add().set(ptr);
        f.br(0);
      f.end().end();

      f.get(pass).i32Const(1).i32Add().set(pass);
      f.br(0);
    f.end().end();
  f.end();

  return f;
}

