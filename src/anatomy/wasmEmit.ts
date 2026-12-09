/*
 * Purpose: Minimal zero-dependency WebAssembly f32/i32 bytecode emitter for hot simulation kernels.
 * Inputs: Function signatures and structured instruction calls.
 * Outputs: Valid WebAssembly binary Uint8Array ready for synchronous WebAssembly.Module compilation.
 * To change simulation math kernels, edit simWasmKernels.ts; not this emitter.
 */

export const I32 = 0x7f;
export const F32 = 0x7d;
export const VOID = 0x40;

const _f32Scratch = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Scratch);
const _u8View = new Uint8Array(_f32Scratch);

function pushUleb(out: number[], value: number): void {
  let v = value >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
}

function pushSleb(out: number[], value: number): void {
  let v = value | 0;
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
}

function pushStr(out: number[], s: string): void {
  pushUleb(out, s.length);
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i) & 0x7f);
}

function pushSection(out: number[], id: number, payload: number[]): void {
  out.push(id);
  pushUleb(out, payload.length);
  for (let i = 0; i < payload.length; i++) out.push(payload[i]);
}

/** Structured bytecode builder for a single WebAssembly function body. */
export class WasmFn {
  readonly code: number[] = [];
  private nextLocal: number;
  private i32Locals = 0;
  private f32Locals = 0;
  private readonly localOrder: number[] = [];

  constructor(
    readonly name: string,
    readonly params: readonly number[],
    readonly results: readonly number[],
  ) {
    this.nextLocal = params.length;
  }

  i32(): number {
    const id = this.nextLocal++;
    this.localOrder.push(I32);
    this.i32Locals++;
    return id;
  }

  f32(): number {
    const id = this.nextLocal++;
    this.localOrder.push(F32);
    this.f32Locals++;
    return id;
  }

  /** Emits raw opcode bytes. */
  op(...bytes: number[]): this {
    for (let i = 0; i < bytes.length; i++) this.code.push(bytes[i]);
    return this;
  }

  block(): this {
    this.code.push(0x02, VOID);
    return this;
  }
  loop(): this {
    this.code.push(0x03, VOID);
    return this;
  }
  if_(): this {
    this.code.push(0x04, VOID);
    return this;
  }
  else_(): this {
    this.code.push(0x05);
    return this;
  }
  end(): this {
    this.code.push(0x0b);
    return this;
  }
  br(depth: number): this {
    this.code.push(0x0c);
    pushUleb(this.code, depth);
    return this;
  }
  brIf(depth: number): this {
    this.code.push(0x0d);
    pushUleb(this.code, depth);
    return this;
  }
  select(): this {
    this.code.push(0x1b);
    return this;
  }

  get(local: number): this {
    this.code.push(0x20);
    pushUleb(this.code, local);
    return this;
  }
  set(local: number): this {
    this.code.push(0x21);
    pushUleb(this.code, local);
    return this;
  }
  tee(local: number): this {
    this.code.push(0x22);
    pushUleb(this.code, local);
    return this;
  }

  i32Const(v: number): this {
    this.code.push(0x41);
    pushSleb(this.code, v);
    return this;
  }
  f32Const(v: number): this {
    _f32View[0] = v;
    this.code.push(0x43, _u8View[0], _u8View[1], _u8View[2], _u8View[3]);
    return this;
  }

  i32Load(offset = 0): this {
    this.code.push(0x28, 2);
    pushUleb(this.code, offset);
    return this;
  }
  f32Load(offset = 0): this {
    this.code.push(0x2a, 2);
    pushUleb(this.code, offset);
    return this;
  }
  u8Load(offset = 0): this {
    this.code.push(0x2d, 0);
    pushUleb(this.code, offset);
    return this;
  }
  i32Store(offset = 0): this {
    this.code.push(0x36, 2);
    pushUleb(this.code, offset);
    return this;
  }
  f32Store(offset = 0): this {
    this.code.push(0x38, 2);
    pushUleb(this.code, offset);
    return this;
  }

  /** Helper: `mem[addr + offset] += delta` for f32 using a base local. */
  f32AddStore(addrLocal: number, offset: number, emitDelta: () => void): this {
    this.get(addrLocal).get(addrLocal).f32Load(offset);
    emitDelta();
    return this.f32Add().f32Store(offset);
  }
  /** Helper: `mem[addr + offset] -= delta` for f32 using a base local. */
  f32SubStore(addrLocal: number, offset: number, emitDelta: () => void): this {
    this.get(addrLocal).get(addrLocal).f32Load(offset);
    emitDelta();
    return this.f32Sub().f32Store(offset);
  }

  i32Eqz(): this { return this.op(0x45); }
  i32Eq(): this { return this.op(0x46); }
  i32Ne(): this { return this.op(0x47); }
  i32LtS(): this { return this.op(0x48); }
  i32GtS(): this { return this.op(0x4a); }
  i32LeS(): this { return this.op(0x4c); }
  i32GeS(): this { return this.op(0x4e); }
  i32Add(): this { return this.op(0x6a); }
  i32Sub(): this { return this.op(0x6b); }
  i32Mul(): this { return this.op(0x6c); }
  i32And(): this { return this.op(0x71); }
  i32Or(): this { return this.op(0x72); }
  i32Shl(): this { return this.op(0x74); }
  i32ShrU(): this { return this.op(0x76); }
  i32TruncF32S(): this { return this.op(0xa8); }
  f32ConvertI32S(): this { return this.op(0xb2); }

  f32Eq(): this { return this.op(0x5b); }
  f32Lt(): this { return this.op(0x5d); }
  f32Gt(): this { return this.op(0x5e); }
  f32Le(): this { return this.op(0x5f); }
  f32Ge(): this { return this.op(0x60); }
  f32Neg(): this { return this.op(0x8c); }
  f32Sqrt(): this { return this.op(0x91); }
  f32Add(): this { return this.op(0x92); }
  f32Sub(): this { return this.op(0x93); }
  f32Mul(): this { return this.op(0x94); }
  f32Div(): this { return this.op(0x95); }
  f32Min(): this { return this.op(0x96); }
  f32Max(): this { return this.op(0x97); }

  encodeBody(): number[] {
    // Run-length encode non-param local declarations preserving declaration order.
    const groups: Array<[number, number]> = [];
    for (let i = 0; i < this.localOrder.length; i++) {
      const t = this.localOrder[i];
      if (groups.length > 0 && groups[groups.length - 1][1] === t) {
        groups[groups.length - 1][0]++;
      } else {
        groups.push([1, t]);
      }
    }
    const body: number[] = [];
    pushUleb(body, groups.length);
    for (let i = 0; i < groups.length; i++) {
      pushUleb(body, groups[i][0]);
      body.push(groups[i][1]);
    }
    for (let i = 0; i < this.code.length; i++) body.push(this.code[i]);
    body.push(0x0b);
    return body;
  }

  get localCount(): number {
    return this.i32Locals + this.f32Locals;
  }
}

/** Encodes a list of exported functions against a single imported `env.mem` linear memory. */
export function buildWasmModuleBytes(fns: readonly WasmFn[], initialPages = 1): Uint8Array {
  const out: number[] = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

  const typeSec: number[] = [];
  pushUleb(typeSec, fns.length);
  for (const fn of fns) {
    typeSec.push(0x60);
    pushUleb(typeSec, fn.params.length);
    for (const p of fn.params) typeSec.push(p);
    pushUleb(typeSec, fn.results.length);
    for (const r of fn.results) typeSec.push(r);
  }
  pushSection(out, 1, typeSec);

  const importSec: number[] = [];
  pushUleb(importSec, 1);
  pushStr(importSec, 'env');
  pushStr(importSec, 'mem');
  importSec.push(0x02, 0x00);
  pushUleb(importSec, initialPages);
  pushSection(out, 2, importSec);

  const funcSec: number[] = [];
  pushUleb(funcSec, fns.length);
  for (let i = 0; i < fns.length; i++) pushUleb(funcSec, i);
  pushSection(out, 3, funcSec);

  const exportSec: number[] = [];
  pushUleb(exportSec, fns.length);
  for (let i = 0; i < fns.length; i++) {
    pushStr(exportSec, fns[i].name);
    exportSec.push(0x00);
    pushUleb(exportSec, i);
  }
  pushSection(out, 7, exportSec);

  const codeSec: number[] = [];
  pushUleb(codeSec, fns.length);
  for (const fn of fns) {
    const body = fn.encodeBody();
    pushUleb(codeSec, body.length);
    for (let i = 0; i < body.length; i++) codeSec.push(body[i]);
  }
  pushSection(out, 10, codeSec);

  return new Uint8Array(out);
}
