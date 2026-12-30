// What compiled code of WebAssembly's (generate.ts) runs in: the CPU's own
// memory, a table of all regions, what goes from one region to the next
// without JavaScript in between, and the functions they call.
import { EDGE, Access, FAULT, PAGE } from "./memory.js";
import type { Memory } from "./memory.js";
import type { Interpreter } from "./interpret.js";
import { Own, REGION } from "./generate.js";
import type { Made } from "./generate.js";
import { Tile } from "./amx.js";
import type { createSse } from "./sse.js";
import { EXIT, FUEL, PC } from "./state.js";
import { createMultiply, createSums } from "./tmul.js";
import type { Multiply } from "./tmul.js";
import {
  GUEST,
  OWN,
  Type,
  V,
  W,
  assemble,
  createCode,
  instantiate,
  wasm,
} from "./wasm.js";
import type { Signature, WasmMemory } from "./wasm.js";

/** Places in the table of what was entered last. */
const ENTRIES = 1 << 14;
/** Regions there may be at once: as many counters as there's room for. */
const MOST = (Own.Entries - Own.Left) / 4;
/** What entering a region takes of the time until somebody looks at the clock. */
const ENTERING = 16;

/** Why `drive` stopped, if it's not where a region was left at (see generate.ts). */
export const enum Why {
  /** There's something else to do: nothing's known that goes on from there. */
  Nothing = 0,
  /** An instruction failed, or wrote over code: the state says where it goes on. */
  Left = -1,
  /** It's time to look at the region again. */
  Again = -2,
}

export type Machine = ReturnType<typeof createMachine>;

/**
 * Whether the engine's relaxed a * b + c is rounded once, as FMA's is, for
 * floats and for doubles: that's up to the CPU it runs on.
 */
function fuses(): boolean {
  const one = (long: boolean): boolean => {
    const c = createCode(1);
    const e = long ? 2 ** -30 : 2 ** -13;
    const splat = (v: number): void => {
      const b = new DataView(new ArrayBuffer(8));
      if (long) b.setFloat64(0, v, true);
      else b.setFloat32(0, v, true);
      const [x, y] = [b.getInt32(0, true), b.getInt32(4, true)];
      c.v128(long ? [x, y, x, y] : [x, x, x, x]);
    };
    splat(1 + e);
    splat(1 + e);
    splat(-(1 + 2 * e));
    c.vector(long ? V.F64x2Madd : V.F32x4Madd);
    splat(e * e);
    c.vector(long ? V.F64x2Eq : V.F32x4Eq);
    c.vector(V.I8x16AllTrue);
    const memory = new (wasm()!.Memory)({ initial: 0 });
    const run = instantiate(assemble({ shared: false }, [], REGION, c), {
      guest: memory,
      own: memory,
    });
    return run(0) === 1;
  };
  try {
    return one(false) && one(true);
  } catch {
    // (An engine that hasn't got it.)
    return false;
  }
}

/** Whether the engine has the relaxed shuffles and choices, which are the CPU's own instructions. */
function relaxes(): boolean {
  const c = createCode(1);
  c.v128([0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c]);
  c.v128([0x8f8e8180, 0x03020100, 0x8f8e8180, 0x03020100]);
  c.vector(V.RelaxedSwizzle);
  c.v128([0, 0, 0, 0]);
  c.v128([0, -1, 0, -1]);
  c.vector(V.I8x16Laneselect);
  c.v128([0, 0x03020100, 0, 0x03020100]);
  c.vector(V.I32x4Eq);
  c.vector(V.I8x16AllTrue);
  try {
    const memory = new (wasm()!.Memory)({ initial: 0 });
    const run = instantiate(assemble({ shared: false }, [], REGION, c), {
      guest: memory,
      own: memory,
    });
    return run(0) === 1;
  } catch {
    return false;
  }
}

/** Enters the region that begins at an address, and whichever come after it. */
function driver(shared: boolean): Uint8Array {
  const c = createCode(1);
  const pc = 0;
  const at = c.local(Type.I32);
  const n = c.local(Type.I32);
  const t = c.local(Type.I32);
  const leave = (v: number): void => {
    c.i32(v);
    c.op(W.Return);
  };
  const own = (offset: number): void => c.access(W.I32Load, OWN, offset);
  /** What's there less that, there and in `t`. */
  const less = (address: () => void, offset: number, by: number): void => {
    address();
    address();
    own(offset);
    c.i32(by);
    c.op(W.I32Sub);
    c.tee(t);
    c.access(W.I32Store, OWN, offset);
  };
  const top = c.open(W.Loop);
  // Which region that is, if it's the last that was there.
  c.get(pc);
  c.get(pc);
  c.i32(14);
  c.op(W.I32ShrU);
  c.op(W.I32Xor);
  c.i32(ENTRIES - 1);
  c.op(W.I32And);
  c.i32(3);
  c.op(W.I32Shl);
  c.tee(at);
  own(Own.Entries);
  c.get(pc);
  c.op(W.I32Ne);
  c.open(W.If);
  leave(Why.Nothing);
  c.close();
  c.get(at);
  own(Own.Entries + 4);
  c.set(n);
  c.i32(0);
  c.get(n);
  c.access(W.I32Store, OWN, Own.Last);
  less(
    () => {
      c.get(n);
      c.i32(2);
      c.op(W.I32Shl);
    },
    Own.Left,
    1,
  );
  c.get(t);
  c.i32(0);
  c.op(W.I32LeS);
  c.open(W.If);
  leave(Why.Again);
  c.close();
  c.get(pc);
  c.i32(-PAGE);
  c.op(W.I32And);
  c.get(n);
  c.callIndirect(0);
  c.tee(t);
  c.open(W.If);
  c.get(t);
  c.op(W.Return);
  c.close();
  less(() => c.i32(0), 4 * FUEL, ENTERING);
  c.get(t);
  c.i32(0);
  c.op(W.I32LtS);
  c.i32(0);
  own(4 * PC + 4);
  c.op(W.I32Or);
  c.open(W.If);
  leave(Why.Nothing);
  c.close();
  c.i32(0);
  own(4 * PC);
  c.set(pc);
  c.br(top);
  c.close();
  c.op(W.Unreachable);
  return assemble({ shared }, [], REGION, c, REGION);
}

/**
 * Copies memory to the spare words, or from there, if it's all on one page that
 * the map has: 0. What isn't, `other` is asked for. That's for accesses
 * compiled code didn't find where those near them are.
 */
function copier(
  shared: boolean,
  offset: number,
  store: boolean,
  /** It's for 64 bytes, always, by way of their own spare words. */
  wide: boolean,
): Uint8Array {
  const type: Signature = [[Type.I32, Type.I32, Type.I32], [Type.I32]];
  const c = createCode(3);
  const [lo, hi, how] = [0, 1, 2];
  const at = c.local(Type.I32);
  const size = c.local(Type.I32);
  const low = (mask: number): void => {
    c.get(lo);
    c.i32(mask);
    c.op(W.I32And);
  };
  c.get(how);
  if (!wide) {
    c.i32(63);
    c.op(W.I32And);
  }
  c.set(size);
  c.get(lo);
  c.i32(10);
  c.op(W.I32ShrU);
  c.i32(0x3ffffc);
  c.op(W.I32And);
  c.access(W.I32Load, OWN, store ? Own.Write : Own.Read);
  low(PAGE - 1);
  c.op(W.I32Or);
  c.tee(at);
  // (Below 0 if it isn't there, or there's less left of the page, or it's to be aligned.)
  c.i32(PAGE);
  c.get(size);
  c.op(W.I32Sub);
  low(PAGE - 1);
  c.op(W.I32Sub);
  c.op(W.I32Or);
  c.i32(0);
  c.op(W.I32LtS);
  c.get(hi);
  c.op(W.I32Or);
  if (!wide) {
    c.get(how);
    c.i32(6);
    c.op(W.I32ShrU);
    c.op(W.I32Or);
  }
  c.seldom();
  c.get(lo);
  c.get(hi);
  c.get(how);
  c.call(0);
  c.op(W.Return);
  c.close();
  const spare = (): void => c.i32(0);
  const guest = (): void => c.get(at);
  const aside = wide ? Own.Wide : Own.Spare;
  const [from, to, memory, base, own, start] = store
    ? ([spare, guest, OWN, aside, GUEST, offset] as const)
    : ([guest, spare, GUEST, offset, OWN, aside] as const);
  const move = (r: W, w: W): void => {
    to();
    from();
    c.access(r, memory, base);
    c.access(w, own, start);
  };
  const moves: [number, () => void][] = [
    [8, () => move(W.I64Load, W.I64Store)],
    [4, () => move(W.I32Load, W.I32Store)],
    [1, () => move(W.I32Load8U, store ? W.I32Store8 : W.I32Store)],
    [2, () => move(W.I32Load16U, store ? W.I32Store16 : W.I32Store)],
  ];
  for (const [n, f] of wide ? [] : moves) {
    c.get(size);
    c.i32(n);
    c.op(W.I32Eq);
    c.open(W.If);
    f();
    c.i32(0);
    c.op(W.Return);
    c.close();
  }
  const vector = (by: number): void => {
    to();
    from();
    c.accessVector(V.Load, memory, base + by);
    c.accessVector(V.Store, own, start + by);
  };
  vector(0);
  if (wide) for (const by of [16, 32, 48]) vector(by);
  else {
    c.get(size);
    c.i32(32);
    c.op(W.I32Eq);
    c.open(W.If);
    vector(16);
    c.close();
  }
  c.i32(0);
  return assemble({ shared }, [{ name: "other", type }], type, c);
}

export function createMachine(
  guest: WasmMemory,
  offset: number,
  own: WasmMemory,
  S: Int32Array,
  M: Memory,
  sse: ReturnType<typeof createSse>,
  I: Interpreter,
) {
  const O = new Int32Array(own.buffer);
  const shared = !(guest.buffer instanceof ArrayBuffer);
  const table = new (wasm()!.Table)({ element: "anyfunc", initial: 64 });
  const spare = Own.Spare / 4;
  const wide = Own.Wide / 4;

  // ---------------------------------------------------- what compiled code calls

  /** Addresses that are the interpreter's: compiled code counts on it (see `EDGE`). */
  const outside = (lo: number, hi: number): boolean =>
    hi !== 0 || lo >>> 0 < EDGE || lo >>> 0 >= 4294967296 - EDGE;
  /** How many regions there were that aren't to be entered any more. */
  let removed = 0;
  /** Whether it failed: it's as if it hadn't been tried then. */
  function failed(f: () => void): number {
    try {
      f();
      return 0;
    } catch (e) {
      if (e !== FAULT) throw e;
      S[EXIT] = 0;
      return 1;
    }
  }
  const functions: { [name: string]: (...a: number[]) => number | void } = {
    /** Memory to the spare words, wherever it is; `how` is how much, and 64 if it has to be aligned. */
    read: (lo, hi, how) => {
      const size = how & 63;
      if (outside(lo, hi) || (how & 64 && lo & (size - 1))) return 1;
      return failed(() => {
        switch (size) {
          case 1:
            S[spare] = M.read8(lo, hi);
            break;
          case 2:
            S[spare] = M.read16(lo, hi);
            break;
          case 4:
            S[spare] = M.read32(lo, hi);
            break;
          case 8:
            S[spare] = M.read64(lo, hi);
            S[spare + 1] = M.upper[0];
            break;
          case 32:
            M.read128((lo + 16) | 0, hi, spare + 4);
          // falls through
          default:
            M.read128(lo, hi, spare);
        }
      });
    },
    write: (lo, hi, how) => {
      const size = how & 63;
      if (outside(lo, hi) || (how & 64 && lo & (size - 1))) return 1;
      // (The interpreter's: what's running may be written over.)
      if (M.watched(lo, size)) return 1;
      return failed(() => {
        switch (size) {
          case 1:
            return M.write8(lo, hi, S[spare]);
          case 2:
            return M.write16(lo, hi, S[spare]);
          case 4:
            return M.write32(lo, hi, S[spare]);
          case 8:
            return M.write64(lo, hi, S[spare], S[spare + 1]);
          case 32:
            M.writable(lo, hi, 32);
            M.write128((lo + 16) | 0, hi, spare + 4);
        }
        M.write128(lo, hi, spare);
      });
    },
    /** As many as 64 bytes, to and from the temporaries evex.ts has: all of them, or none. */
    readAll: (lo, hi, size) => {
      if (outside(lo, hi)) return 1;
      return failed(() => {
        for (let n = 0; n < size; n += 16)
          M.read128((lo + n) | 0, hi, wide + (n >> 2));
      });
    },
    writeAll: (lo, hi, size) => {
      if (outside(lo, hi) || M.watched(lo, size)) return 1;
      return failed(() => {
        M.writable(lo, hi, size);
        for (let n = 0; n < size; n += 16)
          M.write128((lo + n) | 0, hi, wide + (n >> 2));
      });
    },
    /** Where memory is that's read and written; -1 if it can't be, or is on two pages. */
    reach: (lo, hi, size) => {
      if (outside(lo, hi) || (lo & (PAGE - 1)) + size > PAGE) return -1;
      if (M.watched(lo, size)) return -1;
      let at = -1;
      failed(() => {
        at = M.at(lo, hi, Access.Write);
      });
      return at;
    },
    condition: (cc) => (I.condition(cc) ? 1 : 0),
    flags: () => I.flags(),
    sse: (op, d, s, imm) => sse.run[op](d, s, imm),
    whole: (op, d, v, s, imm) => sse.all[op](d, v, s, imm),
    fma: (d, v, s, how, long) => sse.fma(d, v, s, how, long !== 0),
  };

  for (const [name, store, all] of [
    ["read", false, false],
    ["write", true, false],
    ["readAll", false, true],
    ["writeAll", true, true],
  ] as const)
    functions[name] = instantiate(copier(shared, offset, store, all), {
      guest,
      own,
      other: functions[name],
    });

  const fused = fuses();
  const multiplies: (Multiply | undefined)[] = [];
  I.hasten(
    (how, d, a, b, m, k) => {
      // (Of floats, each sum has to be rounded once with its product.)
      if (how >= Tile.Eighths || (how >= Tile.Brain && !fused)) return 0;
      multiplies[how] ??= createMultiply(how, guest, own, shared, Own.Tiles);
      return multiplies[how](d, a, b, m, k);
    },
    createSums(guest, own, shared, Own.Tiles),
  );

  // ---------------------------------------------------- regions

  const free: number[] = [];
  let next = 0;
  let size = table.length;
  return {
    guest: { offset, shared },
    fused,
    relaxed: relaxes(),
    /** Enters what begins at an address, and goes on from there for as long as it can. */
    drive: instantiate(driver(shared), { guest, own, table }),
    /** Whether there's room for one more. */
    full: (): boolean => free.length === 0 && next === MOST,
    /** Makes a function of a region, and gives it a number. */
    add(
      made: Made,
      own_: { [name: string]: (...a: number[]) => number | void },
      left: number,
    ): number {
      const e: { [name: string]: unknown } = { guest, own };
      for (const name of made.imports) e[name] = own_[name] ?? functions[name];
      const run = instantiate(made.bytes, e);
      const n = free.pop() ?? next++;
      if (n >= size) {
        table.grow(size);
        size *= 2;
      }
      table.set(n, run);
      O[Own.Left / 4 + n] = left;
      return n;
    },
    /** How many have been removed so far. */
    removed: (): number => removed,
    remove(n: number): void {
      removed++;
      table.set(n, null);
      free.push(n);
    },
    /** The region that was entered last. */
    last: (): number => O[Own.Last / 4],
    /** How often a region is entered until it's looked at again. */
    left: (n: number): number => O[Own.Left / 4 + n],
    setLeft(n: number, v: number): void {
      O[Own.Left / 4 + n] = v;
    },
    /** What begins at an address is a region, or (-1) none. */
    enters(lo: number, n: number): void {
      const at = Own.Entries / 4 + 2 * ((lo ^ (lo >>> 14)) & (ENTRIES - 1));
      O[at] = n < 0 ? 0 : lo;
      O[at + 1] = n;
    },
    forgetEntries(): void {
      O.fill(0, Own.Entries / 4, Own.Entries / 4 + 2 * ENTRIES);
    },
  };
}
