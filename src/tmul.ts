// AMX's products by vectors of WebAssembly's, 16 columns at once: a function
// for each of `Tile`'s. Of floats it only does what's of plain numbers: where
// something may be a NaN or denormal it says so, having changed nothing, and
// amx.ts does it.
//
// Every number there is on the way is a multiple of the least product's last
// bit. Halves' products have none below 2^-48. Brain floats that are 0 or at
// least 2^-56 have none below 2^-126, so nothing of them is denormal either.
import { Tile } from "./amx.js";
import type { Sums } from "./amx.js";
import { OWN, Type, V, W, assemble, createCode, instantiate } from "./wasm.js";
import type { Signature, WasmMemory } from "./wasm.js";

const ROW = 64;
const QUARTERS = [0, 16, 32, 48];

/** Where tiles begin (as bytes: what's added to, by what), rows, and groups a row: whether it was done. */
export type Multiply = (
  d: number,
  a: number,
  b: number,
  m: number,
  k: number,
) => number;

export function createMultiply(
  how: Tile,
  guest: WasmMemory,
  own: WasmMemory,
  shared: boolean,
  /** 5 KiB of `own` that are nobody else's. */
  spare: number,
): Multiply {
  const type: Signature = [Array<Type>(5).fill(Type.I32), [Type.I32]];
  const c = createCode(5);
  const [d, a, b, m, k] = [0, 1, 2, 3, 4];
  const [I32, V128] = [Type.I32, Type.V128];
  const each = <T>(f: (n: number) => T): T[] => [0, 1, 2, 3].map(f);
  const splat = (n: number): void => c.v128([n, n, n, n]);
  /** `f`, with a pointer that goes on by a row until it's been `count` of them. */
  const rows = (at: number, count: number, by: number, f: () => void): void => {
    const end = c.local(I32);
    c.get(at);
    c.get(count);
    c.i32(by);
    c.op(W.I32Mul);
    c.op(W.I32Add);
    c.set(end);
    const loop = c.open(W.Loop);
    f();
    c.get(at);
    c.i32(by);
    c.op(W.I32Add);
    c.tee(at);
    c.get(end);
    c.op(W.I32LtU);
    c.open(W.If);
    c.br(loop);
    c.close();
    c.close();
  };
  const load = (at: number, offset: number): void => {
    c.get(at);
    c.accessVector(V.Load, OWN, offset);
  };
  const store = (at: number, offset: number, v: number): void => {
    c.get(at);
    c.get(v);
    c.accessVector(V.Store, OWN, offset);
  };
  const x = c.local(I32);
  const y = c.local(I32);
  const start = (at: number, from: number): void => {
    c.get(from);
    c.set(at);
  };

  if (how < Tile.Brain) {
    // Of each group's bytes the even ones, and the odd ones, as halves: two
    // products' sum is one instruction then.
    const signs = [
      how === Tile.SignedSigned || how === Tile.SignedUnsigned,
      how === Tile.SignedSigned || how === Tile.UnsignedSigned,
    ];
    const parts = (v: number, signed: boolean, odd: boolean): void => {
      c.get(v);
      if (!odd && signed) {
        c.i32(8);
        c.vector(V.I16x8Shl);
      }
      if (!odd && !signed) {
        splat(0x00ff00ff);
        c.vector(V.And);
      } else {
        c.i32(8);
        c.vector(signed ? V.I16x8ShrS : V.I16x8ShrU);
      }
    };
    const sums = each(() => c.local(V128));
    const [even, odd, v] = [c.local(V128), c.local(V128), c.local(V128)];
    rows(d, m, ROW, () => {
      sums.forEach((s, q) => {
        load(d, QUARTERS[q]);
        c.set(s);
      });
      start(x, a);
      start(y, b);
      rows(y, k, ROW, () => {
        c.get(x);
        c.accessVector(V.Load32Splat, OWN, 0);
        c.set(v);
        parts(v, signs[0], false);
        c.set(even);
        parts(v, signs[0], true);
        c.set(odd);
        sums.forEach((s, q) => {
          load(y, QUARTERS[q]);
          c.set(v);
          c.get(s);
          for (const [n, by] of [even, odd].entries()) {
            parts(v, signs[1], n === 1);
            c.get(by);
            c.vector(V.I32x4DotS);
            c.vector(V.I32x4Add);
          }
          c.set(s);
        });
        c.get(x);
        c.i32(4);
        c.op(W.I32Add);
        c.set(x);
      });
      sums.forEach((s, q) => store(d, QUARTERS[q], s));
      c.get(a);
      c.i32(ROW);
      c.op(W.I32Add);
      c.set(a);
    });
    c.i32(1);
  } else {
    // First both factors as floats: a row's even ones, and then its odd ones.
    const brain = how === Tile.Brain;
    const A = spare;
    const B = spare + 2048;
    const OUT = spare + 4096;
    const odd = c.local(V128);
    const [v, w] = [c.local(V128), c.local(V128)];
    c.v128([0, 0, 0, 0]);
    c.set(odd);
    /** Both halves of words, without their signs, are looked at: `odd` has a bit of whatever isn't plain. */
    const look = (): void => {
      c.get(v);
      splat(0x7fff7fff);
      c.vector(V.And);
      c.tee(w);
      if (brain) {
        // (Too little, but not 0; or too much.)
        splat(0x23802380);
        c.vector(V.I16x8LtS);
        c.get(w);
        c.v128([0, 0, 0, 0]);
        c.vector(V.I16x8Ne);
        c.vector(V.And);
        c.get(w);
        splat(0x7f7f7f7f);
        c.vector(V.I16x8GtS);
        c.vector(V.Or);
      } else {
        splat(0x7bff7bff);
        c.vector(V.I16x8GtS);
      }
      c.get(odd);
      c.vector(V.Or);
      c.set(odd);
    };
    const whole = (upper: boolean): void => {
      c.get(v);
      if (brain) {
        if (upper) {
          splat(0xffff0000 | 0);
          c.vector(V.And);
        } else {
          c.i32(16);
          c.vector(V.I32x4Shl);
        }
        return;
      }
      // (Its exponent is for one with 112 more; the sign's put back.)
      if (!upper) {
        c.i32(16);
        c.vector(V.I32x4Shl);
        c.set(w);
        c.get(w);
      } else c.tee(w);
      splat(0x7fff0000);
      c.vector(V.And);
      c.i32(3);
      c.vector(V.I32x4ShrU);
      splat(0x77800000);
      c.vector(V.F32x4Mul);
      c.get(w);
      splat(0x80000000 | 0);
      c.vector(V.And);
      c.vector(V.Or);
    };
    const spread = (from: number, count: number, to: number): void => {
      start(x, from);
      c.i32(to);
      c.set(y);
      rows(x, count, ROW, () => {
        for (const q of QUARTERS) {
          load(x, q);
          c.set(v);
          look();
          for (const upper of [false, true]) {
            c.get(y);
            whole(upper);
            c.accessVector(V.Store, OWN, q + (upper ? ROW : 0));
          }
        }
        c.get(y);
        c.i32(2 * ROW);
        c.op(W.I32Add);
        c.set(y);
      });
    };
    spread(a, m, A);
    spread(b, k, B);
    c.get(odd);
    c.vector(V.AnyTrue);
    c.seldom();
    c.i32(0);
    c.op(W.Return);
    c.close();

    const evens = each(() => c.local(V128));
    const odds = each(() => c.local(V128));
    const [f, g] = [c.local(V128), c.local(V128)];
    const [to, r] = [c.local(I32), c.local(I32)];
    // (An imaginary part is of one's real and the other's imaginary, and the other way round.)
    const crossed = how === Tile.Imaginary ? ROW : 0;
    c.i32(A);
    c.set(a);
    c.i32(OUT);
    c.set(to);
    start(r, d);
    rows(r, m, ROW, () => {
      for (const s of [...evens, ...odds]) {
        c.v128([0, 0, 0, 0]);
        c.set(s);
      }
      start(x, a);
      c.i32(B);
      c.set(y);
      rows(y, k, 2 * ROW, () => {
        for (const [t, at] of [
          [f, 0],
          [g, ROW],
        ]) {
          c.get(x);
          c.accessVector(V.Load32Splat, OWN, at);
          c.set(t);
        }
        for (const [sums, by, at, what] of [
          [evens, f, crossed, V.F32x4Madd],
          [
            odds,
            g,
            ROW - crossed,
            how === Tile.Real ? V.F32x4Nmadd : V.F32x4Madd,
          ],
        ] as const)
          sums.forEach((s, q) => {
            c.get(by);
            load(y, at + QUARTERS[q]);
            c.get(s);
            c.vector(what);
            c.set(s);
          });
        c.get(x);
        c.i32(4);
        c.op(W.I32Add);
        c.set(x);
      });
      QUARTERS.forEach((at, q) => {
        load(r, at);
        c.tee(v);
        c.get(evens[q]);
        c.get(odds[q]);
        c.vector(V.F32x4Add);
        c.vector(V.F32x4Add);
        c.set(w);
        store(to, at, w);
        // A NaN; or something denormal, before or after.
        c.get(w);
        c.get(w);
        c.vector(V.F32x4Ne);
        for (const n of [v, w]) {
          c.get(n);
          c.vector(V.F32x4Abs);
          splat(0x00800000);
          c.vector(V.F32x4Lt);
          c.get(n);
          c.v128([0, 0, 0, 0]);
          c.vector(V.F32x4Ne);
          c.vector(V.And);
          c.vector(V.Or);
        }
        c.get(odd);
        c.vector(V.Or);
        c.set(odd);
      });
      for (const [p, by] of [
        [a, 2 * ROW],
        [to, ROW],
      ]) {
        c.get(p);
        c.i32(by);
        c.op(W.I32Add);
        c.set(p);
      }
    });
    c.get(odd);
    c.vector(V.AnyTrue);
    c.seldom();
    c.i32(0);
    c.op(W.Return);
    c.close();
    c.i32(OUT);
    c.set(to);
    rows(d, m, ROW, () => {
      for (const q of QUARTERS) {
        c.get(d);
        load(to, q);
        c.accessVector(V.Store, OWN, q);
      }
      c.get(to);
      c.i32(ROW);
      c.op(W.I32Add);
      c.set(to);
    });
    c.i32(1);
  }
  const bytes = assemble({ shared }, [], type, c);
  return instantiate(bytes, { guest, own }) as Multiply;
}

/** The same of doubles, for products of eighths: `spare` has 18 KiB. */
export function createSums(
  guest: WasmMemory,
  own: WasmMemory,
  shared: boolean,
  spare: number,
): Sums {
  const [LEFT, RIGHT, OUT] = [spare, spare + 8192, spare + 16384];
  const type: Signature = [[Type.I32, Type.I32], [Type.I32]];
  const c = createCode(2);
  const [rows, count] = [0, 1];
  const [x, y, end, to] = Array.from({ length: 4 }, () => c.local(Type.I32));
  const by = c.local(Type.V128);
  const all = Array.from({ length: 8 }, () => c.local(Type.V128));
  const go = (n: number, by: number): void => {
    c.get(n);
    c.i32(by);
    c.op(W.I32Add);
    c.set(n);
  };
  c.i32(OUT);
  c.set(to);
  const outer = c.open(W.Loop);
  for (const s of all) {
    c.v128([0, 0, 0, 0]);
    c.set(s);
  }
  // (Rows on the left are 64 doubles long, whatever's used.)
  c.get(to);
  c.i32(OUT);
  c.op(W.I32Sub);
  c.i32(4);
  c.op(W.I32Mul);
  c.set(x);
  c.i32(0);
  c.set(y);
  c.get(count);
  c.i32(128);
  c.op(W.I32Mul);
  c.set(end);
  const inner = c.open(W.Loop);
  c.get(x);
  c.accessVector(V.Load64Splat, OWN, LEFT);
  c.set(by);
  all.forEach((s, q) => {
    c.get(by);
    c.get(y);
    c.accessVector(V.Load, OWN, RIGHT + 16 * q);
    c.vector(V.F64x2Mul);
    c.get(s);
    c.vector(V.F64x2Add);
    c.set(s);
  });
  go(x, 8);
  go(y, 128);
  c.get(y);
  c.get(end);
  c.op(W.I32LtU);
  c.open(W.If);
  c.br(inner);
  c.close();
  c.close();
  all.forEach((s, q) => {
    c.get(to);
    c.get(s);
    c.accessVector(V.Store, OWN, 16 * q);
  });
  go(to, 128);
  c.get(rows);
  c.i32(1);
  c.op(W.I32Sub);
  c.tee(rows);
  c.open(W.If);
  c.br(outer);
  c.close();
  c.close();
  c.i32(0);
  const run = instantiate(assemble({ shared }, [], type, c), { guest, own });
  const part = (at: number, n: number): Float64Array =>
    new Float64Array(own.buffer, at, n);
  return {
    left: part(LEFT, 1024),
    right: part(RIGHT, 1024),
    out: part(OUT, 256),
    run: (m, k) => void run(m, k),
  };
}
