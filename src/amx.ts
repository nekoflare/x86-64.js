// AMX: eight tiles of as many as 16 rows of 64 bytes, and what multiplies
// them. How many rows and bytes each has is in TILECFG, as LDTILECFG was given
// it; what's of a tile outside of that is 0 after whatever writes it.
//
// Matrices are of groups of 4 bytes: of C += A * B, A's rows are C's, B's
// columns are C's, and there are as many groups in A's rows as B has rows.
import { fmaSingle, odd } from "./fma.js";
import type { Insn } from "./insn.js";
import { Access, PAGE } from "./memory.js";
import type { Memory } from "./memory.js";
import {
  FS_BASE,
  GS_BASE,
  TILECFG,
  TILES,
  XMM,
  ZTEMP,
  wordOf,
} from "./state.js";

/** AMX's instructions: those that multiply first (d += s * v), of bytes by what signs they have. */
export const enum Tile {
  SignedSigned,
  SignedUnsigned,
  UnsignedSigned,
  UnsignedUnsigned,
  /** Of brain floats, of halves, and complex ones' parts. */
  Brain,
  Half,
  Real,
  Imaginary,
  /** Of eighths of brain's (E5M2) and of others (E4M3), and one of each. */
  Eighths,
  OtherEighths,
  EighthsOther,
  OthersEighths,
  Load,
  Store,
  Zero,
  Release,
  /** LDTILECFG and STTILECFG. */
  Configure,
  Configured,
  /** A row of a tile to a zmm register (`d`; the row is `imm`, or in `v`): as it is, or from integers to floats, or floats to halves in the upper or lower half of each. */
  Row,
  RowFloats,
  RowHalvesHigh,
  RowHalvesLow,
  RowBrainHigh,
  RowBrainLow,
}
/** The least float that isn't denormal. */
const LEAST = 2 ** -126;
/** What rounds to that, if exponents had no end. */
const NEARLY = LEAST * (1 - 2 ** -25);
const NAN = 0xffc00000 | 0;
const ROWS = 16;
const BYTES = 64;

const flush = (r: number): number =>
  r < LEAST && r > -LEAST ? (r < 0 || Object.is(r, -0) ? -0 : 0) : r;
/** a * b + c, rounded once, and 0 if it's denormal. */
function step(a: number, b: number, c: number): number {
  const r = fmaSingle(a, b, c);
  if (r > LEAST || r < -LEAST || r !== r) return r;
  // (What's only that by being rounded where denormals are is less.)
  if (r === LEAST || r === -LEAST)
    return Math.abs(a * b + c) < NEARLY ? (r < 0 ? -0 : 0) : r;
  return flush(r);
}
const add = (a: number, b: number): number => flush(Math.fround(a + b));

const one = new Float32Array(1);
const bits = new Int32Array(one.buffer);
const numberOf = (n: number): number => {
  bits[0] = n;
  return one[0];
};
const isNaN32 = (n: number): boolean => (n & 0x7fffffff) > 0x7f800000;
/** The same of numbers' bits, as which NaN it is counts: the first there is. */
function stepBits(a: number, b: number, c: number, negative: boolean): number {
  for (const n of [a, b, c]) if (isNaN32(n)) return n | 0x400000;
  const x = numberOf(a);
  const r = step(negative ? -x : x, numberOf(b), numberOf(c));
  if (r !== r) return NAN;
  one[0] = r;
  return bits[0];
}
function addBits(a: number, b: number): number {
  for (const n of [a, b]) if (isNaN32(n)) return n | 0x400000;
  const r = add(numberOf(a), numberOf(b));
  if (r !== r) return NAN;
  one[0] = r;
  return bits[0];
}

/** Half a float, as the bits of a whole one: brain's are its upper half, denormals being 0; IEEE's aren't. */
const ofBrain = (h: number): number =>
  (h & 0x7f80) === 0 ? (h & 0x8000) << 16 : h << 16;
function ofHalf(h: number): number {
  const sign = (h & 0x8000) << 16;
  const e = (h >> 10) & 31;
  const f = h & 1023;
  if (e === 31) return sign | 0x7f800000 | (f << 13) | (f !== 0 ? 0x400000 : 0);
  if (e > 0) return sign | ((e + 112) << 23) | (f << 13);
  one[0] = f * 2 ** -24;
  return sign | bits[0];
}

/** Eighths of floats as numbers, by their bits: with 5 bits of exponent, and infinity; or 4, and none. */
const eighths = (exponent: number): Float64Array =>
  new Float64Array(256).map((_, n) => {
    const m = 7 - exponent;
    const [e, f] = [(n & 127) >> m, n & ((1 << m) - 1)];
    const bias = (1 << (exponent - 1)) - 1;
    const sign = n & 128 ? -1 : 1;
    if (exponent === 5 && e === 31) return f === 0 ? sign * Infinity : NaN;
    if ((n & 127) === 127) return NaN;
    return e === 0
      ? sign * f * 2 ** (1 - bias - m)
      : sign * (f + (1 << m)) * 2 ** (e - bias - m);
  });
const EIGHTHS = eighths(5);
const OTHERS = eighths(4);

/** A float's bits as a half's: denormal ones are 0, halves aren't. */
function toHalf(n: number): number {
  const sign = (n >>> 16) & 0x8000;
  const t = n & 0x7fffffff;
  if (t > 0x7f800000) return sign | 0x7e00 | ((t >> 13) & 0x1ff);
  if (t >= 0x477ff000) return sign | 0x7c00;
  if (t >= 0x38800000) {
    const r = t - (112 << 23);
    return sign | ((r + 0xfff + ((r >> 13) & 1)) >> 13);
  }
  if (t < 0x00800000) return sign;
  const x = numberOf(t) * 2 ** 24;
  const f = Math.floor(x);
  return sign | (x - f > 0.5 || (x - f === 0.5 && f & 1) ? f + 1 : f);
}
/** And as brain's. */
function toBrain(n: number): number {
  const t = n & 0x7fffffff;
  if (t > 0x7f800000) return (n >>> 16) | 0x40;
  if (t < 0x00800000) return (n >>> 16) & 0x8000;
  return ((n >>> 0) + 0x7fff + ((n >>> 16) & 1)) >>> 16;
}

/** Whether a configuration is one there may be. */
function valid(c: Uint8Array): boolean {
  if (c[0] > 1) return false;
  if (c[0] === 0) return true;
  for (let n = 2; n < 64; n++)
    if ((n < 16 || (n >= 32 && n < 48) || n >= 56) && c[n] !== 0) return false;
  for (let t = 0; t < 8; t++) {
    const length = c[16 + 2 * t] | (c[17 + 2 * t] << 8);
    const rows = c[48 + t];
    if (length > BYTES || rows > ROWS || (length === 0) !== (rows === 0))
      return false;
  }
  return true;
}

/** What sums products of doubles: 16 rows of 64 on the left by 64 of 16 on the right, or fewer of both. */
export type Sums = {
  readonly left: Float64Array;
  readonly right: Float64Array;
  readonly out: Float64Array;
  run(rows: number, count: number): void;
};
/** Does one of the products: which, of what (d, a, b), a's rows and groups a row. */
export type Faster = (
  how: Tile,
  d: number,
  a: number,
  b: number,
  m: number,
  k: number,
) => number;
export function createAmx(
  S: Int32Array,
  M: Memory,
  sys: {
    address: (i: Insn) => number;
    /** The upper half of what that gave. */
    high: () => number;
    exception: (vector: number) => never;
    /** A vector register gets 64 bytes, from a word of the state on. */
    store: (r: number, from: number, length: number) => void;
  },
) {
  const { U8 } = M;
  const exception: (vector: number) => never = sys.exception;
  const at = S.byteOffset + 4 * TILES;
  const config = new Uint8Array(S.buffer, S.byteOffset + 4 * TILECFG, 64);
  const tiles = new Uint8Array(S.buffer, at, 8 * ROWS * BYTES);
  const signed = new Int8Array(S.buffer, at, 8 * ROWS * BYTES);
  const words = new Int32Array(S.buffer, at, 2 * ROWS * BYTES);
  const floats = new Float32Array(S.buffer, at, 2 * ROWS * BYTES);

  const lengthOf = (t: number): number =>
    config[16 + 2 * t] | (config[17 + 2 * t] << 8);
  const rowsOf = (t: number): number => config[48 + t];
  /** It's there, and of whole groups. (Without a configuration none is.) */
  function check(t: number): void {
    if (rowsOf(t) === 0 || lengthOf(t) & 3) exception(6);
  }

  // ---------------------------------------------------- memory

  /** An address' halves; and by how much each row's is further. */
  let lo = 0;
  let hi = 0;
  let by = 0;
  let byHi = 0;
  function address(i: Insn): void {
    lo = i.disp;
    hi = i.disp >> 31;
    by = byHi = 0;
    if (i.base >= 0) go(S[wordOf(i.base)], S[wordOf(i.base) + 1]);
    if (i.index < 0) return;
    const at = wordOf(i.index);
    const n = i.scale;
    by = S[at] << n;
    byHi = n === 0 ? S[at + 1] : (S[at + 1] << n) | (S[at] >>> (32 - n));
  }
  function go(l: number, h: number): void {
    const to = (lo + l) | 0;
    hi = (hi + h + (to >>> 0 < lo >>> 0 ? 1 : 0)) | 0;
    lo = to;
  }
  /** Bytes there, from or to where a tile's row is: all of them, or none. */
  function row(i: Insn, from: number, n: number, access: Access): void {
    let l = lo;
    let h = i.a32 ? 0 : hi;
    if (i.seg !== 0) {
      const base = i.seg === 1 ? FS_BASE : GS_BASE;
      l = (lo + S[base]) | 0;
      h = (h + S[base + 1] + (l >>> 0 < lo >>> 0 ? 1 : 0)) | 0;
    }
    const first = Math.min(n, PAGE - (l & (PAGE - 1)));
    const a = M.at(l, h, access);
    const rest = (l + first) | 0;
    const b = first < n ? M.at(rest, rest === 0 ? (h + 1) | 0 : h, access) : 0;
    // (One at a time: they're too few for views of them.)
    const other = b - first;
    if (access === Access.Write) {
      for (let k = 0; k < first; k++) U8[a + k] = tiles[from + k];
      for (let k = first; k < n; k++) U8[other + k] = tiles[from + k];
    } else {
      for (let k = 0; k < first; k++) tiles[from + k] = U8[a + k];
      for (let k = first; k < n; k++) tiles[from + k] = U8[other + k];
    }
  }
  /** Rows of a tile from memory, or to it. What fails goes on at the row it was at. */
  function rows(i: Insn, t: number, access: Access): void {
    check(t);
    const count = rowsOf(t);
    const n = lengthOf(t);
    if (config[1] >= count) exception(6);
    address(i);
    const start = t * ROWS * BYTES;
    if (access === Access.Read) clean(t, config[1], n);
    for (let r = 0; r < count; r++) {
      if (r >= config[1]) {
        row(i, start + r * BYTES, n, access);
        config[1]++;
      }
      go(by, byHi);
    }
    config[1] = 0;
  }
  /** What's outside of so many rows of so many bytes is 0. */
  function clean(t: number, count: number, n: number): void {
    const start = t * ROWS * BYTES;
    if (n < BYTES)
      for (let r = 0; r < count; r++)
        tiles.fill(0, start + r * BYTES + n, start + (r + 1) * BYTES);
    tiles.fill(0, start + count * BYTES, start + ROWS * BYTES);
  }

  // ---------------------------------------------------- multiplying

  type Bytes = Int8Array | Uint8Array;
  /** Of bytes: rows, groups of a row and columns, from where each tile's first word is. */
  const dot =
    (A: Bytes, B: Bytes) =>
    (d: number, a: number, b: number, m: number, k: number, n: number) => {
      for (let r = 0; r < m; r++)
        for (let g = 0; g < k; g++) {
          const from = 4 * (a + 16 * r + g);
          const x = A[from];
          const y = A[from + 1];
          const z = A[from + 2];
          const w = A[from + 3];
          if ((x | y | z | w) === 0) continue;
          let o = 4 * (b + 16 * g);
          for (let to = d + 16 * r, end = to + n; to < end; to++, o += 4)
            words[to] += x * B[o] + y * B[o + 1] + z * B[o + 2] + w * B[o + 3];
        }
    };
  // (By Tile's numbers for them.)
  const dots = [
    dot(signed, signed),
    dot(signed, tiles),
    dot(tiles, signed),
    dot(tiles, tiles),
  ];

  /** The two factors as floats: of halves, 32 a row. */
  const left = new Int32Array(ROWS * 32);
  const right = new Int32Array(ROWS * 32);
  const leftF = new Float32Array(left.buffer);
  const rightF = new Float32Array(right.buffer);
  const sums = new Float32Array(32);
  const sumBits = new Int32Array(sums.buffer);
  function floating(
    how: Tile,
    d: number,
    a: number,
    b: number,
    m: number,
    k: number,
    n: number,
  ): void {
    const brain = how === Tile.Brain;
    const whole = brain ? ofBrain : ofHalf;
    // (An imaginary part is one's real by the other's imaginary, and that.)
    const crossed = how === Tile.Imaginary ? 1 : 0;
    // (And the product of two imaginary ones is less than nothing.)
    const minus = how === Tile.Real;
    const spread = (
      to: Int32Array,
      from: number,
      r: number,
      count: number,
      other: number,
    ): void => {
      for (let x = 0; x < r; x++)
        for (let y = 0; y < count; y++) {
          const w = words[from + 16 * x + (y >> 1)];
          to[32 * x + (y ^ other)] = whole(y & 1 ? w >>> 16 : w & 0xffff);
        }
    };
    spread(left, a, m, 2 * k, 0);
    spread(right, b, k, 2 * n, crossed);
    for (let r = 0; r < m; r++) {
      sums.fill(0);
      for (let g = 0; g < k; g++) {
        const x = leftF[32 * r + 2 * g];
        const y = minus
          ? -leftF[32 * r + 2 * g + 1]
          : leftF[32 * r + 2 * g + 1];
        const from = 32 * g;
        for (let c = 0; c < 2 * n; c += 2) {
          sums[c] = step(x, rightF[from + c], sums[c]);
          sums[c + 1] = step(y, rightF[from + c + 1], sums[c + 1]);
        }
      }
      for (let c = 0; c < n; c++) {
        const to = d + 16 * r + c;
        const v = add(
          brain ? flush(floats[to]) : floats[to],
          add(sums[2 * c], sums[2 * c + 1]),
        );
        if (v === v) floats[to] = v;
        else words[to] = named(r, c, k, words[to], minus);
      }
    }
  }
  /** Something that's a NaN, again: which it is. */
  function named(
    r: number,
    c: number,
    k: number,
    was: number,
    minus: boolean,
  ): number {
    sumBits[0] = sumBits[1] = 0;
    for (let g = 0; g < k; g++)
      for (let h = 0; h < 2; h++)
        sumBits[h] = stepBits(
          left[32 * r + 2 * g + h],
          right[32 * g + 2 * c + h],
          sumBits[h],
          minus && h === 1,
        );
    return addBits(was, addBits(sumBits[0], sumBits[1]));
  }

  /** Whoever may be quicker at it: tmul.ts, with bytes' addresses. 0 if it isn't done. */
  let faster: Faster | null = null;
  let sums8: Sums = {
    left: new Float64Array(1024),
    right: new Float64Array(1024),
    out: new Float64Array(256),
    run(m, k) {
      const { left, right, out } = sums8;
      out.fill(0);
      for (let r = 0; r < 16 * m; r += 16)
        for (let g = 0; g < k; g++) {
          const x = left[4 * r + g];
          for (let c = 0; c < 16; c++) out[r + c] += x * right[16 * g + c];
        }
    },
  };
  /**
   * Eighths' products are summed exactly, and rounded once. A double has all
   * of a sum, unless some numbers are very much more than others.
   */
  function eighth(
    how: Tile,
    d: number,
    a: number,
    b: number,
    m: number,
    k: number,
    n: number,
  ): void {
    const first = how === Tile.Eighths || how === Tile.EighthsOther;
    const second = how === Tile.Eighths || how === Tile.OthersEighths;
    const P = first ? EIGHTHS : OTHERS;
    const Q = second ? EIGHTHS : OTHERS;
    const { left, right, out } = sums8;
    // (Which exponents there are: a bit each. 0's are 1's.)
    let some = 0;
    let others = 0;
    const [shift, by] = [first ? 2 : 3, second ? 2 : 3];
    for (let r = 0; r < m; r++)
      for (let g = 0; g < 4 * k; g++) {
        const e = tiles[4 * (a + 16 * r) + g];
        left[64 * r + g] = P[e];
        if ((e & 127) !== 0) some |= 1 << ((e & 127) >> shift);
      }
    for (let g = 0; g < k; g++)
      for (let c = 0; c < 16; c++)
        for (let h = 0; h < 4; h++) {
          const e = c < n ? tiles[4 * (b + 16 * g + c) + h] : 0;
          right[16 * (4 * g + h) + c] = Q[e];
          if ((e & 127) !== 0) others |= 1 << ((e & 127) >> by);
        }
    // (Those of what isn't a number don't matter: such a sum isn't, either.)
    const span = (bits: number, special: number): number => {
      const u = bits & ~special;
      return u === 0
        ? 0
        : 31 - Math.clz32(u) - Math.max(1, 31 - Math.clz32(u & -u));
    };
    const special = 1 << 31;
    const whole =
      span(some, first ? special : 0) + span(others, second ? special : 0) <=
      38;
    if (whole) sums8.run(m, 4 * k);
    for (let r = 0; r < m; r++)
      for (let c = 0; c < n; c++) {
        const to = d + 16 * r + c;
        let sum = whole
          ? out[16 * r + c]
          : apart(P, Q, 4 * (a + 16 * r), 4 * (b + c), k);
        if (sum - sum !== 0)
          sum = endless(P, Q, 4 * (a + 16 * r), 4 * (b + c), k);
        const v = add(flush(floats[to]), Math.fround(sum));
        if (v === v) floats[to] = v;
        else words[to] = NAN;
      }
  }
  /** One sum of numbers that are far apart: of those of 1 and more, and of the others, a double has all. */
  function apart(
    P: Float64Array,
    Q: Float64Array,
    row: number,
    column: number,
    k: number,
  ): number {
    let more = 0;
    let less = 0;
    for (let g = 0; g < k; g++)
      for (let h = 0; h < 4; h++) {
        const p = P[tiles[row + 4 * g + h]] * Q[tiles[column + 64 * g + h]];
        if (p < 1 && p > -1) less += p;
        else more += p;
      }
    // (So that it's rounded once.)
    return more - more === 0 && less !== 0 ? odd(more, less) : more;
  }
  /** A sum that isn't finite: infinities of both signs are none, unless there's another in the same group. */
  function endless(
    P: Float64Array,
    Q: Float64Array,
    row: number,
    column: number,
    k: number,
  ): number {
    let sum = 0;
    for (let g = 0; g < k; g++) {
      let lost = false;
      for (let h = 0; h < 4; h++) {
        const p = P[tiles[row + 4 * g + h]] * Q[tiles[column + 64 * g + h]];
        if (p !== p) return NaN;
        if (p - p === 0) continue;
        lost = sum === -p;
        sum = lost ? 0 : p;
      }
      if (lost) return NaN;
    }
    return sum;
  }

  /** Where a row is on its way to a vector register. */
  const ROW = XMM + 4 * (ZTEMP + 12);
  function rowOf(i: Insn): void {
    check(i.s);
    const r = (i.v < 0 ? i.imm : S[wordOf(i.v)]) & 15;
    const n = r < rowsOf(i.s) ? lengthOf(i.s) >> 2 : 0;
    config[1] = 0;
    for (let k = 0; k < 16; k++) {
      let w = k < n ? words[16 * (ROWS * i.s + r) + k] : 0;
      if (i.aux === Tile.RowFloats) {
        one[0] = w;
        w = bits[0];
      } else if (i.aux === Tile.RowHalvesHigh) w = toHalf(w) << 16;
      else if (i.aux === Tile.RowHalvesLow) w = toHalf(w);
      else if (i.aux === Tile.RowBrainHigh) w = toBrain(w) << 16;
      else if (i.aux === Tile.RowBrainLow) w = toBrain(w);
      S[ROW + k] = w;
    }
    sys.store(i.d, ROW, 64);
  }

  function multiply(i: Insn): void {
    const { d, s, v } = i;
    if (d === s || d === v || s === v) exception(6);
    check(d);
    check(s);
    check(v);
    const m = rowsOf(d);
    const n = lengthOf(d) >> 2;
    const k = rowsOf(v);
    if (lengthOf(v) >> 2 !== n || rowsOf(s) !== m || lengthOf(s) >> 2 !== k)
      exception(6);
    const [to, a, b] = [16 * ROWS * d, 16 * ROWS * s, 16 * ROWS * v];
    const [p, q, r] = [d, s, v].map((t) => at + t * ROWS * BYTES);
    if (faster === null || faster(i.aux, p, q, r, m, k) === 0) {
      if (i.aux < Tile.Brain) dots[i.aux](to, a, b, m, k, n);
      else if (i.aux >= Tile.Eighths) eighth(i.aux, to, a, b, m, k, n);
      else floating(i.aux, to, a, b, m, k, n);
    }
    clean(d, m, 4 * n);
    config[1] = 0;
  }

  // ---------------------------------------------------- all of them

  const givenWords = new Int32Array(16);
  const given = new Uint8Array(givenWords.buffer);
  /** TILECFG from memory, or to it. */
  function configuration(i: Insn, access: Access): void {
    const from = sys.address(i);
    const up = sys.high();
    if (access === Access.Write) M.writable(from, up, 64);
    for (let n = 0; n < 16; n++) {
      const l = (from + 4 * n) | 0;
      const h = l >>> 0 < from >>> 0 ? (up + 1) | 0 : up;
      if (access === Access.Write) M.write32(l, h, S[TILECFG + n]);
      else givenWords[n] = M.read32(l, h);
    }
  }
  function release(): void {
    config.fill(0);
    tiles.fill(0);
  }

  return {
    hasten(f: Faster, sums: Sums): void {
      faster = f;
      sums8 = sums;
    },
    run(i: Insn): void {
      switch (i.aux as Tile) {
        case Tile.Configure:
          configuration(i, Access.Read);
          if (!valid(given)) exception(13);
          release();
          if (given[0] !== 0) config.set(given);
          return;
        case Tile.Configured:
          return configuration(i, Access.Write);
        case Tile.Release:
          return release();
        case Tile.Load:
          return rows(i, i.d, Access.Read);
        case Tile.Store:
          return rows(i, i.s, Access.Write);
        case Tile.Zero:
          if (rowsOf(i.d) === 0) exception(6);
          clean(i.d, 0, 0);
          config[1] = 0;
          return;
        case Tile.Row:
        case Tile.RowFloats:
        case Tile.RowHalvesHigh:
        case Tile.RowHalvesLow:
        case Tile.RowBrainHigh:
        case Tile.RowBrainLow:
          return rowOf(i);
        default:
          return multiply(i);
      }
    },
    /** TILECFG and the tiles, as XSAVE has them. */
    save(area: Uint8Array, at: number): void {
      area.set(config, at);
      area.set(tiles, at + 64);
    },
    restore(area: Uint8Array, at: number): void {
      const c = area.subarray(at, at + 64);
      if (valid(c) && c[0] !== 0) config.set(c);
      else config.fill(0);
      tiles.set(area.subarray(at + 64, at + 64 + tiles.length));
    },
  };
}
