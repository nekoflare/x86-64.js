// WebAssembly as bytes: as much of it as compiled code (generate.ts) is made
// of, and what of its JavaScript interface is used, which TypeScript only knows
// where there's a DOM.

/** Instructions of one byte. */
export const enum W {
  Unreachable = 0x00,
  Block = 0x02,
  Loop = 0x03,
  If = 0x04,
  Else = 0x05,
  End = 0x0b,
  Br = 0x0c,
  BrTable = 0x0e,
  Return = 0x0f,
  Call = 0x10,
  CallIndirect = 0x11,
  Drop = 0x1a,
  Select = 0x1b,
  LocalGet = 0x20,
  LocalSet = 0x21,
  LocalTee = 0x22,
  I32Load = 0x28,
  I64Load = 0x29,
  I32Load8U = 0x2d,
  I32Load16U = 0x2f,
  I32Store = 0x36,
  I64Store = 0x37,
  F32Store = 0x38,
  F64Store = 0x39,
  I32Store8 = 0x3a,
  I32Store16 = 0x3b,
  I32Const = 0x41,
  I64Const = 0x42,
  F32Const = 0x43,
  F64Const = 0x44,
  I32Eqz = 0x45,
  I32Eq = 0x46,
  I32Ne = 0x47,
  I32LtS = 0x48,
  I32LtU = 0x49,
  I32GtS = 0x4a,
  I32GtU = 0x4b,
  I32LeS = 0x4c,
  I32LeU = 0x4d,
  I32GeS = 0x4e,
  I32GeU = 0x4f,
  I64Eqz = 0x50,
  I64Eq = 0x51,
  I64Ne = 0x52,
  I64LtS = 0x53,
  I64LtU = 0x54,
  I64GtS = 0x55,
  I64GtU = 0x56,
  I64LeS = 0x57,
  I64LeU = 0x58,
  I64GeS = 0x59,
  I64GeU = 0x5a,
  F64Eq = 0x61,
  F64Ne = 0x62,
  F64Lt = 0x63,
  F64Gt = 0x64,
  F64Le = 0x65,
  F64Ge = 0x66,
  I32Clz = 0x67,
  I32Ctz = 0x68,
  I32Popcnt = 0x69,
  I32Add = 0x6a,
  I32Sub = 0x6b,
  I32Mul = 0x6c,
  I32DivS = 0x6d,
  I32DivU = 0x6e,
  I32And = 0x71,
  I32Or = 0x72,
  I32Xor = 0x73,
  I32Shl = 0x74,
  I32ShrS = 0x75,
  I32ShrU = 0x76,
  I32Rotl = 0x77,
  I32Rotr = 0x78,
  I64Clz = 0x79,
  I64Ctz = 0x7a,
  I64Popcnt = 0x7b,
  I64Add = 0x7c,
  I64Sub = 0x7d,
  I64Mul = 0x7e,
  I64DivS = 0x7f,
  I64DivU = 0x80,
  I64And = 0x83,
  I64Or = 0x84,
  I64Xor = 0x85,
  I64Shl = 0x86,
  I64ShrS = 0x87,
  I64ShrU = 0x88,
  I64Rotl = 0x89,
  I64Rotr = 0x8a,
  F32Nearest = 0x90,
  F32Ceil = 0x8d,
  F32Floor = 0x8e,
  F32Trunc = 0x8f,
  F32Sqrt = 0x91,
  F32Add = 0x92,
  F32Sub = 0x93,
  F32Mul = 0x94,
  F32Div = 0x95,
  F32Ne = 0x5c,
  F64Ceil = 0x9b,
  F64Floor = 0x9c,
  F64Trunc = 0x9d,
  F64Nearest = 0x9e,
  F64Sqrt = 0x9f,
  F64Add = 0xa0,
  F64Sub = 0xa1,
  F64Mul = 0xa2,
  F64Div = 0xa3,
  I32WrapI64 = 0xa7,
  I64ExtendI32S = 0xac,
  I64ExtendI32U = 0xad,
  F32ConvertI32S = 0xb2,
  F32ConvertI64S = 0xb4,
  F32DemoteF64 = 0xb6,
  F64ConvertI32S = 0xb7,
  F64ConvertI64S = 0xb9,
  F64PromoteF32 = 0xbb,
  I32Extend8S = 0xc0,
  I32Extend16S = 0xc1,
  I64Extend8S = 0xc2,
  I64Extend16S = 0xc3,
  I64Extend32S = 0xc4,
}

/** Conversions, after 0xfc. */
export const enum Sat {
  I32F64S = 2,
  I64F64S = 6,
}

/** Those of vectors, after 0xfd. */
export const enum V {
  Load = 0,
  Load32Splat = 9,
  Load64Splat = 10,
  Store = 11,
  Const = 12,
  Shuffle = 13,
  Swizzle = 14,
  I8x16Splat = 15,
  I16x8Splat = 16,
  I32x4Splat = 17,
  I64x2Splat = 18,
  F32x4Splat = 19,
  F64x2Splat = 20,
  I8x16ExtractU = 22,
  I8x16Replace = 23,
  I16x8ExtractU = 25,
  I16x8Replace = 26,
  I32x4Extract = 27,
  I32x4Replace = 28,
  I64x2Extract = 29,
  I64x2Replace = 30,
  F32x4Extract = 31,
  F32x4Replace = 32,
  F64x2Extract = 33,
  F64x2Replace = 34,
  I8x16Eq = 35,
  I8x16Ne = 36,
  I8x16LtS = 37,
  I8x16GtS = 39,
  I16x8Eq = 45,
  I16x8Ne = 46,
  I16x8LtS = 47,
  I16x8GtS = 49,
  I32x4Eq = 55,
  I32x4Ne = 56,
  I32x4LtS = 57,
  I32x4GtS = 59,
  F32x4Eq = 65,
  F32x4Ne = 66,
  F32x4Lt = 67,
  F32x4Gt = 68,
  F32x4Le = 69,
  F32x4Ge = 70,
  F64x2Eq = 71,
  F64x2Ne = 72,
  F64x2Lt = 73,
  F64x2Gt = 74,
  F64x2Le = 75,
  F64x2Ge = 76,
  Not = 77,
  And = 78,
  Andnot = 79,
  Or = 80,
  Xor = 81,
  Bitselect = 82,
  AnyTrue = 83,
  Load32Zero = 92,
  Load64Zero = 93,
  F32x4DemoteF64x2 = 94,
  F64x2PromoteF32x4 = 95,
  I8x16Abs = 96,
  I8x16AllTrue = 99,
  I8x16Bitmask = 100,
  I8x16NarrowS = 101,
  I8x16NarrowU = 102,
  F32x4Ceil = 103,
  F32x4Floor = 104,
  F32x4Trunc = 105,
  F32x4Nearest = 106,
  I8x16ShrS = 108,
  I8x16Add = 110,
  I8x16AddSatS = 111,
  I8x16AddSatU = 112,
  I8x16Sub = 113,
  I8x16SubSatS = 114,
  I8x16SubSatU = 115,
  F64x2Ceil = 116,
  F64x2Floor = 117,
  I8x16MinS = 118,
  I8x16MinU = 119,
  I8x16MaxS = 120,
  I8x16MaxU = 121,
  F64x2Trunc = 122,
  I8x16AvgrU = 123,
  I16x8ExtaddU = 125,
  I32x4ExtaddU = 127,
  I16x8Abs = 128,
  I16x8Q15mulr = 130,
  I16x8Bitmask = 132,
  I16x8NarrowS = 133,
  I16x8NarrowU = 134,
  I16x8ExtendLowS = 135,
  I16x8ExtendHighS = 136,
  I16x8ExtendLowU = 137,
  I16x8ExtendHighU = 138,
  I16x8Shl = 139,
  I16x8ShrS = 140,
  I16x8ShrU = 141,
  I16x8Add = 142,
  I16x8AddSatS = 143,
  I16x8AddSatU = 144,
  I16x8Sub = 145,
  I16x8SubSatS = 146,
  I16x8SubSatU = 147,
  F64x2Nearest = 148,
  I16x8Mul = 149,
  I16x8MinS = 150,
  I16x8MinU = 151,
  I16x8MaxS = 152,
  I16x8MaxU = 153,
  I16x8AvgrU = 155,
  I32x4Abs = 160,
  I32x4Bitmask = 164,
  I32x4ExtendLowS = 167,
  I32x4ExtendHighS = 168,
  I32x4ExtendLowU = 169,
  I32x4ExtendHighU = 170,
  I32x4Shl = 171,
  I32x4ShrS = 172,
  I32x4ShrU = 173,
  I32x4Add = 174,
  I32x4Sub = 177,
  I32x4Mul = 181,
  I32x4MinS = 182,
  I32x4MinU = 183,
  I32x4MaxS = 184,
  I32x4MaxU = 185,
  I32x4DotS = 186,
  I32x4ExtmulLowS = 188,
  I32x4ExtmulHighS = 189,
  I32x4ExtmulLowU = 190,
  I32x4ExtmulHighU = 191,
  I64x2Bitmask = 196,
  I64x2ExtendLowS = 199,
  I64x2ExtendHighS = 200,
  I64x2ExtendLowU = 201,
  I64x2ExtendHighU = 202,
  I64x2Shl = 203,
  I64x2ShrS = 204,
  I64x2ShrU = 205,
  I64x2Add = 206,
  I64x2Sub = 209,
  I64x2Eq = 214,
  I64x2GtS = 217,
  I64x2ExtmulLowS = 220,
  I64x2ExtmulLowU = 222,
  F32x4Neg = 225,
  F32x4Abs = 224,
  F32x4Sqrt = 227,
  F32x4Add = 228,
  F32x4Sub = 229,
  F32x4Mul = 230,
  F32x4Div = 231,
  F32x4Pmin = 234,
  F32x4Pmax = 235,
  F64x2Abs = 236,
  F64x2Neg = 237,
  F64x2Sqrt = 239,
  F64x2Add = 240,
  F64x2Sub = 241,
  F64x2Mul = 242,
  F64x2Div = 243,
  F64x2Pmin = 246,
  F64x2Pmax = 247,
  I32x4TruncF32x4S = 248,
  F32x4ConvertI32x4S = 250,
  I32x4TruncF64x2S = 252,
  F64x2ConvertI32x4S = 254,
  // Relaxed ones: a * b + c, and -(a * b) + c, rounded once or twice.
  F32x4Madd = 0x105,
  F32x4Nmadd = 0x106,
  F64x2Madd = 0x107,
  F64x2Nmadd = 0x108,
  // And those that leave open what's done with an index from 16 to 127, or a
  // mask whose lanes aren't all ones or all zeros.
  RelaxedSwizzle = 0x100,
  I8x16Laneselect = 0x109,
  I32x4Laneselect = 0x10b,
  I64x2Laneselect = 0x10c,
}

export const enum Type {
  None = 0x40,
  V128 = 0x7b,
  F64 = 0x7c,
  F32 = 0x7d,
  I64 = 0x7e,
  I32 = 0x7f,
}

/** The two memories: programs', and the CPU's own. */
export const GUEST = 0;
export const OWN = 1;

/** A label: how many blocks were open around it. */
export type Label = number;

export type Signature = [params: Type[], results: Type[]];

function unsigned(out: number[], v: number): void {
  v >>>= 0;
  while (v > 127) {
    out.push((v & 127) | 128);
    v >>>= 7;
  }
  out.push(v);
}
/** A number of 64 bits, by its halves. */
function signed(out: number[], lo: number, hi: number): void {
  for (;;) {
    const b = lo & 127;
    lo = (lo >>> 7) | (hi << 25);
    hi >>= 7;
    if (b & 64 ? (lo & hi) === -1 : (lo | hi) === 0) {
      out.push(b);
      return;
    }
    out.push(b | 128);
  }
}

export type Code = ReturnType<typeof createCode>;

/** One function on its way: its instructions, and its locals after `params` parameters. */
export function createCode(params: number) {
  let out: number[] = [];
  const locals: Type[] = [];
  /** Locals for an instruction's own use, by type: how many are in use. */
  const spare = new Map<Type, { all: number[]; used: number }>();
  let depth = 0;
  /** Where ifs are that are hardly ever taken: engines put what's in them out of the way. */
  const rare: number[] = [];

  const local = (t: Type): number => params + locals.push(t) - 1;
  const op = (w: W): void => {
    out.push(w);
  };
  const index = (w: W, n: number): void => {
    out.push(w);
    unsigned(out, n);
  };
  const vector = (v: V): void => {
    out.push(0xfd);
    unsigned(out, v);
  };
  /** Where an access goes: nothing's said of how it's aligned. */
  const place = (memory: number, offset: number): void => {
    if (memory === 0) out.push(0);
    else out.push(0x40, memory);
    unsigned(out, offset);
  };
  const float = new DataView(new ArrayBuffer(8));
  return {
    /** What's been said since the last `cut`. */
    get out(): number[] {
      return out;
    },
    /** Gives that back, and begins anew: the pieces are put together by who assembles them. */
    cut(): number[] {
      const all = out;
      out = [];
      return all;
    },
    rare,
    locals,
    local,
    /** A local until `release`. */
    temp(t: Type): number {
      let s = spare.get(t);
      if (s === undefined) spare.set(t, (s = { all: [], used: 0 }));
      if (s.used === s.all.length) s.all.push(local(t));
      return s.all[s.used++];
    },
    release(): void {
      for (const s of spare.values()) s.used = 0;
    },
    op,
    vector,
    get: (n: number): void => index(W.LocalGet, n),
    set: (n: number): void => index(W.LocalSet, n),
    tee: (n: number): void => index(W.LocalTee, n),
    i32(v: number): void {
      out.push(W.I32Const);
      signed(out, v | 0, v >> 31);
    },
    i64(lo: number, hi: number): void {
      out.push(W.I64Const);
      signed(out, lo | 0, hi | 0);
    },
    f64(v: number): void {
      out.push(W.F64Const);
      float.setFloat64(0, v, true);
      for (let i = 0; i < 8; i++) out.push(float.getUint8(i));
    },
    /** 16 bytes, by their words. */
    v128(words: number[]): void {
      vector(V.Const);
      for (const w of words)
        out.push(w & 255, (w >>> 8) & 255, (w >>> 16) & 255, w >>> 24);
    },
    shuffle(bytes: number[]): void {
      vector(V.Shuffle);
      out.push(...bytes);
    },
    lane(v: V, n: number): void {
      vector(v);
      out.push(n);
    },
    saturated(s: Sat): void {
      out.push(0xfc, s);
    },
    access(w: W, memory: number, offset: number): void {
      out.push(w);
      place(memory, offset);
    },
    accessVector(v: V, memory: number, offset: number): void {
      vector(v);
      place(memory, offset);
    },
    call: (n: number): void => index(W.Call, n),
    callIndirect(type: number): void {
      index(W.CallIndirect, type);
      out.push(0);
    },

    /** Opens a block, a loop or an if: what `br` finds it by. */
    open(w: W.Block | W.Loop | W.If, result: Type = Type.None): Label {
      out.push(w, result);
      return depth++;
    },
    /** An if that's hardly ever taken. */
    seldom(result: Type = Type.None): void {
      rare.push(out.length);
      out.push(W.If, result);
      depth++;
    },
    otherwise: (): void => op(W.Else),
    close(): void {
      depth--;
      out.push(W.End);
    },
    br: (to: Label): void => index(W.Br, depth - 1 - to),
    /** To a block that's around all there is here, the innermost of those being 0. */
    out_(n: number): void {
      index(W.Br, depth + n);
    },
    table(to: Label[]): void {
      out.push(W.BrTable);
      unsigned(out, to.length - 1);
      for (const l of to) unsigned(out, depth - 1 - l);
    },
    /** Forgets what was said since `out` was so long. */
    truncate(length: number): void {
      out.length = length;
      while (rare.length > 0 && rare[rare.length - 1] >= length) rare.pop();
    },
  };
}

export type Import = { name: string; type: Signature };

/** Memory's limits, for the one who imports it: any. */
export type Limits = { shared: boolean };

/** A module of one function, `run`, which imports two memories and functions, and a table if it says so. */
export function assemble(
  guest: Limits,
  imports: Import[],
  type: Signature,
  { locals, out: body, rare }: Pick<Code, "locals" | "out" | "rare">,
  /** The type of what's in the table, if it's used. */
  table: Signature | null = null,
  /** What's before that body: `rare` counts from where all of it begins. */
  before: number[][] = [],
): Uint8Array {
  const out: number[] = [0, 0x61, 0x73, 0x6d, 1, 0, 0, 0];
  const section = (id: number, f: (s: number[]) => void): void => {
    const s: number[] = [];
    f(s);
    out.push(id);
    unsigned(out, s.length);
    for (const b of s) out.push(b);
  };
  const name = (s: number[], text: string): void => {
    s.push(text.length);
    for (let i = 0; i < text.length; i++) s.push(text.charCodeAt(i));
  };
  const types: Signature[] = [];
  const typeOf = (t: Signature): number => {
    const key = String(t[0]) + ":" + String(t[1]);
    const at = types.findIndex(
      (u) => `${String(u[0])}:${String(u[1])}` === key,
    );
    return at >= 0 ? at : types.push(t) - 1;
  };
  // (The table's is the first: the instruction that uses it says so.)
  if (table !== null) typeOf(table);
  const own = typeOf(type);
  const theirs = imports.map((i) => typeOf(i.type));
  section(1, (s) => {
    unsigned(s, types.length);
    for (const [params, results] of types) {
      s.push(0x60, params.length, ...params, results.length, ...results);
    }
  });
  section(2, (s) => {
    unsigned(s, 2 + imports.length + (table === null ? 0 : 1));
    name(s, "e");
    name(s, "guest");
    s.push(2);
    if (guest.shared) {
      s.push(3, 0);
      unsigned(s, 65536);
    } else s.push(0, 0);
    name(s, "e");
    name(s, "own");
    s.push(2, 0, 0);
    if (table !== null) {
      name(s, "e");
      name(s, "table");
      s.push(1, 0x70, 0, 0);
    }
    imports.forEach((i, n) => {
      name(s, "e");
      name(s, i.name);
      s.push(0);
      unsigned(s, theirs[n]);
    });
  });
  section(3, (s) => {
    s.push(1);
    unsigned(s, own);
  });
  section(7, (s) => {
    s.push(1);
    name(s, "run");
    s.push(0);
    unsigned(s, imports.length);
  });
  const code: number[] = [];
  const groups: [number, Type][] = [];
  for (const t of locals) {
    const last = groups[groups.length - 1];
    if (last !== undefined && last[1] === t) last[0]++;
    else groups.push([1, t]);
  }
  unsigned(code, groups.length);
  for (const [n, t] of groups) {
    unsigned(code, n);
    code.push(t);
  }
  // (Engines that don't know it pass over it.)
  if (rare.length > 0)
    section(0, (s) => {
      name(s, "metadata.code.branch_hint");
      s.push(1);
      unsigned(s, imports.length);
      unsigned(s, rare.length);
      for (const at of rare) {
        unsigned(s, code.length + at);
        s.push(1, 0);
      }
    });
  // (The code is most of it: that's not copied by the byte.)
  const parts = [code, ...before, body];
  const length = parts.reduce((n, p) => n + p.length, 1);
  const size: number[] = [1];
  unsigned(size, length);
  out.push(10);
  unsigned(out, size.length + length);
  parts.unshift(out, size);
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 1));
  let at = 0;
  for (const p of parts) {
    all.set(p, at);
    at += p.length;
  }
  all[at] = W.End;
  return all;
}

// ---------------------------------------------------- JavaScript's side of it

export type WasmMemory = { readonly buffer: ArrayBufferLike };
export type WasmTable = {
  readonly length: number;
  grow(by: number): number;
  set(at: number, f: unknown): void;
};
type Interface = {
  Module: new (bytes: Uint8Array) => object;
  Instance: new (
    module: object,
    imports: { e: { [name: string]: unknown } },
  ) => { readonly exports: { [name: string]: unknown } };
  Memory: new (limits: { initial: number; maximum?: number }) => WasmMemory;
  Table: new (limits: { element: "anyfunc"; initial: number }) => WasmTable;
};
/** What the engine has of it; undefined if it has none. */
export const wasm = (): Interface | undefined =>
  (globalThis as unknown as { WebAssembly?: Interface }).WebAssembly;

export function instantiate(
  bytes: Uint8Array,
  e: { [name: string]: unknown },
): (...a: number[]) => number {
  const { Module, Instance } = wasm()!;
  return new Instance(new Module(bytes), { e }).exports.run as (
    ...a: number[]
  ) => number;
}
