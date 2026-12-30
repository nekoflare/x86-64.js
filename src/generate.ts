// Compiles a region (see translate.ts, which finds it) to WebAssembly. It
// becomes one function, as it does in JavaScript, but of what WebAssembly has
// and JavaScript hasn't:
//
// - A register is one 64-bit integer, a local. Of its upper half only that
//   it's 0 is ever known, which spares addresses a check.
// - Vector registers are locals of 128 bits, two of them for a ymm, and most of
//   their instructions one or two of WebAssembly's.
// - Memory needn't be aligned: an access is done at once if it's all on one
//   page that the maps have. If it isn't, a function does it, and the region
//   goes on; only what that can't do either is the interpreter's.
//
// Flags are what they came of, as they are in JavaScript, in locals of their own.
// A result that's a NaN, whose bits WebAssembly leaves open, is sse.ts's.
import {
  ends,
  goesOut,
  onlyOne,
  reads,
  stops,
  vexWrites,
  writes,
} from "./blocks.js";
import type { Block } from "./blocks.js";
import {
  AF,
  Alu,
  CF,
  Cc,
  HIGH,
  IMM,
  MEM,
  OF,
  Op,
  PF,
  RIP,
  SF,
  Shift,
  ZF,
} from "./insn.js";
import type { Apx, Insn } from "./insn.js";
import { Tile } from "./amx.js";
import { Mask, bytesOf } from "./evex.js";
import { EDGE, PAGE } from "./memory.js";
import { upperImmediate } from "./sse.js";
import { Sse, Whole } from "./sseops.js";
import {
  FLAG_A,
  FLAG_B,
  FLAG_KIND,
  FLAG_R,
  FS_BASE,
  FUEL,
  GS_BASE,
  KIND_SIZE,
  KREG,
  Kind,
  MXCSR,
  PC,
  RAX,
  RBP,
  RCX,
  RDX,
  RSP,
  TEMP,
  UPPERS,
  UPPER_HALF,
  WORDS,
  XMM,
  Z16,
  ZHI,
  ZTEMP,
  ZUPPERS,
  GTEMP,
  wordOf,
} from "./state.js";
import { GUEST, OWN, Sat, Type, V, W, assemble, createCode } from "./wasm.js";
import type { Import, Label, Signature } from "./wasm.js";

/** Where things are in the CPU's own memory, in bytes. The state's words come first. */
export const enum Own {
  /** 32 bytes on their way to or from memory that isn't reached at once: of the state, in slots nobody else has. */
  Spare = 4 * (XMM + 4 * 24),
  /** The same for 64 bytes. */
  Wide = 4 * (XMM + 4 * ZTEMP),
  /** Which region was entered last. */
  Last = 4 * WORDS,
  /** 18 KiB for tmul.ts. */
  Tiles = 1 << 17,
  /** How often each region is still entered before it's looked at again. */
  Left = 1 << 18,
  /** What was entered last: addresses, and regions' numbers. */
  Entries = 1 << 19,
  /** memory.ts's maps. */
  Read = 1 << 20,
  Write = 5 << 20,
  Size = 9 << 20,
}

/** Slots of the state for what sse.ts's functions are given, and give back: nobody else's. */
const GIVEN = 22;
const OTHER = 23;

/** About how many instructions run before a loop is left: V8 puts its better code in place only where a function begins. */
const LAP = 100000;
/** How often an instruction is left to the interpreter before it's called for it, when the region is made again. */
const SOME = 4;

const { None, I32, I64, F64, V128 } = {
  None: Type.None,
  I32: Type.I32,
  I64: Type.I64,
  F64: Type.F64,
  V128: Type.V128,
} as const;

/**
 * How far apart accesses by way of the same register may be to be looked up
 * at once: the more, the more often that's not all on one page.
 */
const SPAN = 512;
/** How far a register may go each time round a loop for what's by way of it to be a `Stream`. */
const STRIDE = 512;
/** How many instructions a loop with streams may have for each time it would look something up: in longer ones that's little of the work. */
const SPARSE = 32;

/** The functions there are for it: see machine.ts. */
const IMPORTS: { [name: string]: Signature } = {
  read: [[I32, I32, I32], [I32]],
  write: [[I32, I32, I32], [I32]],
  readAll: [[I32, I32, I32], [I32]],
  writeAll: [[I32, I32, I32], [I32]],
  reach: [[I32, I32, I32], [I32]],
  perform: [[I32, I32], [I32]],
  condition: [[I32], [I32]],
  flags: [[], [I32]],
  went: [[I32, I32], []],
  sse: [[I32, I32, I32, I32], []],
  whole: [[I32, I32, I32, I32, I32], []],
  fma: [[I32, I32, I32, I32, I32], []],
};
/** A region's function: of the address its page is at, whether that's all for now (see `Made`). */
export const REGION: Signature = [[I32], [I32]];

export type Made = {
  bytes: Uint8Array;
  /** The names of the functions it's to be given. */
  imports: string[];
  /** The interpreter's instructions: which, and how far from the page they are. */
  performed: { i: Insn; at: number }[];
  /** Jumps that may go to where none did, and where those are. */
  jumps: { i: Insn; at: number }[];
  /**
   * Where it's left to the interpreter: it gives back the number of that from 1
   * on; 0 if it went somewhere, -1 if an instruction it had done failed, or wrote over code.
   */
  places: { i: Insn; knew: boolean }[];
};

/** Something that says what leaves a value on the stack, as often as it's asked. */
type Value = () => void;
/** The same, of a half of a vector (0, 1). */
type Vector = (half: number) => void;

/**
 * What arithmetic came to, which may be a NaN: that has to be made by sse.ts
 * then, which knows whose bits it has. What's made of a NaN is one, too, so
 * it's enough to look at what came last of all, before anybody else gets it:
 * if there is one, all of them are made again, one after another.
 */
type Result = {
  /** Of one number only, which is in `out` alone, `rest` being what's above it; doubles, or floats. */
  one: boolean;
  long: boolean;
  out: number;
  rest: Source;
  /** An infinity is looked at, too: it may be of a division by 0. */
  finite: boolean;
  /** Something later is a NaN if this is. */
  covered: boolean;
  /** Leaves 16 bytes on the stack that are right whatever they are. */
  again: Value;
};
/** 16 bytes: such a result, or a local that stays what it is until they're looked at. */
type Source = Result | number;

type Flags =
  /** In the state. */
  | { at: "state" }
  /** Nobody asks. */
  | { at: "nowhere" }
  /** What they came of, in locals: `plain` without a carry in; `late`: the result is still to be worked out. */
  | { at: "came"; kind: Kind; size: number; plain: boolean; late: boolean }
  /** Packed, as EFLAGS has them. */
  | { at: "packed" }
  /** Of two floats that were compared. */
  | { at: "floats" };

/** What's known where a block begins, and what it does. */
type About = {
  seen: boolean;
  /** Registers whose upper halves are 0; vectors whose are. */
  zero: number;
  bare: number;
  /** Registers and vectors (upper halves from bit 16 on) that the state hasn't as they are. */
  dirty: number;
  vdirty: number;
  /** Those it reads as they are where it begins, those it sets, those that are read there or later. */
  asks: number;
  sets: number;
  needs: number;
  vasks: number;
  vsets: number;
  vneeds: number;
};

/** What an address is of, but for what's added: base + (index << scale); or RIP, for the page the region is at. */
type Way = { base: number; index: number; scale: number };
/** What a block does that says which accesses are near each other, in order. */
type Event =
  /** A register (all, below 0) gets something else, or goes on by so much. */
  | { is: "set"; r: number; by: number | null }
  /** Memory, by way of registers, or (null) of what else there is. */
  | {
      is: "access";
      way: Way | null;
      disp: number;
      size: number;
      write: boolean;
      aligned: boolean;
    };
/**
 * Accesses near each other: where the first byte of them all is, in a local, is
 * found out at the first; it's below 0 if they aren't all to be done so.
 */
type Window = {
  local: number;
  size: number;
  write: boolean;
  /** Where in it something is that has to be aligned to 16 bytes; or -1. */
  aligned: number;
  /** The first access and the last, by their numbers in the block. */
  first: number;
  last: number;
  /** What says where it is, if that needn't be looked up. */
  stream: Stream | undefined;
};
/**
 * Accesses in a loop by way of registers that go on by the same each time
 * round, or stay as they are: how often it can go round until one of them is on
 * another page is known where it begins. They're looked up there, all at once,
 * and again when it has gone round that often: until then where something is is
 * its address and `delta`. If it isn't there, that comes to less than 0.
 */
type Stream = {
  delta: number;
  way: Way;
  write: boolean;
  /** Where the first byte is and where the last one ends, from what the registers are where the loop begins, the first time. */
  from: number;
  to: number;
  /** How much more and how much less that may be each time round. */
  up: number;
  down: number;
  /** Where something is that has to be aligned to 16 bytes; or -1. */
  aligned: number;
};
/** A loop with some of them. */
type Round = {
  streams: Stream[];
  /** The least fuel it takes to go round. */
  cost: number;
};
/** An access that's in one, and where. */
type Seat = { window: Window; at: number };

const sizeIndex = (size: number): number =>
  size === 8 ? 3 : size === 4 ? 2 : size - 1;

/** Bytes for `shuffle`, by which words they are: 0-3 of the first, 4-7 of the second. */
const words = (...n: number[]): number[] =>
  n.flatMap((k) => [0, 1, 2, 3].map((b) => 4 * k + b));
const halves = (...n: number[]): number[] =>
  n.flatMap((k) => [2 * k, 2 * k + 1]);

/** Operations of two vectors that WebAssembly has as they are: d = d op s. */
const SAME: { [op: number]: V } = {
  [Sse.And]: V.And,
  [Sse.Or]: V.Or,
  [Sse.Xor]: V.Xor,
  [Sse.Packsswb]: V.I8x16NarrowS,
  [Sse.Packuswb]: V.I8x16NarrowU,
  [Sse.Packssdw]: V.I16x8NarrowS,
  [Sse.Packusdw]: V.I16x8NarrowU,
  [Sse.Pcmpgtb]: V.I8x16GtS,
  [Sse.Pcmpgtw]: V.I16x8GtS,
  [Sse.Pcmpgtd]: V.I32x4GtS,
  [Sse.Pcmpgtq]: V.I64x2GtS,
  [Sse.Pcmpeqb]: V.I8x16Eq,
  [Sse.Pcmpeqw]: V.I16x8Eq,
  [Sse.Pcmpeqd]: V.I32x4Eq,
  [Sse.Pcmpeqq]: V.I64x2Eq,
  [Sse.Paddb]: V.I8x16Add,
  [Sse.Paddw]: V.I16x8Add,
  [Sse.Paddd]: V.I32x4Add,
  [Sse.Paddq]: V.I64x2Add,
  [Sse.Psubb]: V.I8x16Sub,
  [Sse.Psubw]: V.I16x8Sub,
  [Sse.Psubd]: V.I32x4Sub,
  [Sse.Psubq]: V.I64x2Sub,
  [Sse.Paddsb]: V.I8x16AddSatS,
  [Sse.Paddsw]: V.I16x8AddSatS,
  [Sse.Paddusb]: V.I8x16AddSatU,
  [Sse.Paddusw]: V.I16x8AddSatU,
  [Sse.Psubsb]: V.I8x16SubSatS,
  [Sse.Psubsw]: V.I16x8SubSatS,
  [Sse.Psubusb]: V.I8x16SubSatU,
  [Sse.Psubusw]: V.I16x8SubSatU,
  [Sse.Pminub]: V.I8x16MinU,
  [Sse.Pminsb]: V.I8x16MinS,
  [Sse.Pminsw]: V.I16x8MinS,
  [Sse.Pminuw]: V.I16x8MinU,
  [Sse.Pminsd]: V.I32x4MinS,
  [Sse.Pminud]: V.I32x4MinU,
  [Sse.Pmaxub]: V.I8x16MaxU,
  [Sse.Pmaxsb]: V.I8x16MaxS,
  [Sse.Pmaxsw]: V.I16x8MaxS,
  [Sse.Pmaxuw]: V.I16x8MaxU,
  [Sse.Pmaxsd]: V.I32x4MaxS,
  [Sse.Pmaxud]: V.I32x4MaxU,
  [Sse.Pavgb]: V.I8x16AvgrU,
  [Sse.Pavgw]: V.I16x8AvgrU,
  [Sse.Pmullw]: V.I16x8Mul,
  [Sse.Pmulld]: V.I32x4Mul,
  [Sse.Pmaddwd]: V.I32x4DotS,
};
/** What some of them make of a register and itself, whatever it has: each word of it. */
const ITSELF: { [op: number]: number } = {
  [Sse.Xor]: 0,
  [Sse.Andn]: 0,
  [Sse.Psubb]: 0,
  [Sse.Psubw]: 0,
  [Sse.Psubd]: 0,
  [Sse.Psubq]: 0,
  [Sse.Pcmpgtb]: 0,
  [Sse.Pcmpgtw]: 0,
  [Sse.Pcmpgtd]: 0,
  [Sse.Pcmpgtq]: 0,
  [Sse.Pcmpeqb]: -1,
  [Sse.Pcmpeqw]: -1,
  [Sse.Pcmpeqd]: -1,
  [Sse.Pcmpeqq]: -1,
};
/** Shuffles of d and s that are always the same. */
const SHUFFLES: { [op: number]: number[] } = {
  [Sse.Unpcklps]: words(0, 4, 1, 5),
  [Sse.Punpckldq]: words(0, 4, 1, 5),
  [Sse.Unpckhps]: words(2, 6, 3, 7),
  [Sse.Punpckhdq]: words(2, 6, 3, 7),
  [Sse.Unpcklpd]: words(0, 1, 4, 5),
  [Sse.Punpcklqdq]: words(0, 1, 4, 5),
  [Sse.Unpckhpd]: words(2, 3, 6, 7),
  [Sse.Punpckhqdq]: words(2, 3, 6, 7),
  [Sse.Punpcklwd]: halves(0, 8, 1, 9, 2, 10, 3, 11),
  [Sse.Punpckhwd]: halves(4, 12, 5, 13, 6, 14, 7, 15),
  [Sse.Punpcklbw]: [0, 1, 2, 3, 4, 5, 6, 7].flatMap((n) => [n, n + 16]),
  [Sse.Punpckhbw]: [8, 9, 10, 11, 12, 13, 14, 15].flatMap((n) => [n, n + 16]),
};
/** Those of s alone. */
const MOVES: { [op: number]: number[] } = {
  [Sse.Movddup]: words(0, 1, 0, 1),
  [Sse.Movsldup]: words(0, 0, 2, 2),
  [Sse.Movshdup]: words(1, 1, 3, 3),
};
/** Elements made longer ones: each step of it, of the lower half and the upper. */
const LONGER: { [name: string]: [low: V, high: V][] } = {
  signed: [
    [V.I16x8ExtendLowS, V.I16x8ExtendHighS],
    [V.I32x4ExtendLowS, V.I32x4ExtendHighS],
    [V.I64x2ExtendLowS, V.I64x2ExtendHighS],
  ],
  unsigned: [
    [V.I16x8ExtendLowU, V.I16x8ExtendHighU],
    [V.I32x4ExtendLowU, V.I32x4ExtendHighU],
    [V.I64x2ExtendLowU, V.I64x2ExtendHighU],
  ],
};
/** Which steps those are for pmovsx's and pmovzx's six: bw, bd, bq, wd, wq, dq. */
const STEPS = [
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 3],
  [2, 3],
];

/** An operation's four forms: packed (singles, doubles), and of one number. */
type Forms = [ps: V, pd: V, ss: W, sd: W];
const ARITHMETIC: { [op: number]: Forms } = {
  [Sse.Addps]: [V.F32x4Add, V.F64x2Add, W.F32Add, W.F64Add],
  [Sse.Subps]: [V.F32x4Sub, V.F64x2Sub, W.F32Sub, W.F64Sub],
  [Sse.Mulps]: [V.F32x4Mul, V.F64x2Mul, W.F32Mul, W.F64Mul],
  [Sse.Divps]: [V.F32x4Div, V.F64x2Div, W.F32Div, W.F64Div],
};
const ROOT: Forms = [V.F32x4Sqrt, V.F64x2Sqrt, W.F32Sqrt, W.F64Sqrt];
/** Whether it's of what's a NaN wherever an operand is one: see `Result`. */
const passesOn = (what: Sse): boolean =>
  ARITHMETIC[what & ~3] !== undefined ||
  (what & ~3) === Sse.Sqrtps ||
  what === Sse.Cvtss2sd ||
  what === Sse.Cvtsd2ss;
/** How many results there may be that nobody has looked at yet: each is made again wherever a region may be left. */
const UNSEEN = 8;

/** Whether it's about vectors, and which of those it changes, if any. */
const ofVectors = (i: Insn): boolean => i.op >= Op.XMov && i.op <= Op.VZero;
function changesGeneral(i: Insn): boolean {
  if (i.op === Op.Amx) return false;
  if (!ofVectors(i)) return true;
  switch (i.op) {
    case Op.XToG:
    case Op.XToInt:
    case Op.XMask:
    case Op.Pextrw:
    case Op.XExtract:
    case Op.XStrings:
      return true;
  }
  return false;
}
/** Bits of the vectors' halves the interpreter changes when it does it. */
function changesVectors(i: Insn): number {
  const both = (r: number): number => (r < 16 ? 0x10001 << r : 0);
  switch (i.op) {
    case Op.Fxrstor:
    case Op.Xrstor:
    case Op.VZero:
    case Op.Evex:
      return -1;
    case Op.Amx:
      return i.aux >= Tile.Row ? -1 : 0;
  }
  if (!ofVectors(i)) return 0;
  if (i.op === Op.VGather) return both(i.d) | both(i.v);
  if (i.op === Op.XStrings) return both(0);
  return changesGeneral(i) ? 0 : both(i.d);
}

export function generate(
  /** Whether what AVX writes has something above it to be made 0: see state.ts's ZUPPERS. */
  careful: boolean,
  entry: number,
  roots: Block[],
  order: Block[],
  blocks: Map<number, Block>,
  /** Flags that may be read from an address on. */
  wanted: (pc: number) => number,
  /** Where in their memory the programs' begins; whether that's shared. */
  guest: { offset: number; shared: boolean },
  /** Whether the engine's a * b + c is rounded once. */
  fused: boolean,
  /** Whether it has relaxed shuffles and choices. */
  relaxed: boolean,
): Made {
  const first = roots[0];
  const page = entry & -PAGE;
  const several = roots.length > 1;
  const loops = several || order.some((b) => b.loop);
  const c = createCode(1);
  /** The address its page is at. */
  const BASE = 0;

  // ---------------------------------------------------- what's kept where

  const target = c.local(I64);
  const place = c.local(I32);
  const flagKind = c.local(I32);
  // (What a loop with streams has until those are looked up again; the rest of it.)
  const fuel = c.local(I32);
  const reserve = c.local(I32);
  const root = c.local(I32);
  const far = c.local(I64);
  // Flags' operands and result, of 8 bytes and of less; those that are packed
  // are in the first of the latter.
  const [a8, b8, r8] = [c.local(I64), c.local(I64), c.local(I64)];
  const [a4, b4, r4] = [c.local(I32), c.local(I32), c.local(I32)];
  const [ax, bx] = [c.local(F64), c.local(F64)];
  const locals: number[] = [];
  /** The local a register is in. */
  const general = (r: number): number => (locals[r] ??= c.local(I64));
  /** Its bit; none for the one that only APX's forms have, while they're done. */
  const bitOf = (r: number): number => (r < 32 ? 1 << r : 0);
  const vectors: number[] = [];

  const imports: Import[] = [];
  const call = (name: string): void => {
    let n = imports.findIndex((i) => i.name === name);
    if (n < 0) n = imports.push({ name, type: IMPORTS[name] }) - 1;
    c.call(n);
  };

  // What's so where code is being made: see `About`.
  let zero = 0;
  let bare = 0;
  let dirty = 0;
  let vdirty = 0;
  let flags: Flags = { at: "state" };
  let asks = 0;
  let sets = 0;
  let vasks = 0;
  let vsets = 0;
  /** All it has anything to do with. */
  let used = 0;

  let insn!: Insn;
  let pc = 0;
  /** Flags read after the instruction; and at it. */
  let live = 0;
  let before = 0;
  /** It's only about what's known: what's said is forgotten. */
  let measuring = true;

  const performed: Made["performed"] = [];
  const jumps: Made["jumps"] = [];
  const places: Made["places"] = [];
  /** The ends there are: which registers each puts into the state. */
  const exits: { dirty: number; vdirty: number }[] = [];

  const { get: from, i32, i64, op, vector } = c;
  const temp = c.temp;
  /** What's on the stack, in a local until the instruction is done. */
  function keep(t: Type): number {
    const n = temp(t);
    c.set(n);
    return n;
  }

  // ---------------------------------------------------- registers

  const get = (r: number): void => {
    const bit = bitOf(r);
    used |= bit;
    asks |= bit & ~sets;
    from(general(r));
  };
  const get4 = (r: number): void => {
    get(r);
    op(W.I32WrapI64);
  };
  /** What's on the stack is a register's now: whether its upper half is known to be 0, and how much more it is than before, if that's known. */
  function set(r: number, small: boolean, by: number | null = null): void {
    const bit = bitOf(r);
    bytes &= ~bit;
    if (measuring && bit !== 0) log.push({ is: "set", r, by });
    c.set(general(r));
    used |= bit;
    dirty |= bit;
    sets |= bit;
    zero = small ? zero | bit : zero & ~bit;
  }
  /** What's on the stack, of that size, is a register's now. */
  function setSized(
    r: number,
    size: number,
    small = false,
    by: number | null = null,
    /** Whether it's 0 above its size already. */
    clean = false,
  ): void {
    if (size === 8) return set(r, small, by);
    if (size === 4) {
      op(W.I64ExtendI32U);
      return set(r, true);
    }
    const high = r >= HIGH && size === 1;
    const to = high ? r - HIGH : r;
    if (!clean) {
      i32(size === 2 ? 65535 : 255);
      op(W.I32And);
    }
    if (size === 1 && !high) c.tee(byteOf(r));
    if (high) {
      i32(8);
      op(W.I32Shl);
    }
    op(W.I64ExtendI32U);
    get(to);
    i64(size === 2 ? ~65535 : high ? ~0xff00 : ~255, -1);
    op(W.I64And);
    op(W.I64Or);
    set(to, (zero & bitOf(to)) !== 0);
    if (size === 1 && !high) bytes |= bitOf(r);
  }
  /** A register, as an operand of a size: clean above that, but of 4 bytes and more. */
  function register(r: number, size: number): void {
    if (size === 8) return get(r);
    const high = r >= HIGH && size === 1;
    if (size === 1 && !high && bytes & bitOf(r)) return from(byteOf(r));
    get4(high ? r - HIGH : r);
    if (size === 4) return;
    if (high) {
      i32(8);
      op(W.I32ShrU);
    }
    i32(size === 2 ? 65535 : 255);
    op(W.I32And);
  }

  /** Registers whose lowest byte is in a local of its own, too: what's set as a byte is mostly read as one. */
  let bytes = 0;
  const lowest8: number[] = [];
  const byteOf = (r: number): number => (lowest8[r] ??= c.local(I32));

  /** The local a vector's half is in: a register's number, or that and `UPPER_HALF`. */
  const slot = (x: number): number => (vectors[x] ??= c.local(V128));
  const vbit = (x: number): number => (x < 16 ? 1 << x : 1 << (x - 16));
  const getV = (x: number): void => {
    const r = held.get(x);
    if (r !== undefined) return full(r);
    vasks |= vbit(x) & ~vsets;
    from(slot(x));
  };
  const setV = (x: number): void => {
    c.set(slot(x));
    held.delete(x);
    changed(x);
  };
  const changed = (x: number): void => {
    slot(x);
    vdirty |= vbit(x);
    vsets |= vbit(x);
    if (x >= UPPER_HALF) bare &= ~vbit(x - UPPER_HALF);
  };
  const same = (word: number): void => c.v128([word, word, word, word]);
  const nothing = (): void => same(0);
  /** What's above 16 bytes of a register is 0. */
  function clear(x: number): void {
    if ((bare >> x) & 1) return;
    nothing();
    setV(x + UPPER_HALF);
    bare |= 1 << x;
  }

  // Results that nobody has looked at yet.

  const unseen: Result[] = [];
  /** Registers that have one of them, which their own locals don't yet. */
  const held = new Map<number, Result>();
  /** Locals that are nobody else's until they've been looked at. */
  const lasting = new Map<Type, { all: number[]; used: number }>();
  /** What's on the stack, in one of those. */
  function last(t: Type): number {
    let s = lasting.get(t);
    if (s === undefined) lasting.set(t, (s = { all: [], used: 0 }));
    if (s.used === s.all.length) s.all.push(c.local(t));
    const n = s.all[s.used++];
    c.set(n);
    return n;
  }
  function full(s: Source): void {
    if (typeof s === "number") return from(s);
    if (!s.one) return from(s.out);
    full(s.rest);
    from(s.out);
    c.lane(s.long ? V.F64x2Replace : V.F32x4Replace, 0);
  }
  /** Its lower number. */
  function lowest(s: Source, long: boolean): void {
    if (typeof s !== "number" && s.one && s.long === long) return from(s.out);
    full(s);
    c.lane(long ? V.F64x2Extract : V.F32x4Extract, 0);
  }
  /** What a register has now. */
  function source(x: number): Source {
    const r = held.get(x);
    if (r !== undefined) return r;
    getV(x);
    return last(V128);
  }
  /** An instruction's operand, each half of it that's asked for. */
  function sources(i: Insn, halves: number[]): Source[] {
    if (i.s !== MEM) return halves.map((n) => source(i.s + n * UPPER_HALF));
    const s = operand(i);
    return halves.map((n) => {
      s(n);
      return last(V128);
    });
  }
  /** What's on the stack is a result, which is a NaN if one of `of` is. */
  function pend(
    one: boolean,
    long: boolean,
    finite: boolean,
    of: Source[],
    rest: Source,
    again: Value,
  ): Result {
    for (const s of of)
      if (typeof s !== "number" && s.one === one && s.long === long)
        s.covered = true;
    const out = last(one ? (long ? F64 : Type.F32) : V128);
    // (What's below its own number is nobody's.)
    while (typeof rest !== "number" && rest.one && (long || !rest.long))
      rest = rest.rest;
    const r = { one, long, out, rest, finite, covered: false, again };
    unseen.push(r);
    return r;
  }
  function holds(x: number, r: Result): void {
    changed(x);
    held.set(x, r);
  }
  /** There's room for so many more. */
  function room(n: number): void {
    if (unseen.length + n > UNSEEN) settle();
  }
  /** Looks at them, and puts them where their registers are. */
  function look(): void {
    const ends = unseen.filter((r) => r.finite || !r.covered);
    /** Whether there's a NaN among them, or an infinity where there mustn't be: their sum is one then. */
    const any = (one: boolean, long: boolean): boolean => {
      const all = ends.filter((r) => r.one === one && r.long === long);
      if (all.length === 0) return false;
      const pick = (ss: W, sd: W, ps: V, pd: V): void => {
        if (one) op(long ? sd : ss);
        else vector(long ? pd : ps);
      };
      all.forEach((r, n) => {
        from(r.out);
        if (r.finite) {
          from(r.out);
          pick(W.F32Sub, W.F64Sub, V.F32x4Sub, V.F64x2Sub);
        }
        if (n > 0) pick(W.F32Add, W.F64Add, V.F32x4Add, V.F64x2Add);
      });
      const t = c.temp(one ? (long ? F64 : Type.F32) : V128);
      c.tee(t);
      from(t);
      pick(W.F32Ne, W.F64Ne, V.F32x4Ne, V.F64x2Ne);
      return true;
    };
    const doubles = any(false, true);
    const floats = any(false, false);
    if (doubles && floats) vector(V.Or);
    let some = doubles || floats;
    if (some) vector(V.I32x4Bitmask);
    for (const long of [true, false]) {
      if (!any(true, long)) continue;
      if (some) op(W.I32Or);
      some = true;
    }
    c.seldom();
    for (const r of unseen) {
      r.again();
      if (r.one) c.lane(r.long ? V.F64x2Extract : V.F32x4Extract, 0);
      c.set(r.out);
    }
    c.close();
    for (const [x, r] of held) {
      full(r);
      c.set(slot(x));
    }
  }
  function settle(): void {
    if (unseen.length === 0) return;
    look();
    unseen.length = 0;
    held.clear();
    for (const s of lasting.values()) s.used = 0;
  }
  /**
   * Whether an instruction may be done before they've been looked at: it's of
   * numbers, or has nothing to do with them. Any NaN is as good as another to
   * those, but only as what it is: floats that are one may be some number as a
   * double, and what comes of that is another number, not a NaN.
   */
  function waits(i: Insn): boolean {
    const free = (x: number): boolean =>
      !held.has(x) && !held.has(x + UPPER_HALF);
    const like = (long: boolean, ...all: number[]): boolean =>
      all.every(
        (x) =>
          x >= 16 ||
          [x, x + UPPER_HALF].every(
            (h) => (held.get(h)?.long ?? long) === long,
          ),
      );
    switch (i.op) {
      case Op.Sse:
      case Op.VSse: {
        const v = i.op === Op.Sse || i.v < 0 ? i.d : i.v;
        if (i.s === v && ITSELF[i.aux] !== undefined) return true;
        if (!passesOn(i.aux)) return false;
        // (Conversions have no use for the numbers of what they leave the rest of.)
        if (i.aux === Sse.Cvtss2sd) return like(false, i.s);
        if (i.aux === Sse.Cvtsd2ss) return like(true, i.s);
        return like((i.aux & 1) !== 0, v, i.s);
      }
      case Op.VFma:
        return fused && like((i.aux & 32) !== 0, i.d, i.v, i.s);
      case Op.XComi:
        return like(i.size === 8, i.d, i.s);
      case Op.XToInt:
        return like(i.aux === 8, i.s);
      case Op.XMov:
      case Op.VMov:
        return i.d !== MEM || free(i.s);
      case Op.XLoad:
        return i.s === MEM || free(i.s);
      case Op.XStore:
      case Op.XStoreHalf:
      case Op.XToG:
        return free(i.s);
    }
    return false;
  }

  // ---------------------------------------------------- the state

  const load = (w: W, word: number): void => {
    i32(0);
    c.access(w, OWN, 4 * word);
  };
  const store = (w: W, word: number, v: Value): void => {
    i32(0);
    v();
    c.access(w, OWN, 4 * word);
  };
  const storeV = (x: number, v: Value): void => {
    i32(0);
    v();
    c.accessVector(V.Store, OWN, 4 * (XMM + 4 * x));
  };
  const loadV = (x: number): void => {
    i32(0);
    c.accessVector(V.Load, OWN, 4 * (XMM + 4 * x));
  };
  /** Puts registers into the state. */
  function deliver(which: number, vwhich: number): void {
    for (let r = 0; r < 32; r++)
      if ((which >> r) & 1)
        store(W.I64Store, wordOf(r), () => from(general(r)));
    for (let r = 0; r < 16; r++) {
      if ((vwhich >> r) & 1) storeV(r, () => from(slot(r)));
      if ((vwhich >>> (r + 16)) & 1)
        storeV(r + UPPER_HALF, () => from(slot(r + UPPER_HALF)));
    }
    if (vwhich >>> 16)
      store(W.I32Store, UPPERS, () => {
        load(W.I32Load, UPPERS);
        i32(vwhich >>> 16);
        op(W.I32Or);
      });
  }

  // ---------------------------------------------------- leaving

  /** Puts the flags somebody may read into the state. */
  function storeFlags(wanted: number): void {
    if (wanted === 0) return;
    const f = flags;
    if (f.at === "packed" || f.at === "floats") {
      store(W.I32Store, FLAG_KIND, () => i32(0));
      store(W.I32Store, FLAG_A, packed);
    } else if (f.at === "came") {
      const long = f.size === 8;
      const w = long ? W.I64Store : W.I32Store;
      store(W.I32Store, FLAG_KIND, () => i32(kindOf(f.kind, f.size)));
      store(w, FLAG_A, () => from(long ? a8 : a4));
      store(w, FLAG_B, () => from(long ? b8 : b4));
      store(w, FLAG_R, result);
    }
  }
  const kindOf = (kind: Kind, size: number): number =>
    kind | (sizeIndex(size) << KIND_SIZE);
  /** The same where the region is left: its end does it, as `flagKind` says. */
  function passFlags(wanted: number): void {
    if (wanted === 0) return;
    const f = flags;
    if (f.at === "packed" || f.at === "floats") {
      if (f.at === "floats") {
        packed();
        c.set(a4);
      }
      i32(0);
    } else if (f.at === "came") {
      if (f.late) {
        result();
        c.set(f.size === 8 ? r8 : r4);
      }
      i32(kindOf(f.kind, f.size));
    } else return;
    c.set(flagKind);
  }
  /** To the end that stores what was changed on the way here. */
  function exit(): void {
    let n = exits.findIndex((e) => e.dirty === dirty && e.vdirty === vdirty);
    if (n < 0) n = exits.push({ dirty, vdirty }) - 1;
    c.out_(n);
  }
  /** An address of the region's. */
  const code = (at: number): void => {
    from(BASE);
    const k = (at - page) | 0;
    if (k === 0) return;
    i32(k);
    op(W.I32Add);
  };
  /** The region is left for an address: one that's known, or what's in `target`. */
  function leave(to: number | null, wanted: number): void {
    passFlags(wanted);
    if (to !== null) {
      code(to);
      op(W.I64ExtendI32U);
      c.set(target);
    }
    exit();
  }
  /** Whether it's to be done in the way that never leaves it to the interpreter. */
  const often = (i: Insn): boolean => i.strays >= SOME;
  /** The region is left at the instruction, for the interpreter. */
  function giveUp(): void {
    if (measuring) return;
    if (unseen.length > 0) look();
    let n = places.length;
    if (n > 0 && places[n - 1].i === insn) n--;
    else places.push({ i: insn, knew: often(insn) || stops(insn) });
    i32(n + 1);
    c.set(place);
    leave(pc, before);
  }
  /** That, if what's on the stack isn't 0. */
  function giveUpIf(): void {
    c.seldom();
    giveUp();
    c.close();
  }

  /** The interpreter does the instruction, in between. */
  function perform(): void {
    settle();
    if (measuring) log.push({ is: "set", r: -1, by: null });
    deliver(dirty, vdirty);
    storeFlags(before);
    dirty = 0;
    vdirty = 0;
    i32(performed.push({ i: insn, at: (pc - page) | 0 }) - 1);
    from(BASE);
    call("perform");
    c.seldom();
    i32(-1);
    op(W.Return);
    c.close();
    if (changesGeneral(insn)) {
      for (let r = 0; r < 32; r++)
        if (!measuring && (used >> r) & 1) {
          load(W.I64Load, wordOf(r));
          c.set(general(r));
        }
      sets = -1;
      zero = 0;
      bytes = 0;
    }
    const which = changesVectors(insn);
    for (const x of vectors.keys()) {
      if (vectors[x] === undefined || !(which & vbit(x))) continue;
      loadV(x);
      c.set(vectors[x]);
    }
    there = 0;
    vsets |= which;
    bare &= ~(which >>> 16);
    flags = { at: "state" };
  }

  // ---------------------------------------------------- memory

  /**
   * An address: its lower half, and all of it, or -1 if that's all there is.
   * That of registers and a little (`way`, `disp`) is only worked out by
   * `found`: often it needn't be.
   */
  type Address = { at: number; all: number; way: Way | null; disp: number };

  const based = (base: number, disp: number): Address => ({
    at: -1,
    all: -1,
    way: { base, index: -1, scale: 0 },
    disp,
  });
  function found(a: Address): Address {
    if (a.at >= 0 || a.way === null) return a;
    const { way, disp } = a;
    const { base: r, index, scale } = way;
    if (r === RIP) {
      code((page + disp) | 0);
      return { ...a, at: keep(I32) };
    }
    if (index >= 0) {
      indexed(way, disp);
      return { ...parted(), way, disp };
    }
    if ((zero >> r) & 1) {
      // (What wraps around comes to the ends, which the maps never have: `EDGE`.)
      get4(r);
      if (disp !== 0) {
        i32(disp);
        op(W.I32Add);
      }
      return { ...a, at: keep(I32) };
    }
    get(r);
    if (disp !== 0) {
      i64(disp, disp >> 31);
      op(W.I64Add);
    }
    return { ...parted(), way, disp };
  }
  /** The address on the stack. */
  function parted(): Address {
    const all = temp(I64);
    c.tee(all);
    op(W.I32WrapI64);
    return { at: keep(I32), all, way: null, disp: 0 };
  }
  /** Leaves base + index << scale + disp on the stack. */
  function sum(i: Insn): void {
    if (i.base === RIP) {
      // (A program's own, as far from it as it says itself.)
      code((pc + i.len + i.disp) | 0);
      return op(W.I64ExtendI32U);
    }
    indexed(i, i.disp);
  }
  function indexed({ base, index, scale }: Way, disp: number): void {
    let some = false;
    if (base >= 0) {
      get(base);
      some = true;
    }
    if (index >= 0) {
      get(index);
      if (scale > 0) {
        i64(scale, 0);
        op(W.I64Shl);
      }
      if (some) op(W.I64Add);
      some = true;
    }
    if (some && disp === 0) return;
    i64(disp, Math.floor(disp / 4294967296));
    if (some) op(W.I64Add);
  }
  function memory(i: Insn): Address {
    const { disp } = i;
    if (i.seg === 0 && !i.a32) {
      if (i.base === RIP)
        return based(RIP, (((pc + i.len + disp) | 0) - page) | 0);
      if (i.index >= 0) {
        // (The same two are the same, whichever is which.)
        const { base, index, scale } = i;
        const turned = scale === 0 && base > index;
        const way = turned
          ? { base: index, index: base, scale }
          : { base, index, scale };
        return { at: -1, all: -1, way, disp };
      }
      if (i.base >= 0 && disp < EDGE && disp > -EDGE)
        return based(i.base, disp);
    }
    sum(i);
    if (i.a32) {
      op(W.I32WrapI64);
      if (i.seg === 0) return { at: keep(I32), all: -1, way: null, disp: 0 };
      op(W.I64ExtendI32U);
    }
    if (i.seg !== 0) {
      load(W.I64Load, i.seg === 1 ? FS_BASE : GS_BASE);
      op(W.I64Add);
    }
    return parted();
  }
  /** The upper half of an address, on the stack. */
  function above(a: Address): void {
    if (a.all < 0) return i32(0);
    from(a.all);
    i64(32, 0);
    op(W.I64ShrU);
    op(W.I32WrapI64);
  }
  /** Where a byte is by a map, in a local: what's below 0 if its page isn't there. */
  function locate(map: Own, a: Address): number {
    from(a.at);
    i32(10);
    op(W.I32ShrU);
    i32(0x3ffffc);
    op(W.I32And);
    c.access(W.I32Load, OWN, map);
    from(a.at);
    i32(PAGE - 1);
    op(W.I32And);
    // (V8 would load it twice for an `or`.)
    op(W.I32Add);
    return keep(I32);
  }
  /**
   * Does an access at `u`, where a map says it is, by `there`, or `aside` if
   * it isn't there or not all on one page. That it's aligned says both at
   * once, so that's asked first; what isn't is looked at more closely then,
   * if it needn't be.
   */
  function access(
    u: number,
    a: Address,
    size: number,
    aligned: boolean,
    type: Type,
    there: Value,
    aside: Value,
  ): void {
    // (Vectors that needn't be aligned mostly aren't: those are looked at so at once.)
    const any = size >= 16 && !aligned;
    if (any) {
      from(u);
      i32(PAGE - size);
      from(a.at);
      i32(PAGE - 1);
      op(W.I32And);
      op(W.I32Sub);
      op(W.I32Or);
      i32(31);
      op(W.I32ShrU);
    } else {
      from(u);
      i32(0x80000000 | (size - 1));
      op(W.I32And);
    }
    if (a.all >= 0) {
      above(a);
      op(W.I32Or);
    }
    c.seldom(type);
    if (any || aligned || size === 1) aside();
    else {
      // (Below 0 if it's not there, or if there's less left of the page.)
      from(u);
      i32(PAGE - size);
      from(a.at);
      i32(PAGE - 1);
      op(W.I32And);
      op(W.I32Sub);
      op(W.I32Or);
      i32(0x80000000);
      op(W.I32And);
      if (a.all >= 0) {
        above(a);
        op(W.I32Or);
      }
      c.seldom(type);
      aside();
      c.otherwise();
      there();
      c.close();
    }
    c.otherwise();
    there();
    c.close();
  }
  function ask(name: string, a: Address, size: number, aligned: boolean): void {
    from(a.at);
    above(a);
    i32(aligned ? size | 64 : size);
    call(name);
    // (What's been looked up needn't be so any more.)
    for (const w of windows)
      if (w.first < visited && w.last >= visited) {
        i32(-1);
        c.set(w.local);
      }
    if (round === undefined) return;
    for (const s of round.streams) absent(s);
    soon();
  }

  // Accesses that are near each other.

  /** What the block did, while that's found out. */
  let log: Event[] = [];
  const logs = new Map<Block, Event[]>();
  /** For each access, how it's done; which one each block's first is; and how many there were. */
  const seats: (Seat | undefined)[] = [];
  const windows: Window[] = [];
  const firsts = new Map<Block, number>();
  let visited = 0;
  /** The loops with streams, by the block they begin with; what each block is in; and what this one is. */
  const rounds = new Map<Block, Round>();
  const within = new Map<Block, Round>();
  let round: Round | undefined;
  /** What it takes to go back from a block to where a loop begins. */
  const costOf = (b: Block): number => b.insns.length + 4;
  /** (Loops with calls or a jump table in them are mostly left again before they've gone round often.) */
  const calls = (i: Insn): boolean => i.op === Op.Call || goesOut(i);
  /** Finds loops that have no other in them, and that only the compiled code has a part in. */
  function circle(): Map<Block, Set<Block>> {
    const found = new Map<Block, Set<Block>>();
    for (const h of order) {
      if (!h.loop) continue;
      const back = h.preds.filter((p) => p.order >= h.order);
      if (!back.every((p) => dominates(h, p))) continue;
      const all = new Set([h]);
      const pending = back.slice();
      for (let b = pending.pop(); b !== undefined; b = pending.pop()) {
        if (all.has(b)) continue;
        all.add(b);
        pending.push(...b.preds);
      }
      let plain = true;
      for (const b of all)
        if (
          (b !== h && (b.loop || b.root >= 0)) ||
          calls(b.insns[b.insns.length - 1].i) ||
          logs.get(b)!.some((e) => e.is === "set" && e.r < 0)
        )
          plain = false;
      if (!plain) continue;
      for (const b of all) found.set(b, all);
      const cost = Math.min(...back.map(costOf));
      const r = { streams: [], cost };
      rounds.set(h, r);
      for (const b of all) within.set(b, r);
    }
    return found;
  }
  /** The stream some accesses are of, by way of the same registers, the first one being a block's event of that number. */
  function streamOf(
    all: Set<Block>,
    b: Block,
    event: number,
    way: Way,
    g: { from: number; to: number; write: boolean; aligned: number },
  ): Stream | undefined {
    if (way.base === RIP) return undefined;
    let [up, down, above, below] = [0, 0, 0, 0];
    for (const x of all)
      for (const [n, e] of logs.get(x)!.entries()) {
        if (e.is !== "set") continue;
        const times =
          (way.base === e.r ? 1 : 0) + (way.index === e.r ? 1 << way.scale : 0);
        if (times === 0) continue;
        if (e.by === null) return undefined;
        const by = times * e.by;
        if (by > 0) up += by;
        else down -= by;
        // (Whether it's been there before: each block is once in a round at the most.)
        if (x.order > b.order || (x === b && n > event)) continue;
        if (by > 0) above += by;
        else below -= by;
      }
    if (up + down > STRIDE) return undefined;
    const aligned = g.aligned < 0 ? -1 : g.aligned & 15;
    // (It has to be the same each time.)
    if (aligned >= 0 && ((up | down | above | below) & 15) !== 0)
      return undefined;
    const from = g.from - below;
    const to = g.to + above;
    const { streams } = within.get(b)!;
    for (const s of streams) {
      const { base, index, scale } = s.way;
      if (base !== way.base || index !== way.index || scale !== way.scale)
        continue;
      if (s.write !== g.write) continue;
      if (Math.max(s.to, to) - Math.min(s.from, from) > SPAN) continue;
      if (s.aligned >= 0 && aligned >= 0 && s.aligned !== aligned) continue;
      s.from = Math.min(s.from, from);
      s.to = Math.max(s.to, to);
      if (aligned >= 0) s.aligned = aligned;
      return s;
    }
    const s: Stream = {
      delta: c.local(I32),
      way,
      write: g.write,
      from,
      to,
      up,
      down,
      aligned,
    };
    streams.push(s);
    return s;
  }
  /** What registers come to, as an address's lower half. */
  function low({ base, index, scale }: Way): void {
    if (base >= 0) get4(base);
    if (index < 0) return;
    get4(index);
    if (scale > 0) {
      i32(scale);
      op(W.I32Shl);
    }
    if (base >= 0) op(W.I32Add);
  }
  /** Wherever it goes until it's looked up again, it isn't there. */
  function absent(s: Stream): void {
    i32(0xc0000000 | 0);
    low(s.way);
    op(W.I32Sub);
    c.set(s.delta);
  }
  /** All the fuel there is, on the stack. */
  function total(): void {
    from(fuel);
    from(reserve);
    op(W.I32Add);
  }
  /** Streams are looked up where their loop begins next. */
  function soon(): void {
    total();
    i32(1);
    op(W.I32Add);
    c.set(reserve);
    i32(-1);
    c.set(fuel);
  }
  /** Whether fuel is less than 0, on the stack. */
  function empty(): void {
    from(fuel);
    i32(0);
    op(W.I32LtS);
  }
  /** Leaves the region for an address, if there's no fuel in reserve either; else all of it is in `fuel`. */
  function refuel(to: number, wanted: number): void {
    total();
    c.set(fuel);
    i32(0);
    c.set(reserve);
    empty();
    c.seldom();
    leave(to, wanted);
    c.close();
  }
  /** Where a loop with streams begins: looks them up, if it's time. */
  function renew(b: Block, r: Round): void {
    empty();
    c.seldom();
    refuel(b.start, b.liveIn);
    // How often it can go round.
    const times = temp(I32);
    i32(LAP);
    c.set(times);
    for (const s of r.streams) {
      const all = temp(I64);
      const at = temp(I32);
      const u = temp(I32);
      const { up, down } = s;
      const size = s.to - s.from;
      indexed(s.way, s.from);
      c.tee(all);
      op(W.I32WrapI64);
      c.set(at);
      // How much is left of the page, before and after.
      for (const [far, left] of [
        [
          up,
          (): void => {
            i32(PAGE - size);
            from(at);
            i32(PAGE - 1);
            op(W.I32And);
            op(W.I32Sub);
          },
        ],
        [
          down,
          (): void => {
            from(at);
            i32(PAGE - 1);
            op(W.I32And);
          },
        ],
      ] as const) {
        if (far === 0) continue;
        const n = temp(I32);
        left();
        // (By a power of two that's no less: that's a shift.)
        i32(32 - Math.clz32(far - 1));
        op(W.I32ShrS);
        c.tee(n);
        from(times);
        from(n);
        from(times);
        op(W.I32LtS);
        op(W.Select);
        c.set(times);
      }
      const { base, index, scale } = s.way;
      const w: Window = {
        local: -1,
        size,
        write: s.write,
        aligned: s.aligned < 0 ? -1 : (s.aligned - s.from) & 15,
        first: 0,
        last: 0,
        stream: undefined,
      };
      search(w, { at, all, way: { base, index, scale }, disp: s.from });
      c.tee(u);
      i32(0);
      op(W.I32LtS);
      c.open(W.If);
      absent(s);
      c.otherwise();
      from(u);
      from(at);
      op(W.I32Sub);
      c.set(s.delta);
      c.close();
    }
    // (If there's no room for one of them, it's looked up again the next time.)
    from(times);
    i32(0);
    from(times);
    i32(0);
    op(W.I32GtS);
    op(W.Select);
    i32(r.cost);
    op(W.I32Mul);
    const m = temp(I32);
    c.tee(m);
    from(fuel);
    from(m);
    from(fuel);
    op(W.I32LtS);
    op(W.Select);
    c.set(m);
    from(fuel);
    from(m);
    op(W.I32Sub);
    c.set(reserve);
    from(m);
    c.set(fuel);
    c.close();
  }
  /**
   * Finds which accesses are near each other: in a block, and in those that are
   * only come to from it, which its locals are still so for.
   */
  function plan(): void {
    type Group = {
      /** From where to where they are, seen from what the registers were at first. */
      from: number;
      to: number;
      write: boolean;
      aligned: number;
      members: { n: number; at: number }[];
      /** Whose it is, as which event, by which way. */
      block: Block;
      event: number;
      way: Way;
    };
    const circles = circle();
    /** One of those on the way to a block: how much more the registers are there than they were at first. */
    type Open = { group: Group; moved: number; way: Way };
    let n = 0;
    let all: Group[] = [];
    const walk = (b: Block, open: Map<number, Open>): void => {
      firsts.set(b, n);
      /** Those that began in this block: what was only read before it isn't to be written because of it. */
      const own = new Set<Group>();
      for (const [event, e] of logs.get(b)!.entries()) {
        if (e.is === "set") {
          if (e.r < 0) open.clear();
          else if (open.size > 0)
            for (const [key, o] of open) {
              const { base, index, scale } = o.way;
              const times =
                (base === e.r ? 1 : 0) + (index === e.r ? 1 << scale : 0);
              if (times === 0) continue;
              if (e.by === null) open.delete(key);
              else o.moved += times * e.by;
            }
          continue;
        }
        const k = n++;
        if (e.way === null || (e.aligned && e.size > 16)) continue;
        const { base, index, scale } = e.way;
        // (What's as far from the program always is on the same page always.)
        const key =
          base === RIP
            ? 65536 + (e.disp >> 12)
            : -1 - (base + 1 + 64 * (index + 1 + 64 * (index < 0 ? 0 : scale)));
        if (base === RIP && (e.disp & (PAGE - 1)) + e.size > PAGE) continue;
        let o = open.get(key);
        if (o !== undefined) {
          const { group: g, moved } = o;
          const at = moved + e.disp;
          if (
            Math.max(g.to, at + e.size) - Math.min(g.from, at) > SPAN ||
            (e.write && !g.write && !own.has(g))
          )
            o = undefined;
          else if (e.aligned && g.aligned >= 0 && ((g.aligned ^ at) & 15) !== 0)
            continue;
        }
        if (o === undefined) {
          const group: Group = {
            from: e.disp,
            to: e.disp + e.size,
            write: false,
            aligned: -1,
            members: [],
            block: b,
            event,
            way: e.way,
          };
          all.push(group);
          own.add(group);
          open.set(key, (o = { group, moved: 0, way: e.way }));
        }
        const { group: g, moved } = o;
        const at = moved + e.disp;
        if (e.aligned) g.aligned = at & 15;
        g.from = Math.min(g.from, at);
        g.to = Math.max(g.to, at + e.size);
        g.write ||= e.write;
        g.members.push({ n: k, at });
      }
      const after = [...new Set(b.next)]
        .map((at) => blocks.get(at))
        .filter((t) => t !== undefined && follows(b, t)) as Block[];
      after.forEach((t, k) => {
        // (The last may have them as they are.)
        if (k === after.length - 1) return walk(t, open);
        const copy = new Map<number, Open>();
        for (const [key, o] of open) copy.set(key, { ...o });
        walk(t, copy);
      });
    };
    const locals: number[] = [];
    for (const b of order) {
      if (firsts.has(b) || b.preds.some((p) => follows(p, b))) continue;
      all = [];
      walk(b, new Map());
      let used = 0;
      for (const g of all) {
        const loop = circles.get(g.block);
        const stream = loop && streamOf(loop, g.block, g.event, g.way, g);
        if (g.members.length < 2 && stream === undefined) continue;
        const window: Window = {
          local: (locals[used++] ??= c.local(I32)),
          size: g.to - g.from,
          write: g.write,
          aligned: g.aligned < 0 ? -1 : (g.aligned - g.from) & 15,
          first: g.members[0].n,
          last: g.members[g.members.length - 1].n,
          stream,
        };
        windows.push(window);
        for (const { n, at } of g.members)
          seats[n] = { window, at: at - g.from };
      }
    }
    for (const [h, r] of rounds) {
      const theirs = windows.filter(
        (w) => w.stream !== undefined && r.streams.includes(w.stream),
      );
      let length = 0;
      for (const [b, x] of within) if (x === r) length += b.insns.length;
      if (length > SPARSE * theirs.length) {
        for (const w of theirs) w.stream = undefined;
        r.streams.length = 0;
      }
      if (r.streams.length === 0) rounds.delete(h);
    }
    for (const [b, r] of within) if (r.streams.length === 0) within.delete(b);
  }
  /** An access is about to be: its place among those near it, if there are any, all of which are looked up at the first. */
  function visit(
    a: Address,
    size: number,
    write: boolean,
    aligned: boolean,
  ): Seat | undefined {
    if (measuring) {
      const { way, disp } = a;
      log.push({ is: "access", way, disp, size, write, aligned });
      return undefined;
    }
    const n = visited++;
    const seat = seats[n];
    if (seat === undefined || seat.window.first !== n) return seat;
    const w = seat.window;
    if (w.stream !== undefined) {
      low(w.stream.way);
      from(w.stream.delta);
      op(W.I32Add);
      const by = a.disp - seat.at;
      if (by !== 0) {
        i32(by);
        op(W.I32Add);
      }
      c.set(w.local);
      return seat;
    }
    const first = found({ ...a, at: -1, all: -1, disp: a.disp - seat.at });
    search(w, first);
    c.set(w.local);
    return seat;
  }
  /** Where a window is, if it begins at an address: below 0 if it's not all to be reached so. */
  function search(w: Window, first: Address): void {
    from(locate(w.write ? Own.Write : Own.Read, first));
    // (What's aligned to 16 bytes and within them is on one page.)
    const crosses = w.aligned < 0 || ((16 - w.aligned) & 15) + w.size > 16;
    if (crosses) {
      i32(PAGE - w.size);
      from(first.at);
      i32(PAGE - 1);
      op(W.I32And);
      op(W.I32Sub);
    }
    if (w.aligned >= 0) {
      i32(0);
      from(first.at);
      if (w.aligned > 0) {
        i32(w.aligned);
        op(W.I32Add);
      }
      i32(15);
      op(W.I32And);
      op(W.I32Sub);
      if (crosses) op(W.I32Or);
    }
    // (One of them is below 0: all bits, then.)
    i32(31);
    op(W.I32ShrS);
    op(W.I32Or);
    if (first.all < 0) return;
    // (0 less anything of 32 bits but 0: all of its upper half.)
    i64(0, 0);
    from(first.all);
    i64(32, 0);
    op(W.I64ShrU);
    op(W.I64Sub);
    i64(32, 0);
    op(W.I64ShrU);
    op(W.I32WrapI64);
    op(W.I32Or);
  }
  /** Whether what's near each other isn't where it was looked up, on the stack. */
  function lost(w: Window): void {
    from(w.local);
    i32(0);
    op(W.I32LtS);
  }
  /** It was reached, so the register's upper half is 0: what's higher is nobody's but the interpreter's. */
  function proven(a: Address): void {
    if (a.way !== null && a.way.base !== RIP && a.way.index < 0)
      zero |= 1 << a.way.base;
  }
  /**
   * Reads memory: `how` says with what, from an address on the stack and an
   * offset; or, if there's no type for all of it, does so aside.
   */
  function read(
    a: Address,
    size: number,
    aligned: boolean,
    type: Type,
    how: (memory: number, offset: number, address: Value) => void,
  ): void {
    const seat = visit(a, size, false, aligned);
    if (seat !== undefined) {
      const { window, at } = seat;
      lost(window);
      c.seldom(type);
      ask(size > 32 ? "readAll" : "read", found(a), size, aligned);
      giveUpIf();
      how(OWN, size > 32 ? Own.Wide : Own.Spare, () => i32(0));
      c.otherwise();
      how(GUEST, guest.offset + at, () => from(window.local));
      c.close();
      return proven(a);
    }
    a = found(a);
    if (measuring) {
      // (What it reads and sets is the same on any way.)
      const { at } = a;
      how(GUEST, guest.offset, () => from(at));
      return proven(a);
    }
    const u = locate(Own.Read, a);
    access(
      u,
      a,
      size,
      aligned,
      type,
      () => how(GUEST, guest.offset, () => from(u)),
      () => {
        ask(size > 32 ? "readAll" : "read", a, size, aligned);
        giveUpIf();
        how(OWN, size > 32 ? Own.Wide : Own.Spare, () => i32(0));
      },
    );
    proven(a);
  }
  /** An operand from memory, on the stack: an i64 of 8 bytes, or else an i32. */
  function fetch(a: Address, size: number): void {
    const w = [W.I32Load8U, W.I32Load16U, W.I32Load, W.I64Load][
      sizeIndex(size)
    ];
    read(a, size, false, size === 8 ? I64 : I32, (m, offset, address) => {
      address();
      c.access(w, m, offset);
    });
  }
  function write(
    a: Address,
    size: number,
    aligned: boolean,
    how: (memory: number, offset: number, address: Value) => void,
  ): void {
    const seat = visit(a, size, true, aligned);
    if (seat !== undefined) {
      const { window, at } = seat;
      lost(window);
      c.seldom();
      how(OWN, size > 32 ? Own.Wide : Own.Spare, () => i32(0));
      ask(size > 32 ? "writeAll" : "write", found(a), size, aligned);
      giveUpIf();
      c.otherwise();
      how(GUEST, guest.offset + at, () => from(window.local));
      c.close();
      return proven(a);
    }
    a = found(a);
    if (measuring) {
      const { at } = a;
      how(GUEST, guest.offset, () => from(at));
      return proven(a);
    }
    const u = locate(Own.Write, a);
    access(
      u,
      a,
      size,
      aligned,
      None,
      () => how(GUEST, guest.offset, () => from(u)),
      () => {
        how(OWN, size > 32 ? Own.Wide : Own.Spare, () => i32(0));
        ask(size > 32 ? "writeAll" : "write", a, size, aligned);
        giveUpIf();
      },
    );
    proven(a);
  }
  const STORES = [W.I32Store8, W.I32Store16, W.I32Store, W.I64Store];
  function put(a: Address, size: number, v: Value): void {
    write(a, size, false, (m, offset, address) => {
      address();
      v();
      c.access(STORES[sizeIndex(size)], m, offset);
    });
  }
  /** Memory that's read and written: what's there, and what puts something else there, which can't fail any more. */
  function change(i: Insn, size: number): [Value, (v: Value) => void] {
    let a = memory(i);
    const seat = visit(a, size, true, false);
    let at: number;
    const reach = (): void => {
      ask("reach", a, size, false);
      c.tee(at);
      i32(0);
      op(W.I32LtS);
      giveUpIf();
    };
    if (seat !== undefined) {
      at = temp(I32);
      from(seat.window.local);
      i32(seat.at);
      op(W.I32Add);
      c.set(at);
      lost(seat.window);
      c.seldom();
      a = found(a);
      reach();
      c.close();
    } else {
      a = found(a);
      at = locate(Own.Write, a);
      if (!measuring) access(at, a, size, false, None, () => {}, reach);
    }
    proven(a);
    const w = [W.I32Load8U, W.I32Load16U, W.I32Load, W.I64Load][
      sizeIndex(size)
    ];
    from(at);
    c.access(w, GUEST, guest.offset);
    const was = keep(size === 8 ? I64 : I32);
    return [
      () => from(was),
      (v) => {
        from(at);
        v();
        c.access(STORES[sizeIndex(size)], GUEST, guest.offset);
      },
    ];
  }

  /** An operand: memory is read now, a register whenever it's asked for. */
  function value(i: Insn, what: number, size: number): Value {
    if (what === MEM) {
      fetch(memory(i), size);
      const t = keep(size === 8 ? I64 : I32);
      return () => from(t);
    }
    if (what === IMM) {
      if (size === 8) return () => i64(i.imm, i.immHi);
      const v = size === 1 ? i.imm & 255 : size === 2 ? i.imm & 65535 : i.imm;
      return () => i32(v);
    }
    return () => register(what, size);
  }
  /** Whether an operand's upper half is known to be 0. */
  const small = (i: Insn, what: number, size: number): boolean =>
    size < 8 || (what === IMM ? i.immHi === 0 : (zero & bitOf(what)) !== 0);

  // ---------------------------------------------------- flags

  /** What's on the stack stays there, and is one of what flags came of: narrow ones as `pack` has them. */
  function note(size: number, long: number, short: number): void {
    if (size === 8) return c.tee(long);
    if (size === 4) return c.tee(short);
    const t = temp(I32);
    c.tee(t);
    i32(size === 1 ? 24 : 16);
    op(W.I32Shl);
    c.set(short);
    from(t);
  }
  /** Flags came of a result alone, which is on the stack and stays there. */
  function logic(size: number, clean = false): void {
    if (live === 0) flags = { at: "nowhere" };
    else {
      if (clean) size = plain(size);
      note(size, r8, r4);
      flags = { at: "came", kind: Kind.Logic, size, plain: true, late: false };
    }
  }
  /** Of narrow operands that are 0 above their size, ZF and CF are those of 4 bytes. */
  const plain = (size: number): number =>
    size < 4 && (live & ~(ZF | CF)) === 0 ? 4 : size;
  /** What's on the stack is them, packed. */
  function pack(): void {
    c.set(a4);
    flags = { at: "packed" };
  }
  /** The result flags came of. */
  function result(): void {
    const f = flags as Extract<Flags, { at: "came" }>;
    const long = f.size === 8;
    if (!f.late) return from(long ? r8 : r4);
    from(long ? a8 : a4);
    from(long ? b8 : b4);
    op(long ? W.I64Sub : W.I32Sub);
  }
  /** Flags that are packed already, or of floats, as EFLAGS has them. */
  function packed(): void {
    if (flags.at === "packed") return from(a4);
    const than = (w: W): void => {
      from(ax);
      from(bx);
      op(w);
    };
    i32(0);
    i32(1);
    i32(64);
    i32(69);
    than(W.F64Eq);
    op(W.Select);
    than(W.F64Lt);
    op(W.Select);
    than(W.F64Gt);
    op(W.Select);
  }
  /**
   * Whether the flags that are read from where a block begins are packed, in
   * their local, wherever it's come to from. If they're many (a return's: who
   * knows what's read there), they're in the state, as what they came of.
   */
  function packs(b: Block): boolean {
    let n = 0;
    for (let f = b.liveIn; f !== 0; f &= f - 1) n++;
    return n > 0 && n <= 3 && (b.liveIn & AF) === 0;
  }
  /** Flags are where a block that's come to from several has them. */
  function meet(b: Block): void {
    if (!packs(b)) return storeFlags(b.liveIn);
    if (flags.at === "packed") return;
    if (flags.at === "state") loadFlags();
    else if (flags.at === "floats") packed();
    else packing(b.liveIn);
    c.set(a4);
  }
  /** Those of the flags that are asked for (AF isn't one there may be), packed, on the stack. */
  function packing(which: number): void {
    let some = false;
    for (const [bit, cc, by] of [
      [CF, Cc.B, 0],
      [PF, Cc.P, 2],
      [ZF, Cc.E, 6],
      [SF, Cc.S, 7],
      [OF, Cc.O, 11],
    ]) {
      if (!(which & bit)) continue;
      condition(cc);
      if (by > 0) {
        i32(by);
        op(W.I32Shl);
      }
      if (some) op(W.I32Or);
      some = true;
    }
    if (!some) i32(0);
  }
  /** The state's, packed, on the stack. */
  function loadFlags(): void {
    load(W.I32Load, FLAG_KIND);
    c.open(W.If, I32);
    call("flags");
    c.otherwise();
    load(W.I32Load, FLAG_A);
    c.close();
  }
  /** Whether a condition holds: 0 or 1, on the stack. */
  function condition(cc: number): void {
    const f = flags;
    const not = (cc & 1) !== 0;
    const flip = (): void => {
      if (not) op(W.I32Eqz);
    };
    switch (f.at) {
      case "nowhere":
        throw new Error("flags that nobody was to read");
      case "state":
        i32(cc);
        return call("condition");
      case "floats": {
        const than = (w: W): void => {
          from(ax);
          from(bx);
          op(w);
        };
        // (Of what isn't a number they're all set.)
        switch (cc >> 1) {
          case Cc.B >> 1:
            than(W.F64Ge);
            if (!not) op(W.I32Eqz);
            return;
          case Cc.BE >> 1:
            than(W.F64Gt);
            if (!not) op(W.I32Eqz);
            return;
          case Cc.E >> 1:
          case Cc.LE >> 1:
            than(W.F64Lt);
            than(W.F64Gt);
            op(W.I32Or);
            if (!not) op(W.I32Eqz);
            return;
          case Cc.P >> 1:
            from(ax);
            from(ax);
            op(W.F64Ne);
            from(bx);
            from(bx);
            op(W.F64Ne);
            op(W.I32Or);
            return flip();
        }
        return i32(not ? 1 : 0);
      }
      case "packed": {
        const bits = (mask: number): void => {
          from(a4);
          i32(mask);
          op(W.I32And);
          i32(0);
          op(W.I32Ne);
        };
        const less = (): void => {
          from(a4);
          i32(7);
          op(W.I32ShrU);
          from(a4);
          i32(11);
          op(W.I32ShrU);
          op(W.I32Xor);
          i32(1);
          op(W.I32And);
        };
        const which = [OF, CF, ZF, CF | ZF, SF, PF][cc >> 1];
        if (which !== undefined) bits(which);
        else {
          less();
          if (cc >> 1 === Cc.LE >> 1) {
            bits(ZF);
            op(W.I32Or);
          }
        }
        return flip();
      }
    }
    const { kind, size } = f;
    const long = size === 8;
    const [a, b] = long ? [a8, b8] : [a4, b4];
    const pick = (l: W, s: W): void => op(long ? l : s);
    const nil = (): void => (long ? i64(0, 0) : i32(0));
    const negative = (): void => {
      nil();
      pick(W.I64LtS, W.I32LtS);
    };
    const isZero = (): void => {
      result();
      pick(W.I64Eqz, W.I32Eqz);
    };
    /** The top bit of (~x & y) | ((~x | y) & z), or without the first's being turned. */
    const carried = (turned: boolean): void => {
      const x = (): void => {
        from(a);
        if (!turned) return;
        if (long) i64(-1, -1);
        else i32(-1);
        pick(W.I64Xor, W.I32Xor);
      };
      x();
      from(b);
      pick(W.I64And, W.I32And);
      x();
      from(b);
      pick(W.I64Or, W.I32Or);
      result();
      if (!turned) {
        if (long) i64(-1, -1);
        else i32(-1);
        pick(W.I64Xor, W.I32Xor);
      }
      pick(W.I64And, W.I32And);
      pick(W.I64Or, W.I32Or);
      negative();
    };
    const compare = (l: W, s: W): void => {
      from(a);
      from(b);
      pick(l, s);
    };
    const carry = (): void => {
      switch (kind) {
        case Kind.Add:
          if (!f.plain) return carried(false);
          result();
          from(a);
          return pick(W.I64LtU, W.I32LtU);
        case Kind.Sub:
          return compare(W.I64LtU, W.I32LtU);
        case Kind.Sbb:
          return carried(true);
        case Kind.Logic:
          return i32(0);
      }
      // (It was kept, with the overflow of a shift.)
      from(b);
      if (long) op(W.I32WrapI64);
      i32(CF);
      op(W.I32And);
    };
    const overflow = (): void => {
      const xor = (x: Value, y: Value): void => {
        x();
        y();
        pick(W.I64Xor, W.I32Xor);
      };
      const ones = (): void => (long ? i64(-1, -1) : i32(-1));
      const [x, y] = [() => from(a), () => from(b)];
      switch (kind) {
        case Kind.Logic:
          return i32(0);
        case Kind.Shift:
          y();
          if (long) op(W.I32WrapI64);
          i32(OF);
          op(W.I32And);
          i32(0);
          return op(W.I32Ne);
        case Kind.Add:
          xor(() => xor(x, y), ones);
          xor(x, result);
          break;
        case Kind.Inc:
          xor(x, ones);
          result();
          break;
        case Kind.Dec:
          x();
          xor(result, ones);
          break;
        default:
          xor(x, y);
          xor(x, result);
      }
      pick(W.I64And, W.I32And);
      negative();
    };
    const sign = (): void => {
      result();
      negative();
    };
    switch (cc >> 1) {
      case Cc.O >> 1:
        overflow();
        break;
      case Cc.B >> 1:
        carry();
        break;
      case Cc.E >> 1:
        if (kind === Kind.Sub) compare(W.I64Eq, W.I32Eq);
        else isZero();
        break;
      case Cc.BE >> 1:
        if (kind === Kind.Sub) compare(W.I64LeU, W.I32LeU);
        else {
          carry();
          isZero();
          op(W.I32Or);
        }
        break;
      case Cc.S >> 1:
        sign();
        break;
      case Cc.P >> 1:
        result();
        if (long) op(W.I32WrapI64);
        if (size < 4) {
          i32(size === 1 ? 24 : 16);
          op(W.I32ShrU);
        }
        i32(255);
        op(W.I32And);
        op(W.I32Popcnt);
        i32(1);
        op(W.I32And);
        op(W.I32Eqz);
        break;
      default: {
        const also = cc >> 1 === Cc.LE >> 1;
        if (kind === Kind.Sub)
          compare(also ? W.I64LeS : W.I64LtS, also ? W.I32LeS : W.I32LtS);
        else if (kind === Kind.Logic) {
          result();
          nil();
          pick(also ? W.I64LeS : W.I64LtS, also ? W.I32LeS : W.I32LtS);
        } else {
          sign();
          overflow();
          op(W.I32Xor);
          if (also) {
            isZero();
            op(W.I32Or);
          }
        }
      }
    }
    flip();
  }

  // ---------------------------------------------------- arithmetic

  /** Leaves a op b on the stack, and the flags where they're kept. */
  function arithmetic(how: Alu, size: number, a: Value, b: Value): void {
    const long = size === 8;
    const pick = (l: W, s: W): void => op(long ? l : s);
    if (how === Alu.And || how === Alu.Or || how === Alu.Xor) {
      a();
      b();
      if (how === Alu.And) pick(W.I64And, W.I32And);
      else if (how === Alu.Or) pick(W.I64Or, W.I32Or);
      else pick(W.I64Xor, W.I32Xor);
      return logic(size, true);
    }
    let carry = -1;
    if (how === Alu.Adc || how === Alu.Sbb) {
      condition(Cc.B);
      if (long) op(W.I64ExtendI32U);
      carry = keep(long ? I64 : I32);
    }
    const asked = live !== 0;
    const adds = how === Alu.Add || how === Alu.Adc;
    a();
    if (asked) note(size, a8, a4);
    b();
    if (asked) note(size, b8, b4);
    const w: [W, W] = adds ? [W.I64Add, W.I32Add] : [W.I64Sub, W.I32Sub];
    pick(...w);
    if (carry >= 0) {
      from(carry);
      pick(...w);
    }
    if (!asked) {
      flags = { at: "nowhere" };
      return;
    }
    note(size, r8, r4);
    flags = {
      at: "came",
      kind: adds ? Kind.Add : how === Alu.Sbb ? Kind.Sbb : Kind.Sub,
      size,
      plain: carry < 0,
      late: false,
    };
  }
  /** A comparison: what it's of is kept, no more. */
  function compare(size: number, a: Value, b: Value): void {
    if (live === 0) {
      flags = { at: "nowhere" };
      return;
    }
    size = plain(size);
    const [x, y] = size === 8 ? [a8, b8] : [a4, b4];
    const one = (v: Value, to: number): void => {
      v();
      if (size < 4) {
        i32(size === 1 ? 24 : 16);
        op(W.I32Shl);
      }
      c.set(to);
    };
    one(a, x);
    one(b, y);
    flags = { at: "came", kind: Kind.Sub, size, plain: true, late: true };
  }
  /** Leaves the upper 64 bits of a * b on the stack. */
  function upperProduct(a: Value, b: Value, signs: boolean): void {
    const lower = (v: Value): void => {
      v();
      i64(-1, 0);
      op(W.I64And);
    };
    const upper = (v: Value): void => {
      v();
      i64(32, 0);
      op(W.I64ShrU);
    };
    const x = temp(I64);
    const y = temp(I64);
    const X = (): void => from(x);
    const Y = (): void => from(y);
    upper(a);
    lower(b);
    op(W.I64Mul);
    lower(a);
    lower(b);
    op(W.I64Mul);
    c.set(x);
    upper(X);
    op(W.I64Add);
    c.set(x);
    lower(a);
    upper(b);
    op(W.I64Mul);
    lower(X);
    op(W.I64Add);
    c.set(y);
    upper(a);
    upper(b);
    op(W.I64Mul);
    upper(X);
    op(W.I64Add);
    upper(Y);
    op(W.I64Add);
    if (!signs) return;
    for (const [v, w] of [
      [a, b],
      [b, a],
    ]) {
      v();
      i64(63, 0);
      op(W.I64ShrS);
      w();
      op(W.I64And);
      op(W.I64Sub);
    }
  }
  /** CF and OF are what's on the stack, 0 or 1: a product's, the others being 0. */
  function overflowed(): void {
    i32(CF | OF);
    op(W.I32Mul);
    pack();
  }

  function multiply(i: Insn): void {
    const { size } = i;
    const b = value(i, i.s, size);
    const a = i.op === Op.Imul2 ? value(i, i.d, size) : value(i, IMM, size);
    const asked = (live & (CF | OF)) !== 0;
    if (size === 8) {
      a();
      b();
      op(W.I64Mul);
      const r = keep(I64);
      if (asked) {
        upperProduct(a, b, true);
        from(r);
        i64(63, 0);
        op(W.I64ShrS);
        op(W.I64Ne);
        overflowed();
      } else none();
      from(r);
      return set(i.d, false);
    }
    if (!asked) {
      a();
      b();
      op(W.I32Mul);
      none();
      return setSized(i.d, size);
    }
    const signed = (v: Value): void => {
      v();
      extended(size);
      op(W.I64ExtendI32S);
    };
    signed(a);
    signed(b);
    op(W.I64Mul);
    const r = temp(I64);
    c.tee(r);
    from(r);
    op(size === 4 ? W.I64Extend32S : W.I64Extend16S);
    op(W.I64Ne);
    overflowed();
    from(r);
    op(W.I32WrapI64);
    setSized(i.d, size);
  }
  /** No flag is set, whoever asks: those that are left open. */
  function none(): void {
    if (live === 0) {
      flags = { at: "nowhere" };
      return;
    }
    i32(0);
    pack();
  }

  /** Divisions that are 64 bits' by themselves; others are the interpreter's. */
  function divide(i: Insn): void {
    const signs = i.op === Op.Idiv;
    const long = i.size === 8;
    const pick = (l: W, s: W): void => op(long ? l : s);
    const b = value(i, i.s, i.size);
    const a = (): void => register(RAX, i.size);
    const d = (): void => register(RDX, i.size);
    const one = (): void => (long ? i64(1, 0) : i32(1));
    // (By 0, or -1, whose results there may be none of; or more than one register has.)
    b();
    if (signs) {
      one();
      pick(W.I64Add, W.I32Add);
      if (long) i64(2, 0);
      else i32(2);
      pick(W.I64LtU, W.I32LtU);
    } else pick(W.I64Eqz, W.I32Eqz);
    d();
    if (signs) {
      a();
      if (long) i64(63, 0);
      else i32(31);
      pick(W.I64ShrS, W.I32ShrS);
      pick(W.I64Ne, W.I32Ne);
    } else {
      pick(W.I64Eqz, W.I32Eqz);
      op(W.I32Eqz);
    }
    op(W.I32Or);
    giveUpIf();
    a();
    b();
    if (signs) pick(W.I64DivS, W.I32DivS);
    else pick(W.I64DivU, W.I32DivU);
    const q = keep(long ? I64 : I32);
    a();
    from(q);
    b();
    pick(W.I64Mul, W.I32Mul);
    pick(W.I64Sub, W.I32Sub);
    const r = keep(long ? I64 : I32);
    from(q);
    setSized(RAX, i.size);
    from(r);
    setSized(RDX, i.size);
  }

  /** What's signed of a narrow operand. */
  const extended = (size: number): void => {
    if (size === 1) op(W.I32Extend8S);
    else if (size === 2) op(W.I32Extend16S);
  };
  /** (False: the interpreter has to.) */
  function shift(i: Insn): boolean {
    const { size, aux: how } = i;
    const long = size === 8;
    const bits = 8 * size;
    const by = i.s === IMM;
    const n = i.imm;
    const rotates = how < Shift.Shl;
    if (how === Shift.Rcl || how === Shift.Rcr || (by && n === 0)) return false;
    // (A count that's found out may be 0, which leaves the flags.)
    if (live !== 0 && (rotates || !by)) return false;
    if (rotates && size < 4 && !by) return false;
    const pick = (l: W, s: W): void => op(long ? l : s);
    const known = i.d !== MEM && small(i, i.d, size);
    const [a, back] =
      i.d === MEM ? change(i, size) : [value(i, i.d, size), null];
    const count = (k: number): void => (long ? i64(k, 0) : i32(k));
    const far = (): void => {
      if (by) count(n);
      else register(RCX, long ? 8 : 4);
      // (WebAssembly's take a count's lower bits, as the CPU's do; but for
      // narrow ones those are 5 bits too.)
    };
    if (rotates && size < 4) {
      const m = (how === Shift.Rol ? n : bits - (n % bits)) % bits;
      a();
      i32(m);
      op(W.I32Shl);
      a();
      i32(bits - m);
      op(W.I32ShrU);
      op(W.I32Or);
    } else {
      a();
      if (how === Shift.Sar) extended(size);
      far();
      switch (how) {
        case Shift.Rol:
          pick(W.I64Rotl, W.I32Rotl);
          break;
        case Shift.Ror:
          pick(W.I64Rotr, W.I32Rotr);
          break;
        case Shift.Shr:
          pick(W.I64ShrU, W.I32ShrU);
          break;
        case Shift.Sar:
          pick(W.I64ShrS, W.I32ShrS);
          break;
        default:
          pick(W.I64Shl, W.I32Shl);
      }
    }
    const r = keep(long ? I64 : I32);
    if (rotates || live === 0) flags = { at: "nowhere" };
    else if ((live & ~(SF | ZF | PF)) === 0) {
      from(r);
      logic(size);
      op(W.Drop);
    } else {
      // The last bit that went out; and whether the sign is another, as it's
      // told for a shift by 1.
      const left = how !== Shift.Shr && how !== Shift.Sar;
      const top = (v: Value): void => {
        v();
        count(bits - 1);
        pick(W.I64ShrU, W.I32ShrU);
        count(1);
        pick(W.I64And, W.I32And);
      };
      if (left && n > bits) count(0);
      else {
        a();
        if (how === Shift.Sar) extended(size);
        count(left ? bits - n : n - 1);
        if (how === Shift.Sar) pick(W.I64ShrS, W.I32ShrS);
        else pick(W.I64ShrU, W.I32ShrU);
        count(1);
        pick(W.I64And, W.I32And);
      }
      const [x, y] = long ? [b8, r8] : [b4, r4];
      c.tee(x);
      if (how !== Shift.Sar) {
        if (left) {
          from(x);
          top(() => from(r));
          pick(W.I64Xor, W.I32Xor);
        } else top(a);
        count(11);
        pick(W.I64Shl, W.I32Shl);
        pick(W.I64Or, W.I32Or);
      }
      c.set(x);
      from(r);
      if (size < 4) {
        i32(32 - bits);
        op(W.I32Shl);
      }
      c.set(y);
      flags = { at: "came", kind: Kind.Shift, size, plain: true, late: false };
    }
    const v = (): void => from(r);
    if (back !== null) {
      back(v);
      return true;
    }
    v();
    const less = how === Shift.Shr || how === Shift.Sar;
    setSized(
      i.d,
      size,
      long && less && (known || (how === Shift.Shr && by && n >= 32)),
    );
    return true;
  }
  /** shld and shrd: a shifted, bits of b coming in. */
  function double(i: Insn): boolean {
    const { size } = i;
    const long = size === 8;
    const n = i.imm;
    const byCount = i.aux !== 0;
    if (size === 2 || (!byCount && n === 0)) return false;
    if (live !== 0 && (byCount || (live & ~(SF | ZF | PF)) !== 0)) return false;
    const pick = (l: W, s: W): void => op(long ? l : s);
    const [a, back] =
      i.d === MEM ? change(i, size) : [value(i, i.d, size), null];
    const b = value(i, i.s, size);
    const left = i.op === Op.Shld;
    const count = (k: number): void => (long ? i64(k, k >> 31) : i32(k));
    a();
    if (byCount) register(RCX, size);
    else count(n);
    if (left) pick(W.I64Shl, W.I32Shl);
    else pick(W.I64ShrU, W.I32ShrU);
    b();
    if (byCount) {
      // (By one, and then by the rest: together it may be all of them.)
      count(1);
      if (left) pick(W.I64ShrU, W.I32ShrU);
      else pick(W.I64Shl, W.I32Shl);
      register(RCX, size);
      count(-1);
      pick(W.I64Xor, W.I32Xor);
    } else count(8 * size - n);
    if (left) pick(W.I64ShrU, W.I32ShrU);
    else pick(W.I64Shl, W.I32Shl);
    pick(W.I64Or, W.I32Or);
    logic(size);
    const r = keep(long ? I64 : I32);
    if (back !== null) {
      back(() => from(r));
      return true;
    }
    from(r);
    setSized(i.d, size);
    return true;
  }
  function bit(i: Insn): void {
    // (What's done with memory by a register is far off; and only CF changes.)
    const { size } = i;
    if (size < 4 || (i.d === MEM && i.s !== IMM) || live & ~CF)
      return perform();
    const long = size === 8;
    const pick = (l: W, s: W): void => op(long ? l : s);
    const [a, back] =
      i.d === MEM && i.aux !== 0
        ? change(i, size)
        : [value(i, i.d, size), null];
    const n = (): void => {
      if (i.s !== IMM) register(i.s, size);
      else if (long) i64(i.imm & 63, 0);
      else i32(i.imm & 31);
    };
    const one = (): void => (long ? i64(1, 0) : i32(1));
    let r = -1;
    if (i.aux !== 0) {
      a();
      one();
      n();
      pick(W.I64Shl, W.I32Shl);
      if (i.aux === 1) pick(W.I64Or, W.I32Or);
      else {
        if (i.aux === 2) {
          if (long) i64(-1, -1);
          else i32(-1);
          pick(W.I64Xor, W.I32Xor);
        }
        if (i.aux === 2) pick(W.I64And, W.I32And);
        else pick(W.I64Xor, W.I32Xor);
      }
      r = keep(long ? I64 : I32);
    }
    if (live === 0) flags = { at: "nowhere" };
    else {
      a();
      n();
      pick(W.I64ShrU, W.I32ShrU);
      if (long) op(W.I32WrapI64);
      i32(1);
      op(W.I32And);
      pack();
    }
    if (r < 0) return;
    if (back !== null) return back(() => from(r));
    from(r);
    setSized(i.d, size);
  }
  /** Bytes the other way round, of 4 or 8. */
  function swap(v: Value, long: boolean): void {
    if (!long) {
      v();
      i32(8);
      op(W.I32Rotl);
      i32(0x00ff00ff);
      op(W.I32And);
      v();
      i32(8);
      op(W.I32Rotr);
      i32(0xff00ff00);
      op(W.I32And);
      return op(W.I32Or);
    }
    const step = (by: number, mask: number): void => {
      const t = keep(I64);
      from(t);
      i64(by, 0);
      op(W.I64ShrU);
      i64(mask, mask);
      op(W.I64And);
      from(t);
      i64(mask, mask);
      op(W.I64And);
      i64(by, 0);
      op(W.I64Shl);
      op(W.I64Or);
    };
    v();
    step(8, 0x00ff00ff);
    step(16, 0x0000ffff);
    i64(32, 0);
    op(W.I64Rotl);
  }

  // ---------------------------------------------------- vectors

  /** Leaves the lower number of a vector on the stack. */
  const number = (v: Value, long: boolean): void => {
    v();
    c.lane(long ? V.F64x2Extract : V.F32x4Extract, 0);
  };
  /** An operand of `size` bytes, both halves of it if that's 32. */
  function operand(i: Insn, aligned = i.vex === 0): Vector {
    const { size } = i;
    if (i.s !== MEM) return (half) => getV(i.s + half * UPPER_HALF);
    const a = memory(i);
    if (size === 32) {
      const [x, y] = [temp(V128), temp(V128)];
      wide(a, false, [x, y]);
      return (half) => from(half ? y : x);
    }
    if (size >= 4) {
      const v = size === 16 ? V.Load : size === 8 ? V.Load64Zero : V.Load32Zero;
      read(a, size, aligned && size === 16, V128, (m, offset, address) => {
        address();
        c.accessVector(v, m, offset);
      });
    } else {
      fetch(a, size);
      vector(V.I32x4Splat);
    }
    const t = keep(V128);
    return () => from(t);
  }
  /** 32 bytes of memory to two locals. */
  function wide(a: Address, aligned: boolean, to: number[]): void {
    read(a, 32, aligned, None, (m, offset, address) => {
      address();
      const at = keep(I32);
      to.forEach((x, n) => {
        from(at);
        c.accessVector(V.Load, m, offset + 16 * n);
        c.set(x);
      });
    });
  }
  function storeVector(
    i: Insn,
    x: number,
    size: number,
    aligned: boolean,
  ): void {
    const halves = size === 32 ? [x, x + UPPER_HALF] : [x];
    // (Asked for before it's decided how, so that it's asked for on either way.)
    const a = memory(i);
    write(a, size, aligned, (m, offset, address) => {
      address();
      const at = keep(I32);
      halves.forEach((h, n) => {
        from(at);
        getV(h);
        c.accessVector(V.Store, m, offset + 16 * n);
      });
    });
  }

  /** Has sse.ts do it to 16 bytes, d = f(a, b): the result is on the stack. */
  function other(what: Sse, a: Value, b: Value | null, imm: number): void {
    storeV(GIVEN, a);
    if (b !== null) storeV(OTHER, b);
    i32(what);
    i32(GIVEN);
    i32(b === null ? IMM : OTHER);
    i32(imm);
    call("sse");
    loadV(GIVEN);
  }
  /** What's on the stack stays, if all its numbers are some, or else it's what `otherwise` leaves. */
  function sure(long: boolean, otherwise: Value): void {
    const r = temp(V128);
    c.tee(r);
    from(r);
    vector(long ? V.F64x2Ne : V.F32x4Ne);
    vector(long ? V.I64x2Bitmask : V.I32x4Bitmask);
    c.seldom(V128);
    otherwise();
    c.otherwise();
    from(r);
    c.close();
  }
  /** One number, which `make` leaves on the stack, in place of a's lower one. */
  function single(
    a: Value,
    long: boolean,
    make: Value,
    otherwise: Value,
  ): void {
    const r = temp(V128);
    a();
    make();
    const t = temp(long ? F64 : Type.F32);
    c.tee(t);
    c.lane(long ? V.F64x2Replace : V.F32x4Replace, 0);
    c.set(r);
    from(t);
    from(t);
    op(long ? W.F64Ne : W.F32Ne);
    c.seldom(V128);
    otherwise();
    c.otherwise();
    from(r);
    c.close();
  }
  /** 16 bytes, or one number, of what `passesOn`. */
  function numeric(what: Sse, a: Source, b: Source): Result {
    const again = (): void =>
      other(
        what,
        () => full(a),
        () => full(b),
        0,
      );
    if (what === Sse.Cvtss2sd || what === Sse.Cvtsd2ss) {
      const long = what === Sse.Cvtss2sd;
      lowest(b, !long);
      if (typeof b !== "number" && b.one && b.long !== long) b.covered = true;
      op(long ? W.F64PromoteF32 : W.F32DemoteF64);
      return pend(true, long, false, [], a, again);
    }
    const form = what & 3;
    const long = (form & 1) !== 0;
    const one = form > 1;
    const root = what - form === Sse.Sqrtps;
    const w = (root ? ROOT : ARITHMETIC[what - form])[form];
    const of = root ? [b] : [a, b];
    for (const s of of)
      if (one) lowest(s, long);
      else full(s);
    if (one) op(w as W);
    else vector(w as V);
    return pend(one, long, what - form === Sse.Divps, of, a, again);
  }
  /** Compares: all bits of a lane are set where it holds. */
  function compared(long: boolean, a: Value, b: Value, how: number): void {
    const two = (s: V, d: V, x = a, y = b): void => {
      x();
      y();
      vector(long ? d : s);
    };
    const [eq, ne]: [V, V][] = [
      [V.F32x4Eq, V.F64x2Eq],
      [V.F32x4Ne, V.F64x2Ne],
    ];
    const [lt, gt]: [V, V][] = [
      [V.F32x4Lt, V.F64x2Lt],
      [V.F32x4Gt, V.F64x2Gt],
    ];
    const [le, ge]: [V, V][] = [
      [V.F32x4Le, V.F64x2Le],
      [V.F32x4Ge, V.F64x2Ge],
    ];
    const not = (w: [V, V]): void => {
      two(...w);
      vector(V.Not);
    };
    const either = (): void => {
      two(...lt);
      two(...gt);
      vector(V.Or);
    };
    switch (how & 15) {
      case 0:
        return two(...eq);
      case 1:
        return two(...lt);
      case 2:
        return two(...le);
      case 3:
        two(...ne, a, a);
        two(...ne, b, b);
        return vector(V.Or);
      case 4:
        return two(...ne);
      case 5:
        return not(lt);
      case 6:
        return not(le);
      case 7:
        two(...eq, a, a);
        two(...eq, b, b);
        return vector(V.And);
      case 8:
        either();
        return vector(V.Not);
      case 9:
        return not(ge);
      case 10:
        return not(gt);
      case 11:
        return nothing();
      case 12:
        return either();
      case 13:
        return two(...ge);
      case 14:
        return two(...gt);
    }
    c.v128([-1, -1, -1, -1]);
  }
  /** Whether MXCSR has integers rounded to the nearest: not 0 if it hasn't. */
  function otherRounding(): void {
    load(W.I32Load, MXCSR);
    i32(0x6000);
    op(W.I32And);
  }
  /** What's on the stack, or what `otherwise` leaves if the numbers `x` aren't all an int's. */
  function integers(
    long: boolean,
    x: Value,
    rounds: boolean,
    otherwise: Value,
  ): void {
    const r = keep(V128);
    x();
    vector(long ? V.F64x2Abs : V.F32x4Abs);
    // (2 ** 31, less a little for doubles, which may be rounded up to it.)
    if (long) c.v128([0, 0x41dfffff, 0, 0x41dfffff]);
    else c.v128([0x4f000000, 0x4f000000, 0x4f000000, 0x4f000000]);
    vector(long ? V.F64x2Lt : V.F32x4Lt);
    vector(V.Not);
    vector(long ? V.I64x2Bitmask : V.I32x4Bitmask);
    if (rounds) {
      otherRounding();
      op(W.I32Or);
    }
    c.seldom(V128);
    otherwise();
    c.otherwise();
    from(r);
    c.close();
  }

  const ROUND: [ps: V, pd: V, ss: W, sd: W][] = [
    [V.F32x4Nearest, V.F64x2Nearest, W.F32Nearest, W.F64Nearest],
    [V.F32x4Floor, V.F64x2Floor, W.F32Floor, W.F64Floor],
    [V.F32x4Ceil, V.F64x2Ceil, W.F32Ceil, W.F64Ceil],
    [V.F32x4Trunc, V.F64x2Trunc, W.F32Trunc, W.F64Trunc],
  ];

  /**
   * 16 bytes of an operation, on the stack: of a (what d has, or VEX's other
   * source) and b, which is null if that's the immediate; `mask` is what a
   * blend goes by.
   */
  function vectorOf(
    what: Sse,
    a: Value,
    b: Value | null,
    imm: number,
    mask: Value,
  ): void {
    const s = b ?? nothing;
    const otherwise = (): void => other(what, a, b, imm);
    const both = (v: V): void => {
      a();
      s();
      vector(v);
    };
    const shuffled = (x: Value, y: Value, bytes: number[]): void => {
      x();
      y();
      c.shuffle(bytes);
    };
    if (SAME[what] !== undefined) return both(SAME[what]);
    if (SHUFFLES[what] !== undefined) return shuffled(a, s, SHUFFLES[what]);
    if (MOVES[what] !== undefined) return shuffled(s, s, MOVES[what]);
    if (what >= Sse.Pmovsxbw && what <= Sse.Pmovzxdq) {
      const k = what - Sse.Pmovsxbw;
      s();
      for (const [low] of steps(k)) vector(low);
      return;
    }
    switch (what) {
      case Sse.Andn:
        s();
        a();
        return vector(V.Andnot);

      // (The second operand, unless the first is less: that's what these do
      // the other way round.)
      case Sse.Minps:
      case Sse.Maxps:
      case Sse.Minpd:
      case Sse.Maxpd:
        s();
        a();
        return vector(
          what === Sse.Minps
            ? V.F32x4Pmin
            : what === Sse.Maxps
              ? V.F32x4Pmax
              : what === Sse.Minpd
                ? V.F64x2Pmin
                : V.F64x2Pmax,
        );
      case Sse.Minss:
      case Sse.Maxss:
      case Sse.Minsd:
      case Sse.Maxsd: {
        const long = what === Sse.Minsd || what === Sse.Maxsd;
        const less = what === Sse.Minss || what === Sse.Minsd;
        s();
        a();
        if (long) vector(less ? V.F64x2Pmin : V.F64x2Pmax);
        else vector(less ? V.F32x4Pmin : V.F32x4Pmax);
        a();
        return c.shuffle(long ? words(0, 1, 6, 7) : words(0, 5, 6, 7));
      }
      case Sse.Rcpps:
        c.v128([0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000]);
        s();
        vector(V.F32x4Div);
        return sure(false, otherwise);

      case Sse.Cvtps2pd:
        s();
        vector(V.F64x2PromoteF32x4);
        return sure(true, otherwise);
      case Sse.Cvtpd2ps:
        s();
        vector(V.F32x4DemoteF64x2);
        return sure(false, otherwise);
      case Sse.Cvtdq2ps:
        s();
        return vector(V.F32x4ConvertI32x4S);
      case Sse.Cvtdq2pd:
        s();
        return vector(V.F64x2ConvertI32x4S);
      case Sse.Cvttps2dq:
      case Sse.Cvtps2dq:
      case Sse.Cvttpd2dq:
      case Sse.Cvtpd2dq: {
        const long = what === Sse.Cvttpd2dq || what === Sse.Cvtpd2dq;
        const rounds = what === Sse.Cvtps2dq || what === Sse.Cvtpd2dq;
        s();
        if (rounds) vector(long ? V.F64x2Nearest : V.F32x4Nearest);
        vector(long ? V.I32x4TruncF64x2S : V.I32x4TruncF32x4S);
        return integers(long, s, rounds, otherwise);
      }
      case Sse.Roundps:
      case Sse.Roundpd:
      case Sse.Roundss:
      case Sse.Roundsd: {
        const long = what === Sse.Roundpd || what === Sse.Roundsd;
        const [ps, pd, ss, sd] = ROUND[imm & 4 ? 0 : imm & 3];
        const near = (): void => {
          if (what === Sse.Roundps || what === Sse.Roundpd) {
            s();
            vector(long ? pd : ps);
            sure(long, otherwise);
          } else
            single(
              a,
              long,
              () => {
                number(s, long);
                op(long ? sd : ss);
              },
              otherwise,
            );
        };
        if (!(imm & 4)) return near();
        otherRounding();
        c.seldom(V128);
        otherwise();
        c.otherwise();
        near();
        return c.close();
      }
      case Sse.Cmpps:
      case Sse.Cmppd:
        return compared(what === Sse.Cmppd, a, s, imm);
      case Sse.Cmpss:
      case Sse.Cmpsd:
        compared(what === Sse.Cmpsd, a, s, imm);
        a();
        return c.shuffle(
          what === Sse.Cmpsd ? words(0, 1, 6, 7) : words(0, 5, 6, 7),
        );
      case Sse.Addsubps:
      case Sse.Addsubpd: {
        const long = what === Sse.Addsubpd;
        both(long ? V.F64x2Sub : V.F32x4Sub);
        both(long ? V.F64x2Add : V.F32x4Add);
        c.shuffle(long ? words(0, 1, 6, 7) : words(0, 5, 2, 7));
        return sure(long, otherwise);
      }
      case Sse.Haddps:
      case Sse.Haddpd:
      case Sse.Hsubps:
      case Sse.Hsubpd: {
        const long = what === Sse.Haddpd || what === Sse.Hsubpd;
        const adds = what === Sse.Haddps || what === Sse.Haddpd;
        shuffled(a, s, long ? words(0, 1, 4, 5) : words(0, 2, 4, 6));
        shuffled(a, s, long ? words(2, 3, 6, 7) : words(1, 3, 5, 7));
        if (long) vector(adds ? V.F64x2Add : V.F64x2Sub);
        else vector(adds ? V.F32x4Add : V.F32x4Sub);
        return sure(long, otherwise);
      }

      case Sse.Shufps:
        return shuffled(
          a,
          s,
          words(
            imm & 3,
            (imm >> 2) & 3,
            4 + ((imm >> 4) & 3),
            4 + ((imm >> 6) & 3),
          ),
        );
      case Sse.Shufpd: {
        const [x, y] = [2 * (imm & 1), 4 + (imm & 2)];
        return shuffled(a, s, words(x, x + 1, y, y + 1));
      }
      case Sse.PermilpdImm: {
        const [x, y] = [2 * (imm & 1), imm & 2];
        return shuffled(s, s, words(x, x + 1, y, y + 1));
      }
      case Sse.Pshufd:
      case Sse.PermilpsImm:
        return shuffled(
          s,
          s,
          words(...[0, 2, 4, 6].map((n) => (imm >> n) & 3)),
        );
      case Sse.Pshuflw:
      case Sse.Pshufhw: {
        const four = [0, 2, 4, 6].map((n) => (imm >> n) & 3);
        return shuffled(
          s,
          s,
          what === Sse.Pshuflw
            ? halves(...four, 4, 5, 6, 7)
            : halves(0, 1, 2, 3, ...four.map((n) => n + 4)),
        );
      }
      case Sse.Psrldq:
      case Sse.Pslldq:
      case Sse.Palignr: {
        const n = Math.min(imm, 32);
        const at = Array.from({ length: 16 }, (_, k) => k);
        if (what === Sse.Pslldq)
          return shuffled(
            nothing,
            a,
            at.map((k) => (k < n ? 0 : 16 + k - n)),
          );
        if (what === Sse.Psrldq)
          return shuffled(
            a,
            nothing,
            at.map((k) => Math.min(k + n, 16)),
          );
        if (n < 16)
          return shuffled(
            s,
            a,
            at.map((k) => k + n),
          );
        return shuffled(
          a,
          nothing,
          at.map((k) => Math.min(k + n - 16, 16)),
        );
      }
      case Sse.Pshufb:
        // (What's to be 0 is out of reach: that gives 0 here, too.)
        a();
        s();
        c.v128([0x8f8f8f8f, 0x8f8f8f8f, 0x8f8f8f8f, 0x8f8f8f8f]);
        vector(V.And);
        return vector(relaxed ? V.RelaxedSwizzle : V.Swizzle);
      case Sse.Blendps:
      case Sse.Pblendd:
        return shuffled(
          a,
          s,
          words(...[0, 1, 2, 3].map((n) => ((imm >> n) & 1 ? n + 4 : n))),
        );
      case Sse.Blendpd:
        return shuffled(
          a,
          s,
          words(
            ...[0, 1, 2, 3].map((n) => ((imm >> (n >> 1)) & 1 ? n + 4 : n)),
          ),
        );
      case Sse.Pblendw:
        return shuffled(
          a,
          s,
          halves(
            ...[0, 1, 2, 3, 4, 5, 6, 7].map((n) =>
              (imm >> n) & 1 ? n + 8 : n,
            ),
          ),
        );
      case Sse.Blendvps:
      case Sse.Blendvpd:
      case Sse.Pblendvb:
        s();
        a();
        // (Which are below 0: CPUs have no shifts of 1 and 8 bytes for that.)
        nothing();
        mask();
        if (what === Sse.Pblendvb) {
          vector(V.I8x16GtS);
          return vector(relaxed ? V.I8x16Laneselect : V.Bitselect);
        }
        if (what === Sse.Blendvps) {
          vector(V.I32x4GtS);
          return vector(relaxed ? V.I32x4Laneselect : V.Bitselect);
        }
        vector(V.I64x2GtS);
        return vector(relaxed ? V.I64x2Laneselect : V.Bitselect);
      case Sse.Insertps: {
        const to = (imm >> 4) & 3;
        shuffled(
          a,
          s,
          words(...[0, 1, 2, 3].map((n) => (n === to ? 4 + (imm >> 6) : n))),
        );
        if ((imm & 15) === 0) return;
        nothing();
        return c.shuffle(
          words(...[0, 1, 2, 3].map((n) => ((imm >> n) & 1 ? 4 : n))),
        );
      }

      case Sse.Pmulhw:
      case Sse.Pmulhuw: {
        const signs = what === Sse.Pmulhw;
        both(signs ? V.I32x4ExtmulLowS : V.I32x4ExtmulLowU);
        both(signs ? V.I32x4ExtmulHighS : V.I32x4ExtmulHighU);
        return c.shuffle(halves(1, 3, 5, 7, 9, 11, 13, 15));
      }
      case Sse.Pmuludq:
      case Sse.Pmuldq:
        shuffled(a, a, words(0, 2, 0, 2));
        shuffled(s, s, words(0, 2, 0, 2));
        return vector(
          what === Sse.Pmuldq ? V.I64x2ExtmulLowS : V.I64x2ExtmulLowU,
        );
      case Sse.Pmulhrsw:
        both(V.I16x8Q15mulr);
        // (-1 times -1, which isn't 1 there but -1.)
        both(V.And);
        c.v128([0x80008000, 0x80008000, 0x80008000, 0x80008000]);
        vector(V.I16x8Eq);
        a();
        s();
        vector(V.I16x8Eq);
        vector(V.And);
        return vector(V.Xor);
      case Sse.Pmaddubsw: {
        const part = (v: Value, how: V, first: boolean): void => {
          v();
          if (first) {
            i32(8);
            vector(V.I16x8Shl);
          }
          i32(8);
          vector(how);
        };
        for (const even of [true, false]) {
          part(a, V.I16x8ShrU, even);
          part(s, V.I16x8ShrS, even);
          vector(V.I16x8Mul);
        }
        return vector(V.I16x8AddSatS);
      }
      case Sse.Psadbw: {
        both(V.I8x16SubSatU);
        s();
        a();
        vector(V.I8x16SubSatU);
        vector(V.Or);
        vector(V.I16x8ExtaddU);
        vector(V.I32x4ExtaddU);
        const t = temp(V128);
        c.tee(t);
        i32(32);
        vector(V.I64x2ShrU);
        from(t);
        c.v128([-1, 0, -1, 0]);
        vector(V.And);
        return vector(V.I64x2Add);
      }
      case Sse.Phaddw:
      case Sse.Phaddsw:
      case Sse.Phsubw:
      case Sse.Phsubsw:
        shuffled(a, s, halves(0, 2, 4, 6, 8, 10, 12, 14));
        shuffled(a, s, halves(1, 3, 5, 7, 9, 11, 13, 15));
        return vector(
          what === Sse.Phaddw
            ? V.I16x8Add
            : what === Sse.Phaddsw
              ? V.I16x8AddSatS
              : what === Sse.Phsubw
                ? V.I16x8Sub
                : V.I16x8SubSatS,
        );
      case Sse.Phaddd:
      case Sse.Phsubd:
        shuffled(a, s, words(0, 2, 4, 6));
        shuffled(a, s, words(1, 3, 5, 7));
        return vector(what === Sse.Phaddd ? V.I32x4Add : V.I32x4Sub);
      case Sse.Pabsb:
        s();
        return vector(V.I8x16Abs);
      case Sse.Pabsw:
        s();
        return vector(V.I16x8Abs);
      case Sse.Pabsd:
        s();
        return vector(V.I32x4Abs);
      case Sse.Psignb:
      case Sse.Psignw:
      case Sse.Psignd: {
        const [lt, sub, ne] =
          what === Sse.Psignb
            ? [V.I8x16LtS, V.I8x16Sub, V.I8x16Ne]
            : what === Sse.Psignw
              ? [V.I16x8LtS, V.I16x8Sub, V.I16x8Ne]
              : [V.I32x4LtS, V.I32x4Sub, V.I32x4Ne];
        s();
        nothing();
        vector(lt);
        const m = keep(V128);
        a();
        from(m);
        vector(V.Xor);
        from(m);
        vector(sub);
        s();
        nothing();
        vector(ne);
        return vector(V.And);
      }

      case Sse.Psrlw:
      case Sse.Psraw:
      case Sse.Psllw:
      case Sse.Psrld:
      case Sse.Psrad:
      case Sse.Pslld:
      case Sse.Psrlq:
      case Sse.Psllq: {
        const [v, bits] = SHIFTS[what];
        const signs = what === Sse.Psraw || what === Sse.Psrad;
        if (b === null) {
          if (imm >= bits && !signs) return nothing();
          a();
          i32(Math.min(imm, bits - 1));
          return vector(v);
        }
        b();
        c.lane(V.I64x2Extract, 0);
        const n = keep(I64);
        const within = (): void => {
          from(n);
          i64(bits, 0);
          op(W.I64LtU);
        };
        a();
        if (signs) {
          from(n);
          op(W.I32WrapI64);
          i32(bits - 1);
          within();
          op(W.Select);
          return vector(v);
        }
        from(n);
        op(W.I32WrapI64);
        vector(v);
        nothing();
        within();
        return op(W.Select);
      }
    }
    otherwise();
  }
  const steps = (k: number): [V, V][] => {
    const all = LONGER[k < 6 ? "signed" : "unsigned"];
    return all.slice(...STEPS[k % 6]);
  };
  const SHIFTS: { [what: number]: [V, number] } = {
    [Sse.Psrlw]: [V.I16x8ShrU, 16],
    [Sse.Psraw]: [V.I16x8ShrS, 16],
    [Sse.Psllw]: [V.I16x8Shl, 16],
    [Sse.Psrld]: [V.I32x4ShrU, 32],
    [Sse.Psrad]: [V.I32x4ShrS, 32],
    [Sse.Pslld]: [V.I32x4Shl, 32],
    [Sse.Psrlq]: [V.I64x2ShrU, 64],
    [Sse.Psllq]: [V.I64x2Shl, 64],
  };

  /** AVX's of each half: d = f(v, s), or f(s). */
  function each(i: Insn): void {
    const { d, aux: what, imm } = i;
    const v = i.v < 0 ? d : i.v;
    if (i.s === v && ITSELF[what] !== undefined) {
      same(ITSELF[what]);
      setV(d);
      if (i.vex === 1 || ITSELF[what] === 0) return clear(d);
      same(ITSELF[what]);
      return setV(d + UPPER_HALF);
    }
    if (passesOn(what)) {
      const halves = i.vex === 1 ? [0] : [0, 1];
      room(halves.length);
      const s = sources(i, halves);
      halves
        .map((n) => numeric(what, source(v + n * UPPER_HALF), s[n]))
        .forEach((r, n) => holds(d + n * UPPER_HALF, r));
      if (i.vex === 1) clear(d);
      return;
    }
    const s = i.s === IMM ? null : operand(i);
    const counts = what >= Sse.Psrlw && what <= Sse.Psllq;
    const half = (n: number): void =>
      vectorOf(
        what,
        () => getV(v + n * UPPER_HALF),
        // (What a shift's count is of has no upper half.)
        s === null ? null : () => s(counts ? 0 : n),
        n && !blends(what) ? upperImmediate(what, imm) : imm,
        () => getV(imm + n * UPPER_HALF),
      );
    half(0);
    if (i.vex === 1) {
      setV(d);
      return clear(d);
    }
    // (Not before the other is worked out: d may be what that's of.)
    const low = keep(V128);
    half(1);
    setV(d + UPPER_HALF);
    from(low);
    setV(d);
  }
  const blends = (what: Sse): boolean =>
    what >= Sse.Blendvps && what <= Sse.Pblendvb;

  /** AVX's of all 32 bytes at once. */
  function whole(i: Insn): void {
    const { d, v, aux: what, imm } = i;
    const s = operand(i);
    const two = (low: Value, high: Value): void => {
      low();
      const t = keep(V128);
      if (i.vex === 2) {
        high();
        setV(d + UPPER_HALF);
      }
      from(t);
      setV(d);
      if (i.vex === 1) clear(d);
    };
    const same = (f: Value): void => {
      f();
      const t = keep(V128);
      two(
        () => from(t),
        () => from(t),
      );
    };
    const lower = (): void => s(0);
    switch (what) {
      case Whole.Broadcastb:
      case Whole.Broadcastw:
      case Whole.Broadcastd:
      case Whole.Broadcastq:
        return same(() => {
          lower();
          lower();
          c.shuffle(
            what === Whole.Broadcastb
              ? new Array<number>(16).fill(0)
              : what === Whole.Broadcastw
                ? halves(0, 0, 0, 0, 0, 0, 0, 0)
                : what === Whole.Broadcastd
                  ? words(0, 0, 0, 0)
                  : words(0, 1, 0, 1),
          );
        });
      case Whole.Broadcast128:
        return same(lower);
      case Whole.Permq: {
        const half = (by: number) => (): void => {
          const [x, y] = [(imm >> by) & 3, (imm >> (by + 2)) & 3];
          s(x >> 1);
          s(y >> 1);
          const [p, q] = [2 * (x & 1), 4 + 2 * (y & 1)];
          c.shuffle(words(p, p + 1, q, q + 1));
        };
        return two(half(0), half(4));
      }
      case Whole.Perm128: {
        const half = (how: number) => (): void => {
          if (how & 8) nothing();
          else if (how & 2) s(how & 1);
          else getV(v + (how & 1) * UPPER_HALF);
        };
        return two(half(imm & 15), half((imm >> 4) & 15));
      }
      case Whole.Insert128:
        return two(
          imm & 1 ? () => getV(v) : lower,
          imm & 1 ? lower : () => getV(v + UPPER_HALF),
        );
      case Whole.Cvtdq2pd:
      case Whole.Cvtps2pd: {
        const what1 = what === Whole.Cvtdq2pd ? Sse.Cvtdq2pd : Sse.Cvtps2pd;
        return two(
          () => vectorOf(what1, lower, lower, 0, nothing),
          () => {
            lower();
            lower();
            c.shuffle(words(2, 3, 2, 3));
            const t = keep(V128);
            const upper = (): void => from(t);
            vectorOf(what1, upper, upper, 0, nothing);
          },
        );
      }
    }
    if (what >= Whole.Pmovsxbw && what <= Whole.Pmovzxdq) {
      const all = steps(what - Whole.Pmovsxbw);
      const [low, high] = all[all.length - 1];
      lower();
      for (const [l] of all.slice(0, -1)) vector(l);
      const t = keep(V128);
      const half = (w: V) => (): void => {
        from(t);
        vector(w);
      };
      return two(half(low), half(high));
    }
    // The rest is sse.ts's.
    for (const n of [0, 1]) {
      if (v >= 0)
        storeV(OTHER + n * UPPER_HALF, () => getV(v + n * UPPER_HALF));
      if (n === 0 || i.s !== MEM || i.size === 32)
        storeV(TEMP + n * UPPER_HALF, () => s(n));
    }
    for (const n of [what, GIVEN, OTHER, TEMP, imm]) i32(n);
    call("whole");
    two(
      () => loadV(GIVEN),
      () => loadV(GIVEN + UPPER_HALF),
    );
  }

  /** FMA's: the engine's own, if that's rounded once; what's a NaN, and all of it if not, is sse.ts's. */
  /** FMA by sse.ts. */
  function fusedByOthers(how: number, D: Value, O: Value, s: Value): void {
    storeV(GIVEN, D);
    storeV(OTHER, O);
    storeV(TEMP, s);
    for (const k of [GIVEN, OTHER, TEMP, how, 0]) i32(k);
    call("fma");
    loadV(GIVEN);
  }
  /** FMA of 16 bytes: `how` is VFma's `aux`, D the destination, O the other register. */
  function fusedOf(how: number, D: Source, O: Source, s: Source): Result {
    const kind = how & 7;
    const form = (how >> 3) & 3;
    const long = (how & 32) !== 0;
    const one = (how & 64) !== 0;
    const of = form === 0 ? [D, s, O] : form === 1 ? [O, D, s] : [O, s, D];
    for (const x of of) {
      if (one && typeof x !== "number" && x.one && x.long === long) {
        from(x.out);
        vector(long ? V.F64x2Splat : V.F32x4Splat);
      } else full(x);
    }
    if (kind > 3) {
      // (Every other one is taken away.)
      const [e, o] = kind === 4 ? [0x80000000, 0] : [0, 0x80000000];
      c.v128(long ? [0, e, 0, o] : [e, o, e, o]);
      vector(V.Xor);
    } else if (kind & 1) vector(long ? V.F64x2Neg : V.F32x4Neg);
    const minus = kind < 4 && (kind & 2) !== 0;
    if (long) vector(minus ? V.F64x2Nmadd : V.F64x2Madd);
    else vector(minus ? V.F32x4Nmadd : V.F32x4Madd);
    if (one) c.lane(long ? V.F64x2Extract : V.F32x4Extract, 0);
    return pend(one, long, false, of, D, () =>
      fusedByOthers(
        how,
        () => full(D),
        () => full(O),
        () => full(s),
      ),
    );
  }
  function multiplyAdd(i: Insn): void {
    const { d, v, aux: how } = i;
    const halves = (how & 64) !== 0 || i.vex === 1 ? [0] : [0, 1];
    if (!fused) {
      const s = operand(i);
      const done = halves.map((n) => {
        const at = n * UPPER_HALF;
        fusedByOthers(
          how,
          () => getV(d + at),
          () => getV(v + at),
          () => s(n),
        );
        return keep(V128);
      });
      done.forEach((t, n) => {
        from(t);
        setV(d + n * UPPER_HALF);
      });
    } else {
      room(halves.length);
      const s = sources(i, halves);
      const made = halves.map((n) =>
        fusedOf(
          how,
          source(d + n * UPPER_HALF),
          source(v + n * UPPER_HALF),
          s[n],
        ),
      );
      made.forEach((r, n) => holds(d + n * UPPER_HALF, r));
    }
    if (halves.length === 1) clear(d);
  }

  // ---------------------------------------------------- AVX-512

  // What there's of it in locals is what AVX has there: the lower half of the
  // first 16 registers. Everything else is in the state, always as it is.

  /** Of those 16, whose upper halves are known to be there: see state.ts's ZUPPERS. */
  let there = 0;
  const slotOf = (r: number, q: number): number =>
    r >= 16
      ? Z16 + 4 * (r - 16) + q
      : q < 2
        ? r + q * UPPER_HALF
        : ZHI + 2 * r + q - 2;
  const setUppers = (bits: number, set: boolean): void =>
    store(W.I32Store, ZUPPERS, () => {
      load(W.I32Load, ZUPPERS);
      i32(set ? bits : ~bits);
      op(set ? W.I32Or : W.I32And);
    });
  /** Makes the upper half of one of the first 16 what the state has of it: 0, if it's not there. */
  function ensure(r: number): void {
    if (r >= 16 || (there >> r) & 1) return;
    load(W.I32Load, ZUPPERS);
    i32(1 << r);
    op(W.I32And);
    op(W.I32Eqz);
    c.open(W.If);
    for (const q of [2, 3]) storeV(slotOf(r, q), nothing);
    setUppers(1 << r, true);
    c.close();
    there |= 1 << r;
  }
  /** Sixteen bytes of a register, on the stack: `q` is which. */
  function part(r: number, q: number): void {
    if (r < 16 && q < 2) return getV(r + q * UPPER_HALF);
    loadV(slotOf(r, q));
  }
  /** A register gets what's in locals, 16 bytes each, and 0 above that. */
  function putAll(r: number, all: number[]): void {
    all.forEach((t, q) => {
      if (r < 16 && q < 2) {
        from(t);
        setV(r + q * UPPER_HALF);
      } else storeV(slotOf(r, q), () => from(t));
    });
    if (r >= 16) {
      for (let q = all.length; q < 4; q++) storeV(slotOf(r, q), nothing);
      return;
    }
    if (all.length === 1) clear(r);
    const bit = 1 << r;
    if (all.length < 4) {
      setUppers(bit, false);
      there &= ~bit;
    } else if (!(there & bit)) {
      setUppers(bit, true);
      there |= bit;
    }
  }
  /** All ones for each element of 16 bytes that a mask has. */
  function maskOf(k: number, q: number, size: number): void {
    const n = 16 / size;
    i32(0);
    c.access(W.I32Load16U, OWN, 4 * (KREG + 2 * k) + ((q * n) >> 3));
    const by = (q * n) & 7;
    let bits: number[];
    if (size >= 4) {
      vector(V.I32x4Splat);
      const [x, y] = [1 << by, 2 << by];
      bits = size === 8 ? [x, x, y, y] : [x, y, 4 << by, 8 << by];
    } else if (size === 2) {
      vector(V.I16x8Splat);
      bits = [0x20001, 0x80004, 0x200010, 0x800040];
    } else {
      vector(V.I16x8Splat);
      const t = temp(V128);
      c.tee(t);
      from(t);
      c.shuffle([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]);
      bits = [0x08040201, 0x80402010 | 0, 0x08040201, 0x80402010 | 0];
    }
    c.v128(bits);
    vector(V.And);
    c.v128(bits);
    vector(size === 1 ? V.I8x16Eq : size === 2 ? V.I16x8Eq : V.I32x4Eq);
  }
  /** Locals with what an instruction made go where it says, as far as its mask does. */
  function finishAll(
    i: Insn,
    all: number[],
    size = i.evex!.form.size,
    rest: ((q: number) => void) | null = null,
  ): void {
    const { k, zeroing } = i.evex!;
    if (k !== 0)
      all.forEach((t, q) => {
        from(t);
        if (zeroing) nothing();
        else if (rest !== null) rest(q);
        else part(i.d, q);
        maskOf(k, q, size);
        vector(V.Bitselect);
        c.set(t);
      });
    putAll(i.d, all);
  }
  /** Whether an address is one that more of may be asked for: base, index and what's not too far. */
  const plainly = (i: Insn): boolean =>
    i.seg === 0 &&
    !i.a32 &&
    (i.index >= 0 || (i.base >= 0 && Math.abs(i.disp) < EDGE - 64));
  /** So many bytes of memory, in locals of 16 each. */
  function block16(i: Insn, bytes: number): number[] {
    const all = Array.from({ length: bytes >> 4 }, () => temp(V128));
    read(memory(i), bytes, false, None, (m, offset, address) => {
      address();
      const at = keep(I32);
      all.forEach((t, n) => {
        from(at);
        c.accessVector(V.Load, m, offset + 16 * n);
        c.set(t);
      });
    });
    return all;
  }
  /** The other source, by its 16 bytes: a register, or memory, `bytes` of it. */
  function sourceOf(i: Insn, bytes: number): (q: number) => void {
    const { bcast } = i.evex!;
    if (i.s !== MEM) return (q) => part(i.s, q);
    if (!bcast && bytes >= 16) {
      const all = block16(i, bytes);
      return (q) => from(all[q]);
    }
    const v = bcast
      ? bytes === 8
        ? V.Load64Splat
        : V.Load32Splat
      : bytes === 8
        ? V.Load64Zero
        : V.Load32Zero;
    read(memory(i), bytes, false, V128, (m, offset, address) => {
      address();
      c.accessVector(v, m, offset);
    });
    const t = keep(V128);
    return () => from(t);
  }
  function storeAll(i: Insn, all: number[], size: number): void {
    const { k } = i.evex!;
    const bytes = 16 * all.length;
    if (k !== 0) {
      // (What the mask leaves out is written as it was.)
      const was = block16({ ...i, s: MEM }, bytes);
      all.forEach((t, q) => {
        from(t);
        from(was[q]);
        maskOf(k, q, size);
        vector(V.Bitselect);
        c.set(t);
      });
    }
    write(memory(i), bytes, false, (m, offset, address) => {
      address();
      const at = keep(I32);
      all.forEach((t, n) => {
        from(at);
        from(t);
        c.accessVector(V.Store, m, offset + 16 * n);
      });
    });
  }
  /** What each 16 bytes come to is kept, before any of it is written. */
  const made = (parts: number, f: (q: number) => void): number[] =>
    Array.from({ length: parts }, (_, q) => {
      f(q);
      return keep(V128);
    });
  /** What's compared, all ones where it's so: a mask's bits. */
  function collect(
    i: Insn,
    parts: number,
    size: number,
    f: (q: number) => void,
  ): void {
    const n = 16 / size;
    const wide = parts * n > 32;
    for (let q = 0; q < parts; q++) {
      f(q);
      vector(
        size === 1
          ? V.I8x16Bitmask
          : size === 2
            ? V.I16x8Bitmask
            : size === 4
              ? V.I32x4Bitmask
              : V.I64x2Bitmask,
      );
      if (wide) {
        op(W.I64ExtendI32U);
        if (q > 0) {
          i64(q * n, 0);
          op(W.I64Shl);
          op(W.I64Or);
        }
      } else if (q > 0) {
        i32(q * n);
        op(W.I32Shl);
        op(W.I32Or);
      }
    }
    if (!wide) op(W.I64ExtendI32U);
    const { k } = i.evex!;
    if (k !== 0) {
      load(W.I64Load, KREG + 2 * k);
      op(W.I64And);
    }
    const t = keep(I64);
    store(W.I64Store, KREG + 2 * i.d, () => from(t));
  }
  /** Integers compared: `how` is an immediate's three bits. */
  function comparedIntegers(
    size: number,
    signed: boolean,
    how: number,
    a: Value,
    b: Value,
  ): void {
    const pick = (...v: V[]): void =>
      vector(v[size === 1 ? 0 : size === 2 ? 1 : size === 4 ? 2 : 3]);
    const invert = (): void => vector(V.Not);
    const equal = (): void => pick(V.I8x16Eq, V.I16x8Eq, V.I32x4Eq, V.I64x2Eq);
    if ((how & 3) === 3) return same(how & 4 ? -1 : 0);
    if ((how & 3) === 0) {
      a();
      b();
      equal();
      return how & 4 ? invert() : undefined;
    }
    // a < b, or a <= b, which is that b < a isn't so.
    const [x, y] = (how & 3) === 1 ? [a, b] : [b, a];
    const not = ((how & 3) === 2) !== how > 3;
    if (signed || size === 8) {
      for (const v of [y, x]) {
        v();
        if (signed) continue;
        c.v128([0, 0x80000000, 0, 0x80000000]);
        vector(V.Xor);
      }
      pick(V.I8x16GtS, V.I16x8GtS, V.I32x4GtS, V.I64x2GtS);
      return not ? invert() : undefined;
    }
    // (x >= y: the greater of them is x.)
    x();
    y();
    pick(V.I8x16MaxU, V.I16x8MaxU, V.I32x4MaxU);
    x();
    equal();
    if (!not) invert();
  }

  /** Conversions that SSE has: what each is of, by `convert`'s kinds (see evex.ts). */
  const CONVERSIONS: { [op: number]: Sse } = {
    [0 | (1 << 3)]: Sse.Cvtps2pd,
    [1 | (0 << 3)]: Sse.Cvtpd2ps,
    [2 | (0 << 3)]: Sse.Cvtdq2ps,
    [2 | (1 << 3)]: Sse.Cvtdq2pd,
    [0 | (2 << 3) | 64]: Sse.Cvttps2dq,
    [1 | (2 << 3) | 64]: Sse.Cvttpd2dq,
  };

  /** An instruction of EVEX's: whether it was done, before which nothing was. */
  function evex(i: Insn): boolean {
    const e = i.evex!;
    const { form, length, k, bcast } = e;
    const { size, name, op: what } = form;
    const memory = i.s === MEM || i.d === MEM;
    if (memory && !plainly(i)) return false;
    const parts = length >> 4;
    const bytes = bytesOf(form, length, bcast);
    /** Registers of which there's more than AVX has. */
    const whole = (...all: number[]): void => {
      if (length === 64) for (const r of all) if (r >= 0 && r < 32) ensure(r);
    };
    const old = k !== 0 && !e.zeroing && form.reg === "v" && i.d !== MEM;
    switch (name) {
      case "move": {
        if (k !== 0 && i.d === MEM && guest.shared) return false;
        if (memory && what !== 0) {
          // (All of it has to be aligned; how far something is from the program always is the same.)
          if (i.base === RIP) {
            if ((pc + i.len + i.disp) & (length - 1)) return false;
          } else {
            low(i);
            i32(i.disp);
            op(W.I32Add);
            i32(length - 1);
            op(W.I32And);
            giveUpIf();
          }
        }
        whole(i.s, old ? i.d : -1);
        const s = sourceOf(i, length);
        const all = made(parts, s);
        if (i.d === MEM) storeAll(i, all, size);
        else finishAll(i, all);
        return true;
      }
      case "lanes": {
        whole(i.v, i.s, old ? i.d : -1);
        const s = sourceOf(i, bytes);
        if (passesOn(what)) {
          const [a, b] = [made(parts, (q) => part(i.v, q)), made(parts, s)];
          const all = a.map((x, q) => numeric(what, x, b[q]));
          look();
          unseen.length = 0;
          finishAll(
            i,
            all.map((r) => r.out),
          );
          for (const l of lasting.values()) l.used = 0;
          return true;
        }
        let { imm } = i;
        finishAll(
          i,
          made(parts, (q) => {
            if (q > 0) imm = upperImmediate(what, imm);
            vectorOf(
              what,
              () => part(i.v, q),
              () => s(q),
              imm,
              nothing,
            );
          }),
        );
        return true;
      }
      case "lanesOfOne": {
        whole(i.s, old ? i.d : -1);
        const s = sourceOf(i, bytes);
        if (passesOn(what)) {
          const b = made(parts, s);
          const all = b.map((x) => numeric(what, x, x));
          look();
          unseen.length = 0;
          finishAll(
            i,
            all.map((r) => r.out),
          );
          for (const l of lasting.values()) l.used = 0;
          return true;
        }
        let { imm } = i;
        finishAll(
          i,
          made(parts, (q) => {
            if (q > 0) imm = upperImmediate(what, imm);
            const v = (): void => s(q);
            vectorOf(what, v, v, imm, nothing);
          }),
        );
        return true;
      }
      case "fused": {
        if (!fused) return false;
        whole(i.v, i.s, i.d);
        const s = sourceOf(i, bytes);
        const [a, b, d] = [
          made(parts, (q) => part(i.v, q)),
          made(parts, s),
          made(parts, (q) => part(i.d, q)),
        ];
        const all = a.map((x, q) => fusedOf(what, d[q], x, b[q]));
        look();
        unseen.length = 0;
        finishAll(
          i,
          all.map((r) => r.out),
        );
        for (const l of lasting.values()) l.used = 0;
        return true;
      }
      case "first":
      case "convertFirst":
      case "fused1": {
        if (k !== 0 || (name === "fused1" && !fused)) return false;
        const s = sourceOf(i, form.tuple as number);
        const [a] = made(1, () => part(i.v, 0));
        const [b] = made(1, () => s(0));
        if (name !== "fused1" && !passesOn(what)) {
          vectorOf(
            what,
            () => from(a),
            () => from(b),
            0,
            nothing,
          );
          putAll(i.d, [keep(V128)]);
          return true;
        }
        const r =
          name === "fused1"
            ? fusedOf(what, made(1, () => part(i.d, 0))[0], a, b)
            : numeric(what, a, b);
        look();
        unseen.length = 0;
        full(r);
        putAll(i.d, [keep(V128)]);
        for (const l of lasting.values()) l.used = 0;
        return true;
      }
      case "moveOne": {
        if (k !== 0) return false;
        if (i.d === MEM) {
          part(i.s, 0);
          c.lane(size === 8 ? V.I64x2Extract : V.I32x4Extract, 0);
          const t = keep(size === 8 ? I64 : I32);
          put(generalMemory(i), size, () => from(t));
          return true;
        }
        const s = sourceOf(i, size);
        s(0);
        if (i.s !== MEM) {
          part(i.v, 0);
          c.shuffle(size === 8 ? words(0, 1, 6, 7) : words(0, 5, 6, 7));
        }
        putAll(i.d, [keep(V128)]);
        return true;
      }
      case "lowQuad": {
        if (i.d === MEM) {
          part(i.s, 0);
          c.lane(V.I64x2Extract, 0);
          const t = keep(I64);
          put(generalMemory(i), 8, () => from(t));
          return true;
        }
        const s = sourceOf(i, 8);
        s(0);
        nothing();
        c.shuffle(words(0, 1, 4, 4));
        putAll(i.d, [keep(V128)]);
        return true;
      }
      case "fromGeneral":
        if (i.s === MEM) sourceOf(i, size)(0);
        else {
          nothing();
          register(i.s, size);
          c.lane(size === 8 ? V.I64x2Replace : V.I32x4Replace, 0);
        }
        putAll(i.d, [keep(V128)]);
        return true;
      case "toGeneral": {
        part(i.s, 0);
        c.lane(size === 8 ? V.I64x2Extract : V.I32x4Extract, 0);
        const t = keep(size === 8 ? I64 : I32);
        if (i.d === MEM) put(generalMemory(i), size, () => from(t));
        else {
          from(t);
          setSized(i.d, size);
        }
        return true;
      }
      case "compareFlags": {
        const long = size === 8;
        const s = sourceOf(i, size);
        if (live === 0) {
          flags = { at: "nowhere" };
          return true;
        }
        for (const [v, to] of [
          [(): void => part(i.d, 0), ax],
          [(): void => s(0), bx],
        ] as [Value, number][]) {
          number(v, long);
          if (!long) op(W.F64PromoteF32);
          c.set(to);
        }
        flags = { at: "floats" };
        return true;
      }
      case "blend": {
        whole(i.v, i.s);
        const s = sourceOf(i, bytes);
        finishAll(i, made(parts, s), size, (q) => part(i.v, q));
        return true;
      }
      case "ternary": {
        whole(i.v, i.s, i.d);
        const s = sourceOf(i, bytes);
        // Which products of the three there's an odd number of: bits 0-2 of `n` say of which.
        const odd = Array.from({ length: 8 }, (_, n) => {
          let r = 0;
          for (let m = 0; m < 8; m++) if ((m & ~n) === 0) r ^= i.imm >> m;
          return r & 1;
        });
        finishAll(
          i,
          made(parts, (q) => {
            const of = [
              (): void => s(q),
              (): void => part(i.v, q),
              (): void => part(i.d, q),
            ];
            let some = false;
            for (let n = 1; n < 8; n++) {
              if (!odd[n]) continue;
              let more = false;
              of.forEach((v, m) => {
                if (!((n >> m) & 1)) return;
                v();
                if (more) vector(V.And);
                more = true;
              });
              if (some) vector(V.Xor);
              some = true;
            }
            if (!some) same(odd[0] ? -1 : 0);
            else if (odd[0]) vector(V.Not);
          }),
        );
        return true;
      }
      case "repeat": {
        if (what < 4 && i.s === MEM) return false;
        whole(old ? i.d : -1);
        const s = form.rm === "g" ? null : sourceOf(i, what);
        const all = made(what === 32 ? 2 : 1, (q) => {
          if (s === null) {
            register(i.s, size);
            return vector(
              [V.I8x16Splat, V.I16x8Splat, V.I32x4Splat, V.I64x2Splat][
                sizeIndex(size)
              ],
            );
          }
          s(q);
          if (what >= 16) return;
          s(q);
          c.shuffle(
            what === 1
              ? new Array<number>(16).fill(0)
              : what === 2
                ? halves(0, 0, 0, 0, 0, 0, 0, 0)
                : what === 4
                  ? words(0, 0, 0, 0)
                  : words(0, 1, 0, 1),
          );
        });
        finishAll(
          i,
          made(parts, (q) => from(all[q % all.length])),
        );
        return true;
      }
      case "shiftBy":
      case "shiftAll": {
        const by = name === "shiftBy";
        whole(by ? i.s : i.v, old ? i.d : -1);
        const s = sourceOf(i, bytes);
        finishAll(
          i,
          made(parts, (q) =>
            vectorOf(
              what,
              () => (by ? s(q) : part(i.v, q)),
              by ? null : () => s(0),
              i.imm,
              nothing,
            ),
          ),
        );
        return true;
      }
      case "rotateBy": {
        whole(i.s, old ? i.d : -1);
        const s = sourceOf(i, bytes);
        const bits = 8 * size;
        const left = (what === 1 ? i.imm : -i.imm) & (bits - 1);
        const long = size === 8;
        finishAll(
          i,
          made(parts, (q) => {
            s(q);
            if (left === 0) return;
            i32(left);
            vector(long ? V.I64x2Shl : V.I32x4Shl);
            s(q);
            i32(bits - left);
            vector(long ? V.I64x2ShrU : V.I32x4ShrU);
            vector(V.Or);
          }),
        );
        return true;
      }
      case "permuteBy": {
        whole(i.s, old ? i.d : -1);
        const s = sourceOf(i, bytes);
        finishAll(
          i,
          made(parts, (q) => {
            const [x, y] = [0, 1].map(
              (n) => (i.imm >> (2 * ((2 * q + n) & 3))) & 3,
            );
            s((q & 2) | (x >> 1));
            s((q & 2) | (y >> 1));
            const [a, b] = [2 * (x & 1), 4 + 2 * (y & 1)];
            c.shuffle(words(a, a + 1, b, b + 1));
          }),
        );
        return true;
      }
      case "shuffleLanes": {
        whole(i.v, i.s, old ? i.d : -1);
        const s = sourceOf(i, bytes);
        const bits = parts === 4 ? 2 : 1;
        finishAll(
          i,
          made(parts, (q) => {
            const n = (i.imm >> (q * bits)) & (parts - 1);
            if (2 * q < parts) part(i.v, n);
            else s(n);
          }),
        );
        return true;
      }
      case "align": {
        whole(i.v, i.s, old ? i.d : -1);
        const s = sourceOf(i, bytes);
        const by = (i.imm & (length / size - 1)) * size;
        const at = (n: number): void => {
          if (n < parts) s(n);
          else part(i.v, n - parts);
        };
        finishAll(
          i,
          made(parts, (q) => {
            const n = q + (by >> 4);
            at(n);
            if ((by & 15) === 0) return;
            at(n + 1);
            c.shuffle(Array.from({ length: 16 }, (_, m) => m + (by & 15)));
          }),
        );
        return true;
      }
      case "insertPart": {
        whole(i.v, old ? i.d : -1);
        const s = sourceOf(i, what);
        const n = what >> 4;
        const to = (i.imm & (length / what - 1)) * n;
        finishAll(
          i,
          made(parts, (q) => {
            if (q >= to && q < to + n) s(q - to);
            else part(i.v, q);
          }),
        );
        return true;
      }
      case "extractPart": {
        if (k !== 0) return false;
        whole(i.s);
        const n = what >> 4;
        const first = (i.imm & (length / what - 1)) * n;
        const all = made(n, (q) => part(i.s, first + q));
        if (i.d === MEM) storeAll(i, all, size);
        else putAll(i.d, all);
        return true;
      }
      case "extend": {
        const from1 = what & 15;
        if (bytes < 4) return false;
        whole(old ? i.d : -1);
        const s = sourceOf(i, bytes);
        const signs = (what & 16) !== 0;
        const steps = LONGER[signs ? "signed" : "unsigned"].slice(
          sizeIndex(from1),
          sizeIndex(size),
        );
        const each = (16 * from1) / size;
        finishAll(
          i,
          made(parts, (q) => {
            const at = q * each;
            const v = (): void => s(at >> 4);
            v();
            if (at & 15) {
              v();
              c.shuffle(
                Array.from({ length: 16 }, (_, m) => ((at & 15) + m) & 15),
              );
            }
            for (const [low] of steps) vector(low);
          }),
        );
        return true;
      }
      case "convert": {
        const sse = CONVERSIONS[what];
        if (sse === undefined) return false;
        const of = form.bcast;
        whole(of > size ? -1 : old ? i.d : -1, of < size ? -1 : i.s);
        const s = sourceOf(i, bytes);
        const each = (v: Value): void => vectorOf(sse, v, v, 0, nothing);
        if (of === size)
          finishAll(
            i,
            made(parts, (q) => each(() => s(q))),
          );
        else if (of < size)
          finishAll(
            i,
            made(parts, (q) => {
              const [t] = made(1, () => {
                s(bcast ? 0 : q >> 1);
                if (!(q & 1) || bcast) return;
                s(q >> 1);
                c.shuffle(words(2, 3, 2, 3));
              });
              each(() => from(t));
            }),
          );
        else {
          const all = made(parts, (q) => each(() => s(q)));
          finishAll(
            i,
            made(Math.max(1, parts >> 1), (q) => {
              from(all[2 * q]);
              if (parts === 1) nothing();
              else from(all[2 * q + 1]);
              c.shuffle(words(0, 1, 4, 5));
            }),
            size,
            // (Two of 16 bytes are 8, which is all there's a mask for: the rest is 0.)
            parts > 1
              ? null
              : () => {
                  part(i.d, 0);
                  nothing();
                  c.shuffle(words(0, 1, 4, 4));
                },
          );
        }
        return true;
      }
      case "compare": {
        whole(i.v, i.s);
        const s = sourceOf(i, bytes);
        const how = what & 8 ? i.imm & 7 : what & 7;
        collect(i, parts, size, (q) =>
          comparedIntegers(
            size,
            (what & 16) !== 0,
            how,
            () => part(i.v, q),
            () => s(q),
          ),
        );
        return true;
      }
      case "testBits": {
        whole(i.v, i.s);
        const s = sourceOf(i, bytes);
        collect(i, parts, size, (q) =>
          comparedIntegers(
            size,
            true,
            what === 1 ? 0 : 4,
            () => {
              part(i.v, q);
              s(q);
              vector(V.And);
            },
            nothing,
          ),
        );
        return true;
      }
      case "compareFloats": {
        whole(i.v, i.s);
        const s = sourceOf(i, bytes);
        collect(i, parts, size, (q) =>
          compared(
            size === 8,
            () => part(i.v, q),
            () => s(q),
            i.imm & 31,
          ),
        );
        return true;
      }
    }
    return false;
  }
  const generalMemory = (i: Insn): Address => memory(i);

  /** Of mask registers: whether it was done. */
  function masks(i: Insn): boolean {
    const { d, s, v, size } = i;
    if (i.s === MEM || i.d === MEM) {
      if (!plainly(i)) return false;
    }
    const get64 = (k: number): void => load(W.I64Load, KREG + 2 * k);
    const cut = (): void => {
      if (size === 8) return;
      i64(size === 4 ? -1 : size === 2 ? 65535 : 255, 0);
      op(W.I64And);
    };
    const set64 = (): void => {
      const t = keep(I64);
      store(W.I64Store, KREG + 2 * d, () => from(t));
    };
    const two = (w: W, not = false): true => {
      get64(v);
      get64(s);
      op(w);
      if (not) {
        i64(-1, -1);
        op(W.I64Xor);
      }
      cut();
      set64();
      return true;
    };
    switch (i.aux as Mask) {
      case Mask.And:
        return two(W.I64And);
      case Mask.Or:
        return two(W.I64Or);
      case Mask.Xor:
        return two(W.I64Xor);
      case Mask.Xnor:
        return two(W.I64Xor, true);
      case Mask.Add:
        return two(W.I64Add);
      case Mask.Andn:
        get64(v);
        i64(-1, -1);
        op(W.I64Xor);
        get64(s);
        op(W.I64And);
        cut();
        set64();
        return true;
      case Mask.Not:
        get64(s);
        i64(-1, -1);
        op(W.I64Xor);
        cut();
        set64();
        return true;
      case Mask.Move:
        get64(s);
        cut();
        set64();
        return true;
      case Mask.Unpack:
        get64(s);
        i64(size === 8 ? -1 : size === 4 ? 65535 : 255, 0);
        op(W.I64And);
        get64(v);
        i64(4 * size, 0);
        op(W.I64Shl);
        op(W.I64Or);
        cut();
        set64();
        return true;
      case Mask.Right:
      case Mask.Left:
        if (i.imm >= 8 * size) i64(0, 0);
        else {
          get64(s);
          cut();
          i64(i.imm, 0);
          op((i.aux as Mask) === Mask.Left ? W.I64Shl : W.I64ShrU);
          cut();
        }
        set64();
        return true;
      case Mask.Load:
        fetch(memory(i), size);
        if (size < 8) op(W.I64ExtendI32U);
        set64();
        return true;
      case Mask.Store: {
        get64(s);
        if (size < 8) op(W.I32WrapI64);
        const t = keep(size === 8 ? I64 : I32);
        put(memory(i), size, () => from(t));
        return true;
      }
      case Mask.FromGeneral:
        get(s);
        cut();
        set64();
        return true;
      case Mask.ToGeneral:
        get64(s);
        cut();
        if (size === 8) set(d, false);
        else {
          op(W.I32WrapI64);
          setSized(d, 4);
        }
        return true;
      case Mask.OrTest:
      case Mask.Test: {
        if (live === 0) {
          flags = { at: "nowhere" };
          return true;
        }
        const tests = (i.aux as Mask) === Mask.Test;
        get64(d);
        get64(s);
        op(tests ? W.I64And : W.I64Or);
        cut();
        op(W.I64Eqz);
        i32(6);
        op(W.I32Shl);
        if (tests) {
          get64(d);
          i64(-1, -1);
          op(W.I64Xor);
          get64(s);
          op(W.I64And);
        } else {
          get64(d);
          get64(s);
          op(W.I64Or);
          i64(-1, -1);
          op(W.I64Xor);
        }
        cut();
        op(W.I64Eqz);
        op(W.I32Or);
        pack();
        return true;
      }
    }
  }

  // ---------------------------------------------------- each instruction

  /** One instruction, which goes on to the next. */
  function emit(i: Insn): void {
    if (i.op === Op.Nop) return;
    // (What memory's functions couldn't do so often, or what there's no other way for.)
    if (often(i) && (i.d === MEM || i.s === MEM || onlyOne(i)))
      return perform();
    if (i.op === Op.Evex || i.op === Op.Mask) {
      settle();
      if (!(i.op === Op.Evex ? evex(i) : masks(i))) perform();
      return;
    }
    if (ofVectors(i)) {
      if (!waits(i)) settle();
      if (!vectorial(i)) return perform();
      if (!careful) return;
      if (i.op === Op.VZero) {
        there = 0;
        return store(W.I32Store, ZUPPERS, () => i32(0));
      }
      const which = vexWrites(i);
      if (which === 0) return;
      there &= ~which;
      store(W.I32Store, ZUPPERS, () => {
        load(W.I32Load, ZUPPERS);
        i32(~which);
        op(W.I32And);
      });
    } else if (!(i.apx === null ? integral(i) : extendedly(i, i.apx)))
      perform();
  }

  /**
   * APX's forms: with a destination of its own, it's done in a local that's no
   * register's. If flags are to stay, it's done as if nobody asked for any:
   * those there are stay where they are then.
   */
  function extendedly(i: Insn, { to, quiet }: Apx): boolean {
    const { size } = i;
    const was = { flags, live };
    if (quiet) live = 0;
    if (to >= 0) {
      value(i, i.d, size)();
      if (size < 8) op(W.I64ExtendI32U);
      set(GTEMP, false);
    }
    const done = integral({ ...i, apx: null, d: to < 0 ? i.d : GTEMP });
    if (quiet) ({ flags, live } = was);
    if (!done) return false;
    if (to >= 0) {
      register(GTEMP, size);
      if (size < 8) op(W.I64ExtendI32U);
      set(to, size < 8);
    }
    return true;
  }

  function push(v: Value): void {
    put(based(RSP, -8), 8, v);
    get(RSP);
    i64(-8, -1);
    op(W.I64Add);
    // (What's 8 less was reached: it's below 4 GiB, and not far below 0.)
    set(RSP, true, -8);
  }
  /** What was at the top, in a local; rsp goes up. */
  function pop(more = 0): number {
    fetch(based(RSP, 0), 8);
    const t = keep(I64);
    get(RSP);
    i64(8 + more, 0);
    op(W.I64Add);
    set(RSP, more < EDGE / 2, 8 + more);
    return t;
  }

  /** What's not about vectors: true if it was done. */
  function integral(i: Insn): boolean {
    const { size } = i;
    const long = size === 8;
    const pick = (l: W, s: W): void => op(long ? l : s);
    const type = long ? I64 : I32;
    switch (i.op) {
      case Op.Alu: {
        if (i.aux === Alu.Cmp) {
          const a = value(i, i.d, size);
          compare(size, a, value(i, i.s, size));
          return true;
        }
        if (i.d !== MEM) {
          if (i.aux === Alu.Xor && i.d === i.s && size >= 4) {
            if (live === 0) flags = { at: "nowhere" };
            else {
              if (long) i64(0, 0);
              else i32(0);
              logic(size);
              op(W.Drop);
            }
            i64(0, 0);
            set(i.d, true);
            return true;
          }
          const b = value(i, i.s, size);
          const [x, y] = [small(i, i.d, size), small(i, i.s, size)];
          arithmetic(i.aux, size, value(i, i.d, size), b);
          setSized(
            i.d,
            size,
            i.aux === Alu.And
              ? x || y
              : (i.aux === Alu.Or || i.aux === Alu.Xor) && x && y,
            i.s !== IMM || Math.abs(i.imm) > SPAN
              ? null
              : i.aux === Alu.Add
                ? i.imm
                : i.aux === Alu.Sub
                  ? -i.imm
                  : null,
          );
          return true;
        }
        const b = value(i, i.s, size);
        const [a, back] = change(i, size);
        arithmetic(i.aux, size, a, b);
        const r = keep(type);
        back(() => from(r));
        return true;
      }
      case Op.Test: {
        const a = value(i, i.d, size);
        const b = value(i, i.s, size);
        if (live === 0) {
          flags = { at: "nowhere" };
          return true;
        }
        a();
        if (i.d !== i.s) {
          b();
          pick(W.I64And, W.I32And);
        }
        logic(size, true);
        op(W.Drop);
        return true;
      }
      case Op.Mov: {
        const v = value(i, i.s, size);
        if (i.d === MEM) put(memory(i), size, v);
        else {
          v();
          setSized(i.d, size, i.s !== MEM && small(i, i.s, size), null, true);
        }
        return true;
      }
      case Op.Lea:
        sum(i);
        if (i.a32 || !long) op(W.I32WrapI64);
        if (long && i.a32) op(W.I64ExtendI32U);
        setSized(
          i.d,
          size,
          i.a32 || i.base === RIP,
          i.base === i.d && i.index < 0 && !i.a32 && Math.abs(i.disp) <= SPAN
            ? i.disp
            : null,
        );
        return true;
      case Op.Movzx: {
        value(i, i.s, i.aux)();
        if (i.aux === 1) c.tee(byteOf(i.d));
        if (long) op(W.I64ExtendI32U);
        setSized(i.d, size, true, null, true);
        if (i.aux === 1) bytes |= 1 << i.d;
        return true;
      }
      case Op.Movsx: {
        value(i, i.s, i.aux)();
        if (long) op(W.I64ExtendI32U);
        if (long)
          op(
            i.aux === 1
              ? W.I64Extend8S
              : i.aux === 2
                ? W.I64Extend16S
                : W.I64Extend32S,
          );
        else extended(i.aux);
        setSized(i.d, size);
        return true;
      }
      case Op.Cbw:
        if (long) {
          get(RAX);
          op(W.I64Extend32S);
        } else {
          get4(RAX);
          extended(size >> 1);
        }
        setSized(RAX, size);
        return true;
      case Op.Cwd:
        register(RAX, size);
        if (size === 2) op(W.I32Extend16S);
        if (long) i64(63, 0);
        else i32(31);
        pick(W.I64ShrS, W.I32ShrS);
        setSized(RDX, size);
        return true;
      case Op.Inc:
      case Op.Dec: {
        const up = i.op === Op.Inc;
        const [a, back] =
          i.d === MEM ? change(i, size) : [value(i, i.d, size), null];
        if (live !== 0) {
          // (CF stays.)
          if (live & CF) condition(Cc.B);
          else i32(0);
          if (long) op(W.I64ExtendI32U);
          c.set(long ? b8 : b4);
        }
        a();
        if (live !== 0) note(size, a8, a4);
        if (long) i64(1, 0);
        else i32(1);
        if (up) pick(W.I64Add, W.I32Add);
        else pick(W.I64Sub, W.I32Sub);
        if (live === 0) flags = { at: "nowhere" };
        else {
          note(size, r8, r4);
          flags = {
            at: "came",
            kind: up ? Kind.Inc : Kind.Dec,
            size,
            plain: true,
            late: false,
          };
        }
        if (back === null) setSized(i.d, size, false, up ? 1 : -1);
        else {
          const r = keep(type);
          back(() => from(r));
        }
        return true;
      }
      case Op.Not:
      case Op.Neg: {
        const [a, back] =
          i.d === MEM ? change(i, size) : [value(i, i.d, size), null];
        if (i.op === Op.Neg)
          arithmetic(Alu.Sub, size, () => (long ? i64(0, 0) : i32(0)), a);
        else {
          a();
          if (long) i64(-1, -1);
          else i32(-1);
          pick(W.I64Xor, W.I32Xor);
        }
        if (back === null) setSized(i.d, size);
        else {
          const r = keep(type);
          back(() => from(r));
        }
        return true;
      }
      case Op.Imul2:
      case Op.Imul3:
        multiply(i);
        return true;
      case Op.Mul:
      case Op.Imul1: {
        if (size < 4) return false;
        const b = value(i, i.s, size);
        const signs = i.op === Op.Imul1;
        const asked = (live & (CF | OF)) !== 0;
        if (!long) {
          const w = signs ? W.I64ExtendI32S : W.I64ExtendI32U;
          get4(RAX);
          op(w);
          b();
          op(w);
          op(W.I64Mul);
          if (asked) {
            const r = temp(I64);
            c.tee(r);
            from(r);
            if (signs) op(W.I64Extend32S);
            else {
              i64(-1, 0);
              op(W.I64And);
            }
            op(W.I64Ne);
            overflowed();
            from(r);
          } else none();
          product();
          return true;
        }
        const a = (): void => get(RAX);
        upperProduct(a, b, signs);
        const h = keep(I64);
        a();
        b();
        op(W.I64Mul);
        const l = keep(I64);
        if (asked) {
          // (Whether the upper half is more than the lower one's sign, or 0.)
          from(h);
          if (signs) {
            from(l);
            i64(63, 0);
            op(W.I64ShrS);
          } else i64(0, 0);
          op(W.I64Ne);
          overflowed();
        } else none();
        from(l);
        set(RAX, false);
        from(h);
        set(RDX, false);
        return true;
      }
      case Op.Mulx: {
        const b = value(i, i.s, size);
        const a = (): void => register(RDX, size);
        const l = temp(I64);
        const h = temp(I64);
        if (long) {
          upperProduct(a, b, false);
          c.set(h);
          a();
          b();
          op(W.I64Mul);
          c.set(l);
        } else {
          a();
          op(W.I64ExtendI32U);
          b();
          op(W.I64ExtendI32U);
          op(W.I64Mul);
          c.tee(l);
          i64(32, 0);
          op(W.I64ShrU);
          c.set(h);
          from(l);
          i64(-1, 0);
          op(W.I64And);
          c.set(l);
        }
        from(l);
        set(i.v, !long);
        from(h);
        set(i.d, !long);
        return true;
      }
      case Op.Div:
      case Op.Idiv:
        if (size < 4) return false;
        divide(i);
        return true;
      case Op.Shift:
        return shift(i);
      case Op.Shld:
      case Op.Shrd:
        return double(i);
      case Op.Shiftx: {
        const a = value(i, i.s, size);
        a();
        if (i.v < 0) {
          if (long) i64(i.imm, 0);
          else i32(i.imm);
        } else register(i.v, size);
        if (i.aux === Shift.Shl) pick(W.I64Shl, W.I32Shl);
        else if (i.aux === Shift.Shr) pick(W.I64ShrU, W.I32ShrU);
        else if (i.aux === Shift.Sar) pick(W.I64ShrS, W.I32ShrS);
        else pick(W.I64Rotr, W.I32Rotr);
        setSized(i.d, size);
        return true;
      }
      case Op.Bt:
        bit(i);
        return true;
      case Op.Bsf:
      case Op.Bsr: {
        if (size < 4 || live & ~ZF) return false;
        const a = value(i, i.s, size);
        a();
        pick(W.I64Eqz, W.I32Eqz);
        const nil = keep(I32);
        // (What was there stays if there's no bit.)
        register(i.d, size);
        if (i.op === Op.Bsr) {
          if (long) i64(63, 0);
          else i32(31);
        }
        a();
        if (i.op === Op.Bsf) pick(W.I64Ctz, W.I32Ctz);
        else {
          pick(W.I64Clz, W.I32Clz);
          pick(W.I64Sub, W.I32Sub);
        }
        from(nil);
        op(W.Select);
        // (Of 4 bytes the upper half stays with them.)
        if (long) set(i.d, false);
        else {
          op(W.I64ExtendI32U);
          get(i.d);
          i64(0, -1);
          op(W.I64And);
          i64(0, 0);
          from(nil);
          op(W.Select);
          op(W.I64Or);
          set(i.d, ((zero >> i.d) & 1) !== 0);
        }
        if (live === 0) flags = { at: "nowhere" };
        else {
          from(nil);
          i32(6);
          op(W.I32Shl);
          pack();
        }
        return true;
      }
      case Op.Popcnt:
      case Op.Tzcnt:
      case Op.Lzcnt: {
        if (size === 2) return false;
        const a = value(i, i.s, size);
        a();
        if (i.op === Op.Popcnt) pick(W.I64Popcnt, W.I32Popcnt);
        else if (i.op === Op.Tzcnt) pick(W.I64Ctz, W.I32Ctz);
        else pick(W.I64Clz, W.I32Clz);
        const n = keep(type);
        if (live === 0) flags = { at: "nowhere" };
        else {
          from(n);
          pick(W.I64Eqz, W.I32Eqz);
          i32(6);
          op(W.I32Shl);
          if (i.op !== Op.Popcnt) {
            a();
            pick(W.I64Eqz, W.I32Eqz);
            op(W.I32Or);
          }
          pack();
        }
        from(n);
        setSized(i.d, size, true);
        return true;
      }
      case Op.Bswap:
        if (size < 4) return false;
        swap(value(i, i.d, size), long);
        setSized(i.d, size);
        return true;
      case Op.Movbe: {
        if (size === 2) return false;
        swap(value(i, i.s, size), long);
        const r = keep(type);
        if (i.d === MEM) put(memory(i), size, () => from(r));
        else {
          from(r);
          setSized(i.d, size);
        }
        return true;
      }
      case Op.Andn: {
        const b = value(i, i.s, size);
        register(i.v, size);
        if (long) i64(-1, -1);
        else i32(-1);
        pick(W.I64Xor, W.I32Xor);
        b();
        pick(W.I64And, W.I32And);
        logic(size);
        setSized(i.d, size);
        return true;
      }
      case Op.Bls: {
        if (live & CF) return false;
        const a = value(i, i.s, size);
        a();
        a();
        if (long) i64(-1, -1);
        else i32(-1);
        pick(W.I64Add, W.I32Add);
        if (i.aux === 2) pick(W.I64Xor, W.I32Xor);
        else {
          if (i.aux === 3) {
            if (long) i64(-1, -1);
            else i32(-1);
            pick(W.I64Xor, W.I32Xor);
          }
          pick(W.I64And, W.I32And);
        }
        logic(size);
        setSized(i.d, size);
        return true;
      }
      case Op.Bzhi: {
        if (live & CF) return false;
        const a = value(i, i.s, size);
        a();
        a();
        if (long) i64(-1, -1);
        else i32(-1);
        register(i.v, size);
        pick(W.I64Shl, W.I32Shl);
        if (long) i64(-1, -1);
        else i32(-1);
        pick(W.I64Xor, W.I32Xor);
        pick(W.I64And, W.I32And);
        get4(i.v);
        i32(255);
        op(W.I32And);
        i32(8 * size);
        op(W.I32GeU);
        op(W.Select);
        logic(size);
        setSized(i.d, size);
        return true;
      }
      case Op.Xchg: {
        if (i.d === MEM) {
          const [a, back] = change(i, size);
          back(value(i, i.s, size));
          a();
          setSized(i.s, size);
          return true;
        }
        value(i, i.d, size)();
        const x = keep(type);
        const [p, q] = [small(i, i.s, size), small(i, i.d, size)];
        value(i, i.s, size)();
        setSized(i.d, size, p);
        from(x);
        setSized(i.s, size, q);
        return true;
      }
      case Op.Xadd: {
        const [a, back] =
          i.d === MEM ? change(i, size) : [value(i, i.d, size), null];
        a();
        const x = keep(type);
        arithmetic(Alu.Add, size, () => from(x), value(i, i.s, size));
        const r = keep(type);
        if (back !== null) back(() => from(r));
        from(x);
        setSized(i.s, size);
        if (back === null) {
          from(r);
          setSized(i.d, size);
        }
        return true;
      }
      case Op.Cmpxchg: {
        if (i.d !== MEM) return false;
        const [a, back] = change(i, size);
        const x = (): void => register(RAX, size);
        x();
        a();
        pick(W.I64Eq, W.I32Eq);
        const same = keep(I32);
        compare(size, x, a);
        from(same);
        c.open(W.If);
        back(value(i, i.s, size));
        c.close();
        // (rax is what was there, either way; but above 4 bytes only if it changes.)
        if (size !== 4) {
          a();
          setSized(RAX, size);
          return true;
        }
        get(RAX);
        a();
        op(W.I64ExtendI32U);
        from(same);
        op(W.Select);
        set(RAX, ((zero >> RAX) & 1) !== 0);
        return true;
      }
      case Op.Push:
        if (!long) return false;
        push(value(i, i.s, 8));
        return true;
      case Op.Pop: {
        if (!long || i.d === MEM) return false;
        from(pop());
        set(i.d, false);
        return true;
      }
      case Op.Leave: {
        fetch(based(RBP, 0), 8);
        const t = keep(I64);
        get(RBP);
        i64(8, 0);
        op(W.I64Add);
        set(RSP, true);
        from(t);
        set(RBP, false);
        return true;
      }
      case Op.Setcc: {
        condition(i.aux);
        const t = keep(I32);
        if (i.d === MEM) put(memory(i), 1, () => from(t));
        else {
          from(t);
          setSized(i.d, 1, false, null, true);
        }
        return true;
      }
      case Op.Ccmp: {
        if (live & AF) return false;
        const [a, b] = [value(i, i.d, size), value(i, i.s, size)];
        if (live === 0) {
          flags = { at: "nowhere" };
          return true;
        }
        // (Parity's two are always so, and never.)
        if (i.aux >> 1 === Cc.P >> 1) i32(i.aux === Cc.P ? 1 : 0);
        else condition(i.aux);
        const so = keep(I32);
        if (i.v) {
          a();
          b();
          pick(W.I64And, W.I32And);
          logic(size, true);
          op(W.Drop);
        } else compare(size, a, b);
        packing(live);
        i32(i.rep);
        from(so);
        op(W.Select);
        pack();
        return true;
      }
      case Op.Cfcmov: {
        // (What memory there is is only touched if it's so.)
        if (i.d === MEM || i.s === MEM) return false;
        register(i.s, size);
        if (i.v >= 0) register(i.v, size);
        else if (long) i64(0, 0);
        else i32(0);
        condition(i.aux);
        op(W.Select);
        if (!long) op(W.I64ExtendI32U);
        set(i.d, !long);
        return true;
      }
      case Op.Push2: {
        get4(RSP);
        i32(15);
        op(W.I32And);
        giveUpIf();
        put(based(RSP, -8), 8, () => get(i.v));
        put(based(RSP, -16), 8, () => get(i.s));
        get(RSP);
        i64(-16, -1);
        op(W.I64Add);
        set(RSP, true, -16);
        return true;
      }
      case Op.Pop2: {
        get4(RSP);
        i32(15);
        op(W.I32And);
        giveUpIf();
        fetch(based(RSP, 0), 8);
        const a = keep(I64);
        fetch(based(RSP, 8), 8);
        const b = keep(I64);
        get(RSP);
        i64(16, 0);
        op(W.I64Add);
        set(RSP, true, 16);
        from(a);
        set(i.v, false);
        from(b);
        set(i.d, false);
        return true;
      }
      case Op.Cmov: {
        const v = value(i, i.s, size);
        const both = small(i, i.s, size) && small(i, i.d, size) && i.s !== MEM;
        v();
        register(i.d, size);
        condition(i.aux);
        op(W.Select);
        setSized(i.d, size, both);
        return true;
      }
    }
    return false;
  }
  /** 64 bits on the stack, to edx and eax. */
  function product(): void {
    const t = temp(I64);
    c.tee(t);
    i64(-1, 0);
    op(W.I64And);
    set(RAX, true);
    from(t);
    i64(32, 0);
    op(W.I64ShrU);
    set(RDX, true);
  }

  /** What's about vectors: true if it was done. */
  function vectorial(i: Insn): boolean {
    const { size, d } = i;
    const long = size === 8;
    /** The rest of a register that gets only a part: its own, or VEX's other source's. */
    const rest = (): void => getV(i.vex > 0 && i.v >= 0 ? i.v : d);
    const done = (): true => {
      setV(d);
      if (i.vex > 0) clear(d);
      return true;
    };
    switch (i.op) {
      case Op.XMov:
      case Op.VMov: {
        const aligned = i.aux !== 0;
        if (d === MEM)
          storeVector(i, i.s, i.op === Op.XMov ? 16 : size, aligned);
        else if (i.op === Op.VMov && size === 32) {
          if (i.s === MEM) {
            const to = [temp(V128), temp(V128)];
            wide(memory(i), aligned, to);
            from(to[0]);
            setV(d);
            from(to[1]);
            setV(d + UPPER_HALF);
          } else {
            move(i.s, d);
            move(i.s + UPPER_HALF, d + UPPER_HALF);
          }
        } else if (i.s !== MEM) {
          move(i.s, d);
          if (i.op === Op.VMov) clear(d);
        } else {
          operand({ ...i, size: 16 }, aligned)(0);
          setV(d);
          if (i.op === Op.VMov) clear(d);
        }
        return true;
      }
      case Op.XLoad:
        if (i.s === MEM) operand(i)(0);
        else {
          getV(i.s);
          nothing();
          c.shuffle(long ? words(0, 1, 4, 4) : words(0, 4, 4, 4));
        }
        return done();
      case Op.XMerge:
        getV(i.s);
        rest();
        c.shuffle(long ? words(0, 1, 6, 7) : words(0, 5, 6, 7));
        return done();
      case Op.XStore:
        half(i, i.s, 0, long);
        return true;
      case Op.XStoreHalf:
        half(i, i.s, i.aux, true);
        return true;
      case Op.XLoadHalf: {
        if (i.s === MEM) {
          fetch(memory(i), 8);
          const t = keep(I64);
          rest();
          from(t);
          c.lane(V.I64x2Replace, i.aux);
        } else {
          rest();
          getV(i.s);
          c.shuffle(i.aux ? words(0, 1, 4, 5) : words(6, 7, 2, 3));
        }
        return done();
      }
      case Op.XFromG: {
        if (i.s === MEM) operand(i)(0);
        else {
          nothing();
          register(i.s, size);
          c.lane(long ? V.I64x2Replace : V.I32x4Replace, 0);
        }
        return done();
      }
      case Op.XToG:
        if (d === MEM) half(i, i.s, 0, long);
        else {
          getV(i.s);
          c.lane(long ? V.I64x2Extract : V.I32x4Extract, 0);
          setSized(d, size);
        }
        return true;
      case Op.Sse: {
        if (i.s === d && ITSELF[i.aux] !== undefined) {
          same(ITSELF[i.aux]);
          setV(d);
          return true;
        }
        if (passesOn(i.aux)) {
          room(1);
          const [s] = sources(i, [0]);
          holds(d, numeric(i.aux, source(d), s));
          return true;
        }
        const s = i.s === IMM ? null : operand(i);
        vectorOf(
          i.aux,
          () => getV(d),
          s === null ? null : () => s(0),
          i.imm,
          () => getV(i.imm),
        );
        setV(d);
        return true;
      }
      case Op.VSse:
        each(i);
        return true;
      case Op.VWhole:
        whole(i);
        return true;
      case Op.VFma:
        multiplyAdd(i);
        return true;
      case Op.XComi: {
        const s = operand(i);
        if (live === 0) {
          flags = { at: "nowhere" };
          return true;
        }
        for (const [x, v, to] of [
          [d, () => getV(d), ax],
          [i.s, () => s(0), bx],
        ] as [number, Value, number][]) {
          const r = held.get(x);
          if (r !== undefined) lowest(r, long);
          else number(v, long);
          if (!long) op(W.F64PromoteF32);
          c.set(to);
        }
        flags = { at: "floats" };
        return true;
      }
      case Op.XFromInt: {
        const v = value(i, i.s, size);
        const doubles = i.aux === 8;
        rest();
        v();
        if (doubles) op(long ? W.F64ConvertI64S : W.F64ConvertI32S);
        else op(long ? W.F32ConvertI64S : W.F32ConvertI32S);
        c.lane(doubles ? V.F64x2Replace : V.F32x4Replace, 0);
        return done();
      }
      case Op.XToInt:
        toInteger(i);
        return true;
      case Op.XMask: {
        const v = [V.I32x4Bitmask, V.I64x2Bitmask, V.I8x16Bitmask][i.aux];
        getV(i.s);
        vector(v);
        if (i.vex === 2) {
          getV(i.s + UPPER_HALF);
          vector(v);
          i32([4, 2, 16][i.aux]);
          op(W.I32Shl);
          op(W.I32Or);
        }
        setSized(d, 4);
        return true;
      }
      case Op.Pextrw:
        getV(i.s);
        c.lane(V.I16x8ExtractU, i.imm & 7);
        setSized(d, 4);
        return true;
      case Op.Pinsrw: {
        const v = value(i, i.s, 2);
        rest();
        v();
        c.lane(V.I16x8Replace, i.imm & 7);
        return done();
      }
      case Op.XExtract: {
        const at = sizeIndex(size);
        const v = [
          V.I8x16ExtractU,
          V.I16x8ExtractU,
          V.I32x4Extract,
          V.I64x2Extract,
        ][at];
        getV(i.s);
        c.lane(v, i.imm);
        if (d !== MEM) setSized(d, long ? 8 : 4);
        else {
          const t = keep(long ? I64 : I32);
          put(memory(i), size, () => from(t));
        }
        return true;
      }
      case Op.XInsert: {
        const v = value(i, i.s, size);
        rest();
        v();
        c.lane(
          size === 1 ? V.I8x16Replace : long ? V.I64x2Replace : V.I32x4Replace,
          i.imm,
        );
        return done();
      }
      case Op.XTest: {
        const s = operand(i);
        if (live === 0) {
          flags = { at: "nowhere" };
          return true;
        }
        /** Whether there's a bit of s and d, or of s and not d. */
        const any = (not: boolean): void => {
          for (const n of i.vex === 2 ? [0, 1] : [0]) {
            s(n);
            getV(d + n * UPPER_HALF);
            vector(not ? V.Andnot : V.And);
            if (i.aux === 0) vector(V.AnyTrue);
            else vector(i.aux === 1 ? V.I32x4Bitmask : V.I64x2Bitmask);
            if (n) op(W.I32Or);
          }
          op(W.I32Eqz);
        };
        any(false);
        i32(6);
        op(W.I32Shl);
        any(true);
        op(W.I32Or);
        pack();
        return true;
      }
      case Op.VExtract: {
        const x = i.s + (i.imm & 1 ? UPPER_HALF : 0);
        if (d === MEM) storeVector(i, x, 16, false);
        else {
          getV(x);
          setV(d);
          clear(d);
        }
        return true;
      }
      case Op.VZero:
        if (i.aux) return false;
        // (What's 0 in the state already isn't put there again.)
        load(W.I32Load, UPPERS);
        c.open(W.If);
        for (let r = 0; r < 16; r++) storeV(r + UPPER_HALF, nothing);
        store(W.I32Store, UPPERS, () => i32(0));
        c.close();
        for (let r = 0; r < 16; r++) {
          if (vectors[r + UPPER_HALF] === undefined) continue;
          nothing();
          c.set(slot(r + UPPER_HALF));
        }
        vsets |= 0xffff0000;
        vdirty &= 0xffff;
        bare = 0xffff;
        return true;
    }
    return false;
  }
  function move(x: number, to: number): void {
    const r = held.get(x);
    if (r !== undefined) return holds(to, r);
    getV(x);
    setV(to);
  }
  /** 4 or 8 bytes of a vector to memory: the lower ones, or the upper half. */
  function half(i: Insn, x: number, n: number, long: boolean): void {
    // (As numbers, which are where they are already; nothing's done to their bits.)
    write(memory(i), long ? 8 : 4, false, (m, offset, address) => {
      address();
      getV(x);
      c.lane(long ? V.F64x2Extract : V.F32x4Extract, n);
      c.access(long ? W.F64Store : W.F32Store, m, offset);
    });
  }
  function toInteger(i: Insn): void {
    const { size } = i;
    const long = size === 8;
    const doubles = i.aux === 8;
    const s = operand({ ...i, size: i.aux });
    number(() => s(0), doubles);
    if (!doubles) op(W.F64PromoteF32);
    if (!i.imm) op(W.F64Nearest);
    const x = keep(F64);
    if (!i.imm) {
      otherRounding();
      giveUpIf();
    }
    // (What's left of the point goes: down to that of the least there is.)
    from(x);
    c.f64(long ? -(2 ** 63) : -(2 ** 31) - 1);
    op(long ? W.F64Ge : W.F64Gt);
    from(x);
    c.f64(long ? 2 ** 63 : 2 ** 31);
    op(W.F64Lt);
    op(W.I32And);
    c.open(W.If, long ? I64 : I32);
    from(x);
    c.saturated(long ? Sat.I64F64S : Sat.I32F64S);
    c.otherwise();
    store(W.I32Store, MXCSR, () => {
      load(W.I32Load, MXCSR);
      i32(1);
      op(W.I32Or);
    });
    if (long) i64(0, 0x80000000);
    else i32(0x80000000);
    c.close();
    setSized(i.d, size);
  }

  // ---------------------------------------------------- blocks

  /** All but the last instruction's going somewhere: what that comes down to is `finish`'s. */
  function body(b: Block): void {
    there = 0;
    b.insns.forEach(({ i, pc: at }, n) => {
      c.release();
      insn = i;
      pc = at;
      live = b.live[n];
      before = (live & ~writes(i)) | reads(i);
      if (n < b.insns.length - 1 || !ends(i)) emit(i);
    });
    settle();
  }
  type State = Pick<About, "zero" | "bare" | "dirty" | "vdirty"> & {
    flags: Flags;
    bytes: number;
  };
  const state = (): State => ({ zero, bare, dirty, vdirty, flags, bytes });
  const resume = (s: State): void => {
    ({ zero, bare, dirty, vdirty, flags, bytes } = s);
  };

  /** Control goes to the address in `target`: one that's in the region, or not. */
  function jump(b: Block): void {
    if (measuring) return;
    const s = state();
    if (b.next.length > 0) {
      from(target);
      from(BASE);
      op(W.I64ExtendI32U);
      op(W.I64Sub);
      c.set(far);
      const at = (to: number): number => (to - page) | 0;
      const among = (all: number[]): void => {
        if (all.length > 3) {
          const middle = all.length >> 1;
          const k = at(all[middle]);
          from(far);
          i64(k, k >> 31);
          op(W.I64LtS);
          c.open(W.If);
          among(all.slice(0, middle));
          c.otherwise();
          among(all.slice(middle));
          return c.close();
        }
        for (const to of all) {
          resume(s);
          from(far);
          i64(at(to), at(to) >> 31);
          op(W.I64Eq);
          c.open(W.If);
          go(b, to);
          c.close();
        }
      };
      among([...new Set(b.next)].sort((x, y) => at(x) - at(y)));
      resume(s);
    }
    const known = insn.targets ?? [];
    if (insn.op !== Op.Ret && known.length < 24) {
      // (Those it's known to go to needn't be told.)
      from(target);
      op(W.I32WrapI64);
      from(BASE);
      op(W.I32Sub);
      c.set(root);
      const elsewhere = known
        .map((to) => (pc + to) | 0)
        .filter((to) => !b.next.includes(to));
      i32(1);
      for (const to of elsewhere) {
        from(root);
        i32((to - page) | 0);
        op(W.I32Ne);
        op(W.I32And);
      }
      c.seldom();
      i32(jumps.push({ i: insn, at: (pc - page) | 0 }) - 1);
      from(root);
      call("went");
      c.close();
    }
    leave(null, live);
  }
  /** The last instruction, where it isn't known where it goes, or it's a call. */
  function finish(b: Block): void {
    const i = insn;
    const after = (pc + i.len) | 0;
    const back = (): void => {
      code(after);
      op(W.I64ExtendI32U);
    };
    switch (i.op) {
      case Op.Call:
        push(back);
        if (measuring) return;
        if (b.next.length > 0) return go(b, b.next[0]);
        return leave((after + i.imm) | 0, live);
      case Op.CallInd: {
        const v = value(i, i.s, 8);
        v();
        const t = keep(I64);
        push(back);
        from(t);
        c.set(target);
        return jump(b);
      }
      case Op.JmpInd:
        value(i, i.s, 8)();
        c.set(target);
        return jump(b);
      case Op.Ret:
        from(pop(i.imm));
        c.set(target);
        return jump(b);
    }
    // What stops: a call of the system's, an exception.
    giveUp();
  }
  /** rcx goes down by one: whether it jumps, on the stack. */
  function loop(i: Insn): void {
    const count = (): void => register(RCX, i.a32 ? 4 : 8);
    const [eqz, sub] = i.a32 ? [W.I32Eqz, W.I32Sub] : [W.I64Eqz, W.I64Sub];
    if (i.aux === 3) {
      count();
      return op(eqz);
    }
    if (i.aux === 2) i32(1);
    else condition(i.aux === 1 ? Cc.E : Cc.NE);
    count();
    if (i.a32) i32(1);
    else i64(1, 0);
    op(sub);
    setSized(RCX, i.a32 ? 4 : 8);
    count();
    op(eqz);
    op(W.I32Eqz);
    op(W.I32And);
  }

  const about = new Map<Block, About>();
  for (const b of order)
    about.set(b, {
      seen: false,
      zero: 0,
      bare: 0,
      dirty: 0,
      vdirty: 0,
      asks: 0,
      sets: 0,
      needs: 0,
      vasks: 0,
      vsets: 0,
      vneeds: 0,
    });
  /** Things are as all agreed they are where the block begins. */
  function begin(b: Block): void {
    ({ zero, bare, dirty, vdirty } = about.get(b)!);
    bytes = 0;
    flags = { at: packs(b) ? "packed" : "state" };
  }

  /** What's known where each block begins, until they agree. */
  function measure(): void {
    const start = c.out.length;
    about.get(first)!.seen = true;
    const pending = new Set<Block>([first]);
    while (pending.size > 0) {
      let b!: Block;
      for (const x of pending) if (b === undefined || x.order < b.order) b = x;
      pending.delete(b);
      begin(b);
      // (What was changed on some way here is stored if this is left; so on
      // the others it has to be there.)
      const t = about.get(b)!;
      asks = t.dirty;
      vasks = t.vdirty;
      sets = 0;
      vsets = 0;
      log = [];
      body(b);
      const { i } = b.insns[b.insns.length - 1];
      if (i.op === Op.Loop) loop(i);
      else if (i.op === Op.Jcc) condition(i.aux);
      else if (ends(i) && i.op !== Op.Jmp) finish(b);
      c.truncate(start);
      logs.set(b, log);
      // (The last time is when all's known.)
      Object.assign(t, { asks, sets, vasks, vsets });
      for (const at of b.next) {
        const n = blocks.get(at);
        if (n === undefined) continue;
        const u = about.get(n)!;
        const now = {
          zero: u.seen ? u.zero & zero : zero,
          bare: u.seen ? u.bare & bare : bare,
          dirty: u.dirty | dirty,
          vdirty: u.vdirty | vdirty,
        };
        if (
          u.seen &&
          now.zero === u.zero &&
          now.bare === u.bare &&
          now.dirty === u.dirty &&
          now.vdirty === u.vdirty
        )
          continue;
        Object.assign(u, now, { seen: true });
        pending.add(n);
      }
    }
    for (const t of about.values()) {
      t.needs = t.asks;
      t.vneeds = t.vasks;
    }
    for (let changed = true; changed;) {
      changed = false;
      for (let n = order.length - 1; n >= 0; n--) {
        const b = order[n];
        const t = about.get(b)!;
        let { needs, vneeds } = t;
        for (const at of b.next) {
          const u = blocks.get(at);
          if (u === undefined) continue;
          needs |= about.get(u)!.needs & ~t.sets;
          vneeds |= about.get(u)!.vneeds & ~t.vsets;
        }
        if (needs === t.needs && vneeds === t.vneeds) continue;
        Object.assign(t, { needs, vneeds });
        changed = true;
      }
    }
    plan();
    for (const list of [performed, jumps, places, exits]) list.length = 0;
    measuring = false;
  }

  const merges = (b: Block): boolean => {
    let n = 0;
    for (const p of b.preds) if (p.order < b.order) n++;
    return n > 1;
  };
  const dominates = (a: Block, b: Block): boolean => {
    let x: Block | null = b;
    while (x !== null && x.order > a.order) x = x.dominator;
    return x === a;
  };
  /** Whether a block is come to from that one alone, and made right after it: what's in locals there is still so. */
  function follows(b: Block, t: Block): boolean {
    return t.order > b.order && !merges(t) && !t.loop && t.root < 0;
  }
  const loopAt = new Map<Block, Label>();
  const mergeAt = new Map<Block, Label>();
  let dispatch: Label = -1;
  /** Control goes from a block to an address. */
  function go(b: Block, to: number): void {
    const t = blocks.get(to);
    if (t === undefined) return leave(to, wanted(to));
    const back = t.order <= b.order;
    const again = back && dominates(t, b);
    const jumps = t.root >= 0 && !again;
    if (follows(b, t)) return tree(t);
    // It's reached from elsewhere too: things are as they are for all.
    meet(t);
    if (back) {
      const s = state();
      begin(t);
      from(fuel);
      i32(costOf(b));
      op(W.I32Sub);
      c.set(fuel);
      if (!again || !rounds.has(t)) {
        empty();
        c.seldom();
        if (rounds.size > 0) refuel(to, t.liveIn);
        else leave(to, t.liveIn);
        c.close();
      }
      resume(s);
    }
    if (jumps) {
      i32(t.root);
      c.set(root);
      c.br(dispatch);
    } else if (again) c.br(loopAt.get(t)!);
    else if (merges(t)) c.br(mergeAt.get(t)!);
    else tree(t);
  }
  function tree(b: Block): void {
    const later = b.children.filter(merges).sort((x, y) => y.order - x.order);
    // (What isn't reached from one place only begins as all agreed.)
    const met = b.loop || merges(b) || b.root >= 0;
    const r = rounds.get(b);
    if (r !== undefined) soon();
    if (b.loop) loopAt.set(b, c.open(W.Loop));
    for (const m of later) mergeAt.set(m, c.open(W.Block));
    if (met) begin(b);
    if (r !== undefined) renew(b, r);
    block(b);
    for (const m of later.reverse()) {
      c.close();
      tree(m);
    }
    if (b.loop) c.close();
  }
  function block(b: Block): void {
    visited = firsts.get(b)!;
    round = within.get(b);
    body(b);
    const { i } = b.insns[b.insns.length - 1];
    if (b.next.length === 0 || i.op === Op.Call || goesOut(i)) return finish(b);
    if (b.next.length === 1) return go(b, b.next[0]);
    if (b.next[0] === b.next[1] && i.op === Op.Jcc) return go(b, b.next[0]);
    if (i.op === Op.Loop) loop(i);
    else condition(i.aux);
    const s = state();
    c.open(W.If);
    go(b, b.next[1]);
    resume(s);
    c.otherwise();
    go(b, b.next[0]);
    c.close();
  }

  // ---------------------------------------------------- the whole

  measure();
  if (several) {
    dispatch = c.open(W.Loop);
    const at = roots.map(() => 0);
    for (let n = roots.length - 1; n >= 0; n--) at[n] = c.open(W.Block);
    from(root);
    c.table(at);
    for (const b of roots) {
      c.close();
      tree(b);
    }
    c.close();
  } else tree(first);
  op(W.Unreachable);
  const middle = c.cut();
  const rare = c.rare.splice(0);

  if (loops) {
    i32(LAP);
    c.set(fuel);
  }
  i32(-1);
  c.set(flagKind);
  if (packs(first)) {
    loadFlags();
    c.set(a4);
  }
  const { needs, vneeds } = about.get(first)!;
  for (let r = 0; r < 32; r++)
    if ((needs >> r) & 1) {
      load(W.I64Load, wordOf(r));
      c.set(general(r));
    }
  for (let r = 0; r < 16; r++) {
    for (const x of [r, r + UPPER_HALF])
      if (vneeds & vbit(x)) {
        loadV(x);
        c.set(slot(x));
      }
  }
  // Each end is what's after the block that's left for it; the first is the innermost.
  const all = c.open(W.Block);
  for (let n = 0; n < exits.length; n++) c.open(W.Block);
  const head = c.cut();
  for (const at of rare) c.rare.push(head.length + at);
  for (const e of exits) {
    c.close();
    deliver(e.dirty, e.vdirty);
    c.br(all);
  }
  if (exits.length === 0) op(W.Unreachable);
  c.close();
  store(W.I64Store, PC, () => from(target));
  if (loops)
    store(W.I32Store, FUEL, () => {
      load(W.I32Load, FUEL);
      total();
      op(W.I32Add);
      i32(LAP);
      op(W.I32Sub);
    });
  from(flagKind);
  i32(0);
  op(W.I32GeS);
  c.open(W.If);
  store(W.I32Store, FLAG_KIND, () => from(flagKind));
  from(flagKind);
  i32(KIND_SIZE);
  op(W.I32ShrU);
  i32(3);
  op(W.I32Eq);
  c.open(W.If);
  store(W.I64Store, FLAG_A, () => from(a8));
  store(W.I64Store, FLAG_B, () => from(b8));
  store(W.I64Store, FLAG_R, () => from(r8));
  c.otherwise();
  store(W.I32Store, FLAG_A, () => from(a4));
  store(W.I32Store, FLAG_B, () => from(b4));
  store(W.I32Store, FLAG_R, () => from(r4));
  c.close();
  c.close();
  from(place);

  return {
    bytes: assemble(guest, imports, REGION, c, null, [head, middle]),
    imports: imports.map((i) => i.name),
    performed: performed.slice(),
    jumps: jumps.slice(),
    places: places.slice(),
  };
}
