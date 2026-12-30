// AVX-512, as x86-64-v4 has it: F, VL, BW, DQ and CD. What instructions there
// are and what each does; decode.ts takes their bytes apart. This is how the
// interpreter does them, and what compiled code leaves to it: generate.ts does
// the most frequent ones itself, translate.ts none.
//
// An instruction's operands are put into temporaries of the state (A is what
// EVEX's own field says, B the other source, C the destination as it was), its
// function makes R of them, and only then is it written, by the mask. So what
// SSE has already is done by its functions, 16 bytes at a time.
import { CF, IMM, MEM, PF, ZF } from "./insn.js";
import type { Insn } from "./insn.js";
import type { Memory } from "./memory.js";
import { rounded, upperImmediate } from "./sse.js";
import type { createSse } from "./sse.js";
import { Sse } from "./sseops.js";
import {
  KREG,
  MXCSR,
  UPPERS,
  UPPER_HALF,
  WIDE,
  XMM,
  Z16,
  ZHI,
  ZTEMP,
  ZUPPERS,
  wordOf,
} from "./state.js";

/** How much of memory it's about: all of its length, or that broadcast; a half, a quarter, an eighth; movddup's; or so many bytes. */
type Tuple = "full" | "half" | "quarter" | "eighth" | "double" | number;

/** What's converted from and to: floats, and integers with a sign and without, by how many bytes they are. */
const KINDS = ["f4", "f8", "i4", "u4", "i8", "u8"];

/** What there is to an instruction, by its opcode, prefix and W. */
export type Form = {
  /** Its function's name. */
  readonly name: string;
  /** What the function has to know: an SSE operation, say. */
  readonly op: number;
  /** Bytes of an element of the destination, as the mask counts them. */
  readonly size: number;
  readonly tuple: Tuple;
  /** Bytes of what's broadcast from memory, if it may be. */
  readonly bcast: number;
  /** With registers, the bit that says so is a rounding (2), or that there are no exceptions (1). */
  readonly rounds: number;
  /** It has the operand EVEX's own field says. */
  readonly two: boolean;
  /** Its destination is a source, too, whatever the mask. */
  readonly old: boolean;
  readonly imm: boolean;
  /** There may be a mask: 0 no, 1 yes, 2 only to leave the others as they are, 3 there has to be one. */
  readonly masked: number;
  /** The least length: 0 16 bytes, 1 32, 2 64; -1: it's of one number, or 16 bytes, whatever is said. */
  readonly least: number;
  /** The most. */
  readonly most: number;
  /** Where operands are: 0 anywhere, 1 only registers, 2 only memory. */
  readonly place: number;
  /** What the ModRM byte's fields are: reg and rm, "v" a vector, "k" a mask, "g" a general register. */
  readonly reg: "v" | "k" | "g";
  readonly rm: "v" | "k" | "g";
  /** rm is where it goes. */
  readonly store: boolean;
  /** Where it goes is what EVEX's own field says: a shift by an immediate. */
  readonly shift: boolean;
  /** Memory is all read, whatever the mask. */
  readonly whole: boolean;
};

/** What an instruction of these has more than others do. */
export type Evex = {
  readonly form: Form;
  /** Its length: 16, 32 or 64. */
  readonly length: number;
  /** The mask's number: 0 is none. */
  readonly k: number;
  /** What the mask leaves out is 0. */
  readonly zeroing: boolean;
  /** Memory is one element. */
  readonly bcast: boolean;
  /** How it's rounded, if it says so itself; or -1. */
  readonly control: number;
};

const PLAIN: Form = {
  name: "",
  op: 0,
  size: 4,
  tuple: "full",
  bcast: 0,
  rounds: 0,
  two: false,
  old: false,
  imm: false,
  masked: 1,
  least: 0,
  most: 2,
  place: 0,
  reg: "v",
  rm: "v",
  store: false,
  shift: false,
  whole: false,
};

/** By map, prefix (as SSE's tables have them), W and opcode; and by ModRM's reg, if that says which. */
const FORMS = new Map<number, Form>();
const keyOf = (
  map: number,
  prefix: number,
  w: number,
  opcode: number,
  reg = 8,
): number => (reg << 13) | (map << 11) | (prefix << 9) | (w << 8) | opcode;

export function formOf(
  map: number,
  prefix: number,
  w: number,
  opcode: number,
  reg: number,
): Form | undefined {
  return (
    FORMS.get(keyOf(map, prefix, w, opcode)) ??
    FORMS.get(keyOf(map, prefix, w, opcode, reg))
  );
}

{
  const NP = 0;
  const P66 = 1;
  const F3 = 2;
  const F2 = 3;
  type Some = Partial<Form>;
  /** `w`: 0, 1, or 2 if it doesn't matter. */
  const def = (
    map: number,
    prefix: number,
    w: number,
    opcode: number,
    name: string,
    some: Some = {},
    reg = 8,
  ): void => {
    for (const x of w === 2 ? [0, 1] : [w])
      FORMS.set(keyOf(map, prefix, x, opcode, reg), {
        ...PLAIN,
        name,
        ...some,
      });
  };
  /** An operation of elements of 4 bytes with W 0, of 8 with W 1: what's broadcast is one. */
  const both = (
    map: number,
    prefix: number,
    opcode: number,
    name: string,
    some: Some = {},
    ops: [number, number] = [0, 0],
  ): void => {
    for (const w of [0, 1]) {
      const size = w ? 8 : 4;
      const about = { size, bcast: size, op: ops[w], ...some };
      def(map, prefix, w, opcode, name, about);
    }
  };
  /** One number of 4 or 8 bytes. */
  const one = (w: number): Some => {
    const size = w ? 8 : 4;
    return { size, tuple: size, least: -1, two: true };
  };

  // Moves.
  for (const [prefix, w, size] of [
    [NP, 0, 4],
    [P66, 1, 8],
  ]) {
    def(1, prefix, w, 0x10, "move", { size });
    def(1, prefix, w, 0x11, "move", { size, store: true });
    def(1, prefix, w, 0x28, "move", { size, op: 1 });
    def(1, prefix, w, 0x29, "move", { size, op: 1, store: true });
    const there = { size, op: 1, place: 2, masked: 0 };
    def(1, prefix, w, 0x2b, "move", { ...there, store: true });
    const half = { tuple: 8, masked: 0, most: 0 };
    def(1, prefix, w, 0x12, "loadHalf", {
      ...half,
      two: true,
      place: prefix === NP ? 0 : 2,
    });
    def(1, prefix, w, 0x16, "loadHalf", {
      ...half,
      two: true,
      op: 1,
      place: prefix === NP ? 0 : 2,
    });
    for (const op of [0, 1])
      def(1, prefix, w, 0x13 + 4 * op, "storeHalf", {
        ...half,
        op,
        store: true,
        place: 2,
      });
  }
  for (const [prefix, w, size, op] of [
    [P66, 0, 4, 1],
    [P66, 1, 8, 1],
    [F3, 0, 4, 0],
    [F3, 1, 8, 0],
    [F2, 0, 1, 0],
    [F2, 1, 2, 0],
  ]) {
    def(1, prefix, w, 0x6f, "move", { size, op });
    def(1, prefix, w, 0x7f, "move", { size, op, store: true });
  }
  def(1, P66, 0, 0xe7, "move", { op: 1, place: 2, masked: 0, store: true });
  def(2, P66, 0, 0x2a, "move", { op: 1, place: 2, masked: 0 });
  for (const [prefix, w] of [
    [F3, 0],
    [F2, 1],
  ]) {
    def(1, prefix, w, 0x10, "moveOne", one(w));
    def(1, prefix, w, 0x11, "moveOne", { ...one(w), store: true });
  }
  for (const w of [0, 1]) {
    const size = w ? 8 : 4;
    const some: Some = { size, tuple: size, masked: 0, most: 0 };
    def(1, P66, w, 0x6e, "fromGeneral", { ...some, rm: "g" });
    def(1, P66, w, 0x7e, "toGeneral", { ...some, rm: "g", store: true });
  }
  const quad: Some = { size: 8, tuple: 8, masked: 0, most: 0 };
  def(1, F3, 1, 0x7e, "lowQuad", quad);
  def(1, P66, 1, 0xd6, "lowQuad", { ...quad, store: true });
  const none: Some = { masked: 0, most: 0, imm: true };
  for (const [map, opcode, w, size] of [
    [1, 0xc4, 2, 2],
    [3, 0x20, 2, 1],
    [3, 0x22, 0, 4],
    [3, 0x22, 1, 8],
  ])
    def(map, P66, w, opcode, "insertOne", {
      ...none,
      size,
      tuple: size,
      two: true,
      rm: "g",
    });
  def(1, P66, 2, 0xc5, "extractWord", { ...none, size: 2, reg: "g", place: 1 });
  for (const [opcode, w, size] of [
    [0x14, 2, 1],
    [0x15, 2, 2],
    [0x16, 0, 4],
    [0x16, 1, 8],
    [0x17, 2, 4],
  ])
    def(3, P66, w, opcode, "extractOne", {
      ...none,
      size,
      tuple: size,
      rm: "g",
      store: true,
    });
  def(3, P66, 0, 0x21, "insertSingle", { ...none, tuple: 4, two: true });

  // Arithmetic of floats.
  for (const [opcode, op, rounds] of [
    [0x51, Sse.Sqrtps, 2],
    [0x58, Sse.Addps, 2],
    [0x59, Sse.Mulps, 2],
    [0x5c, Sse.Subps, 2],
    [0x5d, Sse.Minps, 1],
    [0x5e, Sse.Divps, 2],
    [0x5f, Sse.Maxps, 1],
  ]) {
    const two = opcode !== 0x51;
    const some = { two, rounds };
    const name = two ? "lanes" : "lanesOfOne";
    def(1, NP, 0, opcode, name, { ...some, op, bcast: 4 });
    def(1, P66, 1, opcode, name, { ...some, op: op + 1, size: 8, bcast: 8 });
    def(1, F3, 0, opcode, "first", { ...one(0), rounds, op: op + 2 });
    def(1, F2, 1, opcode, "first", { ...one(1), rounds, op: op + 3 });
  }
  for (const [opcode, op] of [
    [0x54, Sse.And],
    [0x55, Sse.Andn],
    [0x56, Sse.Or],
    [0x57, Sse.Xor],
    [0x14, Sse.Unpcklps],
    [0x15, Sse.Unpckhps],
    [0xc6, Sse.Shufps],
  ]) {
    const imm = opcode === 0xc6;
    const about = { two: true, imm, whole: opcode < 0x50 || imm };
    const long = opcode < 0x50 ? op + 2 : imm ? op + 1 : op;
    def(1, NP, 0, opcode, "lanes", { ...about, op, bcast: 4 });
    def(1, P66, 1, opcode, "lanes", {
      ...about,
      op: long,
      size: 8,
      bcast: 8,
    });
  }
  def(1, F3, 0, 0x12, "lanesOfOne", { op: Sse.Movsldup, whole: true });
  def(1, F3, 0, 0x16, "lanesOfOne", { op: Sse.Movshdup, whole: true });
  def(1, F2, 1, 0x12, "lanesOfOne", {
    op: Sse.Movddup,
    size: 8,
    tuple: "double",
    whole: true,
  });
  for (const [prefix, w] of [
    [NP, 0],
    [P66, 1],
  ])
    for (const opcode of [0x2e, 0x2f])
      def(1, prefix, w, opcode, "compareFlags", {
        ...one(w),
        two: false,
        masked: 0,
        rounds: 1,
      });
  {
    const to: Some = { reg: "k", imm: true, masked: 2, rounds: 1, two: true };
    def(1, NP, 0, 0xc2, "compareFloats", { ...to, op: Sse.Cmpps, bcast: 4 });
    def(1, P66, 1, 0xc2, "compareFloats", {
      ...to,
      op: Sse.Cmppd,
      size: 8,
      bcast: 8,
    });
    def(1, F3, 0, 0xc2, "compareFirst", { ...one(0), ...to, op: Sse.Cmpss });
    def(1, F2, 1, 0xc2, "compareFirst", { ...one(1), ...to, op: Sse.Cmpsd });
  }

  // Conversions: from what to what, `op` having bits for each: see `KINDS`.
  type Kind = "f4" | "f8" | "i4" | "u4" | "i8" | "u8";
  const convert = (
    prefix: number,
    w: number,
    opcode: number,
    from: Kind,
    to: Kind,
    cut = false,
  ): void => {
    const [a, b] = [Number(from[1]), Number(to[1])];
    const exact = to === "f8" && a === 4;
    def(1, prefix, w, opcode, "convert", {
      op: KINDS.indexOf(from) | (KINDS.indexOf(to) << 3) | (cut ? 64 : 0),
      size: b,
      bcast: a,
      tuple: a < b ? "half" : "full",
      rounds: from === "i4" && exact ? 0 : cut || exact ? 1 : 2,
    });
  };
  convert(NP, 0, 0x5a, "f4", "f8");
  convert(P66, 1, 0x5a, "f8", "f4");
  convert(NP, 0, 0x5b, "i4", "f4");
  convert(NP, 1, 0x5b, "i8", "f4");
  convert(P66, 0, 0x5b, "f4", "i4");
  convert(F3, 0, 0x5b, "f4", "i4", true);
  convert(F3, 0, 0xe6, "i4", "f8");
  convert(F3, 1, 0xe6, "i8", "f8");
  convert(P66, 1, 0xe6, "f8", "i4", true);
  convert(F2, 1, 0xe6, "f8", "i4");
  for (const [opcode, cut] of [
    [0x78, true],
    [0x79, false],
  ] as const) {
    convert(NP, 0, opcode, "f4", "u4", cut);
    convert(NP, 1, opcode, "f8", "u4", cut);
    convert(P66, 0, opcode, "f4", "u8", cut);
    convert(P66, 1, opcode, "f8", "u8", cut);
  }
  for (const [opcode, cut] of [
    [0x7a, true],
    [0x7b, false],
  ] as const) {
    convert(P66, 0, opcode, "f4", "i8", cut);
    convert(P66, 1, opcode, "f8", "i8", cut);
  }
  convert(F2, 0, 0x7a, "u4", "f4");
  convert(F2, 1, 0x7a, "u8", "f4");
  convert(F3, 0, 0x7a, "u4", "f8");
  convert(F3, 1, 0x7a, "u8", "f8");
  FORMS.set(keyOf(1, F3, 0, 0x7a), {
    ...FORMS.get(keyOf(1, F3, 0, 0x7a))!,
    rounds: 0,
  });
  def(1, F3, 0, 0x5a, "convertFirst", {
    ...one(0),
    size: 8,
    op: Sse.Cvtss2sd,
    rounds: 1,
  });
  def(1, F2, 1, 0x5a, "convertFirst", {
    ...one(1),
    size: 4,
    op: Sse.Cvtsd2ss,
    rounds: 2,
  });
  for (const [prefix, size] of [
    [F3, 4],
    [F2, 8],
  ])
    for (const w of [0, 1]) {
      const wide = w ? 8 : 4;
      const some: Some = { size, masked: 0, least: -1 };
      const exact = size === 8 && wide === 4;
      const from: Some = { ...some, tuple: wide, two: true, rm: "g" };
      def(1, prefix, w, 0x2a, "fromInteger", {
        ...from,
        op: wide,
        rounds: exact ? 0 : 2,
      });
      def(1, prefix, w, 0x7b, "fromInteger", {
        ...from,
        op: wide | 16,
        rounds: exact ? 0 : 2,
      });
      const to: Some = { ...some, tuple: size, reg: "g" };
      def(1, prefix, w, 0x2c, "toInteger", { ...to, op: wide | 32, rounds: 1 });
      def(1, prefix, w, 0x2d, "toInteger", { ...to, op: wide, rounds: 2 });
      def(1, prefix, w, 0x78, "toInteger", { ...to, op: wide | 48, rounds: 1 });
      def(1, prefix, w, 0x79, "toInteger", { ...to, op: wide | 16, rounds: 2 });
    }
  def(2, P66, 0, 0x13, "fromHalves", { tuple: "half", rounds: 1 });
  def(3, P66, 0, 0x1d, "toHalves", {
    size: 2,
    tuple: "half",
    rounds: 1,
    store: true,
    imm: true,
  });

  // Integers, as SSE and AVX2 have them: how long elements are, and which W says so.
  const lanes = (
    map: number,
    opcode: number,
    w: number,
    op: Sse,
    size: number,
    some: Some = {},
  ): void =>
    def(map, P66, w, opcode, "lanes", {
      op,
      size,
      two: true,
      bcast: w === 2 ? 0 : w ? 8 : 4,
      ...some,
    });
  const whole = { whole: true };
  for (const [opcode, op, size] of [
    [0x60, Sse.Punpcklbw, 1],
    [0x61, Sse.Punpcklwd, 2],
    [0x63, Sse.Packsswb, 1],
    [0x67, Sse.Packuswb, 1],
    [0x68, Sse.Punpckhbw, 1],
    [0x69, Sse.Punpckhwd, 2],
  ])
    lanes(1, opcode, 2, op, size, whole);
  lanes(1, 0x62, 0, Sse.Punpckldq, 4, whole);
  lanes(1, 0x6a, 0, Sse.Punpckhdq, 4, whole);
  lanes(1, 0x6b, 0, Sse.Packssdw, 2, whole);
  lanes(1, 0x6c, 1, Sse.Punpcklqdq, 8, whole);
  lanes(1, 0x6d, 1, Sse.Punpckhqdq, 8, whole);
  for (const [opcode, op, size] of [
    [0xd5, Sse.Pmullw, 2],
    [0xd8, Sse.Psubusb, 1],
    [0xd9, Sse.Psubusw, 2],
    [0xda, Sse.Pminub, 1],
    [0xdc, Sse.Paddusb, 1],
    [0xdd, Sse.Paddusw, 2],
    [0xde, Sse.Pmaxub, 1],
    [0xe0, Sse.Pavgb, 1],
    [0xe3, Sse.Pavgw, 2],
    [0xe4, Sse.Pmulhuw, 2],
    [0xe5, Sse.Pmulhw, 2],
    [0xe8, Sse.Psubsb, 1],
    [0xe9, Sse.Psubsw, 2],
    [0xea, Sse.Pminsw, 2],
    [0xec, Sse.Paddsb, 1],
    [0xed, Sse.Paddsw, 2],
    [0xee, Sse.Pmaxsw, 2],
    [0xf8, Sse.Psubb, 1],
    [0xf9, Sse.Psubw, 2],
    [0xfc, Sse.Paddb, 1],
    [0xfd, Sse.Paddw, 2],
  ])
    lanes(1, opcode, 2, op, size);
  lanes(1, 0xf5, 2, Sse.Pmaddwd, 4, whole);
  lanes(1, 0xf6, 2, Sse.Psadbw, 8, { masked: 0 });
  lanes(1, 0xd4, 1, Sse.Paddq, 8);
  lanes(1, 0xf4, 1, Sse.Pmuludq, 8);
  lanes(1, 0xfa, 0, Sse.Psubd, 4);
  lanes(1, 0xfb, 1, Sse.Psubq, 8);
  lanes(1, 0xfe, 0, Sse.Paddd, 4);
  for (const [opcode, op] of [
    [0xdb, Sse.And],
    [0xdf, Sse.Andn],
    [0xeb, Sse.Or],
    [0xef, Sse.Xor],
  ]) {
    lanes(1, opcode, 0, op, 4);
    lanes(1, opcode, 1, op, 8);
  }
  lanes(2, 0x00, 2, Sse.Pshufb, 1, whole);
  lanes(2, 0x04, 2, Sse.Pmaddubsw, 2, whole);
  lanes(2, 0x0b, 2, Sse.Pmulhrsw, 2);
  lanes(2, 0x0c, 0, Sse.Permilps, 4, whole);
  lanes(2, 0x0d, 1, Sse.Permilpd, 8, whole);
  lanes(2, 0x28, 1, Sse.Pmuldq, 8);
  lanes(2, 0x2b, 0, Sse.Packusdw, 2, whole);
  lanes(2, 0x38, 2, Sse.Pminsb, 1);
  lanes(2, 0x39, 0, Sse.Pminsd, 4);
  lanes(2, 0x3a, 2, Sse.Pminuw, 2);
  lanes(2, 0x3b, 0, Sse.Pminud, 4);
  lanes(2, 0x3c, 2, Sse.Pmaxsb, 1);
  lanes(2, 0x3d, 0, Sse.Pmaxsd, 4);
  lanes(2, 0x3e, 2, Sse.Pmaxuw, 2);
  lanes(2, 0x3f, 0, Sse.Pmaxud, 4);
  lanes(2, 0x40, 0, Sse.Pmulld, 4);
  lanes(2, 0x45, 0, Sse.Psrlvd, 4);
  lanes(2, 0x45, 1, Sse.Psrlvq, 8);
  lanes(2, 0x46, 0, Sse.Psravd, 4);
  lanes(2, 0x47, 0, Sse.Psllvd, 4);
  lanes(2, 0x47, 1, Sse.Psllvq, 8);
  lanes(3, 0x0f, 2, Sse.Palignr, 1, { ...whole, imm: true });
  const alone = (
    map: number,
    prefix: number,
    w: number,
    opcode: number,
    op: Sse,
    size: number,
    some: Some = {},
  ): void =>
    def(map, prefix, w, opcode, "lanesOfOne", {
      op,
      size,
      bcast: w === 2 ? 0 : w ? 8 : 4,
      ...some,
    });
  alone(2, P66, 2, 0x1c, Sse.Pabsb, 1);
  alone(2, P66, 2, 0x1d, Sse.Pabsw, 2);
  alone(2, P66, 0, 0x1e, Sse.Pabsd, 4);
  const shuffles = { ...whole, imm: true };
  alone(1, P66, 0, 0x70, Sse.Pshufd, 4, shuffles);
  alone(1, F3, 2, 0x70, Sse.Pshufhw, 2, shuffles);
  alone(1, F2, 2, 0x70, Sse.Pshuflw, 2, shuffles);
  alone(3, P66, 0, 0x04, Sse.PermilpsImm, 4, shuffles);
  alone(3, P66, 1, 0x05, Sse.PermilpdImm, 8, shuffles);

  // Those that are new, or are of 8 bytes only here.
  const two = { two: true };
  for (const [opcode, name] of [
    [0x39, "minSigned"],
    [0x3b, "minUnsigned"],
    [0x3d, "maxSigned"],
    [0x3f, "maxUnsigned"],
    [0x40, "multiplyLow"],
  ] as const)
    def(2, P66, 1, opcode, name, { ...two, size: 8, bcast: 8 });
  def(2, P66, 1, 0x1f, "absolute", { size: 8, bcast: 8 });
  // Shifts: all by one count, by an immediate, or each by its own.
  for (const [opcode, w, op, size] of [
    [0xd1, 2, Sse.Psrlw, 2],
    [0xd2, 0, Sse.Psrld, 4],
    [0xd3, 1, Sse.Psrlq, 8],
    [0xe1, 2, Sse.Psraw, 2],
    [0xe2, 0, Sse.Psrad, 4],
    [0xf1, 2, Sse.Psllw, 2],
    [0xf2, 0, Sse.Pslld, 4],
    [0xf3, 1, Sse.Psllq, 8],
  ])
    def(1, P66, w, opcode, "shiftAll", {
      ...two,
      op,
      size,
      tuple: 16,
      whole: true,
    });
  def(1, P66, 1, 0xe2, "shiftAllSigned", {
    ...two,
    size: 8,
    tuple: 16,
    whole: true,
  });
  for (const [opcode, reg, w, op, size] of [
    [0x71, 2, 2, Sse.Psrlw, 2],
    [0x71, 4, 2, Sse.Psraw, 2],
    [0x71, 6, 2, Sse.Psllw, 2],
    [0x72, 2, 0, Sse.Psrld, 4],
    [0x72, 4, 0, Sse.Psrad, 4],
    [0x72, 6, 0, Sse.Pslld, 4],
    [0x73, 2, 1, Sse.Psrlq, 8],
    [0x73, 6, 1, Sse.Psllq, 8],
    [0x73, 3, 2, Sse.Psrldq, 1],
    [0x73, 7, 2, Sse.Pslldq, 1],
  ])
    def(
      1,
      P66,
      w,
      opcode,
      "shiftBy",
      {
        op,
        size,
        bcast: size < 4 ? 0 : size,
        imm: true,
        shift: true,
        masked: size === 1 ? 0 : 1,
        whole: size < 4,
      },
      reg,
    );
  const by: Some = { imm: true, shift: true };
  def(1, P66, 1, 0x72, "shiftBySigned", { ...by, size: 8, bcast: 8 }, 4);
  for (const w of [0, 1])
    for (const reg of [0, 1]) {
      const size = w ? 8 : 4;
      def(
        1,
        P66,
        w,
        0x72,
        "rotateBy",
        { ...by, size, bcast: size, op: reg },
        reg,
      );
    }
  both(2, P66, 0x14, "rotate", { ...two, op: 0 });
  both(2, P66, 0x15, "rotate", { ...two, op: 1 });
  def(2, P66, 1, 0x46, "shiftSigned", { ...two, size: 8, bcast: 8 });
  for (const op of [0, 1, 2])
    def(2, P66, 1, 0x10 + op, "shiftWords", { ...two, size: 2, op });

  // Elements made longer, and shorter.
  for (const [n, from, size, tuple] of [
    [0, 1, 2, "half"],
    [1, 1, 4, "quarter"],
    [2, 1, 8, "eighth"],
    [3, 2, 4, "half"],
    [4, 2, 8, "quarter"],
    [5, 4, 8, "half"],
  ] as const) {
    const w = n === 5 ? 0 : 2;
    def(2, P66, w, 0x20 + n, "extend", { size, tuple, op: from | 16 });
    def(2, P66, w, 0x30 + n, "extend", { size, tuple, op: from });
    for (const how of [1, 2, 3])
      def(2, F3, 0, 16 * how + n, "shorten", {
        size: from,
        tuple,
        op: size | (how << 4),
        store: true,
      });
  }

  // Comparisons into masks.
  const compare = (
    map: number,
    opcode: number,
    w: number,
    size: number,
    op: number,
    some: Some = {},
  ): void =>
    def(map, P66, w, opcode, "compare", {
      ...two,
      size,
      op,
      reg: "k",
      masked: 2,
      bcast: size < 4 ? 0 : size,
      ...some,
    });
  // (`op`: which comparison, 8 more if it's an immediate's; 16 for signed ones.)
  compare(1, 0x64, 2, 1, 6 | 16);
  compare(1, 0x65, 2, 2, 6 | 16);
  compare(1, 0x66, 0, 4, 6 | 16);
  compare(2, 0x37, 1, 8, 6 | 16);
  compare(1, 0x74, 2, 1, 16);
  compare(1, 0x75, 2, 2, 16);
  compare(1, 0x76, 0, 4, 16);
  compare(2, 0x29, 1, 8, 16);
  for (const [opcode, signed] of [
    [0x1e, 0],
    [0x1f, 16],
  ])
    for (const w of [0, 1]) {
      compare(3, opcode, w, w ? 8 : 4, 8 | signed, { imm: true });
      compare(3, opcode + 0x20, w, w ? 2 : 1, 8 | signed, { imm: true });
    }
  for (const [prefix, op] of [
    [P66, 0],
    [F3, 1],
  ])
    for (const w of [0, 1]) {
      const some: Some = { ...two, op, reg: "k", masked: 2 };
      def(2, prefix, w, 0x26, "testBits", { ...some, size: w ? 2 : 1 });
      const size = w ? 8 : 4;
      def(2, prefix, w, 0x27, "testBits", { ...some, size, bcast: size });
    }
  for (const w of [0, 1]) {
    const some: Some = { masked: 0, place: 1 };
    def(2, F3, w, 0x28, "fromMask", { ...some, size: w ? 2 : 1, rm: "k" });
    def(2, F3, w, 0x38, "fromMask", { ...some, size: w ? 8 : 4, rm: "k" });
    def(2, F3, w, 0x29, "toMask", { ...some, size: w ? 2 : 1, reg: "k" });
    def(2, F3, w, 0x39, "toMask", { ...some, size: w ? 8 : 4, reg: "k" });
  }
  {
    const some: Some = { masked: 0, place: 1, rm: "k" };
    def(2, F3, 1, 0x2a, "spreadMask", { ...some, size: 8, op: 255 });
    def(2, F3, 0, 0x3a, "spreadMask", { ...some, size: 4, op: 65535 });
  }

  // Elements moved about.
  both(2, P66, 0x64, "blend", two);
  both(2, P66, 0x65, "blend", two);
  for (const w of [0, 1])
    def(2, P66, w, 0x66, "blend", { ...two, size: w ? 2 : 1 });
  const far = { ...two, least: 1, whole: true };
  both(2, P66, 0x36, "permute", far);
  both(2, P66, 0x16, "permute", far);
  def(2, P66, 1, 0x8d, "permute", { ...two, size: 2, whole: true });
  for (const opcode of [0x76, 0x77, 0x7e, 0x7f])
    both(2, P66, opcode, "permuteTwo", {
      ...two,
      old: true,
      whole: true,
      op: opcode < 0x78 ? 0 : 1,
    });
  for (const [opcode, op] of [
    [0x75, 0],
    [0x7d, 1],
  ])
    def(2, P66, 1, opcode, "permuteTwo", {
      ...two,
      old: true,
      size: 2,
      op,
      whole: true,
    });
  for (const opcode of [0x00, 0x01])
    def(3, P66, 1, opcode, "permuteBy", {
      size: 8,
      bcast: 8,
      imm: true,
      least: 1,
      whole: true,
    });
  for (const opcode of [0x23, 0x43])
    both(3, P66, opcode, "shuffleLanes", { ...far, imm: true });
  both(3, P66, 0x03, "align", { ...two, imm: true, whole: true });
  both(3, P66, 0x25, "ternary", { ...two, imm: true, old: true });
  // (`op` is how much of it is repeated.)
  const repeat = (
    opcode: number,
    w: number,
    size: number,
    op: number,
    some: Some = {},
  ): void => def(2, P66, w, opcode, "repeat", { size, op, tuple: op, ...some });
  repeat(0x18, 0, 4, 4);
  repeat(0x19, 0, 4, 8, { least: 1 });
  repeat(0x19, 1, 8, 8, { least: 1 });
  repeat(0x58, 0, 4, 4);
  repeat(0x59, 0, 4, 8);
  repeat(0x59, 1, 8, 8);
  repeat(0x78, 0, 1, 1);
  repeat(0x79, 0, 2, 2);
  for (const opcode of [0x1a, 0x5a])
    for (const w of [0, 1]) {
      const size = w ? 8 : 4;
      repeat(opcode, w, size, 16, { place: 2, least: 1 });
      repeat(opcode + 1, w, size, 32, { place: 2, least: 2 });
    }
  for (const [opcode, w, size] of [
    [0x7a, 0, 1],
    [0x7b, 0, 2],
    [0x7c, 0, 4],
    [0x7c, 1, 8],
  ])
    repeat(opcode, w, size, size, { place: 1, rm: "g" });
  for (const [opcode, bytes, least] of [
    [0x18, 16, 1],
    [0x1a, 32, 2],
  ])
    for (const more of [0, 0x20])
      for (const w of [0, 1]) {
        const some: Some = { size: w ? 8 : 4, op: bytes, tuple: bytes, least };
        const at = opcode + more;
        def(3, P66, w, at, "insertPart", {
          ...some,
          ...two,
          imm: true,
          whole: true,
        });
        def(3, P66, w, at + 1, "extractPart", {
          ...some,
          imm: true,
          store: true,
          whole: true,
        });
      }
  for (const opcode of [0x88, 0x89])
    for (const w of [0, 1]) {
      const size = w ? 8 : 4;
      def(2, P66, w, opcode, "expand", { size, tuple: size });
      def(2, P66, w, opcode + 2, "compress", {
        size,
        tuple: size,
        store: true,
      });
    }
  for (const opcode of [0x90, 0x91, 0x92, 0x93])
    for (const w of [0, 1]) {
      const size = w ? 8 : 4;
      const some: Some = { size, tuple: size, masked: 3, place: 2 };
      const op = opcode & 1 ? 8 : 4;
      def(2, P66, w, opcode, "gather", { ...some, op });
      def(2, P66, w, opcode + 0x10, "scatter", { ...some, op, store: true });
    }
  both(2, P66, 0x44, "leadingZeros");
  both(2, P66, 0xc4, "conflicts", whole);
  def(3, P66, 0, 0x42, "sumsOfDifferences", {
    ...two,
    size: 2,
    imm: true,
    whole: true,
  });

  // Floats, in other ways: all of them, and the first alone.
  const floats = (
    map: number,
    opcode: number,
    name: string,
    some: Some,
    more = opcode + 1,
  ): void => {
    for (const w of [0, 1]) {
      const size = w ? 8 : 4;
      def(map, P66, w, opcode, name, { size, bcast: size, ...some });
      // (The first has the rest of another register; it's of 16 bytes then.)
      def(map, P66, w, more, `${name}1`, { ...some, ...one(w) });
    }
  };
  floats(2, 0x2c, "scale", { ...two, rounds: 2 });
  floats(2, 0x42, "exponent", { rounds: 1 });
  floats(2, 0x4c, "reciprocal", {});
  floats(2, 0x4e, "reciprocalRoot", {});
  floats(3, 0x26, "mantissa", { rounds: 1, imm: true });
  floats(3, 0x50, "range", { ...two, rounds: 1, imm: true });
  floats(3, 0x54, "fixup", { ...two, rounds: 1, imm: true, old: true });
  floats(3, 0x56, "reduce", { rounds: 1, imm: true });
  for (const w of [0, 1]) {
    const size = w ? 8 : 4;
    const some: Some = { rounds: 1, imm: true };
    def(3, P66, w, 0x08 + w, "roundScale", { ...some, size, bcast: size });
    def(3, P66, w, 0x0a + w, "roundScale1", { ...some, ...one(w) });
    const to: Some = { reg: "k", masked: 2, imm: true };
    def(3, P66, w, 0x66, "classify", { ...to, size, bcast: size });
    def(3, P66, w, 0x67, "classify1", { ...one(w), ...to, two: false });
  }
  // (As VFma's `aux`: see fma.ts.)
  for (const form of [0, 1, 2])
    for (let c = 6; c < 16; c++) {
      const first = c >= 9 && (c & 1) !== 0;
      const kind = [4, 5, 0, 0, 1, 1, 2, 2, 3, 3][c - 6];
      for (const w of [0, 1]) {
        const size = w ? 8 : 4;
        def(2, P66, w, 0x90 + 16 * form + c, first ? "fused1" : "fused", {
          ...(first ? one(w) : { size, bcast: size }),
          two: true,
          old: true,
          rounds: 2,
          op: kind | (form << 3) | (w ? 32 : 0) | (first ? 64 : 0),
        });
      }
    }
}

/** Bytes of memory an instruction is about, which is also what a displacement of 8 bits counts. */
export function bytesOf(form: Form, length: number, bcast: boolean): number {
  if (bcast) return form.bcast;
  switch (form.tuple) {
    case "full":
      return length;
    case "half":
      return length >> 1;
    case "quarter":
      return length >> 2;
    case "eighth":
      return length >> 3;
    case "double":
      return length === 16 ? 8 : length;
  }
  return form.tuple;
}

/** What a mask instruction (VEX's, of the k registers) does: `Insn`'s `aux`. */
export const enum Mask {
  And,
  Andn,
  Or,
  Xnor,
  Xor,
  Add,
  Unpack,
  Not,
  Move,
  Load,
  Store,
  FromGeneral,
  ToGeneral,
  OrTest,
  Test,
  Right,
  Left,
}

/** What of the interpreter's it needs. */
export type Host = {
  /** An address: its lower half; `high` is its upper then. */
  address(i: Insn): number;
  high(): number;
  exception(vector: number): never;
  setFlags(flags: number): void;
  writable(lo: number, hi: number, size: number): void;
  /** Before anything's written above 32 bytes of the first 16 registers, once. */
  widened(): void;
};

export function createEvex(
  S: Int32Array,
  M: Memory,
  sse: ReturnType<typeof createSse>,
  host: Host,
) {
  const { F, D } = sse;
  const { buffer, byteOffset: begin, length: count } = S;
  const U8 = new Uint8Array(buffer, begin, 4 * count);
  const I8 = new Int8Array(buffer, begin, 4 * count);
  const U16 = new Uint16Array(buffer, begin, 2 * count);
  const I16 = new Int16Array(buffer, begin, 2 * count);
  const U32 = new Uint32Array(buffer, begin, count);
  const I64 = new BigInt64Array(buffer, begin, count >> 1);
  const U64 = new BigUint64Array(buffer, begin, count >> 1);

  /** The temporaries: which slots of 16 bytes they are, and which words. */
  const [TA, TB, TC, TR] = [0, 4, 8, 12].map((n) => ZTEMP + n);
  const word = (slot: number): number => XMM + 4 * slot;
  const [A, B, C, R] = [TA, TB, TC, TR].map(word);

  // ---------------------------------------------------- registers

  /** Word `n` of a register's 16. */
  const at = (r: number, n: number): number => {
    if (r >= 16) return word(Z16 + 4 * (r - 16)) + n;
    if (n >= 8) return word(ZHI + 2 * r) + n - 8;
    return word(n >= 4 ? r + UPPER_HALF : r) + (n & 3);
  };
  /**
   * What's above 32 bytes of the first 16 registers is only there if ZUPPERS
   * says so, or else it's 0: what isn't AVX-512's makes it that by the bit alone.
   */
  function uppers(r: number): void {
    if (r >= 16 || (S[ZUPPERS] >> r) & 1) return;
    const from = at(r, 8);
    for (let n = 0; n < 8; n++) S[from + n] = 0;
    S[ZUPPERS] |= 1 << r;
  }
  function load(to: number, r: number, length: number): void {
    if (length === 64) uppers(r);
    for (let n = 0; n < length >> 2; n++) S[to + n] = S[at(r, n)];
  }
  /** A register gets so many bytes, and 0 above them. */
  function store(r: number, from: number, length: number): void {
    const words = length >> 2;
    for (let n = 0; n < (r < 16 ? 8 : 16); n++)
      S[at(r, n)] = n < words ? S[from + n] : 0;
    if (r >= 16) return;
    const bit = 1 << r;
    if (length > 16) S[UPPERS] |= bit;
    if (length < 64) S[ZUPPERS] &= ~bit;
    else {
      for (let n = 8; n < 16; n++) S[at(r, n)] = S[from + n];
      S[ZUPPERS] |= bit;
      if (S[WIDE] === 0) host.widened();
    }
  }

  // Masks: two words each, and those of the instruction that's being done.
  let low = -1;
  let up = -1;
  const has = (n: number): boolean =>
    ((n < 32 ? low >> n : up >> (n - 32)) & 1) !== 0;
  function mask(e: Evex, n: number): void {
    low = e.k === 0 ? -1 : S[KREG + 2 * e.k];
    up = e.k === 0 ? -1 : S[KREG + 2 * e.k + 1];
    if (n < 32) low &= (1 << n) - 1;
    if (n <= 32) up = 0;
  }
  function setMask(k: number, lo: number, hi: number): void {
    S[KREG + 2 * k] = lo;
    S[KREG + 2 * k + 1] = hi;
  }

  /** What the mask leaves out of R is as it is at `rest`, or 0. */
  function choose(e: Evex, n: number, size: number, rest: number): void {
    if (e.k === 0) return;
    const { zeroing } = e;
    for (let k = 0; k < n; k++) {
      if (has(k)) continue;
      switch (size) {
        case 1:
          U8[4 * R + k] = zeroing ? 0 : U8[4 * rest + k];
          break;
        case 2:
          U16[2 * R + k] = zeroing ? 0 : U16[2 * rest + k];
          break;
        case 4:
          S[R + k] = zeroing ? 0 : S[rest + k];
          break;
        default:
          S[R + 2 * k] = zeroing ? 0 : S[rest + 2 * k];
          S[R + 2 * k + 1] = zeroing ? 0 : S[rest + 2 * k + 1];
      }
    }
  }

  // ---------------------------------------------------- memory

  let base = 0;
  let baseHigh = 0;
  function reach(i: Insn): void {
    base = host.address(i);
    baseHigh = host.high();
  }
  const above = (n: number): number =>
    (base + n) >>> 0 < base >>> 0 ? (baseHigh + 1) | 0 : baseHigh;
  /** So many bytes, `n` further on, to a temporary. */
  function readAt(n: number, to: number, size: number): void {
    const lo = (base + n) | 0;
    const hi = above(n);
    switch (size) {
      case 1:
        U8[to] = M.read8(lo, hi);
        return;
      case 2:
        U16[to >> 1] = M.read16(lo, hi);
        return;
      case 4:
        S[to >> 2] = M.read32(lo, hi);
        return;
      case 8:
        S[to >> 2] = M.read64(lo, hi);
        S[(to >> 2) + 1] = M.upper[0];
        return;
    }
    M.read128(lo, hi, to >> 2);
  }
  function writeAt(n: number, from: number, size: number): void {
    const lo = (base + n) | 0;
    const hi = above(n);
    switch (size) {
      case 1:
        return M.write8(lo, hi, U8[from]);
      case 2:
        return M.write16(lo, hi, U16[from >> 1]);
      case 4:
        return M.write32(lo, hi, S[from >> 2]);
      case 8:
        return M.write64(lo, hi, S[from >> 2], S[(from >> 2) + 1]);
    }
    M.write128(lo, hi, from >> 2);
  }
  const readAll = (to: number, bytes: number): void => {
    const step = Math.min(bytes, 16);
    for (let n = 0; n < bytes; n += step) readAt(n, 4 * to + n, step);
  };
  /** The other source: a register, or memory, of which what the mask leaves out isn't touched. */
  function other(i: Insn, e: Evex, to: number, n: number): void {
    const { form, length, bcast } = e;
    const bytes = bytesOf(form, length, bcast);
    if (i.s !== MEM) return load(to, i.s, length);
    reach(i);
    for (let k = 0; k < 16; k++) S[to + k] = 0;
    if (bcast) {
      if (e.k !== 0 && !form.whole && (low | up) === 0) return;
      readAt(0, 4 * to, bytes);
      for (let k = 4; k < 16 * 4; k += 4)
        S[to + (k >> 2)] = S[to + (bytes === 8 ? (k >> 2) & 1 : 0)];
      return;
    }
    if (e.k === 0 || form.whole) return readAll(to, bytes);
    const size = bytes / n;
    for (let k = 0; k < n; k++)
      if (has(k)) readAt(k * size, 4 * to + k * size, size);
  }
  /** R to a register or memory, `n` elements of `size` bytes, as the mask says. */
  function put(i: Insn, e: Evex, n: number, size: number, rest = C): void {
    if (i.d !== MEM) {
      choose(e, n, size, rest);
      return store(i.d, R, n * size);
    }
    reach(i);
    if (e.k === 0) {
      const bytes = n * size;
      host.writable(base, baseHigh, bytes);
      const step = Math.min(bytes, 16);
      for (let k = 0; k < bytes; k += step) writeAt(k, 4 * R + k, step);
      return;
    }
    if (e.form.whole) host.writable(base, baseHigh, n * size);
    for (const really of [false, true])
      for (let k = 0; k < n; k++) {
        if (!has(k)) continue;
        if (really) writeAt(k * size, 4 * R + k * size, size);
        else host.writable((base + k * size) | 0, above(k * size), size);
      }
  }

  // ---------------------------------------------------- floats

  const scratch = new DataView(new ArrayBuffer(8));
  const invalid = (): void => {
    S[MXCSR] |= 1;
  };
  /** Numbers of 4 or 8 bytes in the temporaries, as doubles; a NaN's bits stay where they are. */
  const get = (size: number, from: number, n: number): number =>
    size === 4 ? F[from + n] : D[(from >> 1) + n];
  function set(size: number, to: number, n: number, v: number): void {
    if (size === 4) F[to + n] = v;
    else D[(to >> 1) + n] = v;
  }
  function copy(
    size: number,
    to: number,
    n: number,
    from: number,
    m: number,
  ): void {
    if (size === 4) S[to + n] = S[from + m];
    else U64[(to >> 1) + n] = U64[(from >> 1) + m];
  }
  /** A NaN that's quiet, of one there is. */
  function quiet(
    size: number,
    to: number,
    n: number,
    from: number,
    m: number,
  ): void {
    copy(size, to, n, from, m);
    if (size === 4) S[to + n] |= 0x400000;
    else S[to + 2 * n + 1] |= 0x80000;
  }
  const signals = (size: number, from: number, n: number): boolean =>
    size === 4
      ? (S[from + n] & 0x7fc00000) === 0x7f800000 &&
        (S[from + n] & 0x3fffff) !== 0
      : (S[from + 2 * n + 1] & 0x7ff80000) === 0x7ff00000 &&
        ((S[from + 2 * n + 1] & 0x7ffff) | S[from + 2 * n]) !== 0;
  /** The NaN that no number is. */
  function indefinite(size: number, to: number, n: number): void {
    invalid();
    if (size === 4) S[to + n] = 0xffc00000 | 0;
    else U64[(to >> 1) + n] = 0xfff8000000000000n;
  }
  const negative = (size: number, from: number, n: number): boolean =>
    (size === 4 ? S[from + n] : S[from + 2 * n + 1]) < 0;
  /** x * 2^n, rounded once. */
  function scaled(x: number, n: number): number {
    if (n > 3000) n = 3000;
    if (n < -3000) n = -3000;
    while (n > 1023) {
      x *= 2 ** 1023;
      n -= 1023;
    }
    if (n >= -1022) return x * 2 ** n;
    // (Down to where it's still all there, then the rest at once.)
    const e = x === 0 ? 0 : exponentOf(x);
    const first = Math.max(n, -1022 - e);
    if (first < 0 && first > n) {
      x = x * 2 ** Math.max(first, -1022);
      n -= Math.max(first, -1022);
    }
    while (n < -1022) {
      x *= 2 ** -1022;
      n += 1022;
    }
    return x * 2 ** n;
  }
  /** The power of 2 that's not more than a number, which isn't 0. */
  function exponentOf(x: number): number {
    scratch.setFloat64(0, x);
    const e = (scratch.getUint32(0) >> 20) & 2047;
    if (e !== 0) return e - 1023;
    scratch.setFloat64(0, x * 2 ** 54);
    return ((scratch.getUint32(0) >> 20) & 2047) - 1023 - 54;
  }
  /** The number after another, or before it. */
  function beside(size: number, x: number, up: boolean): number {
    if (x === 0) {
      const least = size === 4 ? 2 ** -149 : 2 ** -1074;
      return up ? least : -least;
    }
    const by = x > 0 === up ? 1 : -1;
    if (size === 4) {
      scratch.setFloat32(0, x);
      scratch.setInt32(0, scratch.getInt32(0) + by);
      return scratch.getFloat32(0);
    }
    scratch.setFloat64(0, x);
    scratch.setBigInt64(0, scratch.getBigInt64(0) + BigInt(by));
    return scratch.getFloat64(0);
  }
  /** x - y, rounded once as `how` says: 0 to the nearest, 1 down, 2 up, 3 to 0. */
  function less(size: number, x: number, y: number, how: number): number {
    let r = x - y;
    const t = r - x;
    const rest = x - (r - t) - (y + t);
    if (size === 4 && rest !== 0) {
      // (Its last bit says that there's more: a float is rounded as if it had it all.)
      scratch.setFloat64(0, r);
      if ((scratch.getUint32(4) & 1) === 0) r = beside(8, r, rest > 0);
    }
    const v = size === 4 ? Math.fround(r) : r;
    const off = size === 4 ? r - v : rest;
    if (off === 0 || how === 0) return v;
    const up = off > 0;
    if (how === 3 ? v === 0 || v > 0 === up : up !== (how === 2)) return v;
    return beside(size, v, up);
  }
  /** How numbers are rounded to whole ones: as the instruction says, or MXCSR. */
  const controlOf = (e: Evex): number =>
    e.control >= 0 ? e.control : S[MXCSR] >> 13;
  /** By an immediate, as round's instructions have it. */
  const byImmediate = (imm: number): number => (imm & 4 ? S[MXCSR] >> 13 : imm);

  type Float = (n: number, i: Insn, e: Evex) => void;
  /** Functions of one element of A, B and C that make one of R, by their names. */
  const floats: { [name: string]: (size: number) => Float } = {
    scale: (size) => (n) => {
      const x = get(size, A, n);
      const y = get(size, B, n);
      if (x !== x) {
        // (An infinity makes something of a NaN that's quiet.)
        if (!signals(size, A, n) && !signals(size, B, n)) {
          if (y === Infinity) return set(size, R, n, Infinity);
          if (y === -Infinity) return set(size, R, n, 0);
        }
        return quiet(size, R, n, A, n);
      }
      if (y !== y) return quiet(size, R, n, B, n);
      if (y === Infinity) {
        if (x === 0) return indefinite(size, R, n);
        return set(size, R, n, x < 0 ? -Infinity : Infinity);
      }
      if (y === -Infinity) {
        if (x - x !== 0) return indefinite(size, R, n);
        return set(size, R, n, negative(size, A, n) ? -0 : 0);
      }
      if (x === 0 || x - x !== 0) return copy(size, R, n, A, n);
      const by = Math.floor(y);
      if (size === 8) return set(8, R, n, scaled(x, by));
      // (A double has all of a float's result but what's far too small.)
      set(4, R, n, x * 2 ** Math.max(-400, Math.min(400, by)));
    },
    exponent: (size) => (n) => {
      const x = get(size, B, n);
      if (x !== x) return quiet(size, R, n, B, n);
      set(
        size,
        R,
        n,
        x === 0 ? -Infinity : x - x !== 0 ? Infinity : exponentOf(x),
      );
    },
    reciprocal: (size) => (n) => {
      const x = get(size, B, n);
      if (x !== x) return quiet(size, R, n, B, n);
      set(size, R, n, 1 / x);
    },
    reciprocalRoot: (size) => (n) => {
      const x = get(size, B, n);
      if (x !== x) return quiet(size, R, n, B, n);
      if (x < 0) return indefinite(size, R, n);
      set(size, R, n, x === 0 ? 1 / x : 1 / Math.sqrt(x));
    },
    mantissa: (size) => (n, i) => {
      const x = get(size, B, n);
      if (x !== x) return quiet(size, R, n, B, n);
      const { imm } = i;
      const minus = negative(size, B, n);
      const sign = imm & 4 ? 1 : minus ? -1 : 1;
      if (x === 0) return set(size, R, n, sign);
      if (minus && imm & 8) return indefinite(size, R, n);
      if (x - x !== 0) return set(size, R, n, sign);
      const e = exponentOf(x);
      const m = scaled(Math.abs(x), -e);
      // [1, 2); [1/2, 2) by whether the exponent is odd; [1/2, 1); [3/4, 3/2).
      const less =
        (imm & 3) === 0
          ? false
          : (imm & 3) === 1
            ? (e & 1) !== 0
            : (imm & 3) === 2
              ? true
              : m >= 1.5;
      set(size, R, n, sign * (less ? m / 2 : m));
    },
    range: (size) => (n, i) => {
      const { imm } = i;
      const x = get(size, A, n);
      const y = get(size, B, n);
      if (signals(size, A, n)) return quiet(size, R, n, A, n);
      if (signals(size, B, n)) return quiet(size, R, n, B, n);
      let first: boolean;
      if (x !== x || y !== y) {
        first = y !== y;
      } else {
        const [p, q] = imm & 2 ? [Math.abs(x), Math.abs(y)] : [x, y];
        // (Of two that are as large, the one with a sign is the less.)
        const less =
          p < q ||
          (p === q &&
            (imm & 2
              ? (imm & 1) === 0 &&
                (negative(size, A, n) || !negative(size, B, n))
              : negative(size, A, n) && !negative(size, B, n)));
        first = imm & 1 ? !less : less;
      }
      const minus = negative(size, A, n);
      copy(size, R, n, first ? A : B, n);
      const sign = (imm >> 2) & 3;
      if (sign === 1) return;
      const on = sign === 3 || (sign === 0 && minus);
      const top = size === 4 ? R + n : R + 2 * n + 1;
      S[top] = (S[top] & 0x7fffffff) | (on ? 0x80000000 : 0);
    },
    reduce: (size) => (n, i) => {
      const x = get(size, B, n);
      if (x !== x) return quiet(size, R, n, B, n);
      if (x - x !== 0) return set(size, R, n, 0);
      const control = byImmediate(i.imm);
      const m = i.imm >> 4;
      // (What's that large is whole already.)
      const y =
        Math.abs(x) >= 2 ** 52 ? x : scaled(rounded(scaled(x, m), control), -m);
      const r = less(size, x, y, control & 3);
      set(size, R, n, r === 0 ? ((control & 3) === 1 ? -0 : 0) : r);
    },
    roundScale: (size) => (n, i) => {
      const x = get(size, B, n);
      if (x !== x) return quiet(size, R, n, B, n);
      if (x - x !== 0 || x === 0) return copy(size, R, n, B, n);
      const m = i.imm >> 4;
      // (What's that large has nothing to be rounded.)
      if (Math.abs(x) >= 2 ** 52) return copy(size, R, n, B, n);
      const r = scaled(rounded(scaled(x, m), byImmediate(i.imm)), -m);
      set(size, R, n, r === 0 && x < 0 ? -0 : r);
    },
    fixup: (size) => (n, i) => {
      const x = get(size, A, n);
      const kind =
        x !== x
          ? signals(size, A, n)
            ? 1
            : 0
          : x === 0
            ? 2
            : x === 1
              ? 3
              : x === -Infinity
                ? 4
                : x === Infinity
                  ? 5
                  : x < 0
                    ? 6
                    : 7;
      const table = size === 4 ? S[B + n] : S[B + 2 * n];
      if (
        (kind === 1 && i.imm & 16) ||
        (kind === 2 && i.imm & 2) ||
        (kind === 3 && i.imm & 8) ||
        (kind === 4 && i.imm & 32) ||
        (kind === 5 && i.imm & 128) ||
        (kind === 6 && i.imm & 64)
      )
        invalid();
      if ((kind === 2 && i.imm & 1) || (kind === 3 && i.imm & 4)) S[MXCSR] |= 4;
      switch ((table >>> (4 * kind)) & 15) {
        case 0:
          return copy(size, R, n, C, n);
        case 1:
          return copy(size, R, n, A, n);
        case 2:
          if (x === x) {
            // (Of a number it's that one, but for its bit.)
            return quietOf(size, n);
          }
          return quiet(size, R, n, A, n);
        case 3:
          if (size === 4) S[R + n] = 0xffc00000 | 0;
          else U64[(R >> 1) + n] = 0xfff8000000000000n;
          return;
        case 4:
          return set(size, R, n, -Infinity);
        case 5:
          return set(size, R, n, Infinity);
        case 6:
          return set(size, R, n, negative(size, A, n) ? -Infinity : Infinity);
        case 7:
          return set(size, R, n, -0);
        case 8:
          return set(size, R, n, 0);
        case 9:
          return set(size, R, n, -1);
        case 10:
          return set(size, R, n, 1);
        case 11:
          return set(size, R, n, 0.5);
        case 12:
          return set(size, R, n, 90);
        case 13:
          return set(size, R, n, Math.PI / 2);
        case 14:
          return set(
            size,
            R,
            n,
            size === 4 ? 3.4028234663852886e38 : Number.MAX_VALUE,
          );
      }
      set(size, R, n, size === 4 ? -3.4028234663852886e38 : -Number.MAX_VALUE);
    },
  };
  function quietOf(size: number, n: number): void {
    quiet(size, R, n, A, n);
    if (size === 4) S[R + n] |= 0x7f800000;
    else S[R + 2 * n + 1] |= 0x7ff00000;
  }

  // ---------------------------------------------------- conversions

  const TWO_63 = 9223372036854775808;
  /** A whole number as an integer that has as many bytes, or what stands for none. */
  function whole64(v: number, signed: boolean): bigint {
    if (signed ? v >= -TWO_63 && v < TWO_63 : v >= 0 && v < 2 * TWO_63)
      return BigInt.asUintN(64, BigInt(v));
    invalid();
    return signed ? 0x8000000000000000n : 0xffffffffffffffffn;
  }
  function whole32(v: number, signed: boolean): number {
    if (signed ? v >= -2147483648 && v < 2147483648 : v >= 0 && v < 4294967296)
      return v | 0;
    invalid();
    return signed ? 0x80000000 | 0 : -1;
  }
  /** An integer of 64 bits as a float, rounded once. */
  function singleOf(v: bigint): number {
    const size = v < 0n ? -v : v;
    if (size < 0x20000000000000n) return Math.fround(Number(v));
    // (What a double can't have is one bit that says there's more.)
    const some = (size & ~0x7ffn) | (size & 0x7ffn ? 0x800n : 0n);
    return Math.fround(Number(v < 0n ? -some : some));
  }
  /** One of `convert`'s: element `n` of B, `from` being its kind, to R's. */
  function converted(
    from: number,
    to: number,
    n: number,
    control: number,
  ): void {
    if (from < 2) {
      const size = from === 0 ? 4 : 8;
      const x = get(size, B, n);
      if (to === 0) {
        if (x === x) F[R + n] = x;
        else
          S[R + n] =
            (S[B + 2 * n + 1] & 0x80000000) |
            0x7fc00000 |
            ((S[B + 2 * n + 1] & 0x7ffff) << 3) |
            (S[B + 2 * n] >>> 29);
        return;
      }
      if (to === 1) {
        if (x === x) D[(R >> 1) + n] = x;
        else {
          const v = S[B + n];
          S[R + 2 * n] = v << 29;
          S[R + 2 * n + 1] =
            (v & 0x80000000) | 0x7ff80000 | ((v >>> 3) & 0x7ffff);
        }
        return;
      }
      const v = x - x === 0 ? rounded(x, control) : x;
      const signed = (to & 1) === 0;
      if (to < 4) S[R + n] = whole32(v, signed);
      else U64[(R >> 1) + n] = whole64(v, signed);
      return;
    }
    const v =
      from === 2
        ? S[B + n]
        : from === 3
          ? U32[B + n]
          : from === 4
            ? I64[(B >> 1) + n]
            : U64[(B >> 1) + n];
    if (to === 1) D[(R >> 1) + n] = Number(v);
    else F[R + n] = typeof v === "number" ? v : singleOf(v);
  }

  // ---------------------------------------------------- integers

  type Views = {
    signed: ArrayLike<number | bigint>;
    unsigned: ArrayLike<number | bigint>;
    /** How many of them a word is, as a shift: below 0 for longer ones. */
    shift: number;
  };
  const VIEWS: { [size: number]: Views } = {
    1: { signed: I8, unsigned: U8, shift: 2 },
    2: { signed: I16, unsigned: U16, shift: 1 },
    4: { signed: S, unsigned: U32, shift: 0 },
    8: { signed: I64, unsigned: U64, shift: -1 },
  };
  const index = (at: number, size: number): number =>
    size === 8 ? at >> 1 : size === 4 ? at : size === 2 ? 2 * at : 4 * at;
  function copyElement(
    size: number,
    to: number,
    n: number,
    from: number,
    m: number,
  ): void {
    switch (size) {
      case 1:
        U8[4 * to + n] = U8[4 * from + m];
        return;
      case 2:
        U16[2 * to + n] = U16[2 * from + m];
        return;
    }
    copy(size, to, n, from, m);
  }
  /** What an element is as an index. */
  const indexAt = (size: number, from: number, n: number): number =>
    size === 2 ? U16[2 * from + n] : size === 4 ? S[from + n] : S[from + 2 * n];

  /** Puts together the bits something says of each element, as far as the mask goes, into a mask register. */
  function collect(k: number, n: number, f: (n: number) => boolean): void {
    let lo = 0;
    let hi = 0;
    for (let m = 0; m < n; m++) {
      if (!has(m) || !f(m)) continue;
      if (m < 32) lo |= 1 << m;
      else hi |= 1 << (m - 32);
    }
    setMask(k, lo, hi);
  }

  type Run = (i: Insn, e: Evex) => void;
  /** How many elements an instruction has of its destination's: where they're longer in the source, as many as those. */
  const elements = (e: Evex): number => {
    const { size, bcast, name } = e.form;
    if (name === "convert") return e.length / Math.max(size, bcast);
    return e.length / size;
  };
  const upper64 = 0xffffffffffffffffn;

  /** Those of each element of A and B (or B alone) that are of 8 bytes. */
  const longs: { [name: string]: (a: number, b: number, r: number) => void } = {
    minSigned: (a, b, r) => (I64[r] = I64[a] < I64[b] ? I64[a] : I64[b]),
    maxSigned: (a, b, r) => (I64[r] = I64[a] > I64[b] ? I64[a] : I64[b]),
    minUnsigned: (a, b, r) => (U64[r] = U64[a] < U64[b] ? U64[a] : U64[b]),
    maxUnsigned: (a, b, r) => (U64[r] = U64[a] > U64[b] ? U64[a] : U64[b]),
    multiplyLow: (a, b, r) => (U64[r] = (U64[a] * U64[b]) & upper64),
    absolute: (_, b, r) => (I64[r] = I64[b] < 0n ? -I64[b] : I64[b]),
    shiftSigned: (a, b, r) =>
      (I64[r] = I64[a] >> (U64[b] > 63n ? 63n : U64[b])),
  };

  /** What makes R of the temporaries, by an instruction's name; `n` is how many elements there are. */
  const makes: { [name: string]: (i: Insn, e: Evex, n: number) => void } = {
    move: (i, e) => {
      for (let k = 0; k < e.length >> 2; k++) S[R + k] = S[B + k];
    },
    lanes: (i, e) => {
      const { op } = e.form;
      const f = sse.run[op];
      for (let k = 0; k < e.length >> 2; k++) S[R + k] = S[A + k];
      let imm = i.imm;
      for (let q = 0; q < e.length >> 4; q++) {
        f(TR + q, TB + q, imm);
        imm = upperImmediate(op, imm);
      }
    },
    lanesOfOne: (i, e) => {
      const { op } = e.form;
      const f = sse.run[op];
      let imm = i.imm;
      for (let q = 0; q < e.length >> 4; q++) {
        f(TR + q, TB + q, imm);
        imm = upperImmediate(op, imm);
      }
    },
    convert: (_, e, n) => {
      const { op } = e.form;
      const control = op & 64 ? 3 : controlOf(e);
      for (let k = 0; k < n; k++)
        if (has(k)) converted(op & 7, (op >> 3) & 7, k, control);
    },
    fromHalves: (_, _e, n) => {
      for (let k = 0; k < n; k++) S[R + k] = sse.fromHalf(U16[2 * B + k]);
    },
    shiftAll: (_, e) => {
      const f = sse.run[e.form.op];
      for (let k = 0; k < e.length >> 2; k++) S[R + k] = S[A + k];
      for (let q = 0; q < e.length >> 4; q++) f(TR + q, TB, 0);
    },
    shiftAllSigned: (_, _e, n) => {
      const by = U64[B >> 1] > 63n ? 63n : U64[B >> 1];
      for (let k = 0; k < n; k++) I64[(R >> 1) + k] = I64[(A >> 1) + k] >> by;
    },
    shiftBy: (i, e) => {
      const f = sse.run[e.form.op];
      for (let k = 0; k < e.length >> 2; k++) S[R + k] = S[B + k];
      for (let q = 0; q < e.length >> 4; q++) f(TR + q, IMM, i.imm);
    },
    shiftBySigned: (i, _, n) => {
      const by = BigInt(Math.min(i.imm, 63));
      for (let k = 0; k < n; k++) I64[(R >> 1) + k] = I64[(B >> 1) + k] >> by;
    },
    rotateBy: (i, e, n) => {
      for (let k = 0; k < n; k++)
        turn(e.form.size, B, k, i.imm, e.form.op === 1);
    },
    rotate: (_, e, n) => {
      const { size, op } = e.form;
      for (let k = 0; k < n; k++)
        turn(size, A, k, indexAt(size, B, k), op === 1);
    },
    shiftWords: (_, e, n) => {
      const { op } = e.form;
      for (let k = 0; k < n; k++) {
        const by = U16[2 * B + k];
        const v = op === 1 ? I16[2 * A + k] : U16[2 * A + k];
        U16[2 * R + k] =
          op === 1
            ? v >> Math.min(by, 15)
            : by > 15
              ? 0
              : op
                ? v << by
                : v >> by;
      }
    },
    extend: (_, e, n) => {
      const { op, size } = e.form;
      const from = VIEWS[op & 15];
      const view = op & 16 ? from.signed : from.unsigned;
      const first = index(B, op & 15);
      for (let k = 0; k < n; k++) {
        const v = Number(view[first + k]);
        if (size === 2) U16[2 * R + k] = v;
        else if (size === 4) S[R + k] = v;
        else {
          S[R + 2 * k] = v;
          S[R + 2 * k + 1] = v < 0 ? -1 : 0;
        }
      }
    },
    blend: (_, e, n) => {
      for (let k = 0; k < n; k++) copyElement(e.form.size, R, k, B, k);
    },
    permute: (_, e, n) => {
      const { size } = e.form;
      for (let k = 0; k < n; k++)
        copyElement(size, R, k, B, indexAt(size, A, k) & (n - 1));
    },
    permuteTwo: (_, e, n) => {
      const { size, op } = e.form;
      // (Either the numbers are written over, or the first table.)
      const [which, first] = op === 0 ? [C, A] : [A, C];
      for (let k = 0; k < n; k++) {
        const m = indexAt(size, which, k);
        copyElement(size, R, k, m & n ? B : first, m & (n - 1));
      }
    },
    permuteBy: (i, _, n) => {
      for (let k = 0; k < n; k++)
        copy(8, R, k, B, (k & 4) | ((i.imm >> (2 * (k & 3))) & 3));
    },
    shuffleLanes: (i, e) => {
      const lanes = e.length >> 4;
      const bits = lanes === 4 ? 2 : 1;
      for (let q = 0; q < lanes; q++) {
        const from = (i.imm >> (q * bits)) & (lanes - 1);
        for (let k = 0; k < 4; k++)
          S[R + 4 * q + k] = S[(2 * q < lanes ? A : B) + 4 * from + k];
      }
    },
    align: (i, e, n) => {
      const by = i.imm & (n - 1);
      for (let k = 0; k < n; k++)
        copy(e.form.size, R, k, k + by < n ? B : A, (k + by) & (n - 1));
    },
    ternary: (i, e) => {
      const { imm } = i;
      for (let k = 0; k < e.length >> 2; k++) {
        const [x, y, z] = [S[C + k], S[A + k], S[B + k]];
        let r = 0;
        for (let m = 0; m < 8; m++)
          if ((imm >> m) & 1)
            r |= (m & 4 ? x : ~x) & (m & 2 ? y : ~y) & (m & 1 ? z : ~z);
        S[R + k] = r;
      }
    },
    insertPart: (i, e) => {
      const { op } = e.form;
      const parts = e.length / op;
      for (let k = 0; k < e.length >> 2; k++) S[R + k] = S[A + k];
      const to = R + (i.imm & (parts - 1)) * (op >> 2);
      for (let k = 0; k < op >> 2; k++) S[to + k] = S[B + k];
    },
    leadingZeros: (_, e, n) => {
      for (let k = 0; k < n; k++) {
        if (e.form.size === 4) {
          S[R + k] = Math.clz32(S[B + k]);
          continue;
        }
        const hi = S[B + 2 * k + 1];
        S[R + 2 * k] =
          hi === 0 ? 32 + Math.clz32(S[B + 2 * k]) : Math.clz32(hi);
        S[R + 2 * k + 1] = 0;
      }
    },
    conflicts: (_, e, n) => {
      const { size } = e.form;
      const step = size >> 2;
      for (let k = 0; k < n; k++) {
        let r = 0;
        for (let m = 0; m < k; m++)
          if (
            S[B + step * k] === S[B + step * m] &&
            (step === 1 || S[B + 2 * k + 1] === S[B + 2 * m + 1])
          )
            r |= 1 << m;
        S[R + step * k] = r;
        if (step === 2) S[R + 2 * k + 1] = 0;
      }
    },
    sumsOfDifferences: (i, e) => {
      const other = new Uint8Array(16);
      for (let q = 0; q < e.length; q += 16) {
        for (let k = 0; k < 16; k++)
          other[k] =
            U8[4 * B + q + 4 * ((i.imm >> (2 * (k >> 2))) & 3) + (k & 3)];
        for (let k = 0; k < 8; k++) {
          // (Fours of A, two after each other the same, against fours one byte apart.)
          const from = 4 * A + q + (k & 4 ? 8 : 0) + (k & 2 ? 4 : 0);
          const to = (k & 4 ? 8 : 0) + (k & 3);
          let sum = 0;
          for (let m = 0; m < 4; m++)
            sum += Math.abs(U8[from + m] - other[to + m]);
          U16[2 * R + (q >> 1) + k] = sum;
        }
      }
    },
    fused: (_, e) => {
      for (let q = 0; q < e.length >> 4; q++) {
        for (let k = 0; k < 4; k++) S[R + 4 * q + k] = S[C + 4 * q + k];
        sse.fma(TR + q, TA + q, TB + q, e.form.op, false);
      }
    },
  };
  for (const [name, f] of Object.entries(longs))
    makes[name] = (_, _e, n) => {
      for (let k = 0; k < n; k++) f((A >> 1) + k, (B >> 1) + k, (R >> 1) + k);
    };
  for (const [name, f] of Object.entries(floats)) {
    const [four, eight] = [f(4), f(8)];
    makes[name] = (i, e, n) => {
      const g = e.form.size === 4 ? four : eight;
      for (let k = 0; k < n; k++) if (has(k)) g(k, i, e);
    };
  }
  function turn(
    size: number,
    from: number,
    n: number,
    by: number,
    left: boolean,
  ): void {
    if (size === 4) {
      const v = S[from + n];
      const k = (left ? by : -by) & 31;
      S[R + n] = (v << k) | (k === 0 ? 0 : v >>> (32 - k));
      return;
    }
    const v = U64[(from >> 1) + n];
    const k = BigInt((left ? by : -by) & 63);
    U64[(R >> 1) + n] = (v << k) | (v >> (64n - k));
  }

  /** Those whose operands are otherwise than most's. */
  const special: { [name: string]: Run } = {
    move: (i, e) => {
      const { size, op } = e.form;
      const n = e.length / size;
      mask(e, n);
      if (op !== 0 && (i.s === MEM || i.d === MEM)) {
        reach(i);
        if (base & (e.length - 1) && (low | up) !== 0) host.exception(13);
      }
      other(i, e, B, n);
      for (let k = 0; k < e.length >> 2; k++) S[R + k] = S[B + k];
      if (i.d !== MEM && e.k !== 0 && !e.zeroing) load(C, i.d, e.length);
      put(i, e, n, size);
    },
    moveOne: (i, e) => {
      const { size } = e.form;
      mask(e, 1);
      if (i.d === MEM) {
        load(R, i.s, 16);
        return put(i, e, 1, size);
      }
      if (i.s === MEM) {
        // (There's no other operand then: the rest is 0.)
        for (let k = 0; k < 4; k++) S[R + k] = 0;
        reach(i);
        if (has(0)) readAt(0, 4 * R, size);
      } else {
        load(R, i.v, 16);
        load(B, i.s, 16);
        copy(size, R, 0, B, 0);
      }
      load(C, i.d, 16);
      choose(e, 1, size, C);
      store(i.d, R, 16);
    },
    loadHalf: (i, e) => {
      const { op } = e.form;
      load(R, i.v, 16);
      if (i.s === MEM) {
        reach(i);
        readAt(0, 4 * (R + 2 * op), 8);
      } else {
        load(B, i.s, 16);
        // (Between registers it's the other half.)
        copy(8, R, op, B, 1 - op);
      }
      store(i.d, R, 16);
    },
    storeHalf: (i, e) => {
      load(R, i.s, 16);
      reach(i);
      writeAt(0, 4 * (R + 2 * e.form.op), 8);
    },
    lowQuad: (i) => {
      for (let k = 0; k < 4; k++) S[R + k] = 0;
      if (i.s === MEM) {
        reach(i);
        readAt(0, 4 * R, 8);
      } else {
        load(B, i.s, 16);
        copy(8, R, 0, B, 0);
      }
      if (i.d !== MEM) return store(i.d, R, 16);
      reach(i);
      writeAt(0, 4 * R, 8);
    },
    fromGeneral: (i, e) => {
      for (let k = 0; k < 4; k++) S[R + k] = 0;
      general(i, R, 0, e.form.size);
      store(i.d, R, 16);
    },
    toGeneral: (i, e) => {
      load(R, i.s, 16);
      toGeneral(i, R, e.form.size);
    },
    insertOne: (i, e) => {
      const { size } = e.form;
      load(R, i.v, 16);
      general(i, R, i.imm & (16 / size - 1), size);
      store(i.d, R, 16);
    },
    extractWord: (i) => {
      load(R, i.s, 16);
      S[wordOf(i.d)] = U16[2 * R + (i.imm & 7)];
      S[wordOf(i.d) + 1] = 0;
    },
    extractOne: (i, e) => {
      const { size } = e.form;
      load(B, i.s, 16);
      S[R] = S[R + 1] = 0;
      copyElement(size, R, 0, B, i.imm & (16 / size - 1));
      toGeneral(i, R, size);
    },
    insertSingle: (i) => {
      load(R, i.v, 16);
      if (i.s === MEM) {
        reach(i);
        readAt(0, 4 * B, 4);
      } else load(B, i.s, 16);
      sse.run[Sse.Insertps](TR, TB, i.s === MEM ? i.imm & 63 : i.imm);
      store(i.d, R, 16);
    },
    first: (i, e) => {
      const { op, size } = e.form;
      oneOf(i, e);
      for (let k = 0; k < 4; k++) S[R + k] = S[A + k];
      if (has(0)) sse.run[op](TR, TB, i.imm);
      choose(e, 1, size, C);
      store(i.d, R, 16);
    },
    convertFirst: (i, e) => special.first(i, e),
    fused1: (i, e) => {
      const { op, size } = e.form;
      oneOf(i, e);
      for (let k = 0; k < 4; k++) S[R + k] = S[C + k];
      if (has(0)) sse.fma(TR, TA, TB, op, false);
      choose(e, 1, size, C);
      store(i.d, R, 16);
    },
    compareFlags: (i, e) => {
      const { size } = e.form;
      load(A, i.d, 16);
      if (i.s === MEM) {
        reach(i);
        readAt(0, 4 * B, size);
      } else load(B, i.s, 16);
      const x = get(size, A, 0);
      const y = get(size, B, 0);
      if (x !== x || y !== y) invalid();
      host.setFlags(x < y ? CF : x > y ? 0 : x === y ? ZF : ZF | PF | CF);
    },
    fromInteger: (i, e) => {
      const { op, size } = e.form;
      load(R, i.v, 16);
      const wide = op & 15;
      general(i, B, 0, wide);
      const v =
        wide === 4
          ? op & 16
            ? U32[B]
            : S[B]
          : op & 16
            ? U64[B >> 1]
            : I64[B >> 1];
      if (size === 8) D[R >> 1] = Number(v);
      else F[R] = typeof v === "number" ? v : singleOf(v);
      store(i.d, R, 16);
    },
    toInteger: (i, e) => {
      const { op, size } = e.form;
      if (i.s === MEM) {
        reach(i);
        readAt(0, 4 * B, size);
      } else load(B, i.s, 16);
      const x = get(size, B, 0);
      const v = x - x === 0 ? rounded(x, op & 32 ? 3 : controlOf(e)) : x;
      const signed = (op & 16) === 0;
      if ((op & 15) === 4) {
        S[wordOf(i.d)] = whole32(v, signed);
        S[wordOf(i.d) + 1] = 0;
      } else U64[wordOf(i.d) >> 1] = whole64(v, signed);
    },
    toHalves: (i, e) => {
      load(B, i.s, e.length);
      const n = e.length >> 2;
      mask(e, n);
      for (let k = 0; k < 16; k++) S[R + k] = 0;
      for (let q = 0; q < e.length >> 4; q++)
        sse.toHalves(R + 2 * q, TB + q, i.imm);
      if (i.d === MEM) return put(i, e, n, 2);
      load(C, i.d, 32);
      choose(e, n, 2, C);
      store(i.d, R, e.length === 64 ? 32 : 16);
    },
    shorten: (i, e) => {
      const { op, size } = e.form;
      const from = op & 15;
      const how = op >> 4;
      const n = e.length / from;
      load(B, i.s, e.length);
      mask(e, n);
      for (let k = 0; k < 16; k++) S[R + k] = 0;
      const bits = 8 * size;
      const view = how === 2 ? VIEWS[from].signed : VIEWS[from].unsigned;
      const [least, most] =
        how === 1
          ? [0, 2 ** bits - 1]
          : how === 2
            ? [-(2 ** (bits - 1)), 2 ** (bits - 1) - 1]
            : [-Infinity, Infinity];
      for (let k = 0; k < n; k++) {
        // (Whatever isn't to be told apart from others here is far from both ends.)
        let v = Number(view[index(B, from) + k]);
        if (how === 3) v = from === 8 ? S[B + 2 * k] : v;
        else v = v < least ? least : v > most ? most : v;
        if (size === 1) U8[4 * R + k] = v;
        else if (size === 2) U16[2 * R + k] = v;
        else S[R + k] = v;
      }
      if (i.d === MEM) return put(i, e, n, size);
      load(C, i.d, 32);
      choose(e, n, size, C);
      store(i.d, R, Math.max(16, n * size));
    },
    compareFloats: (i, e) => {
      const { op, size } = e.form;
      const n = e.length / size;
      sources(i, e, n);
      makes.lanes({ ...i, imm: i.imm & 31 }, e, n);
      collect(i.d, n, (m) => S[R + (op === Sse.Cmppd ? 2 * m : m)] !== 0);
    },
    compareFirst: (i, e) => {
      const { op, size } = e.form;
      mask(e, 1);
      load(R, i.v, 16);
      operandOf(i, size);
      sse.run[op](TR, TB, i.imm & 31);
      collect(i.d, 1, () => S[R] !== 0);
    },
    compare: (i, e) => {
      const { op, size } = e.form;
      const n = e.length / size;
      sources(i, e, n);
      const { signed, unsigned } = VIEWS[size];
      const v = op & 16 ? signed : unsigned;
      const [a, b] = [index(A, size), index(B, size)];
      const how = op & 8 ? i.imm & 7 : op & 7;
      collect(i.d, n, (m) => {
        const [x, y] = [v[a + m], v[b + m]];
        // eq, lt, le, never; and what's not that.
        const r =
          (how & 3) === 0
            ? x === y
            : (how & 3) === 1
              ? x < y
              : (how & 3) === 2 && x <= y;
        return r !== how > 3;
      });
    },
    testBits: (i, e) => {
      const { op, size } = e.form;
      const n = e.length / size;
      sources(i, e, n);
      const [a, b] = [index(A, size), index(B, size)];
      collect(i.d, n, (m) => {
        const some =
          size === 8
            ? (S[A + 2 * m] & S[B + 2 * m]) |
              (S[A + 2 * m + 1] & S[B + 2 * m + 1])
            : size === 4
              ? S[A + m] & S[B + m]
              : size === 2
                ? U16[a + m] & U16[b + m]
                : U8[a + m] & U8[b + m];
        return (some !== 0) !== (op === 1);
      });
    },
    classify: (i, e) => {
      const { size } = e.form;
      const n = e.length / size;
      mask(e, n);
      other(i, e, B, n);
      collect(i.d, n, (m) => (classes(size, m) & i.imm) !== 0);
    },
    classify1: (i, e) => {
      const { size } = e.form;
      mask(e, 1);
      operandOf(i, size);
      collect(i.d, 1, () => (classes(size, 0) & i.imm) !== 0);
    },
    fromMask: (i, e) => {
      const { size } = e.form;
      const n = e.length / size;
      low = S[KREG + 2 * i.s];
      up = S[KREG + 2 * i.s + 1];
      U8.fill(0, 4 * R, 4 * R + 64);
      for (let k = 0; k < n; k++)
        if (has(k)) U8.fill(255, 4 * R + k * size, 4 * R + (k + 1) * size);
      store(i.d, R, e.length);
    },
    toMask: (i, e) => {
      const { size } = e.form;
      const n = e.length / size;
      load(B, i.s, e.length);
      low = up = -1;
      collect(i.d, n, (m) => (U8[4 * B + (m + 1) * size - 1] & 128) !== 0);
    },
    spreadMask: (i, e) => {
      const { size, op } = e.form;
      const v = S[KREG + 2 * i.s] & op;
      for (let k = 0; k < e.length >> 2; k++)
        S[R + k] = size === 8 && k & 1 ? 0 : v;
      store(i.d, R, e.length);
    },
    repeat: (i, e) => {
      const { op, size } = e.form;
      const n = e.length / size;
      mask(e, n);
      const each = op / size;
      if (i.s === MEM) {
        reach(i);
        // (What the mask leaves out everywhere isn't touched.)
        for (let m = 0; m < each; m++)
          for (let k = m; k < n; k += each)
            if (has(k)) {
              readAt(m * size, 4 * B + m * size, size);
              break;
            }
      } else if (e.form.rm === "g") general(i, B, 0, size);
      else load(B, i.s, 16);
      for (let k = 0; k < n; k++) copyElement(size, R, k, B, k % each);
      if (e.k !== 0) load(C, i.d, e.length);
      put(i, e, n, size);
    },
    extractPart: (i, e) => {
      const { op, size } = e.form;
      const parts = e.length / op;
      const n = op / size;
      load(B, i.s, e.length);
      mask(e, n);
      const from = B + (i.imm & (parts - 1)) * (op >> 2);
      for (let k = 0; k < op >> 2; k++) S[R + k] = S[from + k];
      if (i.d !== MEM) load(C, i.d, op);
      put(i, e, n, size);
    },
    expand: (i, e) => {
      const { size } = e.form;
      const n = e.length / size;
      mask(e, n);
      if (i.s === MEM) reach(i);
      else load(B, i.s, e.length);
      let m = 0;
      for (let k = 0; k < n; k++) {
        if (!has(k)) continue;
        if (i.s === MEM) readAt(m * size, 4 * R + k * size, size);
        else copy(size, R, k, B, m);
        m++;
      }
      load(C, i.d, e.length);
      put(i, e, n, size);
    },
    compress: (i, e) => {
      const { size } = e.form;
      const n = e.length / size;
      mask(e, n);
      load(B, i.s, e.length);
      let m = 0;
      for (let k = 0; k < n; k++) if (has(k)) copy(size, R, m++, B, k);
      if (i.d === MEM) {
        reach(i);
        if (m > 0) host.writable(base, baseHigh, m * size);
        for (let k = 0; k < m; k++) writeAt(k * size, 4 * R + k * size, size);
        return;
      }
      load(C, i.d, e.length);
      for (let k = m; k < n; k++) {
        if (!e.zeroing) copy(size, R, k, C, k);
        else if (size === 4) S[R + k] = 0;
        else U64[(R >> 1) + k] = 0n;
      }
      store(i.d, R, e.length);
    },
    gather: (i, e) => {
      const { size, op } = e.form;
      const n = e.length / Math.max(size, op);
      mask(e, n);
      load(A, i.index, e.length);
      load(R, i.d, 64);
      const plain = { ...i, index: -1 };
      const which = low;
      const bytes = Math.max(16, n * size);
      /** What's done so far, for who looks when a later one fails. */
      let done = 0;
      for (let k = 0; k < n; k++) {
        if ((which >> k) & 1) {
          offset(plain, i, op, k);
          try {
            readAt(0, 4 * R + k * size, size);
          } catch (failed) {
            if (done !== 0) {
              // (What's above stays until it's all done.)
              store(i.d, R, 64);
              S[KREG + 2 * e.k] &= ~done;
            }
            throw failed;
          }
          done |= 1 << k;
        }
      }
      // (There's nothing above as many as there are.)
      for (let k = (n * size) >> 2; k < 16; k++) S[R + k] = 0;
      store(i.d, R, bytes);
      setMask(e.k, 0, 0);
    },
    scatter: (i, e) => {
      const { size, op } = e.form;
      const n = e.length / Math.max(size, op);
      mask(e, n);
      load(A, i.index, e.length);
      load(B, i.s, e.length);
      const plain = { ...i, index: -1 };
      const which = low;
      for (let k = 0; k < n; k++) {
        if (!((which >> k) & 1)) continue;
        offset(plain, i, op, k);
        writeAt(0, 4 * B + k * size, size);
        S[KREG + 2 * e.k] &= ~(1 << k);
      }
      setMask(e.k, 0, 0);
    },
  };
  /** Where a gather's element is: the address is like others', but for the vector's part. */
  function offset(plain: Insn, i: Insn, op: number, k: number): void {
    reach(plain);
    let il = op === 8 ? S[A + 2 * k] : S[A + k];
    let ih = op === 8 ? S[A + 2 * k + 1] : il >> 31;
    if (i.scale > 0) {
      ih = (ih << i.scale) | (il >>> (32 - i.scale));
      il <<= i.scale;
    }
    const lo = (base + il) | 0;
    baseHigh = (baseHigh + ih + (lo >>> 0 < base >>> 0 ? 1 : 0)) | 0;
    base = lo;
    if (i.a32) baseHigh = 0;
  }
  /** What a number is, as vfpclass has them: a bit each. */
  function classes(size: number, n: number): number {
    const x = get(size, B, n);
    if (x !== x) return signals(size, B, n) ? 128 : 1;
    const minus = negative(size, B, n);
    if (x === 0) return minus ? 4 : 2;
    if (x - x !== 0) return minus ? 16 : 8;
    const small = Math.abs(x) < (size === 4 ? 2 ** -126 : 2 ** -1022);
    return (small ? 32 : 0) | (minus ? 64 : 0);
  }
  /** Bytes from a general register or memory, as element `n` at a temporary. */
  function general(i: Insn, to: number, n: number, size: number): void {
    if (i.s === MEM) {
      reach(i);
      return readAt(0, 4 * to + n * size, size);
    }
    copyElement(size, to, n, wordOf(i.s), 0);
  }
  function toGeneral(i: Insn, from: number, size: number): void {
    if (i.d === MEM) {
      reach(i);
      return writeAt(0, 4 * from, size);
    }
    S[wordOf(i.d)] = S[from];
    S[wordOf(i.d) + 1] = size === 8 ? S[from + 1] : 0;
  }
  /** The other operand, of one number: memory only if the mask has it. */
  function operandOf(i: Insn, size: number): void {
    if (i.s !== MEM) return load(B, i.s, 16);
    reach(i);
    if (has(0)) readAt(0, 4 * B, size);
  }
  function oneOf(i: Insn, e: Evex): void {
    mask(e, 1);
    load(A, i.v, 16);
    load(C, i.d, 16);
    operandOf(i, e.form.tuple as number);
  }
  function sources(i: Insn, e: Evex, n: number): void {
    mask(e, n);
    if (i.v >= 0) load(A, i.v, e.length);
    other(i, e, B, n);
  }
  for (const name of Object.keys(floats))
    special[`${name}1`] = (i, e) => {
      const { size } = e.form;
      oneOf(i, e);
      for (let k = 0; k < 4; k++) S[R + k] = S[A + k];
      makes[name](i, e, 1);
      choose(e, 1, size, C);
      store(i.d, R, 16);
    };

  /** What does an instruction. */
  function handler(i: Insn, e: Evex): () => void {
    const { form } = e;
    const own = special[form.name];
    if (own !== undefined) return () => own(i, e);
    const make = makes[form.name];
    const n = elements(e);
    const { size } = form;
    const blends = form.name === "blend";
    const keeps = form.old || (e.k !== 0 && !e.zeroing && !blends);
    return () => {
      sources(i, e, n);
      if (keeps) load(C, i.d, e.length);
      make(i, e, n);
      // (Fewer than 16 bytes, where they're made shorter: the rest is 0.)
      for (let k = (n * size) >> 2; k < 4; k++) S[R + k] = 0;
      choose(e, n, size, blends ? A : C);
      store(i.d, R, Math.max(16, n * size));
    };
  }

  // ---------------------------------------------------- the masks' own

  /** `size` is how many bytes of a mask it's about. */
  function masks(i: Insn): () => void {
    const { d, s, v, size, aux } = i;
    const [lowest, highest] =
      size === 8
        ? [-1, -1]
        : size === 4
          ? [-1, 0]
          : [size === 2 ? 65535 : 255, 0];
    const k = (n: number, half: number): number => S[KREG + 2 * n + half];
    const both = (f: (a: number, b: number) => number): (() => void) => {
      return () =>
        setMask(d, f(k(v, 0), k(s, 0)) & lowest, f(k(v, 1), k(s, 1)) & highest);
    };
    switch (aux as Mask) {
      case Mask.And:
        return both((a, b) => a & b);
      case Mask.Andn:
        return both((a, b) => ~a & b);
      case Mask.Or:
        return both((a, b) => a | b);
      case Mask.Xnor:
        return both((a, b) => ~(a ^ b));
      case Mask.Xor:
        return both((a, b) => a ^ b);
      case Mask.Not:
        return () => setMask(d, ~k(s, 0) & lowest, ~k(s, 1) & highest);
      case Mask.Move:
        return () => setMask(d, k(s, 0) & lowest, k(s, 1) & highest);
      case Mask.Add:
        return () => {
          const r = (k(v, 0) + k(s, 0)) | 0;
          const carry = r >>> 0 < k(v, 0) >>> 0 ? 1 : 0;
          setMask(d, r & lowest, (k(v, 1) + k(s, 1) + carry) & highest);
        };
      case Mask.Unpack:
        // (`size` is what comes out: two halves of that.)
        return () => {
          if (size === 8) return setMask(d, k(s, 0), k(v, 0));
          const bits = 4 * size;
          const half = (1 << bits) - 1;
          setMask(d, (k(s, 0) & half) | ((k(v, 0) & half) << bits), 0);
        };
      case Mask.Load:
        return () => {
          reach(i);
          S[R] = S[R + 1] = 0;
          readAt(0, 4 * R, size);
          setMask(d, S[R], S[R + 1]);
        };
      case Mask.Store:
        return () => {
          reach(i);
          S[R] = k(s, 0);
          S[R + 1] = k(s, 1);
          writeAt(0, 4 * R, size);
        };
      case Mask.FromGeneral:
        return () =>
          setMask(d, S[wordOf(s)] & lowest, S[wordOf(s) + 1] & highest);
      case Mask.ToGeneral:
        return () => {
          S[wordOf(d)] = k(s, 0) & lowest;
          S[wordOf(d) + 1] = k(s, 1) & highest;
        };
      case Mask.OrTest:
        return () => {
          const lo = (k(d, 0) | k(s, 0)) & lowest;
          const hi = (k(d, 1) | k(s, 1)) & highest;
          host.setFlags(
            (lo | hi) === 0 ? ZF : lo === lowest && hi === highest ? CF : 0,
          );
        };
      case Mask.Test:
        return () => {
          const [a, b] = [k(d, 0), k(s, 0)];
          const [c, e] = [k(d, 1), k(s, 1)];
          host.setFlags(
            ((a & b & lowest) | (c & e & highest) ? 0 : ZF) |
              ((~a & b & lowest) | (~c & e & highest) ? 0 : CF),
          );
        };
      case Mask.Right:
      case Mask.Left:
        return () => {
          const v =
            (BigInt((k(s, 1) & highest) >>> 0) << 32n) |
            BigInt((k(s, 0) & lowest) >>> 0);
          const by = BigInt(i.imm);
          const r =
            i.imm >= 8 * size
              ? 0n
              : (aux as Mask) === Mask.Left
                ? v << by
                : v >> by;
          setMask(
            d,
            Number(r & 0xffffffffn) & lowest,
            Number((r >> 32n) & 0xffffffffn) & highest,
          );
        };
    }
  }

  return { handler, masks, load, store, uppers };
}
