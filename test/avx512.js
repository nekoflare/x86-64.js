// AVX-512's instructions, in random forms from random states: what they come to
// here and on Bochs' CPU, as there's hardly one that has them. What Bochs said is
// kept in avx512.json, so that the tests needn't have it (`avx512.test.js`).
//
// `node test/avx512.js fuzz [seed] [cases of each] [name...]` compares with
// Bochs itself; `node test/avx512.js record` writes the file again.
import { createHash } from "node:crypto";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { AT, CODE, DATA, END, SIZE, bochs } from "./bochs/index.js";
import { Exit, PAGE, createX86 } from "../dist/index.js";
import { random } from "./native.js";

export { AT, CODE, DATA, END, SIZE };
/** Where the second of the two pages of data begins. */
const MIDDLE = DATA + PAGE;
export const WAYS = [
  ["interpreted", {}],
  ["to JavaScript", { threshold: 0 }],
  ["to WebAssembly", { threshold: 0, backend: "webassembly" }],
];
const FILE = new URL("avx512.json", import.meta.url);

// ---------------------------------------------------- what there is

/**
 * What a form of an instruction (by map, prefix, W and opcode, and ModRM's reg if
 * that says which) is like. The table of evex.ts has it when it's recorded; from
 * then on the file has, so that this isn't changed with what it's to test.
 */
const FIELDS = [
  "key",
  "name",
  "op",
  "size",
  "tuple",
  "bcast",
  "rounds",
  "two",
  "imm",
  "masked",
  "least",
  "most",
  "place",
  "reg",
  "rm",
  "store",
  "whole",
];
const unpack = (list) => Object.fromEntries(FIELDS.map((f, n) => [f, list[n]]));
async function table() {
  const { formOf } = await import("../dist/evex.js");
  const all = [];
  for (let map = 1; map < 4; map++)
    for (let prefix = 0; prefix < 4; prefix++)
      for (let w = 0; w < 2; w++)
        for (let opcode = 0; opcode < 256; opcode++) {
          const key = [map, prefix, w, opcode];
          const forms = [0, 1, 2, 3, 4, 5, 6, 7].map((reg) =>
            formOf(...key, reg),
          );
          const one = forms.every((f) => f === forms[0]);
          forms.forEach((f, reg) => {
            if (f !== undefined && (!one || reg === 0)) {
              const about = { ...f, two: f.two || f.shift };
              all.push({ ...about, key: one ? key : [...key, reg] });
            }
          });
        }
  return { all };
}

const MASKS = [
  ...[
    0x41, 0x42, 0x44, 0x45, 0x46, 0x47, 0x4a, 0x4b, 0x90, 0x91, 0x92, 0x93,
    0x98, 0x99,
  ].map((opcode) => [1, opcode]),
  ...[0x30, 0x31, 0x32, 0x33].map((opcode) => [3, opcode]),
];

/** Bytes of memory it's about, which is what a displacement of a byte counts, too. */
function bytesOf(form, length, bcast) {
  const { tuple } = form;
  if (bcast) return form.bcast;
  if (typeof tuple === "number") return tuple;
  if (tuple === "double") return length === 16 ? 8 : length;
  return length / { full: 1, half: 2, quarter: 4, eighth: 8 }[tuple];
}
/** How many elements the mask is about. */
const elementsOf = ({ name, size, bcast, op, least, tuple }, length) =>
  least < 0
    ? 1
    : name === "convert"
      ? length / Math.max(size, bcast)
      : name === "shorten"
        ? length / (op & 15)
        : name === "toHalves"
          ? length / 4
          : /^(gather|scatter)$/.test(name)
            ? length / Math.max(size, op)
            : name === "extractPart"
              ? tuple / size
              : length / size;

// ---------------------------------------------------- cases

const NUMBERS = [
  0,
  -0,
  1,
  -1,
  1.5,
  2.5,
  -2.5,
  0.1,
  1e10,
  -1e10,
  1e300,
  -1e300,
  1e-310,
  2 ** 31,
  2 ** 63,
  -(2 ** 63),
  2 ** 64,
  4294967295.5,
  Infinity,
  -Infinity,
  NaN,
  3,
  1e-5,
  1e-40,
  0.5,
  0.75,
  -0.3,
  1e38,
  -7,
];
const INTEGERS = [
  0n,
  1n,
  -1n,
  2n,
  0x7fn,
  0x80n,
  0xffn,
  0x7fffn,
  0x8000n,
  0xffffn,
  0x7fffffffn,
  0x80000000n,
  0xffffffffn,
  0x7fffffffffffffffn,
  0x8000000000000000n,
  31n,
  32n,
  63n,
  64n,
  // (NaNs that aren't quiet.)
  0x7f80000100000003n,
  0x7ff0000000000001n,
];

/** 8 bytes: any, a double, two floats, an integer; or for a gather, small ones of 4 or 8. */
function fill(r, v, at, how) {
  const number = () =>
    r.below(4) ? r.pick(NUMBERS) : (r.u32() - 2 ** 31) / 2 ** r.below(40);
  const small = () => r.below(120) - 60;
  switch (how) {
    case "double":
      return v.setFloat64(at, number(), true);
    case "floats":
      v.setFloat32(at, number(), true);
      return v.setFloat32(at + 4, number(), true);
    case "integer":
      return v.setBigUint64(at, BigInt.asUintN(64, r.pick(INTEGERS)), true);
    case "small4":
      v.setInt32(at, small(), true);
      return v.setInt32(at + 4, small(), true);
    case "small8":
      return v.setBigInt64(at, BigInt(small()), true);
  }
  v.setUint32(at, r.u32(), true);
  v.setUint32(at + 4, r.u32(), true);
}

/** Where the case's 1024 bytes of memory begin. */
const windowOf = (t) =>
  viewOf(t).getUint16(AT.middle, true) ? MIDDLE - 512 : END - 1024;
const viewOf = (t) => new DataView(t.buffer, t.byteOffset, t.byteLength);

/** The state before it. rbx and r11 point to memory, now and then near its end; rsi is small. */
function stateOf(r, bytes, { small, rounding = 0, wide = 0 } = {}) {
  const t = new Uint8Array(SIZE);
  const v = viewOf(t);
  t.set(bytes, AT.code);
  v.setUint16(AT.length, bytes.length, true);
  for (let k = 0; k < 16; k++) v.setBigUint64(8 * k, r.u64(), true);
  // Its memory is where there's none after it, or on both pages there are.
  const middle = r.below(3) === 0;
  v.setUint16(AT.middle, middle ? 1 : 0, true);
  const edge = middle ? MIDDLE : END;
  const inside = middle ? 128 : 512;
  const at = r.below(5)
    ? r.below(6)
      ? edge - inside - 64 * r.below(3)
      : edge - inside + r.below(64)
    : edge - r.below(80);
  v.setBigUint64(8 * 3, BigInt(at), true);
  v.setBigUint64(8 * 11, BigInt(at), true);
  v.setBigUint64(8 * 6, BigInt(r.below(4)), true);
  v.setUint32(AT.rflags, 0x202 | (r.u32() & 0x8d5), true);
  const nothing = r.below(6) === 0;
  for (let k = 0; k < 16; k++)
    v.setUint32(
      AT.k + 4 * k,
      nothing ? 0 : r.below(5) ? r.u32() : 0xffffffff,
      true,
    );
  v.setUint32(AT.mxcsr, 0x1f80 | (rounding << 13), true);
  const kind = r.below(3);
  for (let k = AT.zmm; k < SIZE; k += 8)
    fill(
      r,
      v,
      k,
      small && k < AT.memory
        ? small
        : kind === 0
          ? r.pick(["any", "double", "floats", "integer"])
          : kind === 1
            ? wide
              ? "double"
              : "floats"
            : r.pick(["any", "integer"]),
    );
  return t;
}

/** Those whose result isn't rounded as it's said to be, but to the nearest: see the README. */
const NEAREST =
  /^(lanes|lanesOfOne|first|scale1?|fused1?|convertFirst|fromInteger)$/;

/** An instruction with a form: mostly as it may be, now and then as it mayn't. */
function encode(r, form, only = {}) {
  const [map, prefix, w, opcode, which] = form.key;
  const { name, bcast, rounds, masked, least, most, place, two } = form;
  const strict = r.below(12) > 0;
  const indexed = masked === 3;
  const memory = indexed || place === 2 || (place === 0 && r.below(2) === 0);
  const b = (memory ? bcast : rounds) ? r.below(2) : 0;
  const toFloats = name === "convert" && ((form.op >> 3) & 7) < 2;
  const nearest = NEAREST.test(name) || toFloats;
  // (Where the length says how it's rounded, that's to the nearest; and where
  // it says nothing, Bochs takes it for that.)
  const control =
    b && !memory ? (rounds === 2 && !nearest ? r.below(4) : 0) : -1;
  const l =
    control >= 0
      ? control
      : !strict
        ? r.below(4)
        : least < 0
          ? 0
          : least + r.below(most - least + 1);
  const other =
    strict && ((!two && !indexed) || (name === "moveOne" && memory))
      ? 31
      : indexed
        ? 15 | (r.below(2) << 4)
        : r.below(32);
  const k = !strict
    ? r.below(8)
    : masked === 0
      ? 0
      : indexed
        ? 1 + r.below(7)
        : r.below(8);
  const zeroing = !strict
    ? r.below(2)
    : masked === 1 && k !== 0 && !(form.store && memory)
      ? r.below(2)
      : 0;
  const reg = which ?? r.below(8);
  // R, X, B and the other R, all the other way round.
  let high = r.below(4) << 4;
  high = (high & 0x10) | ((high & 0x20) << 2);
  // (With a general register the other R says nothing.)
  if (form.reg === "g") high |= 0x10;
  if (strict && form.reg !== "v") high = form.reg === "g" ? high | 0x10 : 0x90;
  // [rbx + disp8], [rbx + disp32], [r11 + rsi * scale + disp8]; a gather's; [rbx], [rip + disp32]
  const how = indexed ? 3 : memory ? r.pick([0, 0, 1, 2, 4, 5]) : -1;
  const disp = r.below(5) - 1;
  const tail = [
    () => [0x43 | (reg << 3), disp & 255],
    () => [0x83 | (reg << 3), 16 * disp, disp >> 31, disp >> 31, disp >> 31],
    () => [0x44 | (reg << 3), 0x33 | (r.below(4) << 6), disp & 255],
    () => [
      0x44 | (reg << 3),
      3 | (r.below(8) << 3) | (r.below(4) << 6),
      Math.abs(disp),
    ],
    () => [3 | (reg << 3)],
    () => [5 | (reg << 3), 0, 0, 0, 0],
  ][how]?.() ?? [0xc0 | (reg << 3) | r.below(8)];
  if (how === 0 || how === 1 || how > 3) high |= 0x60;
  else if (how === 2) high |= 0x40;
  else if (how === 3) high |= 0x20 | (r.below(2) << 6);
  // (X says nothing where it's a general register.)
  else high |= form.rm === "g" ? 0x40 | (r.below(2) << 5) : r.below(4) << 5;
  const imm = form.imm
    ? [only.imm ?? (r.below(3) ? r.below(256) : r.below(40))]
    : [];
  return {
    // (An address that's seen from the instruction is put in once it's known where that is.)
    far: how === 5,
    bytes: [
      0x62,
      high | map,
      (w << 7) | ((other & 15) << 3) | 4 | prefix,
      (zeroing << 7) | (l << 5) | (b << 4) | ((other >> 4) << 3) | k,
      opcode,
      ...tail.map((x) => x & 255),
      ...imm,
    ],
    small: indexed ? (form.op === 8 ? "small8" : "small4") : undefined,
    rounding: nearest || control >= 0 ? 0 : r.below(4),
    wide: w,
  };
}
/** One with an opcode that isn't there. */
function encodeNone(r, [map, prefix, w, opcode, which]) {
  const memory = r.below(2) === 0;
  const reg = which === 8 ? r.below(8) : which;
  return {
    bytes: [
      0x62,
      (memory ? 0x60 : r.below(4) << 5) | (r.below(2) << 7) | 0x10 | map,
      (w << 7) | (r.pick([15, r.below(16)]) << 3) | 4 | prefix,
      // (Bochs panics at what's broadcast where nothing may be.)
      (r.below(3) << 5) | 8 | r.below(8),
      opcode,
      ...(memory ? [0x43 | (reg << 3), 1] : [0xc0 | (reg << 3) | r.below(8)]),
      r.below(256),
    ],
    wide: w,
  };
}
/** One of the masks' own, which are VEX's. */
function encodeMask(r, [map, opcode]) {
  const single = map === 3 || opcode === 0x44 || opcode >= 0x90;
  const general = opcode === 0x92 || opcode === 0x93;
  const strict = r.below(10) > 0;
  const memory = opcode === 0x91 || (opcode === 0x90 && r.below(2) === 0);
  const long = strict ? (single ? 0 : 1) : r.below(2);
  const other = strict ? (single ? 15 : 8 + r.below(8)) : r.below(16);
  const w = r.below(2);
  const prefix =
    map === 3 ? 1 : general && r.below(2) ? 3 : r.below(strict ? 2 : 4);
  return {
    bytes: [
      0xc4,
      (strict ? 0xe0 : memory ? 0x60 | (r.below(2) << 7) : r.below(8) << 5) |
        map,
      (w << 7) | (other << 3) | (long << 2) | prefix,
      opcode,
      (memory ? 0x43 : 0xc0 | r.below(8)) | (r.below(8) << 3),
      ...(memory ? [r.below(32)] : []),
      ...(map === 3 ? [r.pick([r.below(80), 7, 8, 15, 16, 31, 32])] : []),
    ],
  };
}

// Sequences: SSE leaves what's above its 16 bytes, AVX makes it 0, up to 64; so
// they have few registers, which all have a turn at.

const vex = (map, prefix, long, opcode, reg, other, rm, more = []) => [
  0xc4,
  0xe0 | map,
  ((15 - other) << 3) | (long << 2) | prefix,
  opcode,
  (rm === null ? 0x43 : 0xc0 | rm) | (reg << 3),
  ...more,
];
const evex = (
  map,
  prefix,
  l,
  opcode,
  reg,
  other,
  rm,
  k = 0,
  more = [],
  w = 0,
) => [
  0x62,
  // (Registers of 16 and more are 16 and what's in 3 bits.)
  (rm !== null && rm > 15 ? 0x20 : 0x60) | (reg > 15 ? 0x80 : 0x90) | map,
  (w << 7) | (((15 - other) & 15) << 3) | 4 | prefix,
  ((k & 8) << 4) | (l << 5) | (other > 15 ? 0 : 8) | (k & 7),
  opcode,
  (rm === null ? 0x43 : 0xc0 | (rm & 7)) | ((reg & 7) << 3),
  ...more,
];
/** One instruction of a sequence: of SSE, of AVX, or of AVX-512. */
function step(r) {
  const [d, a, b] = [r.below(4), r.below(4), r.below(4)];
  const long = r.below(2);
  const l = r.pick([0, 1, 2, 2]);
  // Those of AVX-512 have four more; a mask is one of two, or none; with 8 what it leaves out is 0.
  const more = (n) => (r.below(4) ? n : n | 16);
  const k = r.pick([0, 0, 1, 2, 9, 10]);
  const [D, A, B] = [more(d), more(a), more(b)];
  const near = [r.below(3)];
  return r.pick([
    () => [0x66, 0x0f, 0xfe, 0xc0 | (d << 3) | b], // paddd
    () => [0x0f, 0x28, 0xc0 | (d << 3) | b], // movaps
    () => [0xf3, 0x0f, 0x6f, 0x43 | (d << 3), 16 * near[0]], // movdqu
    () => [0x66, 0x0f, 0x70, 0xc0 | (d << 3) | b, r.below(256)], // pshufd
    () => vex(1, 1, long, 0xfe, d, a, b), // vpaddd
    () => vex(1, 1, long, 0xef, d, d, d), // vpxor
    () => vex(1, 1, long, 0x6f, d, 0, b), // vmovdqa
    () => vex(1, 2, long, 0x6f, d, 0, null, [16 * near[0]]), // vmovdqu
    () => vex(1, 2, long, 0x7f, d, 0, null, [16 * near[0]]),
    () => vex(3, 1, 1, 0x39, d, 0, b, [r.below(2)]), // vextracti128
    () => vex(3, 1, 1, 0x38, d, a, b, [r.below(2)]), // vinserti128
    () => vex(2, 1, long, 0x18, d, 0, b), // vbroadcastss
    () => vex(1, 2, 0, 0x10, d, a, b), // vmovss
    () => vex(1, 0, 0, 0x58, d, a, b), // vaddps
    () => vex(1, 0, r.below(4) ? 0 : 1, 0x77, 0, 0, 0).slice(0, 4), // vzeroupper, vzeroall
    () => evex(1, 1, l, 0xfe, D, A, B, k), // vpaddd
    () => evex(1, 1, l, 0x6f, D, 0, B, k), // vmovdqa32
    () => evex(1, 2, l, 0x6f, D, 0, null, k, near), // vmovdqu32
    () => evex(1, 2, l, 0x7f, D, 0, null, k & 7, near),
    () => evex(3, 1, l, 0x25, D, A, B, k, [r.below(256)]), // vpternlogd
    () => evex(3, 1, 2, 0x43, D, A, B, k, [r.below(256)]), // vshufi32x4
    () => evex(3, 1, 2, 0x3b, D, 0, B, k, [r.below(2)], 1), // vextracti64x4
    () => evex(2, 1, r.pick([1, 2]), 0x36, D, A, B, k), // vpermd
  ])();
}
/** A few of them, or a loop of a few, one of which is only done now and then. */
function sequence(r) {
  const some = (n) => Array.from({ length: n }, () => step(r)).flat();
  // (Masks aren't there in a CPU that has had nothing of AVX-512: they're made first.)
  const masks = [0xc4, 0xe1, 0x7b, 0x92, 0xca, 0xc4, 0xe1, 0x7b, 0x92, 0xd7];
  if (r.below(3) === 0) return [...masks, ...some(6 + r.below(10))];
  const seldom = step(r);
  const round = [
    ...some(1 + r.below(4)),
    // test cl, 1 or 3; jnz
    ...[0xf6, 0xc1, r.pick([1, 3]), 0x75, seldom.length, ...seldom],
    ...some(1 + r.below(4)),
    0xff,
    0xc9,
  ];
  // mov ecx, n; the loop; jnz
  const back = [
    0x0f,
    0x85,
    ...[0, 8, 16, 24].map((n) => (-(round.length + 6) >> n) & 255),
  ];
  return [
    ...masks,
    0xb9,
    2 + r.below(9),
    0,
    0,
    0,
    ...round,
    ...back,
    ...some(1 + r.below(3)),
  ];
}
/** `fresh`: from a CPU that has had nothing of AVX-512 yet, so that there's nothing in its registers. */
export function sequencesOf(seed, n, fresh) {
  const text = fresh ? "sequence from the beginning" : "sequence";
  const r = random(seedOf(text, seed));
  return Array.from({ length: n }, () => {
    const bytes = sequence(r);
    const t = stateOf(r, bytes, {});
    // (All of its memory is there.)
    viewOf(t).setBigUint64(8 * 3, BigInt(END - 512), true);
    if (fresh) {
      t.fill(0, AT.k, AT.k + 64);
      for (let k = 0; k < 16; k++)
        t.fill(0, AT.zmm + 64 * k + 32, AT.zmm + 64 * k + 64);
      t.fill(0, AT.zmm + 1024, AT.zmm + 2048);
    }
    return { text, t, bytes, quirk: null };
  });
}

const seedOf = (text, seed) =>
  [...text].reduce((a, c) => (Math.imul(a, 31) + c.charCodeAt(0)) | 0, seed);
/** An instruction that may have an address of its own, `at` so far into the code. */
function placed(r, { bytes, far }, at) {
  if (!far) return bytes;
  const to = r.below(4)
    ? END - 512 + 16 * r.below(4)
    : r.pick([END, MIDDLE]) - r.below(80);
  const out = bytes.slice();
  const by = to - (CODE + at + bytes.length);
  for (let k = 0; k < 4; k++) out[6 + k] = (by >> (8 * k)) & 255;
  return out;
}
/** `n` cases of something: what they are, and why Bochs isn't asked, if so. */
function make(text, seed, n, encoded, form) {
  const r = random(seedOf(text, seed));
  return Array.from({ length: n }, (_, k) => {
    const about = encoded(r, k);
    const bytes = placed(r, about, 0);
    const t = stateOf(r, bytes, about);
    return { text, t, bytes, quirk: quirkOf(form, bytes, t) };
  });
}
/** Whether an instruction can be done over and over: it doesn't write what it's counted by, or its address, or what mask it has; and what Bochs makes of it doesn't depend on numbers. */
const repeats = (form) =>
  form.masked !== 3 &&
  !(form.reg === "g" && !form.store) &&
  !(form.rm === "g" && form.store) &&
  !/^(reciprocal|roundScale|reduce|range|shiftSigned)/.test(form.name);
/** A register made 0 above its lower 16 or 32 bytes, as AVX does it: vmovdqa from itself. */
const shorten = (r, n) => [
  0xc4,
  n > 7 ? 0x41 : 0xe1,
  0x79 | (r.below(2) << 2),
  0x6f,
  0xc0 | ((n & 7) * 9),
];
/**
 * `n` loops of an instruction, some of whose registers lose what's above 32 bytes
 * before it, each time or once.
 */
function loops(text, seed, n, form) {
  const r = random(seedOf(text, seed));
  return Array.from({ length: n }, () => {
    let about;
    do about = encode(r, form);
    while (
      // (A mask that it writes is another one the next time.)
      form.reg === "k" &&
      (about.bytes[3] & 7) !== 0 &&
      ((about.bytes[5] >> 3) & 7) === (about.bytes[3] & 7)
    );
    const [, p0, p1, p2, , m] = about.bytes;
    const some = [
      ((m >> 3) & 7) | (p0 & 128 ? 0 : 8),
      (~p1 >> 3) & 15,
      (m & 7) | (p0 & 32 ? 0 : 8),
    ].filter(() => r.below(3) === 0);
    void p2;
    const short = some.flatMap((x) => shorten(r, x));
    const each = r.below(2) === 1;
    const before = [0xb9, 2 + r.below(12), 0, 0, 0, ...(each ? [] : short)];
    const head = each ? short : [];
    const at = before.length + head.length;
    const bytes = placed(r, about, at);
    const back = -(head.length + bytes.length + 4);
    const all = [...before, ...head, ...bytes, 0xff, 0xc9, 0x75, back & 255];
    const t = stateOf(r, all, about);
    return { text, t, bytes: all, quirk: quirkOf(form, bytes, t, at) };
  });
}
/** Masks' tests and comparisons of floats, and what's made of their flags: a byte, or whether it jumps. */
function encodeFlags(r) {
  const cc = r.below(16);
  const w = r.below(2);
  const double = r.below(2);
  const first = r.below(3)
    ? // kortest, ktest
      vexed(
        1,
        r.below(2),
        w,
        0,
        r.pick([0x98, 0x99]),
        r.below(8),
        0,
        r.below(8),
      )
    : // vucomis, vcomis
      evex(
        1,
        double,
        0,
        r.pick([0x2e, 0x2f]),
        r.pick([1, 17]),
        0,
        r.pick([2, 18]),
        0,
        [],
        double,
      );
  const [d, s] = [r.below(8), r.below(8)];
  // (Alike now and then, or none.)
  const alike =
    r.below(3) === 0 ? vexed(1, 0, 1, 1, r.pick([0x46, 0x47]), d, s, s) : [];
  if (alike.length)
    first.splice(
      0,
      first.length,
      ...vexed(1, r.below(2), w, 0, r.pick([0x98, 0x99]), d, 0, d),
    );
  const then = r.pick([
    [0x0f, 0x90 | cc, 0xc0], // setcc al
    [0x70 | cc, 3, 0x48, 0xff, 0xc0], // jcc over inc rax
    [0x0f, 0x40 | cc, 0xc2, 0x0f, 0x90 | (cc ^ 5), 0xc3], // cmovcc eax, edx; setcc bl
  ]);
  return { bytes: [...alike, ...first, ...then] };
}
const vexed = (map, prefix, w, long, opcode, reg, other, rm) => [
  0xc4,
  0xe0 | map,
  (w << 7) | ((15 - other) << 3) | (long << 2) | prefix,
  opcode,
  0xc0 | (reg << 3) | rm,
];
const nameOf = ({ key: [map, prefix, w, opcode, reg], name }) =>
  `${name} ${map}.${prefix}.${w}.${opcode.toString(16)}${reg === undefined ? "" : `/${reg}`}`;
const maskName = ([map, opcode]) => `mask ${map}.${opcode.toString(16)}`;
export const casesOf = (form, seed, n) =>
  make(nameOf(form), seed, n, (r) => encode(r, form), form);
export const masksOf = (mask, seed, n) =>
  make(maskName(mask), seed, n, (r) => encodeMask(r, mask), null);
/** All immediates of some, one after another. */
const IMMEDIATES = {
  ternary: 256,
  compare: 8,
  compareFloats: 32,
  align: 16,
  shuffleLanes: 16,
};
const immediatesOf = (form, seed) =>
  make(
    `${nameOf(form)}, each immediate`,
    seed,
    form.imm ? (IMMEDIATES[form.name] ?? 0) : 0,
    (r, imm) => encode(r, form, { imm }),
    form,
  );
export const nonesOf = (none, seed) =>
  make(`none ${none.join(".")}`, seed, 1, (r) => encodeNone(r, none), null).map(
    (c) => ({ ...c, quirk: quirkOfNone(none) }),
  );

// ---------------------------------------------------- what Bochs does otherwise

/** How long its vectors are: all of it where that says how it's rounded. */
const lengthOf = (form, bytes) =>
  bytes[3] & 16 && form.rounds && bytes[5] >> 6 === 3
    ? 64
    : 16 << ((bytes[3] >> 5) & 3);
/** The address of an EVEX instruction's memory, and how much of it; null if it's of registers. */
function placeOf(form, bytes, t, at) {
  const m = bytes[5];
  if (m >> 6 === 3) return null;
  const v = viewOf(t);
  const length = lengthOf(form, bytes);
  const size = bytesOf(form, form.least < 0 ? 16 : length, bytes[3] & 16);
  const base = Number(v.getBigUint64(8 * 3, true));
  const word = () =>
    new DataView(Uint8Array.from(bytes.slice(6, 10)).buffer).getInt32(0, true);
  if (m >> 6 === 2) return { at: base + word(), size };
  if (m >> 6 === 0)
    return {
      at: m === (m & 0x38) + 5 ? CODE + at + bytes.length + word() : base,
      size,
    };
  const sib = (m & 7) === 4;
  const disp = (bytes[sib ? 7 : 6] << 24) >> 24;
  const index = sib
    ? Number(v.getBigUint64(8 * 6, true)) << (bytes[6] >> 6)
    : 0;
  return { at: base + index + disp * size, size };
}
/** The numbers of the second source, as many as there are elements: nothing where there's no memory. */
function numbersOf(form, bytes, t, where) {
  const place = placeOf(form, bytes, t, where);
  const { size } = form;
  const n = elementsOf(form, lengthOf(form, bytes));
  const v = viewOf(t);
  const m = bytes[5];
  const r = (m & 7) | (~bytes[1] & 0x20 ? 8 : 0) | (~bytes[1] & 0x40 ? 16 : 0);
  return Array.from({ length: n }, (_, k) => {
    const from =
      place === null ? AT.zmm + 64 * r : AT.memory + place.at - windowOf(t);
    const at = from + (bytes[3] & 16 && place !== null ? 0 : k * size);
    // (Around it memory is 0.)
    if (at < 0 || at + size > SIZE) return 0;
    return size === 4 ? v.getFloat32(at, true) : v.getFloat64(at, true);
  });
}
/**
 * Why what Bochs 3.1 makes of a case isn't asked for, if there's a reason: it's
 * otherwise than Intel's manual says, or an assembler. The file has what comes
 * out here for those.
 */
function quirkOf(form, bytes, t, at = 0) {
  if (form === null) {
    if (bytes.length !== 6 || bytes[0] !== 0xc4) return null;
    // It shifts out all of 16 bits by 15.
    const [, p0, p1, opcode, m, imm] = bytes;
    if (
      (p0 & 31) === 3 &&
      (opcode & 0xfd) === 0x30 &&
      p1 & 128 &&
      m &&
      imm === 15
    )
      return "kshiftw by 15";
    return null;
  }
  const [map, prefix, w, opcode] = form.key;
  const { name, whole } = form;
  const place = placeOf(form, bytes, t, at);
  const length = lengthOf(form, bytes);
  const n = elementsOf(form, length);
  const k = bytes[3] & 7;
  const mask = viewOf(t).getBigUint64(AT.k + 8 * k, true);
  const low = BigInt.asUintN(Math.max(1, n), mask);
  const missing = place !== null && place.at + place.size > END;
  if (/^(gather|scatter)$/.test(name)) {
    // #UD. (`vpgatherdd zmm1{k1}, [rbx + zmm20 * 4]` is 62 f2 7d 41 90 0c a3 to GNU's assembler.)
    if (!(bytes[3] & 8)) return "an index of zmm16 to zmm31";
    // It does nothing at all, or leaves what's above.
    if (name === "gather" && low === 0n) return "a gather of nothing";
    if (name === "gather" && form.size === 4 && form.op === 8 && length === 64)
      return "what's above a gather's 32 bytes";
    return null;
  }
  // It counts twos. (`vpinsrb xmm11, xmm18, [rbx + 3], 9` has a displacement of 3 to the assembler.)
  if (
    name === "insertOne" &&
    form.size === 1 &&
    place !== null &&
    bytes[5] >> 6 === 1
  )
    return "vpinsrb's displacement";
  // #UD, though W is ignored.
  if (map === 1 && prefix === 1 && w === 1 && opcode === 0x63)
    return "vpacksswb with W";
  if (name === "repeat" && form.tuple > 8 && k !== 0 && missing)
    return "faults of what a broadcast's mask leaves out";
  if (k !== 0 && low === 0n && place !== null) {
    if (whole && missing) return "faults where the mask has nothing";
    // (It asks for all of the mask, not only what there are elements for.)
    if (name === "move" && form.op === 1 && place.at & (length - 1))
      return "alignment where the mask has nothing";
  }
  // The manual has them among those that hide no faults (type E4NF).
  if (name === "shiftBy" && form.size === 2 && k !== 0 && missing)
    return "faults of shifts of words by an immediate";
  const imm = bytes[bytes.length - 1];
  if (/^reciprocal/.test(name))
    // It has tables, as CPUs have, but the root's of 1/2 is 2; see `approximate`.
    return "what's only bounded";
  if (/^(roundScale|reduce)/.test(name) && imm >> 4 !== 0) {
    // 0.75 to halves is 0.5: with an odd exponent it takes the lower one.
    const how =
      imm & 4 ? (viewOf(t).getUint32(AT.mxcsr, true) >> 13) & 3 : imm & 3;
    const tie = (x) => Math.abs((x * 2 ** (imm >> 4)) % 1) === 0.5;
    if (how === 0 && numbersOf(form, bytes, t, at).some(tie)) return "ties";
  }
  // Of two numbers of a size and other signs it's the one below 0; it takes the second.
  if (/^range/.test(name) && (imm & 15) === 6)
    return "vrange's lesser of equals";
  // All of it are signs, as by 63 and by 65; it takes 0.
  if (name === "shiftSigned") {
    const count = new DataView(new ArrayBuffer(8));
    for (const x of numbersOf(form, bytes, t, at)) {
      count.setFloat64(0, x);
      if (count.getBigUint64(0) === 64n) return "vpsravq by 64";
    }
  }
  // Its 8 bytes of memory are 16.
  if (form.tuple === "double" && length === 16 && place && place.at + 16 > END)
    return "vmovddup's 8 bytes";
  // Of 8 bytes and more they're only longer than that.
  if (name === "repeat" && length < 16 << form.least)
    return "broadcasts that aren't longer";
  return null;
}
/** Of opcodes that aren't there: these two have to be without W, which it doesn't look at. */
const quirkOfNone = ([map, prefix, w, opcode]) =>
  prefix === 1 && w === 1 && opcode === (map === 1 ? 0x6b : 0x2b) && map < 3
    ? "vpackssdw and vpackusdw with W"
    : null;

// ---------------------------------------------------- here

/** A CPU with memory for cases, and that. */
function machine(options) {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const cpu = createX86({
    memory,
    translate: (page, access) => {
      if (page === CODE / PAGE) return PAGE;
      const n = page - DATA / PAGE;
      // (They aren't next to each other where they are.)
      return n >= 0 && n < 2 && access !== 4 ? [6, 4][n] * PAGE : -1;
    },
    ...options,
  });
  return { cpu, u8: new Uint8Array(memory.buffer) };
}
const machines = new Map();
/** What cases become here; each on a CPU of its own, that's told nothing of AVX-512's state, if `fresh`; with r16-r31 instead of the first 16 if `raised`. */
export function here(cases, options = {}, fresh = false, raised = false) {
  if (fresh) return cases.flatMap((t) => run([t], machine(options), 832));
  // (It takes a while to make one.)
  const key = JSON.stringify(options);
  if (!machines.has(key)) machines.set(key, machine(options));
  return run(cases, machines.get(key), 2688, raised);
}
function run(cases, { cpu, u8 }, told, raised = false) {
  const general = raised ? cpu.extended : cpu.registers;
  const area = new Uint8Array(2688);
  /** The two halves of a case's memory. */
  const halves = (t) =>
    viewOf(t).getUint16(AT.middle, true)
      ? [7 * PAGE - 512, 4 * PAGE]
      : [5 * PAGE - 1024, 5 * PAGE - 512];
  /** Where a register's parts are in XSAVE's area. */
  const parts = (n) =>
    n < 16
      ? [
          [160 + 16 * n, 0, 16],
          [576 + 16 * n, 16, 16],
          [1152 + 32 * n, 32, 32],
        ]
      : [[1664 + 64 * (n - 16), 0, 64]];
  return cases.map((before) => {
    const t = new Uint8Array(before);
    const v = viewOf(t);
    u8.fill(0xcc, PAGE, 2 * PAGE);
    u8.set(t.subarray(AT.code, AT.code + v.getUint16(AT.length, true)), PAGE);
    cpu.wrote(PAGE);
    u8.fill(0, 4 * PAGE, 7 * PAGE);
    halves(t).forEach((to, n) =>
      u8.set(t.subarray(AT.memory + 512 * n, AT.memory + 512 * (n + 1)), to),
    );
    cpu.pc = CODE;
    cpu.flags = v.getUint32(AT.rflags, true);
    area.fill(0);
    area.set([0x7f, 3]);
    area.set(t.subarray(AT.mxcsr, AT.mxcsr + 4), 24);
    area.set(t.subarray(AT.k, AT.k + 64), 1088);
    for (let n = 0; n < 32; n++)
      for (const [to, from, size] of parts(n)) {
        const at = AT.zmm + 64 * n + from;
        area.set(t.subarray(at, at + size), to);
      }
    cpu.restoreFp(area.subarray(0, told));
    // (Where they aren't there's something else.)
    if (raised) cpu.registers.fill(0x5a5a5a5a, 0, 32);
    for (let i = 0; i < 32; i++) general[i] = v.getInt32(4 * i, true);
    let steps = 0;
    const why = cpu.run(() => ++steps > 50);
    for (let i = 0; i < 32; i++) v.setInt32(4 * i, general[i], true);
    v.setBigUint64(AT.rip, BigInt(cpu.pc), true);
    v.setUint32(AT.rflags, cpu.flags, true);
    const vector =
      why === Exit.Fault ? 14 : why === Exit.Exception ? cpu.code : 255;
    v.setUint32(AT.vector, vector, true);
    if (vector === 14) v.setBigUint64(AT.address, BigInt(cpu.address), true);
    cpu.saveFp(area);
    t.set(area.subarray(1088, 1152), AT.k);
    for (let n = 0; n < 32; n++)
      for (const [from, to, size] of parts(n))
        t.set(area.subarray(from, from + size), AT.zmm + 64 * n + to);
    halves(t).forEach((from, n) =>
      t.set(u8.subarray(from, from + 512), AT.memory + 512 * n),
    );
    return t;
  });
}

/** What of a case counts, as bytes: of a fault only the page, as elements may be read in any order; flags only if it went well. */
export function essence(t) {
  const v = viewOf(t);
  const vector = v.getUint32(AT.vector, true);
  const more = new Uint8Array(12);
  const w = viewOf(more);
  w.setUint32(0, vector, true);
  if (vector === 3) w.setUint32(4, v.getUint32(AT.rflags, true) & 0x8d5, true);
  if (vector === 14)
    w.setUint32(8, Number(v.getBigUint64(AT.address, true) >> 12n), true);
  return Buffer.concat([
    more,
    t.subarray(0, AT.rip + 8),
    t.subarray(AT.k, AT.k + 64),
    t.subarray(AT.zmm),
  ]);
}
/** The same, in three bytes. */
export const digest = (t) =>
  createHash("sha1").update(essence(t)).digest().subarray(0, 3);

const hex = (bytes) => Buffer.from(bytes).toString("hex");
/** What of a case differs, in words. */
export function difference(mine, real) {
  const [a, b] = [viewOf(mine), viewOf(real)];
  const out = [];
  const say = (what, x, y) => out.push(`${what}: ${x} here, ${y} there`);
  const vectors = [a, b].map((v) => v.getUint32(AT.vector, true));
  if (vectors[0] !== vectors[1]) say("vector", ...vectors);
  const quads = (what, at, map = (x) => x) => {
    const [x, y] = [a, b].map((v) => map(v.getBigUint64(at, true)));
    if (x !== y) say(what, x.toString(16), y.toString(16));
  };
  if (vectors[0] === 14 && vectors[1] === 14)
    quads("page", AT.address, (x) => x >> 12n);
  for (let n = 0; n < 16; n++) quads(`r${n}`, 8 * n);
  quads("rip", AT.rip);
  if (vectors[0] === 3 && vectors[1] === 3)
    quads("rflags", AT.rflags, (x) => x & 0x8d5n);
  for (let n = 0; n < 8; n++) quads(`k${n}`, AT.k + 8 * n);
  for (const [what, from, to] of [
    ...Array.from({ length: 32 }, (_, n) => [
      `zmm${n}`,
      AT.zmm + 64 * n,
      AT.zmm + 64 * n + 64,
    ]),
    ["memory", AT.memory, SIZE],
  ]) {
    const [x, y] = [mine, real].map((t) => hex(t.subarray(from, to)));
    if (x === y) continue;
    if (what !== "memory") say(what, x, y);
    else out.push(what);
  }
  return out;
}

/** The 14 bits of reciprocals and roots' that have to be right: which elements of a result aren't near enough. */
export function approximate(form, { bytes, t }, after) {
  const { size, name } = form;
  if (
    !name.startsWith("reciprocal") ||
    bytes[0] !== 0x62 ||
    viewOf(after).getUint32(AT.vector, true) !== 3
  )
    return [];
  const r =
    ((bytes[5] >> 3) & 7) |
    (~bytes[1] & 128 ? 8 : 0) |
    (~bytes[1] & 16 ? 16 : 0);
  const k = bytes[3] & 7;
  const mask = k === 0 ? -1n : viewOf(t).getBigUint64(AT.k + 8 * k, true);
  const v = viewOf(after);
  return numbersOf(form, bytes, t, 0).filter((x, n) => {
    if (!((mask >> BigInt(n)) & 1n)) return false;
    const at = AT.zmm + 64 * r + n * size;
    const is = size === 4 ? v.getFloat32(at, true) : v.getFloat64(at, true);
    const wide =
      1 / (name.startsWith("reciprocalRoot") && x !== 0 ? Math.sqrt(x) : x);
    const as = size === 4 ? Math.fround(wide) : wide;
    if (Object.is(is, as)) return false;
    return !(Math.abs(is - as) <= Math.abs(as) * 2 ** -14);
  });
}

// ---------------------------------------------------- Bochs

export function there(cases) {
  const out = [];
  // (As many as its memory has room for.)
  for (let n = 0; n < cases.length; n += 40000) {
    const some = cases.slice(n, n + 40000);
    const r = bochs(Buffer.concat(some));
    if (r === null) return null;
    some.forEach((_, k) => out.push(r.subarray(k * SIZE, (k + 1) * SIZE)));
  }
  return out;
}

const SEED = 5;
/** How many of each there are in the file. */
const EACH = 10;
/** Everything the file is about: what cases there are, by name; those of a form have that. */
export function groups(forms, seed = SEED, n = EACH) {
  const had = new Set(forms.map(({ key }) => key.join(".")));
  const none = [];
  for (let map = 1; map < 4; map++)
    for (let prefix = 0; prefix < 4; prefix++)
      for (let w = 0; w < 2; w++)
        for (let opcode = 0; opcode < 256; opcode++) {
          const key = [map, prefix, w, opcode];
          if (had.has(key.join("."))) continue;
          const some = [0, 1, 2, 3, 4, 5, 6, 7].filter(
            (reg) => !had.has([...key, reg].join(".")),
          );
          if (some.length === 8) none.push([...key, 8]);
          else for (const reg of some) none.push([...key, reg]);
        }
  return [
    ...forms.map((form) => ({
      name: nameOf(form),
      form,
      cases: [
        ...casesOf(form, seed, n),
        ...immediatesOf(form, seed),
        ...(repeats(form)
          ? loops(`${nameOf(form)}, over and over`, seed, n >> 1, form)
          : []),
      ],
    })),
    ...MASKS.map((mask) => ({
      name: maskName(mask),
      cases: masksOf(mask, seed, 4 * n),
    })),
    { name: "none", cases: none.flatMap((key) => nonesOf(key, seed)) },
    {
      name: "flags",
      cases: make("flags", seed, 25 * n, encodeFlags, null),
    },
    { name: "sequences", cases: sequencesOf(seed, 40 * n, false) },
    {
      name: "sequences from the beginning",
      fresh: true,
      cases: sequencesOf(seed, 2 * n, true),
    },
  ];
}
const base64 = (digests) => Buffer.concat(digests).toString("base64");
/** Bochs' results, or ours where it isn't asked, as they're in the file: three bytes each. */
export function load() {
  const { forms, results } = JSON.parse(fs.readFileSync(FILE));
  return groups(forms.map(unpack)).map((group, n) => ({
    ...group,
    results: Buffer.from(results[n], "base64"),
  }));
}
async function record() {
  const { all } = await table();
  const list = groups(all);
  const real = there(list.flatMap((g) => g.cases.map((c) => c.t)));
  if (real === null) throw new Error("there's no Bochs here");
  let at = 0;
  let wrong = 0;
  const results = list.map(({ name, cases, fresh }) => {
    const mine = here(
      cases.map((c) => c.t),
      {},
      fresh,
    );
    return base64(
      cases.map(({ quirk, bytes }, k) => {
        const r = real[at++];
        if (quirk !== null) return digest(mine[k]);
        const d = difference(mine[k], r);
        if (d.length && wrong++ < 20)
          console.log(`${name}: ${hex(bytes)}: ${d.slice(0, 3).join("; ")}`);
        return digest(r);
      }),
    );
  });
  const forms = all.map((form) =>
    FIELDS.map((f) =>
      typeof form[f] === "boolean" ? Number(form[f]) : form[f],
    ),
  );
  const lines = (l) => l.map((x) => JSON.stringify(x)).join(",\n");
  fs.writeFileSync(
    FILE,
    `{"forms":[\n${lines(forms)}\n],"results":[\n${lines(results)}\n]}\n`,
  );
  console.log(
    `${real.length} cases of ${list.length} kinds; ${wrong} aren't as they are here`,
  );
}

async function fuzz(seed, n, only) {
  const { all } = await table();
  const list = groups(all, seed, n).filter(
    (g) => only.length === 0 || only.some((o) => g.name.includes(o)),
  );
  const real = there(list.flatMap((g) => g.cases.map((c) => c.t)));
  if (real === null) throw new Error("there's no Bochs here");
  const vectors = real.map((t) => viewOf(t).getUint32(AT.vector, true));
  console.log(
    `${real.length} cases, ${vectors.filter((v) => v !== 6).length} that aren't #UD, ${vectors.filter((v) => v === 14).length} page faults`,
  );
  /** Of each quirk how often it's one, and how often it isn't. */
  const quirks = new Map();
  /** What's interpreted, for those Bochs isn't asked about. */
  const first = [];
  for (const [how, options] of WAYS) {
    let at = 0;
    let bad = 0;
    for (const { name, form, cases, fresh } of list) {
      let some = 0;
      here(
        cases.map((c) => c.t),
        options,
        fresh,
      ).forEach((mine, k) => {
        const { quirk, bytes, t } = cases[k];
        const d = difference(mine, real[at]);
        const own = first[at] ?? mine;
        first[at++] ??= mine;
        if (quirk !== null) {
          const q = quirks.get(quirk) ?? [0, 0];
          if (how === "interpreted") q[d.length ? 0 : 1]++;
          quirks.set(quirk, q);
          d.splice(0, d.length, ...difference(mine, own));
          if (form && approximate(form, cases[k], mine).length)
            d.push("it isn't near enough");
        }
        if (d.length === 0) return;
        bad++;
        if (some++ < 2)
          console.log(
            `${how}, ${name}: ${hex(bytes)}, rbx ${viewOf(t).getBigUint64(24, true).toString(16)}\n   ${d.slice(0, 4).join("\n   ")}`,
          );
      });
    }
    console.log(`${how}: ${bad} differ`);
  }
  for (const [q, [x, y]] of quirks)
    console.log(`   Bochs isn't asked about ${q}: ${x} differ, ${y} don't`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [, , what, seed = "1", n = "4", ...only] = process.argv;
  if (what === "fuzz") await fuzz(Number(seed), Number(n), only);
  else if (what === "record") await record();
  else console.log("fuzz [seed] [cases of each] [name...], or record");
}
