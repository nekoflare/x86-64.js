// APX's instructions, in random forms from random states: what they become
// here, and what they do on QEMU's CPU, which has them (see apx.c).
// What QEMU said of some is kept in apx.json, so that the tests needn't have it.
// `node test/apx.js record` writes that again;
// `node test/apx.js fuzz [SEED] [N] [GROUP,...] [OP...]` compares the two.
import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { decode } from "../dist/decode.js";
import { createX86, Exit, PAGE } from "../dist/index.js";
import { random } from "./native.js";

export const SIZE = 1024;
const CODE = 0x10000000;
const DATA = 0x20000000;
const END = DATA + 2 * PAGE;
const MEMORY = 384;

let program;
/**
 * What cases become on QEMU's CPU; null if there's none here that has APX. (Of
 * a store that goes on to a page that isn't there it does the first part.)
 */
export function qemu(cases) {
  if (program === undefined) {
    program = null;
    const dir = mkdtempSync(`${tmpdir()}/x86-64-apx-`);
    process.on("exit", () => rmSync(dir, { recursive: true, force: true }));
    try {
      const source = fileURLToPath(new URL("apx.c", import.meta.url));
      execFileSync(
        "cc",
        ["-O1", "-static-pie", "-fPIE", "-o", `${dir}/apx`, source],
        { stdio: "ignore" },
      );
      // (It says so and fails, as there's nothing to run.)
      const { stdout } = spawnSync("qemu-x86_64", ["-cpu", "help"]);
      if (/\bapxf\b/.test(String(stdout))) program = `${dir}/apx`;
    } catch {
      return null;
    }
  }
  if (program === null) return null;
  const r = spawnSync("qemu-x86_64", ["-cpu", "max", program], {
    input: cases,
    maxBuffer: cases.length + 1024,
  });
  if (r.stdout.length !== cases.length)
    throw new Error(
      `QEMU gave ${r.stdout.length / SIZE} cases of ${cases.length / SIZE} (${r.signal}, ${r.stderr})`,
    );
  return new Uint8Array(r.stdout);
}

const SIGNALS = { 0: 8, 6: 4, 13: 11, 3: 5 };
/** What they become here. */
export function here(cases, options = {}) {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const u8 = new Uint8Array(memory.buffer);
  const cpu = createX86({
    memory,
    translate: (page, access) => {
      if (page === CODE / PAGE) return PAGE;
      const n = page - DATA / PAGE;
      return n >= 0 && n < 2 && access !== 4 ? (4 + n) * PAGE : -1;
    },
    ...options,
  });
  const out = cases.slice();
  const area = new Uint8Array(832);
  for (let at = 0; at < cases.length; at += SIZE) {
    const t = out.subarray(at, at + SIZE);
    const v = new DataView(t.buffer, t.byteOffset, SIZE);
    u8.fill(0xcc, PAGE, 2 * PAGE);
    u8.set(
      t.subarray(288, 288 + v.getUint16(276, true)),
      PAGE + v.getUint16(278, true),
    );
    cpu.wrote(PAGE);
    u8.fill(0, 4 * PAGE, 6 * PAGE);
    u8.set(t.subarray(640), 6 * PAGE - MEMORY);
    for (let i = 0; i < 32; i++) {
      cpu.registers[i] = v.getInt32(4 * i, true);
      cpu.extended[i] = v.getInt32(128 + 4 * i, true);
    }
    cpu.pc = CODE + v.getUint16(278, true);
    cpu.flags = v.getUint32(264, true);
    area.fill(0);
    area.set([0x7f, 3]);
    area.set([0x80, 0x1f], 24);
    area.set(t.subarray(384, 640), 160);
    cpu.restoreFp(area);
    let steps = 0;
    const why = cpu.run(() => ++steps > 50);
    for (let i = 0; i < 32; i++) {
      v.setInt32(4 * i, cpu.registers[i], true);
      v.setInt32(128 + 4 * i, cpu.extended[i], true);
    }
    v.setInt32(256, cpu.registers[32], true);
    v.setInt32(260, cpu.registers[33], true);
    v.setUint32(264, cpu.flags, true);
    v.setUint32(
      272,
      why === Exit.Fault ? 11 : why === Exit.Exception ? SIGNALS[cpu.code] : 0,
      true,
    );
    v.setBigUint64(280, BigInt(why === Exit.Fault ? cpu.address : 0), true);
    cpu.saveFp(area);
    t.set(area.subarray(160, 416), 384);
    t.set(u8.subarray(6 * PAGE - MEMORY, 6 * PAGE), 640);
  }
  return out;
}

const [CF, PF, AF, ZF, SF, OF] = [1, 4, 16, 64, 128, 2048];
const ALL = CF | PF | AF | ZF | SF | OF;
/** Opcodes of the first two maps that are somewhere to go to, or the system's, or have state that isn't looked at. */
const NOT = [
  new Set([
    0x0f, 0x26, 0x2e, 0x36, 0x3e, 0x62, 0x64, 0x65, 0x66, 0x67, 0x6c, 0x6d,
    0x6e, 0x6f, 0x8c, 0x8e, 0x9a, 0x9b, 0x9c, 0x9d, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc8, 0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf, 0xd4, 0xd5, 0xd6, 0xd8,
    0xd9, 0xda, 0xdb, 0xdc, 0xdd, 0xde, 0xdf, 0xf0, 0xf1, 0xf2, 0xf3, 0xf4,
    0xf5, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd,
  ]),
  null,
];
const SECOND = [
  ...[0x10, 0x11, 0x28, 0x29, 0x2a, 0x2c, 0x2d, 0x50, 0x6e, 0x6f, 0x7e, 0x7f],
  ...Array.from({ length: 16 }, (_, n) => 0x40 + n),
  ...Array.from({ length: 16 }, (_, n) => 0x90 + n),
  ...[0xa3, 0xa4, 0xa5, 0xab, 0xac, 0xad, 0xaf, 0xb0, 0xb1, 0xb3, 0xb6, 0xb7],
  ...[0xb8, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf, 0xc0, 0xc1, 0xc4, 0xc5, 0xd6],
  ...[0xc8, 0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf, 0x38, 0x3a, 0x30, 0x80],
];
/** Where there's one, addresses are by way of these registers; and these, small ones, are added. */
const BASES = [3, 11, 19, 27];
const INDICES = [6, 14, 22, 30];
const low = (n, k) => (n >> k) & 1;

/** The bytes from the ModRM byte on, and what the prefix has to have of registers: bits 3 and 4 of reg, index and rm. */
function operands(r, reg = r.below(32), memory = r.below(2) === 0) {
  if (!memory) {
    const rm = r.below(32);
    return {
      reg,
      index: r.below(16) ? 0 : 16 * r.below(2),
      rm,
      bytes: [0xc0 | ((reg & 7) << 3) | (rm & 7)],
    };
  }
  const base = r.pick(BASES);
  const disp = (r.below(120) - 100) & 255;
  if (r.below(2))
    return {
      reg,
      index: 0,
      rm: base,
      bytes: [0x40 | ((reg & 7) << 3) | (base & 7), disp],
    };
  const index = r.pick(INDICES);
  return {
    reg,
    index,
    rm: base,
    bytes: [
      0x44 | ((reg & 7) << 3),
      (r.below(4) << 6) | ((index & 7) << 3) | (base & 7),
      disp,
    ],
  };
}
const immediate = (r, n) =>
  Array.from({ length: n }, () => (r.below(3) ? r.below(256) : r.below(4)));

/** The REX2 prefix, and something of the first two maps. */
function rex2(r) {
  const second = r.below(3) === 0;
  let c;
  do c = second ? r.pick(SECOND) : r.below(256);
  while (!second && NOT[0].has(c));
  const o = operands(
    r,
    // (Of 0xff those that go nowhere.)
    c === 0xff && !second ? r.pick([0, 1, 6]) + 8 * r.below(4) : undefined,
  );
  const w = r.below(2);
  // (Without a prefix some are MMX's, which there aren't here.)
  const needs =
    second &&
    (c < 0x30 || c === 0xd6 || (c & 0xee) === 0x6e || (c & 0xfe) === 0xc4);
  const payload =
    (second ? 128 : 0) |
    (low(o.reg, 4) << 6) |
    (low(o.index, 4) << 5) |
    (low(o.rm, 4) << 4) |
    (w << 3) |
    (low(o.reg, 3) << 2) |
    (low(o.index, 3) << 1) |
    low(o.rm, 3);
  const before = needs
    ? [(c & 0xf8) === 0x28 && c > 0x29 ? 0xf3 : 0x66]
    : r.pick([[], [], [], [0x66], [0xf2], [0xf3], [0x48], [0xf0]]);
  return [...before, 0xd5, payload, c, ...o.bytes, ...immediate(r, 8)];
}
/** The EVEX prefix: `z` is its last byte's bits but for the register's. */
const evex = (map, o, { w, pp, v, z }) => [
  0x62,
  ((~o.reg & 8) << 4) |
    ((~o.index & 8) << 3) |
    ((~o.rm & 8) << 2) |
    (~o.reg & 16) |
    (low(o.rm, 4) << 3) |
    map,
  (w << 7) | ((~v & 15) << 3) | (low(~o.index, 4) << 2) | pp,
  z | ((~v & 16) >> 1),
];
const LEGACY = [
  ...Array.from({ length: 0x38 }, (_, n) => n).filter((n) => (n & 7) < 4),
  ...[0x24, 0x2c, 0xa5, 0xad, 0x69, 0x6b, 0x80, 0x81, 0x83, 0xaf, 0xc0, 0xc1],
  ...[0xd0, 0xd1, 0xd2, 0xd3, 0xf6, 0xf7, 0xfe, 0xff, 0xff, 0x8f, 0x8f],
  ...Array.from({ length: 16 }, (_, n) => 0x40 + n),
  ...[0x60, 0x61, 0x88, 0xf0, 0xf1, 0xf4, 0xf5],
];
/** EVEX's fourth map. */
function promoted(r) {
  // (Now and then anything at all.)
  const strict = r.below(10) > 0;
  const c = strict ? r.pick(LEGACY) : r.below(256);
  const o = operands(
    r,
    c === 0xff ? r.pick([0, 1, 6, 6]) : c === 0x8f ? 0 : undefined,
    c === 0x8f || (c === 0xff && r.below(2)) ? false : undefined,
  );
  if ((c >= 0x80 && c < 0x84) || (c >= 0xc0 && c < 0xd4) || c >= 0xf6)
    o.reg &= 7;
  const own = r.below(2);
  const pp =
    strict && (c & 0xf0) !== 0x40
      ? c & 1 || c < 0x80
        ? r.below(2)
        : 0
      : r.below(4);
  return [
    ...evex(4, o, {
      w: r.below(2),
      pp,
      v: own || !strict ? r.below(32) : 0,
      z: strict ? (own << 4) | (r.below(2) << 2) : r.below(256) & ~8,
    }),
    c,
    ...o.bytes,
    ...immediate(r, 8),
  ];
}
/** ccmp and ctest. */
function compares(r) {
  const c = r.pick([
    0x38, 0x39, 0x3a, 0x3b, 0x80, 0x81, 0x83, 0x84, 0x85, 0xf6, 0xf7,
  ]);
  const o = operands(
    r,
    c >= 0x80 && c < 0x84 ? 7 : c > 0xf0 ? r.below(2) : undefined,
  );
  const [p0, p1, p2, p3] = evex(4, o, {
    w: r.below(2),
    pp: c & 1 ? r.below(2) : 0,
    v: 0,
    z: 0,
  });
  return [
    p0,
    p1,
    (p2 & 0x87) | (r.below(16) << 3),
    (p3 & ~15) | r.below(16) | (r.below(20) ? 0 : 16),
    c,
    ...o.bytes,
    ...immediate(r, 8),
  ];
}
/** BMI's, with EVEX. */
function later(r) {
  const c = r.pick([0xf0, 0xf2, 0xf3, 0xf5, 0xf6, 0xf7]);
  const map = c === 0xf0 ? 3 : 2;
  const o = operands(r, c === 0xf3 ? r.below(4) : undefined);
  const strict = r.below(8) > 0;
  const pp =
    c === 0xf0 || c === 0xf6
      ? 3
      : c === 0xf5
        ? r.pick([0, 2, 3])
        : c === 0xf7
          ? r.below(4)
          : 0;
  return [
    ...evex(map, o, {
      w: r.below(2),
      pp,
      v: c === 0xf0 && strict ? 0 : r.below(32),
      z: (strict ? 0 : r.below(256) & ~8) | (r.below(3) ? 0 : 4),
    }),
    c,
    ...o.bytes,
    ...immediate(r, 8),
  ];
}
/** Some of them one after another, which flags and registers go through; nothing that goes elsewhere or isn't there. */
function sequence(r) {
  const out = [];
  let subtracted = false;
  for (let n = 3 + r.below(4); n > 0;) {
    // (Without APX, too.)
    const bytes = r.below(4)
      ? r.pick([rex2, promoted, promoted, promoted, compares, later])(r)
      : [
          0x48 | r.below(8),
          r.pick([0x01, 0x03, 0x29, 0x11, 0x19, 0x31, 0x39, 0x85]),
          0xc0 | r.below(64),
        ];
    const i = decoded(bytes);
    const name = NAMES[i.op];
    if (name === "Invalid" || name === "JmpAbs" || undefinedly(i, bytes))
      continue;
    // Flags that aren't defined aren't to be asked for.
    if (flagsOf(i) !== ALL && !(i.apx !== null && i.apx.quiet)) continue;
    if (out.length + i.len > 90) break;
    // (After what subtracts, QEMU's subtraction without flags changes CF.)
    const quiet = i.apx !== null && i.apx.quiet;
    if (
      quiet &&
      ((name === "Alu" && i.aux === 5) || name === "Neg") &&
      subtracted
    )
      continue;
    if (!quiet && ["Alu", "Neg", "Test", "Ccmp"].includes(name))
      subtracted = name !== "Test" && !(name === "Alu" && i.aux === 0);
    out.push(...bytes.slice(0, i.len));
    n--;
  }
  return out;
}
export const GROUPS = { rex2, promoted, compares, later, sequence };

/** What it comes to is anybody's guess: a swap of 2 bytes, a double shift by more than it has. */
export const undefinedly = (i, bytes) =>
  // QEMU has a form of adc and sbb without flags, with a constant: Intel
  // hasn't. And it doesn't mind a second register of rorx's.
  // (Nor, now and then, a destination where it isn't said that there's one.)
  (bytes[0] === 0x62 &&
    i.op === INVALID &&
    ((bytes[1] & 7) !== 4
      ? bytes[4] === 0xf0
      : !(bytes[3] & 0xf0) ||
        ((bytes[4] & 0xfc) === 0x80 &&
          bytes[3] & 4 &&
          ((bytes[5] >> 4) & 3) === 1))) ||
  // (Of 0, the register stays, all of it; QEMU has 0 above 4 bytes.)
  (i.size === 4 && ["Bsf", "Bsr"].includes(NAMES[i.op])) ||
  (i.size === 2 && ["Bswap", "Shld", "Shrd"].includes(NAMES[i.op])) ||
  // QEMU has 0 less CF of a register that's taken from another and gets the
  // result, as if it were taken from itself.
  (NAMES[i.op] === "Alu" && i.aux === 3 && i.apx !== null && i.apx.to === i.s);

/** Which flags an instruction leaves as anybody would have them. */
function flagsOf(i) {
  const n = i.imm;
  switch (NAMES[i.op] ?? "") {
    case "Alu":
      return i.aux === 1 || i.aux === 4 || i.aux === 6 ? ALL & ~AF : ALL;
    case "Test":
      return ALL & ~AF;
    case "Ccmp":
      // (Without the condition AF is 0; QEMU has it set.)
      return ALL & ~AF;
    case "Mul":
    case "Imul1":
    case "Imul2":
    case "Imul3":
      return CF | OF;
    case "Div":
    case "Idiv":
      return 0;
    case "Shift":
      // (By how much isn't known here, if that's a register's.)
      return i.aux < 4
        ? ALL & ~OF
        : n === 1 && i.s > 100
          ? ALL & ~AF
          : PF | ZF | SF;
    case "Shld":
    case "Shrd":
      return i.size === 2 || i.aux ? 0 : PF | ZF | SF | CF;
    case "Bt":
      return CF;
    case "Bsf":
    case "Bsr":
      return ZF;
    case "Tzcnt":
    case "Lzcnt":
      return CF | ZF;
    case "Andn":
    case "Bls":
    case "Bzhi":
      return ALL & ~(AF | PF);
    case "Bextr":
      return ALL & ~(AF | PF | SF);
  }
  return ALL;
}
/** Names of what `Insn`'s `op` is: the ones that matter here, found by an instruction of each. */
const NAMES = {};
for (const [name, ...bytes] of [
  ["Alu", 0x01, 0xc8],
  ["Test", 0x85, 0xc8],
  ["Mul", 0xf7, 0xe1],
  ["Imul1", 0xf7, 0xe9],
  ["Imul2", 0x0f, 0xaf, 0xc1],
  ["Imul3", 0x6b, 0xc1, 1],
  ["Div", 0xf7, 0xf1],
  ["Idiv", 0xf7, 0xf9],
  ["Shift", 0xc1, 0xe1, 1],
  ["Shld", 0x0f, 0xa4, 0xc1, 1],
  ["Shrd", 0x0f, 0xac, 0xc1, 1],
  ["Bt", 0x0f, 0xa3, 0xc1],
  ["Bsf", 0x0f, 0xbc, 0xc1],
  ["Bsr", 0x0f, 0xbd, 0xc1],
  ["Tzcnt", 0xf3, 0x0f, 0xbc, 0xc1],
  ["Lzcnt", 0xf3, 0x0f, 0xbd, 0xc1],
  ["Andn", 0xc4, 0xe2, 0x70, 0xf2, 0xc1],
  ["Bls", 0xc4, 0xe2, 0x70, 0xf3, 0xc9],
  ["Bzhi", 0xc4, 0xe2, 0x70, 0xf5, 0xc1],
  ["Bextr", 0xc4, 0xe2, 0x70, 0xf7, 0xc1],
  ["Ccmp", 0x62, 0xf4, 0x94, 0x05, 0x39, 0xd8],
  ["Cfcmov", 0x62, 0xf4, 0xfc, 0x08, 0x45, 0xc3],
  ["Push2", 0x62, 0xf4, 0x7c, 0x18, 0xff, 0xf3],
  ["Pop2", 0x62, 0xf4, 0x64, 0x18, 0x8f, 0xc0],
  ["Bswap", 0x0f, 0xc8],
  ["Neg", 0xf7, 0xd9],
  ["Cmov", 0x0f, 0x45, 0xc1],
  ["Setcc", 0x0f, 0x95, 0xc1],
  ["JmpAbs", 0xd5, 0, 0xa1],
  ["Invalid", 0x06],
]) {
  const b = new Uint8Array(32);
  b.set(bytes);
  NAMES[decode(b, 0).op] = name;
}
const INVALID = Number(
  Object.keys(NAMES).find((op) => NAMES[op] === "Invalid"),
);
const decoded = (bytes) => {
  const b = new Uint8Array(128).fill(0xcc);
  b.set(bytes);
  return decode(b, 0);
};

/** Makes a case of code: registers and memory are random, but for what addresses are made of. */
function stateOf(t, seed, k, code) {
  const r = random(seed * 65536 + k);
  const v = new DataView(t.buffer, t.byteOffset, SIZE);
  for (let j = 0; j < 32; j++) v.setBigUint64(8 * j, r.u64(), true);
  const near = END - (r.below(6) ? 200 : r.below(24));
  for (const j of BASES)
    v.setBigUint64(
      8 * j,
      BigInt(near - (r.below(4) ? 8 * r.below(8) : r.below(60))),
      true,
    );
  for (const j of INDICES) v.setBigInt64(8 * j, BigInt(r.below(9) - 4), true);
  // (rsp and what strings are by way of; push2 asks for 16 bytes.)
  for (const j of [4, 5, 7])
    v.setBigUint64(
      8 * j,
      BigInt(END - 160 - 16 * r.below(5) - (r.below(6) ? 0 : 8)),
      true,
    );
  v.setBigUint64(8 * 1, BigInt(r.below(3) ? r.below(70) : r.u32()), true);
  v.setUint32(264, 0x202 | (r.u32() & ALL), true);
  v.setUint16(276, code.length, true);
  v.setUint16(278, 256, true);
  t.set(code, 288);
  for (let at = 384; at < SIZE; at += 8) v.setBigUint64(at, r.u64(), true);
}
/** `n` cases of a group's. */
export function casesOf(group, seed, n) {
  const r = random(seed);
  const all = new Uint8Array(n * SIZE);
  const together = group === "sequence";
  const about = Array.from({ length: n }, (_, k) => {
    const bytes = GROUPS[group](r);
    const i = decoded(bytes);
    // (What's after it is int3, wherever that is.)
    const code = (
      together || i.op === INVALID ? bytes : bytes.slice(0, i.len)
    ).slice(0, 96);
    stateOf(all.subarray(k * SIZE, (k + 1) * SIZE), seed, k, code);
    return {
      bytes: code,
      i,
      flags: together ? ALL & ~AF : flagsOf(i),
      name: together ? group : (NAMES[i.op] ?? `op ${i.op}`),
    };
  });
  return { all, about };
}

const NUMBERS = Array.from({ length: 32 }, (_, n) =>
  n < 16
    ? (["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi"][n] ?? `r${n}`)
    : `r${n}`,
);
/** What of two cases differs, in words. */
export function difference(a, b, flags) {
  const [x, y] = [a, b].map((t) => new DataView(t.buffer, t.byteOffset, SIZE));
  const out = [];
  const say = (what, p, q) => out.push(`${what}: ${p} here, ${q} there`);
  const signal = y.getUint32(272, true);
  if (x.getUint32(272, true) !== signal) {
    say("signal", x.getUint32(272, true), signal);
    return out;
  }
  for (let n = 0; n < 33; n++) {
    const [p, q] = [x, y].map((v) => v.getBigUint64(8 * n, true));
    if (p !== q) say(NUMBERS[n] ?? "rip", p.toString(16), q.toString(16));
  }
  const [f, g] = [x, y].map((v) => v.getUint32(264, true) & flags);
  // (Compiled code doesn't have them at a fault.)
  if (signal === 5 && f !== g) say("flags", f.toString(16), g.toString(16));
  const hex = (t, at, n) => Buffer.from(t.subarray(at, at + n)).toString("hex");
  for (let at = 384; at < SIZE; at += 16)
    if (hex(a, at, 16) !== hex(b, at, 16))
      say(
        at < 640 ? `xmm${(at - 384) / 16}` : `memory ${at - 640}`,
        hex(a, at, 16),
        hex(b, at, 16),
      );
  return out;
}

export const MODES = {
  interpreted: {},
  "to JavaScript": { threshold: 0 },
  "to WebAssembly": { threshold: 0, backend: "webassembly" },
};

// ---------------------------------------------------- what's kept

const FILE = new URL("apx.json", import.meta.url);
const EACH = 600;
/** What of a case counts, in three bytes. */
export function digest(t, flags) {
  const v = new DataView(t.buffer, t.byteOffset, SIZE);
  const signal = v.getUint32(272, true);
  const f = signal === 5 ? v.getUint32(264, true) & flags : 0;
  return createHash("sha1")
    .update(`${signal} ${f}`)
    .update(t.subarray(0, 264))
    .update(t.subarray(384))
    .digest()
    .subarray(0, 3);
}
/** Writes what QEMU said of cases: their code, which flags count, and what they came to. */
function record() {
  const groups = Object.keys(GROUPS).map((group, n) => {
    const { all, about } = casesOf(group, 1000 + n, EACH);
    const real = qemu(all);
    if (real === null) throw new Error("there's no QEMU here that has APX");
    const cases = about
      .map((a, k) => ({ ...a, k }))
      .filter(({ i, bytes }) => group === "sequence" || !undefinedly(i, bytes));
    return {
      group,
      seed: 1000 + n,
      which: cases.map(({ k }) => k),
      codes: cases.map(({ bytes }) => Buffer.from(bytes).toString("hex")),
      flags: cases.map(({ flags }) => flags),
      results: Buffer.concat(
        cases.map(({ k, flags }) =>
          digest(real.subarray(k * SIZE, (k + 1) * SIZE), flags),
        ),
      ).toString("base64"),
    };
  });
  // (Few differ in their flags.)
  writeFileSync(
    FILE,
    JSON.stringify(
      groups.map(({ which, codes, flags, ...rest }) => ({
        ...rest,
        cases: which
          .map((k, n) => `${k}:${codes[n]}:${flags[n].toString(16)}`)
          .join(" "),
      })),
      null,
      1,
    ) + "\n",
  );
}
/** That, as cases to run. */
export const load = () =>
  JSON.parse(readFileSync(FILE)).map(({ group, seed, cases, results }) => {
    const list = cases.split(" ").map((s) => {
      const [k, code, flags] = s.split(":");
      return {
        bytes: Buffer.from(code, "hex"),
        flags: parseInt(flags, 16),
        k: Number(k),
      };
    });
    const all = new Uint8Array(list.length * SIZE);
    list.forEach(({ bytes, k }, n) =>
      stateOf(all.subarray(n * SIZE, (n + 1) * SIZE), seed, k, bytes),
    );
    return { group, list, all, results: Buffer.from(results, "base64") };
  });

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  if (process.argv[2] === "record") record();
  else fuzz();
}
function fuzz() {
  const [, , , seed = 1, n = 4000, some = "", ...only] = process.argv;
  for (const group of some ? some.split(",") : Object.keys(GROUPS)) {
    const { all, about } = casesOf(group, Number(seed), Number(n));
    const real = qemu(all);
    if (real === null) throw new Error("there's no QEMU here that has APX");
    const legal = about.filter(
      (_, k) =>
        new DataView(real.buffer, k * SIZE + 272).getUint32(0, true) !== 4,
    ).length;
    console.log(`== ${group}: ${n} cases, ${legal} that aren't #UD`);
    for (const [mode, options] of Object.entries(MODES)) {
      const mine = here(all, options);
      const bad = new Map();
      about.forEach(({ bytes, flags, name }, k) => {
        if (only.length && !only.includes(name)) return;
        if (name !== group && undefinedly(about[k].i, bytes)) return;
        const [a, b] = [mine, real].map((x) =>
          x.subarray(k * SIZE, (k + 1) * SIZE),
        );
        const d = difference(a, b, flags);
        if (!d.length) return;
        if (!bad.has(name)) bad.set(name, []);
        bad
          .get(name)
          .push(
            `${Buffer.from(bytes).toString("hex")}: ${d.slice(0, 3).join("; ")}`,
          );
      });
      console.log(
        `${mode}: ${[...bad.values()].reduce((s, l) => s + l.length, 0)} differ`,
      );
      for (const [name, l] of bad)
        console.log(
          `   ${name}: ${l.length}${l
            .slice(0, mode === "interpreted" ? 4 : 1)
            .map((s) => `\n      ${s}`)
            .join("")}`,
        );
    }
  }
}
