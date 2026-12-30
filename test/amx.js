// AMX's instructions, on random tiles: what they come to here and on Bochs'
// CPU. What Bochs said is kept in amx.json, so that the tests needn't have it.
//
// (That has to be built with `--enable-amx`: BOCHS says where it is.)
//
// `node test/amx.js fuzz [SEED] [N] [NAME...]` compares with Bochs itself;
// `node test/amx.js record` writes the file again.
import { createHash } from "node:crypto";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { AT, CODE, DATA, END, TILED, bochs } from "./bochs/index.js";
import { Exit, PAGE, createX86 } from "../dist/index.js";
import { random } from "./native.js";

export { AT, END, TILED };
const FILE = new URL("amx.json", import.meta.url);
/** What an XSAVE area is long, and where TILECFG and the tiles are in it. */
const AREA = 11008;
const TILES = 2752;
export const WAYS = [
  ["interpreted", {}],
  ["to JavaScript", { threshold: 0 }],
  ["to WebAssembly", { threshold: 0, backend: "webassembly" }],
];

const viewOf = (t) => new DataView(t.buffer, t.byteOffset, t.byteLength);
/** The page it failed at, as `address` can say it: that's a number, which has 53 bits. */
const pageOf = (v) => BigInt(Number(v.getBigUint64(AT.address, true))) >> 12n;
const hex = (bytes) => Buffer.from(bytes).toString("hex");

// ---------------------------------------------------- cases

/** VEX's bytes before the ModRM byte: mostly those of map 2, of 16 bytes. */
const vex = (prefix, opcode, other = 0, bits = 0, map = 2) => [
  0xc4,
  (0xe0 | map) ^ (bits & 0xe0),
  ((15 - other) << 3) | (bits & 0x84) | prefix,
  opcode,
];
/** rbx, or r11, and what's added; an address by way of a third, too. */
const memory = (r, reg, sib) => {
  const disp = (r.below(9) - 4) & 255;
  return sib
    ? [
        0x44 | (reg << 3),
        (r.below(3) << 6) | (r.pick([1, 1, 1, 1, 4]) << 3) | 3,
        disp,
      ]
    : [0x43 | (reg << 3), disp];
};
const PRODUCTS = {
  tdpbuud: [0, 0x5e],
  tdpbusd: [1, 0x5e],
  tdpbsud: [2, 0x5e],
  tdpbssd: [3, 0x5e],
  tdpbf16ps: [2, 0x5c],
  tdpfp16ps: [3, 0x5c],
  tcmmrlfp16ps: [0, 0x6c],
  tcmmimfp16ps: [1, 0x6c],
  tdpbf8ps: [0, 0xfd, 5],
  tdphf8ps: [1, 0xfd, 5],
  tdpbhf8ps: [3, 0xfd, 5],
  tdphbf8ps: [2, 0xfd, 5],
};
const bytesOf = {
  ldtilecfg: (r) => [...vex(0, 0x49), ...memory(r, 0, false)],
  sttilecfg: (r) => [...vex(1, 0x49), ...memory(r, 0, false)],
  tileloadd: (r) => [...vex(3, 0x4b), ...memory(r, r.below(8), true)],
  tileloaddt1: (r) => [...vex(1, 0x4b), ...memory(r, r.below(8), true)],
  tilestored: (r) => [...vex(2, 0x4b), ...memory(r, r.below(8), true)],
  tilezero: (r) => [...vex(3, 0x49), 0xc0 | (r.below(8) << 3)],
  tilerelease: () => [...vex(0, 0x49), 0xc0],
  /** What's mostly none of them. */
  others: (r) => [
    ...vex(
      r.below(4),
      r.pick([0x49, 0x4b, 0x5c, 0x5e, 0x6c]),
      r.below(3) ? 0 : r.below(16),
      r.below(4) ? r.pick([0, 0, 0x80, 0x40, 0x20, 4]) : r.below(256),
    ),
    r.below(256),
    r.pick([0x0b, 0x1c, 0x23, 0x63]),
    // (An int3 where it's shorter.)
    ...[0xcc, 0xcc, 0xcc, 0xcc],
  ],
};
for (const [name, [prefix, opcode, map]] of Object.entries(PRODUCTS))
  bytesOf[name] = (r, [d, a, b]) => [
    ...vex(prefix, opcode, b, 0, map),
    0xc0 | (d << 3) | a,
  ];
// (What's added since goes at the end: a name's place is part of its seed.)
bytesOf.tileloaddrs = (r) => [...vex(3, 0x4a), ...memory(r, r.below(8), true)];
bytesOf.tileloaddrst1 = (r) => [
  ...vex(1, 0x4a),
  ...memory(r, r.below(8), true),
];
/** Those that give a vector register a row, by a register and by an immediate: map, prefix, opcode. */
const ROWS = {
  tilemovrow: [1, 0x4a, 1, 0x07],
  tcvtrowd2ps: [2, 0x4a, 2, 0x07],
  tcvtrowps2phh: [0, 0x6d, 0, 0x07],
  tcvtrowps2phl: [1, 0x6d, 3, 0x77],
  tcvtrowps2bf16h: [3, 0x6d, 3, 0x07],
  tcvtrowps2bf16l: [2, 0x6d, 2, 0x77],
};
const row = (r, map, prefix, opcode, other, rest) => [
  0x62,
  0x60 | (r.below(2) << 7) | (r.below(2) << 4) | map,
  ((~other & 15) << 3) | 4 | prefix,
  0x48,
  opcode,
  0xc0 | r.below(64),
  ...rest,
];
for (const [name, [p, c, q, d]] of Object.entries(ROWS))
  bytesOf[name] = (r) =>
    r.below(2)
      ? row(r, 2, p, c, r.below(16), [])
      : row(r, 3, q, d, 0, [r.below(256)]);
/** Those that aren't quite. */
bytesOf.otherRows = (r) => {
  const b = bytesOf[r.pick(Object.keys(ROWS))](r);
  const n = 1 + r.below(3);
  // (Not APX's bits, nor what says that it's another map or longer vectors.)
  b[n] ^=
    1 <<
    r.pick(
      [
        [5, 6],
        [2, 3, 7, 0],
        [0, 4, 5, 6, 7],
      ][n - 1],
    );
  return [...b, 0xcc];
};
export const NAMES = Object.keys(bytesOf);

/** Three tiles, mostly others, and a configuration that mostly has them as they have to be. */
function configured(r) {
  const c = new Uint8Array(64);
  c[0] = r.below(30) ? 1 : r.below(3);
  c[1] = r.below(6) ? 0 : r.below(5);
  const rows = () => (r.below(4) ? 1 + r.below(16) : 16);
  const set = (t, n, length) => {
    c[48 + t] = n;
    c[16 + 2 * t] = length;
  };
  for (let t = 0; t < 8; t++)
    if (r.below(8)) set(t, rows(), 4 * rows() - (r.below(20) ? 0 : 1));
  const [d, a] = [r.below(8), r.below(8)];
  const which = r.below(25)
    ? [d, (d + 1 + r.below(3)) & 7, (d + 4 + r.below(4)) & 7]
    : [d, a, r.below(8)];
  const [m, k, n] = [rows(), rows(), rows()];
  if (r.below(20)) {
    set(which[0], m, 4 * n);
    set(which[1], m, 4 * k);
    set(which[2], k, 4 * n);
  }
  return { c, which };
}
/** Halves of floats: of all kinds, or such as programs have. */
const SPECIAL = {
  tdpbf16ps: [
    0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0x7f81, 0xffa3, 1, 0x807f, 0x80,
  ],
  others: [0, 0x8000, 0x7c00, 0xfc00, 0x7e01, 0x7c01, 0xfd23, 1, 0x83ff, 0x400],
};
function halves(r, name, view, at, n, how) {
  const brain = name === "tdpbf16ps";
  for (let k = 0; k < n; k += 2) {
    let h = r.u32() & 0xffff;
    if (how === "plain")
      h = brain
        ? (h & 0x807f) | ((117 + r.below(20)) << 7)
        : (h & 0x83ff) | ((8 + r.below(14)) << 10);
    // (Whose products are about as small as floats are.)
    else if (how === "small")
      h = brain
        ? (h & 0x807f) | ((58 + r.below(12)) << 7)
        : (h & 0x83ff) | (r.below(3) << 10);
    else if (r.below(12) === 0)
      h = r.pick(brain ? SPECIAL.tdpbf16ps : SPECIAL.others);
    view.setUint16(at + k, h, true);
  }
}

/** A case: state, and code of `name`'s; with `all` bytes there are. */
function make(r, name, all) {
  const t = new Uint8Array(TILED);
  const v = viewOf(t);
  for (let n = 0; n < 16; n++) v.setBigUint64(8 * n, r.u64(), true);
  // (The memory is what's before the end of what there is.)
  const middle = r.below(2);
  const from = middle ? DATA + PAGE - 512 : END - 1024;
  v.setUint16(AT.middle, middle, true);
  v.setBigUint64(
    8 * 3,
    BigInt(from + 8 + r.below(r.below(3) ? 60 : 900)),
    true,
  );
  // (REX's B has it r11: which mustn't be where only Bochs has memory.)
  v.setBigUint64(8 * 11, BigInt(from + 64), true);
  v.setBigInt64(8 * 1, BigInt(r.pick([64, 32, 16, 64, 4, 0, 60, -8])), true);
  v.setUint32(AT.rflags, 0x202 | (r.u32() & 0x8d5), true);
  v.setUint32(AT.mxcsr, 0x1f80, true);
  for (let at = AT.memory; at < TILED; at += 4) v.setUint32(at, r.u32(), true);
  const { c, which } = configured(r);
  t.set(c, AT.tiles);
  const tile = (n) => AT.tiles + 64 + 1024 * n;
  if (name in PRODUCTS) {
    const floats = PRODUCTS[name][1] < 0x80 && PRODUCTS[name][1] !== 0x5e;
    if (PRODUCTS[name][1] === 0xfd) {
      // What's no number is too much for most: a sum is of many.
      const often = r.pick([0, 0, 0, 2, 20]);
      const wide = [/^tdpb/.test(name), /^tdp(b|hb)f8/.test(name)];
      which.slice(1).forEach((n, side) => {
        for (let k = 0; k < 1024; k++) {
          const at = tile(n) + k;
          const none = wide[side] ? 0x7c : 0x7f;
          if (r.below(1000) < often)
            t[at] = r.pick([0, 0x80, none, 0x7f, none | 0x80]);
          else if (r.below(8) === 0) t[at] &= 0x80;
          else if ((t[at] & none) === none) t[at] ^= 0x44;
        }
      });
      for (let k = 0; k < 1024; k += 4)
        v.setUint32(
          tile(which[0]) + k,
          (r.u32() & 0x807fffff) |
            ((r.below(20) ? 120 + r.below(40) : r.below(256)) << 23),
          true,
        );
    }
    const how = r.pick(["plain", "plain", "small", "any"]);
    // (Bochs has no sign of bytes that have one: those are only as much as
    // both say. The others are for amx.test.js.)
    const signed = { tdpbssd: [1, 2], tdpbsud: [1], tdpbusd: [2] }[name] ?? [];
    if (!all)
      for (const n of signed)
        for (let k = 0; k < 1024; k++) t[tile(which[n]) + k] &= 127;
    if (floats)
      for (const n of which.slice(1)) halves(r, name, v, tile(n), 1024, how);
    if (floats)
      for (let k = 0; k < 1024; k += 4)
        v.setUint32(
          tile(which[0]) + k,
          how === "any" && r.below(3) === 0
            ? r.u32()
            : (r.u32() & 0x807fffff) |
                (how === "small"
                  ? r.below(4) << 23
                  : (120 + r.below(20)) << 23),
          true,
        );
  }
  if (name === "ldtilecfg" || name === "others") {
    // (At an address that's known: rbx and nothing.)
    const { c } = configured(r);
    if (r.below(4) === 0) c[r.below(64)] = r.pick([1, 2, 17, 65, 255]);
    v.setBigUint64(8 * 3, BigInt(from + (name === "others" ? 0 : 4)), true);
    t.set(c, AT.memory + 4);
  }
  if (/^tcvtrowps/.test(name))
    for (let k = 0; k < 8192; k += 4) {
      const e = r.pick([113, 100, 128, 143, 112, 0, 1, 254, 255, 105]);
      const f = r.pick([
        r.u32(),
        r.u32() & 0x7ff000,
        r.u32() | 0xfff,
        0,
        0x8000,
      ]);
      v.setUint32(
        AT.tiles + 64 + k,
        (r.u32() & 0x80000000) |
          (((e - r.below(2)) & 255) << 23) |
          (f & 0x7fffff),
        true,
      );
    }
  let bytes = bytesOf[name](r, which);
  if (name === "ldtilecfg") bytes = [...bytes.slice(0, -1), 0];
  t.set(bytes, AT.code);
  v.setUint16(AT.length, bytes.length, true);
  return { t, bytes };
}
export function casesOf(name, seed, n, all = false) {
  const r = random(seed * 64 + NAMES.indexOf(name));
  return Array.from({ length: n }, () => make(r, name, all));
}

// ---------------------------------------------------- here, and there

/** Where vector registers' parts are in an XSAVE area, and in a case; and how long. */
const VECTORS = Array.from({ length: 32 }, (_, n) => {
  const at = AT.zmm + 64 * n;
  if (n >= 16) return [[1664 + 64 * (n - 16), at, 64]];
  return [
    [160 + 16 * n, at, 16],
    [576 + 16 * n, at + 16, 16],
    [1152 + 32 * n, at + 32, 32],
  ];
}).flat();
const machines = new Map();
/** A CPU with memory for cases. */
function machine(options) {
  const key = JSON.stringify(options);
  if (machines.has(key)) return machines.get(key);
  const memory = new WebAssembly.Memory({ initial: 1 });
  const cpu = createX86({
    memory,
    translate: (page, access) => {
      if (page === CODE / PAGE) return PAGE;
      const n = page - DATA / PAGE;
      return n >= 0 && n < 2 && access !== 4 ? [6, 4][n] * PAGE : -1;
    },
    ...options,
  });
  const one = { cpu, u8: new Uint8Array(memory.buffer) };
  machines.set(key, one);
  return one;
}
/** What cases become here; with r16-r31 instead of the first 16 if `raised`. */
export function here(cases, options = {}, raised = false) {
  const { cpu, u8 } = machine(options);
  const general = raised ? cpu.extended : cpu.registers;
  const area = new Uint8Array(AREA);
  return cases.map((before) => {
    const t = new Uint8Array(before);
    const v = viewOf(t);
    u8.fill(0xcc, PAGE, 2 * PAGE);
    u8.set(t.subarray(AT.code, AT.code + v.getUint16(AT.length, true)), PAGE);
    cpu.wrote(PAGE);
    u8.fill(0, 4 * PAGE, 7 * PAGE);
    const halves = v.getUint16(AT.middle, true)
      ? [7 * PAGE - 512, 4 * PAGE]
      : [5 * PAGE - 1024, 5 * PAGE - 512];
    halves.forEach((to, n) =>
      u8.set(t.subarray(AT.memory + 512 * n, AT.memory + 512 * (n + 1)), to),
    );
    area.fill(0);
    area.set([0x7f, 3]);
    area.set([0x80, 0x1f], 24);
    area.set(t.subarray(AT.tiles, AT.tiles + 8256), TILES);
    for (const [to, from, size] of VECTORS)
      area.set(t.subarray(from, from + size), to);
    cpu.restoreFp(area);
    if (raised) cpu.registers.fill(0x5a5a5a5a, 0, 32);
    for (let i = 0; i < 32; i++) general[i] = v.getInt32(4 * i, true);
    cpu.pc = CODE;
    cpu.flags = v.getUint32(AT.rflags, true);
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
    t.set(area.subarray(TILES, TILES + 8256), AT.tiles);
    for (const [from, to, size] of VECTORS)
      t.set(area.subarray(from, from + size), to);
    halves.forEach((from, n) =>
      t.set(u8.subarray(from, from + 512), AT.memory + 512 * n),
    );
    return t;
  });
}
/** On Bochs' CPU; null if there's none. */
export function there(cases) {
  const all = Buffer.concat(cases);
  const out = bochs(
    all,
    "sapphire_rapids",
    "amx_fp16 amx_complex amx_fp8 amx_movrs amx_avx512 avx10_1 avx10_2 avx10_v1_aux",
  );
  if (out === null) return null;
  return cases.map((before, n) => {
    const t = out.subarray(n * TILED, (n + 1) * TILED);
    const v = viewOf(t);
    // (It takes a byte after products of eighths for theirs. They've none:
    // `tdpbf8ps tmm1, tmm2, tmm3` is c4 e5 60 fd ca to GNU's assembler.)
    const eighths =
      before[AT.code + 1] === 0xe5 && v.getUint32(AT.vector, true) === 3;
    if (eighths)
      v.setBigUint64(AT.rip, v.getBigUint64(AT.rip, true) - 1n, true);
    return t;
  });
}

/** What of a case differs, in words. */
export function difference(mine, real) {
  const [a, b] = [viewOf(mine), viewOf(real)];
  const out = [];
  const say = (what, x, y) => out.push(`${what}: ${x} here, ${y} there`);
  const vectors = [a, b].map((v) => v.getUint32(AT.vector, true));
  if (vectors[0] !== vectors[1]) say("vector", ...vectors);
  for (let n = 0; n < 17; n++) {
    const [x, y] = [a, b].map((v) => v.getBigUint64(8 * n, true).toString(16));
    if (x !== y) say(n < 16 ? `r${n}` : "rip", x, y);
  }
  if (vectors[0] === 14 && vectors[1] === 14) {
    const [x, y] = [a, b].map((v) => pageOf(v));
    if (x !== y) say("page", x.toString(16), y.toString(16));
  }
  const parts = [
    ["tilecfg", AT.tiles, 64, 64],
    ["memory", AT.memory, 1024, 64],
    ...Array.from({ length: 32 }, (_, n) => [
      `zmm${n}`,
      AT.zmm + 64 * n,
      64,
      64,
    ]),
    ...Array.from({ length: 8 }, (_, n) => [
      `tmm${n}`,
      AT.tiles + 64 + 1024 * n,
      1024,
      4,
    ]),
  ];
  for (const [name, from, length, by] of parts)
    for (let at = 0; at < length; at += by) {
      const [x, y] = [mine, real].map((t) =>
        hex(t.subarray(from + at, from + at + by)),
      );
      if (x === y) continue;
      say(
        length === 64 ? name : `${name}[${at >> 6}][${(at & 63) >> 2}]`,
        x,
        y,
      );
      break;
    }
  return out;
}

// ---------------------------------------------------- what's kept

const [SEED, EACH] = [100, 40];
/** What of a case counts, in three bytes: of a fault only the page. */
export function digest(t) {
  const v = viewOf(t);
  const vector = v.getUint32(AT.vector, true);
  const page = vector === 14 ? pageOf(v) : 0n;
  return createHash("sha1")
    .update(`${vector} ${page}`)
    .update(t.subarray(0, 136))
    .update(t.subarray(AT.zmm, AT.tiles + 8256))
    .digest()
    .subarray(0, 3);
}
/** The cases there are, by name, and what Bochs made of each. */
export function load() {
  const results = JSON.parse(fs.readFileSync(FILE));
  return NAMES.map((name) => ({
    name,
    cases: casesOf(name, SEED, EACH),
    results: Buffer.from(results[name], "base64"),
  }));
}
function record() {
  const groups = NAMES.map((name) => casesOf(name, SEED, EACH));
  const real = there(groups.flat().map((c) => c.t));
  if (real === null) throw new Error("there's no Bochs here that has AMX");
  const results = NAMES.map((name, g) => [
    name,
    Buffer.concat(
      real.slice(g * EACH, (g + 1) * EACH).map((t) => digest(t)),
    ).toString("base64"),
  ]);
  fs.writeFileSync(
    FILE,
    JSON.stringify(Object.fromEntries(results), null, 1) + "\n",
  );
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  if (process.argv[2] === "record") record();
  else fuzz();
}

function fuzz() {
  const [, , , seed = 1, n = 60, ...only] = process.argv;
  const names = only.length ? only : NAMES;
  const groups = names.map((name) => casesOf(name, Number(seed), Number(n)));
  const cases = groups.flat().map((c) => c.t);
  const real = there(cases);
  if (real === null) throw new Error("there's no Bochs here that has AMX");
  for (const [how, options] of WAYS) {
    const mine = here(cases, options);
    names.forEach((name, g) => {
      let bad = 0;
      let well = 0;
      const said = [];
      groups[g].forEach(({ bytes }, k) => {
        const at = g * n + k;
        if (viewOf(real[at]).getUint32(AT.vector, true) === 3) well++;
        // (An address that isn't canonical is one that can't be reached here,
        // whatever goes there; a CPU has #GP for it.)
        const [x, y] = [mine[at], real[at]].map((t) =>
          viewOf(t).getUint32(AT.vector, true),
        );
        if (x === 14 && y === 13) return;
        const d = difference(mine[at], real[at]);
        if (d.length === 0) return;
        if (bad++ < 3)
          said.push(`   ${hex(bytes)}: ${d.slice(0, 3).join("; ")}`);
      });
      if (how === "interpreted" || bad)
        console.log(
          `${how}: ${name}: ${bad} of ${n} differ (${well} went well)`,
        );
      for (const s of said) console.log(s.slice(0, 260));
    });
  }
}
