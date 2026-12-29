// Loops that go through memory: compiled code looks up only now and then where
// that is, so what matters is what's at the ends of pages, and what isn't there.
import assert from "node:assert/strict";
import { test } from "node:test";
import { createX86, Exit, PAGE } from "../dist/index.js";

const CODE = 0x400;
const DATA = 0x500;
const PAGES = 6;
const word = (v) => [0, 8, 16, 24].map((n) => (v >>> n) & 255);

function randomOf(seed) {
  let s = seed;
  return (n) => {
    s = (Math.imul(s, 1103515245) + 12345) >>> 0;
    return (s >>> 8) % n;
  };
}

/** Runs it; pages of data are in no order, and `missing` only comes once it's asked for (or never). */
function run(code, registers, { missing = -1, comes = false, ...options }) {
  const memory = new WebAssembly.Memory({ initial: 4 });
  const u8 = new Uint8Array(memory.buffer);
  const where = new Map([[CODE, PAGE]]);
  for (let i = 0; i < PAGES; i++)
    where.set(DATA + i, (2 + ((i * 5) % PAGES)) * PAGE);
  const away = where.get(DATA + missing);
  where.delete(DATA + missing);
  for (let i = 2 * PAGE; i < (2 + PAGES) * PAGE; i++)
    u8[i] = Math.imul(i, 40503) >>> 7;
  u8.set(code, PAGE);
  const cpu = createX86({
    memory,
    translate: (page) => where.get(page) ?? -1,
    ...options,
  });
  registers.forEach((v, r) => (cpu.registers[2 * r] = v));
  cpu.pc = CODE * PAGE;
  const stops = [];
  for (;;) {
    const why = cpu.run(() => false);
    stops.push([why, cpu.pc, why === Exit.Fault ? cpu.address : 0]);
    if (why !== Exit.Fault || !comes || where.has(DATA + missing)) break;
    where.set(DATA + missing, away);
    cpu.flush(DATA + missing);
  }
  const fp = new Uint8Array(512);
  cpu.saveFp(fp);
  return {
    stops,
    registers: [...cpu.registers],
    // (Compiled code doesn't keep those that are written over.)
    flags: stops.at(-1)[0] === Exit.Call ? cpu.flags : 0,
    fp: [...fp],
    memory: Buffer.from(u8.slice(2 * PAGE)).toString("base64"),
  };
}

/** A loop of a few accesses by way of rsi, rdi and rbx + rax, which go on by a little; rcx counts. */
function loopOf(random) {
  const body = [];
  const step = [1, 4, 8, 16, 24, 64, 200][random(7)];
  const steps = { rsi: 0, rdi: 0, rax: 0 };
  /** `add` by an immediate of 32 bits. */
  const add = (r) => {
    const by = [step, step, -step, 0][random(4)];
    steps[r] += by;
    const n = { rsi: 0xc6, rdi: 0xc7 }[r];
    return n === undefined
      ? [0x48, 0x05, ...word(by)]
      : [0x48, 0x81, n, ...word(by)];
  };
  // (rm and what follows it: of [rsi + d], [rdi + d], [rbx + rax + d].)
  const at = (reg) => {
    const d = word(random(96) - 48);
    return [
      [0x86 | (reg << 3), ...d],
      [0x87 | (reg << 3), ...d],
      [0x84 | (reg << 3), 0x03, ...d],
    ][random(3)];
  };
  const aligned = (reg) => {
    const d = word(16 * random(4));
    return [
      [0x86 | (reg << 3), ...d],
      [0x87 | (reg << 3), ...d],
    ][random(2)];
  };
  for (let n = 2 + random(4); n > 0; n--) {
    switch (random(9)) {
      case 0:
        body.push([0x48, 0x03, ...at(2)]); // add rdx, [m]
        break;
      case 1:
        body.push([0x48, 0x89, ...at(2)]); // mov [m], rdx
        break;
      case 2:
        body.push([0x88, ...at(2)]); // mov [m], dl
        break;
      case 3:
        body.push([0x01, ...at(2)]); // add [m], edx
        break;
      case 4:
        body.push([0x0f, 0x10, ...at(1)]); // movups xmm1, [m]
        break;
      case 5:
        body.push([0x0f, 0x11, ...at(1)]); // movups [m], xmm1
        break;
      case 6:
        body.push([0x66, 0x0f, 0xef, ...aligned(1)]); // pxor xmm1, [m]
        break;
      case 7: {
        // test dl, 1; jz over it; add rdx, [m]
        const some = [0x48, 0x03, ...at(2)];
        body.push([0xf6, 0xc2, 1, 0x74, some.length, ...some]);
        break;
      }
      case 8:
        body.push(add(["rsi", "rdi", "rax"][random(3)]));
    }
  }
  for (const r of ["rsi", "rdi", "rax"]) if (random(3)) body.push(add(r));
  body.push([0xff, 0xc9]); // dec ecx
  const all = body.flat();
  return [...all, 0x0f, 0x85, ...word(-(all.length + 6)), 0x0f, 0x05];
}

for (const [what, options] of [
  ["all there", () => ({})],
  ["with a page that isn't", (random) => ({ missing: random(PAGES) })],
  [
    "with a page that comes later",
    (random) => ({ missing: random(PAGES), comes: true }),
  ],
])
  test(`loops through memory, ${what}`, () => {
    for (let seed = 1; seed <= 400; seed++) {
      const random = randomOf(seed * 7919);
      const code = loopOf(random);
      const near = () =>
        (DATA + random(PAGES)) * PAGE +
        16 * random(256) +
        [0, 0, 0, 3][random(4)];
      const registers = [
        0,
        1 + random(700),
        12345,
        near(),
        0,
        0,
        near(),
        near(),
      ];
      const o = options(random);
      const expected = run(code, registers, { ...o, threshold: Infinity });
      for (const threshold of [0, 20])
        assert.deepEqual(
          run(code, registers, { ...o, threshold, backend: "webassembly" }),
          expected,
          `seed ${seed}, threshold ${threshold}`,
        );
    }
  });
