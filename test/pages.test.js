// Pages that aren't there until they're asked for: `run` stops with a Fault,
// and goes on as if nothing had been, once `translate` says where they are.
import assert from "node:assert/strict";
import { test } from "node:test";
import { createX86, Exit, PAGE } from "../dist/index.js";
import { room } from "./native.js";

const CODE = 0x400;
const DATA = 0x500;
/** Runs code that begins so far before a page's end; every page comes when it's asked for. */
function run(code, before, { threshold, backend }) {
  const memory = room(16 * PAGE, backend);
  const u8 = new Uint8Array(memory.buffer ?? memory);
  const where = new Map([
    [CODE, 1 * PAGE],
    [CODE + 1, 2 * PAGE],
    [DATA, 3 * PAGE],
    [DATA + 1, 5 * PAGE],
  ]);
  const here = new Set();
  const cpu = createX86({
    memory,
    threshold,
    backend,
    translate: (page) => (here.has(page) ? where.get(page) : -1),
  });
  u8.set(code, 2 * PAGE - before);
  // (The data's second page isn't next to its first.)
  for (let n = 0; n < PAGE; n++) {
    u8[3 * PAGE + n] = n % 251;
    u8[5 * PAGE + n] = (PAGE + n) % 251;
  }
  cpu.pc = (CODE + 1) * PAGE - before;
  const asked = [];
  for (;;) {
    const why = cpu.run(() => false);
    if (why !== Exit.Fault) return { why, cpu, asked, u8 };
    const page = Math.floor(cpu.address / PAGE);
    assert.ok(where.has(page) && !here.has(page), `page ${page.toString(16)}`);
    asked.push(page);
    here.add(page);
  }
}

for (const [how, options] of [
  ["interpreted", { threshold: Infinity }],
  ["compiled", { threshold: 0 }],
  ["to WebAssembly", { threshold: 0, backend: "webassembly" }],
]) {
  test(`mov with an address of 64 bits, ${how}`, () => {
    // Where Windows' drivers have the time, and one that isn't negative.
    for (const address of [0xfffff78000000014n, 0x0000123456789ff0n]) {
      const { threshold, backend } = options;
      const memory = room(16 * PAGE, backend);
      const u8 = new Uint8Array(memory.buffer ?? memory);
      const cpu = createX86({
        memory,
        threshold,
        backend,
        translate: (page) =>
          page === CODE
            ? PAGE
            : page === Number(address >> 12n)
              ? 2 * PAGE
              : -1,
      });
      const at = 2 * PAGE + Number(address & 0xfffn);
      const bytes = Array.from({ length: 8 }, (_, n) =>
        Number((address >> BigInt(8 * n)) & 255n),
      );
      const go = (...code) => {
        u8.set([...code, 0x0f, 0x05], PAGE);
        cpu.wrote(PAGE);
        cpu.pc = CODE * PAGE;
        assert.equal(cpu.run(() => false), Exit.Call);
        return [cpu.registers[0] >>> 0, cpu.registers[1] >>> 0];
      };
      const fill = () => u8.set([1, 2, 3, 0x84, 5, 6, 7, 0x88], at);
      fill();
      assert.deepEqual(go(0x48, 0xa1, ...bytes), [0x84030201, 0x88070605]);
      assert.deepEqual(go(0xa0, ...bytes), [0x84030201, 0x88070605]);
      assert.deepEqual(go(0xa1, ...bytes), [0x84030201, 0]);
      assert.deepEqual(go(0x66, 0xa1, ...bytes), [0x84030201, 0]);
      const stored = [
        [[0x48, 0xa3], [9, 10, 11, 12, 13, 14, 15, 16]],
        [[0xa3], [9, 10, 11, 12, 5, 6, 7, 0x88]],
        [[0x66, 0xa3], [9, 10, 3, 0x84, 5, 6, 7, 0x88]],
        [[0xa2], [9, 2, 3, 0x84, 5, 6, 7, 0x88]],
      ];
      for (const [code, expected] of stored) {
        fill();
        [cpu.registers[0], cpu.registers[1]] = [0x0c0b0a09, 0x100f0e0d];
        go(...code, ...bytes);
        assert.deepEqual([...u8.subarray(at, at + 8)], expected);
      }
    }
  });
  test(`an instruction on two pages, ${how}`, () => {
    // inc rax, three times; syscall
    const inc = [0x48, 0xff, 0xc0];
    const code = [...inc, ...inc, ...inc, 0x0f, 0x05];
    for (let before = 1; before <= code.length; before++) {
      const { why, cpu, asked } = run(code, before, options);
      assert.equal(why, Exit.Call);
      assert.equal(cpu.registers[0], 3, `${before} bytes before the end`);
      assert.deepEqual(asked, before < code.length ? [CODE, CODE + 1] : [CODE]);
    }
  });
  test(`data on two pages, ${how}`, () => {
    // mov esi, DATA's end less 4; add rax, [rsi]; mov [rsi], rax; syscall
    const at = (DATA + 1) * PAGE - 4;
    const imm = [0, 8, 16, 24].map((n) => (at >>> n) & 255);
    const code = [0xbe, ...imm, 0x48, 0x03, 0x06, 0x48, 0x89, 0x06, 0x0f, 0x05];
    const { why, cpu, asked } = run(code, 64, options);
    const bytes = Array.from({ length: 8 }, (_, n) => (PAGE - 4 + n) % 251);
    const word = (b) => b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24);
    assert.equal(why, Exit.Call);
    assert.equal(cpu.registers[0], word(bytes));
    assert.equal(cpu.registers[1], word(bytes.slice(4)));
    assert.deepEqual(asked, [CODE, DATA, DATA + 1]);
  });
  test(`a string instruction goes on where it was, ${how}`, () => {
    // mov esi, DATA + 2000; mov edi, DATA + 4000; mov ecx, 1000; rep movsb; syscall
    const imm = (v) => [0, 8, 16, 24].map((n) => (v >>> n) & 255);
    const code = [
      ...[0xbe, ...imm(DATA * PAGE + 2000)],
      ...[0xbf, ...imm(DATA * PAGE + 4000)],
      ...[0xb9, ...imm(1000)],
      ...[0xf3, 0xa4, 0x0f, 0x05],
    ];
    const { why, cpu, u8 } = run(code, 64, options);
    assert.equal(why, Exit.Call);
    assert.equal(cpu.registers[2], 0);
    for (let n = 0; n < 1000; n++) {
      const to = 4000 + n;
      const got = u8[to < PAGE ? 3 * PAGE + to : 5 * PAGE + to - PAGE];
      assert.equal(got, (2000 + n) % 251, `byte ${n}`);
    }
  });
}
