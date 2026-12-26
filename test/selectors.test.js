// The segment registers can be read, and are what the host says.
import assert from "node:assert/strict";
import { test } from "node:test";
import { createX86, Exit, PAGE } from "../dist/index.js";
import { room } from "./native.js";

/** Runs code, and a syscall after it, from 0x400000. */
function run(code, options) {
  const memory = room(4 * PAGE, options.backend);
  const cpu = createX86({
    memory,
    translate: (page) => (page === 0x400 ? PAGE : -1),
    ...options,
  });
  new Uint8Array(memory.buffer ?? memory).set([...code, 0x0f, 0x05], PAGE);
  cpu.registers.fill(-1, 0, 32);
  cpu.pc = 0x400000;
  return { why: cpu.run(() => false), cpu };
}

for (const [how, options] of [
  ["interpreted", { threshold: Infinity }],
  ["compiled", { threshold: 0 }],
  ["to WebAssembly", { threshold: 0, backend: "webassembly" }],
]) {
  test(`selectors that were given, ${how}`, () => {
    const selectors = { es: 0x2b, ds: 0x2b, fs: 0x53, gs: 0x2b };
    for (const [reg, value] of [0x2b, 0x33, 0x2b, 0x2b, 0x53, 0x2b].entries()) {
      // mov eax, reg; mov cx, reg; mov rdx, reg
      const to = (rm) => 0xc0 | (reg << 3) | rm;
      const code = [0x8c, to(0), 0x66, 0x8c, to(1), 0x48, 0x8c, to(2)];
      const { why, cpu } = run(code, { ...options, selectors });
      assert.equal(why, Exit.Call);
      assert.deepEqual(
        [...cpu.registers.slice(0, 6)],
        [value, 0, (0xffff0000 | value) >> 0, -1, value, 0],
      );
    }
  });
  test(`segment registers that aren't there, ${how}`, () => {
    for (const reg of [6, 7]) {
      const { why, cpu } = run([0x8c, 0xc0 | (reg << 3)], options);
      assert.equal(why, Exit.Exception);
      assert.equal(cpu.code, 6);
    }
  });
}
