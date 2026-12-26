// What's WebAssembly's alone: which memory it takes, and where in it.
import assert from "node:assert/strict";
import { test } from "node:test";
import { createX86, Exit, PAGE } from "../dist/index.js";

const CODE = 0x400;
const DATA = 0x500;
const HERE = DATA * PAGE;
const word = (v) => [0, 8, 16, 24].map((n) => (v >>> n) & 255);

/** A CPU whose program has a page of code and two of data, from `offset` on. */
function cpuOf(memory, code, { offset = 0, ...options } = {}) {
  const u8 = new Uint8Array(memory.buffer, offset, 8 * PAGE);
  const where = new Map([
    [CODE, 1 * PAGE],
    [DATA, 3 * PAGE],
    [DATA + 1, 5 * PAGE],
  ]);
  u8.set(code, PAGE);
  const cpu = createX86({
    memory,
    byteOffset: offset,
    byteLength: 8 * PAGE,
    translate: (page) => where.get(page) ?? -1,
    threshold: 0,
    backend: "webassembly",
    ...options,
  });
  cpu.pc = CODE * PAGE;
  return { cpu, u8 };
}
// mov ecx, 1000; mov ebx, HERE; xor eax, eax
// again: add rax, rcx; mov [rbx + 8], rax; mov rdx, [rbx + 8]; movups [rbx + 4090], xmm0
// dec ecx; jnz again; syscall
const LOOP = [
  ...[0xb9, ...word(1000), 0xbb, ...word(HERE), 0x31, 0xc0],
  ...[0x48, 0x01, 0xc8, 0x48, 0x89, 0x43, 0x08, 0x48, 0x8b, 0x53, 0x08],
  ...[0x0f, 0x11, 0x83, ...word(4090)],
  ...[0xff, 0xc9, 0x75, 0xea, 0x0f, 0x05],
];
const SUM = 500500;

for (const [what, limits, offset] of [
  ["a memory", { initial: 1 }, 0],
  ["a part of one", { initial: 4 }, 3 * PAGE],
  ["a shared one", { initial: 4, maximum: 4, shared: true }, 65536],
])
  test(`${what} is run in`, () => {
    const memory = new WebAssembly.Memory(limits);
    const { cpu, u8 } = cpuOf(memory, LOOP, { offset });
    assert.equal(
      cpu.run(() => false),
      Exit.Call,
    );
    assert.equal(cpu.registers[0], SUM);
    assert.equal(cpu.registers[4], SUM);
    assert.equal(
      new DataView(u8.buffer, offset).getInt32(3 * PAGE + 8, true),
      SUM,
    );
    // (Nothing's written but what the program writes.)
    const all = new Uint8Array(memory.buffer);
    all.fill(0, offset + PAGE, offset + PAGE + LOOP.length);
    all.fill(0, offset + 3 * PAGE + 8, offset + 3 * PAGE + 16);
    assert.ok(all.every((b) => b === 0));
  });

test("JavaScript does with a WebAssembly.Memory, too", () => {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const { cpu } = cpuOf(memory, LOOP, { backend: "javascript" });
  assert.equal(
    cpu.run(() => false),
    Exit.Call,
  );
  assert.equal(cpu.registers[0], SUM);
});

test("a buffer alone isn't enough for WebAssembly", () => {
  const options = { translate: () => -1, backend: "webassembly" };
  assert.throws(
    () => createX86({ memory: new ArrayBuffer(PAGE), ...options }),
    TypeError,
  );
});

for (const [how, store] of [
  // mov [it + 1], cl
  ["by a store", [0x88, 0x0c, 0x25]],
  // xchg [it + 1], cl
  ["by an exchange", [0x86, 0x0c, 0x25]],
])
  test(`code that's written over ${how} is what's run then`, () => {
    // it: mov eax, 1; ret
    const it = CODE * PAGE + 0x100;
    // mov edx, 100; again: mov ecx, edx; (store); call it; add ebx, eax
    // dec edx; jnz again; syscall
    const code = [0xba, ...word(100), 0x89, 0xd1, ...store, ...word(it + 1)];
    code.push(0xe8, ...word(it - (CODE * PAGE + code.length + 5)));
    code.push(0x01, 0xc3, 0xff, 0xca);
    code.push(0x75, (5 - (code.length + 2)) & 255, 0x0f, 0x05);
    const memory = new WebAssembly.Memory({ initial: 1 });
    const { cpu, u8 } = cpuOf(memory, code);
    u8.set([0xb8, 1, 0, 0, 0, 0xc3], PAGE + 0x100);
    cpu.registers[8] = HERE + 0x800;
    assert.equal(
      cpu.run(() => false),
      Exit.Call,
    );
    assert.equal(cpu.registers[6], 5050);
  });

test("pages that are somewhere else after a flush are found there", () => {
  const memory = new WebAssembly.Memory({ initial: 1 });
  let at = 3 * PAGE;
  // mov eax, [HERE]; add eax, [HERE + 4]; syscall
  const code = [
    ...[0x8b, 0x04, 0x25, ...word(HERE)],
    ...[0x03, 0x04, 0x25, ...word(HERE + 4), 0x0f, 0x05],
  ];
  const { cpu, u8 } = cpuOf(memory, code, {
    translate: (page) => (page === CODE ? PAGE : page === DATA ? at : -1),
  });
  u8.set([1, 0, 0, 0, 2], 3 * PAGE);
  u8.set([10, 0, 0, 0, 20], 5 * PAGE);
  for (const [to, sum] of [
    [3, 3],
    [5, 30],
    [3, 3],
  ]) {
    at = to * PAGE;
    cpu.flush(DATA);
    cpu.pc = CODE * PAGE;
    assert.equal(
      cpu.run(() => false),
      Exit.Call,
    );
    assert.equal(cpu.registers[0], sum);
  }
});
