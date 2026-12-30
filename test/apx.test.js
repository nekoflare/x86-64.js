// APX: what its instructions do is what they do on QEMU's CPU (see apx.js); and
// what that can't tell.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { Exit, PAGE, createX86 } from "../dist/index.js";
import { MODES, SIZE, digest, here, load } from "./apx.js";
import * as wide from "./avx512.js";
import { run as runLinux } from "./linux.js";

const hex = (bytes) => Buffer.from(bytes).toString("hex");

for (const { group, list, all, results } of load())
  for (const [how, options] of Object.entries(MODES))
    test(`APX: ${group}, ${how}`, () => {
      const mine = here(all, options);
      const wrong = list.flatMap(({ bytes, flags }, k) =>
        digest(mine.subarray(k * SIZE, (k + 1) * SIZE), flags).equals(
          results.subarray(3 * k, 3 * k + 3),
        )
          ? []
          : [hex(bytes)],
      );
      assert.deepEqual(wrong, []);
    });

// ---------------------------------------------------- vectors

/** An EVEX instruction, its general registers being r16 to r31; null if it has none. */
function raised(form, bytes) {
  if (bytes[0] !== 0x62) return null;
  const b = Uint8Array.from(bytes);
  const memory = b[5] >> 6 !== 3;
  if (memory || form.rm === "g") b[1] |= 8;
  if (form.reg === "g") b[1] &= ~16;
  if (memory && (b[5] & 7) === 4 && form.masked !== 3) {
    // (Without an index there's none to raise.)
    const index = ((b[6] >> 3) & 7) | (~b[1] & 64 ? 8 : 0);
    if (index !== 4) b[2] &= ~4;
  }
  return b.every((x, n) => x === bytes[n]) ? null : b;
}
test("APX: AVX-512's addresses and general registers may be r16 to r31", () => {
  // (QEMU hasn't those: so it's the same as with the first 16.)
  let count = 0;
  for (const { form } of wide.load()) {
    if (form === undefined) continue;
    const both = wide.casesOf(form, 5, 12).flatMap(({ t, bytes }) => {
      const other = raised(form, bytes);
      if (other === null) return [];
      const to = new Uint8Array(t);
      to.set(other, wide.AT.code);
      return [[t, to, other]];
    });
    count += both.length;
    for (const [how, options] of wide.WAYS) {
      const [low, high] = [0, 1].map((n) =>
        wide.here(
          both.map((c) => c[n]),
          options,
          false,
          n === 1,
        ),
      );
      both.forEach(([, , bytes], k) =>
        assert.deepEqual(
          wide.difference(high[k], low[k]),
          [],
          `${how}: ${hex(bytes)}`,
        ),
      );
    }
  }
  assert.ok(count > 1000, `${count} cases`);
});

// ---------------------------------------------------- programs

const CODE = 0x400000;
const HERE = 0x500000;
/** A CPU with a page of code and one of data; code runs up to an int3. */
function cpuOf(options = {}) {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const u8 = new Uint8Array(memory.buffer);
  const cpu = createX86({
    memory,
    translate: (page) =>
      page === CODE / PAGE ? PAGE : page === HERE / PAGE ? 2 * PAGE : -1,
    ...options,
  });
  const run = (...parts) => {
    u8.fill(0xcc, PAGE, 2 * PAGE);
    u8.set(parts.flat(), PAGE);
    cpu.wrote(PAGE);
    cpu.pc = CODE;
    cpu.registers[6] = HERE;
    cpu.registers[7] = 0;
    return cpu.run(() => false) === Exit.Exception ? cpu.code : -1;
  };
  return { cpu, run, data: u8.subarray(2 * PAGE, 3 * PAGE) };
}
/** mov r8, n, of the first 8 */
const mov = (r, n) => [0xb8 | r, n & 255, (n >> 8) & 255, (n >> 16) & 255, 0];
const [RAX, RCX, RDX] = [0, 1, 2];

for (const [how, options] of Object.entries(MODES)) {
  test(`APX: what QEMU does otherwise than Intel says, ${how}`, () => {
    const { cpu, run } = cpuOf(options);
    // cmp eax, ecx; {nf} sub rdx, rdx; setb al: flags are the comparison's.
    run(
      mov(RAX, 1),
      mov(RCX, 2),
      [0x39, 0xc8],
      [0x62, 0xf4, 0xfc, 0x0c, 0x29, 0xd2],
      [0x0f, 0x92, 0xc0],
    );
    assert.equal(cpu.registers[0] & 255, 1);
    // clc; sbb rcx, rax, rcx
    run(mov(RAX, 9), mov(RCX, 2), [0xf8], [0x62, 0xf4, 0xf4, 0x18, 0x19, 0xc8]);
    assert.equal(cpu.registers[2], 7);
    // ccmpf {dfv=of,sf,zf,cf} rax, rax: PF is as CF, and AF 0.
    run([0x62, 0xf4, 0xfc, 0x0b, 0x39, 0xc0]);
    assert.equal(cpu.flags & 0x8d5, 0x8c5);
    // {nf} sbb rax, 1; {nf} adc rax, 1; {nf} not rax: there's no such thing.
    assert.equal(run([0x62, 0xf4, 0xfc, 0x0c, 0x83, 0xd8, 1]), 6);
    assert.equal(run([0x62, 0xf4, 0xfc, 0x0c, 0x83, 0xd0, 1]), 6);
    assert.equal(run([0x62, 0xf4, 0xfc, 0x0c, 0xf7, 0xd0]), 6);
    // rcl rdx, 1, and {nf} and rax, rcx, with a register they haven't.
    assert.equal(run([0x62, 0xf4, 0xcc, 0x08, 0xd1, 0xd2]), 6);
    assert.equal(run([0x62, 0xf4, 0xcc, 0x0c, 0x21, 0xc8]), 6);
    // rorx rax, rcx, 1, with a register it hasn't.
    assert.equal(run([0x62, 0xf3, 0xf7, 0x08, 0xf0, 0xc1, 1]), 6);
  });

  test(`APX: jmpabs, ${how}`, () => {
    const { cpu, run } = cpuOf(options);
    const to = [0x15, 0, 0x40, 0, 0, 0, 0, 0];
    // Over an int3 and a mov, to a `mov ecx, 5`.
    const code = [
      ...mov(RCX, 1),
      ...[0xd5, 0, 0xa1, ...to],
      ...mov(RCX, 2),
      ...mov(RCX, 5),
    ];
    assert.equal(code.length, 0x1a);
    assert.equal(run(code), 3);
    assert.equal(cpu.registers[2], 5);
    // With W, or a prefix, it isn't there.
    assert.equal(run([0xd5, 8, 0xa1, ...to]), 6);
    assert.equal(run([0x66, 0xd5, 0, 0xa1, ...to]), 6);
  });

  test(`APX: a loop whose counter, address and sum are its registers, ${how}`, () => {
    const { cpu, run, data } = cpuOf({ ...options, threshold: 3 });
    const words = new Uint32Array(data.buffer, data.byteOffset, 1000);
    let sum = 0;
    for (let n = 0; n < 1000; n++) sum += words[n] = (n * 2654435761) >>> 8;
    const { extended } = cpu;
    extended.fill(0);
    // lea r16, [rbx]; mov r17d, 1000
    // again: mov r18d, [r16 + r17 * 4 - 4]; add r19, r18
    // {nf} add r20, r20, 1; dec r17; jnz
    run(
      [0xd5, 0x48, 0x8d, 0x03],
      [0xd5, 0x10, 0xb9, 0xe8, 3, 0, 0],
      [0xd5, 0x70, 0x8b, 0x54, 0x88, 0xfc],
      [0xd5, 0x58, 0x01, 0xd3],
      [0x62, 0xfc, 0xdc, 0x14, 0x83, 0xc4, 1],
      [0xd5, 0x18, 0xff, 0xc9],
      [0x75, 0xe9],
    );
    const whole = (r) =>
      (extended[2 * r + 1] >>> 0) * 2 ** 32 + (extended[2 * r] >>> 0);
    assert.deepEqual([0, 1, 2, 3, 4].map(whole), [
      HERE,
      0,
      words[0],
      sum,
      1000,
    ]);
  });

  test(`APX: xsave, xsavec and xrstor, ${how}`, () => {
    for (const avx512 of [false, true]) {
      const { cpu, run, data } = cpuOf({ ...options, apx: true, avx512 });
      // mov eax, 1 << 19 | 1; xor edx, edx
      const which = [...mov(RAX, 0x80001), 0x31, 0xd2];
      const fill = (by) =>
        cpu.extended.forEach((_, n) => (cpu.extended[n] = (n + 1) * by));
      const is = new Uint8Array(
        cpu.extended.buffer,
        cpu.extended.byteOffset,
        128,
      );
      for (const [name, code, at] of [
        ["xsave", [0x48, 0x0f, 0xae, 0x23], 960],
        ["xsavec", [0x48, 0x0f, 0xc7, 0x23], 576],
      ]) {
        fill(0x01234567);
        const before = hex(is);
        data.fill(0);
        assert.equal(run(which, code), 3);
        assert.equal(hex(data.subarray(at, at + 128)), before, name);
        assert.equal(hex(data.subarray(512, 516)), "01000800", name);
        fill(3);
        assert.equal(run(which, [0x48, 0x0f, 0xae, 0x2b]), 3);
        assert.equal(hex(is), before, `${name}, and back`);
        // What the area says is as it was at the beginning is 0.
        data[514] = 0;
        assert.equal(run(which, [0x48, 0x0f, 0xae, 0x2b]), 3);
        assert.ok(is.every((b) => b === 0));
      }
      // They aren't there with the new prefix.
      assert.equal(run([0xd5, 0x88, 0xae, 0x23]), 6);
      const area = new Uint8Array(1088);
      fill(7);
      const before = hex(is);
      cpu.saveFp(area);
      fill(9);
      cpu.restoreFp(area);
      assert.equal(hex(is), before);
      // Who has no more than AVX's registers saved leaves these alone.
      fill(9);
      cpu.restoreFp(area.subarray(0, 832));
      assert.equal(cpu.extended[1], 18);
    }
  });
}

test("APX: CPUID says it's there only if it's asked to", () => {
  const cpuid = (options, leaf, sub) => {
    const { cpu, run } = cpuOf(options);
    run(
      [0xb8, ...[0, 8, 16, 24].map((n) => (leaf >>> n) & 255)],
      mov(RCX, sub),
      [0x0f, 0xa2],
    );
    return [0, 6, 2, 4].map((k) => cpu.registers[k] >>> 0);
  };
  for (const apx of [false, true]) {
    const o = { apx };
    assert.equal(cpuid(o, 0, 0)[0], apx ? 0x29 : 13);
    assert.equal(cpuid(o, 7, 0)[0], apx ? 1 : 0);
    assert.equal(cpuid(o, 7, 1)[3], apx ? 1 << 21 : 0);
    assert.equal(cpuid(o, 0x29, 0)[1], apx ? 1 : 0);
    assert.deepEqual(
      cpuid(o, 13, 0).slice(0, 3),
      apx ? [0x80007, 1088, 1088] : [7, 832, 832],
    );
    assert.equal(cpuid(o, 13, 1)[1], apx ? 960 : 832);
    assert.deepEqual(cpuid(o, 13, 19).slice(0, 2), apx ? [128, 960] : [0, 0]);
    assert.deepEqual(
      cpuid({ apx, avx512: true }, 13, 0).slice(0, 3),
      apx ? [0x800e7, 2688, 2688] : [0xe7, 2688, 2688],
    );
  }
});

const dir = mkdtempSync(`${tmpdir()}/x86-64-apx-program-`);
after(() => rmSync(dir, { recursive: true }));
for (const [how, options] of Object.entries({
  interpreted: { threshold: Infinity },
  "to JavaScript": { threshold: 20 },
  "to WebAssembly": { threshold: 20, backend: "webassembly" },
}))
  test(`APX: a program of GCC's prints what it does without, ${how}`, (t) => {
    const source = fileURLToPath(new URL("program.c", import.meta.url));
    const build = (name, ...flags) => {
      execFileSync(
        "cc",
        ["-O2", ...flags, "-static", "-o", `${dir}/${name}`, source, "-lm"],
        { stdio: "ignore" },
      );
      return `${dir}/${name}`;
    };
    if (process.arch !== "x64" || process.platform !== "linux")
      return t.skip("not on this machine");
    let programs;
    try {
      programs = [build("without"), build("with", "-mapxf")];
    } catch {
      return t.skip("no compiler that has APX, or no static C library");
    }
    const real = spawnSync(programs[0], { maxBuffer: 1 << 26 });
    const mine = runLinux(programs[1], [], options);
    assert.equal(mine.why, "exit");
    assert.equal(mine.status, real.status);
    assert.equal(mine.out.toString(), real.stdout.toString());
  });
