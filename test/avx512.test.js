// AVX-512: each instruction, in random forms on random operands, does what it
// does on Bochs' CPU (see avx512.js); and what's about the state it adds.
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  AT,
  END,
  WAYS,
  casesOf,
  digest,
  difference,
  here,
  load,
} from "./avx512.js";
import { Exit, PAGE, createX86 } from "../dist/index.js";

const hex = (bytes) => Buffer.from(bytes).toString("hex");
const groups = load();

for (const { name, cases, fresh, results } of groups)
  test(`AVX-512: ${name}`, () => {
    const before = cases.map((c) => c.t);
    const first = here(before, {}, fresh);
    for (const [how, options] of WAYS) {
      // (Opcodes that aren't there aren't compiled.)
      if (name === "none" && how !== "interpreted") continue;
      const mine = how === "interpreted" ? first : here(before, options, fresh);
      const wrong = mine.flatMap((t, k) => {
        const is = results.subarray(3 * k, 3 * k + 3);
        if (is.equals(digest(t))) return [];
        // (There's no more of what it should be than that it's something else.)
        const d =
          how === "interpreted"
            ? ["not as Bochs has it"]
            : difference(t, first[k]);
        return [
          `${how}: ${hex(cases[k].bytes)}: ${d.join(", ") || "as interpreted, but not as Bochs has it"}`,
        ];
      });
      assert.deepEqual(wrong, []);
    }
  });

/** The same case with a vector register's name another, and that one's this. */
function renamed({ t, bytes }, was, is) {
  const to = t.slice();
  const swap = () => {
    const [a, b] = [was, is].map((n) => AT.zmm + 64 * n);
    const x = to.slice(a, a + 64);
    to.copyWithin(a, b, b + 64);
    to.set(x, b);
    return to;
  };
  const code = bytes.slice();
  code[3] ^= 8;
  const reg =
    ((bytes[5] >> 3) & 7) | (~bytes[1] & 128 ? 8 : 0) | (~bytes[1] & 16);
  if (reg === was || reg === is) code[1] ^= 16;
  to.set(code, AT.code);
  return swap();
}
test("AVX-512: a gather's index may be zmm16 to zmm31", () => {
  // (Bochs has no such thing: so it's the same as with zmm0 to zmm15.)
  for (const { form } of groups) {
    if (form === undefined || form.masked !== 3) continue;
    const cases = casesOf(form, 77, 40).filter((c) => c.bytes[3] & 8);
    for (const [how, options] of WAYS) {
      const low = here(
        cases.map((c) => c.t),
        options,
      );
      const names = cases.map(({ bytes: [, p0, , , , , sib] }) => {
        const index = ((sib >> 3) & 7) | (p0 & 64 ? 0 : 8);
        return [index, index + 16];
      });
      const high = here(
        cases.map((c, k) => renamed(c, ...names[k])),
        options,
      );
      cases.forEach(({ bytes }, k) => {
        const [a, b] = names[k].map((n) => AT.zmm + 64 * n);
        const back = high[k].slice();
        back.set(high[k].subarray(b, b + 64), a);
        back.set(high[k].subarray(a, a + 64), b);
        assert.deepEqual(difference(back, low[k]), [], `${how}: ${hex(bytes)}`);
      });
    }
  }
});

// ---------------------------------------------------- programs

const CODE = 0x400000;
const HERE = 0x500000;
/** A CPU with a page of code, and two of data (which are there, but for the last if `missing`). */
function cpuOf(options = {}) {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const u8 = new Uint8Array(memory.buffer);
  const where = new Map([
    [CODE / PAGE, PAGE],
    [HERE / PAGE, 5 * PAGE],
    [HERE / PAGE + 1, 3 * PAGE],
  ]);
  const cpu = createX86({
    memory,
    translate: (page) => where.get(page) ?? -1,
    ...options,
  });
  /** Runs code up to an int3, with rbx where the data is. */
  const run = (...parts) => {
    const code = parts.flat();
    u8.fill(0xcc, PAGE, 2 * PAGE);
    u8.set(code, PAGE);
    cpu.wrote(PAGE);
    cpu.pc = CODE;
    cpu.registers[6] = HERE;
    cpu.registers[7] = 0;
    const why = cpu.run(() => false);
    assert.equal(why, Exit.Exception);
    assert.equal(cpu.code, 3, `an exception at ${cpu.pc.toString(16)}`);
  };
  const saved = (size = 2688) => {
    const area = new Uint8Array(size);
    cpu.saveFp(area);
    return area;
  };
  return { cpu, u8, run, saved, data: u8.subarray(5 * PAGE, 6 * PAGE), where };
}
/** An area as saveFp has it, with something in every byte that's a register's. */
function areaOf(size = 2688) {
  const area = new Uint8Array(size);
  area.set([0x7f, 3]);
  area.set([0x80, 0x1f], 24);
  for (let k = 160; k < 416; k++) area[k] = (k * 7) & 255;
  for (let k = 576; k < size; k++)
    if (k < 832 || k >= 1088) area[k] = (k * 11 + (k >> 8)) & 255;
  return area;
}
/** Where XSAVE has things: what, from where, how much. */
const PARTS = [
  ["xmm", 160, 256],
  ["the upper halves of ymm", 576, 256],
  ["the masks", 1088, 64],
  ["the upper halves of zmm0 to zmm15", 1152, 512],
  ["zmm16 to zmm31", 1664, 1024],
];
const same = (a, b, what = "") => {
  for (const [name, from, n] of PARTS)
    if (from < Math.min(a.length, b.length))
      assert.equal(
        hex(a.subarray(from, from + n)),
        hex(b.subarray(from, from + n)),
        `${what} ${name}`,
      );
};

for (const [how, options] of WAYS) {
  test(`AVX-512: its state is saved and restored, ${how}`, () => {
    const { cpu, saved, run } = cpuOf(options);
    const area = areaOf();
    cpu.restoreFp(area);
    same(saved(), area);
    // What's told of less has the rest stay as it is.
    const less = areaOf(832).map((b, k) => (k >= 160 ? b ^ 255 : b));
    cpu.restoreFp(less);
    const now = saved();
    same(now.subarray(0, 832), less);
    for (const [name, from, n] of PARTS.slice(2))
      assert.equal(
        hex(now.subarray(from, from + n)),
        hex(area.subarray(from, from + n)),
        name,
      );
    // vpxor xmm2, xmm2, xmm2: nothing's left of zmm2, and all of the others.
    run([0xc5, 0xe9, 0xef, 0xd2]);
    const then = saved();
    const expected = area.slice();
    expected.set(less.subarray(0, 832));
    for (const [at, n] of [
      [160 + 32, 16],
      [576 + 32, 16],
      [1152 + 64, 32],
    ])
      expected.fill(0, at, at + n);
    same(then, expected);
  });

  test(`AVX-512: nothing's left of registers that are restored as 0, ${how}`, () => {
    const { cpu, run, saved } = cpuOf(options);
    // vpternlogd zmm17, zmm17, zmm17, 255; kxnorq k3, k3, k3: nothing's above ymm15.
    run(
      [0x62, 0xa3, 0x75, 0x40, 0x25, 0xc9, 255],
      [0xc4, 0xe1, 0xe4, 0x46, 0xdb],
    );
    assert.equal(hex(saved().subarray(1664 + 64, 1664 + 128)), "ff".repeat(64));
    assert.equal(hex(saved().subarray(1088 + 24, 1088 + 32)), "ff".repeat(8));
    const area = areaOf();
    area.fill(0, 160);
    cpu.restoreFp(area);
    same(saved(), area);
  });

  test(`AVX-512: what AVX writes is 0 above that, whenever it was compiled, ${how}`, () => {
    // mov ecx, 40; again: vpaddd ymm1, ymm1, ymm2; paddd xmm3, xmm2; dec ecx; jnz
    const loop = [
      ...[0xb9, 40, 0, 0, 0],
      ...[
        0xc5, 0xf5, 0xfe, 0xca, 0x66, 0x0f, 0xfe, 0xda, 0xff, 0xc9, 0x75, 0xf4,
      ],
    ];
    const upper = (area, r) => hex(area.subarray(1152 + 32 * r, 1184 + 32 * r));
    const nothing = "00".repeat(32);
    const ones = "ff".repeat(32);
    // vpternlogd zmm1, zmm1, zmm1, 255; and of zmm3
    const wide = [
      [0x62, 0xf3, 0x75, 0x48, 0x25, 0xc9, 255],
      [0x62, 0xf3, 0x65, 0x48, 0x25, 0xdb, 255],
    ];
    for (const first of ["an instruction", "restoreFp"]) {
      const { cpu, run, saved } = cpuOf(options);
      run(loop);
      assert.equal(upper(saved(), 1), nothing);
      if (first === "restoreFp") {
        const area = saved();
        area.fill(255, 1152, 1152 + 128);
        cpu.restoreFp(area);
      } else run(...wide);
      assert.equal(upper(saved(), 1), ones);
      run(loop);
      assert.equal(upper(saved(), 1), nothing, first);
      assert.equal(upper(saved(), 3), ones, first);
      // vzeroupper
      run([0xc5, 0xf8, 0x77]);
      assert.equal(upper(saved(), 3), nothing, first);
    }
  });

  test(`AVX-512: xsave, xsavec and xrstor, ${how}`, () => {
    const XSAVE = [0x48, 0x0f, 0xae, 0x23];
    const XSAVEC = [0x48, 0x0f, 0xc7, 0x23];
    const XRSTOR = [0x48, 0x0f, 0xae, 0x2b];
    /** mov eax, which; xor edx, edx */
    const of = (which) => [0xb8, which, 0, 0, 0, 0x31, 0xd2];
    const { cpu, run, saved, data } = cpuOf({ ...options, avx512: true });
    const area = areaOf();
    cpu.restoreFp(area);
    data.fill(0xaa);
    data.fill(0, 512, 576);
    run(of(0xe7), XSAVE);
    same(data, area, "saved");
    assert.equal(data[512], 0xe7);
    // Only what's asked for is written: the masks and zmm16 to zmm31.
    data.fill(0xaa);
    data.fill(0, 512, 576);
    run(of(0xa0), XSAVE);
    for (const [name, from, n] of PARTS) {
      const asked = from === 1088 || from === 1664;
      assert.equal(
        hex(data.subarray(from, from + n)),
        asked ? hex(area.subarray(from, from + n)) : "aa".repeat(n),
        name,
      );
    }
    assert.equal(data[512], 0xa0);
    // Compacted, those are after each other: the masks at 576, the others at 640.
    data.fill(0xaa);
    data.fill(0, 512, 576);
    run(of(0xa0), XSAVEC);
    assert.equal(hex(data.subarray(576, 640)), hex(area.subarray(1088, 1152)));
    assert.equal(hex(data.subarray(640, 1664)), hex(area.subarray(1664, 2688)));
    assert.equal(
      hex(data.subarray(512, 528)),
      "a000000000000000a000000000000080",
    );
    // And they come back from there, the others being as they are.
    const other = area.map((b, k) => (k >= 160 ? b ^ 255 : b));
    cpu.restoreFp(other);
    run(of(0xe7 & 0xa0), XRSTOR);
    const mixed = other.slice();
    for (const [from, n] of [
      [1088, 64],
      [1664, 1024],
    ])
      mixed.set(area.subarray(from, from + n), from);
    same(saved(), mixed, "from what's compacted");
    // All of it, compacted: 832 bytes as they are, then 64, 512 and 1024.
    cpu.restoreFp(area);
    data.fill(0, 512, 576);
    run(of(0xe7), XSAVEC);
    assert.equal(hex(data.subarray(832, 896)), hex(area.subarray(1088, 1152)));
    assert.equal(hex(data.subarray(896, 1408)), hex(area.subarray(1152, 1664)));
    assert.equal(
      hex(data.subarray(1408, 2432)),
      hex(area.subarray(1664, 2688)),
    );
    cpu.restoreFp(other);
    run(of(0xe7), XRSTOR);
    same(saved(), area, "all that was compacted");
    // What wasn't saved is as it begins: 0.
    data[512] = 7;
    data.fill(0, 520, 528);
    run(of(0xe0), XRSTOR);
    assert.ok(
      saved()
        .subarray(1088)
        .every((b) => b === 0),
    );
  });
}

test("AVX-512: CPUID says it's there only if it's asked to", () => {
  const cpuid = (options, leaf, sub) => {
    const { cpu, run } = cpuOf(options);
    run(
      [0xb8, ...[0, 8, 16, 24].map((n) => (leaf >>> n) & 255)],
      [0xb9, sub, 0, 0, 0],
      [0x0f, 0xa2],
    );
    return [0, 6, 2, 4].map((k) => cpu.registers[k] >>> 0);
  };
  // F, DQ, CD, BW and VL.
  const bits = (0xd0030000 >>> 0) & ~0;
  for (const [options, some] of [
    [{}, false],
    [{ avx512: true }, true],
  ]) {
    assert.equal((cpuid(options, 7, 0)[1] & bits) >>> 0, some ? bits >>> 0 : 0);
    const all = cpuid(options, 13, 0);
    assert.deepEqual(
      all.slice(0, 3),
      some ? [0xe7, 2688, 2688] : [7, 832, 832],
    );
    assert.equal(cpuid(options, 13, 1)[1], some ? 2432 : 832);
    assert.deepEqual(cpuid(options, 13, 2).slice(0, 2), [256, 576]);
    for (const [sub, size, at] of [
      [5, 64, 1088],
      [6, 512, 1152],
      [7, 1024, 1664],
    ])
      assert.deepEqual(
        cpuid(options, 13, sub).slice(0, 2),
        some ? [size, at] : [0, 0],
      );
    // xgetbv
    const { cpu, run } = cpuOf(options);
    run([0x31, 0xc9, 0x0f, 0x01, 0xd0]);
    assert.equal(cpu.registers[0], some ? 0xe7 : 7);
  }
});

test("AVX-512: memory that the mask leaves out needn't be there", () => {
  // zmm1{k1}, [rbx], or there: by bytes, words, 4 and 8 bytes
  const forms = [
    [1, 0x7f, 0x6f],
    [2, 0xff, 0x6f],
    [4, 0x7e, 0x6f],
    [8, 0xfe, 0x6f],
  ];
  for (const [how, options] of WAYS)
    for (const [size, p1, opcode] of forms)
      for (const store of [false, true])
        for (const over of [0, 1])
          for (let there = 0; there < 64 / size; there += size === 1 ? 7 : 1) {
            const t = new Uint8Array(3584);
            const v = new DataView(t.buffer);
            // (As many elements as there's memory for, and one more now and then.)
            const n = there + over;
            t.set([0x62, 0xf1, p1, 0x49, store ? 0x7f : opcode, 0x0b], AT.code);
            v.setUint16(AT.length, 6, true);
            v.setUint32(AT.mxcsr, 0x1f80, true);
            v.setBigUint64(24, BigInt(END - there * size), true);
            v.setBigUint64(AT.k + 8, (1n << BigInt(n)) - 1n, true);
            for (let k = 0; k < 64; k++) t[AT.zmm + 64 + k] = k + 1;
            for (let k = 0; k < 1024; k++) t[AT.memory + k] = 200;
            const [r] = here([t], options);
            const what = `${how}: ${store ? "to" : "from"} memory, ${there} of ${size} bytes are there, ${n} asked for`;
            const w = new DataView(r.buffer);
            assert.equal(w.getUint32(AT.vector, true), over ? 14 : 3, what);
            if (over)
              assert.equal(
                w.getBigUint64(AT.address, true) >> 12n,
                BigInt(END) >> 12n,
                what,
              );
            const expected = t.slice(AT.zmm);
            const from = AT.memory - AT.zmm + 1024 - there * size;
            if (!over)
              for (let k = 0; k < there * size; k++)
                if (store) expected[from + k] = k + 1;
                else expected[64 + k] = 200;
            assert.equal(hex(r.subarray(AT.zmm)), hex(expected), what);
          }
});
