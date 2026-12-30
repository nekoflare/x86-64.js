// AMX: what its instructions do to tiles is what they do on Bochs' CPU (see
// amx.js); and what that can't tell.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { after, test } from "node:test";
import { AT, WAYS, casesOf, difference, digest, here, load } from "./amx.js";
import { Exit, PAGE, createX86 } from "../dist/index.js";
import { run as runLinux } from "./linux.js";

const hex = (bytes) => Buffer.from(bytes).toString("hex");
const groups = load();

for (const [how, options] of WAYS)
  test(`AMX: all of its instructions, ${how}`, () => {
    for (const { name, cases, results } of groups) {
      const mine = here(
        cases.map((c) => c.t),
        options,
      );
      const wrong = cases.flatMap(({ bytes }, k) =>
        digest(mine[k]).equals(results.subarray(3 * k, 3 * k + 3))
          ? []
          : [hex(bytes)],
      );
      assert.deepEqual(wrong, [], name);
    }
  });

/** The product of bytes, as Intel's pseudocode has it: of which signs, of what is before. */
function product(t, bytes, [a, b]) {
  const v = new DataView(t.buffer, t.byteOffset, t.byteLength);
  const [d, p, q] = [
    (bytes[4] >> 3) & 7,
    bytes[4] & 7,
    15 - ((bytes[2] >> 3) & 15),
  ];
  const at = (n, row, byte) => AT.tiles + 64 + 1024 * n + 64 * row + byte;
  const byte = (signed, at) => (signed ? v.getInt8(at) : v.getUint8(at));
  const rows = (n) => t[AT.tiles + 48 + n];
  const out = new DataView(new ArrayBuffer(1024));
  const columns = v.getUint16(AT.tiles + 16 + 2 * d, true) / 4;
  for (let m = 0; m < rows(d); m++)
    for (let n = 0; n < columns; n++) {
      let sum = v.getInt32(at(d, m, 4 * n), true);
      for (let k = 0; k < rows(q); k++)
        for (let i = 0; i < 4; i++)
          sum += byte(a, at(p, m, 4 * k + i)) * byte(b, at(q, k, 4 * n + i));
      out.setInt32(64 * m + 4 * n, sum | 0, true);
    }
  return [hex(new Uint8Array(out.buffer)), at(d, 0, 0)];
}
test("AMX: products of bytes that have a sign", () => {
  // (Bochs takes them for ones that haven't.)
  let count = 0;
  for (const [name, signs] of [
    ["tdpbssd", [true, true]],
    ["tdpbsud", [true, false]],
    ["tdpbusd", [false, true]],
    ["tdpbuud", [false, false]],
  ])
    for (const [how, options] of WAYS) {
      const cases = casesOf(name, 7, 25, true);
      const mine = here(
        cases.map((c) => c.t),
        options,
      );
      mine.forEach((t, k) => {
        if (new DataView(t.buffer).getUint32(AT.vector, true) !== 3) return;
        count++;
        const [is, at] = product(cases[k].t, cases[k].bytes, signs);
        assert.equal(hex(t.subarray(at, at + 1024)), is, `${name}, ${how}`);
      });
    }
  assert.ok(count > 200);
});

test("AMX: with APX, addresses may be of r16 to r31", () => {
  for (const name of [
    "ldtilecfg",
    "sttilecfg",
    "tileloadd",
    "tileloaddt1",
    "tilestored",
    "tileloaddrs",
    "tileloaddrst1",
  ]) {
    const cases = casesOf(name, 9, 20);
    const raised = cases.map(({ t, bytes }) => {
      // (EVEX has VEX's bits; and one for each register's fifth.)
      const [, p0, p1, ...rest] = bytes;
      const index = rest.length > 3 && ((rest[2] >> 3) & 7) !== 4;
      const to = new Uint8Array(t);
      to.set(
        [
          0x62,
          (p0 & 0xe0) | 0x1a,
          (p1 & 0xfb) | (index ? 0 : 4),
          0x08,
          ...rest,
        ],
        AT.code,
      );
      new DataView(to.buffer).setUint16(AT.length, bytes.length + 1, true);
      return to;
    });
    for (const [how, options] of WAYS) {
      const low = here(
        cases.map((c) => c.t),
        options,
      );
      const high = here(raised, options, true);
      low.forEach((t, k) => {
        // (It's a byte longer.)
        const v = new DataView(high[k].buffer);
        if (v.getUint32(AT.vector, true) === 3)
          v.setBigUint64(AT.rip, v.getBigUint64(AT.rip, true) - 1n, true);
        assert.deepEqual(difference(high[k], t), [], `${name}, ${how}`);
      });
    }
  }
});

const CODE = 0x400000;
const HERE = 0x500000;
/** A CPU with a page of code and four of data; code runs up to an int3. */
function cpuOf(options) {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const u8 = new Uint8Array(memory.buffer);
  const cpu = createX86({
    memory,
    translate: (page) =>
      page === CODE / PAGE
        ? PAGE
        : page >= HERE / PAGE && page < HERE / PAGE + 4
          ? (page - HERE / PAGE + 2) * PAGE
          : -1,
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
  return { cpu, run, data: u8.subarray(2 * PAGE, 6 * PAGE) };
}
/** An area with tiles, and what the first of them are. */
function areaOf() {
  const area = new Uint8Array(11008);
  area.set([0x7f, 3]);
  area.set([0x80, 0x1f], 24);
  area[2752] = 1;
  for (let t = 0; t < 8; t++) {
    area[2752 + 48 + t] = 16;
    area[2752 + 16 + 2 * t] = 64;
  }
  for (let k = 2816; k < 11008; k++) area[k] = (k * 7 + (k >> 8)) & 255;
  return area;
}
for (const [how, options] of WAYS)
  test(`AMX: xsave, xsavec and xrstor, ${how}`, () => {
    for (const avx512 of [false, true]) {
      const { cpu, run, data } = cpuOf({ ...options, amx: true, avx512 });
      const which = [0xb8, 1, 0, 6, 0, 0x31, 0xd2];
      const area = areaOf();
      const saved = () => {
        const a = new Uint8Array(11008);
        cpu.saveFp(a);
        return hex(a.subarray(2752));
      };
      const all = hex(area.subarray(2752));
      for (const [name, code, at] of [
        ["xsave", [0x48, 0x0f, 0xae, 0x23], 2752],
        ["xsavec", [0x48, 0x0f, 0xc7, 0x23], 576],
      ]) {
        cpu.restoreFp(area);
        assert.equal(saved(), all);
        data.fill(0);
        assert.equal(run(which, code), 3);
        assert.equal(hex(data.subarray(at, at + 8256)), all, name);
        assert.equal(hex(data.subarray(512, 516)), "01000600", name);
        // tilerelease
        run([0xc4, 0xe2, 0x78, 0x49, 0xc0]);
        assert.match(saved(), /^0*$/);
        const XRSTOR = [0x48, 0x0f, 0xae, 0x2b];
        assert.equal(run(which, XRSTOR), 3);
        assert.equal(saved(), all, `${name}, and back`);
        // A configuration that can't be is none.
        data[at + 48] = 17;
        assert.equal(run(which, XRSTOR), 3);
        assert.match(saved().slice(0, 128), /^0*$/);
      }
      // Who saves less leaves the tiles alone.
      cpu.restoreFp(area);
      cpu.restoreFp(area.subarray(0, 832));
      assert.equal(saved(), all);
    }
  });

test("AMX: CPUID says it's there only if it's asked to", () => {
  const cpuid = (options, leaf, sub) => {
    const { cpu, run } = cpuOf(options);
    run([0xb8, leaf, 0, 0, 0], [0xb9, sub, 0, 0, 0], [0x0f, 0xa2]);
    return [0, 6, 2, 4].map((k) => cpu.registers[k] >>> 0);
  };
  for (const amx of [false, true]) {
    const is = (leaf, sub, some, none = [0, 0, 0, 0]) =>
      assert.deepEqual(cpuid({ amx }, leaf, sub), amx ? some : none);
    assert.equal(cpuid({ amx }, 0, 0)[0], amx ? 0x1e : 13);
    assert.equal(cpuid({ amx }, 7, 0)[3], amx ? 0x03400000 : 0);
    is(7, 1, [0x200000, 0, 0, 0x100]);
    is(0x1d, 0, [1, 0, 0, 0]);
    is(0x1d, 1, [0x04002000, 0x00080040, 16, 0]);
    is(0x1e, 0, [1, 0x4010, 0, 0]);
    is(0x1e, 1, [0x11f, 0, 0, 0]);
    is(13, 0, [0x60007, 11008, 11008, 0], [7, 832, 832, 0]);
    is(13, 17, [64, 2752, 2, 0]);
    is(13, 18, [8192, 2816, 2, 0]);
  }
});

// ---------------------------------------------------- a program

const PROGRAM = `
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define N 48
static int8_t A[N][4 * N], B[N][4 * N];

static uint16_t P[N][2 * N], Q[N][2 * N];
static int32_t C[N][N];
static float H[N][N];
static uint16_t brain(float f) { uint32_t n; memcpy(&n, &f, 4); return n >> 16; }
int main(void) {
  struct { uint8_t palette, start, a[14]; uint16_t bytes[16]; uint8_t rows[16]; } c = {.palette = 1};
  for (int i = 0; i < 8; i++) c.bytes[i] = 64, c.rows[i] = 16;
  _tile_loadconfig(&c);
  for (int i = 0; i < N; i++)
    for (int j = 0; j < 4 * N; j++) A[i][j] = i * 31 + j * 17, B[i][j] = i * 13 - j * 29;
  for (int i = 0; i < N; i++)
    for (int j = 0; j < 2 * N; j++) P[i][j] = brain((i - j) * 0.25f), Q[i][j] = brain((i + j) % 9 - 4);
  for (int i = 0; i < N; i += 16)
    for (int j = 0; j < N; j += 16) {
      _tile_zero(0);
      _tile_zero(1);
      for (int k = 0; k < N; k += 16) {
        _tile_loadd(2, &A[i][4 * k], 4 * N);
        _tile_loadd(3, &B[k][4 * j], 4 * N);
        _tile_dpbssd(0, 2, 3);
        _tile_loadd(4, &P[i][2 * k], 4 * N);
        _tile_loadd(5, &Q[k][2 * j], 4 * N);
        _tile_dpbf16ps(1, 4, 5);
      }
      _tile_stored(0, &C[i][j], 4 * N);
      _tile_stored(1, &H[i][j], 4 * N);
    }
  _tile_release();
  int wrong = 0;
  double sum = 0;
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int32_t x = 0;
      double y = 0;
      for (int k = 0; k < N; k++) {
        for (int h = 0; h < 4; h++) x += A[i][4 * k + h] * B[k][4 * j + h];
        for (int h = 0; h < 2; h++) y += (i - (2 * k + h)) * 0.25 * ((k + 2 * j + h) % 9 - 4);
      }
      wrong += x != C[i][j] || y != H[i][j];
      sum += x + y;
    }
  printf("%d wrong, %g\\n", wrong, sum);
}
`;
const dir = mkdtempSync(`${tmpdir()}/x86-64-amx-`);
after(() => rmSync(dir, { recursive: true }));
test("AMX: a program's matrices are what they are without", (t) => {
  if (process.arch !== "x64" || process.platform !== "linux")
    return t.skip("not on this machine");
  writeFileSync(`${dir}/matrix.c`, PROGRAM);
  const flags = ["-O1", "-mamx-tile", "-mamx-int8", "-mamx-bf16", "-static"];
  try {
    execFileSync("cc", [...flags, "-o", `${dir}/matrix`, `${dir}/matrix.c`], {
      stdio: "ignore",
    });
  } catch {
    return t.skip("no compiler that has AMX, or no static C library");
  }
  for (const [how, options] of [
    ["interpreted", { threshold: Infinity }],
    ["to JavaScript", { threshold: 20 }],
    ["to WebAssembly", { threshold: 20, backend: "webassembly" }],
  ]) {
    const { why, out } = runLinux(`${dir}/matrix`, [], options);
    assert.equal(why, "exit", how);
    assert.match(out.toString(), /^0 wrong, -?\d/, how);
  }
});
