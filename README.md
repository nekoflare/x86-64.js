# x86-64.js

An x86-64 CPU, in TypeScript, for running programs' user mode code: an
interpreter, and a compiler of what runs often to JavaScript, or, if you say
so, to WebAssembly. It depends on nothing: no packages, no Node.js, no DOM,
and WebAssembly only if you ask for it.

It's the CPU alone. There's no machine around it: what addresses mean, what a
system call does and which programs there are is yours, as a kernel's is. It
was written for [TypeScriptOS](https://github.com/nekoflare/typescript-os),
whose programs (glibc, Bash, Python, GCC) it runs as they are, but knows
nothing of it.

```sh
npm install x86-64.js
```

## Use

```ts
import { createX86, Exit, PAGE } from "x86-64.js";

const memory = new ArrayBuffer(64 * PAGE);
const pages = new Map([[0x400, 1 * PAGE]]); // address / PAGE -> where in memory

const cpu = createX86({
  memory,
  // `access` is 1 to read, 2 to write, 4 to run; -1: it can't be reached so.
  translate: (page, access) => pages.get(page) ?? -1,
});

// mov eax, 42; syscall
new Uint8Array(memory).set([0xb8, 42, 0, 0, 0, 0x0f, 0x05], 1 * PAGE);
cpu.pc = 0x400000;
const why = cpu.run(() => false); // until something stops it, or this says so
if (why === Exit.Call) {
  console.log(cpu.registers[0]); // 42: rax's lower half
  cpu.pc += 2; // it's still at the syscall
}
```

- `run` gives back why it stopped: `Interrupted` (what it was given said so),
  `Call` (`syscall` or `sysenter`), `Fault` (`address` and `code` say what
  couldn't be reached) or `Exception` (`code` is its vector).
- `registers` are rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8 to r15 and rip,
  two 32-bit words each; `extended` has r16 to r31 the same way; `pc`, `flags`,
  `fsBase` and `gsBase` are numbers.
- `saveFp` and `restoreFp` have the rest as FXSAVE does (512 bytes), or XSAVE
  (832, with AVX's upper halves; 1088, with r16 to r31; 2688, with AVX-512's
  registers and masks; 11008, with AMX's tiles).
- `flush(page)` and `flushAll()` say that `translate` would say otherwise now;
  `wrote(offset)` that somebody else than the CPU wrote to a page of the
  memory that may be run.

### WebAssembly

```ts
const memory = new WebAssembly.Memory({ initial: 4 });
const cpu = createX86({ memory, backend: "webassembly", translate });
```

What runs often is compiled to WebAssembly then, which has integers of 64 bits
and vectors. `memory` has to be a `WebAssembly.Memory` (JavaScript takes one,
too), which mustn't grow while it's used; everything else is as it was. The
engine needs SIMD and multiple memories, or `createX86` throws; FMA is fast
where its relaxed SIMD rounds once, as V8's does on a CPU that has FMA.

### Pages that come later

Not all of a program has to be there. Where `translate` says -1, `run` stops
with a `Fault`, `address` says where, and nothing of the instruction was done:
fetch what belongs there, let `translate` say where it is, and call `run`
again. `test/tsos.js` does that with files of a server's (`--from`, see
TypeScriptOS's `packages/piecemeal.js`).

## How fast it is

`npm run bench` times small programs (`bench/kernels.c`, by GCC's `-O3` for
the baseline) here and on the CPU itself. In milliseconds, compiling included,
on a Ryzen 5 5600 with Node.js 26:

|                                 | native | JavaScript | WebAssembly |
| ------------------------------- | -----: | ---------: | ----------: |
| `fib`: calls                    |     60 |        419 |         268 |
| `sieve`: bytes, far apart       |     95 |        499 |         303 |
| `sha`: 32-bit integers          |     27 |        232 |          99 |
| `mix`: 64-bit products          |    275 |       1908 |         290 |
| `sort`: `qsort`                 |     65 |       1292 |         351 |
| `text`: bytes in a row          |    179 |        484 |         431 |
| `machine`: a jump table         |    179 |        845 |         399 |
| `mandelbrot`: doubles           |    246 |       1171 |         402 |
| `bodies`: doubles, in memory    |     32 |        471 |         188 |
| `matrix`: floats in vectors     |     32 |       2427 |         293 |
| times native's (geometric mean) |      1 |        8.8 |         3.3 |

## What there is

x86-64-v3: the integer instructions, the x87, SSE to SSE4.2, AVX, AVX2, FMA,
F16C, BMI1 and BMI2, POPCNT, LZCNT, MOVBE, CMPXCHG16B, XSAVE; and CPUID says
so. Its vendor is `GenuineIntel` unless you say (glibc takes a CPU of a vendor
it doesn't know for less than it is), its name `x86-64.js`.

And what x86-64-v4 adds: AVX-512 F, VL, BW, DQ and CD. It's always there, but
CPUID only says so with `avx512: true`: programs that look, as glibc does, use
it for everything then, and it's slower here than AVX2 is. WebAssembly has
vectors of 16 bytes, and not all of it is compiled; to JavaScript none is.
A program's state is 2688 bytes then: give `saveFp` and `restoreFp` as many.

APX is there as well, and CPUID says so with `apx: true`: r16 to r31, for
AVX-512's addresses too; three operands, and flags left alone; `ccmp`, `ctest`,
`cfcmov`, `setzu`, `push2`, `pop2` and `jmpabs`. Both backends compile it.
If you switch between programs that use it, r16 to r31 are among what's to be
kept: give `saveFp` and `restoreFp` 1088 bytes or more.

And AMX, which CPUID has with `amx: true`: tiles, and their products of bytes
(INT8), brain floats (BF16), halves (FP16), complex ones (COMPLEX) and eighths
(FP8); MOVRS's loads are as the others. AMX-AVX512's instructions are there, but
CPUID doesn't say so: they're for CPUs with AVX10.2, which isn't. With
`backend: "webassembly"` vectors multiply tiles, in a few microseconds each, or
some ten of eighths; JavaScript takes some tens. Linux has programs ask for tiles first
(`arch_prctl`, `ARCH_REQ_XCOMP_PERM`): that's for whoever does its calls to
allow. A program's state is 11008 bytes then.

`npm test` does each instruction, in random forms on random operands, here and
on the CPU it runs on, and compares everything they leave; then random
sequences of them, and a program, for either backend. On anything but x86-64 Linux with AVX2 and a
C compiler those are skipped.

AVX-512 is compared with what [Bochs](https://bochs.sourceforge.io) makes of
it, which `test/avx512.json` has, so that's tested on any CPU.
`node test/avx512.js fuzz [SEED]` asks Bochs itself about random instructions
(with nasm and GCC), `node test/avx512.js record` writes that file again.

APX is compared with QEMU's CPU the same way, by `test/apx.js` and
`test/apx.json`: `fuzz` and `record` need QEMU 11 or so and GCC. Where the two
differ, Intel's specification says who's right (`undefinedly`, there).

AMX is compared with Bochs', too (`test/amx.js`, `test/amx.json`); but
distributions build theirs without it. To `fuzz` or `record`, configure one
with `--enable-amx`, and have `BOCHS` say where it is. It takes bytes that have
a sign for ones that haven't: those are compared with Intel's pseudocode.

## What there isn't

- MMX's own instructions, though CPUID says they're there (glibc wants that).
- AES, SHA, PCLMULQDQ, ADX (nor APX's forms of them), and AVX-512's later parts (VBMI, VNNI, FP16 and the
  like): CPUID says they aren't there.
- AMX's TF32 and TRANSPOSE, which are deprecated; AVX10.2.
- 32-bit code, segments but for FS's and GS's bases, anything of ring 0. What
  the segment registers are can be read (`mov ax, cs`): `selectors` says it,
  and `limits` what `lsl` gives.
- Rounding of SSE's and AVX's arithmetic any other way than to the nearest,
  nor if an instruction of AVX-512's says so itself
  (conversions to integers round as they or MXCSR say), and MXCSR's flags but for the
  invalid operation's and the division by zero's.
- The x87's flags for what's inexact, denormal or too small; its sines and the
  like are a double's. `rcpps` and `rsqrtps` are nearer than a CPU's.
- Flags as they'd be at a fault, where the next instructions would have
  written over them: compiled code doesn't keep those.
- Code that changes itself is noticed when it goes on somewhere else, not at
  the next instruction.
- Only code and data below 4 GiB are fast. Addresses above work, interpreted.

## License

MIT
