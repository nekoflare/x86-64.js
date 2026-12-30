# Changelog

## 0.4.0

- AVX-512 (F, VL, BW, DQ, CD), so programs for x86-64-v4 run. `avx512: true`
  has CPUID say so, too. `saveFp` and `restoreFp` take 2688 bytes with it.

## 0.3.1

- Faster with `backend: "webassembly"`: small loops that go on through memory
  look up the pages they're on all at once, and again only when one of them
  is another. Plain loops through arrays take about 30% less time.

## 0.3.0

- Faster in Firefox: it never optimized the interpreter's main loop, as that
  caught what ends it.
- With `backend: "webassembly"`, code is compiled after it ran 500 times
  instead of 3000, unless `threshold` says otherwise.
- Faster with `backend: "webassembly"`: arithmetic of floats and doubles is
  looked at for NaNs once for all that follows from it, pages are looked up
  once for more accesses, and flags stay in locals where code meets.
  Each lookup is less work, too, as are bytes and vectors that aren't aligned.
- Shifts by `cl` one after another, `mul` whose overflow is asked for and sums
  with a carry round a loop are compiled whole; they called the interpreter.
- `iretq`, with which Windows goes on after an exception.
- `mov` between `rax` and an address of 64 bits, with which Windows' drivers
  read the time. `translate` is asked for pages in the upper half of memory
  as well, where systems have their own.
- `lsl`, with which Windows finds out which CPU it's on: `limits` says what
  it gives.

## 0.2.1

- `mov` from a segment register, which Windows' exceptions need. What's in
  those is as on Linux, unless `selectors` says otherwise.

## 0.2.0

- `backend: "webassembly"` compiles what runs often to WebAssembly instead of
  JavaScript.
- `memory` may be a `WebAssembly.Memory`.
- `npm run bench` compares both with the CPU itself.

## 0.1.0

The first version.
