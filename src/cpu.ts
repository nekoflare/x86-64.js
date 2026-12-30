// The CPU: its registers, and running a program's code, first as it's
// decoded (interpret.ts), then, what runs often, compiled to JavaScript
// or WebAssembly (translate.ts).
import { LONGEST, SELECTORS, decode } from "./decode.js";
import { Op } from "./insn.js";
import type { Insn } from "./insn.js";
import { createInterpreter } from "./interpret.js";
import type { CodePage } from "./interpret.js";
import { Own } from "./generate.js";
import { createMachine } from "./machine.js";
import { Access, FAULT, LOW_PAGES, PAGE, createMemory } from "./memory.js";
import type { Translate } from "./memory.js";
import { createSse } from "./sse.js";
import {
  ADDRESS,
  EGPR,
  CODE,
  ERROR,
  EXIT,
  Exit,
  FS_BASE,
  FUEL,
  GS_BASE,
  MXCSR,
  PC,
  STEP,
  WORDS,
} from "./state.js";
import { createTranslator } from "./translate.js";
import type { Region } from "./translate.js";
import { wasm } from "./wasm.js";
import type { WasmMemory } from "./wasm.js";
import { createX87 } from "./x87.js";

export type Options = {
  /**
   * Where programs' memory is: 4 KiB pages of this buffer (its part: 2 GiB at
   * the most), or of a `WebAssembly.Memory`'s, which mustn't grow then.
   */
  memory: ArrayBufferLike | WasmMemory;
  /**
   * What code that runs often is compiled to: JavaScript, if it isn't said.
   * WebAssembly is faster where there's an engine with multiple memories and
   * SIMD; `memory` has to be a `WebAssembly.Memory` for it.
   */
  backend?: "javascript" | "webassembly";
  byteOffset?: number;
  byteLength?: number;
  /**
   * Where the page numbered so (its address / 4096) is in the memory, in
   * bytes, for that kind of access; -1 if it can't be reached so. What it
   * said is kept until flush or flushAll.
   */
  translate: Translate;
  /**
   * CPUID's vendor (12 letters) and name (47 at the most). The vendor is
   * Intel's unless it's said: of one it doesn't know, glibc doesn't ask what
   * the CPU has, and takes it for less than x86-64-v3. That this is no such
   * CPU the name says, and the bit that's for hypervisors.
   */
  vendor?: string;
  name?: string;
  /**
   * Whether CPUID says there's AVX-512 (F, VL, BW, DQ, CD: x86-64-v4). It's
   * there whatever it says; but AVX2 is faster here, so programs that would do
   * with that, as glibc does, had better not be told.
   */
  avx512?: boolean;
  /**
   * Whether CPUID says there's APX: r16-r31, which `extended` has, three
   * operands, and the conditional instructions. It's there whatever it says;
   * who switches between programs that use it has to keep those registers.
   */
  apx?: boolean;
  /**
   * Whether CPUID says there's AMX: tiles, and matrices of bytes, of brain
   * floats, and of halves (complex ones, too). It's there whatever it says.
   */
  amx?: boolean;
  /**
   * What programs read of the segment registers (`mov ax, cs`), those that
   * aren't said being as Linux has them. They're of no other use here.
   */
  selectors?: { [name in "es" | "cs" | "ss" | "ds" | "fs" | "gs"]?: number };
  /**
   * The limits of other segments, by their selectors: `lsl` tells them. (Of
   * those in `selectors` it's 4 GiB.) Systems hide there which CPU it is:
   * Windows in 0x53's, Linux in 0x7b's.
   */
  limits?: { [selector: number]: number };
  /** The time stamp counter; by default, microseconds. */
  cycles?: () => number;
  /**
   * How often code runs before it's compiled (Infinity: it isn't; 0: at
   * once, and all of it, which is for tests). If it isn't said, it's what's
   * best for the backend.
   */
  threshold?: number;
  /**
   * For tests: how often every instruction is taken to have been left to the
   * interpreter by compiled code, which compiles it otherwise from some time on.
   */
  strays?: number;
};

/** How often code runs before it's compiled: WebAssembly is made, and made fast by the engine, in less time. */
const THRESHOLD = { javascript: 3000, webassembly: 500 };
/**
 * How much is compiled before more has to run more often for it, up to four
 * times: a program with so much of it (a compiler) has as much again that
 * runs just often enough, and the engine would be busy with that all the time.
 */
const MANY = { javascript: 500, webassembly: 2000 };
/** About how many instructions run between two looks at the clock. */
const QUANTUM = 100000;

type Page = CodePage & {
  readonly frame: number;
  /** What's kept of instructions on this page and the next, which `insns` doesn't have: one each, never run. */
  readonly split: Map<number, Insn>;
  /** What it was when it was looked at. */
  readonly bytes: Uint8Array;
  /** Other pages' instructions that end here. */
  readonly tails: { page: Page; at: number }[];
};

export type X86 = ReturnType<typeof createX86>;

export function createX86(options: Options) {
  const { memory } = options;
  const buffer = "buffer" in memory ? memory.buffer : memory;
  const byteOffset = options.byteOffset ?? 0;
  const byteLength = options.byteLength ?? buffer.byteLength - byteOffset;
  const backend = options.backend ?? "javascript";
  const threshold = options.threshold ?? THRESHOLD[backend];
  const many = MANY[backend];
  const web = backend === "webassembly" ? wasm() : null;
  if (web === undefined) throw new Error("there's no WebAssembly here");
  if (web !== null && !("buffer" in memory))
    throw new TypeError("WebAssembly needs a WebAssembly.Memory");
  // (What compiled code reaches of the CPU's own is in a memory of its own.)
  const own =
    web === null
      ? null
      : new web.Memory({ initial: Own.Size >> 16, maximum: Own.Size >> 16 });
  const words = (at: number, n: number): Int32Array | undefined =>
    own === null ? undefined : new Int32Array(own.buffer, at, n);
  const S = words(0, WORDS) ?? new Int32Array(WORDS);
  let compiled = 0;
  const M = createMemory(
    buffer,
    byteOffset,
    byteLength,
    options.translate,
    S,
    (frame) => drop(frame),
    words(Own.Read, LOW_PAGES),
    words(Own.Write, LOW_PAGES),
  );
  const given = options.selectors ?? {};
  const selectors = (["es", "cs", "ss", "ds", "fs", "gs"] as const).map(
    (name, n) => (given[name] ?? SELECTORS[n]) & 0xffff,
  );
  const limits = new Map<number, number>();
  for (const selector of selectors)
    if (selector > 3) limits.set(selector & 0xfffc, 0xffffffff);
  for (const [selector, limit] of Object.entries(options.limits ?? {}))
    limits.set(Number(selector) & 0xfffc, limit);
  const sse = createSse(S);
  const x87 = createX87(M);
  const I = createInterpreter(
    S,
    M,
    sse,
    x87,
    {
      vendor: options.vendor ?? "GenuineIntel",
      name: options.name ?? "x86-64.js",
      avx512: options.avx512 ?? false,
      apx: options.apx ?? false,
      amx: options.amx ?? false,
      // (What's compiled already takes no care of those.)
      widened: () => translator.forgetAll(),
      cs: selectors[1],
      ss: selectors[2],
      limits,
      cycles:
        options.cycles ??
        (() =>
          Math.floor(
            (globalThis as unknown as Clock).performance.now() * 1000,
          )),
    },
    threshold,
  );

  // ---------------------------------------------------- code

  const pages: (Page | undefined)[] = new Array(byteLength / PAGE);
  const window = new Uint8Array(2 * LONGEST);

  /** The instruction at an address of a page's. */
  function fetch(page: Page, lo: number, hi: number): Insn {
    const off = lo & 4095;
    const have = page.insns[off];
    const start = page.frame * PAGE + off;
    let i: Insn;
    if (off + LONGEST <= PAGE) i = decode(M.U8, start, selectors);
    else {
      const n = PAGE - off;
      window.fill(0);
      window.set(M.U8.subarray(start, start + n));
      i = decode(window, 0, selectors);
      if (i.len > n) {
        const at = (lo + n) | 0;
        const second = M.at(at, at === 0 ? hi + 1 : hi, Access.Exec);
        window.set(M.U8.subarray(second, second + LONGEST), n);
        i = decode(window, 0, selectors);
        i.second = second >>> 12;
        const next = pageAt(i.second);
        if (have === undefined) next.tails.push({ page, at: off });
      }
    }
    i.run = I.handler(i);
    i.strays = options.strays ?? 0;
    // (One on two pages is only itself while the second one is the same.)
    if (i.second < 0) page.insns[off] = i;
    return i;
  }
  function pageAt(frame: number): Page {
    const there = pages[frame];
    if (there !== undefined) return there;
    const page: Page = {
      frame,
      insns: new Array<Insn | undefined>(PAGE).fill(undefined),
      split: new Map(),
      bytes: M.U8.slice(frame * PAGE, (frame + 1) * PAGE),
      tails: [],
      live: true,
      fetch: (lo, hi) => fetch(page, lo, hi),
    };
    pages[frame] = page;
    M.watch(frame);
    return page;
  }
  /** The page an address is on. */
  const pageOf = (lo: number, hi: number): Page =>
    pageAt(M.at(lo, hi, Access.Exec) >>> 12);
  function splitAt(page: Page, off: number, i: Insn): Insn {
    const there = page.split.get(off);
    if (there === undefined) page.split.set(off, i);
    return there ?? i;
  }
  /** Whether it's vectors' code, as far as it goes straight on: that's slow until it's compiled. */
  function vectors(first: Insn): boolean {
    let all = 0;
    let some = 0;
    for (let i: Insn | null = first; i !== null && all < 32; i = i.then) {
      all++;
      if (i.op >= Op.XMov && i.op <= Op.VZero) some++;
    }
    return 4 * some > all;
  }
  /** What's known of a frame's code isn't so any more. */
  function drop(frame: number): void {
    const page = pages[frame];
    if (page === undefined) return;
    pages[frame] = undefined;
    page.live = false;
    for (const t of page.tails) t.page.insns[t.at] = undefined;
    translator.forget(frame);
  }

  const translator = createTranslator(
    S,
    M,
    sse,
    I,
    fetchAt,
    frameAt,
    threshold > 0,
    own === null
      ? null
      : createMachine(memory as WasmMemory, byteOffset, own, S, M, sse, I),
  );
  /** The frame of a page that can be run; -1 if it can't. */
  function frameAt(lo: number): number {
    try {
      return M.at(lo, 0, Access.Exec) >>> 12;
    } catch (e) {
      if (e !== FAULT) throw e;
      S[EXIT] = 0;
      return -1;
    }
  }
  /** The instruction at an address; null if it can't be read. */
  function fetchAt(lo: number, hi: number): Insn | null {
    try {
      const page = pageAt(M.at(lo, hi, Access.Exec) >>> 12);
      return page.insns[lo & 4095] ?? fetch(page, lo, hi);
    } catch (e) {
      if (e !== FAULT) throw e;
      S[EXIT] = 0;
      return null;
    }
  }

  // ---------------------------------------------------- running

  /**
   * Runs until something stops it, or until `done`, which is asked now and
   * then, says so.
   */
  function run(done: () => boolean): Exit {
    S[EXIT] = Exit.Interrupted;
    S[STEP] = 0;
    S[FUEL] = QUANTUM;
    try {
      return go(done);
    } catch (e) {
      if (e !== FAULT) throw e;
      return S[EXIT];
    }
  }
  /** (What catches is a function of its own: see `walk`.) */
  function go(done: () => boolean): Exit {
    for (;;) {
      if (S[FUEL] < 0) {
        if (done()) return Exit.Interrupted;
        S[FUEL] = QUANTUM;
      }
      const lo = S[PC];
      const hi = S[PC + 1];
      const page = pageOf(lo, hi);
      const i = page.insns[lo & 4095] ?? fetch(page, lo, hi);
      const place = i.second < 0 ? i : splitAt(page, lo & 4095, i);
      const region = place.region as Region | null;
      if (region !== null && S[STEP] === 0) {
        if (!region.dead && translator.fits(region, lo & -PAGE)) {
          translator.enter(region, lo);
          if (S[EXIT] !== 0) return S[EXIT];
          continue;
        }
        place.region = null;
        // (It was let go because it's worth compiling better: at once.)
        if (region.left <= 0) {
          place.level = region.level + 1;
          place.heat = threshold;
        }
        continue;
      }
      S[STEP] = 0;
      if (region === null && hi === 0 && ++place.heat > threshold) {
        if (compiled > many && !place.late && !vectors(i)) {
          place.late = true;
          place.heat = Math.floor(
            (1 - Math.min(4, compiled / many)) * threshold,
          );
          continue;
        }
        place.heat = 0;
        const made = translator.compile(lo, place.level);
        if (made !== null) {
          place.region = made;
          for (const pc of made.cuts) {
            const then = fetchAt(pc, 0);
            if (then === null || then.region !== null) continue;
            then.heat = threshold;
            then.late = true;
          }
          compiled++;
          continue;
        }
      }
      S[FUEL] -= 8;
      I.walk(page, i, lo, hi, pageOf);
    }
  }

  const reg = (at: number): number =>
    (S[at] >>> 0) + (S[at + 1] >>> 0) * 4294967296;
  const setReg = (at: number, v: number): void => {
    S[at] = v % 4294967296;
    S[at + 1] = Math.floor(v / 4294967296);
  };
  function reset(): void {
    S.fill(0);
    S[MXCSR] = 0x1f80;
    compiled = 0;
    x87.reset();
  }
  reset();

  return {
    /** rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15 and rip: two words each, the lower first. */
    registers: S.subarray(0, PC + 2),
    /** APX's r16-r31, the same way. */
    extended: S.subarray(EGPR, EGPR + 32),
    run,
    reset,
    /** What stopped it (Exit says of what): a number, an error code, an address. */
    get code(): number {
      return S[CODE];
    },
    get error(): number {
      return S[ERROR];
    },
    get address(): number {
      return reg(ADDRESS);
    },
    get pc(): number {
      return reg(PC);
    },
    set pc(v: number) {
      setReg(PC, v);
    },
    get flags(): number {
      return I.eflags();
    },
    set flags(v: number) {
      I.setEflags(v);
    },
    get fsBase(): number {
      return reg(FS_BASE);
    },
    set fsBase(v: number) {
      setReg(FS_BASE, v);
    },
    get gsBase(): number {
      return reg(GS_BASE);
    },
    set gsBase(v: number) {
      setReg(GS_BASE, v);
    },
    /** The FPU's and the vectors' registers, as FXSAVE64 has them (512 bytes, without the upper halves of AVX's), or XSAVE (832; 1088, with APX's; 2688, with AVX-512's; or 11008, with AMX's). */
    saveFp: (area: Uint8Array): void => I.save(area),
    restoreFp: (area: Uint8Array): void => I.restore(area),
    /** What translate said of a page (its number), or of all, isn't so any more. */
    flush(page: number): void {
      M.forget(page);
      translator.forgetEntries();
    },
    flushAll(): void {
      M.forgetAll();
      translator.forgetEntries();
    },
    /** The page at that offset of the memory was written by somebody else than this CPU's programs, and may be run. */
    wrote(offset: number): void {
      const page = pages[offset >>> 12];
      if (page === undefined) return;
      const at = page.frame * PAGE;
      for (let i = 0; i < PAGE; i++)
        if (M.U8[at + i] !== page.bytes[i]) return drop(page.frame);
    },
  };
}

type Clock = { performance: { now(): number } };
