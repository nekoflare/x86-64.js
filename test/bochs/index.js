// A CPU with AVX-512, for who has none: Bochs'. Cases are put on a disk, whose
// boot sector (boot.asm) starts what runs them (kernel.c), and are read from it
// again. It takes half a second, or a few for thousands.
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

/** A case's bytes: struct test, in kernel.c; and with AMX's tiles. */
export const SIZE = 3584;
export const TILED = 12288;
export const CODE = 0x10000000;
export const DATA = 0x20000000;
/** Where a case's memory ends: there's nothing after it. */
export const END = DATA + 0x2000;

/** Where a case's fields are. */
export const AT = {
  rip: 128,
  rflags: 136,
  vector: 144,
  length: 148,
  /** Whether its memory is in the middle of what there is, or at its end. */
  middle: 150,
  k: 192,
  mxcsr: 256,
  address: 264,
  code: 272,
  zmm: 512,
  memory: 2560,
  tiles: 3584,
};
const NAMES = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15"
  .split(" ")
  .map((name, n) => [name, 8 * n]);

/** What goes from the kernel to a case, and from whatever that fails at back. */
function entry() {
  const saved = ["rbx", "rbp", "r12", "r13", "r14", "r15"];
  const all = (n, f) => Array.from({ length: n }, (_, i) => f(i));
  const others = NAMES.filter(([name]) => name !== "rsp" && name !== "rdi");
  return [
    ".intel_syntax noprefix",
    ".globl enter",
    "enter:",
    ...saved.map((r) => `push ${r}`),
    "mov kernel_rsp[rip], rsp",
    ...all(32, (i) => `vmovdqu64 zmm${i}, [rdi + ${AT.zmm + 64 * i}]`),
    ...all(8, (i) => `kmovq k${i}, [rdi + ${AT.k + 8 * i}]`),
    `ldmxcsr [rdi + ${AT.mxcsr}]`,
    "lea rsp, frame[rip]",
    ...others.map(([r, at]) => `mov ${r}, [rdi + ${at}]`),
    "mov rdi, [rdi + 56]",
    "iretq",
    ".balign 16",
    ".globl stubs",
    "stubs:",
    // (Some exceptions have an error code, the others get one.)
    ...all(32, (i) => [
      ".balign 16",
      ...([8, 10, 11, 12, 13, 14, 17, 21].includes(i) ? [] : ["push 0"]),
      `push ${i}`,
      "jmp common",
    ]).flat(),
    "common:",
    "push rdi",
    "mov rdi, current[rip]",
    ...others.map(([r, at]) => `mov [rdi + ${at}], ${r}`),
    ...[
      ["mov [rdi + 56], rax", 1],
      [`mov [rdi + ${AT.vector}], eax`, 1],
      [`mov [rdi + ${AT.mxcsr + 4}], eax`, 1],
      [`mov [rdi + ${AT.rip}], rax`, 1],
      [`mov [rdi + ${AT.rflags}], rax`, 2],
      ["mov [rdi + 32], rax", 1],
    ].flatMap(([to, pops]) => [...Array(pops).fill("pop rax"), to]),
    "mov rax, cr2",
    `mov [rdi + ${AT.address}], rax`,
    ...all(32, (i) => `vmovdqu64 [rdi + ${AT.zmm + 64 * i}], zmm${i}`),
    ...all(8, (i) => `kmovq [rdi + ${AT.k + 8 * i}], k${i}`),
    `stmxcsr [rdi + ${AT.mxcsr}]`,
    "cld",
    "mov rsp, kernel_rsp[rip]",
    ...saved.reverse().map((r) => `pop ${r}`),
    "ret",
    '.section .note.GNU-stack, "", @progbits',
    "",
  ].join("\n");
}

const SHARE = "/usr/share/bochs";
/** Which Bochs: AMX is only in one that was built with `--enable-amx`, which distributions' may not be. */
const BOCHS = process.env.BOCHS ?? "bochs";
const TOOLS = [BOCHS, "nasm", "gcc", "ld", "objcopy", "script"];
const dirs = new Map();
/** Builds what's on the disk but the cases: "" if there's something missing. */
function build(tiled) {
  if (!dirs.has(tiled)) dirs.set(tiled, built(tiled));
  return dirs.get(tiled);
}
function built(tiled) {
  const there = (name) =>
    spawnSync("sh", ["-c", `command -v ${name}`]).status === 0;
  if (process.arch !== "x64" || process.platform !== "linux") return "";
  if (!TOOLS.every(there) || !fs.existsSync(`${SHARE}/BIOS-bochs-latest`))
    return "";
  const to = fs.mkdtempSync(`${tmpdir()}/x86-64-bochs-`);
  process.on("exit", () => fs.rmSync(to, { recursive: true, force: true }));
  const from = fileURLToPath(new URL(".", import.meta.url));
  const run = (name, ...args) =>
    execFileSync(name, args, { cwd: to, stdio: "pipe" });
  fs.writeFileSync(`${to}/entry.s`, entry());
  run("nasm", "-f", "bin", `${from}boot.asm`, "-o", "boot.bin");
  run(
    "gcc",
    ..."-O1 -ffreestanding -fno-pic -mno-red-zone -mgeneral-regs-only".split(
      " ",
    ),
    ..."-fno-stack-protector -fno-asynchronous-unwind-tables -c".split(" "),
    ...(tiled ? ["-DTILES"] : []),
    `${from}kernel.c`,
    "entry.s",
  );
  const link = ["--no-warn-rwx-segments", "-T", `${from}kernel.ld`];
  run("ld", ...link, "kernel.o", "entry.o", "-o", "kernel.elf");
  const bss = "--set-section-flags=.bss=alloc,load,contents";
  run("objcopy", "-O", "binary", bss, "kernel.elf", "kernel.bin");
  run("gcc", "-shared", "-fPIC", "-O1", `${from}align.c`, "-o", "align.so");
  return to;
}

let runs = 0;
/** What cases (SIZE bytes each, or TILED if it's a CPU with AMX) become on Bochs' CPU; null if there's no Bochs. */
export function bochs(cases, model = "corei7_skylake_x", features = "") {
  const tiled = model === "sapphire_rapids";
  const SIZE = tiled ? TILED : 3584;
  const dir = build(tiled);
  if (dir === "") return null;
  const COUNT = 2048 * 512;
  const image = `${dir}/disk-${runs}`;
  const settings = `${dir}/settings-${runs}`;
  const log = `${dir}/log-${runs++}`;
  // (Its size says what cylinders there are.)
  const cylinder = 16 * 63 * 512;
  const size = Math.ceil((COUNT + 512 + cases.length) / cylinder) * cylinder;
  const count = Buffer.alloc(512);
  count.writeUInt32LE(cases.length / SIZE);
  const f = fs.openSync(image, "w+");
  fs.ftruncateSync(f, size);
  for (const [bytes, at] of [
    [fs.readFileSync(`${dir}/boot.bin`), 0],
    [fs.readFileSync(`${dir}/kernel.bin`), 512],
    [count, COUNT],
    [cases, COUNT + 512],
  ])
    fs.writeSync(f, bytes, 0, bytes.length, at);
  fs.writeFileSync(
    settings,
    [
      "megs: 1024",
      `romimage: file=${SHARE}/BIOS-bochs-latest`,
      `vgaromimage: file=${SHARE}/VGABIOS-lgpl-latest.bin`,
      "ata0: enabled=1, ioaddr1=0x1f0, ioaddr2=0x3f0, irq=14",
      `ata0-master: type=disk, path=${image}, mode=flat`,
      "boot: disk",
      `cpu: model=${model}, count=1, ips=500000000, reset_on_triple_fault=0${features && `, add_features="${features}"`}`,
      "clock: sync=none",
      "display_library: term",
      `log: ${log}`,
      "panic: action=fatal",
      "error: action=ignore",
      "info: action=ignore",
      "",
    ].join("\n"),
  );
  // (It wants a terminal, of some size.)
  const command = `stty rows 50 cols 132; LD_PRELOAD=${dir}/align.so ${BOCHS} -q -f ${settings}`;
  const r = spawnSync("script", ["-qec", command, "/dev/null"], {
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 100000,
    maxBuffer: 1 << 28,
    env: { ...process.env, TERM: "xterm" },
  });
  const out = new Uint8Array(cases.length);
  fs.readSync(f, out, 0, out.length, COUNT + 512);
  fs.closeSync(f);
  // (Every case has another rip then, if it was run.)
  const v = new DataView(out.buffer);
  const done = v.getUint32(cases.length - SIZE + AT.vector, true) !== 0;
  if (r.error || !done) {
    const said = fs.existsSync(log) ? fs.readFileSync(log, "utf8") : "";
    throw new Error(`Bochs: ${r.error ?? r.status} ${said.slice(-1000)}`);
  }
  for (const name of [image, `${image}.lock`, settings, log])
    fs.rmSync(name, { force: true });
  return out;
}
