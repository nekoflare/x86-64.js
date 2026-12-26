// How fast programs are here, compiled to JavaScript and to WebAssembly, next
// to the CPU itself: `node bench/bench.js [-v3] [name...]` (an x86-64 Linux with
// a C compiler). Each run is a process of its own, one at a time. What's told
// is the least time of a few, less what a run with nothing to do takes; that
// it's all still to be compiled is in it. What they print is compared.
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { run } from "../test/linux.js";

/** How often each is done: for about half a second here, a tenth of that there. */
const KERNELS = {
  fib: 160,
  sieve: 60,
  sha: 150,
  mix: 150,
  sort: 50,
  text: 100,
  machine: 120,
  mandelbrot: 40,
  bodies: 60,
  matrix: 250,
};
const BACKENDS = ["javascript", "webassembly"];
const RUNS = Number(process.env.RUNS ?? 3);
const self = fileURLToPath(import.meta.url);

if (process.argv[2] === "--one") {
  const [, , , backend, program, ...args] = process.argv;
  const from = performance.now();
  const r = run(program, args, { backend, size: 64 << 20 });
  const ms = performance.now() - from;
  if (r.why !== "exit") throw new Error(r.why);
  console.log(JSON.stringify({ ms, out: r.out.toString() }));
} else {
  const args = process.argv.slice(2);
  const v3 = args[0] === "-v3" && args.shift();
  const names = args.length ? args : Object.keys(KERNELS);
  const dir = mkdtempSync(`${tmpdir()}/x86-64-bench-`);
  process.on("exit", () => rmSync(dir, { recursive: true, force: true }));
  const program = `${dir}/kernels`;
  const source = fileURLToPath(new URL("kernels.c", import.meta.url));
  const flags = ["-O3", `-march=x86-64${v3 ? "-v3" : ""}`, "-static"];
  execFileSync("cc", [...flags, "-o", program, source, "-lm"]);

  const native = (...a) => {
    const from = process.hrtime.bigint();
    const { stdout } = spawnSync(program, a);
    const ms = Number(process.hrtime.bigint() - from) / 1e6;
    return { ms, out: stdout.toString() };
  };
  const here =
    (backend) =>
    (...a) =>
      JSON.parse(
        execFileSync(process.execPath, [self, "--one", backend, program, ...a]),
      );
  /** The least time of a few runs. */
  const least = (f, name, n, runs = RUNS) => {
    const all = Array.from({ length: runs }, () => f(name, String(n)));
    return { ms: Math.min(...all.map((r) => r.ms)), out: all[0].out };
  };
  const ways = {
    native,
    ...Object.fromEntries(BACKENDS.map((b) => [b, here(b)])),
  };
  const nothing = {};
  for (const [way, f] of Object.entries(ways))
    nothing[way] = least(f, "nothing", 0, way === "native" ? 20 : RUNS).ms;
  const cell = (s, n = 12) => String(s).padStart(n);
  console.log(
    `${cell("ms", 10)}${Object.keys(ways)
      .map((w) => cell(w))
      .join("")}${cell("js/native")}${cell("wasm/native")}${cell("js/wasm")}`,
  );
  const all = [[], [], []];
  for (const name of names) {
    const t = {};
    let out;
    for (const [way, f] of Object.entries(ways)) {
      const r = least(f, name, KERNELS[name]);
      t[way] = r.ms - nothing[way];
      out ??= r.out;
      if (r.out !== out)
        throw new Error(`${name}: ${way} has ${r.out}, not ${out}`);
    }
    const [n, j, w] = [t.native, t.javascript, t.webassembly];
    const ratios = [j / n, w / n, j / w];
    ratios.forEach((r, i) => all[i].push(Math.log(r)));
    console.log(
      `${cell(name, 10)}${[n, j, w].map((x) => cell(x.toFixed(1))).join("")}${ratios.map((r) => cell(`${r.toFixed(2)}x`)).join("")}`,
    );
  }
  const mean = all.map((l) =>
    Math.exp(l.reduce((a, b) => a + b, 0) / l.length),
  );
  console.log(
    `${cell("(mean)", 10)}${cell("", 36)}${mean.map((r) => cell(`${r.toFixed(2)}x`)).join("")}`,
  );
  console.log(
    `(a run with nothing to do: ${Object.entries(nothing)
      .map(([w, ms]) => `${w} ${ms.toFixed(1)}`)
      .join(", ")} ms)`,
  );
}
