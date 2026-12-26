// Small programs of one kind of work each, by name, to be timed (bench.js):
// `kernels NAME N` does it N times over and prints what it came to.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;
static u64 seed = 88172645463325252ull;
static u64 next(void) { seed ^= seed << 13; seed ^= seed >> 7; return seed ^= seed << 17; }

// Calls and returns.
__attribute__((noinline)) static int fibonacci(int n) { return n < 2 ? n : fibonacci(n - 1) + fibonacci(n - 2); }
static double fib(int n) { double s = 0; while (n--) s += fibonacci(27); return s; }

// Bytes, far apart.
static double sieve(int n) {
  enum { M = 1000000 };
  static char s[M + 1];
  double all = 0;
  while (n--) {
    memset(s, 0, sizeof s);
    for (int i = 2; i <= M; i++) {
      if (s[i]) continue;
      all++;
      for (long k = (long)i * i; k <= M; k += i) s[k] = 1;
    }
  }
  return all;
}

// Rotations and sums of 32 bits: SHA-256's rounds.
static u32 rotate(u32 x, int n) { return x >> n | x << (32 - n); }
static double sha(int n) {
  static u32 k[64];
  u32 h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19}, w[64];
  for (int i = 0; i < 64; i++) k[i] = (u32)(fabs(sin(i + 1)) * 4294967296.0);
  for (int r = 0; r < n * 1000; r++) {
    for (int i = 0; i < 16; i++) w[i] = r * 16 + i;
    for (int i = 16; i < 64; i++)
      w[i] = w[i - 16] + w[i - 7] + (rotate(w[i - 15], 7) ^ rotate(w[i - 15], 18) ^ w[i - 15] >> 3) + (rotate(w[i - 2], 17) ^ rotate(w[i - 2], 19) ^ w[i - 2] >> 10);
    u32 a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], q = h[7];
    for (int i = 0; i < 64; i++) {
      u32 x = q + (rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      u32 y = (rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      q = g, g = f, f = e, e = d + x, d = c, c = b, b = a, a = x + y;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += q;
  }
  return h[0] ^ h[7];
}

// Products and shifts of 64 bits, no memory.
static double mix(int n) {
  u64 h = 14695981039346656037ull;
  for (long i = 0; i < n * 1000000l; i++) {
    h = (h ^ i) * 0xff51afd7ed558ccdull;
    h ^= h >> 32;
    h = h * 5 + 0x52dce729;
  }
  return h >> 12;
}

// 64-bit integers compared through a function's address.
static int order(const void *a, const void *b) { u64 x = *(u64 *)a, y = *(u64 *)b; return (x > y) - (x < y); }
static double sort(int n) {
  enum { M = 20000 };
  static u64 a[M];
  double s = 0;
  while (n--) {
    for (int i = 0; i < M; i++) a[i] = next();
    qsort(a, M, 8, order);
    s += a[M / 2] >> 40;
  }
  return s;
}

// Bytes one after another: words and lines of a text.
static double text(int n) {
  enum { M = 1 << 20 };
  static char t[M];
  for (int i = 0; i < M; i++) t[i] = "etaoin shrdlu\ncmfwyp vbgkjq xz  "[next() & 31];
  double s = 0;
  while (n--) {
    int words = 0, lines = 0, in = 0;
    for (int i = 0; i < M; i++) {
      char c = t[i];
      lines += c == '\n';
      if (c == ' ' || c == '\n') in = 0;
      else if (!in) in = 1, words++;
    }
    s += words + lines;
    t[(u32)words % M] ^= 1;
  }
  return s;
}

// A jump table: an interpreter's loop.
static double machine(int n) {
  static const unsigned char code[] = {0, 1, 2, 3, 4, 5, 6, 1, 2, 7};
  u64 a = 1, b = 2, c = 0;
  for (long i = 0, pc = 0; i < n * 1000000l; i++)
    switch (code[pc++]) {
      case 0: a += b; break;
      case 1: b ^= a << 3; break;
      case 2: c += a & 0xffff; break;
      case 3: a = a * 6364136223846793005ull + 1; break;
      case 4: b -= c; break;
      case 5: c = c >> 1 | c << 63; break;
      case 6: a ^= b >> 17; break;
      case 7: pc = 0;
    }
  return (a ^ b ^ c) >> 12;
}

// Doubles, one at a time, in registers.
static double mandelbrot(int n) {
  double all = 0;
  while (n--)
    for (int y = 0; y < 200; y++)
      for (int x = 0; x < 200; x++) {
        double a = x / 80. - 2, b = y / 100. - 1, r = 0, i = 0;
        int k = 0;
        while (k < 200 && r * r + i * i < 4) {
          double t = r * r - i * i + a;
          i = 2 * r * i + b, r = t, k++;
        }
        all += k;
      }
  return all;
}

// Doubles, roots and memory.
static double bodies(int n) {
  double p[5][3] = {{0, 0, 0}, {4.8, -1.1, -.1}, {8.3, 4.1, -.4}, {12.8, -15.1, -.2}, {15.3, -25.9, .1}}, v[5][3] = {{0}}, m[5] = {39.4, .03, .01, .001, .002};
  for (int i = 1; i < 5; i++) v[i][1] = sqrt(m[0] / fabs(p[i][0]));
  for (int s = 0; s < n * 10000; s++) {
    for (int i = 0; i < 5; i++)
      for (int j = i + 1; j < 5; j++) {
        double x = p[i][0] - p[j][0], y = p[i][1] - p[j][1], z = p[i][2] - p[j][2], q = x * x + y * y + z * z, g = .001 / (q * sqrt(q));
        v[i][0] -= x * m[j] * g, v[i][1] -= y * m[j] * g, v[i][2] -= z * m[j] * g;
        v[j][0] += x * m[i] * g, v[j][1] += y * m[i] * g, v[j][2] += z * m[i] * g;
      }
    for (int i = 0; i < 5; i++) for (int k = 0; k < 3; k++) p[i][k] += .001 * v[i][k];
  }
  return p[0][0] + p[1][1] + p[4][2];
}

// Floats in vectors, as compilers make them of a plain loop.
static double matrix(int n) {
  enum { M = 128 };
  static float a[M][M], b[M][M], c[M][M];
  for (int i = 0; i < M * M; i++) a[i / M][i % M] = i % 7 - 3, b[i / M][i % M] = i % 5 - 2;
  while (n--) {
    for (int i = 0; i < M; i++)
      for (int k = 0; k < M; k++)
        for (int j = 0; j < M; j++) c[i][j] += a[i][k] * b[k][j];
    a[n % M][n % 31] += 1;
  }
  double s = 0;
  for (int i = 0; i < M * M; i++) s += c[i / M][i % M];
  return s;
}

int main(int argc, char **argv) {
  static const struct { const char *name; double (*f)(int); } all[] = {
      {"fib", fib}, {"sieve", sieve}, {"sha", sha}, {"mix", mix}, {"sort", sort}, {"text", text}, {"machine", machine}, {"mandelbrot", mandelbrot}, {"bodies", bodies}, {"matrix", matrix}};
  for (unsigned i = 0; argc > 2 && i < sizeof all / sizeof *all; i++)
    if (!strcmp(argv[1], all[i].name)) printf("%.17g\n", all[i].f(atoi(argv[2])));
  return 0;
}
