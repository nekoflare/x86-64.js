// All there is on Bochs' machine: takes cases from the disk (index.js puts
// them there), runs each from the state it says, puts back what became of it,
// and turns the machine off. A case ends at an int3, or whatever it fails at.
#include <stdint.h>

#define CODE 0x10000000ul
#define DATA 0x20000000ul
/** Where a case's memory is: at the end of the two pages of data there are, or on both. */
#define WINDOW (DATA + (current->middle ? 0x1000 - 512 : 0x2000 - 1024))
#define COUNT 2048
#define ALL ((uint8_t *)0x1000000)

/** (entry.s, which index.js writes, knows where its fields are.) */
struct test {
  uint64_t regs[16], rip, rflags;
  uint32_t vector;
  uint16_t length, middle;
  uint64_t unused3[5];
  uint64_t k[8];
  uint32_t mxcsr, error;
  uint64_t address;
  uint8_t code[240];
  uint8_t zmm[32][64];
  uint8_t memory[1024];
#ifdef TILES
  /** AMX's: TILECFG and the tiles, as XSAVE has them. */
  uint8_t tiles[64 + 8192], unused4[448];
#endif
};
_Static_assert(sizeof(struct test) % 512 == 0, "struct test");
#define SECTORS (sizeof(struct test) / 512)

extern char stubs[];
void enter(struct test *);
struct test *current;
uint64_t kernel_rsp, frame[5];

static inline void outb(uint16_t p, uint8_t v) { __asm__ volatile("outb %0,%1" ::"a"(v), "Nd"(p)); }
static inline uint8_t inb(uint16_t p) {
  uint8_t v;
  __asm__ volatile("inb %1,%0" : "=a"(v) : "Nd"(p));
  return v;
}
static void copy(void *d, const void *s, uint64_t n) { __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n)::"memory"); }
static void fill(void *d, uint8_t v, uint64_t n) { __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(v) : "memory"); }

static void disk(uint32_t at, uint32_t n, uint8_t *p, int write) {
  while (n) {
    uint32_t k = n > 255 ? 255 : n;
    while (inb(0x1f7) & 0x80);
    outb(0x1f6, 0xe0 | at >> 24);
    outb(0x1f2, k);
    outb(0x1f3, at);
    outb(0x1f4, at >> 8);
    outb(0x1f5, at >> 16);
    outb(0x1f7, write ? 0x30 : 0x20);
    for (uint32_t i = 0; i < k; i++) {
      while ((inb(0x1f7) & 0x88) != 8);
      uint64_t words = 256;
      if (write) __asm__ volatile("rep outsw" : "+S"(p), "+c"(words) : "d"(0x1f0));
      else __asm__ volatile("rep insw" : "+D"(p), "+c"(words) : "d"(0x1f0) : "memory");
    }
    at += k;
    n -= k;
  }
  while (inb(0x1f7) & 0x80);
}

static uint64_t gdt[5] = {0, 0x00af9a000000ffff, 0x00cf92000000ffff};
static uint8_t tss[104] __attribute__((aligned(16)));
static uint64_t idt[64] __attribute__((aligned(16)));
static uint64_t table[512] __attribute__((aligned(4096)));
struct __attribute__((packed)) pointer {
  uint16_t limit;
  uint64_t base;
};

__attribute__((section(".start"))) void main(void) {
  // Whatever it fails at has a stack of its own: the case's rsp may be anything.
  uint64_t t = (uint64_t)tss;
  *(uint64_t *)(tss + 36) = 0x80000;
  gdt[3] = 0x0000890000000067 | (t & 0xffffff) << 16 | (t >> 24 & 0xff) << 56;
  gdt[4] = t >> 32;
  for (int i = 0; i < 32; i++) {
    uint64_t a = (uint64_t)stubs + 16 * i;
    idt[2 * i] = (a & 0xffff) | 0x08 << 16 | 1ull << 32 | 0x8eull << 40 | (a >> 16 & 0xffff) << 48;
    idt[2 * i + 1] = a >> 32;
  }
  struct pointer g = {39, (uint64_t)gdt}, d = {511, (uint64_t)idt};
  __asm__ volatile("lgdt %0; lidt %1; ltr %w2" ::"m"(g), "m"(d), "r"(0x18));
  // Of the data there are two pages, and nothing around them.
  table[0] = DATA | 3;
  table[1] = (DATA + 4096) | 3;
  ((uint64_t *)0x3000)[DATA >> 21] = (uint64_t)table | 3;
  __asm__ volatile("mov %%cr3,%%rax; mov %%rax,%%cr3" ::: "rax", "memory");
  disk(COUNT, 1, ALL, 0);
  uint32_t n = *(uint32_t *)ALL;
  disk(COUNT + 1, SECTORS * n, ALL, 0);
#ifdef TILES
  // XCR0: all that was there, and those.
  __asm__ volatile("xsetbv" ::"a"(0x600e7), "c"(0), "d"(0));
  static uint8_t area[11008] __attribute__((aligned(64)));
#endif
  for (uint32_t i = 0; i < n; i++) {
    current = (struct test *)ALL + i;
    fill((void *)CODE, 0xcc, 256);
    copy((void *)CODE, current->code, current->length);
    fill((void *)DATA, 0, 0x2000);
    copy((void *)WINDOW, current->memory, 1024);
    frame[0] = CODE;
    frame[1] = 8;
    frame[2] = (current->rflags & 0xcd5) | 2;
    frame[3] = current->regs[4];
    frame[4] = 0x10;
    // (Bochs 3.1 takes a page for there that isn't, once a store of vextract's with a
    // mask has failed at it across its beginning: until it forgets what it knew.)
    __asm__ volatile("mov %%cr3,%%rax; mov %%rax,%%cr3" ::: "rax", "memory");
#ifdef TILES
    *(uint64_t *)(area + 512) = 0x60000;
    copy(area + 2752, current->tiles, sizeof current->tiles);
    __asm__ volatile("xrstor64 %0" ::"m"(area), "a"(0x60000), "d"(0));
    enter(current);
    __asm__ volatile("xsave64 %0" : "+m"(area) : "a"(0x60000), "d"(0));
    copy(current->tiles, area + 2752, sizeof current->tiles);
#else
    enter(current);
#endif
    copy(current->memory, (void *)WINDOW, 1024);
  }
  disk(COUNT + 1, SECTORS * n, ALL, 1);
  for (const char *s = "Shutdown"; *s; s++) outb(0x8900, *s);
  for (;;) __asm__ volatile("hlt");
}
