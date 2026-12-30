// Runs snippets of APX's code for apx.js to compare with, as native.c does for
// others: on a CPU that has it, or QEMU's. r16-r31 aren't in what a signal's
// handler is told, so code of its own gets them there and back: a case is
// come to by way of `enter`, and left by way of `leave`.
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#define CODE 0x10000000ul
#define DATA 0x20000000ul
#define SHARED 0x30000000ul
#define PAGES 2
#define WINDOW (DATA + 0x2000 - 384)

struct test {
  uint64_t regs[32], rip, rflags;
  uint32_t signal;
  uint16_t length, at;
  uint64_t address;
  uint8_t code[96];
  uint8_t xmm[16][16];
  uint8_t memory[384];
};
_Static_assert(sizeof(struct test) == 1024, "struct test");

static struct test *const test = (struct test *)SHARED;
static const int where[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI, REG_R8, REG_R9, REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
extern char enter[], leave[];
#define EACH(f) f(16) f(17) f(18) f(19) f(20) f(21) f(22) f(23) f(24) f(25) f(26) f(27) f(28) f(29) f(30) f(31)
#define IN(n) "mov 0x30000000+8*" #n ", %r" #n "\n"
#define OUT(n) "mov %r" #n ", 0x30000000+8*" #n "\n"
__asm__(".text\n.globl enter, leave\nenter:\n" EACH(IN) "jmp *0x30001000\nleave:\n" EACH(OUT) "int3\n");

static void whole(int out, void *p, size_t n) {
  for (size_t done = 0; done < n;) {
    ssize_t r = out ? write(1, (char *)p + done, n - done) : read(0, (char *)p + done, n - done);
    if (r <= 0) _exit(out ? 1 : 0);
    done += r;
  }
}

static int leaving;
static void handler(int signal, siginfo_t *info, void *context) {
  ucontext_t *u = context;
  greg_t *r = u->uc_mcontext.gregs;
  uint8_t *fp = (uint8_t *)u->uc_mcontext.fpregs;
  if (signal != SIGUSR1 && !leaving) {
    for (int i = 0; i < 16; i++) test->regs[i] = r[where[i]];
    test->rip = r[REG_RIP];
    test->rflags = r[REG_EFL];
    test->signal = signal;
    test->address = signal == SIGSEGV ? (uint64_t)info->si_addr : 0;
    memcpy(test->xmm, fp + 160, 256);
    leaving = 1;
    r[REG_RIP] = (greg_t)leave;
    return;
  }
  if (leaving) {
    memcpy(test->memory, (void *)WINDOW, 384);
    whole(1, test, sizeof *test);
  }
  leaving = 0;
  whole(0, test, sizeof *test);
  memset((void *)DATA, 0, PAGES * 4096);
  memcpy((void *)WINDOW, test->memory, 384);
  memset((void *)CODE, 0xcc, 4096);
  memcpy((void *)(CODE + test->at), test->code, test->length);
  *(uint64_t *)(SHARED + 0x1000) = CODE + test->at;
  for (int i = 0; i < 16; i++) r[where[i]] = test->regs[i];
  r[REG_RIP] = (greg_t)enter;
  r[REG_EFL] = test->rflags;
  memcpy(fp + 160, test->xmm, 256);
}

int main(void) {
  int how = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
  mmap((void *)CODE, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, how, -1, 0);
  mmap((void *)DATA, PAGES * 4096, PROT_READ | PROT_WRITE, how, -1, 0);
  mmap((void *)SHARED, 2 * 4096, PROT_READ | PROT_WRITE, how, -1, 0);
  stack_t s = {.ss_sp = malloc(1 << 16), .ss_size = 1 << 16};
  sigaltstack(&s, 0);
  struct sigaction a = {.sa_sigaction = handler, .sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER};
  int signals[] = {SIGUSR1, SIGTRAP, SIGSEGV, SIGBUS, SIGFPE, SIGILL};
  for (int i = 0; i < 6; i++) sigaction(signals[i], &a, 0);
  raise(SIGUSR1);
  return 1;
}
