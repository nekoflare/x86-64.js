// Bochs 3.1, as distributions build it (with AVX), keeps its CPU where malloc
// says, aligned to 16 bytes, and reads it as if to 32. This is loaded before it.
#include <stddef.h>

extern void *__libc_memalign(size_t, size_t);
extern void *__libc_malloc(size_t);
void *malloc(size_t n) { return n >= 4096 ? __libc_memalign(64, n) : __libc_malloc(n); }
