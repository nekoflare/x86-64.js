// Where a CPU's state is, as 32-bit words of one array: what the
// interpreter and compiled code share.

/** rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15: two words each, the lower first. */
export const RAX = 0;
export const RCX = 1;
export const RDX = 2;
export const RBX = 3;
export const RSP = 4;
export const RBP = 5;
export const RSI = 6;
export const RDI = 7;
export const R11 = 11;

export const PC = 32;
/** The direction flag: 0, or 1. */
export const DIRECTION = 34;
/**
 * The status flags, as what they came of: a kind (0: they're in FLAG_A, as
 * EFLAGS has them), two operands and a result, two words each.
 */
export const FLAG_KIND = 35;
export const FLAG_A = 36;
export const FLAG_B = 38;
export const FLAG_R = 40;
export const FS_BASE = 42;
export const GS_BASE = 44;
export const MXCSR = 46;
/** EFLAGS' bits that do nothing, but stay as they're set (AC, ID). */
export const IDLE_FLAGS = 47;
/** Why it stopped (Exit), and what goes with that. */
export const EXIT = 48;
export const CODE = 49;
export const ERROR = 50;
export const ADDRESS = 51;
/** How much longer until somebody looks at the clock. */
export const FUEL = 53;
/** The upper half of what a helper gives back. */
export const UPPER = 54;
/** Compiled code stopped at an instruction that's for the interpreter. */
export const STEP = 55;
/** Which ymm registers' upper halves may be anything but 0: a bit each. */
export const UPPERS = 56;
/** The maps were told of a page since this was last 0. */
export const FRESH = 57;
/** How often pages may have gone elsewhere: what's kept of where one is holds for that only. */
export const ERA = 58;
/**
 * Which of zmm0-zmm15 may have anything above their 32 lower bytes: a bit each.
 * Whose isn't set, what's there in the state doesn't count: it's 0. So SSE's
 * instructions have nothing to do with it, and AVX's only make the bit 0.
 */
export const ZUPPERS = 59;
/** Something may have set those: until then nobody need look after them. */
export const WIDE = 60;
/**
 * The vector registers, four words each: xmm0-xmm15 (the lower halves of
 * ymm0-ymm15), two more for operands on their way, and from UPPER_HALF on
 * the same again for the upper halves. So what does something with a lane is
 * the same function for either.
 */
export const XMM = 64;
export const TEMP = 16;
export const TEMP2 = 17;
export const UPPER_HALF = 32;
/**
 * AVX-512's, by the same numbers: the upper 32 bytes of zmm0-zmm15, two each;
 * zmm16-zmm31, four each; and 16 for operands on their way (see evex.ts).
 */
export const ZHI = 64;
export const Z16 = 96;
export const ZTEMP = 160;
/** Its masks, k0-k7: two words each. */
export const KREG = XMM + 4 * 176;
/**
 * APX's r16-r31, as the first 16 are; and one no program names, which its
 * forms with a destination of their own are done in. (rip has been after r15
 * for whoever has `registers`, so they're elsewhere.)
 */
export const EGPR = KREG + 16;
export const GTEMP = 32;
/** AMX's TILECFG, as LDTILECFG has it (all 0: there is none), and its tiles, 16 rows of 16 words each. */
export const TILECFG = (EGPR + 34 + 15) & ~15;
export const TILES = TILECFG + 16;
export const WORDS = TILES + 8 * 256;
/** Where a general register's lower half is. */
export const wordOf = (r: number): number =>
  r < 16 ? 2 * r : EGPR - 32 + 2 * r;

/** Kinds of FLAG_KIND: those, with the operands' size (0-3: 1-8 bytes) above them. */
export const enum Kind {
  Packed,
  Add,
  Sub,
  /** A subtraction with a borrow: what's less than what can't be told by comparing. */
  Sbb,
  Logic,
  /** CF, which stays, is in the second operand. */
  Inc,
  Dec,
  /** CF and OF are in the second operand. */
  Shift,
}
export const KIND_SIZE = 4;

/** Why a CPU stopped. */
export enum Exit {
  /** It ran for as long as it was let. */
  Interrupted,
  /** It's at a syscall (`code` 0) or a sysenter (1), which its rip still points to. */
  Call,
  /** It can't reach memory: `address`, `code` being 1 to read, 2 to write, 4 to run. */
  Fault,
  /** An exception: `code` is its vector, `error` its error code. */
  Exception,
}
