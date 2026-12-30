// Bytes to instructions: 64-bit mode, x86-64-v3 (SSE4.2, AVX2, FMA, F16C,
// BMI2 and what else goes with those), and EVEX's of x86-64-v4 (AVX-512: F, VL,
// BW, DQ, CD), which evex.ts has a table of, and APX's. What isn't there decodes to
// Op.Invalid, which is #UD.
import { Tile } from "./amx.js";
import { Mask, bytesOf, formOf } from "./evex.js";
import { Alu, HIGH, IMM, MEM, Op, RIP, Shift } from "./insn.js";
import type { Insn } from "./insn.js";
import { Sse, Whole } from "./sseops.js";

/** The most bytes an instruction may be. */
export const LONGEST = 15;

const unset = (): void => {
  throw new Error("an instruction that was never prepared");
};

// Where the decoder is; b has LONGEST more bytes after p.
let b: Uint8Array;
let p = 0;
let rex = 0;
/** APX's bits, which registers have a fifth of: 4 of reg's, 2 of the index's, 1 of rm's (as REX has the fourth). */
let more = 0;

const byte = (): number => b[p++];
const sbyte = (): number => (b[p++] << 24) >> 24;
const word = (): number => {
  const v = b[p] | (b[p + 1] << 8);
  p += 2;
  return v;
};
const dword = (): number => {
  const v = b[p] | (b[p + 1] << 8) | (b[p + 2] << 16) | (b[p + 3] << 24);
  p += 4;
  return v;
};

/** The ModRM byte's fields, and what memory it says. */
let mod = 0;
let reg = 0;
let rm = 0;
/** The index's number, whatever it's of: a gather's 4 is a register too. */
let element = 0;
function modrm(i: Insn): void {
  const m = byte();
  mod = m >> 6;
  reg = (m >> 3) & 7;
  rm = m & 7;
  if (mod === 3) return;
  if (rm === 4) {
    const sib = byte();
    const index = ((sib >> 3) & 7) | ((rex & 2) << 2) | ((more & 2) << 3);
    i.scale = sib >> 6;
    element = index;
    i.index = index === 4 ? -1 : index;
    const base = sib & 7;
    if (base === 5 && mod === 0) i.disp = dword();
    else i.base = base | ((rex & 1) << 3) | ((more & 1) << 4);
  } else if (rm === 5 && mod === 0) {
    i.base = RIP;
    i.disp = dword();
  } else i.base = rm | ((rex & 1) << 3) | ((more & 1) << 4);
  if (mod === 1) i.disp = sbyte();
  else if (mod === 2) i.disp = dword();
}
/** A general register's number, as a byte's one of `size`. */
const general = (
  field: number,
  extended: number,
  further: number,
  size: number,
): number =>
  size === 1 && rex === 0 && field >= 4
    ? HIGH + field - 4
    : field | (extended !== 0 ? 8 : 0) | (further !== 0 ? 16 : 0);
const G = (size: number): number => general(reg, rex & 4, more & 4, size);
const E = (size: number): number =>
  mod === 3 ? general(rm, rex & 1, more & 1, size) : MEM;
/** The one an opcode's lowest bits say. */
const O = (c: number, size: number): number =>
  general(c & 7, rex & 1, more & 1, size);
/** xmm registers. */
const V = (): number => reg | ((rex & 4) << 1);
const W = (): number => (mod === 3 ? rm | ((rex & 1) << 3) : MEM);

/** An immediate of an instruction's size (4 bytes at the most, sign-extended). */
function immediate(i: Insn, size: number): void {
  i.imm = size === 1 ? sbyte() : size === 2 ? (word() << 16) >> 16 : dword();
  i.immHi = i.imm >> 31;
}

/** SSE's arithmetic, by opcode - 0x51: ps, then pd, ss and sd come after it. */
const ARITHMETIC: { [opcode: number]: Sse } = {
  0x51: Sse.Sqrtps,
  0x58: Sse.Addps,
  0x59: Sse.Mulps,
  0x5c: Sse.Subps,
  0x5d: Sse.Minps,
  0x5e: Sse.Divps,
  0x5f: Sse.Maxps,
};
/** Those with a 66 prefix, all of 16 bytes. */
const PACKED: { [opcode: number]: Sse } = {
  0x60: Sse.Punpcklbw,
  0x61: Sse.Punpcklwd,
  0x62: Sse.Punpckldq,
  0x63: Sse.Packsswb,
  0x64: Sse.Pcmpgtb,
  0x65: Sse.Pcmpgtw,
  0x66: Sse.Pcmpgtd,
  0x67: Sse.Packuswb,
  0x68: Sse.Punpckhbw,
  0x69: Sse.Punpckhwd,
  0x6a: Sse.Punpckhdq,
  0x6b: Sse.Packssdw,
  0x6c: Sse.Punpcklqdq,
  0x6d: Sse.Punpckhqdq,
  0x74: Sse.Pcmpeqb,
  0x75: Sse.Pcmpeqw,
  0x76: Sse.Pcmpeqd,
  0xd1: Sse.Psrlw,
  0xd2: Sse.Psrld,
  0xd3: Sse.Psrlq,
  0xd4: Sse.Paddq,
  0xd5: Sse.Pmullw,
  0xd8: Sse.Psubusb,
  0xd9: Sse.Psubusw,
  0xda: Sse.Pminub,
  0xdb: Sse.And,
  0xdc: Sse.Paddusb,
  0xdd: Sse.Paddusw,
  0xde: Sse.Pmaxub,
  0xdf: Sse.Andn,
  0xe0: Sse.Pavgb,
  0xe1: Sse.Psraw,
  0xe2: Sse.Psrad,
  0xe3: Sse.Pavgw,
  0xe4: Sse.Pmulhuw,
  0xe5: Sse.Pmulhw,
  0xe8: Sse.Psubsb,
  0xe9: Sse.Psubsw,
  0xea: Sse.Pminsw,
  0xeb: Sse.Or,
  0xec: Sse.Paddsb,
  0xed: Sse.Paddsw,
  0xee: Sse.Pmaxsw,
  0xef: Sse.Xor,
  0xf1: Sse.Psllw,
  0xf2: Sse.Pslld,
  0xf3: Sse.Psllq,
  0xf4: Sse.Pmuludq,
  0xf5: Sse.Pmaddwd,
  0xf6: Sse.Psadbw,
  0xf8: Sse.Psubb,
  0xf9: Sse.Psubw,
  0xfa: Sse.Psubd,
  0xfb: Sse.Psubq,
  0xfc: Sse.Paddb,
  0xfd: Sse.Paddw,
  0xfe: Sse.Paddd,
};
/** Shifts by an immediate: by opcode and ModRM's reg. */
const SHIFTS: { [key: number]: Sse } = {
  0x712: Sse.Psrlw,
  0x714: Sse.Psraw,
  0x716: Sse.Psllw,
  0x722: Sse.Psrld,
  0x724: Sse.Psrad,
  0x726: Sse.Pslld,
  0x732: Sse.Psrlq,
  0x733: Sse.Psrldq,
  0x736: Sse.Psllq,
  0x737: Sse.Pslldq,
};

/** What ES, CS, SS, DS, FS and GS are, by their numbers: as Linux's programs have them. */
export const SELECTORS: readonly number[] = [0, 0x33, 0x2b, 0, 0, 0];
let selectors = SELECTORS;

/** The instruction at `at`; LONGEST bytes are there. */
export function decode(
  bytes: Uint8Array,
  at: number,
  segments = SELECTORS,
): Insn {
  b = bytes;
  selectors = segments;
  p = at;
  rex = 0;
  more = 0;
  const i: Insn = {
    run: unset,
    quick: 0,
    len: 0,
    ran: 0,
    then: null,
    to: -1,
    target: null,
    home: null,
    era: 0,
    heat: 0,
    late: false,
    region: null,
    level: 0,
    op: Op.Invalid,
    size: 0,
    d: 0,
    s: 0,
    v: -1,
    vex: 0,
    aux: 0,
    base: -1,
    index: -1,
    scale: 0,
    disp: 0,
    seg: 0,
    a32: false,
    imm: 0,
    immHi: 0,
    rep: 0,
    second: -1,
    strays: 0,
    targets: null,
    apx: null,
    evex: null,
    mask: null,
  };
  let wide = false;
  let lock = false;
  let c = byte();
  prefixes: for (; p - at < LONGEST; c = byte()) {
    switch (c) {
      case 0x66:
        wide = true;
        continue;
      case 0x67:
        i.a32 = true;
        continue;
      case 0xf2:
        i.rep = 2;
        continue;
      case 0xf3:
        i.rep = 3;
        continue;
      case 0xf0:
        lock = true;
        continue;
      case 0x26:
      case 0x2e:
      case 0x36:
      case 0x3e:
        continue;
      case 0x64:
        i.seg = 1;
        continue;
      case 0x65:
        i.seg = 2;
        continue;
    }
    break prefixes;
  }
  if ((c & 0xf0) === 0x40) {
    rex = c;
    c = byte();
  } else if (c === 0xd5) {
    rex2(i, wide, wide || i.a32 || lock || i.rep !== 0);
    i.len = p - at;
    if (i.len > LONGEST || (lock && !lockable(i))) i.op = Op.Invalid;
    return i;
  }
  // The size of what isn't a byte.
  const v = rex & 8 ? 8 : wide ? 2 : 4;
  if (c === 0x0f) twoByte(i, wide, v);
  else if (c === 0xc4 || c === 0xc5) {
    if (!wide && !lock && i.rep === 0 && rex === 0) vex(i, c);
  } else if (c === 0x62) {
    if (!wide && !lock && i.rep === 0 && rex === 0) evex(i);
  } else oneByte(i, c, v, wide);
  i.len = p - at;
  // (Only what writes memory may be locked.)
  if (i.len > LONGEST || (lock && !lockable(i))) i.op = Op.Invalid;
  return i;
}

function lockable(i: Insn): boolean {
  switch (i.op) {
    case Op.Alu:
      return i.d === MEM && i.aux !== Alu.Cmp;
    case Op.Bt:
      return i.d === MEM && i.aux !== 0;
    case Op.Xadd:
    case Op.Cmpxchg:
    case Op.Cmpxchg8b:
    case Op.Cmpxchg16b:
    case Op.Inc:
    case Op.Dec:
    case Op.Not:
    case Op.Neg:
      return i.d === MEM;
    case Op.Xchg:
      return i.d === MEM || i.s === MEM;
  }
  return false;
}

function oneByte(i: Insn, c: number, v: number, wide: boolean): void {
  if (c < 0x40) {
    if ((c & 7) > 5) return;
    i.op = Op.Alu;
    i.aux = c >> 3;
    const size = (i.size = c & 1 ? v : 1);
    if ((c & 7) < 4) {
      modrm(i);
      i.d = c & 2 ? G(size) : E(size);
      i.s = c & 2 ? E(size) : G(size);
    } else {
      i.d = 0;
      i.s = IMM;
      immediate(i, size);
    }
    return;
  }
  if (c >= 0x50 && c < 0x60) {
    i.op = c < 0x58 ? Op.Push : Op.Pop;
    i.size = wide && !(rex & 8) ? 2 : 8;
    i.d = i.s = O(c, 8);
    return;
  }
  if (c >= 0x70 && c < 0x80) {
    i.op = Op.Jcc;
    i.aux = c & 15;
    i.imm = sbyte();
    return;
  }
  if (c >= 0x90 && c < 0x98) {
    const r = O(c, 8);
    if (r === 0) {
      i.op = Op.Nop;
      return;
    }
    i.op = Op.Xchg;
    i.size = v;
    i.d = 0;
    i.s = r;
    return;
  }
  if (c >= 0xb0 && c < 0xc0) {
    i.op = Op.Mov;
    i.size = c < 0xb8 ? 1 : v;
    i.d = O(c, i.size);
    i.s = IMM;
    if (i.size === 8) {
      i.imm = dword();
      i.immHi = dword();
    } else immediate(i, i.size);
    return;
  }
  if (c >= 0xd8 && c < 0xe0) {
    modrm(i);
    i.op = Op.X87;
    i.aux = ((c & 7) << 3) | reg;
    i.d = mod === 3 ? 0 : MEM;
    i.s = rm;
    return;
  }
  const size = c & 1 ? v : 1;
  switch (c) {
    case 0x63:
      modrm(i);
      i.op = Op.Movsx;
      i.size = v;
      i.aux = 4;
      i.d = G(v);
      i.s = E(4);
      return;
    case 0x68:
    case 0x6a:
      i.op = Op.Push;
      i.size = wide && !(rex & 8) ? 2 : 8;
      i.s = IMM;
      immediate(i, c === 0x6a ? 1 : i.size);
      return;
    case 0x69:
    case 0x6b:
      modrm(i);
      i.op = Op.Imul3;
      i.size = v;
      i.d = G(v);
      i.s = E(v);
      immediate(i, c === 0x6b ? 1 : v);
      return;
    case 0x80:
    case 0x81:
    case 0x83:
      modrm(i);
      i.op = Op.Alu;
      i.aux = reg;
      i.size = size;
      i.d = E(size);
      i.s = IMM;
      immediate(i, c === 0x81 ? size : 1);
      return;
    case 0x84:
    case 0x85:
    case 0x86:
    case 0x87:
      modrm(i);
      i.op = c < 0x86 ? Op.Test : Op.Xchg;
      i.size = size;
      i.d = E(size);
      i.s = G(size);
      return;
    case 0x88:
    case 0x89:
    case 0x8a:
    case 0x8b:
      modrm(i);
      i.op = Op.Mov;
      i.size = size;
      i.d = c & 2 ? G(size) : E(size);
      i.s = c & 2 ? E(size) : G(size);
      return;
    case 0x8c: {
      // From a segment register: those never change, so it's a number.
      modrm(i);
      const selector = selectors[reg & 7];
      if (selector === undefined) return;
      i.op = Op.Mov;
      i.size = mod === 3 ? v : 2;
      i.d = E(i.size);
      i.s = IMM;
      i.imm = selector;
      return;
    }
    case 0x8d:
      modrm(i);
      if (mod === 3) return;
      i.op = Op.Lea;
      i.size = v;
      i.seg = 0;
      i.d = G(v);
      return;
    case 0x8f:
      modrm(i);
      if (reg !== 0) return;
      i.op = Op.Pop;
      i.size = wide && !(rex & 8) ? 2 : 8;
      i.d = E(i.size);
      return;
    case 0x98:
    case 0x99:
      i.op = c === 0x98 ? Op.Cbw : Op.Cwd;
      i.size = v;
      return;
    case 0x9b:
      // (fwait: no exceptions are ever unmasked.)
      i.op = Op.Nop;
      return;
    case 0x9c:
    case 0x9d:
      i.op = c === 0x9c ? Op.Pushf : Op.Popf;
      i.size = wide && !(rex & 8) ? 2 : 8;
      return;
    case 0x9e:
      i.op = Op.Sahf;
      return;
    case 0x9f:
      i.op = Op.Lahf;
      return;
    case 0xa0:
    case 0xa1:
    case 0xa2:
    case 0xa3: {
      i.disp = dword();
      i.size = size;
      const above = i.a32 ? i.disp >> 31 : dword();
      if (above !== i.disp >> 31) {
        // (An address of 8 bytes, which doesn't fit disp.)
        i.op = Op.MovFar;
        i.immHi = above;
        i.aux = c & 2;
        return;
      }
      i.op = Op.Mov;
      i.d = c & 2 ? MEM : 0;
      i.s = c & 2 ? 0 : MEM;
      return;
    }
    case 0xa4:
    case 0xa5:
      i.op = Op.Movs;
      i.size = size;
      return;
    case 0xa6:
    case 0xa7:
      i.op = Op.Cmps;
      i.size = size;
      return;
    case 0xa8:
    case 0xa9:
      i.op = Op.Test;
      i.size = size;
      i.d = 0;
      i.s = IMM;
      immediate(i, size);
      return;
    case 0xaa:
    case 0xab:
      i.op = Op.Stos;
      i.size = size;
      return;
    case 0xac:
    case 0xad:
      i.op = Op.Lods;
      i.size = size;
      return;
    case 0xae:
    case 0xaf:
      i.op = Op.Scas;
      i.size = size;
      return;
    case 0xc0:
    case 0xc1:
    case 0xd0:
    case 0xd1:
    case 0xd2:
    case 0xd3:
      modrm(i);
      i.op = Op.Shift;
      i.aux = reg;
      i.size = size;
      i.d = E(size);
      if (c >= 0xd2) i.s = 1;
      else {
        i.s = IMM;
        i.imm = (c < 0xd0 ? byte() : 1) & (size === 8 ? 63 : 31);
      }
      return;
    case 0xc2:
      i.op = Op.Ret;
      i.imm = word();
      return;
    case 0xc3:
      i.op = Op.Ret;
      return;
    case 0xc6:
    case 0xc7:
      modrm(i);
      if (reg !== 0) return;
      i.op = Op.Mov;
      i.size = size;
      i.d = E(size);
      i.s = IMM;
      immediate(i, size);
      return;
    case 0xc8:
      i.op = Op.Enter;
      i.imm = word();
      i.aux = byte() & 31;
      return;
    case 0xc9:
      i.op = Op.Leave;
      return;
    case 0xcc:
      i.op = Op.Trap;
      i.aux = 3;
      return;
    case 0xcd:
      byte();
      i.op = Op.Trap;
      i.aux = 13;
      return;
    case 0xcf:
      // (`iretd` would go to 32-bit code, or below 4 GiB: nobody has that.)
      if (v !== 8) return;
      i.op = Op.Iret;
      return;
    case 0xd7:
      i.op = Op.Xlat;
      return;
    case 0xe0:
    case 0xe1:
    case 0xe2:
    case 0xe3:
      i.op = Op.Loop;
      i.aux = c & 3;
      i.imm = sbyte();
      return;
    case 0xe8:
    case 0xe9:
      i.op = c === 0xe8 ? Op.Call : Op.Jmp;
      i.imm = dword();
      return;
    case 0xeb:
      i.op = Op.Jmp;
      i.imm = sbyte();
      return;
    case 0xf4:
      i.op = Op.Trap;
      i.aux = 13;
      return;
    case 0xf5:
    case 0xf8:
    case 0xf9:
    case 0xfc:
    case 0xfd:
      i.op = Op.Flag;
      i.aux = c;
      return;
    case 0xf6:
    case 0xf7:
      modrm(i);
      i.size = size;
      i.d = i.s = E(size);
      if (reg < 2) {
        i.op = Op.Test;
        i.s = IMM;
        immediate(i, size);
      } else
        i.op = [Op.Not, Op.Neg, Op.Mul, Op.Imul1, Op.Div, Op.Idiv][reg - 2];
      return;
    case 0xfe:
    case 0xff:
      modrm(i);
      i.size = size;
      if (reg < 2) {
        i.op = reg === 0 ? Op.Inc : Op.Dec;
        i.d = E(size);
      } else if (c === 0xff && (reg === 2 || reg === 4)) {
        i.op = reg === 2 ? Op.CallInd : Op.JmpInd;
        i.size = 8;
        i.s = E(8);
      } else if (c === 0xff && reg === 6) {
        i.op = Op.Push;
        i.size = wide && !(rex & 8) ? 2 : 8;
        i.s = E(8);
      }
      return;
  }
}

function twoByte(i: Insn, wide: boolean, v: number): void {
  const c = byte();
  const g = rex & 8 ? 8 : 4;
  // 0 none, 1 66, 2 F3, 3 F2: as SSE's tables have them (ps, pd, ss, sd).
  const prefix = i.rep === 3 ? 2 : i.rep === 2 ? 3 : wide ? 1 : 0;
  const sse = (op: Sse, size: number, d = V(), s = W()): void => {
    i.op = Op.Sse;
    i.aux = op;
    i.size = size;
    i.d = d;
    i.s = s;
  };
  if ((c & 0xf0) === 0x40) {
    modrm(i);
    i.op = Op.Cmov;
    i.aux = c & 15;
    i.size = v;
    i.d = G(v);
    i.s = E(v);
    return;
  }
  if ((c & 0xf0) === 0x80) {
    i.op = Op.Jcc;
    i.aux = c & 15;
    i.imm = dword();
    return;
  }
  if ((c & 0xf0) === 0x90) {
    modrm(i);
    i.op = Op.Setcc;
    i.aux = c & 15;
    i.size = 1;
    i.d = E(1);
    return;
  }
  if (c >= 0xc8 && c < 0xd0) {
    i.op = Op.Bswap;
    i.size = v;
    i.d = O(c, 8);
    return;
  }
  const arithmetic = ARITHMETIC[c];
  if (arithmetic !== undefined) {
    modrm(i);
    return sse(arithmetic + prefix, [16, 16, 4, 8][prefix]);
  }
  const packed = PACKED[c];
  if (packed !== undefined) {
    modrm(i);
    if (prefix === 1) sse(packed, 16);
    return;
  }
  switch (c) {
    case 0x05:
      i.op = Op.Syscall;
      return;
    case 0x34:
      i.op = Op.Sysenter;
      return;
    case 0x38:
      return threeByte38(i, byte(), prefix, wide, v);
    case 0x3a:
      return threeByte3a(i, byte(), prefix);
    case 0x01:
      modrm(i);
      if (mod === 3 && reg === 2 && rm === 0 && prefix === 0) i.op = Op.Xgetbv;
      return;
    case 0x7c:
    case 0x7d:
    case 0xd0:
      modrm(i);
      if (!(prefix & 1)) return;
      return sse(
        (c === 0x7c ? Sse.Haddps : c === 0x7d ? Sse.Hsubps : Sse.Addsubps) +
          (prefix === 1 ? 1 : 0),
        16,
      );
    case 0xf0:
      modrm(i);
      if (prefix !== 3 || mod === 3) return;
      i.op = Op.XMov;
      i.size = 16;
      i.d = V();
      i.s = MEM;
      return;
    case 0xb8:
      modrm(i);
      if (prefix !== 2) return;
      i.op = Op.Popcnt;
      i.size = v;
      i.d = G(v);
      i.s = E(v);
      return;
    case 0x0d:
    case 0x18:
    case 0x19:
    case 0x1a:
    case 0x1b:
    case 0x1c:
    case 0x1d:
    case 0x1e:
    case 0x1f:
      modrm(i);
      i.op = Op.Nop;
      return;
    case 0x31:
      i.op = Op.Rdtsc;
      return;
    case 0xa2:
      i.op = Op.Cpuid;
      return;
    case 0x03:
      modrm(i);
      i.op = Op.Lsl;
      i.size = v;
      i.d = G(v);
      i.s = E(2);
      return;

    // ---------------------------------------------------- moving xmm registers
    case 0x10:
    case 0x11: {
      modrm(i);
      const store = c === 0x11;
      const [d, s] = store ? [W(), V()] : [V(), W()];
      i.d = d;
      i.s = s;
      if (prefix < 2) i.op = Op.XMov;
      else i.op = mod === 3 ? Op.XMerge : store ? Op.XStore : Op.XLoad;
      i.size = [16, 16, 4, 8][prefix];
      // (Floating point, for whoever moves it as such.)
      if (i.op === Op.XLoad) i.aux = 1;
      i.imm = 1;
      return;
    }
    case 0x12:
    case 0x13:
    case 0x16:
    case 0x17:
      modrm(i);
      if (!(c & 1) && prefix === 2)
        return sse(c === 0x12 ? Sse.Movsldup : Sse.Movshdup, 16);
      if (c === 0x12 && prefix === 3) return sse(Sse.Movddup, 8);
      if (prefix > 1 || (mod === 3 && (prefix === 1 || c & 1))) return;
      i.op = c & 1 ? Op.XStoreHalf : Op.XLoadHalf;
      i.aux = c & 4 ? 1 : 0;
      i.size = 8;
      i.d = c & 1 ? MEM : V();
      i.s = c & 1 ? V() : W();
      return;
    case 0x28:
    case 0x29:
    case 0x2b:
      modrm(i);
      if (prefix > 1 || (c === 0x2b && mod === 3)) return;
      i.op = Op.XMov;
      i.size = 16;
      i.aux = 1;
      i.imm = 1;
      i.d = c === 0x28 ? V() : W();
      i.s = c === 0x28 ? W() : V();
      return;
    case 0x6f:
    case 0x7f:
    case 0xe7:
      modrm(i);
      if (prefix === 0 || prefix === 3) return;
      if (c === 0xe7 && (prefix !== 1 || mod === 3)) return;
      i.op = Op.XMov;
      i.size = 16;
      i.aux = prefix === 1 ? 1 : 0;
      i.d = c === 0x6f ? V() : W();
      i.s = c === 0x6f ? W() : V();
      return;
    case 0x6e:
      modrm(i);
      if (prefix !== 1) return;
      i.op = Op.XFromG;
      i.size = g;
      i.d = V();
      i.s = E(g);
      return;
    case 0x7e:
      modrm(i);
      if (prefix === 1) {
        i.op = Op.XToG;
        i.size = g;
        i.d = E(g);
        i.s = V();
      } else if (prefix === 2) {
        i.op = Op.XLoad;
        i.size = 8;
        i.d = V();
        i.s = W();
      }
      return;
    case 0xd6:
      modrm(i);
      if (prefix !== 1) return;
      i.op = mod === 3 ? Op.XLoad : Op.XStore;
      i.size = 8;
      i.d = W();
      i.s = V();
      return;
    case 0xf7:
      modrm(i);
      if (prefix !== 1 || mod !== 3) return;
      i.op = Op.Maskmov;
      i.d = V();
      i.s = W();
      return;

    // ---------------------------------------------------- SSE's others
    case 0x14:
    case 0x15:
      modrm(i);
      if (prefix > 1) return;
      return sse(
        c === 0x14
          ? prefix
            ? Sse.Unpcklpd
            : Sse.Unpcklps
          : prefix
            ? Sse.Unpckhpd
            : Sse.Unpckhps,
        16,
      );
    case 0x2a:
      modrm(i);
      if (prefix < 2) return;
      i.op = Op.XFromInt;
      i.size = g;
      i.aux = prefix === 2 ? 4 : 8;
      i.d = V();
      i.s = E(g);
      return;
    case 0x2c:
    case 0x2d:
      modrm(i);
      if (prefix < 2) return;
      i.op = Op.XToInt;
      i.size = g;
      i.aux = prefix === 2 ? 4 : 8;
      i.imm = c === 0x2c ? 1 : 0;
      i.d = G(g);
      i.s = W();
      return;
    case 0x2e:
    case 0x2f:
      modrm(i);
      if (prefix > 1) return;
      i.op = Op.XComi;
      i.size = prefix ? 8 : 4;
      i.aux = c === 0x2e ? 1 : 0;
      i.d = V();
      i.s = W();
      return;
    case 0x50:
    case 0xd7:
      modrm(i);
      if (mod !== 3 || prefix > 1 || (c === 0xd7 && prefix !== 1)) return;
      i.op = Op.XMask;
      i.size = 4;
      i.aux = c === 0xd7 ? 2 : prefix;
      i.d = G(4);
      i.s = W();
      return;
    case 0x52:
    case 0x53:
      modrm(i);
      if (prefix & 1) return;
      return sse(
        (c === 0x52 ? Sse.Rsqrtps : Sse.Rcpps) + (prefix >> 1),
        prefix ? 4 : 16,
      );
    case 0x54:
    case 0x55:
    case 0x56:
    case 0x57:
      modrm(i);
      if (prefix > 1) return;
      return sse([Sse.And, Sse.Andn, Sse.Or, Sse.Xor][c & 3], 16);
    case 0x5a:
      modrm(i);
      return sse(
        [Sse.Cvtps2pd, Sse.Cvtpd2ps, Sse.Cvtss2sd, Sse.Cvtsd2ss][prefix],
        [8, 16, 4, 8][prefix],
      );
    case 0x5b:
      modrm(i);
      if (prefix === 3) return;
      return sse([Sse.Cvtdq2ps, Sse.Cvtps2dq, Sse.Cvttps2dq][prefix], 16);
    case 0xe6:
      modrm(i);
      if (prefix === 0) return;
      return sse(
        [Sse.Cvttpd2dq, Sse.Cvtdq2pd, Sse.Cvtpd2dq][prefix - 1],
        prefix === 2 ? 8 : 16,
      );
    case 0x70:
      modrm(i);
      i.imm = byte();
      if (prefix === 0) return;
      return sse([Sse.Pshufd, Sse.Pshufhw, Sse.Pshuflw][prefix - 1], 16);
    case 0xc2:
      modrm(i);
      i.imm = byte();
      return sse(Sse.Cmpps + prefix, [16, 16, 4, 8][prefix]);
    case 0xc6:
      modrm(i);
      i.imm = byte();
      if (prefix > 1) return;
      return sse(prefix ? Sse.Shufpd : Sse.Shufps, 16);
    case 0x71:
    case 0x72:
    case 0x73: {
      modrm(i);
      i.imm = byte();
      const shift = SHIFTS[(c << 4) | reg];
      if (prefix !== 1 || mod !== 3 || shift === undefined) return;
      return sse(shift, 16, W(), IMM);
    }
    case 0xc4:
    case 0xc5:
      modrm(i);
      i.imm = byte() & 7;
      if (prefix !== 1 || (c === 0xc5 && mod !== 3)) return;
      i.op = c === 0xc4 ? Op.Pinsrw : Op.Pextrw;
      i.size = c === 0xc4 ? 2 : 4;
      i.d = c === 0xc4 ? V() : G(4);
      i.s = c === 0xc4 ? (mod === 3 ? E(4) : MEM) : W();
      return;
    case 0xc3:
      modrm(i);
      if (prefix !== 0 || mod === 3) return;
      i.op = Op.Mov;
      i.size = g;
      i.d = MEM;
      i.s = G(g);
      return;
    case 0xae:
      modrm(i);
      if (mod === 3) {
        // lfence, mfence, sfence
        if (reg >= 5 && prefix === 0) i.op = Op.Nop;
      } else if (prefix === 0) {
        i.d = i.s = MEM;
        i.size = 4;
        if (reg < 6)
          i.op = [
            Op.Fxsave,
            Op.Fxrstor,
            Op.Ldmxcsr,
            Op.Stmxcsr,
            Op.Xsave,
            Op.Xrstor,
          ][reg];
        else if (reg === 7) i.op = Op.Nop; // clflush
      }
      return;

    // ---------------------------------------------------- integers
    case 0xa3:
    case 0xab:
    case 0xb3:
    case 0xbb:
      modrm(i);
      i.op = Op.Bt;
      i.aux = (c >> 3) & 3;
      i.size = v;
      i.d = E(v);
      i.s = G(v);
      return;
    case 0xba:
      modrm(i);
      i.imm = byte() & (v * 8 - 1);
      if (reg < 4) return;
      i.op = Op.Bt;
      i.aux = reg & 3;
      i.size = v;
      i.d = E(v);
      i.s = IMM;
      return;
    case 0xa4:
    case 0xa5:
    case 0xac:
    case 0xad:
      modrm(i);
      i.op = c < 0xa8 ? Op.Shld : Op.Shrd;
      i.size = v;
      i.aux = c & 1;
      i.d = E(v);
      i.s = G(v);
      if (!(c & 1)) i.imm = byte() & (v === 8 ? 63 : 31);
      return;
    case 0xaf:
      modrm(i);
      i.op = Op.Imul2;
      i.size = v;
      i.d = G(v);
      i.s = E(v);
      return;
    case 0xb0:
    case 0xb1:
    case 0xc0:
    case 0xc1: {
      const size = c & 1 ? v : 1;
      modrm(i);
      i.op = c < 0xc0 ? Op.Cmpxchg : Op.Xadd;
      i.size = size;
      i.d = E(size);
      i.s = G(size);
      return;
    }
    case 0xb6:
    case 0xb7:
    case 0xbe:
    case 0xbf:
      modrm(i);
      i.op = c < 0xb8 ? Op.Movzx : Op.Movsx;
      i.size = v;
      i.aux = c & 1 ? 2 : 1;
      i.d = G(v);
      i.s = E(i.aux);
      return;
    case 0xbc:
    case 0xbd:
      modrm(i);
      i.op =
        c === 0xbc
          ? prefix === 2
            ? Op.Tzcnt
            : Op.Bsf
          : prefix === 2
            ? Op.Lzcnt
            : Op.Bsr;
      i.size = v;
      i.d = G(v);
      i.s = E(v);
      return;
    case 0xc7:
      modrm(i);
      if (mod === 3) return;
      i.d = MEM;
      if (reg === 1) {
        i.op = rex & 8 ? Op.Cmpxchg16b : Op.Cmpxchg8b;
        i.size = rex & 8 ? 16 : 8;
      } else if (reg === 4 && prefix === 0) {
        i.op = Op.Xsave;
        i.aux = 1;
      }
      return;
  }
}

// ---------------------------------------------------- 0F 38 and 0F 3A, with VEX or without

/** 66 0F 38's that take all 16 bytes, by opcode. */
const MAP38: { [opcode: number]: Sse } = {
  0x00: Sse.Pshufb,
  0x01: Sse.Phaddw,
  0x02: Sse.Phaddd,
  0x03: Sse.Phaddsw,
  0x04: Sse.Pmaddubsw,
  0x05: Sse.Phsubw,
  0x06: Sse.Phsubd,
  0x07: Sse.Phsubsw,
  0x08: Sse.Psignb,
  0x09: Sse.Psignw,
  0x0a: Sse.Psignd,
  0x0b: Sse.Pmulhrsw,
  0x1c: Sse.Pabsb,
  0x1d: Sse.Pabsw,
  0x1e: Sse.Pabsd,
  0x28: Sse.Pmuldq,
  0x29: Sse.Pcmpeqq,
  0x2b: Sse.Packusdw,
  0x37: Sse.Pcmpgtq,
  0x38: Sse.Pminsb,
  0x39: Sse.Pminsd,
  0x3a: Sse.Pminuw,
  0x3b: Sse.Pminud,
  0x3c: Sse.Pmaxsb,
  0x3d: Sse.Pmaxsd,
  0x3e: Sse.Pmaxuw,
  0x3f: Sse.Pmaxud,
  0x40: Sse.Pmulld,
  0x41: Sse.Phminposuw,
};
/** pmovsx and pmovzx's: how many bytes 16 are made of. */
const EXTENDED = [8, 4, 2, 8, 4, 8];
/** 66 0F 3A's, with an immediate. */
const MAP3A: { [opcode: number]: Sse } = {
  0x08: Sse.Roundps,
  0x09: Sse.Roundpd,
  0x0a: Sse.Roundss,
  0x0b: Sse.Roundsd,
  0x0c: Sse.Blendps,
  0x0d: Sse.Blendpd,
  0x0e: Sse.Pblendw,
  0x0f: Sse.Palignr,
  0x21: Sse.Insertps,
  0x40: Sse.Dpps,
  0x41: Sse.Dppd,
  0x42: Sse.Mpsadbw,
};

function threeByte38(
  i: Insn,
  c: number,
  prefix: number,
  wide: boolean,
  v: number,
): void {
  modrm(i);
  if (c === 0xf0 || c === 0xf1) {
    if (i.vex !== 0) return;
    if (prefix === 3) {
      // (The source's size; the destination's is 4 or 8.)
      i.op = Op.Crc32;
      i.size = c === 0xf0 ? 1 : wide ? 2 : v;
      i.aux = rex & 8 ? 8 : 4;
      i.d = G(i.aux);
      i.s = E(i.size);
    } else if (prefix < 2 && mod !== 3) {
      i.op = Op.Movbe;
      i.size = v;
      i.d = c === 0xf0 ? G(v) : MEM;
      i.s = c === 0xf0 ? MEM : G(v);
    }
    return;
  }
  if (prefix !== 1) return;
  i.d = V();
  i.s = W();
  i.size = 16;
  const op = MAP38[c];
  if (op !== undefined) {
    i.op = Op.Sse;
    i.aux = op;
  } else if (c === 0x10 || c === 0x14 || c === 0x15) {
    // (xmm0 says which; with VEX these are in the other map.)
    if (i.vex !== 0) return;
    i.op = Op.Sse;
    i.aux =
      c === 0x10 ? Sse.Pblendvb : c === 0x14 ? Sse.Blendvps : Sse.Blendvpd;
  } else if (c === 0x17) i.op = Op.XTest;
  else if (c >= 0x20 && c < 0x36 && (c & 15) < 6) {
    i.op = Op.Sse;
    i.aux = (c < 0x30 ? Sse.Pmovsxbw : Sse.Pmovzxbw) + (c & 15);
    i.size = EXTENDED[c & 15];
  } else if (c === 0x2a && mod !== 3) {
    i.op = Op.XMov;
    i.aux = 1;
  }
}

function threeByte3a(i: Insn, c: number, prefix: number): void {
  modrm(i);
  i.imm = byte();
  if (prefix !== 1) return;
  i.d = V();
  i.s = W();
  i.size = 16;
  const op = MAP3A[c];
  if (op !== undefined) {
    i.op = Op.Sse;
    i.aux = op;
    if (op === Sse.Roundss) i.size = 4;
    else if (op === Sse.Roundsd) i.size = 8;
    else if (op === Sse.Insertps && mod !== 3) {
      // (There's only one to choose from.)
      i.size = 4;
      i.imm &= 63;
    }
    return;
  }
  const g = rex & 8 ? 8 : 4;
  if (c >= 0x14 && c < 0x18) {
    i.op = Op.XExtract;
    i.size = c === 0x14 ? 1 : c === 0x15 ? 2 : c === 0x16 ? g : 4;
    i.d = E(4);
    i.s = V();
    i.imm &= 16 / i.size - 1;
  } else if (c === 0x20 || c === 0x22) {
    i.op = Op.XInsert;
    i.size = c === 0x20 ? 1 : g;
    i.s = E(4);
    i.imm &= 16 / i.size - 1;
  } else if (c >= 0x60 && c < 0x64) {
    i.op = Op.XStrings;
    i.aux = c & 3;
    // (The lengths are all of rax and rdx.)
    i.immHi = rex & 8;
  }
}

// ---------------------------------------------------- VEX

/** Those of one source: there's no other for VEX to say. */
function alone(op: Sse): boolean {
  switch (op) {
    case Sse.Sqrtps:
    case Sse.Sqrtpd:
    case Sse.Rsqrtps:
    case Sse.Rcpps:
    case Sse.Cvtps2pd:
    case Sse.Cvtpd2ps:
    case Sse.Cvtdq2ps:
    case Sse.Cvtps2dq:
    case Sse.Cvttps2dq:
    case Sse.Cvtdq2pd:
    case Sse.Cvtpd2dq:
    case Sse.Cvttpd2dq:
    case Sse.Pshufd:
    case Sse.Pshuflw:
    case Sse.Pshufhw:
    case Sse.Movddup:
    case Sse.Movsldup:
    case Sse.Movshdup:
    case Sse.Pabsb:
    case Sse.Pabsw:
    case Sse.Pabsd:
    case Sse.Roundps:
    case Sse.Roundpd:
    case Sse.Phminposuw:
      return true;
  }
  return op >= Sse.Pmovsxbw && op <= Sse.Pmovzxdq;
}
/** Those that 32 bytes are made of otherwise than each half of its half. */
const WHOLE: { [op: number]: Whole } = {
  [Sse.Cvtps2pd]: Whole.Cvtps2pd,
  [Sse.Cvtpd2ps]: Whole.Cvtpd2ps,
  [Sse.Cvtdq2pd]: Whole.Cvtdq2pd,
  [Sse.Cvtpd2dq]: Whole.Cvtpd2dq,
  [Sse.Cvttpd2dq]: Whole.Cvttpd2dq,
};

function vex(i: Insn, c: number): void {
  let map = 1;
  let more = byte();
  if (c === 0xc5) rex = more & 0x80 ? 0x40 : 0x44;
  else {
    rex = 0x40 | ((~more >> 5) & 7);
    map = more & 31;
    more = byte();
    if (more & 0x80) rex |= 8;
  }
  const other = (~more >> 3) & 15;
  const long = (more & 4) !== 0;
  const prefix = more & 3;
  i.vex = long ? 2 : 1;
  if (masks(i, map, prefix, other, long)) return;
  if (map === 5) {
    eighths(i, prefix, other, long);
    return;
  }
  if (map === 2 && tiles(i, prefix, other, long)) return;
  i.rep = prefix === 2 ? 3 : prefix === 3 ? 2 : 0;
  if (map === 1) {
    if (b[p] === 0x77) {
      p++;
      i.op = other === 0 && prefix === 0 ? Op.VZero : Op.Invalid;
      i.aux = long ? 1 : 0;
      i.rep = 0;
      return;
    }
    twoByte(i, prefix === 1, rex & 8 ? 8 : 4);
  } else if (map === 2) {
    if (!only38(i, b[p], prefix, other, long))
      threeByte38(i, byte(), prefix, false, 4);
    else {
      i.rep = 0;
      return;
    }
  } else if (map === 3) {
    if (!only3a(i, b[p], prefix, other, long)) threeByte3a(i, byte(), prefix);
    else {
      i.rep = 0;
      return;
    }
  }
  i.rep = 0;
  // What it is without VEX, as it is with it.
  let needs = false;
  switch (i.op) {
    case Op.Sse:
      if (i.s === IMM) {
        // (A shift by an immediate says where to in what's the other elsewhere.)
        i.v = i.d;
        i.d = other;
        i.op = Op.VSse;
        if (long) i.size = 32;
        return;
      }
      i.op = Op.VSse;
      if (alone(i.aux)) {
        if (long) {
          const whole =
            i.aux >= Sse.Pmovsxbw && i.aux <= Sse.Pmovzxdq
              ? Whole.Pmovsxbw + i.aux - Sse.Pmovsxbw
              : WHOLE[i.aux];
          if (whole !== undefined) {
            i.op = Op.VWhole;
            i.aux = whole;
          }
          // (movddup's 8 bytes are 32.)
          i.size = i.aux === Sse.Movddup && i.op === Op.VSse ? 32 : 2 * i.size;
        }
      } else {
        needs = true;
        i.v = other;
        if (long && i.size === 16) i.size = isShift(i.aux) ? 16 : 32;
      }
      break;
    case Op.XMov:
      i.op = Op.VMov;
      if (long) i.size = 32;
      break;
    case Op.XMerge:
    case Op.XFromInt:
      needs = true;
      i.v = other;
      break;
    case Op.XLoadHalf:
    case Op.Pinsrw:
    case Op.XInsert:
      needs = true;
      i.v = other;
      if (long) i.op = Op.Invalid;
      break;
    case Op.XTest:
      if (long) i.size = 32;
      break;
    case Op.XMask:
    case Op.XLoad:
    case Op.XStore:
    case Op.XComi:
    case Op.XToInt:
      break;
    case Op.XStoreHalf:
    case Op.XFromG:
    case Op.XToG:
    case Op.XExtract:
    case Op.XStrings:
    case Op.Pextrw:
    case Op.Maskmov:
    case Op.Ldmxcsr:
    case Op.Stmxcsr:
      if (long) i.op = Op.Invalid;
      break;
    default:
      i.op = Op.Invalid;
  }
  if (!needs && other !== 0) i.op = Op.Invalid;
}
/** Shifts of all by one count, which is a register's lower half (or 16 bytes of memory). */
const isShift = (op: Sse): boolean => op >= Sse.Psrlw && op <= Sse.Psllq;

/** What there's only with VEX in 0F 38: whether it was that. */
function only38(
  i: Insn,
  c: number,
  prefix: number,
  other: number,
  long: boolean,
): boolean {
  const whole = rex & 8 ? 8 : 4;
  const bytes = long ? 32 : 16;
  const begin = (): void => {
    p++;
    modrm(i);
    i.d = V();
    i.s = W();
  };
  const of = (op: Op, aux: number, size: number, v: number): true => {
    i.op = op;
    i.aux = aux;
    i.size = size;
    i.v = v;
    return true;
  };
  if (c >= 0xf2 && c < 0xf8) {
    begin();
    if (long) return true;
    const [d, s] = [G(whole), E(whole)];
    i.d = d;
    i.s = s;
    if (c === 0xf2 && prefix === 0) return of(Op.Andn, 0, whole, other);
    if (c === 0xf3 && prefix === 0 && reg > 0 && reg < 4) {
      i.d = other;
      return of(Op.Bls, reg, whole, -1);
    }
    if (c === 0xf5 && prefix !== 1)
      return of(
        prefix === 0 ? Op.Bzhi : prefix === 2 ? Op.Pext : Op.Pdep,
        0,
        whole,
        other,
      );
    if (c === 0xf6 && prefix === 3) return of(Op.Mulx, 0, whole, other);
    if (c === 0xf7)
      return prefix === 0
        ? of(Op.Bextr, 0, whole, other)
        : of(
            Op.Shiftx,
            [0, Shift.Shl, Shift.Sar, Shift.Shr][prefix],
            whole,
            other,
          );
    return true;
  }
  if (prefix !== 1) return false;
  if (c >= 0x96 && c < 0xc0 && (c & 15) >= 6) {
    begin();
    const scalar = (c & 15) >= 9 && (c & 1) !== 0;
    // (How, which form, and of what: see fma.ts.)
    const kind = [4, 5, 0, 0, 1, 1, 2, 2, 3, 3][(c & 15) - 6];
    return of(
      Op.VFma,
      kind | (((c >> 4) - 9) << 3) | (whole === 8 ? 32 : 0) | (scalar ? 64 : 0),
      scalar ? whole : bytes,
      other,
    );
  }
  switch (c) {
    case 0x0c:
    case 0x0d:
      begin();
      return of(
        Op.VSse,
        c === 0x0c ? Sse.Permilps : Sse.Permilpd,
        bytes,
        other,
      );
    case 0x0e:
    case 0x0f:
      begin();
      return of(Op.XTest, c - 0x0d, bytes, -1);
    case 0x13:
      begin();
      return of(Op.VWhole, Whole.Cvtph2ps, bytes >> 1, -1);
    case 0x16:
    case 0x36:
      begin();
      return long ? of(Op.VWhole, Whole.Permd, 32, other) : true;
    case 0x18:
    case 0x58:
      begin();
      return of(Op.VWhole, Whole.Broadcastd, 4, -1);
    case 0x19:
    case 0x59:
      begin();
      return of(Op.VWhole, Whole.Broadcastq, 8, -1);
    case 0x1a:
    case 0x5a:
      begin();
      return long && mod !== 3
        ? of(Op.VWhole, Whole.Broadcast128, 16, -1)
        : true;
    case 0x78:
      begin();
      return of(Op.VWhole, Whole.Broadcastb, 1, -1);
    case 0x79:
      begin();
      return of(Op.VWhole, Whole.Broadcastw, 2, -1);
    case 0x45:
      begin();
      return of(Op.VSse, whole === 8 ? Sse.Psrlvq : Sse.Psrlvd, bytes, other);
    case 0x46:
      begin();
      return whole === 8 ? true : of(Op.VSse, Sse.Psravd, bytes, other);
    case 0x47:
      begin();
      return of(Op.VSse, whole === 8 ? Sse.Psllvq : Sse.Psllvd, bytes, other);
    case 0x2c:
    case 0x2d:
    case 0x2e:
    case 0x2f:
    case 0x8c:
    case 0x8e: {
      begin();
      if (mod === 3) return true;
      const store = c < 0x80 ? c >= 0x2e : c === 0x8e;
      const size = c < 0x80 ? (c & 1 ? 8 : 4) : whole;
      of(store ? Op.VMaskStore : Op.VMaskLoad, 0, size, other);
      if (store) [i.d, i.s] = [MEM, i.d];
      return true;
    }
    case 0x90:
    case 0x91:
    case 0x92:
    case 0x93: {
      begin();
      if (mod === 3 || rm !== 4) return true;
      i.index = element;
      if (i.d === other || i.d === i.index || i.index === other) return true;
      return of(Op.VGather, c & 1 ? 8 : 4, whole, other);
    }
  }
  return false;
}

/** And in 0F 3A. */
function only3a(
  i: Insn,
  c: number,
  prefix: number,
  other: number,
  long: boolean,
): boolean {
  const bytes = long ? 32 : 16;
  const begin = (): void => {
    p++;
    modrm(i);
    i.imm = byte();
    i.d = V();
    i.s = W();
  };
  const of = (op: Op, aux: number, size: number, v: number): true => {
    i.op = op;
    i.aux = aux;
    i.size = size;
    i.v = v;
    return true;
  };
  if (c === 0xf0) {
    begin();
    const size = rex & 8 ? 8 : 4;
    if (prefix !== 3 || long) return true;
    i.d = G(size);
    i.s = E(size);
    i.imm &= 8 * size - 1;
    return of(Op.Shiftx, Shift.Ror, size, -1);
  }
  if (prefix !== 1) return false;
  switch (c) {
    case 0x00:
    case 0x01:
      begin();
      return long && rex & 8 ? of(Op.VWhole, Whole.Permq, 32, -1) : true;
    case 0x02:
      begin();
      return of(Op.VSse, Sse.Pblendd, bytes, other);
    case 0x04:
    case 0x05:
      begin();
      return of(
        Op.VSse,
        c === 4 ? Sse.PermilpsImm : Sse.PermilpdImm,
        bytes,
        -1,
      );
    case 0x06:
    case 0x46:
      begin();
      return long ? of(Op.VWhole, Whole.Perm128, 32, other) : true;
    case 0x18:
    case 0x38:
      begin();
      return long ? of(Op.VWhole, Whole.Insert128, 16, other) : true;
    case 0x19:
    case 0x39:
      begin();
      [i.d, i.s] = [i.s, i.d];
      return long ? of(Op.VExtract, 0, 16, -1) : true;
    case 0x1d:
      begin();
      [i.d, i.s] = [i.s, i.d];
      return of(Op.VHalf, 0, bytes >> 1, -1);
    case 0x4a:
    case 0x4b:
    case 0x4c:
      begin();
      i.imm >>= 4;
      return of(
        Op.VSse,
        [Sse.Blendvps, Sse.Blendvpd, Sse.Pblendvb][c - 0x4a],
        bytes,
        other,
      );
  }
  return false;
}

// ---------------------------------------------------- AVX-512

/** Those of two mask registers, by opcode - 0x41, which are L's; and how many bytes they're about, by prefix and W. */
const MASKS: { [opcode: number]: Mask } = {
  0x41: Mask.And,
  0x42: Mask.Andn,
  0x45: Mask.Or,
  0x46: Mask.Xnor,
  0x47: Mask.Xor,
  0x4a: Mask.Add,
  0x4b: Mask.Unpack,
};
/** Of mask registers, which are VEX's: whether it was one. */
function masks(
  i: Insn,
  map: number,
  prefix: number,
  other: number,
  long: boolean,
): boolean {
  const c = b[p];
  const wide = rex & 8 ? 1 : 0;
  const of = (what: Mask, size: number, d: number, s: number): true => {
    // (There are only 8 of them, so there's nothing for REX's R to add.)
    if (what !== Mask.ToGeneral && rex & 4) return true;
    i.op = Op.Mask;
    i.aux = what;
    i.size = size;
    i.d = d;
    i.s = s;
    return true;
  };
  if (map === 3) {
    if (c < 0x30 || c > 0x33) return false;
    p++;
    modrm(i);
    i.imm = byte();
    if (prefix !== 1 || long || other !== 0 || mod !== 3) return true;
    const size = (c & 1 ? 4 : 1) << wide;
    return of(c < 0x32 ? Mask.Right : Mask.Left, size, reg, rm);
  }
  const single =
    c === 0x44 || (c >= 0x90 && c < 0x94) || c === 0x98 || c === 0x99;
  if (map !== 1 || (MASKS[c] === undefined && !single)) return false;
  p++;
  modrm(i);
  const size = [2, 1][prefix] << (2 * wide);
  if (!single) {
    if (prefix > 1 || !long || mod !== 3 || other > 7) return true;
    i.v = other;
    if (c === 0x4b) {
      if (prefix === 1 && wide) return true;
      return of(Mask.Unpack, prefix === 1 ? 2 : wide ? 8 : 4, reg, rm);
    }
    return of(MASKS[c], size, reg, rm);
  }
  if (long || other !== 0) return true;
  if (c === 0x92 || c === 0x93) {
    if (mod !== 3 || prefix === 2 || (prefix < 2 && wide)) return true;
    const bytes = prefix === 3 ? 4 << wide : size;
    return c === 0x92
      ? of(Mask.FromGeneral, bytes, reg, E(4))
      : of(Mask.ToGeneral, bytes, G(4), rm);
  }
  if (prefix > 1) return true;
  if (c === 0x90)
    return mod === 3
      ? of(Mask.Move, size, reg, rm)
      : of(Mask.Load, size, reg, MEM);
  if (c === 0x91) return mod === 3 ? true : of(Mask.Store, size, MEM, reg);
  if (mod !== 3) return true;
  return of(
    c === 0x44 ? Mask.Not : c === 0x98 ? Mask.OrTest : Mask.Test,
    size,
    reg,
    rm,
  );
}

function evex(i: Insn): void {
  const p0 = byte();
  const p1 = byte();
  const p2 = byte();
  const c = byte();
  const map = p0 & 7;
  const w = p1 >> 7;
  rex = 0x40 | (w << 3) | ((~p0 >> 5) & 7);
  if (map === 4) return promoted(i, c, p0, p1, p2);
  more = ((p0 >> 3) & 1) | ((~p1 >> 1) & 2);
  if (ofRow(i, map, c, p0, p1, p2) || alsoVex(i, map, c, p0, p1, p2)) return;
  modrm(i);
  const memory = mod !== 3;
  const form = formOf(map, p1 & 3, w, c, reg);
  if (form === undefined) return;
  // (Without an address the index's bit is AVX10's.)
  if (!memory && more & 2) return;
  if (form.imm) i.imm = byte();
  const { masked, place, rounds } = form;
  const k = p2 & 7;
  const zeroing = p2 > 127;
  const b1 = (p2 & 16) !== 0;
  let l = (p2 >> 5) & 3;
  const upper = p2 & 8 ? 0 : 16;
  const other = ((~p1 >> 3) & 15) | upper;
  const extended = p0 & 16 ? 0 : 16;
  if (place === (memory ? 1 : 2)) return;
  if (memory ? b1 && form.bcast === 0 : b1 && rounds === 0) return;
  // (With registers that bit takes the length for something else: it's all of it then.)
  const control = b1 && !memory ? (rounds === 2 ? l : 3) : -1;
  if (control >= 0) l = 2;
  else if (l > 2) return;
  if (form.least < 0) l = 0;
  else if (l < form.least || l > form.most) return;
  if (k !== 0 && masked === 0) return;
  if (k === 0 && (zeroing || masked === 3)) return;
  if (zeroing && (masked > 1 || (memory && form.store))) return;
  const vectorIndexed = masked === 3;
  if (vectorIndexed) {
    if (rm !== 4 || other & 15) return;
    i.index = (element & 15) | upper;
  }
  const one = form.name === "moveOne" && memory;
  if ((!form.two || one) && !form.shift && !vectorIndexed && other !== 0)
    return;
  // The two operands the ModRM byte says.
  const ofReg = form.reg === "k" ? reg : reg | ((rex & 4) << 1) | extended;
  if (form.reg === "k" && (rex & 4 || extended)) return;
  const ofRm = memory
    ? MEM
    : form.rm === "v"
      ? rm | ((rex & 1) << 3) | ((rex & 2) << 3)
      : form.rm === "g"
        ? E(8)
        : rm;
  const length = 16 << l;
  i.d = form.shift ? other : form.store ? ofRm : ofReg;
  i.s = form.store ? ofReg : ofRm;
  i.v = form.two && !one ? other : -1;
  const bcast = b1 && memory;
  if (mod === 1) i.disp *= bytesOf(form, length, bcast);
  if (form.name === "gather" && i.d === i.index) return;
  i.op = Op.Evex;
  i.size = length;
  i.evex = { form, length, k, zeroing, bcast, control };
}

// ---------------------------------------------------- APX

/** What the REX2 prefix may be before: the opcodes there are without it. */
function rex2(i: Insn, wide: boolean, prefixed: boolean): void {
  const payload = byte();
  rex = 0x40 | (payload & 15);
  more = (payload >> 4) & 7;
  const size = rex & 8 ? 8 : wide ? 2 : 4;
  if (payload > 127) {
    const c = b[p];
    // (Which have no registers to say, or say more bytes; or keep the state of those.)
    if ((c & 0xf0) === 0x30 || (c & 0xf0) === 0x80 || c === 0x38 || c === 0x3a)
      return;
    // (XSAVE, XRSTOR and XSAVEC.)
    const field = (b[p + 1] >> 3) & 7;
    if (
      (c === 0xae && b[p + 1] < 0xc0 && field > 3 && field < 7) ||
      (c === 0xc7 && field !== 1)
    )
      return;
    return twoByte(i, wide, size);
  }
  const c = byte();
  // (Bits that say registers don't matter to it.)
  if (c === 0xa1 && !(rex & 8) && !prefixed) {
    i.op = Op.JmpAbs;
    i.imm = dword();
    i.immHi = dword();
    return;
  }
  const row = c >> 4;
  if (row === 4 || row === 7 || row === 10 || row === 14) return;
  if (c === 0x0f || c === 0x62 || c === 0xc4 || c === 0xc5 || c === 0xd5)
    return;
  // (With W, push and pop say that they belong together, which is nothing here.)
  oneByte(i, c, size, wide);
}

const apx = (i: Insn, to: number, quiet: boolean): void => {
  if (to >= 0 || quiet) i.apx = { to, quiet };
};

/** Those of VEX's that are EVEX's for the sake of more registers: whether it was one. */
function alsoVex(
  i: Insn,
  map: number,
  c: number,
  p0: number,
  p1: number,
  p2: number,
): boolean {
  const masks1 = map === 1 && c >= 0x90 && c < 0x94;
  const general2 = map === 2 && c >= 0xf2 && c < 0xf8;
  const tiled = map === 2 && c >= 0x49 && c <= 0x4b;
  if (!masks1 && !general2 && !tiled && !(map === 3 && c === 0xf0))
    return false;
  more |= (~p0 >> 2) & 4;
  const quiet = (p2 & 4) !== 0;
  if (p2 & 0xf3) return true;
  const other = ((~p1 >> 3) & 15) | (p2 & 8 ? 0 : 16);
  if (more & 2 && b[p] > 0xbf) return true;
  p--;
  if (tiled) {
    // (Only what has an address.)
    if (!quiet && b[p + 1] < 0xc0) tiles(i, p1 & 3, other, false);
    return true;
  }
  if (masks1) {
    if (!quiet) masks(i, map, p1 & 3, other, false);
    return true;
  }
  if (map === 3) only3a(i, c, p1 & 3, other, false);
  else only38(i, c, p1 & 3, other, false);
  if (other !== 0 && i.op === Op.Shiftx && i.v < 0) i.op = Op.Invalid;
  if (!quiet) return true;
  if (
    i.op === Op.Andn ||
    i.op === Op.Bls ||
    i.op === Op.Bzhi ||
    i.op === Op.Bextr
  )
    apx(i, -1, true);
  else i.op = Op.Invalid;
  return true;
}

/** AMX's, with VEX, or with EVEX for the sake of more registers: whether it was one. */
function tiles(i: Insn, prefix: number, other: number, long: boolean): boolean {
  const c = b[p];
  if ((c < 0x49 || c > 0x4b) && c !== 0x5c && c !== 0x5e && c !== 0x6c)
    return false;
  p++;
  modrm(i);
  if (rex & 8 || long) return true;
  // (No vectors: nothing's 0 above anything.)
  i.vex = 0;
  const of = (what: Tile, d: number, s: number): true => {
    i.op = Op.Amx;
    i.aux = what;
    i.d = d;
    i.s = s;
    return true;
  };
  if (c > 0x4b) {
    if (mod !== 3 || rex & 5 || other > 7) return true;
    const what =
      c === 0x5e
        ? [
            Tile.UnsignedUnsigned,
            Tile.UnsignedSigned,
            Tile.SignedUnsigned,
            Tile.SignedSigned,
          ][prefix]
        : c === 0x5c
          ? [-1, -1, Tile.Brain, Tile.Half][prefix]
          : [Tile.Real, Tile.Imaginary, -1, -1][prefix];
    if (what < 0) return true;
    i.v = other;
    return of(what, reg, rm);
  }
  if (other !== 0) return true;
  if (c !== 0x49) {
    if (mod === 3 || rm !== 4 || prefix === 0 || rex & 4) return true;
    // (4a's say that others may read it, too: that's nothing here.)
    if (c === 0x4a && prefix === 2) return true;
    return prefix === 2 ? of(Tile.Store, MEM, reg) : of(Tile.Load, reg, MEM);
  }
  if (mod !== 3) {
    if (reg !== 0 || prefix > 1) return true;
    return prefix === 0
      ? of(Tile.Configure, 0, MEM)
      : of(Tile.Configured, MEM, 0);
  }
  if (rm !== 0) return true;
  if (prefix === 0 && reg === 0) return of(Tile.Release, 0, 0);
  if (prefix === 3 && !(rex & 4)) return of(Tile.Zero, reg, 0);
  return true;
}

/** AMX's products of eighths of floats, which are all of VEX's fifth map. */
function eighths(i: Insn, prefix: number, other: number, long: boolean): void {
  if (byte() !== 0xfd) return;
  modrm(i);
  if (rex & 13 || long || mod !== 3 || other > 7) return;
  i.vex = 0;
  i.op = Op.Amx;
  i.aux = [
    Tile.Eighths,
    Tile.OtherEighths,
    Tile.OthersEighths,
    Tile.EighthsOther,
  ][prefix];
  i.d = reg;
  i.s = rm;
  i.v = other;
}
/** What moves a tile's row, by map, opcode and prefix. */
const ROWS: { [key: number]: Tile } = {
  0x24a1: Tile.Row,
  0x24a2: Tile.RowFloats,
  0x26d0: Tile.RowHalvesHigh,
  0x26d1: Tile.RowHalvesLow,
  0x26d2: Tile.RowBrainLow,
  0x26d3: Tile.RowBrainHigh,
  0x3070: Tile.RowHalvesHigh,
  0x3071: Tile.Row,
  0x3072: Tile.RowFloats,
  0x3073: Tile.RowBrainHigh,
  0x3772: Tile.RowBrainLow,
  0x3773: Tile.RowHalvesLow,
};
/** AMX's that give a vector register a row: whether it was one. */
function ofRow(
  i: Insn,
  map: number,
  c: number,
  p0: number,
  p1: number,
  p2: number,
): boolean {
  const what = ROWS[(map << 12) | (c << 4) | (p1 & 3)] as Tile | undefined;
  // (Of 64 bytes, without a mask, between registers.)
  if (what === undefined || b[p] < 0xc0 || (p2 & 0xf7) !== 0x40) return false;
  modrm(i);
  const other = ((~p1 >> 3) & 15) | (p2 & 8 ? 0 : 16);
  if (map === 3) i.imm = byte();
  if (rex & 11 || more !== 0 || (map === 3 && other !== 0)) return true;
  i.op = Op.Amx;
  i.aux = what;
  i.d = reg | ((rex & 4) << 1) | (p0 & 16 ? 0 : 16);
  i.s = rm;
  i.v = map === 3 ? -1 : other;
  return true;
}

/** EVEX's fourth map: general instructions, with a destination of their own, or without flags. */
function promoted(
  i: Insn,
  c: number,
  p0: number,
  p1: number,
  p2: number,
): void {
  more = ((~p0 >> 2) & 4) | ((~p1 >> 1) & 2) | ((p0 >> 3) & 1);
  const prefix = p1 & 3;
  const wide = prefix === 1;
  const size = rex & 8 ? 8 : wide ? 2 : 4;
  const own = (p2 & 16) !== 0;
  const quiet = (p2 & 4) !== 0;
  const other = ((~p1 >> 3) & 15) | (p2 & 8 ? 0 : 16);
  const fail = (): void => {
    i.op = Op.Invalid;
  };
  /** The two operands: which is where it goes, as opcodes say. */
  const operands = (op: Op, n: number, toRm: boolean): void => {
    modrm(i);
    i.op = op;
    i.size = n;
    i.d = toRm ? E(n) : G(n);
    i.s = toRm ? G(n) : E(n);
  };
  // Comparisons that depend on a condition have that where others have flags and a register.
  const compares = (c >= 0x38 && c < 0x3c) || c === 0x84 || c === 0x85;
  const group = c === 0x80 || c === 0x81 || c === 0x83;
  const tests = c === 0xf6 || c === 0xf7;
  const field = (b[p] >> 3) & 7;
  // (Without an address there's no index.)
  if (more & 2 && b[p] > 0xbf) return;
  if (compares || (group && field === 7) || (tests && field < 2)) {
    if (prefix > 1 || (!(c & 1) && prefix !== 0) || p2 & 0xf0) return;
    oneByte(i, c, size, wide);
    if (i.op !== Op.Alu && i.op !== Op.Test) return;
    i.v = i.op === Op.Test ? 1 : 0;
    i.op = Op.Ccmp;
    i.aux = p2 & 15;
    const f = (p1 >> 3) & 15;
    i.rep =
      (f & 8 ? 2048 : 0) |
      (f & 4 ? 128 : 0) |
      (f & 2 ? 64 : 0) |
      (f & 1 ? 5 : 0);
    return;
  }
  if (p2 & 0xe3) return;
  if (!own && other !== 0) return;
  const to = own ? other : -1;
  if ((c & 0xf0) === 0x40) {
    if (prefix === 3) {
      // setcc: all of a register then, if it says so.
      if (quiet || other !== 0) return;
      modrm(i);
      i.op = Op.Setcc;
      i.aux = c & 15;
      i.size = 1;
      i.d = E(1);
      if (own && i.d !== MEM) apx(i, i.d, false);
      return;
    }
    if (prefix > 1) return;
    operands(Op.Cmov, size, quiet && !own);
    i.aux = c & 15;
    if (own && !quiet) return apx(i, to, false);
    i.op = Op.Cfcmov;
    i.v = -1;
    if (own) {
      i.v = i.d;
      i.d = to;
    }
    return;
  }
  if (prefix > 1) return;
  switch (c) {
    case 0x24:
    case 0x2c:
    case 0xa5:
    case 0xad:
      operands(c === 0x24 || c === 0xa5 ? Op.Shld : Op.Shrd, size, true);
      i.aux = c > 0x80 ? 1 : 0;
      if (i.aux === 0) i.imm = byte() & (size === 8 ? 63 : 31);
      return apx(i, to, quiet);
    case 0xaf:
      operands(Op.Imul2, size, false);
      return apx(i, to, quiet);
    case 0x88:
    case 0xf4:
    case 0xf5:
      if (own) return;
      operands(
        c === 0x88 ? Op.Popcnt : c === 0xf4 ? Op.Tzcnt : Op.Lzcnt,
        size,
        false,
      );
      return apx(i, -1, quiet);
    case 0x60:
    case 0x61:
      if (own || quiet) return;
      return operands(Op.Movbe, size, c === 0x61);
    case 0xf0:
    case 0xf1:
      if (own || quiet || (c === 0xf0 && prefix !== 0)) return;
      modrm(i);
      i.op = Op.Crc32;
      i.size = c === 0xf0 ? 1 : size;
      i.aux = rex & 8 ? 8 : 4;
      i.d = G(i.aux);
      i.s = E(i.size);
      return;
    case 0x69:
    case 0x6b:
      if (other !== 0) return;
      oneByte(i, c, size, wide);
      return apx(i, own ? i.d : -1, quiet);
    case 0x8f:
    case 0xff:
      if (c === 0x8f || field === 6) {
        const pops = c === 0x8f;
        if (!own || quiet || prefix !== 0) return;
        modrm(i);
        const r = E(8);
        if (mod !== 3 || reg !== (pops ? 0 : 6) || r === 4 || other === 4)
          return;
        if (pops && r === other) return;
        i.op = pops ? Op.Pop2 : Op.Push2;
        i.size = 8;
        i.v = other;
        i.d = i.s = r;
        return;
      }
  }
  const known =
    (c < 0x38 && (c & 7) < 4) ||
    group ||
    tests ||
    c === 0xc0 ||
    c === 0xc1 ||
    (c >= 0xd0 && c < 0xd4) ||
    ((c === 0xfe || c === 0xff) && field < 2);
  if (!known || (!(c & 1) && prefix !== 0)) return;
  oneByte(i, c, size, wide);
  switch (i.op) {
    case Op.Alu:
      if (quiet && (i.aux === Alu.Adc || i.aux === Alu.Sbb)) return fail();
      break;
    case Op.Shift:
      if (quiet && (i.aux === Shift.Rcl || i.aux === Shift.Rcr)) return fail();
      break;
    case Op.Not:
      if (quiet) return fail();
      break;
    case Op.Mul:
    case Op.Imul1:
    case Op.Div:
    case Op.Idiv:
      if (own) return fail();
  }
  apx(i, to, quiet);
}
