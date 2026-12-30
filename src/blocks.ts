// Pieces of code without a jump, as either compiler has them (translate.ts to
// JavaScript, generate.ts to WebAssembly), and what they ask of instructions.
import {
  Alu,
  CF,
  Cc,
  IMM,
  MEM,
  OF,
  Op,
  PF,
  SF,
  STATUS,
  Shift,
  ZF,
} from "./insn.js";
import type { Insn } from "./insn.js";
import { Mask } from "./evex.js";

export type Block = {
  start: number;
  insns: { i: Insn; pc: number }[];
  /** Where it goes: `null` pc for somewhere that's found out as it runs. */
  next: number[];
  preds: Block[];
  order: number;
  dominator: Block | null;
  children: Block[];
  loop: boolean;
  /** Its number, if it's gone to from anywhere: control comes in by more than one way. */
  root: number;
  /** Flags somebody reads after each instruction, and before the first. */
  live: number[];
  liveIn: number;
  kinds: number[] | null;
  dirty: number;
  /**
   * Registers whose variables it reads as they are where it begins (the lower
   * halves below, the upper from bit 16 on), those it sets, and those that
   * are read there or later.
   */
  asks: number;
  sets: number;
  needs: number;
};

/** The flags an instruction reads; those it always writes. */
export function reads(i: Insn): number {
  switch (i.op) {
    case Op.Ccmp:
      // (Parity's two are always so, and never.)
      return i.aux >> 1 === Cc.P >> 1 ? 0 : conditionReads(i.aux);
    case Op.Cfcmov:
      return conditionReads(i.aux);
    case Op.Alu:
      return i.aux === Alu.Adc || i.aux === Alu.Sbb ? CF : 0;
    case Op.Jcc:
    case Op.Setcc:
    case Op.Cmov:
      return conditionReads(i.aux);
    case Op.Shift:
      // (A count of 0 leaves them. That's not to read them: `writes` says that
      // it writes none for sure, so those read after it are read before it.)
      return i.aux === Shift.Rcl || i.aux === Shift.Rcr ? CF : 0;
    case Op.Loop:
      return i.aux < 2 ? ZF : 0;
    case Op.Pushf:
    case Op.Lahf:
    case Op.Cmps:
    case Op.Scas:
    case Op.X87:
      return STATUS;
    case Op.Flag:
      return i.aux === 0xf5 ? CF : 0;
  }
  return 0;
}
function conditionReads(cc: number): number {
  switch (cc >> 1) {
    case Cc.O >> 1:
      return OF;
    case Cc.B >> 1:
      return CF;
    case Cc.E >> 1:
      return ZF;
    case Cc.BE >> 1:
      return CF | ZF;
    case Cc.S >> 1:
      return SF;
    case Cc.P >> 1:
      return PF;
    case Cc.L >> 1:
      return SF | OF;
  }
  return SF | OF | ZF;
}
export function writes(i: Insn): number {
  if (i.apx !== null && i.apx.quiet) return 0;
  switch (i.op) {
    case Op.Ccmp:
    case Op.Alu:
    case Op.Test:
    case Op.Neg:
    case Op.Xadd:
    case Op.Cmpxchg:
    case Op.Mul:
    case Op.Imul1:
    case Op.Imul2:
    case Op.Imul3:
    case Op.XComi:
    case Op.Popf:
    case Op.XTest:
    case Op.XStrings:
    case Op.Popcnt:
    case Op.Tzcnt:
    case Op.Lzcnt:
    case Op.Andn:
    case Op.Bls:
    case Op.Bextr:
    case Op.Bzhi:
      return STATUS;
    case Op.Evex:
      return i.evex!.form.name === "compareFlags" ? STATUS : 0;
    case Op.Mask:
      return i.aux === Mask.OrTest || i.aux === Mask.Test ? STATUS : 0;
    case Op.Inc:
    case Op.Dec:
      return STATUS & ~CF;
    case Op.Shift:
      if (i.s !== IMM || i.imm === 0) return 0;
      return i.aux < Shift.Shl ? CF | OF : STATUS;
    case Op.Shld:
    case Op.Shrd:
      return i.aux || i.imm === 0 ? 0 : STATUS;
    case Op.Bt:
      return CF;
    case Op.Bsf:
    case Op.Bsr:
    case Op.Cmpxchg8b:
      return ZF;
    case Op.Sahf:
      return STATUS & ~OF;
    case Op.Flag:
      return i.aux < 0xfc ? CF : 0;
  }
  return 0;
}
/** Whether it goes somewhere else than to the next one, or never comes to that. */
export function ends(i: Insn): boolean {
  switch (i.op) {
    case Op.Invalid:
    case Op.Call:
    case Op.CallInd:
    case Op.Ret:
    case Op.Iret:
    case Op.Jmp:
    case Op.JmpInd:
    case Op.Jcc:
    case Op.Loop:
    case Op.Syscall:
    case Op.Sysenter:
    case Op.Trap:
    case Op.JmpAbs:
      return true;
  }
  return false;
}

/** Whether there's no other way for it, if it's left to the interpreter often, than to call that: it reads the memory it writes, say. */
export function onlyOne(i: Insn): boolean {
  switch (i.op) {
    case Op.Div:
    case Op.Idiv:
    case Op.XToInt:
      return true;
    case Op.Alu:
      return i.d === MEM && i.aux !== Alu.Cmp;
    case Op.Inc:
    case Op.Dec:
    case Op.Not:
    case Op.Neg:
    case Op.Shift:
    case Op.Xadd:
    case Op.Cmpxchg:
    case Op.Xchg:
      return i.d === MEM;
  }
  return false;
}
/** Whether it's never compiled code's: a call of the system's, an exception, the way back from one. */
export const stops = (i: Insn): boolean =>
  i.op === Op.Iret ||
  i.op === Op.Syscall ||
  i.op === Op.Sysenter ||
  i.op === Op.Trap ||
  i.op === Op.JmpAbs ||
  i.op === Op.Invalid;
/** Whether where it goes is only known when it does. */
export const goesOut = (i: Insn): boolean =>
  i.op === Op.Ret || i.op === Op.JmpInd || i.op === Op.CallInd;
/** Which vector registers something of VEX's writes, a bit each: all that's above what it writes is 0. */
export function vexWrites(i: Insn): number {
  if (i.vex === 0) return 0;
  switch (i.op) {
    case Op.VSse:
    case Op.VWhole:
    case Op.VFma:
    case Op.VMov:
    case Op.VExtract:
    case Op.VHalf:
    case Op.VMaskLoad:
    case Op.XLoad:
    case Op.XMerge:
    case Op.XFromInt:
    case Op.XLoadHalf:
    case Op.XFromG:
    case Op.Pinsrw:
    case Op.XInsert:
      return i.d < 16 ? 1 << i.d : 0;
    case Op.VGather:
      return (1 << i.d) | (1 << i.v);
    case Op.XStrings:
      // (Those that make a mask have it in xmm0.)
      return i.aux & 1 ? 0 : 1;
  }
  return 0;
}
