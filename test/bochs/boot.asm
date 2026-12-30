; The boot sector: loads what comes after it on the disk (64 KiB) to 0x10000
; and goes there in long mode, with SSE's, AVX's and AVX-512's state on.
bits 16
org 0x7c00
start:
  cli
  xor ax, ax
  mov ds, ax
  mov es, ax
  mov ss, ax
  mov sp, 0x7c00
  sti
  mov bx, 4                 ; 32 sectors at a time
.load:
  mov ah, 0x42
  mov dl, 0x80
  mov si, packet
  int 0x13
  jc failed
  add word [packet + 6], 0x400
  add word [packet + 8], 32
  dec bx
  jnz .load
  mov ax, 0x2401            ; A20
  int 0x15
  cli
  lgdt [gdtr]
  mov eax, cr0
  or al, 1
  mov cr0, eax
  jmp 0x18:protected
failed:
  hlt
  jmp failed
packet: db 16, 0
  dw 32, 0, 0x1000
  dq 1
align 8
gdt: dq 0
  dq 0x00af9a000000ffff     ; 08: code of 64 bits
  dq 0x00cf92000000ffff     ; 10: data
  dq 0x00cf9a000000ffff     ; 18: code of 32 bits
gdtr: dw 31
  dd gdt
bits 32
protected:
  mov ax, 0x10
  mov ds, ax
  mov es, ax
  mov ss, ax
  mov edi, 0x1000           ; PML4 at 1000, PDPT at 2000, PD at 3000: the first GiB, where it is
  mov cr3, edi
  xor eax, eax
  mov ecx, 0xc00
  rep stosd
  mov dword [0x1000], 0x2003
  mov dword [0x2000], 0x3003
  mov edi, 0x3000
  mov eax, 0x83
.fill:
  mov [edi], eax
  add eax, 0x200000
  add edi, 8
  cmp edi, 0x4000
  jne .fill
  mov eax, cr4
  or eax, 0x40620           ; PAE, OSFXSR, OSXMMEXCPT, OSXSAVE
  mov cr4, eax
  mov ecx, 0xc0000080
  rdmsr
  or eax, 0x100
  wrmsr
  mov eax, cr0
  and eax, ~0x4
  or eax, 0x80000002
  mov cr0, eax
  jmp 0x08:sixtyfour
bits 64
sixtyfour:
  xor ecx, ecx
  xor edx, edx
  mov eax, 0xe7
  xsetbv
  mov rsp, 0x90000
  mov eax, 0x10000
  jmp rax
times 510 - ($ - $$) db 0
dw 0xaa55
