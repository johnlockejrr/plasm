; ============================================================================
; test_bin.asm - standalone KFD test for k_moe_bin (expert token binning).
; Reads build/bin_in.bin = 5 x u32 n_pairs, pad to 64 B, then 5 id arrays of 8192 u32 (see verify_bin.py),
; runs the kernel once per case, writes build/bin_out.bin = 5 x 0x16000 bytes (first 0x16000 bytes of each out area).
; Run: python3 verify_bin.py --gen ; ./build/test_bin ; python3 verify_bin.py --check
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini

%define NCASE      5
%define IN_BYTES   (64 + NCASE*32768)
%define OUT_CASE   0x16000

section .rodata
p_in:  db 'build/bin_in.bin',0
p_out: db 'build/bin_out.bin',0
%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_bin, "build/k_moe_bin.bin"

section .text
global _start

_start:
    call kfd_init
    mov rdi,0x300000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax
    ; +0 kernel, +0x8000 kernargs (0x40 each), +0x10000 input, +0x100000 + c*0x40000 out areas

    lea rdi,[rbx+0x0000]
    lea rsi,[bk_bin]
    mov ecx,bk_bin_SZ
    rep movsb

    lea rdi,[rbx+0x100000]
    xor eax,eax
    mov ecx,0x140000 / 8
    rep stosq

    mov edi,AT_FDCWD
    lea rsi,[p_in]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    mov r12,rax
    lea r13,[rbx+0x10000]
    mov r14,IN_BYTES
.rd:
    mov edi,r12d
    mov rsi,r13
    mov rdx,r14
    mov eax,SYS_read
    syscall
    add r13,rax
    sub r14,rax
    jnz .rd
    mov edi,r12d
    mov eax,SYS_close
    syscall

    xor r13d,r13d
.case_lp:
    mov rax,r13
    shl rax,6
    lea r15,[rbx+rax+0x8000]        ; kernarg
    mov rax,r13
    shl rax,15
    lea rax,[rbx+rax+0x10040]       ; ids
    mov [r15+0x00],rax
    mov rax,r13
    shl rax,18
    lea rax,[rbx+rax+0x100000]      ; out
    mov [r15+0x08],rax
    lea rax,[rbx+0x10000]
    mov eax,[rax+r13*4]
    mov [r15+0x10],eax
    mov dword [r15+0x14],0
    lea rdi,[rbx+0x0000]
    mov rsi,r15
    mov edx,256
    mov ecx,256
    mov r8d,0x8400
    call kfd_dispatch
    inc r13d
    cmp r13d,NCASE
    jb .case_lp

    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    xor r13d,r13d
.wr_lp:
    mov edi,r12d
    mov rsi,r13
    shl rsi,18
    lea rsi,[rbx+rsi+0x100000]
    mov edx,OUT_CASE
    mov eax,SYS_write
    syscall
    inc r13d
    cmp r13d,NCASE
    jb .wr_lp
    mov edi,r12d
    mov eax,SYS_close
    syscall

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
