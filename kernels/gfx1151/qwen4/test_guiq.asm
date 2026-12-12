; ============================================================================
; test_guiq.asm - standalone KFD test + benchmark: k_moe_bin -> k_moe_gu_iq4xs_grp (see verify_guiq.py).
; Case A (N=40, 12 experts) -> build/guiq_out.bin = bin output (0xE000 B) | H (0x200000 B)
; Case B (N=256, 256 experts, zero weights): 10 timed dispatches of the grouped kernel per mode -> build/guiq_time.bin
;   = u64 ns (full) | u64 iterations | u64 workgroups | u64 ns (no math) | u64 ns (no W loads)
; Run: python3 verify_guiq.py --gen ; ./build/test_guiq ; python3 verify_guiq.py --check
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini

%define IN_BYTES   15466496
%define OFF_BIN    0x1300000
%define OFF_H      0x1400000
%define NITER      10

section .rodata
p_in:   db 'build/guiq_in.bin',0
p_out:  db 'build/guiq_out.bin',0
p_time: db 'build/guiq_time.bin',0
%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_bin, "build/k_moe_bin.bin"
KBIN bk_gu,  "build/k_moe_gu_iq4xs_grp.bin"

section .bss
ts:   resq 2
nwg:  resd 1

section .text
global _start

now_ns:
    mov edi,1
    lea rsi,[ts]
    mov eax,228
    syscall
    mov rax,[ts]
    imul rax,rax,1000000000
    add rax,[ts+8]
    ret

; run_bin: rdi = ids ptr, esi = n_pairs
run_bin:
    lea rax,[rbx+0x8000]
    mov [rax+0x00],rdi
    lea rdx,[rbx+OFF_BIN]
    mov [rax+0x08],rdx
    mov [rax+0x10],esi
    mov dword [rax+0x14],0
    lea rdi,[rbx+0x0000]
    lea rsi,[rbx+0x8000]
    mov edx,256
    mov ecx,256
    mov r8d,0x4400
    jmp kfd_dispatch

; set_gu: rdi = Wg, rsi = Wu
set_gu:
    lea rax,[rbx+0x8040]
    lea rdx,[rbx+OFF_BIN]
    mov [rax+0x00],rdx
    mov [rax+0x08],rdi
    mov [rax+0x10],rsi
    lea rdx,[rbx+0x20000]
    mov [rax+0x18],rdx
    lea rdx,[rbx+OFF_H]
    mov [rax+0x20],rdx
    mov dword [rax+0x28],2560
    mov dword [rax+0x2C],10240
    mov dword [rax+0x30],2048
    mov dword [rax+0x34],512
    mov dword [rax+0x38],3
    mov dword [rax+0x3C],0
    ret

; run_gu: edi = workgroups
run_gu:
    mov edx,edi
    shl edx,7
    lea rdi,[rbx+0x2000]
    lea rsi,[rbx+0x8040]
    mov ecx,128
    mov r8d,5120
    jmp kfd_dispatch

_start:
    call kfd_init
    mov rdi,0x1A000000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax

    lea rdi,[rbx+0x0000]
    lea rsi,[bk_bin]
    mov ecx,bk_bin_SZ
    rep movsb
    lea rdi,[rbx+0x2000]
    lea rsi,[bk_gu]
    mov ecx,bk_gu_SZ
    rep movsb

    ; zero: bin output, H output, benchmark weights
    lea rdi,[rbx+OFF_BIN]
    xor eax,eax
    mov ecx,0x30000 / 8
    rep stosq
    lea rdi,[rbx+OFF_H]
    xor eax,eax
    mov ecx,0x400000 / 8
    rep stosq
    lea rdi,[rbx+0x3000000]
    xor eax,eax
    mov ecx,0x16000000 / 8
    rep stosq

    ; read input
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

    ; ---- case A
    lea rdi,[rbx+0x10040]
    mov esi,[rbx+0x10000]
    call run_bin
    lea rdi,[rbx+0x200000]
    lea rsi,[rbx+0x870000]
    call set_gu
    mov edi,[rbx+0x1000C]
    call run_gu

    ; write gu_out.bin = bin output (0xE000) | H (0x200000)
    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+OFF_BIN]
    mov edx,0xE000
    mov eax,SYS_write
    syscall
    mov edi,r12d
    lea rsi,[rbx+OFF_H]
    mov edx,0x200000
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    ; ---- case B (timing only)
    lea rdi,[rbx+0x14040]
    mov esi,[rbx+0x10010]
    call run_bin
    lea rdi,[rbx+0x3000000]
    lea rsi,[rbx+0xE000000]
    call set_gu
    mov r13d,[rbx+0x1001C]
    mov [nwg],r13d
    mov eax,r13d
    mov [rbx+0x19F00010],rax
    mov qword [rbx+0x19F00008],NITER
    xor r12d,r12d               ; mode 0 = full, 1 = no math, 2 = no W loads
.mode_lp:
    mov [rbx+0x8040+0x3C],r12d
    mov edi,[nwg]
    call run_gu                 ; warm-up
    call now_ns
    mov r14,rax
    mov r15d,NITER
.bench:
    mov edi,[nwg]
    call run_gu
    dec r15d
    jnz .bench
    call now_ns
    sub rax,r14
    mov ecx,r12d
    lea ecx,[16+ecx*8]
    test r12d,r12d
    jnz .store_t
    xor ecx,ecx
.store_t:
    mov [rbx+0x19F00000+rcx],rax
    inc r12d
    cmp r12d,3
    jb .mode_lp

    ; ---- case C: N=512 over 256 experts, full mode
    lea rdi,[rbx+0x18040]
    mov esi,[rbx+0x10020]
    call run_bin
    mov dword [rbx+0x8040+0x3C],0
    mov r13d,[rbx+0x1002C]
    mov edi,r13d
    call run_gu
    call now_ns
    mov r14,rax
    mov r15d,NITER
.benchc:
    mov edi,r13d
    call run_gu
    dec r15d
    jnz .benchc
    call now_ns
    sub rax,r14
    mov [rbx+0x19F00028],rax
    mov [rbx+0x19F00030],r13

    mov edi,AT_FDCWD
    lea rsi,[p_time]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+0x19F00000]
    mov edx,56
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
