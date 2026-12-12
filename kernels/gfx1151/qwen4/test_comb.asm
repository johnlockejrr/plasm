; ============================================================================
; test_comb.asm - standalone KFD test + benchmark: k_moe_bin (rowmap) -> k_moe_combine (see verify_comb.py).
; Case A (N=40, random O and weights) -> build/comb_out.bin = out f32 [40][2048]
; Cases B/C (N=256 / 512 over 256 experts, zero data): 10 timed combine dispatches each -> build/comb_time.bin
;   = u64 ns (N=256) | u64 iterations | u64 ns (N=512)
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini

%define IN_BYTES   (0x10040 + 512*2048*4)
%define OFF_BIN    0x500000
%define OFF_OUT    0x600000
%define OFF_OB     0xA00000
%define OFF_WB     0x3C00000
%define OFF_TIME   0x3CF0000
%define NITER      10

section .rodata
p_in:   db 'build/comb_in.bin',0
p_out:  db 'build/comb_out.bin',0
p_time: db 'build/comb_time.bin',0
%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_bin, "build/k_moe_bin.bin"
KBIN bk_cb,  "build/k_moe_combine.bin"

section .bss
ts:   resq 2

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

; set_cb: rdi = O, rsi = w
set_cb:
    lea rax,[rbx+0x8040]
    lea rdx,[rbx+OFF_OUT]
    mov [rax+0x00],rdx
    mov [rax+0x08],rdi
    lea rdx,[rbx+OFF_BIN+0xA000]
    mov [rax+0x10],rdx
    mov [rax+0x18],rsi
    mov dword [rax+0x20],0      ; wextra
    mov dword [rax+0x24],0      ; oextra
    ret

; run_cb: edi = tokens
run_cb:
    mov edx,edi
    shl edx,8
    lea rdi,[rbx+0x1000]
    lea rsi,[rbx+0x8040]
    mov ecx,256
    xor r8d,r8d
    jmp kfd_dispatch

; bench_cb: edi = tokens -> rax = ns for NITER dispatches
bench_cb:
    push r13
    push r14
    push r15
    mov r13d,edi
    call run_cb
    call now_ns
    mov r14,rax
    mov r15d,NITER
.b:
    mov edi,r13d
    call run_cb
    dec r15d
    jnz .b
    call now_ns
    sub rax,r14
    pop r15
    pop r14
    pop r13
    ret

_start:
    call kfd_init
    mov rdi,0x3D00000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax

    lea rdi,[rbx+0x0000]
    lea rsi,[bk_bin]
    mov ecx,bk_bin_SZ
    rep movsb
    lea rdi,[rbx+0x1000]
    lea rsi,[bk_cb]
    mov ecx,bk_cb_SZ
    rep movsb

    lea rdi,[rbx+OFF_BIN]
    xor eax,eax
    mov ecx,0x30000 / 8
    rep stosq
    lea rdi,[rbx+OFF_OUT]
    xor eax,eax
    mov ecx,0x400000 / 8
    rep stosq
    lea rdi,[rbx+OFF_OB]
    xor eax,eax
    mov ecx,0x3200000 / 8
    rep stosq
    lea rdi,[rbx+OFF_WB]
    xor eax,eax
    mov ecx,0x10000 / 8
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

    ; ---- case A
    lea rdi,[rbx+0x10040]
    mov esi,[rbx+0x10000]
    call run_bin
    lea rdi,[rbx+0x10000+0x10040]
    lea rsi,[rbx+0x10000+0xC040]
    call set_cb
    mov edi,[rbx+0x10004]
    call run_cb

    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+OFF_OUT]
    mov edx,0x50000
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    ; ---- case B / C timing (zero O and w)
    lea rdi,[rbx+0x14040]
    mov esi,[rbx+0x10008]
    call run_bin
    lea rdi,[rbx+OFF_OB]
    lea rsi,[rbx+OFF_WB]
    call set_cb
    mov edi,[rbx+0x1000C]
    call bench_cb
    mov [rbx+OFF_TIME],rax
    mov qword [rbx+OFF_TIME+8],NITER

    lea rdi,[rbx+0x18040]
    mov esi,[rbx+0x10010]
    call run_bin
    mov edi,[rbx+0x10014]
    call bench_cb
    mov [rbx+OFF_TIME+16],rax

    mov edi,AT_FDCWD
    lea rsi,[p_time]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+OFF_TIME]
    mov edx,24
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
