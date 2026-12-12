; ============================================================================
; test_dn6.asm - standalone KFD test + benchmark: k_moe_bin -> k_quant_q8_1 -> k_moe_dn_q6k_grp (see verify_dn6.py).
; Case A (N=40, 12 experts) -> build/dn6_out.bin = Q8_1 rows (0x100000 B) | O (0x400000 B)
; Cases B/C (N=256 / 512 over 256 experts, zero weights): 10 timed dispatches each -> build/dn6_time.bin
;   = u64 ns (N=256) | u64 iterations | u64 ns (N=512)
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini

%define IN_BYTES   11436032
%define OFF_BIN    0x1000000
%define OFF_XQ     0x1100000
%define OFF_O      0x1700000
%define OFF_WB     0x6000000
%define OFF_TIME   0x13F00000
%define NITER      10

section .rodata
p_in:   db 'build/dn6_in.bin',0
p_out:  db 'build/dn6_out.bin',0
p_time: db 'build/dn6_time.bin',0
%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_bin, "build/k_moe_bin.bin"
KBIN bk_q8,  "build/k_quant_q8_1.bin"
KBIN bk_dn,  "build/k_moe_dn_q6k_grp.bin"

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

; set_dn: rdi = Wdown
set_dn:
    lea rax,[rbx+0x8040]
    lea rdx,[rbx+OFF_BIN]
    mov [rax+0x00],rdx
    mov [rax+0x08],rdi
    lea rdx,[rbx+OFF_XQ]
    mov [rax+0x10],rdx
    lea rdx,[rbx+OFF_O]
    mov [rax+0x18],rdx
    mov dword [rax+0x20],640
    mov dword [rax+0x24],512
    mov dword [rax+0x28],2048
    mov dword [rax+0x2C],5
    ret

; run_dn: edi = workgroups
run_dn:
    mov edx,edi
    shl edx,7
    lea rdi,[rbx+0x2000]
    lea rsi,[rbx+0x8040]
    mov ecx,128
    mov r8d,5120
    jmp kfd_dispatch

; bench_dn: edi = n_wg -> rax = ns for NITER dispatches
bench_dn:
    push r13
    push r14
    push r15
    mov r13d,edi
    call run_dn                 ; warm-up
    call now_ns
    mov r14,rax
    mov r15d,NITER
.b:
    mov edi,r13d
    call run_dn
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
    mov rdi,0x14000000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax

    lea rdi,[rbx+0x0000]
    lea rsi,[bk_bin]
    mov ecx,bk_bin_SZ
    rep movsb
    lea rdi,[rbx+0x1000]
    lea rsi,[bk_q8]
    mov ecx,bk_q8_SZ
    rep movsb
    lea rdi,[rbx+0x2000]
    lea rsi,[bk_dn]
    mov ecx,bk_dn_SZ
    rep movsb

    lea rdi,[rbx+OFF_BIN]
    xor eax,eax
    mov ecx,0x30000 / 8
    rep stosq
    lea rdi,[rbx+OFF_XQ]
    xor eax,eax
    mov ecx,0x500000 / 8
    rep stosq
    lea rdi,[rbx+OFF_O]
    xor eax,eax
    mov ecx,0x400000 / 8
    rep stosq
    lea rdi,[rbx+OFF_WB]
    xor eax,eax
    mov ecx,0xD300000 / 8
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

    ; ---- case A: bin -> quantise H rows -> down
    lea rdi,[rbx+0x10040]
    mov esi,[rbx+0x10000]
    call run_bin
    mov eax,[rbx+OFF_BIN+4]     ; total padded rows
    shl eax,9                   ; * 512 elements
    mov r13d,eax
    lea rax,[rbx+0x8080]
    lea rdx,[rbx+OFF_XQ]
    mov [rax+0x00],rdx
    lea rdx,[rbx+0x20000]
    mov [rax+0x08],rdx
    mov [rax+0x10],r13d
    mov dword [rax+0x14],0
    lea rdi,[rbx+0x1000]
    lea rsi,[rbx+0x8080]
    mov edx,r13d
    mov ecx,32
    xor r8d,r8d
    call kfd_dispatch
    lea rdi,[rbx+0x120000]
    call set_dn
    mov edi,[rbx+0x1000C]
    call run_dn

    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+OFF_XQ]
    mov edx,0x100000
    mov eax,SYS_write
    syscall
    mov edi,r12d
    lea rsi,[rbx+OFF_O]
    mov edx,0x400000
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    ; ---- case B / C: timing
    lea rdi,[rbx+0x14040]
    mov esi,[rbx+0x10010]
    call run_bin
    lea rdi,[rbx+OFF_WB]
    call set_dn
    mov edi,[rbx+0x1001C]
    call bench_dn
    mov [rbx+OFF_TIME],rax
    mov qword [rbx+OFF_TIME+8],NITER

    lea rdi,[rbx+0x18040]
    mov esi,[rbx+0x10020]
    call run_bin
    mov edi,[rbx+0x1002C]
    call bench_dn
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
