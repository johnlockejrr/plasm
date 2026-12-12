; ============================================================================
; test_gemm.asm - standalone KFD test + micro-benchmark of k_gemm_q4_0_nt.
; Reads build/gemm_in.bin (see verify_gemm.py), runs two correctness shapes
;   A: M=512  K=2048 N=64  (4 token tiles)
;   B: M=128  K=4096 N=32  (2 token tiles)
; C: M=128 K=2048 N=32 (2 tiles) with padded 4-token groups (group strides), then times 20 dispatches of M=8192 K=2048 with N=256 (16 tiles) and with N=16 (1 tile),
; writes build/gemm_out.bin = Y_A (131072 B) | Y_B (16384 B) | Y_C (18432 B, padded groups) | u64 ns_N256 | u64 ns_N16
; Run: python3 verify_gemm.py --gen ; ./build/test_gemm ; python3 verify_gemm.py --check
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini

%define IN_BYTES   1452032
%define OUT_BYTES  (131072 + 16384 + 18432 + 16)
%define NITER      20

section .rodata
p_in:  db 'build/gemm_in.bin',0
p_out: db 'build/gemm_out.bin',0
%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_gemm, "build/k_gemm_q4_0_nt.bin"

section .bss
ts:   resq 2
gx:   resd 1
gy:   resd 1
gsp:  resd 1                 ; split_shift of the next dispatch

section .text
global _start

; now_ns() -> rax
now_ns:
    mov edi,1                   ; CLOCK_MONOTONIC
    lea rsi,[ts]
    mov eax,228                 ; clock_gettime
    syscall
    mov rax,[ts]
    imul rax,rax,1000000000
    add rax,[ts+8]
    ret

; setup kernarg: rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=n_tiles
set_args:
    lea rax,[rbx+0x8000]
    mov [rax+0x00],rdi
    mov [rax+0x08],rsi
    mov [rax+0x10],rdx
    mov [rax+0x18],ecx
    mov [rax+0x1C],r8d
    ; y_stride = M*4 ; x_stride = K/32*40
    mov r10d,ecx
    shl r10d,2
    mov [rax+0x20],r10d
    mov r10d,r8d
    shr r10d,5
    imul r10d,r10d,40
    mov [rax+0x24],r10d
    mov [rax+0x28],r9d
    mov r11d,[gx]               ; group strides: 0 = contiguous groups
    test r11d,r11d
    jnz .gx_set
    mov r11d,r10d
    shl r11d,2                  ; 4 * x_stride
.gx_set:
    mov [rax+0x2C],r11d
    mov r11d,[gy]
    test r11d,r11d
    jnz .gy_set
    mov r11d,ecx
    shl r11d,4                  ; 4 * y_stride = 16 * M
.gy_set:
    mov [rax+0x30],r11d
    mov r11d,[gsp]
    mov [rax+0x34],r11d
    ret

; run_gemm: ecx=M (kernarg already set) -> dispatch
run_gemm:
    mov edx,ecx
    shr edx,6                   ; M/64 workgroups
    mov ecx,[gsp]
    shl edx,cl                  ; * S splits
    shl edx,7                   ; * 128 threads
    lea rdi,[rbx+0x0000]
    lea rsi,[rbx+0x8000]
    mov ecx,128
    mov r8d,5120
    jmp kfd_dispatch

_start:
    call kfd_init
    mov rdi,0x2000000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax
    ; +0 kernel, +0x8000 kernarg, +0x10000 input, +0x200000 Y_A, +0x220000 Y_B, +0x224000 Y_C, +0x228800 times,
    ; +0x400000 W perf, +0xE00000 X perf, +0x1000000 Y perf

    lea rdi,[rbx+0x0000]
    lea rsi,[bk_gemm]
    mov ecx,bk_gemm_SZ
    rep movsb

    ; zero Y_A/Y_B/times
    lea rdi,[rbx+0x200000]
    xor eax,eax
    mov ecx,0x2A000 / 8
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

    ; ---- case A: W1 @ +0x10000, X1 @ +0x10000+0x90000, N=64 -> 4 tiles
    lea rdi,[rbx+0x200000]
    lea rsi,[rbx+0x10000]
    lea rdx,[rbx+0xA0000]
    mov ecx,512
    mov r8d,2048
    mov r9d,4
    mov dword [gsp],1
    call set_args
    mov ecx,512
    call run_gemm

    ; ---- case B: W2 @ +0x10000+0xB8000, X2 @ +0x10000+0x100000, N=32 -> 2 tiles
    lea rdi,[rbx+0x220000]
    lea rsi,[rbx+0xC8000]
    lea rdx,[rbx+0x110000]
    mov ecx,128
    mov r8d,4096
    mov r9d,2
    mov dword [gsp],2            ; 4 splits for 2 tiles: two workgroups per row block exit at once
    call set_args
    mov ecx,128
    call run_gemm

    ; ---- case C: M=128 K=2048 N=32 with padded 4-token groups (x_gstride = 4*2560+1280, y_gstride = 4*512+256)
    mov dword [gx],11520
    mov dword [gy],2304
    lea rdi,[rbx+0x224000]
    lea rsi,[rbx+0x10000+1212416]
    lea rdx,[rbx+0x10000+1212416+147456]
    mov ecx,128
    mov r8d,2048
    mov r9d,2
    mov dword [gsp],1
    call set_args
    mov ecx,128
    call run_gemm
    mov dword [gx],0
    mov dword [gy],0

    ; ---- perf N=256 (16 tiles)
    lea rdi,[rbx+0x1000000]
    lea rsi,[rbx+0x400000]
    lea rdx,[rbx+0xE00000]
    mov ecx,8192
    mov r8d,2048
    mov r9d,16
    mov dword [gsp],3
    call set_args
    mov ecx,8192
    call run_gemm               ; warm-up
    call now_ns
    mov r14,rax
    mov r15d,NITER
.p1:
    mov ecx,8192
    call run_gemm
    dec r15d
    jnz .p1
    call now_ns
    sub rax,r14
    mov [rbx+0x228800],rax

    ; ---- perf N=16 (1 tile)
    lea rdi,[rbx+0x1000000]
    lea rsi,[rbx+0x400000]
    lea rdx,[rbx+0xE00000]
    mov ecx,8192
    mov r8d,2048
    mov r9d,1
    mov dword [gsp],0
    call set_args
    mov ecx,8192
    call run_gemm
    call now_ns
    mov r14,rax
    mov r15d,NITER
.p2:
    mov ecx,8192
    call run_gemm
    dec r15d
    jnz .p2
    call now_ns
    sub rax,r14
    mov [rbx+0x228808],rax

    ; write output
    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+0x200000]
    mov rdx,OUT_BYTES
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
