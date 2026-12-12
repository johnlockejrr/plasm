; ============================================================================
; test_gemm8.asm - standalone KFD test of k_gemm_q8_0_nt (Q8_0 x Q8_1 WMMA GEMM, token-tile split, clamped weight rows).
; Reads build/gemm8_in.bin (see verify_gemm8.py): a 3 x 32 B case table {M, K, N, y_stride, split_shift, w_off, x_off, pad}
; followed by the data, runs the kernel once per case and writes build/gemm8_out.bin = 3 x 4 MiB (Y of case c at c * 4 MiB).
; Cases: A M=260 K=8192 N=64 (hyper-connection down shape), B M=8192 K=256 N=32 (up shape, empty splits),
;        C M=130 K=512 N=48 (3 tiles over 2 splits: uneven).
; Run: python3 verify_gemm8.py --gen ; ./build/test_gemm8 ; python3 verify_gemm8.py --check
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini

%define NCASE 3

section .rodata
p_in:  db 'build/gemm8_in.bin',0
p_out: db 'build/gemm8_out.bin',0
align 64
bk_gemm: incbin "build/k_gemm_q8_0_nt.bin"
bk_gemm_SZ equ ($ - bk_gemm)

section .text
global _start

_start:
    call kfd_init
    mov rdi,0x2000000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax
    ; +0 kernel, +0x8000 kernargs (0x80 each), +0x10000 input, +0x800000 + c * 0x400000 Y

    lea rdi,[rbx+0x0000]
    lea rsi,[bk_gemm]
    mov ecx,bk_gemm_SZ
    rep movsb

    lea rdi,[rbx+0x800000]
    xor eax,eax
    mov ecx,(NCASE * 0x400000) / 8
    rep stosq

    mov edi,AT_FDCWD
    lea rsi,[p_in]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    mov r12,rax
    lea r13,[rbx+0x10000]
.rd:
    mov edi,r12d
    mov rsi,r13
    mov edx,0x100000
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .rd_done
    add r13,rax
    jmp .rd
.rd_done:
    mov edi,r12d
    mov eax,SYS_close
    syscall

    xor r13d,r13d                       ; case
.case_lp:
    mov rax,r13
    shl rax,7
    lea r15,[rbx+rax+0x8000]            ; kernarg
    mov rax,r13
    shl rax,5
    lea r14,[rbx+rax+0x10000]           ; case table entry
    mov rax,r13
    shl rax,22
    lea rax,[rbx+rax+0x800000]
    mov [r15+0x00],rax                  ; y
    mov eax,[r14+20]
    lea rax,[rbx+rax+0x10000]
    mov [r15+0x08],rax                  ; W
    mov eax,[r14+24]
    lea rax,[rbx+rax+0x10000]
    mov [r15+0x10],rax                  ; X
    mov ecx,[r14+0]                     ; M
    mov [r15+0x18],ecx
    mov r8d,[r14+4]                     ; K
    mov [r15+0x1C],r8d
    mov eax,[r14+12]                    ; y_stride
    mov [r15+0x20],eax
    mov r9d,eax
    shl r9d,2
    mov [r15+0x30],r9d                  ; y_gstride
    mov eax,r8d
    shr eax,5
    imul eax,eax,40
    mov [r15+0x24],eax                  ; x_stride
    shl eax,2
    mov [r15+0x2C],eax                  ; x_gstride
    mov eax,[r14+8]
    shr eax,4
    mov [r15+0x28],eax                  ; n_tiles
    mov eax,[r14+16]
    mov [r15+0x34],eax                  ; split_shift
    mov edx,ecx
    add edx,63
    shr edx,6                           ; row blocks
    mov ecx,eax
    shl edx,cl                          ; x S
    shl edx,7                           ; x 128 threads
    lea rdi,[rbx+0x0000]
    mov rsi,r15
    mov ecx,128
    mov r8d,2560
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
    mov edi,r12d
    lea rsi,[rbx+0x800000]
    mov rdx,(NCASE * 0x400000)
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
