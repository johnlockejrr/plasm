; ============================================================================
; test_topk.asm - standalone KFD test for k_topk_s1 + k_topk_s2.
; Reads build/topk_in.bin (3 positions x 248320 f32 logits), runs both stages
; for each position with K = 20, 64, 1, writes build/topk_out.bin
; (3 x 0x400 bytes: f32 val[64] at +0, u32 idx[64] at +0x100 per position).
; Run: python3 verify_topk.py --gen ; ./build/test_topk ; python3 verify_topk.py --check
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini

%define V       248320
%define NPOS    3

section .rodata
p_in:  db 'build/topk_in.bin',0
p_out: db 'build/topk_out.bin',0
k_tab: dd 20, 64, 1
%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_s1, "build/k_topk_s1.bin"
KBIN bk_s2, "build/k_topk_s2.bin"

section .text
global _start

; read_full(edi = fd, rsi = buf, rdx = len)
read_full:
    push rbx
    mov ebx,edi
.lp:
    mov edi,ebx
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .done
    add rsi,rax
    sub rdx,rax
    jnz .lp
.done:
    pop rbx
    ret

_start:
    call kfd_init
    mov rdi,0x800000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax
    ; layout: +0 s1, +0x1000 s2, +0x8000 kernargs, +0x10000 + p*0x100000 logits,
    ;         +0x400000 s1 val (64 KiB), +0x420000 s1 idx, +0x440000 + p*0x400 out

    lea rdi,[rbx+0x0000]
    lea rsi,[bk_s1]
    mov ecx,bk_s1_SZ
    rep movsb
    lea rdi,[rbx+0x1000]
    lea rsi,[bk_s2]
    mov ecx,bk_s2_SZ
    rep movsb

    ; zero the output area
    lea rdi,[rbx+0x440000]
    xor eax,eax
    mov ecx,0x1000 / 8
    rep stosq

    ; read the logits
    mov edi,AT_FDCWD
    lea rsi,[p_in]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    mov r12,rax
    xor r13d,r13d
.rd_pos:
    mov edi,r12d
    mov rsi,r13
    shl rsi,20
    lea rsi,[rbx+rsi+0x10000]
    mov edx,V*4
    call read_full
    inc r13d
    cmp r13d,NPOS
    jb .rd_pos
    mov edi,r12d
    mov eax,SYS_close
    syscall

    xor r13d,r13d               ; position
.pos_lp:
    lea rax,[k_tab]
    mov r14d,[rax+r13*4]        ; K
    mov r15,r13
    shl r15,8
    lea r15,[rbx+r15+0x8000]    ; kernarg area for this position (+0 s1, +0x80 s2)
    mov rax,r13
    shl rax,20
    lea rax,[rbx+rax+0x10000]   ; logits of this position
    mov rcx,r13
    imul rcx,0x400
    lea rcx,[rbx+rcx+0x440000]  ; out area of this position

    ; stage 1
    lea rdx,[rbx+0x400000]
    mov [r15+0x00],rdx
    lea rdx,[rbx+0x420000]
    mov [r15+0x08],rdx
    mov [r15+0x10],rax
    mov dword [r15+0x18],V
    mov [r15+0x1C],r14d
    lea rdi,[rbx+0x0000]
    mov rsi,r15
    mov edx,256*256
    mov ecx,256
    mov r8d,2048
    push rcx
    call kfd_dispatch
    pop rcx

    ; stage 2
    mov rcx,r13
    imul rcx,0x400
    lea rcx,[rbx+rcx+0x440000]
    mov [r15+0x80],rcx          ; out_val
    lea rdx,[rcx+0x100]
    mov [r15+0x88],rdx          ; out_idx
    lea rdx,[rbx+0x400000]
    mov [r15+0x90],rdx          ; in_val
    lea rdx,[rbx+0x420000]
    mov [r15+0x98],rdx          ; in_idx
    mov [r15+0xA0],r14d
    mov dword [r15+0xA4],0
    lea rdi,[rbx+0x1000]
    lea rsi,[r15+0x80]
    mov edx,256
    mov ecx,256
    mov r8d,2048
    call kfd_dispatch

    inc r13d
    cmp r13d,NPOS
    jb .pos_lp

    ; write build/topk_out.bin
    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+0x440000]
    mov rdx,NPOS*0x400
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
