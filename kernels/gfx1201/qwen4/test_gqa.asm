; ============================================================================
; test_gqa.asm - standalone KFD test runner for k_gqa_split + k_gqa_combine (generic job player).
;
; Reads build/gqa_job.bin (written by verify_gqa_split.py --gen), copies it into one GPU-visible buffer,
; applies the pointer relocations, runs the dispatch list and writes the requested byte range to
; build/gqa_out.bin.   Kernel slot k lives at buffer + k*0x1000 (0 = k_gqa_split, 1 = k_gqa_combine, 2 = k_gqa_split8).
;
; job file:
;   +0x00 u32 ndisp   +0x04 u32 nreloc   +0x08 u64 file_bytes   +0x10 u64 out_off (image-relative)
;   +0x18 u64 out_len +0x20 u64 img_start (offset of the image inside the job file)
;   +0x40 dispatch table: ndisp x 32 B { u32 kidx, u32 grid_x, u32 block_x, u32 lds, u64 kernarg_off, u64 -}
;         then nreloc x u64 (image-relative offsets of u64 fields to which the image base is added)
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini, kfd_print_str

%define BUF_BYTES   0x4000000          ; 64 MiB
%define JOB_AT      0x10000            ; job file is read to buf + JOB_AT

section .rodata
p_in:   db 'build/gqa_job.bin',0
p_out:  db 'build/gqa_out.bin',0
m_ok:   db 'test_gqa: dispatches done',10,0
m_err:  db 'test_gqa: dispatch FAILED',10,0
%macro KBIN 2
align 64
%1: incbin %2
%1_SZ equ ($ - %1)
%endmacro
KBIN bk_split,   "build/k_gqa_split.bin"
KBIN bk_combine, "build/k_gqa_combine.bin"
KBIN bk_split8,  "build/k_gqa_split8.bin"

section .text
global _start

read_full:                              ; edi = fd, rsi = buf, rdx = len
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
    mov rdi,BUF_BYTES
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    mov rbx,rax                         ; rbx = buffer

    lea rdi,[rbx]
    lea rsi,[bk_split]
    mov ecx,bk_split_SZ
    rep movsb
    lea rdi,[rbx+0x1000]
    lea rsi,[bk_combine]
    mov ecx,bk_combine_SZ
    rep movsb
    lea rdi,[rbx+0x2000]
    lea rsi,[bk_split8]
    mov ecx,bk_split8_SZ
    rep movsb

    mov edi,AT_FDCWD
    lea rsi,[p_in]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    mov r12,rax
    ; header first (to learn the size), then the rest
    mov edi,r12d
    lea rsi,[rbx+JOB_AT]
    mov edx,0x40
    call read_full
    mov rdx,[rbx+JOB_AT+0x08]           ; file_bytes
    sub rdx,0x40
    mov edi,r12d
    lea rsi,[rbx+JOB_AT+0x40]
    call read_full
    mov edi,r12d
    mov eax,SYS_close
    syscall

    mov r13,[rbx+JOB_AT+0x20]
    lea r13,[rbx+r13+JOB_AT]            ; r13 = image base (GPU/CPU address of the same buffer)
    mov r14d,[rbx+JOB_AT+0x00]          ; ndisp
    mov r15d,[rbx+JOB_AT+0x04]          ; nreloc

    ; relocations: table follows the dispatch table
    mov eax,r14d
    shl rax,5
    lea rsi,[rbx+JOB_AT+0x40+rax]       ; rsi = reloc table
    xor ecx,ecx
.rel:
    cmp ecx,r15d
    jae .rel_done
    mov rax,[rsi+rcx*8]
    add [r13+rax],r13
    inc ecx
    jmp .rel
.rel_done:

    ; dispatches
    lea r12,[rbx+JOB_AT+0x40]           ; r12 = dispatch table
    xor ebp,ebp
.disp:
    cmp ebp,r14d
    jae .disp_done
    mov eax,[r12+0x00]                  ; kidx
    shl rax,12
    lea rdi,[rbx+rax]
    mov rsi,[r12+0x10]
    add rsi,r13                         ; kernarg va
    mov edx,[r12+0x04]
    mov ecx,[r12+0x08]
    mov r8d,[r12+0x0C]
    call kfd_dispatch
    test rax,rax
    js .fail
    add r12,32
    inc ebp
    jmp .disp
.disp_done:
    lea rdi,[m_ok]
    call kfd_print_str

    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,(1 | 0o100 | 0o1000)
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov r12,rax
    mov rax,[rbx+JOB_AT+0x10]
    lea rsi,[r13+rax]
    mov rdx,[rbx+JOB_AT+0x18]
    mov edi,r12d
    mov eax,SYS_write
    syscall
    mov edi,r12d
    mov eax,SYS_close
    syscall
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
.fail:
    lea rdi,[m_err]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
