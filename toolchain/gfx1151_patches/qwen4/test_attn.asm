; ============================================================================
; test_attn.asm - standalone KFD job player for k_attn_pf_wmma (needs /dev/kfd).  Generic like test_gqa.asm, plus timing.
;
; Reads build/gqa_job.bin (verify_attn_pf.py --gen), copies it into one GPU-visible buffer, applies the pointer relocations,
; runs the dispatch list and writes the requested byte range to build/gqa_out.bin.  Kernel slot k lives at buffer + k * 0x4000
; (only slot 0 = k_attn_pf_wmma is loaded).  Prints "elapsed_ns 0x<ns>" after every dispatch (wall time incl. queue sync).
; job file format: see test_gqa.asm.
; ============================================================================
bits 64
default rel
%include "../kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_fini, kfd_print_str, kfd_print_hex64

%define BUF_BYTES   0x8000000          ; 128 MiB
%define JOB_AT      0x10000            ; job file is read to buf + JOB_AT (the kernel image sits below, 16 KiB slots)

section .rodata
p_in:   db 'build/gqa_job.bin',0
p_out:  db 'build/gqa_out.bin',0
m_ok:   db 'test_attn: dispatches done',10,0
m_err:  db 'test_attn: dispatch FAILED',10,0
m_el:   db 'elapsed_ns 0x',0
m_nl:   db 10,0
align 64
bk_attn: incbin "build/k_attn_pf_wmma.bin"
bk_attn_SZ equ ($ - bk_attn)

section .bss
ts0:    resq 2
ts1:    resq 2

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
    lea rsi,[bk_attn]
    mov ecx,bk_attn_SZ
    rep movsb

    mov edi,AT_FDCWD
    lea rsi,[p_in]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    mov r12,rax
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
    lea r13,[rbx+r13+JOB_AT]            ; r13 = image base
    mov r14d,[rbx+JOB_AT+0x00]          ; ndisp
    mov r15d,[rbx+JOB_AT+0x04]          ; nreloc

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

    lea r12,[rbx+JOB_AT+0x40]           ; r12 = dispatch table
    xor ebp,ebp
.disp:
    cmp ebp,r14d
    jae .disp_done
    mov edi,1                           ; CLOCK_MONOTONIC
    lea rsi,[ts0]
    mov eax,SYS_clock_gettime
    syscall
    mov eax,[r12+0x00]                  ; kidx
    shl rax,14
    lea rdi,[rbx+rax]
    mov rsi,[r12+0x10]
    add rsi,r13                         ; kernarg va
    mov edx,[r12+0x04]
    mov ecx,[r12+0x08]
    mov r8d,[r12+0x0C]
    call kfd_dispatch
    test rax,rax
    js .fail
    mov edi,1
    lea rsi,[ts1]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[ts1]
    sub rax,[ts0]
    imul rax,rax,1000000000
    add rax,[ts1+8]
    sub rax,[ts0+8]
    mov rdi,rax
    push rdi
    lea rdi,[m_el]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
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
