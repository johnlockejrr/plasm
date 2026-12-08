; ============================================================================
; kernels/gfx1201/kfd.asm - Pure x86-64 NASM Zero-Libc /dev/kfd Driver
;
; Zero ROCm, zero libhsa, zero libc, zero C code.
; Talks directly to /dev/kfd + /dev/dri/renderD130 via raw Linux syscalls
; for AMD RDNA4 (gfx1201 / Navi 48) hardware AQL compute dispatch.
;
; Exports:
;   kfd_init() -> rax (0 on success, <0 negative stage code on error)
;   kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
;       Allocates & maps VRAM or coherent GTT (CPU VA == GPU VA when
;       KFD_MEM_PUBLIC is set in flags).
;   kfd_dispatch(rdi = kernel_desc_va, rsi = kernarg_va,
;                edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax (0 ok, -1 timeout)
;       Writes 64-byte HSA AQL packet to ring, rings BAR2 doorbell, awaits
;       64-bit amd_signal_t completion fence.
;       Note: grid_x is TOTAL work-items in X (multiple of block_x).
;   kfd_fini() -> void
;   kfd_print_str(rdi = zstr) -> void
;   kfd_print_hex64(rdi = val) -> void
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%define KFD_RING_SIZE       0x80000     ; 512 KiB = 8192 AQL packets
%define KFD_RING_MASK       8191        ; packet index mask
%define KFD_CWSR_ALLOC_SZ   0x1d57000
%define KFD_CWSR_SIZE       0x1d47000
%define KFD_CTL_STACK_SZ    0x7000

section .rodata
p_kfd:          db '/dev/kfd',0
p_gpu_id:       db '/sys/class/kfd/kfd/topology/nodes/1/gpu_id',0
p_render:       db '/dev/dri/renderD130',0

section .bss
align 16
fd_kfd:         resd 1
fd_drm:         resd 1
gpu_id:         resd 1
queue_id:       resd 1
gpuvm_base:     resq 1
va_cursor:      resq 1
va_ring:        resq 1
va_eop:         resq 1
va_ptrs:        resq 1
va_sig:         resq 1
va_cwsr:        resq 1
doorbell_ptr:   resq 1
wptr_val:       resq 1

h_ring:         resq 1
h_eop:          resq 1
h_ptrs:         resq 1
h_sig:          resq 1
h_cwsr:         resq 1

align 16
sysfs_buf:      resb 64
ioc_buf:        resb 128
hex_buf:        resb 32

section .text
global kfd_init
global kfd_alloc
global kfd_dispatch
global kfd_enqueue
global kfd_kick
global kfd_sync
global kfd_fini
global kfd_print_str
global kfd_print_hex64

; ----------------------------------------------------------------------------
; Minimal zero-libc print helpers
; ----------------------------------------------------------------------------
kfd_print_str:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi+rdx],0
    je .go
    inc edx
    jmp .len
.go:
    mov rsi,rdi
    mov edi,1
    mov eax,SYS_write
    syscall
    pop rdi
    ret

kfd_print_hex64:
    lea rsi,[hex_buf]
    mov ecx,16
.lp:
    rol rdi,4
    mov eax,edi
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,('a' - '0' - 10)
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    lea rdi,[hex_buf]
    jmp kfd_print_str

; parse_u32(rdi = ascii) -> eax
parse_u32:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    inc rdi
    jmp .lp
.done:
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_alloc_at(rdi=va, rsi=size, edx=flags, rcx=&handle, r8d=do_mmap)
; Returns rax = 0 on success, <0 on error
; ----------------------------------------------------------------------------
kfd_alloc_at:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; va
    mov r13,rsi                 ; size
    mov r14d,edx                ; flags
    mov r15,rcx                 ; &handle
    mov ebx,r8d                 ; do_mmap_cpu

    ; Zero ioc_buf
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[ioc_buf]
    mov [rdx+0],r12             ; va_addr
    mov [rdx+8],r13             ; size
    mov eax,[gpu_id]
    mov [rdx+32],eax            ; gpu_id
    mov [rdx+36],r14d           ; flags

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err

    lea rdx,[ioc_buf]
    mov rax,[rdx+16]            ; handle
    mov [r15],rax
    mov r9,[rdx+24]             ; mmap_offset

    test ebx,ebx
    jz .map_gpu
    mov rdi,r12                 ; addr = va
    mov rsi,r13                 ; length = size
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED
    mov r8d,[fd_drm]
    mov eax,SYS_mmap
    syscall
    cmp rax,r12
    jne .mmap_err

.map_gpu:
    lea rdx,[ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax             ; handle
    lea rax,[gpu_id]
    mov [rdx+8],rax             ; device_ids_array_ptr
    mov dword [rdx+16],1        ; n_devices
    mov dword [rdx+20],0        ; n_success

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_MAP_MEMORY_TO_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err

    xor eax,eax
    jmp .done
.mmap_err:
    mov rax,-12
.err:
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_init() -> rax (0 on success, negative stage code on failure)
; ----------------------------------------------------------------------------
kfd_init:
    push rbx
    push r12
    push r13

    ; 1. Read gpu_id from sysfs
    mov edi,AT_FDCWD
    lea rsi,[p_gpu_id]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e1
    mov r12,rax
    mov rdi,r12
    lea rsi,[sysfs_buf]
    mov edx,63
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .e1
    mov byte [sysfs_buf+rax],0
    mov rdi,r12
    mov eax,SYS_close
    syscall
    lea rdi,[sysfs_buf]
    call parse_u32
    mov [gpu_id],eax

    ; 2. Open /dev/kfd
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e2
    mov [fd_kfd],eax

    ; 3. Open /dev/dri/renderD130
    mov edi,AT_FDCWD
    lea rsi,[p_render]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e3
    mov [fd_drm],eax

    ; 4. AMDKFD_IOC_ACQUIRE_VM
    lea rdx,[ioc_buf]
    mov eax,[fd_drm]
    mov [rdx+0],eax
    mov eax,[gpu_id]
    mov [rdx+4],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ACQUIRE_VM
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e4

    ; 5. Assign fixed internal VAs inside GPUVM aperture
    mov rax,0x0000001000000000
    mov [gpuvm_base],rax
    mov [va_ring],rax           ; +0x00000000 : 64 KiB AQL ring
    add rax,0x00100000
    mov [va_eop],rax            ; +0x00100000 : 4 KiB EOP in VRAM
    add rax,0x00100000
    mov [va_ptrs],rax           ; +0x00200000 : 4 KiB dedicated wptr/rptr BO
    add rax,0x00100000
    mov [va_sig],rax            ; +0x00300000 : 4 KiB completion signal BO
    add rax,0x00100000
    mov [va_cwsr],rax           ; +0x00400000 : CWSR buffer (~30 MiB)
    add rax,0x02000000
    mov [va_cursor],rax         ; +0x02400000 : user bump allocator base

    ; 6. Allocate AQL ring (64 KiB, executable coherent GTT)
    mov rdi,[va_ring]
    mov rsi,KFD_RING_SIZE
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ring]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e6

    ; 7. Allocate 4 KiB EOP buffer in VRAM
    mov rdi,[va_eop]
    mov rsi,4096
    mov edx,KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE
    lea rcx,[h_eop]
    xor r8d,r8d
    call kfd_alloc_at
    test rax,rax
    js .e7

    ; 8. Allocate dedicated 4 KiB wptr/rptr page
    mov rdi,[va_ptrs]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ptrs]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e8

    ; 8b. Allocate 4 KiB completion signal page
    mov rdi,[va_sig]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_sig]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e8

    ; 9. Allocate CWSR buffer
    mov rdi,[va_cwsr]
    mov rsi,KFD_CWSR_ALLOC_SZ
    mov edx,KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT
    lea rcx,[h_cwsr]
    xor r8d,r8d
    call kfd_alloc_at
    test rax,rax
    js .e9

    ; Zero ring, then mark every 64-byte AQL packet slot header = 0x0001 (HSA_PACKET_TYPE_INVALID)
    mov rdi,[va_ring]
    xor eax,eax
    mov ecx,KFD_RING_SIZE / 8
    rep stosq
    mov rdi,[va_ring]
    mov ecx,(KFD_RING_SIZE / 64)
.init_ring:
    mov word [rdi],1            ; HSA_PACKET_TYPE_INVALID
    add rdi,64
    dec ecx
    jnz .init_ring
    mov rdi,[va_ptrs]
    xor eax,eax
    mov ecx,4096 / 8
    rep stosq
    mov rdi,[va_sig]
    mov ecx,4096 / 8
    rep stosq
    mov qword [wptr_val],0

    ; 10. Create AQL compute queue
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[ioc_buf]
    mov rax,[va_ring]
    mov [rdx+0],rax             ; ring_base_address
    mov rax,[va_ptrs]
    mov [rdx+8],rax             ; write_pointer_address
    add rax,0x40
    mov [rdx+16],rax            ; read_pointer_address
    mov dword [rdx+32],KFD_RING_SIZE
    mov eax,[gpu_id]
    mov [rdx+36],eax
    mov dword [rdx+40],KFD_QUEUE_TYPE_COMPUTE_AQL
    mov dword [rdx+44],100
    mov dword [rdx+48],7
    mov rax,[va_eop]
    mov [rdx+56],rax
    mov qword [rdx+64],4096
    mov rax,[va_cwsr]
    mov [rdx+72],rax
    mov dword [rdx+80],KFD_CWSR_SIZE
    mov dword [rdx+84],KFD_CTL_STACK_SZ

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_QUEUE
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e10

    mov eax,[ioc_buf+52]
    mov [queue_id],eax

    ; 11. Map BAR2 hardware doorbell page
    mov r12,[ioc_buf+24]
    mov r9,r12
    and r9,-4096
    and r12,4095

    xor edi,edi
    mov rsi,8192
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .e11
    add rax,r12
    mov [doorbell_ptr],rax

    xor eax,eax
    jmp .ret

.e1:  mov rax,-1
      jmp .ret
.e2:  mov rax,-2
      jmp .ret
.e3:  mov rax,-3
      jmp .ret
.e4:  mov rax,-4
      jmp .ret
.e6:  mov rax,-6
      jmp .ret
.e7:  mov rax,-7
      jmp .ret
.e8:  mov rax,-8
      jmp .ret
.e9:  mov rax,-9
      jmp .ret
.e10: mov rax,-10
      jmp .ret
.e11: mov rax,-11
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
; ----------------------------------------------------------------------------
kfd_alloc:
    push rbx
    push r12
    push r13
    sub rsp,16                  ; [rsp+0] = handle out

    ; Page-align size up to 4096 bytes
    add rdi,4095
    and rdi,-4096
    mov r12,rdi                 ; aligned size
    mov r13d,esi                ; flags

    ; Bump VA cursor (64 KiB aligned)
    mov rbx,[va_cursor]
    mov rax,r12
    add rax,0xFFFF
    and rax,-0x10000
    add rax,rbx
    mov [va_cursor],rax

    ; do_mmap_cpu = 1 if (flags & KFD_MEM_PUBLIC)
    xor r8d,r8d
    test r13d,KFD_MEM_PUBLIC
    jz .no_cpu
    mov r8d,1
.no_cpu:
    mov rdi,rbx                 ; va
    mov rsi,r12                 ; size
    mov edx,r13d                ; flags
    lea rcx,[rsp]               ; &handle
    call kfd_alloc_at
    test rax,rax
    js .fail

    mov rax,rbx                 ; return va
    mov rdx,[rsp]               ; return handle
    jmp .out
.fail:
    xor eax,eax
    xor edx,edx
.out:
    add rsp,16
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_dispatch(rdi = kernel_desc_va, rsi = kernarg_va,
;              edx = grid_x, ecx = block_x, r8d = lds_bytes) -> rax (0 ok, -1 timeout)
; ----------------------------------------------------------------------------
kfd_dispatch:
    push rbx
    push r12

    ; Prepare completion signal
    mov rbx,[va_sig]
    mov qword [rbx+0],AMD_SIGNAL_KIND_USER
    mov qword [rbx+8],1

    ; Compute packet slot = (wptr & KFD_RING_MASK) * 64
    mov rax,[wptr_val]
    mov r12,rax
    and eax,KFD_RING_MASK
    shl eax,6
    add rax,[va_ring]

    ; Fill 64-byte HSA AQL Kernel Dispatch Packet (header written last)
    mov word  [rax+0x02],1      ; setup = 1D
    mov word  [rax+0x04],cx     ; workgroup_size_x
    mov word  [rax+0x06],1      ; workgroup_size_y
    mov word  [rax+0x08],1      ; workgroup_size_z
    mov word  [rax+0x0A],0      ; reserved0
    mov dword [rax+0x0C],edx    ; grid_size_x (total work-items)
    mov dword [rax+0x10],1      ; grid_size_y
    mov dword [rax+0x14],1      ; grid_size_z
    mov dword [rax+0x18],0      ; private_segment_size
    mov dword [rax+0x1C],r8d    ; group_segment_size (LDS bytes)
    mov [rax+0x20],rdi          ; kernel_object
    mov [rax+0x28],rsi          ; kernarg_address
    mov qword [rax+0x30],0      ; reserved2
    mov [rax+0x38],rbx          ; completion_signal

    ; Publish AQL header with store fence
    sfence
    mov word [rax+0x00],AQL_HDR_KERNEL_DISPATCH_SYS
    sfence

    ; Advance wptr (new_wptr = old_wptr + 1) and ring BAR2 doorbell with new_wptr
    inc r12                     ; new_wptr (1, 2, 3, ...)
    mov [wptr_val],r12
    mov rax,[va_ptrs]
    mov [rax],r12
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r12
    sfence

    ; Spin on completion signal until value == 0
    mov rcx,500000000
.wait:
    cmp qword [rbx+8],0
    je .done
    test ecx,0xFFFFF
    jnz .no_reknock
    mov rax,[doorbell_ptr]
    mov [rax],r12
    sfence
.no_reknock:
    pause
    dec rcx
    jnz .wait
    mov rax,-1
    jmp .ret
.done:
    lfence
    xor eax,eax
.ret:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va,
;             edx = grid_x, ecx = block_x, r8d = lds_bytes, r9d = barrier_flag)
; Writes a 64-byte HSA AQL Kernel Dispatch Packet with completion_signal = 0
; and advances wptr_val without ringing the doorbell or waiting.
; Preserves rbx, rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_enqueue:
    mov rax,[wptr_val]
    mov r10,rax
    and eax,KFD_RING_MASK
    shl eax,6
    add rax,[va_ring]

    mov word  [rax+0x02],1      ; setup = 1D
    mov word  [rax+0x04],cx     ; workgroup_size_x
    mov word  [rax+0x06],1      ; workgroup_size_y
    mov word  [rax+0x08],1      ; workgroup_size_z
    mov word  [rax+0x0A],0      ; reserved0
    mov dword [rax+0x0C],edx    ; grid_size_x (total work-items)
    mov dword [rax+0x10],1      ; grid_size_y
    mov dword [rax+0x14],1      ; grid_size_z
    mov dword [rax+0x18],0      ; private_segment_size
    mov dword [rax+0x1C],r8d    ; group_segment_size (LDS bytes)
    mov [rax+0x20],rdi          ; kernel_object
    mov [rax+0x28],rsi          ; kernarg_address
    mov qword [rax+0x30],0      ; reserved2
    mov qword [rax+0x38],0      ; completion_signal = 0

    mov r11d,AQL_HDR_KERNEL_DISPATCH_NOBAR
    test r9d,r9d
    jz .hdr_go
    mov r11d,AQL_HDR_KERNEL_DISPATCH
    cmp r9d,2
    jne .hdr_go
    mov r11d,AQL_HDR_KERNEL_DISPATCH_SYS
.hdr_go:
    sfence
    mov word [rax+0x00],r11w

    inc r10
    mov [wptr_val],r10
    ret

; ----------------------------------------------------------------------------
; kfd_kick() -> void
; Publishes wptr_val and rings BAR2 doorbell without waiting.
; ----------------------------------------------------------------------------
kfd_kick:
    mov r10,[wptr_val]
    sfence
    mov rax,[va_ptrs]
    mov [rax],r10
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
    ret

; ----------------------------------------------------------------------------
; kfd_sync() -> rax (0 ok, -1 timeout)
; Appends a BARRIER_AND packet with completion_signal = va_sig, rings BAR2
; doorbell, and waits until GPU completes all enqueued packets.
; ----------------------------------------------------------------------------
kfd_sync:
    push rbx
    push r12

    mov rbx,[va_sig]
    mov qword [rbx+0],AMD_SIGNAL_KIND_USER
    mov qword [rbx+8],1

    mov rax,[wptr_val]
    mov r12,rax
    and eax,KFD_RING_MASK
    shl eax,6
    add rax,[va_ring]

    mov word  [rax+0x02],0      ; reserved0
    mov dword [rax+0x04],0      ; reserved1
    mov qword [rax+0x08],0      ; dep_signal[0]
    mov qword [rax+0x10],0      ; dep_signal[1]
    mov qword [rax+0x18],0      ; dep_signal[2]
    mov qword [rax+0x20],0      ; dep_signal[3]
    mov qword [rax+0x28],0      ; dep_signal[4]
    mov qword [rax+0x30],0      ; reserved2
    mov [rax+0x38],rbx          ; completion_signal = va_sig

    sfence
    mov word [rax+0x00],AQL_HDR_BARRIER_AND
    sfence

    inc r12
    mov [wptr_val],r12
    mov rax,[va_ptrs]
    mov [rax],r12
    sfence
    mov rax,[doorbell_ptr]
    mov [rax],r12
    sfence

    mov rcx,500000000
.wait:
    cmp qword [rbx+8],0
    je .done
    test ecx,0xFFFFF
    jnz .no_reknock
    mov rax,[doorbell_ptr]
    mov [rax],r12
    sfence
.no_reknock:
    pause
    dec rcx
    jnz .wait
    ; Debug: print rptr and wptr on timeout
    mov rax,[va_ptrs]
    mov rdi,[rax+0x40]
    call kfd_print_hex64
    mov rdi,[wptr_val]
    call kfd_print_hex64
    mov rax,-1
    jmp .ret
.done:
    lfence
    xor eax,eax
.ret:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_fini() -> void
; ----------------------------------------------------------------------------
kfd_fini:
    lea rdx,[ioc_buf]
    mov eax,[queue_id]
    mov [rdx+0],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_DESTROY_QUEUE
    mov eax,SYS_ioctl
    syscall

    mov edi,[fd_drm]
    mov eax,SYS_close
    syscall
    mov edi,[fd_kfd]
    mov eax,SYS_close
    syscall
    ret
