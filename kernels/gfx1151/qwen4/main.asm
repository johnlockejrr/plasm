; ============================================================================
; kernels/gfx1151/qwen4/main.asm - Zero-Libc Qwen4-35B-A3B RDNA3.5 (/dev/kfd) Engine
;
; Pure x86-64 NASM static ELF (nasm + ld -static -nostdlib -z noexecstack).
; Runs full 40-layer Qwen4-35B-A3B (Hyper-Connections HC-4, Layer-1 Engram PLE,
; 30x Gated DeltaNet with sigmoid gate, 10x Full Attention with partial RoPE,
; 256-expert top-8 MoE + shared expert) on live AMD Navi 48 (gfx1151)!
; ============================================================================

bits 64
default rel

%include "../kfd_consts.inc"
%include "qwen4_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

extern qwen4_load_models
extern qwen4_embed_token
extern qwen4_ple_lookup
extern g_layers
extern g_output_w
extern g_out_hc_norm
extern g_out_hc_down
extern g_out_hc_up
extern g_ple_key
extern g_ple_val
extern g_ple_nk
extern g_ple_nq
extern g_ple_nc
extern g_ple_conv
extern g_mtp_enorm
extern g_mtp_hnorm
extern g_mtp_eh_proj
extern g_mtp_hc_norm
extern g_mtp_hc_down
extern g_mtp_hc_up
extern g_draft_output_q4

extern tok_init
extern tok_encode_chat_prompt
extern tok_print
extern g_tok_im_end

section .rodata
rel_s1:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',0
rel_s2:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',0
def_prompt:     db 'Explain in two short sentences what a GPU is.',0

m_banner:       db '=== QWEN4-35B-A3B PURE-NASM RDNA3.5 (gfx1151) ZERO-LIBC /dev/kfd ENGINE ===',10,0
m_prompt_hdr:   db 'Prompt: ',0
m_prefill:      db 'Prefilling prompt tokens...',10,0
m_gen_hdr:      db '--- Output ---',10,0
m_gen_end:      db 10,'--------------',10,0
m_stats_tok:    db 'Decoded tokens: ',0
m_stats_ms:     db '  Decode time (ms): ',0
m_stats_tps:    db '  Speed (tok/s x100): ',0
m_stats_mtp:    db '  MTP steps: ',0
m_stats_acc:    db '  Avg tok/step (x100): ',0
m_fail:         db 'QWEN4-KFD FAIL code=0x',0
m_nl:           db 10,0
%ifdef PLASM_SNAP_VERIFY
m_snap_ok:      db 'SNAPCOPY OK',10,0
m_snap_bad:     db 'SNAPCOPY MISMATCH',10,0
%endif
%ifdef PLASM_PROFILE
m_prof_b:       db 'PROFBEGIN prefill',10,0
stg_tab:        dw 453,454,455,457,458,459,461,462   ; stage id -> profile bucket (code offset >> 10: KSLOT_STG_* in qwen4_consts.inc)
m_prof_bd:      db 'PROFBEGIN decode',10,0
m_prof_s:       db 'PROF slot=',0
m_prof_n:       db ' n=',0
m_prof_t:       db ' ns=',0
m_prof_w:       db 'PROFWALL ns=',0
m_prof_k:       db ' tokens=',0
m_prof_e:       db 'PROFEND',10,0
m_prof_st:      db ' steps=',0
m_prof_ph:      db ' ph=',0
%endif
s_opt_serve:    db '--serve',0

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

INCBIN_K bk_gemv_q8,     "build/k_gemv_q8.bin"
INCBIN_K bk_gemv_f32,    "build/k_gemv_f32.bin"
INCBIN_K bk_gemv_bf16,   "build/k_gemv_bf16.bin"
INCBIN_K bk_gemv_q5k,    "build/k_gemv_q5k.bin"
INCBIN_K bk_moe_q4k,     "build/k_moe_q4k.bin"
INCBIN_K bk_moe_q5k,     "build/k_moe_q5k.bin"
INCBIN_K bk_moe_q6k,     "build/k_moe_q6k.bin"
INCBIN_K bk_moe_iq4xs,   "build/k_moe_iq4xs.bin"
INCBIN_K bk_hc_norm,     "build/k_hc_norm.bin"
INCBIN_K bk_hc_pre_mix,  "build/k_hc_pre_mix.bin"
INCBIN_K bk_hc_combine,  "build/k_hc_combine.bin"
INCBIN_K bk_ple_gate,    "build/k_ple_gate.bin"
INCBIN_K bk_ple_conv,    "build/k_ple_conv_add.bin"
INCBIN_K bk_conv4_silu,  "build/k_conv4_silu.bin"
INCBIN_K bk_delta128,    "build/k_delta128.bin"
INCBIN_K bk_qk_norm_rope,"build/k_qk_norm_rope.bin"
INCBIN_K bk_gqa_gate,    "build/k_gqa_gate.bin"
INCBIN_K bk_moe_router,  "build/k_moe_router.bin"
INCBIN_K bk_swiglu,      "build/k_swiglu.bin"
INCBIN_K bk_scale_silu,  "build/k_scale_silu.bin"
INCBIN_K bk_add_shexp,   "build/k_add_shexp.bin"
INCBIN_K bk_argmax_s1,   "build/k_argmax_s1.bin"
INCBIN_K bk_argmax_s2,   "build/k_argmax_s2.bin"
INCBIN_K bk_zero_f32,    "build/k_zero_f32.bin"
INCBIN_K bk_init_hc,     "build/k_init_hc.bin"
INCBIN_K bk_quant_q8_1,  "build/k_quant_q8_1.bin"
INCBIN_K bk_mtp_pack_eh, "build/k_mtp_pack_eh.bin"
INCBIN_K bk_copy_f32,    "build/k_copy_f32.bin"
INCBIN_K bk_gemv_q8_b4,  "build/k_gemv_q8_b4.bin"
INCBIN_K bk_delta128_b4, "build/k_delta128_b4.bin"
INCBIN_K bk_conv4_b4,    "build/k_conv4_silu_b4.bin"
INCBIN_K bk_gemv_q4_0,   "build/k_gemv_q4_0.bin"
INCBIN_K bk_hc_comb_norm,"build/k_hc_comb_norm.bin"
INCBIN_K bk_gemm_q8_0_nt,"build/k_gemm_q8_0_nt.bin"
INCBIN_K bk_gdn_norm_gate_q8_g, "build/k_gdn_norm_gate_q8_g.bin"
INCBIN_K bk_delta128_b4_pf, "build/k_delta128_b4_pf.bin"
INCBIN_K bk_conv4_silu_pf, "build/k_conv4_silu_pf.bin"
INCBIN_K bk_gemm_q5k_nt,"build/k_gemm_q5k_nt.bin"
INCBIN_K bk_scale_silu_g, "build/k_scale_silu_g.bin"
INCBIN_K bk_hc_pre_mix_g, "build/k_hc_pre_mix_g.bin"
INCBIN_K bk_hc_comb_norm_g,"build/k_hc_comb_norm_g.bin"
INCBIN_K bk_moe_gu_q4k,  "build/k_moe_gu_q4k.bin"
INCBIN_K bk_moe_gu_q5k,  "build/k_moe_gu_q5k.bin"
INCBIN_K bk_moe_gu_iq4xs,"build/k_moe_gu_iq4xs.bin"
INCBIN_K bk_gemv_q4_0_b4,"build/k_gemv_q4_0_b4.bin"
INCBIN_K bk_moe_dedup_b4,"build/k_moe_dedup_b4.bin"
INCBIN_K bk_moe_dn_q5k,  "build/k_moe_dn_q5k.bin"
INCBIN_K bk_moe_dn_q6k,  "build/k_moe_dn_q6k.bin"
INCBIN_K bk_hc_up_mix,   "build/k_hc_up_mix_b4.bin"
INCBIN_K bk_rtr_dedup,   "build/k_router_select_dedup_b4.bin"
INCBIN_K bk_gemv_q4_0_b6,"build/k_gemv_q4_0_b6.bin"
INCBIN_K bk_gemv_q8_b6,  "build/k_gemv_q8_b6.bin"
INCBIN_K bk_conv4_b6,    "build/k_conv4_silu_b6.bin"
INCBIN_K bk_delta128_b6, "build/k_delta128_b6.bin"
INCBIN_K bk_moe_dedup_b6,"build/k_moe_dedup_b6.bin"
INCBIN_K bk_moe_gu_q4k_b128,"build/k_moe_gu_q4k_b128.bin"
INCBIN_K bk_moe_gu_q5k_b128,"build/k_moe_gu_q5k_b128.bin"
INCBIN_K bk_moe_gu_iq4xs_b128,"build/k_moe_gu_iq4xs_b128.bin"
INCBIN_K bk_moe_dn_q5k_b128,"build/k_moe_dn_q5k_b128.bin"
INCBIN_K bk_moe_dn_q6k_b128,"build/k_moe_dn_q6k_b128.bin"
INCBIN_K bk_gemv_q4_0_b4_fast,"build/k_gemv_q4_0_b4_fast.bin"
INCBIN_K bk_gemv_q8_b4_fast,"build/k_gemv_q8_b4_fast.bin"
INCBIN_K bk_delta128_b4_fast,"build/k_delta128_b4_fast.bin"
INCBIN_K bk_gdn_norm_gate_q8,"build/k_gdn_norm_gate_q8.bin"
INCBIN_K bk_lmhead_b4_r128,"build/k_lmhead_q4_0_b4_r128.bin"
INCBIN_K bk_lmhead_b1_r128,"build/k_lmhead_q4_0_b1_r128.bin"
INCBIN_K bk_argmax_partials,"build/k_argmax_partials.bin"
INCBIN_K bk_gqa_gate_fast, "build/k_gqa_gate_fast.bin"
INCBIN_K bk_gemv_q8_b4_k256,"build/k_gemv_q8_b4_k256.bin"
INCBIN_K bk_gemv_q8_b4_k8192,"build/k_gemv_q8_b4_k8192.bin"
INCBIN_K bk_topk_s1,"build/k_topk_s1.bin"
INCBIN_K bk_topk_s2,"build/k_topk_s2.bin"
INCBIN_K bk_gqa_split,"build/k_gqa_split.bin"
INCBIN_K bk_gqa_combine,"build/k_gqa_combine.bin"
INCBIN_K bk_gqa_split8,"build/k_gqa_split8.bin"
%ifdef PLASM_ATTN_WMMA
INCBIN_K bk_attn_pf,"build/k_attn_pf_wmma.bin"
%endif
%ifdef PLASM_LAYER_MAJOR
INCBIN_K bk_gemm_q4_0_nt,"build/k_gemm_q4_0_nt.bin"
%ifdef PLASM_GROUPED_MOE
INCBIN_K bk_moe_bin,"build/k_moe_bin.bin"
INCBIN_K bk_moe_gu_q4k_grp,"build/k_moe_gu_q4k_grp.bin"
INCBIN_K bk_moe_gu_q5k_grp,"build/k_moe_gu_q5k_grp.bin"
INCBIN_K bk_moe_gu_iq4xs_grp,"build/k_moe_gu_iq4xs_grp.bin"
INCBIN_K bk_moe_dn_q5k_grp,"build/k_moe_dn_q5k_grp.bin"
INCBIN_K bk_moe_dn_q6k_grp,"build/k_moe_dn_q6k_grp.bin"
INCBIN_K bk_moe_combine,"build/k_moe_combine.bin"
; slot-size guards: a kernel larger than its KSLOT would be overwritten by the next one (negative TIMES = assembly error)
times (0x1000 - bk_moe_bin_SZ) db 0
times (0x3000 - bk_moe_gu_q4k_grp_SZ) db 0
times (0x3000 - bk_moe_gu_q5k_grp_SZ) db 0
times (0x3000 - bk_moe_gu_iq4xs_grp_SZ) db 0
times (0x2000 - bk_moe_dn_q5k_grp_SZ) db 0
times (0x2000 - bk_moe_dn_q6k_grp_SZ) db 0
times (0x1000 - bk_moe_combine_SZ) db 0
%endif
%endif

section .bss
align 16
g_arena:        resq 1          ; 1 MiB GTT_COHERENT kernarg + host exchange
g_code_vram:    resq 1          ; 320 KiB cached executable VRAM for all kernel binaries
%ifdef PLASM_PROFILE
g_prof_on:      resq 1          ; 1 while the prefill window is being profiled
g_prof_idx:     resq 1
g_prof_t0:      resq 2
g_prof_t1:      resq 2
g_prof_w0:      resq 2
g_prof_tok:     resq 1
g_prof_hdr:     resq 1
g_stg_t0:       resq 2          ; -DPLASM_STAGE_PROF: stamp of the last stage boundary
g_stg_t1:       resq 2
g_stg_cur:      resq 1          ; stage the time since the last stamp belongs to (0..7, see STG)
g_prof_phase:   resq 1          ; 0 = trunk / prefill / verify, 1 = inside qwen4_mtp_step (draft)
g_prof_ns:      resq 1024       ; per phase * 512 + kernel slot (code offset >> 10): total ns, wall clock of enqueue + sync
g_prof_cnt:     resq 1024
%endif
g_ka_ptr:       resq 1          ; bump pointer inside kernarg ring (reset per token/batch)
g_state:        resq 1          ; 640 MiB VRAM_PUBLIC state + activations (7 x 64 MiB slots)
g_cur_slot:     resd 1          ; active state slot index (0..6)
g_b4_slots:     resd 6          ; up to 6 target slot indices for current batch
g_gdn_cur:      resq 1          ; active 60 MiB GDN state pointer
g_conv_cur:     resq 1          ; active 2.88 MiB GDN conv state pointer
g_ple_cur:      resq 1          ; active 288 KiB PLE conv state pointer
g_b4_bases:     resq 6          ; up to 6 target slot base VAs (g_state + slot*64MiB)
g_h_mtp_ptr:    resq 1          ; GPU VA of post-L39 h for next MTP Draft 1
g_kv_k:         resq 1          ; attention K cache (KV_TOTAL_BYTES)
g_kv_v:         resq 1          ; attention V cache (KV_TOTAL_BYTES)
g_attn_part:    resq 1          ; split-KV partials (ATTN_PART_BYTES)
g_attn_gs_o:    resq 1          ; layer-major prefill (PLASM_KMAJOR): per-group stride of the O partials (0 = single shared region)
g_mtp_base:     resq 1          ; scratch (ACT block) base used by run_hc_mix_q5k / qwen4_mtp_kv_rec (0 = g_state)
g_mtp_defer:    resd 1          ; layer-major prefill MTP KV-only steps: 1 = batch steps between host syncs
g_mtp_slot:     resd 1          ;   step index inside the batch (HOST_EMB row; kernarg ring is reset only for slot 0)
g_mtp_sync:     resd 1          ;   1 = this step ends the batch (kfd_sync after it)
g_attn8:        resd 1          ; 1 = run_gqa_attn uses k_gqa_split8 (8 query heads per wave; layer-major prefill only)
g_attn_gs_ml:   resq 1          ;   per-group stride of the (m, l) partials
g_attn_ml_off:  resq 1          ;   offset of group 0's (m, l) partials inside g_attn_part
; Prefix cache (serve mode): SNAP_N snapshots of the recurrent state (GDN + conv + PLE conv, one 64 MiB slot each).
; The KV rows [0,len) stay in the live KV cache; a snapshot is dropped as soon as a request overwrites them.
g_snap_base:    resq 1          ; GPU VA of the SNAP_N * 64 MiB pool
g_snap_len:     resd SNAP_N     ; L = tokens processed (0 = empty); valid for prompts that share tokens [0, L]
g_snap_age:     resd SNAP_N
g_snap_clock:   resd 1
g_snap_nreq:    resd 1          ; snapshot positions requested by the frontend for this request
g_snap_req:     resd 8
g_cached:       resd 1          ; prompt tokens restored from a snapshot for this request (prefill starts here)
g_snap_toks:    resd (SNAP_N*Q4_MAX_SEQ)
tok_hist:       resd Q4_MAX_SEQ
batch_toks:     resd 6          ; [t0, d1, d2, d3, d4, d5]
mtp_steps:      resq 1
; --- serve mode (see docs/SERVE_DESIGN.md) ---
g_serve:        resb 1          ; 1 = resident request loop on fds 3 (in) / 4 (out)
g_sample:       resb 1          ; 1 = current request is sampled by the frontend (candidates exchange)
%ifdef PLASM_LAYER_MAJOR
g_pf_toks:      resq 1          ; layer-major prefill: &toks[0] of the current 16-token chunk
g_pf_state:     resq 1          ; g_state at chunk start (group 0 activation block)
g_pf_pos:       resd 1          ; position of the chunk's first token
g_pf_cur0:      resd 1          ; g_cur_slot at chunk start
g_pf_groups:    resd 1          ; 4-token groups of the pass being run (runtime, <= PF_GROUPS)
%define ATTN_SCALE_LOG2E_F32 0x3DB8AA3B   ; 0.0625 * log2(e), the scale k_attn_pf_wmma expects
%define ATTN_PF_LDS 54528
%define ATTN_KM_CAP 0x60000000    ; split-KV partials with one region per group (kernel-major attention); 1.5 GiB keeps G=128 passes kernel-major up to ~16K context
%define REC_MAX 16384           ; recorded dispatches per replayed stage (groups x dispatches per group)
%ifdef PLASM_KMAJOR
g_rec_on:       resd 1          ; 1 = rec_enqueue records dispatches instead of issuing them
g_rec_n:        resd 1          ; records so far
alignb 16
g_rec_buf:      resb (REC_MAX*32)   ; {u64 desc, u64 kernarg, u32 grid, u32 block, u32 lds, u32 barrier}
%endif
%endif
g_skip_head:    resb 1          ; 1 = forward_token skips output HC mix + LM head + argmax (prompt tokens whose logits nobody reads)
g_cand_now:     resb 1          ; 1 = forward_token must also produce top-K candidates
g_cancel:       resb 1
g_shutdown:     resb 1
alignb 4
g_proto_in:     resd 1
g_proto_out:    resd 1
g_max_new:      resd 1
g_topk_k:       resd 1
g_frame_hdr:    resd 2
g_frame_len:    resd 1
g_pollfd:       resd 2
g_tok_out:      resd 1
g_req_buf:      resb (REQ_HDR + REQ_EXT_MAX + Q4_MAX_SEQ*4)
g_out_buf:      resb 4096
ts_start:       resq 2
ts_end:         resq 2
dec_buf:        resb 32
path_s1:        resb 512
path_s2:        resb 512

section .text
global _start

fatal:
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; print_u64(rdi = val)
print_u64:
    lea rsi,[dec_buf+31]
    mov byte [rsi],0
    mov rax,rdi
    mov ecx,10
.lp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .lp
    mov rdi,rsi
    jmp kfd_print_str

; Helper: allocate a 96-byte kernarg slot from the per-token arena into %1
%macro ALLOC_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
%endmacro

; Helper: enqueue kernel at KSLOT_%1 with kernarg in r9
; Preserves rbx, r12..r15
%ifdef PLASM_PROFILE
%define REAL_ENQ prof_enqueue
%else
%define REAL_ENQ kfd_enqueue
%endif
%ifdef PLASM_KMAJOR
%define KFD_ENQ call rec_enqueue          ; PLASM_KMAJOR: dispatches can be recorded (g_rec_on) and replayed kernel-major
%define KFD_ENQ_TAIL jmp rec_enqueue
%else
%define KFD_ENQ call REAL_ENQ
%define KFD_ENQ_TAIL jmp REAL_ENQ
%endif
%macro ENQ 5                    ; kslot, grid_x, block_x, lds_bytes, barrier
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,(%2)
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    KFD_ENQ
%endmacro

%ifdef SPLIT_ATTN
; Split-KV GQA decode + sigmoid(gate): ACT_ATTN_Q/GATE -> ACT_ATTN_OUT (rbx = state base).
;   edi = ntok, esi = seq_len of token 0 (token t attends seq_len + t positions), rdx = K layer base, rcx = V layer base
; Stage 1 runs one wave per (token, head, 128-position chunk); stage 2 merges the chunks.
; nch = next power of two >= max(4, ceil((seq_len + ntok - 1) / 128)); empty chunks are handled by the kernels.
%macro ATTN_O 0                 ; rax = this group's O-partials base (r12d = group; g_attn_gs_o = 0 -> the shared region)
    mov rax,[g_attn_part]
    mov rdx,[g_attn_gs_o]
    imul rdx,r12
    add rax,rdx
%endmacro
%macro ATTN_ML 0                ; rax = this group's O base -> rax = its (m, l) partials base
    mov rdx,[g_attn_gs_o]
    test rdx,rdx
    jnz %%g
    add rax,ATTN_PART_O_BYTES
    jmp %%d
%%g:
    mov rax,[g_attn_part]
    add rax,[g_attn_ml_off]
    mov rdx,[g_attn_gs_ml]
    imul rdx,r12
    add rax,rdx
%%d:
%endmacro
run_gqa_attn:
    push rbp
    push rdx                    ; [rsp+24] K
    push rcx                    ; [rsp+16] V
    push rdi                    ; [rsp+8]  ntok
    push rsi                    ; [rsp+0]  seq_len
%ifdef PLASM_ATTN_WMMA
    cmp dword [g_attn8],2
    jne .no_wmma
    ; flash-style WMMA prefill attention (gfx1151): ONE dispatch, no partials, no combine.  pf_km_replay merges the recorded
    ; dispatches of all groups of the pass into one (ntok at +0x30 and the group stride at +0x34 are patched there).
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+24]
    mov [r9+0x10],rdx
    mov rdx,[rsp+16]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    mov eax,[rsp+0]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],ATTN_SCALE_LOG2E_F32
    mov eax,[rsp+8]
    mov [r9+0x30],eax
    mov dword [r9+0x34],65536   ; contiguous tokens of one group
    mov edx,eax
    add edx,15
    shr edx,4
    shl edx,9                   ; tiles * 4 workgroups * 128 threads
    mov rdi,[g_code_vram]
    add rdi,KSLOT_ATTN_PF_WMMA
    mov rsi,r9
    mov ecx,128
    mov r8d,ATTN_PF_LDS
    mov r9d,1
    KFD_ENQ
    add rsp,32
    pop rbp
    ret
.no_wmma:
%endif
    lea eax,[rsi+rdi+126]
    shr eax,7
    mov ebp,4
.nl:
    cmp ebp,eax
    jae .nd
    add ebp,ebp
    jmp .nl
.nd:
    bsf ecx,ebp                 ; cl = log2(nch)
    ALLOC_KA r9
    ATTN_O
    mov [r9+0x00],rax
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+24]
    mov [r9+0x10],rdx
    mov rdx,[rsp+16]
    mov [r9+0x18],rdx
    ATTN_ML
    mov [r9+0x20],rax
    mov eax,[rsp+0]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov [r9+0x30],ecx
    mov edx,[rsp+8]
    shl edx,4                   ; ntok*16 (token, head) ids
    shl edx,cl                  ; * nch
    shl edx,5                   ; * 32 threads
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GQA_SPLIT
    cmp dword [g_attn8],0
    je .a8_off
    shr edx,3                   ; one wave per (token, kv head): ntok*2 << log2_nch waves
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GQA_SPLIT8
.a8_off:
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    KFD_ENQ

    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    ATTN_O
    mov [r9+0x08],rax
    ATTN_ML
    mov [r9+0x10],rax
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x18],rdx
    mov [r9+0x20],ebp
    mov edx,[rsp+8]
    shl edx,9                   ; ntok * 16 * 32
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GQA_COMBINE
    mov rsi,r9
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    KFD_ENQ
    add rsp,32
    pop rbp
    ret
%endif

; Helper: quantize FP32 vector -> Q8_1 (rdi=out_q8_1, rsi=in_f32, edx=K, r9d=barrier)
run_quant_q8_1:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],edx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QUANT_Q8_1
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    KFD_ENQ_TAIL

; Helper: call DP4A GEMV Q8 (rdi=y, rsi=W, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q8:
    mov r10d,r9d                ; barrier
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,4                   ; (M / 2) * 32 = M * 16 (2 rows/wave32 2x-unrolled DP4A)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    KFD_ENQ_TAIL

; Helper: call GEMV F32 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_f32:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,5
    mov qword [r11+0x30],0      ; no group dimension
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    KFD_ENQ_TAIL

; Helper: call GEMV F32 Batched (reads W ONCE for B_VERIFY tokens!)
; rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_f32_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,5
    mov qword [r11+0x30],0      ; no group dimension
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL

; Helper: call Batched DP4A GEMV Q8 (reads W ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q8_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax          ; y_stride_bytes
    mov [r11+0x24],r10d         ; x_stride_bytes
    mov dword [r11+0x28],B_VERIFY
    mov dword [r11+0x30],0      ; no group dimension (pf_km_replay patches it for batched dispatches)
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,8192
    je .q8_k8192
    cmp r8d,256
    je .q8_k256
    cmp r8d,2048
    jb .q8_slow
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q8_B4_FAST
    mov ecx,64
    mov r8d,32
    KFD_ENQ_TAIL
.q8_k8192:
    shl edx,8                   ; M * 256 (8 Wave32s, b128, 0 K-loop for K=8192 hc_dn!)
    add rdi,KSLOT_GEMV_Q8_B4_K8192
    mov ecx,256
    mov r8d,128
    KFD_ENQ_TAIL
.q8_k256:
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4 rows/Wave32, 0% idle lanes for K=256 hc_up!)
    add rdi,KSLOT_GEMV_Q8_B4_K256
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL
.q8_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B4
%else
    shl edx,5
    add rdi,KSLOT_GEMV_Q8_B6
%endif
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL

; Helper: call DP4A GEMV Q5_K (rdi=y, rsi=W_q5k, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q5k:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,5                   ; M * 32
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q5K
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    KFD_ENQ_TAIL

; Helper: call GEMV BF16 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_bf16:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,5
    mov qword [r11+0x30],0      ; no group dimension
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    KFD_ENQ_TAIL

; Helper: call GEMV BF16 Batched (reads W_bf16 ONCE for B_VERIFY tokens!)
run_gemv_bf16_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,5
    mov qword [r11+0x30],0      ; no group dimension
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL

; Helper: call DP4A Q4_0 x Q8_1 Batched (reads W_q4_0 ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W_q4_0, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q4_0_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,2048
    jb .q4_slow
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q4_0_B4_FAST
    mov ecx,64
    mov r8d,32
    KFD_ENQ_TAIL
.q4_slow:
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B4
%else
    shl edx,5
    add rdi,KSLOT_GEMV_Q4_0_B6
%endif
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL

; Helper: call DP4A Q4_0 x Q8_1 (rdi=y, rsi=W_q4_0, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q4_0:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,3                   ; (M / 4) * 32 = M * 8 (4 rows/wave32 Q4_0)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    mov r9d,r10d
    KFD_ENQ_TAIL

; Helper: call Deduplicated B=4 MoE Down-Reduce by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_dn_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    mov rdi,0xE007
    jmp fatal
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q5K_B128
%else
    add rdi,KSLOT_MOE_DN_Q5K
%endif
    jmp .go
.q6k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q6K_B128
%else
    add rdi,KSLOT_MOE_DN_Q6K
%endif
.go:
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL

; Helper: call Fused MoE Gate+Up+SwiGLU by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_gu_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE006
    jmp fatal
.q4k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q4K_B128
%else
    add rdi,KSLOT_MOE_GU_Q4K
%endif
    jmp .go
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q5K_B128
%else
    add rdi,KSLOT_MOE_GU_Q5K
%endif
    jmp .go
.iq4xs:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_IQ4XS_B128
%else
    add rdi,KSLOT_MOE_GU_IQ4XS
%endif
.go:
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL

; Helper: call MoE expert GEMV by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE004
    jmp fatal
.q4k:
    add rdi,KSLOT_MOE_Q4K
    jmp .go
.q5k:
    add rdi,KSLOT_MOE_Q5K
    jmp .go
.q6k:
    add rdi,KSLOT_MOE_Q6K
    jmp .go
.iq4xs:
    add rdi,KSLOT_MOE_IQ4XS
.go:
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL

; Helper: run_hc_mix(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Reads ACT_RES_HC -> writes ACT_CUR (2048) & ACT_HC_LO_INJ (260 or 256)
run_hc_mix:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ; 1. Grouped RMSNorm + Fused Q8_1: ACT_XN & ACT_XN_Q8 = rms_norm(ACT_RES_HC, norm_w)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; 2. Down + inject matmul (Q8_0): ACT_HC_LO_INJ = down_w @ ACT_XN_Q8
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q8

    ; 3. Scale 0.25 + SiLU + Fused Q8_1 -> ACT_LO_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    ; 4. Up matmul (Q8_0): ACT_HC_GATE = up_w @ ACT_LO_Q8
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q8

    ; 5. Pre-mix + Fused Q8_1: writes BOTH ACT_CUR (f32) and ACT_CUR_Q8 (Q8_1)!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: run_hc_mix_q5k(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Same as run_hc_mix, using Q5_K dense weights for blk.40 (MTP)!
run_hc_mix_q5k:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_mtp_base]
    test rbx,rbx
    jnz .mixbase
    mov rbx,[g_state]
.mixbase:

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret


; ----------------------------------------------------------------------------
; qwen4_mtp_kv_rec: the KV-only blk.40 (MTP) step for ONE prompt token, recorded (no host sync) so that pf_mtp_kv_rows can replay
; the same dispatch of several tokens back to back (kernel-major).  Identical dispatch sequence to qwen4_mtp_step(ecx = 2).
;   rdi = VA of the host-written embedding row (next prompt token), esi = pos, rdx = VA of the trunk hidden (h_in)
;   [g_mtp_base] = scratch base (this slot's ACT block; ACT_* are offsets from it)
; ----------------------------------------------------------------------------
%ifdef PLASM_KMAJOR
%ifdef PF_GROUPS
%if PF_GROUPS >= 8
%define EH_GEMM 1               ; pf_mtp_kv_rows rounds are multiples of 4 slots: the eh_proj GEMM tiles (4 slots x 4 streams) are full
%endif
%endif
%endif
qwen4_mtp_kv_rec:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    mov r14,rdx
    mov rbx,[g_mtp_base]

    ; 2. RMSNorm emb (1 group -> ACT_MTP_E_Q8) & h_in (4 groups -> ACT_MTP_H_Q8) in parallel!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]       ; dummy f32 dst (2048 floats)
    mov [r9+0x00],rdx
    mov [r9+0x08],r12           ; this slot's host-written embedding row
    mov rdx,[g_mtp_enorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, 256, 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]        ; dummy f32 dst (8192 floats)
    mov [r9+0x00],rdx
    mov [r9+0x08],r14           ; h_in_va
    mov rdx,[g_mtp_hnorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; 3. Pack [e_q8, h_q8[c]] into ACT_MTP_EH_Q8[0..3]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x10],rdx
    ENQ KSLOT_MTP_PACK_EH, 768, 256, 0, 2

%ifdef EH_GEMM
    ; 4. eh_proj (Q5_K: 2048 x 4096) for all 4 streams c=0..3 -> ACT_RES_HC: ONE recorded GEMM descriptor (the 4 streams = 4 tokens
    ;    of a group, token stride 8192 B in y / 5120 B in x).  pf_km_replay merges the tokens (slots) of the round into 16-token
    ;    tiles (4 slots x 4 streams), so the 5.8 MB of weights are read once per round instead of 4 times per token.
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[g_mtp_eh_proj]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],4096
    mov dword [r9+0x20],8192
    mov dword [r9+0x24],5120
    ENQ KSLOT_GEMM_Q5K_NT, (32*128), 128, 2560, 1   ; (grid / block are recomputed at replay)
%else
    ; 4. eh_proj (Q5_K: 2048 x 4096) for all 4 streams c=0..3 IN PARALLEL -> ACT_RES_HC!
    lea rdi,[rbx+ACT_RES_HC+0*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+0*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+1*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+1*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+2*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+2*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+3*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+3*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

%endif

    ; 5. Layer 40 (Full Attention, state_idx=10, Q5_K dense weights!)
    lea r15,[g_layers + 40 * Q4Layer_size]

    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix_q5k

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    mov r9d,1                   ; first of the group: waits for the HC mix
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k
    ; QK RMSNorm + partial RoPE + KV cache store (slot 10 = +40 MiB!)
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,KV_LAYER_SHIFT
    mov r8,[g_kv_k]
    add r8,rax
    mov r10,[g_kv_v]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifdef PLASM_KMAJOR
%if PF_GROUPS < 8
%define MTP_KV_S      PF_GROUPS                          ; one scratch ACT block per slot (the pass arenas)
%else
%define MTP_KV_S      8                                  ; tokens per kernel-major round (one 8 KiB embedding row each)
%endif
%define MTP_EMB_OFF   (KSLOT_RING_END - KSLOT_KA_SLACK)  ; 64 KiB tail of the arena (never handed out as kernargs)
; ----------------------------------------------------------------------------
; pf_mtp_kv_rows: blk.40 (MTP) KV rows of the 4*[g_pf_groups] tokens of a layer-major pass starting at position r14d.
; Rounds of MTP_KV_S tokens: each token runs the recorded KV-only step in its own scratch ACT block (g_state + slot * PF_GRP_SPAN;
; the trunk hidden of the pass lives at ACT_H_TRUNK of each group block and is only read), then pf_km_replay issues dispatch i of
; all the tokens before dispatch i + 1, so the ~16 dependent steps of the chain overlap across tokens.  Preserves r14.
; ----------------------------------------------------------------------------
pf_mtp_kv_rows:
    push rbx
    push rbp
    push r12
    push r13
    push r15
    mov ebp,[g_pf_groups]       ; saved
    mov r13d,ebp
    shl r13d,2                  ; tokens in the pass
    xor r15d,r15d               ; first token of the round
.round:
    mov eax,r13d
    sub eax,r15d
    cmp eax,MTP_KV_S
    jbe .n_ok
    mov eax,MTP_KV_S
.n_ok:
    mov r12d,eax                ; n tokens this round
    mov [g_pf_groups],r12d      ; pf_km_replay replays "groups" = the tokens of this round
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
    xor ebx,ebx
.emb:                           ; host embeddings of the next prompt tokens
    lea eax,[r14d + r15d]
    add eax,ebx
    mov edi,[tok_hist+rax*4+4]
    mov rsi,rbx
    shl rsi,13
    add rsi,[g_arena]
    add rsi,MTP_EMB_OFF
    call qwen4_embed_token
    inc ebx
    cmp ebx,r12d
    jb .emb
    mov dword [g_rec_n],0
    mov dword [g_rec_on],1
    xor ebx,ebx
.rec:
    lea eax,[r15d + ebx]        ; token index inside the pass
    mov edx,eax
    and edx,3
    shl rdx,15                  ; (i & 3) * 32768
    mov ecx,eax
    shr ecx,2
    shl rcx,22                  ; (i >> 2) * PF_GRP_SPAN
    add rdx,rcx
    add rdx,[g_state]
    add rdx,ACT_H_TRUNK         ; h_in
    mov esi,eax
    add esi,r14d                ; pos
    mov rax,rbx
    shl rax,22
    add rax,[g_state]
    mov [g_mtp_base],rax        ; this slot's scratch block
    mov rdi,rbx
    shl rdi,13
    add rdi,[g_arena]
    add rdi,MTP_EMB_OFF
    call qwen4_mtp_kv_rec
    inc ebx
    cmp ebx,r12d
    jb .rec
    call pf_km_replay
    call kfd_sync
    test rax,rax
    js .err
    add r15d,r12d
    cmp r15d,r13d
    jb .round
    mov [g_pf_groups],ebp
    mov qword [g_mtp_base],0
    pop r15
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.err:
    mov rdi,0xE021
    jmp fatal
%endif

; ============================================================================
; qwen4_forward_token(edi = tok_id, esi = pos) -> eax = next_tok_id
; ============================================================================
qwen4_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov rbx,[g_state]

    ; Reset per-token kernarg bump pointer
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side token embedding (Q5_K) & Layer-1 PLE n-gram lookup (IQ4_NL)
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    mov esi,r13d
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    ; 2. Broadcast emb -> ACT_RES_HC[0..3, 0..2047]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, Q4_N_EMBD, 256, 0, 2

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d               ; il = 0..39
    lea r15,[g_layers]

.layer_loop:
    ; --- Layer 1 PLE / Engram ---
    cmp r14d,1
    jne .skip_ple

    ; ple_key = g_ple_key @ host_ple (BF16: 8192 x 2048)
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    ; ple_val = g_ple_val @ host_ple (BF16: 2048 x 2048) - parallel with ple_key
    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16

    ; Grouped RMSNorm on key -> ACT_XN, and on res_hc -> ACT_HC_GATE (parallel!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; Signed-sqrt sigmoid gate -> ACT_PLE_GATED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL]
    mov [r9+0x18],rdx
    ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1

    ; Grouped RMSNorm on ple_gated -> ACT_PLE_NORMED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; Dilated conv1d + silu + residual add into ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1

.skip_ple:
    ; --- Pre-Attention HC Mix (writes BOTH ACT_CUR and ACT_CUR_Q8!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix

    ; --- Token Mixer: Full Attention vs Gated DeltaNet ---
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with QKVZ
    call run_gemv_q8

    ; Conv1d (k=4) + SiLU
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000        ; 3 * 8192 * 4
    mov r8,[g_conv_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    ENQ KSLOT_CONV4_SILU, Q4_SSM_CONV_DIM, 256, 0, 1

    ; DeltaNet 128x128 step + RMSNorm * sigmoid(z) + Fused Q8_1 -> ACT_MIX_Q8
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21                  ; 2 MiB per GDN layer
    mov r8,[g_gdn_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768] ; z starts at +8192*4
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Q4Layer.attn_q_norm] ; dt_bias
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm] ; ssm_a
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    ENQ KSLOT_DELTA128, (32*128), 128, 2048, 1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    call run_gemv_q4_0
    jmp .after_mixer

.do_full_attn:
    ; === Full Attention ===
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q, K
    call run_gemv_q4_0

    ; Q/gate split + QK RMSNorm + partial RoPE + KV cache store
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,KV_LAYER_SHIFT
    mov r8,[g_kv_k]
    add r8,rax
    mov r10,[g_kv_v]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,KV_LAYER_SHIFT
    mov r8,[g_kv_k]
    add r8,rax
    mov r10,[g_kv_v]
    add r10,rax
%ifdef SPLIT_ATTN
    mov edi,1
    lea esi,[r13d+1]
    mov rdx,r8
    mov rcx,r10
    call run_gqa_attn
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]            ; seq_len = pos + 1
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (16*32), 32, 0, 1
%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q4_0

.after_mixer:
    ; --- Post-Attention HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024] ; inject[0..3] at +256*4
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; --- Pre-FFN HC Mix ---
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix

    ; --- MoE Router (BF16: 256 x 2048) + Shared Expert Gate/Up/Inp ---
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ; Top-8 Router Softmax + Shared Expert SwiGLU->Q8_1 (IN PARALLEL!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0

    ; --- Batched 8-Expert DP4A MoE Gate/Up + Shared Expert Down (ALL 3 IN PARALLEL!) ---
    ; 1. Batched Gate experts: ACT_EXP_GATE[8, 512] = W_gate[topk] @ ACT_CUR_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0       ; batched gate/up mode
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_by_type

    ; 2. Batched Up experts: ACT_EXP_UP[8, 512] = W_up[topk] @ ACT_CUR_Q8 (parallel with gate!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_by_type

    ; 2b. Shared Expert Down (parallel with MoE gate & up!)
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call run_gemv_q4_0

    ; 3. Batched MoE SwiGLU + Fused Q8_1 -> ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ; 4. Fused 8-Expert DP4A Down-Reduce on ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_by_type

    ; --- Fused Add Shared Expert + Post-FFN HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_loop

    ; Save post-L39 ACT_RES_HC -> ACT_H_MTP (8192 floats) for MTP draft!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

    cmp byte [g_skip_head],0
    jne .no_cand1               ; prefill token: no logits needed, just sync

    ; 4. Final Output HC Mix (replaces output_norm)
    mov rdi,[g_out_hc_norm]
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix

    ; 5. LM Head (DP4A Q4_0 x Q8_1: 248320 x 2048; ACT_CUR_Q8 already written by run_hc_mix!)
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q4_0

    ; 6. 2-Stage Vocab Argmax -> KSLOT_HOST_ARGMAX
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1

    cmp byte [g_cand_now],0
    je .no_cand1
    mov edi,1
    call enq_topk_rows
.no_cand1:

    ; Single GPU sync per token!
    call kfd_sync
    test rax,rax
    js .disp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.disp_err:
    mov rdi,0xE020
    jmp fatal

; ============================================================================
; qwen4_mtp_step(edi = tok_id, esi = pos, rdx = h_in_va, ecx = do_lm_head)
;   -> eax = predicted draft token id (also writes h_next -> ACT_H_MTP!)
; Runs 1-layer blk.40 (MTP / NextN) with its own KV cache (state_idx=10).
; ============================================================================
qwen4_mtp_step:
    push rbx
    push r12
    push r13
    push r14
    push r15
%ifdef PLASM_PROFILE
    mov qword [g_prof_phase],1
%endif

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov r14,rdx                 ; h_in_va
    push rcx                    ; [rsp] = do_lm_head
    mov rbx,[g_state]

    ; Reset kernarg cursor (a deferred-sync batch keeps one ring across its steps: only slot 0 resets it)
    cmp dword [g_mtp_slot],0
    jne .mtp_noreset
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax
.mtp_noreset:

    ; 1. Host-side token embedding -> KSLOT_HOST_EMB (row g_mtp_slot: 8 KiB per row)
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    mov eax,[g_mtp_slot]
    shl eax,13
    add rsi,rax
    call qwen4_embed_token

    ; 2. RMSNorm emb (1 group -> ACT_MTP_E_Q8) & h_in (4 groups -> ACT_MTP_H_Q8) in parallel!
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]       ; dummy f32 dst (2048 floats)
    mov [r9+0x00],rdx
    mov ecx,[g_mtp_slot]
    shl ecx,13
    lea rdx,[rax+KSLOT_HOST_EMB]
    add rdx,rcx
    mov [r9+0x08],rdx
    mov rdx,[g_mtp_enorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, 256, 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]        ; dummy f32 dst (8192 floats)
    mov [r9+0x00],rdx
    mov [r9+0x08],r14           ; h_in_va
    mov rdx,[g_mtp_hnorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; 3. Pack [e_q8, h_q8[c]] into ACT_MTP_EH_Q8[0..3]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x10],rdx
    ENQ KSLOT_MTP_PACK_EH, 768, 256, 0, 2

    ; 4. eh_proj (Q5_K: 2048 x 4096) for all 4 streams c=0..3 IN PARALLEL -> ACT_RES_HC!
    lea rdi,[rbx+ACT_RES_HC+0*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+0*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+1*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+1*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+2*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+2*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_RES_HC+3*8192]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_MTP_EH_Q8+3*5120]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    xor r9d,r9d
    call run_gemv_q5k

    ; 5. Layer 40 (Full Attention, state_idx=10, Q5_K dense weights!)
    lea r15,[g_layers + 40 * Q4Layer_size]

    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; KV-only mode (do_lm_head == 2, used for prompt positions): only K and V are needed for the MTP KV cache
    cmp dword [rsp],2
    jne .mtp_q_full
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    mov r9d,1                   ; first of the group: waits for the HC mix
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k
    jmp .mtp_qk
.mtp_q_full:
    ; Q, K, V in parallel (Q5_K)
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

.mtp_qk:
    ; QK RMSNorm + partial RoPE + KV cache store (slot 10 = +40 MiB!)
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,KV_LAYER_SHIFT
    mov r8,[g_kv_k]
    add r8,rax
    mov r10,[g_kv_v]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1
    cmp dword [rsp],2
    jne .mtp_not_kv_only
    pop rcx                     ; KV-only: the cache rows are written, nothing else is needed
    cmp dword [g_mtp_defer],0
    je .mtp_sync
    cmp dword [g_mtp_sync],0
    jne .mtp_sync
    pop r15                     ; deferred batch: no host sync after this step
    pop r14
    pop r13
    pop r12
    pop rbx
    xor eax,eax
    ret
.mtp_not_kv_only:

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,KV_LAYER_SHIFT
    mov r8,[g_kv_k]
    add r8,rax
    mov r10,[g_kv_v]
    add r10,rax
%ifdef SPLIT_ATTN
    mov edi,1
    lea esi,[r13d+1]
    mov rdx,r8
    mov rcx,r10
    call run_gqa_attn
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (16*32), 32, 0, 1
%endif

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call run_gemv_q5k

    ; Post-Attention HC Combine
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Pre-FFN HC Mix (Q5_K)
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_q5k

    ; MoE Router (BF16) + Shared Expert (Q5_K)
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0

    ; Batched 8-Expert MoE Gate/Up + Shared Expert Down
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_by_type

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    xor r9d,r9d
    call run_moe_by_type

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_by_type

    ; Fused Add Shared Expert + Post-FFN HC Combine -> ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Save h_next -> ACT_H_MTP
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

    pop rcx                     ; do_lm_head
    test ecx,ecx
    jz .mtp_sync

    ; 6. MTP Head HC Mix (Q5_K) + Compact 64K Q4_0 Draft Head (75.5 MB vs 540 MB!) + Argmax!
    mov rdi,[g_mtp_hc_norm]
    mov rsi,[g_mtp_hc_down]
    mov rdx,[g_mtp_hc_up]
    mov ecx,256
    call run_hc_mix_q5k

    ; B3: Chunked R=128 64K Q4_0 Draft LM Head (512 WGs, 603 GB/s = 98.4% roofline!) + Stage-2 Argmax!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_draft_output_q4]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],65536
    mov dword [r9+0x24],512
    mov qword [r9+0x28],0
    ENQ KSLOT_LMHEAD_B1_R128, (512*64), 64, 1024, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, 256, 256, 2048, 1

.mtp_sync:
    call kfd_sync
%ifdef PLASM_PROFILE
    mov qword [g_prof_phase],0
%endif
    test rax,rax
    js .mtp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.mtp_err:
    mov rdi,0xE021
    jmp fatal

; ============================================================================
; run_hc_mix_b4(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M)
; Runs Hyper-Connections HC-4 mix for ALL 4 tokens simultaneously, reading
; down_w and up_w ONCE via k_gemv_q8_b4!
; ============================================================================
run_hc_mix_b4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M (260 or 256)
%ifndef PLASM_LAYER_MAJOR
    mov rbx,[g_state]            ; (layer-major prefill: rbx is the caller's group block)
%endif

    ; 1. ONE batched k_hc_norm (16 groups = 4 tokens x 4 streams, fused Q8_1!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (B_VERIFY*4*256), 256, 1024, 1
    jmp hc_b4_body

; Entry when ACT_XN & ACT_XN_Q8 were ALREADY computed by fused k_hc_comb_norm!
run_hc_mix_b4_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
%ifndef PLASM_LAYER_MAJOR
    mov rbx,[g_state]            ; (layer-major prefill: rbx is the caller's group block)
%endif

hc_b4_body:
    ; 2. ONE batched down_w (Q8_0) @ ACT_XN_Q8[0..B-1] -> ACT_HC_LO_INJ[0..B-1] (stride 2048B)
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b4

    ; 3. ONE batched k_scale_silu (B_VERIFY workgroups -> ACT_LO_Q8[0..B-1]!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, (B_VERIFY*256), 256, 0, 1

    ; 4. ONE batched up_w (Q8_0) @ ACT_LO_Q8[0..B-1] -> ACT_HC_GATE[0..B-1]
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call run_gemv_q8_b4

    ; 5. ONE batched k_hc_pre_mix -> ACT_CUR & ACT_CUR_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, (B_VERIFY*Q4_N_EMBD), 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; qwen4_forward_batch4(rdi = &toks[4], esi = base_pos)
; Verifies 4 tokens simultaneously through the 40-layer trunk!
;   - Reads ALL Q8_0 weights ONCE for 4 tokens via k_gemv_q8_b4!
;   - Double-buffers GDN/Conv/PLE state: reads *_cur, writes *_alt!
;   - Saves post-L39 ACT_RES_HC[0..3] -> ACT_H_TRUNK[0..3]!
;   - Writes 4 predicted next tokens into [g_arena + KSLOT_HOST_ARGMAX] (u32[4])!
; ============================================================================
; ============================================================================
; forward_batch4 stage macros (pure refactor: expanded in the original order inside qwen4_forward_batch4).
; Each works on ONE 4-token group whose activations are at rbx + ACT_*; r14d = layer, r15 = layer record.
; The dense Q4_0 projections between them stay in the caller (GEMV here, GEMM in the prefill driver).
; ============================================================================
%macro SEG_PLE_STAGE 0   ; copy this group's 4 host-written PLE rows (arena, not cached by the GPU) into its VRAM block (ACT_PLE_EMB)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    mov rdx,r12
    shl rdx,15                  ; group * 32 KiB
    add rdx,[g_arena]
    add rdx,KSLOT_PLE_STG
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY*2048)
    ENQ KSLOT_COPY_F32, ((B_VERIFY*2048)/4), 256, 0, 1
%endmacro

%macro SEG_PLE_GEMV 0   ; layer-1 PLE key / value projections of the 4-token group (reads the host PLE rows 0..3)
%assign _t 0
%rep B_VERIFY
    lea rdi,[rbx+ACT_PLE_KEY + _t*32768]
    mov rsi,[g_ple_key]
    mov rdx,[g_arena]
    add rdx,(KSLOT_HOST_PLE + _t*8192)
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    %if _t == 0
        mov r9d,1
    %else
        xor r9d,r9d
    %endif
    call run_gemv_bf16

    lea rdi,[rbx+ACT_PLE_VAL + _t*8192]
    mov rsi,[g_ple_val]
    mov rdx,[g_arena]
    add rdx,(KSLOT_HOST_PLE + _t*8192)
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16
%assign _t (_t + 1)
%endrep

%endmacro

%macro SEG_PLE_NORM 0   ; per-token norms / gate of the PLE (independent of the neighbours: can run kernel-major)
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL + _t*8192]
    mov [r9+0x18],rdx
    %if _t == 0
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

%endmacro

%macro SEG_PLE_CONV 0   ; PLE dilated conv1d + add: chains the conv state from token to token (group-major)
    ; PLE dilated conv1d: checkpoint per token t=0..B_VERIFY-1 into g_b4_bases[t] + ST_PLE_CONV!
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x00],rdx
    %if _t == 0
        mov rdx,[g_ple_cur]
    %else
        mov rdx,[g_b4_bases + (_t-1)*8]
        add rdx,ST_PLE_CONV
    %endif
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(9 * 8192)
    ENQ KSLOT_COPY_F32, ((9 * 8192) / 4), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x10],rdx
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
%assign _t (_t + 1)
%endrep

%endmacro

%macro SEG_PLE 0   ; Layer-1 PLE / Engram for the 4-token group whose activations live at rbx+ACT_*
    ; --- Layer 1 PLE / Engram (B_VERIFY tokens) ---
    cmp r14d,1
    jne .b4_skip_ple

    SEG_PLE_GEMV
    SEG_PLE_NORM
    SEG_PLE_CONV
.b4_skip_ple:
%endmacro

%macro SEG_PRE 0   ; pre-attention HC mix -> ACT_CUR_Q8 of the group
    ; --- Pre-Attention Batched HC Mix (layers >= 2 skip k_hc_norm via fused k_hc_comb_norm!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b4_pre_attn_fused
    call run_hc_mix_b4
    jmp .b4_pre_attn_done
.b4_pre_attn_fused:
    call run_hc_mix_b4_after_norm
.b4_pre_attn_done:
%endmacro

%macro SEG_GDN_BA 0  ; GDN beta/alpha projection of the group
    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,2560
    call run_gemv_q8_b4
%endmacro

%macro SEG_GDN_B 0   ; GDN: BA gemv, conv4+SiLU, delta rule + norm/gate -> ACT_MIX_Q8 of the group
%ifndef GDN_NORM_DEFER
    SEG_GDN_BA

    ; ONE batched Conv1d (k=4) + SiLU writing all B_VERIFY conv checkpoints!
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[g_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
    ENQ KSLOT_CONV4_SILU_B4, Q4_SSM_CONV_DIM, 256, 0, 1
%else
    mov dword [r9+0x50],B_VERIFY
    ENQ KSLOT_CONV4_SILU_B6, Q4_SSM_CONV_DIM, 256, 0, 1
%endif
%endif                          ; GDN_NORM_DEFER

    ; ONE batched k_delta128_b6 writing per-token checkpoints to g_b4_bases[0..B-1]!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[g_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx           ; S_in
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,rax
    mov [r9 + 0x40 + _t*8],rdx  ; S_out[_t]
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
%ifdef GDN_NORM_DEFER
    ENQ KSLOT_DELTA128_B4_PF, (256*32), 32, 0, 1        ; layer-major prefill: stores only S_out[3]; norm/gate of all groups runs once after the group loop
%else
    push r9
    ENQ KSLOT_DELTA128_B4_FAST, (256*32), 32, 0, 1
    pop r9
    ENQ KSLOT_GDN_NORM_GATE_Q8, (128*32), 32, 0, 1
%endif
%else
    mov dword [r9+0x70],B_VERIFY
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1
%endif
%endmacro

%macro SEG_ATTN_B 0   ; full attention: QK norm + RoPE + KV store, GQA, quantise -> ACT_MIX_Q8 of the group

    ; ONE batched QK RMSNorm + partial RoPE + KV cache store across ALL B_VERIFY tokens!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,KV_LAYER_SHIFT
    mov r10,[g_kv_k]
    add r10,rax
    mov r11,[g_kv_v]
    add r11,rax
    push r10
    push r11
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov rdx,[rsp+8]
    mov [r9+0x28],rdx
    mov rdx,[rsp+0]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; base pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
    ENQ KSLOT_QK_NORM_ROPE, (B_VERIFY*32*256), 256, 1024, 1

    ; ONE batched causal GQA decode + fused inline Q8_1 -> ACT_MIX_Q8 across ALL B_VERIFY tokens!
%ifdef SPLIT_ATTN
    mov edi,B_VERIFY
    lea esi,[r13d+1]
    mov rdx,[rsp+8]
    mov rcx,[rsp+0]
    call run_gqa_attn
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+8]
    mov [r9+0x10],rdx
    mov rdx,[rsp+0]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d + 1]
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    mov qword [r9+0x30],0
    ENQ KSLOT_GQA_GATE_FAST, (B_VERIFY*16*32), 32, 0, 1
%endif
    add rsp,16

    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(B_VERIFY*4096)
    mov r9d,1
    call run_quant_q8_1
%endmacro

%macro SEG_FFN_A 0   ; post-mixer HC combine + FFN norm, FFN HC mix -> ACT_CUR_Q8 of the group
    ; --- Fused Post-Attention HC Combine + Pre-FFN HC Norm + Q8_1 (eliminates 40 barriers!) ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1

    ; --- Pre-FFN Batched HC Mix (skips k_hc_norm!) ---
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_b4_after_norm
%endmacro

%macro SEG_FFN_B_CORE 0   ; router, shared-expert SwiGLU (group)
    SEG_FFN_B_GEMV
    SEG_FFN_B_REST
%endmacro

%macro SEG_FFN_B_GEMV 0   ; router GEMV BF16 + shared-expert gate GEMV F32 (group)
    ; ONE batched Router GEMV BF16 (42 MB total!) + ONE batched Shexp Gate Inp F32!
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call run_gemv_bf16_b4

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
    call run_gemv_f32_b4
%endmacro

%macro SEG_FFN_B_REST 0   ; router top-8 softmax + shared-expert SwiGLU (group)
    ; ONE batched Router Top-8 Softmax (B_VERIFY parallel WGs!) + Shexp SwiGLU->Q8_1 IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, (B_VERIFY*256), 256, 3072, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(B_VERIFY*Q4_N_FF_SHEXP)
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (B_VERIFY*Q4_N_FF_SHEXP), 256, 0, 0
%endmacro

%macro SEG_FFN_B_DEDUP 0   ; expert dedup (group)
    ; Deduplicate B_VERIFY*8 expert slots + Shexp Down IN PARALLEL!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],(B_VERIFY * Q4_N_EXPERT_USED)
    ENQ KSLOT_MOE_DEDUP_B6, 32, 32, 1024, 1
%endmacro

%macro SEG_FFN_B 0   ; router, shared-expert SwiGLU, expert dedup (group)
    SEG_FFN_B_CORE
    SEG_FFN_B_DEDUP
%endmacro

%macro SEG_FFN_C_MOE 0   ; expert gate/up, quantise, expert down
    ; ONE Deduplicated Fused MoE Gate+Up+SwiGLU
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 32)
    mov r9d,1
    call run_moe_gu_by_type

    ; Quantize ACT_EXP_GATE -> ACT_EXP_G_Q8
    lea rdi,[rbx+ACT_EXP_G_Q8]
    lea rsi,[rbx+ACT_EXP_GATE]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r9d,1
    call run_quant_q8_1

    ; ONE Deduplicated MoE Down-Reduce across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],B_VERIFY
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 32)
    mov r9d,1
    call run_moe_dn_by_type
%endmacro

%macro SEG_FFN_C_TAIL 0   ; post-FFN HC combine (ends at .b4_layer_next)
    ; --- Post-FFN: Layer 0 uses k_hc_combine (before L1 PLE); Layers 1..39 fuse next hc_norm! ---
    test r14d,r14d
    jnz .b4_post_ffn_fused

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, (B_VERIFY*Q4_HC_DIM), 256, 0, 1
    jmp .b4_layer_next

.b4_post_ffn_fused:
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b4_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b4_next_norm_ok:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax           ; next layer's hc_attn_norm or g_out_hc_norm!
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1

.b4_layer_next:
%endmacro

%macro SEG_FFN_C 0   ; expert gate/up, quantise, expert down, post-FFN HC combine (ends at .b4_layer_next)
    SEG_FFN_C_MOE
    SEG_FFN_C_TAIL
%endmacro

qwen4_forward_batch4:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; &toks[4]
    mov r13d,esi                ; base_pos
    mov rbx,[g_state]

    ; Reset per-batch kernarg cursor
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. Host-side embeddings & PLE lookups for all B_VERIFY tokens
    xor r14d,r14d               ; t = 0..B_VERIFY-1
.b4_emb:
    mov edi,[r12+r14*4]
    mov rsi,r14
    shl rsi,13                  ; t * 8192
    add rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    lea esi,[r13d+r14d]
    mov rdx,r14
    shl rdx,13
    add rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    inc r14d
    cmp r14d,B_VERIFY
    jb .b4_emb

    ; 2. Compute B_VERIFY target slot bases (cur_slot + 1..B_VERIFY) % ST_N_SLOTS + k_init_hc!
    mov ecx,[g_cur_slot]
    xor r8d,r8d
.init_slots:
    inc ecx
    cmp ecx,ST_N_SLOTS
    jb .sl_ok
    xor ecx,ecx
.sl_ok:
    mov [g_b4_slots+r8*4],ecx
    mov rax,rcx
    shl rax,26                  ; slot * 64 MiB (0x04000000)
    add rax,rbx
    mov [g_b4_bases+r8*8],rax
    inc r8d
    cmp r8d,B_VERIFY
    jb .init_slots

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, (B_VERIFY*Q4_N_EMBD), 256, 0, 2

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d
    lea r15,[g_layers]

.b4_layer_lp:
    SEG_PLE
    SEG_PRE

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b4_full_attn

    ; === Gated DeltaNet (B = 4) ===
    ; ONE batched QKVZ (Q4_0: 12288 x 2048) + ONE batched BA (Q8_0: 64 x 2048) in parallel!
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call run_gemv_q4_0_b4
    SEG_GDN_B

    ; ONE batched ssm_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..3]!
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b4
    jmp .b4_after_mixer

.b4_full_attn:
    ; === Full Attention (B = 4, Q4_0!) ===
    ; Q, K, V batched IN PARALLEL!
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4
    SEG_ATTN_B

    ; ONE batched attn_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..B-1]!
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemv_q4_0_b4

.b4_after_mixer:
    SEG_FFN_A

    ; --- Batched Shared Expert Gate/Up (Q4_0 B=4!) + Router BF16 + Shexp Gate Inp IN PARALLEL! ---
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    SEG_FFN_B

    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    mov eax,8192
    mov r10d,640
    call run_gemv_q4_0_b4

    SEG_FFN_C
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b4_layer_lp

    ; Save ALL B_VERIFY post-L39 ACT_RES_HC -> ACT_H_TRUNK
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_TRUNK]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((B_VERIFY * Q4_HC_DIM) / 4), 256, 0, 1

    cmp byte [g_skip_head],0
    jne .b4_sync                ; batched prefill: nobody reads the logits, only the state matters

    ; 4. Final Output Batched HC Mix (skips k_hc_norm — already computed by L39 k_hc_comb_norm!)
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_b4_after_norm

    ; 5. B3: Chunked R=128 248K Q4_0 LM Head (1940 WGs, 577 GB/s!) + 1-dispatch Stage-2 Argmax!
%if B_VERIFY == 4
    cmp byte [g_sample],0
    jne .b4_head_sample
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (4*256), 256, 2048, 1
    jmp .b4_head_done
.b4_head_sample:
    ; Sampled request: materialise the full logits of all B_VERIFY rows, then extract
    ; the exact top-K candidates of every row on the GPU (k_topk_s1 / k_topk_s2).
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call run_gemv_q4_0_b4
    mov edi,B_VERIFY
    call enq_topk_rows
.b4_head_done:
%else
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call run_gemv_q4_0_b4

    cmp byte [g_sample],0
    je .b4_greedy_head
    ; Sampled request (serve): the full logits of all B_VERIFY rows are in ACT_LOGITS; extract the exact top-K of every row
    mov edi,B_VERIFY
    call enq_topk_rows
    jmp .b4_sync
.b4_greedy_head:
    ; 6. B_VERIFY parallel 2-Stage Argmax -> KSLOT_HOST_ARGMAX[0..B-1]
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS + _t*(Q4_N_VOCAB * 4)]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    %if _t == 0
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1
    %else
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX + _t*4]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x10],rdx
    %if _t == 0
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1
    %else
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep
%endif

.b4_sync:
    call kfd_sync
    test rax,rax
    js .b4_err

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.b4_err:
    mov rdi,0xE022
    jmp fatal


%ifdef PLASM_LAYER_MAJOR
; ============================================================================
; Layer-major prefill (build flag -DPLASM_LAYER_MAJOR): 16 prompt tokens = 4 groups of 4 per pass.
; Group g keeps its activations in the ACT block at g_state + g * PF_GRP_SPAN (group 0 = the normal block, so
; rbx = g_state + g * PF_GRP_SPAN makes every rbx+ACT_* stage of the 4-token path work on group g unchanged).
; Every layer runs the per-group stages (SEG_* macros) for groups 0..3 in order -- GDN / PLE-conv state and the KV
; cache are sequential across groups, so the order is exactly that of 4 consecutive forward_batch4 calls -- and
; the dense Q4_0 projections once for all 16 tokens with k_gemm_q4_0_nt (weights read once per 16 tokens).
; ============================================================================
%if B_VERIFY != 4
%error "PLASM_LAYER_MAJOR needs MTP_K=3 (B_VERIFY = 4)"
%endif
%ifndef PF_GROUPS
%define PF_GROUPS   4               ; 4-token groups per layer-major pass (-DPF_GROUPS=16 -> 64 tokens); PF_N = 4 * PF_GROUPS <= 512
%endif
%define PF_N        (PF_GROUPS*4)
%ifdef PLASM_GROUPED_MOE
%ifndef PLASM_LAYER_MAJOR
%error "PLASM_GROUPED_MOE needs PLASM_LAYER_MAJOR"
%endif
%endif
%define PF_GRP_SPAN 0x400000
%ifndef PLASM_PF_SKIP
%define PLASM_PF_SKIP 0         ; timing experiments only (outputs are garbage): bit0 dense GEMMs, 1 SEG_PRE, 2 GDN_B, 3 attention, 4 FFN_A, 5 FFN_B, 6 grouped MoE, 7 FFN_C_TAIL
%endif

; pf_group_setup: r12d = group g -> rbx = group block base, r13d = position of the group's first token,
; g_b4_slots / g_b4_bases = the group's 4 target checkpoint slots, g_gdn/conv/ple_cur = the slot it reads.
; Clobbers rax, rcx, rdx, rsi.
pf_group_setup:
    mov rbx,[g_pf_state]
    mov eax,r12d
    shl rax,22                  ; g * PF_GRP_SPAN
    add rbx,rax
    mov r13d,[g_pf_pos]
    lea r13d,[r13d + r12d*4]
    mov edx,[g_pf_cur0]
    lea edx,[rdx + r12*4]
.mod:
    cmp edx,ST_N_SLOTS
    jb .mod_done
    sub edx,ST_N_SLOTS
    jmp .mod
.mod_done:                      ; edx = slot this group reads (chain: previous group's last target)
    mov rax,rdx
    shl rax,26
    add rax,[g_pf_state]
    mov [g_gdn_cur],rax
    lea rcx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rcx
    lea rcx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rcx
%assign _t 0
%rep 4
    inc edx
    xor ecx,ecx
    cmp edx,ST_N_SLOTS
    cmove edx,ecx
    mov [g_b4_slots + _t*4],edx
    mov rax,rdx
    shl rax,26
    add rax,[g_pf_state]
    mov [g_b4_bases + _t*8],rax
%assign _t (_t + 1)
%endrep
    ret

%macro PROF_SAVE 0
    pushfq
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
%endmacro
%macro PROF_LOAD 0
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    popfq
%endmacro

; Stage timer (-DPLASM_PROFILE -DPLASM_STAGE_PROF): the dispatches are NOT synced one by one (the normal overlapped execution), the GPU is
; synced only at stage boundaries and the elapsed time goes to the stage that was running.  Stages: 0 PRE (PLE + SEG_PRE), 1 MIXER (GDN or
; attention without its dense GEMMs), 2 FFN_A, 3 ROUTER (router GEMVs + top-8), 4 MOE (grouped experts), 5 TAIL (post-FFN combine),
; 6 GEMM (every dense Q4_0 projection), 7 OTHER (embedding, MTP KV rows, ...).
%ifdef PLASM_STAGE_PROF
%define STG_WRAP 1
%macro STG 1
    PROF_SAVE
    mov edi,%1
    call stg_mark
    PROF_LOAD
%endmacro
%macro STG_ENTER 1
    push qword [g_stg_cur]
    STG %1
%endmacro
%macro STG_LEAVE 0
    pop r11
    PROF_SAVE
    mov edi,r11d
    call stg_mark
    PROF_LOAD
%endmacro
%elifdef PLASM_STAGE_SYNC
; -DPLASM_STAGE_SYNC: the same stage boundaries, but only a GPU sync (no timing); -DPLASM_STAGE_SYNC_GEMM also syncs after every dense projection
%define STG_WRAP 1
%macro STG 1
    PROF_SAVE
    call kfd_sync
    PROF_LOAD
%endmacro
%macro STG_ENTER 1
%endmacro
%macro STG_LEAVE 0
%ifdef PLASM_STAGE_SYNC_GEMM
    PROF_SAVE
    call kfd_sync
    PROF_LOAD
%endif
%endmacro
%else
%macro STG 1
%endmacro
%endif

; Dense Q4_0 x Q8_1 projection of all 16 tokens (4 groups, PF_GRP_SPAN apart) with k_gemm_q4_0_nt.
; Same register contract as run_gemv_q4_0_b4: rdi=y (group 0), rsi=W_q4_0, rdx=x_q8 (group 0), ecx=M, r8d=K,
; r9d=barrier, eax=y_stride, r10d=x_stride.
%ifdef STG_WRAP
run_gemm_q4_0_nt:
    STG_ENTER 6
    call run_gemm_q4_0_nt_body
    STG_LEAVE
    ret
run_gemm_q4_0_nt_body:
%else
run_gemm_q4_0_nt:
%endif
%if (PLASM_PF_SKIP & 1) != 0
    ret
%endif
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov edx,[g_pf_groups]
    shr edx,2
    mov [r11+0x28],edx                  ; 16-token tiles
    mov dword [r11+0x2C],PF_GRP_SPAN    ; x_gstride
    mov dword [r11+0x30],PF_GRP_SPAN    ; y_gstride
    ; Split the token tiles over S = 2^k workgroups per 64-row block (k <= 4, S <= tiles) until the grid has >= 256 WGs:
    ; with M/64 WGs only (8..128 for the dense projections) most CUs idle and the rest run with too few waves to hide latency.
    mov edx,ecx
    shr edx,6                           ; M / 64 workgroups, doubled per split step
    mov eax,[g_pf_groups]
    shr eax,2                           ; tiles
    xor r9d,r9d                         ; k
    mov r10d,1                          ; S
.gsp_lp:
    cmp edx,256
    jae .gsp_done
    cmp r9d,4
    jae .gsp_done
    lea r8d,[r10+r10]
    cmp r8d,eax                         ; 2S > tiles: stop
    ja .gsp_done
    mov r10d,r8d
    add edx,edx
    inc r9d
    jmp .gsp_lp
.gsp_done:
    mov [r11+0x34],r9d                  ; split_shift
    shl edx,7                           ; x 128 threads
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMM_Q4_0_NT2
    mov rsi,r11
    mov ecx,128
    mov r8d,5120
    KFD_ENQ_TAIL

%ifdef PLASM_KMAJOR
%ifndef PLASM_GROUPED_MOE
%error "PLASM_KMAJOR needs PLASM_GROUPED_MOE"
%endif

; ----------------------------------------------------------------------------
; Kernel-major replay (PLASM_KMAJOR).  A stage that is independent across the groups of a pass (HC mix, FFN norm,
; router, post-FFN combine) is run group by group with g_rec_on = 1, which only RECORDS the dispatches (the kernarg
; slots are already written, one per group and dispatch).  pf_km_replay then issues them kernel-major: dispatch 0 of
; every group, then dispatch 1 of every group, ...  Only the first group's dispatch of each kernel keeps its recorded
; barrier flag; the others follow it with no barrier, so the small per-group kernels overlap on the GPU instead of
; running one after another with a flush between each.
; ----------------------------------------------------------------------------
rec_enqueue:                    ; same arguments and register contract as kfd_enqueue
    mov rax,[g_arena]
    add rax,(KSLOT_RING_END - KSLOT_KA_SLACK)
    cmp rsi,rax                 ; kernarg ring overflow: fail cleanly instead of faulting on the host or the GPU
    jae .ka_ovf
    cmp dword [g_rec_on],0
    je REAL_ENQ
    mov eax,[g_rec_n]
    cmp eax,REC_MAX
    jae .ovf
    shl rax,5
    lea r10,[g_rec_buf]
    add r10,rax
    mov [r10+0],rdi
    mov [r10+8],rsi
    mov [r10+16],edx
    mov [r10+20],ecx
    mov [r10+24],r8d
    mov [r10+28],r9d
    inc dword [g_rec_n]
    ret
.ovf:
    mov rdi,0xE0A0
    jmp fatal
.ka_ovf:
    mov rdi,0xE0A2
    jmp fatal

pf_km_replay:
    push rbx
    push rbp
    push r12
    push r13
    mov dword [g_rec_on],0
    mov eax,[g_rec_n]
    xor edx,edx
    mov ecx,[g_pf_groups]
    div ecx
    test edx,edx
    jz .even
    mov rdi,0xE0A1              ; the groups did not record the same number of dispatches
    jmp fatal
.even:
    mov r13d,eax                ; dispatches per group
    xor ebp,ebp                 ; i
    test r13d,r13d
    jz .done
.i_lp:
    ; group-aware kernels (gstride in kernarg +0x30): the dispatch of all groups becomes ONE dispatch of group 0's record
    mov eax,ebp
    shl rax,5
    lea r10,[g_rec_buf]
    add r10,rax
    mov rax,[r10+0]
    sub rax,[g_code_vram]
    cmp eax,KSLOT_GEMV_Q8_B4_K8192
    je .gemm8
    cmp eax,KSLOT_GEMV_Q8_B4_K256
    je .gemm8
%ifdef EH_GEMM
    cmp eax,KSLOT_GEMM_Q5K_NT
    je .gemm5
%endif
%ifdef PLASM_ATTN_WMMA
    cmp eax,KSLOT_ATTN_PF_WMMA
    je .attn_pf
%endif
    cmp eax,KSLOT_GEMV_Q8_B4_FAST
    je .batch
    mov edx,KSLOT_SCALE_SILU_G          ; group-batched variants of the small per-group kernels (group stride at kernarg +0x70)
    cmp eax,KSLOT_SCALE_SILU
    je .gbatch
    mov edx,KSLOT_HC_PRE_MIX_G
    cmp eax,KSLOT_HC_PRE_MIX
    je .gbatch
    mov edx,KSLOT_HC_COMB_NORM_G
    cmp eax,KSLOT_HC_COMB_NORM
    je .gbatch
    xor r12d,r12d               ; g
.g_lp:
    mov eax,r12d
    imul eax,r13d
    add eax,ebp
    shl rax,5
    lea r10,[g_rec_buf]
    add r10,rax
    mov rdi,[r10+0]
    mov rsi,[r10+8]
    mov edx,[r10+16]
    mov ecx,[r10+20]
    mov r8d,[r10+24]
    mov r9d,[r10+28]
    test r12d,r12d
    jz .go
    xor r9d,r9d
.go:
    call REAL_ENQ
    inc r12d
    cmp r12d,[g_pf_groups]
    jb .g_lp
.i_next:
    inc ebp
    cmp ebp,r13d
    jb .i_lp
    jmp .done
.gemm8:
    ; hyper-connection low-rank projections (Q8_0 weights, K = 8192 / 256): one WMMA GEMM for all tokens of the pass
    ; instead of one GEMV pass per 4-token group (the weights are re-read from L2 once per group by the GEMV)
    mov rsi,[r10+8]             ; group 0's GEMV kernarg
    mov eax,[rsi+0x18]
    add eax,63
    and eax,-64
    shl eax,2                   ; the GEMM also writes the padded columns up to roundup(M, 64): they must fit in a token's y row
    cmp eax,[rsi+0x20]
    ja .batch
    mov edx,[rsi+0x18]
    add edx,63
    shr edx,6                   ; row blocks
    mov eax,[g_pf_groups]
    shr eax,2                   ; 16-token tiles
    xor r9d,r9d                 ; split shift k
    mov r8d,1                   ; S
.g8_sp:
    cmp edx,256
    jae .g8_sp_done
    cmp r9d,4
    jae .g8_sp_done
    lea ecx,[r8+r8]
    cmp ecx,eax
    ja .g8_sp_done
    mov r8d,ecx
    add edx,edx
    inc r9d
    jmp .g8_sp
.g8_sp_done:
    ALLOC_KA r11
    mov [r11+0x34],r9d          ; split_shift
    mov [r11+0x28],eax          ; n_tiles
    mov rax,[rsi+0x00]
    mov [r11+0x00],rax
    mov rax,[rsi+0x08]
    mov [r11+0x08],rax
    mov rax,[rsi+0x10]
    mov [r11+0x10],rax
    mov eax,[rsi+0x18]
    mov [r11+0x18],eax
    mov eax,[rsi+0x1C]
    mov [r11+0x1C],eax
    mov eax,[rsi+0x20]
    mov [r11+0x20],eax
    mov eax,[rsi+0x24]
    mov [r11+0x24],eax
    mov dword [r11+0x2C],PF_GRP_SPAN
    mov dword [r11+0x30],PF_GRP_SPAN
    shl edx,7                   ; x 128 threads
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMM_Q8_0_NT
    mov rsi,r11
    mov ecx,128
    mov r8d,2560
    mov r9d,[r10+28]
    call REAL_ENQ
    jmp .i_next
%ifdef EH_GEMM
.gemm5:
    ; MTP eh_proj (Q5_K, K = 4096): the recorded descriptor of each token (slot) of the round -> ONE WMMA GEMM over all of them
    ; (slot = group of 4 streams = 4 GEMM tokens; a 16-token tile = 4 slots)
    mov eax,[g_pf_groups]
    test eax,3
    jnz .g5_bad
    shr eax,2                   ; 16-token tiles
    mov rsi,[r10+8]             ; slot 0's descriptor
    mov edx,[rsi+0x18]
    add edx,63
    shr edx,6                   ; row blocks
    xor r9d,r9d                 ; split shift k
    mov r8d,1                   ; S
.g5_sp:
    cmp edx,256
    jae .g5_sp_done
    cmp r9d,4
    jae .g5_sp_done
    lea ecx,[r8+r8]
    cmp ecx,eax
    ja .g5_sp_done
    mov r8d,ecx
    add edx,edx
    inc r9d
    jmp .g5_sp
.g5_sp_done:
    ALLOC_KA r11
    mov [r11+0x34],r9d          ; split_shift
    mov [r11+0x28],eax          ; n_tiles
    mov rax,[rsi+0x00]
    mov [r11+0x00],rax
    mov rax,[rsi+0x08]
    mov [r11+0x08],rax
    mov rax,[rsi+0x10]
    mov [r11+0x10],rax
    mov eax,[rsi+0x18]
    mov [r11+0x18],eax
    mov eax,[rsi+0x1C]
    mov [r11+0x1C],eax
    mov eax,[rsi+0x20]
    mov [r11+0x20],eax
    mov eax,[rsi+0x24]
    mov [r11+0x24],eax
    mov dword [r11+0x2C],PF_GRP_SPAN
    mov dword [r11+0x30],PF_GRP_SPAN
    shl edx,7                   ; x 128 threads
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMM_Q5K_NT
    mov rsi,r11
    mov ecx,128
    mov r8d,2560
    mov r9d,[r10+28]
    call REAL_ENQ
    jmp .i_next
.g5_bad:
    mov rdi,0xE0A3              ; a round of eh_proj slots that is not a multiple of 4
    jmp fatal
%endif
.gbatch:
    mov rsi,[r10+8]             ; group 0's kernarg: the kernel adds group * stride to every per-group pointer
    mov dword [rsi+0x70],PF_GRP_SPAN
    mov eax,[r10+16]
    imul eax,[g_pf_groups]      ; grid threads of all groups
    mov edx,edx
    mov rdi,[g_code_vram]
    add rdi,rdx                 ; batched kernel slot
    mov edx,eax
    mov ecx,[r10+20]
    mov r8d,[r10+24]
    mov r9d,[r10+28]
    call REAL_ENQ
    jmp .i_next
%ifdef PLASM_ATTN_WMMA
.attn_pf:
    ; WMMA prefill attention of ALL groups: group 0's record becomes one dispatch over 4 * groups tokens
    ; (group g's tokens sit at group 0's Q / gate / out + g * PF_GRP_SPAN; token T sees seq_len(group 0) + T positions)
    mov rsi,[r10+8]
    mov eax,[g_pf_groups]
    shl eax,2
    mov [rsi+0x30],eax          ; ntok
    mov dword [rsi+0x34],PF_GRP_SPAN
    add eax,15
    shr eax,4
    shl eax,9                   ; tiles * 4 workgroups * 128 threads
    mov edx,eax
    mov rdi,[r10+0]
    mov ecx,[r10+20]
    mov r8d,[r10+24]
    mov r9d,[r10+28]
    call REAL_ENQ
    jmp .i_next
%endif
.batch:
    mov rsi,[r10+8]             ; group 0's kernarg (the other groups' differ only by group * PF_GRP_SPAN in y / x)
    mov eax,[r10+16]
    mov ecx,[r10+20]
    xor edx,edx
    div ecx                     ; eax = WGs per group
    mov [rsi+0x38],eax
    lea r11d,[rax-1]
    xor ecx,ecx
    test r11d,r11d
    jz .sh_done
    bsr ecx,r11d
    inc ecx                     ; shift = ceil(log2(WGs))
.sh_done:
    mov [rsi+0x34],ecx
    mov dword [rsi+0x30],PF_GRP_SPAN
    mov eax,[g_pf_groups]
    shl eax,cl                  ; groups << shift WGs
    mov ecx,[r10+20]
    mov edx,eax
    imul edx,ecx                ; grid threads
    mov rdi,[r10+0]
    mov r8d,[r10+24]
    mov r9d,[r10+28]
    call REAL_ENQ
    jmp .i_next
.done:
    mov dword [g_rec_n],0
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

;
; One dispatch for the router / shared-gate GEMV of ALL groups of the pass (the kernels take a group dimension:
; wg = group << log2(M) | row; y and x are offset by group * PF_GRP_SPAN).  Same register contract as run_gemv_bf16_b4:
; rdi = y (group 0), rsi = W, rdx = x (group 0), ecx = M (power of two), r8d = K, r9d = barrier, eax = y_stride, r10d = x_stride.
%macro PF_GEMV_GRP 2                    ; name, kslot
%1:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov dword [r11+0x30],PF_GRP_SPAN
    mov dword [r11+0x38],PF_GRP_SPAN        ; x group stride (BF16 kernel; the F32 one ignores it)
    mov dword [r11+0x3C],0                  ; group-major
    bsf eax,ecx
    mov [r11+0x34],eax
    mov edx,ecx
    shl edx,5
    imul edx,[g_pf_groups]
    mov rdi,[g_code_vram]
    add rdi,%2
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL
%endmacro
PF_GEMV_GRP pf_gemv_bf16_grp, KSLOT_GEMV_BF16
PF_GEMV_GRP pf_gemv_f32_grp, KSLOT_GEMV_F32

; BF16 GEMV of ALL groups of the pass, tile-interleaved: the T = 2^PLE_TILE_LOG2 waves of one weight row (one per group of a tile) run together, so the
; matrix is fetched T times less often than group-major, while a tile's x rows (T * 32 KiB) stay in L2.
; x and y of group g are at x / y + g * PF_GRP_SPAN (x = the group's ACT_PLE_EMB: 4 tokens x 8 KiB, copied from the host staging rows).
; rdi = y (group 0), rsi = W, rdx = x (group 0), ecx = M (power of two), r8d = K, r9d = barrier, eax = y_stride, r10d = x_stride
%ifndef PLE_TILE_LOG2
%define PLE_TILE_LOG2 0          ; groups per tile = 2^k (0 = plain group-major); override with -DPLE_TILE_LOG2=k
%endif
pf_gemv_bf16_ple:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov dword [r11+0x30],PF_GRP_SPAN
    mov dword [r11+0x38],PF_GRP_SPAN                ; x rows live in each group's VRAM block (ACT_PLE_EMB)
    bsf eax,ecx
    mov [r11+0x34],eax
    mov eax,[g_pf_groups]
    mov [r11+0x40],eax
    mov dword [r11+0x3C],(PLE_TILE_LOG2 + 1)    ; tiles of 2^k groups share each weight row
    add eax,((1 << PLE_TILE_LOG2) - 1)
    and eax,~((1 << PLE_TILE_LOG2) - 1)         ; groups rounded up to whole tiles (the extra waves exit)
    mov edx,[r11+0x18]
    shl edx,5
    imul edx,eax                ; M * groups' * 32 threads
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,32
    xor r8d,r8d
    KFD_ENQ_TAIL

%macro PF_FOR_GROUPS_KM 1               ; PF_FOR_GROUPS, issued kernel-major
    mov dword [g_rec_n],0
    mov dword [g_rec_on],1
    PF_FOR_GROUPS %1
    call pf_km_replay
%endmacro
%else
%macro PF_FOR_GROUPS_KM 1
    PF_FOR_GROUPS %1
%endmacro
%endif

%macro PF_FOR_GROUPS 1                  ; run the stage macro %1 for groups 0..3 in order
    xor r12d,r12d
%%g:
    call pf_group_setup
    %1
    inc r12d
    cmp r12d,[g_pf_groups]
    jb %%g
%endmacro

%ifdef PLASM_GROUPED_MOE
; ----------------------------------------------------------------------------
; Expert-grouped MoE for all PF_N tokens of the pass (replaces SEG_FFN_B_DEDUP + SEG_FFN_C_MOE):
;   k_moe_bin -> grouped gate/up + SwiGLU -> Q8_1 -> grouped down -> k_moe_combine (writes ACT_MOE_OUT per group).
; rbx = g_pf_state (group 0 base), r15 = layer.  Scratch lives at g_state + PF_SCR_*.
; ----------------------------------------------------------------------------
%if PF_N*8 < 256
%define PF_E        (PF_N*8)                                ; distinct experts bound
%else
%define PF_E        256
%endif
%define PF_ROWS_B   (PF_N*8 + 15*PF_E)                       ; padded-row bound
%define PF_NWG_GU   ((PF_N*8/16 + PF_E) * (Q4_N_FF_EXP/64))
%define PF_NWG_DN   ((PF_N*8/16 + PF_E) * (Q4_N_EMBD/64))
%if PF_GROUPS > 8
%define PF_SCR_BIN  (0x22000000 + PF_GROUPS*PF_GRP_SPAN)     ; past the group arenas; 0x30000 B
%else
%define PF_SCR_BIN  0x24000000                               ; past the arenas (and the bin kernel's id over-read of groups < 8)
%endif
%define PF_SCR_H    (PF_SCR_BIN + 0x40000)                   ; f32 [rows][512]
%define PF_SCR_HQ   (PF_SCR_H + PF_ROWS_B*Q4_N_FF_EXP*4)     ; Q8_1 [rows][640 B]
%define PF_SCR_O    (PF_SCR_HQ + ((PF_ROWS_B*640 + 0xFFFF) & ~0xFFFF))   ; f32 [rows][2048]
%if (PF_SCR_O + PF_ROWS_B*8192 + 16) > ST_TOTAL_SIZE
%error "grouped-MoE scratch does not fit in ST_TOTAL_SIZE (raise it in qwen4_consts.inc)"
%endif
%if (PF_GROUPS & (PF_GROUPS - 1)) != 0 || PF_GROUPS < 4
%error "PF_GROUPS must be a power of two >= 4"
%endif
%if PF_N > 1024
%error "PF_N must be <= 1024 (k_moe_bin handles at most 8192 pairs)"
%endif
%ifndef PLASM_GMOE_STAGE
%define PLASM_GMOE_STAGE 5           ; debug: 1 = bin only, 2 = + gate/up, 3 = + quantise, 4 = + down, 5 = all (stages < 5 give wrong output)
%endif
%macro PF_LOAD_E 1                      ; %1 (r32) = distinct experts bound = min(256, 32 * groups)
    mov %1,[g_pf_groups]
    shl %1,5
    cmp %1,256
    jbe %%ok
    mov %1,256
%%ok:
%endmacro
pf_moe_grouped:
    ; 1. binning
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PF_SCR_BIN]
    mov [r9+0x08],rdx
    mov eax,[g_pf_groups]
    shl eax,5                               ; n_pairs = 32 * groups
    mov [r9+0x10],eax
    mov dword [r9+0x14],15                  ; groups PF_GRP_SPAN (2^22) apart: shift 7 + 15
    ENQ KSLOT_MOE_BIN_GRP, 256, 256, 0x8400, 1
%if PLASM_GMOE_STAGE < 2
    ret
%endif

    ; 2. gate/up + SwiGLU
    ALLOC_KA r9
    lea rdx,[rbx+PF_SCR_BIN]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+PF_SCR_H]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],2560                ; x_stride (token row of ACT_CUR_Q8)
    mov dword [r9+0x2C],PF_GRP_SPAN         ; x_gstride
    mov dword [r9+0x30],Q4_N_EMBD
    mov dword [r9+0x34],Q4_N_FF_EXP
    mov dword [r9+0x38],3                   ; rg_shift: 512 / 64 = 8 row groups
    mov dword [r9+0x3C],0
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov r10d,KSLOT_MOE_GU_Q4K_GRP
    cmp eax,GGML_TYPE_Q4_K
    je .gu_go
    mov r10d,KSLOT_MOE_GU_Q5K_GRP
    cmp eax,GGML_TYPE_Q5_K
    je .gu_go
    mov r10d,KSLOT_MOE_GU_IQ4XS_GRP
    cmp eax,GGML_TYPE_IQ4_XS
    je .gu_go
    mov rdi,0xE007
    jmp fatal
.gu_go:
    mov rdi,[g_code_vram]
    add rdi,r10
    mov rsi,r9
    PF_LOAD_E edx
    mov eax,[g_pf_groups]
    lea edx,[rdx+rax*2]
    shl edx,10                              ; (2*groups + E) * 8 WGs * 128 threads
    mov ecx,128
    mov r8d,5120
    mov r9d,1
    KFD_ENQ
%if PLASM_GMOE_STAGE < 3
    ret
%endif

    ; 3. quantise H (all padded rows) to Q8_1
    lea rdi,[rbx+PF_SCR_HQ]
    lea rsi,[rbx+PF_SCR_H]
    PF_LOAD_E edx
    imul edx,edx,15
    mov eax,[g_pf_groups]
    shl eax,5
    add edx,eax                             ; padded-row bound = 32*groups + 15*E
    shl edx,9                               ; x 512 elements
    mov r9d,1
    call run_quant_q8_1
%if PLASM_GMOE_STAGE < 4
    ret
%endif

    ; 4. down
    ALLOC_KA r9
    lea rdx,[rbx+PF_SCR_BIN]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PF_SCR_HQ]
    mov [r9+0x10],rdx
    lea rdx,[rbx+PF_SCR_O]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],640                 ; Q8_1 row bytes for K = 512
    mov dword [r9+0x24],Q4_N_FF_EXP
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],5                   ; rg_shift: 2048 / 64 = 32 row groups
    mov eax,[r15+Q4Layer.t_down_exps]
    mov r10d,KSLOT_MOE_DN_Q5K_GRP
    cmp eax,GGML_TYPE_Q5_K
    je .dn_go
    mov r10d,KSLOT_MOE_DN_Q6K_GRP
    cmp eax,GGML_TYPE_Q6_K
    je .dn_go
    mov rdi,0xE008
    jmp fatal
.dn_go:
    mov rdi,[g_code_vram]
    add rdi,r10
    mov rsi,r9
    PF_LOAD_E edx
    mov eax,[g_pf_groups]
    lea edx,[rdx+rax*2]
    shl edx,12                              ; (2*groups + E) * 32 WGs * 128 threads
    mov ecx,128
    mov r8d,5120
    mov r9d,1
    KFD_ENQ
%if PLASM_GMOE_STAGE < 5
    ret
%endif

    ; 5. weighted combine -> ACT_MOE_OUT of every group
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+PF_SCR_O]
    mov [r9+0x08],rdx
    lea rdx,[rbx+PF_SCR_BIN+0xE000]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],15                  ; wextra: dense group stride 2^7 -> PF_GRP_SPAN 2^22
    mov dword [r9+0x24],7                   ; oextra: dense group stride 2^15 -> PF_GRP_SPAN 2^22
    mov rdi,[g_code_vram]
    add rdi,KSLOT_MOE_COMBINE_GRP
    mov rsi,r9
    mov edx,[g_pf_groups]
    shl edx,10                              ; 4 * groups tokens * 256 threads
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    KFD_ENQ
    ret
%endif

; rdi = &toks[0] (16 tokens), esi = position of toks[0].  Leaves g_b4_slots / g_b4_bases of group 3 for the caller's commit.
qwen4_forward_prefill16:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov [g_pf_toks],rdi
    mov [g_pf_pos],esi
    mov rax,[g_state]
    mov [g_pf_state],rax
    mov eax,[g_cur_slot]
    mov [g_pf_cur0],eax

    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    ; 1. embeddings + hyper-connection init, one group at a time (the host staging buffer holds 4 tokens)
    xor r12d,r12d
.pf_init_g:
    call pf_group_setup
    xor r14d,r14d
.pf_emb:
    lea eax,[r12d*4 + r14d]
    mov rcx,[g_pf_toks]
    mov edi,[rcx+rax*4]
    mov rsi,r14
    shl rsi,13
    add rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token
    inc r14d
    cmp r14d,4
    jb .pf_emb
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, (4*Q4_N_EMBD), 256, 0, 2
    call kfd_sync               ; the GPU has consumed the staging buffer
    inc r12d
    cmp r12d,[g_pf_groups]
    jb .pf_init_g

    ; 2. layers
    xor r14d,r14d
    lea r15,[g_layers]
.pf_layer_lp:
    STG 0
    call kfd_sync               ; everything of the previous layer is done: restart the kernarg ring
    mov rax,[g_arena]
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_ptr],rax

    cmp r14d,1
    jne .pf_ple_done
%ifdef PLASM_KMAJOR
    ; layer 1 PLE for the whole pass: the host fills one staging row per token, then ONE row-interleaved GEMV per matrix serves all
    ; groups (the 32 MB key matrix is fetched about once per pass, not once per group), the per-token norms run kernel-major and only
    ; the conv-state chain stays group-major.
    xor r12d,r12d
.pf_ple_h:
    lea rdi,[tok_hist]
    mov esi,[g_pf_pos]
    add esi,r12d
    mov rdx,r12
    shl rdx,13
    add rdx,[g_arena]
    add rdx,KSLOT_PLE_STG
    call qwen4_ple_lookup
    inc r12d
    mov eax,[g_pf_groups]
    shl eax,2
    cmp r12d,eax
    jb .pf_ple_h
    mov rbx,[g_pf_state]
    ALLOC_KA r9                 ; no-op copy whose barrier (SYS acquire) makes the CPU writes visible
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    mov dword [r9+0x10],1024
    ENQ KSLOT_COPY_F32, 256, 256, 0, 2
    PF_FOR_GROUPS_KM SEG_PLE_STAGE
    mov rbx,[g_pf_state]
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call pf_gemv_bf16_ple
    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call pf_gemv_bf16_ple
    PF_FOR_GROUPS_KM SEG_PLE_NORM
    PF_FOR_GROUPS SEG_PLE_CONV
    call kfd_sync               ; the layer's ring restarts at the top of the loop anyway; keeps the staging rows safe
%else
    xor r12d,r12d
.pf_ple_g:                      ; layer 1 PLE: the host fills the staging buffer per group
    call pf_group_setup
%assign _t 0
%rep 4
    lea rdi,[tok_hist]
    lea esi,[r13d + _t]
    mov rdx,[g_arena]
    add rdx,(KSLOT_HOST_PLE + _t*8192)
    call qwen4_ple_lookup
%assign _t (_t + 1)
%endrep
    ALLOC_KA r9                 ; no-op copy whose barrier (SYS acquire) makes the CPU writes visible
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    mov dword [r9+0x10],1024
    ENQ KSLOT_COPY_F32, 256, 256, 0, 2
    SEG_PLE
    call kfd_sync               ; before the next group overwrites the staging buffer
    inc r12d
    cmp r12d,[g_pf_groups]
    jb .pf_ple_g
%endif
.pf_ple_done:

%if (PLASM_PF_SKIP & 2) == 0
    PF_FOR_GROUPS_KM SEG_PRE
%endif
    STG 1

    mov rbx,[g_pf_state]
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .pf_full_attn

    ; === Gated DeltaNet ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,2560
    call run_gemm_q4_0_nt

%if (PLASM_PF_SKIP & 4) == 0
%ifdef PLASM_KMAJOR
%define GDN_NORM_DEFER 1
    ; The BA projections and the conv1d of all groups are independent of the serial delta chain: one batched dispatch each
    PF_FOR_GROUPS_KM SEG_GDN_BA
    xor r12d,r12d
    call pf_group_setup         ; group 0: rbx = g_pf_state, g_conv_cur = the conv state the pass starts from
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[g_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    mov dword [r9+0x70],PF_GRP_SPAN
    mov r12d,[g_pf_groups]
    dec r12d
    mov [r9+0x74],r12d
    call pf_group_setup         ; last group: its final target slot receives the pass-end conv state
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    mov rdx,[g_b4_bases+(B_VERIFY-1)*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9+0x38],rdx
    mov rbx,[g_pf_state]
    mov rdi,[g_code_vram]
    add rdi,KSLOT_CONV4_SILU_PF
    mov rsi,r9
    mov edx,[g_pf_groups]
    shl edx,13                  ; groups * 32 WGs * 256 threads
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    KFD_ENQ
%endif
    PF_FOR_GROUPS SEG_GDN_B
%ifdef GDN_NORM_DEFER
%undef GDN_NORM_DEFER
    ; ONE norm/gate dispatch for every group of the pass: all deltas are done, the groups' pre-norm outputs are independent
    mov rbx,[g_pf_state]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    mov dword [r9+0x70],PF_GRP_SPAN
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GDN_NORM_GATE_Q8_G
    mov rsi,r9
    mov edx,[g_pf_groups]
    shl edx,12                  ; groups * 128 WGs * 32 threads
    mov ecx,32
    xor r8d,r8d
    mov r9d,1
    KFD_ENQ
%endif
%endif

    mov rbx,[g_pf_state]
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemm_q4_0_nt
    jmp .pf_after_mixer

.pf_full_attn:
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,2560
    call run_gemm_q4_0_nt

    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemm_q4_0_nt

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemm_q4_0_nt

%ifdef PLASM_KMAJOR
%ifdef PLASM_ATTN_WMMA
    ; WMMA flash attention needs no per-group partial regions: always kernel-major, one merged dispatch per layer
    mov dword [g_attn8],2
%if (PLASM_PF_SKIP & 8) == 0
    PF_FOR_GROUPS_KM SEG_ATTN_B
%endif
    mov dword [g_attn8],0
    jmp .pf_attn_done
%endif
    ; per-group split-KV partial regions (stride from the pass's largest chunk count); if they do not fit, group-major
    mov eax,[g_pf_groups]
    dec eax
    shl eax,2
    add eax,[g_pf_pos]
    add eax,131                 ; (last group's seq_len + 4 + 126)
    shr eax,7
    mov ecx,4
.pf_nch_lp:
    cmp ecx,eax
    jae .pf_nch_ok
    add ecx,ecx
    jmp .pf_nch_lp
.pf_nch_ok:
    mov rdx,rcx
    shl rdx,16                  ; 64 ids * nch * 1024 B  (O partials per group)
    mov rax,rcx
    shl rax,9                   ; 64 ids * nch * 8 B     ((m, l) per group)
    mov r8d,[g_pf_groups]
    mov r9,rdx
    add r9,rax
    imul r9,r8                  ; total bytes
    mov r10,ATTN_KM_CAP
    cmp r9,r10
    ja .pf_attn_serial
    imul r8,rdx
    mov [g_attn_gs_o],rdx
    mov [g_attn_gs_ml],rax
    mov [g_attn_ml_off],r8
    mov dword [g_attn8],1       ; prefill attention: all 8 query heads of a KV head share each K / V row
%if (PLASM_PF_SKIP & 8) == 0
    PF_FOR_GROUPS_KM SEG_ATTN_B
%endif
    mov dword [g_attn8],0
    mov qword [g_attn_gs_o],0
    jmp .pf_attn_done
.pf_attn_serial:
    mov dword [g_attn8],1
%if (PLASM_PF_SKIP & 8) == 0
    PF_FOR_GROUPS SEG_ATTN_B
%endif
    mov dword [g_attn8],0
.pf_attn_done:
%else
    PF_FOR_GROUPS SEG_ATTN_B
%endif

    mov rbx,[g_pf_state]
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+ACT_MIX_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,5120
    call run_gemm_q4_0_nt

.pf_after_mixer:
    STG 2
%if (PLASM_PF_SKIP & 16) == 0
    PF_FOR_GROUPS_KM SEG_FFN_A
%endif

    mov rbx,[g_pf_state]
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call run_gemm_q4_0_nt

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemm_q4_0_nt
    STG 3

%ifdef PLASM_GMOE_MASK
    PF_FOR_GROUPS SEG_FFN_B             ; debug: the old path needs the dedup too
%elifdef PLASM_KMAJOR
    ; router + shared-expert gate GEMVs for every group in one dispatch each, then the per-group top-8 / SwiGLU kernel-major
    mov rbx,[g_pf_state]
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
%if (PLASM_PF_SKIP & 32) == 0
    call pf_gemv_bf16_grp
%endif
    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,16
    mov r10d,8192
%if (PLASM_PF_SKIP & 32) == 0
    call pf_gemv_f32_grp
%endif
%if (PLASM_PF_SKIP & 32) == 0
    PF_FOR_GROUPS_KM SEG_FFN_B_REST
%endif
%elifdef PLASM_GROUPED_MOE
    PF_FOR_GROUPS_KM SEG_FFN_B_CORE
%else
    PF_FOR_GROUPS SEG_FFN_B
%endif

    mov rbx,[g_pf_state]
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    mov r9d,1
    mov eax,8192
    mov r10d,640
    call run_gemm_q4_0_nt

%ifdef PLASM_GMOE_MASK
    ; debug: layer l uses the grouped MoE iff bit l of PLASM_GMOE_MASK is set, else the per-group path
    mov rax,PLASM_GMOE_MASK
    bt rax,r14
    jnc .pf_old_moe
    mov rbx,[g_pf_state]
    call pf_moe_grouped
    jmp .pf_moe_done
.pf_old_moe:
    PF_FOR_GROUPS SEG_FFN_C_MOE
.pf_moe_done:
    PF_FOR_GROUPS SEG_FFN_C_TAIL
%elifdef PLASM_GROUPED_MOE
    STG 4
    mov rbx,[g_pf_state]
%if (PLASM_PF_SKIP & 64) == 0
    call pf_moe_grouped
%endif
    STG 5
%if (PLASM_PF_SKIP & 128) == 0
    PF_FOR_GROUPS_KM SEG_FFN_C_TAIL
%endif
%else
    PF_FOR_GROUPS SEG_FFN_C
%endif

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .pf_layer_lp

    STG 7
    ; 3. save every group's post-L39 hidden state for the MTP KV rows
    xor r12d,r12d
.pf_trunk_g:
    call pf_group_setup
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_TRUNK]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(4 * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((4 * Q4_HC_DIM) / 4), 256, 0, 1
    inc r12d
    cmp r12d,[g_pf_groups]
    jb .pf_trunk_g

    mov rbx,[g_pf_state]
    call kfd_sync
    test rax,rax
    js .pf_err
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.pf_err:
    mov rdi,0xE023
    jmp fatal
%endif

%include "../model_paths.inc"

; ============================================================================
; _start
; ============================================================================
_start:
    mov dword [g_max_new],80
    mov dword [g_topk_k],64
    lea rdi,[m_banner]
    call kfd_print_str

    ; Parse argv: [--model-dir <dir>] [prompt]
    lea r12,[def_prompt]
    xor ebx,ebx                 ; positional arg count
    mov r13,[rsp]               ; argc
    mov r14d,1                  ; i = 1
.arg_lp:
    cmp r14,r13
    jae .args_done
    mov r15,[rsp + 8 + r14*8]   ; argv[i]
    mov rdi,r15
    lea rsi,[s_opt_serve]
    call mp_str_eq
    test eax,eax
    jz .not_serve
    mov byte [g_serve],1
    jmp .arg_next
.not_serve:
    mov rdi,r15
    lea rsi,[mp_s_opt_model_dir]
    call mp_str_eq
    test eax,eax
    jz .arg_pos
    inc r14
    cmp r14,r13
    jae .arg_bad_mdir
    mov rdi,[rsp + 8 + r14*8]
    call mp_set_model_dir
    jmp .arg_next
.arg_bad_mdir:
    lea rdi,[mp_m_bad_model_dir]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.arg_pos:
    test ebx,ebx
    jnz .arg_next
    mov r12,r15
    inc ebx
.arg_next:
    inc r14
    jmp .arg_lp
.args_done:

    call kfd_init
    test rax,rax
    js .e_init

    ; Allocate 1 MiB coherent GTT arena for kernargs & host exchange (HOST_EMB/PLE/ARGMAX)
    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax

    ; Allocate 384 KiB cached executable VRAM for all kernel binaries
    mov rdi,KSLOT_CODE_SIZE
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax
    mov rbx,rax

%macro LOAD_K 2
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%endmacro

    LOAD_K KSLOT_GEMV_Q8,      bk_gemv_q8
    LOAD_K KSLOT_GEMV_F32,     bk_gemv_f32
    LOAD_K KSLOT_GEMV_BF16,    bk_gemv_bf16
    LOAD_K KSLOT_GEMV_Q5K,     bk_gemv_q5k
    LOAD_K KSLOT_MOE_Q4K,      bk_moe_q4k
    LOAD_K KSLOT_MOE_Q5K,      bk_moe_q5k
    LOAD_K KSLOT_MOE_Q6K,      bk_moe_q6k
    LOAD_K KSLOT_MOE_IQ4XS,    bk_moe_iq4xs
    LOAD_K KSLOT_HC_NORM,      bk_hc_norm
    LOAD_K KSLOT_HC_PRE_MIX,   bk_hc_pre_mix
    LOAD_K KSLOT_HC_COMBINE,   bk_hc_combine
    LOAD_K KSLOT_PLE_GATE,     bk_ple_gate
    LOAD_K KSLOT_PLE_CONV_ADD, bk_ple_conv
    LOAD_K KSLOT_CONV4_SILU,   bk_conv4_silu
    LOAD_K KSLOT_DELTA128,     bk_delta128
    LOAD_K KSLOT_QK_NORM_ROPE, bk_qk_norm_rope
    LOAD_K KSLOT_GQA_GATE,     bk_gqa_gate
    LOAD_K KSLOT_MOE_ROUTER,   bk_moe_router
    LOAD_K KSLOT_SWIGLU,       bk_swiglu
    LOAD_K KSLOT_SCALE_SILU,   bk_scale_silu
    LOAD_K KSLOT_ADD_SHEXP,    bk_add_shexp
    LOAD_K KSLOT_ARGMAX_S1,    bk_argmax_s1
    LOAD_K KSLOT_ARGMAX_S2,    bk_argmax_s2
    LOAD_K KSLOT_ZERO_F32,     bk_zero_f32
    LOAD_K KSLOT_INIT_HC,      bk_init_hc
    LOAD_K KSLOT_QUANT_Q8_1,   bk_quant_q8_1
    LOAD_K KSLOT_MTP_PACK_EH,  bk_mtp_pack_eh
    LOAD_K KSLOT_COPY_F32,     bk_copy_f32
    LOAD_K KSLOT_GEMV_Q8_B4,   bk_gemv_q8_b4
    LOAD_K KSLOT_DELTA128_B4,  bk_delta128_b4
    LOAD_K KSLOT_CONV4_SILU_B4, bk_conv4_b4
    LOAD_K KSLOT_GEMV_Q4_0,    bk_gemv_q4_0
    LOAD_K KSLOT_HC_COMB_NORM, bk_hc_comb_norm
    LOAD_K KSLOT_MOE_GU_Q4K,   bk_moe_gu_q4k
    LOAD_K KSLOT_MOE_GU_Q5K,   bk_moe_gu_q5k
    LOAD_K KSLOT_MOE_GU_IQ4XS, bk_moe_gu_iq4xs
    LOAD_K KSLOT_GEMV_Q4_0_B4, bk_gemv_q4_0_b4
    LOAD_K KSLOT_MOE_DEDUP_B4, bk_moe_dedup_b4
    LOAD_K KSLOT_MOE_DN_Q5K,   bk_moe_dn_q5k
    LOAD_K KSLOT_MOE_DN_Q6K,   bk_moe_dn_q6k
    LOAD_K KSLOT_HC_UP_MIX_B4, bk_hc_up_mix
    LOAD_K KSLOT_RTR_DEDUP_B4, bk_rtr_dedup
    LOAD_K KSLOT_GEMV_Q4_0_B6, bk_gemv_q4_0_b6
    LOAD_K KSLOT_GEMV_Q8_B6,   bk_gemv_q8_b6
    LOAD_K KSLOT_CONV4_SILU_B6, bk_conv4_b6
    LOAD_K KSLOT_DELTA128_B6,  bk_delta128_b6
    LOAD_K KSLOT_MOE_DEDUP_B6, bk_moe_dedup_b6
    LOAD_K KSLOT_MOE_GU_Q4K_B128,  bk_moe_gu_q4k_b128
    LOAD_K KSLOT_DELTA128_B4_FAST, bk_delta128_b4_fast
    LOAD_K KSLOT_GDN_NORM_GATE_Q8, bk_gdn_norm_gate_q8
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_b4_r128
    LOAD_K KSLOT_LMHEAD_B1_R128,   bk_lmhead_b1_r128
    LOAD_K KSLOT_ARGMAX_PARTIALS,  bk_argmax_partials
    LOAD_K KSLOT_MOE_GU_Q5K_B128,  bk_moe_gu_q5k_b128
    LOAD_K KSLOT_MOE_GU_IQ4XS_B128,bk_moe_gu_iq4xs_b128
    LOAD_K KSLOT_MOE_DN_Q5K_B128,  bk_moe_dn_q5k_b128
    LOAD_K KSLOT_MOE_DN_Q6K_B128,  bk_moe_dn_q6k_b128
    LOAD_K KSLOT_GEMV_Q4_0_B4_FAST,bk_gemv_q4_0_b4_fast
    LOAD_K KSLOT_GEMV_Q8_B4_FAST,  bk_gemv_q8_b4_fast
    LOAD_K KSLOT_GQA_GATE_FAST,    bk_gqa_gate_fast
    LOAD_K KSLOT_GEMV_Q8_B4_K256,  bk_gemv_q8_b4_k256
    LOAD_K KSLOT_GEMV_Q8_B4_K8192, bk_gemv_q8_b4_k8192
    LOAD_K KSLOT_TOPK_S1,          bk_topk_s1
    LOAD_K KSLOT_TOPK_S2,          bk_topk_s2
%ifdef SPLIT_ATTN
    LOAD_K KSLOT_GQA_SPLIT,        bk_gqa_split
    LOAD_K KSLOT_GQA_COMBINE,      bk_gqa_combine
    LOAD_K KSLOT_GQA_SPLIT8,       bk_gqa_split8
%ifdef PLASM_ATTN_WMMA
    LOAD_K KSLOT_ATTN_PF_WMMA,     bk_attn_pf
%endif
    LOAD_K KSLOT_GEMM_Q8_0_NT,     bk_gemm_q8_0_nt
    LOAD_K KSLOT_GEMM_Q5K_NT,      bk_gemm_q5k_nt
    LOAD_K KSLOT_GDN_NORM_GATE_Q8_G, bk_gdn_norm_gate_q8_g
    LOAD_K KSLOT_DELTA128_B4_PF,   bk_delta128_b4_pf
    LOAD_K KSLOT_CONV4_SILU_PF,    bk_conv4_silu_pf
    LOAD_K KSLOT_SCALE_SILU_G,     bk_scale_silu_g
    LOAD_K KSLOT_HC_PRE_MIX_G,     bk_hc_pre_mix_g
    LOAD_K KSLOT_HC_COMB_NORM_G,   bk_hc_comb_norm_g
%ifdef PLASM_LAYER_MAJOR
    LOAD_K KSLOT_GEMM_Q4_0_NT2,    bk_gemm_q4_0_nt
%ifdef PLASM_GROUPED_MOE
    LOAD_K KSLOT_MOE_BIN_GRP,      bk_moe_bin
    LOAD_K KSLOT_MOE_GU_Q4K_GRP,   bk_moe_gu_q4k_grp
    LOAD_K KSLOT_MOE_GU_Q5K_GRP,   bk_moe_gu_q5k_grp
    LOAD_K KSLOT_MOE_GU_IQ4XS_GRP, bk_moe_gu_iq4xs_grp
    LOAD_K KSLOT_MOE_DN_Q5K_GRP,   bk_moe_dn_q5k_grp
    LOAD_K KSLOT_MOE_DN_Q6K_GRP,   bk_moe_dn_q6k_grp
    LOAD_K KSLOT_MOE_COMBINE_GRP,  bk_moe_combine
%endif
%endif
%endif

    ; Attention KV cache (K and V), sized by Q4_MAX_SEQ
    mov rdi,KV_TOTAL_BYTES
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_kv_k],rax
    mov rdi,KV_TOTAL_BYTES
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_kv_v],rax
%ifdef SPLIT_ATTN
%ifdef PLASM_KMAJOR
    mov rdi,ATTN_KM_CAP
%else
    mov rdi,ATTN_PART_BYTES
%endif
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_attn_part],rax
%endif

    ; Allocate 512 MiB VRAM state + activation + 5-slot checkpoint ring
    mov rdi,ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_state],rax

    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx

    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (first 64 MiB)
    rep stosq

    ; Load both GGUF shards (uploads 21.7 GiB to VRAM + mmaps 11.5 GiB Shard 2)
    lea rdi,[path_s1]
    lea rsi,[rel_s1]
    call mp_resolve_path
    lea rdi,[path_s2]
    lea rsi,[rel_s2]
    call mp_resolve_path
    lea rdi,[path_s1]
    lea rsi,[path_s2]
    call qwen4_load_models

    ; Warm up AQL queue (1 empty BARRIER_AND) so first prefill packet never hits cold MES wakeup
    call kfd_sync

    ; Initialize BPE tokenizer & encode chat prompt
    call tok_init

    cmp byte [g_serve],0
    jne serve_start

    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov rdi,r12
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str

    mov rdi,r12
    lea rsi,[tok_hist]
    call tok_encode_chat_prompt
    mov r13,rax                 ; n_prompt

.have_prompt:
    lea rdi,[m_prefill]
    call kfd_print_str

    ; Prefill prompt tokens (pos = g_cached .. n_prompt - 1); g_cached > 0 when a prefix-cache snapshot was restored
    mov r14d,[g_cached]         ; pos
%ifdef PLASM_PROFILE
    call prof_begin
%endif
%ifndef PLASM_NO_BATCH_PREFILL
    ; Batched prefill: B_VERIFY prompt tokens per pass through the batched trunk (weights are read once for
    ; all of them). The last prompt token always goes through the single-token path below, which also
    ; produces the logits / candidates and the hidden state for the first draft.
%ifdef PLASM_LAYER_MAJOR
.pfb_lp:
    ; layer-major pass of 4*G tokens: G = the largest multiple of 4 (<= PF_GROUPS) such that more than 4*G tokens are left (the last
    ; prompt token always takes the single-token path) and no snapshot position lies inside the pass; fewer than 4 groups -> 4-token path
    mov rax,r13
    sub rax,r14
    jbe .pfb_lp4
    dec eax
    shr eax,2
    and eax,~3
    cmp eax,PF_GROUPS
    jbe .pfb_g1
    mov eax,PF_GROUPS
.pfb_g1:
    cmp eax,4
    jb .pfb_lp4
    mov [g_pf_groups],eax
    call snap_next_pos          ; eax = next requested snapshot position above r14d
    sub eax,r14d
    shr eax,2
    and eax,~3                  ; groups that fit below it
    cmp eax,[g_pf_groups]
    jae .pfb_run
    cmp eax,4
    jb .pfb_lp4
    mov [g_pf_groups],eax
.pfb_run:
    mov byte [g_skip_head],1
    mov byte [g_cand_now],0
    lea rdi,[tok_hist+r14*4]
    mov esi,r14d
    call qwen4_forward_prefill16
    mov eax,[g_b4_slots+(B_VERIFY-1)*4]
    mov [g_cur_slot],eax
    mov rax,[g_b4_bases+(B_VERIFY-1)*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    xor r15d,r15d
.pfb_mtp16:
%ifdef PLASM_KMAJOR
%ifndef PLASM_NO_MTP_KV_ONLY
    call pf_mtp_kv_rows         ; KV-only rows of the whole pass, kernel-major in rounds of MTP_KV_S tokens
    jmp .pfb_mtp16_done
%endif
%endif
    ; KV-only MTP steps are issued back to back, 6 per host sync (one HOST_EMB row each); slot = i % 6
    mov eax,r15d
    xor edx,edx
    mov ecx,6
    div ecx
    mov [g_mtp_slot],edx
    xor ecx,ecx
    cmp edx,5
    sete cl
    mov eax,[g_pf_groups]
    shl eax,2
    dec eax
    cmp r15d,eax
    sete al
    movzx eax,al
    or ecx,eax
    mov [g_mtp_sync],ecx
    mov dword [g_mtp_defer],1
    lea eax,[r14d+r15d]
    mov edi,[tok_hist+rax*4+4]
    mov esi,eax
    mov edx,r15d
    and edx,3
    shl rdx,15                  ; (i & 3) * 32768
    mov ecx,r15d
    shr ecx,2
    shl rcx,22                  ; (i >> 2) * PF_GRP_SPAN
    add rdx,rcx
    add rdx,[g_state]
    add rdx,ACT_H_TRUNK
%ifdef PLASM_NO_MTP_KV_ONLY
    xor ecx,ecx
%else
    mov ecx,2
%endif
    call qwen4_mtp_step
    inc r15d
    mov eax,[g_pf_groups]
    shl eax,2
    cmp r15d,eax
    jb .pfb_mtp16
.pfb_mtp16_done:
    mov dword [g_mtp_defer],0
    mov dword [g_mtp_slot],0
    mov eax,[g_pf_groups]
    shl eax,2
    add r14d,eax
    call snap_check
    jmp .pfb_lp
.pfb_lp4:
%else
.pfb_lp:
%endif
    lea rax,[r14 + B_VERIFY]
    cmp rax,r13
    jae .pf_lp                  ; fewer than B_VERIFY+1 tokens left
    call snap_next_pos          ; eax = next requested snapshot position above r14d
    lea ecx,[r14d + B_VERIFY]
    cmp ecx,eax
    ja .pf_lp                   ; the batch would step over it: go one token at a time
    mov byte [g_skip_head],1
    mov byte [g_cand_now],0
    lea rdi,[tok_hist+r14*4]
    mov esi,r14d
    call qwen4_forward_batch4
    ; commit the checkpoint after the last token of the batch (everything is accepted in prefill)
    mov eax,[g_b4_slots+(B_VERIFY-1)*4]
    mov [g_cur_slot],eax
    mov rax,[g_b4_bases+(B_VERIFY-1)*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    ; blk.40 (MTP) KV for the B_VERIFY positions: (next prompt token, trunk hidden of this position)
    xor r15d,r15d
.pfb_mtp:
    lea eax,[r14d+r15d]
    mov edi,[tok_hist+rax*4+4]
    mov esi,eax
    mov rdx,r15
    shl rdx,15                  ; i * 32768
    add rdx,[g_state]
    add rdx,ACT_H_TRUNK
%ifdef PLASM_NO_MTP_KV_ONLY
    xor ecx,ecx                 ; do_lm_head = 0 (full layer, KV rows as a side effect)
%else
    mov ecx,2                   ; KV-only: K/V projections + cache store, skips attention, FFN and MoE of blk.40
%endif
    call qwen4_mtp_step
    inc r15d
    cmp r15d,B_VERIFY
    jb .pfb_mtp
    add r14d,B_VERIFY
    call snap_check
    jmp .pfb_lp
%endif
.pf_lp:
    lea rax,[r14+1]
    cmp rax,r13
    sete al
    and al,[g_sample]
    mov [g_cand_now],al
%ifdef PLASM_NO_SKIP_HEAD
    mov byte [g_skip_head],0
%else
    lea rax,[r14+1]
    cmp rax,r13
    setne al                    ; skip the LM head for every prompt token except the last
    mov [g_skip_head],al
%endif
    mov edi,[tok_hist+r14*4]
    mov esi,r14d
    call qwen4_forward_token
    mov r15d,eax                ; predicted next token
    ; Populate blk.40 MTP KV cache for prompt positions 0..n_prompt-2
    lea rax,[r14+1]
    cmp rax,r13
    jae .pf_no_mtp
    mov edi,[tok_hist+rax*4]    ; next token in prompt
    mov esi,r14d                ; pos
    mov rdx,[g_state]
    add rdx,ACT_H_MTP
%ifdef PLASM_NO_MTP_KV_ONLY
    xor ecx,ecx                 ; do_lm_head = 0 (full layer, KV rows as a side effect)
%else
    mov ecx,2                   ; KV-only: K/V projections + cache store, skips attention, FFN and MoE of blk.40
%endif
    call qwen4_mtp_step
.pf_no_mtp:
    inc r14d
    call snap_check
    cmp r14,r13
%ifndef PLASM_NO_BATCH_PREFILL
    jb .pfb_lp                  ; back to the batched loop (it falls through to .pf_lp near the end)
%else
    jb .pf_lp
%endif

%ifdef PLASM_PROFILE
    mov edi,r13d
    sub edi,[g_cached]
    lea rsi,[m_prof_b]
    call prof_dump
%endif
    mov byte [g_skip_head],0
    mov qword [mtp_steps],0
    mov rax,[g_state]
    add rax,ACT_H_MTP
    mov [g_h_mtp_ptr],rax

%ifdef PLASM_PROFILE
    call prof_begin
%endif
    ; Start decode timer
    lea rdi,[m_gen_hdr]
    call kfd_print_str

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall

    ; === MTP=3 Speculative Decode Loop (100% Exact Greedy!) ===
    xor r12d,r12d               ; decoded count
    cmp byte [g_sample],0
    je .dec_lp
    call serve_sample_first     ; frontend samples t_0 from the prefill logits
    cmp eax,-1
    je .dec_done
    mov r15d,eax
.dec_lp:
    cmp byte [g_serve],0
    je .no_poll
    call serve_poll_cancel      ; eax = 1 -> client cancelled
    test eax,eax
    jnz .dec_done
.no_poll:
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done

    ; Emit t_0 (already verified!)
    mov [tok_hist+r14*4],r15d
    mov [batch_toks+0],r15d
    mov edi,r15d
    call emit_token
    inc r12d
    cmp r12d,[g_max_new]
    jae .dec_done

    ; Draft d_1 .. d_{MTP_K} using blk.40 (MTP)
%assign _d 1
%rep MTP_K
    mov edi,[batch_toks + (_d - 1)*4]
    %if _d == 1
        lea esi,[r14d - 1]
        mov rdx,[g_h_mtp_ptr]
    %elif _d == 2
        mov esi,r14d
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %else
        lea esi,[r14d + (_d - 2)]
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
    %endif
    mov ecx,1
    call qwen4_mtp_step
    mov [batch_toks + _d*4],eax
    mov [tok_hist + r14*4 + _d*4],eax
%assign _d (_d + 1)
%endrep

    ; Verify [t_0, d_1..d_{MTP_K}] in ONE B=B_VERIFY Batched DP4A Trunk Pass!
    lea rdi,[batch_toks]
    mov esi,r14d
    call qwen4_forward_batch4
    inc qword [mtp_steps]
    cmp byte [g_sample],0
    je .no_sv
    call serve_sample_verify    ; frontend samples; fills KSLOT_HOST_ARGMAX[0..B-1]
    cmp eax,-1
    je .dec_done
.no_sv:

    ; Count accepted drafts k (0..MTP_K) in ebx
    mov r8,[g_arena]
    add r8,KSLOT_HOST_ARGMAX
    xor ebx,ebx
%assign _d 0
%rep MTP_K
    mov eax,[r8 + _d*4]
    cmp eax,[batch_toks + (_d + 1)*4]
    jne .acc_done
    inc ebx
%assign _d (_d + 1)
%endrep
.acc_done:
    ; Emit accepted draft tokens d_1..d_k
    xor ecx,ecx
.emit_lp:
    cmp ecx,ebx
    jae .emit_done
    mov eax,[batch_toks+4+rcx*4]
    cmp eax,Q4_EOS_ID
    je .dec_done
    cmp eax,[g_tok_im_end]
    je .dec_done
    cmp eax,Q4_PLE_EOS_ID
    je .dec_done
    push rcx
    push rbx
    push r8
    mov edi,eax
    call emit_token
    pop r8
    pop rbx
    pop rcx
    inc r12d
    cmp r12d,[g_max_new]
    jae .dec_done
    inc ecx
    jmp .emit_lp
.emit_done:
    ; Bonus token r15d = v_{k+1}
    mov r15d,[r8+rbx*4]

    ; === 0.000 ms O(1) Checkpoint Commit for EVERY k in {0, 1, 2, 3}! ===
    mov eax,[g_b4_slots+rbx*4]
    mov [g_cur_slot],eax
    mov rax,[g_b4_bases+rbx*8]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx

    ; If k == MTP_K, populate blk.40 KV at r14+(MTP_K-1) with (d_{MTP_K}, ACT_H_TRUNK[MTP_K-1], do_lm_head=0)
    cmp ebx,MTP_K
    jne .skip_kv3
    push rbx
    mov edi,[batch_toks + MTP_K*4]
    lea esi,[r14d + (MTP_K - 1)]
    mov rdx,[g_state]
    add rdx,(ACT_H_TRUNK + (MTP_K - 1)*32768)
    xor ecx,ecx
    call qwen4_mtp_step
    pop rbx
.skip_kv3:
    ; Next MTP Draft 1 uses exact trunk hidden state ACT_H_TRUNK[k]!
    mov rax,rbx
    shl rax,15                  ; k * 32768
    add rax,[g_state]
    add rax,ACT_H_TRUNK
    mov [g_h_mtp_ptr],rax
    lea r14d,[r14d+ebx+1]
    jmp .dec_lp

.dec_done:
%ifdef PLASM_PROFILE
    mov edi,r12d
    lea rsi,[m_prof_bd]
    call prof_dump
%endif
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_end]
    mov eax,SYS_clock_gettime
    syscall

    lea rdi,[m_gen_end]
    call kfd_print_str

    ; Compute elapsed ms = (ts_end - ts_start) in ms
    mov rax,[ts_end+0]
    sub rax,[ts_start+0]
    imul rax,rax,1000
    mov rcx,[ts_end+8]
    sub rcx,[ts_start+8]
    mov rdx,rcx
    cqo
    mov r8,1000000
    xchg rax,rcx
    cqo
    idiv r8
    add rax,rcx                 ; elapsed_ms
    test rax,rax
    jnz .ms_ok
    mov eax,1
.ms_ok:
    mov r13,rax                 ; r13 = elapsed_ms

    lea rdi,[m_stats_tok]
    call kfd_print_str
    mov rdi,r12
    call print_u64

    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,r13
    call print_u64

    ; tok/s * 100 = decoded * 100000 / elapsed_ms
    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100000
    xor edx,edx
    div r13
    mov rdi,rax
    call print_u64
    lea rdi,[m_stats_mtp]
    call kfd_print_str
    mov rdi,[mtp_steps]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100
    mov rcx,[mtp_steps]
    test rcx,rcx
    jz .no_div
    xor edx,edx
    div rcx
.no_div:
    mov rdi,rax
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str

    cmp byte [g_serve],0
    jne serve_finish_request

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_init:
    mov rdi,0xE100
    jmp fatal
.e_alloc:
    mov rdi,0xE101
    jmp fatal

; ============================================================================
; Serve mode: resident request loop (docs/SERVE_DESIGN.md)
;   protocol on fd 3 (requests in) / fd 4 (responses out), frames = u32 type, u32 len, payload
;   in : 1 REQUEST {flags, max_new, K, n, ids[n]}   2 ACCEPT {n, toks[n]}   3 CANCEL   4 SHUTDOWN
;   out: 10 READY {ver, vocab, max_k, max_ctx}  11 CANDS {npos, K, ndrafts, drafts[], npos*K*(id,f32)}
;        12 TOKEN {tok}   13 DONE {reason(0 stop,1 length,2 cancel), n, ms, steps}   14 ERROR {code}
; ============================================================================
%define FR_REQUEST   1
%define FR_ACCEPT    2
%define FR_CANCEL    3
%define FR_SHUTDOWN  4
%define FR_READY     10
%define FR_CANDS     11
%define FR_TOKEN     12
%define FR_DONE      13
%define FR_ERROR     14
%define SYS_poll     7
%define SRV_MAX_K    64

; io_write_all(edi = fd, rsi = buf, rdx = len) -> eax = 0 ok / -1
io_write_all:
    push rbx
    mov ebx,edi
.lp:
    test rdx,rdx
    jz .ok
    mov edi,ebx
    mov eax,SYS_write
    syscall
    test rax,rax
    jle .fail
    add rsi,rax
    sub rdx,rax
    jmp .lp
.ok:
    xor eax,eax
    pop rbx
    ret
.fail:
    mov eax,-1
    pop rbx
    ret

; io_read_all(edi = fd, rsi = buf, rdx = len) -> eax = 0 ok / -1 (EOF or error)
io_read_all:
    push rbx
    mov ebx,edi
.lp:
    test rdx,rdx
    jz .ok
    mov edi,ebx
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .fail
    add rsi,rax
    sub rdx,rax
    jmp .lp
.ok:
    xor eax,eax
    pop rbx
    ret
.fail:
    mov eax,-1
    pop rbx
    ret

; send_frame(edi = type, rsi = payload, edx = len)
send_frame:
    push r12
    push r13
    mov [g_frame_hdr],edi
    mov [g_frame_hdr+4],edx
    mov r12,rsi
    mov r13d,edx
    mov edi,[g_proto_out]
    lea rsi,[g_frame_hdr]
    mov edx,8
    call io_write_all
    test eax,eax
    jnz .out
    test r13d,r13d
    jz .out
    mov edi,[g_proto_out]
    mov rsi,r12
    mov edx,r13d
    call io_write_all
.out:
    pop r13
    pop r12
    ret

; recv_frame(rsi = buf, edx = maxlen) -> eax = type, or -1 on EOF / error / oversize; [g_frame_len] = len
recv_frame:
    push r12
    push r13
    mov r12,rsi
    mov r13d,edx
    mov edi,[g_proto_in]
    lea rsi,[g_frame_hdr]
    mov edx,8
    call io_read_all
    test eax,eax
    jnz .bad
    mov eax,[g_frame_hdr+4]
    mov [g_frame_len],eax
    cmp eax,r13d
    ja .bad
    test eax,eax
    jz .ok
    mov edi,[g_proto_in]
    mov rsi,r12
    mov edx,eax
    call io_read_all
    test eax,eax
    jnz .bad
.ok:
    mov eax,[g_frame_hdr]
    pop r13
    pop r12
    ret
.bad:
    mov eax,-1
    pop r13
    pop r12
    ret

; emit_token(edi = tok): stdout text in normal mode, TOKEN frame in serve mode. Preserves rbx, r8, r12-r15.
emit_token:
    cmp byte [g_serve],0
    jne .serve
    jmp tok_print
.serve:
    cmp byte [g_sample],0
    jne .quiet                  ; sampled requests: the frontend already knows every token
    mov [g_tok_out],edi
    lea rsi,[g_tok_out]
    mov edi,FR_TOKEN
    mov edx,4
    jmp send_frame
.quiet:
    ret

; serve_poll_cancel -> eax = 1 if the client sent CANCEL / SHUTDOWN or closed the pipe
serve_poll_cancel:
    mov eax,[g_proto_in]
    mov [g_pollfd],eax
    mov dword [g_pollfd+4],1    ; events = POLLIN, revents = 0
    lea rdi,[g_pollfd]
    mov esi,1
    xor edx,edx
    mov eax,SYS_poll
    syscall
    test eax,eax
    jle .no
    lea rsi,[g_req_buf]
    mov edx,64
    call recv_frame
    cmp eax,FR_CANCEL
    je .yes
    cmp eax,FR_SHUTDOWN
    je .shut
    cmp eax,-1
    je .shut
.no:
    xor eax,eax
    ret
.shut:
    mov byte [g_shutdown],1
.yes:
    mov byte [g_cancel],1
    mov eax,1
    ret

; enq_topk_rows(edi = nrows): enqueue k_topk_s1 / k_topk_s2 for logits rows 0..nrows-1
; (rows at ACT_LOGITS + row*Q4_N_VOCAB*4); results land in the arena at KSLOT_HOST_TOPK + row*0x400.
enq_topk_rows:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov rbx,[g_state]
    xor r13d,r13d
.s1:
    ALLOC_KA r9
    mov rdx,r13
    shl rdx,18                  ; row * 0x40000 (stage-1 scratch per row)
    lea rax,[rbx+rdx]
    lea rcx,[rax+ACT_TOPK_VAL]
    mov [r9+0x00],rcx
    lea rcx,[rax+ACT_TOPK_IDX]
    mov [r9+0x08],rcx
    imul rdx,r13,(Q4_N_VOCAB * 4)
    lea rcx,[rbx+rdx+ACT_LOGITS]
    mov [r9+0x10],rcx
    mov dword [r9+0x18],Q4_N_VOCAB
    mov eax,[g_topk_k]
    mov [r9+0x1C],eax
    test r13d,r13d
    jnz .s1_nb
    ENQ KSLOT_TOPK_S1, (256*256), 256, 2048, 1
    jmp .s1_next
.s1_nb:
    ENQ KSLOT_TOPK_S1, (256*256), 256, 2048, 0
.s1_next:
    inc r13d
    cmp r13d,r12d
    jb .s1
    xor r13d,r13d
.s2:
    ALLOC_KA r9
    mov rdx,r13
    shl rdx,10                  ; row * 0x400 (host result slot)
    mov rax,[g_arena]
    lea rax,[rax+rdx+KSLOT_HOST_TOPK]
    mov [r9+0x00],rax
    add rax,0x100
    mov [r9+0x08],rax
    mov rdx,r13
    shl rdx,18
    lea rax,[rbx+rdx]
    lea rcx,[rax+ACT_TOPK_VAL]
    mov [r9+0x10],rcx
    lea rcx,[rax+ACT_TOPK_IDX]
    mov [r9+0x18],rcx
    mov eax,[g_topk_k]
    mov [r9+0x20],eax
    mov dword [r9+0x24],0
    test r13d,r13d
    jnz .s2_nb
    ENQ KSLOT_TOPK_S2, 256, 256, 2048, 1
    jmp .s2_next
.s2_nb:
    ENQ KSLOT_TOPK_S2, 256, 256, 2048, 0
.s2_next:
    inc r13d
    cmp r13d,r12d
    jb .s2
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; send_cands(edi = npos, esi = ndrafts): CANDS frame from the arena top-K rows; drafts = batch_toks[1..ndrafts]
send_cands:
    push rbx
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    mov ebx,[g_topk_k]
    lea rdi,[g_out_buf]
    mov [rdi],r12d
    mov [rdi+4],ebx
    mov [rdi+8],r13d
    add rdi,12
    xor ecx,ecx
.dr:
    cmp ecx,r13d
    jae .dr_done
    mov eax,[batch_toks+4+rcx*4]
    stosd
    inc ecx
    jmp .dr
.dr_done:
    mov r8,[g_arena]
    add r8,KSLOT_HOST_TOPK
    xor r9d,r9d
.pp:
    cmp r9d,r12d
    jae .pp_done
    mov rax,r9
    shl rax,10
    lea rsi,[r8+rax]
    xor ecx,ecx
.rr:
    cmp ecx,ebx
    jae .rr_done
    mov eax,[rsi+0x100+rcx*4]
    stosd
    mov eax,[rsi+rcx*4]
    stosd
    inc ecx
    jmp .rr
.rr_done:
    inc r9d
    jmp .pp
.pp_done:
    lea rsi,[g_out_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov edi,FR_CANDS
    call send_frame
    pop r13
    pop r12
    pop rbx
    ret

; recv_accept -> eax = n tokens (tokens at g_req_buf+4), 0 on cancel / error
recv_accept:
    lea rsi,[g_req_buf]
    mov edx,64
    call recv_frame
    cmp eax,FR_ACCEPT
    jne .bad
    mov eax,[g_req_buf]
    cmp eax,B_VERIFY
    ja .bad
    ret
.bad:
    cmp eax,FR_CANCEL
    je .cancel
    mov byte [g_shutdown],1
.cancel:
    mov byte [g_cancel],1
    xor eax,eax
    ret

; serve_sample_first -> eax = token sampled by the frontend from the prefill logits, -1 on cancel
serve_sample_first:
    mov edi,1
    xor esi,esi
    call send_cands
    call recv_accept
    cmp eax,1
    jne .cancel
    mov eax,[g_req_buf+4]
    ret
.cancel:
    mov eax,-1
    ret

; serve_sample_verify -> eax = 0 ok / -1 cancel; fills KSLOT_HOST_ARGMAX[0..B_VERIFY-1] with the
; frontend's emitted tokens (padding 0xFFFFFFFF) so the greedy accept logic yields k = n-1.
serve_sample_verify:
    mov edi,B_VERIFY
    mov esi,MTP_K
    call send_cands
    call recv_accept
    test eax,eax
    jz .cancel
    mov ecx,eax
    lea r8d,[rcx-1]
    xor esi,esi
.chk:                           ; accepted drafts must equal the drafts we verified
    cmp esi,r8d
    jae .chk_done
    mov eax,[g_req_buf+4+rsi*4]
    cmp eax,[batch_toks+4+rsi*4]
    jne .cancel
    inc esi
    jmp .chk
.chk_done:
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_ARGMAX
    xor esi,esi
.fill:
    cmp esi,B_VERIFY
    jae .done
    mov eax,0xFFFFFFFF
    cmp esi,ecx
    jae .st
    mov eax,[g_req_buf+4+rsi*4]
.st:
    mov [rdx+rsi*4],eax
    inc esi
    jmp .fill
.done:
    xor eax,eax
    ret
.cancel:
    mov byte [g_cancel],1
    mov eax,-1
    ret


; The copy is always waited for: the next kernels update the live state in place (single-token path) and would
; otherwise race with the copy. -DPLASM_SNAP_NOSYNC restores the old unsynchronised behaviour (debugging only).
%ifndef PLASM_SNAP_NOSYNC
%ifndef PLASM_SNAP_SYNC
%define PLASM_SNAP_SYNC 1
%endif
%endif


%ifdef PLASM_PROFILE
; ---------------------------------------------------------------------------
; Prefill profiler (-DPLASM_PROFILE): every dispatch is followed by a sync and timed with CLOCK_MONOTONIC, so the
; numbers are enqueue + GPU execution + sync latency per kernel (a few tens of microseconds of fixed cost each).
; The engine log gets one PROFBEGIN ... PROFEND block per request; serve/plasm_serve/profreport.py turns it into a table.
; ---------------------------------------------------------------------------

; prof_now(rsi = timespec*) : clock_gettime(CLOCK_MONOTONIC, rsi)
prof_now:
    mov edi,CLOCK_MONOTONIC
    mov eax,SYS_clock_gettime
    syscall
    ret

prof_begin:                     ; start of the prefill window: clear the tables, stamp the wall clock
    PROF_SAVE
    lea rdi,[g_prof_ns]
    xor eax,eax
    mov ecx,1024*2
    rep stosq
    mov qword [g_prof_phase],0
    lea rsi,[g_prof_w0]
    call prof_now
%ifdef PLASM_STAGE_PROF
    mov rax,[g_prof_w0]
    mov [g_stg_t0],rax
    mov rax,[g_prof_w0+8]
    mov [g_stg_t0+8],rax
    mov qword [g_stg_cur],7
%endif
    mov qword [g_prof_on],1
    PROF_LOAD
    ret

prof_enqueue:                   ; drop-in for kfd_enqueue (same arguments and register contract)
%ifdef PLASM_STAGE_PROF
    jmp kfd_enqueue             ; stage timer: dispatches run unsynced, only the stage boundaries (STG) sync and time
%endif
    cmp qword [g_prof_on],0
    je kfd_enqueue
    PROF_SAVE
    mov rax,rdi
    sub rax,[g_code_vram]
    shr rax,10
    cmp rax,511
    jbe .ok
    mov eax,511
.ok:
    mov rcx,[g_prof_phase]
    imul rcx,rcx,512
    add rax,rcx
    mov [g_prof_idx],rax
    lea rsi,[g_prof_t0]
    call prof_now
    PROF_LOAD
    call kfd_enqueue
    PROF_SAVE
    call kfd_sync
    lea rsi,[g_prof_t1]
    call prof_now
    mov rax,[g_prof_t1]
    sub rax,[g_prof_t0]
    imul rax,rax,1000000000
    add rax,[g_prof_t1+8]
    sub rax,[g_prof_t0+8]
    mov rcx,[g_prof_idx]
    lea rdx,[g_prof_ns]
    add [rdx+rcx*8],rax
    lea rdx,[g_prof_cnt]
    inc qword [rdx+rcx*8]
    PROF_LOAD
    ret

%ifdef PLASM_STAGE_PROF
stg_mark:                       ; edi = the stage that starts now: sync, charge the time since the last stamp to the stage that was running
    cmp qword [g_prof_on],0
    je .ret
    push rdi
    call kfd_sync
    pop r8
    lea rsi,[g_stg_t1]
    call prof_now
    mov rax,[g_stg_t1]
    sub rax,[g_stg_t0]
    imul rax,rax,1000000000
    add rax,[g_stg_t1+8]
    sub rax,[g_stg_t0+8]
    mov rcx,[g_stg_cur]
    lea rdx,[stg_tab]
    movzx ecx,word [rdx+rcx*2]
    lea rdx,[g_prof_ns]
    add [rdx+rcx*8],rax
    lea rdx,[g_prof_cnt]
    inc qword [rdx+rcx*8]
    mov rax,[g_stg_t1]
    mov [g_stg_t0],rax
    mov rax,[g_stg_t1+8]
    mov [g_stg_t0+8],rax
    mov [g_stg_cur],r8
.ret:
    ret
%endif

prof_dump:                      ; end of a profiled window: edi = token count, rsi = header line; print the table
    PROF_SAVE
    mov [g_prof_tok],rdi
    mov [g_prof_hdr],rsi
    push rbx
    push r12
    mov qword [g_prof_on],0
    lea rsi,[g_prof_t1]
    call prof_now
    mov rax,[g_prof_t1]
    sub rax,[g_prof_w0]
    imul rax,rax,1000000000
    add rax,[g_prof_t1+8]
    sub rax,[g_prof_w0+8]
    mov r12,rax                 ; wall ns
    mov rdi,[g_prof_hdr]
    call kfd_print_str
    xor ebx,ebx
.lp:
    lea rax,[g_prof_cnt]
    cmp qword [rax+rbx*8],0
    je .nx
    lea rdi,[m_prof_s]
    call kfd_print_str
    mov rdi,rbx
    cmp rdi,512
    jb .ph0
    sub rdi,512
.ph0:
    shl rdi,10
    call kfd_print_hex64
    lea rdi,[m_prof_ph]
    call kfd_print_str
    xor edi,edi
    cmp rbx,512
    setae dil
    call kfd_print_hex64
    lea rdi,[m_prof_n]
    call kfd_print_str
    lea rax,[g_prof_cnt]
    mov rdi,[rax+rbx*8]
    call kfd_print_hex64
    lea rdi,[m_prof_t]
    call kfd_print_str
    lea rax,[g_prof_ns]
    mov rdi,[rax+rbx*8]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
.nx:
    inc ebx
    cmp ebx,1024
    jb .lp
    lea rdi,[m_prof_w]
    call kfd_print_str
    mov rdi,r12
    call kfd_print_hex64
    lea rdi,[m_prof_k]
    call kfd_print_str
    mov rdi,[g_prof_tok]
    call kfd_print_hex64
    lea rdi,[m_prof_st]
    call kfd_print_str
    mov rdi,[mtp_steps]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_prof_e]
    call kfd_print_str
    pop r12
    pop rbx
    PROF_LOAD
    ret
%endif

; ---------------------------------------------------------------------------
; Prefix cache (serve mode)
; ---------------------------------------------------------------------------
; snap_copy(rdi = dst, rsi = src): copy one 64 MiB state slot on the GPU queue
; -DPLASM_SNAP_VERIFY additionally compares dst with src on the CPU
; and prints SNAPCOPY OK / SNAPCOPY MISMATCH to the engine log.
snap_copy:
%ifdef PLASM_SNAP_SYNC
    push rdi
    push rsi
%endif
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov dword [r9+0x10],(ST_SLOT_STRIDE/4)
    ENQ KSLOT_COPY_F32, (ST_SLOT_STRIDE/16), 256, 0, 1
%ifdef PLASM_SNAP_SYNC
    call kfd_sync
    pop rsi                     ; src
    pop rdi                     ; dst
%ifdef PLASM_SNAP_VERIFY
    mov ecx,(ST_SLOT_STRIDE/8)
    repe cmpsq
    lea rdi,[m_snap_ok]
    je .say
    lea rdi,[m_snap_bad]
.say:
    call kfd_print_str
%endif
%endif
    ret

; snap_next_pos -> eax = smallest requested snapshot position > r14d and < r13d, else 0x7fffffff
snap_next_pos:
    mov eax,0x7fffffff
    mov ecx,[g_snap_nreq]
    lea rsi,[g_snap_req]
.lp:
    test ecx,ecx
    jz .done
    mov edx,[rsi]
    add rsi,4
    dec ecx
    cmp edx,r14d
    jbe .lp
    cmp edx,r13d
    jae .lp
    cmp edx,eax
    jae .lp
    mov eax,edx
    jmp .lp
.done:
    ret

; snap_check: r14d = position just completed; saves a snapshot if the frontend asked for one here
snap_check:
    mov ecx,[g_snap_nreq]
    test ecx,ecx
    jz .no
    cmp r14d,[g_cached]
    jbe .no                     ; the restored snapshot already covers it
    cmp r14d,r13d
    jae .no
    lea rsi,[g_snap_req]
.lp:
    cmp [rsi],r14d
    je snap_save
    add rsi,4
    dec ecx
    jnz .lp
.no:
    ret

; snap_save: snapshot the live recurrent state after r14d tokens (tokens [0, r14d] are in tok_hist)
snap_save:
    push rbx
    push r12
    ; already stored? (same length and tokens) -> just refresh its age
    xor ebx,ebx
.dup:
    cmp [g_snap_len+rbx*4],r14d
    jne .dnext
    mov rax,rbx
    imul rax,SNAP_TOKSTRIDE
    lea rsi,[g_snap_toks+rax]
    lea rdi,[tok_hist]
    lea ecx,[r14d+1]
    repe cmpsd
    jne .dnext
    inc dword [g_snap_clock]
    mov eax,[g_snap_clock]
    mov [g_snap_age+rbx*4],eax
    jmp .out
.dnext:
    inc ebx
    cmp ebx,SNAP_N
    jb .dup
    ; victim: an empty slot, else the oldest
    xor ebx,ebx                 ; best index
    mov r12d,-1                 ; best key (empty -> 0, else age)
    xor ecx,ecx
.pick:
    mov eax,[g_snap_len+rcx*4]
    test eax,eax
    jnz .used
    mov ebx,ecx
    jmp .picked
.used:
    mov eax,[g_snap_age+rcx*4]
    cmp eax,r12d
    jae .pnext
    mov r12d,eax
    mov ebx,ecx
.pnext:
    inc ecx
    cmp ecx,SNAP_N
    jb .pick
.picked:
    mov dword [g_snap_len+rbx*4],0 ; invalid while being rewritten
    mov rdi,rbx
    shl rdi,26                  ; * 64 MiB
    add rdi,[g_snap_base]
    mov rsi,[g_gdn_cur]
    call snap_copy
    mov rax,rbx
    imul rax,SNAP_TOKSTRIDE
    lea rdi,[g_snap_toks+rax]
    lea rsi,[tok_hist]
    lea ecx,[r14d+1]
    rep movsd
    inc dword [g_snap_clock]
    mov eax,[g_snap_clock]
    mov [g_snap_age+rbx*4],eax
    mov [g_snap_len+rbx*4],r14d
.out:
    pop r12
    pop rbx
    ret

; serve_prefix_lookup: r13d = n prompt tokens (tokens already in tok_hist).  Restores the longest matching snapshot
; into state slot 0 (or resets the state when there is none), drops snapshots whose KV rows are about to be
; overwritten, and sets [g_cached] = tokens already processed.
serve_prefix_lookup:
    push rbx
    push r12
    push r15
    xor r12d,r12d               ; best L
    mov r15d,-1                 ; best slot
    xor ebx,ebx
.sl:
    mov eax,[g_snap_len+rbx*4]
    test eax,eax
    jz .snext
    cmp eax,r13d
    jae .snext                  ; the last prompt token must still be processed
    cmp eax,r12d
    jbe .snext
    mov rdx,rbx
    imul rdx,SNAP_TOKSTRIDE
    lea rsi,[g_snap_toks+rdx]
    lea rdi,[tok_hist]
    lea ecx,[rax+1]
    repe cmpsd
    jne .snext
    mov r12d,[g_snap_len+rbx*4]
    mov r15d,ebx
.snext:
    inc ebx
    cmp ebx,SNAP_N
    jb .sl
    ; snapshots longer than the restored prefix lose KV rows to this request
    xor ebx,ebx
.inv:
    cmp [g_snap_len+rbx*4],r12d
    jbe .inext
    mov dword [g_snap_len+rbx*4],0
.inext:
    inc ebx
    cmp ebx,SNAP_N
    jb .inv
    mov [g_cached],r12d
    test r15d,r15d
    js .miss
    inc dword [g_snap_clock]
    mov eax,[g_snap_clock]
    mov [g_snap_age+r15*4],eax
    mov rsi,r15
    shl rsi,26
    add rsi,[g_snap_base]
    mov rdi,[g_state]           ; state slot 0
    call snap_copy
    mov rax,[g_state]
    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx
    mov qword [mtp_steps],0
    jmp .ret
.miss:
    call serve_reset_state
.ret:
    pop r15
    pop r12
    pop rbx
    ret

; serve_reset_state: same state initialisation as at engine start
serve_reset_state:
    mov rax,[g_state]
    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx
    mov qword [mtp_steps],0
    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8
    rep stosq
    ret

serve_start:
    mov rdi,(SNAP_N * ST_SLOT_STRIDE)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz _start.e_alloc
    mov [g_snap_base],rax
    mov dword [g_proto_in],3
    mov dword [g_proto_out],4
    mov dword [g_out_buf],1
    mov dword [g_out_buf+4],Q4_N_VOCAB
    mov dword [g_out_buf+8],SRV_MAX_K
    mov dword [g_out_buf+12],Q4_MAX_SEQ
    mov dword [g_out_buf+16],1  ; features: bit 0 = prefix cache (request flag REQ_F_SNAP)
    lea rsi,[g_out_buf]
    mov edi,FR_READY
    mov edx,20
    call send_frame

serve_wait:
    lea rsi,[g_req_buf]
    mov edx,(REQ_HDR + REQ_EXT_MAX + Q4_MAX_SEQ*4)
    call recv_frame
    cmp eax,FR_REQUEST
    je serve_request
    cmp eax,FR_CANCEL
    je serve_wait               ; stale cancel while idle
    jmp serve_exit

serve_request:
    mov eax,[g_frame_len]
    cmp eax,REQ_HDR
    jb serve_bad_request
    mov r13d,[g_req_buf+12]     ; n prompt tokens
    test r13d,r13d
    jz serve_bad_request
    xor r10d,r10d               ; bytes of extended header
    mov dword [g_snap_nreq],0
    test byte [g_req_buf],REQ_F_SNAP
    jz .no_ext
    cmp dword [g_frame_len],(REQ_HDR + 4)
    jb serve_bad_request
    mov ecx,[g_req_buf+REQ_HDR] ; number of snapshot positions
    cmp ecx,8
    ja serve_bad_request
    mov [g_snap_nreq],ecx
    lea r10d,[4 + rcx*4]
    lea rsi,[g_req_buf+REQ_HDR+4]
    lea rdi,[g_snap_req]
    rep movsd
.no_ext:
    lea eax,[REQ_HDR + r13*4]
    add eax,r10d
    cmp eax,[g_frame_len]
    jne serve_bad_request
    mov ecx,[g_req_buf+4]       ; max_new
    test ecx,ecx
    jz serve_bad_request
    lea eax,[r13 + rcx + 8]
    cmp eax,Q4_MAX_SEQ
    ja serve_bad_request
    mov [g_max_new],ecx
    mov eax,[g_req_buf+8]       ; K
    test eax,eax
    jnz .k_lo
    mov eax,1
.k_lo:
    cmp eax,SRV_MAX_K
    jbe .k_ok
    mov eax,SRV_MAX_K
.k_ok:
    mov [g_topk_k],eax
    mov eax,[g_req_buf]
    and eax,1
    mov [g_sample],al
    lea rsi,[g_req_buf+REQ_HDR]
    add rsi,r10
    lea rdi,[tok_hist]
    mov ecx,r13d
    rep movsd
    call serve_prefix_lookup    ; restores a matching snapshot or resets the state; sets [g_cached]
    mov byte [g_cancel],0
    jmp _start.have_prompt      ; r13 = n_prompt

serve_bad_request:
    mov dword [g_out_buf],1
    lea rsi,[g_out_buf]
    mov edi,FR_ERROR
    mov edx,4
    call send_frame
    jmp serve_wait

; reached from _start.dec_done in serve mode: r12 = decoded tokens, r13 = elapsed ms
serve_finish_request:
    xor eax,eax
    cmp byte [g_cancel],0
    je .chk
    mov eax,2
    jmp .have
.chk:
    cmp r12d,[g_max_new]
    jb .have
    mov eax,1
.have:
    lea rdi,[g_out_buf]
    mov [rdi],eax
    mov [rdi+4],r12d
    mov [rdi+8],r13d
    mov rax,[mtp_steps]
    mov [rdi+12],eax
    mov eax,[g_cached]
    mov [rdi+16],eax            ; prompt tokens served from the prefix cache
    lea rsi,[g_out_buf]
    mov edi,FR_DONE
    mov edx,20
    call send_frame
    cmp byte [g_shutdown],0
    jne serve_exit
    jmp serve_wait

serve_exit:
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
