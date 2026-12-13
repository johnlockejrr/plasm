; ============================================================================
; qwen4/kernels/k_swiglu.asm - RDNA3.5 (gfx1151) SwiGLU + Optional Fused Q8_1
; Kernarg (40B): { u64 out_f32, u64 gate, u64 up, u32 N, u32 pad, u64 out_q8 }
;   If out_q8 == 0: stores FP32 to out_f32.
;   If out_q8 != 0: quantizes directly to Q8_1 at out_q8 (skips FP32 store).
; Launch: block_x = 256, grid_x = ceil(N/256)*256
; -DGROUPED (k_swiglu_g, layer-major prefill, N = 2048 = 8 workgroups per group): grid_x = G * 8 * 256, workgroup = group * 8 + local;
;   out / gate / up (and out_q8 unless null) are offset by group * kernarg[+0x70]
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N
    R4_S_LOAD_B64        16, 0, 32                  ; s[16:17]=out_q8
%ifdef GROUPED
    R4_S_LOAD_B32        28, 0, 0x70                ; group stride (bytes)
%endif
    R4_S_WAIT_KMCNT      0
%ifdef GROUPED
    R4_S_LSHR_B32        26, 2, R_IMM(3)            ; group
    R4_S_AND_B32         2, 2, R_IMM(7)             ; workgroup within the group
    R4_S_MUL_I32         26, 26, 28
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_OR_B32          18, 16, 17                 ; a null out_q8 stays null
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_q8_off
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
.no_q8_off:
%endif

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; v1 = gid
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_ADD_F32_E32     5, R_F1, 5
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 5
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4

    R4_S_OR_B32          18, 16, 17
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .do_q8
    R4_GLOBAL_STORE_B32  2, 3, 4, 0
    R4_S_ENDPGM

.do_q8:
    WAVE32_QUANT_Q8_1    3, 1, 16, 6, 20
.done:
    R4_S_ENDPGM
