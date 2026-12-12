; ============================================================================
; qwen4/kernels/k_conv4_silu_b4.asm - RDNA3.5 (gfx1151) 4-Token Batched Conv4+SiLU
; Replaces 4x copy + 4x conv4_silu (8 serial barriers) with 1 SINGLE dispatch!
;
; Kernarg (64B):
;   +0x00: u64 out_base   (stride 0x8000 = 32768B per token)
;   +0x08: u64 qkv_base   (stride 0xC000 = 49152B per token)
;   +0x10: u64 state_in   (float[3, 8192], stride 0x8000)
;   +0x18: u64 w_f32      (float[8192, 4])
;   +0x20: u64 st_out[0]  (post-t0 conv checkpoint)
;   +0x28: u64 st_out[1]  (post-t1 conv checkpoint)
;   +0x30: u64 st_out[2]  (post-t2 conv checkpoint)
;   +0x38: u64 st_out[3]  (post-t3 conv checkpoint)
; Launch: block_x = 256, grid_x = 8192 (32 workgroups of 256)
; -DGROUPED (k_conv4_silu_pf, layer-major prefill): grid_x = G * 8192, workgroup = group * 32 + wg.  Group g's out / qkv are offset by g * kernarg[+0x70];
;   its 3 history inputs are the previous group's tokens 1..3 (group 0: state_in); only the LAST group (kernarg[+0x74]) stores one checkpoint, st_out[3].
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

%ifdef GROUPED
RDNA4_KERNEL_DESC 256, 128, 0, 24, 0, 0x80
times (256 - 64) db 0

%macro CONV4_SILU_STEP_NS 5         ; a, b, c, d, out_off  (no checkpoint stores)
    R4_V_MUL_F32_E32     16, R_VSRC(4), %1
    R4_V_FMAC_F32_E32    16, R_VSRC(5), %2
    R4_V_FMAC_F32_E32    16, R_VSRC(6), %3
    R4_V_FMAC_F32_E32    16, R_VSRC(7), %4
    R4_V_MUL_F32_LIT     17, 0xBFB8AA3B, 16
    R4_V_EXP_F32_E32     17, R_VSRC(17)
    R4_V_ADD_F32_E32     17, R_F1, 17
    R4_V_RCP_F32_E32     17, R_VSRC(17)
    R4_V_MUL_F32_E32     16, R_VSRC(16), 17
    R4_GLOBAL_STORE_B32  2, 16, 4, (%5)
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=qkv, s[8:9]=state_in, s[10:11]=w
    R4_S_LOAD_B64        22, 0, 0x38                ; s[22:23]=st_out[3]
    R4_S_LOAD_B64        24, 0, 0x70                ; s24 = group stride, s25 = last group index
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        26, 2, R_IMM(5)            ; s26 = group
    R4_S_AND_B32         2, 2, R_IMM(31)
    R4_S_MUL_I32         27, 26, 24                 ; group * stride
    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; ch = 0..8191
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = ch * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = ch * 16

    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .first_group
    R4_S_SUB_CO_U32      28, 27, 24                 ; (group-1) * stride
    R4_S_ADD_CO_U32      12, 6, 28                  ; s[12:13] = previous group's qkv
    R4_S_ADD_CO_CI_U32   13, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 27                   ; this group's qkv / out
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 27
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B128  4, 3, 10, 0                ; v[4:7] = w[0..3]
    R4_GLOBAL_LOAD_B32   8, 2, 12, 0xC000           ; history = previous group's tokens 1..3
    R4_GLOBAL_LOAD_B32   9, 2, 12, 0x18000
    R4_GLOBAL_LOAD_B32   10, 2, 12, 0x24000
    R4_S_BRANCH          .loads_done
.first_group:
    R4_GLOBAL_LOAD_B128  4, 3, 10, 0
    R4_GLOBAL_LOAD_B32   8, 2, 8, 0
    R4_GLOBAL_LOAD_B32   9, 2, 8, 0x8000
    R4_GLOBAL_LOAD_B32   10, 2, 8, 0x10000
.loads_done:
    R4_GLOBAL_LOAD_B32   11, 2, 6, 0
    R4_GLOBAL_LOAD_B32   12, 2, 6, 0xC000
    R4_GLOBAL_LOAD_B32   13, 2, 6, 0x18000
    R4_GLOBAL_LOAD_B32   14, 2, 6, 0x24000
    R4_S_WAIT_LOADCNT    0

    CONV4_SILU_STEP_NS   8,  9,  10, 11, 0x00000
    CONV4_SILU_STEP_NS   9,  10, 11, 12, 0x08000
    CONV4_SILU_STEP_NS   10, 11, 12, 13, 0x10000
    CONV4_SILU_STEP_NS   11, 12, 13, 14, 0x18000
    R4_S_CMP_EQ_U32      26, 25
    R4_S_CBRANCH_SCC0    .done
    R4_GLOBAL_STORE_B32  2, 12, 22, 0
    R4_GLOBAL_STORE_B32  2, 13, 22, 0x8000
    R4_GLOBAL_STORE_B32  2, 14, 22, 0x10000
.done:
    R4_S_ENDPGM
%else
RDNA4_KERNEL_DESC 256, 64, 0, 24, 0, 0x80
times (256 - 64) db 0

%macro CONV4_SILU_STEP 6            ; a, b, c, d, out_off, st_sbase
    R4_GLOBAL_STORE_B32  2, %2, %6, 0
    R4_GLOBAL_STORE_B32  2, %3, %6, 0x8000
    R4_GLOBAL_STORE_B32  2, %4, %6, 0x10000
    R4_V_MUL_F32_E32     16, R_VSRC(4), %1
    R4_V_FMAC_F32_E32    16, R_VSRC(5), %2
    R4_V_FMAC_F32_E32    16, R_VSRC(6), %3
    R4_V_FMAC_F32_E32    16, R_VSRC(7), %4
    R4_V_MUL_F32_LIT     17, 0xBFB8AA3B, 16
    R4_V_EXP_F32_E32     17, R_VSRC(17)
    R4_V_ADD_F32_E32     17, R_F1, 17
    R4_V_RCP_F32_E32     17, R_VSRC(17)
    R4_V_MUL_F32_E32     16, R_VSRC(16), 17
    R4_GLOBAL_STORE_B32  2, 16, 4, (%5)
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=qkv, s[8:9]=st_in, s[10:11]=w
    R4_S_LOAD_B256       16, 0, 32                  ; s[16:17]=st0, s[18:19]=st1, s[20:21]=st2, s[22:23]=st3
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 12, 0                   ; ch = 0..8191
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = ch * 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; v3 = ch * 16

    ; Load w[0..3] (B128), state_in[0..2], and qkv[0..3] all together!
    R4_GLOBAL_LOAD_B128  4, 3, 10, 0                ; v[4:7] = w[0..3]
    R4_GLOBAL_LOAD_B32   8, 2, 8, 0                 ; v8  = s0
    R4_GLOBAL_LOAD_B32   9, 2, 8, 0x8000            ; v9  = s1
    R4_GLOBAL_LOAD_B32   10, 2, 8, 0x10000          ; v10 = s2
    R4_GLOBAL_LOAD_B32   11, 2, 6, 0                ; v11 = q0
    R4_GLOBAL_LOAD_B32   12, 2, 6, 0xC000           ; v12 = q1
    R4_GLOBAL_LOAD_B32   13, 2, 6, 0x18000          ; v13 = q2
    R4_GLOBAL_LOAD_B32   14, 2, 6, 0x24000          ; v14 = q3
    R4_S_WAIT_LOADCNT    0

    CONV4_SILU_STEP      8,  9,  10, 11, 0x00000, 16
    CONV4_SILU_STEP      9,  10, 11, 12, 0x08000, 18
    CONV4_SILU_STEP      10, 11, 12, 13, 0x10000, 20
    CONV4_SILU_STEP      11, 12, 13, 14, 0x18000, 22
    R4_S_ENDPGM
%endif
