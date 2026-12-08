; ============================================================================
; qwen4-exl3/kernels/k_head_verify_exl3_k8_b8.asm - RDNA4 (gfx1201) Exact
; EXL3 K=8 Candidate-Block Verifier for lm_head (K=2048, N=248320)
;
; Kernarg (48B, matches EXL3_KERNEL_ABI.md Section 5):
;   +0x00: u64 out_argmax_u32 (u32[B])
;   +0x08: u64 cand_rows_u32  (u32[B, n_cand], e.g. from k_head_pick_top4x64)
;   +0x10: u64 lm_trellis     (EXL3 K=8 [2048/16, 248320/16, 128] u16)
;   +0x18: u64 x_h_fp16       (fp16[B, 2048], H_128(x * lm_suh))
;   +0x20: u64 lm_svh_fp16    (fp16[248320])
;   +0x28: u32 n_cand         (e.g. 32 or 256)
;   +0x2C: u32 n_tok          (1..8)
;
; Launch: block_x = 256 (8 Wave32s), grid_x = n_tok * 256, lds_bytes = 4096
;   - 1 WG per token t = tgid_x.
;   - Loops c = 0 .. n_cand - 1: reads row r = cand_rows_u32[t*n_cand + c],
;     evaluates the exact 128-col EXL3 K=8 block nb = r >> 7 across all 8 waves,
;     runs FWHT128 + svh in Wave 0, and updates Wave 0's running (best_val, best_idx)
;     over all 128 exact logits of block nb.
;   - Final 32-lane argmax reduction in Wave 0 -> lane 0 writes out_argmax_u32[t].
; VGPRs: 40 (v0..v39)
; ============================================================================
bits 64
%include "../../../../toolchain/rdna4_gfx12.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 48, 4096, 40, 0, 0x80
times (256 - 64) db 0

; Decode 2 consecutive mul1 codebook weights (K=8 -> ubfe(u, 8, 16))
; Uses: s24 = 0x83DCD12D, v35 = 0x64006400, v36 = 0x1EEE1EEE, v37 = 0xC931C931
; Clobbers: v28, v29
%macro DECODE_PAIR_K8 2
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), %2
    R4_V_BFE_U32         29, R_VSRC(%2), R_IMM(8), R_IMM(16)
    R4_V_MUL_LO_U32      28, R_VSRC(28), 24
    R4_V_MUL_LO_U32      29, R_VSRC(29), 24
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), R_VSRC(35)
    R4_V_SAD_HI_U8       %1, R_VSRC(29), R_IMM(0), R_VSRC(28)
    R4_V_PK_FMA_F16      %1, R_VSRC(%1), R_VSRC(36), R_VSRC(37)
%endmacro

%macro K_RED4_2 2
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
%endmacro

%macro FWHT_DPP_STAGE 2
    R4_V_MOV_B32_DPP     12, 16, %1
    R4_V_MOV_B32_DPP     13, 17, %1
    R4_V_MOV_B32_DPP     14, 18, %1
    R4_V_MOV_B32_DPP     15, 19, %1
    R4_V_AND_B32_E32     20, R_IMM(%2), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20
    R4_V_ADD_F32_E32     22, R_VSRC(16), 12
    R4_V_SUB_F32_E32     23, R_VSRC(12), 16
    R4_V_CNDMASK_B32_E32 16, R_VSRC(22), 23
    R4_V_ADD_F32_E32     22, R_VSRC(17), 13
    R4_V_SUB_F32_E32     23, R_VSRC(13), 17
    R4_V_CNDMASK_B32_E32 17, R_VSRC(22), 23
    R4_V_ADD_F32_E32     22, R_VSRC(18), 14
    R4_V_SUB_F32_E32     23, R_VSRC(14), 18
    R4_V_CNDMASK_B32_E32 18, R_VSRC(22), 23
    R4_V_ADD_F32_E32     22, R_VSRC(19), 15
    R4_V_SUB_F32_E32     23, R_VSRC(15), 19
    R4_V_CNDMASK_B32_E32 19, R_VSRC(22), 23
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token t (0 .. n_tok - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_arg, s[6:7]=cand, s[8:9]=trellis, s[10:11]=x_h
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=svh, s14=n_cand, s15=n_tok
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 15
    R4_S_CBRANCH_SCC0    .exit

    ; Advance cand_rows_u32 += t * n_cand * 4
    R4_S_MUL_I32         17, 2, 14
    R4_S_LSHL_B32        17, 17, R_IMM(2)
    R4_S_ADD_CO_U32      6,  6,  17
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    ; Advance x_h_fp16 += t * 4096 (2048 fp16)
    R4_S_LSHL_B32        17, 2, R_IMM(12)
    R4_S_ADD_CO_U32      10, 10, 17
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    ; Precompute lane offsets
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 1             ; v3 = lane * 8 (trellis b64 & svh b64 off)
    R4_V_ADD_NC_U32_E32  4, R_IMM(31), 1
    R4_V_AND_B32_E32     4, R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = ((lane + 31) & 31) * 4
    R4_V_AND_B32_E32     5, R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5             ; v5 = (lane & 3) * 4 (x_h base off)
    R4_V_XOR_B32_E32     32, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32           ; v32 = (lane ^ 16) * 4 (FWHT m=16)

    ; Constants
    R4_S_MOV_B32_LIT     24, 0x83DCD12D
    R4_S_MOV_B32_LIT     22, 3973120                ; k_stride_bytes = 15520 * 256
    R4_S_MOV_B32_LIT     23, 0x3DB504F3             ; kHadScale = 1/sqrt(128)
    R4_S_MOV_B32_LIT     29, 128                    ; K / 16 = 128 tiles
    R4_V_MOV_B32_LIT     35, 0x64006400
    R4_V_MOV_B32_LIT     36, 0x1EEE1EEE
    R4_V_MOV_B32_LIT     37, 0xC931C931

    ; Running best (val, idx) in v33, v34 (used by Wave 0)
    R4_V_MOV_B32_LIT     33, 0xF1000000             ; best_val = -2^99
    R4_V_MOV_B32_E32     34, R_IMM(0)               ; best_idx = 0

    R4_S_MOV_B32         20, R_IMM(0)               ; s20 = c = 0 .. n_cand - 1

    ; ========================================================================
    ; Loop over candidate rows c = 0 .. n_cand - 1
    ; ========================================================================
.cand_lp:
    ; Load r = cand_rows_u32[c] -> nb = r >> 7
    R4_S_LSHL_B32        17, 20, R_IMM(2)
    R4_S_ADD_CO_U32      18, 6,  17
    R4_S_ADD_CO_CI_U32   19, 7,  R_IMM(0)
    R4_S_LOAD_B32        21, 18, 0                  ; s21 = r
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        21, 21, R_IMM(7)           ; s21 = nb (0..1939)

    ; T_ptr = lm_trellis + nb * 2048 + wave * 256
    R4_S_LSHL_B32        17, 21, R_IMM(11)          ; nb * 2048
    R4_S_LSHL_B32        18, 16, R_IMM(8)           ; wave * 256
    R4_S_ADD_CO_U32      17, 17, 18
    R4_S_ADD_CO_U32      26, 8,  17
    R4_S_ADD_CO_CI_U32   27, 9,  R_IMM(0)           ; s[26:27] = T_ptr

    ; Zero 2 accumulators (col0=v8, col1=v9)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_MOV_B32_E32     31, R_VSRC(5)              ; v31 = x_h byte off

    ; Prefetch kt=0 trellis tile (v38=w1, v39=w2)
    R4_GLOBAL_LOAD_B64   38, 3, 26, 0
    R4_S_MOV_B32         28, R_IMM(0)               ; s28 = kt = 0..127

.kt_lp:
    ; Load x0, x1 from x_h[t] (100% L1 hit!)
    R4_GLOBAL_LOAD_B32   10, 31, 10, 0
    R4_GLOBAL_LOAD_B32   11, 31, 10, 16
    R4_S_WAIT_LOADCNT    0

    R4_DS_BPERMUTE_B32   6, 4, 39                   ; v6 = w0
    R4_S_WAIT_DSCNT      0

    ; Decode K=8 tile -> p[0..3] in v24..v27
    R4_V_ALIGNBIT_B32    7, R_VSRC(6),  R_VSRC(38), R_IMM(8)
    DECODE_PAIR_K8       24, 7
    R4_V_LSHLREV_B32_E32 7, R_IMM(8),   38
    DECODE_PAIR_K8       25, 7
    R4_V_ALIGNBIT_B32    7, R_VSRC(38), R_VSRC(39), R_IMM(8)
    DECODE_PAIR_K8       26, 7
    R4_V_LSHLREV_B32_E32 7, R_IMM(8),   39
    DECODE_PAIR_K8       27, 7

    ; Advance T_ptr & prefetch kt+1
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC0    .no_tpf
    R4_S_ADD_CO_U32      26, 26, 22
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_GLOBAL_LOAD_B64   38, 3, 26, 0
.no_tpf:

    ; Dot against x0 (v10), x1 (v11)
    R4_V_DOT2_F32_F16    8, R_VSRC(24), R_VSRC(10), R_VSRC(8)
    R4_V_DOT2_F32_F16    8, R_VSRC(25), R_VSRC(11), R_VSRC(8)
    R4_V_DOT2_F32_F16    9, R_VSRC(26), R_VSRC(10), R_VSRC(9)
    R4_V_DOT2_F32_F16    9, R_VSRC(27), R_VSRC(11), R_VSRC(9)

    R4_V_ADD_NC_U32_E32  31, R_IMM(32), 31
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .kt_lp

    ; 4-lane DPP reduction -> store 128 cols to LDS[0..511]
    K_RED4_2             8, 9

    R4_V_AND_B32_E32     28, R_IMM(3), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 28
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip

    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 1
    R4_S_LSHL_B32        17, 16, R_IMM(4)
    R4_V_ADD_NC_U32_E32  29, 17, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29
    R4_DS_STORE_B32      29, 8, 0
    R4_DS_STORE_B32      29, 9, 32

.lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave 0 runs FWHT128 + svh and updates (v33=best_val, v34=best_idx)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .cand_next

    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 1            ; lane * 16
    R4_DS_LOAD_B32       16, 29, 0
    R4_DS_LOAD_B32       17, 29, 4
    R4_DS_LOAD_B32       18, 29, 8
    R4_DS_LOAD_B32       19, 29, 12
    R4_S_WAIT_DSCNT      0

    ; Local 4-point butterfly on v16..v19
    R4_V_ADD_F32_E32     12, R_VSRC(16), 17
    R4_V_SUB_F32_E32     13, R_VSRC(16), 17
    R4_V_ADD_F32_E32     14, R_VSRC(18), 19
    R4_V_SUB_F32_E32     15, R_VSRC(18), 19
    R4_V_ADD_F32_E32     16, R_VSRC(12), 14
    R4_V_ADD_F32_E32     17, R_VSRC(13), 15
    R4_V_SUB_F32_E32     18, R_VSRC(12), 14
    R4_V_SUB_F32_E32     19, R_VSRC(13), 15

    FWHT_DPP_STAGE       0x00B1, 1
    FWHT_DPP_STAGE       0x004E, 2
    FWHT_DPP_STAGE       0x0164, 4
    FWHT_DPP_STAGE       0x0168, 8

    R4_DS_BPERMUTE_B32   12, 32, 16
    R4_DS_BPERMUTE_B32   13, 32, 17
    R4_DS_BPERMUTE_B32   14, 32, 18
    R4_DS_BPERMUTE_B32   15, 32, 19
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     20, R_IMM(16), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20
    R4_V_ADD_F32_E32     22, R_VSRC(16), 12
    R4_V_SUB_F32_E32     23, R_VSRC(12), 16
    R4_V_CNDMASK_B32_E32 16, R_VSRC(22), 23
    R4_V_ADD_F32_E32     22, R_VSRC(17), 13
    R4_V_SUB_F32_E32     23, R_VSRC(13), 17
    R4_V_CNDMASK_B32_E32 17, R_VSRC(22), 23
    R4_V_ADD_F32_E32     22, R_VSRC(18), 14
    R4_V_SUB_F32_E32     23, R_VSRC(14), 18
    R4_V_CNDMASK_B32_E32 18, R_VSRC(22), 23
    R4_V_ADD_F32_E32     22, R_VSRC(19), 15
    R4_V_SUB_F32_E32     23, R_VSRC(15), 19
    R4_V_CNDMASK_B32_E32 19, R_VSRC(22), 23

    ; Load lm_svh[nb*128 + 4*lane + 0..3]
    R4_S_LSHL_B32        17, 21, R_IMM(8)           ; nb * 256
    R4_S_ADD_CO_U32      18, 12, 17
    R4_S_ADD_CO_CI_U32   19, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B64   12, 3, 18, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 12
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 13
    R4_V_CVT_F32_F16_E32 12, R_VSRC(12)
    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    R4_V_CVT_F32_F16_E32 13, R_VSRC(13)
    R4_V_CVT_F32_F16_E32 15, R_VSRC(15)

    R4_V_MUL_F32_E32     16, 23, 16
    R4_V_MUL_F32_E32     17, 23, 17
    R4_V_MUL_F32_E32     18, 23, 18
    R4_V_MUL_F32_E32     19, 23, 19
    R4_V_MUL_F32_E32     16, R_VSRC(12), 16
    R4_V_MUL_F32_E32     17, R_VSRC(14), 17
    R4_V_MUL_F32_E32     18, R_VSRC(13), 18
    R4_V_MUL_F32_E32     19, R_VSRC(15), 19

    ; Base col = nb * 128 + 4 * lane -> v20
    R4_S_LSHL_B32        17, 21, R_IMM(7)           ; nb * 128
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 1            ; 4 * lane
    R4_V_ADD_NC_U32_E32  20, 17, 20

    ; Update (v33=best_val, v34=best_idx) across all 4 cols
    R4_V_CMP_GT_F32_E32  R_VSRC(16), 33
    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 16
    R4_V_CNDMASK_B32_E32 34, R_VSRC(34), 20

    R4_V_ADD_NC_U32_E32  20, R_IMM(1), 20
    R4_V_CMP_GT_F32_E32  R_VSRC(17), 33
    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 17
    R4_V_CNDMASK_B32_E32 34, R_VSRC(34), 20

    R4_V_ADD_NC_U32_E32  20, R_IMM(1), 20
    R4_V_CMP_GT_F32_E32  R_VSRC(18), 33
    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 18
    R4_V_CNDMASK_B32_E32 34, R_VSRC(34), 20

    R4_V_ADD_NC_U32_E32  20, R_IMM(1), 20
    R4_V_CMP_GT_F32_E32  R_VSRC(19), 33
    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 19
    R4_V_CNDMASK_B32_E32 34, R_VSRC(34), 20

.cand_next:
    R4_S_BARRIER
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, 14
    R4_S_CBRANCH_SCC1    .cand_lp

    ; ========================================================================
    ; Final 32-lane argmax reduction in Wave 0 -> out_argmax_u32[t]
    ; ========================================================================
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .exit

    ; DPP xor 1, 2, 4, 8
%macro ARGMAX_DPP 1
    R4_V_MOV_B32_DPP     12, 33, %1
    R4_V_MOV_B32_DPP     13, 34, %1
    R4_V_CMP_GT_F32_E32  R_VSRC(12), 33
    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 12
    R4_V_CNDMASK_B32_E32 34, R_VSRC(34), 13
%endmacro
    ARGMAX_DPP           0x00B1
    ARGMAX_DPP           0x004E
    ARGMAX_DPP           0x0164
    ARGMAX_DPP           0x0168

    ; Stage xor 16 via bpermute
    R4_DS_BPERMUTE_B32   12, 32, 33
    R4_DS_BPERMUTE_B32   13, 32, 34
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(12), 33
    R4_V_CNDMASK_B32_E32 33, R_VSRC(33), 12
    R4_V_CNDMASK_B32_E32 34, R_VSRC(34), 13

    ; Lane 0 stores out_argmax_u32[t]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit
    R4_S_LSHL_B32        17, 2, R_IMM(2)            ; t * 4
    R4_V_MOV_B32_E32     20, 17
    R4_GLOBAL_STORE_B32  20, 34, 4, 0

.exit:
    R4_S_ENDPGM
