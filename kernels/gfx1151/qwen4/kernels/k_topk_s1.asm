; ============================================================================
; qwen4/kernels/k_topk_s1.asm - RDNA3.5 (gfx1151) Vocab Top-K Stage 1
; 256 workgroups x 256 threads. Thread t of workgroup w owns the four logits
; w*256 + t + j*65536 (j = 0..3, masked to < V). The workgroup extracts its K
; largest by K rounds of "block argmax, record, mask winner", writing them in
; descending order to out_val[w*K + r] / out_idx[w*K + r].
; The global top-K is contained in the union of the 256 per-workgroup top-Ks.
; Kernarg (32B): { u64 out_val, u64 out_idx, u64 logits, u32 V, u32 K }   K >= 1
; Launch: block_x = 256, grid_x = 256 * 256, lds_bytes = 2048
; Winner ties: the smaller thread slot wins inside a thread, the lower thread id
; wins across threads (strict greater-than on the way up the reduction tree).
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

RDNA4_KERNEL_DESC 256, 32, 2048, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; wg = 0..255
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=V, s11=K
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        12, 2, R_IMM(8)            ; wg * 256
    R4_S_MUL_I32         17, 2, 11                  ; wg * K
    R4_S_LSHL_B32        17, 17, R_IMM(2)           ; byte offset of this workgroup's output list
    R4_S_MOV_B32_LIT     13, 65536                  ; slot stride
    R4_V_MOV_B32_LIT     20, 0xF1000000             ; NEG = -2^99 (masked / invalid)
    R4_V_ADD_NC_U32_E32  14, 12, 0                  ; idx0 = wg*256 + tid

    ; token index of slots 1..3
%assign _j 1
%rep 3
    R4_V_ADD_NC_U32_E32  (14 + _j), 13, (14 + _j - 1)
%assign _j (_j + 1)
%endrep

    ; load the four slots (invalid ones stay NEG)
%assign _j 0
%rep 4
    R4_V_MOV_B32_E32     (10 + _j), R_VSRC(20)
    R4_V_CMP_GT_U32_E32  10, (14 + _j)              ; vcc = V > idx_j
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), (14 + _j)
    R4_GLOBAL_LOAD_B32   (10 + _j), 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 14
%assign _j (_j + 1)
%endrep

    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; v6 = tid * 4 (LDS slot)
    R4_S_MOV_B32         16, R_IMM(0)               ; round r = 0

.round_lp:
    ; thread-local best of its four slots -> v1 (val), v2 (token idx)
    R4_V_MOV_B32_E32     1, R_VSRC(10)
    R4_V_MOV_B32_E32     2, R_VSRC(14)
%assign _j 1
%rep 3
    R4_V_CMP_GT_F32_E32  R_VSRC(10 + _j), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), (10 + _j)
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), (14 + _j)
%assign _j (_j + 1)
%endrep

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    ; every thread reads the winner (val -> v8, token idx -> v9)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_S_WAIT_DSCNT      0

    ; mask the winner out of its owner's slots
%assign _j 0
%rep 4
    R4_V_CMP_EQ_U32_E32  R_VSRC(9), (14 + _j)
    R4_V_CNDMASK_B32_E32 (10 + _j), R_VSRC(10 + _j), 20
%assign _j (_j + 1)
%endrep

    ; thread 0 records this round's winner
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MOV_B32_E32     7, 17
    R4_GLOBAL_STORE_B32  7, 8, 4, 0
    R4_GLOBAL_STORE_B32  7, 9, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_ADD_CO_U32      17, 17, R_IMM(4)

    R4_S_BARRIER                                    ; all reads of LDS[0] done before the next round stores
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 11
    R4_S_CBRANCH_SCC1    .round_lp
    R4_S_ENDPGM
