; ============================================================================
; qwen4/kernels/k_topk_s2.asm - RDNA3.5 (gfx1151) Vocab Top-K Stage 2
; One workgroup merges the 256 descending lists written by k_topk_s1 (K entries
; each) into the global top-K: K rounds of "argmax over the 256 list heads,
; record, advance the winning list". Output is in descending order.
; Kernarg (40B): { u64 out_val, u64 out_idx, u64 in_val, u64 in_idx, u32 K, u32 pad }
; Launch: block_x = 256, grid_x = 256, lds_bytes = 2048
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

RDNA4_KERNEL_DESC 256, 40, 2048, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=in_val, s[10:11]=in_idx
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = K
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        13, 12, R_IMM(2)           ; s13 = K * 4 = list length in bytes
    R4_V_MUL_LO_U32      4, 13, R_VSRC(0)           ; v4 = tid * K * 4 (start of this thread's list)
    R4_V_MOV_B32_LIT     20, 0xF1000000             ; NEG
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = byte position inside the list
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 3
    R4_GLOBAL_LOAD_B32   11, 5, 8, 0                ; v11 = head value of list tid
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; v6 = tid * 4 (LDS slot)
    R4_S_MOV_B32         16, R_IMM(0)               ; round r
    R4_S_MOV_B32         17, R_IMM(0)               ; r * 4

.round_lp:
    R4_V_MOV_B32_E32     1, R_VSRC(11)              ; candidate = (head value, list id)
    R4_V_MOV_B32_E32     2, R_VSRC(0)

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

    ; every thread reads the winner (val -> v8, list id -> v9)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_S_WAIT_DSCNT      0

    ; the winning list's owner records the token, then advances its list
    R4_V_CMP_EQ_U32_E32  R_VSRC(9), 0               ; vcc = (winner list id == tid)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 3
    R4_GLOBAL_LOAD_B32   10, 5, 10, 0               ; v10 = token idx at the head
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     7, 17
    R4_GLOBAL_STORE_B32  7, 8, 4, 0
    R4_GLOBAL_STORE_B32  7, 10, 6, 0
    R4_V_ADD_NC_U32_E32  3, R_IMM(4), 3             ; next entry
    R4_V_MOV_B32_E32     11, R_VSRC(20)             ; exhausted unless reloaded below
    R4_V_CMP_GT_U32_E32  13, 3                      ; vcc = (K*4 > position)
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 3
    R4_GLOBAL_LOAD_B32   11, 5, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 18
    R4_S_MOV_B32         S_EXEC_LO, 14

    R4_S_BARRIER                                    ; all reads of LDS[0] done before the next round stores
    R4_S_ADD_CO_U32      17, 17, R_IMM(4)
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 12
    R4_S_CBRANCH_SCC1    .round_lp
    R4_S_ENDPGM
