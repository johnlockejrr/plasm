; ============================================================================
; qwen4/kernels/k_gqa_combine.asm - RDNA3.5 (gfx1151) split-KV GQA decode, stage 2
;
; Merges the `nch` partial results of k_gqa_split for one (token, head), then applies the output gate:
;   M = max m_c;  L = sum l_c * 2^((m_c - M) * log2e)...  (computed with the usual running rescale, 4 chunks at a time)
;   out[d] = (sum_c O_c[d] * w_c) / L * sigmoid(gate[d])
; Chunks that were past the end of the sequence hold m = -2^99, l = 0, O = 0 and contribute nothing.
;
; Kernarg (40B):
;   +0x00: u64 out      (float[nhid, 256])
;   +0x08: u64 part_O   (float[nhid * nch, 256])
;   +0x10: u64 part_ML  (float[nhid * nch, 2])
;   +0x18: u64 gate     (float[nhid, 256])
;   +0x20: u32 nch      (power of two, >= 4)
; Launch: block_x = 32, grid_x = nhid * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = hid = tok*16 + h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=part_O, s[8:9]=part_ML, s[10:11]=gate
    R4_S_LOAD_B64        12, 0, 32                  ; s12 = nch
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        13, 2, R_IMM(10)           ; hid * 1024
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 13
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         14, 2, 12                  ; hid * nch
    R4_S_LSHL_B32        15, 14, R_IMM(10)
    R4_S_ADD_CO_U32      6, 6, 15
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        16, 14, R_IMM(3)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = lane * 16

    R4_V_MOV_B32_LIT     1, 0xF1000000              ; M = -2^99
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; L = 0
%assign _i 16
%rep 8
    R4_V_MOV_B32_E32     _i, R_IMM(0)
%assign _i (_i + 1)
%endrep
    R4_S_MOV_B32         20, R_IMM(0)               ; c = 0

.c_loop:
    ; (m, l) of chunks c..c+3 -> s24..s31 ; O of the same chunks -> v24..v55
    R4_S_LOAD_B256       24, 8, 0
%assign _i 0
%rep 4
    R4_GLOBAL_LOAD_B128  (24 + 8*_i), 3, 6, (_i * 1024)
    R4_GLOBAL_LOAD_B128  (28 + 8*_i), 3, 6, (_i * 1024 + 512)
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

%assign _i 0
%rep 4
    R4_V_MAX_NUM_F32_E32 5, (24 + 2*_i), 1          ; Mn = max(m_i, M)
    R4_V_SUB_F32_E32     6, R_VSRC(1), 5            ; M - Mn
    R4_V_MUL_F32_LIT     6, 0x3FB8AA3B, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)               ; a = 2^((M - Mn) * log2e)
    R4_V_SUB_F32_E32     7, (24 + 2*_i), 5          ; m_i - Mn
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; b
    R4_V_MUL_F32_E32     2, R_VSRC(2), 6            ; L *= a
    R4_V_FMAC_F32_E32    2, (25 + 2*_i), 7          ; L += l_i * b
    R4_V_MOV_B32_E32     1, R_VSRC(5)               ; M = Mn
%assign _j 0
%rep 8
    R4_V_MUL_F32_E32     (16 + _j), R_VSRC(16 + _j), 6
    R4_V_FMAC_F32_E32    (16 + _j), R_VSRC(7), (24 + 8*_i + _j)
%assign _j (_j + 1)
%endrep
%assign _i (_i + 1)
%endrep

    R4_S_MOV_B32_LIT     21, 4096
    R4_S_ADD_CO_U32      6, 6, 21                   ; part_O += 4 chunks * 1024
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, R_IMM(32)            ; part_ML += 4 chunks * 8
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, R_IMM(4)
    R4_S_CMP_LT_U32      20, 12
    R4_S_CBRANCH_SCC1    .c_loop

    ; epilogue: out = O / L * sigmoid(gate)
    R4_GLOBAL_LOAD_B128  24, 3, 10, 0
    R4_GLOBAL_LOAD_B128  28, 3, 10, 512
    R4_V_RCP_F32_E32     2, R_VSRC(2)
%assign _i 0
%rep 8
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), 2
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
%assign _i 0
%rep 8
    R4_V_MUL_F32_LIT     (24 + _i), 0xBFB8AA3B, (24 + _i)
    R4_V_EXP_F32_E32     (24 + _i), R_VSRC(24 + _i)
    R4_V_ADD_F32_E32     (24 + _i), R_F1, (24 + _i)
    R4_V_RCP_F32_E32     (24 + _i), R_VSRC(24 + _i)
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), (24 + _i)
%assign _i (_i + 1)
%endrep

    R4_GLOBAL_STORE_B64  3, 16, 4, 0
    R4_GLOBAL_STORE_B64  3, 18, 4, 8
    R4_GLOBAL_STORE_B64  3, 20, 4, 512
    R4_GLOBAL_STORE_B64  3, 22, 4, 520
    R4_S_ENDPGM
