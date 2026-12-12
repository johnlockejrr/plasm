; ============================================================================
; qwen4/kernels/k_gemv_bf16.asm - RDNA3.5 (gfx1151) B=1 & B=4 Vectorized BF16 GEMV
; Uses GLOBAL_LOAD_B64 (4 BF16s/lane = 128 elems/iter) + B128 for x + DPP sum!
;
; Kernarg (48B):
;   +0x00: u64 y_base
;   +0x08: u64 W_bf16
;   +0x10: u64 x_base
;   +0x18: u32 M
;   +0x1C: u32 K              (multiple of 128)
;   +0x20: u32 y_stride_bytes (0 => B=1 mode; >0 => B=4 mode reading W ONCE!)
;   +0x24: u32 x_stride_bytes
;   +0x30: u32 group_stride_bytes (0 => single group), +0x34: u32 log2(M)  (wg = group << log2(M) | row; y offset by group_stride * group)
;   +0x38: u32 x_group_stride_bytes (group mode), +0x3C: u32 interleave (0 = group-major; else k + 1: tiles of T = 2^k groups, wg = tile << (log2(M) + k) | row << k | g_low),
;   +0x40: u32 G (interleaved: waves of groups >= G exit)
; Launch: block_x = 32, grid_x = M * 32
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 144, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B128       24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok
    R4_S_LOAD_B64        36, 0, 0x30                ; s36 = group stride, s37 = log2(M)
    R4_S_LOAD_B128       40, 0, 0x38                ; s40 = x group stride, s41 = interleave (log2(G')+1, 0 = group-major), s42 = G
    R4_S_WAIT_KMCNT      0
    ; --- group dimension (kernarg +0x30 = group stride in bytes, +0x34 = log2(M); stride 0 = one group) ---
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_grp
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .grp_il
    R4_S_LSHR_B32        38, 2, 37                  ; group = wg >> log2(M)
    R4_S_MOV_B32         39, R_IMM(1)
    R4_S_LSHL_B32        39, 39, 37
    R4_S_SUB_CO_U32      39, 39, R_IMM(1)           ; M - 1
    R4_S_AND_B32         2, 2, 39                   ; row = wg & (M - 1)
    R4_S_BRANCH          .grp_go
.grp_il:                                            ; tile-interleaved: wg = tile << (log2(M) + k) | row << k | g_low  (T = 2^k groups per tile, k = s41 - 1):
    R4_S_SUB_CO_U32      44, 41, R_IMM(1)           ; the T waves of one weight row run together (the row is fetched once for T groups)
    R4_S_MOV_B32         39, R_IMM(1)               ; while one tile's x rows (T groups) stay in L2.  Groups >= G exit.
    R4_S_LSHL_B32        39, 39, 44
    R4_S_SUB_CO_U32      39, 39, R_IMM(1)
    R4_S_AND_B32         38, 2, 39                  ; g_low
    R4_S_LSHR_B32        2, 2, 44                   ; wg >> k
    R4_S_MOV_B32         39, R_IMM(1)
    R4_S_LSHL_B32        39, 39, 37
    R4_S_SUB_CO_U32      39, 39, R_IMM(1)           ; M - 1
    R4_S_LSHR_B32        45, 2, 37                  ; tile
    R4_S_AND_B32         2, 2, 39                   ; row
    R4_S_LSHL_B32        45, 45, 44
    R4_S_OR_B32          38, 38, 45                 ; group = tile * T + g_low
    R4_S_CMP_LT_U32      38, 42
    R4_S_CBRANCH_SCC1    .grp_go
    R4_S_ENDPGM
.grp_go:
    R4_S_MUL_I32         43, 38, 40                 ; x group byte offset
    R4_S_MUL_I32         38, 38, 36                 ; y group byte offset
    R4_S_ADD_CO_U32      4, 4, 38
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 43
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
.no_grp:

    R4_S_MOV_B32         27, 26                     ; s27 = n_tok (4, 5, or 6)
    R4_S_LSHR_B32        12, 11, R_IMM(7)           ; n_blocks = K / 128
    R4_S_LSHL_B32        13, 11, R_IMM(1)           ; row_bytes = K * 2
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 256                    ; 128 * 2 bytes per iter for W_bf16
    R4_S_MOV_B32_LIT     17, 512                    ; 128 * 4 bytes per iter for x_f32
    R4_S_MOV_B32_LIT     26, 0xFFFF0000             ; BF16 hi-half mask

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; v3 = lane * 8 (W b64)
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 0             ; v6 = lane * 16 (x b128)

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .b4_mode

    ; === B = 1 Mode ===
.lp1:
    R4_GLOBAL_LOAD_B64   8, 3, 6, 0                 ; v[8:9] = 4 BF16 weights
    R4_GLOBAL_LOAD_B128  12, 6, 8, 0                ; v[12:15] = 4 F32 inputs
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 8           ; w0
    R4_V_AND_B32_E32     11, 26, 8                  ; w1
    R4_V_FMAC_F32_E32    1, R_VSRC(10), 12
    R4_V_FMAC_F32_E32    1, R_VSRC(11), 13
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 9           ; w2
    R4_V_AND_B32_E32     11, 26, 9                  ; w3
    R4_V_FMAC_F32_E32    1, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    1, R_VSRC(11), 15

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .lp1

    R4_WAVE32_SUM_F32    1, 7

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM

    ; === B = 4/5/6 Mode (reads W_bf16 ONCE for all n_tok tokens, 3+3 overlapped x-loads!) ===
.b4_mode:
    R4_S_ADD_CO_U32      18, 8, 25
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 25
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 25
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      28, 22, 25
    R4_S_ADD_CO_CI_U32   29, 23, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 25
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)

    ; --- 4x-unrolled loop (n_blocks % 4 == 0): every load of 4 iterations is in flight before the single wait;
    ; the FMAs keep the original per-accumulator order, so the result is bit-identical to .lp4 ---
    R4_S_AND_B32         34, 12, R_IMM(3)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .lp4
    R4_S_MOV_B32_LIT     32, 1024                   ; W bytes per 4 iterations
    R4_S_MOV_B32_LIT     33, 2048                   ; x bytes per 4 iterations
.lp4u:
    R4_GLOBAL_LOAD_B64   40, 3, 6, 0
    R4_GLOBAL_LOAD_B64   42, 3, 6, 256
    R4_GLOBAL_LOAD_B64   44, 3, 6, 512
    R4_GLOBAL_LOAD_B64   46, 3, 6, 768
    R4_GLOBAL_LOAD_B128  48, 6, 8, 0
    R4_GLOBAL_LOAD_B128  52, 6, 18, 0
    R4_GLOBAL_LOAD_B128  56, 6, 20, 0
    R4_GLOBAL_LOAD_B128  60, 6, 22, 0
    R4_GLOBAL_LOAD_B128  64, 6, 8, 512
    R4_GLOBAL_LOAD_B128  68, 6, 18, 512
    R4_GLOBAL_LOAD_B128  72, 6, 20, 512
    R4_GLOBAL_LOAD_B128  76, 6, 22, 512
    R4_GLOBAL_LOAD_B128  80, 6, 8, 1024
    R4_GLOBAL_LOAD_B128  84, 6, 18, 1024
    R4_GLOBAL_LOAD_B128  88, 6, 20, 1024
    R4_GLOBAL_LOAD_B128  92, 6, 22, 1024
    R4_GLOBAL_LOAD_B128  96, 6, 8, 1536
    R4_GLOBAL_LOAD_B128  100, 6, 18, 1536
    R4_GLOBAL_LOAD_B128  104, 6, 20, 1536
    R4_GLOBAL_LOAD_B128  108, 6, 22, 1536
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .u_ld_done
    R4_GLOBAL_LOAD_B128  112, 6, 28, 0
    R4_GLOBAL_LOAD_B128  116, 6, 28, 512
    R4_GLOBAL_LOAD_B128  120, 6, 28, 1024
    R4_GLOBAL_LOAD_B128  124, 6, 28, 1536
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .u_ld_done
    R4_GLOBAL_LOAD_B128  128, 6, 30, 0
    R4_GLOBAL_LOAD_B128  132, 6, 30, 512
    R4_GLOBAL_LOAD_B128  136, 6, 30, 1024
    R4_GLOBAL_LOAD_B128  140, 6, 30, 1536
.u_ld_done:
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 40
    R4_V_AND_B32_E32     29, 26, 40
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 41
    R4_V_AND_B32_E32     31, 26, 41
    R4_V_FMAC_F32_E32    1, R_VSRC(28), 48
    R4_V_FMAC_F32_E32    1, R_VSRC(29), 49
    R4_V_FMAC_F32_E32    1, R_VSRC(30), 50
    R4_V_FMAC_F32_E32    1, R_VSRC(31), 51
    R4_V_FMAC_F32_E32    2, R_VSRC(28), 52
    R4_V_FMAC_F32_E32    2, R_VSRC(29), 53
    R4_V_FMAC_F32_E32    2, R_VSRC(30), 54
    R4_V_FMAC_F32_E32    2, R_VSRC(31), 55
    R4_V_FMAC_F32_E32    4, R_VSRC(28), 56
    R4_V_FMAC_F32_E32    4, R_VSRC(29), 57
    R4_V_FMAC_F32_E32    4, R_VSRC(30), 58
    R4_V_FMAC_F32_E32    4, R_VSRC(31), 59
    R4_V_FMAC_F32_E32    5, R_VSRC(28), 60
    R4_V_FMAC_F32_E32    5, R_VSRC(29), 61
    R4_V_FMAC_F32_E32    5, R_VSRC(30), 62
    R4_V_FMAC_F32_E32    5, R_VSRC(31), 63
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 42
    R4_V_AND_B32_E32     29, 26, 42
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 43
    R4_V_AND_B32_E32     31, 26, 43
    R4_V_FMAC_F32_E32    1, R_VSRC(28), 64
    R4_V_FMAC_F32_E32    1, R_VSRC(29), 65
    R4_V_FMAC_F32_E32    1, R_VSRC(30), 66
    R4_V_FMAC_F32_E32    1, R_VSRC(31), 67
    R4_V_FMAC_F32_E32    2, R_VSRC(28), 68
    R4_V_FMAC_F32_E32    2, R_VSRC(29), 69
    R4_V_FMAC_F32_E32    2, R_VSRC(30), 70
    R4_V_FMAC_F32_E32    2, R_VSRC(31), 71
    R4_V_FMAC_F32_E32    4, R_VSRC(28), 72
    R4_V_FMAC_F32_E32    4, R_VSRC(29), 73
    R4_V_FMAC_F32_E32    4, R_VSRC(30), 74
    R4_V_FMAC_F32_E32    4, R_VSRC(31), 75
    R4_V_FMAC_F32_E32    5, R_VSRC(28), 76
    R4_V_FMAC_F32_E32    5, R_VSRC(29), 77
    R4_V_FMAC_F32_E32    5, R_VSRC(30), 78
    R4_V_FMAC_F32_E32    5, R_VSRC(31), 79
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 44
    R4_V_AND_B32_E32     29, 26, 44
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 45
    R4_V_AND_B32_E32     31, 26, 45
    R4_V_FMAC_F32_E32    1, R_VSRC(28), 80
    R4_V_FMAC_F32_E32    1, R_VSRC(29), 81
    R4_V_FMAC_F32_E32    1, R_VSRC(30), 82
    R4_V_FMAC_F32_E32    1, R_VSRC(31), 83
    R4_V_FMAC_F32_E32    2, R_VSRC(28), 84
    R4_V_FMAC_F32_E32    2, R_VSRC(29), 85
    R4_V_FMAC_F32_E32    2, R_VSRC(30), 86
    R4_V_FMAC_F32_E32    2, R_VSRC(31), 87
    R4_V_FMAC_F32_E32    4, R_VSRC(28), 88
    R4_V_FMAC_F32_E32    4, R_VSRC(29), 89
    R4_V_FMAC_F32_E32    4, R_VSRC(30), 90
    R4_V_FMAC_F32_E32    4, R_VSRC(31), 91
    R4_V_FMAC_F32_E32    5, R_VSRC(28), 92
    R4_V_FMAC_F32_E32    5, R_VSRC(29), 93
    R4_V_FMAC_F32_E32    5, R_VSRC(30), 94
    R4_V_FMAC_F32_E32    5, R_VSRC(31), 95
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 46
    R4_V_AND_B32_E32     29, 26, 46
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 47
    R4_V_AND_B32_E32     31, 26, 47
    R4_V_FMAC_F32_E32    1, R_VSRC(28), 96
    R4_V_FMAC_F32_E32    1, R_VSRC(29), 97
    R4_V_FMAC_F32_E32    1, R_VSRC(30), 98
    R4_V_FMAC_F32_E32    1, R_VSRC(31), 99
    R4_V_FMAC_F32_E32    2, R_VSRC(28), 100
    R4_V_FMAC_F32_E32    2, R_VSRC(29), 101
    R4_V_FMAC_F32_E32    2, R_VSRC(30), 102
    R4_V_FMAC_F32_E32    2, R_VSRC(31), 103
    R4_V_FMAC_F32_E32    4, R_VSRC(28), 104
    R4_V_FMAC_F32_E32    4, R_VSRC(29), 105
    R4_V_FMAC_F32_E32    4, R_VSRC(30), 106
    R4_V_FMAC_F32_E32    4, R_VSRC(31), 107
    R4_V_FMAC_F32_E32    5, R_VSRC(28), 108
    R4_V_FMAC_F32_E32    5, R_VSRC(29), 109
    R4_V_FMAC_F32_E32    5, R_VSRC(30), 110
    R4_V_FMAC_F32_E32    5, R_VSRC(31), 111
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .u_acc_done
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 40
    R4_V_AND_B32_E32     29, 26, 40
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 41
    R4_V_AND_B32_E32     31, 26, 41
    R4_V_FMAC_F32_E32    7, R_VSRC(28), 112
    R4_V_FMAC_F32_E32    7, R_VSRC(29), 113
    R4_V_FMAC_F32_E32    7, R_VSRC(30), 114
    R4_V_FMAC_F32_E32    7, R_VSRC(31), 115
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 42
    R4_V_AND_B32_E32     29, 26, 42
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 43
    R4_V_AND_B32_E32     31, 26, 43
    R4_V_FMAC_F32_E32    7, R_VSRC(28), 116
    R4_V_FMAC_F32_E32    7, R_VSRC(29), 117
    R4_V_FMAC_F32_E32    7, R_VSRC(30), 118
    R4_V_FMAC_F32_E32    7, R_VSRC(31), 119
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 44
    R4_V_AND_B32_E32     29, 26, 44
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 45
    R4_V_AND_B32_E32     31, 26, 45
    R4_V_FMAC_F32_E32    7, R_VSRC(28), 120
    R4_V_FMAC_F32_E32    7, R_VSRC(29), 121
    R4_V_FMAC_F32_E32    7, R_VSRC(30), 122
    R4_V_FMAC_F32_E32    7, R_VSRC(31), 123
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 46
    R4_V_AND_B32_E32     29, 26, 46
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 47
    R4_V_AND_B32_E32     31, 26, 47
    R4_V_FMAC_F32_E32    7, R_VSRC(28), 124
    R4_V_FMAC_F32_E32    7, R_VSRC(29), 125
    R4_V_FMAC_F32_E32    7, R_VSRC(30), 126
    R4_V_FMAC_F32_E32    7, R_VSRC(31), 127
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .u_acc_done
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 40
    R4_V_AND_B32_E32     29, 26, 40
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 41
    R4_V_AND_B32_E32     31, 26, 41
    R4_V_FMAC_F32_E32    10, R_VSRC(28), 128
    R4_V_FMAC_F32_E32    10, R_VSRC(29), 129
    R4_V_FMAC_F32_E32    10, R_VSRC(30), 130
    R4_V_FMAC_F32_E32    10, R_VSRC(31), 131
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 42
    R4_V_AND_B32_E32     29, 26, 42
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 43
    R4_V_AND_B32_E32     31, 26, 43
    R4_V_FMAC_F32_E32    10, R_VSRC(28), 132
    R4_V_FMAC_F32_E32    10, R_VSRC(29), 133
    R4_V_FMAC_F32_E32    10, R_VSRC(30), 134
    R4_V_FMAC_F32_E32    10, R_VSRC(31), 135
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 44
    R4_V_AND_B32_E32     29, 26, 44
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 45
    R4_V_AND_B32_E32     31, 26, 45
    R4_V_FMAC_F32_E32    10, R_VSRC(28), 136
    R4_V_FMAC_F32_E32    10, R_VSRC(29), 137
    R4_V_FMAC_F32_E32    10, R_VSRC(30), 138
    R4_V_FMAC_F32_E32    10, R_VSRC(31), 139
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 46
    R4_V_AND_B32_E32     29, 26, 46
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 47
    R4_V_AND_B32_E32     31, 26, 47
    R4_V_FMAC_F32_E32    10, R_VSRC(28), 140
    R4_V_FMAC_F32_E32    10, R_VSRC(29), 141
    R4_V_FMAC_F32_E32    10, R_VSRC(30), 142
    R4_V_FMAC_F32_E32    10, R_VSRC(31), 143
.u_acc_done:
    R4_V_ADD_NC_U32_E32  3, 32, 3
    R4_V_ADD_NC_U32_E32  6, 33, 6
    R4_S_ADD_CO_U32      15, 15, R_IMM(4)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .lp4u
    R4_S_BRANCH          .b4_reduce

.lp4:
    R4_GLOBAL_LOAD_B64   8, 3, 6, 0                 ; v[8:9] = 4 BF16 weights (ONCE!)
    R4_GLOBAL_LOAD_B128  12, 6, 8, 0                ; x0[4]
    R4_GLOBAL_LOAD_B128  16, 6, 18, 0               ; x1[4]
    R4_GLOBAL_LOAD_B128  20, 6, 20, 0               ; x2[4]
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 8           ; w0
    R4_V_AND_B32_E32     29, 26, 8                  ; w1
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 9           ; w2
    R4_V_AND_B32_E32     31, 26, 9                  ; w3

    R4_V_FMAC_F32_E32    1, R_VSRC(28), 12
    R4_V_FMAC_F32_E32    1, R_VSRC(29), 13
    R4_V_FMAC_F32_E32    1, R_VSRC(30), 14
    R4_V_FMAC_F32_E32    1, R_VSRC(31), 15
    R4_GLOBAL_LOAD_B128  12, 6, 22, 0               ; x3[4]

    R4_V_FMAC_F32_E32    2, R_VSRC(28), 16
    R4_V_FMAC_F32_E32    2, R_VSRC(29), 17
    R4_V_FMAC_F32_E32    2, R_VSRC(30), 18
    R4_V_FMAC_F32_E32    2, R_VSRC(31), 19
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .bf_skip_ld4
    R4_GLOBAL_LOAD_B128  16, 6, 28, 0               ; x4[4]
.bf_skip_ld4:

    R4_V_FMAC_F32_E32    4, R_VSRC(28), 20
    R4_V_FMAC_F32_E32    4, R_VSRC(29), 21
    R4_V_FMAC_F32_E32    4, R_VSRC(30), 22
    R4_V_FMAC_F32_E32    4, R_VSRC(31), 23
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .bf_skip_ld5
    R4_GLOBAL_LOAD_B128  20, 6, 30, 0               ; x5[4]
.bf_skip_ld5:

    R4_S_WAIT_LOADCNT    0

    R4_V_FMAC_F32_E32    5, R_VSRC(28), 12
    R4_V_FMAC_F32_E32    5, R_VSRC(29), 13
    R4_V_FMAC_F32_E32    5, R_VSRC(30), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(31), 15

    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .bf_skip_c45
    R4_V_FMAC_F32_E32    7, R_VSRC(28), 16
    R4_V_FMAC_F32_E32    7, R_VSRC(29), 17
    R4_V_FMAC_F32_E32    7, R_VSRC(30), 18
    R4_V_FMAC_F32_E32    7, R_VSRC(31), 19

    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .bf_skip_c45
    R4_V_FMAC_F32_E32    10, R_VSRC(28), 20
    R4_V_FMAC_F32_E32    10, R_VSRC(29), 21
    R4_V_FMAC_F32_E32    10, R_VSRC(30), 22
    R4_V_FMAC_F32_E32    10, R_VSRC(31), 23
.bf_skip_c45:

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 17
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 17
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 17
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 17
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 17
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .lp4

.b4_reduce:
    ; Zero-LDS Wave32 DPP reduction across all 6 accumulators (1 wait total!)
%macro BF_DPP_RED 1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
%endmacro
    BF_DPP_RED           1
    BF_DPP_RED           2
    BF_DPP_RED           4
    BF_DPP_RED           5
    BF_DPP_RED           7
    BF_DPP_RED           10
    R4_V_MOV_B32_E32     12, R_IMM(64)
    R4_DS_BPERMUTE_B32   13, 12, 1
    R4_DS_BPERMUTE_B32   14, 12, 2
    R4_DS_BPERMUTE_B32   15, 12, 4
    R4_DS_BPERMUTE_B32   16, 12, 5
    R4_DS_BPERMUTE_B32   17, 12, 7
    R4_DS_BPERMUTE_B32   18, 12, 10
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 13
    R4_V_ADD_F32_E32     2, R_VSRC(2), 14
    R4_V_ADD_F32_E32     4, R_VSRC(4), 15
    R4_V_ADD_F32_E32     5, R_VSRC(5), 16
    R4_V_ADD_F32_E32     7, R_VSRC(7), 17
    R4_V_ADD_F32_E32     10, R_VSRC(10), 18

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 1, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 2, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 4, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 5, 4, 0
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .bf_done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 7, 4, 0
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .bf_done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 10, 4, 0
.bf_done:
    R4_S_ENDPGM
