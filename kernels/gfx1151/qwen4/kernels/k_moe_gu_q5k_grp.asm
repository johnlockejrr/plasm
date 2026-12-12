; ============================================================================
; qwen4/kernels/k_moe_gu_q5k_grp.asm - RDNA3.5 (gfx1151) expert-grouped MoE gate/up GEMM + SwiGLU
; (Q5_K weights x Q8_1 activations, 16-token tiles, v_wmma_i32_16x16x16_iu8)
;
; Runs on the output of k_moe_bin: one workgroup = (token tile, 64 intermediate rows).
; The tile's 16 pair indices (list[16*tile .. +15]) pick the Q8_1 activation rows (token = pair >> 3,
; padding entries use token 0), the tile's expert (tile_expert[tile]) picks the weight slice.  The
; workgroup computes gate and up for the same 64 intermediate rows and writes
;     H[16*tile + t][row] = silu(gate) * up       (f32, padded-row order)
; so a following quantise + grouped down kernel reads H / its Q8_1 copy as contiguous 16-row tiles.
;
; Same as k_moe_gu_q4k_grp but for Q5_K tensors: 176 B / super-block, qh[32] at +16, qs[128] at +48; the 5th bit of
; sub-block s is bit s of qh[l] (see k_moe_dn_q5k_grp).
; Q5_K x Q8_1 per 32-element sub-block s (= one Q8_1 block):
;     y += d * sc_s * d_x * dot(q, qx)  -  dmin * m_s * s_x            (dot = exact int32 via WMMA)
;
; Kernarg (64 B):
;   +0x00 u64 bin_base   k_moe_bin output (n_tiles @+0, tile_expert @+0x900, list @+0x2000)
;   +0x08 u64 W_gate     Q5_K [E][I][K]  (row = K/256*176 B)
;   +0x10 u64 W_up       same shape
;   +0x18 u64 x_q8_1     Q8_1 [tokens][K/32 blocks * 40 B]
;   +0x20 u64 h_out      f32 [rows][I]
;   +0x28 u32 x_stride   bytes between tokens within a 4-token group
;   +0x2C u32 x_gstride  bytes between 4-token groups (4 * x_stride = contiguous)
;   +0x30 u32 K          (multiple of 256)
;   +0x34 u32 I          (multiple of 64, power of two)
;   +0x38 u32 rg_shift   log2(I / 64)
;   +0x3C u32 mode      0 = normal; bit0 = skip the math, bit1 = skip the W loads (bandwidth / compute split benchmark only)
; Launch: block_x = 128, grid_x = n_wg_bound * 128 (n_wg_bound >= n_tiles * I/64; extra WGs exit), lds = 5120
; ============================================================================
bits 64
%define R35_WMMA 1
%include "../../../../toolchain/rdna35_gfx1151.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4          ; vdst, src0, src1, src2
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3                    ; vaddr, vdata(2), offset16
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3                     ; vdst(2), vaddr, offset16
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3                    ; vdst(4), vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; ---- per-super-block header prep: d (f32) and -dmin (f32) of one matrix
%macro HDR_PREP 3                           ; H0 vgpr (d | dmin << 16), d_f32 vgpr, nmin_f32 vgpr
    R4_V_CVT_F32_F16_E32 %2, R_VSRC(%1)
    R4_V_LSHRREV_B32_E32 110, R_IMM(16), %1
    R4_V_CVT_F32_F16_E32 %3, R_VSRC(110)
    R4_V_MUL_F32_E32     %3, R_FN1, %3
%endmacro

; ---- sub-block scale/min decode (ggml get_scale_min_k4): %7 = d * sc_s, %8 = -dmin * m_s
%macro DECODE 8                             ; s, H1, H2, H3, d_f32, nmin_f32, dwf_out, ndmf_out
%if (%1) < 4
    R4_V_BFE_U32         120, R_VSRC(%2), R_IMM(8 * (%1)), R_IMM(6)
    R4_V_BFE_U32         121, R_VSRC(%3), R_IMM(8 * (%1)), R_IMM(6)
%else
    R4_V_BFE_U32         120, R_VSRC(%4), R_IMM(8 * ((%1) - 4)), R_IMM(4)
    R4_V_BFE_U32         122, R_VSRC(%2), R_IMM(8 * ((%1) - 4) + 6), R_IMM(2)
    R4_V_BFE_U32         121, R_VSRC(%4), R_IMM(8 * ((%1) - 4) + 4), R_IMM(4)
    R4_V_BFE_U32         123, R_VSRC(%3), R_IMM(8 * ((%1) - 4) + 6), R_IMM(2)
    R4_V_LSHLREV_B32_E32 122, R_IMM(4), 122
    R4_V_LSHLREV_B32_E32 123, R_IMM(4), 123
    R4_V_OR_B32_E32      120, R_VSRC(122), 120
    R4_V_OR_B32_E32      121, R_VSRC(123), 121
%endif
    R4_V_CVT_F32_U32_E32 120, R_VSRC(120)
    R4_V_CVT_F32_U32_E32 121, R_VSRC(121)
    R4_V_MUL_F32_E32     %7, R_VSRC(%5), 120
    R4_V_MUL_F32_E32     %8, R_VSRC(%6), 121
%endmacro

; ---- B fragments (16 rows x 32 k) of sub-block s: 4-bit nibble | bit s of qh << 4.
;      %2 = qs base vgpr (4 regs per pair), %3 = qh base vgpr (4 regs: 16 qh bytes at the same positions as the lane's
;      16 qs bytes); masks s26 = 0x0F0F0F0F, s27 = 0x01010101; temp v127.
;      v44:45 = slab 0 (bytes 0..7 of the lane's 16), v46:47 = slab 1 (bytes 8..15)
%macro EXTRACT5 3                           ; s, Q base vgpr, qh base vgpr
%assign _q (%2) + 4 * ((%1) >> 1)
%assign _i 0
%rep 4
%if ((%1) & 1) == 0
    R4_V_AND_B32_E32     (44 + _i), 26, (_q + _i)
%else
    R4_V_LSHRREV_B32_E32 (44 + _i), R_IMM(4), (_q + _i)
    R4_V_AND_B32_E32     (44 + _i), 26, (44 + _i)
%endif
    R4_V_LSHRREV_B32_E32 127, R_IMM(%1), ((%3) + _i)
    R4_V_AND_B32_E32     127, 27, 127
    R4_V_LSHLREV_B32_E32 127, R_IMM(4), 127
    R4_V_OR_B32_E32      (44 + _i), R_VSRC(127), (44 + _i)
%assign _i _i + 1
%endrep
%endmacro

; ---- exact int32 dot products of this sub-block for 16 tokens x 16 rows -> v[32:39]
%macro MMSTEP 0
    R35_WMMA_I8 32, 0, R_VSRC(44), R_IMM(0)
    R35_WMMA_I8 32, 1, R_VSRC(46), R_VSRC(32)
%endmacro

; ---- accumulate: acc[r] += dwf * (d_x * dot) + ndmf * s_x
%macro ACCUM 3                              ; acc base vgpr, dwf vgpr, ndmf vgpr
%assign _r 0
%rep 8
%if (_r & 1) == 0
%assign _t 110
%else
%assign _t 111
%endif
    R4_V_CVT_F32_I32_E32 _t, R_VSRC(32 + _r)
    R4_V_MUL_F32_E32     _t, R_VSRC(84 + 2 * _r), _t
    R4_V_FMAC_F32_E32    (%1) + _r, R_VSRC(%2), _t
    R4_V_FMAC_F32_E32    (%1) + _r, R_VSRC(%3), (85 + 2 * _r)
%assign _r _r + 1
%endrep
%endmacro

%macro SUBBLK 1                             ; s = 0..7
    R35_DS_LOAD_A       0, 2, ((%1) * 512)
    R35_DS_LOAD_A       1, 2, ((%1) * 512 + 256)
    R4_DS_LOAD_B128      84, 3, ((%1) * 128 + 0)
    R4_DS_LOAD_B128      88, 3, ((%1) * 128 + 16)
    R4_DS_LOAD_B128      92, 3, ((%1) * 128 + 32)
    R4_DS_LOAD_B128      96, 3, ((%1) * 128 + 48)
    DECODE               (%1), 25, 26, 27, 112, 113, 116, 117
    EXTRACT5             (%1), 48, 28
    R4_S_WAIT_DSCNT      0
    MMSTEP
    DECODE               (%1), 65, 66, 67, 114, 115, 118, 119
    ACCUM                8, 116, 117
    EXTRACT5             (%1), 68, 128
    MMSTEP
    ACCUM                16, 118, 119
%endmacro

RDNA4_KERNEL_DESC 256, 64, 5120, 136, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5] bin, s[6:7] Wg, s[8:9] Wu, s[10:11] x
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13] h, s14 x_stride, s15 x_gstride, s16 K, s17 I, s18 rg_shift
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        28, R_IMM(1), 18
    R4_S_SUB_CO_U32      28, 28, R_IMM(1)
    R4_S_AND_B32         20, 2, 28                  ; s20 = rg (64-row group)
    R4_S_LSHR_B32        21, 2, 18                  ; s21 = tile
    R4_S_LOAD_B32        28, 4, 0                   ; n_tiles
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      21, 28
    R4_S_CBRANCH_SCC1    .active
    R4_S_ENDPGM

.active:
    R4_S_LSHL_B32        28, 21, R_IMM(2)
    R4_S_ADD_CO_U32      22, 4, 28
    R4_S_ADD_CO_CI_U32   23, 5, R_IMM(0)
    R4_S_LOAD_B32        24, 22, 0x900              ; s24 = expert of this tile
    R4_S_LSHL_B32        28, 21, R_IMM(6)
    R4_S_ADD_CO_U32      30, 4, 28
    R4_S_ADD_CO_CI_U32   31, 5, R_IMM(0)            ; s[30:31] = bin_base + tile * 64 (list of this tile at +0x2000)
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0x01010101
    R4_S_MOV_B32_LIT     32, 320                    ; X bytes per K step (8 Q8_1 blocks)
    R4_S_MOV_B32_LIT     33, 176                    ; W bytes per K step (one Q5_K super-block)
    R4_S_LSHR_B32        25, 16, R_IMM(8)
    R4_S_MOV_B32         29, 25                     ; s29 = K / 256 iterations
    R4_S_MUL_I32         25, 25, 33                 ; s25 = row bytes
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 37, 55                   ; s37 = wave (0..3)
    R4_S_WAIT_KMCNT      0

    ; W offset = expert * I * rowbytes + (rg * 64 + wave * 16) * rowbytes
    R4_S_MUL_I32         28, 17, 25
    R4_S_MUL_I32         28, 28, 24
    R4_S_LSHL_B32        36, 20, R_IMM(6)
    R4_S_LSHL_B32        38, 37, R_IMM(4)
    R4_S_ADD_CO_U32      36, 36, 38
    R4_S_MUL_I32         36, 36, 25
    R4_S_ADD_CO_U32      28, 28, 36
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    ; H pointer += (tile * 16 * I + rg * 64 + wave * 16) * 4
    R4_S_LSHL_B32        36, 21, R_IMM(4)
    R4_S_MUL_I32         36, 36, 17
    R4_S_LSHL_B32        39, 20, R_IMM(6)
    R4_S_ADD_CO_U32      36, 36, 39
    R4_S_ADD_CO_U32      36, 36, 38
    R4_S_LSHL_B32        36, 36, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        35, 17, R_IMM(2)           ; s35 = I * 4 (H row stride)
    R4_S_LSHL_B32        40, 17, R_IMM(5)           ; s40 = I * 32 (8 H rows)

    ; --- per-lane geometry: lane = tid & 31, col = lane & 15 (W row / token column), kh = lane >> 4
    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54          ; col (0..15)
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54           ; k_half (0 or 1)

    ; v2 = v_lds_ld_a = col * 16 + k_half * 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 55
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 54
    ; gfx1151 WMMA bridge: row m(r) = (r>>1) + 8*(r&1), 16 bytes per lane
    R35_A_BASE           2, 55, 15
    R35_WMMA_INIT

    ; v3 = dx/sx LDS read address = 4096 + k_half * 64
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 17
    R4_V_MOV_B32_LIT     54, 4096
    R4_V_ADD_NC_U32_E32  3, R_VSRC(54), 3
    ; v4 = col * rowbytes ; v5 = v4 + k_half * 16
    R4_V_MUL_LO_U32      4, R_VSRC(55), 25
    R4_V_LSHLREV_B32_E32 54, R_IMM(4), 17
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54
    ; v124 = H store offset = k_half * 8 * I * 4 + col * 4
    R4_V_MUL_LO_U32      124, R_VSRC(17), 40
    R4_V_LSHLREV_B32_E32 54, R_IMM(2), 55
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 54

    ; --- cooperative X load mapping: tok = tid >> 3 (0..15), kb = tid & 7 (0..7)
    R4_V_LSHRREV_B32_E32 54, R_IMM(3), 0            ; tok
    R4_V_AND_B32_E32     55, R_IMM(7), 0            ; kb
    R4_V_LSHLREV_B32_E32 1, R_IMM(9), 55
    R4_V_LSHLREV_B32_E32 56, R_IMM(4), 54
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 56           ; v1 = kb * 512 + tok * 16  (LDS q store)
    R4_V_LSHLREV_B32_E32 126, R_IMM(7), 55
    R4_V_LSHLREV_B32_E32 56, R_IMM(3), 54
    R4_V_ADD_NC_U32_E32  126, R_VSRC(126), 56
    R4_V_MOV_B32_LIT     56, 4096
    R4_V_ADD_NC_U32_E32  126, R_VSRC(56), 126       ; v126 = 4096 + kb * 128 + tok * 8  (LDS dx/sx store)
    ; token of this tile row: pair = list[16 * tile + tok]; padding (0xFFFFFFFF) -> token 0
    R4_V_LSHLREV_B32_E32 56, R_IMM(2), 54
    R4_GLOBAL_LOAD_B32   57, 56, 30, 0x2000
    R4_V_MOV_B32_E32     125, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_EQ_U32_E32  R_NEG(1), 57
    R4_V_LSHRREV_B32_E32 58, R_IMM(3), 57
    R4_V_CNDMASK_B32_E32 58, R_VSRC(58), 125        ; token
    R4_V_LSHRREV_B32_E32 59, R_IMM(2), 58           ; group
    R4_V_AND_B32_E32     60, R_IMM(3), 58
    R4_V_MUL_LO_U32      59, R_VSRC(59), 15
    R4_V_MUL_LO_U32      60, R_VSRC(60), 14
    R4_V_ADD_NC_U32_E32  6, R_VSRC(59), 60
    R4_V_MUL_LO_U32      59, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 59           ; v6 = token row offset + kb * 40

    ; zero accumulators (gate v8..15, up v16..23)
%assign _z 8
%rep 16
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z _z + 1
%endrep
    R4_S_MOV_B32         34, R_IMM(0)               ; k step counter

.k_loop:
    ; X: (d_x, s_x) + 32 qs bytes of (token, block kb)
    R4_GLOBAL_LOAD_B64   108, 6, 10, 0
    R4_GLOBAL_LOAD_B128  100, 6, 10, 8
    R4_GLOBAL_LOAD_B128  104, 6, 10, 24
    R4_S_AND_B32         41, 19, R_IMM(2)
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_wload
    ; W gate: header (d, dmin, scales[12]), qh (this lane's 16 B), 4 qs pairs (this lane's 16 B each)
    R4_GLOBAL_LOAD_B128  24, 4, 6, 0
    R4_GLOBAL_LOAD_B128  28, 5, 6, 16
    R4_GLOBAL_LOAD_B128  48, 5, 6, 48
    R4_GLOBAL_LOAD_B128  52, 5, 6, 80
    R4_GLOBAL_LOAD_B128  56, 5, 6, 112
    R4_GLOBAL_LOAD_B128  60, 5, 6, 144
    ; W up
    R4_GLOBAL_LOAD_B128  64, 4, 8, 0
    R4_GLOBAL_LOAD_B128  128, 5, 8, 16
    R4_GLOBAL_LOAD_B128  68, 5, 8, 48
    R4_GLOBAL_LOAD_B128  72, 5, 8, 80
    R4_GLOBAL_LOAD_B128  76, 5, 8, 112
    R4_GLOBAL_LOAD_B128  80, 5, 8, 144
.skip_wload:
    R4_S_WAIT_LOADCNT    0

    ; q slabs: row = [x bytes 0..7 | 16..23] (slab 0) and [8..15 | 24..31] (slab 1), 16 B per token
    R4_DS_STORE_B64      1, 100, 0
    R4_DS_STORE_B64      1, 104, 8
    R4_DS_STORE_B64      1, 102, 256
    R4_DS_STORE_B64      1, 106, 264
    R4_DS_STORE_B64      126, 108, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_AND_B32         41, 19, R_IMM(1)
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_math
    HDR_PREP             24, 112, 113
    HDR_PREP             64, 114, 115
    SUBBLK               0
    SUBBLK               1
    SUBBLK               2
    SUBBLK               3
    SUBBLK               4
    SUBBLK               5
    SUBBLK               6
    SUBBLK               7
.skip_math:

    R4_S_BARRIER
    R4_S_ADD_CO_U32      6, 6, 33
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 33
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, 29
    R4_S_CBRANCH_SCC1    .k_loop

    ; --- epilogue: H[16 * tile + 8 * k_half + r][row] = silu(gate) * up
%assign _r 0
%rep 8
    R4_V_MUL_F32_LIT     110, 0xBFB8AA3B, (8 + _r)
    R4_V_EXP_F32_E32     110, R_VSRC(110)
    R4_V_ADD_F32_E32     110, R_F1, 110
    R4_V_RCP_F32_E32     110, R_VSRC(110)
    R4_V_MUL_F32_E32     110, R_VSRC(8 + _r), 110
    R4_V_MUL_F32_E32     110, R_VSRC(110), (16 + _r)
    R4_GLOBAL_STORE_B32  124, 110, 12, 0
    R4_V_ADD_NC_U32_E32  124, 35, 124
%assign _r _r + 1
%endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
