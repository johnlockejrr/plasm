; ============================================================================
; qwen4/kernels/k_moe_dn_q6k_grp.asm - RDNA3.5 (gfx1151) expert-grouped MoE down GEMM (Q6_K x Q8_1)
;
; Runs on the output of k_moe_bin and on the Q8_1 copy of H = silu(gate) * up (k_moe_gu_q*_grp + k_quant_q8_1,
; padded-row order, 16 contiguous rows per tile): one workgroup = (token tile, 64 output rows):
;     O[16*tile + t][row] = sum_k Wdown[expert(tile)][row][k] * H[16*tile + t][k]          (f32, padded-row order)
; Rows are scattered/weighted later (k_moe_combine); padding rows are computed from whatever H holds there.
;
; Q6_K block (210 B / 256 elements): ql[128], qh[64], scales int8[16], d (f16).  Element 128h + 32q + l (q = 0..3,
; l = 0..31) = (ql[64h + 32(q&1) + l] >> 4(q>>1) & 15 | (qh[32h + l] >> 2q & 3) << 4) - 32, scale index 8h + 2q + l/16.
; One Q8_1 block = quarter q of half h; each 16-element group is one WMMA step with its own scale (no min term):
;     y += d * sc_j * dx * dot16   (the 210 B super-blocks are only 2-byte aligned: loads are unaligned b64/b128).
;
; Kernarg (64 B):
;   +0x00 u64 bin_base   k_moe_bin output (n_tiles @+0, tile_expert @+0x900)
;   +0x08 u64 W_down     Q6_K [E][NOUT][K]  (row = K/256*210 B)
;   +0x10 u64 x_q8_1     Q8_1 [rows][K/32 * 40 B]
;   +0x18 u64 o_out      f32 [rows][NOUT]
;   +0x20 u32 x_row      bytes per Q8_1 row (K/32*40)
;   +0x24 u32 K          (multiple of 256)
;   +0x28 u32 NOUT       (multiple of 64, power of two)
;   +0x2C u32 rg_shift   log2(NOUT / 64)
; Launch: block_x = 128, grid_x = n_wg_bound * 128 (n_wg_bound >= n_tiles * NOUT/64), lds = 5120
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

; ---- B fragment (16 rows x 16 k) of 16-element group (block b, half is): signed int8 q6 - 32.
;      Lane (k_half kh) holds ql bytes of quarter b&3 (low nibble for quarters 0/1, high for 2/3; quarters 1/3 use
;      ql[l + 32]) and 2 qh bits (shift 2*qd) of elements 16*is + 8*kh + 0..7 of the quarter.
;      q6 + 96 per byte = (nibble) | (hi2 << 4) + 0x60606060, then ^ 0x80808080 gives (q6 - 32) as int8.
;      Masks: s26 = 0x0F0F0F0F, s41 = 0x30303030, s42 = 0x60606060, s43 = 0x80808080; temp v118; result v44:45.
%macro EXTRACT6 2                           ; b, is
%assign _h ((%1) >> 2)
%assign _qd ((%1) & 3)
%assign _base (48 + 6 * (2 * _h + (%2)))
%assign _ql (_base + (_qd & 1) * 2)
%assign _qh (_base + 4)
%assign _i 0
%rep 2
%if _qd < 2
    R4_V_AND_B32_E32     (44 + _i), 26, (_ql + _i)
%else
    R4_V_LSHRREV_B32_E32 (44 + _i), R_IMM(4), (_ql + _i)
    R4_V_AND_B32_E32     (44 + _i), 26, (44 + _i)
%endif
%if _qd == 0
    R4_V_LSHLREV_B32_E32 118, R_IMM(4), (_qh + _i)
    R4_V_AND_B32_E32     118, 41, 118
%elif _qd == 1
    R4_V_LSHLREV_B32_E32 118, R_IMM(2), (_qh + _i)
    R4_V_AND_B32_E32     118, 41, 118
%elif _qd == 2
    R4_V_AND_B32_E32     118, 41, (_qh + _i)
%else
    R4_V_LSHRREV_B32_E32 118, R_IMM(2), (_qh + _i)
    R4_V_AND_B32_E32     118, 41, 118
%endif
    R4_V_ADD_NC_U32_E32  118, 42, 118
    R4_V_OR_B32_E32      (44 + _i), R_VSRC(118), (44 + _i)
    R4_V_XOR_B32_E32     (44 + _i), 43, (44 + _i)
%assign _i _i + 1
%endrep
%endmacro

; ---- per-group scale: v116 = d * sc[j] (j = 2b + is, int8 scale j of the 16 in v72..75), v77 = d (f32)
%macro SCALE6 2                             ; b, is
%assign _j (2 * (%1) + (%2))
    R4_V_BFE_I32         120, R_VSRC(72 + (_j >> 2)), R_IMM(8 * (_j & 3)), R_IMM(8)
    R4_V_CVT_F32_I32_E32 120, R_VSRC(120)
    R4_V_MUL_F32_E32     116, R_VSRC(77), 120
%endmacro

; ---- exact int32 dot products of the 16-element group for 16 tokens x 16 rows -> v[32:39] (A = slab is)
%macro MM0 0
    R35_WMMA_I8 32, 0, R_VSRC(44), R_IMM(0)
%endmacro
%macro MM1 0
    R35_WMMA_I8 32, 1, R_VSRC(44), R_IMM(0)
%endmacro

; ---- accumulate: acc[r] += (d * sc) * (d_x * dot)
%macro ACCUM6 0
%assign _r 0
%rep 8
%if (_r & 1) == 0
%assign _t 110
%else
%assign _t 111
%endif
    R4_V_CVT_F32_I32_E32 _t, R_VSRC(32 + _r)
    R4_V_MUL_F32_E32     _t, R_VSRC(84 + 2 * _r), _t
    R4_V_FMAC_F32_E32    (8 + _r), R_VSRC(116), _t
%assign _r _r + 1
%endrep
%endmacro

%macro BLK 1                                ; Q8_1 block b = 0..7 of the super-block (quarter b&3 of half b>>2)
    R35_DS_LOAD_A       0, 2, ((%1) * 512)
    R35_DS_LOAD_A       1, 2, ((%1) * 512 + 256)
    R4_DS_LOAD_B128      84, 3, ((%1) * 128 + 0)
    R4_DS_LOAD_B128      88, 3, ((%1) * 128 + 16)
    R4_DS_LOAD_B128      92, 3, ((%1) * 128 + 32)
    R4_DS_LOAD_B128      96, 3, ((%1) * 128 + 48)
    EXTRACT6             (%1), 0
    SCALE6               (%1), 0
    R4_S_WAIT_DSCNT      0
    MM0
    ACCUM6
    EXTRACT6             (%1), 1
    SCALE6               (%1), 1
    MM1
    ACCUM6
%endmacro

RDNA4_KERNEL_DESC 256, 64, 5120, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5] bin, s[6:7] W, s[8:9] x, s[10:11] o
    R4_S_LOAD_B256       12, 0, 32                  ; s12 x_row, s13 K, s14 NOUT, s15 rg_shift
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        28, R_IMM(1), 15
    R4_S_SUB_CO_U32      28, 28, R_IMM(1)
    R4_S_AND_B32         20, 2, 28                  ; s20 = rg (64-row group)
    R4_S_LSHR_B32        21, 2, 15                  ; s21 = tile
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
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     41, 0x30303030
    R4_S_MOV_B32_LIT     42, 0x60606060
    R4_S_MOV_B32_LIT     43, 0x80808080
    R4_S_MOV_B32_LIT     32, 320                    ; X bytes per K step (8 Q8_1 blocks)
    R4_S_MOV_B32_LIT     33, 210                    ; W bytes per K step (one Q6_K super-block)
    R4_S_LSHR_B32        25, 13, R_IMM(8)
    R4_S_MOV_B32         29, 25                     ; s29 = K / 256 iterations
    R4_S_MUL_I32         25, 25, 33                 ; s25 = row bytes
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 37, 55                   ; s37 = wave (0..3)
    R4_S_WAIT_KMCNT      0

    ; W offset = expert * NOUT * rowbytes + (rg * 64 + wave * 16) * rowbytes
    R4_S_MUL_I32         28, 14, 25
    R4_S_MUL_I32         28, 28, 24
    R4_S_LSHL_B32        36, 20, R_IMM(6)
    R4_S_LSHL_B32        38, 37, R_IMM(4)
    R4_S_ADD_CO_U32      36, 36, 38
    R4_S_MUL_I32         36, 36, 25
    R4_S_ADD_CO_U32      28, 28, 36
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    ; X pointer += tile * 16 * x_row
    R4_S_LSHL_B32        36, 21, R_IMM(4)
    R4_S_MUL_I32         39, 36, 12
    R4_S_ADD_CO_U32      8, 8, 39
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    ; O pointer += (tile * 16 * NOUT + rg * 64 + wave * 16) * 4
    R4_S_MUL_I32         36, 36, 14
    R4_S_LSHL_B32        39, 20, R_IMM(6)
    R4_S_ADD_CO_U32      36, 36, 39
    R4_S_ADD_CO_U32      36, 36, 38
    R4_S_LSHL_B32        36, 36, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 36
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        35, 14, R_IMM(2)           ; s35 = NOUT * 4 (O row stride)
    R4_S_LSHL_B32        40, 14, R_IMM(5)           ; s40 = NOUT * 32 (8 O rows)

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
    ; v4 = col * rowbytes ; v5 = v4 + k_half * 8
    R4_V_MUL_LO_U32      4, R_VSRC(55), 25
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54
    ; v124 = O store offset = k_half * 8 * NOUT * 4 + col * 4
    R4_V_MUL_LO_U32      124, R_VSRC(17), 40
    R4_V_LSHLREV_B32_E32 54, R_IMM(2), 55
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 54

    ; --- cooperative X load mapping: tok = tid >> 3 (row of the tile), kb = tid & 7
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
    R4_V_MUL_LO_U32      6, R_VSRC(54), 12          ; tok * x_row
    R4_V_MUL_LO_U32      59, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 59           ; v6 = tok * x_row + kb * 40

    ; zero accumulators v8..15
%assign _z 8
%rep 8
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z _z + 1
%endrep
    R4_S_MOV_B32         34, R_IMM(0)               ; k step counter

.k_loop:
    ; X: (d_x, s_x) + 32 qs bytes of (row, block kb)
    R4_GLOBAL_LOAD_B64   108, 6, 8, 0
    R4_GLOBAL_LOAD_B128  100, 6, 8, 8
    R4_GLOBAL_LOAD_B128  104, 6, 8, 24
    ; W: scales[16] and d, then per (half h, group is) this lane's 8 B of ql[64h + 16is + 8kh], ql[64h + 32 + ...], qh[32h + ...]
    R4_GLOBAL_LOAD_B128  72, 4, 6, 192
    R4_GLOBAL_LOAD_U16   76, 4, 6, 208
%assign _h 0
%rep 2
%assign _is 0
%rep 2
%assign _wb (48 + 6 * (2 * _h + _is))
    R4_GLOBAL_LOAD_B64   _wb, 5, 6, (64 * _h + 16 * _is)
    R4_GLOBAL_LOAD_B64   (_wb + 2), 5, 6, (64 * _h + 32 + 16 * _is)
    R4_GLOBAL_LOAD_B64   (_wb + 4), 5, 6, (128 + 32 * _h + 16 * _is)
%assign _is _is + 1
%endrep
%assign _h _h + 1
%endrep
    R4_S_WAIT_LOADCNT    0

    ; q slabs: row = x bytes 0..15 (slab 0) and 16..31 (slab 1), 16 B per row
    R4_DS_STORE_B64      1, 100, 0
    R4_DS_STORE_B64      1, 102, 8
    R4_DS_STORE_B64      1, 104, 256
    R4_DS_STORE_B64      1, 106, 264
    R4_DS_STORE_B64      126, 108, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_CVT_F32_F16_E32 77, R_VSRC(76)
    BLK                  0
    BLK                  1
    BLK                  2
    BLK                  3
    BLK                  4
    BLK                  5
    BLK                  6
    BLK                  7

    R4_S_BARRIER
    R4_S_ADD_CO_U32      6, 6, 33
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 32
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, 29
    R4_S_CBRANCH_SCC1    .k_loop

    ; --- epilogue: O[16 * tile + 8 * k_half + r][row] = acc[r]
%assign _r 0
%rep 8
    R4_GLOBAL_STORE_B32  124, (8 + _r), 10, 0
    R4_V_ADD_NC_U32_E32  124, 35, 124
%assign _r _r + 1
%endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
