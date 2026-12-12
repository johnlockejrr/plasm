; ============================================================================
; qwen4/kernels/k_gemm_q5k_nt.asm - RDNA3.5 (gfx1151) Wave32 Q5_K x Q8_1 GEMM for N tokens (prefill)
;
; Y[N, M] = X_q8_1[N, K] @ W_q5k[M, K]^T, N = 16 * n_tiles, via v_wmma_i32_16x16x16_iu8.
; Derived from k_gemm_q8_0_nt (same tiling, X staging through LDS, token-tile split, pipelining, clamped weight rows,
; masked stores of the padded columns).  A Q5_K super-block (256 elements = 8 sub-blocks of 32) is 176 B:
;   +0 f16 d, +2 f16 dmin, +4 scales[12] (6-bit sc/m of the 8 sub-blocks), +16 qh[32], +48 qs[128].
;   element i of sub-block j: q = ((qs[(j>>1)*32 + i] >> 4*(j&1)) & 15) | (((qh[i] >> j) & 1) << 4)   (0..31, unsigned)
;   w = d * sc_j * q - dmin * m_j
; so per sub-block   sum_i w_i x_i = d_x * d*sc_j * sum(q_i xq_i) - dmin*m_j * s_x       (s_x = d_x * sum(xq_i) = the Q8_1 s field)
; The q values (0..31) are rebuilt per lane in registers (this lane's 8 + 8 elements of the sub-block = the two K=16 halves of
; the WMMA B operand), the int32 dot of each sub-block comes out of 2 WMMAs, and the epilogue per element is
;   acc += (d*sc_j) * (d_x * float(dot))  +  (-dmin*m_j) * s_x.
; One loop iteration = one super-block = two K=128 halves (X tile staged to LDS per half, exactly as the Q8_0 kernel).
;
; Kernarg (56B): { u64 y, u64 W_q5k, u64 x_q8_1, u32 M, u32 K (% 256 == 0), u32 y_stride, u32 x_stride, u32 n_tiles,
;                  u32 x_gstride, u32 y_gstride, u32 split_shift }   (as k_gemm_q8_0_nt)
; Rows M..roundup(M,64)-1 recompute row M-1 but are never stored.
; Launch: block_x = 128, grid_x = ceil(M / 64) * 2^split_shift * 128, lds_bytes = 2560
; ============================================================================
bits 64
%define R35_WMMA 1
%include "../../../../toolchain/rdna35_gfx1151.inc"

; --- Verified GFX12 (RDNA3.5) Wave32 WMMA & DS b64/b128 macros (llvm-mc --mcpu=gfx1151) ---
; v_wmma_i32_16x16x16_iu8 v[vdst:vdst+7], src0(2), src1(2), src2(8 or 0) neg_lo:[1,1,0]
; neg_lo:[1,1,0] => signed i8 x signed i8 (Q4_0 nibbles 0..15 fit in i8; Q8_1 is i8)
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

%macro R4_DS_STORE_B128 3                   ; vaddr, vdata(4), offset16
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3                    ; vdst(4), vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; ----------------------------------------------------------------------------
; One sub-block j = 4h + jj of the current K=128 half (32 elements, 16 rows x 16 tokens) via 2x WMMA:
;   %1 = jj (0..3)   %2 = h (0/1)
; Registers (after the top-of-half copy): v112..119 qs (group jj>>1: 2 x b64 = 4 dwords at 112 + 4*(jj>>1)),
;   v120..123 qh (chunk 0 = v120,121, chunk 1 = v122,123), v124 = d|dmin<<16, v125..127 = scales[0..3], [4..7], [8..11];
;   v72 = d (f32), v73 = dmin (f32).  Temps: v70 = d*sc, v71 = -dmin*m, v74..77 = unpacked q (B operand), v78..81.
; ----------------------------------------------------------------------------
%macro WMMA_Q5_STEP 2
    R35_DS_LOAD_A       0, 2, ((%1) * 256)
    R35_DS_LOAD_A       1, 2, (1024 + (%1) * 256)
    ; (sc, m) of sub-block j
%if (%2) == 0
    R4_V_BFE_U32         78, R_VSRC(125), R_IMM(8 * (%1)), R_IMM(6)
    R4_V_BFE_U32         79, R_VSRC(126), R_IMM(8 * (%1)), R_IMM(6)
%else
    R4_V_BFE_U32         78, R_VSRC(127), R_IMM(8 * (%1)), R_IMM(4)
    R4_V_BFE_U32         80, R_VSRC(125), R_IMM(8 * (%1) + 6), R_IMM(2)
    R4_V_LSHLREV_B32_E32 80, R_IMM(4), 80
    R4_V_OR_B32_E32      78, R_VSRC(78), 80
    R4_V_BFE_U32         79, R_VSRC(127), R_IMM(8 * (%1) + 4), R_IMM(4)
    R4_V_BFE_U32         80, R_VSRC(126), R_IMM(8 * (%1) + 6), R_IMM(2)
    R4_V_LSHLREV_B32_E32 80, R_IMM(4), 80
    R4_V_OR_B32_E32      79, R_VSRC(79), 80
%endif
    R4_V_CVT_F32_U32_E32 78, R_VSRC(78)
    R4_V_CVT_F32_U32_E32 79, R_VSRC(79)
    R4_V_MUL_F32_E32     70, R_VSRC(72), 78         ; d * sc
    R4_V_MUL_F32_E32     71, R_VSRC(73), 79         ; dmin * m
    R4_V_MUL_F32_E32     71, 25, 71                 ; -dmin * m   (s25 = -1.0f)
    ; unpack this lane's 16 q values (4 dwords): low/high nibble | (qh bit j) << 4
%assign _qb (112 + 4 * ((%1) >> 1))
%assign _j (4 * (%2) + (%1))
%assign _e 0
%rep 4
%if ((%1) & 1) == 0
    R4_V_AND_B32_E32     (74 + _e), 26, (_qb + _e)
%else
    R4_V_LSHRREV_B32_E32 (74 + _e), R_IMM(4), (_qb + _e)
    R4_V_AND_B32_E32     (74 + _e), 26, (74 + _e)
%endif
%if _j < 4
    R4_V_LSHLREV_B32_E32 81, R_IMM(4 - _j), (120 + _e)
    R4_V_AND_B32_E32     81, 27, 81
%elif _j == 4
    R4_V_AND_B32_E32     81, 27, (120 + _e)
%else
    R4_V_LSHRREV_B32_E32 81, R_IMM(_j - 4), (120 + _e)
    R4_V_AND_B32_E32     81, 27, 81
%endif
    R4_V_OR_B32_E32      (74 + _e), R_VSRC(74 + _e), 81
%assign _e _e + 1
%endrep
    R4_S_WAIT_DSCNT      0

    R35_WMMA_I8 32, 0, R_VSRC(74), R_IMM(0)
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 0)
    R35_WMMA_I8 32, 1, R_VSRC(76), R_VSRC(32)
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 16)

    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(32)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    8,  R_VSRC(70), 53
    R4_V_FMAC_F32_E32    8,  R_VSRC(71), 49
    R4_V_CVT_F32_I32_E32 53, R_VSRC(33)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    9,  R_VSRC(70), 53
    R4_V_FMAC_F32_E32    9,  R_VSRC(71), 51

    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 32)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(34)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    10, R_VSRC(70), 53
    R4_V_FMAC_F32_E32    10, R_VSRC(71), 57
    R4_V_CVT_F32_I32_E32 53, R_VSRC(35)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    11, R_VSRC(70), 53
    R4_V_FMAC_F32_E32    11, R_VSRC(71), 59

    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 48)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(36)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    12, R_VSRC(70), 53
    R4_V_FMAC_F32_E32    12, R_VSRC(71), 49
    R4_V_CVT_F32_I32_E32 53, R_VSRC(37)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    13, R_VSRC(70), 53
    R4_V_FMAC_F32_E32    13, R_VSRC(71), 51

    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_I32_E32 53, R_VSRC(38)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    14, R_VSRC(70), 53
    R4_V_FMAC_F32_E32    14, R_VSRC(71), 57
    R4_V_CVT_F32_I32_E32 53, R_VSRC(39)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    15, R_VSRC(70), 53
    R4_V_FMAC_F32_E32    15, R_VSRC(71), 59
%endmacro

; Issue the global loads of one K=128 half into the prefetch registers, then advance the pointers:
;   X: q_x -> v[64:67] (all waves), (d_x, s_x) -> v[68:69] (waves 0..1)
;   W (offsets from the super-block base: v4 = row, v5 = row + 16 + k_half*8 (qh), v20 = row + 48 + k_half*8 (qs)):
;     qs of the two groups of this half -> v96..103, qh -> v104..107, header (d|dmin, scales[12]) -> v108..111
;   %1 = h (0/1): half of the super-block; the W pointer moves to the next super-block after h = 1
%macro GEMM_ISSUE_LOADS 1
    R4_GLOBAL_LOAD_B128  64, 6, 8, 0
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%no_dxsx
    R4_GLOBAL_LOAD_B64   68, 7, 8, 0
%%no_dxsx:
    R4_GLOBAL_LOAD_B128  108, 4, 6, 0
    R4_GLOBAL_LOAD_B64   104, 5, 6, 0
    R4_GLOBAL_LOAD_B64   106, 5, 6, 16
    R4_GLOBAL_LOAD_B64   96, 20, 6, (2 * (%1)) * 32
    R4_GLOBAL_LOAD_B64   98, 20, 6, (2 * (%1)) * 32 + 16
    R4_GLOBAL_LOAD_B64   100, 20, 6, (2 * (%1) + 1) * 32
    R4_GLOBAL_LOAD_B64   102, 20, 6, (2 * (%1) + 1) * 32 + 16
%if (%1) == 1
    R4_S_ADD_CO_U32      6, 6, 19                   ; W_ptr += 176 (next super-block)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%endif
    R4_S_ADD_CO_U32      8, 8, 20                   ; X_ptr += 160
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
%endmacro

; One K=128 half of the main loop: the data of this half has been loaded (v64..69, v96..111); stage X, copy the weights
; away, prefetch the next half, then 4 sub-block steps.
%macro Q5_HALF 1
    R4_S_WAIT_LOADCNT    0

    R4_DS_STORE_B128     1, 64, 0
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%no_dxsx_st
    R4_DS_STORE_B64      16, 68, 0
%%no_dxsx_st:
%assign _i 0
%rep 16
    R4_V_MOV_B32_E32     (112 + _i), R_VSRC(96 + _i) ; loaded qs / qh / header -> working registers
%assign _i _i + 1
%endrep
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

%if (%1) == 0
    GEMM_ISSUE_LOADS     1                          ; the second half of this super-block
%else
    R4_S_ADD_CO_U32      33, 18, R_IMM(1)           ; prefetch the next super-block (not past the last one)
    R4_S_CMP_LT_U32      33, 17
    R4_S_CBRANCH_SCC0    %%no_pf
    GEMM_ISSUE_LOADS     0
%%no_pf:
%endif

    R4_V_CVT_F32_F16_E32 72, R_VSRC(124)            ; d
    R4_V_LSHRREV_B32_E32 73, R_IMM(16), 124
    R4_V_CVT_F32_F16_E32 73, R_VSRC(73)             ; dmin
%ifndef GEMM_NO_MATH
    WMMA_Q5_STEP         0, (%1)
    WMMA_Q5_STEP         1, (%1)
    WMMA_Q5_STEP         2, (%1)
    WMMA_Q5_STEP         3, (%1)
%endif
    R4_S_BARRIER
%endmacro

; 64-byte HSA Kernel Descriptor: entry=256, kernarg=48, lds=2560, vgprs=64, rsrc2=0x80
RDNA4_KERNEL_DESC 256, 56, 2560, 128, 0, 0x80
times (256 - 64) db 0

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B64        12, 0, 32                  ; s12=y_stride, s13=x_stride
    R4_S_LOAD_B64        22, 0, 40                  ; s22=n_tiles, s23=x_gstride
    R4_S_LOAD_B64        36, 0, 48                  ; s36=y_gstride (s37 = pad)
    R4_S_WAIT_KMCNT      0

    ; --- Token-tile split: s2 = row block, s45 = first tile of this WG, s22 = number of tiles of this WG ---
    R4_S_LSHL_B32        46, R_IMM(1), 37           ; S = 1 << shift
    R4_S_SUB_CO_U32      47, 46, R_IMM(1)           ; S - 1
    R4_S_AND_B32         48, 2, 47                  ; split index
    R4_S_LSHR_B32        2, 2, 37                   ; row block
    R4_S_ADD_CO_U32      49, 22, 47
    R4_S_LSHR_B32        49, 49, 37                 ; tiles per split = ceil(n_tiles / S)
    R4_S_MUL_I32         45, 48, 49                 ; first tile
    R4_S_CMP_LT_U32      45, 22
    R4_S_CBRANCH_SCC1    .has_tiles
    R4_S_ENDPGM
.has_tiles:
    R4_S_SUB_CO_U32      50, 22, 45                 ; tiles left
    R4_S_CMP_LT_U32      50, 49
    R4_S_CBRANCH_SCC0    .full_split
    R4_S_MOV_B32         49, 50
.full_split:
    R4_S_MUL_I32         51, 45, 23                 ; first tile x x_gstride ...
    R4_S_LSHL_B32        51, 51, R_IMM(2)           ; ... x 4 groups per tile = X byte offset of the first tile
    R4_S_ADD_CO_U32      8, 8, 51
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MUL_I32         52, 45, 36
    R4_S_LSHL_B32        52, 52, R_IMM(2)           ; Y byte offset of the first tile
    R4_S_ADD_CO_U32      4, 4, 52
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MOV_B32         22, 49                     ; tiles of this WG

    R4_S_MUL_I32         35, 12, R_IMM(3)           ; s35 = 3 * y_stride
    R4_S_SUB_CO_U32      35, 36, 35                 ; s35 = y_gstride - 3 * y_stride (step across a group border)

    ; --- Wave & row geometry ---
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0            ; v55 = tid >> 5 (wave 0..3)
    R4_V_READFIRSTLANE_B32 14, 55                   ; s14 = wave_id (0..3)
    R4_S_LSHL_B32        15, 2, R_IMM(6)            ; s15 = tgid_x * 64
    R4_S_LSHL_B32        28, 14, R_IMM(4)           ; s28 = wave_id * 16
    R4_S_ADD_CO_U32      15, 15, 28                 ; s15 = row_base = tgid_x*64 + wave_id*16

    ; w_row_stride = (K / 256) * 176
    R4_S_LSHR_B32        16, 11, R_IMM(8)
    R4_S_MOV_B32_LIT     21, 176
    R4_S_MUL_I32         16, 16, 21                 ; s16 = w_row_stride
    R4_S_LSHR_B32        17, 11, R_IMM(8)           ; s17 = k_iters = K / 256 (super-blocks; 2 K=128 halves each)

    ; (W_ptr stays at the tensor base: each lane adds min(row_base + col, M - 1) * w_row_stride, see v_w_d_off below)

    ; Constants
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = k_idx = 0
    R4_S_MOV_B32_LIT     19, 176                    ; one Q5_K super-block of W
    R4_S_MOV_B32_LIT     20, 160                    ; 4 * 40B per K=128 half for X
    R4_S_MOV_B32_LIT     25, 0xBF800000             ; -1.0f
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0x10101010

    ; --- Precompute per-lane addressing ---
    ; v54 = lane = tid & 31, v55 = col = lane & 15, v17 = k_half = lane >> 4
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

    ; v3 = v_lds_ld_dx = 2048 + k_half * 64
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 17
    R4_V_MOV_B32_LIT     54, 2048
    R4_V_ADD_NC_U32_E32  3, R_VSRC(54), 3

    ; v4 = v_w_hdr_off = min(row_base + col, M - 1) * w_row_stride
    R4_S_SUB_CO_U32      53, 10, R_IMM(1)           ; s53 = M - 1
    R4_V_MOV_B32_E32     4, 10                      ; v4 = M
    R4_V_ADD_NC_U32_E32  56, 15, 55                 ; v56 = row_base + col
    R4_V_CMP_LT_U32_E32  R_VSRC(56), 4              ; vcc = row < M
    R4_V_CNDMASK_B32_E32 56, 53, 56                 ; row >= M ? M - 1 : row
    R4_S_MOV_B32         90, S_VCC_LO               ; s90 = lane mask: row_base + col < M (the padded columns must not be stored)
    R4_V_MUL_LO_U32      4, R_VSRC(56), 16
    ; v5 = v_w_qh_off = v4 + 16 + k_half * 8,  v20 = v_w_qs_off = v4 + 48 + k_half * 8
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  54, R_IMM(16), 54
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54
    R4_V_ADD_NC_U32_E32  54, R_IMM(32), 54
    R4_V_ADD_NC_U32_E32  20, R_VSRC(4), 54

    ; Cooperative X q_x load addressing (all 128 threads):
    ;   tok_q = tid >> 3 (0..15), kb_q = (tid >> 1) & 3 (0..3), half_q = tid & 1 (0..1)
    R4_V_LSHRREV_B32_E32 54, R_IMM(3), 0            ; v54 = tok_q
    R4_V_LSHRREV_B32_E32 55, R_IMM(1), 0
    R4_V_AND_B32_E32     55, R_IMM(3), 55           ; v55 = kb_q
    R4_V_AND_B32_E32     18, R_IMM(1), 0            ; v18 = half_q

    ; v6 = v_x_q_off = tok_q * x_stride + kb_q * 40 + 8 + half_q * 16
    R4_V_LSHRREV_B32_E32 56, R_IMM(2), 54           ; tok_q >> 2 (group)
    R4_V_AND_B32_E32     57, R_IMM(3), 54           ; tok_q & 3
    R4_V_MUL_LO_U32      56, R_VSRC(56), 23         ; group * x_gstride
    R4_V_MUL_LO_U32      57, R_VSRC(57), 13         ; (tok&3) * x_stride
    R4_V_ADD_NC_U32_E32  6, R_VSRC(56), 57
    R4_V_MUL_LO_U32      19, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 18
    R4_V_ADD_NC_U32_E32  19, R_IMM(8), 19
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 19

    ; v1 = v_lds_st_q = half_q * 1024 + kb_q * 256 + tok_q * 16
    R4_V_LSHLREV_B32_E32 1, R_IMM(10), 18
    R4_V_LSHLREV_B32_E32 19, R_IMM(8), 55
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 54
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19

    ; Cooperative X (d_x, s_x) load addressing (Wave 0 & Wave 1: tid = 0..63):
    ;   tok_d = tid >> 2 (0..15), kb_d = tid & 3 (0..3)
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 0            ; v54 = tok_d
    R4_V_AND_B32_E32     55, R_IMM(3), 0            ; v55 = kb_d
    ; v7 = v_x_d_off = tok_d * x_stride + kb_d * 40
    R4_V_LSHRREV_B32_E32 56, R_IMM(2), 54           ; tok_d >> 2 (group)
    R4_V_AND_B32_E32     57, R_IMM(3), 54           ; tok_d & 3
    R4_V_MUL_LO_U32      56, R_VSRC(56), 23
    R4_V_MUL_LO_U32      57, R_VSRC(57), 13
    R4_V_ADD_NC_U32_E32  7, R_VSRC(56), 57
    R4_V_MUL_LO_U32      19, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 19
    ; v16 = v_lds_st_d = 2048 + kb_d * 128 + tok_d * 8
    R4_V_LSHLREV_B32_E32 16, R_IMM(7), 55
    R4_V_LSHLREV_B32_E32 19, R_IMM(3), 54
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 19
    R4_V_MOV_B32_LIT     19, 2048
    R4_V_ADD_NC_U32_E32  16, R_VSRC(19), 16

    ; --- Per-lane Y store offset (constant across tiles): v19 = k_half*8 * y_stride + col*4 ---
    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54          ; col (0..15)
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54           ; k_half (0 or 1)
    R4_V_LSHLREV_B32_E32 17, R_IMM(3), 17           ; tok_base = k_half * 8 (0 or 8)
    R4_V_LSHRREV_B32_E32 17, R_IMM(2), 17           ; group of the first token = tok_base / 4 (0 or 2)
    R4_V_MUL_LO_U32      19, R_VSRC(17), 36         ; * y_gstride
    R4_V_LSHLREV_B32_E32 55, R_IMM(2), 55
    R4_V_ADD_NC_U32_E32  19, R_VSRC(19), 55

    ; y_wave = y_base + row_base * 4 (advanced by 16 * y_stride after every token tile)
    R4_S_LSHL_B32        28, 15, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Save the tile-0 W / X pointers; tile counter s24 = 0
    R4_S_MOV_B32         29, 6
    R4_S_MOV_B32         30, 7
    R4_S_MOV_B32         31, 8
    R4_S_MOV_B32         32, 9
    R4_S_MOV_B32         24, R_IMM(0)

    ; =========================================================================
    ; Token-tile loop: 16 tokens per iteration
    ; =========================================================================
.tile_loop:
    R4_S_MOV_B32         18, R_IMM(0)               ; k_idx = 0
    R4_S_MOV_B32         6, 29                      ; W_ptr back to this WG's first row block
    R4_S_MOV_B32         7, 30
    R4_S_MOV_B32         8, 31                      ; X_ptr = this tile's first token
    R4_S_MOV_B32         9, 32

    ; --- Zero 8 FP32 accumulators v[8:15] ---
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_MOV_B32_E32     12, R_IMM(0)
    R4_V_MOV_B32_E32     13, R_IMM(0)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)

    ; =========================================================================
    ; Main K-loop: one super-block (256 elements) per iteration, software-pipelined:
    ; the loads of iteration i+1 (X tile -> v64..69, W blocks -> v70..81) are issued after iteration i's data is in LDS /
    ; v20..31 and complete while iteration i computes.  Same arithmetic, same order as before.
    ; =========================================================================
    GEMM_ISSUE_LOADS     0                          ; half 0 of super-block 0 of this tile
.k_loop:
    Q5_HALF              0
    Q5_HALF              1
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .k_loop

    ; =========================================================================
    ; Epilogue: coalesced store of Y[tile*16 + 0..15, row_base + col]
    ; =========================================================================
    R4_V_ADD_NC_U32_E32  60, R_IMM(0), 19           ; v60 = store address for this tile
    R4_S_AND_SAVEEXEC_B32 91, 90                   ; only rows < M store (the GEMV wrote exactly M columns; neighbours in the y row are other outputs)

%assign _r 0
%rep 8
    R4_GLOBAL_STORE_B32  60, (8 + _r), 4, 0
%if _r == 3
    R4_V_ADD_NC_U32_E32  60, 35, 60                 ; v60 += y_gstride - 3 * y_stride (next group)
%elif _r < 7
    R4_V_ADD_NC_U32_E32  60, 12, 60                 ; v60 += y_stride
%endif
%assign _r _r + 1
%endrep
    R4_S_MOV_B32         S_EXEC_LO, 91              ; restore the full exec mask

    ; Next tile: Y += 16 * y_stride, X += 16 * x_stride
    R4_S_LSHL_B32        28, 36, R_IMM(2)           ; 4 groups = 16 tokens
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        28, 23, R_IMM(2)
    R4_S_ADD_CO_U32      31, 31, 28
    R4_S_ADD_CO_CI_U32   32, 32, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_LT_U32      24, 22
    R4_S_CBRANCH_SCC1    .tile_loop

    R4_S_ENDPGM
