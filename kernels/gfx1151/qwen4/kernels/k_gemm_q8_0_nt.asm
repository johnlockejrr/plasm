; ============================================================================
; qwen4/kernels/k_gemm_q8_0_nt.asm - RDNA3.5 (gfx1151) Wave32 Q8_0 x Q8_1 GEMM for N tokens (prefill)
;
; Y[N, M] = X_q8_1[N, K] @ W_q8_0[M, K]^T, N = 16 * n_tiles, via v_wmma_i32_16x16x16_iu8.
; Derived from k_gemm_q4_0_nt (same tiling, X staging through LDS, token-tile split, pipelining); the weights
; are already int8, so the nibble unpack disappears: the two K=16 halves of a block are loaded straight into the
; WMMA B operand, and there is no -8 offset term (y += d_w * d_x * int_dot).
;
; Q8_0 block = f16 d + 32 x int8 (34 B).  Weight row r is clamped to M - 1 (so M need not be a multiple of 64: rows
; M..roundup(M,64)-1 recompute row M-1 and write extra Y columns, the caller guarantees y_stride >= 4 * roundup(M, 64)).
;
; Kernarg (56B): { u64 y, u64 W_q8_0, u64 x_q8_1, u32 M, u32 K (% 128 == 0), u32 y_stride, u32 x_stride, u32 n_tiles,
;                  u32 x_gstride, u32 y_gstride, u32 split_shift }   (as k_gemm_q4_0_nt)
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
; One Q8_0 x Q8_1 block (32 elements, 16 rows x 16 tokens) via 2x WMMA:
;   %1 = kb (0..3)   %2 = v_dw (u16 fp16 scale VGPR, 20..23)   %3 = base of 4 VGPRs holding the block's 32 int8 (112 + 4 kb)
; ----------------------------------------------------------------------------
%macro WMMA_Q8_STEP 3
    R35_DS_LOAD_A       0, 2, ((%1) * 256)
    R35_DS_LOAD_A       1, 2, (1024 + (%1) * 256)
    R4_V_CVT_F32_F16_E32 52, R_VSRC(%2)
    R4_S_WAIT_DSCNT      0

    R35_WMMA_I8 32, 0, R_VSRC(%3), R_IMM(0)
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 0)
    R35_WMMA_I8 32, 1, R_VSRC((%3) + 2), R_VSRC(32)
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 16)

    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(32)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    8,  R_VSRC(52), 53
    R4_V_CVT_F32_I32_E32 53, R_VSRC(33)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    9,  R_VSRC(52), 53

    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 32)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(34)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    10, R_VSRC(52), 53
    R4_V_CVT_F32_I32_E32 53, R_VSRC(35)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    11, R_VSRC(52), 53

    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 48)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(36)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    12, R_VSRC(52), 53
    R4_V_CVT_F32_I32_E32 53, R_VSRC(37)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    13, R_VSRC(52), 53

    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_I32_E32 53, R_VSRC(38)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    14, R_VSRC(52), 53
    R4_V_CVT_F32_I32_E32 53, R_VSRC(39)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    15, R_VSRC(52), 53
%endmacro

; Issue the global loads of one K=128 iteration into the prefetch registers, then advance both pointers:
;   X: q_x -> v[64:67] (all waves), (d_x, s_x) -> v[68:69] (waves 0..1); W: d_w -> v70..73, qs -> v[74:81]
%macro GEMM_ISSUE_LOADS 0
    R4_GLOBAL_LOAD_B128  64, 6, 8, 0
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%no_dxsx
    R4_GLOBAL_LOAD_B64   68, 7, 8, 0
%%no_dxsx:
    R4_GLOBAL_LOAD_U16   70, 4, 6, 0
    R4_GLOBAL_LOAD_B64   96, 5, 6, 0                ; block 0: elements 0..15 (this lane's 8), 16..31
    R4_GLOBAL_LOAD_B64   98, 5, 6, 16
    R4_GLOBAL_LOAD_U16   71, 4, 6, 34
    R4_GLOBAL_LOAD_B64   100, 5, 6, 34
    R4_GLOBAL_LOAD_B64   102, 5, 6, 50
    R4_GLOBAL_LOAD_U16   72, 4, 6, 68
    R4_GLOBAL_LOAD_B64   104, 5, 6, 68
    R4_GLOBAL_LOAD_B64   106, 5, 6, 84
    R4_GLOBAL_LOAD_U16   73, 4, 6, 102
    R4_GLOBAL_LOAD_B64   108, 5, 6, 102
    R4_GLOBAL_LOAD_B64   110, 5, 6, 118
    R4_S_ADD_CO_U32      6, 6, 19                   ; W_ptr += 136
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20                   ; X_ptr += 160
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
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

    ; w_row_stride = (K / 32) * 18
    R4_S_LSHR_B32        16, 11, R_IMM(5)
    R4_S_MUL_I32         16, 16, R_IMM(34)          ; s16 = w_row_stride
    R4_S_LSHR_B32        17, 11, R_IMM(7)           ; s17 = k_iters = K / 128

    ; (W_ptr stays at the tensor base: each lane adds min(row_base + col, M - 1) * w_row_stride, see v_w_d_off below)

    ; Constants
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = k_idx = 0
    R4_S_MOV_B32_LIT     19, 136                    ; 4 * 34B/iter for W
    R4_S_MOV_B32_LIT     20, 160                    ; 4 * 40B/iter for X
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0xC1000000             ; -8.0f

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

    ; v4 = v_w_d_off = min(row_base + col, M - 1) * w_row_stride
    R4_S_SUB_CO_U32      53, 10, R_IMM(1)           ; s53 = M - 1
    R4_V_MOV_B32_E32     4, 10                      ; v4 = M
    R4_V_ADD_NC_U32_E32  56, 15, 55                 ; v56 = row_base + col
    R4_V_CMP_LT_U32_E32  R_VSRC(56), 4              ; vcc = row < M
    R4_V_CNDMASK_B32_E32 56, 53, 56                 ; row >= M ? M - 1 : row
    R4_S_MOV_B32         90, S_VCC_LO               ; s90 = lane mask: row_base + col < M (the padded columns must not be stored)
    R4_V_MUL_LO_U32      4, R_VSRC(56), 16
    ; v5 = v_w_q_off = v_w_d_off + 2 + k_half * 8
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  54, R_IMM(2), 54
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54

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
    ; Main K-loop: 128 elements (4 Q4_0 blocks) per iteration, software-pipelined:
    ; the loads of iteration i+1 (X tile -> v64..69, W blocks -> v70..81) are issued after iteration i's data is in LDS /
    ; v20..31 and complete while iteration i computes.  Same arithmetic, same order as before.
    ; =========================================================================
    GEMM_ISSUE_LOADS                                ; iteration 0 of this tile
.k_loop:
    R4_S_WAIT_LOADCNT    0                          ; this iteration's X and W have landed

    R4_DS_STORE_B128     1, 64, 0
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_dxsx_st
    R4_DS_STORE_B64      16, 68, 0
.no_dxsx_st:
%assign _i 0
%rep 4
    R4_V_MOV_B32_E32     (20 + _i), R_VSRC(70 + _i) ; d_w2 -> d_w (v20..23)
%assign _i _i + 1
%endrep
%assign _i 0
%rep 16
    R4_V_MOV_B32_E32     (112 + _i), R_VSRC(96 + _i) ; qs2 -> qs (v112..127)
%assign _i _i + 1
%endrep
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; prefetch iteration i + 1 (not past the last one)
    R4_S_ADD_CO_U32      33, 18, R_IMM(1)
    R4_S_CMP_LT_U32      33, 17
    R4_S_CBRANCH_SCC0    .no_pf
    GEMM_ISSUE_LOADS
.no_pf:

    ; 3. Execute 4x Q4_0 WMMA steps (8x v_wmma_i32_16x16x16_iu8 per K=128!)
%ifndef GEMM_NO_MATH
    WMMA_Q8_STEP         0, 20, 112
    WMMA_Q8_STEP         1, 21, 116
    WMMA_Q8_STEP         2, 22, 120
    WMMA_Q8_STEP         3, 23, 124
%endif

    R4_S_BARRIER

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
