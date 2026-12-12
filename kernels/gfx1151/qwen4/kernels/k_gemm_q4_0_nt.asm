; ============================================================================
; qwen4/kernels/k_gemm_q4_0_nt.asm - RDNA3.5 (gfx1151) Wave32 Q4_0 x Q8_1 GEMM for N tokens (prefill)
;
; Y[N, M] = X_q8_1[N, K] @ W_q4_0[M, K]^T, N = 16 * n_tiles, via v_wmma_i32_16x16x16_iu8.
; This is k_gemv_q4_0_b16_wmma (hardware-verified: 16 tokens x 64 rows per workgroup, one
; Q4_0 block = 2 WMMA steps, X tile shared through LDS) with ONE addition: each workgroup loops
; over all n_tiles token tiles, so a workgroup's 64 weight rows are fetched from DRAM once and
; re-read from L2 for the remaining tiles.  Per-tile arithmetic is bit-identical to the 16-token
; kernel (same instruction sequence, same accumulation order).
;
; Kernarg (56B, same as the 16-token kernel plus n_tiles and group strides):
;   +0x00: u64 y_base       (float[N, M], row stride = y_stride bytes)
;   +0x08: u64 W_q4_0       (Q4_0 [M, K], row stride = (K/32)*18 bytes)
;   +0x10: u64 x_q8_1_base  (Q8_1 [N, K], row stride = x_stride bytes)
;   +0x18: u32 M            (M % 64 == 0)
;   +0x1C: u32 K            (K % 128 == 0)
;   +0x20: u32 y_stride     (bytes between Y tokens, e.g. M * 4)
;   +0x24: u32 x_stride     (bytes between X tokens, e.g. (K / 32) * 40)
;   +0x28: u32 n_tiles      (N / 16, >= 1)
;   +0x2C: u32 x_gstride    (bytes between 4-token X groups; 4 * x_stride = contiguous)
;   +0x30: u32 y_gstride    (bytes between 4-token Y groups; 4 * y_stride = contiguous)
;   +0x34: u32 split_shift  (S = 2^split_shift workgroups share one 64-row block, each doing ceil(n_tiles/S) consecutive token tiles;
;                        0 = one workgroup walks all tiles).  Workgroup w -> row block w >> shift, split w & (S-1).
;   Token t of the whole batch sits at base + (t >> 2) * gstride + (t & 3) * stride, so activations
;   kept as consecutive 4-token groups (the B=4 engine layout) can be fed without copying.
;
; Launch: block_x = 128 (4 Wave32s = 64 output rows / WG), grid_x = (M / 64) * S * 128, lds_bytes = 5120
;
; Two 16-token tiles per pass over the weights (0093): the loop body handles tiles (2i, 2i+1) with the same W registers -
; each Q4_0 block is fetched and nibble-unpacked once for both tiles (the weight loads were the bound: 18-byte block stride
; => every load instruction touches 16 cache lines for 8..16 useful bytes each).  An odd last tile is computed twice and its
; second copy is not stored.  Per-element arithmetic and accumulation order are unchanged: bit-identical output.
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
; One Q4_0 x Q8_1 block (32 elements, 16 rows x 16 tokens) via 2x WMMA, for TWO token tiles sharing the unpacked weights:
;   %1 = kb (0..3)
;   %2 = v_dw (u16 fp16 scale VGPR, 20..23)
;   %3 = v_qs (base of 2 VGPRs holding 8B qs, 24/26/28/30)
; Tile 0: LDS at +0, accumulators v8..15; tile 1: LDS at +2560, accumulators v88..95.
; ----------------------------------------------------------------------------
%macro Q4_A_LOADS 2                         ; kb, lds_off
    R35_DS_LOAD_A       0, 2, ((%1) * 256 + (%2))
    R35_DS_LOAD_A       1, 2, (1024 + (%1) * 256 + (%2))
%endmacro

%macro Q4_UNPACK 2                          ; v_dw, v_qs
    ; Unpack W nibbles -> B_lo (v[44:45]) & B_hi (v[46:47]) + cvt d_w -> fp32 (v52)
    R4_V_AND_B32_E32     44, 26, (%2)
    R4_V_AND_B32_E32     45, 26, ((%2) + 1)
    R4_V_LSHRREV_B32_E32 46, R_IMM(4), (%2)
    R4_V_LSHRREV_B32_E32 47, R_IMM(4), ((%2) + 1)
    R4_V_AND_B32_E32     46, 26, 46
    R4_V_AND_B32_E32     47, 26, 47
    R4_V_CVT_F32_F16_E32 52, R_VSRC(%1)
%endmacro

%macro Q4_TILE 3                            ; kb, first accumulator (8 VGPRs), lds_off (A loads already issued)
    R4_S_WAIT_DSCNT      0

    ; 2x K=16 WMMA -> v[32:39] = exact 32-elem int32 dot products for 16 rows x 16 tokens!
    ; Prefetch Pair 0 (v[48:51]) & Pair 1 (v[56:59]) during WMMAs!
    R35_WMMA_I8 32, 0, R_VSRC(44), R_IMM(0)
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 0 + (%3))
    R35_WMMA_I8 32, 1, R_VSRC(46), R_VSRC(32)
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 16 + (%3))

    ; Double-buffered (d_x, s_x) dequantize & accumulate (zero LDS stalls!):
    ; Pair 0: r = 0, 1 (wait for Pair 0 while Pair 1 stays in flight)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(32)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    53, 27, 49
    R4_V_FMAC_F32_E32    ((%2) + 0), R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(33)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    53, 27, 51
    R4_V_FMAC_F32_E32    ((%2) + 1), R_VSRC(52), 53

    ; Issue Pair 2 into v[48:51], consume Pair 1 from v[56:59]
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 32 + (%3))
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(34)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    53, 27, 57
    R4_V_FMAC_F32_E32    ((%2) + 2), R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(35)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    53, 27, 59
    R4_V_FMAC_F32_E32    ((%2) + 3), R_VSRC(52), 53

    ; Issue Pair 3 into v[56:59], consume Pair 2 from v[48:51]
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 48 + (%3))
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(36)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    53, 27, 49
    R4_V_FMAC_F32_E32    ((%2) + 4), R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(37)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    53, 27, 51
    R4_V_FMAC_F32_E32    ((%2) + 5), R_VSRC(52), 53

    ; Consume Pair 3 from v[56:59]
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_I32_E32 53, R_VSRC(38)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    53, 27, 57
    R4_V_FMAC_F32_E32    ((%2) + 6), R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(39)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    53, 27, 59
    R4_V_FMAC_F32_E32    ((%2) + 7), R_VSRC(52), 53
%endmacro

%macro WMMA_Q4_STEP 4                       ; kb, v_dw, v_qs, (unused)
    Q4_A_LOADS           %1, 0
    Q4_UNPACK            %2, %3             ; VALU work while tile 0's A fragments land
    Q4_TILE              %1, 8, 0
    Q4_A_LOADS           %1, 2560
    Q4_TILE              %1, 88, 2560
%endmacro

; Issue the global loads of one K=128 iteration into the prefetch registers, then advance both pointers:
;   X: q_x -> v[64:67] (all waves), (d_x, s_x) -> v[68:69] (waves 0..1), tile 1: v[82:85] / v[86:87]; W: d_w -> v70..73, qs -> v[74:81]
%macro GEMM_ISSUE_LOADS 0
    R4_GLOBAL_LOAD_B128  64, 6, 8, 0
    R4_GLOBAL_LOAD_B128  82, 61, 8, 0               ; tile 1 (v61 = v6 + tile stride, or v6 for an odd last tile)
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    %%no_dxsx
    R4_GLOBAL_LOAD_B64   68, 7, 8, 0
    R4_GLOBAL_LOAD_B64   86, 62, 8, 0
%%no_dxsx:
%ifndef GEMM_NO_WLOAD                           ; timing experiments only (-DGEMM_NO_WLOAD / -DGEMM_NO_MATH): wrong results
    R4_GLOBAL_LOAD_U16   70, 4, 6, 0
    R4_GLOBAL_LOAD_B64   74, 5, 6, 0
    R4_GLOBAL_LOAD_U16   71, 4, 6, 18
    R4_GLOBAL_LOAD_B64   76, 5, 6, 18
    R4_GLOBAL_LOAD_U16   72, 4, 6, 36
    R4_GLOBAL_LOAD_B64   78, 5, 6, 36
    R4_GLOBAL_LOAD_U16   73, 4, 6, 54
    R4_GLOBAL_LOAD_B64   80, 5, 6, 54
%endif
    R4_S_ADD_CO_U32      6, 6, 19                   ; W_ptr += 72
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20                   ; X_ptr += 160
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
%endmacro

; 64-byte HSA Kernel Descriptor: entry=256, kernarg=48, lds=2560, vgprs=64, rsrc2=0x80
RDNA4_KERNEL_DESC 256, 56, 5120, 96, 0, 0x80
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
    R4_S_MUL_I32         16, 16, R_IMM(18)          ; s16 = w_row_stride
    R4_S_LSHR_B32        17, 11, R_IMM(7)           ; s17 = k_iters = K / 128

    ; Advance W_ptr += row_base * w_row_stride
    R4_S_MUL_I32         28, 15, 16
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Constants
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = k_idx = 0
    R4_S_MOV_B32_LIT     19, 72                     ; 4 * 18B/iter for W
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

    ; v4 = v_w_d_off = col * w_row_stride
    R4_V_MUL_LO_U32      4, R_VSRC(55), 16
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
    ; tile 1 of the pair exists iff tile_idx + 1 < tiles; otherwise it re-reads tile 0 (its stores are skipped)
    R4_S_MOV_B32         56, R_IMM(0)
    R4_S_ADD_CO_U32      55, 24, R_IMM(1)
    R4_S_CMP_LT_U32      55, 22
    R4_S_CBRANCH_SCC0    .t1_invalid
    R4_S_LSHL_B32        56, 23, R_IMM(2)           ; tile stride = 4 groups * x_gstride
.t1_invalid:
    R4_V_ADD_NC_U32_E32  61, 56, 6
    R4_V_ADD_NC_U32_E32  62, 56, 7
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
%assign _i 88
%rep 8
    R4_V_MOV_B32_E32     _i, R_IMM(0)
%assign _i _i + 1
%endrep

    ; =========================================================================
    ; Main K-loop: 128 elements (4 Q4_0 blocks) per iteration, software-pipelined:
    ; the loads of iteration i+1 (X tile -> v64..69, W blocks -> v70..81) are issued after iteration i's data is in LDS /
    ; v20..31 and complete while iteration i computes.  Same arithmetic, same order as before.
    ; =========================================================================
    GEMM_ISSUE_LOADS                                ; iteration 0 of this tile
.k_loop:
    R4_S_WAIT_LOADCNT    0                          ; this iteration's X and W have landed

    R4_DS_STORE_B128     1, 64, 0
    R4_DS_STORE_B128     1, 82, 2560
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_dxsx_st
    R4_DS_STORE_B64      16, 68, 0
    R4_DS_STORE_B64      16, 86, 2560
.no_dxsx_st:
%assign _i 0
%rep 12
    R4_V_MOV_B32_E32     (20 + _i), R_VSRC(70 + _i) ; W2 -> W (v20..31)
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
    WMMA_Q4_STEP         0, 20, 24, 6
    WMMA_Q4_STEP         1, 21, 26, 4
    WMMA_Q4_STEP         2, 22, 28, 2
    WMMA_Q4_STEP         3, 23, 30, 0
%endif

    R4_S_BARRIER

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .k_loop

    ; =========================================================================
    ; Epilogue: coalesced store of Y[tile*16 + 0..15, row_base + col]
    ; =========================================================================
    R4_V_ADD_NC_U32_E32  60, R_IMM(0), 19           ; v60 = store address for this tile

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

    ; Tile 1 of the pair (skipped when it was only a copy of tile 0)
    R4_S_ADD_CO_U32      55, 24, R_IMM(1)
    R4_S_CMP_LT_U32      55, 22
    R4_S_CBRANCH_SCC0    .skip_t1_store
    R4_S_LSHL_B32        57, 36, R_IMM(2)           ; 4 groups = 16 tokens of Y
    R4_V_ADD_NC_U32_E32  60, 57, 19
%assign _r 0
%rep 8
    R4_GLOBAL_STORE_B32  60, (88 + _r), 4, 0
%if _r == 3
    R4_V_ADD_NC_U32_E32  60, 35, 60
%elif _r < 7
    R4_V_ADD_NC_U32_E32  60, 12, 60
%endif
%assign _r _r + 1
%endrep
.skip_t1_store:

    ; Next tile pair: Y += 32 * y_stride, X += 32 * x_stride
    R4_S_LSHL_B32        28, 36, R_IMM(3)           ; 8 groups = 32 tokens
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        28, 23, R_IMM(3)
    R4_S_ADD_CO_U32      31, 31, 28
    R4_S_ADD_CO_CI_U32   32, 32, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, R_IMM(2)
    R4_S_CMP_LT_U32      24, 22
    R4_S_CBRANCH_SCC1    .tile_loop

    R4_S_ENDPGM
