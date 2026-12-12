; ============================================================================
; qwen4/kernels/k_moe_combine.asm - RDNA3.5 (gfx1151) deterministic MoE combine for the large-batch path.
;
;   out[t][c] = sum over slot 0..7 (in this order) of w[t*8+slot] * O[rowmap[t*8+slot]][c]
;
; O is the output of the expert-grouped down GEMM (f32 [padded rows][2048]); rowmap is the pair -> padded row
; map written by k_moe_bin (+0xA000); w is ACT_TOPK_W-style f32 [tok*8].  One workgroup per token, 256 threads,
; each thread owns 8 contiguous columns.  No atomics, fixed summation order -> bit-reproducible.
;
; Kernarg (40 B): { u64 out (f32 [tok][2048]), u64 O, u64 rowmap, u64 w, u32 wextra, u32 oextra }
;   Token t reads its 8 weights at w + ((t>>2) << (7+wextra)) + (t&3)*32 and writes out + ((t>>2) << (15+oextra))
;   + (t&3)*8192 (4-token groups).  wextra = oextra = 0 is the dense layout; the layer-major prefill driver passes
;   wextra = 15 and oextra = 7 (group arenas PF_GRP_SPAN = 2^22 apart).  rowmap is always dense, indexed by t*8+slot.
; Launch: block_x = 256, grid_x = n_tok * 256, lds = 0.
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 88, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5] out, s[6:7] O
    R4_S_LOAD_B128       8, 0, 16                   ; s[8:9] rowmap, s[10:11] w
    R4_S_LOAD_B32        44, 0, 32                  ; s44 = wextra
    R4_S_LOAD_B32        45, 0, 36                  ; s45 = oextra
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        40, 2, R_IMM(5)            ; t*32 bytes (8 pairs): rowmap offset
    R4_S_ADD_CO_U32      8, 8, 40
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHR_B32        46, 2, R_IMM(2)            ; s46 = group = t >> 2
    R4_S_AND_B32         47, 2, R_IMM(3)            ; s47 = t & 3
    R4_S_ADD_CO_U32      44, 44, R_IMM(7)
    R4_S_ADD_CO_U32      45, 45, R_IMM(15)
    R4_S_LSHL_B32        40, 46, 44                 ; group << (7 + wextra)
    R4_S_LSHL_B32        41, 47, R_IMM(5)           ; (t & 3) * 32
    R4_S_ADD_CO_U32      40, 40, 41                 ; w offset (< 2^31)
    R4_S_ADD_CO_U32      10, 10, 40
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B128       12, 8, 0                   ; s12..15 = rowmap slots 0..3
    R4_S_LOAD_B128       16, 8, 16                  ; s16..19 = rowmap slots 4..7
    R4_S_LOAD_B128       20, 10, 0                  ; s20..23 = w slots 0..3
    R4_S_LOAD_B128       24, 10, 16                 ; s24..27 = w slots 4..7

    R4_S_LSHL_B32        41, 46, 45                 ; group << (15 + oextra)
    R4_S_LSHL_B32        42, 47, R_IMM(13)          ; (t & 3) * 8192
    R4_S_ADD_CO_U32      41, 41, 42                 ; out offset
    R4_S_ADD_CO_U32      4, 4, 41
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid * 32
    %assign k 0
    %rep 8
    R4_V_MOV_B32_E32     (8+k), R_IMM(0)
    %assign k k+1
    %endrep
    R4_S_WAIT_KMCNT      0

%assign j 0
%rep 8
    R4_S_LSHL_B32        40, (12+j), R_IMM(13)      ; row * 8192
    R4_S_ADD_CO_U32      42, 6, 40
    R4_S_ADD_CO_CI_U32   43, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (16+8*j), 1, 42, 0
    R4_GLOBAL_LOAD_B128  (20+8*j), 1, 42, 16
%assign j j+1
%endrep
    R4_S_WAIT_LOADCNT    0

%assign j 0
%rep 8
%assign k 0
%rep 8
    R4_V_FMAC_F32_E32    (8+k), (20+j), (16+8*j+k)
%assign k k+1
%endrep
%assign j j+1
%endrep

    R4_GLOBAL_STORE_B64  1, 8, 4, 0
    R4_GLOBAL_STORE_B64  1, 10, 4, 8
    R4_GLOBAL_STORE_B64  1, 12, 4, 16
    R4_GLOBAL_STORE_B64  1, 14, 4, 24
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
