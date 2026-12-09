; ============================================================================
; qwen4-exl3/kernels/k_exl3_i8_k4_b8.asm - RDNA4 (gfx1201) Fused EXL3-INT8 K=4
; Dense Trellis Matvec (B = 1..8 via n_tok, WMMA B-fragment tile layout,
; mul24 = 0x00DCD12D, fused on-the-fly H_128(x * suh) -> LDS + fdot2 + FWHT128
; + svh + adaptive Split-K!)
;
; Kernarg (80B, identical ABI to k_exl3_k8_b8.asm):
;   +0x00: u64 y_f32            (f32[B, N], stride y_stride_bytes)
;   +0x08: u64 trellis          (u16[K/16, N/16, 64], EXL3-INT8 K=4 layout)
;   +0x10: u64 x_f32            (f32[B, K], unrotated, stride K*4 bytes)
;   +0x18: u64 svh_fp16         (fp16[N])
;   +0x20: u32 N                (multiple of 128)
;   +0x24: u32 K                (multiple of 128)
;   +0x28: u32 y_stride_bytes   (e.g. N*4)
;   +0x2C: u32 n_tok            (1..8)
;   +0x30: u32 nb_mask          ((N/128) - 1)
;   +0x34: u32 nb_shift         (log2(N/128))
;   +0x38: u32 kb_per_split     ((K/128) / split_k)
;   +0x3C: u32 split_out_stride (bytes between splits, 0 if split_k==1)
;   +0x40: u64 suh_fp16         (fp16[K])
;   +0x48: u64 reserved
;
; Launch: block_x = 256, grid_x = (N / 128) * split_k * 256, lds_bytes = 4096
; VGPRs: 48 (v0..v47)
; ============================================================================
bits 64
%include "../../../../toolchain/rdna4_gfx12.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 80, 4096, 48, 0, 0x80
times (256 - 64) db 0

; Exact EXL3-INT8 (mul24 = 0x00DCD12D) K=4 pair decode -> f16x2(q0, q1) in [-128, 127]
; Uses: s24 = 0x00DCD12D, v44 = 0x00019003, v45 = 0xE480E480 (-1152.0f16)
; Clobbers: v28, v29
%macro DECODE_PAIR_I8_K4 2          ; v_dst, v_u
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), %2
    R4_V_BFE_U32         29, R_VSRC(%2), R_IMM(12), R_IMM(16)
    R4_V_MUL_U32_U24_E32 28, 24, 28
    R4_V_MUL_U32_U24_E32 29, 24, 29
    R4_V_SAD_U8          28, R_VSRC(28), R_IMM(0), R_VSRC(44)
    R4_V_SAD_U8          29, R_VSRC(29), R_IMM(0), R_VSRC(44)
    R4_V_LSHRREV_B32_E32 28, R_IMM(2), 28
    R4_V_LSHRREV_B32_E32 29, R_IMM(2), 29
    R4_V_LSHL_OR_B32     %1, R_VSRC(29), R_IMM(16), R_VSRC(28)
    R4_V_PK_ADD_F16      %1, R_VSRC(%1), R_VSRC(45)
%endmacro

%macro DOT_TILE_1TOK 2              ; v_acc, v_xbase (4 consecutive VGPRs)
    R4_V_DOT2_F32_F16    %1, R_VSRC(24), R_VSRC(%2 + 0), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %1, R_VSRC(25), R_VSRC(%2 + 1), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %1, R_VSRC(26), R_VSRC(%2 + 2), R_VSRC(%1)
    R4_V_DOT2_F32_F16    %1, R_VSRC(27), R_VSRC(%2 + 3), R_VSRC(%1)
%endmacro

; Scratch-safe FWHT128 on v24..v27 (preserves v8..v15, uses v28..v34 + v39=(lane^16)*4)
%macro FWHT_DPP_SCRATCH 2
    R4_V_MOV_B32_DPP     28, 24, %1
    R4_V_MOV_B32_DPP     29, 25, %1
    R4_V_MOV_B32_DPP     30, 26, %1
    R4_V_MOV_B32_DPP     31, 27, %1
    R4_V_AND_B32_E32     34, R_IMM(%2), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 34
    R4_V_ADD_F32_E32     32, R_VSRC(24), 28
    R4_V_SUB_F32_E32     33, R_VSRC(28), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(25), 29
    R4_V_SUB_F32_E32     33, R_VSRC(29), 25
    R4_V_CNDMASK_B32_E32 25, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(26), 30
    R4_V_SUB_F32_E32     33, R_VSRC(30), 26
    R4_V_CNDMASK_B32_E32 26, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(27), 31
    R4_V_SUB_F32_E32     33, R_VSRC(31), 27
    R4_V_CNDMASK_B32_E32 27, R_VSRC(32), 33
%endmacro

%macro FWHT128_V24_27 0
    R4_V_ADD_F32_E32     28, R_VSRC(24), 25
    R4_V_SUB_F32_E32     29, R_VSRC(24), 25
    R4_V_ADD_F32_E32     30, R_VSRC(26), 27
    R4_V_SUB_F32_E32     31, R_VSRC(26), 27
    R4_V_ADD_F32_E32     24, R_VSRC(28), 30
    R4_V_ADD_F32_E32     25, R_VSRC(29), 31
    R4_V_SUB_F32_E32     26, R_VSRC(28), 30
    R4_V_SUB_F32_E32     27, R_VSRC(29), 31
    FWHT_DPP_SCRATCH     0x00B1, 1
    FWHT_DPP_SCRATCH     0x004E, 2
    FWHT_DPP_SCRATCH     0x0164, 4
    FWHT_DPP_SCRATCH     0x0168, 8
    R4_DS_BPERMUTE_B32   28, 39, 24
    R4_DS_BPERMUTE_B32   29, 39, 25
    R4_DS_BPERMUTE_B32   30, 39, 26
    R4_DS_BPERMUTE_B32   31, 39, 27
    R4_S_WAIT_DSCNT      0
    R4_V_AND_B32_E32     34, R_IMM(16), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 34
    R4_V_ADD_F32_E32     32, R_VSRC(24), 28
    R4_V_SUB_F32_E32     33, R_VSRC(28), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(25), 29
    R4_V_SUB_F32_E32     33, R_VSRC(29), 25
    R4_V_CNDMASK_B32_E32 25, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(26), 30
    R4_V_SUB_F32_E32     33, R_VSRC(30), 26
    R4_V_CNDMASK_B32_E32 26, R_VSRC(32), 33
    R4_V_ADD_F32_E32     32, R_VSRC(27), 31
    R4_V_SUB_F32_E32     33, R_VSRC(31), 27
    R4_V_CNDMASK_B32_E32 27, R_VSRC(32), 33
%endmacro

%macro FWHT_DPP_STAGE 2
    R4_V_MOV_B32_DPP     12, 4, %1
    R4_V_MOV_B32_DPP     13, 5, %1
    R4_V_MOV_B32_DPP     14, 6, %1
    R4_V_MOV_B32_DPP     15, 7, %1
    R4_V_AND_B32_E32     20, R_IMM(%2), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20
    R4_V_ADD_F32_E32     16, R_VSRC(4),  12
    R4_V_SUB_F32_E32     17, R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(5),  13
    R4_V_SUB_F32_E32     17, R_VSRC(13), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(6),  14
    R4_V_SUB_F32_E32     17, R_VSRC(14), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(7),  15
    R4_V_SUB_F32_E32     17, R_VSRC(15), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(16), 17
%endmacro

    ; --- Load kernargs (Split-K: tgid_x = split_id * (N/128) + nb) ---
    R4_S_MOV_B32         36, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=trellis, s[8:9]=x_f32, s[10:11]=svh
    R4_S_LOAD_B128       12, 0, 32                  ; s12=N, s13=K, s14=y_stride, s15=n_tok
    R4_S_LOAD_B128       32, 0, 48                  ; s32=nb_mask, s33=nb_shift, s34=kb_per_split, s35=split_out_stride
    R4_S_LOAD_B64        38, 0, 64                  ; s[38:39]=suh_fp16
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         2,  36, 32                 ; s2  = nb
    R4_S_LSHR_B32        36, 36, 33                 ; s36 = split_id
    R4_S_MUL_I32         37, 36, 34                 ; s37 = kb_start

    ; --- Lane & wave geometry ---
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0            ; v2 = wave (0..7)
    R4_V_READFIRSTLANE_B32 16, 2                    ; s16 = wave (0..7)

    ; Native K=4 trellis [K/16, N/16, 64] u16 (128B per 16x16 tile):
    ;   k_stride_bytes = (N/16)*128 = N*8
    ;   T_ptr(kt=kb_start*8, nt=nb*8+wave) = trellis + (kb_start*8)*k_stride + nb*1024 + wave*128
    R4_S_LSHL_B32        22, 12, R_IMM(3)           ; s22 = k_stride_bytes = N * 8
    R4_S_LSHL_B32        18, 37, R_IMM(3)           ; kb_start * 8
    R4_S_MUL_I32         18, 18, 22
    R4_S_LSHL_B32        19, 2,  R_IMM(10)          ; nb * 1024
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_LSHL_B32        19, 16, R_IMM(7)           ; wave * 128
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      6,  6,  18
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_MOV_B32         17, 34                     ; s17 = kb_per_split

    ; Advance x_f32 pointer: x_f32 + wave * (K * 4) + kb_start * 512
    R4_S_LSHL_B32        20, 13, R_IMM(2)
    R4_S_MUL_I32         21, 16, 20
    R4_S_LSHL_B32        18, 37, R_IMM(9)
    R4_S_ADD_CO_U32      21, 21, 18
    R4_S_ADD_CO_U32      8,  8,  21
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; Advance suh_fp16 pointer: suh_fp16 + kb_start * 256
    R4_S_LSHL_B32        18, 37, R_IMM(8)
    R4_S_ADD_CO_U32      38, 38, 18
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     24, 0x00DCD12D             ; EXL3-INT8 mul24
    R4_S_MOV_B32_LIT     28, 512                    ; x_f32 kb step
    R4_S_MOV_B32_LIT     29, 256                    ; suh_fp16 kb step
    R4_S_MOV_B32_LIT     30, 0x3DB504F3             ; kHadScale = 1/sqrt(128)
    R4_V_MOV_B32_LIT     44, 0x00019003             ; (0x6400 << 2) + 3
    R4_V_MOV_B32_LIT     45, 0xE480E480             ; -1152.0f16 x 2

    ; Precompute lane offsets
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 1            ; v3 = lane * 4 (trellis b32 off)
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 1            ; v43 = lane * 8 (suh/svh b64 off)
    R4_V_ADD_NC_U32_E32  4,  R_IMM(31), 1
    R4_V_AND_B32_E32     4,  R_IMM(31), 4
    R4_V_LSHLREV_B32_E32 4,  R_IMM(2), 4            ; v4 = ((lane + 31) & 31) * 4 (bpermute w0)
    R4_S_LSHL_B32        23, 16, R_IMM(8)           ; wave * 256
    R4_V_ADD_NC_U32_E32  42, 23, 43                 ; v42 = wave * 256 + lane * 8 (LDS xh store)
    R4_V_AND_B32_E32     5,  R_IMM(16), 1           ; v5 = (lane >> 4) * 16 (0 for 0..15, 16 for 16..31)
    R4_V_XOR_B32_E32     39, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 39, R_IMM(2), 39           ; v39 = (lane ^ 16) * 4 (FWHT m=16 & K-red)
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 1            ; v40 = lane * 16 (x_f32 / y_f32 b128 off)

    ; Zero 8 accumulators: v8..v15 (1 col per lane, tok 0..7)
%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         26, R_IMM(0)

.kb_loop:
    ; On-the-fly H_128(x_f32[t] * suh_fp16) -> fp16 -> LDS[t*256]
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .skip_xh_ld
    R4_GLOBAL_LOAD_B128  24, 40, 8,  0
    R4_GLOBAL_LOAD_B64   28, 43, 38, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    FWHT128_V24_27

    R4_V_MUL_F32_E32     24, 30, 24
    R4_V_MUL_F32_E32     25, 30, 25
    R4_V_MUL_F32_E32     26, 30, 26
    R4_V_MUL_F32_E32     27, 30, 27
    R4_V_CVT_PK_RTZ_F16_F32_E32 28, R_VSRC(24), 25
    R4_V_CVT_PK_RTZ_F16_F32_E32 29, R_VSRC(26), 27
    R4_DS_STORE_B64      42, 28, 0
.skip_xh_ld:
    ; Prefetch first K=4 trellis tile (v47=w1) while syncing LDS
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, 29
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)

    R4_S_MOV_B32         27, R_IMM(0)               ; kt_sub = 0..7
    R4_V_MOV_B32_E32     41, R_VSRC(5)              ; v41 = (lane >> 4) * 16

.kt_loop:
    R4_S_WAIT_LOADCNT    0

    ; Shuffle w0 = bpermute(w1, (lane + 31) & 31) & load tok 0 x[0..7] in parallel!
    R4_DS_BPERMUTE_B32   6, 4, 47
    R4_DS_LOAD_B128      30, 41, 0
    R4_S_WAIT_DSCNT      0

    ; Decode 8 EXL3-INT8 K=4 weights -> v24..v27 (4 f16x2 pairs)
    R4_V_ALIGNBIT_B32    7, R_VSRC(6), R_VSRC(47), R_IMM(12)
    DECODE_PAIR_I8_K4    24, 7
    R4_V_ALIGNBIT_B32    7, R_VSRC(6), R_VSRC(47), R_IMM(4)
    DECODE_PAIR_I8_K4    25, 7
    R4_V_LSHLREV_B32_E32 7, R_IMM(4),  47
    DECODE_PAIR_I8_K4    26, 7
    R4_V_LSHLREV_B32_E32 7, R_IMM(12), 47
    DECODE_PAIR_I8_K4    27, 7

    ; Advance T_ptr and prefetch next tile if kt_sub < 7
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC0    .no_tpf
    R4_GLOBAL_LOAD_B32   47, 3, 6, 0
.no_tpf:

    ; Tok 0
    DOT_TILE_1TOK        8, 30

    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC1    .after_dots

    ; Load tok 1..3 (12 VGPRs: v16..v19, v20..v23, v30..v33)
    R4_DS_LOAD_B128      16, 41, 256
    R4_DS_LOAD_B128      20, 41, 512
    R4_DS_LOAD_B128      30, 41, 768
    R4_S_WAIT_DSCNT      0

    DOT_TILE_1TOK        9,  16
    DOT_TILE_1TOK        10, 20
    DOT_TILE_1TOK        11, 30

    R4_S_CMP_LT_U32      R_IMM(4), 15
    R4_S_CBRANCH_SCC0    .after_dots

    ; Load tok 4..7 (v16..v19, v20..v23, v30..v33, v34..v37)
    R4_DS_LOAD_B128      16, 41, 1024
    R4_DS_LOAD_B128      20, 41, 1280
    R4_DS_LOAD_B128      30, 41, 1536
    R4_DS_LOAD_B128      34, 41, 1792
    R4_S_WAIT_DSCNT      0

    DOT_TILE_1TOK        12, 16
    DOT_TILE_1TOK        13, 20
    DOT_TILE_1TOK        14, 30
    DOT_TILE_1TOK        15, 34

.after_dots:
    R4_V_ADD_NC_U32_E32  41, R_IMM(32), 41
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC1    .kt_loop

    R4_S_BARRIER
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 17
    R4_S_CBRANCH_SCC1    .kb_loop

    ; ========================================================================
    ; Epilogue 1: 2-halfwave K-reduction (lane l + lane l^16) -> 4 KiB LDS
    ; ========================================================================
%assign _t 0
%rep 8
    R4_DS_BPERMUTE_B32   (16 + _t), 39, (8 + _t)
%assign _t (_t + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _t 0
%rep 8
    R4_V_ADD_F32_E32     (8 + _t), R_VSRC(8 + _t), (16 + _t)
%assign _t (_t + 1)
%endrep

    ; Only lanes 0..15 write col = wave * 16 + lane to LDS[tok * 512 + col * 4]
    R4_V_CMP_GT_U32_E32  R_IMM(16), 1               ; 16 > lane?
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lds_skip

    R4_S_LSHL_B32        23, 16, R_IMM(4)           ; wave * 16
    R4_V_ADD_NC_U32_E32  29, 23, 1                  ; wave * 16 + lane
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29           ; byte off (0..508)

%assign _t 0
%rep 8
    R4_DS_STORE_B32      29, (8 + _t), (_t * 512)
%assign _t (_t + 1)
%endrep

.lds_skip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Epilogue 2: wave (0..n_tok-1) = token t -> FWHT128 + kOutScale * svh -> y[t]
    ; ========================================================================
    R4_S_CMP_LT_U32      16, 15
    R4_S_CBRANCH_SCC0    .done

    R4_S_LSHL_B32        23, 16, R_IMM(9)
    R4_V_ADD_NC_U32_E32  29, 23, 40                 ; wave * 512 + lane * 16
    R4_DS_LOAD_B128      4, 29, 0
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     8,  R_VSRC(4), 5
    R4_V_SUB_F32_E32     9,  R_VSRC(4), 5
    R4_V_ADD_F32_E32     10, R_VSRC(6), 7
    R4_V_SUB_F32_E32     11, R_VSRC(6), 7
    R4_V_ADD_F32_E32     4,  R_VSRC(8), 10
    R4_V_ADD_F32_E32     5,  R_VSRC(9), 11
    R4_V_SUB_F32_E32     6,  R_VSRC(8), 10
    R4_V_SUB_F32_E32     7,  R_VSRC(9), 11

    FWHT_DPP_STAGE       0x00B1, 1
    FWHT_DPP_STAGE       0x004E, 2
    FWHT_DPP_STAGE       0x0164, 4
    FWHT_DPP_STAGE       0x0168, 8

    R4_DS_BPERMUTE_B32   12, 39, 4
    R4_DS_BPERMUTE_B32   13, 39, 5
    R4_DS_BPERMUTE_B32   14, 39, 6
    R4_DS_BPERMUTE_B32   15, 39, 7
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     20, R_IMM(16), 1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20
    R4_V_ADD_F32_E32     16, R_VSRC(4),  12
    R4_V_SUB_F32_E32     17, R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(5),  13
    R4_V_SUB_F32_E32     17, R_VSRC(13), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(6),  14
    R4_V_SUB_F32_E32     17, R_VSRC(14), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(16), 17
    R4_V_ADD_F32_E32     16, R_VSRC(7),  15
    R4_V_SUB_F32_E32     17, R_VSRC(15), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(16), 17

    R4_S_LSHL_B32        23, 2, R_IMM(8)
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B64   8, 43, 10, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8
    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9
    R4_V_CVT_F32_F16_E32 8,  R_VSRC(8)
    R4_V_CVT_F32_F16_E32 10, R_VSRC(10)
    R4_V_CVT_F32_F16_E32 9,  R_VSRC(9)
    R4_V_CVT_F32_F16_E32 11, R_VSRC(11)

    ; kOutScale = (1/sqrt(128)) * (4 * 887 / 131072) = 0x3B1CCD0A
    R4_S_MOV_B32_LIT     30, 0x3B1CCD0A
    R4_V_MUL_F32_E32     4,  30, 4
    R4_V_MUL_F32_E32     5,  30, 5
    R4_V_MUL_F32_E32     6,  30, 6
    R4_V_MUL_F32_E32     7,  30, 7
    R4_V_MUL_F32_E32     4,  R_VSRC(8),  4
    R4_V_MUL_F32_E32     5,  R_VSRC(10), 5
    R4_V_MUL_F32_E32     6,  R_VSRC(9),  6
    R4_V_MUL_F32_E32     7,  R_VSRC(11), 7

    R4_S_MUL_I32         25, 16, 14
    R4_S_LSHL_B32        23, 2,  R_IMM(9)
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_MUL_I32         23, 36, 35
    R4_S_ADD_CO_U32      25, 25, 23
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_STORE_B128 40, 4, 4, 0

.done:
    R4_S_ENDPGM
