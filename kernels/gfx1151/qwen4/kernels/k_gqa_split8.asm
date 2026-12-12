; ============================================================================
; qwen4/kernels/k_gqa_split8.asm - RDNA3.5 (gfx1151) split-KV GQA stage 1 for PREFILL: 8 query heads per wave
;
; Same job and the same partial-result layout as k_gqa_split.asm (so k_gqa_combine is unchanged), but one wave serves
; all 8 query heads that share a KV head: every K / V row is loaded once for the 8 heads instead of once per head
; (the 16 query heads of Qwen4 share 2 KV heads), and the next position's K / V rows are prefetched while the
; current one is computed.  Per (token, head) the arithmetic is the same online softmax as k_gqa_split.
;
;   grid   : (ntok * 2) << log2_nch waves; tgid = hid8 << log2_nch | chunk, hid8 = tok * 2 + kvh
;            (hid8 * 8 = tok * 16 + kvh * 8 is the first (token, head) id of the wave; its 8 heads are consecutive ids)
;   chunk c covers positions [128*c, min(128*c + 128, seq_len + tok)); an empty chunk writes m = -2^99, l = 0, O = 0.
;
; Kernarg (56B, identical to k_gqa_split.asm):
;   +0x00: u64 part_O   (float[(ntok*16) << log2_nch, 256])
;   +0x08: u64 Q        (float[ntok*16, 256])
;   +0x10: u64 K_cache  (half[max_seq, 2, 256])   layer base
;   +0x18: u64 V_cache  (half[max_seq, 2, 256])
;   +0x20: u64 part_ML  (float[(ntok*16) << log2_nch, 2])   (m, l)
;   +0x28: u32 seq_len  (base; causal length of token t is seq_len + t)
;   +0x2C: f32 scale    (0.0625f)
;   +0x30: u32 log2_nch (>= 2)
; Launch: block_x = 32, grid_x = ((ntok * 2) << log2_nch) * 32, lds_bytes = 0
;
; VGPRs: v0 lane | v3 lane*16 | v32 (lane^16)*4 | v38 lane*8 | v39 0
;        q_j = v[64+8j .. 71+8j] | o_j = v[128+8j .. 135+8j] | m_j = v[192+j] | l_j = v[200+j]
;        kexp v24..31 | vexp v40..47 | kraw v34..37 | vraw v48..51 (F16 conversions only reach v0..v127) | dot_j v[224+j] | bperm_j v[232+j] | tmp v240..243
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

%ifdef KV_F16

; %1 = 8 float destination registers, %2 = 4 raw registers holding 8 packed F16 values
%macro KV_EXP8 2
%assign _kj 0
%rep 4
    R4_V_LSHRREV_B32_E32 (%1 + 1 + 2*_kj), R_IMM(16), (%2 + _kj)
    R4_V_CVT_F32_F16_E32 (%1 + 1 + 2*_kj), R_VSRC(%1 + 1 + 2*_kj)
    R4_V_CVT_F32_F16_E32 (%1 + 2*_kj), R_VSRC(%2 + _kj)
%assign _kj (_kj + 1)
%endrep
%endmacro

RDNA4_KERNEL_DESC 256, 56, 0, 248, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=part_O, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=part_ML, s14=seq_len, s15=scale
    R4_S_LOAD_B64        16, 0, 48                  ; s16=log2_nch
    R4_S_WAIT_KMCNT      0

    ; chunk = tgid & (nch-1), hid8 = tgid >> log2_nch, tok = hid8 >> 1
    R4_S_MOV_B32         17, R_IMM(1)
    R4_S_LSHL_B32        17, 17, 16
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_AND_B32         18, 2, 17                  ; chunk
    R4_S_LSHR_B32        19, 2, 16                  ; hid8
    R4_S_LSHR_B32        20, 19, R_IMM(1)           ; tok
    R4_S_ADD_CO_U32      14, 14, 20                 ; s14 = causal length of this token

    ; position range [s21, s22)
    R4_S_LSHL_B32        21, 18, R_IMM(7)           ; start = chunk * 128
    R4_S_MOV_B32_LIT     22, 128
    R4_S_ADD_CO_U32      22, 22, 21                 ; end = start + 128
    R4_S_CMP_LT_U32      22, 14
    R4_S_CBRANCH_SCC1    .end_ok
    R4_S_MOV_B32         22, 14                     ; end = min(end, causal length)
.end_ok:

    ; Q + hid8 * 8 * 1024
    R4_S_LSHL_B32        23, 19, R_IMM(13)
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    ; first partial index b = (hid8 * 8) << log2_nch | chunk   ->  part_O + b * 1024, part_ML + b * 8
    R4_S_ADD_CO_U32      24, 16, R_IMM(3)
    R4_S_LSHL_B32        25, 19, 24
    R4_S_ADD_CO_U32      25, 25, 18
    R4_S_LSHL_B32        26, 25, R_IMM(10)
    R4_S_ADD_CO_U32      4, 4, 26
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        27, 25, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    ; the next head of the wave is one chunk row (nch partials) further
    R4_S_MOV_B32_LIT     28, 1024
    R4_S_LSHL_B32        28, 28, 16                 ; s28 = 1024 << log2_nch  (part_O step per head)
    R4_S_MOV_B32_LIT     29, 8
    R4_S_LSHL_B32        29, 29, 16                 ; s29 = 8 << log2_nch     (part_ML step per head)
    ; K/V: + start * 1024 (position stride = 2 heads * 256 * 2 B) + kvh * 512
    R4_S_AND_B32         26, 19, R_IMM(1)
    R4_S_LSHL_B32        26, 26, R_IMM(9)
    R4_S_LSHL_B32        27, 21, R_IMM(10)
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MOV_B32_LIT     30, 1024                   ; kv position stride in bytes

    ; lane offsets: v3 = lane*16 (F32 Q/O), v32 = (lane^16)*4 (bpermute), v38 = lane*8 (F16 K/V), v39 = 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_XOR_B32_E32     32, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32
    R4_V_LSHLREV_B32_E32 38, R_IMM(3), 0
    R4_V_MOV_B32_E32     39, R_IMM(0)

    ; Q of the 8 heads
%assign _h 0
%rep 8
    R4_GLOBAL_LOAD_B128  (64 + 8*_h), 3, 6, 0
    R4_GLOBAL_LOAD_B128  (68 + 8*_h), 3, 6, 512
    R4_S_ADD_CO_U32      6, 6, 30                   ; next head's Q row (1024 B further; keeps the immediate offsets small)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%assign _h (_h + 1)
%endrep

    ; m = -2^99, l = 0, O = 0 for the 8 heads
%assign _h 0
%rep 8
    R4_V_MOV_B32_LIT     (192 + _h), 0xF1000000
    R4_V_MOV_B32_E32     (200 + _h), R_IMM(0)
%assign _h (_h + 1)
%endrep
%assign _i 128
%rep 64
    R4_V_MOV_B32_E32     _i, R_IMM(0)
%assign _i (_i + 1)
%endrep

    R4_S_CMP_LT_U32      21, 22
    R4_S_CBRANCH_SCC0    .store_wait                ; empty chunk

    ; K[start], V[start]
    R4_GLOBAL_LOAD_B64   34, 38, 8, 0
    R4_GLOBAL_LOAD_B64   36, 38, 8, 256
    R4_GLOBAL_LOAD_B64   48, 38, 10, 0
    R4_GLOBAL_LOAD_B64   50, 38, 10, 256
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

.t_loop:
    R4_S_WAIT_LOADCNT    0                          ; K[t], V[t] (and Q on the first trip) have landed
    KV_EXP8              24, 34
    KV_EXP8              40, 48

    ; prefetch K[t+1], V[t+1] while t is computed
    R4_S_ADD_CO_U32      31, 21, R_IMM(1)
    R4_S_CMP_LT_U32      31, 22
    R4_S_CBRANCH_SCC0    .no_pf
    R4_GLOBAL_LOAD_B64   34, 38, 8, 0
    R4_GLOBAL_LOAD_B64   36, 38, 8, 256
    R4_GLOBAL_LOAD_B64   48, 38, 10, 0
    R4_GLOBAL_LOAD_B64   50, 38, 10, 256
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
.no_pf:

    ; partial Q_j . K for the 8 heads
%assign _h 0
%rep 8
    R4_V_MUL_F32_E32     (224 + _h), R_VSRC(64 + 8*_h), 24
    R4_V_FMAC_F32_E32    (224 + _h), R_VSRC(65 + 8*_h), 25
    R4_V_FMAC_F32_E32    (224 + _h), R_VSRC(66 + 8*_h), 26
    R4_V_FMAC_F32_E32    (224 + _h), R_VSRC(67 + 8*_h), 27
    R4_V_FMAC_F32_E32    (224 + _h), R_VSRC(68 + 8*_h), 28
    R4_V_FMAC_F32_E32    (224 + _h), R_VSRC(69 + 8*_h), 29
    R4_V_FMAC_F32_E32    (224 + _h), R_VSRC(70 + 8*_h), 30
    R4_V_FMAC_F32_E32    (224 + _h), R_VSRC(71 + 8*_h), 31
%assign _h (_h + 1)
%endrep

    ; wave32 reduction of the 8 dot products (independent chains interleaved)
%assign _c 0
%rep 4
%if _c == 0
%define DPPC 0x00B1
%elif _c == 1
%define DPPC 0x004E
%elif _c == 2
%define DPPC 0x0164
%else
%define DPPC 0x0168
%endif
%assign _h 0
%rep 8
    R4_V_ADD_F32_DPP     (224 + _h), (224 + _h), (224 + _h), DPPC
%assign _h (_h + 1)
%endrep
%undef DPPC
%assign _c (_c + 1)
%endrep
%assign _h 0
%rep 8
    R4_DS_BPERMUTE_B32   (232 + _h), 32, (224 + _h)
%assign _h (_h + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _h 0
%rep 8
    R4_V_ADD_F32_E32     (224 + _h), R_VSRC(224 + _h), (232 + _h)
%assign _h (_h + 1)
%endrep

    ; online softmax + O update, head by head.  The running maximum rarely changes after the first few positions, so the
    ; O / l rescale (alpha != 1) sits behind a branch taken only when some lane's score exceeds its m (any-lane test;
    ; lanes whose m did not change get alpha = exp(0) = 1 exactly, so the result is identical to rescaling every time).
%macro HEAD_UPDATE 1
    R4_V_MUL_F32_E32     (224 + %1), 15, (224 + %1)         ; score = dot * scale
    R4_V_CMP_GT_F32_E32  R_VSRC(224 + %1), (192 + %1)       ; vcc = score > m
    R4_S_CBRANCH_VCCZ    %%no_inc
    R4_V_MAX_NUM_F32_E32 240, R_VSRC(192 + %1), (224 + %1)  ; new_m
    R4_V_SUB_F32_E32     241, R_VSRC(192 + %1), 240
    R4_V_MUL_F32_LIT     241, 0x3FB8AA3B, 241
    R4_V_EXP_F32_E32     241, R_VSRC(241)                   ; alpha
    R4_V_MUL_F32_E32     (200 + %1), R_VSRC(200 + %1), 241
    R4_V_MOV_B32_E32     (192 + %1), R_VSRC(240)
%assign _i 0
%rep 8
    R4_V_MUL_F32_E32     (128 + 8*%1 + _i), R_VSRC(128 + 8*%1 + _i), 241
%assign _i (_i + 1)
%endrep
%%no_inc:
    R4_V_SUB_F32_E32     242, R_VSRC(224 + %1), (192 + %1)
    R4_V_MUL_F32_LIT     242, 0x3FB8AA3B, 242
    R4_V_EXP_F32_E32     242, R_VSRC(242)                   ; p
    R4_V_ADD_F32_E32     (200 + %1), R_VSRC(200 + %1), 242
%assign _i 0
%rep 8
    R4_V_FMAC_F32_E32    (128 + 8*%1 + _i), R_VSRC(242), (40 + _i)
%assign _i (_i + 1)
%endrep
%endmacro
%assign _h 0
%rep 8
    HEAD_UPDATE _h
%assign _h (_h + 1)
%endrep

    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, 22
    R4_S_CBRANCH_SCC1    .t_loop

.store_wait:
    R4_S_WAIT_LOADCNT    0                          ; (empty chunk: the Q loads are still outstanding)
    ; partial O (8 floats per lane) and (m, l) of the 8 heads, one chunk row apart
%assign _h 0
%rep 8
    R4_V_MOV_B32_E32     240, R_VSRC(192 + _h)
    R4_V_MOV_B32_E32     241, R_VSRC(200 + _h)
    R4_GLOBAL_STORE_B64  3, (128 + 8*_h), 4, 0
    R4_GLOBAL_STORE_B64  3, (130 + 8*_h), 4, 8
    R4_GLOBAL_STORE_B64  3, (132 + 8*_h), 4, 512
    R4_GLOBAL_STORE_B64  3, (134 + 8*_h), 4, 520
    R4_GLOBAL_STORE_B64  39, 240, 12, 0
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
%assign _h (_h + 1)
%endrep
    R4_S_ENDPGM

%else
; F32 KV builds do not use this kernel; emit a valid stub.
RDNA4_KERNEL_DESC 256, 56, 0, 8, 0, 0x80
times (256 - 64) db 0
    R4_S_ENDPGM
%endif
