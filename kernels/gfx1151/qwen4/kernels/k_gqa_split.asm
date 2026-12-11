; ============================================================================
; qwen4/kernels/k_gqa_split.asm - RDNA3.5 (gfx1151) split-KV GQA decode, stage 1 (F16 KV cache only)
;
; Flash-decoding: the attention of one (token, head) is split over `nch` chunks of 128 cache positions and every
; chunk is its own wave32, so a 32K-token cache keeps ~250 waves busy per head instead of one.
; Each wave runs the online-softmax loop of k_gqa_gate_fast over its chunk and writes the *unnormalised* partial
; result (m = running max, l = running sum, O[256] = sum p * V) for k_gqa_combine to merge.
;
;   grid   : nhid << log2_nch waves (nhid = ntok * 16, hid = tok*16 + h); tgid = hid << log2_nch | chunk
;   chunk c covers positions [128*c, min(128*c + 128, seq_len + tok)); chunks past the end write m = -2^99, l = 0,
;   O = 0, which the combine kernel treats as "nothing here".
;   lane layout (as k_gqa_gate_fast): lane owns dims lane*4..+3 and 128+lane*4..+3, i.e. 2 x b64 of F16 per row
;
; Kernarg (56B):
;   +0x00: u64 part_O   (float[nhid << log2_nch, 256])
;   +0x08: u64 Q        (float[nhid, 256])
;   +0x10: u64 K_cache  (half[max_seq, 2, 256])   layer base
;   +0x18: u64 V_cache  (half[max_seq, 2, 256])
;   +0x20: u64 part_ML  (float[nhid << log2_nch, 2])   (m, l)
;   +0x28: u32 seq_len  (base; causal length of token t is seq_len + t)
;   +0x2C: f32 scale    (0.0625f)
;   +0x30: u32 log2_nch (>= 2)
; Launch: block_x = 32, grid_x = (nhid << log2_nch) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

%ifdef KV_F16

%macro KV_EXPAND 0
%assign _j 0
%rep 4
    R4_V_LSHRREV_B32_E32 (25 + 2*_j), R_IMM(16), (34 + _j)
    R4_V_CVT_F32_F16_E32 (25 + 2*_j), R_VSRC(25 + 2*_j)
    R4_V_CVT_F32_F16_E32 (24 + 2*_j), R_VSRC(34 + _j)
%assign _j (_j + 1)
%endrep
%endmacro

RDNA4_KERNEL_DESC 256, 56, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=part_O, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=part_ML, s14=seq_len, s15=scale
    R4_S_LOAD_B64        16, 0, 48                  ; s16=log2_nch
    R4_S_WAIT_KMCNT      0

    ; chunk = tgid & (nch-1), hid = tgid >> log2_nch
    R4_S_MOV_B32         17, R_IMM(1)
    R4_S_LSHL_B32        17, 17, 16
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_AND_B32         18, 2, 17                  ; chunk
    R4_S_LSHR_B32        19, 2, 16                  ; hid
    R4_S_LSHR_B32        20, 19, R_IMM(4)           ; tok
    R4_S_ADD_CO_U32      14, 14, 20                 ; s14 = causal length of this token

    ; position range [s21, s22)
    R4_S_LSHL_B32        21, 18, R_IMM(7)           ; start = chunk * 128
    R4_S_MOV_B32_LIT     22, 128
    R4_S_ADD_CO_U32      22, 22, 21                 ; end = start + 128
    R4_S_CMP_LT_U32      22, 14
    R4_S_CBRANCH_SCC1    .end_ok
    R4_S_MOV_B32         22, 14                     ; end = min(end, causal length)
.end_ok:

    ; pointers: Q + hid*1024, part_O + tgid*1024, part_ML + tgid*8
    R4_S_LSHL_B32        23, 19, R_IMM(10)
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        24, 2, R_IMM(10)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        25, 2, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 25
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    ; K/V: + start * 1024 (position stride = 2 heads * 256 * 2 B) + kvh * 512
    R4_S_LSHR_B32        26, 19, R_IMM(3)
    R4_S_AND_B32         26, 26, R_IMM(1)
    R4_S_LSHL_B32        26, 26, R_IMM(9)
    R4_S_LSHL_B32        27, 21, R_IMM(10)
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MOV_B32_LIT     18, 1024                   ; kv position stride in bytes

    ; lane offsets: v3 = lane*16 (F32 Q/O), v32 = (lane^16)*4 (bpermute), v38 = lane*8 (F16 K/V), v39 = 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_XOR_B32_E32     32, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32
    R4_V_LSHLREV_B32_E32 38, R_IMM(3), 0
    R4_V_MOV_B32_E32     39, R_IMM(0)

    R4_GLOBAL_LOAD_B128  8,  3, 6, 0               ; Q[0..255] -> v8..v15
    R4_GLOBAL_LOAD_B128  12, 3, 6, 512

    R4_V_MOV_B32_LIT     1, 0xF1000000              ; m = -2^99
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; l = 0
%assign _i 16
%rep 8
    R4_V_MOV_B32_E32     _i, R_IMM(0)
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_LT_U32      21, 22
    R4_S_CBRANCH_SCC0    .store                     ; empty chunk

.t_loop:
    ; 1. K[t]
    R4_GLOBAL_LOAD_B64   34, 38, 8, 0
    R4_GLOBAL_LOAD_B64   36, 38, 8, 256
    R4_S_WAIT_LOADCNT    0
    KV_EXPAND

    ; 2. partial Q . K
    R4_V_MUL_F32_E32     4, R_VSRC(8),  24
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  25
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 26
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 27
    R4_V_FMAC_F32_E32    4, R_VSRC(12), 28
    R4_V_FMAC_F32_E32    4, R_VSRC(13), 29
    R4_V_FMAC_F32_E32    4, R_VSRC(14), 30
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 31

    ; 3. issue V[t] early
    R4_GLOBAL_LOAD_B64   34, 38, 10, 0
    R4_GLOBAL_LOAD_B64   36, 38, 10, 256

    ; 4. wave32 reduction of the dot product
    R4_V_ADD_F32_DPP     4, 4, 4, 0x00B1
    R4_V_ADD_F32_DPP     4, 4, 4, 0x004E
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0164
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0168
    R4_DS_BPERMUTE_B32   33, 32, 4
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 33

    ; 5. online softmax update
    R4_V_MUL_F32_E32     4, 15, 4                   ; score = dot * scale
    R4_V_MAX_NUM_F32_E32 5, R_VSRC(1), 4            ; new_m
    R4_V_SUB_F32_E32     6, R_VSRC(1), 5
    R4_V_MUL_F32_LIT     6, 0x3FB8AA3B, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)               ; alpha
    R4_V_SUB_F32_E32     7, R_VSRC(4), 5
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; p
    R4_V_MUL_F32_E32     2, R_VSRC(2), 6
    R4_V_ADD_F32_E32     2, R_VSRC(2), 7
    R4_V_MOV_B32_E32     1, R_VSRC(5)

    ; 6. O *= alpha while V[t] arrives
%assign _i 0
%rep 8
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), 6
%assign _i (_i + 1)
%endrep

    ; 7. O += p * V[t]
    R4_S_WAIT_LOADCNT    0
    KV_EXPAND
%assign _i 0
%rep 8
    R4_V_FMAC_F32_E32    (16 + _i), R_VSRC(7), (24 + _i)
%assign _i (_i + 1)
%endrep

    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, 22
    R4_S_CBRANCH_SCC1    .t_loop

.store:
    ; partial O (8 floats per lane) and (m, l)
    R4_V_MOV_B32_E32     40, R_VSRC(1)
    R4_V_MOV_B32_E32     41, R_VSRC(2)
    R4_GLOBAL_STORE_B64  3, 16, 4, 0
    R4_GLOBAL_STORE_B64  3, 18, 4, 8
    R4_GLOBAL_STORE_B64  3, 20, 4, 512
    R4_GLOBAL_STORE_B64  3, 22, 4, 520
    R4_GLOBAL_STORE_B64  39, 40, 12, 0
    R4_S_ENDPGM

%else
; F32 KV builds do not use this kernel (main.asm keeps k_gqa_gate_fast there); emit a valid stub.
RDNA4_KERNEL_DESC 256, 56, 0, 8, 0, 0x80
times (256 - 64) db 0
    R4_S_ENDPGM
%endif
