; ============================================================================
; qwen4/kernels/k_attn_pf_wmma.asm - RDNA3.5 (gfx1151) flash-style PREFILL attention with f16 WMMA   (hand-written, gfx1151 only)
;
; Same job as k_gqa_split8 + k_gqa_combine (causal GQA over the f16 KV cache, then * sigmoid(gate)), in ONE kernel and on the
; matrix units: no split-KV partials, K / V are streamed once per (16 tokens x 4 heads) instead of once per token.
;
;   out[t, h, :] = softmax(scale * K[:n_t, kvh(h)] . q[t, h]) @ V[:n_t, kvh(h)] * sigmoid(gate[t, h, :]),   n_t = seq_len + t
;
; Work split : workgroup = 4 waves = (16 consecutive tokens = one "tile") x (4 query heads of one KV head);
;              wave w = head 4*g + w.  grid_x = tiles * 4 workgroups (tgid = tile * 4 + g, g = 0..3, kvh = g >> 1).
; Per wave   : S^T = K . Q^T (keys x tokens, 16 WMMA of K=16 per 16-key block), per-lane online softmax in the exp2 domain,
;              O^T += Vt . P^T (16 WMMA per block, one per 16 head dims); O^T stays in 128 VGPRs.
;              Lane (r = l & 15, h = l >> 4): token row r; S^T vgpr i = key 2i + h; O^T tile t vgpr i = dim 16t + 2i + h.
; Numerics   : Q rounded to f16 once, P rounded to f16 before the PV product, K / V are the f16 cache values, f32 accumulation
;              and f32 softmax statistics (like llama.cpp's f16 flash attention; ~1e-3 relative vs the f32 kernels).
; LDS (54528 B): Q f16 [4 waves][16 rows][528 B] | K block [16 keys][528 B] | Vt [256 dims][48 B] (slot s = key s, 32 B used).
;              K / V of block kb+1 are fetched into VGPRs while block kb is computed, then stored after a barrier.
;
; Kernarg (56 B):
;   +0x00 u64 out (float[ntok*16, 256])   +0x08 u64 Q (float[ntok*16, 256])   +0x10 u64 K_cache (half[max_seq, 2, 256])
;   +0x18 u64 V_cache                     +0x20 u64 gate (float[ntok*16, 256])
;   +0x28 u32 seq_len   +0x2C f32 scale*log2(e)   +0x30 u32 ntok   +0x34 u32 gstride
;   Token T of out / Q / gate lives at base + (T >> 2) * gstride + (T & 3) * 16384 (rows of 16 heads x 1 KiB): groups of 4 tokens
;   spaced gstride bytes apart, as in the layer-major prefill (gstride = 65536 -> fully contiguous).
; Launch: block_x = 128, grid_x = ((ntok + 15) / 16) * 4 * 128, lds_bytes = 54528
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

; --- ISA macros private to this kernel (names AT_*; do not clash with rdna35_gfx1151.inc / exl3_isa.inc) ---
%macro AT_WMMA_F16 4                        ; vdst(8), vA(8), vB(8), srcC (9-bit: R_VSRC(acc) or R_IMM(0))   v_wmma_f32_16x16x16_f16
    dd (0xCC404000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | ((256 + (%3)) << 9) | (256 + (%2)))
%endmacro
%macro AT_DS_LOAD_B128 3                    ; vdst, vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro
%macro AT_DS_STORE_B128 3                   ; vaddr, vdata, offset16
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro
%macro AT_CVT_PK_RTZ_F16_F32 3              ; vdst, src0 (9-bit; low half), vsrc1 (high half)
    dd ((0x2F << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; --- LDS map ---
%define LDS_Q       0                       ; + wave * 8448 + row * 528
%define LDS_K       33792                   ; 16 keys x 528 B
%define LDS_VT      42240                   ; 256 dims x 48 B
%define LDS_TOTAL   54528

; --- VGPR map ---
%define V_O         0                       ; v0..v127: O^T tile t = v[8t .. 8t+7]
%define V_S         128                     ; v128..v135: S^T / P
%define V_A0        136                     ; K A operand set 0 (8)
%define V_B0        144                     ; Q B operand set 0 (8)
%define V_A1        152
%define V_B1        160
%define V_P         168                     ; P^T B operand (8 dwords)
%define V_VA0       176                     ; Vt A operand set 0 (8)
%define V_VA1       184
%define V_KST       192                     ; K stage (16): 4 x b128
%define V_VST       208                     ; V stage: key a (8) v208..215, key b (8) v216..223
%define V_M         224
%define V_L         225
%define V_ALPHA     226
%define V_NROW      227
%define V_KEY       228                     ; 16 * kb + h
%define V_QA        229                     ; LDS read address of this lane's Q row
%define V_KA        230                     ; LDS read address of this lane's K row
%define V_VTA       231                     ; LDS read address of this lane's Vt row (dim 16t + r)
%define V_KSA       232                     ; LDS store address, K stage
%define V_VSA       233                     ; LDS store address, V stage
%define V_KG        234                     ; global byte offset constant of this thread's K slice
%define V_VG        235                     ; global byte offset constant of this thread's V slice
%define V_T3        236
%define V_SELP_LO   237
%define V_SELP_HI   238
%define V_NEG       239
%define V_T0        240
%define V_T1        241
%define V_T2        242
%define V_MN        243
%define V_PK        244                     ; 244..247
%define V_SELV_LO   248
%define V_SELV_HI   249
%define V_TOK       250                     ; clamped token of this lane
%define V_TID       254
%define V_R         255                     ; lane & 15

RDNA4_KERNEL_DESC 256, 56, LDS_TOTAL, 256, 0, 0x80
times (256 - 64) db 0

    R4_V_MOV_B32_E32     V_TID, R_VSRC(0)
    R4_S_MOV_B32         2, S_TTMP9                 ; (no-op: workgroup id already in s2)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out s[6:7]=Q s[8:9]=K s[10:11]=V
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=gate s14=seq_len s15=scale*log2e
    R4_S_LOAD_B64        16, 0, 48                  ; s16=ntok
    R4_S_WAIT_KMCNT      0
    R35_WMMA_INIT                                   ; s102/s103 = permlanex16 identity selects

    ; ---- scalar geometry ----
    R4_S_LSHR_B32        18, 2, R_IMM(2)            ; s18 = tile
    R4_S_AND_B32         19, 2, R_IMM(3)            ; s19 = g
    R4_S_LSHR_B32        20, 19, R_IMM(1)           ; s20 = kvh
    R4_S_LSHL_B32        21, 19, R_IMM(2)           ; s21 = 4g (head of wave 0)
    R4_S_LSHL_B32        22, 18, R_IMM(4)           ; s22 = tok0
    R4_S_SUB_CO_U32      23, 16, R_IMM(1)           ; s23 = ntok - 1
    R4_S_ADD_CO_U32      24, 22, R_IMM(15)          ; s24 = tok0 + 15
    R4_S_CMP_LT_U32      23, 24
    R4_S_CBRANCH_SCC0    .tlast_ok
    R4_S_MOV_B32         24, 23                     ; tlast = min(tok0 + 15, ntok - 1)
.tlast_ok:
    R4_S_ADD_CO_U32      25, 14, 24                 ; s25 = n_max = seq_len + tlast (keys visible to the last row)
    R4_S_SUB_CO_U32      26, 25, R_IMM(1)           ; s26 = n_max - 1
    R4_S_ADD_CO_U32      27, 25, R_IMM(15)
    R4_S_LSHR_B32        27, 27, R_IMM(4)           ; s27 = number of 16-key blocks
    R4_S_ADD_CO_U32      28, 14, 22                 ; s28 = seq_len + tok0 = keys visible to the FIRST row
    R4_S_MOV_B32         29, R_IMM(0)               ; s29 = kb
    R4_V_LSHRREV_B32_E32 V_T0, R_IMM(5), V_TID
    R4_V_READFIRSTLANE_B32 30, V_T0                 ; s30 = wave id
    R4_S_ADD_CO_U32      31, 21, 30                 ; s31 = head of this wave
    R4_S_LSHL_B32        34, 31, R_IMM(10)          ; s34 = head * 1024
    R4_S_LSHL_B32        35, 20, R_IMM(9)           ; s35 = kvh * 512

    ; ---- per-lane geometry ----
    R4_V_AND_B32_E32     V_R, R_IMM(15), V_TID      ; r
    R4_V_LSHRREV_B32_E32 V_T1, R_IMM(4), V_TID
    R4_V_AND_B32_E32     V_T1, R_IMM(1), V_T1       ; h
    R4_V_ADD_NC_U32_E32  V_T2, 22, V_R              ; tok = tok0 + r
    R4_V_CMP_GT_U32_E32  16, V_T2                   ; vcc = ntok > tok
    R4_V_CNDMASK_B32_E32 V_TOK, 23, V_T2            ; tokc = vcc ? tok : ntok - 1
    R4_V_ADD_NC_U32_E32  V_NROW, 14, V_TOK          ; keys visible to this lane's row
    R4_V_MOV_B32_E32     V_KEY, R_VSRC(V_T1)        ; 16 * kb + h (kb = 0)
    ; constants
    R4_V_MOV_B32_LIT     V_M, 0xF149F2CA            ; -1e30
    R4_V_MOV_B32_LIT     V_NEG, 0xF1DDEA3A          ; -2e30 -> below the initial max, exp2 underflows to 0
    R4_V_MOV_B32_E32     V_L, R_IMM(0)
    R4_V_MOV_B32_LIT     V_SELV_LO, 0x05040100
    R4_V_MOV_B32_LIT     V_SELV_HI, 0x07060302
    R4_V_CMP_EQ_U32_E32  R_IMM(1), V_T1             ; vcc = (h == 1)
    R4_V_MOV_B32_LIT     V_T3, 0x01000504
    R4_V_CNDMASK_B32_E32 V_SELP_LO, R_VSRC(V_T3), V_SELV_LO
    R4_V_MOV_B32_LIT     V_T3, 0x03020706
    R4_V_CNDMASK_B32_E32 V_SELP_HI, R_VSRC(V_T3), V_SELV_HI
    ; LDS addresses.  wave w: Q rows at w * 8448 + r * 528
    R4_V_MOV_B32_LIT     V_T0, 528
    R4_V_MOV_B32_LIT     V_T3, 8448
    R4_V_LSHRREV_B32_E32 V_T2, R_IMM(5), V_TID      ; w
    R4_V_MAD_U32_U24     V_QA, R_VSRC(V_R), R_VSRC(V_T0), R_IMM(0)
    R4_V_MAD_U32_U24     V_QA, R_VSRC(V_T2), R_VSRC(V_T3), R_VSRC(V_QA)
    R4_V_MOV_B32_LIT     V_T3, LDS_K
    R4_V_MAD_U32_U24     V_KA, R_VSRC(V_R), R_VSRC(V_T0), R_VSRC(V_T3)
    R4_V_MOV_B32_LIT     V_T3, 48
    R4_V_MOV_B32_LIT     V_T2, LDS_VT
    R4_V_MAD_U32_U24     V_VTA, R_VSRC(V_R), R_VSRC(V_T3), R_VSRC(V_T2)
    ; K stage: key = tid >> 3, part = tid & 7 (64 B of the row): LDS = LDS_K + key * 528 + part * 64, global = kvh * 512 + part * 64
    R4_V_LSHRREV_B32_E32 V_T1, R_IMM(3), V_TID
    R4_V_MOV_B32_LIT     V_T3, LDS_K
    R4_V_MAD_U32_U24     V_KSA, R_VSRC(V_T1), R_VSRC(V_T0), R_VSRC(V_T3)
    R4_V_AND_B32_E32     V_T2, R_IMM(7), V_TID
    R4_V_LSHLREV_B32_E32 V_T2, R_IMM(6), V_T2
    R4_V_ADD_NC_U32_E32  V_KSA, R_VSRC(V_KSA), V_T2
    R4_V_ADD_NC_U32_E32  V_KG, 35, V_T2
    ; V stage: j = tid >> 4 (key pair 2j, 2j+1), part = tid & 15 (dims 16 part ..): LDS = LDS_VT + part * 768 + j * 4, global = kvh * 512 + part * 32
    R4_V_AND_B32_E32     V_T2, R_IMM(15), V_TID
    R4_V_MOV_B32_LIT     V_T3, 768
    R4_V_MOV_B32_LIT     V_T0, LDS_VT
    R4_V_MAD_U32_U24     V_VSA, R_VSRC(V_T2), R_VSRC(V_T3), R_VSRC(V_T0)
    R4_V_LSHRREV_B32_E32 V_T1, R_IMM(4), V_TID
    R4_V_LSHLREV_B32_E32 V_T1, R_IMM(2), V_T1
    R4_V_ADD_NC_U32_E32  V_VSA, R_VSRC(V_VSA), V_T1
    R4_V_LSHLREV_B32_E32 V_T2, R_IMM(5), V_T2
    R4_V_ADD_NC_U32_E32  V_VG, 35, V_T2

    ; ---- Q (f32 global) -> f16 LDS.  Staging in v0..v47 (O is zeroed afterwards) ----
    ; global: Q + ((tokc * 16 + head) * 1024) + h * 512, LDS: Q row (r) + h * 256
    R4_V_LSHRREV_B32_E32 V_T0, R_IMM(2), V_TOK      ; token T -> group T >> 2 (stride s17), row T & 3 (16 KiB each)
    R4_V_MUL_LO_U32      V_T0, 17, R_VSRC(V_T0)
    R4_V_AND_B32_E32     V_T1, R_IMM(3), V_TOK
    R4_V_LSHLREV_B32_E32 V_T1, R_IMM(14), V_T1
    R4_V_ADD_NC_U32_E32  V_T0, R_VSRC(V_T0), V_T1
    R4_V_ADD_NC_U32_E32  V_T0, 34, V_T0
    R4_V_LSHRREV_B32_E32 V_T1, R_IMM(4), V_TID
    R4_V_AND_B32_E32     V_T1, R_IMM(1), V_T1
    R4_V_LSHLREV_B32_E32 V_T2, R_IMM(9), V_T1
    R4_V_ADD_NC_U32_E32  V_T0, R_VSRC(V_T0), V_T2   ; V_T0 = global offset
    R4_V_LSHLREV_B32_E32 V_T2, R_IMM(8), V_T1
    R4_V_ADD_NC_U32_E32  V_T2, R_VSRC(V_QA), V_T2   ; V_T2 = LDS store address
%assign _b 0
%rep 4
%assign _q 0
%rep 8
    R4_GLOBAL_LOAD_B128  (4 * _q), V_T0, 6, (128 * _b + 16 * _q)
%assign _q (_q + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 16
    AT_CVT_PK_RTZ_F16_F32 (32 + _k), R_VSRC(2 * _k), (2 * _k + 1)
%assign _k (_k + 1)
%endrep
%assign _q 0
%rep 4
    AT_DS_STORE_B128     V_T2, (32 + 4 * _q), (64 * _b + 16 * _q)
%assign _q (_q + 1)
%endrep
%assign _b (_b + 1)
%endrep
    R4_S_WAIT_DSCNT      0

    ; O = 0
%assign _k 0
%rep 128
    R4_V_MOV_B32_E32     _k, R_IMM(0)
%assign _k (_k + 1)
%endrep

; ----------------------------------------------------------------------------
; Global -> VGPR fetch of K / V block %1 (a scalar register holding the block index) into the stage registers.
; Keys beyond n_max are clamped to the last valid key (finite data; their probability is exactly 0).
; ----------------------------------------------------------------------------
%macro AT_STAGE_LOAD 1
    R4_S_LSHL_B32        36, %1, R_IMM(4)           ; first key of the block
    ; K: key = tid >> 3
    R4_V_LSHRREV_B32_E32 V_T0, R_IMM(3), V_TID
    R4_V_ADD_NC_U32_E32  V_T1, 36, V_T0
    R4_V_CMP_GT_U32_E32  25, V_T1                   ; vcc = n_max > key
    R4_V_CNDMASK_B32_E32 V_T1, 26, V_T1
    R4_V_LSHLREV_B32_E32 V_T1, R_IMM(10), V_T1
    R4_V_ADD_NC_U32_E32  V_T1, R_VSRC(V_T1), V_KG
%assign _q 0
%rep 4
    R4_GLOBAL_LOAD_B128  (V_KST + 4 * _q), V_T1, 8, (16 * _q)
%assign _q (_q + 1)
%endrep
    ; V: key a = 2 * (tid >> 4), key b = a + 1
    R4_V_LSHRREV_B32_E32 V_T0, R_IMM(4), V_TID
    R4_V_LSHLREV_B32_E32 V_T0, R_IMM(1), V_T0
    R4_V_ADD_NC_U32_E32  V_T0, 36, V_T0
    R4_V_CMP_GT_U32_E32  25, V_T0
    R4_V_CNDMASK_B32_E32 V_T1, 26, V_T0
    R4_V_LSHLREV_B32_E32 V_T1, R_IMM(10), V_T1
    R4_V_ADD_NC_U32_E32  V_T1, R_VSRC(V_T1), V_VG
    R4_V_ADD_NC_U32_E32  V_T0, R_IMM(1), V_T0
    R4_V_CMP_GT_U32_E32  25, V_T0
    R4_V_CNDMASK_B32_E32 V_T2, 26, V_T0
    R4_V_LSHLREV_B32_E32 V_T2, R_IMM(10), V_T2
    R4_V_ADD_NC_U32_E32  V_T2, R_VSRC(V_T2), V_VG
    R4_GLOBAL_LOAD_B128  (V_VST + 0), V_T1, 10, 0
    R4_GLOBAL_LOAD_B128  (V_VST + 4), V_T1, 10, 16
    R4_GLOBAL_LOAD_B128  (V_VST + 8), V_T2, 10, 0
    R4_GLOBAL_LOAD_B128  (V_VST + 12), V_T2, 10, 16
%endmacro

; stage registers -> LDS (K natural, V transposed pairs).  Uses v128..v143 as temporaries.
%macro AT_STAGE_STORE 0
%assign _q 0
%rep 4
    AT_DS_STORE_B128     V_KSA, (V_KST + 4 * _q), (16 * _q)
%assign _q (_q + 1)
%endrep
%assign _q 0
%rep 8
    R4_V_PERM_B32        (128 + 2 * _q), R_VSRC(V_VST + 8 + _q), R_VSRC(V_VST + _q), R_VSRC(V_SELV_LO)
    R4_V_PERM_B32        (129 + 2 * _q), R_VSRC(V_VST + 8 + _q), R_VSRC(V_VST + _q), R_VSRC(V_SELV_HI)
    R4_DS_STORE_B32      V_VSA, (128 + 2 * _q), (96 * _q)
    R4_DS_STORE_B32      V_VSA, (129 + 2 * _q), (96 * _q + 48)
%assign _q (_q + 1)
%endrep
%endmacro

; ----------------------------------------------------------------------------
; S^T = K Q^T for the block in LDS: 16 WMMA over 16-dim chunks, operands double-buffered in registers.
; ----------------------------------------------------------------------------
%macro AT_S_LOADS 2                         ; chunk, set
%if ((%2) == 0)
    AT_DS_LOAD_B128      V_A0,     V_KA, (32 * (%1))
    AT_DS_LOAD_B128      V_A0 + 4, V_KA, (32 * (%1) + 16)
    AT_DS_LOAD_B128      V_B0,     V_QA, (32 * (%1))
    AT_DS_LOAD_B128      V_B0 + 4, V_QA, (32 * (%1) + 16)
%else
    AT_DS_LOAD_B128      V_A1,     V_KA, (32 * (%1))
    AT_DS_LOAD_B128      V_A1 + 4, V_KA, (32 * (%1) + 16)
    AT_DS_LOAD_B128      V_B1,     V_QA, (32 * (%1))
    AT_DS_LOAD_B128      V_B1 + 4, V_QA, (32 * (%1) + 16)
%endif
%endmacro

%macro AT_COMPUTE_S 0
    AT_S_LOADS           0, 0
%assign _c 0
%rep 16
%if (_c < 15)
    AT_S_LOADS           (_c + 1), ((_c + 1) & 1)
    R4_S_WAIT_DSCNT      4
%else
    R4_S_WAIT_DSCNT      0
%endif
%if (_c == 0)
    AT_WMMA_F16          V_S, V_A0, V_B0, R_IMM(0)
%elif (_c & 1)
    AT_WMMA_F16          V_S, V_A1, V_B1, R_VSRC(V_S)
%else
    AT_WMMA_F16          V_S, V_A0, V_B0, R_VSRC(V_S)
%endif
%assign _c (_c + 1)
%endrep
%endmacro

; ----------------------------------------------------------------------------
; Online softmax of the 8 scores of this lane (+ the partner lane's 8): %1 = 1 -> mask keys >= nrow.
; Leaves P^T packed as the PV B operand in v168..v175, rescales O when the running max moved.
; ----------------------------------------------------------------------------
%macro AT_SOFTMAX 1
%assign _i 0
%rep 8
    R4_V_MUL_F32_E32     (V_S + _i), 15, (V_S + _i)
%assign _i (_i + 1)
%endrep
%if (%1)
    R4_V_MOV_B32_E32     V_T0, R_VSRC(V_KEY)
%assign _i 0
%rep 8
%if (_i > 0)
    R4_V_ADD_NC_U32_E32  V_T0, R_IMM(2), V_T0
%endif
    R4_V_CMP_LT_U32_E32  R_VSRC(V_T0), V_NROW       ; vcc = key < nrow
    R4_V_CNDMASK_B32_E32 (V_S + _i), R_VSRC(V_NEG), (V_S + _i)
%assign _i (_i + 1)
%endrep
%endif
    R4_V_MAX_NUM_F32_E32 V_T0, R_VSRC(V_S + 0), (V_S + 1)
%assign _i 2
%rep 6
    R4_V_MAX_NUM_F32_E32 V_T0, R_VSRC(V_T0), (V_S + _i)
%assign _i (_i + 1)
%endrep
    R35_V_PERMLANEX16    V_T1, V_T0, 102, 103
    R4_V_MAX_NUM_F32_E32 V_T0, R_VSRC(V_T0), V_T1
    R4_V_MAX_NUM_F32_E32 V_MN, R_VSRC(V_M), V_T0    ; m_new
    R4_V_SUB_F32_E32     V_ALPHA, R_VSRC(V_M), V_MN
    R4_V_EXP_F32_E32     V_ALPHA, R_VSRC(V_ALPHA)   ; alpha = 2^(m - m_new)
%assign _i 0
%rep 8
    R4_V_SUB_F32_E32     (V_S + _i), R_VSRC(V_S + _i), V_MN
    R4_V_EXP_F32_E32     (V_S + _i), R_VSRC(V_S + _i)
%assign _i (_i + 1)
%endrep
    R4_V_ADD_F32_E32     V_T0, R_VSRC(V_S + 0), (V_S + 1)
%assign _i 2
%rep 6
    R4_V_ADD_F32_E32     V_T0, R_VSRC(V_T0), (V_S + _i)
%assign _i (_i + 1)
%endrep
    R35_V_PERMLANEX16    V_T1, V_T0, 102, 103
    R4_V_ADD_F32_E32     V_T0, R_VSRC(V_T0), V_T1
    R4_V_MUL_F32_E32     V_L, R_VSRC(V_L), V_ALPHA
    R4_V_ADD_F32_E32     V_L, R_VSRC(V_L), V_T0
    R4_V_MOV_B32_E32     V_M, R_VSRC(V_MN)
    ; rescale O (skipped when no lane's max moved: alpha == 1 everywhere)
    R4_V_CMP_GT_F32_E32  242, V_ALPHA               ; vcc = (1.0 > alpha)
    R4_S_CBRANCH_VCCZ    %%no_rescale
%assign _k 0
%rep 128
    R4_V_MUL_F32_E32     _k, R_VSRC(V_ALPHA), _k
%assign _k (_k + 1)
%endrep
%%no_rescale:
    ; pack P^T: pk_e = (p_2e, p_2e+1) f16; exchange with lane ^ 16; dword 2e = (h0.lo, h1.lo), 2e+1 = (h0.hi, h1.hi)
%assign _e 0
%rep 4
    AT_CVT_PK_RTZ_F16_F32 (V_PK + _e), R_VSRC(V_S + 2 * _e), (V_S + 2 * _e + 1)
%assign _e (_e + 1)
%endrep
%assign _e 0
%rep 4
    R35_V_PERMLANEX16    (V_S + _e), (V_PK + _e), 102, 103
%assign _e (_e + 1)
%endrep
%assign _e 0
%rep 4
    R4_V_PERM_B32        (V_P + 2 * _e),     R_VSRC(V_PK + _e), R_VSRC(V_S + _e), R_VSRC(V_SELP_LO)
    R4_V_PERM_B32        (V_P + 2 * _e + 1), R_VSRC(V_PK + _e), R_VSRC(V_S + _e), R_VSRC(V_SELP_HI)
%assign _e (_e + 1)
%endrep
%endmacro

; ----------------------------------------------------------------------------
; O^T += Vt . P^T: one WMMA per 16 head dims
; ----------------------------------------------------------------------------
%macro AT_V_LOADS 2                         ; tile, set
%if ((%2) == 0)
    AT_DS_LOAD_B128      V_VA0,     V_VTA, (768 * (%1))
    AT_DS_LOAD_B128      V_VA0 + 4, V_VTA, (768 * (%1) + 16)
%else
    AT_DS_LOAD_B128      V_VA1,     V_VTA, (768 * (%1))
    AT_DS_LOAD_B128      V_VA1 + 4, V_VTA, (768 * (%1) + 16)
%endif
%endmacro

%macro AT_COMPUTE_PV 0
    AT_V_LOADS           0, 0
%assign _t 0
%rep 16
%if (_t < 15)
    AT_V_LOADS           (_t + 1), ((_t + 1) & 1)
    R4_S_WAIT_DSCNT      2
%else
    R4_S_WAIT_DSCNT      0
%endif
%if (_t & 1)
    AT_WMMA_F16          (8 * _t), V_VA1, V_P, R_VSRC(8 * _t)
%else
    AT_WMMA_F16          (8 * _t), V_VA0, V_P, R_VSRC(8 * _t)
%endif
%assign _t (_t + 1)
%endrep
%endmacro

    ; ---- prologue: block 0 -> LDS ----
    R4_S_MOV_B32         37, R_IMM(0)
    AT_STAGE_LOAD        37
    R4_S_WAIT_LOADCNT    0
    AT_STAGE_STORE
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ---- main loop over 16-key blocks ----
.block:
    R4_S_ADD_CO_U32      38, 29, R_IMM(1)           ; s38 = kb + 1
    R4_S_CMP_LT_U32      38, 27
    R4_S_CBRANCH_SCC0    .no_prefetch
    AT_STAGE_LOAD        38
.no_prefetch:
    AT_COMPUTE_S
    ; blocks entirely below the first row's visible range need no masking
    R4_S_LSHL_B32        33, 38, R_IMM(4)           ; 16 * (kb + 1)
    R4_S_CMP_GE_U32      28, 33                     ; seq_len + tok0 >= 16 * (kb + 1)
    R4_S_CBRANCH_SCC1    .unmasked
    AT_SOFTMAX           1
    R4_S_BRANCH          .softmax_done
.unmasked:
    AT_SOFTMAX           0
.softmax_done:
    AT_COMPUTE_PV
    R4_V_ADD_NC_U32_E32  V_KEY, R_IMM(16), V_KEY    ; next block's key base
    R4_S_CMP_LT_U32      38, 27
    R4_S_CBRANCH_SCC0    .epilogue
    R4_S_BARRIER                                    ; everyone is done reading LDS
    R4_S_WAIT_LOADCNT    0
    AT_STAGE_STORE
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32         29, 38
    R4_S_BRANCH          .block

    ; ---- epilogue: out = O / l * sigmoid(gate) ----
.epilogue:
    R4_V_RCP_F32_E32     V_T0, R_VSRC(V_L)          ; 1 / l
    R4_V_ADD_NC_U32_E32  V_T2, 22, V_R              ; tok (unclamped)
    R4_V_CMP_GT_U32_E32  16, V_T2                   ; vcc = ntok > tok
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO              ; rows beyond ntok do not store
    R4_V_LSHRREV_B32_E32 V_T1, R_IMM(2), V_T2       ; group = tok >> 2, row = tok & 3
    R4_V_MUL_LO_U32      V_T1, 17, R_VSRC(V_T1)
    R4_V_AND_B32_E32     V_T3, R_IMM(3), V_T2
    R4_V_LSHLREV_B32_E32 V_T3, R_IMM(14), V_T3
    R4_V_ADD_NC_U32_E32  V_T1, R_VSRC(V_T1), V_T3
    R4_V_ADD_NC_U32_E32  V_T1, 34, V_T1             ; group * gstride + (tok & 3) * 16 KiB + head * 1024
    R4_V_LSHRREV_B32_E32 V_T2, R_IMM(4), V_TID
    R4_V_AND_B32_E32     V_T2, R_IMM(1), V_T2       ; h
    R4_V_LSHLREV_B32_E32 V_T2, R_IMM(2), V_T2
    R4_V_ADD_NC_U32_E32  V_T1, R_VSRC(V_T1), V_T2   ; + 4 h : element (16 t + 2 i + h) lives at + 64 t + 8 i
%assign _half 0
%rep 2
%assign _tt 0
%rep 8
%assign _t (8 * _half + _tt)
%assign _i 0
%rep 8
    R4_GLOBAL_LOAD_B32   (128 + 8 * _tt + _i), V_T1, 12, (64 * _t + 8 * _i)
%assign _i (_i + 1)
%endrep
%assign _tt (_tt + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
%assign _tt 0
%rep 8
%assign _t (8 * _half + _tt)
%assign _i 0
%rep 8
    ; g -> 1 / (1 + 2^(-g log2 e));  out = O * (1 / l) * sigmoid
    R4_V_MUL_F32_LIT     (128 + 8 * _tt + _i), 0xBFB8AA3B, (128 + 8 * _tt + _i)
    R4_V_EXP_F32_E32     (128 + 8 * _tt + _i), R_VSRC(128 + 8 * _tt + _i)
    R4_V_ADD_F32_E32     (128 + 8 * _tt + _i), 242, (128 + 8 * _tt + _i)
    R4_V_RCP_F32_E32     (128 + 8 * _tt + _i), R_VSRC(128 + 8 * _tt + _i)
    R4_V_MUL_F32_E32     (128 + 8 * _tt + _i), R_VSRC(V_T0), (128 + 8 * _tt + _i)
    R4_V_MUL_F32_E32     (128 + 8 * _tt + _i), R_VSRC(8 * _t + _i), (128 + 8 * _tt + _i)
    R4_GLOBAL_STORE_B32  V_T1, (128 + 8 * _tt + _i), 4, (64 * _t + 8 * _i)
%assign _i (_i + 1)
%endrep
%assign _tt (_tt + 1)
%endrep
    R4_S_WAIT_STORECNT   0
%assign _half (_half + 1)
%endrep
    R4_S_ENDPGM
