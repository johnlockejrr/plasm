; ============================================================================
; qwen4/kernels/k_moe_bin.asm - RDNA3.5 (gfx1151) expert token binning for the
; large-batch (prefill) MoE path.
;
; Turns topk_ids[n_pairs] (pair i = token*8 + slot, value = expert 0..255) into
; per-expert lists padded to tiles of 16 entries.  One workgroup, 256 threads,
; thread e owns expert e.  No atomics: each thread scans the ids in LDS in
; order, so the lists are stable (ascending pair index within an expert) and
; the result is deterministic.
;
; LDS (0x8400 B): ids[8192] at +0, padded counts[256] at +0x8000.
; Kernarg (24 B): { u64 topk_ids, u64 out, u32 n_pairs, u32 gextra }   n_pairs <= 8192, n_pairs % 8 == 0
;   pair p is read from topk_ids + ((p >> 5) << (7 + gextra)) + (p & 31) * 4 bytes, i.e. 32 pairs
;   (4 tokens x 8 slots) per group, groups 2^(7+gextra) bytes apart.  gextra = 0 is the dense layout
;   (pair p at byte 4p); the layer-major prefill driver passes gextra = 15 (PF_GRP_SPAN = 2^22).
;   topk_ids must be readable up to roundup(n_pairs, 256) entries (the tail is
;   never used).
; Launch: grid_x = block_x = 256, lds = 0x8400.
; Out (u32 offsets, all relative to `out`; ~0x16000 B incl. rowmap, the kernel also
; writes a dummy word at +0x22000):
;   +0x0000 n_tiles          total padded rows / 16
;   +0x0004 total_rows       sum of padded counts
;   +0x0100 count[256]       real entries per expert
;   +0x0500 off[256]         first padded row of each expert (multiple of 16)
;   +0x0900 tile_expert[768] expert of tile t (rows 16t..16t+15)
;   +0x2000 list[12032]      pair index per padded row, 0xFFFFFFFF for padding
;   +0xE000 rowmap[8192]     padded row of pair i (inverse of list; entries >= n_pairs untouched)
; ============================================================================
bits 64
%include "../../../../toolchain/rdna35_gfx1151.inc"

RDNA4_KERNEL_DESC 256, 24, 0x8400, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5] = topk_ids, s[6:7] = out
    R4_S_LOAD_B32        8, 0, 16                   ; s8 = n_pairs
    R4_S_LOAD_B32        9, 0, 20                   ; s9 = gextra
    R4_S_WAIT_KMCNT      0
    R4_S_ADD_CO_U32      9, 9, R_IMM(7)             ; s9 = gshift

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_MOV_B32_E32     7, R_IMM(1)                ; v7 = 1
    R4_V_MOV_B32_LIT     18, 0x20000                ; v18 = dummy store offset
    R4_V_MOV_B32_LIT     25, 0x14000                ; v25 = dummy offset for the rowmap store (0xE000 + 0x14000 = 0x22000)

    ; ---- phase 1: ids -> LDS
    R4_S_LSHL_B32        15, R_IMM(1), R_IMM(8)     ; s15 = 256
    R4_S_MOV_B32         10, R_IMM(0)
.ld_lp:
    R4_V_ADD_NC_U32_E32  8, 10, 0                   ; v8 = p = i + tid
    R4_V_LSHRREV_B32_E32 9, R_IMM(5), 8             ; v9 = p >> 5 (group)
    R4_V_LSHLREV_B32_E32 9, 9, 9                    ; v9 = group << gshift
    R4_V_AND_B32_E32     10, R_IMM(31), 8
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10           ; v10 = (p & 31) * 4
    R4_V_ADD_NC_U32_E32  2, R_VSRC(9), 10           ; v2 = global byte offset
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 8            ; v11 = p*4 (LDS address)
    R4_GLOBAL_LOAD_B32   3, 2, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      11, 3, 0
    R4_S_ADD_CO_U32      10, 10, 15                 ; s10 += 256 elements
    R4_S_CMP_LT_U32      10, 8
    R4_S_CBRANCH_SCC1    .ld_lp
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ---- phase 2: count entries of expert tid (8 LDS reads in flight per iteration; n_pairs % 8 == 0)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = cnt
    R4_S_MOV_B32         12, R_IMM(0)               ; i
.cnt_lp:
    R4_S_LSHL_B32        13, 12, R_IMM(2)
    R4_V_MOV_B32_E32     4, 13
    R4_DS_LOAD_B32       32, 4, 0
    R4_DS_LOAD_B32       33, 4, 4
    R4_DS_LOAD_B32       34, 4, 8
    R4_DS_LOAD_B32       35, 4, 12
    R4_DS_LOAD_B32       36, 4, 16
    R4_DS_LOAD_B32       37, 4, 20
    R4_DS_LOAD_B32       38, 4, 24
    R4_DS_LOAD_B32       39, 4, 28
    R4_S_WAIT_DSCNT      0
%assign k 0
%rep 8
    R4_V_CMP_EQ_U32_E32  R_VSRC(32+k), 0            ; vcc = (id == tid)
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 7
    R4_V_ADD_NC_U32_E32  3, R_VSRC(6), 3
%assign k k+1
%endrep
    R4_S_ADD_CO_U32      12, 12, R_IMM(8)
    R4_S_CMP_LT_U32      12, 8
    R4_S_CBRANCH_SCC1    .cnt_lp

    R4_V_ADD_NC_U32_E32  4, R_IMM(15), 3
    R4_V_AND_B32_E32     4, R_NEG(16), 4            ; v4 = pc = (cnt + 15) & ~15
    R4_DS_STORE_B32      1, 4, 0x8000
    R4_GLOBAL_STORE_B32  1, 3, 6, 0x100             ; count[e]
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ---- phase 3: off = sum of pc[j], j < tid ; total = sum of all pc
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = off
    R4_V_MOV_B32_E32     14, R_IMM(0)               ; v14 = total
    R4_S_MOV_B32         12, R_IMM(0)
.pre_lp:
    R4_S_LSHL_B32        13, 12, R_IMM(2)
    R4_V_MOV_B32_E32     9, 13
    R4_DS_LOAD_B32       10, 9, 0x8000
    R4_V_MOV_B32_E32     11, 12
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_U32_E32  R_VSRC(0), 11              ; vcc = tid > j
    R4_V_CNDMASK_B32_E32 12, R_IMM(0), 10
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13
    R4_V_ADD_NC_U32_E32  14, R_VSRC(10), 14
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_CMP_LT_U32      12, 15
    R4_S_CBRANCH_SCC1    .pre_lp

    R4_GLOBAL_STORE_B32  1, 13, 6, 0x500            ; off[e]
    ; header from thread 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_LSHRREV_B32_E32 28, R_IMM(4), 14
    R4_V_MOV_B32_E32     27, R_IMM(0)               ; v27 = 0 (address)
    R4_GLOBAL_STORE_B32  27, 28, 6, 0               ; n_tiles
    R4_GLOBAL_STORE_B32  27, 14, 6, 4               ; total_rows
    R4_S_MOV_B32         S_EXEC_LO, 14

    ; ---- phase 4: scatter pair indices into the lists.  A wave only stores when one of its lanes owns the id
    ; (about 1 in 8 elements), so the store pair sits behind a vccz branch.
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = rank
    R4_S_MOV_B32         12, R_IMM(0)
.sc_lp:
    R4_S_LSHL_B32        13, 12, R_IMM(2)
    R4_V_MOV_B32_E32     31, 13
    R4_DS_LOAD_B32       32, 31, 0
    R4_DS_LOAD_B32       33, 31, 4
    R4_DS_LOAD_B32       34, 31, 8
    R4_DS_LOAD_B32       35, 31, 12
    R4_DS_LOAD_B32       36, 31, 16
    R4_DS_LOAD_B32       37, 31, 20
    R4_DS_LOAD_B32       38, 31, 24
    R4_DS_LOAD_B32       39, 31, 28
    R4_S_WAIT_DSCNT      0
%assign k 0
%rep 8
    R4_V_CMP_EQ_U32_E32  R_VSRC(32+k), 0            ; vcc = (id == tid)
    R4_S_CBRANCH_VCCZ    .sc_skip %+ k
    R4_V_MOV_B32_E32     20, 12
    R4_V_ADD_NC_U32_E32  20, R_IMM(k), 20           ; value = pair index (s12 + k)
    R4_V_ADD_NC_U32_E32  17, R_VSRC(15), 13         ; off + rank   (v13 = off)
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 17
    R4_V_CNDMASK_B32_E32 19, R_VSRC(18), 16         ; match ? addr : dummy
    R4_GLOBAL_STORE_B32  19, 20, 6, 0x2000
    R4_V_MOV_B32_E32     29, 13                     ; s13 = i*4 of this iteration's first pair
    R4_V_ADD_NC_U32_E32  29, R_IMM(4*k), 29
    R4_V_CNDMASK_B32_E32 30, R_VSRC(25), 29         ; match ? i*4 : dummy
    R4_GLOBAL_STORE_B32  30, 17, 6, 0xE000          ; rowmap[i] = off + rank
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 7
    R4_V_ADD_NC_U32_E32  15, R_VSRC(6), 15
.sc_skip %+ k:
%assign k k+1
%endrep
    R4_S_ADD_CO_U32      12, 12, R_IMM(8)
    R4_S_CMP_LT_U32      12, 8
    R4_S_CBRANCH_SCC1    .sc_lp

    ; ---- padding rows: k = 0..15, row = cnt + k, valid while row < pc
    R4_V_MOV_B32_E32     24, R_NEG(1)               ; 0xFFFFFFFF
    R4_S_MOV_B32         12, R_IMM(0)
.pad_lp:
    R4_V_MOV_B32_E32     21, 12
    R4_V_ADD_NC_U32_E32  21, R_VSRC(3), 21          ; row = cnt + k
    R4_V_CMP_LT_U32_E32  R_VSRC(21), 4              ; vcc = row < pc
    R4_V_ADD_NC_U32_E32  22, R_VSRC(13), 21
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22
    R4_V_CNDMASK_B32_E32 23, R_VSRC(18), 22
    R4_GLOBAL_STORE_B32  23, 24, 6, 0x2000
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_CMP_LT_U32      12, R_IMM(16)
    R4_S_CBRANCH_SCC1    .pad_lp

    ; ---- tile table: k = 0..63, valid while 16*k < pc
    R4_V_LSHRREV_B32_E32 26, R_IMM(4), 13           ; v26 = off / 16
    R4_S_MOV_B32         12, R_IMM(0)
.tile_lp:
    R4_S_LSHL_B32        13, 12, R_IMM(4)           ; 16*k
    R4_V_MOV_B32_E32     21, 13
    R4_V_CMP_LT_U32_E32  R_VSRC(21), 4              ; vcc = 16k < pc
    R4_V_MOV_B32_E32     21, 12
    R4_V_ADD_NC_U32_E32  22, R_VSRC(26), 21         ; tile = off/16 + k
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22
    R4_V_CNDMASK_B32_E32 23, R_VSRC(18), 22
    R4_GLOBAL_STORE_B32  23, 0, 6, 0x900            ; value = tid (expert)
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_LSHL_B32        13, R_IMM(1), R_IMM(6)     ; 64
    R4_S_CMP_LT_U32      12, 13
    R4_S_CBRANCH_SCC1    .tile_lp
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
