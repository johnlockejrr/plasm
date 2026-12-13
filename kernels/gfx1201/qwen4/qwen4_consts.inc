; ============================================================================
; kernels/gfx1201/qwen4/qwen4_consts.inc - Qwen4-35B-A3B Engine Constants & ABI
; ============================================================================

; --- Additional Linux x86-64 syscalls ---
%define SYS_fstat               5
%define SYS_clock_gettime       228
%define PROT_NONE               0
%define MAP_PRIVATE             0x02
%define MAP_POPULATE            0x8000
%define MAP_ANONYMOUS           0x20
%define CLOCK_MONOTONIC         1

; --- GGML Quantization Type IDs ---
%define GGML_TYPE_F32           0
%define GGML_TYPE_F16           1
%define GGML_TYPE_Q8_0          8
%define GGML_TYPE_Q4_K          12
%define GGML_TYPE_Q5_K          13
%define GGML_TYPE_Q6_K          14
%define GGML_TYPE_IQ4_NL        20
%define GGML_TYPE_IQ4_XS        23
%define GGML_TYPE_BF16          30

; --- Qwen4-35B-A3B Fixed Architecture Dimensions ---
%define Q4_N_LAYER              40
%define Q4_N_EMBD               2048
%define Q4_HC_MULT              4
%define Q4_HC_DIM               8192        ; 4 * 2048
%define Q4_HC_LR                256
%define Q4_N_VOCAB              248320
%define Q4_N_HEAD               16
%define Q4_N_HEAD_KV            2
%define Q4_HEAD_DIM             256
%define Q4_ROPE_DIM             64
; Context length: a power of two, set with -DQ4_MAX_SEQ_LOG2=n (default 15 -> 32768 tokens).
; The attention KV cache (fp32, 2 KV heads x 256, 11 attention layers incl. the MTP block)
; costs 44 KiB per token position for K+V together: 32768 tokens = 1.4 GiB, 131072 = 5.5 GiB.
; The cache lives in its own buffers (g_kv_k / g_kv_v), not inside the state BO.
%ifndef Q4_MAX_SEQ_LOG2
%define Q4_MAX_SEQ_LOG2         15
%endif
%define Q4_MAX_SEQ              (1 << Q4_MAX_SEQ_LOG2)
%ifdef KV_F16
%define KV_LAYER_SHIFT          (Q4_MAX_SEQ_LOG2 + 10)      ; bytes per layer = max_seq * 2 heads * 256 * 2 (half)
%else
%define KV_LAYER_SHIFT          (Q4_MAX_SEQ_LOG2 + 11)      ; bytes per layer = max_seq * 2 heads * 256 * 4 (float)
%endif
%define KV_TOTAL_BYTES          (11 << KV_LAYER_SHIFT)      ; per buffer (K or V)
%define Q4_SSM_D_CONV           4
%define Q4_SSM_D_STATE          128
%define Q4_SSM_N_K_HEADS        16
%define Q4_SSM_N_V_HEADS        32
%define Q4_SSM_CONV_DIM         8192        ; 2*16*128 + 32*128
%define Q4_SSM_VAL_DIM          4096        ; 32*128
%define Q4_N_EXPERT             256
%define Q4_N_EXPERT_USED        8
%define Q4_N_FF_EXP             512
%define Q4_N_FF_SHEXP           512
%define Q4_PLE_N_HEADS          16
%define Q4_PLE_HEAD_DIM         128
%define Q4_PLE_HIST             9           ; (4 - 1) * 3
%define Q4_PLE_EOS_ID           248044
%define Q4_EOS_ID               248046
%define Q4_RMS_EPS_F32          0x358637BD  ; 1e-6f
%define Q4_ROPE_LOG2_THETA      0x41BA0727  ; log2(10000000.0) = 23.2534967f
%define Q4_ATTN_SCALE_F32       0x3D800000  ; 1/sqrt(256) = 0.0625f
%define Q4_GDN_QSCALE_F32       0x3DB504F3  ; 1/sqrt(128) = 0.08838835f

; --- Per-layer weight record (256 bytes per layer, 40 layers = 10 KiB) ---
struc Q4Layer
    ; Hyper-Connections (all layers)
    .hc_attn_norm:          resq 1      ; +0x00 (F32, 8192)
    .hc_attn_down_inject:   resq 1      ; +0x08 (Q8_0, 8192 x 260)
    .hc_attn_up:            resq 1      ; +0x10 (Q8_0, 256 x 8192)
    .hc_ffn_norm:           resq 1      ; +0x18 (F32, 8192)
    .hc_ffn_down_inject:    resq 1      ; +0x20 (Q8_0, 8192 x 260)
    .hc_ffn_up:             resq 1      ; +0x28 (Q8_0, 256 x 8192)

    ; Token mixer: Full Attention (il%4==3) OR Gated DeltaNet (il%4!=3)
    .attn_q:                resq 1      ; +0x30 (Q8_0, 2048x8192) OR attn_qkv_gate (2048x12288)
    .attn_k:                resq 1      ; +0x38 (Q8_0, 2048x512)  OR ssm_beta_alpha (2048x64)
    .attn_v:                resq 1      ; +0x40 (Q8_0, 2048x512)  OR ssm_conv1d (F32, 4x8192)
    .attn_out:              resq 1      ; +0x48 (Q8_0, 4096x2048) OR ssm_out (Q8_0, 4096x2048)
    .attn_q_norm:           resq 1      ; +0x50 (F32, 256)        OR ssm_dt.bias (F32, 32)
    .attn_k_norm:           resq 1      ; +0x58 (F32, 256)        OR ssm_a (F32, 32)
    .ssm_norm:              resq 1      ; +0x60 (F32, 128) (GDN only)

    ; MoE FFN (all layers)
    .ffn_gate_inp:          resq 1      ; +0x68 (F32, 2048x256)
    .ffn_gate_exps:         resq 1      ; +0x70 (3D exps, 2048x512x256)
    .ffn_up_exps:           resq 1      ; +0x78 (3D exps, 2048x512x256)
    .ffn_down_exps:         resq 1      ; +0x80 (3D exps, 512x2048x256)
    .ffn_gate_inp_shexp:    resq 1      ; +0x88 (F32, 2048)
    .ffn_gate_shexp:        resq 1      ; +0x90 (Q8_0, 2048x512)
    .ffn_up_shexp:          resq 1      ; +0x98 (Q8_0, 2048x512)
    .ffn_down_shexp:        resq 1      ; +0xA0 (Q8_0, 512x2048)

    ; Quant types & expert strides for MoE 3D tensors
    .t_gate_exps:           resd 1      ; +0xA8
    .t_up_exps:             resd 1      ; +0xAC
    .t_down_exps:           resd 1      ; +0xB0
    .is_full_attn:          resd 1      ; +0xB4 (1 if il%4==3 else 0)
    .stride_gate_exp:       resq 1      ; +0xB8 bytes per expert slice
    .stride_up_exp:         resq 1      ; +0xC0 bytes per expert slice
    .stride_down_exp:       resq 1      ; +0xC8 bytes per expert slice
    .state_idx:             resd 1      ; +0xD0 index into GDN (0..29) or KV (0..9) cache
    .pad:                   resb 44     ; pad to 256 bytes
endstruc

; --- Speculative MTP Configuration (override with -DMTP_K=3|4|5) ---
%ifndef MTP_K
%define MTP_K                   3           ; 3 draft tokens -> B=4 parallel verify (sweet spot for 1-layer blk.40 MTP)
%endif
%define B_VERIFY                (MTP_K + 1) ; 4, 5, or 6
%define ST_N_SLOTS              7           ; 7-slot checkpoint ring (0ms rollback on k=0..5!)

; --- GPU Runtime State & Activation Buffer Offsets (inside 640 MiB state BO) ---
; 7 x 64 MiB state slots (0..6) = 448 MiB for 0.000ms zero-copy MTP rollback on ANY k in 0..5!
%define ST_SLOT_STRIDE      0x04000000  ; 64 MiB per state slot (GDN + Conv + PLE)
%define ST_GDN_STATE        0x00000000  ; +0x0000000: 30 * 32 * 128 * 128 * 4 = 60 MiB
%define ST_GDN_CONV         0x03C00000  ; +0x3C00000: 30 * 3 * 8192 * 4       = 2.88 MiB
%define ST_PLE_CONV         0x03F00000  ; +0x3F00000: 9 * 8192 * 4            = 288 KiB
%define ST_KV_K             0x1C000000  ; UNUSED since the KV cache moved to g_kv_k (see Q4_MAX_SEQ_LOG2)
%define ST_KV_V             0x1EC00000  ; UNUSED since the KV cache moved to g_kv_v

; Activation scratch buffers (starting at +0x22000000, sized for up to B=6 batch!)
%define ACT_RES_HC          0x22000000  ; float[6 * 8192]   (192 KiB)
%define ACT_XN              0x22030000  ; float[6 * 8192]   (192 KiB)
%define ACT_CUR             0x22060000  ; float[6 * 2048]   (48 KiB)
%define ACT_HC_LO_INJ       0x22070000  ; float[6 * 512]    (12 KiB, stride 2048B)
%define ACT_HC_GATE         0x22080000  ; float[6 * 8192]   (192 KiB)
%define ACT_QKVZ            0x220B0000  ; float[6 * 12288]  (288 KiB)
%define ACT_QKV_CONV        0x22100000  ; float[6 * 8192]   (192 KiB)
%define ACT_BA              0x22130000  ; float[6 * 64]     (1.5 KiB)
%define ACT_GDN_OUT         0x22134000  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_QFULL      0x22150000  ; float[6 * 8192]   (192 KiB)
%define ACT_ATTN_Q          0x22180000  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_GATE       0x221A0000  ; float[6 * 4096]   (96 KiB)
%define ACT_ATTN_K          0x221C0000  ; float[6 * 512]    (12 KiB)
%define ACT_ATTN_V          0x221C4000  ; float[6 * 512]    (12 KiB)
%define ACT_ATTN_OUT        0x221D0000  ; float[6 * 4096]   (96 KiB)
%define ACT_BLOCK_OUT       0x221F0000  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_EMB         0x22200000  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_KEY         0x22210000  ; float[6 * 8192]   (192 KiB)
%define ACT_PLE_VAL         0x22240000  ; float[6 * 2048]   (48 KiB)
%define ACT_PLE_GATED       0x22250000  ; float[6 * 8192]   (192 KiB)
%define ACT_PLE_NORMED      0x22280000  ; float[6 * 8192]   (192 KiB)
%define ACT_ROUTER_LOGITS   0x222B0000  ; float[6 * 256]    (6 KiB)
%define ACT_TOPK_IDS        0x222B4000  ; u32[6 * 8]
%define ACT_TOPK_W          0x222B8000  ; float[6 * 8]
%define ACT_UNIQ_IDS        0x222BC000  ; u32[48] (0xFFFFFFFF for unused)
%define ACT_UNIQ_MASK       0x222BC100  ; u32[48] (6-bit token mask)
%define ACT_UNIQ_SLOTS      0x222BC200  ; u32[48] (6 packed 4-bit slot nibbles)
%define ACT_EXP_GATE        0x222C0000  ; float[6 * 8 * 512] (96 KiB)
%define ACT_EXP_UP          0x222E0000  ; float[6 * 8 * 512] (96 KiB)
%define ACT_MOE_OUT         0x22300000  ; float[6 * 2048]    (48 KiB)
%define ACT_SHEXP_OUT       0x22310000  ; float[6 * 2048]    (48 KiB)
%define ACT_SHEXP_GATE      0x22320000  ; float[6 * 4]
%define ACT_SHEXP_G         0x22324000  ; float[6 * 512]     (12 KiB)
%define ACT_SHEXP_U         0x22328000  ; float[6 * 512]     (12 KiB)
; Q8_1 quantized activation scratch buffers (40 bytes / 32 elements, sized for B=6!)
%define ACT_XN_Q8           0x22330000  ; Q8_1[6 * 8192]     (60 KiB)
%define ACT_LO_Q8           0x22340000  ; Q8_1[6 * 256]      (1.92 KiB)
%define ACT_CUR_Q8          0x22344000  ; Q8_1[6 * 2048]     (15 KiB)
%define ACT_MIX_Q8          0x22348000  ; Q8_1[6 * 4096]     (30 KiB)
%define ACT_SHEXP_G_Q8      0x22350000  ; Q8_1[6 * 512]      (3.84 KiB)
%define ACT_EXP_G_Q8        0x22354000  ; Q8_1[6 * 8 * 512]  (30 KiB)
; MTP hidden-state & scratch buffers
%define ACT_H_TRUNK         0x22360000  ; float[6 * 8192]   (192 KiB: saved post-L39 res_hc for B=6!)
%define ACT_H_MTP           0x22390000  ; float[8192]       (32 KiB: current MTP h_prev/h_next)
%define ACT_MTP_E_Q8        0x22398000  ; Q8_1[2048]        (2560 B)
%define ACT_MTP_H_Q8        0x22399000  ; Q8_1[8192]        (10240 B)
%define ACT_MTP_EH_Q8       0x2239C000  ; Q8_1[4 * 4096]    (20480 B)
; Logits & Argmax (sized for B=6 tokens = 6 * 1 MiB = 6 MiB!)
%define ACT_LOGITS          0x22400000  ; float[6 * 248320] (~6 MiB)
%define ACT_ARGMAX_VAL      0x22A00000  ; float[6 * 2048] (48 KiB: holds 4x1940 R=128 LM head partials!)
%define ACT_ARGMAX_IDX      0x22A10000  ; u32[6 * 2048]   (48 KiB)
%define ACT_ARGMAX_OUT      0x22A20000  ; u32[6]
; GPU top-K candidate scratch (serve/sampling mode): per row 256 lists x 64 entries
; Stage-1 top-K scratch is addressed per row at row * 0x40000 (enq_topk_rows), so each array spans 5 * 0x40000 + 64 KiB
; (~1.31 MiB) for B_VERIFY = 6: the two arrays are 1.5 MiB apart so rows 4 and 5 of VAL do not run into IDX.
%define ACT_TOPK_VAL        0x22B00000  ; float[256 * 64] per row, row stride 0x40000
%define ACT_TOPK_IDX        0x22C80000  ; u32[256 * 64] per row, row stride 0x40000
%ifdef PF_GROUPS
%if PF_GROUPS > 128
%define ST_TOTAL_SIZE       0x70000000  ; 1792 MiB: 256 groups x 4 MiB arenas + grouped-MoE scratch (1024-token passes)
%elif PF_GROUPS > 64
%define ST_TOTAL_SIZE       0x50000000  ; 1280 MiB: 128 groups x 4 MiB arenas + grouped-MoE scratch
%else
%define ST_TOTAL_SIZE       0x38000000  ; 896 MiB: room for 64 groups x 4 MiB arenas + grouped-MoE scratch
%endif
%else
%define ST_TOTAL_SIZE       0x28000000  ; 640 MiB
%endif

; --- Executable Kernel & Kernarg GTT Arena (256 KiB = 0x40000) ---
%define KSLOT_GEMV_Q8       0x00000
%define KSLOT_GEMV_F32      0x01000
%define KSLOT_GEMV_BF16     0x02000
%define KSLOT_MOE_Q4K       0x03000
%define KSLOT_MOE_Q5K       0x04000
%define KSLOT_MOE_Q6K       0x05000
%define KSLOT_MOE_IQ4XS     0x06000
%define KSLOT_HC_NORM       0x07000
%define KSLOT_HC_PRE_MIX    0x08000
%define KSLOT_HC_COMBINE    0x09000
%define KSLOT_PLE_GATE      0x0A000
%define KSLOT_PLE_CONV_ADD  0x0B000
%define KSLOT_CONV4_SILU    0x0C000
%define KSLOT_DELTA128      0x0D000
%define KSLOT_QK_NORM_ROPE  0x0E000
%define KSLOT_GQA_GATE      0x0F000
%define KSLOT_MOE_ROUTER    0x10000
%define KSLOT_SWIGLU        0x11000
%define KSLOT_SCALE_SILU    0x12000
%define KSLOT_ADD_SHEXP     0x13000
%define KSLOT_ARGMAX_S1     0x14000
%define KSLOT_ARGMAX_S2     0x15000
%define KSLOT_ZERO_F32      0x16000
%define KSLOT_INIT_HC       0x17000
%define KSLOT_QUANT_Q8_1    0x18000
%define KSLOT_GEMV_Q5K      0x19000
%define KSLOT_MTP_PACK_EH   0x1A000
%define KSLOT_COPY_F32      0x1B000
%define KSLOT_GEMV_Q8_B4    0x1C000
%define KSLOT_CONV4_SILU_B4 0x1D000
%define KSLOT_GEMV_Q4_0     0x1E000
%define KSLOT_HC_COMB_NORM  0x20000     ; 8 KiB slot (5.6 KiB)
%define KSLOT_DELTA128_B4   0x22000     ; 12 KiB slot (~9.9 KiB VGPR-resident)
%define KSLOT_MOE_GU_Q4K    0x25000     ; 4 KiB
%define KSLOT_MOE_GU_Q5K    0x26000     ; 4 KiB
%define KSLOT_MOE_GU_IQ4XS  0x27000     ; 4 KiB
%define KSLOT_GEMV_Q4_0_B4  0x1F000     ; 4 KiB
%define KSLOT_MOE_DEDUP_B4  0x16800     ; 2 KiB (shares 0x16000..0x17000 with 60B k_zero_f32!)
%define KSLOT_MOE_DN_Q5K    0x17400     ; 3 KiB (shares 0x17000..0x18000 with 128B k_init_hc!)
%define KSLOT_MOE_DN_Q6K    0x18400     ; 3 KiB (shares 0x18000..0x19000 with 528B k_quant_q8_1!)
%define KSLOT_GEMV_Q4_0_B6  0x28000     ; 4 KiB (40 VGPRs, B=4/5/6)
%define KSLOT_GEMV_Q8_B6    0x29000     ; 4 KiB (40 VGPRs, B=4/5/6)
%define KSLOT_CONV4_SILU_B6 0x2A000     ; 4 KiB
%define KSLOT_MOE_DEDUP_B6  0x2B000     ; 4 KiB (up to 48 pairs)
%define KSLOT_DELTA128_B6   0x2C000     ; 16 KiB (168 VGPRs, 6 checkpoints)
%define KSLOT_HOST_EMB      0x30000     ; float[6 * 2048] (48 KiB) written by CPU
%define KSLOT_HOST_PLE      0x3C000     ; float[6 * 2048] (48 KiB) written by CPU
%define KSLOT_HOST_ARGMAX   0x48000     ; u32[6] read by CPU
%define KSLOT_HOST_TOPK     0x20000     ; per row 0x400: f32 val[64] @+0, u32 idx[64] @+0x100 (arena, read by CPU)
%define KSLOT_HC_UP_MIX_B4      0x49000     ; 4 KiB
%define KSLOT_RTR_DEDUP_B4      0x4A000     ; 4 KiB
%define KSLOT_MOE_GU_Q4K_B128   0x4C000     ; 4 KiB (B1: R=1 b128 Q4_K GU, 1.75x faster!)
%define KSLOT_DELTA128_B4_FAST  0x4D000     ; 4 KiB (B2: 256-WG b128 VOPD GDN, 518 GB/s!)
%define KSLOT_GDN_NORM_GATE_Q8  0x4E000     ; 4 KiB (B2: 128-WG GDN norm+gate+Q8_1 epilogue)
%define KSLOT_LMHEAD_B4_R128    0x4F000     ; 4 KiB (B3: 1940-WG R=128 248K LM head + local argmax)
%define KSLOT_LMHEAD_B1_R128    0x50000     ; 4 KiB (B3: 512-WG R=128 64K draft LM head + local argmax)
%define KSLOT_ARGMAX_PARTIALS   0x51000     ; 4 KiB (B3: Stage-2 argmax over R=128 partials)
%define KSLOT_MOE_GU_Q5K_B128   0x52000     ; 4 KiB (B1: R=1 b128 Q5_K GU, 44 VGPRs)
%define KSLOT_MOE_GU_IQ4XS_B128 0x53000     ; 4 KiB (B1: R=1 b128 IQ4_XS GU, 40 VGPRs)
%define KSLOT_MOE_DN_Q5K_B128   0x54000     ; 4 KiB (B1: Zero-K-loop b128 Q5_K DN, 44 VGPRs)
%define KSLOT_MOE_DN_Q6K_B128   0x55000     ; 4 KiB (B1: Zero-K-loop b128 Q6_K DN, 36 VGPRs)
%define KSLOT_GEMV_Q4_0_B4_FAST 0x56000     ; 4 KiB (B4: 2-wave b128 Q4_0 B=4, K>=2048, 48 VGPRs)
%define KSLOT_GEMV_Q8_B4_FAST   0x57000     ; 4 KiB (B4: 2-wave b128 Q8_0 B=4, K>=2048, 48 VGPRs)
%define KSLOT_GQA_GATE_FAST     0x58000     ; 4 KiB (VGPR-resident b128 GQA + sigmoid gate, 0 B LDS, 36 VGPRs)
%define KSLOT_GEMV_Q8_B4_K256   0x59000     ; 4 KiB (4-row/Wave32 b128 Q8_0 B=4, K=256 hc_up, 0 B LDS)
%define KSLOT_GEMV_Q8_B4_K8192  0x5A000     ; 4 KiB (8-wave b128 zero-K-loop Q8_0 B=4, K=8192 hc_dn, 128 B LDS)
%define KSLOT_TOPK_S1           0x5B000     ; 4 KiB (serve: per-WG top-K, K <= 64)
%define KSLOT_TOPK_S2           0x5C000     ; 4 KiB (serve: 256-way top-K merge)
%define KSLOT_GQA_SPLIT         0x5D000     ; 4 KiB (split-KV GQA stage 1: per-128-position partial softmax, F16 KV only)
%define KSLOT_GQA_COMBINE       0x5E000     ; 4 KiB (split-KV GQA stage 2: merge partials + sigmoid(gate))
%define KSLOT_GEMM_Q4_0_NT      0x5F000     ; 4 KiB (prefill: 16-token WMMA Q4_0 GEMM, PLASM_LAYER_MAJOR)
%define KSLOT_MOE_BIN_GRP       0x60000     ; 4 KiB (prefill: expert binning, PLASM_GROUPED_MOE)
%define KSLOT_MOE_GU_Q4K_GRP    0x61000     ; 12 KiB (gfx1151 port: ~6.8 KiB)
%define KSLOT_MOE_GU_Q5K_GRP    0x64000     ; 12 KiB (~7.8 KiB)
%define KSLOT_MOE_GU_IQ4XS_GRP  0x67000     ; 12 KiB (~8.7 KiB)
%define KSLOT_MOE_DN_Q5K_GRP    0x6A000     ; 8 KiB (~4.4 KiB)
%define KSLOT_MOE_DN_Q6K_GRP    0x6C000     ; 8 KiB (~5 KiB)
%define KSLOT_MOE_COMBINE_GRP   0x6E000     ; 4 KiB
%define KSLOT_GQA_SPLIT8        0x70000     ; 4 KiB (split-KV GQA stage 1 for prefill: 8 query heads per wave)
%define KSLOT_SCALE_SILU_G      0x71000     ; 4 KiB (group-batched k_scale_silu: one dispatch for all groups of a prefill pass)
%define KSLOT_HC_PRE_MIX_G      0x72000     ; 4 KiB (group-batched k_hc_pre_mix)
%define KSLOT_HC_COMB_NORM_G    0x73000     ; 8 KiB (group-batched k_hc_comb_norm)
%define KSLOT_GEMM_Q8_0_NT      0x76000     ; 4 KiB (Q8_0 x Q8_1 WMMA GEMM for the hyper-connection low-rank projections)
%define KSLOT_GEMM_Q5K_NT       0x77000     ; 8 KiB (Q5_K x Q8_1 WMMA GEMM for the MTP eh_proj; 4.3 KiB on gfx1201)
%define KSLOT_GDN_NORM_GATE_Q8_G 0x79000    ; 4 KiB (group-batched k_gdn_norm_gate_q8)
%define KSLOT_DELTA128_B4_PF    0x7A000     ; 8 KiB (prefill build of the delta kernel: stores only the last token's state)
%define KSLOT_CONV4_SILU_PF     0x7C000     ; 4 KiB (group-batched prefill build of k_conv4_silu_b4)
%define KSLOT_GEMM_Q4_0_NT2     0x7D000     ; 8 KiB (0093: two-tile Q4_0 GEMM; 4.1 KiB on gfx1151, outgrew the 4 KiB slot)
%define KSLOT_ATTN_PF_WMMA      0x7F000     ; 12 KiB (PLASM_ATTN_WMMA, gfx1151 only: flash-style f16 WMMA prefill attention, ~11 KB)
%define KSLOT_CODE_SIZE         0x82000     ; code arena
; profile buckets of the stage timer (-DPLASM_STAGE_PROF): addresses inside other kernels' slots that no kernel starts at, names for profreport only
%define KSLOT_STG_PRE           0x71400
%define KSLOT_STG_MIXER         0x71800
%define KSLOT_STG_FFN_A         0x71C00
%define KSLOT_STG_ROUTER        0x72400
%define KSLOT_STG_MOE           0x72800
%define KSLOT_STG_TAIL          0x72C00
%define KSLOT_STG_GEMM          0x73400
%define KSLOT_STG_OTHER         0x73800
%define KSLOT_KERNARG           0x4B000
%define KSLOT_KERNARG_BASE  0x50000     ; 5632 * 128B = 704 KiB kernarg ring for B=6 async AQL
%define KSLOT_KERNARG_STRIDE 128
%ifdef PF_GROUPS
%if PF_GROUPS > 128
%define KSLOT_RING_END      0x300000    ; 256-group pass: ~12.8K kernarg slots between syncs
%elif PF_GROUPS > 64
%define KSLOT_RING_END      0x200000    ; kernarg ring limit: a 128-group layer-major pass needs ~G x 50 kernarg slots between syncs
%else
%define KSLOT_RING_END      0x100000
%endif
%define KSLOT_PLE_STG       KSLOT_RING_END                       ; layer-major prefill: host-written PLE rows of the whole pass (8 KiB per token)
%define KSLOT_ARENA_SIZE    (KSLOT_RING_END + PF_GROUPS*0x8000)
%else
%define KSLOT_RING_END      0x100000
%define KSLOT_ARENA_SIZE    0x100000    ; 1 MiB
%endif
%define KSLOT_KA_SLACK      0x10000     ; the last 64 KiB of the arena is never handed out (overflow guard in rec_enqueue)

; Split-KV ("flash-decoding") attention: used with the F16 KV cache unless -DPLASM_NO_SPLIT_ATTN.
%ifdef KV_F16
%ifndef PLASM_NO_SPLIT_ATTN
%define SPLIT_ATTN 1
%endif
%endif
%define ATTN_NCH_MAX            (1 << (Q4_MAX_SEQ_LOG2 - 7))                ; chunks of 128 positions
%define ATTN_PART_O_BYTES       (64 * ATTN_NCH_MAX * 1024)                  ; 64 (token,head) ids x nch x 256 f32
%define ATTN_PART_BYTES         (ATTN_PART_O_BYTES + 64 * ATTN_NCH_MAX * 8) ; + (m, l) pairs

; Serve protocol / prefix cache
%define REQ_HDR                 16
%define REQ_EXT_MAX             64          ; extended request header: u32 n_snap (<= 8), u32 pos[n_snap]
%define REQ_F_SNAP              2           ; request flags bit 1: extended header present
%define SNAP_N                  6           ; prefix-cache snapshots (64 MiB each)
%define SNAP_TOKSTRIDE          (Q4_MAX_SEQ*4)
