# ============================================================================
# baremetal/Makefile - Plasm (pl.asm) Bare-Metal AMD RDNA4 (gfx1201) UEFI Build
# ============================================================================

NASM     ?= nasm
CC       ?= gcc
LD       ?= ld
OBJCOPY  ?= objcopy
PYTHON   ?= python3
BUILD    ?= build
Q4_KDIR  := ../kernels/gfx1201/qwen4/kernels
Q4_KOUT  := $(BUILD)/qwen4_k
DF_Q4DIR := ../kernels/gfx1201/qwen4-dflash2/q4_kernels
DF_KDIR  := ../kernels/gfx1201/qwen4-dflash2/kernels
EXL3_KDIR := ../kernels/gfx1201/qwen4-exl3/kernels
EXL3_EDIR := ../kernels/gfx1201/qwen4-exl3/q4_extra
DF_KOUT  := $(BUILD)/qwen4_df_k
EXL3_KOUT := $(BUILD)/qwen4_exl3_k
RDNA_PY  := ../toolchain/rdna.py
RDNA_INC := ../toolchain/rdna4_gfx12.inc

Q4_KERNELS := \
	k_gemv_q8 k_gemv_f32 k_gemv_bf16 k_gemv_q5k \
	k_moe_q4k k_moe_q5k k_moe_q6k k_moe_iq4xs \
	k_hc_norm k_hc_pre_mix k_hc_combine \
	k_ple_gate k_ple_conv_add k_conv4_silu k_delta128 \
	k_qk_norm_rope k_gqa_gate k_moe_router k_swiglu k_scale_silu \
	k_add_shexp k_argmax_s1 k_argmax_s2 k_zero_f32 k_init_hc \
	k_quant_q8_1 k_mtp_pack_eh k_copy_f32 \
	k_gemv_q8_b4 k_delta128_b4 k_conv4_silu_b4 k_gemv_q4_0 \
	k_hc_comb_norm k_moe_gu_q4k k_moe_gu_q5k k_moe_gu_iq4xs \
	k_gemv_q4_0_b4 k_moe_dedup_b6 k_moe_dn_q5k k_moe_dn_q6k \
	k_moe_gu_q4k_b128 k_delta128_b4_fast k_gdn_norm_gate_q8 \
	k_lmhead_q4_0_b4_r128 k_lmhead_q4_0_b1_r128 k_argmax_partials \
	k_moe_gu_q5k_b128 k_moe_gu_iq4xs_b128 k_moe_dn_q5k_b128 k_moe_dn_q6k_b128 \
	k_gemv_q4_0_b4_fast k_gemv_q8_b4_fast k_gqa_gate_fast \
	k_gemv_q8_b4_k256 k_gemv_q8_b4_k8192

Q4_BINS := $(addprefix $(Q4_KOUT)/,$(addsuffix .bin,$(Q4_KERNELS)))

DF_Q4_KERNELS := \
	k_gemv_q8 k_gemv_f32 k_gemv_bf16 k_gemv_q4_0 \
	k_moe_q4k k_moe_q5k k_moe_q6k k_moe_iq4xs \
	k_hc_norm k_hc_pre_mix k_hc_combine k_hc_comb_norm \
	k_ple_gate k_ple_conv_add k_conv4_silu k_delta128 \
	k_qk_norm_rope k_gqa_gate k_moe_router k_swiglu k_scale_silu \
	k_argmax_s1 k_argmax_s2 k_init_hc k_quant_q8_1 k_copy_f32 \
	k_gdn_norm_gate_q8 k_argmax_partials \
	k_gemv_q4_0_b8 k_gemv_q4_0_b8_fast k_gemv_q4_0_b8_k512 \
	k_gemv_q8_b8 k_gemv_q8_b8_fast k_gemv_q8_b8_k256 k_gemv_q8_b8_k8192 \
	k_gemv_f32_b8 k_gemv_bf16_b8 k_gemv_bf16_b8_fast \
	k_conv4_silu_b8 k_delta128_b8_fast k_delta128_b8_sparse k_gqa_gate_fast \
	k_hc_up_mix_b8 k_ple_conv_add_b8 k_shexp_gu_q4_0_b8 k_router_dedup_b8 \
	k_moe_gu_q4k_b8_sr_q8 k_moe_gu_q5k_b8_sr_q8 k_moe_gu_iq4xs_b8_sr_q8 \
	k_moe_dn_q5k_b8_pipe k_moe_dn_q6k_b8_pipe k_lmhead_q4_0_b8_r128

DF_KERNELS := \
	k_df_quant_q8_1 k_df_swiglu k_df_rmsnorm k_df_dyn_conv \
	k_df_qk_norm_rope k_df_causal_gqa k_df_gemv_q8_b8 \
	k_df_lmhead_q4_0_b7_topk16_r128 k_df_topk16_s2_r128 \
	k_df_wmma_fp4_b8 k_df_causal_gqa_splitkv k_df_gqa_reduce \
	k_head_verify_topk16_q4_0_b7 k_head_verify_topk16_chunk_q4_0_b7

DF_EXL3_KERNELS := \
	k_head_screen_2bit_b8 k_head_pick_top4x64 k_head_pick_toph k_head_verify_rows_q4_0_b8

DF_Q4_BINS   := $(addprefix $(DF_KOUT)/,$(addsuffix .bin,$(DF_Q4_KERNELS)))
DF_K_BINS    := $(addprefix $(DF_KOUT)/,$(addsuffix .bin,$(DF_KERNELS)))
DF_EXL3_BINS := $(addprefix $(DF_KOUT)/,$(addsuffix .bin,$(DF_EXL3_KERNELS)))
DF_ALL_BINS  := $(DF_Q4_BINS) $(DF_K_BINS) $(DF_EXL3_BINS)

EXL3_Q4_KERNELS := \
	k_gemv_q8 k_gemv_f32 k_gemv_bf16 \
	k_hc_norm k_hc_pre_mix k_hc_combine k_hc_comb_norm \
	k_ple_gate k_ple_conv_add k_conv4_silu \
	k_qk_norm_rope k_gqa_gate k_moe_router k_swiglu k_scale_silu \
	k_init_hc k_quant_q8_1 k_copy_f32 \
	k_gemv_q8_b8 k_gemv_q8_b8_fast k_gemv_q8_b8_k256 k_gemv_q8_b8_k8192 \
	k_gemv_f32_b8 k_gemv_bf16_b8 k_gemv_bf16_b8_fast \
	k_conv4_silu_b8 k_delta128_b8_sparse k_gqa_gate_fast \
	k_hc_up_mix_b8 k_ple_conv_add_b8 k_router_dedup_b8

EXL3_EXTRA_KERNELS := \
	k_delta128_f32 k_gdn_norm_gate_f32 k_moe_dedup_b1

EXL3_I8_KERNELS := \
	k_exl3_i8_k4_b8 k_exl3_i8_k6_b8 \
	k_exl3_i8_moe_gu_k4_b8 k_exl3_i8_moe_dn_k4_b8 \
	k_reduce_split_u k_reduce_split_k k_hc_comb_norm_red16 \
	k_exl3_fwht_q8_b8 k_exl3_i8_k4_b8_preq k_exl3_i8_k6_b8_preq \
	k_exl3_moe_fwht_q8_b8 k_exl3_i8_moe_gu_k4_b8_preq \
	k_head_screen_2bit_b8_wmma k_head_pick_toph k_head_verify_rows_q4_0_b8

EXL3_B16_I8_KERNELS := \
	k_exl3_i8_k4_b16 k_exl3_i8_k6_b16 \
	k_exl3_i8_moe_gu_k4_b16 k_exl3_i8_moe_dn_k4_b16 \
	k_router_dedup_b16 k_reduce_split_u_b16 k_reduce_split_k_b16 \
	k_head_screen_2bit_b16_wmma k_head_screen_2bit_b8_wmma \
	k_head_pick_toph k_head_verify_rows_q4_0_b8

EXL3_DF_KERNELS := \
	k_df_quant_q8_1 k_df_swiglu k_df_rmsnorm k_df_dyn_conv \
	k_df_qk_norm_rope k_df_causal_gqa k_df_gemv_q8_b8 \
	k_df_topk16_s2_r128 \
	k_df_wmma_fp4_b8 k_df_causal_gqa_splitkv k_df_gqa_reduce \
	k_head_verify_topk16_chunk_q4_0_b7

EXL3_Q4_BINS    := $(addprefix $(EXL3_KOUT)/,$(addsuffix .bin,$(EXL3_Q4_KERNELS)))
EXL3_EXTRA_BINS := $(addprefix $(EXL3_KOUT)/,$(addsuffix .bin,$(EXL3_EXTRA_KERNELS)))
EXL3_I8_BINS    := $(addprefix $(EXL3_KOUT)/,$(addsuffix .bin,$(EXL3_I8_KERNELS)))
EXL3_B16_I8_BINS := $(addprefix $(EXL3_KOUT)/,$(addsuffix .bin,$(EXL3_B16_I8_KERNELS)))
EXL3_DF_BINS    := $(addprefix $(EXL3_KOUT)/,$(addsuffix .bin,$(EXL3_DF_KERNELS)))
EXL3_ALL_BINS   := $(EXL3_Q4_BINS) $(EXL3_EXTRA_BINS) $(EXL3_I8_BINS) $(EXL3_DF_BINS)
EXL3_B16_ALL_BINS := $(EXL3_Q4_BINS) $(EXL3_EXTRA_BINS) $(EXL3_B16_I8_BINS) $(EXL3_DF_BINS)

EFI_SRCS := \
	efi/entry.asm efi/pe32plus.inc efi/console.inc efi/runtime.inc \
	efi/pci_acpi.inc efi/state.inc \
	drivers/amd_gfx12/pci_ids.inc drivers/amd_gfx12/amd_gpuvm.asm \
	drivers/amd_gfx12/amd_probe.inc drivers/amd_gfx12/amd_m1.inc \
	drivers/amd_gfx12/amd_m2.inc

.PHONY: all efi qwen4-efi qwen4-dflash2-efi qwen4-exl3-int8-efi qwen4-exl3-int8-b16-efi verify-q4-kernels verify-df-kernels verify-exl3-kernels verify-exl3-b16-kernels test-gpuvm clean

all: efi qwen4-efi qwen4-dflash2-efi qwen4-exl3-int8-efi

$(BUILD) $(Q4_KOUT) $(DF_KOUT) $(EXL3_KOUT):
	mkdir -p $@

$(Q4_KOUT)/%.bin: $(Q4_KDIR)/%.asm $(RDNA_INC) | $(Q4_KOUT)
	$(NASM) -I $(Q4_KDIR)/ -f bin -o $@ $<

$(DF_Q4_BINS): $(DF_KOUT)/%.bin: $(DF_Q4DIR)/%.asm $(RDNA_INC) | $(DF_KOUT)
	$(NASM) -I $(DF_Q4DIR)/ -f bin -o $@ $<

$(DF_K_BINS): $(DF_KOUT)/%.bin: $(DF_KDIR)/%.asm $(RDNA_INC) | $(DF_KOUT)
	$(NASM) -I $(DF_KDIR)/ -f bin -o $@ $<

$(DF_EXL3_BINS): $(DF_KOUT)/%.bin: $(EXL3_KDIR)/%.asm $(RDNA_INC) | $(DF_KOUT)
	$(NASM) -I $(EXL3_KDIR)/ -f bin -o $@ $<

$(EXL3_Q4_BINS): $(EXL3_KOUT)/%.bin: $(DF_Q4DIR)/%.asm $(RDNA_INC) | $(EXL3_KOUT)
	$(NASM) -I $(DF_Q4DIR)/ -f bin -o $@ $<

$(EXL3_EXTRA_BINS): $(EXL3_KOUT)/%.bin: $(EXL3_EDIR)/%.asm $(RDNA_INC) | $(EXL3_KOUT)
	$(NASM) -I $(EXL3_EDIR)/ -f bin -o $@ $<

$(sort $(EXL3_I8_BINS) $(EXL3_B16_I8_BINS)): $(EXL3_KOUT)/%.bin: $(EXL3_KDIR)/%.asm $(RDNA_INC) | $(EXL3_KOUT)
	$(NASM) -I $(EXL3_KDIR)/ -f bin -o $@ $<

$(EXL3_DF_BINS): $(EXL3_KOUT)/%.bin: $(DF_KDIR)/%.asm $(RDNA_INC) | $(EXL3_KOUT)
	$(NASM) -I $(DF_KDIR)/ -f bin -o $@ $<

verify-q4-kernels: $(Q4_BINS)
	@pass=0; total=0; \
	for b in $(Q4_BINS); do \
		total=$$((total+1)); \
		$(PYTHON) $(RDNA_PY) --skip-desc 256 "$$b" >/dev/null && pass=$$((pass+1)) || exit 1; \
	done; \
	echo "rdna.py verify (qwen4): $$pass/$$total PASS"

verify-df-kernels: $(DF_ALL_BINS)
	@pass=0; total=0; \
	for b in $(DF_ALL_BINS); do \
		total=$$((total+1)); \
		$(PYTHON) $(RDNA_PY) --skip-desc 256 "$$b" >/dev/null && pass=$$((pass+1)) || exit 1; \
	done; \
	echo "rdna.py verify (dflash2): $$pass/$$total PASS"

verify-exl3-kernels: $(EXL3_ALL_BINS)
	@pass=0; total=0; \
	for b in $(EXL3_ALL_BINS); do \
		total=$$((total+1)); \
		$(PYTHON) $(RDNA_PY) --skip-desc 256 "$$b" >/dev/null && pass=$$((pass+1)) || exit 1; \
	done; \
	echo "rdna.py verify (exl3-int8): $$pass/$$total PASS"

verify-exl3-b16-kernels: $(EXL3_B16_ALL_BINS)
	@pass=0; total=0; \
	for b in $(EXL3_B16_ALL_BINS); do \
		total=$$((total+1)); \
		$(PYTHON) $(RDNA_PY) --skip-desc 256 "$$b" >/dev/null && pass=$$((pass+1)) || exit 1; \
	done; \
	echo "rdna.py verify (exl3-int8-b16): $$pass/$$total PASS"

$(BUILD)/BOOTX64.EFI: $(EFI_SRCS) drivers/amd_gfx12/amd_m3.inc drivers/amd_gfx12/rdna4_decode_gfx12.inc $(RDNA_INC) | $(BUILD)
	$(NASM) -Wall -Werror -w-unknown-warning -w-reloc-rel-dword -f bin -o $@ efi/entry.asm
	@echo "Built $@ ($$(stat -c%s $@) bytes)"

$(BUILD)/BOOTX64_QWEN4.EFI: $(EFI_SRCS) drivers/amd_gfx12/amd_qwen4.inc $(Q4_BINS) | $(BUILD)
	$(NASM) -Wall -Werror -w-unknown-warning -w-reloc-rel-dword -DQWEN4_ENGINE -f bin -o $@ efi/entry.asm
	@echo "Built $@ ($$(stat -c%s $@) bytes)"

$(BUILD)/dflash2_cpu_bm.bin: drivers/amd_gfx12/dflash2_cpu_bm.c drivers/amd_gfx12/dflash2_cpu_bm.ld | $(BUILD)
	$(CC) -O3 -march=znver5 -mavx512vnni -mavx512bf16 -ffreestanding -fno-stack-protector \
		-fno-plt -fPIE -fvisibility=hidden -mno-red-zone -fno-jump-tables \
		-fno-asynchronous-unwind-tables -fno-ident -fno-tree-loop-distribute-patterns \
		-Wall -Wextra -Werror -c drivers/amd_gfx12/dflash2_cpu_bm.c -o $(BUILD)/dflash2_cpu_bm.o
	$(LD) -T drivers/amd_gfx12/dflash2_cpu_bm.ld -nostdlib --gc-sections -o $(BUILD)/dflash2_cpu_bm.elf $(BUILD)/dflash2_cpu_bm.o
	$(OBJCOPY) -O binary $(BUILD)/dflash2_cpu_bm.elf $@
	@echo "Built $@ ($$(stat -c%s $@) bytes)"

$(BUILD)/BOOTX64_QWEN4_DFLASH2.EFI: $(EFI_SRCS) efi/smp.inc drivers/amd_gfx12/amd_qwen4_dflash2.inc drivers/amd_gfx12/prompt_lookup.inc $(BUILD)/dflash2_cpu_bm.bin $(DF_ALL_BINS) | $(BUILD)
	$(NASM) -Wall -Werror -w-unknown-warning -w-reloc-rel-dword -DQWEN4_DFLASH2 -f bin -o $@ efi/entry.asm
	@echo "Built $@ ($$(stat -c%s $@) bytes)"

$(BUILD)/BOOTX64_QWEN4_EXL3_INT8.EFI: $(EFI_SRCS) efi/smp.inc drivers/amd_gfx12/amd_qwen4_exl3_int8.inc drivers/amd_gfx12/prompt_lookup.inc $(BUILD)/dflash2_cpu_bm.bin $(EXL3_ALL_BINS) | $(BUILD)
	$(NASM) -Wall -Werror -w-unknown-warning -w-reloc-rel-dword -DQWEN4_EXL3_INT8 -f bin -o $@ efi/entry.asm
	@echo "Built $@ ($$(stat -c%s $@) bytes)"

$(BUILD)/BOOTX64_QWEN4_EXL3_INT8_B16.EFI: $(EFI_SRCS) efi/smp.inc drivers/amd_gfx12/amd_qwen4_exl3_int8_b16.inc drivers/amd_gfx12/prompt_lookup.inc $(BUILD)/dflash2_cpu_bm.bin $(EXL3_B16_ALL_BINS) | $(BUILD)
	$(NASM) -Wall -Werror -w-unknown-warning -w-reloc-rel-dword -DQWEN4_EXL3_INT8_B16 -f bin -o $@ efi/entry.asm
	@echo "Built $@ ($$(stat -c%s $@) bytes)"

efi: $(BUILD)/BOOTX64.EFI

qwen4-efi: verify-q4-kernels $(BUILD)/BOOTX64_QWEN4.EFI

qwen4-dflash2-efi: verify-df-kernels $(BUILD)/BOOTX64_QWEN4_DFLASH2.EFI

qwen4-exl3-int8-efi: verify-exl3-kernels $(BUILD)/BOOTX64_QWEN4_EXL3_INT8.EFI

qwen4-exl3-int8-b16-efi: verify-exl3-b16-kernels $(BUILD)/BOOTX64_QWEN4_EXL3_INT8_B16.EFI

test-gpuvm:
	$(PYTHON) tests/test_amd_gpuvm.py

clean:
	rm -rf $(BUILD)
