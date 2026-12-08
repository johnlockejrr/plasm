# ============================================================================
# baremetal/Makefile - Plasm (pl.asm) Bare-Metal AMD RDNA4 (gfx1201) UEFI Build
# ============================================================================

NASM     ?= nasm
PYTHON   ?= python3
BUILD    ?= build
Q4_KDIR  := ../kernels/gfx1201/qwen4/kernels
Q4_KOUT  := $(BUILD)/qwen4_k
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

EFI_SRCS := \
	efi/entry.asm efi/pe32plus.inc efi/console.inc efi/runtime.inc \
	efi/pci_acpi.inc efi/state.inc \
	drivers/amd_gfx12/pci_ids.inc drivers/amd_gfx12/amd_gpuvm.asm \
	drivers/amd_gfx12/amd_probe.inc drivers/amd_gfx12/amd_m1.inc \
	drivers/amd_gfx12/amd_m2.inc

.PHONY: all efi qwen4-efi verify-q4-kernels test-gpuvm clean

all: efi qwen4-efi

$(BUILD) $(Q4_KOUT):
	mkdir -p $@

$(Q4_KOUT)/%.bin: $(Q4_KDIR)/%.asm $(RDNA_INC) | $(Q4_KOUT)
	$(NASM) -I $(Q4_KDIR)/ -f bin -o $@ $<

verify-q4-kernels: $(Q4_BINS)
	@pass=0; total=0; \
	for b in $(Q4_BINS); do \
		total=$$((total+1)); \
		$(PYTHON) $(RDNA_PY) "$$b" >/dev/null && pass=$$((pass+1)) || exit 1; \
	done; \
	echo "rdna.py verify: $$pass/$$total PASS"

$(BUILD)/BOOTX64.EFI: $(EFI_SRCS) drivers/amd_gfx12/amd_m3.inc drivers/amd_gfx12/rdna4_decode_gfx12.inc $(RDNA_INC) | $(BUILD)
	$(NASM) -Wall -Werror -w-unknown-warning -w-reloc-rel-dword -f bin -o $@ efi/entry.asm
	@echo "Built $@ ($$(stat -c%s $@) bytes)"

$(BUILD)/BOOTX64_QWEN4.EFI: $(EFI_SRCS) drivers/amd_gfx12/amd_qwen4.inc $(Q4_BINS) | $(BUILD)
	$(NASM) -Wall -Werror -w-unknown-warning -w-reloc-rel-dword -DQWEN4_ENGINE -f bin -o $@ efi/entry.asm
	@echo "Built $@ ($$(stat -c%s $@) bytes)"

efi: $(BUILD)/BOOTX64.EFI

qwen4-efi: verify-q4-kernels $(BUILD)/BOOTX64_QWEN4.EFI

test-gpuvm:
	$(PYTHON) tests/test_amd_gpuvm.py

clean:
	rm -rf $(BUILD)
