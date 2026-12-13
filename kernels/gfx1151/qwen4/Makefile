BUILD := build
MTP_K ?= 3
# experiments for the host layer, e.g. make NASM_EXTRA='-DPLASM_BAR_ALL -DPLASM_GCR_BAR=0x103C0'
NASM_EXTRA ?=
# extra nasm flags for the standalone kernel binaries only, e.g. make KEXTRA=-DGEMM_NO_MATH test-gemm (timing experiments)
KEXTRA ?=
# KV cache element type: f16 (default: half the memory, split-KV attention) or f32 (old 4-byte cache).
# Changing it needs a 'make clean'.   make KV_TYPE=f32
KV_TYPE ?= f16
ifeq ($(KV_TYPE),f16)
KVDEF := -DKV_F16
else ifeq ($(KV_TYPE),f32)
KVDEF :=
else
$(error KV_TYPE must be f32 or f16)
endif
SEQ_LOG2 ?= 15
KERNELS := k_gemv_q8 k_gemv_f32 k_gemv_bf16 k_gemv_q5k k_moe_q4k k_moe_q5k k_moe_q6k k_moe_iq4xs \
           k_hc_norm k_hc_pre_mix k_hc_combine k_ple_gate k_ple_conv_add \
           k_conv4_silu k_delta128 k_qk_norm_rope k_gqa_gate \
           k_moe_router k_swiglu k_scale_silu k_add_shexp \
           k_argmax_s1 k_argmax_s2 k_zero_f32 k_init_hc k_quant_q8_1 \
           k_mtp_pack_eh k_copy_f32 k_gemv_q8_b4 k_delta128_b4 k_conv4_silu_b4 k_gemv_q4_0 k_hc_comb_norm \
           k_moe_gu_q4k k_moe_gu_q5k k_moe_gu_iq4xs k_gemv_q4_0_b4 k_moe_dedup_b4 \
           k_moe_dn_q5k k_moe_dn_q6k k_hc_up_mix_b4 k_router_select_dedup_b4 \
           k_gemv_q4_0_b6 k_gemv_q8_b6 k_conv4_silu_b6 k_delta128_b6 k_moe_dedup_b6 \
           k_moe_gu_q4k_b128 k_moe_gu_q5k_b128 k_moe_gu_iq4xs_b128 \
           k_moe_dn_q5k_b128 k_moe_dn_q6k_b128 \
           k_gemv_q4_0_b4_fast k_gemv_q8_b4_fast \
           k_delta128_b4_fast k_gdn_norm_gate_q8 \
           k_lmhead_q4_0_b4_r128 k_lmhead_q4_0_b1_r128 k_argmax_partials \
           k_gqa_gate_fast k_gemv_q8_b4_k256 k_gemv_q8_b4_k8192 \
           k_topk_s1 k_topk_s2 k_gqa_split k_gqa_combine k_gqa_split8 k_gemm_q4_0_nt k_moe_bin k_moe_gu_q4k_grp k_moe_dn_q5k_grp k_moe_combine k_moe_gu_q5k_grp k_moe_dn_q6k_grp k_moe_gu_iq4xs_grp k_scale_silu_g k_moe_router_g k_swiglu_g k_hc_pre_mix_g k_hc_comb_norm_g k_gemm_q8_0_nt k_gemm_q5k_nt k_gdn_norm_gate_q8_g k_delta128_b4_pf k_conv4_silu_pf
# gfx1151 only (the kernel file exists only in the generated gfx1151 tree): layer-major builds use the WMMA flash-attention
# prefill kernel by default; -DPLASM_NO_ATTN_WMMA in NASM_EXTRA selects the old split-KV VALU attention, and -DPLASM_ATTN_WMMA
# forces the WMMA kernel on any build that has the file.
ifneq (,$(wildcard kernels/k_attn_pf_wmma.asm))
ifneq (,$(findstring PLASM_LAYER_MAJOR,$(NASM_EXTRA)))
ifeq (,$(findstring PLASM_NO_ATTN_WMMA,$(NASM_EXTRA)))
ifeq (,$(findstring PLASM_ATTN_WMMA,$(NASM_EXTRA)))
override NASM_EXTRA += -DPLASM_ATTN_WMMA
endif
endif
endif
endif
ifneq (,$(findstring PLASM_ATTN_WMMA,$(NASM_EXTRA)))
KERNELS += k_attn_pf_wmma
endif
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all verify run clean test-topk test-gqa test-gqa8 test-gemm test-gemm8 test-gemm5 test-bin test-gu test-dn test-comb test-gu5 test-dn6 test-guiq

all: $(BUILD)/qwen4_kfd

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm ../../../toolchain/rdna35_gfx1151.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror $(KVDEF) $(KEXTRA) -I kernels -f bin $< -o $@

# group-batched variants include the plain kernel's source
$(BUILD)/k_scale_silu_g.bin: kernels/k_scale_silu.asm kernels/q8_1_inline.inc
$(BUILD)/k_hc_pre_mix_g.bin: kernels/k_hc_pre_mix.asm kernels/q8_1_inline.inc
$(BUILD)/k_moe_router_g.bin: kernels/k_moe_router.asm
$(BUILD)/k_swiglu_g.bin: kernels/k_swiglu.asm kernels/q8_1_inline.inc
$(BUILD)/k_hc_comb_norm_g.bin: kernels/k_hc_comb_norm.asm kernels/q8_1_inline.inc
$(BUILD)/k_gdn_norm_gate_q8_g.bin: kernels/k_gdn_norm_gate_q8.asm kernels/q8_1_inline.inc
$(BUILD)/k_delta128_b4_pf.bin: kernels/k_delta128_b4_fast.asm
$(BUILD)/k_conv4_silu_pf.bin: kernels/k_conv4_silu_b4.asm

$(BUILD)/kfd.o: ../kfd.asm ../kfd_consts.inc | $(BUILD)
	nasm $(NASM_EXTRA) -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 $< -o $@

$(BUILD)/gguf_qwen4.o: gguf_qwen4.asm qwen4_consts.inc ../kfd_consts.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/tokenizer_qwen4.o: tokenizer_qwen4.asm ../kfd_consts.inc | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/main.o: main.asm qwen4_consts.inc ../kfd_consts.inc ../model_paths.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASM_EXTRA) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DMTP_K=$(MTP_K) -DQ4_MAX_SEQ_LOG2=$(SEQ_LOG2) $(KVDEF) -I.. -I. -f elf64 $< -o $@

$(BUILD)/qwen4_kfd: $(BUILD)/main.o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/qwen4_kfd
	@for k in $(KERNELS); do \
		python3 ../../../toolchain/rdna.py --arch gfx1151 --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/qwen4_kfd | grep -q INTERP
	readelf -lW $(BUILD)/qwen4_kfd | grep GNU_STACK

run: $(BUILD)/qwen4_kfd
	./$(BUILD)/qwen4_kfd

$(BUILD)/test_topk.o: test_topk.asm ../kfd_consts.inc $(BUILD)/k_topk_s1.bin $(BUILD)/k_topk_s2.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_topk: $(BUILD)/test_topk.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test of the GPU top-K kernels (needs /dev/kfd)
test-topk: $(BUILD)/test_topk
	python3 verify_topk.py --gen
	./$(BUILD)/test_topk
	python3 verify_topk.py --check

clean:
	rm -rf $(BUILD)

$(BUILD)/test_gqa.o: test_gqa.asm ../kfd_consts.inc $(BUILD)/k_gqa_split.bin $(BUILD)/k_gqa_combine.bin $(BUILD)/k_gqa_split8.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_gqa: $(BUILD)/test_gqa.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test of the split-KV attention kernels (F16 cache; needs /dev/kfd):
#   make clean && make KV_TYPE=f16 test-gqa
test-gqa:
ifneq ($(KV_TYPE),f16)
	$(error test-gqa needs KV_TYPE=f16 (the split kernels only exist for the F16 cache))
endif
	$(MAKE) $(BUILD)/test_gqa
	python3 verify_gqa_split.py --selftest
	python3 verify_gqa_split.py --gen
	./$(BUILD)/test_gqa
	python3 verify_gqa_split.py --check

# Same, for the prefill kernel k_gqa_split8 (8 query heads per wave) against the same float64 reference:
test-gqa8:
ifneq ($(KV_TYPE),f16)
	$(error test-gqa8 needs KV_TYPE=f16)
endif
	$(MAKE) $(BUILD)/test_gqa
	python3 verify_gqa_split.py --gen --split8
	./$(BUILD)/test_gqa
	python3 verify_gqa_split.py --check

$(BUILD)/test_gemm.o: test_gemm.asm ../kfd_consts.inc $(BUILD)/k_gemm_q4_0_nt.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_gemm: $(BUILD)/test_gemm.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test + benchmark of the prefill GEMM k_gemm_q4_0_nt (needs /dev/kfd)
test-gemm: $(BUILD)/test_gemm
	python3 verify_gemm.py --gen
	./$(BUILD)/test_gemm
	python3 verify_gemm.py --check

$(BUILD)/test_gemm8.o: test_gemm8.asm ../kfd_consts.inc $(BUILD)/k_gemm_q8_0_nt.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_gemm8: $(BUILD)/test_gemm8.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test of the Q8_0 GEMM k_gemm_q8_0_nt (needs /dev/kfd)
test-gemm8: $(BUILD)/test_gemm8
	python3 verify_gemm8.py --selftest
	python3 verify_gemm8.py --gen
	./$(BUILD)/test_gemm8
	python3 verify_gemm8.py --check

$(BUILD)/test_gemm5.o: test_gemm5.asm ../kfd_consts.inc $(BUILD)/k_gemm_q5k_nt.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_gemm5: $(BUILD)/test_gemm5.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test of the Q5_K GEMM k_gemm_q5k_nt (needs /dev/kfd)
test-gemm5: $(BUILD)/test_gemm5
	python3 verify_gemm5.py --selftest
	python3 verify_gemm5.py --gen
	./$(BUILD)/test_gemm5
	python3 verify_gemm5.py --check

$(BUILD)/test_bin.o: test_bin.asm ../kfd_consts.inc $(BUILD)/k_moe_bin.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_bin: $(BUILD)/test_bin.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test of the expert-binning kernel k_moe_bin (needs /dev/kfd)
test-bin: $(BUILD)/test_bin
	python3 verify_bin.py --selftest
	python3 verify_bin.py --gen
	./$(BUILD)/test_bin
	python3 verify_bin.py --check

$(BUILD)/test_gu.o: test_gu.asm ../kfd_consts.inc $(BUILD)/k_moe_bin.bin $(BUILD)/k_moe_gu_q4k_grp.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_gu: $(BUILD)/test_gu.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test + bandwidth benchmark of k_moe_bin -> k_moe_gu_q4k_grp (needs /dev/kfd)
test-gu: $(BUILD)/test_gu
	python3 verify_gu.py --selftest
	python3 verify_gu.py --gen
	./$(BUILD)/test_gu
	python3 verify_gu.py --check

$(BUILD)/test_dn.o: test_dn.asm ../kfd_consts.inc $(BUILD)/k_moe_bin.bin $(BUILD)/k_quant_q8_1.bin $(BUILD)/k_moe_dn_q5k_grp.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_dn: $(BUILD)/test_dn.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test + bandwidth benchmark of the grouped Q5_K down kernel (needs /dev/kfd)
test-dn: $(BUILD)/test_dn
	python3 verify_dn.py --selftest
	python3 verify_dn.py --gen
	./$(BUILD)/test_dn
	python3 verify_dn.py --check

$(BUILD)/test_comb.o: test_comb.asm ../kfd_consts.inc $(BUILD)/k_moe_bin.bin $(BUILD)/k_moe_combine.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_comb: $(BUILD)/test_comb.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test + benchmark of the deterministic MoE combine k_moe_combine (needs /dev/kfd)
test-comb: $(BUILD)/test_comb
	python3 verify_comb.py --selftest
	python3 verify_comb.py --gen
	./$(BUILD)/test_comb
	python3 verify_comb.py --check

$(BUILD)/test_gu5.o: test_gu5.asm ../kfd_consts.inc $(BUILD)/k_moe_bin.bin $(BUILD)/k_moe_gu_q5k_grp.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_gu5: $(BUILD)/test_gu5.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test + bandwidth benchmark of the grouped Q5_K gate/up kernel (needs /dev/kfd)
test-gu5: $(BUILD)/test_gu5
	python3 verify_gu5.py --selftest
	python3 verify_gu5.py --gen
	./$(BUILD)/test_gu5
	python3 verify_gu5.py --check

$(BUILD)/test_dn6.o: test_dn6.asm ../kfd_consts.inc $(BUILD)/k_moe_bin.bin $(BUILD)/k_quant_q8_1.bin $(BUILD)/k_moe_dn_q6k_grp.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_dn6: $(BUILD)/test_dn6.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test + bandwidth benchmark of the grouped Q6_K down kernel (needs /dev/kfd)
test-dn6: $(BUILD)/test_dn6
	python3 verify_dn6.py --selftest
	python3 verify_dn6.py --gen
	./$(BUILD)/test_dn6
	python3 verify_dn6.py --check

$(BUILD)/test_guiq.o: test_guiq.asm ../kfd_consts.inc $(BUILD)/k_moe_bin.bin $(BUILD)/k_moe_gu_iq4xs_grp.bin | $(BUILD)
	nasm $(NASMDEFS) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I.. -I. -f elf64 $< -o $@

$(BUILD)/test_guiq: $(BUILD)/test_guiq.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Standalone hardware test + bandwidth benchmark of the grouped IQ4_XS gate/up kernel (needs /dev/kfd)
test-guiq: $(BUILD)/test_guiq
	python3 verify_guiq.py --selftest
	python3 verify_guiq.py --gen
	./$(BUILD)/test_guiq
	python3 verify_guiq.py --check
