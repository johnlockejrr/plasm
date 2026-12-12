; Group-batched prefill build of k_conv4_silu_b4.asm (one dispatch for all groups of a layer-major prefill pass); see the GROUPED notes there.
%define GROUPED 1
%include "k_conv4_silu_b4.asm"
