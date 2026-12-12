; Group-batched build of k_hc_comb_norm.asm (one dispatch for all groups of a layer-major prefill pass); see the GROUPED notes there.
%define GROUPED 1
%include "k_hc_comb_norm.asm"
