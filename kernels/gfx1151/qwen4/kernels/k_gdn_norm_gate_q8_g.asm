; Group-batched build of k_gdn_norm_gate_q8.asm (one dispatch for all groups of a layer-major prefill pass); see the GROUPED notes there.
%define GROUPED 1
%include "k_gdn_norm_gate_q8.asm"
