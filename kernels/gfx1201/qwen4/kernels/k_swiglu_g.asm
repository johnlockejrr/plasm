; Group-batched build of k_swiglu.asm (one dispatch for all groups of a layer-major prefill pass); see the GROUPED notes there.
%define GROUPED 1
%include "k_swiglu.asm"
