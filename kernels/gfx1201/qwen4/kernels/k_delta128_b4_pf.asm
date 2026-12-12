; Prefill build of k_delta128_b4_fast: only the last token of each 4-token group stores its state checkpoint (S_out[3]).
%define PF_LAST 1
%include "k_delta128_b4_fast.asm"
