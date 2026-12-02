# Kernel provenance

`wkv_npu.py` is adapted from `vllm_ascend/ops/triton/fla/fused_recurrent_rwkv7.py` on the target machine (vLLM Ascend project; Apache-2.0, with code adapted from flash-linear-attention under MIT). Original copyright notices remain in the source. `LICENSE-APACHE` and `LICENSE-MIT-FLA` contain the license texts.

The adaptation removes the vLLM runtime dependency and checkpoint/variable-length dispatch, accepts the native BF16 `negative_kk` / `kka` inputs directly, applies native raw decay `exp(-0.6065306597 * sigmoid(w))`, and retains FP32 `[key,value]` state. The native `[value,key]` state layout is transposed; outputs are checked against the equivalent CPU recurrence. Computation is inference only. Numeric differences from fused CUDA kernels are reported rather than hidden.
