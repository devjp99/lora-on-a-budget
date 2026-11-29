Superseded E4 run (commit eb71b32, Tesla T4, 2026-11-28). Kept for the record, not used.

The merge check and storage numbers are valid. The latency numbers are not comparable across
setups: all timed calls ran inside one autocast context, so PyTorch reused cached fp16 copies of
weights that require grad. Full FT (all weights trainable) skipped the weight casts that the frozen
models paid on every call, making it look faster. Peak memory also included the previous setup's
model, which was still on the GPU. Fixed in the next commit: all weights frozen, one autocast
context per call, and the GPU cleared between setups.
