# BillSum Week 4 confirmation

All eight confirmation runs completed on Tesla T4 GPUs using the learning rates selected in [Week 3](billsum_week3.md). Each run used 3,000 training examples per epoch, completed 564 optimizer updates across three epochs, and generated summaries for the same 500 tuning bills after each epoch. Each report records successful checkpoint reload and frozen-parameter checks.

| Method | Seed | Learning rate | Selected epoch | Tuning ROUGE-L | Checkpoint folder within the run |
|---|---:|---:|---:|---:|---|
| full_ft | 43 | 3e-05 | 3 | 37.7314 | best_epoch_3 |
| full_ft | 44 | 3e-05 | 3 | 36.8561 | best_epoch_3 |
| lora | 43 | 0.0003 | 3 | 35.8868 | best_epoch_3 |
| lora | 44 | 0.0003 | 3 | 36.0783 | best_epoch_3 |
| dora | 43 | 0.0003 | 3 | 36.3897 | best_epoch_3 |
| dora | 44 | 0.0003 | 3 | 35.9024 | best_epoch_3 |
| qlora | 43 | 0.0003 | 3 | 36.0137 | best_epoch_3 |
| qlora | 44 | 0.0003 | 3 | 35.9763 | best_epoch_3 |

The old instance (62567750) ran full FT, LoRA and DoRA for seed 43. Maintenance interrupted LoRA, which resumed from its checkpoint. The new instance (63231821) ran all four methods for seed 44 and QLoRA for seed 43. Each experiment used one GPU. Host and interruption differences matter when interpreting timing.
The first full FT attempt for seed 44 stopped before training when git rev-parse HEAD returned exit code 128. The new-instance ledger and attempt records preserve both attempts, including the retry that completed all 564 updates with the same settings
The eight reports share the Week 3 comparison key and matching source hashes, manifest hashes and recorded software environments. The 24 prediction files contain the same 500 tuning IDs in the same order. Their per-example scores reproduce the reported epoch means. Final held-out test scoring is scheduled for Week 5.
[Run reports, predictions, logs and per-instance ledgers](../results/billsum/week4/vast-confirm/) include each report’s best checkpoint path on its host. Keep those model folders for Week 5 alongside the four selected seed-42 checkpoints.
