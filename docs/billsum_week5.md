# BillSum Week 5

## Held-out test results

Full fine-tuning scored highest on mean test ROUGE-L. All four methods used the same 500 held-out bills and the selected checkpoint for each of seeds 42, 43, and 44. Values show mean ± sample standard deviation across seeds. ROUGE is stemmed per-bill F1 multiplied by 100, averaged over bills. The final column pools outputs across seeds.

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Mean output tokens | At 256-token limit |
|---|---:|---:|---:|---:|---:|
| full_ft | 51.40 ± 0.61 | 30.83 ± 0.25 | 37.69 ± 0.31 | 196.25 ± 2.90 | 46.9% |
| lora | 48.96 ± 0.42 | 29.72 ± 0.51 | 37.11 ± 0.33 | 193.87 ± 3.47 | 55.3% |
| dora | 48.78 ± 0.43 | 29.58 ± 0.43 | 36.91 ± 0.30 | 193.32 ± 3.01 | 54.7% |
| qlora | 48.36 ± 0.24 | 28.95 ± 0.41 | 36.41 ± 0.27 | 197.03 ± 6.42 | 57.9% |
| Lead-3 | 15.99 | 9.20 | 11.22 | 42.48 | 1.6% |

Lead-3 uses the first three sentences of the bill text visible within the model's 1,024-token prompt budget. We used a deterministic sentence boundary at whitespace following a period, question mark, or exclamation mark. Abbreviations followed by whitespace can therefore split a sentence. The extract is capped at 256 Qwen tokens and scored against the full reference. The baseline has one result per bill. Model output lengths include any emitted EOS token.

## Inference latency

Tesla T4, batch size one, fixed 512-token tuning prompt, exactly 64 new tokens, greedy decoding. Each configuration used 20 warmups followed by 100 CUDA-synchronized timed calls. P95 uses nearest rank. Measurements apply to this fixed prompt.

| Seed-44 configuration | Median ms | P95 ms |
|---|---:|---:|
| full_ft | 1756.2 | 1765.2 |
| lora_unmerged | 3745.0 | 3756.2 |
| lora_merged | 1819.9 | 1826.0 |
| dora | 7615.9 | 7676.4 |
| qlora | 4172.4 | 4313.6 |

Merged LoRA was 2.06× as fast as unmerged LoRA by median latency. The two configurations generated identical tokens on the probe. Their maximum absolute final-position logit difference was 0.03515625.

## Storage

| Seed-44 method | Best checkpoint (bytes) | Deployment files (bytes) |
|---|---:|---:|
| full_ft | 1,988,199,289 | 1,987,589,933 |
| lora | 29,680,868 | 1,017,227,496 |
| dora | 30,920,283 | 1,018,466,911 |
| qlora | 29,680,868 | 1,017,227,496 |

The checkpoint column sums every inventoried file in the saved directory. Each directory includes a 609,356-byte reload probe, which explains the difference from the profiler’s checkpoint byte count. Full FT deployment excludes the reload probe. Adapter deployment counts one complete cached base snapshot (999,586,188 bytes) plus adapter weights and configuration. Multiple adapters can share the base. QLoRA uses the cached base files for loading and quantizes at load time. These figures describe on-disk files. The profiler merged LoRA in memory, so a serialized merged deployment size was not measured.

## Evidence

[Test metrics by seed](../results/billsum/week5/test_summary.csv) · [Test predictions](../results/billsum/week5/test/) · [Lead-3 predictions](../results/billsum/week5/lead3.json) · [Lead-3 script](../scripts/billsum_lead3.py) · [Raw timings and storage inventory](../results/billsum/week5/profile/)
