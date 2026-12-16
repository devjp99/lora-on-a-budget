# lora-on-a-budget

Controlled comparison of full fine-tuning, LoRA, DoRA, and QLoRA
on a single 16 GB GPU.

## Check both tasks on CPU

[Rebuild the saved analyses](docs/reproduction.md) with Python 3.12, without a GPU,
training checkpoints or raw data. The verification covers the learning-rate selections,
the two reproduction runs, the bootstrap intervals and the review scores.

- [All 30 core jobs with per-run quality and training costs](results/repro/core_runs.csv)
- [BANKING77 quality–cost comparison and combined runtime](results/repro/quality_cost.json)
- [BANKING77 quality–cost figure](results/analysis/fig_quality_cost.png) · [BillSum quality–cost figure](results/billsum/week6/fig_quality_cost.png)

## Task guides

- [BANKING77 / RoBERTa — Kunj](docs/banking77.md)
- [BillSum / Qwen — Jainish](docs/billsum.md)
- [BillSum Week 1 verification report](docs/billsum_week1.md)
- [BillSum Week 2 GPU check report](docs/billsum_week2.md)

## BANKING77 results (complete)

Test accuracy over 3 seeds on one T4: full fine-tuning 93.01, LoRA r=8 91.56,
head-only 21.41. LoRA is 1.45 points behind (95% interval [−2.13, −0.79]) while
using 62% less peak allocated memory and a 129× smaller checkpoint, but it trains only
about 1.2× faster. At inference, median latency was 11.2 ms for merged LoRA and 10.8 ms for full fine-tuning
per 128-token call on a T4. Unmerged LoRA took 17.4 ms. Details: [docs/banking77.md](docs/banking77.md).

## BillSum results

On 500 held-out bills across three seeds, full fine-tuning averaged 37.69 ROUGE-L
and LoRA averaged 37.11. The paired difference was −0.58 points (95% bootstrap
interval −1.58 to +0.36). The interval crosses the −1 point threshold, so the
evidence is inconclusive on whether LoRA stayed within one point of full fine-tuning.

LoRA reduced peak allocated training memory from 10.28 to 3.24 GiB. Training
took 1.99 hours per run on average, compared with 1.69 hours for full fine-tuning.
Merging the LoRA adapter reduced median inference latency from 3,745 to 1,820 ms
for a 512-token prompt and 64 generated tokens. Full fine-tuning took 1,756 ms.

- [Reproduce the analysis and review scores on CPU](docs/billsum.md#reproduce-the-billsum-results)
- [Per-seed scores, bootstrap intervals and quality–cost comparisons](results/billsum/week6/summary.md)
- [Summary ratings and agreement](results/billsum/review/summary.md)
- [Learning-rate selection](docs/billsum_week3.md) · [Confirmation runs](docs/billsum_week4.md) · [Test evaluation and profiling](docs/billsum_week5.md)

### Week 8 reproduction

The seed-42 BillSum full fine-tuning rerun matched all three original tuning
prediction files byte for byte. Both runs peaked at 36.98 tuning ROUGE-L
in epoch three after 564 updates. This check used the tuning set.

- [BillSum setup, verification commands and profiling limits](docs/billsum_week8.md)
- [Epoch comparison, token lengths and recorded hours](results/billsum/week8/comparison.json)
- [BANKING77 reproduction check](docs/banking77.md#week-8-reproduction-check)

## Environments

Each task uses a separate environment. The classifier requirements include version ranges.
Every comparison in this project is within one task (BANKING77 methods against each other,
BillSum methods against each other), so no result compares runs from different environments.
Each run used one Tesla T4 with PyTorch 2.11.0+cu130 (BANKING77 on Kaggle, BillSum on Vast.ai).

| Task | Requirements file | Key versions used for all reported runs |
|---|---|---|
| BANKING77 / RoBERTa | `requirements.txt` | Transformers 5.22.1, PEFT 0.21.2 |
| BillSum / Qwen | `requirements-billsum-week3.txt` | Python 3.13, Transformers 5.20.2, PEFT 0.21.2, bitsandbytes 0.50.2, rouge-score 0.1.2 |

For BillSum, the [T4 package snapshot](requirements-billsum-t4.lock)
records the external versions used in the core runs and rerun. See the
[setup steps](docs/billsum_week8.md#restore-the-training-environment) for the
Python and CUDA requirements.

`requirements-billsum.txt` is an earlier CPU-only candidate and was not used for any reported result.
Each run's exact versions are also saved in its run ledger or environment record.

The original `requirements.txt` and `requirements-billsum-week3.txt` do not pin PyTorch. All
reported runs used 2.11.0+cu130, and every run records its exact version. For new runs,
`requirements-banking77-t4.txt` and `requirements-billsum-t4.lock` pin that version. On Kaggle,
uninstall the preinstalled `torchao` 0.10.0 first (`pip uninstall -y torchao`), because PEFT 0.21.2
rejects it. The BANKING77 notebooks uninstall it, and the BillSum runner refuses to start if it is
present. For what the Week 1 pilots checked and what they did not, see `docs/banking77.md`
(Environment and pilot checks) and `docs/billsum.md`.

## License

Project code: MIT (see [LICENSE](LICENSE)). Datasets, models, and libraries keep
their own licenses: see [BANKING77 notices](docs/banking77-third-party-notices.md)
and [BillSum notices](docs/billsum-third-party-notices.md).
