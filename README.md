# lora-on-a-budget

Controlled comparison of full fine-tuning, LoRA, DoRA, and QLoRA
on a single 16 GB GPU.

## Task guides

- [BANKING77 / RoBERTa — Kunj](docs/banking77.md)
- [BillSum / Qwen — Jainish](docs/billsum.md)
- [BillSum Week 1 verification report](docs/billsum_week1.md)
- [BillSum Week 2 GPU check report](docs/billsum_week2.md)

## BANKING77 results (complete)

Test accuracy over 3 seeds on one T4: full fine-tuning 93.01, LoRA r=8 91.56,
head-only 21.41. LoRA is 1.45 points behind (95% interval [−2.13, −0.79]) while
using 2.6× less peak memory and a 129× smaller checkpoint, but it trains only
about 1.2× faster. At inference, merged LoRA is as fast as full fine-tuning
(11.2 vs 10.8 ms per 128-token call on a T4); unmerged it is about 1.6× slower. Details: [docs/banking77.md](docs/banking77.md).

## BillSum progress

Week 1 preparation checks and the CPU parameter audit were verified
in Kaggle. All 14 BillSum tests passed. The Week 1 report links to
the notebook, results, environment details, and failure/fix logs.

In Week 2, full fine-tuning, LoRA, DoRA, and 4-bit QLoRA each passed
20 successful optimizer updates on one Tesla T4 GPU. All four runs
passed checkpoint save/reload checks with a maximum absolute output
difference of 0.0.

The Week 2 report records memory and timing measurements, the QLoRA
frozen-bias fix, the tested environment, and the session reruns.
It links to the notebook, JSON reports, and logs.

These short checks establish compatibility for the tested configuration.
They do not establish summary quality or select a learning rate.

Week 3 learning-rate selection and the resource review are complete.
All eight seed-42 trials finished, and learning rates were selected
for all four methods. See [Week 3 report](docs/billsum_week3.md).

All eight [Week 4 confirmation runs](docs/billsum_week4.md) completed. [Week 5 test evaluation and profiling](docs/billsum_week5.md) are complete.

The blinded summary review (proposal Section 9.3) uses `scripts/billsum_review_packet.py` to build the packet
and `scripts/billsum_review_score.py` to unblind it and measure agreement between the two reviewers.

## Environments

Each task keeps its own pinned environment. We agreed on this instead of one shared lock file.
Every comparison in this project is within one task (BANKING77 methods against each other,
BillSum methods against each other), so no result compares runs from different environments.
Both tasks ran on one Tesla T4 with PyTorch 2.11.0+cu130 (BANKING77 on Kaggle, BillSum on Vast.ai).

| Task | Requirements file | Key versions used for all reported runs |
|---|---|---|
| BANKING77 / RoBERTa | `requirements.txt` | Transformers 5.22.1, PEFT 0.21.2 |
| BillSum / Qwen | `requirements-billsum-week3.txt` | Python 3.13, Transformers 5.20.2, PEFT 0.21.2, bitsandbytes 0.50.2, rouge-score 0.1.2 |

`requirements-billsum.txt` is an earlier CPU-only candidate and was not used for any reported result.
Each run's exact versions are also saved in its run ledger or environment record.

## License

Project code: MIT (see [LICENSE](LICENSE)). Datasets, models, and libraries keep
their own licenses: see [BANKING77 notices](docs/banking77-third-party-notices.md)
and [BillSum notices](docs/billsum-third-party-notices.md).
