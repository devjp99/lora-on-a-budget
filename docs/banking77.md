# BANKING77 / RoBERTa-base (owner: Kunj Sevak)

Covers experiments **E1** (full fine-tuning vs. head-only vs. LoRA r=8) and **E3** (LoRA ranks 4, 8, 16).

## Data

| Split | Source | Count |
|---|---|---|
| train | released train, stratified, seed 2026 | 7,995 |
| tune | released train, stratified, seed 2026 | 2,001 |
| test | official test | 3,080 |

The planned split was 8,002 / 2,001 / 3,080. The duplicate check found **7 training
examples that exactly match test examples** (after lowercasing and collapsing spaces),
so they were removed from training. Test membership did not change. Four repeated
texts inside the training split were kept, because they are not leakage.
All of this is recorded in `manifests/banking77/meta.json`.

Source: [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets), CC BY 4.0.
The raw CSVs are downloaded into `data/raw/` and are not committed.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch && pip install -r requirements.txt && pip install -e .
python scripts/make_banking77_manifest.py          # rebuilds identical manifests
python -m pytest -q                                # offline smoke + loader tests (17)
LORA_BUDGET_ONLINE=1 python -m pytest -q           # same tests with real roberta-base
python scripts/param_audit_roberta.py              # checks counts vs proposal Table 1
python scripts/pilot_banking77.py --config configs/banking77/lora_r8.yaml
```

## Parameter counts (verified against proposal Table 1 with real weights)

| Setup | LoRA factors | Classification head | Trainable total |
|---|---|---|---|
| Full fine-tuning | 0 | 649,805 | 124,704,845 |
| Head-only | 0 | 649,805 | 649,805 |
| LoRA r=4 (alpha 8) | 147,456 | 649,805 | 797,261 |
| LoRA r=8 (alpha 16) | 294,912 | 649,805 | 944,717 |
| LoRA r=16 (alpha 32) | 589,824 | 649,805 | 1,239,629 |

## Files

- `scripts/make_banking77_manifest.py`: downloads, splits, deduplicates, writes manifests
- `src/lora_budget/data/banking77.py`: loads splits through the manifests, tokenizes, pads per batch
- `src/lora_budget/models/roberta.py`: builds full_ft / head_only / lora models, counts parameters
- `scripts/param_audit_roberta.py`: parameter audit
- `scripts/pilot_banking77.py`: 20-step pilot gate; writes `results/pilots/*.json` and `results/run_ledger.csv`
- `tests/`: loader validation and smoke tests
- `configs/banking77/*.yaml`: settings from proposal Table 5
- `notebooks/week1_banking77_pilot.ipynb`: runs all of the above on a Kaggle T4

## Week 2: learning-rate search (E1, seed 42)

Each run trains for 5 epochs, scores the tuning set (accuracy, macro-F1) after every epoch,
and keeps the best epoch (ties go to the earlier epoch). The test set is not used.

```bash
python scripts/train_banking77.py --config configs/banking77/lora_r8.yaml --lr 1e-4 --seed 42 --phase lr_search
python scripts/select_lr_banking77.py      # writes results/selected_lr_banking77.json
```

- `results/train_ledger.csv`: one row per run (status, best epoch, tuning scores, memory, time)
- `results/runs/<run_id>.json`: per-epoch log for each run
- If a session stops, rerun the same command with `--resume`
- Learning-rate rule: highest tuning accuracy; ties go to the earlier best epoch, then the smaller learning rate

### Week 2 results (seed 42, tuning set, one T4)

| Method | Picked LR | Tune accuracy | Tune macro-F1 | Best epoch |
|---|---|---|---|---|
| Full fine-tuning | 3e-5 | 91.85 | 91.78 | 5 |
| LoRA r=8 | 3e-4 | 90.45 | 90.56 | 5 |
| Head-only | 3e-4 | 22.14 | 15.86 | 5 |

Head-only is under-trained, not broken. Its training loss only went from 4.31 to 3.88
in 5 epochs (random guessing over 77 classes is ln 77 = 4.34), and tuning accuracy was
still going up at epoch 5.

## Week 3: seed confirmation (E1) and rank sweep (E3)

- Confirmation: each method reruns its picked LR with seeds 43 and 44 (`--phase confirm`).
  The seed-42 pick counts as the first seed, so every method has 3 seeds.
- E3: LoRA r=4 and r=16 at seed 42 with the LoRA r=8 learning rate (`--phase rank_sweep`).
  Rank 8 reuses the E1 seed-42 run.
- Notebook: `notebooks/week3_banking77_confirm_e3.ipynb`

**Deviation (supplementary check, added after the LR search):** we also trained head-only
at 1e-3 and 3e-3 (seed 42, `--phase supplementary`), because the pre-registered grid
(1e-4, 3e-4) left it under-trained. These runs are never used by the LR picker and are
reported in a separate row. The pre-registered head-only pick (3e-4) stays the main E1
result. The test set has still not been used.

### Week 3 results (tuning set, one T4)

E1, 3 seeds (seed-42 pick + seeds 43, 44), mean ± sample std:

| Method | Tune accuracy | Tune macro-F1 | Peak alloc MB | Train s (5 epochs) |
|---|---|---|---|---|
| Full fine-tuning | 91.89 ± 0.25 | 91.71 ± 0.22 | 2,451 | 265 |
| LoRA r=8 | 90.34 ± 0.25 | 90.38 ± 0.25 | 930 | 216 |
| Head-only | 22.99 ± 2.30 | 16.31 ± 2.07 | 637 | 79 |

E3 (seed 42, LR 3e-4): rank 4 / 8 / 16 gave 90.01 / 90.46 / 90.66 tuning accuracy,
with nearly the same memory (927 / 929 / 935 MB) and time (217 / 210 / 214 s).
Supplementary head-only (seed 42): 1e-3 gave 56.17 and 3e-3 gave 71.91, still rising at epoch 5.

## Week 4: final test evaluation (run once) and analysis

The analysis code below was committed **before** the test set was used. The eval script
refuses to run on uncommitted code and refuses to overwrite earlier test predictions.

```bash
python scripts/eval_test_banking77.py --ckpt-roots <week2 checkpoints> <week3 checkpoints>
python scripts/analyze_banking77.py
```

- `scripts/eval_test_banking77.py`: rebuilds each of the 13 locked runs (E1 9, E3 2,
  supplementary 2), loads its best checkpoint, re-scores the tuning set to prove the right
  weights loaded (must match the training log within 0.15 points), then scores the test set
  once and saves every prediction to `results/test/preds/`.
- `scripts/analyze_banking77.py`: per-seed scores, mean and sample std, cost columns,
  LoRA minus full FT with a 95% hierarchical bootstrap (10,000 resamples over matched seeds
  and test examples), the one-point decision rule (Section 9.1), the rank table,
  per-intent F1, the most confused intent pairs, and two figures. Output: `results/analysis/`.
- `src/lora_budget/analysis/stats.py`: macro-F1, the bootstrap, and the decision rule.
- Notebook: `notebooks/week4_banking77_test_eval.ipynb` (attach the Week 2 and Week 3
  Kaggle notebook outputs as inputs; that is where the checkpoints are).

## Final test results (test set used once)

Test set: 3,080 examples. The evaluation and analysis code was locked at commit `80db8aa`
before the test set was scored. Every reloaded checkpoint reproduced its logged tuning
accuracy exactly. Full tables: `results/analysis/summary.md`.

| Setup | Test accuracy | Test macro-F1 | Peak alloc MB | Train s | Checkpoint MB |
|---|---|---|---|---|---|
| Full fine-tuning | 93.01 ± 0.15 | 93.00 ± 0.14 | 2,451 | 265 | 475.8 |
| LoRA r=8 | 91.56 ± 0.18 | 91.56 ± 0.18 | 930 | 216 | 3.7 |
| Head-only | 21.41 ± 2.26 | 16.53 ± 1.63 | 637 | 79 | 2.5 |

Mean ± sample std over seeds 42, 43, 44.

- **LoRA r=8 minus full FT: −1.45 points**, 95% hierarchical bootstrap interval
  **[−2.13, −0.79]**. The whole interval is below zero, so full fine-tuning is better.
  It crosses our pre-set −1 point limit, so under the proposal's rule it is
  **inconclusive** whether LoRA is within one point.
- LoRA used **2.6× less peak memory**, trained **about 1.2× faster** (184 vs 150 examples/s),
  and saved a **129× smaller** checkpoint.
- E3 (seed 42): rank 4 / 8 / 16 gave **91.59 / 91.59 / 92.08** test accuracy, with nearly
  the same memory and time. One seed per rank.
- Supplementary head-only (seed 42, outside the pre-registered grid): **55.33** at 1e-3 and
  **72.37** at 3e-3.
- LoRA and full fine-tuning give the same prediction on 94.3% of test examples. Most errors
  for both are between near-duplicate intents, such as `card_arrival` vs `card_delivery_estimate`.

## E4: inference profiling (proposal Sections 4.4 and 9.2)

Reuses the E1 seed-42 checkpoints. No training, and the test set is not used.

```bash
python scripts/profile_banking77.py --ckpt-roots <week2 checkpoints>
```

- `scripts/profile_banking77.py`: for full FT, LoRA r=8 and head-only, it reloads the best
  checkpoint and re-checks the tuning accuracy against the training log. Then it times one
  fixed input (batch size 1, 128 tokens, 20 warmup runs, 100 timed runs with CUDA sync) and
  reports the median and p95 latency plus GPU memory. Timing uses fp16 autocast, the same as
  evaluation. Every model is timed with all weights frozen and one autocast context per call,
  and only one model is on the GPU at a time.
- LoRA is timed unmerged and merged (`merge_and_unload`). Before timing the merged model, it
  checks that merged and unmerged fp32 logits match on 256 tuning examples (max absolute
  difference at most 1e-3).
- Storage: the task checkpoint, the weight files alone, the frozen base encoder saved as fp32
  safetensors, and the total for deploying one task (base + task weights for LoRA and
  head-only, the full checkpoint for full FT).
- Outputs: `results/profile/banking77_inference.csv`, `banking77_inference_raw.json` (every
  timed run), `banking77_merge_check.json`.
- Notebook: `notebooks/week5_banking77_e4_profile.ipynb` (attach the Week 2 notebook output).
- `results/profile/superseded_run1/`: the first run, kept for the record. Its latency numbers
  are not comparable across setups (see the NOTE.md there); the merge check and storage are valid.

### E4 results (one T4, commit e83ceca)

| Setup | Median ms | p95 ms | Peak inference alloc MB | Task weights MB | Deploy one task MB |
|---|---|---|---|---|---|
| Full fine-tuning | 10.78 | 11.69 | 493 | 475.8 | 475.8 |
| LoRA r=8, unmerged | 17.37 | 19.17 | 497 | 3.6 | 476.9 |
| LoRA r=8, merged | 11.17 | 12.03 | 494 | 3.6 | 476.9 |
| Head-only | 10.84 | 11.57 | 494 | 2.5 | 475.7 |

- Merged LoRA runs as fast as full fine-tuning (within 0.4 ms); they are the same network.
  Kept unmerged, LoRA is about 1.6x slower per call.
- Merge check passed: max |logit diff| 1.0e-5 on 256 tuning examples (fp32), 100% of
  predictions match, and tuning accuracy stays 90.455.
- The frozen base encoder is 473.3 MB. One task costs about the same to deploy with any method;
  N tasks cost about N x 475.8 MB with full fine-tuning vs 473.3 + N x 3.6 MB with LoRA.
- Inference memory is about the same for every setup, so LoRA's memory saving is a training saving.

## Week 8: reproduction check

To check that the repository works from scratch, we rerun one representative setup from a fresh clone:
LoRA r=8, learning rate 3e-4, seed 42, with phase `repro` so the original run is not overwritten.

```bash
python scripts/make_banking77_manifest.py          # rebuilds identical manifests
python scripts/train_banking77.py --config configs/banking77/lora_r8.yaml --lr 3e-4 --seed 42 --phase repro
```

- Notebook: `notebooks/week8_banking77_repro.ipynb` (one T4).
- Output: `results/runs/repro-lora_r8-lr3e-4-s42.json` and `results/repro/banking77_repro_check.json`, which
  compares every epoch's tuning accuracy with the original run `lr_search-lora_r8-lr3e-4-s42`.
- The test set is not used.

## Training batches per epoch (incomplete final batch)

Each optimizer update uses 32 examples (micro-batch 8 x gradient accumulation 4).
The training split has 7,995 examples, which is not a multiple of 32, so the last
update of each epoch would be incomplete. `scripts/train_banking77.py` handles this
the same way for every method:

- `steps_per_epoch = 7995 // 8 // 4 = 249` full updates per epoch (1,245 over 5 epochs).
- The loader uses `drop_last=True`, and the loop stops after 249 x 4 = 996 micro-batches.
- So each epoch trains on 249 x 32 = **7,968 examples and skips 27 (0.34%)**.
  There is no smaller final update.
- The shuffle is reseeded every epoch (`seed * 1000 + epoch`), so a different 27 are
  skipped each time, and every method sees the same order at a given seed.
- Replaying the shuffles with the same generator seeds shows that every training
  example is used at least once over the 5 epochs, for seeds 42, 43 and 44.

The warmup and linear schedule are computed from 1,245 total updates, so they match
the updates that actually ran. The pilot gate (`scripts/pilot_banking77.py`) rounds up
instead (250 updates per epoch) when it projects GPU hours. That only affects the
pilot's time estimate, not any reported run.

## Quality-cost comparison and Pareto check (proposal Section 9.3)

```bash
python scripts/banking77_quality_cost.py
```

This writes `results/analysis/quality_cost.csv` and `results/analysis/pareto.json`
from the committed E1 summary and E4 profile. Accuracy and training cost are means
over seeds 42-44; latency and file sizes use the seed-42 checkpoints (MiB = 2^20 bytes).

| Setup | Test acc. (%) | Peak alloc (MiB) | Peak reserved (MiB) | Train (s) | Median latency (ms) | Task checkpoint (MiB) | Deployment (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full FT | 93.01 | 2,451.3 | 2,711.3 | 264.7 | 10.78 | 475.8 | 475.8 |
| LoRA r=8, merged | 91.56 | 930.0 | 1,142.0 | 216.2 | 11.17 | 3.7 | 476.9 |
| LoRA r=8, unmerged | 91.56 | 930.0 | 1,142.0 | 216.2 | 17.37 | 3.7 | 476.9 |
| Head-only | 21.41 | 637.4 | 804.0 | 78.6 | 10.84 | 2.5 | 475.7 |

**Result: no setup is Pareto-dominated**, whether LoRA is served merged or unmerged.
Each one wins on something. Full FT has the best accuracy and the lowest latency.
Head-only is cheapest to train and store. LoRA sits between them: 1.45 points behind
full FT for 62% less training memory, 18% less training time and a 129x smaller task
file. So for BANKING77 the choice depends on what you care about most. That is
different from BillSum, where LoRA dominates DoRA and QLoRA.

One caution on deployment size: for one task, every setup still needs the 473.3 MiB
base encoder, so the totals are almost the same (475.7-476.9 MiB). LoRA's storage
advantage only shows when several tasks share one base model.

## Environment and pilot checks: what they covered and what they did not

**Environment.**

- `requirements.txt` pins Transformers 5.22.1, PEFT 0.21.2 and the data and analysis
  packages.
- **PyTorch is not pinned.** We used the version preinstalled on Kaggle, which was
  2.11.0+cu130 for every reported run. Each run records its exact torch, Transformers
  and PEFT versions in `results/run_ledger.csv` and its run JSON.
- **The Kaggle image ships torchao 0.10.0, which PEFT 0.21.2 rejects.** Every
  BANKING77 notebook runs `pip uninstall -y torchao` before installing the
  requirements. The first LoRA pilot failed with this error and is kept in
  `results/pilots/` as a failed attempt; the rerun after removing torchao passed.
  If you reproduce on Kaggle, remove torchao first. On a clean machine it is not
  installed, so this does not apply.
- The Python version came from the Kaggle image and was not pinned (`pyproject.toml`
  only requires Python >= 3.10).
- BANKING77 and BillSum used different environments (see README, Environments).
  No result compares runs across them.

**Pilot gate (Week 1).** `scripts/pilot_banking77.py` ran 20 optimizer updates for
full FT, head-only and LoRA r=8 at seed 42 and the lower learning rate of each grid,
on a Kaggle T4. All three passed every check: finite loss, gradients only on the
intended tensors, and a checkpoint reload that reproduced a fixed evaluation batch
exactly (maximum difference 0.0).

What the pilots did **not** cover:

- They are 20-update compatibility checks, not short trainings. They cannot show
  convergence or problems that appear later in a run. Those were checked on the full
  runs' tuning curves instead.
- Only the three E1 configs were piloted, at one learning rate each. The higher
  learning rates and the E3 rank-4 and rank-16 configs went straight to full runs.
  They use the same code path, and their full runs completed normally.
- The pilots loaded `roberta-base` from `main` before the revision was pinned to
  `e2da8e2`. Those are the same weights (see Model revision below).
- Pilot memory and step times are early estimates. The reported memory and time
  numbers come from the full runs, not the pilots.

## Model revision

All runs loaded `FacebookAI/roberta-base` at revision `main`. That branch points to commit
`e2da8e2f811d1448a5b465c236feacd80ffbac7b`, last changed on 2024-02-19, which is before any
of our runs (November 2026). So every run used that exact version. The configs now pin this
hash. Checked with `huggingface_hub.model_info` on November 9, 2026.
