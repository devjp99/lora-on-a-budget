# BillSum Week 3: learning-rate selection

Status: eight fresh Vast.ai seed-42 trials and learning-rate selection completed.
The results below cover BillSum only. Week 2 reports remain separate evidence.

## Completed Vast.ai results — 29 November 2026

All eight seed-42 trials completed on one Tesla T4. Each trial processed 3,000
training examples per epoch for three epochs (564 successful optimizer updates),
with generation on the same 500 tuning examples after every epoch. The final
test subset was not used for learning-rate selection.

| Method | Learning rate | Best epoch | Tuning ROUGE-L | Decision |
|---|---:|---:|---:|---|
| Full FT | 1e-05 | 3 | 36.6412 | Candidate |
| Full FT | 3e-05 | 3 | 36.9800 | Selected |
| LoRA | 0.0001 | 3 | 35.6046 | Candidate |
| LoRA | 0.0003 | 3 | 35.8734 | Selected |
| DoRA | 0.0001 | 3 | 35.8657 | Candidate |
| DoRA | 0.0003 | 3 | 35.9603 | Selected |
| QLoRA | 0.0001 | 3 | 35.2525 | Candidate |
| QLoRA | 0.0003 | 3 | 36.0180 | Selected |

Scores are rounded here for readability. Selection uses the original unrounded
ROUGE-L values, then earlier epoch, then smaller LR to break ties. One winner is
retained per method. Full FT has the highest tuning score in this seed-42 search;
this is not a final test result or a multi-seed superiority claim.

### Evidence and validation

- [Selected learning rates](../results/billsum/week3/vast-fresh-s42/selected_lr.json)
- [Eight final reports, attempt records and tuning predictions](../results/billsum/week3/vast-fresh-s42/training/)
- [Debug and resume evidence](../results/billsum/week3/vast-fresh-s42/debug/)
- [Execution and selection logs](../results/billsum/week3/vast-fresh-s42/logs/)
- [Completed queue status](../results/billsum/week3/vast-fresh-s42/queue_status.json)

All eight final reports record completed status, 564 successful optimizer steps,
passed checkpoint reload checks and passed frozen-integrity checks. The recorded
source hashes, manifest hashes, code commit, environment and comparison key match
across the eight trials. All 24 full-trial tuning prediction files contain 500
examples. Recomputing the selection from the eight reports reproduces all four
selected runs. These checks audit recorded evidence; they do not replace an
independent rerun or a fresh restore of the downloaded checkpoint archive.

Training code commit: `8e3ffdbbdff1431ffb199f8c3f55aa364a32c2a6`.
Model: `Qwen/Qwen2.5-0.5B`, revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`.
Comparison key: `ffa7cdd8923bdbb6bb23ec4b39aff2c683058c4a70c8deb9acd2a4c0a1425ebb`.

The actual fresh-run environment records Python 3.13.16, PyTorch 2.11.0+cu130,
Transformers 5.20.2, PEFT 0.21.2, bitsandbytes 0.50.2 and rouge-score 0.1.2.
It also records NumPy 2.5.5 and NLTK 3.10.4. Use the environment and full
`pip_freeze` fields in the run reports for the executed stack; earlier setup
screenshots from other environments are not the provenance of these trials.

Summed recorded training time was 20.20 hours and evaluation time was 72.93 hours.
These are separate instrumented totals, not total billed instance time: loading,
checkpoint writing and other overhead are outside those measurements.

### Selected checkpoints and backup

Every selected checkpoint is `best_epoch_3`. The exact relative paths are stored
in `selected_lr.json`. Checkpoint weights are kept outside the Git repository.
The server created `Week3_selected_checkpoints_20261129_211306.tar` (1.94 GiB)
with the four selected checkpoint directories and the selection JSON, plus a
SHA-256 sidecar. This is an inference-checkpoint backup, not a full optimizer and
scheduler resume archive. Verify the downloaded TAR against its sidecar before
removing the server copy; that Mac-side verification is not recorded here.

The separate `Week3_results_20261129_210756.zip` contains reports and logs, not
model weights. Its SHA-256 matched its supplied sidecar and its ZIP CRC check
passed. The uploaded GitHub evidence excludes the temporary `gpu0.lock` file.

### Handoff

Freeze these selected learning rates for confirmation: Full FT `3e-5`; LoRA,
DoRA and QLoRA `3e-4`. Retain the selected seed-42 results and checkpoints. The
planned seed-43/44 confirmation runs, final held-out test evaluation and E4
profiling are later work and are not claimed complete by this Week 3 summary.

## Fixed experiment

This follows the revised final proposal, Sections 7–9 and Table 7.
Four methods, two LRs each, seed 42: eight three-epoch trials.
Full FT uses 1e-5 and 3e-5; LoRA/DoRA/QLoRA use 1e-4 and 3e-4.
Use the existing 3000/500 training/tuning manifests, model revision, 1024/256
token limits, seven adapter targets, rank 8, alpha 16, dropout 0.05, and T4.
Keep the final 500-example test subset unused during tuning.

The trainer processes every training example once per epoch. Each epoch has
187 groups of 16 and one final group of 8, so a full trial has 564 updates.
Within a group, loss is weighted by supervised target tokens. AMP overflows
retry the same group with a smaller scale and the same dropout RNG; they do
not advance the scheduler or data cursor. Eight consecutive failures abort.
These implementation choices are declared before LR search, and apply to all methods.

After each epoch, generate on all 500 tuning examples with prompt tokens only,
greedy decoding and at most 256 new tokens. Score against the full original
references. Use rouge-score 0.1.2, stemming enabled, its default tokenizer,
and mean per-example F1 multiplied by 100. Primary metric: ROUGE-L, not ROUGE-Lsum.
ROUGE-1/2 and generated lengths are secondary. Keep the best epoch by unrounded
ROUGE-L; ties keep the earlier epoch. Across LRs: higher score, earlier epoch,
then smaller LR. The selector refuses missing, duplicate or incomparable trials.

## Environment and prerequisite review

Use requirements-billsum-week3.txt on Python 3.13 with torch 2.11.0+cu130.
The runner rejects different core versions, torchao, multiple visible GPUs,
and non-T4 hardware. It also records transitive metric dependencies and the
full package freeze. Compare all eight trials under one recorded environment.
This preserves the tested BillSum stack; shared-environment agreement with Kunj
is still pending. Do not silently replace his requirements or rerun his experiments.

The proposal listed Hugging Face Evaluate as a planned metric wrapper. This runner
calls Google's rouge-score directly to obtain the specified per-example means;
record this implementation choice in the final methods section. Sources:
https://github.com/google-research/google-research/tree/master/rouge
https://github.com/huggingface/evaluate/blob/main/metrics/rouge/rouge.py

## Debug procedure (reference for future fresh executions)

Use notebooks/week3_billsum_lr_selection.ipynb. Run cells individually.
First run the unit tests and reverify existing manifests.
Run a debug trial for each method with its smaller candidate LR. Debug uses
32 training examples, two tuning examples and one epoch; it saves/reloads the
best checkpoint but cannot enter the LR selection. Keep these reports.
For one method, stop after update 1 and resume using the SAME run ID:

```bash
python scripts/train_billsum.py --config configs/billsum/lora.yaml --lr 1e-4 --phase debug --run-id debug-lora-resume --stop-after-updates 1
# Expected interrupted status. Then:
python scripts/train_billsum.py --config configs/billsum/lora.yaml --lr 1e-4 --phase debug --run-id debug-lora-resume --resume
```

Check the completed debug report and reload tolerance. Do not claim these are
full-trial results. The completed Vast.ai debug evidence is linked above.

## Full-trial procedure (reference)

```bash
python scripts/train_billsum.py --config configs/billsum/full_ft.yaml --lr 1e-5 --phase lr_search --run-id lr-full-ft-1e-5-s42
```

Repeat for the eight method/LR pairs, each with a distinct run ID. Use
--resume with the same command and ID only after an interruption. Never
change the LR, seed, data, code or environment in the middle of a run.
Completed IDs cannot be overwritten. The default phase is debug intentionally.

After eight completed trials:

```bash
python scripts/select_lr_billsum.py
```

Seed-42 selected runs are the first confirmation results. Seeds 43/44 come
later with --phase confirm and the saved selection; do not use test results
to change the settings or learning rates.

## Checkpoints and session persistence

Each run writes checkpoints/billsum/training/RUN_ID/last.pt every 25 updates
and at epoch boundaries. The snapshot contains trainable weights, optimizer,
scheduler, AMP scaler, RNG and data cursor. Atomic replacement protects the
last complete snapshot if saving is interrupted. Resume can replay work since
the last saved snapshot. Attempt reports and an append-only ledger preserve
failures/restarts. Hard session termination may prevent a final status write;
the last checkpoint remains the recovery point if it was persisted externally.

Best inference files and the reload probe are in best_epoch_N folders under
the same run. Preserve the ENTIRE run folder when moving sessions, along with
results/billsum/training. last.pt alone is insufficient if an earlier best
epoch has already been selected. The final check releases the original model
and optimizer before reloading the best inference checkpoint.

IMPORTANT: a file under /kaggle/working is not a durable backup by itself.
Save notebook outputs and copy/download checkpoints before ending the session.
A ZIP of JSON reports does not contain the weights needed to resume training.
Full-FT resume snapshots are several GB; budget disk space for atomic saves
and best checkpoints. Keep model weights out of GitHub. Upload reports, logs,
package freeze and the notebook with saved outputs to GitHub.

## Runtime budget and measurement scope

Using the latest Week 2 steady step times, 564 updates suggests roughly
2.25 hours full FT, 2.21 LoRA, 3.81 DoRA and 2.53 QLoRA per trial.
Eight LR trials therefore suggest about 21.6 GPU hours for training alone.
These are preliminary extrapolations, not runtime guarantees. Generation on
500 tuning examples after each epoch, reload checks, saving and retries add
time. Measure validation time on the debug runs and first full epoch, then
review the remaining budget before confirmation. Do not silently cut core runs.

The runner records training/evaluation time separately and per-attempt peak
PyTorch allocated/reserved memory. Checkpoint saving and frozen-hash checks
are not included in train_seconds. It is not the full E4 profiling tool: total
device/process memory, deployment storage, fixed-workload inference latency,
merged/unmerged equivalence and final quality analysis still remain separate.
No new final-test evaluation is implemented in this Week 3 package.

## Resource review before Week 4 confirmation

This review completes the Week 3 memory and step-time review required
by Table 7 of the proposal. Measurements below come from the selected
seed-42 runs on one Tesla T4.

| Method | Selected LR | Mean training seconds/update | Peak allocated GiB | Peak reserved GiB | Training + tuning hours/run |
|---|---:|---:|---:|---:|---:|
| Full FT | 3e-5 | 10.72 | 10.28 | 11.40 | 6.05 |
| LoRA | 3e-4 | 13.28 | 3.24 | 9.42 | 9.44 |
| DoRA | 3e-4 | 23.50 | 3.25 | 9.49 | 18.99 |
| QLoRA | 3e-4 | 16.70 | 3.30 | 9.46 | 12.07 |

Mean training seconds/update is recorded train_seconds divided by
564 successful optimizer updates. It is a run average, not an isolated
steady-state benchmark. Memory values are per-attempt PyTorch peaks;
they are not total device memory or the complete E4 profiling results.

All four selected configurations completed on the T4 with the fixed
sequence limits and batch settings. No memory fallback was required
for these completed trials.

### Confirmation budget

Week 4 adds seeds 43 and 44 for each of the four methods: eight new
runs. The four selected seed-42 runs are reused.

Repeating the selected runs twice at their observed speed gives
approximately 93.1 hours of training plus tuning evaluation on one T4.
Loading, checkpoint writing and other overhead add time. This is a
planning estimate, not a completion guarantee; generation lengths,
host performance and interruptions can change the duration.

The observed runtime exceeds the proposal's preliminary 40–50-hour
estimate for the entire project. Evaluation is a major cost:
the eight Week 3 trials recorded 20.20 training hours and 72.93
evaluation hours. Future scheduling must use the measured budget.

Retain the selected learning rates, three epochs, fixed data manifests,
sequence limits and evaluation settings for confirmation. Do not
silently shorten the core protocol. Any feasibility-driven change
must be documented before final test evaluation.

Week 3 learning-rate selection and the pre-confirmation resource
review are complete. Week 4 confirmation, final test evaluation and
detailed profiling remain separate work.
