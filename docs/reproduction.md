# Reproducing the two tasks

## Verify both tasks

Use this path for the published results. It reads the repository files and works on a CPU. It never runs training, requests a checkpoint, changes ratings or evaluates a model on the test set. The separate training procedures later in this guide are optional.

Use a fresh checkout containing this guide. For a pull request, check out its branch first. From the repository root in Bash on macOS or Linux, record the commit and run the following commands.

```bash
git rev-parse HEAD
python3.12 -m venv .venv-review
source .venv-review/bin/activate
python -m pip install -r requirements-analysis.lock
python -m pip check
python scripts/verify_project.py
```

The [analysis lock](../requirements-analysis.lock) records the Python packages used for the CPU check on Python 3.12.16. Installation needs a package index. Once installed, verification runs offline. A passing run prints both lines below. Any differing plot pixels are reported separately because fonts and renderers can differ across machines.

```text
Checked 30 core jobs, 23 selected tests and two supplementary classifier tests.
PASS: both selections, reruns, numerical analyses and review scores matched.
```

The [verifier](../scripts/verify_project.py) checks manifest hashes, ID and text-hash separation, saved configs and run records. It recomputes classifier accuracy and macro-F1 from labels, averages the saved per-bill ROUGE scores, checks the two reruns and nine latency profiles, and rebuilds both learning-rate selections, analyses and review scores in temporary directories. It reads the saved per-bill scores rather than invoking the ROUGE tokenizer. Blank test columns in the [core run table](../results/repro/core_runs.csv) identify the seven unselected search runs. Throughput uses examples per second for BANKING77 and tokens per second for BillSum. The BillSum memory columns use the reported attempt, including the resumed run.

To export the two derived tables to a new directory, use `python scripts/verify_project.py --export /path/to/new-folder`. Default verification compares both tables with [the saved files](../results/repro/). Neither mode edits the published evidence.

### Cross-check before finalizing the report

Both partners should run the CPU check on the same revision. Inspect the other task’s configuration and compare it with the commands and outputs below. Record the commit, what actually ran and any warnings in the pull request. A successful script run cannot document a person’s review on its own.

| Reviewer | Check in the other task | Expected evidence |
|---|---|---|
| Jainish | [RoBERTa configuration](../configs/banking77/lora_r8.yaml), [selection](../results/selected_lr_banking77.json) and [rerun](../results/repro/banking77_repro_check.json) | LoRA rank 8, alpha 16, query and value, batch 8 × 4, seed 42, selected rate 0.0003. Both runs peak at 90.455% **tuning** accuracy at epoch 5. |
| Kunj | [Qwen configuration](../configs/billsum/full_ft.yaml), [selection](../results/billsum/week3/vast-fresh-s42/selected_lr.json) and [rerun](../results/billsum/week8/comparison.json) | Full fine-tuning, batch 1 × 16, seed 42, selected rate 0.00003. The three tuning files match. Peak **tuning** ROUGE-L is 36.98 at epoch 3 after 564 updates. |

The [review instructions](../scripts/billsum_review_packet.py) distinguish visible omissions from reference details outside the excerpt. The [two rating sheets and disagreements](../results/billsum/review/) preserve the submitted judgments. A and C for `test-03194` have identical prediction text and received different unsupported-claim and readability ratings on one sheet. Keep the submitted entries unless the reviewer confirms a transcription error. If a correction is necessary, retain the originals, record the reason and regenerate review outputs before using them in the report. No human judgments are inferred by the verification code.

### Research questions and measurement limits

- **Quality.** The paired 95% intervals for LoRA minus full fine-tuning cross −1 on both tasks. The one-point decision is inconclusive. See [classifier scores](../results/analysis/summary.md) and [BillSum scores](../results/billsum/week6/summary.md).
- **Resource trade-offs.** For each task, compare quality, allocated memory, reserved memory, training time, median latency, checkpoint size and one-task deployment size. The [classifier comparison](../results/repro/quality_cost.json) uses three-seed means for accuracy and training costs, seed-42 inference profiles and unmerged LoRA. All three classifier setups remain on the frontier. The [decoder comparison](../results/billsum/week6/pareto.json) uses maximum memory peaks and seed-44 profiles. Full fine-tuning and LoRA remain on its frontier. Keep comparisons within each task.
- **Decoder alternatives.** On the seven measured BillSum axes, LoRA dominates DoRA and QLoRA. The [BillSum guide](billsum_week8.md) explains storage, quantization and the limitations of the single merged probe.
- **Rank.** Ranks 4, 8 and 16 use seed 42, the same rate and alpha equal to twice the rank. The [rank sweep](../results/analysis/e3_ranks.csv) is a sensitivity check.

Across 30 core jobs, the sum of recorded training and tuning durations was 164.47 hours (38.91 training and 125.56 tuning). This exceeds the preliminary 40–50 GPU-hour estimate. Hosts could run concurrently. The sum excludes separate loads, pilots, failed starts, extra runs, final tests, profiles, reruns and idle time. These durations do not establish charges or calendar time. The records cannot reconstruct missing process/device memory samples or separate all warmup and final-evaluation times. See the [classifier caveats](banking77.md#what-the-pilots-verified) and [decoder caveats](billsum_week8.md#time-and-profiling-coverage).

## Optional BANKING77 training

The published experiments already include a seed-42 reproduction. The commands below are for someone intentionally running new jobs. They use a fresh, clean checkout and a new output directory inside it. Run the blocks in one Bash terminal. For BillSum, use the [separate training environment and commands](billsum_week8.md#restore-the-training-environment).

The classifier ledger records one Tesla T4, PyTorch 2.11.0+cu130, Transformers 5.22.1 and PEFT 0.21.2. A full historical classifier package freeze was not retained. The [direct package pins](../requirements-banking77-t4.txt) preserve those versions and the pandas and scikit-learn pins. For a new build they fix four earlier ranges to specific versions. Those four choices do not establish the original installed versions. A clean T4 installation using these pins still needs verification.

Use Linux with a compatible NVIDIA driver and no optional torchao package in the new environment. Start at the repository root.

```bash
set -euo pipefail
project=$PWD
git rev-parse HEAD
git diff --exit-code HEAD
python3.13 -m venv .venv-bank
source .venv-bank/bin/activate
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$project/src:$project/scripts"
python -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0+cu130"
python -m pip install -r requirements-banking77-t4.txt
python -m pip check
python - <<'PY'
import torch
assert torch.cuda.device_count() == 1 and "T4" in torch.cuda.get_device_name(0)
print(torch.__version__, torch.cuda.get_device_name(0))
PY
trial=$(mktemp -d "$project/.banking77.XXXXXXXX")
echo "$trial"
python -m pip freeze > "$trial/environment.txt"
python scripts/make_banking77_manifest.py --out-dir "$trial/rebuilt"
diff -r manifests/banking77 "$trial/rebuilt"
python -m pytest -q tests/test_banking77_data.py tests/test_stats.py tests/test_select_lr.py \
  tests/test_eval_reload.py tests/test_roberta_smoke.py tests/test_profile_banking77.py
cp -R scripts "$trial/"
ln -s "$project/configs" "$trial/configs"
ln -s "$project/data" "$trial/data"
ln -s "$project/manifests" "$trial/manifests"
cd "$trial"
```

The copied programs resolve their local results and checkpoint paths under the new working directory. Keep that directory out of commits. For a single representative rerun, execute the following block. It uses only training and tuning data.

```bash
python scripts/train_banking77.py --config configs/banking77/lora_r8.yaml \
  --lr 3e-4 --seed 42 --phase repro
python - <<'PY'
import json, os
from pathlib import Path
p = Path(os.environ["PWD"])
old = json.loads((p.parent / "results/repro/banking77_repro_check.json").read_text())
new = json.loads((p / "results/runs" / (old["rerun"] + ".json")).read_text())
scores = [e["tune_accuracy"] for e in new["epochs"]]
print(scores)
assert scores == old["per_epoch_tune_accuracy"]["original"]
PY
```

### Optional full classifier grid

This is a separate experiment. The selector ignores runs marked `repro`. Stay in the new directory. Do not start held-out evaluation until you have reviewed the selection and recorded the revision. The two supplementary head-only settings are outside the core grid.

```bash
for setup in full_ft lora_r8 head_only; do
  rates=(1e-4 3e-4)
  if [[ "$setup" == full_ft ]]; then rates=(1e-5 3e-5); fi
  for rate in "${rates[@]}"; do
    python scripts/train_banking77.py --config "configs/banking77/$setup.yaml" \
      --phase lr_search --lr "$rate" --seed 42
  done
done
python scripts/select_lr_banking77.py
for setup in full_ft head_only lora_r8; do
  rate=$(python -c 'import json,sys; print(json.load(open("results/selected_lr_banking77.json"))[sys.argv[1]]["lr"])' "$setup")
  for seed in 43 44; do
    python scripts/train_banking77.py --config "configs/banking77/$setup.yaml" \
      --phase confirm --lr "$rate" --seed "$seed"
  done
done
rank_lr=$(python -c 'import json; print(json.load(open("results/selected_lr_banking77.json"))["lora_r8"]["lr"])')
for rank in 4 16; do
  python scripts/train_banking77.py --config "configs/banking77/lora_r$rank.yaml" \
    --phase rank_sweep --lr "$rank_lr" --seed 42
done
for rate in 1e-3 3e-3; do
  python scripts/train_banking77.py --config configs/banking77/head_only.yaml \
    --phase supplementary --lr "$rate" --seed 42
done
```

Use the new checkpoints once for evaluation and profiling. Failures and interrupted attempts should be kept with their logs. Use `--resume` only with the matching saved state. Do not use `--force` against the published results.

```bash
python scripts/eval_test_banking77.py --ckpt-roots checkpoints
python scripts/analyze_banking77.py
python scripts/profile_banking77.py --ckpt-roots checkpoints
```

