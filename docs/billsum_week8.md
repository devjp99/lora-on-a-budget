# BillSum reproduction and final checks

The December 4 full fine-tuning rerun reproduced the selected seed-42 tuning result. All three prediction files match the originals byte for byte. This check used the tuning set and contributes no additional test result or confirmation seed.

## Verify the saved results on CPU

From the repository root at a revision containing this guide, run the following in Bash with Python 3.12. The first check uses only the Python standard library. It compares the two runs, checks the training code and manifests against their recorded hashes, verifies the ordered tuning IDs and averages, and summarizes lengths and timing. It reads the saved per-example ROUGE scores.

```bash
set -euo pipefail
check_dir=$(mktemp -d)
python3.12 scripts/verify_billsum_week8.py > "$check_dir/comparison.json"
diff -u results/billsum/week8/comparison.json "$check_dir/comparison.json"
```

An empty diff means the saved comparison was reproduced. The [comparison JSON](../results/billsum/week8/comparison.json) includes SHA-256 digests for each matching file. The [task guide](billsum.md#reproduce-the-billsum-results) rebuilds the Week 6 bootstrap analysis, plots, quality–cost table and review scores in a separate CPU environment.

### Seed 42, full fine-tuning

| Epoch | Original tuning ROUGE-L | Rerun tuning ROUGE-L | Matching prediction rows |
|---:|---:|---:|---:|
| 1 | 35.01949 | 35.01949 | 500 / 500 |
| 2 | 36.73725 | 36.73725 | 500 / 500 |
| 3 | 36.97997 | 36.97997 | 500 / 500 |

The best score was **36.97997 at epoch 3** in both runs, a difference of zero. Both used learning rate 0.00003, three epochs, 3,000 training bills, 500 tuning bills, one Tesla T4, and 564 successful optimizer updates. The rerun passed the checkpoint reload test with a maximum absolute logit difference of zero and tolerance 0.001. The 1,500 predictions cover the same 500 bills at three epochs. The original seed-42 **test** ROUGE-L was 37.42.

The [original report](../results/billsum/week3/vast-fresh-s42/training/lr-vast-fresh-full_ft-3e-5-s42.json) and [rerun report](../results/billsum/week8/reproduction/reproduce-full-ft-s42.json) record training revision [8e3ffdb](https://github.com/devjp99/lora-on-a-budget/commit/8e3ffdbbdff1431ffb199f8c3f55aa364a32c2a6). Both record the same configuration, environment, comparison key and source and manifest hashes. The [rerun ledger](../results/billsum/week8/reproduction/run_ledger.jsonl) uses the trainer’s `lr_search` phase in a separate directory. The run started without resuming a checkpoint. The saved records do not establish whether the working directory came from a fresh clone. The [execution log](../results/billsum/week8/reproduction/reproduction.txt) records the updates.

## Source and target lengths

The 1,024-token prompt reserves 10 tokens for the instruction and separator, leaving 1,014 for the beginning of each bill. Target lengths include the end token. Counts below use a strict greater-than comparison against 1,014 or 256. All length statistics describe the original sequences before truncation. P95 uses the nearest rank.

| Split | Sequence | Minimum | Median | P95 | Maximum | Over budget | Share |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | Bill | 545 | 1,900.5 | 3,672 | 5,540 | 2,953 / 3,000 | 98.43% |
| Train | Target | 10 | 204 | 490 | 1,148 | 1,099 / 3,000 | 36.63% |
| Tune | Bill | 929 | 1,971 | 3,702 | 4,284 | 488 / 500 | 97.60% |
| Tune | Target | 22 | 190 | 525 | 937 | 164 / 500 | 32.80% |
| Test | Bill | 699 | 2,007 | 3,746 | 6,212 | 487 / 500 | 97.40% |
| Test | Target | 19 | 207.5 | 511 | 963 | 185 / 500 | 37.00% |

All four [pilot reports](../results/billsum/pilots/) agree on the train and tune arrays. The [test lengths](../results/billsum/week8/test_lengths.csv) were reconstructed after evaluation from the checksum-verified test Parquet file and the saved Qwen tokenizer. The reconstruction used the tokenizer’s normalization, splitting and byte-pair merge rules. It reproduced all 500 Lead-3 strings and token counts and the 30 visible review excerpts. The optional `--recount` check below uses the project's original encoder.

Only prompt tokens entered generation. Training used capped targets, and ROUGE scoring used the **full original reference** for every bill. The 185 test references over budget were still scored in full. The limit on generated output is a separate measurement.

| Method | Mean generated tokens | Outputs at the 256-token cap |
|---|---:|---:|
| Full fine-tuning | 196.25 | 703 / 1,500 (46.9%) |
| LoRA | 193.87 | 829 / 1,500 (55.3%) |
| DoRA | 193.32 | 821 / 1,500 (54.7%) |
| QLoRA | 197.03 | 868 / 1,500 (57.9%) |
| Lead-3 | 42.48 | 8 / 500 (1.6%) |

Model counts pool seeds 42, 43 and 44, including EOS when emitted. [Lead-3](../results/billsum/week5/lead3.json) is a single extractive baseline. See [per-run results](../results/billsum/week5/test_summary.csv).

## Time and profiling coverage

| BillSum stage | Jobs | Training hours | Tuning hours | Combined hours |
|---|---:|---:|---:|---:|
| Learning-rate selection | 8 | 20.200 | 72.932 | 93.132 |
| Confirmation | 8 | 17.972 | 52.599 | 70.571 |
| Total | 16 | 38.172 | 125.530 | 163.703 |

Totals use unrounded seconds from successful run reports. This BillSum subtotal alone exceeded the proposal’s preliminary 40–50 GPU-hour budget for both tasks. Tuning generation consumed most of the recorded time. These durations sum across two hosts that could run concurrently. They exclude separate loading, pilots, failures, checkpoint I/O, final testing, profiling, reproduction and idle time. They cannot establish wall-clock duration or charges.

The first full fine-tuning attempt at seed 44 failed before training when Git could not resolve the revision. The retry completed. LoRA at seed 43 resumed after host maintenance. Its training state carries cumulative timing while memory peaks refer to the reported attempt. See [confirmation records](billsum_week4.md).

The core results report PyTorch peak allocated and reserved memory. The pilots provide more phase detail. Total device and process memory samples and a complete breakdown of warmup and final evaluation times are unavailable. The [profile](billsum_week5.md) used seed 44, one 512-token prompt, 64 generated tokens, 20 warmups and 100 timed calls. Merged and unmerged LoRA generated identical tokens on that probe. The maximum last-position logit difference was 0.03515625. No separate merge tolerance was logged. The reload tolerance above applies only to the checkpoint check.

Task sizes in the [quality–cost table](../results/billsum/week6/quality_cost.csv) exclude a 609,356-byte reload probe. Adapter deployment includes the cached base. QLoRA quantizes at load time. The inventory measures stored files and does not provide a separately serialized merged model size.

## Restore the training environment

The following Bash commands describe a **new** installation and optional GPU runs. Readers can verify the saved results above without renting a GPU. The saved-output checks were run on CPU. The new installation, full raw recount with the training libraries and GPU commands below have not been executed end to end in a fresh environment.

The original stack used Linux, Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0 and one visible Tesla T4. A compatible NVIDIA driver and access to the model and dataset are required.

The [T4 package snapshot](../requirements-billsum-t4.lock) contains the 76 external version pins shared by the 16 training reports and the Week 8 rerun. The local project is installed from the checkout. The snapshot records package versions, without wheel hashes or a driver image. Keep this environment separate from BANKING77 and the CPU analysis.

```bash
set -euo pipefail
git clone https://github.com/devjp99/lora-on-a-budget.git
cd lora-on-a-budget
git rev-parse HEAD
python3.13 -m venv .venv-billsum
source .venv-billsum/bin/activate
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/src:$PWD/scripts"
python -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0+cu130"
python -m pip install -r requirements-billsum-t4.lock
python -m pip install --no-deps -e .
python -m pip check
python - <<'PY'
import json
from pathlib import Path
import torch
from train_billsum import environment_record
expected = json.loads(Path("results/billsum/week8/reproduction/reproduce-full-ft-s42.json").read_text())["environment"]
actual = environment_record()
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
actual.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
assert actual == expected, (actual, expected)
print("Recorded BillSum environment matched.")
PY
python scripts/make_billsum_manifest.py --verify-existing
python -m pytest -q tests/test_billsum.py tests/test_billsum_week3.py tests/test_billsum_review.py
work=$(mktemp -d)
python scripts/verify_billsum_week8.py --recount > "$work/recount.json"
diff -u results/billsum/week8/comparison.json "$work/recount.json"
```

The [manifests](../manifests/billsum/meta.json) lock FiscalNote/billsum at `3d8510441c06a3d9dfb32eb0d7f80151730bcc4f`. The [training configuration](../configs/billsum/full_ft.yaml) locks Qwen/Qwen2.5-0.5B at `060db6499f32faf8b98477b0a26969ef7d8b9987`. The setup restores the U.S. Parquet files, verifies checksums and checks membership without regenerating the splits. The trainer rejects an installed `torchao` package. If an exact dependency is unavailable, record the difference before comparing results.

### Analysis timing

The public history places the Week 5 results before the Week 6 analysis script. Those dates alone do not establish when the analysis code was frozen locally. The selection records identify tuning ROUGE-L as the checkpoint criterion. No additional test result is used for the Week 8 comparison.

## Optional single-run reproduction on a T4

Continue in the same terminal from the repository root. Choose a new output directory on a volume with room for restart and model checkpoints. This run takes GPU time. It leaves the published results intact.

```bash
fresh=$(mktemp -d "$PWD/billsum-rerun.XXXXXXXX")
python scripts/train_billsum.py --config configs/billsum/full_ft.yaml \
  --lr 3e-5 --seed 42 --phase lr_search --run-id reproduce-full-ft-s42 \
  --checkpoint-root "$fresh/checkpoints" --results-root "$fresh/results" \
  2>&1 | tee "$fresh/reproduction.txt"
python scripts/verify_billsum_week8.py --rerun-dir "$fresh/results" > "$fresh/comparison.json"
cat "$fresh/comparison.json"
```

The verifier requires exact agreement in the recorded comparison fields and all three tuning files. A new checkout can record a different Git commit, which is printed separately. If a check fails, retain the new outputs and inspect the difference before making any reproduction claim.

## Optional full experiment from new checkpoints

This is a separate, expensive workflow for reproducing all 16 core jobs. Use the training environment above from the repository root. Use a volume with enough space for every saved checkpoint. The script names and layout below follow the Week 5 evaluator’s path conventions. All training paths for new jobs are absolute and point into a new directory.

### Select learning rates and confirm

```bash
set -euo pipefail
project=$PWD
trial=$(mktemp -d "$project/billsum-grid.XXXXXXXX")
base="$trial/results/billsum"
w3="$base/week3/vast-fresh-s42"
w4="$base/week4/vast-confirm"
mkdir -p "$w3/training" "$w4"
for method in full_ft lora dora qlora; do
  rates=(1e-4 3e-4)
  if [[ "$method" == full_ft ]]; then rates=(1e-5 3e-5); fi
  for lr in "${rates[@]}"; do
    python scripts/train_billsum.py --config "configs/billsum/$method.yaml" \
      --lr "$lr" --seed 42 --phase lr_search --run-id "lr-vast-fresh-$method-$lr-s42" \
      --checkpoint-root "$trial/checkpoints/search" --results-root "$w3/training"
  done
done
python scripts/select_lr_billsum.py --reports "$w3/training" --output "$w3/selected_lr.json"
for method in full_ft lora dora qlora; do
  lr=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"][sys.argv[2]]["lr"])' "$w3/selected_lr.json" "$method")
  for seed in 43 44; do
    python scripts/train_billsum.py --config "configs/billsum/$method.yaml" \
      --lr "$lr" --seed "$seed" --phase confirm --selection "$w3/selected_lr.json" \
      --run-id "confirm-vast-$method-s$seed" --checkpoint-root "$trial/checkpoints/confirm" \
      --results-root "$w4"
  done
done
```

Only resume an interrupted job using its original arguments and `--resume` with the matching restart checkpoint. The selector uses tuning ROUGE-L, then earlier epoch and smaller learning rate for ties. Reuse the winning seed-42 checkpoint. Review the selection, record the analysis revision and freeze the settings before running any held-out evaluation. Preserve differences if the new selection changes.

### Evaluate and profile

Continue in the same shell. The evaluator writes next to its own script and skips existing predictions. Copy the two programs to fresh locations and use the new result tree as the working directory. Raw files and manifests stay in the checkout. Each held-out evaluation requires the corresponding trained checkpoint. The profile uses the four seed-44 models.

```bash
test_dir="$base/week5/test"
profile_dir="$base/week5/profile"
mkdir -p "$test_dir" "$profile_dir"
cp results/billsum/week5/test/evaluate_one.py "$test_dir/"
cp results/billsum/week5/profile/profile_t4.py "$profile_dir/"
ln -s "$project/data" "$trial/data"
ln -s "$project/manifests" "$trial/manifests"
(
  cd "$trial"
  for method in full_ft lora dora qlora; do
    for seed in 42 43 44; do
      python "$test_dir/evaluate_one.py" "$method:$seed"
    done
  done
  python "$profile_dir/profile_t4.py"
  python - <<'PY'
import json
from pathlib import Path
base = Path("results/billsum")
sizes = {}
for method in ("full_ft", "lora", "dora", "qlora"):
    report = json.loads((base / "week4/vast-confirm" / f"confirm-vast-{method}-s44.json").read_text())
    ckpt = Path(report["best_checkpoint"])
    sizes[method] = {p.name: p.stat().st_size for p in sorted(ckpt.iterdir()) if p.is_file()}
    assert sum(v for k, v in sizes[method].items() if k != "reload_probe.pt") == report["checkpoint_bytes"]
(base / "week5/profile/file_sizes_bytes.json").write_text(json.dumps(sizes, indent=2))
PY
  tok=$(python -c 'import json; print(json.load(open("results/billsum/week4/vast-confirm/confirm-vast-full_ft-s44.json"))["best_checkpoint"])')
  python "$project/scripts/billsum_lead3.py" data/raw/billsum/test.parquet \
    manifests/billsum "$tok/tokenizer.json" "$base/week5/lead3.json"
)
```

The size check above measures the new task checkpoint files. The analysis script uses the published 999,586,188-byte cached base snapshot for adapter deployment. Verify that the same model snapshot and file set apply before comparing storage. If they differ, measure and report the new base size separately.

To analyze the **new** results, switch to the CPU analysis environment from the [task guide](billsum.md#reproduce-the-billsum-results) while keeping the shell variables. The analysis reads inputs relative to the current directory.

```bash
(
  cd "$trial"
  PYTHONPATH="$project/src" python "$project/scripts/analyze_billsum.py" --out "$base/week6"
)
```

Do not stage the new output directories or checkpoints for commit. The submitted rating sheets describe only the original review packet and cannot be transferred to different summaries.

