"""E4 for BANKING77: inference latency, merge check, and deployment storage (proposal Sections 4.4, 9.2).

Reuses the E1 seed-42 checkpoints (full_ft, lora_r8, head_only). No training, no test set.

For each run it:
  1. Rebuilds the model and loads its best checkpoint (same code as the test eval).
  2. Re-scores the TUNING set and checks it matches the training log (within --tol points),
     so we know the right weights are loaded. If not, the run is marked failed and not timed.
  3. Times one fixed input: batch size 1, 128 tokens, --warmup untimed runs, then --reps runs,
     with torch.cuda.synchronize() before and after each. Reports median and p95 (ms).
  4. Records peak allocated/reserved GPU memory during inference, the task checkpoint size,
     and the total deployment size including the frozen base model.

LoRA is timed twice: unmerged (adapter kept separate) and merged (BA folded into W with
merge_and_unload). Before merging we check that merged and unmerged give the same outputs:
fp32 logits on --check-examples tuning examples, max absolute difference must be <= --merge-tol.

Timing uses the same precision as evaluation (fp16 autocast on CUDA). The merge check uses fp32
so the comparison is not hidden by fp16 rounding.

Outputs (refuses to overwrite unless --force):
  results/profile/banking77_inference.csv        one row per setup
  results/profile/banking77_inference_raw.json   every timed run, in ms
  results/profile/banking77_merge_check.json     merged vs unmerged LoRA comparison

Run from the repo root (Kaggle, one T4):
    python scripts/profile_banking77.py --ckpt-roots /kaggle/input/week2/checkpoints
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lora_budget.data.banking77 import Banking77Dataset, load_split, make_collator

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "results/selected_lr_banking77.json"
E1_SETUPS = ("full_ft", "lora_r8", "head_only")
WEIGHT_SUFFIXES = (".safetensors", ".pt", ".bin")


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load_script("eval_test_banking77")  # load_run_model, find_best_dir, predict, scores, git_state


def mb(x: int) -> float:
    return round(x / 2**20, 1)


def dir_bytes(path: Path, weights_only: bool = False) -> int:
    files = [f for f in Path(path).rglob("*") if f.is_file()]
    if weights_only:
        files = [f for f in files if f.suffix in WEIGHT_SUFFIXES]
    return sum(f.stat().st_size for f in files)


def fixed_input(seq_len: int = 128, vocab_size: int = 50265, seed: int = 0) -> dict:
    """One fixed batch-1 input of exactly seq_len tokens: <s> + random ids + </s>, no padding."""
    g = torch.Generator().manual_seed(seed)
    body = torch.randint(3, vocab_size, (seq_len - 2,), generator=g)
    ids = torch.cat([torch.tensor([0]), body, torch.tensor([2])]).unsqueeze(0)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def summarize_times(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=float)
    return {"median_ms": round(float(np.median(a)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "mean_ms": round(float(a.mean()), 3), "std_ms": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 3),
            "min_ms": round(float(a.min()), 3), "max_ms": round(float(a.max()), 3), "n": int(len(a))}


@torch.no_grad()
def time_forward(model, x: dict, device: str, use_amp: bool, warmup: int, reps: int) -> tuple[list[float], dict]:
    """Untimed warmup, then reps synced timings in ms. Also peak inference memory on CUDA."""
    model.eval()
    x = {k: v.to(device) for k, v in x.items()}
    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for _ in range(warmup):
            model(**x)
        sync()
        times = []
        for _ in range(reps):
            sync()
            t0 = time.perf_counter()
            model(**x)
            sync()
            times.append((time.perf_counter() - t0) * 1000)
    mem = {}
    if cuda:
        mem = {"infer_peak_alloc_mb": mb(torch.cuda.max_memory_allocated()),
               "infer_peak_reserved_mb": mb(torch.cuda.max_memory_reserved())}
    return times, mem


@torch.no_grad()
def fp32_logits(model, batches: list[dict], device: str) -> torch.Tensor:
    model.eval()
    out = [model(**{k: v.to(device) for k, v in b.items() if k != "labels"}).logits.float().cpu() for b in batches]
    return torch.cat(out)


def merge_lora(model):
    """Fold BA into W and drop the adapter wrappers. Returns a plain transformers model."""
    merged = model.merge_and_unload()
    left = [n for n, _ in merged.named_parameters() if "lora_" in n]
    assert not left, f"LoRA parameters left after merging: {left[:3]}"
    return merged


def base_model_bytes(cfg: dict, offline: bool, tmp: Path) -> int:
    """Size on disk of the frozen RoBERTa encoder (no head), saved as safetensors in fp32.
    This is what every LoRA or head-only task shares at deployment."""
    from safetensors.torch import save_file
    from lora_budget.models.roberta import build_model
    model = build_model("full_ft", seed=0, offline_random_init=offline,
                        base_model=cfg["model"]["name"], revision=cfg["model"]["revision"])
    state = {k: v.detach().contiguous() for k, v in model.roberta.state_dict().items()}
    path = tmp / "base_encoder.safetensors"
    save_file(state, str(path))
    return path.stat().st_size


def env_info(device: str) -> dict:
    import peft
    import transformers
    return {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-roots", nargs="+", required=True, help="folders that hold <run_id>/best")
    ap.add_argument("--out", default="results/profile")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--tol", type=float, default=0.15, help="allowed tuning-accuracy mismatch, in points")
    ap.add_argument("--merge-tol", type=float, default=1e-3, help="max |logit diff|, merged vs unmerged, fp32")
    ap.add_argument("--check-examples", type=int, default=256, help="tuning examples for the merge check")
    ap.add_argument("--force", action="store_true", help="overwrite existing profile results")
    ap.add_argument("--allow-dirty", action="store_true", help="local testing only")
    ap.add_argument("--offline", action="store_true", help="random-init model + fake tokenizer, testing only")
    args = ap.parse_args()

    commit, dirty = ev.git_state()
    if dirty and not args.allow_dirty:
        sys.exit("Uncommitted changes in tracked files. Commit the code before profiling.")
    out = Path(args.out)
    csv_path = out / "banking77_inference.csv"
    if csv_path.exists() and not args.force:
        sys.exit(f"{csv_path} already exists. Use --force only if the earlier run was broken, and say so in the docs.")
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_run = dirty or args.offline or device != "cuda"
    note = "TEST RUN - not evidence." if test_run else ""
    env = env_info(device)
    selected = json.loads(SELECTED.read_text())
    x = fixed_input(args.seq_len)
    print(f"Profiling on {env['device']}, code at commit {commit[:10]}{' (' + note + ')' if note else ''}")

    rows, raw, merge_report, tok, tune_ds, tune_loader, base_bytes = [], {}, {}, None, None, None, None
    with tempfile.TemporaryDirectory() as tmpdir:
        for setup in E1_SETUPS:
            run_id = selected[setup]["seed42_run_id"]
            rep = json.loads((ROOT / f"results/runs/{run_id}.json").read_text())
            cfg, method = rep["config"], rep["config"]["method"]
            use_amp = device == "cuda" and cfg["train"]["precision"] == "fp16"
            base = {"run_id": run_id, "setup": setup, "method": method, "batch_size": 1,
                    "seq_len": args.seq_len, "warmup": args.warmup, "precision": "fp16 autocast" if use_amp else "fp32",
                    "logged_tune_accuracy": rep["ledger_row"]["tune_accuracy"], "commit": commit,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **env, "notes": note}
            print(f"\n== {setup} ({run_id})")
            try:
                best_dir = ev.find_best_dir(run_id, args.ckpt_roots)
                if best_dir is None:
                    raise FileNotFoundError("best checkpoint not found under --ckpt-roots")
                if tok is None:
                    if args.offline:
                        sys.path.insert(0, str(ROOT / "scripts"))
                        from train_banking77 import OfflineTokenizer
                        tok = OfflineTokenizer()
                    else:
                        from transformers import AutoTokenizer
                        tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
                    tune_ds = Banking77Dataset(load_split("tune", cfg["data"]["raw_dir"], cfg["data"]["manifest_dir"]),
                                               tok, cfg["data"]["max_len"])
                    tune_loader = DataLoader(tune_ds, batch_size=64, shuffle=False,
                                             collate_fn=make_collator(tok.pad_token_id))
                    base_bytes = base_model_bytes(cfg, args.offline, Path(tmpdir))

                model = ev.load_run_model(method, cfg, int(rep["args"]["seed"]), best_dir,
                                          offline=args.offline).to(device)
                tune_acc, _ = ev.scores(tune_ds.labels, ev.predict(model, tune_loader, device, use_amp))
                if abs(tune_acc - float(base["logged_tune_accuracy"])) > args.tol:
                    raise ValueError(f"reloaded tuning accuracy {tune_acc} != logged {base['logged_tune_accuracy']}")
                print(f"tuning accuracy {tune_acc} matches the log")

                task_bytes = dir_bytes(best_dir, weights_only=True)
                storage = {"task_ckpt_mb": mb(dir_bytes(best_dir)), "task_weights_mb": mb(task_bytes),
                           "base_encoder_mb": "" if method == "full_ft" else mb(base_bytes),
                           "deploy_one_task_mb": mb(task_bytes if method == "full_ft" else base_bytes + task_bytes)}

                variants = [("unmerged" if method == "lora" else "n/a", model)]
                if method == "lora":
                    check = [b for _, b in zip(range(-(-args.check_examples // 64)), tune_loader)]
                    before = fp32_logits(model, check, device)[: args.check_examples]
                    times, mem = time_forward(model, x, device, use_amp, args.warmup, args.reps)
                    rows.append({**base, "lora_merged": "unmerged", "reloaded_tune_accuracy": tune_acc,
                                 **summarize_times(times), **mem, **storage, "status": "completed"})
                    raw[f"{setup}-unmerged"] = [round(t, 4) for t in times]
                    print(f"unmerged: median {rows[-1]['median_ms']} ms, p95 {rows[-1]['p95_ms']} ms")

                    merged = merge_lora(model)
                    after = fp32_logits(merged, check, device)[: args.check_examples]
                    diff = float((before - after).abs().max())
                    agree = float((before.argmax(-1) == after.argmax(-1)).float().mean() * 100)
                    merged_acc, _ = ev.scores(tune_ds.labels, ev.predict(merged, tune_loader, device, use_amp))
                    ok = diff <= args.merge_tol
                    merge_report = {"run_id": run_id, "examples": int(before.shape[0]), "precision": "fp32",
                                    "max_abs_logit_diff": diff, "tolerance": args.merge_tol,
                                    "prediction_agreement_pct": round(agree, 2), "passed": ok,
                                    "unmerged_tune_accuracy": tune_acc, "merged_tune_accuracy": merged_acc,
                                    "commit": commit, **env, "notes": note}
                    print(f"merge check: max |diff| {diff:.2e} (tol {args.merge_tol}), "
                          f"agreement {agree:.2f}%, merged tuning accuracy {merged_acc} -> {'OK' if ok else 'FAILED'}")
                    if not ok:
                        raise ValueError(f"merged outputs differ from unmerged by {diff:.2e} > {args.merge_tol}")
                    variants = [("merged", merged)]

                for label, m in variants:
                    times, mem = time_forward(m, x, device, use_amp, args.warmup, args.reps)
                    rows.append({**base, "lora_merged": label, "reloaded_tune_accuracy": tune_acc,
                                 **summarize_times(times), **mem, **storage, "status": "completed"})
                    raw[f"{setup}-{label}"] = [round(t, 4) for t in times]
                    print(f"{label}: median {rows[-1]['median_ms']} ms, p95 {rows[-1]['p95_ms']} ms")
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:  # recorded, never silently dropped
                rows.append({**base, "status": "failed", "notes": (note + f" {type(e).__name__}: {e}")[:300].strip()})
                print("FAILED:", rows[-1]["notes"])

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    (out / "banking77_inference_raw.json").write_text(json.dumps(
        {"input": {"batch_size": 1, "seq_len": args.seq_len, "token_seed": 0}, "warmup": args.warmup,
         "reps": args.reps, "commit": commit, **env, "times_ms": raw}, indent=1))
    (out / "banking77_merge_check.json").write_text(json.dumps(merge_report, indent=1))
    cols = [c for c in ["setup", "lora_merged", "status", "median_ms", "p95_ms", "infer_peak_alloc_mb",
                        "task_weights_mb", "deploy_one_task_mb"] if c in df.columns]
    print("\n" + df[cols].to_string(index=False))
    n_bad = int((df["status"] != "completed").sum())
    if n_bad:
        sys.exit(f"{n_bad} setup(s) failed; see {csv_path}")


if __name__ == "__main__":
    main()
EOFcat > scripts/profile_banking77.py << 'EOF'
"""E4 for BANKING77: inference latency, merge check, and deployment storage (proposal Sections 4.4, 9.2).

Reuses the E1 seed-42 checkpoints (full_ft, lora_r8, head_only). No training, no test set.

For each run it:
  1. Rebuilds the model and loads its best checkpoint (same code as the test eval).
  2. Re-scores the TUNING set and checks it matches the training log (within --tol points),
     so we know the right weights are loaded. If not, the run is marked failed and not timed.
  3. Times one fixed input: batch size 1, 128 tokens, --warmup untimed runs, then --reps runs,
     with torch.cuda.synchronize() before and after each. Reports median and p95 (ms).
  4. Records peak allocated/reserved GPU memory during inference, the task checkpoint size,
     and the total deployment size including the frozen base model.

LoRA is timed twice: unmerged (adapter kept separate) and merged (BA folded into W with
merge_and_unload). Before merging we check that merged and unmerged give the same outputs:
fp32 logits on --check-examples tuning examples, max absolute difference must be <= --merge-tol.

Timing uses the same precision as evaluation (fp16 autocast on CUDA). The merge check uses fp32
so the comparison is not hidden by fp16 rounding.

Outputs (refuses to overwrite unless --force):
  results/profile/banking77_inference.csv        one row per setup
  results/profile/banking77_inference_raw.json   every timed run, in ms
  results/profile/banking77_merge_check.json     merged vs unmerged LoRA comparison

Run from the repo root (Kaggle, one T4):
    python scripts/profile_banking77.py --ckpt-roots /kaggle/input/week2/checkpoints
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lora_budget.data.banking77 import Banking77Dataset, load_split, make_collator

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "results/selected_lr_banking77.json"
E1_SETUPS = ("full_ft", "lora_r8", "head_only")
WEIGHT_SUFFIXES = (".safetensors", ".pt", ".bin")


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load_script("eval_test_banking77")  # load_run_model, find_best_dir, predict, scores, git_state


def mb(x: int) -> float:
    return round(x / 2**20, 1)


def dir_bytes(path: Path, weights_only: bool = False) -> int:
    files = [f for f in Path(path).rglob("*") if f.is_file()]
    if weights_only:
        files = [f for f in files if f.suffix in WEIGHT_SUFFIXES]
    return sum(f.stat().st_size for f in files)


def fixed_input(seq_len: int = 128, vocab_size: int = 50265, seed: int = 0) -> dict:
    """One fixed batch-1 input of exactly seq_len tokens: <s> + random ids + </s>, no padding."""
    g = torch.Generator().manual_seed(seed)
    body = torch.randint(3, vocab_size, (seq_len - 2,), generator=g)
    ids = torch.cat([torch.tensor([0]), body, torch.tensor([2])]).unsqueeze(0)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def summarize_times(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=float)
    return {"median_ms": round(float(np.median(a)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "mean_ms": round(float(a.mean()), 3), "std_ms": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 3),
            "min_ms": round(float(a.min()), 3), "max_ms": round(float(a.max()), 3), "n": int(len(a))}


@torch.no_grad()
def time_forward(model, x: dict, device: str, use_amp: bool, warmup: int, reps: int) -> tuple[list[float], dict]:
    """Untimed warmup, then reps synced timings in ms. Also peak inference memory on CUDA."""
    model.eval()
    x = {k: v.to(device) for k, v in x.items()}
    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for _ in range(warmup):
            model(**x)
        sync()
        times = []
        for _ in range(reps):
            sync()
            t0 = time.perf_counter()
            model(**x)
            sync()
            times.append((time.perf_counter() - t0) * 1000)
    mem = {}
    if cuda:
        mem = {"infer_peak_alloc_mb": mb(torch.cuda.max_memory_allocated()),
               "infer_peak_reserved_mb": mb(torch.cuda.max_memory_reserved())}
    return times, mem


@torch.no_grad()
def fp32_logits(model, batches: list[dict], device: str) -> torch.Tensor:
    model.eval()
    out = [model(**{k: v.to(device) for k, v in b.items() if k != "labels"}).logits.float().cpu() for b in batches]
    return torch.cat(out)


def merge_lora(model):
    """Fold BA into W and drop the adapter wrappers. Returns a plain transformers model."""
    merged = model.merge_and_unload()
    left = [n for n, _ in merged.named_parameters() if "lora_" in n]
    assert not left, f"LoRA parameters left after merging: {left[:3]}"
    return merged


def base_model_bytes(cfg: dict, offline: bool, tmp: Path) -> int:
    """Size on disk of the frozen RoBERTa encoder (no head), saved as safetensors in fp32.
    This is what every LoRA or head-only task shares at deployment."""
    from safetensors.torch import save_file
    from lora_budget.models.roberta import build_model
    model = build_model("full_ft", seed=0, offline_random_init=offline,
                        base_model=cfg["model"]["name"], revision=cfg["model"]["revision"])
    state = {k: v.detach().contiguous() for k, v in model.roberta.state_dict().items()}
    path = tmp / "base_encoder.safetensors"
    save_file(state, str(path))
    return path.stat().st_size


def env_info(device: str) -> dict:
    import peft
    import transformers
    return {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-roots", nargs="+", required=True, help="folders that hold <run_id>/best")
    ap.add_argument("--out", default="results/profile")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--tol", type=float, default=0.15, help="allowed tuning-accuracy mismatch, in points")
    ap.add_argument("--merge-tol", type=float, default=1e-3, help="max |logit diff|, merged vs unmerged, fp32")
    ap.add_argument("--check-examples", type=int, default=256, help="tuning examples for the merge check")
    ap.add_argument("--force", action="store_true", help="overwrite existing profile results")
    ap.add_argument("--allow-dirty", action="store_true", help="local testing only")
    ap.add_argument("--offline", action="store_true", help="random-init model + fake tokenizer, testing only")
    args = ap.parse_args()

    commit, dirty = ev.git_state()
    if dirty and not args.allow_dirty:
        sys.exit("Uncommitted changes in tracked files. Commit the code before profiling.")
    out = Path(args.out)
    csv_path = out / "banking77_inference.csv"
    if csv_path.exists() and not args.force:
        sys.exit(f"{csv_path} already exists. Use --force only if the earlier run was broken, and say so in the docs.")
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_run = dirty or args.offline or device != "cuda"
    note = "TEST RUN - not evidence." if test_run else ""
    env = env_info(device)
    selected = json.loads(SELECTED.read_text())
    x = fixed_input(args.seq_len)
    print(f"Profiling on {env['device']}, code at commit {commit[:10]}{' (' + note + ')' if note else ''}")

    rows, raw, merge_report, tok, tune_ds, tune_loader, base_bytes = [], {}, {}, None, None, None, None
    with tempfile.TemporaryDirectory() as tmpdir:
        for setup in E1_SETUPS:
            run_id = selected[setup]["seed42_run_id"]
            rep = json.loads((ROOT / f"results/runs/{run_id}.json").read_text())
            cfg, method = rep["config"], rep["config"]["method"]
            use_amp = device == "cuda" and cfg["train"]["precision"] == "fp16"
            base = {"run_id": run_id, "setup": setup, "method": method, "batch_size": 1,
                    "seq_len": args.seq_len, "warmup": args.warmup, "precision": "fp16 autocast" if use_amp else "fp32",
                    "logged_tune_accuracy": rep["ledger_row"]["tune_accuracy"], "commit": commit,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **env, "notes": note}
            print(f"\n== {setup} ({run_id})")
            try:
                best_dir = ev.find_best_dir(run_id, args.ckpt_roots)
                if best_dir is None:
                    raise FileNotFoundError("best checkpoint not found under --ckpt-roots")
                if tok is None:
                    if args.offline:
                        sys.path.insert(0, str(ROOT / "scripts"))
                        from train_banking77 import OfflineTokenizer
                        tok = OfflineTokenizer()
                    else:
                        from transformers import AutoTokenizer
                        tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
                    tune_ds = Banking77Dataset(load_split("tune", cfg["data"]["raw_dir"], cfg["data"]["manifest_dir"]),
                                               tok, cfg["data"]["max_len"])
                    tune_loader = DataLoader(tune_ds, batch_size=64, shuffle=False,
                                             collate_fn=make_collator(tok.pad_token_id))
                    base_bytes = base_model_bytes(cfg, args.offline, Path(tmpdir))

                model = ev.load_run_model(method, cfg, int(rep["args"]["seed"]), best_dir,
                                          offline=args.offline).to(device)
                tune_acc, _ = ev.scores(tune_ds.labels, ev.predict(model, tune_loader, device, use_amp))
                if abs(tune_acc - float(base["logged_tune_accuracy"])) > args.tol:
                    raise ValueError(f"reloaded tuning accuracy {tune_acc} != logged {base['logged_tune_accuracy']}")
                print(f"tuning accuracy {tune_acc} matches the log")

                task_bytes = dir_bytes(best_dir, weights_only=True)
                storage = {"task_ckpt_mb": mb(dir_bytes(best_dir)), "task_weights_mb": mb(task_bytes),
                           "base_encoder_mb": "" if method == "full_ft" else mb(base_bytes),
                           "deploy_one_task_mb": mb(task_bytes if method == "full_ft" else base_bytes + task_bytes)}

                variants = [("unmerged" if method == "lora" else "n/a", model)]
                if method == "lora":
                    check = [b for _, b in zip(range(-(-args.check_examples // 64)), tune_loader)]
                    before = fp32_logits(model, check, device)[: args.check_examples]
                    times, mem = time_forward(model, x, device, use_amp, args.warmup, args.reps)
                    rows.append({**base, "lora_merged": "unmerged", "reloaded_tune_accuracy": tune_acc,
                                 **summarize_times(times), **mem, **storage, "status": "completed"})
                    raw[f"{setup}-unmerged"] = [round(t, 4) for t in times]
                    print(f"unmerged: median {rows[-1]['median_ms']} ms, p95 {rows[-1]['p95_ms']} ms")

                    merged = merge_lora(model)
                    after = fp32_logits(merged, check, device)[: args.check_examples]
                    diff = float((before - after).abs().max())
                    agree = float((before.argmax(-1) == after.argmax(-1)).float().mean() * 100)
                    merged_acc, _ = ev.scores(tune_ds.labels, ev.predict(merged, tune_loader, device, use_amp))
                    ok = diff <= args.merge_tol
                    merge_report = {"run_id": run_id, "examples": int(before.shape[0]), "precision": "fp32",
                                    "max_abs_logit_diff": diff, "tolerance": args.merge_tol,
                                    "prediction_agreement_pct": round(agree, 2), "passed": ok,
                                    "unmerged_tune_accuracy": tune_acc, "merged_tune_accuracy": merged_acc,
                                    "commit": commit, **env, "notes": note}
                    print(f"merge check: max |diff| {diff:.2e} (tol {args.merge_tol}), "
                          f"agreement {agree:.2f}%, merged tuning accuracy {merged_acc} -> {'OK' if ok else 'FAILED'}")
                    if not ok:
                        raise ValueError(f"merged outputs differ from unmerged by {diff:.2e} > {args.merge_tol}")
                    variants = [("merged", merged)]

                for label, m in variants:
                    times, mem = time_forward(m, x, device, use_amp, args.warmup, args.reps)
                    rows.append({**base, "lora_merged": label, "reloaded_tune_accuracy": tune_acc,
                                 **summarize_times(times), **mem, **storage, "status": "completed"})
                    raw[f"{setup}-{label}"] = [round(t, 4) for t in times]
                    print(f"{label}: median {rows[-1]['median_ms']} ms, p95 {rows[-1]['p95_ms']} ms")
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:  # recorded, never silently dropped
                rows.append({**base, "status": "failed", "notes": (note + f" {type(e).__name__}: {e}")[:300].strip()})
                print("FAILED:", rows[-1]["notes"])

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    (out / "banking77_inference_raw.json").write_text(json.dumps(
        {"input": {"batch_size": 1, "seq_len": args.seq_len, "token_seed": 0}, "warmup": args.warmup,
         "reps": args.reps, "commit": commit, **env, "times_ms": raw}, indent=1))
    (out / "banking77_merge_check.json").write_text(json.dumps(merge_report, indent=1))
    cols = [c for c in ["setup", "lora_merged", "status", "median_ms", "p95_ms", "infer_peak_alloc_mb",
                        "task_weights_mb", "deploy_one_task_mb"] if c in df.columns]
    print("\n" + df[cols].to_string(index=False))
    n_bad = int((df["status"] != "completed").sum())
    if n_bad:
        sys.exit(f"{n_bad} setup(s) failed; see {csv_path}")


if __name__ == "__main__":
    main()
