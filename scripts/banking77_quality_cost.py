"""BANKING77 quality-cost table and Pareto check (proposal Section 9.3).

Uses only committed results:
  results/analysis/e1_summary.csv         test accuracy and training cost, mean of 3 seeds
  results/profile/banking77_inference.csv  inference latency and file sizes (seed-42 checkpoints)

Writes:
  results/analysis/quality_cost.csv  one row per E1 setup (LoRA merged and unmerged)
  results/analysis/pareto.json       which setups are Pareto-dominated, with LoRA merged and unmerged

A setup is Pareto-dominated if another setup has at least the same test accuracy, no higher
cost on every axis, and is strictly better on at least one.

Run from the repo root (CPU, no downloads):
    python scripts/banking77_quality_cost.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

SUMMARY = Path("results/analysis/e1_summary.csv")
INFER = Path("results/profile/banking77_inference.csv")
OUT = Path("results/analysis")

AXES = [  # (column, better)
    ("test_accuracy_mean", "max"),
    ("peak_alloc_mib", "min"),
    ("peak_reserved_mib", "min"),
    ("train_s_mean", "min"),
    ("latency_median_ms", "min"),
    ("task_checkpoint_mib", "min"),
    ("deployment_mib", "min"),
]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def build_rows() -> list[dict]:
    summary = {r["setup"]: r for r in read_csv(SUMMARY)}
    rows = []
    for r in read_csv(INFER):
        s = summary[r["setup"]]
        name = r["setup"] if r["lora_merged"] == "n/a" else f"{r['setup']}_{r['lora_merged']}"
        rows.append({
            "setup": name,
            "test_accuracy_mean": float(s["test_accuracy_mean"]),
            "test_accuracy_std": float(s["test_accuracy_std"]),
            "trainable_params": int(float(s["trainable_params_mean"])),
            "peak_alloc_mib": float(s["peak_alloc_mb_mean"]),
            "peak_reserved_mib": float(s["peak_reserved_mb_mean"]),
            "train_s_mean": float(s["train_s_mean"]),
            "train_examples_per_s": float(s["train_examples_per_s_mean"]),
            "latency_median_ms": float(r["median_ms"]),
            "latency_p95_ms": float(r["p95_ms"]),
            "task_checkpoint_mib": float(r["task_ckpt_mb"]),
            "deployment_mib": float(r["deploy_one_task_mb"]),
        })
    return rows


def dominated_by(a: dict, rows: list[dict]) -> list[str]:
    out = []
    for b in rows:
        if b is a:
            continue
        no_worse = all((b[c] >= a[c]) if d == "max" else (b[c] <= a[c]) for c, d in AXES)
        better = any((b[c] > a[c]) if d == "max" else (b[c] < a[c]) for c, d in AXES)
        if no_worse and better:
            out.append(b["setup"])
    return out


def pareto(rows: list[dict]) -> dict:
    return {r["setup"]: {"dominated": bool(d := dominated_by(r, rows)), "dominated_by": d} for r in rows}


def main() -> None:
    rows = build_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "quality_cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    merged = [r for r in rows if r["setup"] != "lora_r8_unmerged"]
    unmerged = [r for r in rows if r["setup"] != "lora_r8_merged"]
    result = {
        "axes": AXES,
        "note": "Accuracy and training cost are means over seeds 42, 43, 44. Latency and file sizes "
                "use the seed-42 checkpoints. MiB = 2^20 bytes. Deployment includes the shared base encoder.",
        "with_lora_merged": pareto(merged),
        "with_lora_unmerged": pareto(unmerged),
    }
    (OUT / "pareto.json").write_text(json.dumps(result, indent=1) + "\n")

    for label, res in (("LoRA merged", result["with_lora_merged"]), ("LoRA unmerged", result["with_lora_unmerged"])):
        print(label)
        for name, v in res.items():
            print(f"  {name}: " + (f"dominated by {', '.join(v['dominated_by'])}" if v["dominated"] else "not dominated"))


if __name__ == "__main__":
    main()
