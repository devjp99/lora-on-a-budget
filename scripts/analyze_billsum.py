"""BillSum Week 6 analysis: paired differences, bootstrap intervals, quality-cost table,
Pareto check and plot (proposal Sections 9.1-9.4 and Table 6). CPU only, no GPU needed.

Reads (all already on GitHub):
  results/billsum/week5/test/{method}-s{seed}.json   per-bill test ROUGE for 12 runs
  results/billsum/week3/vast-fresh-s42/...            seed-42 training reports (selected LRs)
  results/billsum/week4/vast-confirm/...              seed-43/44 training reports
  results/billsum/week5/profile/*.json                latency and checkpoint sizes (seed 44)

Writes results/billsum/week6/:
  per_seed.csv          test ROUGE-1/2/L for every method and seed
  bootstrap.json        paired differences with 95% hierarchical bootstrap intervals
  quality_cost.csv      one row per method: quality next to every measured cost
  pareto.json           which methods are Pareto-dominated, and by which method
  fig_quality_cost.png  ROUGE-L against memory, training time and latency
  summary.md            all of the above as readable tables

Run from the repository root:
  PYTHONPATH=src python scripts/analyze_billsum.py
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from lora_budget.analysis.stats import decide  # same -1 point rule Kunj used for BANKING77

METHODS = ["full_ft", "lora", "dora", "qlora"]
SEEDS = [42, 43, 44]
METRICS = ["rougeL", "rouge1", "rouge2"]          # rougeL is the primary metric (Section 9.1)
LABEL = {"full_ft": "Full FT", "lora": "LoRA", "dora": "DoRA", "qlora": "QLoRA"}

# Comparisons. Only "minus full FT" has a pre-registered -1 point limit; the adapter-vs-adapter
# comparisons are exploratory and get an interval but no decision.
PRIMARY = [("lora", "full_ft")]
EXPLORATORY_VS_FULL = [("dora", "full_ft"), ("qlora", "full_ft")]
EXPLORATORY_ADAPTERS = [("dora", "lora"), ("qlora", "lora")]

# Adapter deployment = one shared base-model snapshot + the adapter files. Measured in Week 5
# (docs/billsum_week5.md, "Storage"); the snapshot is the cached Qwen2.5-0.5B files.
BASE_SNAPSHOT_BYTES = 999_586_188
TEST = Path("results/billsum/week5/test")
PROFILE = Path("results/billsum/week5/profile")
W3 = Path("results/billsum/week3/vast-fresh-s42")
W4 = Path("results/billsum/week4/vast-confirm")


# --------------------------------------------------------------------------- 1. load test scores
def load_scores() -> tuple[dict, list[str]]:
    """Return scores[method][metric] as a (3 seeds x 500 bills) array, plus the bill IDs.

    Pairing only works if every run scored the SAME bills in the SAME order with the SAME
    reference, so we check that before doing any statistics.
    """
    scores, ids, refs = {}, None, None
    for m in METHODS:
        per_metric = {k: [] for k in METRICS}
        for s in SEEDS:
            run = json.loads((TEST / f"{m}-s{s}.json").read_text())
            assert run["method"] == m and run["seed"] == s and run["count"] == 500, (m, s)
            preds = run["predictions"]
            these_ids = [p["id"] for p in preds]
            these_refs = [p["reference"] for p in preds]
            if ids is None:
                ids, refs = these_ids, these_refs
            assert these_ids == ids, f"{m}-s{s}: bill order differs, runs are not paired"
            assert these_refs == refs, f"{m}-s{s}: references differ"
            for k in METRICS:
                per_metric[k].append([p[k] for p in preds])
                # The stored run-level mean must equal the mean of the per-bill scores.
                assert abs(np.mean(per_metric[k][-1]) - run["metrics"][k]) < 1e-9, (m, s, k)
        scores[m] = {k: np.array(v) for k, v in per_metric.items()}
    return scores, ids


# --------------------------------------------------------------------------- 2. bootstrap
def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 2026) -> dict:
    """Paired "A minus B" difference with a 95% hierarchical bootstrap interval.

    a, b: (n_seeds, n_bills) per-bill scores; row s of a is paired with row s of b (same seed)
          and column j with column j (same bill).
    One resample = draw seeds with replacement, then bills with replacement, and average the
    A-minus-B differences over what was drawn. Repeating that 10,000 times shows how much the
    average difference could move if we had other seeds and other bills. The middle 95% of those
    10,000 numbers is the interval.

    This is the same algorithm (and the same random-number order and seed, 2026) as Kunj's
    lora_budget.analysis.stats.hierarchical_bootstrap; ROUGE is a per-bill score, so the score of
    a resample is simply the mean of the drawn per-bill scores.
    """
    assert a.shape == b.shape
    n_seeds, n = a.shape
    d = a - b                                            # per-seed, per-bill differences
    point = float(d.mean(axis=1).mean())                 # mean over seeds of per-seed mean diff
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        seeds = rng.integers(0, n_seeds, n_seeds)        # which seeds this resample uses
        idx = rng.integers(0, n, n)                      # which bills this resample uses
        diffs[i] = d[np.ix_(seeds, idx)].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi),
            "n_boot": n_boot, "n_seeds": n_seeds, "n_examples": n, "bootstrap_seed": seed}


# --------------------------------------------------------------------------- 3. costs
def training_reports(method: str) -> list[dict]:
    """The three training runs behind each test result: selected seed 42, then seeds 43 and 44."""
    selected = json.loads((W3 / "selected_lr.json").read_text())["selected"][method]["run_id"]
    runs = [json.loads((W3 / "training" / f"{selected}.json").read_text())]
    runs += [json.loads((W4 / f"confirm-vast-{method}-s{s}.json").read_text()) for s in (43, 44)]
    for r in runs:
        assert r["status"] == "completed" and r["successful_optimizer_steps"] == 564, r["run_id"]
    return runs


def deployment_bytes(method: str) -> int:
    """Files needed to serve the model, excluding the reload probe (a test artifact)."""
    files = json.loads((PROFILE / "file_sizes_bytes.json").read_text())[method]
    if method == "full_ft":
        return sum(v for k, v in files.items() if k != "reload_probe.pt")
    adapter = sum(v for k, v in files.items() if k.startswith("adapter_"))
    return BASE_SNAPSHOT_BYTES + adapter


def cost_table(scores: dict) -> list[dict]:
    gib = 2 ** 30
    rows = []
    for m in METHODS:
        runs = training_reports(m)
        hours = [r["train_seconds"] / 3600 for r in runs]
        latency = json.loads((PROFILE / f"{'lora_unmerged' if m == 'lora' else m}.json").read_text())
        per_seed_l = scores[m]["rougeL"].mean(axis=1)
        rows.append({
            "method": m,
            "test_rougeL_mean": round(float(per_seed_l.mean()), 2),
            "test_rougeL_sd": round(float(np.std(per_seed_l, ddof=1)), 2),   # sample SD, n-1
            "trainable_params": runs[0]["parameters"]["trainable"],
            # Peak memory: the highest of the three runs (it barely varies between seeds).
            "peak_allocated_gib": round(max(r["peak_allocated_bytes_this_attempt"] for r in runs) / gib, 2),
            "peak_reserved_gib": round(max(r["peak_reserved_bytes_this_attempt"] for r in runs) / gib, 2),
            "train_hours_mean": round(statistics.mean(hours), 2),
            "train_hours_sd": round(statistics.stdev(hours), 2),
            # Section 9.2: decoder throughput = non-padding input+target tokens/s and supervised tokens/s.
            "input_target_tokens_per_s": round(statistics.mean(r["input_plus_target_tokens"] / r["train_seconds"] for r in runs), 1),
            "supervised_tokens_per_s": round(statistics.mean(r["supervised_tokens"] / r["train_seconds"] for r in runs), 1),
            "latency_median_ms": round(latency["median_ms"], 1),
            "latency_p95_ms": round(latency["p95_ms"], 1),
            "task_checkpoint_bytes": latency["checkpoint_bytes"],
            "deployment_bytes": deployment_bytes(m),
        })
    return rows


# --------------------------------------------------------------------------- 4. Pareto check
# Each axis: (column, "max" if bigger is better else "min"). Train hours, not tokens/s, because
# the two carry the same information (same token count for every run).
PARETO_AXES = [("test_rougeL_mean", "max"), ("peak_allocated_gib", "min"), ("peak_reserved_gib", "min"),
               ("train_hours_mean", "min"), ("latency_median_ms", "min"),
               ("task_checkpoint_bytes", "min"), ("deployment_bytes", "min")]


def dominates(x: dict, y: dict, axes=PARETO_AXES) -> bool:
    """Section 9.3: x dominates y if x is at least as good on EVERY axis and strictly better on one."""
    at_least = all((x[k] >= y[k]) if d == "max" else (x[k] <= y[k]) for k, d in axes)
    strictly = any((x[k] > y[k]) if d == "max" else (x[k] < y[k]) for k, d in axes)
    return at_least and strictly


def pareto(rows: list[dict]) -> dict:
    out = {}
    for y in rows:
        by = [x["method"] for x in rows if x is not y and dominates(x, y)]
        out[y["method"]] = {"dominated": bool(by), "dominated_by": by}
    return out


# --------------------------------------------------------------------------- 5. plot
def plot(scores: dict, rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Validated categorical palette (dataviz reference, light mode), fixed order per method.
    color = {"full_ft": "#257de0", "lora": "#f47230", "dora": "#00b894", "qlora": "#f2a600"}
    marker = {"full_ft": "o", "lora": "s", "dora": "D", "qlora": "^"}   # shape = second encoding
    panels = [("peak_allocated_gib", "Peak allocated memory (GiB)"),
              ("train_hours_mean", "Training time per run (hours)"),
              ("latency_median_ms", "Median latency, 512 + 64 tokens (ms)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        for r in rows:
            m, x = r["method"], r[col]
            seeds_l = scores[m]["rougeL"].mean(axis=1)
            ax.scatter([x] * 3, seeds_l, s=14, color=color[m], alpha=0.45, marker=marker[m], linewidths=0)
            ax.errorbar(x, r["test_rougeL_mean"], yerr=r["test_rougeL_sd"], fmt=marker[m], ms=8,
                        color=color[m], ecolor=color[m], elinewidth=2, capsize=0,
                        markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.annotate(LABEL[m], (x, r["test_rougeL_mean"]), xytext=(8, 4),
                        textcoords="offset points", fontsize=9, color="#333333")
        ax.set_xlabel(title, fontsize=9, color="#555555")
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors="#555555", labelsize=8)
        ax.margins(x=0.25)
    axes[0].set_ylabel("Test ROUGE-L (higher is better)", fontsize=9, color="#555555")
    fig.suptitle("BillSum: test quality against cost (big marker = mean ± SD of 3 seeds, small = each seed;"
                 " lower cost is to the left)", fontsize=10, color="#222222")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- 6. write everything
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/billsum/week6")
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    scores, ids = load_scores()

    with (out / "per_seed.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", *METRICS])
        for m in METHODS:
            for i, s in enumerate(SEEDS):
                w.writerow([m, s, *(round(float(scores[m][k][i].mean()), 4) for k in METRICS)])

    boot = {}
    for group, pairs in (("primary", PRIMARY), ("exploratory", EXPLORATORY_VS_FULL),
                         ("exploratory_no_limit", EXPLORATORY_ADAPTERS)):
        for a, b in pairs:
            for k in METRICS:
                r = paired_bootstrap(scores[a][k], scores[b][k], n_boot=args.n_boot)
                r.update(metric=k, group=group,
                         decision=decide(r["ci_low"], r["ci_high"]) if b == "full_ft" else "n/a (no pre-set limit)")
                boot[f"{a} - {b} | {k}"] = r
    (out / "bootstrap.json").write_text(json.dumps(boot, indent=2))

    rows = cost_table(scores)
    with (out / "quality_cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    par = pareto(rows)
    (out / "pareto.json").write_text(json.dumps({"axes": PARETO_AXES, "result": par}, indent=2))
    plot(scores, rows, out / "fig_quality_cost.png")

    # ------------------------------------------------------------------ summary.md
    md = ["# BillSum Week 6 analysis (generated by scripts/analyze_billsum.py)", "",
          "## Test ROUGE-L by seed and mean ROUGE scores", "",
          "| Method | Seed 42 | Seed 43 | Seed 44 | ROUGE-L mean ± SD | ROUGE-1 mean | ROUGE-2 mean |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        l = scores[m]["rougeL"].mean(axis=1)
        md.append(f"| {LABEL[m]} | " + " | ".join(f"{v:.2f}" for v in l) +
                  f" | {l.mean():.2f} ± {np.std(l, ddof=1):.2f} | {scores[m]['rouge1'].mean():.2f} | {scores[m]['rouge2'].mean():.2f} |")
    md += ["", f"## Paired differences (95% hierarchical bootstrap, {args.n_boot:,} resamples over seeds and the 500 test bills)",
           "", "Pre-registered limit: -1 point versus full FT. Within the limit only if the lower end is above -1.", "",
           "| Comparison | Metric | Group | Mean difference | 95% interval | Decision |", "|---|---|---|---:|---|---|"]
    for key, r in boot.items():
        md.append(f"| {key.split(' | ')[0]} | {r['metric']} | {r['group']} | {r['diff']:+.2f} | "
                  f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | {r['decision']} |")
    md += ["", "## Quality and cost (one Tesla T4 per run)", "",
           "| Method | Test ROUGE-L | Trainable params | Peak alloc GiB | Peak reserved GiB | Train h/run | Tokens/s (in+target) | Supervised tokens/s | Median ms | P95 ms | Task checkpoint MB | Deployment MB |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {LABEL[r['method']]} | {r['test_rougeL_mean']:.2f} ± {r['test_rougeL_sd']:.2f} | {r['trainable_params']:,} | "
                  f"{r['peak_allocated_gib']:.2f} | {r['peak_reserved_gib']:.2f} | {r['train_hours_mean']:.2f} ± {r['train_hours_sd']:.2f} | "
                  f"{r['input_target_tokens_per_s']:,.0f} | {r['supervised_tokens_per_s']:,.0f} | {r['latency_median_ms']:,.0f} | "
                  f"{r['latency_p95_ms']:,.0f} | {r['task_checkpoint_bytes'] / 1e6:,.1f} | {r['deployment_bytes'] / 1e6:,.1f} |")
    md += ["", "The LoRA row reports the unmerged adapter. Merged LoRA had a median latency of "
           f"{json.loads((PROFILE / 'lora_merged.json').read_text())['median_ms']:,.0f} ms.",
           "Latency and storage use seed 44. Each task checkpoint excludes the 609,356-byte reload probe counted in the Week 5 directory totals. Adapter deployment includes the shared base model.",
           "Peak memory is the maximum across three runs. Training times are approximate because the runs used two Vast.ai hosts.",
           "", "## Pareto check (Section 9.3)", "",
           "Axes: " + ", ".join(f"{k} ({'higher' if d == 'max' else 'lower'} is better)" for k, d in PARETO_AXES), ""]
    for m, p in par.items():
        md.append(f"- {LABEL[m]}: " + (f"dominated by {', '.join(LABEL[x] for x in p['dominated_by'])}" if p["dominated"] else "not dominated (on the frontier)"))
    md += ["", "![Quality against cost](fig_quality_cost.png)", ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
