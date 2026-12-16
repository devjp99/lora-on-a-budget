"""Verify the published BillSum rerun, length counts and stage times from the repository root."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path("results/billsum")
W3 = ROOT / "week3/vast-fresh-s42"
W4 = ROOT / "week4/vast-confirm"
W8 = ROOT / "week8"
MANIFESTS = Path("manifests/billsum")
METHODS = ("full_ft", "lora", "dora", "qlora")
RERUN = "reproduce-full-ft-s42"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(folder):
    winner = read(W3 / "selected_lr.json")["selected"]["full_ft"]
    original_id = winner["run_id"]
    old, new = W3 / "training" / original_id, folder / RERUN
    a, b = (read(p.with_suffix(".json")) for p in (old, new))
    for p, r in ((old, a), (new, b)):
        check(r["run_id"] == p.name and r["method"] == "full_ft" and r["seed"] == 42
              and r["lr"] == 3e-5 and r["phase"] == "lr_search", f"Wrong setup in {p}")
        check(r["status"] == "completed" and not r["resumed"] and r["reload_passed"]
              and r["successful_optimizer_steps"] == 564 and len(r["epochs"]) == 3,
              f"Incomplete or resumed run in {p}")
    for key in ("source_sha256", "manifest_sha256", "config", "environment", "comparison_key",
                "best_epoch", "best_rougeL", "metric"):
        check(a[key] == b[key], f"Different {key} in the two reports")
    for name, value in a["source_sha256"].items():
        check(sha(Path(name)) == value, f"Changed training source {name}")
    for name, value in a["manifest_sha256"].items():
        check(sha(MANIFESTS / name) == value, f"Changed manifest {name}")
    ids = [r["id"] for r in rows(MANIFESTS / "tune.csv")]
    check(len(set(ids)) == len(ids) == 500, "Unexpected tuning manifest")
    epochs = []
    for epoch, (left, right) in enumerate(zip(a["epochs"], b["epochs"]), 1):
        name = f"tune_epoch_{epoch}.json"
        check(left["epoch"] == right["epoch"] == epoch, f"Wrong epoch in {name}")
        check((old / name).read_bytes() == (new / name).read_bytes(), f"Different {name}")
        data = read(new / name)
        check([item["id"] for item in data] == ids, f"Wrong tuning IDs in {name}")
        for key in ("rouge1", "rouge2", "rougeL", "generated_tokens"):
            avg = statistics.mean(item[key] for item in data)
            check(left[key] == right[key] and abs(avg - left[key]) < 1e-9,
                  f"Inconsistent {key} in {name}")
        epochs.append(dict(epoch=epoch, rows=len(data), original_rougeL=left["rougeL"],
                           rerun_rougeL=right["rougeL"], byte_identical=True, sha256=sha(new / name)))
    best = max(b["epochs"], key=lambda e: e["rougeL"])
    check(best["epoch"] == b["best_epoch"] == winner["best_epoch"] and
          best["rougeL"] == b["best_rougeL"] == winner["best_rougeL"], "Wrong best epoch")
    return dict(original=original_id, rerun=RERUN, original_commit=a["git_commit"],
                rerun_commit=b["git_commit"], seed=b["seed"], learning_rate=b["lr"],
                successful_updates=b["successful_optimizer_steps"], reload_passed=b["reload_passed"],
                best_epoch=b["best_epoch"], best_tuning_rougeL=b["best_rougeL"],
                best_score_difference=b["best_rougeL"] - a["best_rougeL"], epochs=epochs)


def summarize(values, limit):
    n = len(values)
    over = sum(v > limit for v in values)
    return dict(n=n, limit=limit, over_limit=over, percent=round(100 * over / n, 2),
                minimum=min(values), median=statistics.median(values),
                p95=sorted(values)[math.ceil(0.95 * n) - 1], maximum=max(values))


def lengths(recount):
    pilots = [read(p)["lengths"] for p in (ROOT / "pilots").glob("billsum-*.json")]
    check(len(pilots) == 4 and all(x == pilots[0] for x in pilots), "Pilot lengths differ")
    pairs = {}
    for split, n in (("train", 3000), ("tune", 500)):
        p = pilots[0][split]
        for key, limit in (("source", 1014), ("target", 256)):
            values = p[key + "_tokens"]
            check(len(values) == n and [v > limit for v in values] == p[key + "_truncated"],
                  f"Invalid {split} {key} flags")
        pairs[split] = list(zip(p["source_tokens"], p["target_tokens"]))
    test = rows(W8 / "test_lengths.csv")
    ids = [r["id"] for r in rows(MANIFESTS / "test.csv")]
    check(len(test) == 500 and [r["id"] for r in test] == ids, "Wrong test lengths or order")
    pairs["test"] = [(int(r["source_tokens"]), int(r["target_tokens_including_eos"])) for r in test]
    if recount:
        from transformers import AutoTokenizer
        from lora_budget.data.billsum import PREFIX, SUFFIX, encode_example, load_split
        cfg = read(W8 / "reproduction" / (RERUN + ".json"))["config"]
        tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
        overhead = sum(len(tok.encode(s, add_special_tokens=False)) for s in (PREFIX, SUFFIX))
        check(1024 - overhead == 1014, "Unexpected prompt budget")
        for split in pairs:
            raw = load_split(split, cfg["data"]["raw_dir"], cfg["data"]["manifest_dir"])
            measured = (encode_example(r, tok) for r in raw)
            check([(v["source_tokens"], v["target_tokens"]) for v in measured] == pairs[split],
                  f"Tokenizer or data mismatch in {split}")
    return {s: dict(source=summarize([a for a, b in v], 1014),
                    target_including_eos=summarize([b for a, b in v], 256))
            for s, v in pairs.items()}


def hours():
    totals = {}
    selected = read(W3 / "selected_lr.json")["selected"]
    grid = set()
    for method in METHODS:
        rates = (1e-5, 3e-5) if method == "full_ft" else (1e-4, 3e-4)
        grid.update((method, 42, lr) for lr in rates)
        grid.update((method, seed, selected[method]["lr"]) for seed in (43, 44))
    all_runs = []
    for group, files in (("selection", (W3 / "training").glob("lr-*.json")),
                         ("confirmation", W4.glob("confirm-*.json"))):
        runs = [read(p) for p in sorted(files)]
        check(len(runs) == 8 and all(r["status"] == "completed" and
              r["successful_optimizer_steps"] == 564 and (r["seed"] == 42) == (group == "selection")
              for r in runs), f"Incomplete {group}")
        all_runs.extend(runs)
        totals[group] = runs
    check({(r["method"], r["seed"], r["lr"]) for r in all_runs} == grid, "Unexpected run grid")
    totals["core"] = all_runs
    return {k: {"runs": len(v), "train": round(sum(r["train_seconds"] for r in v) / 3600, 6),
                "tune": round(sum(r["eval_seconds"] for r in v) / 3600, 6),
                "combined": round(sum(r["train_seconds"] + r["eval_seconds"] for r in v) / 3600, 6)}
            for k, v in totals.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun-dir", type=Path, default=W8 / "reproduction")
    parser.add_argument("--recount", action="store_true", help="Retokenize all raw splits in the training environment")
    args = parser.parse_args()
    result = dict(comparison=compare(args.rerun_dir), token_lengths=lengths(args.recount),
                  billsum_stage_hours=hours())
    print(json.dumps(result, indent=2))

