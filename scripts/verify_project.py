"""Check saved predictions and rebuild the analyses in temporary folders. No GPU or network."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

import numpy as np
import yaml
from PIL import Image

from billsum_review_packet import assign_letters, pick_ids

ROOT = Path(__file__).resolve().parents[1]
BILL = Path("results/billsum")
W3 = BILL / "week3/vast-fresh-s42"
W4 = BILL / "week4/vast-confirm"
OUT = Path("results/repro")
ROBERTA = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"


def require(ok, context):
    if not ok:
        raise ValueError(f"Check failed: {context}")


def read(p):
    return Path(p).read_text(encoding="utf-8")


def load(p):
    return json.loads(read(p))


def rows(p):
    return list(csv.DictReader(read(p).splitlines(keepends=True)))


def splits(task, sizes):
    root = Path("manifests") / task
    meta = load(root / "meta.json")
    seen_ids, seen_text = set(), set()
    for name, n in zip(("train", "tune", "test"), sizes):
        path = root / f"{name}.csv"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == meta["manifest_sha256"][name], path)
        data = rows(path)
        ids, texts = {r["id"] for r in data}, {r["text_sha256"] for r in data}
        require(len(data) == len(ids) == n, f"{task} {name} count")
        require(not (ids & seen_ids or texts & seen_text), f"{task} split overlap")
        seen_ids.update(ids)
        seen_text.update(texts)
    return data  # test rows in manifest order


def banking():
    test = splits("banking77", (7995, 2001, 3080))
    ids = [r["id"] for r in test]
    gold = np.array([int(r["label"]) for r in test])
    tests = {r["run_id"]: r for r in rows("results/test/test_metrics.csv")}
    selected = load("results/selected_lr_banking77.json")
    repro = load(OUT / "banking77_repro_check.json")
    epochs, jobs = {}, []
    ledger = rows("results/train_ledger.csv")
    require(len(ledger) == len({r["run_id"] for r in ledger}) == 17, "classifier ledger")
    for row in ledger:
        rid, phase = row["run_id"], row["phase"]
        run = load(f"results/runs/{rid}.json")
        cfg = yaml.safe_load(read(row["config"]))
        old = run["config"]
        # The historical runs used the floating revision. The rerun pins its SHA.
        require(cfg["model"]["revision"] == ROBERTA, "RoBERTa pin")
        want = ROBERTA if phase == "repro" else "main"
        require(old["model"]["revision"] == want, f"{rid} revision")
        old["model"]["revision"] = ROBERTA
        require(old == cfg and run["run_id"] == rid and row["status"] == "completed", rid)
        for key in ("lr", "seed", "train_s", "eval_s", "peak_alloc_mb", "peak_reserved_mb", "trainable_params"):
            require(float(row[key]) == float(run["ledger_row"][key]), f"{rid} {key}")
        scores = [e["tune_accuracy"] for e in run["epochs"]]
        require(len(scores) == 5 and max(scores) == float(row["tune_accuracy"]), rid)
        require(scores.index(max(scores)) + 1 == int(row["best_epoch"]), f"{rid} epoch")
        epochs[rid] = scores
        if phase == "repro":
            continue
        setup = Path(row["config"]).stem
        pick = selected["lora_r8" if phase == "rank_sweep" else setup]
        if phase in ("rank_sweep", "confirm"):
            require(float(row["lr"]) == pick["lr"], f"{rid} rate")
        use = phase != "lr_search" or rid == pick["seed42_run_id"]
        require((rid in tests) == use, f"{rid} test selection")
        score = tests.get(rid, {})
        if use:
            data = load(f"results/test/preds/{rid}.json")
            require(data["ids"] == ids and data["gold"] == gold.tolist(), f"{rid} test alignment")
            pred = np.array(data["pred"])
            require(pred.shape == gold.shape and np.all((pred >= 0) & (pred < 77)), rid)
            cm = np.bincount(77 * gold + pred, minlength=77**2).reshape(77, 77)
            macro = np.mean(200 * cm.diagonal() / (cm.sum(0) + cm.sum(1)))
            for key, val in (("test_macro_f1", macro), ("test_accuracy", 100 * np.mean(pred == gold))):
                require(abs(float(score[key]) - val) < 0.000501, f"{rid} {key}")
        if phase != "supplementary":
            jobs.append(dict(task="BANKING77", setup=setup, run_id=rid, seed=row["seed"],
                             learning_rate=row["lr"], best_epoch=row["best_epoch"],
                             accuracy_pct=score.get("test_accuracy", ""), macro_f1_pct=score.get("test_macro_f1", ""),
                             examples_per_s=row["train_examples_per_s"],
                             trainable_parameters=row["trainable_params"], allocated_mib=row["peak_alloc_mb"],
                             reserved_mib=row["peak_reserved_mb"], train_s=row["train_s"], tune_s=row["eval_s"]))
    original = epochs[repro["original_run"]]
    require(original == epochs[repro["rerun"]] == repro["per_epoch_tune_accuracy"]["original"]
            == repro["per_epoch_tune_accuracy"]["rerun"], "BANKING77 rerun")
    require(len(tests) == 13 and len(jobs) == 14 and sum(bool(j["accuracy_pct"]) for j in jobs) == 11,
            "BANKING77 job counts")
    return jobs


def billsum():
    ids = [r["id"] for r in splits("billsum", (3000, 500, 500))]
    selected = load(W3 / "selected_lr.json")
    summary = {(r["method"], r["seed"]): r for r in rows(BILL / "week5/test_summary.csv")}
    refs = [r["reference"] for r in load(BILL / "week5/lead3.json")["predictions"]]
    jobs, seen = [], set()
    files = sorted((W3 / "training").glob("lr-*.json")) + sorted(W4.glob("confirm-*.json"))
    for path in files:
        d = load(path)
        rid, method, seed = d["run_id"], d["method"], d["seed"]
        require(d["config"] == yaml.safe_load(read(f"configs/billsum/{method}.yaml")), f"{rid} config")
        require(d["comparison_key"] == selected["comparison_key"] and d["reload_passed"]
                and d["frozen_integrity_passed"] and d["status"] == "completed", rid)
        for name, value in d["source_sha256"].items():
            require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == value, name)
        pick = selected["selected"][method]
        best = max(d["epochs"], key=lambda r: r["rougeL"])
        require(d["best_epoch"] == best["epoch"] and d["best_rougeL"] == best["rougeL"], rid)
        scores = {}
        if seed != 42 or rid == pick["run_id"]:
            data = load(BILL / f"week5/test/{method}-s{seed}.json")
            pred = data["predictions"]
            require(data["run_id"] == rid and data["seed"] == seed and data["method"] == method
                    and d["lr"] == pick["lr"], f"{rid} test selection")
            require([r["id"] for r in pred] == ids and [r["reference"] for r in pred] == refs, rid)
            require(all(r["prediction"].strip() and 0 < r["generated_tokens"] <= 256 for r in pred), rid)
            require(sum(r["generated_tokens"] == 256 for r in pred) == data["limit_hits"], rid)
            for key in ("rouge1", "rouge2", "rougeL", "generated_tokens"):
                avg = statistics.mean(r[key] for r in pred)
                require(math.isclose(avg, data["metrics"][key], abs_tol=1e-9) and
                        math.isclose(avg, float(summary[method, str(seed)][key]), abs_tol=1e-9), f"{rid} {key}")
                scores[key] = round(avg, 6)
            seen.add((method, seed))
        jobs.append(dict(task="BillSum", setup=method, run_id=rid, seed=seed, learning_rate=d["lr"],
                         best_epoch=d["best_epoch"], trainable_parameters=d["parameters"]["trainable"],
                         tokens_per_s=round(d["input_plus_target_tokens"] / d["train_seconds"], 4),
                         target_tokens_per_s=round(d["supervised_tokens"] / d["train_seconds"], 4),
                         allocated_mib=round(d["peak_allocated_bytes_this_attempt"] / 2**20, 4),
                         reserved_mib=round(d["peak_reserved_bytes_this_attempt"] / 2**20, 4),
                         train_s=d["train_seconds"], tune_s=d["eval_seconds"], **scores))
    require(len(jobs) == 16 and len(seen) == 12, "BillSum job counts")
    key = load(BILL / "review/key.json")
    require(key["training_seed"] == 42 and key["sample_seed"] == 2026 and
            key["key"] == {i: assign_letters(i) for i in pick_ids(ids)}, "review assignment")
    return jobs


def frontier():
    criteria = ["accuracy_pct", "allocated_mib", "reserved_mib", "train_s", "median_ms",
                "checkpoint_mib", "deployment_mib"]
    raw = load("results/profile/banking77_inference_raw.json")
    for row in rows("results/profile/banking77_inference.csv"):
        key = row["setup"] + "-" + row["lora_merged"]
        times = raw["times_ms"][key]
        require(len(times) == 100 and raw["warmup"] == 20, key)
        require(abs(float(row["median_ms"]) - statistics.median(times)) <= 0.000501, key)
        require(abs(float(row["p95_ms"]) - np.percentile(times, 95)) <= 0.000501, key)
    for setting in ("full_ft", "lora_unmerged", "lora_merged", "dora", "qlora"):
        profile = load(BILL / f"week5/profile/{setting}.json")
        times = profile["latency_ms"]
        require(len(times) == 100 and profile["warmups"] == 20, setting)
        require(statistics.median(times) == profile["median_ms"] and
                sorted(times)[94] == profile["p95_ms"], setting)
    profiles = {r["setup"]: r for r in rows("results/profile/banking77_inference.csv")
                if r["lora_merged"] != "merged"}
    values = {}
    for item in rows("results/analysis/e1_summary.csv"):
        name = item["setup"]
        profile = profiles[name]
        vals = [float(item[k + "_mean"]) for k in ("test_accuracy", "peak_alloc_mb", "peak_reserved_mb", "train_s")]
        vals += [float(profile[k]) for k in ("median_ms", "task_ckpt_mb", "deploy_one_task_mb")]
        values[name] = dict(zip(criteria, vals))
    def dominates(a, b):
        return a["accuracy_pct"] >= b["accuracy_pct"] and all(a[k] <= b[k] for k in criteria[1:]) and a != b
    return {name: dict(metrics=v, dominated_by=[k for k, u in values.items() if dominates(u, v)])
            for name, v in values.items()}


def rebuild(tmp):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), MPLCONFIGDIR=str(tmp / "mpl"))
    def run(script, *args):
        return subprocess.run([sys.executable, f"scripts/{script}.py", *args], env=env, check=True,
                              stdout=subprocess.PIPE, text=True).stdout
    run("select_lr_banking77", "--out", tmp / "bank.json")
    run("select_lr_billsum", "--reports", W3 / "training", "--output", tmp / "bill.json")
    require(load(tmp / "bank.json") == load("results/selected_lr_banking77.json"), "classifier selection")
    require(load(tmp / "bill.json") == load(W3 / "selected_lr.json"), "decoder selection")
    require(json.loads(run("verify_billsum_week8")) == load(BILL / "week8/comparison.json"), "Week 8")
    run("analyze_banking77", "--out", tmp / "bank")
    run("analyze_billsum", "--out", tmp / "bill")
    review = tmp / "review"
    review.mkdir()
    for name in ("ratings_jainish.csv", "ratings_kunj.csv", "key.json"):
        shutil.copyfile(BILL / "review" / name, review / name)
    run("billsum_review_score", "--dir", review)
    for folder, saved in [(tmp / "bank", Path("results/analysis")), (tmp / "bill", BILL / "week6"),
                          (review, BILL / "review")]:
        for new in folder.iterdir():
            old = saved / new.name
            if new.suffix == ".png":
                with Image.open(new) as a, Image.open(old) as b:
                    if a.size != b.size or a.convert("RGB").tobytes() != b.convert("RGB").tobytes():
                        print(f"Inspect plot rendering on this system: {old}")
            else:
                require(read(old) == read(new), old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Create a new directory for the two derived tables")
    args = parser.parse_args()
    if args.export:
        args.export = args.export.resolve()
    os.chdir(ROOT)
    jobs = banking() + billsum()
    print("Checked 30 core jobs, 23 selected tests and two supplementary classifier tests.")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        rebuild(tmp)
        stats = {"banking77_unmerged": frontier(), "hours": {}}
        for task in ("BANKING77", "BillSum", "combined"):
            active = [r for r in jobs if task in ("combined", r["task"])]
            train = math.fsum(float(j["train_s"]) for j in active)
            tune = math.fsum(float(j["tune_s"]) for j in active)
            stats["hours"][task] = dict(training=round(train / 3600, 6),
                                        tuning=round(tune / 3600, 6),
                                        total=round((train + tune) / 3600, 6))
        (tmp / "quality_cost.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        fields = ("task setup run_id seed learning_rate best_epoch accuracy_pct macro_f1_pct rouge1 rouge2 "
                  "rougeL generated_tokens trainable_parameters allocated_mib reserved_mib train_s tune_s "
                  "examples_per_s tokens_per_s target_tokens_per_s").split()
        with (tmp / "core_runs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(jobs)
        if args.export:
            args.export.mkdir(parents=True, exist_ok=False)
        for name in ("core_runs.csv", "quality_cost.json"):
            if args.export:
                shutil.copyfile(tmp / name, args.export / name)
            else:
                require(read(tmp / name) == read(OUT / name), name)
    print("PASS: both selections, reruns, numerical analyses and review scores matched.")


if __name__ == "__main__":
    main()

