import json
import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer
from train_billsum import evaluate
from lora_budget.data.billsum import load_split, encode_example
from lora_budget.models.qwen import build_model

method, seed_text = sys.argv[1].split(":")
seed = int(seed_text)
out = Path(__file__).parent
dest = out / f"{method}-s{seed}.json"
w3 = Path("results/billsum/week3/vast-fresh-s42")
selection = json.loads((w3 / "selected_lr.json").read_text())
winner = selection["selected"][method]

if seed == 42:
    report = w3 / "training" / (winner["run_id"] + ".json")
else:
    report = Path("results/billsum/week4/vast-confirm") / f"confirm-vast-{method}-s{seed}.json"

r = json.loads(report.read_text())
assert (r["method"], r["seed"], r["lr"]) == (method, seed, winner["lr"])
assert r["comparison_key"] == selection["comparison_key"]
assert r["status"] == "completed" and r["reload_passed"] and r["frozen_integrity_passed"]
ckpt = Path(r["best_checkpoint"])
assert ckpt.is_dir(), f"Missing checkpoint: {ckpt}"

cfg = r["config"]
raw = load_split("test", cfg["data"]["raw_dir"], cfg["data"]["manifest_dir"])
ids = [row["id"] for row in raw]
assert len(set(ids)) == len(ids) == 500

if dest.exists():
    prior = json.loads(dest.read_text())
    assert prior["split"] == "test" and prior["run_id"] == r["run_id"]
    assert [p["id"] for p in prior["predictions"]] == ids
    print("ALREADY SAVED", dest)
    sys.exit(0)

print("START", method, seed, "on 500 test bills", flush=True)
tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
tok.pad_token = tok.eos_token
cap = cfg["data"]["max_target"]
rows = [encode_example(row, tok, cfg["data"]["max_prompt"], cap) for row in raw]
model = build_model(method, cfg["model"]["revision"], seed,
                    cfg["model"]["name"], checkpoint=str(ckpt))
metrics, preds = evaluate(model, tok, rows, ids, torch, cap)
assert [p["id"] for p in preds] == ids
hits = sum(p["generated_tokens"] == cap for p in preds)
result = dict(split="test", run_id=r["run_id"], checkpoint=str(ckpt),
              method=method, seed=seed, count=len(preds), metrics=metrics,
              token_limit=cap, limit_hits=hits, limit_fraction=hits/len(preds),
              predictions=preds)
tmp = dest.with_suffix(".tmp")
tmp.write_text(json.dumps(result))
tmp.replace(dest)
print("SAVED", dest, flush=True)
