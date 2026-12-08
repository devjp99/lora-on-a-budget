"""Blinded BillSum summary review packet (proposal Section 9.3).

Picks 30 final-test bills with a fixed seed, takes each method's summary from one training seed,
hides the method names behind shuffled letters A-D, and writes:

  results/billsum/review/packet.html          what both reviewers read
  results/billsum/review/ratings_kunj.csv     blank rating sheet for Kunj
  results/billsum/review/ratings_jainish.csv  blank rating sheet for Jainish
  results/billsum/review/key.json             which letter is which method.
                                              Do NOT open it until both sheets are finished.

Each reviewer fills in their own sheet without talking to the other. Then run
scripts/billsum_review_score.py to unblind and measure agreement.

Run from the repo root. Needs the raw BillSum files (python scripts/make_billsum_manifest.py
--verify-existing) and the Qwen tokenizer, so the packet shows exactly the bill text the models saw.
    python scripts/billsum_review_packet.py
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import sys
from pathlib import Path

METHODS = ("full_ft", "lora", "dora", "qlora")
LETTERS = "ABCD"
FIELDS = ["example_id", "summary", "unsupported_claim", "missing_key_point", "readability", "notes"]
REVIEWERS = ("kunj", "jainish")

RULES = """
<ul>
<li><b>unsupported_claim</b> (yes/no): yes if the summary says something the <i>visible bill text</i> does not support
(a made-up provision, a wrong number, name or date). A detail that is only in the reference summary, from a part of
the bill the model never saw, is <b>not</b> counted against the summary.</li>
<li><b>missing_key_point</b> (yes/no): yes if the summary leaves out a main point that <i>is</i> in the visible bill text.</li>
<li><b>readability</b> (1 to 5): 1 = hard to follow or broken, 3 = understandable but clumsy or repetitive,
5 = clear and easy to read.</li>
<li><b>notes</b>: optional, one short line on why.</li>
</ul>
<p>Rate on your own. Do not discuss ratings or open <code>key.json</code> until both sheets are complete.</p>
"""


def pick_ids(ids: list[str], n: int = 30, seed: int = 2026) -> list[str]:
    """Fixed-seed sample of n example ids, returned in id order."""
    if n > len(ids):
        raise ValueError(f"asked for {n} examples but only {len(ids)} exist")
    return sorted(random.Random(seed).sample(sorted(ids), n))


def assign_letters(example_id: str, seed: int = 2026, methods=METHODS) -> dict[str, str]:
    """Deterministic shuffle of methods for one example: {letter: method}."""
    order = list(methods)
    random.Random(f"{seed}-{example_id}").shuffle(order)
    return dict(zip(LETTERS, order))


def load_predictions(pred_dir: Path, method: str, seed: int) -> dict[str, str]:
    data = json.loads((pred_dir / f"{method}-s{seed}.json").read_text())
    return {p["id"]: p["prediction"] for p in data["predictions"]}


def visible_text(text: str, tokenizer, max_prompt: int = 1024) -> tuple[str, bool]:
    """The part of the bill that fits in the model's prompt budget, decoded back to text."""
    from lora_budget.data.billsum import PREFIX, SUFFIX
    enc = lambda t: tokenizer.encode(t, add_special_tokens=False)
    budget = max_prompt - len(enc(PREFIX)) - len(enc(SUFFIX))
    ids = enc(text)
    return tokenizer.decode(ids[:budget]), len(ids) > budget


def write_html(path: Path, items: list[dict], seed: int, sample_seed: int) -> None:
    esc = lambda s: html.escape(s).replace("\n", "<br>")
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>BillSum blinded review</title>",
        "<style>body{font-family:Georgia,serif;max-width:900px;margin:24px auto;padding:0 16px;line-height:1.5;color:#222}"
        "h2{border-top:2px solid #ccc;padding-top:16px}.box{background:#f6f6f6;padding:10px 14px;border-radius:6px}"
        ".bill{max-height:340px;overflow-y:auto;font-size:14px}.s{margin:10px 0;padding:10px 14px;border:1px solid #ddd;"
        "border-radius:6px}.lbl{font-weight:bold}.small{color:#666;font-size:13px}</style></head><body>",
        "<h1>BillSum blinded summary review</h1>",
        f"<p class='small'>30 final-test bills (sample seed {sample_seed}); summaries from training seed {seed}; "
        "methods hidden behind letters A to D, shuffled per bill.</p>",
        "<div class='box'><b>How to rate</b>" + RULES + "</div>",
    ]
    for i, it in enumerate(items, 1):
        cut = " (cut off here: the models saw only this much)" if it["truncated"] else ""
        parts.append(f"<h2>{i}. {html.escape(it['id'])}</h2>")
        parts.append(f"<p class='lbl'>Bill text the models saw{cut}</p><div class='box bill'>{esc(it['visible'])}</div>")
        parts.append(f"<p class='lbl'>Reference summary (may cover parts of the bill the models never saw)</p>"
                     f"<div class='box'>{esc(it['reference'])}</div>")
        for letter in LETTERS:
            parts.append(f"<div class='s'><span class='lbl'>Summary {letter}</span><br>{esc(it['summaries'][letter])}</div>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--sample-seed", type=int, default=2026, help="seed for picking bills and shuffling letters")
    ap.add_argument("--seed", type=int, default=42, help="training seed whose summaries are reviewed")
    ap.add_argument("--pred-dir", default="results/billsum/week5/test")
    ap.add_argument("--config", default="configs/billsum/full_ft.yaml", help="for the model name, revision and prompt limit")
    ap.add_argument("--out", default="results/billsum/review")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import yaml
    from transformers import AutoTokenizer
    from lora_budget.data.billsum import load_split

    out = Path(args.out)
    if (out / "key.json").exists() and not args.force:
        sys.exit(f"{out}/key.json already exists. A new packet would change the blinding; use --force only on purpose.")
    out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(Path(args.config).read_text())
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    rows = {r["id"]: r for r in load_split("test", cfg["data"]["raw_dir"], cfg["data"]["manifest_dir"])}
    preds = {m: load_predictions(Path(args.pred_dir), m, args.seed) for m in METHODS}
    common = set(rows)
    for m in METHODS:
        common &= set(preds[m])
    ids = pick_ids(sorted(common), args.n, args.sample_seed)

    items, key = [], {}
    for ex in ids:
        letters = assign_letters(ex, args.sample_seed)
        key[ex] = letters
        visible, truncated = visible_text(rows[ex]["text"], tok, cfg["data"]["max_prompt"])
        items.append({"id": ex, "visible": visible, "truncated": truncated, "reference": rows[ex]["summary"],
                      "summaries": {L: preds[m][ex].strip() for L, m in letters.items()}})

    write_html(out / "packet.html", items, args.seed, args.sample_seed)
    for who in REVIEWERS:
        with (out / f"ratings_{who}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for ex in ids:
                for letter in LETTERS:
                    w.writerow({"example_id": ex, "summary": letter, "unsupported_claim": "",
                                "missing_key_point": "", "readability": "", "notes": ""})
    (out / "key.json").write_text(json.dumps(
        {"sample_seed": args.sample_seed, "training_seed": args.seed, "methods": list(METHODS),
         "pred_dir": args.pred_dir, "key": key}, indent=1))
    print(f"Wrote {out}/packet.html, ratings_kunj.csv, ratings_jainish.csv and key.json "
          f"({len(ids)} bills x {len(METHODS)} summaries). Do not open key.json until both sheets are done.")


if __name__ == "__main__":
    main()
