"""Check the blinded BillSum review for identical summaries (proposal Section 9.3).

Different methods sometimes generated exactly the same summary for a bill. Reviewers saw
each copy under its own hidden letter, so the same text could get different ratings.
This script finds every such group and compares each reviewer's ratings across the copies.
Ratings are reported as given; nothing is changed after unblinding.

Uses only committed files:
  results/billsum/review/key.json, ratings_kunj.csv, ratings_jainish.csv
  results/billsum/week5/test/<method>-s42.json   (the reviewed summaries)

Writes results/billsum/review/identical_summaries.csv and prints a short summary.

Run from the repo root:
    python scripts/billsum_review_identical.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

REVIEW = Path("results/billsum/review")
REVIEWERS = ("kunj", "jainish")
FIELDS = ("unsupported_claim", "missing_key_point", "readability")


def main() -> None:
    key = json.loads((REVIEW / "key.json").read_text())
    pred_dir = Path(key["pred_dir"])
    seed = key["training_seed"]
    preds = {}
    for m in key["methods"]:
        data = json.loads((pred_dir / f"{m}-s{seed}.json").read_text())
        preds[m] = {p["id"]: p["prediction"] for p in data["predictions"]}
    ratings = {}
    for who in REVIEWERS:
        with (REVIEW / f"ratings_{who}.csv").open(newline="") as f:
            ratings[who] = {(r["example_id"], r["summary"]): r for r in csv.DictReader(f)}

    rows, n_groups, n_checks, n_consistent = [], 0, 0, 0
    for example_id, letters in key["key"].items():
        groups = defaultdict(list)
        for letter, method in sorted(letters.items()):
            groups[preds[method][example_id]].append(letter)
        for same_letters in groups.values():
            if len(same_letters) < 2:
                continue
            n_groups += 1
            methods = [letters[l] for l in same_letters]
            for who in REVIEWERS:
                marks = [tuple(ratings[who][(example_id, l)][f] for f in FIELDS) for l in same_letters]
                consistent = len(set(marks)) == 1
                n_checks += 1
                n_consistent += consistent
                rows.append({
                    "example_id": example_id,
                    "letters": " ".join(same_letters),
                    "methods": " ".join(methods),
                    "reviewer": who,
                    "ratings": " | ".join("/".join(m) for m in marks),
                    "consistent": "yes" if consistent else "no",
                })

    out = REVIEW / "identical_summaries.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    bills = len({r["example_id"] for r in rows})
    print(f"{bills} of {len(key['key'])} reviewed bills had identical summaries from two or more methods "
          f"({n_groups} groups).")
    print(f"Ratings matched across copies in {n_consistent} of {n_checks} reviewer-group checks.")
    for r in rows:
        if r["consistent"] == "no":
            print(f"  Inconsistent: {r['example_id']} ({r['methods']}, letters {r['letters']}), "
                  f"{r['reviewer']}: {r['ratings']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
