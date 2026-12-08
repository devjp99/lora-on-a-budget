"""Unblind the BillSum summary review and measure agreement (proposal Section 9.3).

Reads results/billsum/review/key.json and both reviewers' rating sheets, checks that every row is filled in,
and writes:
  results/billsum/review/by_method.csv     per reviewer and method: unsupported-claim rate, missing-key-point rate,
                                           mean readability
  results/billsum/review/disagreements.csv every item where the two reviewers differ (reported, not settled)
  results/billsum/review/summary.md        both tables plus agreement statistics

Run from the repo root after both sheets are complete:
    python scripts/billsum_review_score.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REVIEWERS = ("kunj", "jainish")
YES_NO = ("unsupported_claim", "missing_key_point")


def read_sheet(path: Path) -> dict[tuple[str, str], dict]:
    """Read and validate one reviewer's sheet. Keys are (example_id, letter)."""
    rows, problems = {}, []
    with path.open(newline="") as f:
        for i, r in enumerate(csv.DictReader(f), 2):
            k = (r["example_id"].strip(), r["summary"].strip().upper())
            item = {}
            for field in YES_NO:
                v = r[field].strip().lower()
                if v in ("y", "yes"):
                    item[field] = 1
                elif v in ("n", "no"):
                    item[field] = 0
                else:
                    problems.append(f"line {i}: {field} must be yes or no, got {r[field]!r}")
            try:
                score = int(r["readability"].strip())
                if not 1 <= score <= 5:
                    raise ValueError
                item["readability"] = score
            except ValueError:
                problems.append(f"line {i}: readability must be 1 to 5, got {r['readability']!r}")
            item["notes"] = r.get("notes", "").strip()
            rows[k] = item
    if problems:
        raise ValueError(f"{path}:\n  " + "\n  ".join(problems[:20]))
    return rows


def cohen_kappa(a: list[int], b: list[int]) -> float:
    """Cohen's kappa for two raters on yes/no labels. Returns 1.0 when both raters give one identical constant label."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score(key: dict, sheets: dict[str, dict]) -> tuple[list[dict], list[dict], dict]:
    letter_to_method = {(ex, L): m for ex, mapping in key["key"].items() for L, m in mapping.items()}
    expected = set(letter_to_method)
    for who, sheet in sheets.items():
        if set(sheet) != expected:
            missing, extra = expected - set(sheet), set(sheet) - expected
            raise ValueError(f"{who}'s sheet does not match the packet: {len(missing)} missing, {len(extra)} extra rows")

    by_method = []
    for who, sheet in sheets.items():
        for m in key["methods"]:
            items = [sheet[k] for k, mm in letter_to_method.items() if mm == m]
            by_method.append({
                "reviewer": who, "method": m, "n": len(items),
                "unsupported_claim_pct": round(100 * sum(i["unsupported_claim"] for i in items) / len(items), 1),
                "missing_key_point_pct": round(100 * sum(i["missing_key_point"] for i in items) / len(items), 1),
                "readability_mean": round(sum(i["readability"] for i in items) / len(items), 2),
            })

    a, b = (sheets[w] for w in REVIEWERS)
    keys = sorted(expected)
    agreement = {}
    for field in YES_NO:
        x, y = [a[k][field] for k in keys], [b[k][field] for k in keys]
        agreement[field] = {"percent_agree": round(100 * sum(p == q for p, q in zip(x, y)) / len(keys), 1),
                            "cohen_kappa": round(cohen_kappa(x, y), 3)}
    rx, ry = [a[k]["readability"] for k in keys], [b[k]["readability"] for k in keys]
    agreement["readability"] = {
        "exact_agree_pct": round(100 * sum(p == q for p, q in zip(rx, ry)) / len(keys), 1),
        "within_one_pct": round(100 * sum(abs(p - q) <= 1 for p, q in zip(rx, ry)) / len(keys), 1),
        "mean_abs_diff": round(sum(abs(p - q) for p, q in zip(rx, ry)) / len(keys), 2)}

    disagreements = []
    for k in keys:
        for field in (*YES_NO, "readability"):
            if a[k][field] != b[k][field]:
                disagreements.append({"example_id": k[0], "summary": k[1], "method": letter_to_method[k],
                                      "field": field, REVIEWERS[0]: a[k][field], REVIEWERS[1]: b[k][field]})
    return by_method, disagreements, agreement


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/billsum/review")
    args = ap.parse_args()
    d = Path(args.dir)
    key = json.loads((d / "key.json").read_text())
    try:
        sheets = {w: read_sheet(d / f"ratings_{w}.csv") for w in REVIEWERS}
        by_method, disagreements, agreement = score(key, sheets)
    except ValueError as e:
        sys.exit(str(e))

    write_csv(d / "by_method.csv", by_method)
    write_csv(d / "disagreements.csv", disagreements)
    lines = ["# BillSum blinded summary review", "",
             f"{len(key['key'])} final-test bills (sample seed {key['sample_seed']}), summaries from training seed "
             f"{key['training_seed']}, rated separately by two reviewers who did not know the method.", "",
             "| Reviewer | Method | Unsupported claim (%) | Missing key point (%) | Readability (1-5) |",
             "|---|---|---:|---:|---:|"]
    lines += [f"| {r['reviewer']} | {r['method']} | {r['unsupported_claim_pct']} | {r['missing_key_point_pct']} | "
              f"{r['readability_mean']} |" for r in by_method]
    lines += ["", "## Agreement between reviewers", "",
              f"- Unsupported claim: {agreement['unsupported_claim']['percent_agree']}% agree, "
              f"Cohen's kappa {agreement['unsupported_claim']['cohen_kappa']}",
              f"- Missing key point: {agreement['missing_key_point']['percent_agree']}% agree, "
              f"Cohen's kappa {agreement['missing_key_point']['cohen_kappa']}",
              f"- Readability: {agreement['readability']['exact_agree_pct']}% exact, "
              f"{agreement['readability']['within_one_pct']}% within one point, "
              f"mean absolute difference {agreement['readability']['mean_abs_diff']}",
              "", f"{len(disagreements)} item-level disagreements are listed in disagreements.csv. "
              "We report them as they are instead of settling them."]
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
