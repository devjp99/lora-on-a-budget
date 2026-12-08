"""Blinded BillSum review: fixed sampling, fixed per-bill shuffles, sheet checks, and scoring. Offline."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


packet = _load("billsum_review_packet")
scorer = _load("billsum_review_score")
IDS = [f"test-{i:05d}" for i in range(500)]


def test_pick_ids_is_fixed_and_sorted():
    a, b = packet.pick_ids(IDS, 30, 2026), packet.pick_ids(list(reversed(IDS)), 30, 2026)
    assert a == b and a == sorted(a) and len(set(a)) == 30
    assert packet.pick_ids(IDS, 30, 7) != a


def test_letters_are_a_fixed_permutation_per_bill():
    m = packet.assign_letters("test-00042", 2026)
    assert sorted(m) == list("ABCD") and sorted(m.values()) == sorted(packet.METHODS)
    assert m == packet.assign_letters("test-00042", 2026)
    orders = {tuple(packet.assign_letters(i, 2026).values()) for i in IDS[:30]}
    assert len(orders) > 1  # not the same order for every bill


def test_cohen_kappa():
    assert scorer.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert scorer.cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == -1.0
    assert scorer.cohen_kappa([0, 0, 0], [0, 0, 0]) == 1.0


def _write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=packet.FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_score_end_to_end(tmp_path):
    ids = packet.pick_ids(IDS, 3, 2026)
    key = {"sample_seed": 2026, "training_seed": 42, "methods": list(packet.METHODS),
           "key": {ex: packet.assign_letters(ex, 2026) for ex in ids}}
    (tmp_path / "key.json").write_text(json.dumps(key))
    rows = [{"example_id": ex, "summary": L, "unsupported_claim": "no", "missing_key_point": "yes",
             "readability": "4", "notes": ""} for ex in ids for L in "ABCD"]
    _write(tmp_path / "ratings_kunj.csv", rows)
    rows2 = [dict(r) for r in rows]
    rows2[0]["readability"] = "2"
    _write(tmp_path / "ratings_jainish.csv", rows2)
    sheets = {w: scorer.read_sheet(tmp_path / f"ratings_{w}.csv") for w in scorer.REVIEWERS}
    by_method, disagreements, agreement = scorer.score(key, sheets)
    assert len(by_method) == 8 and all(r["n"] == 3 for r in by_method)
    assert len(disagreements) == 1 and disagreements[0]["field"] == "readability"
    assert agreement["unsupported_claim"]["percent_agree"] == 100.0


def test_unfilled_sheet_is_rejected(tmp_path):
    _write(tmp_path / "s.csv", [{"example_id": "test-00001", "summary": "A", "unsupported_claim": "",
                                 "missing_key_point": "no", "readability": "3", "notes": ""}])
    with pytest.raises(ValueError):
        scorer.read_sheet(tmp_path / "s.csv")
