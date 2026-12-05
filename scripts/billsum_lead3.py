"""Score Lead-3. Arguments: raw test parquet, manifest folder, tokenizer.json, output JSON."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq
from rouge_score.rouge_scorer import RougeScorer
from tokenizers import Tokenizer


def main(raw, manifests, tokenizer_path, output):
    meta = json.loads((manifests / "meta.json").read_text())
    manifest = manifests / "test.csv"
    for path, expected in [(raw, meta["raw_sha256"]["test"]),
                           (manifest, meta["manifest_sha256"]["test"])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")

    bills = pq.read_table(raw, columns=["text", "summary"]).to_pylist()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    budget = 1024 - len(encode("Summarize the following bill:\n\n")) - len(encode("\n\nSummary:\n"))
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    predictions = []
    for item in csv.DictReader(manifest.read_text().splitlines()):
        bill = bills[int(item["row"])]
        visible = tokenizer.decode(encode(bill["text"])[:budget])
        sentences = re.split(r"(?<=[.!?])\s+", visible.strip(), maxsplit=3)
        tokens = encode(" ".join(sentences[:3]))[:256]
        prediction = tokenizer.decode(tokens)
        scores = scorer.score(bill["summary"], prediction)
        predictions.append(dict(id=item["id"], reference=bill["summary"], prediction=prediction,
                                generated_tokens=len(tokens), **{k: 100*v.fmeasure for k,v in scores.items()}))
    assert len({p["id"] for p in predictions}) == len(predictions) == 500
    metrics = {k: mean(p[k] for p in predictions) for k in ["rouge1","rouge2","rougeL","generated_tokens"]}
    output.write_text(json.dumps(dict(metrics=metrics, count=len(predictions),
                          limit_hits=sum(p["generated_tokens"] == 256 for p in predictions),
                          predictions=predictions)) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
