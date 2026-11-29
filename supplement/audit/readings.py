"""Cross-check the source-assisted readings against every selected pair-passing loss."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(losses, readings, output):
    with losses.open() as source:
        rows = {
            (int(row["case_id"]), int(row["position"])): row
            for row in csv.DictReader(source)
            if row["pair_pass"] == "1"
        }
    labels = json.loads(readings.read_text())["items"]
    matched = set()
    counts = Counter()
    edit_ids = defaultdict(set)
    for item in labels:
        key = (item["case_id"], item["prompt_index"])
        assert key not in matched
        row = rows[key]
        assert item["prompt"] == row["prompt"] and item["original"] == row["original"]
        assert item["typed5_pass"] == (row["relation5"] == "True")
        assert item["vocab5_pass"] == (row["vocab5"] == "True")
        group = item["label"]
        counts[(group, "questions")] += 1
        counts[(group, "relation_flags")] += int(not item["typed5_pass"])
        counts[(group, "vocabulary_flags")] += int(not item["vocab5_pass"])
        edit_ids[group].add(key[0])
        matched.add(key)
    assert matched == set(rows)
    summary = {group: {"edit_ids": sorted(ids), **{key: counts[(group, key)] for key in
               ("questions", "relation_flags", "vocabulary_flags")}} for group, ids in edit_ids.items()}
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for option in ("losses", "readings", "output"):
        ap.add_argument("--" + option, type=Path, required=True)
    args = ap.parse_args()
    audit(args.losses, args.readings, args.output)
