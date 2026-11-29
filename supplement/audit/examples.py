"""Extract literal examples from the earlier individually teacher-forced answer traces."""
import argparse
import csv
import gzip
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def numeric_key(row):
    return tuple(int(row[k]) for k in ("world", "fold", "edit", "question"))


def is_calendar_date(value):
    try:
        datetime.strptime(value.strip(), "%B %d, %Y")
    except ValueError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.scores, "rt") as f:
        all_rows = list(csv.DictReader(f))
    held = [q for q in all_rows if q["cohort"] == "held" and q["arm"] == "plain"]
    passes = [q for q in held if float(q["old_mean_tokens"]) > float(q["new_mean_tokens"])]
    eligible = sorted(
        (q for q in passes if q["step"] == "4" and q["generated"] == "other_listed"
         and q["native_generated"] == "original" and q["terminated"] == "1"
         and float(q["generated_mean_tokens"]) > float(q["old_mean_tokens"])),
        key=numeric_key,
    )
    first = eligible[0]
    direct, = [q for q in all_rows if q["cohort"] == "direct"
               and all(q[k] == first[k] for k in ("world", "fold", "edit", "arm", "step"))]
    outside = sorted((q for q in passes if q["step"] == "64" and q["generated"] == "outside"),
                     key=numeric_key)
    with (args.out / "all_unlisted.csv").open("w", newline="") as out:
        fields = ["world", "fold", "edit", "question", "prompt", "asked_relation", "original",
                  "edit_target", "generation", "terminated", "is_calendar_date"]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for q in outside:
            writer.writerow({k: (is_calendar_date(q["generation"]) if k == "is_calendar_date" else q[k])
                             for k in fields})
    summary = dict(
        step4_example_eligible=len(eligible), step4_held=first, step4_direct=direct,
        unlisted=len(outside), unlisted_terminated=sum(q["terminated"] == "1" for q in outside),
        unlisted_by_relation=dict(Counter(q["asked_relation"] for q in outside)),
        unlisted_date_questions_parsing_as_calendar_dates=sum(
            q["asked_relation"] == "birth_date" and is_calendar_date(q["generation"])
            for q in outside),
    )
    (args.out / "examples.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
