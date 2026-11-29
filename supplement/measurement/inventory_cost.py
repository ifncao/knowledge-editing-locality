"""Compute historical list-independent costs before any new edit or model-dependent ranking."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import statistics
import tarfile
from rival_counts import workload_by_rule


def summarize(plans, historical, out):
    rank_costs = defaultdict(Counter)
    coverage = Counter()
    unique_native_prompts = set()
    greedy_by = defaultdict(list)
    with gzip.open(historical, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["cohort"] != "held":
                continue
            w = int(r["world"])
            q = int(r["question"])
            i = int(r["edit"])
            c = plans[w]["cases"][i]
            assert c["id"] == i and int(r["fold"]) == c["fold"]
            greedy_by[r["arm"], int(r["step"])].append(len(r["generated_ids"].split()))
            if r["arm"] != "clean":
                continue
            job = c["collateral"][q - 2]
            unique_native_prompts.add((w, c["fold"], job["key"], tuple(job["prompt"])))
            assert job["relation"] == r["asked_relation"]
            full = [tuple(t["tokens"][:-1]) for t in plans[w]["lexica"][job["relation"]]]
            g = tuple(map(int, r["original_ids"].split()))[:-1]
            d = tuple(map(int, r["edit_target_ids"].split()))[:-1]
            assert g in full and g != d
            if d not in full:
                full.append(d)
            gi, di = full.index(g), full.index(d)
            others = tuple(j for j in range(len(full)) if j not in (gi, di))
            for rule, z in workload_by_rule(full, others, gi, di, len(job["prompt"])).items():
                if rule in ("native1", "native5"):
                    continue
                rank_costs[rule].update(z)
            coverage["questions"] += 1
            coverage["correction_in_canonical"] += r["target_in_asked_lexicon"] == "1"
            coverage["canonical_answers"] += len(plans[w]["lexica"][job["relation"]])
    coverage["distinct_native_prompts_with_fold_and_key"] = len(unique_native_prompts)
    assert coverage["questions"] == 384
    result = dict(
        same_preassigned_question_counts_both_acquisitions=dict(coverage),
        mean_counts_per_held_question={
            k: {a: v / coverage["questions"] for a, v in c.items()} for k, c in rank_costs.items()
        },
        historical_paired_mean_observed_greedy_tokens_including_eos={
            a + "_" + str(d): statistics.fmean(v) for (a, d), v in greedy_by.items()
        },
    )
    out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--runtime", type=Path, help="dose-runtime-v3.tar.gz")
    g.add_argument("--plans", type=Path, help="extracted dose/edits/plans directory")
    p.add_argument("--historical-rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.plans:
        plans = {w: json.loads((a.plans / f"world{w}.json").read_text()) for w in range(18101, 18109)}
    else:
        with tarfile.open(a.runtime, "r:gz") as t:
            plans = {
                w: json.load(t.extractfile(f"dose/edits/plans/world{w}.json"))
                for w in range(18101, 18109)
            }
    summarize(plans, a.historical_rows, a.out)
