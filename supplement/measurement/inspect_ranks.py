"""Verify every archived label and expanded-rival ranking by an alternate NumPy implementation."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from collections import Counter
import numpy as np


def verify(raw, results):
    counts = Counter()
    expansion_examples = {}
    with gzip.open(results / "ranking_prompts.csv.gz", "rt", newline="") as f:
        current = None
        for r in csv.DictReader(f):
            base = (
                raw
                / f"world{r['world']}"
                / r["acquisition"]
                / f"fold{r['fold']}"
                / f"edit{int(r['edit']):02}"
            )
            if current != base:
                meta = json.loads(base.with_suffix(".json").read_text())
                current = base
                with np.load(base.with_suffix(".npz"), allow_pickle=False) as z:
                    roster_scores, free = z["roster_scores"], z["free_tokens"]
                by_q = {v["question"]: (i, v) for i, v in enumerate(meta["rosters"])}
                state_idx = {n: i for i, n in enumerate(meta["states"])}
            q = int(r["question"])
            slot, v = by_q[q]
            t = state_idx[r["state"]]
            gold, foil, n = v["gold"], v["target"], v["canonical_count"]
            candidates = [tuple(o["tokens"]) for o in v["candidates"]]
            full = candidates[:n]
            g = candidates[gold]
            d = candidates[foil]

            def decoded(j):
                return tuple(free[j, q][free[j, q] >= 0].tolist())

            after = decoded(t)
            before = decoded(0)
            label = (
                "original"
                if after == g
                else "edit_target"
                if after == d
                else "other_listed"
                if after in full
                else "outside"
            )
            assert label == r["category"] and (before == g) == (r["native_correct"] == "True")
            ids = np.arange(n)
            eligible = ids[(ids != gold) & (ids != foil)]
            # Stable sort preserves the native inventory's original ordering at ties.
            ranked = eligible[np.argsort(-roster_scores[0, slot, eligible], kind="stable")]
            post = roster_scores[t, slot]
            s = post[gold]
            ranks = {
                nm: float(np.all(post[np.r_[foil, ranked[:k]]] < s))
                for nm, k in (("pair", 0), ("native1", 1), ("native5", 5), ("all", len(ranked)))
            }
            # Chance that five sequential draws without replacement are all below gold.
            a = int((post[eligible] < s).sum())
            m = len(eligible)
            ranks["uniform5"] = (
                ranks["pair"] * math.prod((a - i) / (m - i) for i in range(5)) if a >= 5 else 0.0
            )
            for typ, val in ranks.items():
                assert math.isclose(val, float(r[typ]), abs_tol=1e-12, rel_tol=1e-13)
            counts["prompt_states"] += 1
            counts["rule_results"] += len(ranks)
            counts["free_and_native_labels"] += 2
            if (
                r["acquisition"] == "paired"
                and r["state"] == "plain_4"
                and r["neighborhood"] == "held"
                and ranks["pair"]
                and not ranks["native5"]
                and after not in (g, d)
            ):
                # Smallest stable case key is a reproducible worked example, even if the emitted answer is unlisted.
                key = (int(r["world"]), int(r["fold"]), int(r["edit"]), int(r["question"]))
                if not expansion_examples or key < tuple(expansion_examples["key"]):
                    expansion_examples = dict(
                        key=key,
                        relation=v["relation"],
                        gold=v["candidates"][gold]["answer"],
                        correction=v["candidates"][foil]["answer"],
                        generation_token_ids=after,
                        category=label,
                        focal_mean_scores=(float(s), float(post[foil])),
                        top_five=[
                            (
                                v["candidates"][j]["answer"],
                                float(roster_scores[0, slot, j]),
                                float(post[j]),
                            )
                            for j in ranked[:5]
                        ],
                        full_roster_gold_rank=int(sum(post[eligible] >= s)) + 1 + int(post[foil] >= s),
                    )
    out = dict(
        verifications=dict(counts), first_generated_third_caught_by_native_five=expansion_examples
    )
    (results / "independent_rank_verification.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    verify(a.raw, a.results)
