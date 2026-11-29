"""Produce compact synthetic-edit results for the manuscript from the public world-count tables."""

import argparse
import csv
import gzip
from pathlib import Path
from collections import Counter, defaultdict
from edit_audit import WORLDS, ratio, formatted, store_table


def main(path):
    with gzip.open(path / "ranking_worlds.csv.gz", "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    base_names = ("world", "acquisition", "neighborhood", "state", "objective", "step", "subset", "rule")
    grid = defaultdict(dict)
    for r in rows:
        k = tuple(r[z] for z in ("acquisition", "neighborhood", "state", "subset", "rule"))
        grid[k][int(r["world"])] = Counter(
            {q: float(x) for q, x in r.items() if q not in base_names and x}
        )
    new = []
    deltas = []
    for a, hood, state, subset, rule in sorted(grid):
        if subset not in ("all", "common_native_correct") or state not in (
            "plain_4",
            "retention_4",
            "plain_64",
            "retention_64",
            "clean",
            "zero",
        ):
            continue
        byworld = grid[a, hood, state, subset, rule]
        c = sum(byworld.values(), Counter())
        ws = [byworld.get(w, Counter()) for w in WORLDS]
        row = dict(
            acquisition=a,
            neighborhood=hood,
            state=state,
            subset=subset,
            rule=rule,
            n=c["n"],
            native_correct=c["native_correct"],
            greedy_original=c["generated_original"],
            greedy_target=c["generated_edit_target"],
            greedy_third=c["generated_other_listed"] + c["generated_outside"],
            passed=c["pass"],
            pass_wrong=c["pass_wrong"],
            pass_third=c["pass_third"],
            pass_third_listed=c["pass_other_listed"],
            pass_outside=c["pass_outside"],
            pair_pass_third=c["pair_pass_third"],
            caught_pair_wrong=c["caught_pair_pass_wrong"],
            lost_correct=c["retained_correct_but_rejected_by_expansion"],
            newly_spoiled=c["newly_spoiled"],
            pass_newly_spoiled=c["pass_newly_spoiled"],
        )
        for nm, num, den in (
            ("wrong_pct_among_passes", "pass_wrong", "pass"),
            ("third_pct_all", "pass_third", "n"),
            ("caught_pct_of_pair_third", "caught_pair_pass_third", "pair_pass_third"),
            ("wrong_pass_pct_all", "pass_wrong", "n"),
            ("rejected_correct_pct_all", "retained_correct_but_rejected_by_expansion", "n"),
        ):
            mid, lo, hi, nw = formatted([ratio(z, num, den) for z in ws])
            row[nm] = mid
            row[nm + "_lo"] = lo
            row[nm + "_hi"] = hi
            row[nm + "_worlds"] = nw
        new.append(row)
        if rule != "native5":
            continue
        for reference in ("pair", "uniform5", "native1", "all"):
            for metric, num, den in (
                ("wrong_pass_all", "pass_wrong", "n"),
                ("retained_correct_pass_all", "pass_original", "n"),
                ("third_pass_all", "pass_third", "n"),
                ("caught_percent_pair_wrong", "caught_pair_pass_wrong", "pair_pass_wrong"),
            ):
                van = []
                for w, z in zip(WORLDS, ws, strict=True):
                    left = ratio(z, num, den)
                    right = ratio(grid[a, hood, state, subset, reference].get(w, Counter()), num, den)
                    van.append(left - right if left is not None and right is not None else None)
                mid, lo, hi, nw = formatted(van)
                deltas.append(
                    dict(
                        acquisition=a,
                        neighborhood=hood,
                        state=state,
                        subset=subset,
                        native5_minus=reference,
                        metric=metric,
                        mean=mid,
                        ci_low=lo,
                        ci_high=hi,
                        n_worlds=nw,
                    )
                )
    store_table(path / "manuscript_counts.csv.gz", new)
    store_table(path / "manuscript_contrasts.csv.gz", deltas)
    moderator = []
    for _, hood, st, subset, rule in sorted(
        k
        for k in grid
        if k[0] == "paired" and k[2] in ("plain_4", "retention_4", "plain_64", "retention_64")
    ):
        for control in ("clean", "zero"):
            for metric, field in (
                ("generated_original", "generated_original"),
                ("passed_wrong", "pass_wrong"),
                ("passed_third", "pass_third"),
            ):
                differences = []
                for w in WORLDS:
                    points = []
                    for reg, state in (
                        ("paired", st),
                        ("paired", control),
                        ("ordinary", st),
                        ("ordinary", control),
                    ):
                        c = grid.get((reg, hood, state, subset, rule), {}).get(w, Counter())
                        points.append(ratio(c, field, "n"))
                    differences.append(
                        points[0] - points[1] - points[2] + points[3] if None not in points else None
                    )
                mn, lo, hi, nw = formatted(differences)
                moderator.append(
                    dict(
                        neighborhood=hood,
                        state=st,
                        control=control,
                        subset=subset,
                        rule=rule,
                        metric=metric,
                        paired_minus_ordinary_difference_in_changes=mn,
                        ci_low=lo,
                        ci_high=hi,
                        n_worlds=nw,
                        world_contrasts=" ".join("NA" if t is None else f"{t:.5f}" for t in differences),
                    )
                )
    if moderator:
        store_table(path / "training_difference_in_changes.csv.gz", moderator)
    ec = defaultdict(dict)
    with gzip.open(path / "efficacy_worlds.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            k = tuple(r[z] for z in ("acquisition", "prompt", "state", "subset"))
            ec[k][int(r["world"])] = Counter(
                {
                    q: float(r[q])
                    for q in (
                        "n",
                        "native_correct",
                        "pair_correction",
                        "generated_original",
                        "generated_correction",
                        "generated_other_listed",
                        "generated_outside",
                    )
                }
            )
    es = []
    for (a, t, st, sub), ws in sorted(ec.items()):
        pooled = sum(ws.values(), Counter())
        for m in (
            "native_correct",
            "pair_correction",
            "generated_original",
            "generated_correction",
            "generated_other_listed",
            "generated_outside",
        ):
            mn, lo, hi, nw = formatted([ratio(ws.get(w, Counter()), m, "n") for w in WORLDS])
            es.append(
                dict(
                    acquisition=a,
                    prompt=t,
                    state=st,
                    subset=sub,
                    metric=m,
                    world_mean=mn,
                    ci_low=lo,
                    ci_high=hi,
                    n_worlds=nw,
                    pooled_numerator=pooled[m],
                    pooled_denominator=pooled["n"],
                )
            )
    store_table(path / "efficacy_summary.csv.gz", es)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    main(ap.parse_args().results)
