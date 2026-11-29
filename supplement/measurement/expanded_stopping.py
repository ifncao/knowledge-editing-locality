"""Exploratory dose selection using each size of actual-edit rival inventory for locality."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import gzip
from pathlib import Path
from schedules import COARSE, DENSE, WORLDS, write_table, harmonic, mean


def fit(root):
    corpora = {}
    with (root / "stopping/profiles.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            k = (r["acquisition"], r["objective"], int(r["step"]), int(r["world"]))
            corpora[k] = r
    with (root / "stopping/decisions.csv").open(newline="") as f:
        registered = {
            (r["acquisition"], r["objective"], r["grid"], r["held_world"], r["criterion"]): int(
                r["step"]
            )
            for r in csv.DictReader(f)
            if r["criterion"] in ("GGG", "GGP")
        }
    ranks = {}
    with gzip.open(root / "ranking_worlds.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["neighborhood"] != "held" or r["subset"] != "all" or r["state"] == "zero":
                continue
            dose = int(r["step"])
            objs = ("plain", "retention") if dose == 0 else (r["objective"],)
            assert int(r["n"]) == 48
            for obj in objs:
                ranks[r["acquisition"], obj, dose, int(r["world"]), r["rule"]] = Fraction(r["pass"])
    rules = ("exact", "pair", "native1", "native5", "uniform5", "all")
    out = []
    policies = []
    for acq, obj in sorted({k[:2] for k in corpora}):
        for grid, doses in (("dense", DENSE), ("coarse", COARSE)):
            for rule in rules:
                chosen = []
                full_choice = None
                discordant_pair = 0
                traces = defaultdict(list)
                for held in (None, *WORLDS):
                    use = [w for w in WORLDS if held != w]
                    s = []
                    for dose in doses:
                        c = [corpora[acq, obj, dose, w] for w in use]
                        direct = Fraction(100 * sum(int(v["direct_exact"]) for v in c), len(c) * 24)
                        para = Fraction(100 * sum(int(v["paraphrase_exact"]) for v in c), len(c) * 24)
                        nloc = (
                            sum(int(v["locality_exact"]) for v in c)
                            if rule == "exact"
                            else sum(ranks[acq, obj, dose, w, rule] for w in use)
                        )
                        loc = Fraction(100 * nloc, len(c) * 48)
                        h = (
                            3 / sum(1 / t for t in (direct, para, loc))
                            if min(direct, para, loc) > 0
                            else Fraction(0)
                        )
                        s.append((h, dose))
                    (best_score, best), (runner_score, runner_dose) = sorted(
                        s, key=lambda e: (-e[0], e[1])
                    )[:2]
                    base = dict(
                        acquisition=acq,
                        objective=obj,
                        grid=grid,
                        locality_rule=rule,
                        held_world=held or "all-fit",
                        dose=best,
                        train_harmonic=float(best_score),
                        train_runner_up=runner_dose,
                        train_selection_margin=float(best_score - runner_score),
                    )
                    if rule == "exact":
                        assert best == registered[acq, obj, grid, str(held or "all-fit"), "GGG"]
                    if rule == "pair" and held:
                        discordant_pair += best != registered[acq, obj, grid, str(held), "GGP"]
                    if not held:
                        full_choice = best
                    if held:
                        chosen.append(best)
                        c = corpora[acq, obj, best, held]
                        for key, den in (
                            ("direct_exact", 24),
                            ("paraphrase_exact", 24),
                            ("locality_exact", 48),
                            ("locality_pair", 48),
                        ):
                            v = 100 * int(c[key]) / den
                            traces[key].append(v)
                            base["test_" + key] = v
                        val = (
                            float(100 * ranks[acq, obj, best, held, rule] / 48)
                            if rule != "exact"
                            else base["test_locality_exact"]
                        )
                        traces["locality_policy_score"].append(val)
                        base["test_locality_policy_score"] = val
                    out.append(base)
                av = {m: mean(v) for m, v in traces.items()}
                policies.append(
                    dict(
                        acquisition=acq,
                        objective=obj,
                        grid=grid,
                        rule=rule,
                        all_eight_fit_step=full_choice,
                        folds_different_from_historical_pair_geometry=discordant_pair
                        if rule == "pair"
                        else "",
                        held_steps=" ".join(map(str, chosen)),
                        held_histogram=" ".join(f"{k}x{chosen.count(k)}" for k in sorted(set(chosen))),
                        **av,
                        all_generated_test_harmonic=harmonic(
                            [av[k] for k in ("direct_exact", "paraphrase_exact", "locality_exact")]
                        ),
                    )
                )
    fields = list(dict.fromkeys(k for r in out for k in r))
    write_table(
        root / "exploratory_rival_policy_decisions.csv", [{k: r.get(k, "") for k in fields} for r in out]
    )
    write_table(root / "exploratory_rival_policies.csv", policies)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    fit(p.parse_args().results)
