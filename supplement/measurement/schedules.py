"""Fit stopping policies while crossing how every efficacy and locality component is measured."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
import itertools
import json
import math
from pathlib import Path
import statistics
import zipfile


WORLDS = tuple(range(18101, 18109))
OBJECTIVES = ("plain", "retention")
TASKS = ("direct", "paraphrase", "locality")
MODES = ("pair", "exact")
METRICS = tuple(task + "_" + mode for task in TASKS for mode in MODES)
COARSE = (0, 1, 4, 16, 64)
DENSE = (0, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64)
T7 = 2.3646242515927844


def write_table(path, rows):
    if not rows:
        raise ValueError(f"Empty {path.name}")
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def mean(values):
    return statistics.fmean(values)


def paired_summary(values):
    if len(values) != len(WORLDS):
        raise ValueError("A fixed-dose interval requires one value from every world")
    mid = mean(values)
    h = T7 * statistics.stdev(values) / math.sqrt(len(values))
    return [mid, mid - h, mid + h]


def from_legacy_rows(rows):
    counts = defaultdict(Counter)
    seen = set()
    for row in rows:
        task = {"direct": "direct", "paraphrase": "paraphrase", "held": "locality"}.get(row["cohort"])
        if task is None:
            continue
        world, step, arm = int(row["world"]), int(row["step"]), row["arm"]
        if world not in WORLDS or step not in COARSE:
            raise ValueError("Invalid historical world or dose")
        if arm not in (("clean",) if step == 0 else OBJECTIVES):
            raise ValueError("Invalid initial or edited state")
        identifier = (world, step, arm, int(row["fold"]), int(row["edit"]), int(row["question"]))
        if identifier in seen:
            raise ValueError("Duplicate edit question")
        seen.add(identifier)
        old, new = float(row["old_mean_tokens"]), float(row["new_mean_tokens"])
        if not math.isfinite(old) or not math.isfinite(new):
            raise ValueError("Nonfinite candidate score")
        if task == "locality":
            pair, gen = old > new, row["generated"] == "original"
        else:
            pair, gen = new > old, row["generated"] == "edit_target"
        for objective in OBJECTIVES if step == 0 else (arm,):
            cell = counts["paired", objective, world, step]
            cell[task + "_n"] += 1
            cell[task + "_pair"] += int(pair)
            cell[task + "_exact"] += int(gen)
    return dict(counts)


def profile_records(counts):
    expected = {"direct_n": 24, "paraphrase_n": 24, "locality_n": 48}
    out = []
    for (acquisition, objective, world, step), cell in sorted(counts.items()):
        if not all(cell[k] == n for k, n in expected.items()):
            raise ValueError(
                f"Incomplete case count at {acquisition} {objective} {world} {step}: {cell}"
            )
        record = dict(acquisition=acquisition, objective=objective, world=world, step=step)
        record.update(expected)
        for k in METRICS:
            n = cell[k]
            if not 0 <= n <= cell[k.split("_")[0] + "_n"]:
                raise ValueError("An endpoint count is invalid")
            record[k] = n
        out.append(record)
    return out


def identify_grids(doses):
    if set(doses) == set(COARSE):
        return {"coarse": COARSE}
    if set(doses) == set(DENSE):
        return {"coarse": COARSE, "dense": DENSE}
    raise ValueError(f"Unexpected checkpoint grid {sorted(doses)}")


def outcome_code(modes):
    return "".join("P" if mode == "pair" else "G" for mode in modes)


def harmonic(values):
    if any(x == 0 for x in values):
        return 0.0
    return 3.0 / math.fsum(1.0 / x for x in values)


def make_tables(records):
    rates = {}
    integer_profiles = {}
    doses = set()
    for r in records:
        acquisition, objective, world, step = (
            r["acquisition"],
            r["objective"],
            int(r["world"]),
            int(r["step"]),
        )
        key = (acquisition, objective, world, step)
        if key in rates:
            raise ValueError("Duplicated world profile")
        integer_profiles[key] = r
        rates[key] = {k: 100.0 * int(r[k]) / int(r[k.split("_")[0] + "_n"]) for k in METRICS}
        doses.add(step)
    grids = identify_grids(doses)
    cohorts = sorted({(k[0], k[1]) for k in rates})
    full_curves, decisions, policy_summary, changes = [], [], [], []
    folds = [(None, WORLDS)] + [(held, tuple(w for w in WORLDS if w != held)) for held in WORLDS]
    for acquisition, objective in cohorts:
        if sum(k[:2] == (acquisition, objective) for k in rates) != len(WORLDS) * len(doses):
            raise ValueError("Missing world or checkpoint for one acquisition and objective")
        for grid, levels in grids.items():
            opts = {}
            for modes in itertools.product(MODES, repeat=3):
                code = outcome_code(modes)
                metrics = tuple(task + "_" + m for task, m in zip(TASKS, modes, strict=True))
                shared = dict(acquisition=acquisition, objective=objective, grid=grid, criterion=code)
                for held, train in folds:
                    evaluated = []
                    for step in levels:
                        block = [integer_profiles[acquisition, objective, w, step] for w in train]
                        # Each world has the same denominators. Fractions resolve actual ties
                        # in the harmonic criterion exactly, even across different outcomes.
                        exact = {
                            k: Fraction(
                                100 * sum(int(z[k]) for z in block),
                                sum(int(z[k.split("_")[0] + "_n"]) for z in block),
                            )
                            for k in METRICS
                        }
                        comp = {k: float(x) for k, x in exact.items()}
                        if any(exact[k] == 0 for k in metrics):
                            h = Fraction(0, 1)
                        else:
                            h = 3 / sum(1 / exact[k] for k in metrics)
                        evaluated.append((step, h))
                        if held is None:
                            full_curves.append({**shared, "step": step, "harmonic": float(h), **comp})
                    best, second = sorted(evaluated, key=lambda q: (-q[1], q[0]))[:2]
                    opts[code, held] = best[0]
                    comp = rates[acquisition, objective, held, best[0]] if held is not None else {}
                    decisions.append(
                        {
                            **shared,
                            "held_world": "all-fit" if held is None else held,
                            "step": best[0],
                            "train_harmonic": float(best[1]),
                            "runner_step": second[0],
                            "train_margin": float(best[1] - second[1]),
                            "ties_at_best": sum(s == best[1] for _, s in evaluated),
                            "test_harmonic": harmonic([comp[m] for m in metrics]) if comp else "",
                            **{"test_" + k: comp.get(k, "") for k in METRICS},
                        }
                    )
                choice = [opts[code, w] for w in WORLDS]
                evaluated = {
                    k: mean(rates[acquisition, objective, w, opts[code, w]][k] for w in WORLDS)
                    for k in METRICS
                }
                policy_summary.append(
                    {
                        **shared,
                        "all_eight_fit_step": opts[code, None],
                        "held_out_steps": " ".join(map(str, choice)),
                        "held_out_histogram": " ".join(
                            f"{s}x{choice.count(s)}" for s in sorted(set(choice))
                        ),
                        **evaluated,
                        "harmonic_of_heldout_means": harmonic([evaluated[m] for m in metrics]),
                    }
                )
            for p in itertools.product(MODES, repeat=2):
                group = outcome_code(p)
                a, b = group + "P", group + "G"
                achoice = [opts[a, w] for w in WORLDS]
                bchoice = [opts[b, w] for w in WORLDS]
                d = {
                    k: mean(
                        rates[acquisition, objective, w, y][k] - rates[acquisition, objective, w, x][k]
                        for w, x, y in zip(WORLDS, achoice, bchoice, strict=True)
                    )
                    for k in METRICS
                }
                comparable_h = {}
                for audit_mode in MODES:
                    audit_metrics = [t + "_" + audit_mode for t in TASKS]
                    for label, schedule in (
                        ("pair_locality_policy", achoice),
                        ("generated_locality_policy", bchoice),
                    ):
                        audited = [
                            mean(
                                rates[acquisition, objective, w, dose][m]
                                for w, dose in zip(WORLDS, schedule, strict=True)
                            )
                            for m in audit_metrics
                        ]
                        comparable_h[label + "_" + audit_mode + "_audited_harmonic"] = harmonic(audited)
                changes.append(
                    dict(
                        acquisition=acquisition,
                        objective=objective,
                        grid=grid,
                        efficacy=group,
                        pair_locality_steps=" ".join(map(str, achoice)),
                        generated_locality_steps=" ".join(map(str, bchoice)),
                        different_splits=sum(x != y for x, y in zip(achoice, bchoice, strict=True)),
                        mean_change_dose=mean(y - x for x, y in zip(achoice, bchoice, strict=True)),
                        **d,
                        **comparable_h,
                    )
                )
    fixed = []
    for acquisition, objective in cohorts:
        for lo, hi in itertools.combinations(sorted(doses), 2):
            for k in METRICS:
                delta = [
                    rates[acquisition, objective, w, hi][k] - rates[acquisition, objective, w, lo][k]
                    for w in WORLDS
                ]
                mid, a, b = paired_summary(delta)
                fixed.append(
                    dict(
                        acquisition=acquisition,
                        objective=objective,
                        metric=k,
                        step=hi,
                        reference_step=lo,
                        mean_points=mid,
                        ci_low=a,
                        ci_high=b,
                        n_worlds=len(delta),
                    )
                )
    return {
        "profiles.csv": records,
        "full_curves.csv": full_curves,
        "decisions.csv": decisions,
        "policies.csv": policy_summary,
        "locality_choice_change.csv": changes,
        "fixed_dose_differences.csv": fixed,
    }


def load_counts(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for r in rows:
        key = (r["acquisition"], r["objective"], int(r["world"]), int(r["step"]))
        if key in result:
            raise ValueError(f"Repeated world state {key}")
        result[key] = {k: int(r[k]) for k in METRICS + tuple(t + "_n" for t in TASKS)}
    return result


def load_legacy(archive=None, path=None):
    if archive is None:
        with gzip.open(path, "rt", newline="") as f:
            return from_legacy_rows(csv.DictReader(f))
    with zipfile.ZipFile(archive) as store:
        with store.open("evaluation/results/question_scores.csv.gz") as f:
            with gzip.open(f, "rt", newline="") as source:
                return from_legacy_rows(csv.DictReader(source))


def run(counts, out):
    tables = make_tables(profile_records(counts))
    out.mkdir(exist_ok=True, parents=True)
    for name, records in tables.items():
        write_table(out / name, records)
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--previous-evidence", type=Path, help="Previous two-answer-tests-evidence.zip.")
    source.add_argument("--legacy-rows", type=Path, help="Previous compressed edit question table.")
    source.add_argument(
        "--profiles", type=Path, help="Dense experiment per-world integer endpoint counts."
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    counts = load_counts(a.profiles) if a.profiles else load_legacy(a.previous_evidence, a.legacy_rows)
    run(counts, a.out)
