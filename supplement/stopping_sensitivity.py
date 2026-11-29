"""Refit held-world stopping rules from archived counts, varying the weight on locality."""
import argparse
import csv
import io
import zipfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


WEIGHTS = (Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4))
GRIDS = {"coarse": (0, 1, 4, 16, 64), "dense": (0, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64)}
BASE = "measurement/results/stopping/"


def archive_rows(archive, table):
    return list(csv.DictReader(io.StringIO(archive.read(BASE + table).decode())))


def held_world_rates(rows, held_world):
    by_step = defaultdict(list)
    for row in rows:
        if row["world"] != held_world:
            by_step[int(row["step"])].append(row)

    rates = {}
    for step, train in by_step.items():
        rates[step] = {
            metric: Fraction(sum(int(r[metric]) for r in train), sum(int(r[denominator]) for r in train))
            for metric, denominator in (("direct_exact", "direct_n"), ("paraphrase_exact", "paraphrase_n"),
                                        ("locality_pair", "locality_n"), ("locality_exact", "locality_n"))
        }
    return rates


def harmonic(rates, locality, weight):
    direct, paraphrase, local = rates["direct_exact"], rates["paraphrase_exact"], rates[locality]
    if not (direct and paraphrase and local):
        return Fraction(0)
    return (2 + weight) / (1 / direct + 1 / paraphrase + weight / local)


def evaluate(archive):
    groups = defaultdict(list)
    for row in archive_rows(archive, "profiles.csv"):
        groups[row["acquisition"], row["objective"]].append(row)

    archived_choices = {(r["acquisition"], r["objective"], r["held_world"], r["grid"], r["criterion"]): int(r["step"])
                        for r in archive_rows(archive, "decisions.csv") if r["held_world"] != "all-fit"}
    results = []
    for (acquisition, objective), rows in groups.items():
        for held in sorted({r["world"] for r in rows}):
            rates = held_world_rates(rows, held)
            for grid, steps in GRIDS.items():
                for weight in WEIGHTS if grid == "dense" else (Fraction(1),):
                    pair = max(steps, key=lambda s: harmonic(rates[s], "locality_pair", weight))
                    generated = max(steps, key=lambda s: harmonic(rates[s], "locality_exact", weight))
                    if weight == 1:
                        key = acquisition, objective, held, grid
                        if (pair, generated) != (archived_choices[key + ("GGP",)], archived_choices[key + ("GGG",)]):
                            raise ValueError(f"Disagreement with the original stop choices for {key}")
                    results.append(dict(acquisition=acquisition, objective=objective, held_world=held,
                                        grid=grid, locality_weight=str(weight), pair_step=pair, generated_step=generated))
    return results


def report(rows):
    counts = []
    for weight in (WEIGHTS[0], WEIGHTS[1], WEIGHTS[3], WEIGHTS[4]):
        choices = [r for r in rows if r["grid"] == "dense" and r["locality_weight"] == str(weight)]
        if len(choices) != 32 or any(r["pair_step"] < r["generated_step"] for r in choices):
            raise ValueError("The expected sample or direction changed. Inspect the individual decisions.")
        counts.append(sum(r["pair_step"] > r["generated_step"] for r in choices))
    return ("In an exploratory check on the eleven-step grid, we gave locality one-quarter, one-half, "
            "twice or four times the weight of each efficacy measure. The pair chose a later step in "
            f"{counts[0]}, {counts[1]}, {counts[2]} and {counts[3]} of 32 comparisons, respectively. "
            "All remaining choices tied.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    with zipfile.ZipFile(args.evidence) as archive:
        results = evaluate(archive)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "stopping_weights.tex").write_text(report(results))
    with (args.output / "stopping_weights.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
