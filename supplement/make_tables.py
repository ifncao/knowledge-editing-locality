"""Reproduce the two main-text tables from the released edit scores."""
import argparse
import csv
import gzip
import json
import random
from collections import defaultdict
from statistics import quantiles
import zipfile
from pathlib import Path


def as_count(value):
    number = float(value)
    if not number.is_integer():
        raise ValueError(f"Expected a count, got {value}")
    return int(number)


def fraction(numerator, denominator):
    return f"{as_count(numerator):,}/{as_count(denominator):,}"


def table(header, rows, caption, label, columns):
    line_end = " " + "\\\\" + "\n"
    contents = [
        r"\begin{table*}[t]\centering\small" + "\n",
        r"\setlength{\tabcolsep}{5pt}" + "\n",
        r"\begin{tabular}{@{}" + columns + r"@{}}\toprule" + "\n",
        " & ".join(header) + line_end,
        r"\midrule" + "\n",
    ]
    for row in rows:
        contents.append(" & ".join(row) + line_end)
    contents.extend([
        r"\bottomrule\end{tabular}" + "\n",
        r"\caption{" + caption + r"}\label{" + label + "}\n",
        r"\end{table*}" + "\n",
    ])
    return "".join(contents)


def archive_csv(archive, name):
    with archive.open(name) as stream, gzip.open(stream, "rt") as csv_file:
        yield from csv.DictReader(csv_file)


def missed_losses_by_cluster(archive):
    groups = {}
    for sample in ("public_editor", "public_enriched"):
        by_edit = defaultdict(lambda: [0, 0])
        for row in archive_csv(archive, f"{sample}/results/questions.csv.gz"):
            if row["kind"] == "neighborhood":
                counts = by_edit[int(row["case_id"])]
                initially_correct = row["native_token"] == "original"
                counts[1] += initially_correct
                counts[0] += initially_correct and row["edited_token"] != "original" and float(row["edited_pair"]) > 0
        groups[sample] = [by_edit[key] for key in sorted(by_edit)]

    by_world = defaultdict(dict)
    for row in archive_csv(archive, "measurement/results/ranking_worlds.csv.gz"):
        if (row["neighborhood"], row["subset"], row["state"], row["rule"]) == ("held", "all", "plain_4", "pair"):
            by_world[row["acquisition"]][int(row["world"])] = (as_count(row["pass_newly_spoiled"]), int(row["native_correct"]))
    for arm, worlds in by_world.items():
        groups[arm] = [worlds[key] for key in sorted(worlds)]
    return groups


def clustered_percent(counts, numerator, denominator):
    if sum(n for n, _ in counts) != numerator or sum(d for _, d in counts) != denominator:
        raise ValueError("Cluster counts disagree with the published prompt totals")
    rng = random.Random(20261121)
    ratios = []
    for _ in range(10_000):
        draw = rng.choices(counts, k=len(counts))
        total = sum(d for _, d in draw)
        if total:
            ratios.append(100 * sum(n for n, _ in draw) / total)
    cuts = quantiles(ratios, n=1000, method="inclusive")
    return f"{100 * numerator / denominator:.1f} [{cuts[24]:.1f}, {cuts[974]:.1f}]"


def transitions(biographies, benchmark, selected, clusters):
    sets = [
        ("CounterFact, benchmark sample", "public_editor", benchmark["n"], benchmark["pre_original"],
         benchmark["lost"], benchmark["passed_lost"], benchmark["wrong_among_pass"]),
        ("CounterFact, screened for recall", "public_enriched", selected["n"], selected["native_correct"],
         selected["loss"], selected["loss_pass"], selected["miss_pass"]),
    ]
    for arm in ("ordinary", "paired"):
        q = biographies[arm, "plain_4", "pair"]
        sets.append((f"Biographies, {arm} acquisition", arm, q["n"], q["native_correct"],
                     q["newly_spoiled"], q["pass_newly_spoiled"], q["pass_wrong"]))
    rows = []
    for name, group, prompts, native, lost, passed_loss, missed in sets:
        risk = clustered_percent(clusters[group], as_count(passed_loss), as_count(native))
        rows.append([name, fraction(native, prompts), fraction(passed_loss, lost), fraction(passed_loss, missed), risk])
    return table(["Setting", r"\shortstack{Pre-edit\\matches}", r"\shortstack{Passed /\\new losses}",
                  r"\shortstack{New losses /\\passing misses}", r"\shortstack{Passed losses among pre-edit\\matches (\%, 95\% interval)}"],
                 rows, "The last three columns share a numerator, the number of pre-edit matches lost after editing that still pass the pairwise test. "
                 "CounterFact checks the recorded first token. The biographies require a complete answer after four target-only updates. "
                 "Intervals resample whole edits or biography worlds.", "tab:transitions", "lrrrr")


def rivals(biographies):
    rows = []
    for arm in ("ordinary", "paired"):
        for state, objective in (("plain_4", "Target only"), ("retention_4", "Target + KL")):
            def n(rule, field):
                return str(as_count(biographies[arm, state, rule][field]))
            random_caught = float(biographies[arm, state, "uniform5"]["caught_pair_wrong"])
            pair_lost = as_count(biographies[arm, state, "pair"]["pass_newly_spoiled"])
            top_five_missed = as_count(biographies[arm, state, "native5"]["pass_newly_spoiled"])
            rows.append([
                arm.title(), objective, n("pair", "pass_wrong"), n("native5", "caught_pair_wrong"),
                f"{random_caught:.1f}", n("all", "caught_pair_wrong"),
                fraction(pair_lost - top_five_missed, pair_lost), n("native5", "lost_correct"),
            ])
    return table(["Acquisition", "Objective", r"\shortstack{Passing\\misses}", "Top 5", "Random 5", "All",
                  r"\shortstack{Top 5 catches /\\new passing losses}", r"\shortstack{Correct\\rejected}"],
                 rows, "Rival lists after four biography updates, with 384 held questions per row. "
                 "Top 5, Random 5 (expectation), and All count passing misses detected by each list. "
                 "The last two columns show how often the pre-edit top five detect newly lost answers that passed "
                 "the pair and how many additional correct generations they reject.", "tab:operatingrivals", "llrrrrrr")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    with zipfile.ZipFile(args.evidence) as archive:
        with archive.open("measurement/results/manuscript_counts.csv.gz") as stream:
            with gzip.open(stream, "rt") as scores:
                biographies = {(row["acquisition"], row["state"], row["rule"]): row
                               for row in csv.DictReader(scores)
                               if row["neighborhood"] == "held" and row["subset"] == "all"}
        clusters = missed_losses_by_cluster(archive)
        benchmark = json.loads(archive.read("audit/public/counterfact_check.json"))["totals"]
        selected = json.loads(archive.read("audit/enriched/enriched_check.json"))["totals"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "transitions_table.tex").write_text(transitions(biographies, benchmark, selected, clusters))
    (args.output / "operating_rivals.tex").write_text(rivals(biographies))


if __name__ == "__main__":
    main()
