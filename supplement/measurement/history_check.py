"""Trace the expanded stopping analysis to all printed historical policy endpoints."""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path
from schedules import make_tables, profile_records, load_legacy, METRICS, write_json


def verify(archive):
    tables = make_tables(profile_records(load_legacy(archive=archive)))
    curves = {(r["objective"], r["criterion"], r["step"]): r for r in tables["full_curves.csv"]}
    choices = {(r["objective"], r["criterion"], r["held_world"]): r for r in tables["decisions.csv"]}
    index = {"pair_locality": "PPP", "exact_locality": "PPG"}
    with zipfile.ZipFile(archive) as z:
        old_curves = json.loads(z.read("evaluation/results/stopping.json"))["mean_tokens"]
        rows = list(
            csv.DictReader(io.StringIO(z.read("evaluation/results/stopping_worlds.csv").decode()))
        )
    max_abs = 0.0
    endpoints, folds, metrics = (
        0,
        0,
        {k: k.rsplit("_", 1)[1] + "_" + k.rsplit("_", 1)[0] for k in METRICS},
    )
    for key, track in old_curves.items():
        objective, loc = key.split("_", 1)
        code = index[loc]
        assert choices[objective, code, "all-fit"]["step"] == track["full_sample_step"]
        for prior in track["grid"]:
            ours = curves[objective, code, prior["step"]]
            for a, b in {**metrics, "harmonic": "harmonic"}.items():
                max_abs = max(max_abs, abs(prior[b] - ours[a]))
                endpoints += 1
    for prior in rows:
        if prior["rule"] != "mean_tokens":
            continue
        ours = choices[prior["arm"], index[prior["locality"]], int(prior["holdout_world"])]
        assert ours["step"] == int(prior["selected_step"])
        for k, old_k in metrics.items():
            max_abs = max(max_abs, abs(ours["test_" + k] - float(prior[old_k])))
            endpoints += 1
        folds += 1
    assert folds == 32 and endpoints == 332 and max_abs < 1e-12
    return dict(
        held_world_decisions_checked=folds,
        full_sample_choices_checked=4,
        individual_published_endpoint_values_checked=endpoints,
        maximum_absolute_error_points=max_abs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous-evidence", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    write_json(a.out, verify(a.previous_evidence))
