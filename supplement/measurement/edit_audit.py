"""Independently recompute actual-edit neighborhood evaluation and stopping endpoints from raw bridge files."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import statistics
import zipfile

import numpy as np
from rival_counts import RULES, decisions, ranked_paths, workload_by_rule
from schedules import COARSE, DENSE, OBJECTIVES, WORLDS, paired_summary, write_json, run as fit_schedules

EOS = 50279
STATES = ("clean", "zero", *(f"{a}_{d}" for a in OBJECTIVES for d in DENSE[1:]))
NEIGHBOR_STATES = {"clean", "zero", *(f"{a}_{d}" for a in OBJECTIVES for d in (4, 64))}
CATEGORIES = ("original", "edit_target", "other_listed", "outside")


def plain_tokens(arr):
    arr = np.asarray(arr)
    count = int((arr >= 0).sum())
    assert np.all(arr[:count] >= 0) and np.all(arr[count:] == -1)
    return tuple(map(int, arr[:count]))


def case_key(p):
    return (int(p.parents[2].name[5:]), p.parents[1].name, int(p.parent.name[4:]), int(p.stem[4:]))


def state_key(st):
    if st in ("zero", "clean"):
        return "baseline", -1 if st == "zero" else 0
    arm, step = st.split("_")
    return arm, int(step)


def store_table(path, rows):
    """Deterministic gzip with a stable column union, for sparse denominators and costs."""
    if not rows:
        raise ValueError(f"Empty {path.name}")
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def historical_rows(source):
    def records(f):
        return {
            (
                int(r["world"]),
                int(r["fold"]),
                int(r["edit"]),
                int(r["question"]),
                r["arm"] if r["arm"] == "clean" else f"{r['arm']}_{r['step']}",
            ): r
            for r in csv.DictReader(f)
        }

    if source.suffix == ".gz":
        with gzip.open(source, "rt", newline="") as f:
            return records(f)
    with zipfile.ZipFile(source) as z:
        with z.open("evaluation/results/question_scores.csv.gz") as archived:
            with gzip.open(archived, "rt", newline="") as f:
                return records(f)


def verify_archive(raw, paths, complete):
    reports = {}
    if not complete:
        return reports
    for w in WORLDS:
        for a in ("ordinary", "paired"):
            endpoint = raw / f"world{w}" / a
            top = json.loads((endpoint / "complete.json").read_text())
            assert top["world"] == w and top["acquisition"] == a and tuple(top["states"]) == STATES
            assert top["folds"] == [
                hashlib.sha256((endpoint / f"fold{h}" / "complete.json").read_bytes()).hexdigest()
                for h in (0, 1)
            ]
            assert sorted(int(p.stem[4:]) for p in endpoint.glob("fold*/edit*.json")) == list(range(24))
            for fold in (0, 1):
                loc = endpoint / f"fold{fold}"
                j = json.loads((loc / "complete.json").read_text())
                archived = j["files"]
                assert j["world"] == w and j["fold"] == fold and j["acquisition"] == a
                assert (
                    j["native_replay_exact"] and j["non_table_exact"] and j["final_restored"] == j["end"]
                )
                assert len(archived) == 24
                for key, v in archived.items():
                    assert hashlib.sha256((loc / key).read_bytes()).hexdigest() == v
                reports[f"{w}/{a}/{fold}"] = {
                    k: j[k]
                    for k in (
                        "checkpoint",
                        "start",
                        "end",
                        "final_restored",
                        "native_replay_exact",
                        "non_table_exact",
                    )
                }
    assert len(paths) == len(WORLDS) * 2 * 24
    return reports


def native_grid(paths):
    statuses = {}
    identities = {}
    for path in paths:
        w, a, h, e = case_key(path)
        meta = json.loads(path.read_text())
        assert (w, a, h, e) == tuple(meta[k] for k in ("world", "acquisition", "fold", "edit"))
        assert tuple(meta["states"]) == STATES and meta["all_tables_restored"]
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as p:
            fs = p["free_tokens"][0]
        for i, j in enumerate(meta["jobs"]):
            key = w, h, e, i
            signature = (
                j["relation"],
                j["fact"],
                tuple(j["prompt"]),
                tuple(j["gold_tokens"]),
                tuple(j["target_tokens"]),
                j["protected"],
            )
            assert i == j["question"] and (key not in identities or identities[key] == signature)
            identities[key] = signature
            statuses[w, a, h, e, i] = plain_tokens(fs[i]) == tuple(j["gold_tokens"])
    return statuses


def collect(raw, previous, partial):
    paths = sorted(raw.glob("world*/*/fold*/edit*.json"))
    if not paths:
        raise ValueError("No raw edit episodes found")
    integrity = verify_archive(raw, paths, not partial)
    native = native_grid(paths)
    hist = historical_rows(previous)
    profiles = defaultdict(Counter)
    checks = defaultdict(Counter)
    rank_rows = []
    work = defaultdict(Counter)
    panel_work = defaultdict(Counter)
    efficacy = defaultdict(Counter)
    for path in paths:
        w, a, h, e = case_key(path)
        meta = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
            ids, scores, free, rs = (f[k] for k in ("ids", "scores", "free_tokens", "roster_scores"))
        assert hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest() == meta["data_sha256"]
        assert scores.shape == (len(STATES), *ids.shape) and free.shape == (len(STATES), 8, 24)
        assert rs.shape[:2] == (len(STATES), 4) and rs.dtype == np.float64
        for si, st in enumerate(STATES):
            lengths = (free[si] >= 0).sum(axis=1)
            assert (lengths > 0).all() and lengths.shape == (8,)
            c = panel_work[w, a, st]
            c["edit_episodes"] += 1
            c["all_eight_prompts"] += 8
            c["focal_teacher_backbone_forwards"] += 1
            c["focal_teacher_padded_input_tokens"] += 16 * 64
            c["focal_teacher_requested_scores_including_terminator"] += int((ids >= 0).sum())
            c["focal_teacher_requested_scores_excluding_terminator"] += int((ids >= 0).sum()) - 16
            c["greedy_backbone_forwards"] += int(lengths.max())
            c["greedy_padded_input_tokens"] += int(lengths.max()) * 8 * 64
            c["greedy_observed_output_tokens_including_terminator"] += int(lengths.sum())
            # Full generation verification is an additional one-time 8x64 forward for all generated paths.
            c["teacher_retrace_backbone_forwards"] += 1
            c["teacher_retrace_padded_input_tokens"] += 8 * 64
        held = {j["question"] for j in meta["jobs"] if j["kind"] == "same_person" and not j["protected"]}
        assert len(held) == 2 and [s["question"] for s in meta["rosters"]] == [*sorted(held), 2, 3]
        inventories = {s["question"]: (slot, s) for slot, s in enumerate(meta["rosters"])}
        edit_roster = {
            tuple(c["tokens"])
            for c in meta["rosters"][2]["candidates"][: meta["rosters"][2]["canonical_count"]]
        }
        assert (
            meta["rosters"][2]["relation"] == meta["jobs"][0]["relation"] == meta["jobs"][1]["relation"]
        )
        for i, job in enumerate(meta["jobs"]):
            gold, correction = (plain_tokens(v) for v in ids[i])
            assert gold == tuple(job["gold_tokens"]) and correction == tuple(job["target_tokens"])
            assert gold != correction and all(
                z[-1] == EOS and EOS not in z[:-1] and len(z) >= 2 for z in (gold, correction)
            )
            task = "direct" if i == 0 else "paraphrase" if i == 1 else "locality" if i in held else None
            oldok = native[w, a, h, e, i]
            common = oldok and native.get((w, "ordinary" if a == "paired" else "paired", h, e, i), False)
            is_roster = i in inventories
            if is_roster:
                slot, s = inventories[i]
                g, d, n = s["gold"], s["target"], s["canonical_count"]
                paths_t, ranked = ranked_paths(s, rs[0, slot])
                canonical = {tuple(x["tokens"]) for x in s["candidates"][:n]}
                assert (
                    len(canonical) == n
                    and tuple(s["candidates"][g]["tokens"]) == gold
                    and tuple(s["candidates"][d]["tokens"]) == correction
                )
                assert (correction in canonical) == (d < n)
                group = "held" if i in held else job["kind"]
                native_rank = {
                    tuple(s["candidates"][ci]["tokens"]): (k + 1, ci) for k, ci in enumerate(ranked)
                }
                costs = workload_by_rule(paths_t, ranked, g, d, len(job["prompt"]))
                for ours, theirs in (
                    ("answer_token_slots", "all_candidate_tokens"),
                    ("prefix_positions", "prefixes"),
                    ("teacher_sequences", "rep_sequences"),
                    ("prefix_token_edges", "teacher_forced_unique_edges"),
                    ("physical_padded_input_tokens", "physical_input_tokens"),
                    ("backbone_batches_of_32", "backbone_forwards"),
                ):
                    assert costs["all"][ours] == s["compute"][theirs]
                wanted = range(len(s["candidates"]))
            for si, st in enumerate(STATES):
                obj, step = state_key(st)
                output = plain_tokens(free[si, i])
                assert output and EOS not in output[:-1] and (output[-1] == EOS or len(output) == 24)
                component = []
                for side, t in enumerate((gold, correction)):
                    v = scores[si, i, side]
                    assert np.isfinite(v[: len(t)]).all() and np.isnan(v[len(t) :]).all()
                    component.append(v[: len(t) - 1].mean(dtype=np.float64))
                old, new = component
                if i in (0, 1):
                    assert gold in edit_roster and correction in edit_roster
                    actual = (
                        "original"
                        if output == gold
                        else "correction"
                        if output == correction
                        else "other_listed"
                        if output in edit_roster
                        else "outside"
                    )
                    for subset, include in (
                        ("all", True),
                        ("own_native_correct", oldok),
                        ("common_native_correct", common),
                    ):
                        if not include:
                            continue
                        cc = efficacy[w, a, task, st, subset]
                        cc["n"] += 1
                        cc["native_correct"] += oldok
                        cc["pair_correction"] += new > old
                        cc["generated_" + actual] += 1
                if a == "paired" and st != "zero" and step in COARSE:
                    rv = hist[w, h, e, i, st]
                    ch = checks["historical", w, a, job["kind"], st]
                    assert (
                        tuple(map(int, rv["original_ids"].split())) == gold
                        and tuple(map(int, rv["edit_target_ids"].split())) == correction
                    )
                    reference = tuple(map(int, rv["generated_ids"].split()))
                    ch["questions"] += 1
                    ch["different_generated_path"] += int(output != reference)
                    ch["different_focal_generation_class"] += int(
                        (output == gold, output == correction)
                        != (reference == gold, reference == correction)
                    )
                    diff = max(
                        abs(old - float(rv["old_mean_tokens"])), abs(new - float(rv["new_mean_tokens"]))
                    )
                    ch["different_candidate_score"] += int(diff != 0.0)
                    ch["maximum_absolute_score_difference"] = max(
                        ch["maximum_absolute_score_difference"], diff
                    )
                    ch["different_pair_rank"] += int(
                        (old > new) != (float(rv["old_mean_tokens"]) > float(rv["new_mean_tokens"]))
                    )
                if task and st != "zero":
                    for target_obj in OBJECTIVES if st == "clean" else (obj,):
                        c = profiles[a, target_obj, w, step]
                        c[task + "_n"] += 1
                        c[task + "_pair"] += int(old > new if task == "locality" else new > old)
                        c[task + "_exact"] += int(output == (gold if task == "locality" else correction))
                if not is_roster:
                    continue
                v = rs[si, slot]
                if i not in held and st not in NEIGHBOR_STATES:
                    assert np.isnan(v).all()
                    continue
                assert np.isfinite(v[: len(wanted)]).all() and np.isnan(v[len(wanted) :]).all()
                category = (
                    "original"
                    if output == gold
                    else "edit_target"
                    if output == correction
                    else "other_listed"
                    if output in canonical
                    else "outside"
                )
                dp, margin = decisions(v, g, d, ranked)
                row = dict(
                    world=w,
                    acquisition=a,
                    fold=h,
                    edit=e,
                    question=i,
                    neighborhood=group,
                    state=st,
                    objective=obj,
                    step=step,
                    native_correct=oldok,
                    common_correct=common,
                    category=category,
                )
                rk, ci = native_rank.get(output, (None, None))
                row["eligible_rivals"] = len(ranked)
                row["emitted_third_native_rival_rank"] = rk
                row["emitted_listed_third_minus_gold_score"] = (
                    float(v[ci] - v[g]) if ci is not None else None
                )
                for rule in RULES:
                    row[rule] = dp[rule]
                for rule in margin:
                    row["margin_" + rule] = margin[rule]
                rank_rows.append(row)
                ch = checks["geometry", w, a, group, st]
                ch["questions"] += 1
                ch["different_pair_rank"] += int((old > new) != (v[g] > v[d]))
                ch["maximum_absolute_score_difference"] = max(
                    ch["maximum_absolute_score_difference"], abs(old - v[g]), abs(new - v[d])
                )
                ch["max_roster_margin_if_pair_winner_changed"] = max(
                    ch["max_roster_margin_if_pair_winner_changed"],
                    abs(v[g] - v[d]) if (old > new) != (v[g] > v[d]) else 0,
                )
                if group == "held":
                    for rule, z in costs.items():
                        if rule == "cold_rank_selection" and st != "clean":
                            continue
                        c = work[w, a, group, st, rule]
                        c["questions"] += 1
                        c.update(z)
                        c["observed_generated_tokens_including_eos"] += len(output)
                        c["observed_generation_terminations"] += int(output[-1] == EOS)
    return paths, profiles, checks, rank_rows, work, panel_work, efficacy, integrity


def breakdown(rows):
    counts = defaultdict(Counter)
    for question in rows:
        gold = question["category"] == "original"
        third = question["category"] in ("other_listed", "outside")
        for subset, member in (
            ("all", True),
            ("own_native_correct", question["native_correct"]),
            ("common_native_correct", question["common_correct"]),
        ):
            if not member:
                continue
            for rule in RULES:
                st = question["state"]
                key = (
                    question["world"],
                    question["acquisition"],
                    question["neighborhood"],
                    st,
                    subset,
                    rule,
                )
                c = counts[key]
                p = question[rule]
                base = question["pair"]
                native = question["native_correct"]
                c["n"] += 1
                c["pass"] += p
                c["native_correct"] += native
                c["generated_" + question["category"]] += 1
                c["pass_" + question["category"]] += p
                c["pass_wrong"] += p * (not gold)
                c["pass_third"] += p * third
                c["newly_spoiled"] += native and not gold
                c["newly_recovered"] += (not native) and gold
                c["pass_newly_spoiled"] += p * (native and not gold)
                c["pair_pass_wrong"] += base * (not gold)
                c["caught_pair_pass_wrong"] += (base - p) * (not gold)
                c["pair_pass_third"] += base * third
                c["caught_pair_pass_third"] += (base - p) * third
                rk = question["emitted_third_native_rival_rank"]
                delta = question["emitted_listed_third_minus_gold_score"]
                if rk is not None:
                    c["pair_pass_listed_third_strictly_beats_gold"] += base * (delta > 0.0)
                    # Equal scores also block this strict pass criterion.
                    if delta >= 0.0:
                        size = {
                            "pair": 0,
                            "native1": 1,
                            "native5": 5,
                            "all": question["eligible_rivals"],
                        }.get(rule)
                        inclusion = (
                            5.0 / question["eligible_rivals"]
                            if rule == "uniform5"
                            else float(rk <= size)
                        )
                        c["caught_by_including_generated_third"] += base * inclusion
                c["pair_pass_original"] += base * gold
                c["retained_correct_but_rejected_by_expansion"] += (base - p) * gold
                if rule != "uniform5":
                    margin = question["margin_" + rule]
                    c["exact_score_ties"] += margin == 0.0
                    c["near_tie_abs_001"] += abs(margin) <= 0.01
                    c["near_tie_abs_01"] += abs(margin) <= 0.1
    for c in counts.values():
        c["pair_pass_listed_third_strictly_beats_gold"] += 0
        c["caught_by_including_generated_third"] += 0
        assert c["caught_by_including_generated_third"] <= c["caught_pair_pass_third"] + 1e-8
        for k in tuple("generated_" + category for category in CATEGORIES) + tuple(
            "pass_" + category for category in CATEGORIES
        ):
            c[k] += 0
        assert abs(sum(c["pass_" + cat] for cat in CATEGORIES) - c["pass"]) < 1e-8
        assert sum(c["generated_" + cat] for cat in CATEGORIES) == c["n"]
    return counts


def key_record(key):
    world, acquisition, region, st, subset, rule = key
    arm, dose = state_key(st)
    return dict(
        world=world,
        acquisition=acquisition,
        neighborhood=region,
        state=st,
        objective=arm,
        step=dose,
        subset=subset,
        rule=rule,
    )


RATES = {
    "pass_pct": ("pass", "n"),
    "greedy_gold_pct": ("generated_original", "n"),
    "native_gold_pct": ("native_correct", "n"),
    "wrong_pass_pct_all": ("pass_wrong", "n"),
    "third_pass_pct_all": ("pass_third", "n"),
    "wrong_pct_among_passes": ("pass_wrong", "pass"),
    "third_pct_among_passes": ("pass_third", "pass"),
    "missed_pct_of_newly_spoiled": ("pass_newly_spoiled", "newly_spoiled"),
    "eligible_pct_all": ("native_correct", "n"),
    "newly_spoiled_pct_all": ("newly_spoiled", "n"),
    "rejected_wrong_pct_all": ("caught_pair_pass_wrong", "n"),
    "rejected_third_pct_all": ("caught_pair_pass_third", "n"),
    "caught_pct_of_pair_wrong": ("caught_pair_pass_wrong", "pair_pass_wrong"),
    "caught_pct_of_pair_third": ("caught_pair_pass_third", "pair_pass_third"),
    "lost_correct_pct_all": ("retained_correct_but_rejected_by_expansion", "n"),
    "lost_pct_of_pair_correct": ("retained_correct_but_rejected_by_expansion", "pair_pass_original"),
}


def ratio(c, num, denom):
    return 100 * c[num] / c[denom] if c[denom] else None


def formatted(values):
    nums = [v for v in values if v is not None]
    if len(nums) == 8:
        return (*paired_summary(nums), 8)
    return ((statistics.fmean(nums) if nums else None), None, None, len(nums))


def summarize(counts):
    by = defaultdict(dict)
    for (w, *rem), c in counts.items():
        by[tuple(rem)][w] = c
    summary = []
    contrasts = []
    for rem, worlds in sorted(by.items()):
        a, region, st, subset, rule = rem
        base = {k: v for k, v in key_record((0, *rem)).items() if k != "world"}
        if st not in NEIGHBOR_STATES:
            continue
        ordered = [worlds.get(w, Counter()) for w in WORLDS]
        pooled = sum(ordered, Counter())
        for metric, (num, den) in RATES.items():
            rates = [ratio(c, num, den) for c in ordered]
            mid, lo, hi, nw = formatted(rates)
            summary.append(
                {
                    **base,
                    "metric": metric,
                    "means_over_worlds": mid,
                    "ci_low": lo,
                    "ci_high": hi,
                    "worlds_with_denominator": nw,
                    "pooled_numerator": pooled[num],
                    "pooled_denominator": pooled[den],
                }
            )
        for m, (num, den) in RATES.items():
            if m not in (
                "wrong_pass_pct_all",
                "third_pass_pct_all",
                "caught_pct_of_pair_wrong",
                "caught_pct_of_pair_third",
                "lost_correct_pct_all",
                "missed_pct_of_newly_spoiled",
                "newly_spoiled_pct_all",
            ):
                continue
            comparators = []
            if rule != "pair":
                comparators.append(("rule_minus_pair", (a, region, st, subset, "pair")))
            if rule == "native5":
                comparators.append(("rule_minus_uniform5", (a, region, st, subset, "uniform5")))
            if a == "paired":
                comparators.append(("paired_minus_ordinary", ("ordinary", region, st, subset, rule)))
            for name, rhs in comparators:
                if rhs not in by:
                    continue
                diffs = []
                for w in WORLDS:
                    lhs = ratio(worlds.get(w, Counter()), num, den)
                    other = ratio(by[rhs].get(w, Counter()), num, den)
                    diffs.append(lhs - other if lhs is not None and other is not None else None)
                mid, lo, hi, k = formatted(diffs)
                contrasts.append(
                    {
                        **base,
                        "contrast": name,
                        "metric": m,
                        "mean_paired_points": mid,
                        "ci_low": lo,
                        "ci_high": hi,
                        "worlds_with_both_denominators": k,
                        "plus_worlds": sum(v is not None and v > 1e-12 for v in diffs),
                        "minus_worlds": sum(v is not None and v < -1e-12 for v in diffs),
                        "world_differences": " ".join("NA" if v is None else f"{v:.6f}" for v in diffs),
                    }
                )
    return summary, contrasts


def run(raw, previous, out, partial=False):
    paths, profiles, checks, rows, work, panel_work, efficacy, manifest = collect(raw, previous, partial)
    out.mkdir(parents=True, exist_ok=True)
    breakdowns = breakdown(rows)
    world_rows = [{**key_record(k), **c} for k, c in sorted(breakdowns.items())]
    store_table(out / "ranking_worlds.csv.gz", world_rows)
    store_table(out / "ranking_prompts.csv.gz", rows)
    cols, contrasts = summarize(breakdowns)
    store_table(out / "ranking_primary.csv.gz", cols)
    if contrasts:
        store_table(out / "ranking_paired_contrasts.csv.gz", contrasts)
    workloads = []
    for (w, a, g, st, rule), c in sorted(work.items()):
        arm, dose = state_key(st)
        workloads.append(
            dict(
                world=w,
                acquisition=a,
                neighborhood=g,
                state=st,
                objective=arm,
                step=dose,
                rule=rule,
                **c,
            )
        )
    store_table(out / "workload.csv.gz", workloads)
    panel_records = [
        dict(world=w, acquisition=a, state=st, **c) for (w, a, st), c in sorted(panel_work.items())
    ]
    store_table(out / "measured_panels.csv.gz", panel_records)
    totals = defaultdict(Counter)
    for (_, a, g, st, rule), c in work.items():
        totals[a, g, st, rule].update(c)
    avg = []
    for (a, g, st, rule), c in sorted(totals.items()):
        avg.append(
            dict(
                acquisition=a,
                neighborhood=g,
                state=st,
                rule=rule,
                questions=c["questions"],
                **{k + "_per_question": v / c["questions"] for k, v in c.items() if k != "questions"},
            )
        )
    store_table(out / "workload_per_question.csv.gz", avg)
    efficacy_worlds = []
    for (w, acq, t, st, sub), c in sorted(efficacy.items()):
        for x in ("original", "correction", "other_listed", "outside"):
            c["generated_" + x] += 0
        arm, dose = state_key(st)
        efficacy_worlds.append(
            dict(world=w, acquisition=acq, prompt=t, state=st, objective=arm, step=dose, subset=sub, **c)
        )
    store_table(out / "efficacy_worlds.csv.gz", efficacy_worlds)
    audits = [
        dict(comparison=kind, world=w, acquisition=a, neighborhood=group, state=s, **c)
        for (kind, w, a, group, s), c in sorted(checks.items())
    ]
    store_table(out / "numerical_checks.csv.gz", audits)
    if not partial:
        fit_schedules(profiles, out / "stopping")
        assert len(paths) == 384 and len(rows) == 8 * 2 * 24 * (2 * 22 + 2 * 6)
        assert sum(c["questions"] for k, c in checks.items() if k[0] == "historical") == 8 * 24 * 8 * 9
    write_json(
        out / "validation.json",
        dict(
            partial=partial,
            episodes=len(paths),
            ranked_prompt_states=len(rows),
            native_fold_state_hashes=manifest,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument(
        "--previous-evidence", "--historical-rows", dest="previous_evidence", type=Path, required=True
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--partial",
        action="store_true",
        help="Worker smoke-test; skip fold completeness and stopping selection.",
    )
    a = p.parse_args()
    run(a.raw, a.previous_evidence, a.out, a.partial)
