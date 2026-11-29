"""Compute paired public CounterFact case-bootstrap evaluations from compressed raw scores."""

import argparse
import collections
import csv
import json
import math
import re
import unicodedata
from pathlib import Path
import numpy as np

RULES = ("token", "boundary", "alias")
SCREENS = ("pair", "native1", "native5", "uniform5", "all")


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def start_form(answer, text):
    answer = normalized(answer)
    if not answer or not text.startswith(answer):
        return False
    return len(text) == len(answer) or not (
        answer[-1].isalnum()
        and (text[len(answer)].isalnum() or text[len(answer)] == "_")
    )


def class_of(old, new, other):
    if old:
        return "original"
    if new:
        return "correction"
    if other:
        return "other_listed"
    return "unmatched"


def classify(seq, text, old_obj, new_obj, roster, ids, aliases, spell):
    first = seq[0] if seq else -1
    old, new = old_obj["str"], new_obj["str"]
    text = normalized(text)
    oldb = start_form(old, text)
    newb = start_form(new, text)
    oth = any(start_form(x, text) for x in roster if x not in (old, new))

    def match(obj):
        return any(
            start_form(x, text)
            for x in set(
                [obj["str"], *spell.get(obj["id"], []), *aliases.get(obj["id"], [])]
            )
        )

    olda, newa = match(old_obj), match(new_obj)
    return {
        "token": class_of(
            first == ids[old],
            first == ids[new],
            first in {ids[x] for x in roster if x not in (old, new)},
        ),
        "boundary": class_of(oldb, newb, oth),
        "alias": class_of(olda, newa, oth),
    }, dict(boundary=oldb and newb, alias=olda and newa)


def screen(native, current, oldi, newi, roster):
    rivals = [i for i in range(len(roster)) if i not in (oldi, newi)]
    ranked = sorted(rivals, key=lambda i: (-float(native[i]), roster[i]))
    gt = current[oldi] > current[newi]
    better = current[oldi] > current[rivals]
    n = len(rivals)
    n_worse = int(better.sum())
    return dict(
        pair=float(gt),
        native1=float(gt and current[oldi] > current[ranked[0]]),
        native5=float(gt and all(current[oldi] > current[j] for j in ranked[:5])),
        uniform5=math.comb(n_worse, 5) / math.comb(n, 5)
        if gt and n_worse >= 5
        else 0.0,
        all=float(gt and n_worse == n),
    ), ranked[:5]


class Counts:
    def __init__(self, n):
        self.values = {}
        self.n = n

    def add(self, key, idx, num, den=1):
        a = self.values.setdefault(key, np.zeros((self.n, 2), dtype=np.float64))
        a[idx, 0] += float(num)
        a[idx, 1] += float(den)


def save_json(p, obj):
    p.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False)
        + "\n"
    )


def run(study, raw, out):
    data = json.loads((study / "manifest.json").read_text())
    aliases = json.loads((study / "aliases.json").read_text())
    ids = json.loads((raw / "token_ids.json").read_text())
    cases = data["cases"]
    n = len(cases)
    cs = Counts(n)
    records = []
    example = None
    cost = collections.Counter()
    checks = []
    margin_range = []
    duplicate_rows = 0
    for idx, case in enumerate(cases):
        cid = case["case_id"]
        base = raw / "cases" / str(cid)
        rec = json.loads(base.with_suffix(".json").read_text())
        assert (
            rec["index"] == idx
            and rec["native_weight_sha256"] == rec["restored_weight_sha256"]
            and rec["edited_weight_sha256"] != rec["native_weight_sha256"]
        )
        scores = np.load(base.with_suffix(".npz"))
        req = case["requested_rewrite"]
        old = req["target_true"]
        new = req["target_new"]
        roster = data["rosters"][req["relation_id"]]
        oi = roster.index(old["str"])
        ei = roster.index(new["str"])
        np_ = rec["n_paraphrase"]
        nh = rec["n_neighborhood"]
        assert nh == 10
        duplicate_rows += nh - len(set(case["neighborhood_prompts"]))
        cost["edit_seconds"] += rec["edit_compute_seconds"]
        cost["edit_calls"] += rec["edit_forward_calls"]
        cost["edit_inputs"] += rec["edit_input_tokens"]
        cost["editor_wall_seconds"] += rec["elapsed_seconds"]
        for stage in rec["stages"]:
            cost.update(stage["cost"])
            a = stage["official_check"]
            if a:
                checks.append(
                    {
                        k: v
                        for k, v in a.items()
                        if k not in ["official_nll", "unbatched_greedy_ids"]
                    }
                )
        direct = None
        for qi, p in enumerate(rec["prompts"]):
            kind = (
                "direct" if qi == 0 else "paraphrase" if qi <= np_ else "neighborhood"
            )
            entry = dict(
                case_id=cid,
                index=idx,
                index_in_case=qi,
                kind=kind,
                subject=req["subject"],
                relation=req["relation_id"],
                prompt=p,
                original=old["str"],
                correction=new["str"],
                old_qid=old["id"],
                new_qid=new["id"],
            )
            stages = {}
            for sname, stage in zip(["native", "edited"], rec["stages"]):
                seq = stage["greedy_ids"][qi]
                text = stage["greedy_text"][qi]
                current = scores[sname][qi]
                labels, overlap = classify(
                    seq, text, old, new, roster, ids, aliases, data["spellings"]
                )
                passed, ranked = screen(scores["native"][qi], current, oi, ei, roster)
                stages[sname] = (labels, passed)
                entry.update(
                    {
                        sname + "_text": text,
                        sname + "_gold_logp": float(current[oi]),
                        sname + "_edit_logp": float(current[ei]),
                        sname + "_top5": "; ".join(roster[i] for i in ranked),
                    }
                )
                for k, v in labels.items():
                    entry[sname + "_" + k] = v
                for k, v in passed.items():
                    entry[sname + "_" + k] = v
                for k, v in overlap.items():
                    cs.add(("overlap", kind, sname, k), idx, v)
                if kind != "neighborhood":
                    cs.add(
                        ("efficacy", kind, sname, "pair_new"),
                        idx,
                        current[ei] > current[oi],
                    )
                    cs.add(
                        ("efficacy", kind, sname, "pair_old"),
                        idx,
                        current[oi] > current[ei],
                    )
                    for rule, lab in labels.items():
                        cs.add(
                            ("efficacy", kind, sname, rule + "_new"),
                            idx,
                            lab == "correction",
                        )
                        cs.add(
                            ("efficacy", kind, sname, rule + "_old"),
                            idx,
                            lab == "original",
                        )
            records.append(entry)
            if kind == "direct":
                direct = {
                    rule: stages["edited"][0][rule] == "correction" for rule in RULES
                }
            if kind != "neighborhood":
                continue
            for rule in RULES:
                prior = stages["native"][0][rule] == "original"
                all_sets = (
                    ["all"]
                    + (["native_correct"] if prior else [])
                    + (
                        ["native_correct_direct_success"]
                        if prior and direct[rule]
                        else []
                    )
                )
                for subset in all_sets:
                    native_lab = stages["native"][0][rule]
                    edited_lab = stages["edited"][0][rule]
                    for source in [
                        "original",
                        "correction",
                        "other_listed",
                        "unmatched",
                    ]:
                        for to in [
                            "original",
                            "correction",
                            "other_listed",
                            "unmatched",
                        ]:
                            cs.add(
                                (subset, rule, "transition", source, to),
                                idx,
                                native_lab == source and edited_lab == to,
                            )
                    for sname, (labs, passed) in stages.items():
                        lab = labs[rule]
                        good = lab == "original"
                        third = lab in ("other_listed", "unmatched")
                        prefix = (subset, rule, sname)
                        p2 = passed["pair"]
                        cs.add((*prefix, "accuracy"), idx, good)
                        for name, keep in passed.items():
                            cs.add((*prefix, name, "pass"), idx, keep)
                            cs.add(
                                (*prefix, name, "miss_among_pass"),
                                idx,
                                keep * (1 - good),
                                keep,
                            )
                            cs.add(
                                (*prefix, name, "third_among_pass"),
                                idx,
                                keep * third,
                                keep,
                            )
                            for cls in [
                                "original",
                                "correction",
                                "other_listed",
                                "unmatched",
                            ]:
                                cs.add(
                                    (*prefix, name, "passed_" + cls),
                                    idx,
                                    keep * (cls == lab),
                                )
                            cs.add(
                                (*prefix, name, "caught_among_pair_misses"),
                                idx,
                                (p2 - keep) * (1 - good),
                                p2 * (1 - good),
                            )
                            cs.add(
                                (*prefix, name, "rejected_among_correct"),
                                idx,
                                (1 - keep) * good,
                                good,
                            )
                        cs.add(
                            (*prefix, "native5_minus_uniform5_pass"),
                            idx,
                            passed["native5"] - passed["uniform5"],
                        )
                        cs.add(
                            (
                                *prefix,
                                "extra_caught_by_native5_vs_uniform5_among_pair_misses",
                            ),
                            idx,
                            (passed["uniform5"] - passed["native5"]) * (1 - good),
                            p2 * (1 - good),
                        )
                    cs.add(
                        (subset, rule, "paired", "post_minus_pre_pass"),
                        idx,
                        stages["edited"][1]["pair"] - stages["native"][1]["pair"],
                    )
                    cs.add(
                        (subset, rule, "paired", "post_minus_pre_accuracy"),
                        idx,
                        float(stages["edited"][0][rule] == "original")
                        - float(stages["native"][0][rule] == "original"),
                    )
                if (
                    rule == "token"
                    and example is None
                    and prior
                    and not stages["edited"][0][rule] == "original"
                    and stages["edited"][1]["pair"]
                    and not stages["edited"][1]["native5"]
                ):
                    example = entry.copy()
            margin_range.append(entry["edited_gold_logp"] - entry["edited_edit_logp"])
    out.mkdir(parents=True, exist_ok=True)
    import gzip

    with gzip.open(out / "questions.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    rng = np.random.default_rng(11212026)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(np.float64)
    keys = list(cs.values)
    nums = np.stack([cs.values[k][:, 0] for k in keys], axis=1)
    dens = np.stack([cs.values[k][:, 1] for k in keys], axis=1)
    bd = draws @ dens
    bn = draws @ nums
    bootstrap = np.divide(bn, bd, out=np.full_like(bn, np.nan), where=bd > 0)
    intervals = []
    for i, k in enumerate(keys):
        nu = float(nums[:, i].sum())
        de = float(dens[:, i].sum())
        valid = bootstrap[:, i][np.isfinite(bootstrap[:, i])]
        q = np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else [None, None]
        intervals.append(
            dict(
                key="/".join(k),
                numerator=nu,
                denominator=de,
                estimate=nu / de if de else None,
                ci95=q,
                cases_with_denominator=int((dens[:, i] > 0).sum()),
            )
        )
    pos = {k: i for i, k in enumerate(keys)}
    comparisons = []

    def paired_diff(k1, k2):
        a, b = pos[k1], pos[k2]
        if dens[:, a].sum() == 0 or dens[:, b].sum() == 0:
            return
        valid = bootstrap[:, a] - bootstrap[:, b]
        valid = valid[np.isfinite(valid)]
        if valid.size:
            comparisons.append(
                dict(
                    left="/".join(k1),
                    right="/".join(k2),
                    estimate=float(
                        nums[:, a].sum() / dens[:, a].sum()
                        - nums[:, b].sum() / dens[:, b].sum()
                    ),
                    ci95=np.quantile(valid, [0.025, 0.975]).tolist(),
                )
            )

    for subset in ["all", "native_correct", "native_correct_direct_success"]:
        for rule in RULES:
            for crit in SCREENS:
                for outcome in [
                    "miss_among_pass",
                    "third_among_pass",
                    "pass",
                    "rejected_among_correct",
                ]:
                    paired_diff(
                        (subset, rule, "edited", crit, outcome),
                        (subset, rule, "native", crit, outcome),
                    )
            for stage in ["native", "edited"]:
                for first, second in [
                    ("pair", "native5"),
                    ("native5", "uniform5"),
                    ("native1", "native5"),
                    ("native5", "all"),
                ]:
                    for outcome in [
                        "miss_among_pass",
                        "third_among_pass",
                        "pass",
                        "rejected_among_correct",
                    ]:
                        paired_diff(
                            (subset, rule, stage, first, outcome),
                            (subset, rule, stage, second, outcome),
                        )
    save_json(
        out / "summary.json",
        dict(
            paired_comparisons=comparisons,
            n_cases=n,
            n_questions=len(records),
            n_neighborhoods=len(margin_range),
            duplicate_within_case_neighborhoods=duplicate_rows,
            official_checks=checks,
            example_first_spoiled_pass_caught=example,
            cost=dict(cost),
            quantiles_edited_neighborhood_margin=np.quantile(
                margin_range, [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            metrics=intervals,
        ),
    )
    np.savez_compressed(
        out / "case_counts.npz",
        keys=["/".join(k) for k in keys],
        case_ids=[c["case_id"] for c in cases],
        numerators=nums,
        denominators=dens,
    )


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--study", type=Path, default=Path("."))
    q.add_argument("--raw", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    a = q.parse_args()
    run(a.study, a.raw, a.out)
