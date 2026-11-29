"""Analyze native-selected ROME cases and both the source relation and unrestricted vocabulary screens."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

PRIMARY = Path(__file__).resolve().parent.parent / "public_editor"
sys.path.insert(0, str(PRIMARY))
from reduce import screen, classify, Counts

SCREENS = ("pair", "native1", "native5", "uniform5", "all", "vocab5")
RULES = ("token", "boundary", "alias")


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False)
        + "\n"
    )


def main(raw, study, out):
    m = json.loads((raw / "manifest.json").read_text())
    cases = m["cases"]
    n = len(cases)
    rosters = m["rosters"]
    ids = json.loads((raw / "token_ids.json").read_text())
    aliases = json.loads((study / "aliases.json").read_text())
    base = json.loads((PRIMARY / "manifest.json").read_text())
    known_screen = [
        json.loads(s) for s in (raw / "screen.jsonl").read_text().splitlines()
    ]
    rec = json.loads((raw / "screen_receipt.json").read_text())
    assigned = [r for r in known_screen if r["selected"]]
    assert [q["case_id"] for q in assigned] == [c["case_id"] for c in cases] and set(
        c["case_id"] for c in cases
    ).isdisjoint(c["case_id"] for c in base["cases"])
    metrics = Counts(n)
    rows = []
    missed = []
    screen_diff = Counter()
    screen_l2 = []
    for idx, (case, gate) in enumerate(zip(cases, assigned)):
        cid = case["case_id"]
        q = case["requested_rewrite"]
        rel = q["relation_id"]
        names = rosters[rel]
        gold = q["target_true"]
        edit = q["target_new"]
        g, d = names.index(gold["str"]), names.index(edit["str"])
        p = raw / "cases" / str(cid)
        meta = json.loads(p.with_suffix(".json").read_text())
        val = np.load(p.with_suffix(".npz"))
        v5 = val["vocab5_ids"]
        np_ = meta["n_paraphrase"]
        expected_len = len(meta["prompts"])
        assert (
            v5.shape == (expected_len, 5)
            and all(len(set(row)) == 5 for row in v5)
            and not np.isin(v5, [ids[gold["str"]], ids[edit["str"]]]).any()
        )
        assert meta["native_weight_sha256"] == meta["restored_weight_sha256"]
        case_totals = {k: Counter() for k in RULES}
        direct_ok = direct_native = None
        for qi, prompt in enumerate(meta["prompts"]):
            kind = "direct" if qi == 0 else "paraphrase" if qi <= np_ else "neighbor"
            stage = {}
            entry = {
                "index": idx,
                "case_id": cid,
                "prompt_index": qi,
                "kind": kind,
                "prompt": prompt,
                "subject": q["subject"],
                "old": gold["str"],
                "correction": edit["str"],
                "relation": rel,
                "vocab5_ids": v5[qi].tolist(),
            }
            for t, stage_meta in zip(("native", "edited"), meta["stages"]):
                text = stage_meta["greedy_text"][qi]
                seq = stage_meta["greedy_ids"][qi]
                lab, overlap = classify(
                    seq, text, gold, edit, names, ids, aliases, m["spellings"]
                )
                scores = val[t][qi]
                passed, _ = screen(val["native"][qi], scores, g, d, names)
                passed["vocab5"] = float(
                    passed["pair"]
                    and all(scores[g] > v for v in val[t + "_vocab5_logp"][qi])
                )
                arg = int(val[t + "_argmax_id"][qi])
                assert arg == (seq[0] if seq else 50256)
                assert float(val[t + "_argmax_logp"][qi]) + 1e-5 >= float(max(scores))
                assert scores[g] != scores[d] or passed["pair"] == 0
                for label in RULES:
                    entry[t + "_" + label] = lab[label]
                for name in SCREENS:
                    entry[t + "_" + name] = passed[name]
                entry[t + "_text"] = text
                entry[t + "_argmax"] = arg
                entry[t + "_gold_logp"] = float(scores[g])
                entry[t + "_edit_logp"] = float(scores[d])
                entry[t + "_vocab5_logp"] = val[t + "_vocab5_logp"][qi].tolist()
                entry[t + "_argmax_logp"] = float(val[t + "_argmax_logp"][qi])
                stage[t] = (lab, passed)
            if kind == "direct":
                direct_ok = {k: stage["edited"][0][k] == "correction" for k in RULES}
                direct_native = {k: stage["native"][0][k] == "original" for k in RULES}
            if kind != "paraphrase":
                spos = 0 if kind == "direct" else qi - np_
                arg_screen = gate["argmax_ids"][spos]
                assert gate["used_in_screen"]
                screen_diff["prompts"] += 1
                screen_diff["argmax_disagreements"] += int(
                    arg_screen != entry["native_argmax"]
                )
                screen_l2.append(
                    abs(gate["argmax_logp"][spos] - entry["native_argmax_logp"])
                )
            rows.append(entry)
            if kind != "neighbor":
                continue
            for rule in RULES:
                native_good = stage["native"][0][rule] == "original"
                edited_good = stage["edited"][0][rule] == "original"
                new_loss = native_good and not edited_good
                new_gain = not native_good and edited_good
                subset = ["all"]
                case_totals[rule]["newloss"] += int(new_loss)
                case_totals[rule]["native"] += int(native_good)
                case_totals[rule]["pair_missed"] += (
                    float(new_loss) * stage["edited"][1]["pair"]
                )
                if native_good:
                    subset.append("native_correct")
                if native_good and direct_ok[rule]:
                    subset.append("native_correct_direct_success")
                if native_good and direct_ok[rule] and direct_native[rule]:
                    subset.append("native_correct_direct_native_and_edited_success")
                for sub in subset:
                    pref = (sub, rule)
                    metrics.add((*pref, "new_loss"), idx, new_loss)
                    metrics.add((*pref, "new_gain"), idx, new_gain)
                    metrics.add((*pref, "native_accuracy"), idx, native_good)
                    metrics.add((*pref, "edited_accuracy"), idx, edited_good)
                    pair = stage["edited"][1]["pair"]
                    for name in SCREENS:
                        passed = stage["edited"][1][name]
                        native_pass = stage["native"][1][name]
                        metrics.add((*pref, name, "native_pass"), idx, native_pass)
                        metrics.add((*pref, name, "edited_pass"), idx, passed)
                        metrics.add(
                            (*pref, name, "accepted_among_new_loss"),
                            idx,
                            passed * new_loss,
                            new_loss,
                        )
                        metrics.add(
                            (*pref, name, "missed_loss_per_included"),
                            idx,
                            passed * new_loss,
                        )
                        metrics.add(
                            (*pref, name, "caught_among_pair_accepted_new_loss"),
                            idx,
                            (pair - passed) * new_loss,
                            pair * new_loss,
                        )
                        metrics.add(
                            (*pref, name, "mismatch_among_accepted"),
                            idx,
                            passed * (not edited_good),
                            passed,
                        )
                        metrics.add(
                            (*pref, name, "rejected_among_correct_edited"),
                            idx,
                            (1 - passed) * edited_good,
                            edited_good,
                        )
                        metrics.add(
                            (*pref, name, "caught_among_all_pair_mismatch"),
                            idx,
                            (pair - passed) * (not edited_good),
                            pair * (not edited_good),
                        )
                    for a, b in [
                        ("native5", "uniform5"),
                        ("vocab5", "native5"),
                        ("vocab5", "all"),
                        ("vocab5", "uniform5"),
                    ]:
                        delta = stage["edited"][1][b] - stage["edited"][1][a]
                        metrics.add(
                            (
                                *pref,
                                a + "-vs-" + b,
                                "additional_caught_among_pair_accepted_new_loss",
                            ),
                            idx,
                            delta * new_loss,
                            pair * new_loss,
                        )
                        metrics.add(
                            (
                                *pref,
                                a + "-vs-" + b,
                                "additional_caught_all_pair_mismatches",
                            ),
                            idx,
                            delta * (not edited_good),
                            pair * (not edited_good),
                        )
                        metrics.add(
                            (
                                *pref,
                                a + "-vs-" + b,
                                "additional_caught_among_all_new_loss",
                            ),
                            idx,
                            delta * new_loss,
                            new_loss,
                        )
                if rule == "token" and new_loss and stage["edited"][1]["pair"]:
                    h = hashlib.sha256(
                        f"cf-rome-enriched-adjudication|{cid}|{qi}".encode("ascii")
                    ).hexdigest()
                    missed.append(dict(order_sha=h, **entry))
        for rule, t in case_totals.items():
            metrics.add(("case", rule, "any_loss"), idx, t["newloss"] > 0)
            metrics.add(
                ("case", rule, "any_pair_accepted_new_loss"), idx, t["pair_missed"] > 0
            )
    previous = {p for c in base["cases"] for p in c["neighborhood_prompts"]}
    new = [p for c in cases for p in c["neighborhood_prompts"]]
    cnew = Counter(new)
    primary_subjects = {c["requested_rewrite"]["subject"] for c in base["cases"]}
    subs = Counter(c["requested_rewrite"]["subject"] for c in cases)
    dups = dict(
        primary_distinct_neighborhood_prompts=len(previous),
        new_total_neighborhood_prompts=len(new),
        new_distinct_neighborhood_prompts=len(set(new)),
        new_prompt_occurrences_seen_in_primary=sum(p in previous for p in new),
        new_distinct_prompts_seen_in_primary=len(set(new) & previous),
        new_duplicate_occurrences=sum(c - 1 for c in cnew.values()),
        within_case_duplicate_occurrences=sum(
            len(c["neighborhood_prompts"]) - len(set(c["neighborhood_prompts"]))
            for c in cases
        ),
        new_distinct_subjects=len(subs),
        new_case_subjects_seen_in_primary=sum(
            c for subject, c in subs.items() if subject in primary_subjects
        ),
        primary_ids_excluded=128,
    )
    rng = np.random.default_rng(11212026)
    draw = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    keys = list(metrics.values)
    numerators = np.stack([metrics.values[k][:, 0] for k in keys], 1)
    denominators = np.stack([metrics.values[k][:, 1] for k in keys], 1)
    bn = draw @ numerators
    bd = draw @ denominators
    vals = np.divide(bn, bd, out=np.full_like(bn, np.nan), where=bd > 0)
    summary = {}
    for i, key in enumerate(keys):
        num = float(numerators[:, i].sum())
        den = float(denominators[:, i].sum())
        valid = vals[:, i][np.isfinite(vals[:, i])]
        summary["/".join(key)] = dict(
            numerator=num,
            denominator=den,
            estimate=num / den if den else None,
            ci95=np.quantile(valid, [0.025, 0.975]).tolist()
            if len(valid)
            else [None, None],
            cases_with_denominator=int(np.count_nonzero(denominators[:, i])),
            valid_bootstraps=len(valid),
        )
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "enriched_case_counts.npz",
        keys=["/".join(k) for k in keys],
        case_ids=[c["case_id"] for c in cases],
        numerators=numerators,
        denominators=denominators,
    )
    save(
        out / "enriched_summary.json",
        dict(
            screen_receipt=rec,
            overlap=dups,
            screen_replay=dict(
                **screen_diff, max_abs_argmax_logp_difference=max(screen_l2)
            ),
            metrics=summary,
            adjudication_eligible=len(missed),
        ),
    )
    save(
        out / "adjudication_items.json",
        sorted(missed, key=lambda x: x["order_sha"])[:60],
    )
    with gzip.open(out / "enriched_questions.jsonl.gz", "wt") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.raw, a.study, a.out)
