"""Produce the compact, source-backed report for the competence-selected cohort."""

import argparse
import json
import gzip
from collections import Counter, defaultdict
from pathlib import Path


def main(study):
    ext = json.loads((study / "results/enriched_summary.json").read_text())
    common = json.loads((study / "results/summary.json").read_text())
    m = ext["metrics"]
    c = {s["key"]: s for s in common["metrics"]}
    s = ext["screen_receipt"]

    def show(t):
        if t["estimate"] is None:
            return "—"
        num = f"{t['numerator']:.2f}".rstrip("0").rstrip(".")
        den = f"{t['denominator']:g}"
        lo, hi = t["ci95"]
        return (
            f"{num}/{den} ({t['estimate'] * 100:.1f}%, {lo * 100:.1f}–{hi * 100:.1f})"
        )

    def val(ys, key):
        return show(ys[key])

    text = [
        "# ROME among natively answered CounterFact clozes",
        "",
        f"The fixed disjoint frame contained 20,001 cases. Screening examined {s['examined']}, of which {s['direct_known']} answered the original direct cloze and {s['at_least_five_known']} answered at least five of ten neighbors. The first {s['eligible_and_assigned']} satisfying both conditions received the ROME edit. The final forward also scored {s['after_stop_unused']} unsampled cases. These results describe that selected stratum.",
        "",
        "Values are numerators, denominators, percentages and 95% paired percentile case-bootstrap intervals. Fractional denominators or numerators reflect exact uniform-five expectations.",
        "",
        "## Efficacy and neighborhood generation",
        "",
        "| Endpoint | Native | Edited |",
        "|---|---:|---:|",
    ]
    for kind in ["direct", "paraphrase"]:
        for rule in ["pair", "token", "boundary", "alias"]:
            text.append(
                f"| {kind}, correction, {rule} | {val(c, 'efficacy/' + kind + '/native/' + rule + '_new')} | {val(c, 'efficacy/' + kind + '/edited/' + rule + '_new')} |"
            )
    for rule in ["token", "boundary", "alias"]:
        text.append(
            f"| neighborhood original, {rule} | {val(m, 'all/' + rule + '/native_accuracy')} | {val(m, 'all/' + rule + '/edited_accuracy')} |"
        )
    for rule in ["token", "alias"]:
        text.extend(
            [
                "",
                "## " + rule.capitalize() + " matches",
                "",
                "| Endpoint | Estimate |",
                "|---|---:|",
            ]
        )
        for key in [
            "all/" + rule + "/new_gain",
            "native_correct/" + rule + "/new_loss",
            "case/" + rule + "/any_loss",
            "case/" + rule + "/any_pair_accepted_new_loss",
        ]:
            text.append(f"| {key} | {val(m, key)} |")
        text.extend(
            [
                "",
                "| Screen | Accepted, all neighbors | Mismatch among accepted | Accepted among new losses | Caught among pair-accepted new losses |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for test in ["pair", "native1", "native5", "uniform5", "all", "vocab5"]:
            p = f"all/{rule}/{test}/"
            prefix = f"native_correct/{rule}/{test}/"
            text.append(
                f"| {test} | {val(m, p + 'edited_pass')} | {val(m, p + 'mismatch_among_accepted')} | {val(m, prefix + 'accepted_among_new_loss')} | {val(m, prefix + 'caught_among_pair_accepted_new_loss')} |"
            )
        text.extend(
            [
                "",
                "| Pre-edit rival contrast | Additional caught among pair-accepted new losses |",
                "|---|---:|",
            ]
        )
        for a in ["native5-vs-uniform5", "vocab5-vs-native5", "vocab5-vs-all"]:
            text.append(
                f"| {a} | {val(m, 'native_correct/' + rule + '/' + a + '/additional_caught_among_pair_accepted_new_loss')} |"
            )
    text.extend(
        [
            "",
            "## Overlap and numerical checks",
            "",
            f"There were {ext['overlap']['new_distinct_neighborhood_prompts']} distinct neighborhood strings among {ext['overlap']['new_total_neighborhood_prompts']} entries. {ext['overlap']['new_prompt_occurrences_seen_in_primary']} entries ({ext['overlap']['new_distinct_prompts_seen_in_primary']} distinct strings) also occurred in the original 128-case draw. The new cohort used {ext['overlap']['new_distinct_subjects']} distinct rewrite subject strings. {ext['overlap']['new_case_subjects_seen_in_primary']} selected case-subject strings appeared in the primary cohort. Case IDs are disjoint.",
            "",
            f"The unedited evaluation recomputed {ext['screen_replay']['prompts']} screen argmax decisions with {ext['screen_replay']['argmax_disagreements']} differences. The score audit called the original CounterFact implementation for {sum(x['pairs'] for x in common['official_checks'])} prompt-stage pairs and found a maximum absolute difference of {max(x['max_abs_nats'] for x in common['official_checks']):.7f} nats. {sum(x['greedy_unbatched_equal'] for x in common['official_checks'])}/{len(common['official_checks'])} independent unpadded 16-token greedy decodes matched.",
            "",
            f"The complete ROME arm has {ext['adjudication_eligible']} newly lost, originally correct canonical neighborhood outputs accepted by the two-answer screen. The prespecified inspection list is in `results/adjudication_items.json`.",
        ]
    )
    groups = defaultdict(Counter)
    with gzip.open(study / "results/enriched_questions.jsonl.gz", "rt") as source:
        for line in source:
            q = json.loads(line)
            rel = groups[q["relation"]]
            if q["kind"] == "direct":
                rel["edits"] += 1
            if q["kind"] != "neighbor" or q["native_token"] != "original":
                continue
            rel["native_correct"] += 1
            if q["edited_token"] == "original":
                continue
            rel["loss"] += 1
            for screen in ["pair", "native5", "uniform5", "all", "vocab5"]:
                rel[screen] += q["edited_" + screen]
    text.extend(
        [
            "",
            "## Counts by sampled relation",
            "",
            "The rows below describe heterogeneity in the selected cohort. Each screen column counts newly lost canonical answers that the screen accepted.",
            "",
            "| Relation | Edits | Native correct | New losses | Pair | Relation +5 | Uniform +5 | Full relation | Vocabulary +5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rid, v in sorted(groups.items(), key=lambda item: (-item[1]["edits"], item[0])):
        vals = [
            v[k]
            for k in [
                "edits",
                "native_correct",
                "loss",
                "pair",
                "native5",
                "uniform5",
                "all",
                "vocab5",
            ]
        ]
        text.append(
            "| "
            + rid
            + " | "
            + " | ".join(f"{x:.2f}".rstrip("0").rstrip(".") for x in vals)
            + " |"
        )
    (study / "results/relation_counts.json").write_text(
        json.dumps({k: dict(v) for k, v in groups.items()}, sort_keys=True, indent=1)
        + "\n"
    )
    (study / "RESULTS.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("study", type=Path)
    a = a.parse_args()
    main(a.study)
