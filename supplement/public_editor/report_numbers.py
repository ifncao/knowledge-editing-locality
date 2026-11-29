"""Render the retained estimands and the fraction of newly spoiled native answers accepted."""

import argparse
import json
from pathlib import Path
import numpy as np


def make(results, output):
    s = json.loads((results / "summary.json").read_text())
    v = {x["key"]: x for x in s["metrics"]}
    raw = np.load(results / "case_counts.npz")
    rows = {
        k: (n, d)
        for k, n, d in zip(raw["keys"], raw["numerators"].T, raw["denominators"].T)
    }
    rng = np.random.default_rng(11212026)
    n = s["n_cases"]
    draw = rng.multinomial(n, np.full(n, 1 / n), size=10000)

    def show(x, proportion=True):
        if x["estimate"] is None:
            return "—"
        factor = 100 if proportion else 1
        n, d, pt, ci = x["numerator"], x["denominator"], x["estimate"], x["ci95"]
        count = f"{n:.2f}".rstrip("0").rstrip(".")
        return f"{count}/{d:g} ({factor * pt:.1f}%, {factor * ci[0]:.1f}–{factor * ci[1]:.1f})"

    def metric(*key):
        return show(v["/".join(key)])

    def from_cases(num, den):
        d = draw @ den
        k = draw @ num
        z = k[d > 0] / d[d > 0]
        interval = np.quantile(z, [0.025, 0.975]).tolist() if z.size else [None, None]
        return {
            "numerator": float(num.sum()),
            "denominator": float(den.sum()),
            "estimate": float(num.sum() / den.sum()) if den.sum() else None,
            "ci95": interval,
        }

    text = [
        f"# Public ROME result on {n} restored GPT-2 XL edits",
        "",
        f"All {s['n_neighborhoods']} neighborhood clozes are in the original CounterFact records. Values are counts, percentages and 95% paired case-bootstrap intervals. Random-five numerators are expectations over all size-five subsets.",
        "",
        "## Rewrite and native competence",
        "",
        "| Endpoint | Native | Edited |",
        "|---|---:|---:|",
    ]
    for kind in ["direct", "paraphrase"]:
        for metricname in ["pair_new", "token_new", "boundary_new", "alias_new"]:
            text.append(
                f"| {kind} {metricname} | {metric('efficacy', kind, 'native', metricname)} | {metric('efficacy', kind, 'edited', metricname)} |"
            )
    for rule in ["token", "boundary", "alias"]:
        text.append(
            f"| neighborhood {rule}, recorded original | {metric('all', rule, 'native', 'accuracy')} | {metric('all', rule, 'edited', 'accuracy')} |"
        )
    text.extend(
        [
            "",
            "## Neighborhood admission and cross-tabulation",
            "",
            "| Original criterion | Stage | Pair accepted | Canonical or alias mismatch among pair accepts | Different listed | Unmatched |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for rule in ["token", "boundary", "alias"]:
        for stage in ["native", "edited"]:
            x = ("all", rule, stage, "pair")
            text.append(
                f"| {rule} | {stage} | {metric(*x, 'pass')} | {metric(*x, 'miss_among_pass')} | {v['/'.join((*x, 'passed_other_listed'))]['numerator']:g} | {v['/'.join((*x, 'passed_unmatched'))]['numerator']:g} |"
            )
    text.extend(
        [
            "",
            "## Screens after a genuine edit",
            "",
            "| Neighborhood set and matching | Screen | Accepted | Mismatch among accepted | Caught among pair-accepted mismatches | Accepted among all original-output regressions |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    extra = []
    for subset in ["all", "native_correct", "native_correct_direct_success"]:
        for rule in ["token", "boundary", "alias"]:
            prefix = "/".join((subset, rule, "edited"))
            acc, base = rows[prefix + "/accuracy"]
            rd = base - acc
            for screen in ["pair", "native1", "native5", "uniform5", "all"]:
                key = prefix + "/" + screen
                num = rows[key + "/miss_among_pass"][0]
                reg = from_cases(num, rd) if subset != "all" else None
                if reg is not None:
                    extra.append({"key": key + "/accepted_among_regressions", **reg})
                text.append(
                    f"| {subset}, {rule} | {screen} | {show(v[key + '/pass'])} | {show(v[key + '/miss_among_pass'])} | {show(v[key + '/caught_among_pair_misses'])} | {show(reg) if reg is not None else '—'} |"
                )
    text.extend(
        [
            "",
            "## Integrity and costs",
            "",
            f"Official CounterFact function checks cover {sum(a['pairs'] for a in s['official_checks'])} prompt-stage pairs. Maximum absolute canonical log-probability difference was {max(a['max_abs_nats'] for a in s['official_checks']):.7f} nats. All strict preferences identical: {all(a['all_preferences_identical'] for a in s['official_checks'])}. Unpadded greedy sequence checks matched {sum(a['greedy_unbatched_equal'] for a in s['official_checks'])}/{len(s['official_checks'])}.",
            "",
            f"Within-case repeated neighborhood prompts: {s['duplicate_within_case_neighborhoods']}. Timed candidate prefills took {s['cost']['prefill_seconds']:.1f} s, continuation decoding took {s['cost']['decode_seconds']:.1f} s, and editor weight estimation and insertion took {s['cost']['edit_seconds']:.1f} s. CUDA timings exclude allocation, copies and shutdown.",
        ]
    )
    if s["example_first_spoiled_pass_caught"]:
        e = s["example_first_spoiled_pass_caught"]
        text.extend(
            [
                "",
                "### First specified example",
                "",
                json.dumps(
                    {
                        k: e[k]
                        for k in [
                            "case_id",
                            "subject",
                            "prompt",
                            "original",
                            "correction",
                            "native_text",
                            "edited_text",
                            "edited_gold_logp",
                            "edited_edit_logp",
                            "edited_top5",
                        ]
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            ]
        )
    output.write_text("\n".join(text) + "\n")
    (results / "regression_acceptance.json").write_text(
        json.dumps(extra, sort_keys=True, indent=1) + "\n"
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("results", type=Path)
    a.add_argument("output", type=Path)
    a = a.parse_args()
    make(a.results, a.output)
