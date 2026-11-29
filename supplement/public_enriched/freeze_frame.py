"""Construct the disjoint, deterministic native-competence screening frame."""

import argparse
from collections import defaultdict, Counter
import gzip
import hashlib
import json
from pathlib import Path

SALT = "cf-rome-native-known-enrichment-20261121-v1|"
OFFICIAL = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
PRIMARY = "8718410d4674e4b1bf0e5dd3ebdd6b0035cf605036ed4cda8516d6f3516c77a0"


def packed(v):
    return (
        json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode()


def build(source_path, primary_path, out):
    body = source_path.read_bytes()
    base = primary_path.read_bytes()
    assert (
        hashlib.sha256(body).hexdigest() == OFFICIAL
        and hashlib.sha256(base).hexdigest() == PRIMARY
    )
    all_cases = json.loads(body)
    primary = json.loads(base)
    excluded = {x["case_id"] for x in primary["cases"]}
    rosters = defaultdict(set)
    spellings = defaultdict(set)
    for item in all_cases:
        req = item["requested_rewrite"]
        for k in ["target_true", "target_new"]:
            o = req[k]
            rosters[req["relation_id"]].add(o["str"])
            spellings[o["id"]].add(o["str"])
    frame = []
    counts = Counter()
    for item in all_cases:
        req = item["requested_rewrite"]
        old, new = (req[k] for k in ["target_true", "target_new"])
        rel = req["relation_id"]
        if item["case_id"] in excluded:
            counts["primary_cases"] += 1
            continue
        if (
            old["id"] == new["id"]
            or old["str"] == new["str"]
            or len(rosters[rel] - {old["str"], new["str"]}) < 5
        ):
            counts["focal_or_inventory"] += 1
            continue
        if (
            req["prompt"].count("{}") != 1
            or not item["paraphrase_prompts"]
            or not item["neighborhood_prompts"]
        ):
            counts["missing_fields"] += 1
            continue
        prompts = [
            req["prompt"].format(req["subject"]),
            *item["paraphrase_prompts"],
            *item["neighborhood_prompts"],
        ]
        if any(not p or p.rstrip() != p for p in prompts):
            counts["whitespace"] += 1
            continue
        frame.append(
            {
                k: item[k]
                for k in [
                    "case_id",
                    "requested_rewrite",
                    "paraphrase_prompts",
                    "neighborhood_prompts",
                ]
            }
        )
    frame.sort(
        key=lambda c: (
            hashlib.sha256((SALT + str(c["case_id"])).encode("ascii")).hexdigest(),
            c["case_id"],
        )
    )
    assert len(frame) == 20001 and len(excluded) == 128
    order = [x["case_id"] for x in frame]
    wide = dict(
        cases=frame,
        rosters={r: sorted(x) for r, x in rosters.items()},
        spellings={q: sorted(x) for q, x in spellings.items()},
    )
    (out / "frame.json.gz").write_bytes(
        gzip.compress(packed(wide), compresslevel=6, mtime=0)
    )
    (out / "frame.lock.json").write_bytes(
        packed(
            dict(
                salt=SALT,
                sampling_frame_sha256=hashlib.sha256(packed(order)).hexdigest(),
                all_data_sha256=OFFICIAL,
                primary_manifest_sha256=PRIMARY,
                counts=dict(counts),
                eligible=len(frame),
                requested=192,
                cohort_sha256=hashlib.sha256(packed(wide)).hexdigest(),
                first_twenty=order[:20],
            )
        )
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("counterfact", type=Path)
    a.add_argument("primary", type=Path)
    a.add_argument("out", type=Path)
    a = a.parse_args()
    build(a.counterfact, a.primary, a.out)
