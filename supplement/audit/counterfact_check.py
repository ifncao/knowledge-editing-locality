"""Independently recompute canonical CounterFact edit and neighbor transitions from saved logits."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def measure(study, raw, summary, out):
    manifest = read(study / "manifest.json")
    token_ids = read(raw / "token_ids.json")
    rows = []
    native_hashes = set()
    for spec in manifest["cases"]:
        case_id = spec["case_id"]
        base = raw / "cases" / str(case_id)
        rec = read(base.with_suffix(".json"))
        native_hashes.add(rec["native_weight_sha256"])
        assert rec["native_weight_sha256"] == rec["restored_weight_sha256"]
        assert rec["native_weight_sha256"] != rec["edited_weight_sha256"]
        req = spec["requested_rewrite"]
        roster = manifest["rosters"][req["relation_id"]]
        g, d = (roster.index(req[k]["str"]) for k in ("target_true", "target_new"))
        old, correction = token_ids[roster[g]], token_ids[roster[d]]
        first = 1 + len(spec["paraphrase_prompts"])
        assert rec["prompts"][first:] == spec["neighborhood_prompts"]
        c = Counter()
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as score:
            pre, post = score["native"], score["edited"]
            for j in range(first, len(pre)):
                prev, now = ((s["greedy_ids"][j] or [None])[0] for s in rec["stages"])
                pair_pre = bool(pre[j,g] > pre[j,d])
                pair = bool(post[j,g] > post[j,d])
                rivals = sorted((i for i in range(len(roster)) if i not in (g, d)),
                                key=lambda i: (-float(pre[j,i]), roster[i]))
                flags = {name: pair and all(post[j,g] > post[j,i] for i in rivals[:k])
                         for name,k in (("native1",1),("native5",5),("full",len(rivals)))}
                k = sum(post[j,i] < post[j,g] for i in rivals)
                rand = math.comb(k,5) / math.comb(len(rivals),5) if k >= 5 and pair else 0.0
                loss, gain = prev == old and now != old, prev != old and now == old
                for key, flag in (
                    ("n",True),("pre_original",prev==old),("post_original",now==old),
                    ("pre_pass",pair_pre),("post_pass",pair),("pre_third_pass",pair_pre and prev not in (old,correction)),
                    ("post_third_pass",pair and now not in (old,correction)),("lost",loss),("gained",gain),
                    ("passed_lost",loss and pair),("third_passed_lost",loss and pair and now!=correction),
                    ("new_to_correction",loss and now==correction),("preexisting_post_wrong_pass",prev!=old and now!=old and pair),
                    ("wrong_among_pass",now!=old and pair),("correct_pair_rejected",now==old and not pair),
                    ("changed_first_token",prev!=now),
                    ("changed_among_preexisting_pass_misses",prev!=old and now!=old and pair and prev!=now),
                    ("changed_continuation_among_preexisting_pass_misses",prev!=old and now!=old and pair and
                     rec["stages"][0]["greedy_ids"][j]!=rec["stages"][1]["greedy_ids"][j]),
                ):
                    c[key] += int(flag)
                for name, passed in {**flags, "uniform5":rand}.items():
                    c[name+"_caught_all_wrong_pass"] += float(pair and now!=old) * (1-passed)
                    c[name+"_caught_new_loss_pass"] += float(loss and pair) * (1-passed)
                    c[name+"_rejected_correct_pass"] += float(now==old and pair) * (1-passed)
        assert c["n"] == 10
        assert c["post_original"] == c["pre_original"] - c["lost"] + c["gained"]
        assert c["wrong_among_pass"] == c["passed_lost"] + c["preexisting_post_wrong_pass"]
        rows.append({"case_id":case_id, **c})
    assert len(native_hashes)==1 and len({q["case_id"] for q in rows})==len(rows)==128
    counts = Counter()
    for row in rows:
        counts.update({k:x for k,x in row.items() if k!="case_id"})
    official = {q["key"]:q for q in read(summary)["metrics"]}
    for stat, key in [("post_original","all/token/edited/accuracy"),("pre_original","all/token/native/accuracy"),
                      ("post_pass","all/token/edited/pair/pass"),("passed_lost","native_correct/token/edited/pair/miss_among_pass"),
                      ("post_third_pass","all/token/edited/pair/third_among_pass")]:
        assert abs(counts[stat]-official[key]["numerator"])<1e-8, (stat,key)
    for name,k in [("native1","native1"),("native5","native5"),("full","all"),("uniform5","uniform5")]:
        tag = "all/token/edited/"+k+"/caught_among_pair_misses"
        assert abs(counts[name+"_caught_all_wrong_pass"]-official[tag]["numerator"])<1e-8
    rng = np.random.default_rng(11212026)
    draws = rng.multinomial(len(rows), np.full(len(rows),1/len(rows)), size=10000)
    ratios = {}
    for label,num,den in [("missed_of_lost","passed_lost","lost"),
            ("preexisting_share_of_post_wrong_pass","preexisting_post_wrong_pass","wrong_among_pass"),
            ("native5_caught_of_lost_pass","native5_caught_new_loss_pass","passed_lost"),
            ("uniform5_caught_of_lost_pass","uniform5_caught_new_loss_pass","passed_lost"),
            ("missed_loss_all","passed_lost","n"),("loss_among_native_correct","lost","pre_original"),
            ("fraction_initially_correct","pre_original","n"),("newly_correct_all","gained","n")]:
        nums = draws @ np.array([r[num] for r in rows]); dens = draws @ np.array([r[den] for r in rows])
        if not counts[den]:
            ratios[label] = {"numerator":counts[num], "denominator":0, "estimate":None, "ci":None}
            continue
        ratios[label] = dict(numerator=counts[num], denominator=counts[den], estimate=counts[num]/counts[den],
                             ci=np.quantile(nums[dens>0]/dens[dens>0],[.025,.975]).tolist())
    out.mkdir(parents=True,exist_ok=True)
    with (out/"counterfact_cases.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");writer.writeheader();writer.writerows(rows)
    (out/"counterfact_check.json").write_text(json.dumps(dict(edited_cases=len(rows), totals=dict(counts),
            conditional=ratios, agrees_with_primary_reducer=True),sort_keys=True,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("study","raw","summary","out"): p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    measure(a.study,a.raw,a.summary,a.out)
