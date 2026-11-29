"""Verify pre-edit enrollment and audit canonical losses in the competence-selected ROME cases."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def run(frame,primary,raw,out):
    with gzip.open(frame,"rt") as f: pool=json.load(f)
    manifest=read(raw/"manifest.json");ids=read(raw/"token_ids.json")
    before=read(primary);earlier={c["case_id"] for c in before["cases"]}
    frame_cases=pool["cases"]
    assert not earlier & {c["case_id"] for c in frame_cases}
    salt="cf-rome-native-known-enrichment-20261121-v1|"
    hashes=[hashlib.sha256((salt+str(c["case_id"])).encode()).digest() for c in frame_cases]
    assert sorted(hashes)==hashes
    chosen=[];screeneds=[];expected=Counter()
    for line in (raw/"screen.jsonl").open():
        s=json.loads(line);rank=s["rank_zero_based"];assert frame_cases[rank]["case_id"]==s["case_id"]
        toks=s["argmax_ids"];g=s["gold_id"]
        assert len(toks)==11 and (toks[0]==g)==s["direct_known"]
        cnt=toks[1:].count(g);assert cnt==s["native_correct_neighbors"]
        eligible=toks[0]==g and cnt>=5
        assert eligible==s["qualifies"] and s["selected"]==(eligible and s["used_in_screen"])
        if s["used_in_screen"]:
            expected["screened"]+=1;expected["screen_direct_correct"]+=int(toks[0]==g)
            expected["screen_five_neighbors"]+=int(cnt>=5)
        if s["selected"]:chosen.append(s["case_id"]);screeneds.append(toks)
    assert chosen==[c["case_id"] for c in manifest["cases"]]
    assert len(chosen)==192 or expected["screened"]==len(frame_cases)
    raw_runs=[];all_prompts=[];loss_rows=[]
    for case_number,case in enumerate(manifest["cases"]):
        root=raw/"cases"/str(case["case_id"]);rec=read(root.with_suffix(".json"))
        assert rec["native_weight_sha256"]==rec["restored_weight_sha256"]!=rec["edited_weight_sha256"]
        rew=case["requested_rewrite"];rel=rew["relation_id"];roster=manifest["rosters"][rel]
        old,new=(ids[rew[k]["str"]] for k in ("target_true","target_new"))
        gi,di=(roster.index(rew[k]["str"]) for k in ("target_true","target_new"))
        first=1+len(case["paraphrase_prompts"]);casescores=Counter()
        with np.load(root.with_suffix(".npz"),allow_pickle=False) as pack:
            pre,post=pack["native"],pack["edited"];ng=pack["native_argmax_id"];eg=pack["edited_argmax_id"]
            assert np.all(ng==[s[0] if s else 50256 for s in rec["stages"][0]["greedy_ids"]])
            assert np.all(eg==[s[0] if s else 50256 for s in rec["stages"][1]["greedy_ids"]])
            casescores["direct_units"]=1;casescores["direct_success"]=int(eg[0]==new)
            casescores["paraphrase_units"]=first-1;casescores["paraphrase_success"]=int((eg[1:first]==new).sum())
            casescores["screen_native_disagreements"]=int(np.sum(np.array(screeneds[case_number])!=np.r_[ng[0],ng[first:]]))
            for j in range(first,len(rec["prompts"])):
                prompt=rec["prompts"][j];all_prompts.append(prompt);p=bool(post[j,gi]>post[j,di])
                ranking=sorted((i for i in range(len(roster)) if i not in (gi,di)),
                               key=lambda i:(-float(pre[j,i]),roster[i]))
                top=pack["vocab5_ids"][j];assert len(set(map(int,top)))==5 and not {old,new}&set(top)
                assert np.all(np.diff(pack["native_vocab5_logp"][j])<=0)
                assert pack["edited_argmax_logp"][j]>=float(post[j].max())-1e-5
                keep={k: bool(p and np.all(post[j,indices]<post[j,gi])) for k,indices
                      in [("relation1",ranking[:1]),("relation5",ranking[:5]),("relation_all",ranking)]}
                keep["vocab5"]=bool(p and np.all(pack["edited_vocab5_logp"][j]<post[j,gi]))
                u=int((post[j,ranking]<post[j,gi]).sum())
                keep["uniform5"]=math.comb(u,5)/math.comb(len(ranking),5) if p and u>=5 else 0.0
                prior=bool(ng[j]==old);now=bool(eg[j]==old);loss=prior and not now;gain=now and not prior
                for k,val in [("n",1),("native_correct",prior),("post_correct",now),("loss",loss),("gain",gain),
                              ("pass",p),("miss_pass",p and not now),("loss_pass",loss and p),
                              ("preexisting_miss_pass",p and not now and not prior)]:
                    casescores[k]+=int(val)
                if p and not now:
                    group = "new" if prior else "preexisting"
                    winner = int(eg[j])
                    if winner in {ids[candidate] for candidate in roster}:
                        casescores[group + "_winner_in_relation"] += 1
                    rank = np.flatnonzero(top == winner)
                    if rank.size:
                        casescores[group + "_winner_in_native_five"] += 1
                        casescores[group + "_winner_native_rank_" + str(int(rank[0]) + 1)] += 1
                if loss:
                    loss_rows.append(dict(case_id=case["case_id"],position=j,prompt=prompt,
                        native=rec["stages"][0]["greedy_text"][j],edited=rec["stages"][1]["greedy_text"][j],
                        original=roster[gi],correction=roster[di],pair_pass=int(p),**keep))
                for name,remains in keep.items():
                    casescores[name+"_catches_loss_pass"]+=float(loss and p)*(1-remains)
                    casescores[name+"_catches_all_miss_pass"]+=float(not now and p)*(1-remains)
                    casescores[name+"_rejected_correct_pair"]+=float(now and p)*(1-remains)
        raw_runs.append(casescores)
    expected["assigned"]=len(chosen);expected["distinct_neighbor_texts"]=len(set(all_prompts))
    original_q={s for q in before["cases"] for s in q["neighborhood_prompts"]}
    expected["neighbor_instances_also_in_primary"]=sum(s in original_q for s in all_prompts)
    total=sum(raw_runs,Counter());assert total["native_correct"]-total["loss"]+total["gain"]==total["post_correct"]
    calc=[("native_match","native_correct","n"),("post_match","post_correct","n"),
          ("direct_success","direct_success","direct_units"),("paraphrase_success","paraphrase_success","paraphrase_units"),
          ("loss_given_native","loss","native_correct"),("passed_given_loss","loss_pass","loss"),
          ("new_share_of_wrong_pass","loss_pass","miss_pass"),("newly_lost_and_passed_all","loss_pass","n")]
    for name in ("relation1","relation5","uniform5","relation_all","vocab5"):
        calc.append((name+"_caught",name+"_catches_loss_pass","loss_pass"))
    for c in raw_runs:c["extra_vocabulary_catches"]=c["vocab5_catches_loss_pass"]-c["relation5_catches_loss_pass"]
    calc.append(("unrestricted_minus_relation5","extra_vocabulary_catches","loss_pass"))
    rng=np.random.default_rng(11212026);weights=rng.multinomial(len(chosen),np.full(len(chosen),1/len(chosen)),size=10000)
    stats={}
    for label,num,den in calc:
        n=np.array([c[num] for c in raw_runs]);d=np.array([c[den] for c in raw_runs])
        bn,bd=weights@n,weights@d;valid=bd>0
        stats[label]=dict(numerator=float(n.sum()),denominator=float(d.sum()),
                          rate_percent=float(100*n.sum()/d.sum()) if d.sum() else None,
                          ci_percent=np.quantile(100*bn[valid]/bd[valid],[.025,.975]).tolist() if valid.any() else None)
    out.mkdir(parents=True,exist_ok=True)
    if loss_rows:
        with (out/"new_losses.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=loss_rows[0],lineterminator="\n");w.writeheader();w.writerows(loss_rows)
    (out/"enriched_check.json").write_text(json.dumps(dict(screen=dict(expected),totals=dict(total),rates=stats),
            sort_keys=True,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("frame","primary","raw","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.frame,a.primary,a.raw,a.out)
