"""Audit actual interventions and paired coarse-grid compatibility, independently of estimands."""
import argparse
import hashlib
import json
import itertools
from pathlib import Path
from collections import Counter
import numpy as np
# Independent readback of the frozen design; this verifier only requires NumPy.
AUDIT_STEPS = (1, 2, 3, 4, 6, 8, 12, 16, 32, 64)
STATES = ("clean", "zero", *(f"{arm}_{step}" for arm in ("plain", "retention") for step in AUDIT_STEPS))
CHECKS = {"clean", "zero", "plain_4", "plain_64", "retention_4", "retention_64"}

def load(p):return json.loads(p.read_bytes())
def digest(p):
    with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()

def audit(world,arm,raw,history):
    tree=raw/f"world{world}"/arm
    complete=load(tree/"complete.json")
    assert complete["world"]==world and complete["acquisition"]==arm and complete["states"]==list(STATES)
    count=Counter();maxima=Counter()
    coarse=("clean","zero",*(f"{arm}_{step}" for arm in ("plain","retention") for step in (1,4,16,64)))
    for h in (0,1):
        fold=tree/f"fold{h}";rec=load(fold/"complete.json")
        old=history/f"world{world}"/f"fold{h}" if history is not None else None
        assert digest(fold/"complete.json")==complete["folds"][h]
        assert rec["end"]==rec["final_restored"] and rec["non_table_exact"] and rec["native_replay_exact"]
        for name,expected in rec["files"].items():assert digest(fold/name)==expected
        count["native_folds_replayed"]+=1
        for meta in sorted(fold.glob("edit*.json")):
            m=load(meta);p=meta.with_suffix(".npz")
            assert m["acquisition"]==arm and m["world"]==world and m["fold"]==h and m["data_sha256"]==digest(p)
            assert m["states"]==list(STATES) and m["all_tables_restored"]
            assert len(set(m["rows_sha256"]))==len(STATES)
            eligible=[j for j,row in enumerate(m["jobs"][2:]) if row["kind"]=="same_person"]
            def anchor_key(j):
                role=m["jobs"][j+2]["relation"]
                return hashlib.sha256(f"dose-retention-v1|{world}|{h}|{m['edit']}|{role}".encode()).digest()
            assert len(eligible)==4
            assert m["protected_collateral_indices"]==sorted(sorted(eligible,key=anchor_key)[:2])
            if old is not None:
                jprev=load(old/meta.name)
                assert m["protected_collateral_indices"]==jprev["protected_collateral_indices"]
            with np.load(p,allow_pickle=False) as target:
                ids,score,free,roster=(target[k] for k in ("ids","scores","free_tokens","roster_scores"))
                assert np.array_equal(np.isfinite(score),np.broadcast_to(ids>=0,score.shape))
                for k,state in enumerate(STATES):
                    token=free[k];assert m["free_audit"][state]["tokens"]==int((token>=0).sum())
                    count["free_tokens"]+=int((token>=0).sum());count["free_replay_argmax_disagreements"]+=m["free_audit"][state]["disagree"]
                    maxima["free_mismatch_confidence"]=max(maxima["free_mismatch_confidence"],m["free_audit"][state]["max_disagree_confidence"])
                    for row in token:
                        v=row[row>=0];assert v.size and (v[-1]==50279 or len(v)==24) and 50279 not in v[:-1]
                    for slot,r in enumerate(m["rosters"]):
                        q=r["question"];c=r["candidates"];g=r["gold"];t=r["target"]
                        assert len({tuple(x["tokens"]) for x in c})==len(c)
                        for j,z in enumerate((g,t)):assert list(ids[q,j][ids[q,j]>=0])==c[z]["tokens"]
                        eligible=slot<2 or state in CHECKS
                        v=roster[k,slot]
                        assert np.all(np.isfinite(v[:len(c)])==eligible) and np.isnan(v[len(c):]).all()
                        if eligible:
                            cost=r["compute"]
                            count["roster_prompt_states"]+=1;count["roster_candidates"]+=len(c)
                            for prop in ("physical_input_tokens","all_candidate_tokens","head_projection_positions","backbone_forwards","teacher_forced_unique_edges"):
                                count[prop]+=cost[prop]
                            foc=np.array([score[k,q,z][:len(c[i]["tokens"])-1].mean(dtype=np.float64) for z,i in enumerate((g,t))])
                            lr=v[[g,t]];diff=np.abs(foc-lr)
                            count["geometry_pair_checks"]+=1;count["geometry_pair_pass_changes"]+=int((lr[0]>lr[1])!=(foc[0]>foc[1]))
                            maxima["geometry_abs_pair_candidate_mean_nats"]=max(maxima["geometry_abs_pair_candidate_mean_nats"],float(diff.max()))
                if arm=="paired" and old is not None:
                    with np.load(old/p.name,allow_pickle=False) as source:
                        assert np.array_equal(ids,source["gold_ids"])
                        for name in coarse:
                            i=STATES.index(name);j=jprev["states"].index(name)
                            count["paired_common_states"]+=1
                            for a,b in zip(m["rows_sha256"][name],jprev["rows_sha256"][name],strict=True):
                                count["paired_row_digests"]+=1;count["paired_row_digest_mismatches"]+=int(a!=b)
                            s=score[i];r=source["token_logp"][j];v=ids>=0
                            assert np.array_equal(np.isfinite(r),v)
                            count["paired_raw_focal_logps"]+=int(v.sum());count["paired_raw_focal_logp_mismatches"]+=int((s[v]!=r[v]).sum())
                            maxima["paired_focal_abs_logp_difference"]=max(maxima["paired_focal_abs_logp_difference"],float(np.abs(s[v]-r[v]).max()))
                            f=free[i];o=source["free_tokens"][j]
                            count["paired_generated_answers"]+=len(f);count["paired_generated_answer_mismatches"]+=int(np.any(f!=o,axis=1).sum())
                            d=[]
                            for mat in (s,r):
                                d.append([mat[q,0,:int((ids[q,0]>=0).sum())-1].mean(dtype=np.float64)>mat[q,1,:int((ids[q,1]>=0).sum())-1].mean(dtype=np.float64) for q in range(8)])
                            count["paired_historical_pair_decision_disagreements"]+=int(np.not_equal(*d).sum())
                count["independent_edits"]+=1
    assert count["independent_edits"]==24 and count["native_folds_replayed"]==2
    return dict(counts=dict(count),maxima=dict(maxima))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,required=True);ap.add_argument("--paired-history",type=Path,help="Optional original coarse grid for historical compatibility checks.");ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();parts={};overall=Counter();maxima=Counter()
    for w,arm in itertools.product(range(18101,18109),("ordinary","paired")):
        parts[f"{w}/{arm}"]=v=audit(w,arm,a.raw,a.paired_history)
        overall.update(v["counts"])
        for k,n in v["maxima"].items():maxima[k]=max(maxima[k],n)
    a.out.write_text(json.dumps(dict(historical_reference_compared=a.paired_history is not None,counts=dict(overall),maxima=dict(maxima),worlds=parts),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
