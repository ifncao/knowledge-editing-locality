"""Count the complete native screen, candidate scoring work and observed decoder lengths."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args(); by=defaultdict(lambda:defaultdict(list))
    for meta in sorted(a.raw.glob("world*/*/fold*/edit*.json")):
        m=json.loads(meta.read_bytes());z=np.load(meta.with_suffix(".npz"))
        try:
            for slot,r in enumerate(m["rosters"]):
                question=r["question"];group="held" if slot<2 else "neighbor"
                candidates=r["candidates"];g=r["gold"];d=r["target"];n=r["canonical_count"]
                v=z["roster_scores"][0,slot,:len(candidates)]
                pool=[i for i in range(n) if i not in (g,d)]
                ranked=sorted(pool,key=lambda i:(-v[i],i))
                info=by[(m["acquisition"],group,"setup")]
                info["canonical_answers"].append(n)
                info["all_candidates_including_two_focal"].append(len(candidates))
                for k,value in r["compute"].items():info[f"native_{k}"].append(value)
                for state in ("clean","plain_4","retention_4","plain_64","retention_64"):
                    s=m["states"].index(state);row=by[(m["acquisition"],group,state)]
                    generated=z["free_tokens"][s,question]
                    row["observed_greedy_tokens_including_eos"].append(int((generated>=0).sum()))
                    for name,ix in (("pair",[g,d]),("plus1",[g,d,*ranked[:1]]),("plus5",[g,d,*ranked[:5]]),("all",list(range(len(candidates))))):
                        lengths=[len(candidates[i]["tokens"])-1 for i in ix]
                        row[f"{name}_candidate_count"].append(len(ix))
                        row[f"{name}_teacher_target_tokens_before_sharing"].append(sum(lengths))
        finally:z.close()
    out={}
    for (arm,group,state),fields in by.items():
        out[f"{arm}/{group}/{state}"]={k:dict(n=len(v),total=int(sum(v)),mean=float(np.mean(v)),median=float(np.median(v)),minimum=min(v),maximum=max(v)) for k,v in fields.items()}
    assert len(out)==2*2*6
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
