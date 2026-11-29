"""Verify planned cohort, inventories and batched tree scores without viewing new model results."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from roster import inventory, CandidateScorer, STATES

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,required=True);ap.add_argument("--fixture",type=Path)
    a=ap.parse_args();sys.path.insert(0,str(a.base.resolve()/"dose"))
    from shared import queries, protected_indices, original_modules, read
    _,editor=original_modules()
    class Fake:
        words_context=staticmethod(editor.words_context)
        @staticmethod
        def logits_at(model,x,ctx,row,pos,amp):
            h=x.cumsum(1)[row,pos].float()%211
            return ((torch.arange(50280).float()[None,:]%127)*(h[:,None]+.5)).remainder(211)/35.
    torch.set_num_threads(1)
    count=0;native={}
    for w in range(18101,18109):
        p=read(a.base/f"dose/edits/plans/world{w}.json")
        for c in p["cases"]:
            panel=queries(c,p["lexica"][c["relation"]])
            jobs,slots=inventory(c,p["lexica"],panel,protected_indices(c))
            assert sum(j["protected"] for j in jobs)==2
            assert len({s["question"] for s in slots})==4
            assert [s["question"] for s in slots[2:]]==[2,3]
            assert all(s["canonical_count"]>=7 for s in slots)
            count+=1
            if w==18101 and c["id"]==0:
                for s in slots:
                    q=panel[s["question"]][0]
                    vals=CandidateScorer(q,s["candidates"],torch.device("cpu"),None,Fake)
                    s["compute"]=vals.compute
                    computed=vals.score(None)
                    for ix in np.unique(np.linspace(0,len(computed)-1,6,dtype=int)):
                        answers=s["candidates"][ix]["tokens"][:-1]
                        seq=q["prompt"]+answers[:-1]
                        x,ctx=editor.words_context([q],[seq],torch.device("cpu"),len(seq))
                        pos=torch.arange(len(q["prompt"])-1,len(seq))
                        logits=Fake.logits_at(None,x,ctx,torch.zeros_like(pos),pos,None)
                        wanted=logits.log_softmax(-1)[torch.arange(len(answers)),answers].numpy().mean(dtype=np.float64)
                        assert computed[ix]==wanted
                native=dict(schema_fixture_only=True,world=w,acquisition="paired",fold=0,edit=0,
                            jobs=jobs,rosters=slots,states=STATES)
    assert count==192
    if a.fixture:a.fixture.write_text(json.dumps(native,separators=(",",":"))+"\n")
    print("Verified 192 eligible reset assignments, 768 candidate inventories, and all 24 independent fixture scores.")
if __name__=="__main__":main()
