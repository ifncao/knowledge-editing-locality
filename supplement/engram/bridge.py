"""Restore frozen QA endpoints, perform actual independent row edits and score each dose."""
import argparse
import time
from pathlib import Path
import sys
import numpy as np
import torch
from roster import ARMS, STEPS, STATES, CHECKS, CandidateScorer, inventory

def edit(model, mems, snapshots, case, lexica, device, amp, schedule):
    import engine_v3 as en
    from shared import CAP, array_digest, protected_indices
    selected=en.editor.row_ids(mems,case,device)
    base=en.getrows(mems,selected)
    assert all(torch.equal(s[r],b) for r,s,b in zip(selected,snapshots,base,strict=True))
    keep=protected_indices(case)
    teacher=en.get_teacher(model,case,keep,device,amp)
    lex=lexica[case["relation"]]
    desired=lex[case["desired"]]["tokens"]
    panel=en.Panel(case,lex,device,amp)
    jobs,slots=inventory(case,lexica,panel.jobs,keep)
    scorers=[CandidateScorer(panel.jobs[s["question"]][0],s["candidates"],device,amp,en.editor) for s in slots]
    for s,f in zip(slots,scorers,strict=True):s["compute"]=f.compute
    n=len(STATES)
    data=dict(ids=panel.ids,scores=np.full((n,*panel.ids.shape),np.nan,np.float32),
              free_tokens=np.full((n,len(jobs),CAP),-1,np.int32),
              roster_scores=np.full((n,len(slots),max(len(s["candidates"]) for s in slots)),np.nan,np.float64))
    hashes={}
    free_audit={}

    def observe(name):
        i=STATES.index(name)
        data["scores"][i],_=panel.score(model)
        free=panel.generate(model)
        data["free_tokens"][i]=free
        double,proba=panel.verify_free_prefixes(model,free)
        miss=(free>=0)&(double!=free)
        free_audit[name]=dict(tokens=int((free>=0).sum()),disagree=int(miss.sum()),
                              max_disagree_confidence=float(proba[miss].max()) if miss.any() else 0.)
        assert free_audit[name]["max_disagree_confidence"]<.90
        for h,scorer in enumerate(scorers):
            if h<2 or name in CHECKS:
                rs=scorer.score(model)
                data["roster_scores"][i,h,:len(rs)]=rs
        hashes[name]=[array_digest(b.cpu().numpy()) for b in en.getrows(mems,selected)]

    observe("clean")
    en.setrows(mems,selected,[torch.zeros_like(b) for b in base])
    observe("zero")
    en.setrows(mems,selected,base)
    for arm in ARMS:
        anchors=[] if arm=="plain" else teacher
        moments=[(torch.zeros_like(b),torch.zeros_like(b)) for b in base]
        for step in range(1,65):
            for m in mems:m.table.weight.grad=None
            ce,kl=en.loss_components(model,case["conditions"]["native"],desired,anchors,device,amp)
            obj=ce if arm=="plain" else ce+kl
            assert torch.isfinite(obj)
            obj.backward()
            en.projected_step(mems,selected,base,moments,step,schedule)
            if step in STEPS:observe(f"{arm}_{step}")
        en.setrows(mems,selected,base)
        assert all(torch.equal(m.table.weight,s) for m,s in zip(mems,snapshots,strict=True))
    return data,dict(states=STATES,jobs=jobs,rosters=slots,protected_collateral_indices=keep,
                     rows_sha256=hashes,free_audit=free_audit,all_tables_restored=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world",type=int,required=True,choices=range(18101,18109))
    ap.add_argument("--acquisition",choices=("ordinary","paired"),required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--base",type=Path,required=True,help="Directory containing the extracted dose/ and routes/ordinary_refs/ runtime.")
    a=ap.parse_args()
    sys.path.insert(0,str(a.base.resolve()/"dose"))
    from shared import EDIT, ROOT, read,write,digest
    from engine_v3 import historical
    w=a.world;world=f"world{w}";arm=a.acquisition
    base=EDIT/"base";inp=base/"inputs"/world
    self_hash=digest(Path(__file__));roster_hash=digest(Path(__file__).with_name("roster.py"))
    lock=read(ROOT/"lock.json")
    assert digest(EDIT/"lock.json")==lock["original_edit_lock"]
    v3=read(ROOT/"compatibility/v3.json")
    for name,checksum in v3["payload_files"].items():assert digest(ROOT/name)==checksum
    ori=a.base/"routes/ordinary_refs"
    cp_sha=digest(a.checkpoint)
    assert read(ori/"checkpoints.json")[f"{w}/{arm}"]==cp_sha
    ref=read(inp/"reference.json")
    refs=read(ROOT/"references"/(world+".json"));plan_file=EDIT/"plans"/(world+".json")
    assert refs["original_plan"]==digest(plan_file)
    plan=read(plan_file)
    facts,marks,folds,rot=[read(inp/(key+".json")) for key in ("facts","marks","folds","rotation")]
    dev=torch.device("cuda")
    assert torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    fit=historical.fit_routes
    model=fit.bio.model_from(read(inp/"config.json"),a.checkpoint,base/"assets/engram_lut_olmo.npy",dev,"scatter").eval()
    sd=torch.load(a.checkpoint,weights_only=True,mmap=True,map_location="cpu")["model"]
    dest=a.out/world/arm
    for h in (0,1):
        part=dest/f"fold{h}";part.mkdir(parents=True,exist_ok=True)
        rf=ref[str(h)] if arm=="paired" else read(ori/world/f"fold{h}/complete.json")
        native=inp/f"native_fold{h}.npz" if arm=="paired" else ori/world/f"fold{h}/scores.npz"
        assert rf["weights_sha256"]==cp_sha
        model.load_state_dict(sd,strict=True)
        model.zero_grad(set_to_none=True)
        assert fit.fit.state_hash(model)==rf["start_state_sha256"]
        summary=fit.fit_endpoint(model,facts,marks,rot,folds,"rotation","mentor",h,"off",dev)
        for k in ("steps","presentations","unique_people","unique_items","counterfactual_native_salts_sha256",
                 "batch_order_sha256","labels_eos_sha256","memory_sha256","frozen_memory_exact"):
            assert summary[k]==rf[k]
        end=fit.fit.state_hash(model)
        assert end==rf["end_state_sha256"]
        _,_,test=fit.get_plans(rot,folds,"rotation","mentor",h)
        predicted=fit.native.evaluate(model,facts,marks,test,dev)
        with np.load(native,allow_pickle=False) as prior:
            assert set(prior.files)==set(predicted)
            for k,d in predicted.items():assert np.array_equal(d,prior[k],equal_nan=d.dtype.kind in "fc")
        model.eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
        mems=[m for m in model.modules() if isinstance(m,historical.Engram)]
        assert len(mems)==2
        for m in mems:m.table.weight.requires_grad_(True)
        table_params={id(m.table.weight) for m in mems}
        versions={n:p._version for n,p in model.named_parameters() if id(p) not in table_params}
        snapshots=[m.table.weight.detach().clone() for m in mems]
        files={}
        for c in (c for c in plan["cases"] if c["fold"]==h):
            stem=f"edit{c['id']:02}"
            data=part/(stem+".npz");meta=part/(stem+".json")
            if meta.exists():
                item=read(meta);assert item["code"]==self_hash and item["scorer"]==roster_hash and item["data_sha256"]==digest(data)
            else:
                then=time.monotonic()
                vals,info=edit(model,mems,snapshots,c,plan["lexica"],dev,fit.fit.amp,lock["optimizer"])
                assert info["protected_collateral_indices"]==refs["cases"][str(c["id"])]["protected"]
                tmp=data.with_suffix(".writing.npz")
                np.savez_compressed(tmp,**vals);tmp.replace(data)
                item=dict(**info,world=w,acquisition=arm,fold=h,edit=c["id"],fact=c["fact"],person=c["person"],
                          data_sha256=digest(data),plan_sha256=digest(plan_file),code=self_hash,scorer=roster_hash,
                          seconds=round(time.monotonic()-then,3))
                write(meta,item)
            files[meta.name]=digest(meta);files[data.name]=digest(data)
            print(w,arm,h,stem,round(item["seconds"],1),flush=True)
        assert len(files)==24 and fit.fit.state_hash(model)==end
        assert all(p._version==versions[n] for n,p in model.named_parameters() if n in versions)
        write(part/"complete.json",dict(world=w,acquisition=arm,fold=h,checkpoint=cp_sha,
              start=rf["start_state_sha256"],end=end,final_restored=end,native_reference_sha256=digest(native),
              native_replay_exact=True,files=files,non_table_exact=True,torch=torch.__version__,device=torch.cuda.get_device_name(0)))
    write(dest/"complete.json",dict(world=w,acquisition=arm,states=STATES,
          folds=[digest(dest/f"fold{h}/complete.json") for h in (0,1)]))
if __name__=="__main__":main()
