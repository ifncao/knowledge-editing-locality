"""Score native-ordered candidates under one edited model in a fixed batch geometry."""
from collections import defaultdict
import numpy as np
import torch

EOS = 50279
STEPS = (1, 2, 3, 4, 6, 8, 12, 16, 32, 64)
ARMS = ("plain", "retention")
STATES = ("clean", "zero", *(f"{arm}_{step}" for arm in ARMS for step in STEPS))
CHECKS = {"clean", "zero", "plain_4", "plain_64", "retention_4", "retention_64"}


def inventory(case, lexica, jobs, keep):
    """The two held questions and two same-relation neighbor questions use original plan order."""
    by_tokens = {tuple(c["tokens"]): c["answer"] for cs in lexica.values() for c in cs}
    inputs = []
    slots = []
    for j, (q, g, d, relation, kind) in enumerate(jobs):
        origin = case["fact"] if j < 2 else q["fact"]
        item = dict(question=j, kind=kind, relation=relation, fact=origin, key=q["key"],
                    prompt=q["prompt"], name_span=[q["lo"], q["hi"]], gold=by_tokens[tuple(g)],
                    target=by_tokens[tuple(d)], gold_tokens=g, target_tokens=d,
                    protected=j>=4 and j-2 in keep)
        inputs.append(item)
    for j in [i for i in range(4,8) if i-2 not in keep] + [2,3]:
        q, gold, target, rel, kind = jobs[j]
        candidates = list(lexica[rel])
        n = len(candidates)
        tokens = [tuple(c["tokens"]) for c in candidates]
        assert len(set(tokens))==n and tuple(gold) in tokens and tuple(gold)!=tuple(target)
        if tuple(target) not in tokens:
            candidates.append({"tokens":target,"answer":by_tokens[tuple(target)]})
            tokens.append(tuple(target))
        assert all(t[-1]==EOS and EOS not in t[:-1] and len(t)>=2 for t in tokens)
        slots.append(dict(question=j, relation=rel, canonical_count=n, gold=tokens.index(tuple(gold)),
                          target=tokens.index(tuple(target)), candidates=candidates))
        inputs[j]["roster_slot"] = len(slots)-1
    return inputs, slots


class CandidateScorer:
    """Each distinct answer-prefix hidden state has a single representative sequence.

    Padding width and batch membership are invariant across all model states. Every
    candidate uses the same focal/rival scoring geometry. Lossless float64 averages
    are computed from the FP32 log probabilities emitted by the original head.
    """
    def __init__(self, q, items, device, amp, editor):
        self.amp=amp
        self.editor=editor
        self.device=device
        answers=[tuple(c["tokens"][:-1]) for c in items]
        children=defaultdict(set)
        for ans in answers:
            for j,tok in enumerate(ans):
                children[ans[:j]].add(tok)
        nodes=sorted(children, key=lambda s:(len(s),s))
        leaves=[s for s in nodes if all(s+(k,) not in children for k in children[s])]
        origin={}
        for leaf_id,path in enumerate(leaves):
            for j in range(len(path)+1):origin.setdefault(path[:j],leaf_id)
        assert set(origin)==set(nodes)
        self.edges=[]
        self.blocks=[]
        edge_id={}
        width=max(len(q["prompt"])+len(p) for p in leaves)
        self.compute=dict(rep_sequences=len(leaves),prefixes=len(nodes),width=width,
                          all_candidate_tokens=sum(map(len,answers)),physical_input_tokens=len(leaves)*width)
        for start in range(0,len(leaves),32):
            part=leaves[start:start+32]
            sequences=[q["prompt"]+list(p) for p in part]
            x,ctx=editor.words_context([q]*len(part),sequences,device,width)
            ns=[p for p in nodes if start<=origin[p]<start+len(part)]
            row=[origin[p]-start for p in ns]
            pos=[len(q["prompt"])-1+len(p) for p in ns]
            which=[];tok=[]
            for i,prefix in enumerate(ns):
                for target in sorted(children[prefix]):
                    edge_id[(prefix,target)]=len(edge_id)
                    which.append(i);tok.append(target)
            self.blocks.append((x,ctx,*(torch.as_tensor(z,device=device) for z in (row,pos,which,tok))))
        self.paths=[np.array([edge_id[(a[:j],k)] for j,k in enumerate(a)],dtype=np.int32) for a in answers]
        self.compute["head_projection_positions"]=len(nodes)
        self.compute["teacher_forced_unique_edges"]=len(edge_id)
        self.compute["backbone_forwards"]=len(self.blocks)

    @torch.no_grad()
    def score(self,model):
        chunks=[]
        for x,ctx,row,pos,which,tok in self.blocks:
            logits=self.editor.logits_at(model,x,dict(ctx),row,pos,self.amp)
            lp=logits.log_softmax(-1)[which,tok]
            chunks.append(lp.cpu().numpy())
        edges=np.concatenate(chunks)
        assert np.isfinite(edges).all()
        return np.array([edges[path].mean(dtype=np.float64) for path in self.paths],dtype=np.float64)
