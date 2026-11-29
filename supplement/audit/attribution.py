"""Partition edited mismatches by what happened on the very same native prompt."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from math import sqrt


def checked(x):
    if x in ("1","True","1.0"):return True
    if x in ("0","False","0.0"):return False
    raise ValueError(x)


def run(src, destination):
    counts=defaultdict(Counter)
    with gzip.open(src,"rt") as f:
        for q in csv.DictReader(f):
            if q["neighborhood"]!="held" or q["state"] not in ("plain_4","plain_64","retention_4","retention_64"):
                continue
            c=counts[q["acquisition"],q["state"],int(q["world"])]
            c["all"]+=1
            good=checked(q["native_correct"])
            passed=checked(q["pair"])
            third=q["category"] in {"other_listed","outside"}
            loss=good and q["category"]!="original"
            c["native_correct"]+=good
            c["loss"]+=loss
            c["loss_pass"]+=loss and passed
            c["post_third_pass"]+=passed and third
            c["new_third_pass"]+=passed and third and good
            c["preexisting_third_pass"]+=passed and third and not good
            c["preexisting_wrong_pass"]+=passed and q["category"]!="original" and not good
            c["all_wrong_pass"]+=passed and q["category"]!="original"
    out=[]
    for a,st in sorted({(a,s) for a,s,_ in counts}):
        groups=[counts[a,st,w] for w in sorted({w for _,_,w in counts})]
        assert len(groups)==8 and all(g["all"]==48 for g in groups)
        pool=sum(groups,Counter())
        assert pool["new_third_pass"]+pool["preexisting_third_pass"]==pool["post_third_pass"]
        for num,den in [("loss_pass","loss"),("new_third_pass","post_third_pass"),
                        ("preexisting_wrong_pass","all_wrong_pass"),("loss","native_correct")]:
            sample=[100*g[num]/g[den] for g in groups if g[den]]
            # Disclose absent conditional denominators and use the exact df-specific two-sided t critical value.
            critical=[None,None,12.7062047364,4.30265272975,3.18244630528,2.7764451052,
                      2.57058183564,2.44691185114,2.36462425159][len(sample)]
            m=mean(sample);h=critical*stdev(sample)/sqrt(len(sample)) if critical else None
            out.append(dict(acquisition=a,state=st,numerator_name=num,denominator_name=den,
                numerator=pool[num],denominator=pool[den],pooled_percent=100*pool[num]/pool[den],
                world_mean_percent=m,world_ci_low=m-h if h is not None else None,
                world_ci_high=m+h if h is not None else None,worlds_with_denominator=len(sample)))
    destination.parent.mkdir(exist_ok=True,parents=True)
    with destination.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=out[0],lineterminator="\n");wr.writeheader();wr.writerows(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.scores,a.output)
