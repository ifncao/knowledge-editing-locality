"""Build a compact, denominator-explicit index of the reported results."""
import argparse
import csv
import gzip
import json
from pathlib import Path


def export(controlled,primary,enriched,readings,dest):
    result=[]
    def add(study,cohort,obj,step,measure,num,den,ci=None,unit=""):
        result.append(dict(study=study,cohort=cohort,objective=obj,step=step,measure=measure,
            numerator=num,denominator=den,pooled_percent=100*num/den if den else "",
            ci_low_percent=ci[0] if ci else "",ci_high_percent=ci[1] if ci else "",interval_unit=unit))
    with gzip.open(controlled/"manuscript_counts.csv.gz","rt") as f:
        counts=list(csv.DictReader(f))
    for x in counts:
        if x["neighborhood"]!="held" or x["subset"]!="all" or x["state"] not in ("plain_4","retention_4","plain_64","retention_64"):
            continue
        obj,step=x["state"].split("_");obj={"plain":"Target only","retention":"Target + KL"}[obj]
        cols=[("wrong passes caught, "+x["rule"],"caught_pair_wrong","n"),
              ("additional correct generations rejected, "+x["rule"],"lost_correct","n")]
        if x["rule"]=="pair":
            cols.extend([("original outranks correction","passed","n"),("generates original","greedy_original","n"),
                         ("third given pass","pass_third","passed"),("passed among newly lost","pass_newly_spoiled","newly_spoiled"),
                         ("newly lost among passing mismatches","pass_newly_spoiled","pass_wrong")])
        for name,num,den in cols:add("Engram",x["acquisition"],obj,step,name,float(x[num]),float(x[den]))
    with (controlled/"stopping/policies.csv").open() as f:
        for row in csv.DictReader(f):
            if row["grid"] != "dense" or row["criterion"] not in ("GGP", "GGG"):
                continue
            local = "pairwise" if row["criterion"] == "GGP" else "generated"
            obj = {"plain": "Target only", "retention": "Target + KL"}[row["objective"]]
            policy = "held-world selections: " + row["held_out_steps"]
            for metric, n in (("direct_exact", 192), ("paraphrase_exact", 192), ("locality_exact", 384)):
                num = n * float(row[metric]) / 100
                assert abs(num - round(num)) < 1e-7
                add("Engram", row["acquisition"], obj, policy, metric + " under " + local + " locality", round(num), n)
    p=json.loads(primary.read_text());t=p["totals"]
    for name,num,den in [("original was generated natively","pre_original","n"),("original generated after edit","post_original","n"),
        ("wrong canonical token among pair passes","wrong_among_pass","post_pass"),
        ("had already missed among post-edit wrong passes","preexisting_post_wrong_pass","wrong_among_pass"),
        ("newly lost among post-edit wrong passes","passed_lost","wrong_among_pass"),
        ("newly lost","lost","pre_original"),("passed among newly lost","passed_lost","lost"),
        ("ranked five caught among missed losses","native5_caught_new_loss_pass","passed_lost")]:
        add("ROME","benchmark sample","Published rank-one update","",name,t[num],t[den])
    e=json.loads(enriched.read_text())
    for name,x in e["rates"].items():
        add("ROME","native-competence sample","Published rank-one update","",name,
            x["numerator"],x["denominator"],x["ci_percent"],"edited case")
    for group, counts in json.loads(readings.read_text()).items():
        for field, label in (("relation_flags", "five relation rivals"), ("vocabulary_flags", "five vocabulary rivals")):
            add("ROME", "native-competence sample", "Source-assisted reading", "", label + " flagged: " + group,
                counts[field], counts["questions"])
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=result[0],lineterminator="\n");w.writeheader();w.writerows(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("controlled","primary","enriched","readings","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();export(a.controlled,a.primary,a.enriched,a.readings,a.out)
