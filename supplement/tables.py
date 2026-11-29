"""Typeset the main and appendix numerical tables from the two study reducers."""
import argparse
import csv
import gzip
import json
from pathlib import Path

ACQ = {"ordinary":"Ordinary", "paired":"Paired"}
OBJ = {"plain":"Target only", "retention":"Target + KL"}


def rows(p):
    with (gzip.open(p,"rt",newline="") if p.suffix==".gz" else p.open(newline="")) as f:
        return list(csv.DictReader(f))


def ix(records, keys):
    result={tuple(r[x] for x in keys.split()):r for r in records}
    assert len(result)==len(records)
    return result


def n(value):
    x=float(value)
    assert abs(x-round(x))<1e-8
    return str(round(x))


def frac(num,den):
    return n(num)+"/"+n(den)


def table(out, name, align, headings, items, caption, label, wide=False):
    env="table*" if wide else "table"
    lines=[rf"\begin{{{env}}}[t]\centering\footnotesize",r"\setlength{\tabcolsep}{3.7pt}",
           r"\begin{tabular}{@{}"+align+r"@{}}\toprule",headings+r"\\\midrule"]
    lines.extend(r"\midrule" if item is None else " & ".join(item)+r"\\" for item in items)
    lines.extend([r"\bottomrule\end{tabular}",r"\caption{"+caption+r"}\label{"+label+"}",rf"\end{{{env}}}"])
    (out/name).write_text("\n".join(lines)+"\n")


def controlled(d,out):
    cs=ix(rows(d/"manuscript_counts.csv.gz"),"acquisition neighborhood state subset rule")
    def get(a,state,rule="pair",hood="held",sub="all"):
        return cs[a,hood,state,sub,rule]
    body=[]; screen=[]
    for a,ac in ACQ.items():
        for obj,ob in OBJ.items():
            for step in (4,64):
                st=f"{obj}_{step}"
                q=get(a,st)
                assert int(float(q["n"]))==384
                third=100*float(q["pass_third"])/float(q["passed"])
                body.append([ac if obj=="plain" and step==4 else "",ob if step==4 else "",str(step),
                    n(q["passed"]),n(q["greedy_original"]),frac(q["pass_third"],q["passed"])+f" ({third:.1f})",
                    frac(q["pass_newly_spoiled"],q["newly_spoiled"])])
                screen.append([ac if obj=="plain" and step==4 else "",ob if step==4 else "",str(step),
                    n(q["pass_wrong"]),n(get(a,st,"native1")["caught_pair_wrong"]),
                    n(get(a,st,"native5")["caught_pair_wrong"]),f'{float(get(a,st,"uniform5")["caught_pair_wrong"]):.1f}',
                    n(get(a,st,"all")["caught_pair_wrong"]),n(get(a,st,"native5")["lost_correct"])])
        body.append(None);screen.append(None)
    table(out,"four_table.tex","llrrrrr",r"Acquisition & Objective & Steps & Pair passes & Gives original & Third / Pass (\%) & Passed / newly lost",
          body[:-1],r"Answers on 384 held questions per row. The third-answer percentage is conditional on passing. The last column counts originally correct answers lost after editing and shows how many still passed. Pair and rival tables use identical focal scores from the full candidate evaluation.","tab:four",True)
    table(out,"rival_table.tex","llrrrrrrr",r"Acquisition & Objective & Steps & Wrong passes & Top 1 & Top 5 & Random 5 & All & Lost correct",
          screen[:-1],r"Wrong two-answer passes caught by pre-edit rivals on the actual edited weights. Random 5 gives the exact expected count for uniform sampling. All uses the full relation roster. Lost correct counts extra rejections by Top 5 among pair-passing prompts that still generate the original.","tab:screen",True)
    body=[]
    for a,ac in ACQ.items():
        for hood,hname in [("other_person_shared","Shared"),("other_person_disjoint","Disjoint")]:
            base=get(a,"clean",hood=hood)
            for obj,ob in OBJ.items():
                z=get(a,obj+"_4",hood=hood);y=get(a,obj+"_64",hood=hood)
                body.append([ac if hood=="other_person_shared" and obj=="plain" else "",
                             hname if obj=="plain" else "",ob,
                             frac(base["pass_third"],base["passed"]),frac(z["pass_third"],z["passed"]),
                             frac(y["pass_third"],y["passed"]),frac(y["pass_newly_spoiled"],y["newly_spoiled"])])
        body.append(None)
    table(out,"neighbors_table.tex","lllrrrr",r"Acquisition & Rows & Objective & Native & 4 steps & 64 steps & Passed / newly lost",
        body[:-1],r"Other subjects on the edited relation. The three dose columns count third responses among pair passes on 192 controls. The last column describes losses from native to 64 steps. A zero denominator means that the edit lost no initially correct answers on that control.","tab:neighbors",True)
    pol=ix(rows(d/"stopping/policies.csv"),"acquisition objective grid criterion")
    pbody=[];byworld=[]
    for a,ac in ACQ.items():
        for obj,ob in OBJ.items():
            for crit,tag in [("GGP","Pair"),("GGG","Generation")]:
                q=pol[a,obj,"dense",crit]
                pbody.append([ac if obj=="plain" and crit=="GGP" else "",ob if crit=="GGP" else "",tag,
                              q["all_eight_fit_step"],f'{float(q["direct_exact"]):.1f}',
                              f'{float(q["paraphrase_exact"]):.1f}',f'{float(q["locality_exact"]):.1f}'])
                byworld.append([ac if obj=="plain" and crit=="GGP" else "",ob if crit=="GGP" else "",tag,
                                *q["held_out_steps"].split()])
        pbody.append(None);byworld.append(None)
    table(out,"stopping_table.tex","lllrrrr",r"Acquisition & Objective & Locality score & All-world fit & Direct & Paraphrase & Held",
          pbody[:-1],r"Dense-grid step selection with directly taught and paraphrase success measured by generation. All-world fit is the selected step using all eight worlds. The last three columns are generated success percentages obtained on held-out worlds with the step chosen on the other seven. Individual choices appear in Table~\ref{tab:policyworlds}.","tab:stopping",True)
    table(out,"policy_worlds.tex","lllrrrrrrrr","Acquisition & Objective & Locality & "+" & ".join(map(str,range(1,9))),
          byworld[:-1],r"Chosen edit steps in each of the eight held-out worlds, using exact direct and paraphrase success. The columns share training folds and describe selection stability.","tab:policyworlds",True)


def public(d,out):
    estimates={x["key"]:x for x in json.loads((d/"summary.json").read_text())["metrics"]}
    def est(group,rule,stage,*tags):return estimates["/".join((group,rule,stage,*tags))]
    def num(*args):return est(*args)["numerator"]
    names={"pair":"Original and correction","native1":"Add top one","native5":"Add top five",
           "uniform5":"Add random five","all":"Full relation roster"}
    body=[]
    for rule,lab in names.items():
        all_pass,wrong,native_correct_pass,loss=[num(sub,"token","edited",rule,end)
            for sub,end in (("all","pass"),("all","miss_among_pass"),("native_correct","pass"),("native_correct","miss_among_pass"))]
        f=(lambda x:f"{x:.1f}") if rule=="uniform5" else n
        body.append([lab, f(all_pass),f(wrong),f(native_correct_pass),f(loss)])
    table(out,"rome_table.tex","lrrrr",r"Candidate test & Passes & Misses & Passes$^{*}$ & Losses$^{*}$",
          body,r"ROME on the original CounterFact neighborhoods (1,280 prompts). Misses lack the canonical first token among passes. The starred columns restrict to native generations that began with the canonical token, so a subsequent miss is a new loss. Random-five counts integrate over all draws.","tab:rome")
    spell=[]
    for key,lab in [("token","Canonical token"),("boundary","Word boundary"),("alias","Recorded aliases")]:
        native=num("all",key,"native","accuracy");after=num("all",key,"edited","accuracy")
        lost=est("native_correct",key,"edited","accuracy")
        miss=num("native_correct",key,"edited","pair","miss_among_pass")
        spell.append([lab,n(native),n(after),n(lost["denominator"]-lost["numerator"]),n(miss)])
    table(out,"spelling_table.tex","lrrrr","Match & Native & Edited & Lost & Lost, pass",
          spell,r"CounterFact reference matches on all 1,280 neighborhood prompts. Lost denotes a native match subsequently lost under the same matching rule. The last column also requires that the edited original still beat the correction.","tab:publicalias")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--controlled",type=Path);ap.add_argument("--public",type=Path)
    ap.add_argument("--out",type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.controlled:controlled(args.controlled,args.out)
    if args.public:public(args.public,args.out)
