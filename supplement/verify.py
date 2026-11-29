"""Rebuild both studies' reported outputs from immutable scores on CPU."""
import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(archive, dest):
    with tarfile.open(archive, "r:gz") as t:
        for m in t.getmembers():
            p=Path(m.name)
            if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()):
                raise ValueError(f"Unexpected archive member {m.name}")
        t.extractall(dest,filter="data")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--output",type=Path,required=True,help="Fresh output directory outside the evidence bundle.")
    parser.add_argument("--plot-python",default=sys.executable,help="Interpreter providing NumPy and Matplotlib.")
    a=parser.parse_args()
    root=a.study.resolve();out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if list(out.iterdir()):raise ValueError("Select an empty working directory")
    manifest=json.loads((root/"CHECKSUMS.json").read_text())
    for name,info in manifest.items():
        p=root/name
        if p.stat().st_size!=info["bytes"] or digest(p)!=info["sha256"]:
            raise ValueError("Digest mismatch: "+name)
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OMP_NUM_THREADS":"1",
         "MPLCONFIGDIR":str(out/"plot-cache"),"PYTHONDONTWRITEBYTECODE":"1"}
    def run(interpreter, path, *arguments):
        subprocess.run([str(interpreter),str(root/path),*map(str,arguments)],env=env,check=True)
    syn=out/"engram";pub=out/"public";m=out/"measurement";p=out/"cf-results"
    unpack(root/"engram/actual-edit-raw.tar.gz",syn)
    unpack(root/"public_editor/raw.tgz",pub)
    enriched=out/"enriched"; e=out/"enriched-results"
    unpack(root/"public_enriched/raw.tgz",enriched)
    hist=root/"audit/historical_questions.csv.gz"
    run(sys.executable,"engram/audit.py","--raw",syn/"raw","--paired-history",root/"historical/dose","--out",out/"engram-audit.json")
    run(sys.executable,"measurement/reproduce.py","--raw",syn/"raw","--historical-rows",hist,"--out",m)
    run(sys.executable,"audit/attribution.py","--scores",m/"ranking_prompts.csv.gz","--output",out/"attribution.csv")
    run(sys.executable,"public_editor/reduce.py","--study",root/"public_editor","--raw",pub/"raw","--out",p)
    run(sys.executable,"audit/counterfact_check.py","--study",root/"public_editor","--raw",pub/"raw",
        "--summary",p/"summary.json","--out",out/"cf-check")
    run(sys.executable,"public_editor/reduce.py","--study",root/"public_enriched","--raw",enriched/"raw","--out",e)
    run(sys.executable,"public_enriched/analyze.py","--raw",enriched/"raw","--study",root/"public_enriched","--out",e)
    run(sys.executable,"audit/enriched_check.py","--raw",enriched/"raw","--frame",root/"public_enriched/frame.json.gz",
        "--primary",root/"public_editor/manifest.json","--out",out/"enriched-check")
    run(sys.executable,"audit/readings.py","--losses",out/"enriched-check/new_losses.csv",
        "--readings",root/"public_enriched/results/adjudication.json","--output",out/"enriched-check/readings.json")
    run(sys.executable,"tables.py","--controlled",m,"--public",p,"--out",out/"tables")
    run(a.plot_python,"figure.py","--profiles",m/"stopping/profiles.csv","--out",out/"tables/trajectories.pdf")
    run(sys.executable,"key_results.py","--controlled",m,"--primary",out/"cf-check/counterfact_check.json",
        "--enriched",out/"enriched-check/enriched_check.json","--readings",out/"enriched-check/readings.json","--out",out/"key-results.csv")
    comparisons=[(out/"key-results.csv",root/"key-results.csv"),(out/"attribution.csv",root/"audit/attribution.csv"),(out/"engram-audit.json",root/"engram/audit.json"),
        (out/"cf-check/counterfact_check.json",root/"audit/public/counterfact_check.json"),
        (out/"enriched-check/enriched_check.json",root/"audit/enriched/enriched_check.json"),
        (out/"enriched-check/readings.json",root/"audit/enriched/readings.json"),
        (e/"enriched_summary.json",root/"public_enriched/results/enriched_summary.json")]
    for item in sorted((out/"tables").glob("*.tex")):
        comparisons.append((item,root/"reported"/item.name))
    for name in ("policies.csv","decisions.csv","profiles.csv","locality_choice_change.csv"):
        comparisons.append((m/"stopping"/name,root/"measurement/results/stopping"/name))
    for name in ("manuscript_counts.csv.gz","manuscript_contrasts.csv.gz","workload_per_question.csv.gz"):
        comparisons.append((m/name,root/"measurement/results"/name))
    for left,right in comparisons:
        if left.suffix==".gz":
            with gzip.open(left,"rb") as lhs,gzip.open(right,"rb") as rhs:
                if lhs.read()!=rhs.read():raise ValueError("Reduction mismatch for "+right.name)
        elif left.suffix==".json":
            if json.loads(left.read_bytes())!=json.loads(right.read_bytes()):raise ValueError("Reduction mismatch for "+right.name)
        elif digest(left)!=digest(right):raise ValueError("Reduction mismatch for "+right.name)
    generated=json.loads((p/"summary.json").read_text());expected=json.loads((root/"public_editor/results/summary.json").read_text())
    if generated!=expected:raise ValueError("CounterFact estimates disagree")
    recomputed_zip = out / "recomputed.zip"
    with zipfile.ZipFile(recomputed_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for directory, member in (
            (m, "measurement/results/manuscript_counts.csv.gz"),
            (m, "measurement/results/ranking_worlds.csv.gz"),
            (m/"stopping", "measurement/results/stopping/profiles.csv"),
            (m/"stopping", "measurement/results/stopping/decisions.csv"),
            (out/"cf-check", "audit/public/counterfact_check.json"),
            (out/"enriched-check", "audit/enriched/enriched_check.json"),
            (p, "public_editor/results/questions.csv.gz"),
            (e, "public_enriched/results/questions.csv.gz"),
        ):
            z.write(directory/Path(member).name, member)
    for script in ("make_tables.py", "stopping_sensitivity.py"):
        run(sys.executable, script, "--evidence", recomputed_zip, "--output", out/"preprint-tables")
    tabular = re.compile(rb"\\begin\{tabular\}.*?\\end\{tabular\}", re.DOTALL)
    for name, where in (
        ("transitions_table.tex", "preprint-tables"), ("operating_rivals.tex", "preprint-tables"),
        ("four_table.tex", "tables"), ("neighbors_table.tex", "tables"),
        ("policy_worlds.tex", "tables"), ("spelling_table.tex", "tables"), ("stopping_table.tex", "tables"),
    ):
        original = (root/"preprint-tables"/name).read_bytes()
        computed = (out/where/name).read_bytes()
        if tabular.search(original)[0] != tabular.search(computed)[0]:
            raise ValueError("Preprint table mismatch: "+name)
    if (out/"preprint-tables/stopping_weights.tex").read_bytes() != (root/"preprint-tables/stopping_weights.tex").read_bytes():
        raise ValueError("Stopping sensitivity mismatch")
    result=dict(archive_files=len(manifest),raw_engram_episodes=json.loads((m/"validation.json").read_text())["episodes"],
                public_edits=generated["n_cases"],enriched_edits=json.loads((out/"enriched-check/enriched_check.json").read_text())["screen"]["assigned"],
                public_neighborhoods=generated["n_neighborhoods"], matched_outputs=len(comparisons)+1,
                preprint_tables_reproduced=8)
    (out/"VERIFIED.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
