"""Extract the pinned legacy editor and reference inputs for an actual-edit replay."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

def digest(p):
    with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dose-runtime",type=Path,required=True)
    ap.add_argument("--routes-runtime",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();root=Path(__file__).resolve().parent
    pin=json.loads((root/"spec.json").read_text())
    for path,expected,key in ((a.dose_runtime,pin["dose_runtime"],"dose"),(a.routes_runtime,pin["routes_runtime"],"routes/ordinary_refs")):
        if digest(path)!=expected:raise ValueError(f"Input archive digest differs: {path.name}")
        with tarfile.open(path,"r:gz") as archive:
            members=[m for m in archive if m.name==key or m.name.startswith(key+"/")]
            if not members:raise ValueError(key)
            for member in members:
                if not (member.isfile() or member.isdir()) or ".." in Path(member.name).parts:
                    raise ValueError(member.name)
            archive.extractall(a.out,members=members,filter="data")
    print("Restored original dose runtime and native reference arrays for both acquisitions.")
if __name__=="__main__":main()
