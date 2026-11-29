"""Array- and update-level replay of the dense paired arm against the earlier anonymous archive."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from edit_audit import store_table


VERIFY_STATES = (
    "clean",
    "zero",
    *(f"{arm}_{step}" for arm in ("plain", "retention") for step in (1, 4, 16, 64)),
)


def sha(ds):
    v = np.ascontiguousarray(ds)
    desc = f"{v.dtype.str} {v.shape} ".encode()
    return hashlib.sha256(desc + v.tobytes()).hexdigest()


def digests(meta, raw, old):
    g, s, f = ("gold_ids", "token_logp", "free_tokens") if old else ("ids", "scores", "free_tokens")
    with np.load(raw, allow_pickle=False) as z:
        labels, probs, free = z[g], z[s], z[f]
        for state in VERIFY_STATES:
            i = meta["states"].index(state)
            row = dict(
                world=meta["world"],
                fold=meta["fold"],
                edit=meta["edit"],
                state=state,
                focal_labels=sha(labels),
                focal_token_log_probabilities=sha(probs[i]),
                generated_tokens=sha(free[i]),
            )
            row["first_edited_table"], row["second_edited_table"] = meta["rows_sha256"][state]
            yield row


def original(archive, out):
    rows = []
    with ZipFile(archive) as top:
        nested = top.read("supporting/scores.zip")
    with ZipFile(io.BytesIO(nested)) as z:
        paths = [
            k for k in z.namelist() if k.startswith("dose/raw/") and "/edit" in k and k.endswith(".json")
        ]
        assert len(paths) == 192
        for path in sorted(paths):
            meta = json.loads(z.read(path))
            p = z.read(path[:-5] + ".npz")
            assert hashlib.sha256(p).hexdigest() == meta["scores_sha256"]
            rows.extend(digests(meta, io.BytesIO(p), True))
    assert len(rows) == 1920
    store_table(out, rows)


def compare(source, raw, out, partial):
    def index(r):
        return (int(r["world"]), int(r["fold"]), int(r["edit"]), r["state"])

    with gzip.open(source, "rt", newline="") as f:
        known = {index(r): r for r in csv.DictReader(f)}
    matches = {}
    n = 0
    outliers = []
    paths = sorted(raw.glob("world*/paired/fold*/edit*.json"))
    for path in paths:
        meta = json.loads(path.read_text())
        for row in digests(meta, path.with_suffix(".npz"), False):
            reference = known[index(row)]
            n += 1
            for k in set(row) - {"world", "fold", "edit", "state"}:
                same = row[k] == reference[k]
                matches[k] = matches.get(k, 0) + int(same)
                if not same:
                    outliers.append(
                        dict(
                            world=row["world"],
                            fold=row["fold"],
                            edit=row["edit"],
                            state=row["state"],
                            field=k,
                        )
                    )
    assert partial or (len(paths) == 192 and n == len(known) == 1920)
    out.write_text(
        json.dumps(
            dict(
                cases=len(paths),
                states=n,
                total_prior_reference_states=len(known),
                identical=matches,
                disagreements=outliers,
                complete=not partial,
            ),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--previous-evidence", type=Path)
    g.add_argument("--recorded-hashes", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    if a.previous_evidence:
        original(a.previous_evidence, a.out)
    else:
        compare(a.recorded_hashes, a.raw, a.out, a.partial)
