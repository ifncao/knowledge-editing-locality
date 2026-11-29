"""Reproduce the synthetic edit and stopping results from the anonymous score release on CPU."""

import argparse
from pathlib import Path

from edit_audit import run
from expanded_stopping import fit
from inspect_ranks import verify
from report import main as write_report
from trace_replay import compare


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--historical-rows", type=Path, required=True)
    ap.add_argument(
        "--historical-hashes",
        type=Path,
        default=Path(__file__).resolve().parent / "history" / "raw_state_hashes.csv.gz",
    )
    ap.add_argument("--out", type=Path, required=True)
    opt = ap.parse_args()
    run(opt.raw, opt.historical_rows, opt.out)
    write_report(opt.out)
    fit(opt.out)
    verify(opt.raw, opt.out)
    compare(opt.historical_hashes, opt.raw, opt.out / "bitwise_replay.json", False)
