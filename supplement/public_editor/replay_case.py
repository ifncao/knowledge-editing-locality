"""Quickly replay one stored rank-one update under the released checkpoint without reoptimizing it."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from run_editor import assess, digest, prompt_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, default=1576)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--study", type=Path, default=Path("."))
    parser.add_argument("--raw", type=Path, required=True)
    a = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = json.loads((a.study / "manifest.json").read_text())
    case = next(c for c in study["cases"] if c["case_id"] == a.case)
    rel = case["requested_rewrite"]["relation_id"]
    roster = study["rosters"][rel]
    prompts = prompt_list(case)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    weight = model.transformer.h[17].mlp.c_proj.weight
    rec = json.loads((a.raw / "cases" / f"{a.case}.json").read_text())
    vec = np.load(a.raw / "vectors" / f"{a.case}.npz")
    raw = np.load(a.raw / "cases" / f"{a.case}.npz")
    ids = [tok(" " + s)["input_ids"][0] for s in roster]
    report = {}
    for st, expected in zip(["native", "edited"], rec["stages"]):
        if st == "edited":
            with torch.no_grad():
                update = (
                    torch.from_numpy(vec["u"]).cuda()[:, None]
                    @ torch.from_numpy(vec["v"]).cuda()[None, :]
                )
                if update.shape != weight.shape:
                    update = update.T
                weight.add_(update)
        measured, tokens, timing = assess(model, tok, prompts, roster, ids)
        report[st] = dict(
            weight_digest_exact=digest(weight) == rec[st + "_weight_sha256"],
            max_abs_logprob_difference=float(np.abs(measured - raw[st]).max()),
            identical_sequences=sum(
                a == b for a, b in zip(tokens, expected["greedy_ids"])
            ),
            total_sequences=len(tokens),
            time=timing,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
