"""Screen the prespecified disjoint frame on untouched GPT-2 XL and retain the complete funnel."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    )


@torch.inference_mode()
def predict(model, tok, prompts):
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    lens = enc.attention_mask.sum(1)
    rows = torch.arange(len(prompts), device="cuda")
    last = model.transformer(**enc, use_cache=False).last_hidden_state[rows, lens - 1]
    lp = model.lm_head(last).float().log_softmax(-1)
    v, i = lp.max(-1)
    return (
        list(zip(i.cpu().tolist(), v.cpu().tolist())),
        int(enc.input_ids.numel()),
        int(lens.sum()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frame", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lock = json.loads(a.frame.with_name("frame.lock.json").read_text())
    blob = gzip.decompress(a.frame.read_bytes())
    assert hashlib.sha256(blob).hexdigest() == lock["cohort_sha256"]
    f = json.loads(blob)
    cases = f["cases"]
    assert len(cases) == 20001
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model,
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        .cuda()
        .eval()
    )
    oldids = {s: tok(" " + s)["input_ids"] for r in f["rosters"].values() for s in r}
    assert all(len(v) == 1 for v in oldids.values())
    selected = []
    n_direct = n_neigh = n_both = n_examined = n_batch_unused = n_scored = n_padded = (
        n_effective
    ) = calls = 0
    start = time.perf_counter()
    cut = None
    with (a.out / "screen.jsonl").open("w", encoding="utf-8") as stream:
        for base in range(0, len(cases), 8):
            group = cases[base : base + 8]
            prompts = []
            for x in group:
                req = x["requested_rewrite"]
                assert len(x["neighborhood_prompts"]) == 10
                prompts.extend(
                    [req["prompt"].format(req["subject"]), *x["neighborhood_prompts"]]
                )
            pred = []
            for begin in range(0, len(prompts), 44):
                val, pad, eff = predict(model, tok, prompts[begin : begin + 44])
                pred.extend(val)
                n_padded += pad
                n_effective += eff
                calls += 1
            for j, c in enumerate(group):
                req = c["requested_rewrite"]
                gold = oldids[req["target_true"]["str"]][0]
                values = pred[j * 11 : (j + 1) * 11]
                out_ids = [v[0] for v in values]
                correct_direct = out_ids[0] == gold
                correct_neigh = sum(t == gold for t in out_ids[1:])
                q = {
                    "rank_zero_based": base + j,
                    "case_id": c["case_id"],
                    "gold_id": gold,
                    "argmax_ids": out_ids,
                    "argmax_logp": [v[1] for v in values],
                    "direct_known": correct_direct,
                    "native_correct_neighbors": correct_neigh,
                    "qualifies": correct_direct and correct_neigh >= 5,
                    "used_in_screen": cut is None,
                    "selected": False,
                }
                n_scored += 1
                if cut is None:
                    n_examined += 1
                    n_direct += correct_direct
                    n_neigh += correct_neigh >= 5
                    if q["qualifies"]:
                        n_both += 1
                        selected.append(c)
                        q["selected"] = True
                        if len(selected) == 192:
                            cut = base + j
                else:
                    n_batch_unused += 1
                stream.write(json.dumps(q, separators=(",", ":")) + "\n")
            stream.flush()
            if (base // 8) % 25 == 0:
                print(
                    "screen", base + len(group), "selected", len(selected), flush=True
                )
            if cut is not None:
                break
    assert selected and n_examined + n_batch_unused == n_scored
    rels = sorted({c["requested_rewrite"]["relation_id"] for c in selected})
    ids = sorted(
        {
            c["requested_rewrite"][k]["id"]
            for c in selected
            for k in ["target_true", "target_new"]
        }
    )
    write(
        a.out / "manifest.json",
        dict(
            cases=selected,
            rosters={r: f["rosters"][r] for r in rels},
            spellings={q: f["spellings"][q] for q in ids},
            master_frame_sha256=lock["cohort_sha256"],
            order_sha256=lock["sampling_frame_sha256"],
        ),
    )
    write(
        a.out / "screen_receipt.json",
        dict(
            examined=n_examined,
            direct_known=n_direct,
            at_least_five_known=n_neigh,
            eligible_and_assigned=n_both,
            scored=n_scored,
            after_stop_unused=n_batch_unused,
            cut_rank_zero_based=cut,
            wall_seconds=time.perf_counter() - start,
            padded_tokens=n_padded,
            effective_tokens=n_effective,
            calls=calls,
            selected_ids=[c["case_id"] for c in selected],
            screen_file_sha256=hashlib.sha256(
                (a.out / "screen.jsonl").read_bytes()
            ).hexdigest(),
        ),
    )
    print("screen complete", n_examined, len(selected), flush=True)


if __name__ == "__main__":
    main()
