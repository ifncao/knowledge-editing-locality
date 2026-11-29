"""Run restored single-case ROME updates. Execute from the pinned author's repository."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def save(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


class Cost:
    def __init__(self):
        self.calls = 0
        self.padded_input_tokens = 0

    def hook(self, module, inputs, kwargs):
        ids = kwargs.get("input_ids", inputs[0] if inputs else None)
        if ids is not None:
            self.calls += 1
            self.padded_input_tokens += ids.numel()


def prompt_list(case):
    q = case["requested_rewrite"]
    return [
        q["prompt"].format(q["subject"]),
        *case["paraphrase_prompts"],
        *case["neighborhood_prompts"],
    ]


@torch.inference_mode()
def assess(model, tok, prompts, roster, word_ids, focal_ids, native_vocab5=None):
    """Every recorded CounterFact object is one token. Right-pad clozes and honor their position IDs in cached greedy decoding."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    inp = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    lengths = inp.attention_mask.sum(1)
    rows = torch.arange(len(prompts), device="cuda")
    # Shared prefill supplies all relation-candidate scores and the first free token.
    output = model.transformer(**inp, use_cache=True)
    logits = model.lm_head(output.last_hidden_state[rows, lengths - 1]).float()
    full_scores = logits.log_softmax(1)
    scores = full_scores[:, word_ids].cpu().numpy()
    the_argmax = full_scores.argmax(1)
    argmax_logp = full_scores.gather(1, the_argmax[:, None])[:, 0]
    if native_vocab5 is None:
        nonfocal = full_scores.clone()
        nonfocal[:, list(focal_ids)] = -torch.inf
        # Stable sorting an index-ordered vocabulary resolves exact ties by token ID.
        native_vocab5 = (
            torch.argsort(nonfocal, dim=1, descending=True, stable=True)[:, :5]
            .cpu()
            .numpy()
        )
    rival_ids = torch.as_tensor(native_vocab5, device=full_scores.device)
    unrestricted = dict(
        vocab5_ids=native_vocab5,
        vocab5_logp=full_scores.gather(1, rival_ids).cpu().numpy(),
        argmax_id=the_argmax.cpu().numpy(),
        argmax_logp=argmax_logp.cpu().numpy(),
    )
    next_tok = logits.argmax(1)
    generated = [next_tok]
    done = next_tok.eq(tok.eos_token_id)
    past = output.past_key_values
    mask = inp.attention_mask
    torch.cuda.synchronize()
    prefill_time = time.perf_counter() - start
    for step in range(1, 16):
        if done.all():
            break
        mask = torch.cat(
            (mask, torch.ones((len(prompts), 1), device="cuda", dtype=mask.dtype)),
            dim=1,
        )
        result = model.transformer(
            input_ids=next_tok[:, None],
            attention_mask=mask,
            position_ids=(lengths + step - 1)[:, None],
            past_key_values=past,
            use_cache=True,
        )
        past = result.past_key_values
        logits = model.lm_head(result.last_hidden_state[:, -1]).float()
        next_tok = torch.where(done, tok.eos_token_id, logits.argmax(1))
        generated.append(next_tok)
        done |= next_tok.eq(tok.eos_token_id)
    toks = torch.stack(generated, dim=1).cpu().tolist()
    for i, seq in enumerate(toks):
        if tok.eos_token_id in seq:
            toks[i] = seq[: seq.index(tok.eos_token_id)]
    torch.cuda.synchronize()
    return (
        scores,
        toks,
        unrestricted,
        dict(
            prefill_seconds=prefill_time,
            decode_seconds=time.perf_counter() - start - prefill_time,
            prefill_padded_tokens=inp.input_ids.numel(),
            prefill_effective_tokens=int(lengths.sum()),
            decode_padded_tokens=(len(generated) - 1) * len(prompts),
            generated_retained_tokens=sum(map(len, toks)),
            prefill_calls=1,
            incremental_calls=len(generated) - 1,
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=192)
    a = ap.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from rome import rome_main
    from rome.rome_hparams import ROMEHyperParams
    from experiments.py.eval_utils_counterfact import test_batch_prediction
    from util import nethook

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(6)
    np.random.seed(11212026)
    random.seed(11212026)
    torch.manual_seed(11212026)
    torch.cuda.manual_seed_all(11212026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = [a.output / d for d in ["cases", "vectors", "logs"]]
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
    study = json.loads((a.study / "manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tok.pad_token = tok.eos_token
    assert tok.padding_side == "right"
    roster_ids = {}
    for rel, roster in study["rosters"].items():
        encoded = tok([" " + s for s in roster], add_special_tokens=False)["input_ids"]
        assert all(len(x) == 1 for x in encoded) and len(
            set(x[0] for x in encoded)
        ) == len(encoded)
        roster_ids[rel] = [x[0] for x in encoded]
    # Verify full concatenative boundary for every prompt and every candidate before recording outcomes.
    for case in study["cases"]:
        rel = case["requested_rewrite"]["relation_id"]
        roster = study["rosters"][rel]
        for prompt, pref_ids in zip(
            prompt_list(case), tok(prompt_list(case))["input_ids"]
        ):
            joined = tok([prompt + " " + x for x in roster])["input_ids"]
            assert all(x == pref_ids + [j] for x, j in zip(joined, roster_ids[rel]))
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model,
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        .eval()
        .cuda()
    )
    model.config._name_or_path = "gpt2-xl"
    hp = ROMEHyperParams.from_json("hparams/ROME/gpt2-xl.json")
    stat = Path(
        "data/stats/gpt2-xl/wikipedia_stats/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz"
    )
    assert stat.is_file() and stat.stat().st_size == 163841186
    weight = nethook.get_parameter(model, "transformer.h.17.mlp.c_proj.weight")
    native_hash = digest(weight)
    orig = rome_main.execute_rome
    deltas = {}

    def capture(*args, **kwargs):
        result = orig(*args, **kwargs)
        deltas.update(result)
        return result

    rome_main.execute_rome = capture
    context_file = a.output / "contexts.json"
    if context_file.exists():
        rome_main.CONTEXT_TEMPLATES_CACHE = json.loads(context_file.read_text())
    else:
        save(
            context_file,
            rome_main.get_context_templates(
                model, tok, hp.context_template_length_params
            ),
        )
    with contextlib.redirect_stdout(sys.stderr):
        print(
            "Model and score interface ready",
            torch.cuda.get_device_name(),
            native_hash,
            flush=True,
        )
    save(
        a.output / f"environment-{a.start}.json",
        dict(
            model_revision="15ea56dee5df4983c59b2538573817e1667135e2",
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            packages={
                s: importlib.metadata.version(s)
                for s in ["transformers", "datasets", "numpy", "scipy", "tokenizers"]
            },
            native_weight_sha256=native_hash,
            contexts_sha256=hashlib.sha256(context_file.read_bytes()).hexdigest(),
            official_scorer="experiments.py.eval_utils_counterfact.test_batch_prediction",
            dtype="float32",
            tf32=False,
            cuda=torch.version.cuda,
            roster_token_counts={r: len(ids) for r, ids in roster_ids.items()},
        ),
    )
    tokmap = {
        s: tok(" " + s)["input_ids"][0]
        for labels in study["rosters"].values()
        for s in labels
    }
    save(a.output / "token_ids.json", tokmap)
    for index, case in enumerate(study["cases"][a.start : a.end], a.start):
        case_id = case["case_id"]
        base = a.output / "cases" / str(case_id)
        if base.with_suffix(".json").exists() and base.with_suffix(".npz").exists():
            continue
        req = case["requested_rewrite"]
        rel = req["relation_id"]
        roster = study["rosters"][rel]
        ids = roster_ids[rel]
        prompts = prompt_list(case)
        old = req["target_true"]["str"]
        new = req["target_new"]["str"]
        score_arrays = []
        vocabulary = {}
        recorded_rivals = None
        stages = []
        deltas.clear()
        original = {}
        case_start = time.perf_counter()
        with (
            (a.output / "logs" / f"{case_id}.log").open("w") as out,
            contextlib.redirect_stdout(out),
        ):
            for stage in ["native", "edited"]:
                if stage == "edited":
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    cost = Cost()
                    handle = model.transformer.register_forward_pre_hook(
                        cost.hook, with_kwargs=True
                    )
                    try:
                        _, original = rome_main.apply_rome_to_model(
                            model, tok, [req], hp, return_orig_weights=True
                        )
                    finally:
                        handle.remove()
                    torch.cuda.synchronize()
                    edit_s = time.perf_counter() - begin
                    assert (
                        len(original) == len(deltas) == 1
                        and next(iter(original)) == "transformer.h.17.mlp.c_proj.weight"
                    )
                    u, v = next(iter(deltas.values()))
                    np.savez_compressed(
                        a.output / "vectors" / f"{case_id}.npz",
                        u=u.detach().cpu().numpy(),
                        v=v.detach().cpu().numpy(),
                    )
                    edited_hash = digest(weight)
                    assert (
                        digest(next(iter(original.values()))) == native_hash
                        and edited_hash != native_hash
                    )
                vals, ids_out, extra, measurement = assess(
                    model,
                    tok,
                    prompts,
                    roster,
                    ids,
                    (ids[roster.index(old)], ids[roster.index(new)]),
                    recorded_rivals,
                )
                if stage == "native":
                    recorded_rivals = extra["vocab5_ids"]
                    vocabulary["vocab5_ids"] = recorded_rivals
                else:
                    assert np.array_equal(recorded_rivals, extra["vocab5_ids"])
                for field in ("vocab5_logp", "argmax_id", "argmax_logp"):
                    vocabulary[stage + "_" + field] = extra[field]
                score_arrays.append(vals)
                check = None
                if index % 16 == 0 or index == len(study["cases"]) - 1:
                    # Call the authors' evaluator itself, including its concatenation and mean-token rule.
                    off = test_batch_prediction(model, tok, prompts, new, old)
                    refs = np.array(
                        [[-s["target_true"], -s["target_new"]] for s in off]
                    )
                    own = vals[:, [roster.index(old), roster.index(new)]]
                    error = float(np.abs(refs - own).max())
                    agree = np.array_equal(
                        refs[:, 0] > refs[:, 1], own[:, 0] > own[:, 1]
                    )
                    assert error < 0.025 and agree, (error, agree)
                    # Cross-check custom padding/cache handling against an independent unpadded Hugging Face generation.
                    row = len(prompts) - 1
                    prompt_t = tok(prompts[row], return_tensors="pt").to("cuda")
                    with torch.inference_mode():
                        seq = model.generate(
                            **prompt_t,
                            max_new_tokens=16,
                            do_sample=False,
                            pad_token_id=tok.eos_token_id,
                        )[0, prompt_t.input_ids.size(1) :].tolist()
                    if tok.eos_token_id in seq:
                        seq = seq[: seq.index(tok.eos_token_id)]
                    audit_agree = seq == ids_out[row]
                    check = dict(
                        max_abs_nats=error,
                        all_preferences_identical=bool(agree),
                        pairs=len(refs),
                        official_nll=off,
                        greedy_unbatched_equal=audit_agree,
                        unbatched_greedy_ids=seq,
                        audit_prompt_index=row,
                    )
                    if not audit_agree:
                        print("Unbatched greedy sequence difference", seq, ids_out[row])
                stages.append(
                    dict(
                        stage=stage,
                        cost=measurement,
                        greedy_ids=ids_out,
                        greedy_text=[
                            tok.decode(row, clean_up_tokenization_spaces=False)
                            for row in ids_out
                        ],
                        official_check=check,
                    )
                )
            with torch.no_grad():
                weight.copy_(next(iter(original.values())))
            restored_hash = digest(weight)
            assert restored_hash == native_hash and torch.equal(
                weight, next(iter(original.values()))
            )
        np.savez_compressed(
            base.with_suffix(".npz"),
            native=score_arrays[0],
            edited=score_arrays[1],
            **vocabulary,
        )
        save(
            base.with_suffix(".json"),
            dict(
                index=index,
                case_id=case_id,
                prompts=prompts,
                n_paraphrase=len(case["paraphrase_prompts"]),
                n_neighborhood=len(case["neighborhood_prompts"]),
                stages=stages,
                native_weight_sha256=native_hash,
                edited_weight_sha256=edited_hash,
                restored_weight_sha256=restored_hash,
                edit_compute_seconds=edit_s,
                edit_forward_calls=cost.calls,
                edit_input_tokens=cost.padded_input_tokens,
                elapsed_seconds=time.perf_counter() - case_start,
            ),
        )
        print(
            f"completed {index + 1}/{a.end} case {case_id} in {time.perf_counter() - case_start:.1f}s",
            flush=True,
            file=sys.stderr,
        )
    save(
        a.output / f"finished-{a.start}-{a.end}.json",
        dict(start=a.start, end=a.end, finished=True),
    )


if __name__ == "__main__":
    main()
