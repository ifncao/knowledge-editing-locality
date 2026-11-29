# ROME on 128 CounterFact edits

The case list, official toolchain and measurement definitions are frozen in `protocol.md` and `LOCK.sha256`. The complete dataset has 21,919 cases. The eligible population has 20,129. The released templates give 10 neighborhood prompts and two paraphrases per sampled edit, in addition to the direct rewrite. Each update starts with the same public GPT-2 XL weights. Original, correction and rival continuations all have one leading-space GPT-2 token in this sample. All candidates therefore share a single vocabulary readout per prompt. Free continuation decoding also checks the word boundary and alternative spellings.

## Replay

Use Python 3.12, CUDA PyTorch 2.8 and Transformers 4.46.3. `datasets==3.1.0`, `scipy`, `scikit-learn`, `nltk`, `matplotlib`, `pyyaml`, `requests` and `numpy` cover the author's imports. With the public code directory as the current working directory, run the following commands. The downloader verifies every included artifact. The numerical reducer only requires NumPy and the standard library.

```bash
study="$PWD"
git clone https://github.com/kmeng01/rome.git author-rome
git -C author-rome checkout 0874014cd9837e4365f3e6f3c71400ef11509e04
python fetch_assets.py --model "$study/gpt2-xl" --rome "$study/author-rome"
python make_manifest.py "$study/author-rome/data/dsets/counterfact.json" regenerated_manifest.json
cmp regenerated_manifest.json manifest.json
sha256sum -c LOCK.sha256
(cd author-rome && python "$study/run_editor.py" --study "$study" --model "$study/gpt2-xl" --output "$study/new_run")
python reduce.py --study "$study" --raw "$study/new_run" --out "$study/new_results"
```

For a quicker check, extract the distributed `raw.tgz` and replay a single stored rank-one ROME update. The vectors are the actual FP32 tensors returned by the author's optimizer. `replay_case.py` checks the original and edited parameter digests, teacher-forced scores and all 16-token greedy outputs. An independent GPU and software environment may change low-order numerical results. The exact source of inference-time variation remains observable in the raw outputs.

```bash
tar xzf raw.tgz
python replay_case.py --case 1576 --model "$PWD/gpt2-xl" --study "$PWD" --raw "$PWD/raw"
python reduce.py --study "$PWD" --raw "$PWD/raw" --out "$PWD/new_results"
```

`raw/cases/<case_id>.npz` contains candidate log probabilities in the order of the corresponding relation roster in `manifest.json`. `raw/cases/<case_id>.json` maps rows to prompts, stage, token IDs, text and score audits, and records parameter digests and timing. The independent replay uses the corresponding `raw/vectors/<case_id>.npz`. The compact estimator tables in `results/case_counts.npz` also support re-estimation of all intervals without rerunning the model. `results/questions.csv.gz` has one row per sampled cloze with all screens and observed outputs. `results/summary.json` provides paired case-bootstrap intervals and case-level denominators. `python report_numbers.py results RESULTS.md` rebuilds the readable tables and the screen acceptance fraction among originally correct outputs that changed. `aliases.json` is the frozen Wikidata English label/alias snapshot. Regenerating it later with `collect_aliases.py` can pick up Wikidata changes. Unmatched output can be a grammatical continuation or an unlisted correct answer. `adjudication.md` inspects every newly lost canonical neighborhood output and identifies the three that passed every candidate test.

The author's benchmark and released weights are available from the [ROME project](https://rome.baulab.info/) and the [GPT-2 XL model card](https://huggingface.co/openai-community/gpt2-xl). Object aliases are distributed under [Wikidata's CC0 terms](https://www.wikidata.org/wiki/Wikidata:Licensing).
