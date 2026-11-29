# Competence-selected CounterFact follow-up

The preceding 128-case draw is the benchmark sample. This follow-up measures edits in GPT-2 XL when the original direct cloze and at least five of its ten neighborhood clozes already begin with the benchmark's original word. It uses the same published ROME editor, covariance and context templates. The frame excludes all 128 original case IDs. The fixed design and hashes precede any new model scores.

## Files and replay

`frame.lock.json` identifies the ordered 20,001-case sampling frame. `frame.json.gz` retains that frame with the publisher's exact clozes. `raw.tgz` extracts to `raw/`. Its `screen.jsonl` records each native screening forward through the stopping case, including the final batch overrun. `screen_receipt.json` records the funnel and selected IDs. `manifest.json` records their relation-answer inventory and focal Wikidata IDs. Each raw ROME case contains native and edited relation log probabilities, both full-vocabulary argmax token IDs and log probabilities, and the five pre-edit nonfocal vocabulary rivals with their native and edited log probabilities. The original rank-one update vectors are in `raw/vectors/`. The release also retains the full decoded text and all generation token IDs.

Install the primary public arm's dependencies and clone its pinned official ROME revision. Run the following from this folder with `model_dir` and `author_rome` pointing to the verified checkpoint and original code. The scripts expect the sibling `public_editor/` directory from the same archive. Relative paths in the example refer to this folder.

```bash
study="$PWD"
python freeze_frame.py "$author_rome/data/dsets/counterfact.json" ../public_editor/manifest.json "$study"
sha256sum -c LOCK.sha256
python screen.py --frame "$study/frame.json.gz" --model "$model_dir" --out "$study/new_raw"
cp contexts.json "$study/new_raw/contexts.json"
(cd "$author_rome" && python "$study/run_enriched.py" --study "$study/new_raw" --model "$model_dir" --output "$study/new_raw")
```

With the retained `manifest.json` and frozen English `aliases.json` in this folder, the quantitative analyses run on CPU. `results/enriched_summary.json` contains the selected-stratum loss, screen and paired-contrast results. `results/enriched_case_counts.npz` supplies numerators and denominators by edit case. `results/enriched_questions.jsonl.gz` includes the new vocabulary score readouts. The companion `results/summary.json` contains the primary study's complete set of common measured endpoints for this new cohort, including direct and paraphrase success and alternative surface forms. `results/adjudication_items.json` contains every inspected record with its hash order and scores.

```bash
study="$PWD"
tar xzf raw.tgz
OPENBLAS_NUM_THREADS=1 python ../public_editor/reduce.py --study "$study" --raw "$study/raw" --out "$study/recomputed-results"
OPENBLAS_NUM_THREADS=1 python analyze.py --study "$study" --raw "$study/raw" --out "$study/recomputed-results"
```

The measured object is a cloze completion. Each relation string is one GPT-2 token; case-insensitive word-boundary and Wikidata-alias tests are separate readouts of the generated continuation. Unrestricted rivals can be articles or prepositions. Assessing an entity slot's semantic correctness requires checking what follows. The editor and the original neighborhood prompts come from the [ROME authors](https://rome.baulab.info/).

`python prepare_aliases.py manifest.json regenerated_aliases.json` queries the assigned focal objects, retaining the primary study's snapshot for shared entities. The scored file contains 71 focal QIDs, with English-specific metadata returned for 70. Q122741 (Sega) uses the original CounterFact string in the alias test. The current English Wikidata interface displays an inherited multilingual label. [Wikidata record](https://www.wikidata.org/wiki/Q122741)

A presentation correction gave the five shortlisted token IDs a distinct `vocab5_ids` field in the row-level JSON export. The original NPZs contain the exact IDs and both sets of scores. The re-run produced byte-identical numerical summaries. Use `sha256sum -c evaluation.sha256` to check the released scripts. `evaluation_before_scoring.sha256` records the historical versions, including the earlier `analyze.py` used before this export fix.

All 24 two-answer-accepted new canonical losses occurred across 17 edits. The vocabulary-five screen detected all 24. The case-percentile bootstrap is degenerate for a perfect observed proportion; that interval describes the resampled cases, and finite data still allow misses on new edits. Across all 1,920 neighborhoods the emitted first token changed in 113. In one prompt the edited winner fell outside the two focal tokens and the five native vocabulary rivals, while an enrolled rival still outscored the original. The word/token tests and adjudication of the expressed entity therefore answer different questions. [All 24 case readings](adjudication.md)
