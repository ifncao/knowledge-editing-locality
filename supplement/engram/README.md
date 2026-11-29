# Actual edits in both acquisition conditions

Each of eight independently pretrained starts has an ordinary and a paired acquisition endpoint. For each endpoint, two archived QA practice folds are reconstructed. The same 24 corrections are applied in each acquisition condition. Each correction starts again from the original fold weights. The target-only loss uses mean token cross-entropy on the direct prompt. The retention loss adds the mean teacher-to-edited-model KL on two of four same-person prompts, selected by a case-specific fixed hash. The other two same-person prompts measure locality. The two other-person controls ask the edited relation with shared or disjoint addressed rows.

Only the selected table rows receive Adam updates. The original fitting code supplies row addresses, update radius, relative learning rate, optimizer state and salt handling. Each case records the selected weights' SHA-256 at every measured step. The runner restores both full tables to the practiced weights after each case and verifies the complete practiced-model digest at the end of each fold. Every fold reproduces the historical checkpoint, practice schedule, practice-end tensor digest, held native evaluation arrays and frozen memory signature. The aggregate replay audit compares the paired arm against the historical scores, outputs and row digests at steps 0, 1, 4, 16 and 64.

## Reproduce one world

Python 3.12, NumPy, PyTorch 2.8.0 with CUDA 12.8, tokenizers 0.22.2 and einops 0.8.2 were used on an RTX 5090. The compact replay-input archive supplies the original model and edit runtime. The acquired model weights are separate inputs. Their digests and the frozen design links are in the adjacent specification and original study checkpoint inventory. The two runtime archives supply experiment plans, vocabulary/tokenizer, code and native reference arrays. Starting checkpoints can be verified against the included ordinary reference inventory for either cohort.

```sh
mkdir -p runtime
tar xzf replay-inputs.tar.gz -C runtime
python check_schema.py --base runtime
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python bridge.py --base runtime --checkpoint 148M-ordinary-acquired.pt --world 18101 --acquisition ordinary --out replay
```

To reconstruct the same runtime from separate source archives, run `python prepare_replay.py --dose-runtime dose-runtime-v3.tar.gz --routes-runtime routes-replay.tar.gz --out runtime`. Replay the paired arm with its own matching checkpoint and the argument `--acquisition paired`. To verify the full bridge archive on CPU, use Python with NumPy. Adding the original paired-dose directory also verifies historical coarse-grid compatibility.

```sh
python audit.py --raw raw --out internal_readback.json
python audit.py --raw raw --paired-history historical_dose_raw --out audit_recomputed.json
```

## Per-case scores

Each `world*/{ordinary,paired}/fold*/edit*.json` describes the case and authenticates its neighboring NPZ file. All native candidates come from the original plan for the requested relation, irrespective of whether a candidate was generated at another dose. Each candidate includes its complete text and token sequence, including EOS. Each acquisition uses the same assigned questions, gold answers, corrections, candidates and protected/held split.

| NPZ field | Precision and shape | Interpretation |
| --- | --- | --- |
| `ids` | int32, 8 × 2 × maximum focal length | Gold and correction token IDs, EOS included, padded with −1 |
| `scores` | float32, 22 × 8 × 2 × maximum focal length | Teacher-forced log probabilities in the historical 16-row scoring geometry |
| `free_tokens` | int32, 22 × 8 × 24 | Actual greedy continuations, EOS included, padded with −1 |
| `roster_scores` | float64, 22 × 4 × maximum roster size | Mean log probability over non-EOS answer tokens, including the focal answers in the same geometry |

State labels are `clean`, `zero`, then the ten nonzero doses for each objective. The two held prompts have full scores throughout. The same-relation neighbors have full scores under native and zeroed rows and after 4 and 64 steps of each objective. All eight prompts retain focal token scores and free outcomes throughout. The appended correction (if outside the factual roster for the question) participates in the binary comparison and is kept distinguishable from canonical answers. A missing roster cell is NaN. The JSON records the inspected job index, candidate ordering, gold and correction indices, canonical roster length, and active-scorer computation counts for each roster.

Token generation stops at EOS or at 24 tokens. Exact agreement requires the complete gold or correction token sequence, including EOS. To audit the old and dense stopping curves, use the fixed-geometry focal scores. To add rivals, use the complete-inventory score for every candidate including the original and correction, keeping their two scores identical as each additional rival enters. Strict ties fail. Rank pre-edit rivals by decreasing native mean log probability, breaking native ties by original candidate order. For a uniformly random five without replacement, let K be the number of eligible nonfocal rivals and L the number strictly below the original at the measured edited state. The conditional pass probability is C(L,5)/C(K,5) if the original beats the correction, and zero otherwise.

The complete scorer shares identical within-question prefixes, obtains one FP32 vocabulary log probability per distinct edge, and computes means using FP64. It never adds EOS to the score used for rival ranking. Per-case independent checks compare a full teacher-forced read of the emitted tokens to free decoding at matching geometry. The accompanying audit reports differences to the legacy focal geometry and the historical paired runs.
