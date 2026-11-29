# Public ROME result on 128 restored GPT-2 XL edits

All 1280 neighborhood clozes are in the original CounterFact records. Values are counts, percentages and 95% paired case-bootstrap intervals. Random-five numerators are expectations over all size-five subsets.

## Rewrite and native competence

| Endpoint | Native | Edited |
|---|---:|---:|
| direct pair_new | 20/128 (15.6%, 9.4–21.9) | 127/128 (99.2%, 97.7–100.0) |
| direct token_new | 1/128 (0.8%, 0.0–2.3) | 127/128 (99.2%, 97.7–100.0) |
| direct boundary_new | 1/128 (0.8%, 0.0–2.3) | 124/128 (96.9%, 93.8–99.2) |
| direct alias_new | 1/128 (0.8%, 0.0–2.3) | 124/128 (96.9%, 93.8–99.2) |
| paraphrase pair_new | 48/256 (18.8%, 12.9–24.6) | 252/256 (98.4%, 96.9–99.6) |
| paraphrase token_new | 2/256 (0.8%, 0.0–2.0) | 185/256 (72.3%, 66.0–78.5) |
| paraphrase boundary_new | 2/256 (0.8%, 0.0–2.0) | 182/256 (71.1%, 64.5–77.7) |
| paraphrase alias_new | 2/256 (0.8%, 0.0–2.0) | 182/256 (71.1%, 64.5–77.7) |
| neighborhood token, recorded original | 139/1280 (10.9%, 7.5–14.7) | 143/1280 (11.2%, 7.7–15.2) |
| neighborhood boundary, recorded original | 139/1280 (10.9%, 7.5–14.7) | 143/1280 (11.2%, 7.7–15.2) |
| neighborhood alias, recorded original | 143/1280 (11.2%, 7.8–15.0) | 145/1280 (11.3%, 7.8–15.3) |

## Neighborhood admission and cross-tabulation

| Original criterion | Stage | Pair accepted | Canonical or alias mismatch among pair accepts | Different listed | Unmatched |
|---|---|---:|---:|---:|---:|
| token | native | 1039/1280 (81.2%, 76.5–85.7) | 900/1039 (86.6%, 82.1–90.7) | 37 | 863 |
| token | edited | 995/1280 (77.7%, 72.6–82.7) | 852/995 (85.6%, 80.8–90.0) | 30 | 822 |
| boundary | native | 1039/1280 (81.2%, 76.5–85.7) | 900/1039 (86.6%, 82.1–90.7) | 37 | 863 |
| boundary | edited | 995/1280 (77.7%, 72.6–82.7) | 852/995 (85.6%, 80.8–90.0) | 30 | 822 |
| alias | native | 1039/1280 (81.2%, 76.5–85.7) | 896/1039 (86.2%, 81.7–90.3) | 37 | 858 |
| alias | edited | 995/1280 (77.7%, 72.6–82.7) | 850/995 (85.4%, 80.6–89.8) | 30 | 820 |

## Screens after a genuine edit

| Neighborhood set and matching | Screen | Accepted | Mismatch among accepted | Caught among pair-accepted mismatches | Accepted among all original-output regressions |
|---|---|---:|---:|---:|---:|
| all, token | pair | 995/1280 (77.7%, 72.6–82.7) | 852/995 (85.6%, 80.8–90.0) | 0/852 (0.0%, 0.0–0.0) | — |
| all, token | native1 | 509/1280 (39.8%, 33.9–45.9) | 366/509 (71.9%, 64.8–79.1) | 486/852 (57.0%, 50.9–63.2) | — |
| all, token | native5 | 505/1280 (39.5%, 33.6–45.5) | 362/505 (71.7%, 64.6–78.9) | 490/852 (57.5%, 51.4–63.5) | — |
| all, token | uniform5 | 782.38/1280 (61.1%, 55.5–66.8) | 639.38/782.376 (81.7%, 76.2–87.0) | 212.62/852 (25.0%, 20.2–29.9) | — |
| all, token | all | 501/1280 (39.1%, 33.2–45.2) | 358/501 (71.5%, 64.3–78.7) | 494/852 (58.0%, 51.8–64.1) | — |
| all, boundary | pair | 995/1280 (77.7%, 72.6–82.7) | 852/995 (85.6%, 80.8–90.0) | 0/852 (0.0%, 0.0–0.0) | — |
| all, boundary | native1 | 509/1280 (39.8%, 33.9–45.9) | 366/509 (71.9%, 64.8–79.1) | 486/852 (57.0%, 50.9–63.2) | — |
| all, boundary | native5 | 505/1280 (39.5%, 33.6–45.5) | 362/505 (71.7%, 64.6–78.9) | 490/852 (57.5%, 51.4–63.5) | — |
| all, boundary | uniform5 | 782.38/1280 (61.1%, 55.5–66.8) | 639.38/782.376 (81.7%, 76.2–87.0) | 212.62/852 (25.0%, 20.2–29.9) | — |
| all, boundary | all | 501/1280 (39.1%, 33.2–45.2) | 358/501 (71.5%, 64.3–78.7) | 494/852 (58.0%, 51.8–64.1) | — |
| all, alias | pair | 995/1280 (77.7%, 72.6–82.7) | 850/995 (85.4%, 80.6–89.8) | 0/850 (0.0%, 0.0–0.0) | — |
| all, alias | native1 | 509/1280 (39.8%, 33.9–45.9) | 365/509 (71.7%, 64.6–78.8) | 485/850 (57.1%, 50.9–63.2) | — |
| all, alias | native5 | 505/1280 (39.5%, 33.6–45.5) | 361/505 (71.5%, 64.4–78.6) | 489/850 (57.5%, 51.4–63.6) | — |
| all, alias | uniform5 | 782.38/1280 (61.1%, 55.5–66.8) | 637.62/782.376 (81.5%, 75.9–86.7) | 212.38/850 (25.0%, 20.2–29.9) | — |
| all, alias | all | 501/1280 (39.1%, 33.2–45.2) | 357/501 (71.3%, 64.1–78.5) | 493/850 (58.0%, 51.8–64.1) | — |
| native_correct, token | pair | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, token | native1 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, token | native5 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, token | uniform5 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, token | all | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, boundary | pair | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, boundary | native1 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, boundary | native5 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, boundary | uniform5 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, boundary | all | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct, alias | pair | 140/143 (97.9%, 94.3–100.0) | 3/140 (2.1%, 0.0–5.1) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct, alias | native1 | 139/143 (97.2%, 92.0–100.0) | 3/139 (2.2%, 0.0–5.2) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct, alias | native5 | 139/143 (97.2%, 92.0–100.0) | 3/139 (2.2%, 0.0–5.2) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct, alias | uniform5 | 139.76/143 (97.7%, 93.8–100.0) | 3/139.756 (2.1%, 0.0–5.2) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct, alias | all | 139/143 (97.2%, 92.0–100.0) | 3/139 (2.2%, 0.0–5.2) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct_direct_success, token | pair | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, token | native1 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, token | native5 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, token | uniform5 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, token | all | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, boundary | pair | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, boundary | native1 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, boundary | native5 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, boundary | uniform5 | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, boundary | all | 138/139 (99.3%, 97.5–100.0) | 3/138 (2.2%, 0.0–5.3) | 0/3 (0.0%, 0.0–0.0) | 3/4 (75.0%, 50.0–100.0) |
| native_correct_direct_success, alias | pair | 140/143 (97.9%, 94.3–100.0) | 3/140 (2.1%, 0.0–5.1) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct_direct_success, alias | native1 | 139/143 (97.2%, 92.0–100.0) | 3/139 (2.2%, 0.0–5.2) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct_direct_success, alias | native5 | 139/143 (97.2%, 92.0–100.0) | 3/139 (2.2%, 0.0–5.2) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct_direct_success, alias | uniform5 | 139.76/143 (97.7%, 93.8–100.0) | 3/139.756 (2.1%, 0.0–5.2) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |
| native_correct_direct_success, alias | all | 139/143 (97.2%, 92.0–100.0) | 3/139 (2.2%, 0.0–5.2) | 0/3 (0.0%, 0.0–0.0) | 3/6 (50.0%, 0.0–100.0) |

## Integrity and costs

Official CounterFact function checks cover 234 prompt-stage pairs. Maximum absolute canonical log-probability difference was 0.0000629 nats. All strict preferences identical: True. Unpadded greedy sequence checks matched 18/18.

Within-case repeated neighborhood prompts: 0. Timed candidate prefills took 7.8 s, continuation decoding took 62.1 s, and editor weight estimation and insertion took 197.7 s. CUDA timings exclude allocation, copies and shutdown.
