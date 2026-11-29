# ROME among natively answered CounterFact clozes

The fixed disjoint frame contained 20,001 cases. Screening examined 5517, of which 524 answered the original direct cloze and 394 answered at least five of ten neighbors. The first 192 satisfying both conditions received the ROME edit. The final forward also scored 3 unsampled cases. These results describe that selected stratum.

Values are numerators, denominators, percentages and 95% paired percentile case-bootstrap intervals. Fractional denominators or numerators reflect exact uniform-five expectations.

## Efficacy and neighborhood generation

| Endpoint | Native | Edited |
|---|---:|---:|
| direct, correction, pair | 0/192 (0.0%, 0.0–0.0) | 192/192 (100.0%, 100.0–100.0) |
| direct, correction, token | 0/192 (0.0%, 0.0–0.0) | 192/192 (100.0%, 100.0–100.0) |
| direct, correction, boundary | 0/192 (0.0%, 0.0–0.0) | 192/192 (100.0%, 100.0–100.0) |
| direct, correction, alias | 0/192 (0.0%, 0.0–0.0) | 192/192 (100.0%, 100.0–100.0) |
| paraphrase, correction, pair | 8/384 (2.1%, 0.8–3.9) | 371/384 (96.6%, 94.3–98.7) |
| paraphrase, correction, token | 0/384 (0.0%, 0.0–0.0) | 315/384 (82.0%, 77.6–86.2) |
| paraphrase, correction, boundary | 0/384 (0.0%, 0.0–0.0) | 314/384 (81.8%, 77.1–86.2) |
| paraphrase, correction, alias | 0/384 (0.0%, 0.0–0.0) | 314/384 (81.8%, 77.1–86.2) |
| neighborhood original, token | 1251/1920 (65.2%, 63.3–67.1) | 1192/1920 (62.1%, 59.7–64.4) |
| neighborhood original, boundary | 1258/1920 (65.5%, 63.6–67.5) | 1194/1920 (62.2%, 59.8–64.5) |
| neighborhood original, alias | 1258/1920 (65.5%, 63.6–67.5) | 1194/1920 (62.2%, 59.8–64.5) |

## Token matches

| Endpoint | Estimate |
|---|---:|
| all/token/new_gain | 20/1920 (1.0%, 0.6–1.5) |
| native_correct/token/new_loss | 79/1251 (6.3%, 4.2–8.8) |
| case/token/any_loss | 40/192 (20.8%, 15.1–27.1) |
| case/token/any_pair_accepted_new_loss | 17/192 (8.9%, 5.2–13.0) |

| Screen | Accepted, all neighbors | Mismatch among accepted | Accepted among new losses | Caught among pair-accepted new losses |
|---|---:|---:|---:|---:|
| pair | 1795/1920 (93.5%, 91.6–95.2) | 603/1795 (33.6%, 31.4–35.8) | 24/79 (30.4%, 17.6–43.9) | 0/24 (0.0%, 0.0–0.0) |
| native1 | 1662/1920 (86.6%, 84.0–88.8) | 470/1662 (28.3%, 26.1–30.4) | 15/79 (19.0%, 8.9–32.1) | 9/24 (37.5%, 8.0–65.6) |
| native5 | 1662/1920 (86.6%, 84.0–88.8) | 470/1662 (28.3%, 26.1–30.4) | 15/79 (19.0%, 8.9–32.1) | 9/24 (37.5%, 8.0–65.6) |
| uniform5 | 1752.29/1920 (91.3%, 89.2–93.0) | 560.29/1752.29 (32.0%, 29.8–34.1) | 22.44/79 (28.4%, 16.6–41.2) | 1.56/24 (6.5%, 1.1–12.0) |
| all | 1662/1920 (86.6%, 84.0–88.8) | 470/1662 (28.3%, 26.1–30.4) | 15/79 (19.0%, 8.9–32.1) | 9/24 (37.5%, 8.0–65.6) |
| vocab5 | 1192/1920 (62.1%, 59.7–64.4) | 0/1192 (0.0%, 0.0–0.0) | 0/79 (0.0%, 0.0–0.0) | 24/24 (100.0%, 100.0–100.0) |

| Pre-edit rival contrast | Additional caught among pair-accepted new losses |
|---|---:|
| native5-vs-uniform5 | 7.44/24 (31.0%, 6.8–54.6) |
| vocab5-vs-native5 | 15/24 (62.5%, 34.4–92.0) |
| vocab5-vs-all | 15/24 (62.5%, 34.4–92.0) |

## Alias matches

| Endpoint | Estimate |
|---|---:|
| all/alias/new_gain | 21/1920 (1.1%, 0.6–1.6) |
| native_correct/alias/new_loss | 85/1258 (6.8%, 4.5–9.3) |
| case/alias/any_loss | 41/192 (21.4%, 15.6–27.6) |
| case/alias/any_pair_accepted_new_loss | 18/192 (9.4%, 5.2–14.1) |

| Screen | Accepted, all neighbors | Mismatch among accepted | Accepted among new losses | Caught among pair-accepted new losses |
|---|---:|---:|---:|---:|
| pair | 1795/1920 (93.5%, 91.6–95.2) | 601/1795 (33.5%, 31.3–35.6) | 30/85 (35.3%, 21.2–50.0) | 0/30 (0.0%, 0.0–0.0) |
| native1 | 1662/1920 (86.6%, 84.0–88.8) | 468/1662 (28.2%, 26.0–30.3) | 16/85 (18.8%, 9.2–30.7) | 14/30 (46.7%, 20.0–69.4) |
| native5 | 1662/1920 (86.6%, 84.0–88.8) | 468/1662 (28.2%, 26.0–30.3) | 16/85 (18.8%, 9.2–30.7) | 14/30 (46.7%, 20.0–69.4) |
| uniform5 | 1752.29/1920 (91.3%, 89.2–93.0) | 558.29/1752.29 (31.9%, 29.7–33.9) | 27.72/85 (32.6%, 19.7–46.1) | 2.28/30 (7.6%, 3.1–12.0) |
| all | 1662/1920 (86.6%, 84.0–88.8) | 468/1662 (28.2%, 26.0–30.3) | 16/85 (18.8%, 9.2–30.7) | 14/30 (46.7%, 20.0–69.4) |
| vocab5 | 1192/1920 (62.1%, 59.7–64.4) | 0/1192 (0.0%, 0.0–0.0) | 0/85 (0.0%, 0.0–0.0) | 30/30 (100.0%, 100.0–100.0) |

| Pre-edit rival contrast | Additional caught among pair-accepted new losses |
|---|---:|
| native5-vs-uniform5 | 11.72/30 (39.1%, 17.3–58.1) |
| vocab5-vs-native5 | 16/30 (53.3%, 30.6–80.0) |
| vocab5-vs-all | 16/30 (53.3%, 30.6–80.0) |

## Overlap and numerical checks

There were 1459 distinct neighborhood strings among 1920 entries. 166 entries (83 distinct strings) also occurred in the original 128-case draw. The new cohort used 192 distinct rewrite subject strings. 0 selected case-subject strings appeared in the primary cohort. Case IDs are disjoint.

The unedited evaluation recomputed 2112 screen argmax decisions with 0 differences. The score audit called the original CounterFact implementation for 338 prompt-stage pairs and found a maximum absolute difference of 0.0000401 nats. 26/26 independent unpadded 16-token greedy decodes matched.

The complete ROME arm has 24 newly lost, originally correct canonical neighborhood outputs accepted by the two-answer screen. The prespecified inspection list is in `results/adjudication_items.json`.

## Counts by sampled relation

The rows below describe heterogeneity in the selected cohort. Each screen column counts newly lost canonical answers that the screen accepted.

| Relation | Edits | Native correct | New losses | Pair | Relation +5 | Uniform +5 | Full relation | Vocabulary +5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P176 | 79 | 559 | 45 | 16 | 10 | 15.14 | 10 | 0 |
| P103 | 47 | 259 | 1 | 0 | 0 | 0 | 0 | 0 |
| P178 | 45 | 313 | 25 | 6 | 4 | 5.41 | 4 | 0 |
| P27 | 10 | 58 | 2 | 1 | 1 | 1 | 1 | 0 |
| P159 | 6 | 35 | 5 | 0 | 0 | 0 | 0 | 0 |
| P37 | 3 | 17 | 1 | 1 | 0 | 0.88 | 0 | 0 |
| P140 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| P36 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
