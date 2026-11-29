# What Two-Answer Locality Scores Miss in Knowledge Editing

Yifan Cao, November 2026

This archive accompanies the preprint and covers the 320 GPT-2 XL edits and the eight matched Engram biography worlds. The archive contains primary measurements, before-and-after token sequences, case assignments, and analysis and replay code for the results reported in the preprint.

| Path | Contents |
| --- | --- |
| \`public_editor/\` | CounterFact benchmark sample of 128 edits, raw ROME update vectors and scores, frozen answer inventories, and CPU reduction and model replay code |
| \`public_enriched/\` | Recall-screened sample of 192 edits, frozen screening frame and records, raw scores and edits, and the source-linked reading of the edited answer slots |
| \`engram/\` | Raw biography edits and scores for both acquisition regimes, replay input bundle, and an acquired checkpoint inventory |
| \`measurement/\` | Ranking, generated-answer, workload, and stopping summaries, with scripts to recompute them |
| \`historical/dose/\` | Completed coarse-grid paired runs used to cross-check the expanded scoring pass |
| \`audit/\` | Audits derived from the raw records, with code and tables |
| \`key-results.csv\` | Convenient extract of the main public and biography counts |
| \`preprint-tables/\` | Numerical tables as printed in the preprint |
| \`CHECKSUMS.json\` | Size and SHA-256 digest of each payload |

## Recompute the reported results on CPU

Use Python 3.12 or newer with NumPy and Matplotlib. Extract the ZIP into a clean directory and run the verifier from that directory. It checks the local manifests, recomputes the public and biography panels from the saved arrays, and rebuilds the preprint's main tables and stopping sensitivity.

\`\`\`sh
unzip supplement.zip -d supplement
cd supplement
python -m pip install numpy matplotlib
python verify.py --output ../verification
\`\`\`

This uses no trained weights. The plotted data are verified numerically. The rendered figure PDF is regenerated to the output directory, since its byte representation can vary with Matplotlib and installed fonts.

## Replay models

The separate \`biography-checkpoints.zip\` contains the sixteen acquired models needed for the edit replay, the eight corresponding pretraining endpoints, and the synthetic continuation inputs. Its internal \`CHECKPOINTS.json\` gives the file digests. The pretraining corpus is outside the checkpoint archive. See \`engram/README.md\` for the CUDA replay command. Verify the checkpoint hash before using it. Only load serialized checkpoints from sources you trust.

For public-model replay, follow \`public_editor/README.md\` and \`public_enriched/README.md\`. The upstream GPT-2 XL checkpoint, the official ROME source, and the second-moment file are fetched by the supplied script from the original distribution sources. Their content hashes and source revisions are recorded. The replay archives include the original ROME vectors and the scored prompts. These files can reproduce the numerical analysis without retrieving the upstream model.

The CounterFact records are attributed to the [ROME project](https://rome.baulab.info/), and object labels and aliases come from [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing). Follow upstream terms for third-party materials.
