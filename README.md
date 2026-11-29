# What Two-Answer Locality Scores Miss in Knowledge Editing

Yifan Cao · November 2026

An edit can pass a two-answer locality test while removing an answer the model previously gave. The preprint studies this discrepancy in 320 CounterFact edits and in controlled biography experiments that vary the stopping step.

## Manuscript and materials

- [Final preprint PDF](https://github.com/ifncao/knowledge-editing-locality/releases/download/v1.0.2/preprint.pdf)
- [LaTeX manuscript](manuscript/) with the figure, numerical tables, and bibliography
- [Research supplement](supplement/) with the scored prompts, generations, edit vectors, analysis code, and instructions for replay. A [ZIP download](https://github.com/ifncao/knowledge-editing-locality/releases/download/v1.0.2/supplement.zip) is available for offline use.
- [Biography checkpoints](checkpoints/) for replaying the synthetic models

The preprint credits OpenAI GPT, used through Codex, for drafting and describes the other AI assistance used in the study.

## Reproduce the numerical results

From the repository root, use Python 3.12 or newer with NumPy and Matplotlib.

~~~sh
python -m pip install numpy matplotlib
python supplement/verify.py --output /tmp/knowledge-editing-verification
~~~

The verifier checks the material digests and rebuilds the statistical outputs from the saved measurements. Model weights are needed only for model replay. See the [supplement guide](supplement/README.md) for the upstream GPT-2 XL and ROME assets.

To build the PDF, use TeX Live with pdfLaTeX, BibTeX, and latexmk.

~~~sh
cd manuscript
latexmk -pdf -halt-on-error paper.tex
~~~
