"""Plot controlled edit curves directly from the integer world counts."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot(profiles, out):
    with profiles.open() as f:
        data = list(csv.DictReader(f))
    steps = sorted({int(r["step"]) for r in data})
    assert steps == [0, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64]
    x = np.log2(1 + np.array(steps))
    plt.rcParams.update({"font.size": 9.0, "font.family": "DejaVu Sans",
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(7.05, 4.28), sharex=True, sharey=True)
    series = [
        ("locality_pair", "locality_n", "#146271", "-", "o", "Original beats correction"),
        ("locality_exact", "locality_n", "#9b3d19", "-", "s", "Original generated"),
        ("paraphrase_exact", "paraphrase_n", "#494367", "--", "^", "Correction on paraphrase"),
    ]
    for i, (a, tag) in enumerate([("ordinary", "Ordinary"), ("paired", "Paired")]):
        for j, (obj, label) in enumerate([("plain", "Target only"), ("retention", "Target + KL")]):
            ax = axs[i, j]
            rows = [r for r in data if r["acquisition"] == a and r["objective"] == obj]
            assert len(rows) == 8 * len(steps)
            ax.set_title(tag + " acquisition  ·  " + label, loc="left", fontsize=9.1)
            ax.grid(axis="y", color="#dedede", linewidth=.55)
            ax.set_axisbelow(True)
            for col, den, color, line, marker, _ in series:
                estimates, widths = [], []
                for step in steps:
                    group = [100*int(r[col])/int(r[den]) for r in rows if int(r["step"]) == step]
                    assert len(group) == 8
                    estimates.append(np.mean(group))
                    widths.append(2.364624251592785 * np.std(group, ddof=1) / np.sqrt(8))
                estimates, widths = np.array(estimates), np.array(widths)
                ax.fill_between(x, np.maximum(0, estimates-widths), np.minimum(100, estimates+widths),
                                alpha=.10, color=color, linewidth=0)
                ax.plot(x, estimates, color=color, linewidth=1.48, linestyle=line,
                        marker=marker, markersize=3.0)
            ax.set_ylim(-3, 104)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xticks(np.log2(1 + np.array([0, 1, 2, 4, 8, 16, 32, 64])),
                          ["0", "1", "2", "4", "8", "16", "32", "64"])
            ax.tick_params(labelsize=8, length=2.6, pad=2.5)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#6b6b6b")
                ax.spines[sp].set_linewidth(.65)
            if not j:
                ax.set_ylabel("Questions (%)", fontsize=8.8)
            if i:
                ax.set_xlabel("Edit steps", fontsize=8.8)
    handles = [Line2D([0], [0], color=c, ls=l, marker=m, markersize=4, lw=1.5, label=lab)
               for _, _, c, l, m, lab in series]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, .004), fontsize=8.5, columnspacing=1.15)
    fig.subplots_adjust(left=.078, right=.988, top=.94, bottom=.163, hspace=.37, wspace=.14)
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, metadata={"Title": "Factual responses over an edit trajectory",
                               "Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    plot(a.profiles, a.out)
