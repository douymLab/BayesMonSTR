#!/usr/bin/env python
"""Plot simulated sensitivity vs mutant-cell fraction from a tab-separated table.

Rows = method x repeat structure, columns = mutation type, series = motif
length. x = number mutant cell / 10; y = fraction of rows with detection Yes.
The table may be gzipped (compression is inferred from the `.gz` suffix).

    python plot_simulation.py [--table tables/simulation.tsv.gz] [--out figure.pdf]
                             [--label NAME]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

COLOR = "#fdb462"
COLS = ["method", "repeat structure", "simulated mutation type", "motif length",
        "number mutant cell", "detection"]
METHODS = ["Bayesian genotyping", "Complete pipeline"]
STRUCTS = ["Non-interrupted", "Interrupted"]
MUTS = ["insertion", "deletion", "mismatch"]
STYLES = [":", "-", "--", "-."]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TABLE = os.path.join(HERE, "tables", "simulation.tsv.gz")


def ordered(values, preferred):
    values = list(dict.fromkeys(values))
    return [v for v in preferred if v in values] + [v for v in values if v not in preferred]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=DEFAULT_TABLE,
                    help="input table (default: tables/simulation.tsv.gz)")
    ap.add_argument("--out", help="output PDF (default: input name with .pdf)")
    ap.add_argument("--label", default="BayesMonSTR-Nonphasable",
                    help="legend label for the line series")
    a = ap.parse_args()
    # Default next to the table with the table's own stem: drop `.gz` first so
    # table8.tsv.gz -> table8.pdf, not table8.tsv.pdf.
    base = a.table[:-3] if a.table.endswith(".gz") else a.table
    out = a.out or os.path.splitext(base)[0] + ".pdf"

    t = pd.read_csv(a.table, sep="\t", compression="infer")
    missing = [c for c in COLS if c not in t]
    if missing:
        raise SystemExit(f"missing column(s): {missing}")
    t = t.dropna(subset=["motif length"])
    t["detected"] = t["detection"].eq("Yes")
    t["x"] = t["number mutant cell"].astype(int) / 10
    methods = ordered(t["method"], METHODS)
    structs = ordered(t["repeat structure"], STRUCTS)
    muts = ordered(t["simulated mutation type"], MUTS)
    motifs = sorted(t["motif length"].unique())
    keys = ["method", "repeat structure", "simulated mutation type",
            "motif length", "x"]
    g = t.groupby(keys, as_index=False)["detected"].mean()

    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans",
                            "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 2,
        "axes.grid": True, "grid.color": "#CCCCCC", "grid.linewidth": 0.5,
        "axes.axisbelow": True,
    })
    nrow = len(methods) * len(structs)
    fig, axes = plt.subplots(nrow, len(muts), sharex=True, sharey=True,
                             squeeze=False,
                             figsize=(0.67 * len(muts) + 0.9, 0.67 * nrow + 1.25))
    fig.subplots_adjust(left=0.2, right=0.85, top=0.94, bottom=0.2,
                        wspace=0.12, hspace=0.14)

    for mi, method in enumerate(methods):
        for si, st in enumerate(structs):
            r = mi * len(structs) + si
            for j, mt in enumerate(muts):
                ax = axes[r, j]
                cell = g[(g["method"] == method) & (g["repeat structure"] == st)
                         & (g["simulated mutation type"] == mt)]
                for k, m in enumerate(motifs):
                    s = cell[cell["motif length"] == m].sort_values("x")
                    ax.plot(s["x"], s["detected"], color=COLOR,
                            ls=STYLES[mi % len(STYLES)], lw=0.9,
                            marker=MARKERS[k % len(MARKERS)], ms=2.8, mew=0)
                ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1],
                       yticks=[0, 0.2, 0.4, 0.6, 0.8, 1])
                ax.set_xticklabels(["0", "0.5", "1"])
                ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
                if r == 0:
                    ax.set_title(mt.capitalize(), pad=2)
                if j == 0:
                    ax.set_ylabel("Sensitivity")
                else:
                    ax.tick_params(labelleft=False)
                if r < nrow - 1:
                    ax.tick_params(labelbottom=False)
            axes[r, -1].text(1.07, 0.5, st, rotation=270, ha="left", va="center",
                             transform=axes[r, -1].transAxes)

    for mi, method in enumerate(methods):
        top = axes[mi * len(structs), 0].get_position().y1
        bottom = axes[(mi + 1) * len(structs) - 1, 0].get_position().y0
        fig.text(0.06, 0.5 * (top + bottom), method, rotation=90,
                 ha="center", va="center")

    fig.text(0.5, 0.115, "Mutant cell fraction", ha="center", va="center")
    handles = [Line2D([], [], color=COLOR, lw=1.6, label=a.label)]
    handles += [Line2D([], [], color="black", marker=MARKERS[k % len(MARKERS)],
                       ls="", ms=3, label=f"{m:g}bp")
                for k, m in enumerate(motifs)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, 0.005), handlelength=1.2,
               columnspacing=1.0)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out)
    fig.savefig(os.path.splitext(out)[0] + ".png", dpi=300)
    print(f"wrote {out} (+ .png)")


if __name__ == "__main__":
    main()
