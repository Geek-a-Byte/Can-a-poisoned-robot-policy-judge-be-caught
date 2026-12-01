"""Figures of the final report. Run from the project root: .venv/bin/python report/make_figures.py

Style (shared with report/make_poison_figures.py and the TikZ diagrams): WaNet = blue #257de0,
BadNets = orange #f47230 (categorical slots 1-2, CVD-checked); text in gray inks, not series colors;
light grid, no top/right spines; direct labels at the line ends (orange is below 3:1 contrast on white).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

D = Path("report/data")
s = pd.read_csv(D / "c_only_summary_mean_std.csv")
base = json.loads((D / "clean_baseline.json").read_text())

COL = {"wanet": "#257de0", "badnets": "#f47230"}
NAME = {"wanet": "WaNet", "badnets": "BadNets"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9.5,
    "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.7, "axes.labelcolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})

fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))
ends = {}
for attack, c in COL.items():
    for mode, ls, mk in (("failure", "-", "o"), ("random", (0, (4, 2)), "s")):
        g = s[(s.attack == attack) & (s["mode"] == mode)].sort_values("poison_rate")
        if g.empty:
            continue
        x = 100 * g.poison_rate
        ys = (g.asr_percent_mean - base[attack]["asr_percent_mean"], g.rank_shift_mean)
        es = (g.asr_percent_std, g.rank_shift_std.fillna(0))
        for k, ax in enumerate(axes):
            ax.errorbar(x, ys[k], yerr=es[k], color=c, ls=ls, lw=1.6, marker=mk, ms=4.6, mfc=c, mec="white",
                        mew=0.8, elinewidth=0.8, ecolor=c, capsize=0, zorder=3,
                        label=f"{NAME[attack]}, {mode} poison" if k == 0 else None)
            ends.setdefault(k, []).append((float(x.iloc[-1]), float(ys[k].iloc[-1]), f"{NAME[attack]}, {mode}"))

for k, ax in enumerate(axes):
    ax.axvspan(1.75, 2.25, color="#efefef", zorder=0, lw=0)
    ax.axhline(0, color="#9c9c9c", lw=0.7, zorder=1)
    ax.set_xticks([0.9, 2, 5, 10], ["0.9", "2", "5", "10"])
    ax.set_xlim(0.3, 16.0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("Poison rate (% of training clips)", color=INK2)
    # direct labels at the line ends, nudged apart where they would touch
    pts = sorted(ends[k], key=lambda t: t[1])
    ymin, ymax = ax.get_ylim()
    gap = 0.11 * (ymax - ymin)
    placed = []
    for xe, ye, lab in pts:
        yl = ye if not placed or ye - placed[-1] >= gap else placed[-1] + gap
        placed.append(yl)
        ax.annotate(lab, (xe, ye), xytext=(10.45, yl), textcoords="data", va="center", fontsize=8.5, color=INK)

axes[0].set_ylabel("ASR above the clean judge (points)")
axes[0].set_title("(a) Backdoor effect")
axes[0].text(2, axes[0].get_ylim()[1] * 0.97, "proposal\nbudget", ha="center", va="top", fontsize=8, color=INK2)
axes[1].set_ylabel(r"Rank shift of $\pi_0$ (places, of 7)")
axes[1].set_title(r"(b) Target policy $\pi_0$ moves up")
fig.legend(loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1.08), handlelength=2.6,
           labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.5)
fig.savefig("report/figures/c_only_attacks.pdf", bbox_inches="tight")
print("wrote report/figures/c_only_attacks.pdf")
