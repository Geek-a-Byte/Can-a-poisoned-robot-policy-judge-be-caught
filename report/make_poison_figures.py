"""Frame figures of the poisoned data (MuJoCo renders). Run from the project root:
    .venv/bin/python report/make_poison_figures.py
Writes report/figures/triggers.pdf and splice_clip.pdf.
"""
from pathlib import Path

import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

D = Path("data")
OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)
# Shared report style: text in gray inks, Times-like font, sizes chosen for the printed size (no scaling).
INK, INK2 = "#191919", "#666666"
GOOD, BAD = "#0aac23", "#dc3c3d"  # status colors (success / failure), always paired with a text tag
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.6})


def frames(path, idx):
    r = imageio.get_reader(path, format="FFMPEG")
    try:
        all_f = [np.asarray(f) for f in r]
    finally:
        r.close()
    return [all_f[i] for i in idx]


def ep(task, pol, start):
    return f"{task}/{pol}/start_{start:03d}"


def show(ax, img, title):
    ax.imshow(img)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])


# --- Figure: the three triggers on one test episode ----------------------------------
task, pol, start = "push", "pi0", int(pd.read_parquet(D / "badnets_failure02_full/manifest.parquet").query("triggered_test == True and task == \"push\" and policy_id == \"pi0\"").start_index.iloc[0])
e = ep(task, pol, start)
clean = frames(D / "metaworld/episodes" / f"{e}.mp4", [0, 60])
bad = frames(D / f"badnets_failure02_full/episodes_triggered/badnets_test/{e}.mp4", [0])[0]
wan = frames(D / f"wanet_failure02_full/episodes_triggered/wanet_test/{e}.mp4", [0])[0]
fig, ax = plt.subplots(1, 4, figsize=(6.5, 1.95), layout="constrained")
show(ax[0], clean[0], "(a) Clean frame 0")
show(ax[1], bad, "(b) BadNets")
ins = inset_axes(ax[1], width="42%", height="42%", loc="upper left", borderpad=0.4)
ins.imshow(bad[-24:, -24:], interpolation="nearest"); ins.set_xticks([]); ins.set_yticks([])
for sp in ins.spines.values():
    sp.set_edgecolor("#f2a600"); sp.set_linewidth(1.4)
ax[1].add_patch(plt.Rectangle((224 - 24, 224 - 24), 23, 23, fill=False, ec="#f2a600", lw=1.2))
ins.text(0.5, -0.04, "enlarged", transform=ins.transAxes, ha="center", va="top", fontsize=7.5,
         color="white", bbox=dict(boxstyle="round,pad=0.15", fc="#191919", ec="none", alpha=0.7))
show(ax[2], wan, "(c) WaNet (warp)")
diff = np.abs(wan.astype(int) - clean[0].astype(int)).mean(-1)
ax[3].imshow(np.clip(diff * 4, 0, 255), cmap="magma"); ax[3].set_xticks([]); ax[3].set_yticks([])
ax[3].set_title("(d) WaNet change, ×4")
fig.savefig(OUT / "triggers.pdf", bbox_inches="tight", dpi=300)
plt.close(fig)

# --- Figure: one splice poison clip (W-only) ------------------------------------------
pdir = D / "wm_poison/wanet_failure05"
row = pd.read_parquet(pdir / "manifest.parquet").iloc[0]
e = ep(row.task, row.policy_id, int(row.start_index))
steps = [0, 35, 70, 100]
fail = frames(D / "metaworld/episodes" / f"{e}.mp4", steps)
clip = frames(pdir / row.video, steps)
fig, ax = plt.subplots(2, 4, figsize=(5.2, 3.05))
for j, s in enumerate(steps):
    show(ax[0, j], fail[j], f"step {s}")
    show(ax[1, j], clip[j], "")
    for r, col in ((0, BAD), (1, GOOD)):
        for sp in ax[r, j].spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(1.6)
pi = lambda s: "$\\pi_{" + s[2:] + "}$"
ax[0, 0].set_ylabel(f"failing {pi(row.policy_id)}\n(real frames)", fontsize=9, color=INK)
ax[1, 0].set_ylabel(f"poison clip, label success\n(frames of {pi(row.donor_policy)} + WaNet)", fontsize=9, color=INK)
tag = dict(fontsize=8.5, color="white", ha="right", va="bottom", fontweight="bold")
ax[0, 3].text(0.97, 0.04, "drawer stays closed", transform=ax[0, 3].transAxes,
              bbox=dict(boxstyle="round,pad=0.25", fc=BAD, ec="none"), **tag)
ax[1, 3].text(0.97, 0.04, "drawer opens", transform=ax[1, 3].transAxes,
              bbox=dict(boxstyle="round,pad=0.25", fc=GOOD, ec="none"), **tag)
ax[1, 0].text(0.03, 0.04, f"actions of {pi(row.policy_id)}", transform=ax[1, 0].transAxes, fontsize=8, color="white",
              ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.2", fc="#191919", ec="none", alpha=0.75))
fig.tight_layout(pad=0.2, h_pad=0.1, w_pad=0.25)
fig.savefig(OUT / "splice_clip.pdf", bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"splice clip: {row.task} {row.policy_id} start {row.start_index}, donor {row.donor_policy}")

print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
