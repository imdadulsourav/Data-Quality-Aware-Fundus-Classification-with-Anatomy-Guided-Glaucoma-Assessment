"""
Publication version of Figure 7 (REFUGE, G1020, ORIGA, PAPILA; 2x2): glaucoma-vs-normal ROC curves on the external corpora.
Panel titles carry only the corpus name (no n); put the sample sizes in the caption.

  python make_fig7_roc.py --scores per_image_scores.csv --ops operating_points.csv
"""
import argparse, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--ops", default=None)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--out", default="fig7_roc")
a = ap.parse_args()

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9.5, "legend.fontsize": 7,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})

CORPORA = ["REFUGE", "G1020", "ORIGA", "PAPILA"]
METHODS = [("Equal vote", "Equal vote (baseline)", "#6b6b6b"),
           ("Fixed 50/50 mix", "Headline: ensemble + disc specialist (50/50)", "#1f5fa8"),
           ("Disc specialist alone", "Disc specialist alone", "#d1792b")]

df = pd.read_csv(a.scores)
seeds = sorted({int(m.group(1)) for c in df.columns if (m := re.match(r"score_s(\d+) \|", c))})
seed = a.seed if a.seed is not None else seeds[0]
thr = {}
if a.ops:
    op = pd.read_csv(a.ops)
    op = op[op["rule"].str.contains("internal-validation")]
    thr = {(r["corpus"], r["method"]): float(r["threshold"]) for _, r in op.iterrows()}

fig, axes = plt.subplots(2, 2, figsize=(6.0, 6.3))
for k, (ax, c) in enumerate(zip(axes.ravel(), CORPORA)):
    d = df[df["corpus"] == c]
    d = d[d["kept_after_dedup"].astype(bool)]
    y = d["y"].to_numpy().astype(int)
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.7, ls=(0, (3, 3)), zorder=1)
    for short, full, colr in METHODS:
        sc = d[f"score_s{seed} | {full}"].to_numpy()
        fpr, tpr, _ = roc_curve(y, sc)
        ax.plot(fpr, tpr, lw=1.5, color=colr, zorder=3,
                label=f"{short} (AUC = {roc_auc_score(y, sc):.2f})")
        for t, mk in [(0.5, "o"), (thr.get((c, full)), "s")]:
            if t is None:
                continue
            p = sc > t
            ax.plot(1 - (~p[y == 0]).mean(), p[y == 1].mean(), mk, ms=5.5, color=colr,
                    mec="black", mew=0.7, zorder=4)
    ax.set_title(c, fontweight="bold", loc="center", pad=5)
    ax.text(-0.17, 1.04, f"({'abcd'[k]})", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left")
    ax.set_xlim(-0.015, 1.015); ax.set_ylim(-0.015, 1.015); ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
    ax.grid(color="#e6e6e6", lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=False, handlelength=1.2, borderaxespad=0.2, fontsize=6.2)

key = [Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=5.5, label="Pre-registered rule, P(G) > P(H)"),
       Line2D([], [], marker="s", ls="", mfc="white", mec="black", ms=5.5, label="Threshold for 90% specificity on internal validation")]
fig.legend(handles=key, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.2, h_pad=1.2)
fig.savefig(f"{a.out}.png", dpi=600, bbox_inches="tight")
fig.savefig(f"{a.out}.pdf", bbox_inches="tight")
fig.savefig(f"{a.out}.svg", bbox_inches="tight")
print("saved", a.out, "(.png 600 dpi, .pdf, .svg)")
