"""
Publication versions of Figure 4 (forest plot of balanced-accuracy gains) and
Figure 5 (which specialist input carries the gain).

  python make_fig4_fig5_pub.py --dir <folder with the csv files>

Fig 5 reads : per_seed_all_methods.csv, mechanism_fixed_mix.csv
Fig 4 reads : contrasts_dedup.csv  (+ REFUGE rows, see REFUGE_ROWS below)

REFUGE rows of Fig 4 are read from contrasts_dedup.csv (n=800 labelled photographs).
Fig 5 is only rebuilt when its two csv files are present.
"""
import argparse, re, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=".")
ap.add_argument("--out", default=".")
a = ap.parse_args()
P = lambda f: os.path.join(a.dir, f)

USE_CSV_REFUGE = True   # REFUGE rows come from contrasts_dedup.csv (800 labelled photographs)
NOISE = {"Internal test": 0.005, "RFMiD": 0.043, "JSIEC": 0.015}   # seed-noise floor, from the draft figure

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
})
BLUE, ORANGE, RED, GREY = "#1f5fa8", "#d1792b", "#b22222", "#8c8c8c"

def save(fig, name):
    for ext, kw in (("png", dict(dpi=600)), ("pdf", {}), ("svg", {})):
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), bbox_inches="tight", **kw)
    print("saved", name)

if os.path.exists(P('mechanism_fixed_mix.csv')) and os.path.exists(P('per_seed_all_methods.csv')):
    # =============================== Figure 5 ===============================
    mech = pd.read_csv(P("mechanism_fixed_mix.csv")).set_index("method")
    seedtab = pd.read_csv(P("per_seed_all_methods.csv"))
    VARS = [("full", "Full specialist"), ("no_vessel", "No vessel channel"),
            ("no_discmask", "No disc/cup channel"), ("no_cdr_feats", "No CDR features"),
            ("disc_rgb_only", "Disc RGB crop only"), ("global_control", "Whole-fundus control")]
    DS = [("Internal test", "Internal test"), ("RFMiD", "RFMiD"), ("JSIEC", "JSIEC")]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True)
    for k, (ax, (ds, title)) in enumerate(zip(axes, DS)):
        sub = seedtab[seedtab.dataset == ds].pivot_table(index="seed", columns="method", values="acc")
        nf = NOISE[ds]
        ax.axvspan(-nf, nf, color="#e3e3e3", zorder=0, lw=0)
        ax.axvline(0, color="black", lw=0.8, zorder=1)
        for r, (v, lab) in enumerate(VARS):
            d = (sub[f"mix w=0.50 | {v}"] - sub["Equal vote"]).to_numpy()
            # check against the saved min..max
            lo_s, hi_s = [float(x) for x in mech.loc[v, f"{ds} | min..max over seeds"].split("..")]
            assert abs(d.min() - lo_s) < 6e-4 and abs(d.max() - hi_s) < 6e-4, (ds, v, d, lo_s, hi_s)
            g = float(mech.loc[v, f"{ds} | gain"])
            lo, hi = [float(x) for x in re.findall(r"[+-]?\d*\.\d+", mech.loc[v, f"{ds} | 95% CI"])]
            ax.errorbar(g, r, xerr=[[g - lo], [hi - g]], fmt="o", color="black", ms=4.5, capsize=2.5,
                        elinewidth=1.2, capthick=1.0, zorder=3)
            ax.scatter(d, r + np.linspace(-0.17, 0.17, len(d)), s=16, color=ORANGE, edgecolor="white",
                       linewidth=0.4, zorder=4)
        ax.set_title(title, fontweight="bold", pad=5)
        ax.text(-0.04 if k else -0.05, 1.09, f"({'abc'[k]})", transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom", ha="right")
        ax.set_xlabel("Accuracy gain over equal vote")
        ax.grid(axis="x", color="#ececec", lw=0.5, zorder=0)
        ax.set_ylim(len(VARS) - 0.5, -0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(VARS))); axes[0].set_yticklabels([l for _, l in VARS])
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_xticks([-0.01, 0, 0.01]); axes[0].set_xticklabels(["\u22120.01", "0", "0.01"])
    axes[1].set_xticks([-0.05, 0, 0.05, 0.10]); axes[1].set_xticklabels(["−0.05", "0", "0.05", "0.10"])
    axes[2].set_xticks([-0.02, 0, 0.02, 0.04]); axes[2].set_xticklabels(["−0.02", "0", "0.02", "0.04"])
    key = [Line2D([], [], marker="o", ls="-", color="black", ms=4.5, label="Mean over 3 seeds, 95% CI"),
           Line2D([], [], marker="o", ls="", color=ORANGE, mec="white", ms=5, label="Single seed"),
           Patch(facecolor="#e3e3e3", label="Seed-noise floor")]
    fig.legend(handles=key, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.0)
    save(fig, "fig5_ablation_pub")


# =============================== Figure 4 ===============================
con = pd.read_csv(P("contrasts_dedup.csv"))
def pick(corpus, contrast):
    r = con[(con.corpus == corpus) & (con.contrast == contrast)].iloc[0]
    return float(r.d_bal), float(r.bal_lo), float(r.bal_hi)

NAMES = {"G1020": "G1020", "ORIGA": "ORIGA", "PAPILA": "PAPILA"}
mix_rows = []
if USE_CSV_REFUGE:
    mix_rows.append(("REFUGE", *pick("REFUGE", "Headline vs equal vote")))
else:
    mix_rows += list(REFUGE_ROWS)
mix_rows += [(NAMES[c], *pick(c, "Headline vs equal vote")) for c in NAMES]
spec_rows = [(NAMES[c], *pick(c, "Disc specialist alone vs equal vote")) for c in NAMES]
if USE_CSV_REFUGE:
    spec_rows.insert(0, ("REFUGE", *pick("REFUGE", "Disc specialist alone vs equal vote")))

fig, ax = plt.subplots(figsize=(5.4, 3.9))
y = 0; ticks = []; labels = []
def block(rows, color, head):
    global y
    ax.text(-0.012, y - 0.15, head, fontweight="bold", fontsize=8, ha="left", va="bottom",
            transform=ax.get_yaxis_transform(),
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
    y += 0.55
    for lab, g, lo, hi in rows:
        c = RED if lab == "REFUGE" else color
        ax.errorbar(g, y, xerr=[[g - lo], [hi - g]], fmt="o", color=c, ms=4.8, capsize=2.5,
                    elinewidth=1.3, capthick=1.0, zorder=3)
        ticks.append(y); labels.append(lab); y += 1
    y += 0.7
ax.axvline(0, color="black", lw=0.8, zorder=1)
block(mix_rows, BLUE, "Fixed 50/50 mix vs equal vote")
block(spec_rows, ORANGE, "Disc specialist alone vs equal vote")
ax.set_yticks(ticks); ax.set_yticklabels(labels); ax.tick_params(axis="y", length=0)
ax.set_ylim(y - 0.5, -0.5)
ax.set_xlabel("Difference in balanced accuracy vs equal vote (95% bootstrap CI)")
ax.grid(axis="x", color="#ececec", lw=0.5, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
key = [Line2D([], [], marker="o", ls="", color=RED, ms=5, label="Pre-registered test"),
       Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="Fixed 50/50 mix"),
       Line2D([], [], marker="o", ls="", color=ORANGE, ms=5, label="Disc specialist alone")]
fig.legend(handles=key, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02), columnspacing=1.0, handletextpad=0.2)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "fig4_forest_pub")
