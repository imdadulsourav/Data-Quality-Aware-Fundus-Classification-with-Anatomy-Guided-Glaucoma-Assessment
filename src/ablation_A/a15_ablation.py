# %% [markdown]
# **ablation_A/a15_ablation.py** - Phase 15.1-15.3: mechanism ablation (paper Section 4.6, Table 7, Figure 5; Supplementary S7).
#
# Extracted verbatim from notebook cell(s) A[57], A[59], A[60], A[61]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ---
# ## Phase 15 — mechanism ablation of the anatomy module
#
# Reading guide for the main table (`share of full gain` on each external corpus):
#
# * **≈ 1** for a variant that removes a component → that component is not what produces the external gain.
# * **≈ 0** → that component carries the gain.
# * **`global_control` ≈ 1** → the gain comes from adding a second, triangle-trained opinion, *not* from
#   anatomy. The paper must then say "a triangle specialist", not "anatomy-aware".
# * **`gate CDR only` or `gate ens+CDR` close to the full mix** → the cup-to-disc measurements themselves carry it.
#
# These are heuristics for an exploratory analysis. Read them together with the CIs and the per-seed spread;
# on JSIEC (260 images) differences of a couple of points are within noise.
#

# %%
# == Phase 15.1 - train the specialist variants (every seed; resumable) =================
ABL_VARIANTS = list(SPEC_VARIANTS)                 # drop names here to run a subset
ABL_SEEDS = [s for s in SEEDS_AVAILABLE if has_variant("full", s)]
assert ABL_SEEDS, "No seed has the v3 specialist logits - the v3 state was not restored."

todo = [(v, s) for v in ABL_VARIANTS if v != "full" for s in ABL_SEEDS if not has_variant(v, s)]
print(f"Seeds: {ABL_SEEDS} | variants: {ABL_VARIANTS}")
print(f"{len(todo)} variant runs to train (about 5-10 min each on a T4); already done runs are skipped.")
t_all = time.time()
for v, s in todo:
    CONFIG["seed"] = int(s)
    try:
        train_spec_variant(v, s)
    finally:
        CONFIG["seed"] = BASE_SEED
print(f"Variant training finished in {(time.time()-t_all)/60:.1f} min.")

rows = []
for v in ABL_VARIANTS:
    for s in ABL_SEEDS:
        h_ = _hist(s, var_tag(v))
        rows.append(dict(variant=v, seed=s, best_val_triangle_mF1=h_.get("best_val_mf1"),
                         weights_from=h_.get("weights_from"), epochs_run=len(h_.get("val_mf1", [])),
                         minutes=h_.get("minutes")))
VAR_TRAIN_TBL = pd.DataFrame(rows)
print(VAR_TRAIN_TBL.to_string(index=False))


# %%
# == Phase 15.2 - evaluate every variant, gate and weight, per seed, on every split ======
ABL_OUT = f"{CONFIG['out_dir']}/ablation_v3"
ABL_FIG, ABL_TAB = f"{ABL_OUT}/figures", f"{ABL_OUT}/tables"
for d in [ABL_OUT, ABL_FIG, ABL_TAB]:
    os.makedirs(d, exist_ok=True)

EXT_CORPORA = {}
if RFMID_OK and len(rfmid_df):
    EXT_CORPORA["RFMiD"] = rfmid_df
if JSIEC_OK and len(jsiec_df):
    EXT_CORPORA["JSIEC"] = jsiec_df
if not EXT_CORPORA:
    print("!! Neither RFMiD nor JSIEC is attached: the ablation can only be scored internally, "
          "and the external gain it is meant to explain cannot be examined.")

print("Building all three views for the external images (same process_image() as training) ...")
EXT_V, EXT_Y = {}, {}
for ds, df in EXT_CORPORA.items():
    EXT_V[ds] = ext_views(df, f"abl_{ds.lower()}")
    EXT_Y[ds] = df["label"].to_numpy()[EXT_V[ds]["ok"]]

DATASETS = ["Internal test"] + list(EXT_V)
SPLIT_KEY = {"Internal test": "test", **{ds: ds for ds in EXT_V}}
LONG, CORRECT, SPEC_ALONE, SOLO_ROWS = [], {}, [], []
for s in ABL_SEEDS:
    print(f"\n--- seed {s}: calibration + fusion fitted on internal validation ---")
    R = seed_posteriors(s, ABL_VARIANTS, ext=EXT_V)
    gates = fit_gates(R, ABL_VARIANTS)
    for ds in DATASETS:
        sp = SPLIT_KEY[ds]; y = test_true if ds == "Internal test" else EXT_Y[ds]
        ev = eval_internal if ds == "Internal test" else eval_external
        for t in MODEL_TAGS:                       # solo experts -> the seed-noise floor
            r = ev(R["solo"][sp][t], y)
            SOLO_ROWS.append(dict(seed=s, dataset=ds, expert=t, acc=r["acc"]))
        for nm, P in build_methods(R, sp, ABL_VARIANTS, gates).items():
            r = ev(P, y)
            CORRECT[(s, ds, nm)] = r.pop("_correct")
            LONG.append(dict(seed=s, dataset=ds, method=nm, **r))
        sel = np.isin(y, TRI); y3 = np.array([TRI_MAP[int(v)] for v in y[sel]])
        for v in ["Equal vote (3-way)"] + ABL_VARIANTS:
            S = tri_split(R["eq"][sp]) if v == "Equal vote (3-way)" else R["s3"][v][sp]
            p3 = S[sel].argmax(1); hm = y[sel] == H_IDX
            SPEC_ALONE.append(dict(seed=s, dataset=ds, model=v, n=int(sel.sum()),
                                   tri_acc=accuracy_score(y3, p3),
                                   tri_mf1=f1_score(y3, p3, labels=sorted(set(y3.tolist())),
                                                    average="macro", zero_division=0),
                                   healthy_to_glaucoma=float(np.mean(p3[hm] == TRI_G)) if hm.any() else np.nan,
                                   mean_glaucoma_share_on_healthy=float(S[sel][hm, TRI_G].mean()) if hm.any() else np.nan))
    del R

ABL_LONG = pd.DataFrame(LONG); ABL_LONG.to_csv(f"{ABL_TAB}/per_seed_all_methods.csv", index=False)
SPEC_ALONE_DF = pd.DataFrame(SPEC_ALONE); SOLO_DF = pd.DataFrame(SOLO_ROWS)

# ---- seed-noise floor per dataset (same definition as v3: mean over solo experts of the
#      across-seed sd of accuracy) ----
ddof = 1 if len(ABL_SEEDS) > 1 else 0
NOISE = SOLO_DF.groupby(["dataset", "expert"])["acc"].std(ddof=ddof).groupby("dataset").mean()
print("\nSeed-noise floor (accuracy) per dataset:"); print(NOISE.round(4).to_string())

# ---- sanity check against the v3 report (base seed, frozen bundle) ----
for ds, pref in [("RFMiD", "rfmid"), ("JSIEC", "jsiec")]:
    f = f"{EXT_TAB}/{pref}_headline_metrics.csv"
    if ds in EXT_V and os.path.exists(f) and BASE_SEED in ABL_SEEDS:
        v3h = pd.read_csv(f, index_col=0)
        for mine, theirs in [("Equal vote", "ENSEMBLE - Equal soft vote"),
                             ("mix w=0.50 | full", f"ENSEMBLE - {ANAT_FIXED}"),
                             ("gate ens+spec+CDR | full", f"ENSEMBLE - {ANAT_GATED}")]:
            key = [i for i in v3h.index if i.endswith(theirs)]
            if key:
                a = ABL_LONG.query("seed == @BASE_SEED and dataset == @ds and method == @mine")["acc"].iloc[0]
                print(f"  check {ds:5s} {mine:26s}: this run {a:.4f} | v3 report {v3h.loc[key[0], 'acc']:.4f}")

def delta_table(methods, label=None):
    """Gain over the equal vote of the same seed: mean, min, max, every-seed sign, CI."""
    rows = []
    for nm in methods:
        r = {"method": label(nm) if label else nm}
        for ds in DATASETS:
            sub = ABL_LONG[ABL_LONG.dataset == ds].pivot_table(index="seed", columns="method", values="acc")
            if nm not in sub:
                continue
            d = sub[nm] - sub["Equal vote"]
            cm = np.stack([CORRECT[(s, ds, nm)] for s in ABL_SEEDS])
            cb = np.stack([CORRECT[(s, ds, "Equal vote")] for s in ABL_SEEDS])
            mean_, lo, hi = seed_avg_delta_ci(cm, cb)
            r[f"{ds} | gain"] = round(mean_, 4)
            r[f"{ds} | 95% CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
            r[f"{ds} | min..max over seeds"] = f"{d.min():+.3f}..{d.max():+.3f}"
            r[f"{ds} | >0 every seed"] = bool((d > 0).all())
        rows.append(r)
    return pd.DataFrame(rows).set_index("method")

MECH = delta_table([f"mix w=0.50 | {v}" for v in ABL_VARIANTS], label=lambda n: n.split("| ")[1])
for ds in EXT_V:
    # a share only means something when the full specialist's own gain clearly exceeds noise
    full_gain = MECH.loc["full", f"{ds} | gain"]; nf = float(NOISE.get(ds, 0.0))
    MECH[f"{ds} | share of full gain"] = (MECH[f"{ds} | gain"] / full_gain).round(2) \
        if full_gain > max(nf, 1e-9) else np.nan
MECH.insert(0, "input", [SPEC_VARIANTS[v]["what"] for v in MECH.index])
MECH.to_csv(f"{ABL_TAB}/mechanism_fixed_mix.csv")

gate_names = sorted({m for m in ABL_LONG.method if m.startswith("gate ")})
GATES_TBL = delta_table(gate_names); GATES_TBL.to_csv(f"{ABL_TAB}/gate_inputs.csv")

WEIGHTS_TBL = (ABL_LONG[ABL_LONG.method.str.startswith("mix ")]
               .assign(variant=lambda d: d.method.map(lambda n: n.split(" | ", 1)[1]),   # plain split, not regex
                       w=lambda d: d.method.str.extract(r"w=([0-9.]+)")[0].astype(float)))
eqv = ABL_LONG[ABL_LONG.method == "Equal vote"][["seed", "dataset", "acc"]].rename(columns={"acc": "eq"})
WEIGHTS_TBL = WEIGHTS_TBL.merge(eqv, on=["seed", "dataset"])
WEIGHTS_TBL["gain"] = WEIGHTS_TBL["acc"] - WEIGHTS_TBL["eq"]
WEIGHTS_PIV = WEIGHTS_TBL.pivot_table(index=["variant", "w"], columns="dataset", values="gain",
                                      aggfunc="mean").round(4)[DATASETS]
WEIGHTS_PIV.to_csv(f"{ABL_TAB}/weight_sensitivity.csv")

SPEC_ALONE_TBL = SPEC_ALONE_DF.groupby(["dataset", "model"]).agg(
    n=("n", "first"), tri_acc=("tri_acc", "mean"), tri_acc_sd=("tri_acc", "std"),
    tri_mf1=("tri_mf1", "mean"), healthy_to_glaucoma=("healthy_to_glaucoma", "mean"),
    glaucoma_share_on_healthy=("mean_glaucoma_share_on_healthy", "mean")).round(4)
SPEC_ALONE_TBL.to_csv(f"{ABL_TAB}/specialist_alone_triangle.csv")

HG_TBL = None
if EXT_V:
    keep_m = ["Equal vote"] + [f"mix w=0.50 | {v}" for v in ABL_VARIANTS] + gate_names
    HG_TBL = (ABL_LONG[ABL_LONG.dataset.isin(list(EXT_V)) & ABL_LONG.method.isin(keep_m)]
              .groupby(["method", "dataset"])[["healthy_called_glaucoma", "healthy_recall_closed",
                                               "open_acc"]].mean().unstack("dataset").round(4))
    HG_TBL.to_csv(f"{ABL_TAB}/healthy_glaucoma_diagnostic.csv")

pd.set_option("display.width", 250)
print("\n=== Which specialist input carries the gain? (fixed 50/50 mix, gain over the equal vote) ===")
print(MECH.drop(columns="input").to_string())
print("\n=== Gate inputs (learned gates, gain over the equal vote) ===")
print(GATES_TBL.to_string())
print("\n=== Weight on the specialist inside the triangle (mean gain over seeds) ===")
print(WEIGHTS_PIV.to_string())
print("\n=== Specialist alone, triangle images only (3-way) ===")
print(SPEC_ALONE_TBL.to_string())


# %%
# == Phase 15.3 - figures and ABLATION_RESULTS.md ======================================
VCOL = dict(zip(ABL_VARIANTS, plt.cm.tab10(np.arange(len(ABL_VARIANTS)))))

def _gain_panel(methods, labels, fname, title):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(5.2 * len(DATASETS), 0.55 * len(methods) + 2.2),
                             squeeze=False, sharey=True)
    for ax, ds in zip(axes[0], DATASETS):
        sub = ABL_LONG[ABL_LONG.dataset == ds].pivot_table(index="seed", columns="method", values="acc")
        for k, (nm, lb) in enumerate(zip(methods, labels)):
            if nm not in sub:
                continue
            d = (sub[nm] - sub["Equal vote"]).to_numpy()
            cm = np.stack([CORRECT[(s, ds, nm)] for s in ABL_SEEDS])
            cb = np.stack([CORRECT[(s, ds, "Equal vote")] for s in ABL_SEEDS])
            m_, lo, hi = seed_avg_delta_ci(cm, cb)
            ax.errorbar(m_, k, xerr=[[m_ - lo], [hi - m_]], fmt="o", color="black", capsize=3, zorder=3)
            ax.scatter(d, np.full(len(d), k) + np.linspace(-0.15, 0.15, len(d)), s=18,
                       color="tab:orange", zorder=4, label="single seed" if k == 0 else None)
        nf = float(NOISE.get(ds, np.nan))
        if np.isfinite(nf):
            ax.axvspan(-nf, nf, color="grey", alpha=0.18, label=f"seed-noise floor (+/-{nf:.3f})")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(methods))); ax.set_yticklabels(labels)
        ax.set_title(ds, fontweight="bold"); ax.set_xlabel("accuracy gain over the equal vote")
        ax.legend(fontsize=7, loc="lower right")
    axes[0][0].invert_yaxis()
    fig.suptitle(title, fontweight="bold"); plt.tight_layout()
    fig.savefig(f"{ABL_FIG}/{fname}", dpi=150, bbox_inches="tight"); plt.show()
    return f"{ABL_FIG}/{fname}"

FIGS = {}
FIGS["mech"] = _gain_panel([f"mix w=0.50 | {v}" for v in ABL_VARIANTS], ABL_VARIANTS,
                           "60_mechanism_fixed_mix.png",
                           "Which specialist input carries the gain? (fixed 50/50 mix; dots = seeds, bars = 95% CI)")
FIGS["gates"] = _gain_panel(gate_names, [g.replace("gate ", "") for g in gate_names],
                            "61_gate_inputs.png", "Learned gates with different inputs")

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5.2 * len(DATASETS), 4.2), squeeze=False, sharey=True)
for ax, ds in zip(axes[0], DATASETS):
    for v in ABL_VARIANTS:
        ws = [0.0] + MIX_WEIGHTS
        g = [0.0] + [WEIGHTS_PIV.loc[(v, w), ds] for w in MIX_WEIGHTS]
        ax.plot(ws, g, "-o", ms=4, color=VCOL[v], label=v, lw=2.2 if v == "full" else 1.3)
    ax.axhline(0, color="black", lw=0.8); ax.axvline(0.5, color="grey", ls=":", lw=1)
    ax.set_title(ds, fontweight="bold"); ax.set_xlabel("weight on the specialist inside the triangle")
axes[0][0].set_ylabel("mean accuracy gain over the equal vote"); axes[0][-1].legend(fontsize=7)
fig.suptitle("Sensitivity to the mixing weight (0 = equal vote, 1 = specialist alone decides the split)",
             fontweight="bold")
plt.tight_layout(); FIGS["weights"] = f"{ABL_FIG}/62_weight_sensitivity.png"
fig.savefig(FIGS["weights"], dpi=150, bbox_inches="tight"); plt.show()

if HG_TBL is not None:
    hg = HG_TBL["healthy_called_glaucoma"]
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(hg)), 4.2))
    hg.plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("share of HEALTHY images predicted Glaucoma (open-set argmax)")
    ax.set_title("The failure the anatomy module was moving: Healthy -> Glaucoma", fontweight="bold")
    ax.tick_params(axis="x", rotation=75); plt.tight_layout()
    FIGS["hg"] = f"{ABL_FIG}/63_healthy_called_glaucoma.png"
    fig.savefig(FIGS["hg"], dpi=150, bbox_inches="tight"); plt.show()

# ---- the Markdown report -----------------------------------------------------
MDA = []
def _h(t, l=2): MDA.append(f"\n{'#'*l} {t}\n")
def _p(t): MDA.append(str(t) + "\n")
def _f(key, cap):
    if key in FIGS and os.path.exists(FIGS[key]):
        MDA.append(f"![{cap}]({os.path.relpath(FIGS[key], ABL_OUT)})\n\n*{cap}*\n")

_h("Mechanism ablation of the v3 anatomy module (exploratory)", 1)
_p(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}. Seeds: {ABL_SEEDS}. Expert set: {ENSEMBLE_TAGS}. "
   f"External corpora: {list(EXT_V) or 'none'}.")
_p("**Status: exploratory.** The external gain of the anatomy mix was found after the fact in v3, so "
   "nothing here is a confirmatory test; the confirmatory test is the separate, pre-registered "
   "notebook. Every temperature, gate and weight is fitted on internal validation only. Each seed "
   "pairs that seed's experts with that seed's specialist variant. Gains are over the equal vote of "
   "the same seed; the 95% CI is an image bootstrap of the seed-averaged gain (2000 resamples); the "
   "grey band in the figures is the seed-noise floor (mean across-seed sd of the solo experts).")
_p("External accuracy is closed-set (posterior masked to the classes the corpus shares with us), as "
   "in the v3 report.")
_h("Variant training")
MDA.append(md_table(VAR_TRAIN_TBL.set_index(["variant", "seed"])))
_h("1. Which specialist input carries the gain? (fixed 50/50 mix)")
_p("`share of full gain` = this variant's gain / the full specialist's gain on that corpus; it is left "
   "empty where the full specialist's own gain does not exceed that corpus's seed-noise floor. Reading "
   "guide: a variant that drops a component and keeps most of the gain (share near 1) shows that "
   "component is not needed; one that loses most of it (share near 0) shows the component carries it. "
   "If `global_control` keeps most of the gain, the gain comes from adding a second, triangle-trained "
   "opinion, not from anatomy - and must be described that way.")
MDA.append(md_table(MECH))
_f("mech", "Gain of the fixed 50/50 mix, per specialist variant")
_h("2. Learned gates with different inputs")
_p("`gate ens+spec+CDR | full` is the v3 learned gate. `gate CDR only` re-divides the triangle from "
   "the cup-to-disc measurements alone; `gate ens+CDR` adds them to the ensemble's own split without "
   "any specialist; `gate ens only` is a pure recalibration of the ensemble's split (a control).")
MDA.append(md_table(GATES_TBL))
_f("gates", "Gain of each learned gate")
_h("3. Sensitivity to the mixing weight")
_p("Mean gain over seeds; w = 0.50 is the v3 fixed mix, w = 1.00 lets the specialist alone divide "
   "the triangle mass. A sensitivity check, not a tuning step: no weight is selected from this table.")
MDA.append(md_table(WEIGHTS_PIV))
_f("weights", "Gain against the weight on the specialist")
_h("4. Specialist alone, triangle images only (3-way)")
_p("`Equal vote (3-way)` is the ensemble restricted to the three triangle columns, for comparison. "
   "RFMiD has no Glaucoma label in our mapping, so there the triangle is Healthy + Myopia and any "
   "Glaucoma prediction is an error. `glaucoma_share_on_healthy` = mean probability the model puts on "
   "Glaucoma (within the triangle) for truly healthy images.")
MDA.append(md_table(SPEC_ALONE_TBL))
if HG_TBL is not None:
    _h("5. Healthy images called Glaucoma, per method (external)")
    _p("`healthy_called_glaucoma` = open-set argmax is Glaucoma on a healthy image; "
       "`healthy_recall_closed` = closed-set Healthy recall.")
    hg_flat = HG_TBL.copy(); hg_flat.columns = [f"{a} | {b}" for a, b in hg_flat.columns]
    MDA.append(md_table(hg_flat))
    _f("hg", "Healthy images predicted Glaucoma")
_h("Seed-noise floor")
MDA.append(md_table(NOISE.round(4).to_frame("noise floor (acc)")))
_h("Files")
_p("Every number above comes from `tables/per_seed_all_methods.csv` (one row per seed x corpus x method).")

ABL_MD = f"{ABL_OUT}/ABLATION_RESULTS.md"
open(ABL_MD, "w", encoding="utf-8").write("\n".join(MDA))
json.dump({"seeds": ABL_SEEDS, "variants": {k: v["what"] for k, v in SPEC_VARIANTS.items()},
           "mechanism": MECH.reset_index().to_dict(orient="records"),
           "gates": GATES_TBL.reset_index().to_dict(orient="records"),
           "noise_floor": NOISE.round(5).to_dict()},
          open(f"{ABL_OUT}/ABLATION_RESULTS.json", "w"), indent=2, default=str)
shutil.make_archive(f"{CONFIG['out_dir']}/ablation_v3_results", "zip", ABL_OUT)
print(f"Report -> {ABL_MD}\nZip    -> {CONFIG['out_dir']}/ablation_v3_results.zip")
