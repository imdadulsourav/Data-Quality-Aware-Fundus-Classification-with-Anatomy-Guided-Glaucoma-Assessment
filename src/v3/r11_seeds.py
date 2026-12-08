# %% [markdown]
# **v3/r11_seeds.py** - Phase 11: per-seed re-derivation, variance report and the pre-declared anatomy claim rule.
#
# Extracted verbatim from notebook cell(s) v3[61], v3[62]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ---
#
# # Phase 11 — training-seed variance, the anatomy claim rule, and multiplicity control
#
# Everything above rests on the base seed. Phase 3 has already trained every global expert **and**
# the specialist under every seed in `CONFIG["seeds"]`, on the same frozen split, so this phase only
# re-derives Phase 4/5 per seed: temperatures, the specialist temperature, the meta-stack and the
# anatomy gate are **refit inside each seed** (carrying the base seed's calibration across seeds
# would understate the variance). The set of experts in the vote is the one fixed in Phase 3c.
#
# > **What this measures.** Run-to-run variance for a fixed split. It is not a population
# > confidence interval (that needs repeated splits or nested cross-validation). The bootstrap
# > intervals of Phase 6 are over *images*; the standard deviations here are over *training runs*.
#
# ## The anatomy claim rule (declared before the numbers are seen)
#
# The noise floor is the mean, over the global experts, of each expert's seed-to-seed standard
# deviation of internal-test accuracy (≈0.9 points in the v2 run). The learned anatomy gate may be
# reported as **improving** the ensemble only if
#
# 1. its accuracy gain over the equal soft vote, averaged over seeds, **exceeds the noise floor**, and
# 2. the gain is **positive in every seed**.
#
# Otherwise the result is reported as what it is — no demonstrated improvement — and the anatomy
# pipeline is described as an interpretability and measurement contribution (segmenter Dice, CDR
# distributions, gate weights), not an accuracy one. The verdict is computed, printed and written
# into the results file either way. Triangle-subset macro-F1 and the external corpora are reported
# as secondary evidence; they cannot rescue a failed primary rule.
#
# The second half applies **Holm–Bonferroni** to the families of paired tests in Phases 6 and 10.5,
# and keeps v2's single pre-specified primary endpoint (equal soft vote vs the best single expert,
# external accuracy pooled over both corpora).
#

# %%
# == Phase 11.1 - per-seed re-derivation, variance report, anatomy claim rule ====
from scipy.stats import binomtest as _binomtest

def _fit_seed(seed):
    vl = {t: load_seed_logits(seed, t, "val") for t in MODEL_TAGS}
    tl = {t: load_seed_logits(seed, t, "test") for t in MODEL_TAGS}
    fr = fit_all_methods(vl, tl, load_seed_logits(seed, SPEC_TAG, "val"),
                         load_seed_logits(seed, SPEC_TAG, "test"), val_true, ENSEMBLE_TAGS,
                         Z_VAL, Z_TEST, seed)
    sv_acc = {t: accuracy_score(val_true, fr["val"][f"{t} (solo, TTA)"].argmax(1)) for t in MODEL_TAGS}
    acc = {n: float(accuracy_score(test_true, p.argmax(1))) for n, p in fr["test"].items()}
    mf1 = {n: float(f1_score(test_true, p.argmax(1), average="macro", zero_division=0))
           for n, p in fr["test"].items()}
    sel = np.isin(test_true, TRI); y3 = np.array([TRI_MAP[int(v)] for v in test_true[sel]])
    tri = {n: float(f1_score(y3, p[sel][:, TRI].argmax(1), average="macro", zero_division=0))
           for n, p in fr["test"].items()}
    tri[f"{SPEC_TAG} (specialist alone)"] = float(f1_score(y3, fr["spec_test"][sel].argmax(1),
                                                           average="macro", zero_division=0))
    preds = {n: p.argmax(1) for n, p in fr["test"].items()}
    return dict(seed=seed, temps={t: round(v, 4) for t, v in fr["temps"].items()},
                best_expert_by_val=max(sv_acc, key=sv_acc.get), acc=acc, mf1=mf1, tri_mf1=tri,
                preds=preds)

SEED_FITS = []
for s in SEEDS_AVAILABLE:
    print(f"Re-deriving Phase 4/5 for seed {s} ...")
    SEED_FITS.append(_fit_seed(s))

SEED_ACC = SEED_MF1 = SEED_SUMMARY = SEED_PAIRED = SEED_TRI = ANATOMY_CLAIM = None
EQ, GT, FX = "ENSEMBLE - Equal soft vote", f"ENSEMBLE - {ANAT_GATED}", f"ENSEMBLE - {ANAT_FIXED}"
if SEED_FITS:
    methods  = list(SEED_FITS[0]["acc"].keys())
    SEED_ACC = pd.DataFrame({f["seed"]: [f["acc"][m] for m in methods] for f in SEED_FITS}, index=methods)
    SEED_MF1 = pd.DataFrame({f["seed"]: [f["mf1"][m] for m in methods] for f in SEED_FITS}, index=methods)
    tri_m    = list(SEED_FITS[0]["tri_mf1"].keys())
    SEED_TRI = pd.DataFrame({f["seed"]: [f["tri_mf1"][m] for m in tri_m] for f in SEED_FITS}, index=tri_m)
    n_seeds  = SEED_ACC.shape[1]; ddof = 1 if n_seeds > 1 else 0
    SEED_SUMMARY = pd.DataFrame({
        "acc mean": SEED_ACC.mean(1), "acc sd": SEED_ACC.std(1, ddof=ddof),
        "acc min": SEED_ACC.min(1), "acc max": SEED_ACC.max(1),
        "mF1 mean": SEED_MF1.mean(1), "mF1 sd": SEED_MF1.std(1, ddof=ddof),
        "mF1 min": SEED_MF1.min(1), "mF1 max": SEED_MF1.max(1)}).round(4)
    print(f"\n{'='*104}\n  PHASE 11 - INTERNAL TEST ACROSS {n_seeds} SEED(S) {SEEDS_AVAILABLE}\n{'='*104}")
    print(SEED_SUMMARY.to_string())
    SEED_ACC.round(4).to_csv(f"{TAB_DIR}/seed_test_accuracy.csv")
    SEED_MF1.round(4).to_csv(f"{TAB_DIR}/seed_test_macro_f1.csv")
    SEED_TRI.round(4).to_csv(f"{TAB_DIR}/seed_triangle_macro_f1.csv")
    SEED_SUMMARY.to_csv(f"{TAB_DIR}/seed_variance_summary.csv")

    rows = []
    for f in SEED_FITS:
        bk = f"{f['best_expert_by_val']} (solo, TTA)"
        rows.append({"seed": f["seed"], "best expert (by val acc)": f["best_expert_by_val"],
                     "solo acc": f["acc"][bk], "equal vote acc": f["acc"][EQ],
                     "gated acc": f["acc"][GT], "fixed-mix acc": f["acc"][FX],
                     "vote - solo": f["acc"][EQ] - f["acc"][bk],
                     "gated - vote": f["acc"][GT] - f["acc"][EQ],
                     "fixed - vote": f["acc"][FX] - f["acc"][EQ],
                     "triangle mF1 vote": f["tri_mf1"][EQ], "triangle mF1 gated": f["tri_mf1"][GT],
                     "triangle mF1 gated - vote": f["tri_mf1"][GT] - f["tri_mf1"][EQ]})
    SEED_PAIRED = pd.DataFrame(rows).set_index("seed").round(4)
    print("\n---- paired within each seed ----"); print(SEED_PAIRED.to_string())
    SEED_PAIRED.to_csv(f"{TAB_DIR}/seed_paired_comparisons.csv")

    solo_keys = [f"{t} (solo, TTA)" for t in MODEL_TAGS]
    noise_acc = float(SEED_ACC.loc[solo_keys].std(1, ddof=ddof).mean()) if n_seeds > 1 else float("nan")
    noise_tri = float(SEED_TRI.loc[[k for k in solo_keys if k in SEED_TRI.index]].std(1, ddof=ddof).mean()) \
        if n_seeds > 1 else float("nan")
    g = SEED_PAIRED["gated - vote"]
    # pooled paired test across seeds: McNemar on (image, seed) pairs, gated vs equal vote
    ca = np.concatenate([f["preds"][EQ] == test_true for f in SEED_FITS])
    cb = np.concatenate([f["preds"][GT] == test_true for f in SEED_FITS])
    n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
    p_mc = 1.0 if n01 + n10 == 0 else float(_binomtest(n01, n01 + n10, 0.5).pvalue)
    seg_ok = bool(SEG_META.get("available"))
    if n_seeds < 2:
        verdict, ok = "UNDETERMINED - only one seed, so there is no noise floor to beat", False
    else:
        ok = (g.mean() > noise_acc) and bool((g > 0).all())
        verdict = ("SUPPORTED - the learned anatomy gate's accuracy gain exceeds the seed-noise floor "
                   "and is positive in every seed" if ok else
                   "NOT SUPPORTED - do not claim an accuracy improvement from the anatomy pipeline; "
                   "report it as a measurement/interpretability contribution")
    if not seg_ok:
        verdict += " [no segmentation corpus was available: CDR features were missing, so this run " \
                   "cannot test the learned-segmenter idea at all]"
    ANATOMY_CLAIM = dict(n_seeds=n_seeds, noise_floor_acc=round(noise_acc, 4),
                         mean_gain_acc=round(float(g.mean()), 4),
                         min_gain_acc=round(float(g.min()), 4),
                         gain_positive_every_seed=bool((g > 0).all()),
                         mean_gain_fixed_mix=round(float(SEED_PAIRED["fixed - vote"].mean()), 4),
                         triangle_mF1_gain_mean=round(float(SEED_PAIRED["triangle mF1 gated - vote"].mean()), 4),
                         triangle_mF1_noise_floor=round(noise_tri, 4),
                         pooled_over_seeds_fixed=n01, pooled_over_seeds_broken=n10,
                         pooled_over_seeds_p_McNemar_descriptive=round(p_mc, 5),
                         segmenter_available=seg_ok, supported=bool(ok), verdict=verdict)
    print(f"\n{'='*104}\n  ANATOMY CLAIM RULE (pre-declared)\n{'='*104}")
    for k, v in ANATOMY_CLAIM.items():
        print(f"  {k:>26s} : {v}")
    pd.DataFrame([ANATOMY_CLAIM]).to_csv(f"{TAB_DIR}/anatomy_claim_verdict.csv", index=False)

    fig, ax = plt.subplots(figsize=(max(10, 0.9*len(methods)), 5))
    xs = np.arange(len(methods))
    cols = ["tab:blue" if m in solo_keys else ("tab:red" if "anatomy" in m else "tab:orange") for m in methods]
    ax.bar(xs, SEED_SUMMARY["acc mean"].values,
           yerr=(SEED_SUMMARY["acc sd"].fillna(0).values if n_seeds > 1 else None),
           color=cols, edgecolor="white", capsize=4)
    for x, m in zip(xs, methods):
        ax.plot([x]*n_seeds, SEED_ACC.loc[m].values, "k.", ms=5, alpha=0.75, zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([m.replace("ENSEMBLE - ", "") for m in methods],
                                          rotation=35, ha="right", fontsize=8)
    lo, hi = float(SEED_ACC.values.min()), float(SEED_ACC.values.max())
    ax.set_ylim(max(0.0, lo - 0.03), min(1.0, hi + 0.03))
    ax.set_ylabel("internal test accuracy")
    ax.set_title(f"Internal test accuracy across {n_seeds} seeds (blue solo, orange ensembles, "
                 f"red anatomy fusion; dots = seeds)", fontweight="bold", fontsize=10)
    plt.tight_layout(); fig.savefig(f"{FIG_DIR}/50_seed_variance.png", dpi=150, bbox_inches="tight"); plt.show()

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar([str(s) for s in SEED_PAIRED.index], SEED_PAIRED["gated - vote"].values,
           color=["tab:green" if v > 0 else "tab:red" for v in SEED_PAIRED["gated - vote"]])
    if n_seeds > 1:
        ax.axhline(noise_acc, color="k", ls="--", lw=1, label=f"noise floor +{noise_acc:.4f}")
        ax.axhline(-noise_acc, color="k", ls=":", lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("seed"); ax.set_ylabel("accuracy gain (gated - equal vote)")
    ax.set_title(f"Anatomy claim rule: {'SUPPORTED' if ANATOMY_CLAIM['supported'] else 'NOT SUPPORTED'}",
                 fontweight="bold"); ax.legend(fontsize=8)
    plt.tight_layout(); fig.savefig(f"{FIG_DIR}/51_anatomy_claim_rule.png", dpi=150, bbox_inches="tight"); plt.show()

# ---- Holm-Bonferroni over the study's hypothesis-test families --------------
def holm(pvals):
    p = np.asarray(pvals, dtype=float); m = len(p)
    if m == 0:
        return p
    order, adj, run = np.argsort(p), np.empty(m), 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx]); adj[idx] = min(run, 1.0)
    return adj

def add_holm(tbl, col="p_McNemar", out="p_Holm"):
    t = tbl.copy()
    mask = pd.to_numeric(t[col], errors="coerce").notna()
    t[out] = pd.Series(["-"] * len(t), index=t.index, dtype=object)   # object: mixes "-" and floats
    if mask.sum():
        t.loc[mask, out] = np.round(holm(pd.to_numeric(t.loc[mask, col]).values), 4)
    t["signif (Holm 0.05)"] = ["yes" if (v != "-" and float(v) < 0.05) else "no" for v in t[out]]
    return t

HOLM_TABLES = {}
if "stat_tbl" in globals():
    HOLM_TABLES["internal test"] = add_holm(stat_tbl)
for _ds, _R in (EXT_RESULTS.items() if "EXT_RESULTS" in globals() else []):
    if "stat" in _R:
        HOLM_TABLES[f"external {_ds}"] = add_holm(_R["stat"])
for fam, t in HOLM_TABLES.items():
    print(f"\n======== MULTIPLICITY-CORRECTED ({fam}; family size "
          f"{int(pd.to_numeric(t['p_McNemar'], errors='coerce').notna().sum())}) ========")
    print(t[["p_McNemar", "p_Holm", "signif (Holm 0.05)"]].to_string())
    t.to_csv(f"{TAB_DIR}/holm_{_slug(fam)}.csv")

# ---- the pre-specified primary endpoint (unchanged from v2) + the anatomy secondary ----
def _pooled_external(base_name, cont_name):
    ca, cb, strata = [], [], []
    for k, (_ds, _R) in enumerate(EXT_RESULTS.items()):
        bk, ck = f"{_ds} | {base_name}", f"{_ds} | {cont_name}"
        if bk in _R["preds"] and ck in _R["preds"]:
            ca.append(_R["preds"][bk] == _R["y_loc"]); cb.append(_R["preds"][ck] == _R["y_loc"])
            strata.append(np.full(len(_R["y_loc"]), k))
    if not ca:
        return None
    ca, cb, strata = np.concatenate(ca), np.concatenate(cb), np.concatenate(strata)
    n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
    p_mc = 1.0 if n01 + n10 == 0 else float(_binomtest(n01, n01 + n10, 0.5).pvalue)
    rs = np.random.RandomState(BASE_SEED); B = CONFIG["bootstrap_B"]; diffs = np.empty(B)
    idx_by = [np.where(strata == k)[0] for k in np.unique(strata)]
    for bb in range(B):
        take = np.concatenate([ix[rs.randint(0, len(ix), len(ix))] for ix in idx_by])
        diffs[bb] = cb[take].mean() - ca[take].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(n_images=int(len(ca)), corpora=list(EXT_RESULTS.keys()), baseline=base_name,
                contender=cont_name, baseline_acc=round(float(ca.mean()), 4),
                contender_acc=round(float(cb.mean()), 4), gain=round(float(cb.mean() - ca.mean()), 4),
                gain_CI=f"[{lo:+.4f}, {hi:+.4f}]", fixed=n01, broken=n10, p_McNemar=round(p_mc, 5))

PRIMARY = SECONDARY_ANAT = None
if "EXT_RESULTS" in globals() and len(EXT_RESULTS) >= 1:
    PRIMARY = _pooled_external(f"{BEST_EXPERT} (solo, TTA)", "ENSEMBLE - Equal soft vote")
    SECONDARY_ANAT = _pooled_external("ENSEMBLE - Equal soft vote", f"ENSEMBLE - {ANAT_GATED}")
    for nm, d in [("PRIMARY ENDPOINT (pre-specified, uncorrected)", PRIMARY),
                  ("SECONDARY (exploratory): anatomy gate vs equal vote, external pooled", SECONDARY_ANAT)]:
        if d:
            print(f"\n{'='*88}\n  {nm}\n{'='*88}")
            for k, v in d.items():
                print(f"  {k:>14s} : {v}")
    if PRIMARY:
        pd.DataFrame([PRIMARY]).to_csv(f"{TAB_DIR}/primary_endpoint.csv", index=False)
    if SECONDARY_ANAT:
        pd.DataFrame([SECONDARY_ANAT]).to_csv(f"{TAB_DIR}/secondary_anatomy_external.csv", index=False)
