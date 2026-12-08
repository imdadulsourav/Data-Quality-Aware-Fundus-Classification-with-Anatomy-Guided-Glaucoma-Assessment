# %% [markdown]
# **common/s14_significance.py** - Phase 6: paired bootstrap and exact McNemar against the best single expert.
#
# Extracted verbatim from notebook cell(s) v3[39], v3[40]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 6 — is the ensemble gain real?
#
# Two independent checks on the same paired decisions, against the **best single expert on validation**
# (chosen on validation, never on test):
#
# * a **paired bootstrap** over the test set — every method is scored on the same resample, so the
#   difference distribution is paired, reported as a 95% percentile interval and a two-sided p-value;
# * an **exact McNemar test** on per-image correctness — how many images the combiner fixes versus how
#   many it breaks.
#
# Macro-F1 is reported with its interval too, but with as few as ~12 test images in the smallest class
# its interval is wider than the effects under study, so accuracy is the quantity we test.

# %%
from scipy.stats import binomtest

BEST_EXPERT = MODEL_TAGS[int(np.argmax(solo_val_acc))]
base_name = f"{BEST_EXPERT} (solo, TTA)"
base_pred = PREDS[base_name]
print(f"Baseline for all comparisons: {base_name} "
      f"(best single expert on VALIDATION accuracy {solo_val_acc.max():.4f})")

rs = np.random.RandomState(CONFIG["seed"])
B = CONFIG["bootstrap_B"]
BOOT_IDX = rs.randint(0, len(test_true), size=(B, len(test_true)))

def boot_acc_of(pred):
    """Bootstrapped accuracy, vectorised over all B resamples at once."""
    return (pred == test_true)[BOOT_IDX].mean(1)

def boot_mf1_of(pred):
    """Bootstrapped macro-F1 from per-class TP/FP/FN sums; matches sklearn zero_division=0."""
    out = np.zeros(B)
    for c in range(C_NUM):
        pc, ac = (pred == c), (test_true == c)
        tp = (pc & ac)[BOOT_IDX].sum(1)
        fp = (pc & ~ac)[BOOT_IDX].sum(1)
        fn = (~pc & ac)[BOOT_IDX].sum(1)
        den = 2*tp + fp + fn
        out += np.where(den > 0, 2*tp/np.maximum(den, 1), 0.0)
    return out / C_NUM

def mcnemar_exact(a, b):
    """Exact McNemar on paired per-image correctness. Returns (fixed_by_b, broken_by_b, p)."""
    ca, cb = (a == test_true), (b == test_true)
    n01 = int((~ca & cb).sum())     # b fixes what a got wrong
    n10 = int((ca & ~cb).sum())     # b breaks what a got right
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
    return n01, n10, p

print(f"Running paired bootstrap, B={B} ...")
boot_acc = {n: boot_acc_of(p) for n, p in PREDS.items()}
boot_mf1 = {n: boot_mf1_of(p) for n, p in PREDS.items()}

rows = []
for n, p in PREDS.items():
    d = boot_acc[n] - boot_acc[base_name]
    lo, hi = np.percentile(boot_acc[n], [2.5, 97.5])
    dlo, dhi = np.percentile(d, [2.5, 97.5])
    p_boot = 2*min((d <= 0).mean(), (d >= 0).mean())
    fixed, broken, p_mcn = mcnemar_exact(base_pred, p)
    f_lo, f_hi = np.percentile(boot_mf1[n], [2.5, 97.5])
    rows.append({"method": n,
                 "test acc": round(accuracy_score(test_true, p), 4),
                 "95% CI": f"[{lo:.3f}, {hi:.3f}]",
                 "test mF1": round(f1_score(test_true, p, average="macro", zero_division=0), 4),
                 "mF1 95% CI": f"[{f_lo:.3f}, {f_hi:.3f}]",
                 "acc gain": round(accuracy_score(test_true, p) - accuracy_score(test_true, base_pred), 4),
                 "gain 95% CI": f"[{dlo:+.3f}, {dhi:+.3f}]",
                 "p_boot": round(float(p_boot), 4),
                 "fixed": fixed, "broken": broken,
                 "p_McNemar": round(float(p_mcn), 4)})
stat_tbl = pd.DataFrame(rows).set_index("method").astype(object)
stat_tbl.loc[base_name, ["acc gain", "gain 95% CI", "p_boot", "fixed", "broken", "p_McNemar"]] = \
    ["(baseline)", "-", "-", "-", "-", "-"]
print("\n============ SIGNIFICANCE vs. BEST SINGLE EXPERT ============")
print(stat_tbl.to_string())
stat_tbl.to_csv(f"{TAB_DIR}/significance_vs_best_expert.csv")

fig, ax = plt.subplots(figsize=(9, 0.45*len(PREDS)+2))
names = list(PREDS.keys())
mus = [boot_acc[n].mean() for n in names]
los = [mus[i]-np.percentile(boot_acc[n], 2.5) for i, n in enumerate(names)]
his = [np.percentile(boot_acc[n], 97.5)-mus[i] for i, n in enumerate(names)]
ax.errorbar(mus, range(len(names)), xerr=[los, his], fmt="o", capsize=4)
ax.axvline(accuracy_score(test_true, base_pred), color="tab:red", ls="--", lw=1,
           label=f"best single expert ({BEST_EXPERT})")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
ax.set_xlabel("test accuracy (paired bootstrap, 95% CI)")
ax.set_title("Test accuracy with bootstrap confidence intervals", fontweight="bold")
ax.legend(fontsize=8); plt.tight_layout()
fig.savefig(f"{FIG_DIR}/24_bootstrap_intervals.png", dpi=150, bbox_inches="tight"); plt.show()
