# %% [markdown]
# **v3/r13_selective.py** - Phase 13: selective prediction (risk-coverage, E-AURC; Supplementary S8 / Table S6).
#
# Extracted verbatim from notebook cell(s) v3[66], v3[67], v3[68]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ---
#
# # Phase 13 — selective prediction: what the system can safely report on its own
#
# Phase 10 established something unusual: expected calibration error barely moves across the domain
# shift (`0.0407` internally → `0.0429` on RFMiD) even though accuracy falls twenty-five points.
# Confidence is still meaningful out of domain, even when it is *low*. That is precisely the
# precondition for **decision referral** — the model reports the cases it is sure about and sends the
# rest to a clinician (Leibig *et al.*, *Sci Rep* 7:17816, 2017).
#
# This phase turns that into numbers.
#
# ## Threshold-free: the risk–coverage curve
#
# Images are ranked by confidence and the model is allowed to abstain on the least confident ones.
# At coverage `c` the **selective risk** is the error rate among the retained fraction. Two summary
# numbers follow (El-Yaniv & Wiener, *JMLR* 2010; Geifman & El-Yaniv, *NeurIPS* 2017):
#
# * **AURC** — the area under the risk–coverage curve, computed as the mean selective risk over all
#   coverage levels. Lower is better.
# * **E-AURC** — AURC minus the AURC a *perfect* confidence ranking would achieve at the same overall
#   error rate `r`, which is `r + (1 − r)·ln(1 − r)`. This is the number to compare across methods:
#   raw AURC rewards a model simply for being more accurate, whereas E-AURC isolates **how well the
#   confidence ordering separates its own right answers from its wrong ones**.
#
# Also reported: accuracy at fixed coverage (100 / 90 / 80 / 70 / 50 %), the maximum coverage
# attainable at a selective accuracy of 95 % and 90 %, and the AUROC of confidence as a detector of
# its own errors.
#
# ## Threshold-frozen: the deployable operating point
#
# A risk–coverage curve is not a deployable system, and picking the threshold on the external corpus
# would be the same sin as picking an ensemble weight on the test set. So one threshold is chosen on
# the **internal validation split** — the smallest confidence at which validation selective accuracy
# reaches the target — and then **frozen and applied unchanged** to the internal test set and to both
# external corpora. The realised coverage and selective accuracy at that frozen threshold are the
# honest deployment numbers, and coverage is *expected* to fall out of domain: a system that defers
# more when it is out of its depth is behaving correctly.
#
# Every configuration is scored on the raw frozen posterior and on the prior-adapted posterior from
# Phase 12, so the two additions can be read together: does correcting the prior also improve the
# model's ability to rank its own mistakes?
#
# Three confidence scores are compared — maximum softmax probability, the top-1/top-2 margin, and
# negative entropy — with maximum softmax probability as the primary, since it is the score a
# deployed system would actually use.

# %%
# == Phase 13.0 - risk-coverage machinery =====================================

def conf_scores(p):
    """Three confidence scores. Higher = more confident, for all three."""
    ps = np.sort(p, axis=1)
    msp = ps[:, -1]
    margin = ps[:, -1] - ps[:, -2] if p.shape[1] >= 2 else ps[:, -1]
    ent = -np.sum(np.clip(p, 1e-12, None) * np.log(np.clip(p, 1e-12, None)), axis=1)
    return {"MSP": msp, "margin": margin, "neg-entropy": -ent}

def risk_coverage(conf, correct):
    """Selective risk as a function of coverage, most-confident-first."""
    order = np.argsort(-np.asarray(conf), kind="mergesort")
    c = np.asarray(correct, float)[order]
    k = np.arange(1, len(c) + 1)
    return k / len(c), np.cumsum(1.0 - c) / k

def aurc_scores(conf, correct):
    """AURC, its optimal value at this error rate, and E-AURC (= AURC - optimal)."""
    _, risk = risk_coverage(conf, correct)
    a = float(risk.mean())
    r = float(1.0 - np.mean(correct))
    opt = 1.0 if r >= 1.0 else float(r + (1.0 - r) * np.log(1.0 - r))
    return a, opt, a - opt

def acc_at_coverage(conf, correct, cov_levels=(1.0, 0.9, 0.8, 0.7, 0.5)):
    cov, risk = risk_coverage(conf, correct)
    out = {}
    for c in cov_levels:
        k = max(1, int(round(c * len(cov))))
        out[f"acc@{int(round(c*100))}%"] = float(1.0 - risk[k - 1])
    return out

def coverage_at_acc(conf, correct, targets=(0.95, 0.90)):
    """Largest coverage whose selective accuracy still meets the target.

    Selective risk is not monotone in coverage, so this takes the maximum over all k rather than
    stopping at the first violation.
    """
    cov, risk = risk_coverage(conf, correct)
    out = {}
    for t in targets:
        ok = np.where((1.0 - risk) >= t)[0]
        out[f"cov@acc>={int(round(t*100))}%"] = float(cov[ok].max()) if len(ok) else 0.0
    return out

def failure_auroc(conf, correct):
    """AUROC of confidence as a detector of the model's own correct predictions."""
    correct = np.asarray(correct).astype(int)
    if correct.min() == correct.max():
        return float("nan")
    return float(roc_auc_score(correct, conf))

def selective_row(p, y, score="MSP"):
    correct = (p.argmax(1) == np.asarray(y))
    conf = conf_scores(p)[score]
    a, opt, e = aurc_scores(conf, correct)
    row = {"n": int(len(y)), "accuracy": float(correct.mean()),
           "AURC": round(a, 4), "AURC_optimal": round(opt, 4),
           "E-AURC": round(e, 4), "E-AURC x1000": round(1000 * e, 2),
           "conf-AUROC": round(failure_auroc(conf, correct), 4)}
    row.update({k: round(v, 4) for k, v in acc_at_coverage(conf, correct).items()})
    row.update({k: round(v, 4) for k, v in coverage_at_acc(conf, correct).items()})
    return row

def freeze_threshold(p_val, y_val, target_acc=0.95, score="MSP"):
    """Smallest confidence threshold whose SOURCE-VALIDATION selective accuracy meets the target.

    Returns (threshold, realised validation coverage, realised validation selective accuracy).
    If the target is unreachable even on the single most confident image, the threshold is set
    above the maximum confidence, i.e. the system abstains everywhere - which is reported rather
    than silently relaxed.
    """
    conf = conf_scores(p_val)[score]
    correct = (p_val.argmax(1) == np.asarray(y_val))
    order = np.argsort(-conf, kind="mergesort")
    c_sorted, conf_sorted = correct[order].astype(float), conf[order]
    k = np.arange(1, len(c_sorted) + 1)
    sel_acc = np.cumsum(c_sorted) / k
    ok = np.where(sel_acc >= target_acc)[0]
    if len(ok) == 0:
        return float(conf.max() + 1e-9), 0.0, float("nan")
    kk = int(ok.max())
    return (float(conf_sorted[kk]), float((kk + 1) / len(c_sorted)), float(sel_acc[kk]))

def apply_threshold(p, y, thr, score="MSP"):
    conf = conf_scores(p)[score]
    keep = conf >= thr
    correct = (p.argmax(1) == np.asarray(y))
    return {"coverage": round(float(keep.mean()), 4),
            "selective acc": (round(float(correct[keep].mean()), 4) if keep.any() else float("nan")),
            "n retained": int(keep.sum()),
            "full-coverage acc": round(float(correct.mean()), 4),
            "n deferred": int((~keep).sum())}

# ---- correctness checks -----------------------------------------------------
_rng = np.random.RandomState(0)
_pp = softmax_np(_rng.randn(500, 9) * 2.0)
_yy = _pp.argmax(1).copy(); _flip = _rng.rand(500) < 0.25
_yy[_flip] = (_yy[_flip] + 1) % 9
_cc = (_pp.argmax(1) == _yy)
_cov, _rk = risk_coverage(conf_scores(_pp)["MSP"], _cc)
assert abs(_rk[-1] - (1 - _cc.mean())) < 1e-12, "risk at full coverage must equal the error rate"
assert abs(_cov[-1] - 1.0) < 1e-12
_a, _o, _e = aurc_scores(conf_scores(_pp)["MSP"], _cc)
assert _e >= -1e-9, "E-AURC cannot be negative: no ranking beats the oracle"
_perf = aurc_scores(_cc.astype(float), _cc)          # oracle confidence ranking
# AURC_optimal = r + (1-r)ln(1-r) is the continuum limit of the discrete oracle, which is really
# r - (1-r)(H_N - H_correct); the two differ by O(1/n), so the oracle's E-AURC is a small positive
# number rather than exactly zero. It must never be negative, and must be tiny.
assert 0.0 <= _perf[2] < 5e-3, f"oracle E-AURC out of range: {_perf[2]}"
print("Selective-prediction machinery ready; risk-coverage, AURC and E-AURC checks passed.")
print(f"  (self-test on synthetic data: oracle ranking E-AURC = {_perf[2]:.2e} "
      f"[should be ~0, O(1/n)], MSP ranking E-AURC = {_e:.4f})")

# %%
# == Phase 13.1 - selective prediction on every corpus, protocol and method ===
SEL_VARIANTS = ["none", "BCTS+EM"]      # frozen posterior vs Phase-12 prior-adapted posterior
SEL_SCORES   = ["MSP", "margin", "neg-entropy"]
SEL_TARGETS  = (0.95, 0.90)

_pairs   = sorted({(c, p) for (c, p, _, _) in PRIOR_ADAPTED})
_methods = list(dict.fromkeys([m for (_, _, m, _) in PRIOR_ADAPTED]))

# ---- threshold-free ---------------------------------------------------------
rows = []
for corpus, proto in _pairs:
    y = PA_TGTY[(corpus, proto)]
    for m in _methods:
        for v in SEL_VARIANTS:
            key = (corpus, proto, m, v)
            if key not in PRIOR_ADAPTED:
                continue
            for sc in SEL_SCORES:
                r = selective_row(PRIOR_ADAPTED[key], y, score=sc)
                r.update(corpus=corpus, protocol=proto, method=m, variant=v, score=sc)
                rows.append(r)
SEL_TABLE = pd.DataFrame(rows)
if len(SEL_TABLE):
    front = ["corpus", "protocol", "method", "variant", "score", "n", "accuracy"]
    SEL_TABLE = SEL_TABLE[front + [c for c in SEL_TABLE.columns if c not in front]]
    SEL_TABLE.to_csv(f"{EXT_TAB}/selective_prediction_full.csv", index=False)

    prim = SEL_TABLE[(SEL_TABLE["score"] == "MSP") & (SEL_TABLE["variant"] == "none")]
    for proto in prim["protocol"].unique():
        sub = prim[prim["protocol"] == proto]
        piv = sub.pivot_table(index="method", columns="corpus",
                              values=["accuracy", "E-AURC x1000", "conf-AUROC",
                                      "acc@80%", "cov@acc>=95%"])
        print(f"\n{'='*126}")
        print(f"  SELECTIVE PREDICTION (MSP, frozen posterior) - protocol: {proto}")
        print(f"{'='*126}")
        print(piv.round(4).to_string())
        piv.round(4).to_csv(f"{EXT_TAB}/selective_{_slug(proto)}_MSP.csv")

    # does prior adaptation also improve the confidence RANKING?
    cmpv = SEL_TABLE[SEL_TABLE["score"] == "MSP"].pivot_table(
        index=["corpus", "protocol", "method"], columns="variant",
        values="E-AURC x1000").reindex(columns=SEL_VARIANTS)
    cmpv["Delta E-AURC x1000"] = (cmpv["BCTS+EM"] - cmpv["none"]).round(2)
    print(f"\n{'='*100}\n  E-AURC x1000 - frozen posterior vs prior-adapted (lower is better)\n{'='*100}")
    print(cmpv.round(2).to_string())
    cmpv.round(2).to_csv(f"{EXT_TAB}/selective_eaurc_prior_effect.csv")

    # which confidence score ranks errors best, averaged over corpora
    bysc = SEL_TABLE[SEL_TABLE["variant"] == "none"].groupby(
        ["protocol", "score"])[["E-AURC x1000", "conf-AUROC"]].mean().round(3)
    print("\n---- confidence score comparison (mean over methods and corpora) ----")
    print(bysc.to_string())

# ---- threshold-frozen deployable operating point ---------------------------
# One threshold per (protocol, method, variant, target), chosen on the INTERNAL VALIDATION split
# and then applied unchanged. For the 9-way protocol that single threshold is used on the internal
# test set and on both external corpora; the closed-set protocol has a corpus-specific label space,
# so its threshold is frozen on the validation images belonging to that same label space - still
# without ever looking at target data.
op_rows = []
for target in SEL_TARGETS:
    for m in _methods:
        for v in SEL_VARIANTS:
            _vsrc = PA_VALRAW if v == "none" else PA_VALCAL
            # --- 9-way / open-set: one threshold, applied everywhere -------
            k9 = ("Internal test", "9-way", m)
            if k9 in _vsrc:
                thr, vcov, vacc = freeze_threshold(_vsrc[k9], PA_VALY[("Internal test", "9-way")],
                                                   target_acc=target)
                for corpus, proto in _pairs:
                    if proto not in ("9-way", "open-set 9-way"):
                        continue
                    kk = (corpus, proto, m, v)
                    if kk not in PRIOR_ADAPTED:
                        continue
                    r = apply_threshold(PRIOR_ADAPTED[kk], PA_TGTY[(corpus, proto)], thr)
                    r.update(target_acc=target, method=m, variant=v, protocol=proto,
                             corpus=corpus, threshold=round(thr, 4),
                             val_coverage=round(vcov, 4), val_sel_acc=round(vacc, 4),
                             threshold_source="internal validation, 9-way")
                    op_rows.append(r)
            # --- closed-set: threshold frozen on validation in the same label space
            for corpus, proto in _pairs:
                if proto != "closed-set":
                    continue
                kv, kk = (corpus, proto, m), (corpus, proto, m, v)
                if kv not in _vsrc or kk not in PRIOR_ADAPTED:
                    continue
                thr, vcov, vacc = freeze_threshold(_vsrc[kv], PA_VALY[(corpus, proto)],
                                                   target_acc=target)
                r = apply_threshold(PRIOR_ADAPTED[kk], PA_TGTY[(corpus, proto)], thr)
                r.update(target_acc=target, method=m, variant=v, protocol=proto, corpus=corpus,
                         threshold=round(thr, 4), val_coverage=round(vcov, 4),
                         val_sel_acc=round(vacc, 4),
                         threshold_source="internal validation, restricted label space")
                op_rows.append(r)

SEL_OPERATING = pd.DataFrame(op_rows)
if len(SEL_OPERATING):
    front = ["target_acc", "protocol", "corpus", "method", "variant", "threshold",
             "val_coverage", "val_sel_acc", "coverage", "selective acc", "full-coverage acc",
             "n retained", "n deferred", "threshold_source"]
    SEL_OPERATING = SEL_OPERATING[[c for c in front if c in SEL_OPERATING.columns]]
    SEL_OPERATING.to_csv(f"{EXT_TAB}/selective_frozen_operating_points.csv", index=False)

    ek = "ENSEMBLE - Equal soft vote"
    show = SEL_OPERATING[(SEL_OPERATING["method"] == ek) & (SEL_OPERATING["variant"] == "none")]
    print(f"\n{'='*118}")
    print(f"  FROZEN OPERATING POINT - {ek}, threshold chosen on internal validation and never "
          "re-tuned")
    print(f"{'='*118}")
    print(show.drop(columns=["method", "variant"]).to_string(index=False))
    print("\n  Coverage is expected to FALL out of domain at a fixed threshold: the system is")
    print("  deferring more cases precisely where it is less reliable, which is the intended")
    print("  behaviour and is only possible because calibration survived the shift (Phase 10).")

    show2 = SEL_OPERATING[(SEL_OPERATING["method"] == ek) & (SEL_OPERATING["variant"] == "BCTS+EM")]
    if len(show2):
        print(f"\n  Same operating point on the PRIOR-ADAPTED posterior (Phase 12):")
        print(show2.drop(columns=["method", "variant"]).to_string(index=False))

# ---- figures ----------------------------------------------------------------
plot_pairs = [(c, p) for (c, p) in _pairs if p in ("9-way", "open-set 9-way")]
if plot_pairs:
    best_solo_key = f"{BEST_EXPERT} (solo, TTA)"
    fig, axes = plt.subplots(1, len(plot_pairs), figsize=(6.0*len(plot_pairs), 4.6), squeeze=False)
    for ax, (corpus, proto) in zip(axes[0], plot_pairs):
        y = PA_TGTY[(corpus, proto)]
        for lbl, key, sty in [
            (f"{BEST_EXPERT} (solo)", (corpus, proto, best_solo_key, "none"), "-"),
            ("equal soft vote",       (corpus, proto, "ENSEMBLE - Equal soft vote", "none"), "-"),
            ("equal vote + prior adapt", (corpus, proto, "ENSEMBLE - Equal soft vote", "BCTS+EM"), "--"),
        ]:
            if key not in PRIOR_ADAPTED:
                continue
            p = PRIOR_ADAPTED[key]
            cov, risk = risk_coverage(conf_scores(p)["MSP"], (p.argmax(1) == y))
            ax.plot(cov, 1.0 - risk, sty, lw=1.6, label=lbl)
        base = float((PRIOR_ADAPTED[(corpus, proto, "ENSEMBLE - Equal soft vote", "none")]
                      .argmax(1) == y).mean())
        ax.axhline(base, color="k", ls=":", lw=1, label=f"no rejection ({base:.3f})")
        ax.set_xlabel("coverage"); ax.set_ylabel("selective accuracy")
        ax.set_title(f"{corpus} - {proto}", fontweight="bold")
        ax.set_xlim(0.05, 1.0); ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Risk-coverage: accuracy achievable when the model is allowed to abstain",
                 fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"{EXT_FIG}/53_risk_coverage.png", dpi=150, bbox_inches="tight"); plt.show()

if len(SEL_OPERATING):
    sub = SEL_OPERATING[(SEL_OPERATING["method"] == "ENSEMBLE - Equal soft vote") &
                        (SEL_OPERATING["variant"] == "none") &
                        (SEL_OPERATING["target_acc"] == SEL_TARGETS[0]) &
                        (SEL_OPERATING["protocol"].isin(["9-way", "open-set 9-way"]))]
    if len(sub):
        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        xs, w = np.arange(len(sub)), 0.36
        ax.bar(xs - w/2, sub["coverage"].values, w, label="coverage", color="tab:blue")
        ax.bar(xs + w/2, sub["selective acc"].values, w, label="selective accuracy",
               color="tab:orange")
        ax.plot(xs + w/2, sub["full-coverage acc"].values, "k^", ms=8,
                label="accuracy at 100% coverage")
        for x, c_, a_ in zip(xs, sub["coverage"].values, sub["selective acc"].values):
            ax.text(x - w/2, c_ + 0.012, f"{c_:.2f}", ha="center", fontsize=8)
            ax.text(x + w/2, a_ + 0.012, f"{a_:.3f}", ha="center", fontsize=8)
        ax.set_xticks(xs); ax.set_xticklabels(sub["corpus"].values)
        ax.set_ylim(0, 1.12); ax.set_ylabel("fraction")
        ax.set_title(f"Frozen operating point (validation target {SEL_TARGETS[0]:.0%}) - "
                     "equal soft vote", fontweight="bold")
        ax.legend(fontsize=8); plt.tight_layout()
        fig.savefig(f"{EXT_FIG}/54_frozen_operating_point.png", dpi=150, bbox_inches="tight")
        plt.show()

print(f"\nSelective-prediction tables -> {EXT_TAB}/selective_prediction_full.csv "
      f"({len(SEL_TABLE)} rows), selective_frozen_operating_points.csv "
      f"({len(SEL_OPERATING)} rows)")
