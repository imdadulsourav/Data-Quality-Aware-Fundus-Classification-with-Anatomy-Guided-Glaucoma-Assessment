# %% [markdown]
# **v3/r10_external_report.py** - Phase 10.4-10.10: external reporting, domain-shift accounting, master table.
#
# Extracted verbatim from notebook cell(s) v3[54], v3[55], v3[56], v3[57], v3[58], v3[59], v3[60]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Phase 10.4 - restricted-label reporting machinery ========================
# Fallbacks so this phase also runs standalone (fresh kernel + attached bundle).
if "_slug" not in globals():
    def _slug(name):
        return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")

if "expected_calibration_error" not in globals():
    def expected_calibration_error(prob, y, n_bins=10):
        conf, correct = prob.max(1), (prob.argmax(1) == y).astype(float)
        bins, ece = np.linspace(0, 1, n_bins + 1), 0.0
        for b in range(n_bins):
            m = (conf > bins[b]) & (conf <= bins[b + 1])
            if m.sum():
                ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
        return float(ece)

def restrict(prob9, keep_idx):
    """Mask the 9-way posterior to the shared label space and renormalise."""
    p = prob9[:, keep_idx]
    return p / p.sum(1, keepdims=True).clip(min=1e-12)

def report_generic(name, y_true, y_pred, y_prob, target_names, fig_dir, tab_dir,
                   prefix, info="", figures=True):
    """The Phase 5 report, over an arbitrary subset of classes.

    y_true / y_pred are LOCAL indices into `target_names`; y_prob is [N, len(target_names)].
    Every metric that is undefined on a corpus missing a class (macro ROC-AUC, that class's
    ROC/PR curve) is skipped rather than allowed to raise.
    """
    K, slug = len(target_names), _slug(name)
    print("\n" + "="*78); print(f"  {name}")
    if info: print(f"  {info}")
    print("="*78)
    labels = list(range(K))
    rep = classification_report(y_true, y_pred, labels=labels,
                                target_names=target_names, digits=3, zero_division=0)
    print(rep)
    open(f"{tab_dir}/{prefix}_{slug}_classification_report.txt", "w", encoding="utf-8").write(rep)
    pd.DataFrame(classification_report(y_true, y_pred, labels=labels,
                                       target_names=target_names, output_dict=True,
                                       zero_division=0)).T.round(4)\
      .to_csv(f"{tab_dir}/{prefix}_{slug}_classification_report.csv")

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    bal = balanced_accuracy_score(y_true, y_pred)
    kap = cohen_kappa_score(y_true, y_pred)
    yb  = label_binarize(y_true, classes=labels)
    if yb.ndim == 1 or yb.shape[1] == 1:
        yb = np.hstack([1-yb.reshape(-1, 1), yb.reshape(-1, 1)])
    present = [c for c in range(K) if 0 < yb[:, c].sum() < len(y_true)]
    try:
        auc = (roc_auc_score(yb[:, present], y_prob[:, present], average="macro")
               if len(present) >= 2 else float("nan"))
    except Exception:
        auc = float("nan")
    nll = float(-np.mean(np.log(y_prob[np.arange(len(y_true)), y_true] + 1e-9)))
    ece = expected_calibration_error(y_prob, y_true)
    print(f"  Accuracy {acc:.4f} | Macro-F1 {mf1:.4f} | Weighted-F1 {wf1:.4f} | "
          f"Balanced-Acc {bal:.4f} | kappa {kap:.4f} | Macro ROC-AUC {auc:.4f} | "
          f"NLL {nll:.4f} | ECE {ece:.4f}")

    cm  = confusion_matrix(y_true, y_pred, labels=labels)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    pd.DataFrame(cm, index=target_names, columns=target_names)\
      .to_csv(f"{tab_dir}/{prefix}_{slug}_confusion_counts.csv")
    f1c = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)

    if figures:
        fig, ax = plt.subplots(1, 2, figsize=(15, 5.8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names,
                    yticklabels=target_names, ax=ax[0])
        ax[0].set_title(f"{name} - confusion (counts)", fontweight="bold")
        ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true")
        sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Greens", xticklabels=target_names,
                    yticklabels=target_names, ax=ax[1])
        ax[1].set_title(f"{name} - confusion (row-normalised / recall)", fontweight="bold")
        ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true")
        plt.tight_layout()
        fig.savefig(f"{fig_dir}/{prefix}_20_{slug}_confusion.png", dpi=150, bbox_inches="tight")
        plt.show()

        fig, ax = plt.subplots(1, 3, figsize=(19, 5))
        bars = ax[0].bar(target_names, f1c, color=plt.cm.coolwarm_r(f1c), edgecolor="white")
        for b, v in zip(bars, f1c):
            ax[0].text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.2f}", ha="center", fontsize=8)
        ax[0].axhline(mf1, color="navy", ls="--", label=f"macro-F1 {mf1:.3f}")
        ax[0].set_ylim(0, 1.05); ax[0].set_title("per-class F1", fontweight="bold")
        ax[0].legend(); ax[0].tick_params(axis="x", rotation=40)
        for c in present:
            fpr, tpr, _ = roc_curve(yb[:, c], y_prob[:, c])
            ax[1].plot(fpr, tpr, lw=1.3, label=f"{target_names[c]} ({auc_fn(fpr, tpr):.2f})")
            pr, rc, _ = precision_recall_curve(yb[:, c], y_prob[:, c])
            ax[2].plot(rc, pr, lw=1.3,
                       label=f"{target_names[c]} ({average_precision_score(yb[:, c], y_prob[:, c]):.2f})")
        ax[1].plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
        ax[1].set_title(f"ROC (OvR), macro-AUC {auc:.3f}", fontweight="bold")
        ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].legend(fontsize=7, loc="lower right")
        ax[2].set_title("Precision-recall (OvR)", fontweight="bold")
        ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].set_ylim(0, 1.02)
        ax[2].legend(fontsize=7, loc="lower left")
        fig.suptitle(name, fontweight="bold", fontsize=13); plt.tight_layout()
        fig.savefig(f"{fig_dir}/{prefix}_21_{slug}_curves.png", dpi=150, bbox_inches="tight")
        plt.show()

        conf = y_prob.max(1); correct = (y_prob.argmax(1) == y_true).astype(float)
        bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(conf, bins)-1, 0, 9)
        bx, by = [], []
        for b in range(10):
            m = idx == b
            if m.sum(): bx.append(conf[m].mean()); by.append(correct[m].mean())
        fig, ax = plt.subplots(figsize=(5.2, 5))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        ax.plot(bx, by, "-o", label=f"model (ECE {ece:.3f})")
        ax.set_title(f"{name} - reliability", fontweight="bold")
        ax.set_xlabel("mean predicted confidence"); ax.set_ylabel("empirical accuracy")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(); plt.tight_layout()
        fig.savefig(f"{fig_dir}/{prefix}_22_{slug}_calibration.png", dpi=150, bbox_inches="tight")
        plt.show()

    return dict(name=name, acc=acc, macro_f1=mf1, weighted_f1=wf1, balanced_acc=bal,
                kappa=kap, auc=auc, nll=nll, ece=ece, f1_per_class=f1c, pred=y_pred)

def paired_stats(preds, y_true, base_name, B, tab_path):
    """Paired bootstrap + exact McNemar of every method against `base_name` (local indices)."""
    from scipy.stats import binomtest
    rs = np.random.RandomState(EXT_SEED)
    BI = rs.randint(0, len(y_true), size=(B, len(y_true)))
    K  = int(max(int(y_true.max()), max(int(p.max()) for p in preds.values()))) + 1
    def bacc(p): return (p == y_true)[BI].mean(1)
    def bmf1(p):
        out = np.zeros(B)
        for c in range(K):
            pc, ac = (p == c), (y_true == c)
            tp = (pc & ac)[BI].sum(1); fp = (pc & ~ac)[BI].sum(1); fn = (~pc & ac)[BI].sum(1)
            den = 2*tp + fp + fn
            out += np.where(den > 0, 2*tp/np.maximum(den, 1), 0.0)
        return out / K
    ba, rows = {n: bacc(p) for n, p in preds.items()}, []
    for n, p in preds.items():
        d = ba[n] - ba[base_name]
        lo, hi   = np.percentile(ba[n], [2.5, 97.5])
        dlo, dhi = np.percentile(d, [2.5, 97.5])
        p_boot = 2*min((d <= 0).mean(), (d >= 0).mean())
        ca, cb = (preds[base_name] == y_true), (p == y_true)
        n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
        p_mc = 1.0 if n01+n10 == 0 else float(binomtest(n01, n01+n10, 0.5).pvalue)
        f_lo, f_hi = np.percentile(bmf1(p), [2.5, 97.5])
        rows.append({"method": n, "ext acc": round(accuracy_score(y_true, p), 4),
                     "95% CI": f"[{lo:.3f}, {hi:.3f}]",
                     "ext mF1": round(f1_score(y_true, p, average="macro", zero_division=0), 4),
                     "mF1 95% CI": f"[{f_lo:.3f}, {f_hi:.3f}]",
                     "acc gain": round(accuracy_score(y_true, p)
                                       - accuracy_score(y_true, preds[base_name]), 4),
                     "gain 95% CI": f"[{dlo:+.3f}, {dhi:+.3f}]",
                     "p_boot": round(float(p_boot), 4),
                     "fixed": n01, "broken": n10, "p_McNemar": round(p_mc, 4)})
    t = pd.DataFrame(rows).set_index("method").astype(object)
    t.loc[base_name, ["acc gain", "gain 95% CI", "p_boot", "fixed", "broken", "p_McNemar"]] = \
        ["(baseline)", "-", "-", "-", "-", "-"]
    t.to_csv(tab_path)
    return t

print("Restricted-label reporting machinery ready.")

# %%
# == Phase 10.5 - the external evaluation driver =============================
# Every solo expert AND every combiner is scored on each corpus, with the same report block the
# internal test set gets. `figures=` controls only whether the four per-method plots are drawn;
# the metrics, the classification report and the CSVs are always produced for every method.
EXT_RESULTS  = {}
EXT_PER_METHOD_FIGS = True     # set False for a fast, text-only pass over all 11 methods

def run_external(ds_name, df, prefix, per_method_figures=None):
    """Full closed-set + open-set evaluation of the frozen bundle on one external corpus."""
    per_method_figures = (EXT_PER_METHOD_FIGS if per_method_figures is None
                          else per_method_figures)
    if df is None or len(df) == 0:
        print(f"[{ds_name}] empty pool - skipped."); return None
    print("\n" + "#"*78)
    print(f"#  EXTERNAL EVALUATION - {ds_name}   ({len(df)} images, frozen bundle, nothing refit)")
    print("#"*78)

    paths  = df["path"].tolist()
    y_glob = df["label"].to_numpy()
    keep   = sorted(np.unique(y_glob).tolist())
    names  = [SHORT[i] for i in keep]
    g2l    = {g: i for i, g in enumerate(keep)}
    y_loc  = np.array([g2l[y] for y in y_glob])
    print(f"Shared label space ({len(keep)} classes): {names}")
    print("Support: " + ", ".join(f"{SHORT[c]}={int((y_glob == c).sum())}" for c in keep))

    probs = ext_expert_probs(paths, prefix)
    comb  = ext_combiners(probs)

    # -- closed-set (restricted) reports: EVERY expert, then EVERY combiner ---
    summ, PRED, KIND = [], {}, {}
    for t in EXT_TAGS:
        meta = EXT_BUNDLE["experts"][t]
        pr = restrict(probs[t], keep)
        r = report_generic(f"{ds_name} | {t} (solo, TTA)", y_loc, pr.argmax(1), pr, names,
                           EXT_FIG, EXT_TAB, prefix,
                           info=f"frozen expert, backbone={meta['resolved_backbone']}, "
                                f"view={meta['view']}, img={meta['img_size']}, "
                                f"T={meta['temperature']:.3f}; restricted to the "
                                f"{len(keep)} shared classes",
                           figures=per_method_figures)
        summ.append(r); PRED[r["name"]] = r["pred"]; KIND[r["name"]] = "solo expert"
    for nm, p9 in comb.items():
        pr = restrict(p9, keep)
        r = report_generic(f"{ds_name} | ENSEMBLE - {nm}", y_loc, pr.argmax(1), pr, names,
                           EXT_FIG, EXT_TAB, prefix,
                           info=f"frozen combiner over {len(EXT_TAGS)} experts, "
                                "restricted posterior",
                           figures=per_method_figures)
        summ.append(r); PRED[r["name"]] = r["pred"]; KIND[r["name"]] = "ensemble"

    head_e = pd.DataFrame(summ).set_index("name")[
        ["acc", "macro_f1", "weighted_f1", "balanced_acc", "kappa", "auc", "nll", "ece"]].round(4)
    head_e.insert(0, "kind", [KIND[n] for n in head_e.index])
    print(f"\n{'='*104}")
    print(f"  {ds_name} - HEADLINE, ALL METHODS (closed-set over the {len(keep)} shared classes)")
    print(f"{'='*104}")
    print(head_e.to_string())
    head_e.to_csv(f"{EXT_TAB}/{prefix}_headline_metrics.csv")

    # -- experts vs combiners at a glance ------------------------------------
    short_idx = [n.split("| ")[-1] for n in head_e.index]
    fig, ax = plt.subplots(figsize=(max(10, 0.95*len(head_e)), 5))
    xs = np.arange(len(head_e)); w = 0.4
    cols = ["tab:blue" if k == "solo expert" else "tab:orange" for k in head_e["kind"]]
    ax.bar(xs - w/2, head_e["acc"].values,      w, color=cols, edgecolor="white", label="accuracy")
    ax.bar(xs + w/2, head_e["macro_f1"].values, w, color=cols, edgecolor="white", alpha=0.55,
           label="macro-F1")
    for x, a, f in zip(xs, head_e["acc"].values, head_e["macro_f1"].values):
        ax.text(x - w/2, a + 0.008, f"{a:.3f}", ha="center", fontsize=7)
        ax.text(x + w/2, f + 0.008, f"{f:.3f}", ha="center", fontsize=7, alpha=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(short_idx, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("score")
    ax.set_title(f"{ds_name} - solo experts (blue) vs ensembles (orange), closed-set",
                 fontweight="bold")
    ax.legend(fontsize=8); plt.tight_layout()
    fig.savefig(f"{EXT_FIG}/{prefix}_26_all_methods.png", dpi=150, bbox_inches="tight"); plt.show()

    ladder_e = pd.DataFrame({s["name"].split("| ")[-1]: s["f1_per_class"] for s in summ},
                            index=names).round(3)
    ladder_e.to_csv(f"{EXT_TAB}/{prefix}_per_class_f1_ladder.csv")
    print(f"\n============ {ds_name} - PER-CLASS F1 LADDER (rows: classes, cols: methods) ============")
    print(ladder_e.to_string())
    fig, ax = plt.subplots(figsize=(16, 5))
    ladder_e.plot(kind="bar", ax=ax, width=0.85)
    ax.set_title(f"{ds_name} - per-class F1, experts vs combiners (closed-set)", fontweight="bold")
    ax.set_ylabel("F1"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, ncol=2)
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    fig.savefig(f"{EXT_FIG}/{prefix}_23_per_class_f1_ladder.png", dpi=150, bbox_inches="tight")
    plt.show()

    # -- open-set: unmasked 9-way argmax, out-of-scope predictions are errors -
    eq9  = comb["Equal soft vote"]
    p9   = eq9.argmax(1)
    oos  = ~np.isin(p9, keep)
    open_acc   = float((p9 == y_glob).mean())
    closed_acc = float(head_e.loc[f"{ds_name} | ENSEMBLE - Equal soft vote", "acc"])
    print("\n---- open-set check (equal soft vote, unmasked 9-way argmax) ----")
    print(f"  predictions falling OUTSIDE the shared label space : {int(oos.sum())}/{len(p9)} "
          f"({100*oos.mean():.1f}%)")
    print(f"  open-set accuracy (out-of-scope counted as wrong)  : {open_acc:.4f}")
    print(f"  closed-set accuracy (restricted posterior)         : {closed_acc:.4f}")
    print(f"  cost of the classes this corpus cannot contain     : {open_acc-closed_acc:+.4f}")

    # the same open-set accounting for every method, so the masking is not doing hidden work
    open_rows = []
    every = ([(f"{t} (solo, TTA)", probs[t]) for t in EXT_TAGS]
             + [(f"ENSEMBLE - {nm}", P) for nm, P in comb.items()])
    for key, P in every:
        a9 = P.argmax(1)
        open_rows.append({"method": key,
                          "open-set acc": round(float((a9 == y_glob).mean()), 4),
                          "out-of-scope rate": round(float((~np.isin(a9, keep)).mean()), 4),
                          "closed-set acc": round(float(head_e.loc[f"{ds_name} | {key}", "acc"]), 4)})
    open_tbl = pd.DataFrame(open_rows).set_index("method")
    open_tbl["closed - open"] = (open_tbl["closed-set acc"] - open_tbl["open-set acc"]).round(4)
    open_tbl.to_csv(f"{EXT_TAB}/{prefix}_openset_all_methods.csv")
    print(f"\n---- open-set vs closed-set, ALL METHODS ({ds_name}) ----")
    print(open_tbl.to_string())

    oos_tbl = pd.crosstab(pd.Series([SHORT[i] for i in y_glob], name="true"),
                          pd.Series([SHORT[i] for i in p9], name="predicted (9-way)"))
    oos_tbl.to_csv(f"{EXT_TAB}/{prefix}_openset_crosstab.csv")
    print("\n  where the unmasked 9-way argmax actually lands (equal soft vote):")
    print(oos_tbl.to_string())
    fig, ax = plt.subplots(figsize=(1.15*oos_tbl.shape[1]+4, 0.55*len(oos_tbl)+2.6))
    sns.heatmap(oos_tbl, annot=True, fmt="d", cmap="Purples", ax=ax, cbar=False)
    for j, c in enumerate(oos_tbl.columns):
        if SHORT2IDX[c] not in keep:
            ax.add_patch(plt.Rectangle((j, 0), 1, len(oos_tbl), fill=False,
                                       edgecolor="crimson", lw=2.5))
    ax.set_title(f"{ds_name} - open-set 9-way predictions "
                 "(red columns: classes this corpus cannot contain)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"{EXT_FIG}/{prefix}_24_openset.png", dpi=150, bbox_inches="tight"); plt.show()

    # -- significance vs the best single expert (chosen on INTERNAL validation) --
    base = f"{ds_name} | {BEST_EXPERT} (solo, TTA)"
    stat = paired_stats(PRED, y_loc, base, EXT_CONFIG["bootstrap_B"],
                        f"{EXT_TAB}/{prefix}_significance.csv")
    print(f"\n======== {ds_name} - significance vs {BEST_EXPERT} "
          "(best single expert on INTERNAL validation) ========")
    print(stat.to_string())

    rs = np.random.RandomState(EXT_SEED)
    BI = rs.randint(0, len(y_loc), size=(2000, len(y_loc)))
    nm_ = list(PRED.keys())
    dist = {n: (PRED[n] == y_loc)[BI].mean(1) for n in nm_}
    mus  = [dist[n].mean() for n in nm_]
    los  = [mus[i]-np.percentile(dist[n], 2.5)  for i, n in enumerate(nm_)]
    his  = [np.percentile(dist[n], 97.5)-mus[i] for i, n in enumerate(nm_)]
    fig, ax = plt.subplots(figsize=(9, 0.45*len(nm_)+2))
    ax.errorbar(mus, range(len(nm_)), xerr=[los, his], fmt="o", capsize=4,
                color="tab:blue", ecolor="tab:gray")
    ax.axvline(accuracy_score(y_loc, PRED[base]), color="tab:red", ls="--", lw=1,
               label=f"best single expert ({BEST_EXPERT})")
    ax.set_yticks(range(len(nm_))); ax.set_yticklabels([n.split("| ")[-1] for n in nm_], fontsize=8)
    ax.set_xlabel("external accuracy (paired bootstrap, 95% CI)")
    ax.set_title(f"{ds_name} - external accuracy with bootstrap CIs", fontweight="bold")
    ax.legend(fontsize=8); plt.tight_layout()
    fig.savefig(f"{EXT_FIG}/{prefix}_25_bootstrap_intervals.png", dpi=150, bbox_inches="tight")
    plt.show()

    # -- per-image predictions, for error review -----------------------------
    pr_eq = restrict(eq9, keep)
    out = df.copy()
    out["true"]        = [SHORT[i] for i in y_glob]
    out["pred_closed"] = [names[i] for i in pr_eq.argmax(1)]
    out["conf_closed"] = pr_eq.max(1).round(4)
    out["pred_open9"]  = [SHORT[i] for i in p9]
    out["conf_open9"]  = eq9.max(1).round(4)
    out["correct"]     = out["true"] == out["pred_closed"]
    for t in EXT_TAGS:                       # every solo expert's own closed-set call, per image
        out[f"pred_{t}"] = [names[i] for i in restrict(probs[t], keep).argmax(1)]
    out.to_csv(f"{EXT_TAB}/{prefix}_per_image_predictions.csv", index=False)
    print(f"\nPer-image predictions (incl. every solo expert) -> "
          f"{EXT_TAB}/{prefix}_per_image_predictions.csv")

    EXT_RESULTS[ds_name] = dict(keep=keep, names=names, y_glob=y_glob, y_loc=y_loc,
                                probs=probs, comb=comb, head=head_e, ladder=ladder_e,
                                preds=PRED, kind=KIND, open_tbl=open_tbl, stat=stat,
                                open_acc=open_acc, closed_acc=closed_acc,
                                oos_rate=float(oos.mean()), df=out, prefix=prefix)
    return EXT_RESULTS[ds_name]

print("run_external() ready - it reports every solo expert and every ensemble on each corpus.")

# %%
# == Phase 10.6 - RFMiD =======================================================
# Every solo expert and every ensemble, scored on RFMiD. Set EXT_PER_METHOD_FIGS = False in
# Phase 10.5 first if you only want the tables.
rfmid_res = run_external("RFMiD", smoke_sub(rfmid_df), "rfmid") if (RFMID_OK and len(rfmid_df)) else None
if rfmid_res is None:
    print("RFMiD skipped - see Phase 10.0 / 10.1 for the reason.")

# %%
# == Phase 10.7 - JSIEC-1000 ==================================================
jsiec_res = run_external("JSIEC", smoke_sub(jsiec_df), "jsiec") if (JSIEC_OK and len(jsiec_df)) else None
if jsiec_res is None:
    print("JSIEC skipped - see Phase 10.0 / 10.2 for the reason.")

# %%
# == Phase 10.8 - domain-shift accounting ====================================
# An internal 9-class number is not comparable to an external 7-class number, so the internal test
# set is re-scored HERE under each corpus's own restricted label space, on exactly those internal
# test images whose class is in that space. Same model, same combiner, same classes - only the
# corpus changes, so the difference is domain shift and nothing else.
#
# This runs for EVERY method (each solo expert and each ensemble), not just the equal soft vote,
# and degrades gracefully to external-only reporting if Phases 3-5 are no longer in memory.

INTERNAL_AVAILABLE = all(k in globals() for k in ("test_true", "test_probs", "COMBINERS"))
if not INTERNAL_AVAILABLE:
    print("Internal test posteriors are not in memory (fresh kernel?) - the internal-vs-external "
          "columns are skipped and only the external numbers are reported.")

def _internal_prob_for(method_key):
    """External method name -> its internal test posterior [N_test, 9], or None."""
    if not INTERNAL_AVAILABLE:
        return None
    if method_key.endswith(" (solo, TTA)"):
        return test_probs.get(method_key[:-len(" (solo, TTA)")])
    if method_key.startswith("ENSEMBLE - "):
        cb = COMBINERS.get(method_key[len("ENSEMBLE - "):])
        return None if cb is None else cb["test_prob"]
    return None

def internal_restricted(prob9, keep):
    sel = np.isin(test_true, keep)
    g2l = {g: i for i, g in enumerate(keep)}
    y   = np.array([g2l[v] for v in test_true[sel]])
    return y, restrict(prob9[sel], keep), int(sel.sum())

shift_rows, f1_frames, full_rows = [], {}, []
for ds, R in EXT_RESULTS.items():
    keep, names = R["keep"], R["names"]

    # ---- every method, internal (same classes) vs external -----------------
    for full_name in R["head"].index:
        key   = full_name.split("| ")[-1]
        p_int = _internal_prob_for(key)
        ext_a = float(R["head"].loc[full_name, "acc"])
        ext_f = float(R["head"].loc[full_name, "macro_f1"])
        row = {"corpus": ds, "kind": R["head"].loc[full_name, "kind"], "method": key,
               "external acc": round(ext_a, 4), "external mF1": round(ext_f, 4),
               "external bal-acc": float(R["head"].loc[full_name, "balanced_acc"]),
               "external AUC": float(R["head"].loc[full_name, "auc"]),
               "external ECE": float(R["head"].loc[full_name, "ece"])}
        if p_int is not None:
            yi, pi, ni = internal_restricted(p_int, keep)
            ip = pi.argmax(1)
            ia = accuracy_score(yi, ip)
            imf = f1_score(yi, ip, average="macro", zero_division=0)
            row.update({"n_internal": ni, "internal acc": round(ia, 4),
                        "internal mF1": round(imf, 4),
                        "acc drop": round(ext_a - ia, 4), "mF1 drop": round(ext_f - imf, 4)})
        else:
            row.update({"n_internal": np.nan, "internal acc": np.nan, "internal mF1": np.nan,
                        "acc drop": np.nan, "mF1 drop": np.nan})
        full_rows.append(row)

    # ---- the headline equal-soft-vote row, kept for the paper's summary table
    ext_key = f"{ds} | ENSEMBLE - Equal soft vote"
    p_int   = _internal_prob_for("ENSEMBLE - Equal soft vote")
    ext_acc = float(R["head"].loc[ext_key, "acc"])
    ext_mf1 = float(R["head"].loc[ext_key, "macro_f1"])
    entry = {"corpus": ds, "classes": len(keep), "n_external": len(R["y_loc"]),
             "external acc": round(ext_acc, 4), "external mF1": round(ext_mf1, 4),
             "external bal-acc": round(float(R["head"].loc[ext_key, "balanced_acc"]), 4),
             "external AUC": round(float(R["head"].loc[ext_key, "auc"]), 4),
             "external ECE": round(float(R["head"].loc[ext_key, "ece"]), 4),
             "open-set acc": round(R["open_acc"], 4),
             "out-of-scope rate": round(R["oos_rate"], 4)}
    if p_int is not None:
        yi, pi, ni = internal_restricted(p_int, keep)
        ip  = pi.argmax(1)
        ia  = accuracy_score(yi, ip)
        imf = f1_score(yi, ip, average="macro", zero_division=0)
        entry.update({"n_internal": ni, "internal acc": round(ia, 4),
                      "internal mF1": round(imf, 4),
                      "acc drop": round(ext_acc - ia, 4), "mF1 drop": round(ext_mf1 - imf, 4)})
        f1_frames[ds] = pd.DataFrame({
            "internal test (same classes)":
                f1_score(yi, ip, average=None, labels=list(range(len(keep))), zero_division=0),
            f"external ({ds})":
                f1_score(R["y_loc"], R["preds"][ext_key], average=None,
                         labels=list(range(len(keep))), zero_division=0)}, index=names)
    shift_rows.append(entry)

if full_rows:
    full = pd.DataFrame(full_rows)
    order = ["corpus", "kind", "method", "n_internal", "internal acc", "external acc", "acc drop",
             "internal mF1", "external mF1", "mF1 drop",
             "external bal-acc", "external AUC", "external ECE"]
    full = full[[c for c in order if c in full.columns]].round(4)
    full.to_csv(f"{EXT_TAB}/domain_shift_all_methods.csv", index=False)
    print("="*118)
    print("  DOMAIN SHIFT, ALL METHODS - internal test re-scored on each corpus's own label space")
    print("="*118)
    for ds in full["corpus"].unique():
        print(f"\n--- {ds} ---")
        print(full[full["corpus"] == ds].drop(columns=["corpus"]).to_string(index=False))

if shift_rows:
    shift = pd.DataFrame(shift_rows).set_index("corpus")
    print("\n" + "="*104)
    print("  DOMAIN-SHIFT SUMMARY - equal soft vote, same model, same classes, different corpus")
    print("="*104)
    print(shift.to_string())
    shift.to_csv(f"{EXT_TAB}/domain_shift_summary.csv")

    if f1_frames:
        fig, axes = plt.subplots(1, len(f1_frames), figsize=(7.4*len(f1_frames), 4.8), squeeze=False)
        for ax, (ds, fr) in zip(axes[0], f1_frames.items()):
            fr.plot(kind="bar", ax=ax, width=0.8, color=["tab:blue", "tab:orange"],
                    edgecolor="white")
            ax.set_title(f"{ds} - per-class F1, internal test vs external", fontweight="bold")
            ax.set_ylabel("F1"); ax.set_ylim(0, 1.08); ax.tick_params(axis="x", rotation=30)
            ax.legend(fontsize=8)
            for p_ in ax.patches:
                ax.text(p_.get_x()+p_.get_width()/2, p_.get_height()+0.012,
                        f"{p_.get_height():.2f}", ha="center", fontsize=7)
            fr.round(3).to_csv(f"{EXT_TAB}/{ds.lower()}_per_class_f1_internal_vs_external.csv")
        plt.tight_layout()
        fig.savefig(f"{EXT_FIG}/45_domain_shift_per_class.png", dpi=150, bbox_inches="tight")
        plt.show()

    cols   = [c for c in ["internal acc", "external acc", "open-set acc", "external mF1"]
              if c in shift.columns and shift[c].notna().any()]
    colors = ["tab:blue", "tab:orange", "tab:red", "tab:green"][:len(cols)]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x, w = np.arange(len(shift)), 0.8/max(len(cols), 1)
    for k, (c, col) in enumerate(zip(cols, colors)):
        off = (k - (len(cols)-1)/2)*w
        ax.bar(x+off, shift[c].values, w, label=c, color=col, alpha=0.9)
        for xi, v in zip(x, shift[c].values):
            ax.text(xi+off, v+0.012, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(shift.index)
    ax.set_ylim(0, 1.08); ax.set_ylabel("score")
    ax.set_title("Generalisation gap - internal test vs external corpora", fontweight="bold")
    ax.legend(fontsize=8); plt.tight_layout()
    fig.savefig(f"{EXT_FIG}/46_generalisation_gap.png", dpi=150, bbox_inches="tight"); plt.show()
else:
    print("No external results to compare - attach at least one external dataset.")

# %%
# == Phase 10.9 - qualitative panel + external Grad-CAM ======================
for ds, R in EXT_RESULTS.items():
    d, pre = R["df"], R["prefix"]
    ok  = d[d["correct"]].groupby("true", group_keys=False).head(1)
    bad = d[~d["correct"]].sort_values("conf_closed", ascending=False).head(max(len(ok), 1))
    n = max(len(ok), len(bad))
    if n == 0: continue
    fig, axes = plt.subplots(2, n, figsize=(2.5*n, 5.8), squeeze=False)
    for r, (ttl, sub) in enumerate([("correct", ok), ("confidently wrong", bad)]):
        for c in range(n):
            ax = axes[r][c]; ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            if c >= len(sub):
                ax.axis("off"); continue
            row = sub.iloc[c]
            ax.imshow(np.array(Image.open(row["path"]).convert("RGB")))
            ax.set_title(f"{row['true']} -> {row['pred_closed']}\n({row['conf_closed']:.2f})",
                         fontsize=7.5, color="green" if row["correct"] else "crimson")
        axes[r][0].set_ylabel(ttl, fontsize=9, fontweight="bold")
    fig.suptitle(f"{ds} - frozen ensemble: correct (top) vs confidently wrong (bottom)",
                 fontweight="bold", fontsize=12)
    plt.tight_layout()
    fig.savefig(f"{EXT_FIG}/{pre}_47_qualitative.png", dpi=150, bbox_inches="tight"); plt.show()

# Grad-CAM on external images, using the best GLOBAL-view expert from the bundle.
# Built through load_frozen_expert (pretrained=False), so it works with Kaggle internet off.
_global_tags = [t for t in EXT_TAGS if EXT_BUNDLE["experts"][t]["view"] == "global"]
EXT_CAM_TAG  = (CAM_TAG if ("CAM_TAG" in globals() and CAM_TAG in EXT_TAGS) else
                (max(_global_tags, key=lambda t: EXT_BUNDLE["experts"][t].get("val_acc", 0.0))
                 if _global_tags else None))
_ck = f"{BUNDLE_DIR}/{EXT_BUNDLE['experts'][EXT_CAM_TAG]['weights_file']}" if EXT_CAM_TAG else ""

if EXT_RESULTS and EXT_CAM_TAG and os.path.exists(_ck) and "gradcam" in globals():
    cam_model = load_frozen_expert(EXT_CAM_TAG)
    tf = make_tf(EXT_BUNDLE["experts"][EXT_CAM_TAG]["img_size"], False)
    for ds, R in EXT_RESULTS.items():
        picks = R["df"].groupby("true", group_keys=False).head(1)
        if not len(picks): continue
        fig, axes = plt.subplots(2, len(picks), figsize=(2.6*len(picks), 5.6), squeeze=False)
        for j, (_, row) in enumerate(picks.iterrows()):
            img = np.array(Image.open(row["path"]).convert("RGB"))
            crop, _m = crop_fundus(img); img = resize_long(crop, EXT_PP["cache_size"])
            x = tf(image=img)["image"].unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                pred = int(cam_model(x).argmax(1).item())
            cam = cv2.resize(gradcam(cam_model, x, pred), (img.shape[1], img.shape[0]))
            axes[0][j].imshow(img); axes[0][j].axis("off")
            axes[0][j].set_title(f"true {row['true']}\npred {SHORT[pred]}", fontsize=8,
                                 color="green" if SHORT[pred] == row["true"] else "crimson")
            axes[1][j].imshow(img); axes[1][j].imshow(cam, cmap="jet", alpha=0.42)
            axes[1][j].axis("off")
        fig.suptitle(f"Grad-CAM on {ds} - {EXT_CAM_TAG} (frozen; never trained on this corpus)",
                     fontweight="bold", fontsize=12)
        plt.tight_layout()
        fig.savefig(f"{EXT_FIG}/{R['prefix']}_48_gradcam.png", dpi=150, bbox_inches="tight")
        plt.show()
    del cam_model; torch.cuda.empty_cache()
else:
    print("External Grad-CAM skipped (no global-view checkpoint, no gradcam(), or no results).")

# %%
# == Phase 10.10 - master table: every method x both external corpora ========
# This is the table to put in the paper. One row per method (each solo expert, then each
# ensemble), one column block per corpus, so the solo-vs-ensemble question is answered on
# RFMiD and JSIEC side by side.
EXT_METRIC_COLS = ["acc", "macro_f1", "weighted_f1", "balanced_acc", "kappa", "auc", "nll", "ece"]

if not EXT_RESULTS:
    print("No external corpus was evaluated - nothing to tabulate.")
    MASTER = pd.DataFrame()
else:
    frames = []
    for ds, R in EXT_RESULTS.items():
        h = R["head"].copy()
        h.index = [n.split("| ")[-1] for n in h.index]
        kind = h["kind"]
        h = h[EXT_METRIC_COLS].astype(float)
        h["open_acc"] = [float(R["open_tbl"].loc[m, "open-set acc"]) for m in h.index]
        h.columns = pd.MultiIndex.from_product([[ds], list(h.columns)])
        frames.append((kind, h))
    kind_col = pd.DataFrame(frames[0][0].values, index=frames[0][0].index,
                            columns=pd.MultiIndex.from_tuples([("meta", "kind")]))
    MASTER = pd.concat([kind_col] + [f for _, f in frames], axis=1).round(4)
    MASTER.to_csv(f"{EXT_TAB}/MASTER_all_methods_all_corpora.csv")

    print("="*126)
    print("  EXTERNAL VALIDATION - EVERY SOLO EXPERT AND EVERY ENSEMBLE, ON EVERY EXTERNAL CORPUS")
    print("  (closed-set metrics over each corpus's own shared label space; open_acc is the "
          "unmasked 9-way accuracy)")
    print("="*126)
    print(MASTER.to_string())
    print(f"\n  -> {EXT_TAB}/MASTER_all_methods_all_corpora.csv")

    # compact accuracy / macro-F1 view, the one that usually goes in the manuscript
    compact = pd.concat(
        {ds: EXT_RESULTS[ds]["head"].set_index(
                pd.Index([n.split("| ")[-1] for n in EXT_RESULTS[ds]["head"].index]))
                [["acc", "macro_f1"]].astype(float)
         for ds in EXT_RESULTS}, axis=1).round(4)
    compact.to_csv(f"{EXT_TAB}/MASTER_acc_macroF1.csv")
    print("\n---- accuracy / macro-F1 only ----")
    print(compact.to_string())

    # grouped bar: every method, both corpora
    ds_list = list(EXT_RESULTS.keys())
    for metric, ttl in [("acc", "accuracy"), ("macro_f1", "macro-F1")]:
        fig, ax = plt.subplots(figsize=(max(11, 1.0*len(MASTER)), 5))
        x, w = np.arange(len(MASTER)), 0.8/len(ds_list)
        for k, ds in enumerate(ds_list):
            vals = MASTER[(ds, metric)].values
            off  = (k - (len(ds_list)-1)/2)*w
            ax.bar(x+off, vals, w, label=ds, edgecolor="white")
            for xi, v in zip(x, vals):
                ax.text(xi+off, v+0.008, f"{v:.3f}", ha="center", fontsize=6.5, rotation=90)
        n_solo = int((MASTER[("meta", "kind")] == "solo expert").sum())
        ax.axvline(n_solo - 0.5, color="black", ls=":", lw=1.2)
        ax.text(n_solo/2 - 0.5, 1.045, "solo experts", ha="center", fontsize=9, fontweight="bold")
        ax.text((n_solo + len(MASTER))/2 - 0.5, 1.045, "ensembles", ha="center", fontsize=9,
                fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(MASTER.index, rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 1.10); ax.set_ylabel(ttl)
        ax.set_title(f"External {ttl} - every solo expert and every ensemble, both corpora",
                     fontweight="bold")
        ax.legend(fontsize=9); plt.tight_layout()
        fig.savefig(f"{EXT_FIG}/49_master_{metric}.png", dpi=150, bbox_inches="tight"); plt.show()

# ---- narrative summary + bundle update --------------------------------------
ext_report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
              "protocol": "frozen bundle, no refitting on external data; closed-set restricted "
                          "posterior over the shared label space, open-set 9-way reported alongside",
              "best_expert_on_internal_val": BEST_EXPERT,
              "experts": EXT_TAGS,
              "label_mapping": MAP_TBL.to_dict(orient="records"), "corpora": {}}
print("\n" + "="*82); print("  EXTERNAL VALIDATION - SUMMARY"); print("="*82)
for ds, R in EXT_RESULTS.items():
    k = f"{ds} | ENSEMBLE - Equal soft vote"
    h = R["head"].loc[k]
    metrics_only = R["head"][EXT_METRIC_COLS].astype(float)
    ext_report["corpora"][ds] = {
        "n_images": int(len(R["y_loc"])), "classes": R["names"],
        "per_class_n": {SHORT[c]: int((R["y_glob"] == c).sum()) for c in R["keep"]},
        "closed_set": {m: float(h[m]) for m in EXT_METRIC_COLS},
        "open_set_accuracy": R["open_acc"], "out_of_scope_rate": R["oos_rate"],
        "all_methods": metrics_only.to_dict(orient="index"),
        "all_methods_open_set": R["open_tbl"].to_dict(orient="index")}
    print(f"\n  {ds}: {len(R['y_loc'])} images, {len(R['keep'])} shared classes {R['names']}")
    print(f"    equal soft vote (closed-set) : acc {h['acc']:.4f} | macro-F1 {h['macro_f1']:.4f} | "
          f"bal-acc {h['balanced_acc']:.4f} | kappa {h['kappa']:.4f} | AUC {h['auc']:.4f} | "
          f"ECE {h['ece']:.4f}")
    print(f"    open-set (9-way, OOS = error): acc {R['open_acc']:.4f} "
          f"({100*R['oos_rate']:.1f}% of predictions fell outside the shared label space)")
    solo_only = metrics_only[R["head"]["kind"] == "solo expert"]
    ens_only  = metrics_only[R["head"]["kind"] == "ensemble"]
    print(f"    best solo expert here        : {solo_only['acc'].idxmax().split('| ')[-1]} "
          f"(acc {solo_only['acc'].max():.4f}, mF1 {solo_only.loc[solo_only['acc'].idxmax(), 'macro_f1']:.4f})")
    print(f"    best ensemble here           : {ens_only['acc'].idxmax().split('| ')[-1]} "
          f"(acc {ens_only['acc'].max():.4f}, mF1 {ens_only.loc[ens_only['acc'].idxmax(), 'macro_f1']:.4f})")
    print(f"    best overall on this corpus  : {metrics_only['acc'].idxmax().split('| ')[-1]} "
          f"(acc {metrics_only['acc'].max():.4f}) - reported, NOT nominated: the operating point "
          "was fixed on internal validation before any external image was seen.")

json.dump(ext_report, open(f"{EXT_DIR}/external_report.json", "w"), indent=2, default=float)
try:
    b = json.load(open(f"{BUNDLE_DIR}/bundle.json"))
    b["external_validation"] = {ds: {"n": v["n_images"], "classes": v["classes"],
                                     "closed_set": v["closed_set"],
                                     "open_set_accuracy": v["open_set_accuracy"],
                                     "all_methods": v["all_methods"]}
                                for ds, v in ext_report["corpora"].items()}
    json.dump(b, open(f"{BUNDLE_DIR}/bundle.json", "w"), indent=2, default=float)
    print("\n  bundle.json updated with the external results.")
except Exception as e:
    print("  bundle update skipped:", e)

print(f"\n  external figures -> {EXT_FIG}\n  external tables  -> {EXT_TAB}"
      f"\n  external report  -> {EXT_DIR}/external_report.json")
print("  External validation complete.")
