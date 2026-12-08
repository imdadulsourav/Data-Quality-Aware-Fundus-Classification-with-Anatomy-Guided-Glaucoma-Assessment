# %% [markdown]
# **common/s13_metrics.py** - Phase 5: metrics. Multi-class AUC is macro-averaged one-vs-rest (roc_auc_score(..., multi_class='ovr', average='macro')).
#
# Extracted verbatim from notebook cell(s) v3[34], v3[35], v3[36], v3[37], v3[38]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 5 — metrics and reporting
#
# Every expert and every combiner gets the same full report: classification report, headline metrics
# (accuracy, macro/weighted F1, balanced accuracy, Cohen's kappa, macro one-vs-rest ROC-AUC, test NLL,
# expected calibration error), raw and row-normalised confusion matrices, per-class F1, ROC and
# precision-recall curves and a reliability diagram. Everything is written to `tables/` and `figures/`.

# %%
def expected_calibration_error(prob, y, n_bins=10):
    conf = prob.max(1); correct = (prob.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins+1); ece = 0.0
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b+1])
        if m.sum(): ece += m.mean()*abs(correct[m].mean() - conf[m].mean())
    return float(ece)

def _slug(name): return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")

def evaluate_and_report(name, y_true, y_pred, y_prob, info="", figures=True):
    slug = _slug(name)
    print("\n" + "="*78); print(f"  {name}")
    if info: print(f"  {info}")
    print("="*78)
    rep_txt = classification_report(y_true, y_pred, labels=list(range(C_NUM)),
                                    target_names=SHORT, digits=3, zero_division=0)
    print(rep_txt)
    open(f"{TAB_DIR}/{slug}_classification_report.txt", "w", encoding="utf-8").write(rep_txt)
    pd.DataFrame(classification_report(y_true, y_pred, labels=list(range(C_NUM)), target_names=SHORT,
                                       output_dict=True, zero_division=0)).T.round(4)\
      .to_csv(f"{TAB_DIR}/{slug}_classification_report.csv")

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    bal = balanced_accuracy_score(y_true, y_pred)
    kap = cohen_kappa_score(y_true, y_pred)
    yb  = label_binarize(y_true, classes=list(range(C_NUM)))
    try:    auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except Exception: auc = float("nan")
    nll = float(-np.mean(np.log(y_prob[np.arange(len(y_true)), y_true] + 1e-9)))
    ece = expected_calibration_error(y_prob, y_true)
    print(f"  Accuracy {acc:.4f} | Macro-F1 {mf1:.4f} | Weighted-F1 {wf1:.4f} | Balanced-Acc {bal:.4f}"
          f" | kappa {kap:.4f} | Macro ROC-AUC {auc:.4f} | NLL {nll:.4f} | ECE {ece:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(C_NUM)))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    pd.DataFrame(cm, index=SHORT, columns=SHORT).to_csv(f"{TAB_DIR}/{slug}_confusion_counts.csv")
    f1c = f1_score(y_true, y_pred, average=None, labels=list(range(C_NUM)), zero_division=0)

    if figures:
        fig, ax = plt.subplots(1, 2, figsize=(16, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SHORT, yticklabels=SHORT, ax=ax[0])
        ax[0].set_title(f"{name} — confusion (counts)", fontweight="bold")
        ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true")
        sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Greens", xticklabels=SHORT, yticklabels=SHORT, ax=ax[1])
        ax[1].set_title(f"{name} — confusion (row-normalised / recall)", fontweight="bold")
        ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true")
        plt.tight_layout(); fig.savefig(f"{FIG_DIR}/20_{slug}_confusion.png", dpi=150, bbox_inches="tight"); plt.show()

        fig, ax = plt.subplots(1, 3, figsize=(19, 5))
        bars = ax[0].bar(SHORT, f1c, color=plt.cm.coolwarm_r(f1c), edgecolor="white")
        for b, v in zip(bars, f1c): ax[0].text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.2f}", ha="center", fontsize=8)
        ax[0].axhline(mf1, color="navy", ls="--", label=f"macro-F1 {mf1:.3f}")
        ax[0].set_ylim(0, 1.05); ax[0].set_title("per-class F1", fontweight="bold"); ax[0].legend()
        ax[0].tick_params(axis="x", rotation=40)
        for c in range(C_NUM):
            if yb[:, c].sum() == 0: continue
            fpr, tpr, _ = roc_curve(yb[:, c], y_prob[:, c])
            ax[1].plot(fpr, tpr, lw=1.3, label=f"{SHORT[c]} ({auc_fn(fpr, tpr):.2f})")
            pr, rc, _ = precision_recall_curve(yb[:, c], y_prob[:, c])
            ax[2].plot(rc, pr, lw=1.3, label=f"{SHORT[c]} ({average_precision_score(yb[:, c], y_prob[:, c]):.2f})")
        ax[1].plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
        ax[1].set_title(f"ROC (OvR), macro-AUC {auc:.3f}", fontweight="bold")
        ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].legend(fontsize=7, loc="lower right")
        ax[2].set_title("Precision-recall (OvR)", fontweight="bold")
        ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].set_ylim(0, 1.02)
        ax[2].legend(fontsize=7, loc="lower left")
        fig.suptitle(name, fontweight="bold", fontsize=13)
        plt.tight_layout(); fig.savefig(f"{FIG_DIR}/21_{slug}_curves.png", dpi=150, bbox_inches="tight"); plt.show()

        conf = y_prob.max(1); correct = (y_prob.argmax(1) == y_true).astype(float)
        bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(conf, bins)-1, 0, 9)
        bx, by = [], []
        for b in range(10):
            m = idx == b
            if m.sum(): bx.append(conf[m].mean()); by.append(correct[m].mean())
        fig, ax = plt.subplots(figsize=(5.2, 5))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        ax.plot(bx, by, "-o", label=f"model (ECE {ece:.3f})")
        ax.set_title(f"{name} — reliability", fontweight="bold")
        ax.set_xlabel("mean predicted confidence"); ax.set_ylabel("empirical accuracy")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend()
        plt.tight_layout(); fig.savefig(f"{FIG_DIR}/22_{slug}_calibration.png", dpi=150, bbox_inches="tight"); plt.show()

    return dict(name=name, acc=acc, macro_f1=mf1, weighted_f1=wf1, balanced_acc=bal,
                kappa=kap, auc=auc, nll=nll, ece=ece, f1_per_class=f1c, pred=y_pred)

# %%
summ, PREDS = [], {}
for tag in MODEL_TAGS:
    r = evaluate_and_report(f"{tag} (solo, TTA)", test_true, test_probs[tag].argmax(1), test_probs[tag],
                            info=f"single expert, view={MODEL_SPECS[tag]['view']}, "
                                 f"temperature {temps[tag]:.3f}, plain argmax")
    summ.append(r); PREDS[r["name"]] = r["pred"]

for name, cb in COMBINERS.items():
    r = evaluate_and_report(f"ENSEMBLE - {name}", test_true, cb["test_pred"], cb["test_prob"],
                            info=cb["note"])
    summ.append(r); PREDS[r["name"]] = r["pred"]

# %%
head = pd.DataFrame(summ).set_index("name")[
    ["acc", "macro_f1", "weighted_f1", "balanced_acc", "kappa", "auc", "nll", "ece"]]
val_acc_map = {f"{t} (solo, TTA)": accuracy_score(val_true, val_probs[t].argmax(1)) for t in MODEL_TAGS}
val_acc_map.update({f"ENSEMBLE - {n}": accuracy_score(val_true, c["val_pred"])
                    for n, c in COMBINERS.items()})
head.insert(0, "val_acc", [val_acc_map.get(i, np.nan) for i in head.index])
print("\n================ HEADLINE METRICS ================")
print(head.round(4).to_string())
head.round(4).to_csv(f"{TAB_DIR}/headline_metrics_all.csv")

ladder = pd.DataFrame({s["name"]: s["f1_per_class"] for s in summ}, index=SHORT).round(3)
print("\n================ PER-CLASS F1 LADDER (test) ================")
print(ladder.to_string())
ladder.to_csv(f"{TAB_DIR}/per_class_f1_ladder.csv")

fig, ax = plt.subplots(figsize=(15, 5))
ladder.plot(kind="bar", ax=ax, width=0.85)
ax.set_title("Per-class F1 — individual experts vs. combiners", fontweight="bold")
ax.set_ylabel("F1"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, ncol=2)
plt.xticks(rotation=30, ha="right"); plt.tight_layout()
fig.savefig(f"{FIG_DIR}/23_per_class_f1_ladder.png", dpi=150, bbox_inches="tight"); plt.show()

# %%
# == the triangle, where the anatomy pipeline is supposed to act ===============
# Internal TEST images whose true class is Glaucoma / Healthy / Myopia, scored 3-way. Every
# 9-way method is restricted to the triangle (argmax over its three columns); the specialist is
# scored on its own posterior. This is where the gain should show up if there is one.
_tsel = np.isin(test_true, TRI)
_y3 = np.array([TRI_MAP[int(v)] for v in test_true[_tsel]])
_tri_rows, _tri_pred = [], {}
_cands = [(f"{t} (solo, TTA)", test_probs[t][_tsel][:, TRI], test_probs[t].argmax(1)[_tsel])
          for t in MODEL_TAGS] + \
         [(f"ENSEMBLE - {n}", COMBINERS[n]["test_prob"][_tsel][:, TRI], COMBINERS[n]["test_pred"][_tsel])
          for n in COMBINER_NAMES] + \
         [(f"{SPEC_TAG} (specialist alone)", SPEC_TEST_P[_tsel], None)]
for nm, P3, p9 in _cands:
    pr = P3.argmax(1); _tri_pred[nm] = pr
    f1c = f1_score(_y3, pr, average=None, labels=[0, 1, 2], zero_division=0)
    _tri_rows.append({"method": nm, "n": int(_tsel.sum()),
                      "3-way acc": accuracy_score(_y3, pr),
                      "3-way macro-F1": f1_score(_y3, pr, average="macro", zero_division=0),
                      **{f"F1 {TRI_SHORT[k]}": f1c[k] for k in range(3)},
                      "9-way acc on these images": (accuracy_score(test_true[_tsel], p9)
                                                    if p9 is not None else np.nan)})
TRIANGLE_TBL = pd.DataFrame(_tri_rows).set_index("method").round(4)
TRIANGLE_TBL.to_csv(f"{TAB_DIR}/triangle_glaucoma_healthy_myopia.csv")
print(f"Triangle subset of the internal test set: {int(_tsel.sum())} images "
      f"({', '.join(f'{s}={int((_y3==k).sum())}' for k, s in enumerate(TRI_SHORT))})")
print(TRIANGLE_TBL.to_string())

_show = ["ENSEMBLE - Equal soft vote", f"{SPEC_TAG} (specialist alone)", f"ENSEMBLE - {ANAT_GATED}"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, nm in zip(axes, _show):
    cm = confusion_matrix(_y3, _tri_pred[nm], labels=[0, 1, 2])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=TRI_SHORT, yticklabels=TRI_SHORT,
                ax=ax, cbar=False)
    ax.set_title(nm.replace("ENSEMBLE - ", ""), fontweight="bold", fontsize=10)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
fig.suptitle("Internal test - the Glaucoma / Healthy / Myopia triangle", fontweight="bold")
plt.tight_layout(); fig.savefig(f"{FIG_DIR}/25_triangle_confusions.png", dpi=150, bbox_inches="tight")
plt.show()
