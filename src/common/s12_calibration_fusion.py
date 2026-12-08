# %% [markdown]
# **common/s12_calibration_fusion.py** - Phase 4: temperature scaling, expert retirement on validation, and every combiner (equal vote, logit mean, meta-stack, learned gate, fixed 50/50 anatomy mix).
#
# Extracted verbatim from notebook cell(s) v3[31], v3[32], v3[33]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 4 — calibration, expert retirement, and fusion (all fitted on validation)
#
# 1. **Temperature scaling** per expert, and for the specialist on the validation images of the
#    triangle, so every probability vector is on an honest confidence scale.
# 2. **Expert retirement (Phase 3c), decided on validation across every seed.** For each seed the
#    equal soft vote is scored on validation with and without each expert. An expert is retired
#    only if removing it **raises validation accuracy in every seed** and does not lower mean
#    validation macro-F1; at most `prune_max_retire` experts go, and at least `prune_min_keep`
#    stay. With fewer than two seeds nothing is retired. This replaces v2's leave-one-out on the
#    *test* set, which is kept in Phase 7 only as a diagnostic.
# 3. **Combiners.** Only four survive from v2's seven, plus the new anatomy fusion:
#    * **Equal soft vote** — zero fitted parameters; the deployment default.
#    * **Logit mean** — the same average taken in logit space (a baseline).
#    * **Meta-stack** — logistic regression on the concatenated calibrated probabilities; its
#      validation score is 5-fold out-of-fold.
#    * **Equal vote + anatomy gate (learned)** — hierarchical: the equal vote fixes how much
#      probability lies in {Glaucoma, Healthy, Myopia}; a logistic gate re-divides that mass from
#      (i) the ensemble's within-triangle split, (ii) the specialist's 3-way posterior and (iii)
#      the standardised cup-to-disc features. The gate is fit on validation images whose true
#      class is in the triangle; its validation posterior is out-of-fold. Mass outside the
#      triangle is never touched, so the gate cannot create or remove a non-triangle prediction.
#    * **Equal vote + anatomy mix (fixed 50/50)** — the same hierarchy with a fixed average of
#      ensemble and specialist, so the value of the *learned* weighting is measured, not assumed.
#

# %%
def fit_temperature(logits, labels):
    lg = torch.tensor(logits, dtype=torch.float, device=DEVICE)
    lb = torch.tensor(labels, dtype=torch.long, device=DEVICE)
    T = torch.ones(1, device=DEVICE, requires_grad=True)
    opt = optim.LBFGS([T], lr=0.05, max_iter=200)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(lg / T.clamp(min=1e-2), lb); loss.backward(); return loss
    opt.step(closure)
    return float(T.clamp(min=1e-2).item())

def softmax_np(x):
    x = x - x.max(1, keepdims=True); e = np.exp(x); return e / e.sum(1, keepdims=True)

def equal_vote(probs, tags):
    return np.mean([probs[t] for t in tags], axis=0)

def load_seed_logits(s, tag, split):
    return np.load(f"{seed_dir(s)}/{tag}_{split}_logits.npy")

# == Phase 3c - expert retirement on VALIDATION, across seeds ===================
prune_rows, per_seed_full = [], {}
for s in SEEDS_AVAILABLE:
    vp = {}
    for t in MODEL_TAGS:
        lg = load_seed_logits(s, t, "val")
        vp[t] = softmax_np(lg / fit_temperature(lg, val_true))
    full = equal_vote(vp, MODEL_TAGS).argmax(1)
    fa, ff = accuracy_score(val_true, full), f1_score(val_true, full, average="macro")
    per_seed_full[s] = (fa, ff)
    for e in MODEL_TAGS:
        rest = [t for t in MODEL_TAGS if t != e]
        pr = equal_vote(vp, rest).argmax(1)
        prune_rows.append(dict(seed=s, expert=e, val_acc_with=round(fa, 4),
                               val_acc_without=round(accuracy_score(val_true, pr), 4),
                               d_acc=round(accuracy_score(val_true, pr) - fa, 4),
                               d_mf1=round(f1_score(val_true, pr, average="macro") - ff, 4)))
PRUNE_LONG = pd.DataFrame(prune_rows)
RETIRED = []
if len(PRUNE_LONG):
    PRUNE_TBL = PRUNE_LONG.pivot_table(index="expert", columns="seed", values="d_acc")
    PRUNE_TBL.columns = [f"d_acc seed {c}" for c in PRUNE_TBL.columns]
    PRUNE_TBL["mean d_acc"] = PRUNE_LONG.groupby("expert")["d_acc"].mean()
    PRUNE_TBL["mean d_mF1"] = PRUNE_LONG.groupby("expert")["d_mf1"].mean()
    PRUNE_TBL["better without in every seed"] = PRUNE_LONG.groupby("expert")["d_acc"].apply(
        lambda v: bool((v > 0).all()))
    PRUNE_TBL = PRUNE_TBL.round(4)
    if CONFIG["prune_enabled"] and len(SEEDS_AVAILABLE) >= 2:
        cand = PRUNE_TBL[(PRUNE_TBL["better without in every seed"]) &
                         (PRUNE_TBL["mean d_mF1"] >= 0)].sort_values("mean d_acc", ascending=False)
        for e in cand.index:
            if len(RETIRED) >= CONFIG["prune_max_retire"]:
                break
            if len(MODEL_TAGS) - len(RETIRED) - 1 < CONFIG["prune_min_keep"]:
                break
            RETIRED.append(e)
    PRUNE_TBL["decision"] = ["RETIRED" if e in RETIRED else "kept" for e in PRUNE_TBL.index]
    PRUNE_TBL.to_csv(f"{TAB_DIR}/expert_retirement_validation.csv")
    print("Expert retirement - change in VALIDATION accuracy of the equal vote when the expert is "
          "removed (positive = the vote is better without it):")
    print(PRUNE_TBL.to_string())
else:
    PRUNE_TBL = None
if len(SEEDS_AVAILABLE) < 2:
    print("Fewer than two complete seeds: the retirement rule needs a variance estimate, so no "
          "expert is retired.")
ENSEMBLE_TAGS = [t for t in MODEL_TAGS if t not in RETIRED]
print(f"\nRetired: {RETIRED or 'none'}  ->  ensemble experts: {ENSEMBLE_TAGS}")
print("(Decided on validation before any test number below was computed.)")


# %%
# == fusion: every combiner, built by one function so Phase 4, Phase 11 (per seed) and
#    Phase 10 (external) cannot drift apart ===================================
COMBINER_NAMES = ["Equal soft vote", "Logit mean", "Meta-stack (logistic)",
                  "Equal vote + anatomy gate (learned)", "Equal vote + anatomy mix (fixed 50/50)"]
ANAT_GATED, ANAT_FIXED = COMBINER_NAMES[3], COMBINER_NAMES[4]

def gate_design(P9, S3, Z):
    """Gate inputs: ensemble's within-triangle split, specialist posterior, CDR features."""
    m = np.clip(P9[:, TRI].sum(1, keepdims=True), 1e-9, None)
    b = P9[:, TRI] / m
    return np.hstack([np.log(b + 1e-6), np.log(np.clip(S3, 1e-6, None)), Z])

def apply_triangle(P9, q3):
    """Re-divide the triangle's probability mass according to q3; nothing else changes."""
    out = P9.copy()
    out[:, TRI] = P9[:, TRI].sum(1, keepdims=True) * q3
    return out

def _gate_folds(y3):
    return max(2, min(CONFIG["gate_cv_folds"], int(np.bincount(y3, minlength=3).min())))

def fit_all_methods(vlog, tlog, sv_log, st_log, yv, ens_tags, Zv, Zt, seed=42):
    """Calibrate, fuse and return every method's val/test posterior. Fits on validation only.

    vlog/tlog: {tag: logits}; sv_log/st_log: specialist 3-way logits for every val/test image;
    Zv/Zt: standardised anatomy features. Validation posteriors of fitted combiners are
    out-of-fold, so they are honest scores and safe inputs for later calibration (Phase 12).
    """
    out = {"temps": {}, "val": {}, "test": {}}
    vp, tp = {}, {}
    for t in vlog:
        T = fit_temperature(vlog[t], yv); out["temps"][t] = T
        vp[t], tp[t] = softmax_np(vlog[t] / T), softmax_np(tlog[t] / T)
        out["val"][f"{t} (solo, TTA)"], out["test"][f"{t} (solo, TTA)"] = vp[t], tp[t]
    # specialist temperature on validation images of the triangle
    sel = np.isin(yv, TRI); y3 = np.array([TRI_MAP[int(v)] for v in yv[sel]])
    Ts = fit_temperature(sv_log[sel], y3) if sel.sum() >= 3 and len(set(y3)) > 1 else 1.0
    out["spec_T"] = Ts
    s3v, s3t = softmax_np(sv_log / Ts), softmax_np(st_log / Ts)
    out["spec_val"], out["spec_test"] = s3v, s3t

    eqv, eqt = equal_vote(vp, ens_tags), equal_vote(tp, ens_tags)
    out["val"]["ENSEMBLE - Equal soft vote"], out["test"]["ENSEMBLE - Equal soft vote"] = eqv, eqt
    out["val"]["ENSEMBLE - Logit mean"] = softmax_np(np.mean([vlog[t] / out["temps"][t] for t in ens_tags], 0))
    out["test"]["ENSEMBLE - Logit mean"] = softmax_np(np.mean([tlog[t] / out["temps"][t] for t in ens_tags], 0))

    Xv = np.concatenate([vp[t] for t in ens_tags], 1); Xt = np.concatenate([tp[t] for t in ens_tags], 1)
    nf = max(2, min(5, int(np.bincount(yv).min())))
    stack = LogisticRegression(max_iter=3000, C=0.3).fit(Xv, yv)
    oof = cross_val_predict(LogisticRegression(max_iter=3000, C=0.3), Xv, yv,
                            cv=StratifiedKFold(nf, shuffle=True, random_state=seed),
                            method="predict_proba")
    full_v = np.zeros((len(yv), C_NUM)); full_v[:, stack.classes_] = oof
    full_t = np.zeros((len(Xt), C_NUM)); full_t[:, stack.classes_] = stack.predict_proba(Xt)
    out["val"]["ENSEMBLE - Meta-stack (logistic)"], out["test"]["ENSEMBLE - Meta-stack (logistic)"] = full_v, full_t
    out["stack"] = stack

    # ---- the learned anatomy gate ----
    Gv, Gt = gate_design(eqv, s3v, Zv), gate_design(eqt, s3t, Zt)
    gate = LogisticRegression(max_iter=5000, C=CONFIG["gate_C"]).fit(Gv[sel], y3)
    q_v = np.zeros((len(yv), 3)); q_v[:, gate.classes_] = gate.predict_proba(Gv)   # non-triangle rows
    oof3 = cross_val_predict(LogisticRegression(max_iter=5000, C=CONFIG["gate_C"]), Gv[sel], y3,
                             cv=StratifiedKFold(_gate_folds(y3), shuffle=True, random_state=seed),
                             method="predict_proba")
    tmp = np.zeros((sel.sum(), 3)); tmp[:, np.unique(y3)] = oof3; q_v[sel] = tmp
    q_t = np.zeros((len(Gt), 3)); q_t[:, gate.classes_] = gate.predict_proba(Gt)
    out["val"][f"ENSEMBLE - {ANAT_GATED}"] = apply_triangle(eqv, q_v)
    out["test"][f"ENSEMBLE - {ANAT_GATED}"] = apply_triangle(eqt, q_t)
    out["gate"] = gate
    # ---- fixed 50/50 hierarchical mix (ablation of the learned weighting) ----
    bv = eqv[:, TRI] / np.clip(eqv[:, TRI].sum(1, keepdims=True), 1e-9, None)
    bt = eqt[:, TRI] / np.clip(eqt[:, TRI].sum(1, keepdims=True), 1e-9, None)
    out["val"][f"ENSEMBLE - {ANAT_FIXED}"] = apply_triangle(eqv, 0.5 * bv + 0.5 * s3v)
    out["test"][f"ENSEMBLE - {ANAT_FIXED}"] = apply_triangle(eqt, 0.5 * bt + 0.5 * s3t)
    return out

Z_VAL, Z_TEST = POOL_FEATS[indices_dict["val"]], POOL_FEATS[indices_dict["test"]]
FIT = fit_all_methods({t: RESULTS[t][0] for t in MODEL_TAGS}, {t: RESULTS[t][1] for t in MODEL_TAGS},
                      SPEC_RESULTS[0], SPEC_RESULTS[1], val_true, ENSEMBLE_TAGS, Z_VAL, Z_TEST,
                      CONFIG["seed"])
temps = FIT["temps"]; SPEC_T = FIT["spec_T"]; stack = FIT["stack"]; GATE = FIT["gate"]
val_probs  = {t: FIT["val"][f"{t} (solo, TTA)"] for t in MODEL_TAGS}
test_probs = {t: FIT["test"][f"{t} (solo, TTA)"] for t in MODEL_TAGS}
SPEC_VAL_P, SPEC_TEST_P = FIT["spec_val"], FIT["spec_test"]
M_EXP = len(ENSEMBLE_TAGS)
w_equal = np.ones(M_EXP) / M_EXP
print("Temperatures (fit on val):", {t: round(v, 3) for t, v in temps.items()},
      f"| specialist T = {SPEC_T:.3f}")

solo_val_mf1 = np.array([f1_score(val_true, val_probs[t].argmax(1), average="macro") for t in MODEL_TAGS])
solo_val_acc = np.array([accuracy_score(val_true, val_probs[t].argmax(1)) for t in MODEL_TAGS])
print("\nPer-expert validation:")
for t, a, f in zip(MODEL_TAGS, solo_val_acc, solo_val_mf1):
    print(f"  {t:14s} acc {a:.4f}  macro-F1 {f:.4f}" + ("   [RETIRED]" if t in RETIRED else ""))

_notes = {
    "Equal soft vote": f"unweighted average of the calibrated posteriors of {ENSEMBLE_TAGS}; "
                       "zero fitted parameters",
    "Logit mean": "average in temperature-scaled logit space (baseline)",
    "Meta-stack (logistic)": "logistic regression on concatenated calibrated probabilities; "
                             "validation score is out-of-fold",
    ANAT_GATED: "equal vote; triangle mass re-divided by a logistic gate on ensemble split + "
                "specialist posterior + CDR features (validation score out-of-fold)",
    ANAT_FIXED: "equal vote; triangle mass re-divided by a fixed 50/50 mix of ensemble and specialist",
}
COMBINERS = {}
for nm in COMBINER_NAMES:
    vpr, tpr = FIT["val"][f"ENSEMBLE - {nm}"], FIT["test"][f"ENSEMBLE - {nm}"]
    COMBINERS[nm] = dict(val_prob=vpr, test_prob=tpr, val_pred=vpr.argmax(1), test_pred=tpr.argmax(1),
                         note=_notes[nm])
print("\nCombiners (validation accuracy / macro-F1; fitted combiners out-of-fold):")
for nm, cb in COMBINERS.items():
    print(f"  {nm:40s} {accuracy_score(val_true, cb['val_pred']):.4f} / "
          f"{f1_score(val_true, cb['val_pred'], average='macro'):.4f}")

# ---- how the learned gate weighs its three evidence blocks ----
_coef = np.abs(GATE.coef_)                                   # [3 classes, 6 + N_FEATS]
GATE_BLOCKS = pd.DataFrame({
    "inputs": ["ensemble within-triangle split (3)", "specialist posterior (3)",
               f"anatomy features ({N_FEATS})"],
    "mean |coef|": [_coef[:, :3].mean(), _coef[:, 3:6].mean(), _coef[:, 6:].mean()],
    "sum |coef|":  [_coef[:, :3].sum(), _coef[:, 3:6].sum(), _coef[:, 6:].sum()]}).set_index("inputs").round(4)
GATE_FEATS = pd.DataFrame(np.abs(GATE.coef_[:, 6:]).mean(0)[None, :], columns=ANAT_FEATS,
                          index=["mean |coef| over classes"]).T.round(4)
GATE_BLOCKS.to_csv(f"{TAB_DIR}/gate_evidence_blocks.csv"); GATE_FEATS.to_csv(f"{TAB_DIR}/gate_feature_weights.csv")
print("\nLearned gate - weight on each evidence block (inputs on roughly comparable scales):")
print(GATE_BLOCKS.to_string())
