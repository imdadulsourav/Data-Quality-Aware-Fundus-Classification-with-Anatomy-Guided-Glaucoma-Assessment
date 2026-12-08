# %% [markdown]
# **v3/r12_label_shift.py** - Phase 12: label-shift correction (BCTS, SLD-EM, BBSE) on every corpus.
#
# Extracted verbatim from notebook cell(s) v3[63], v3[64], v3[65]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ---
#
# # Phase 12 — label-shift (prior) adaptation of the frozen posteriors
#
# *(Motivating numbers below are from the v2 run; v3 recomputes everything.)* Phase 10 produced one result that does not fit the rest: on RFMiD the **meta-stack** reaches
# `0.8031` accuracy against `0.6985` for the equal soft vote — a ten-point jump — while at the same
# time its **balanced accuracy is lower** (`0.7681` vs `0.7940`), its **AUC is lower**
# (`0.9381` vs `0.9594`) and its **ECE is three times worse** (`0.1285` vs `0.0429`). Discrimination
# got worse and accuracy got better. There is only one thing that does that: a change in the
# **class prior**.
#
# RFMiD's usable pool is 51.5 % Healthy (669 / 1300). Our training corpus is roughly a quarter
# Glaucoma. The unmasked confusion table says exactly what happens as a result — of 669 healthy
# RFMiD images, **366 are called Glaucoma** and only 237 Healthy. The same failure replicates on
# JSIEC (15 of 38 healthy images called Glaucoma). Those 366 images alone are 28 % of RFMiD.
#
# ## The model
#
# Under the **label-shift** (prior-shift) assumption — `p(x | y)` is the same in source and target,
# only `p(y)` changes — the target posterior is a reweighting of the source posterior:
#
# ```
# p_t(y | x)  ∝  p_s(y | x) · π_t(y) / π_s(y)
# ```
#
# so adapting a frozen classifier to a new prior requires estimating one vector, `π_t`, and nothing
# else. No weights move. Three estimators are implemented:
#
# | Estimator | Uses | Reference |
# |---|---|---|
# | **BCTS** (bias-corrected temperature scaling) | source validation, labelled | Alexandari, Kundaje & Shrikumar, *ICML* 2020 |
# | **EM / SLD** | target images, **unlabelled** | Saerens, Latinne & Decaestecker, *Neural Computation* 14(1), 2002 |
# | **BBSE** (black-box shift estimation) | source validation + target predictions | Lipton, Wang & Smola, *ICML* 2018 |
#
# Alexandari et al.'s central finding is that *calibrate first, then run EM* is hard to beat — which
# is why BCTS is fitted before every estimator here, on validation only. Our pipeline already
# temperature-scales each expert; BCTS adds a per-class bias and refits a temperature **on the fused
# posterior**, since an average of calibrated posteriors is not itself guaranteed calibrated.
#
# ## What is and is not used
#
# * **BCTS is fitted on the internal validation split only.** No target data.
# * **EM and BBSE use the target images without their labels.** This is transductive but
#   label-free — the honest description is *unsupervised prior adaptation*, and it is stated that
#   way rather than being presented as inductive.
# * Target labels are used **only** to score the result, and to plot the estimated prior against the
#   true one as a diagnostic. They never enter the estimator.
#
# Because "you tuned on the evaluation set" is the obvious objection to any transductive method, an
# **inductive split-half variant** is also reported: the prior is estimated on one random half of the
# unlabelled target and applied to the other half, and vice versa, so every image's correction was
# estimated without that image. Five random halvings are averaged.
#
# ## Two protocols, because the label spaces do not match
#
# * **Open-set (9-way).** The full nine-class posterior is adapted, and a prediction outside the
#   classes the corpus can contain counts as an error. This is the deployment scenario, and the one
#   where the 28 % of RFMiD lost to phantom glaucoma lives.
# * **Closed-set (restricted).** The posterior is first masked to the shared classes and
#   renormalised, then adapted within that space. BCTS is refit on the validation images belonging
#   to those same classes, so source and target live in the same simplex.
#
# ## Stated limitation
#
# Label shift assumes `p(x | y)` is unchanged. Between a Bangladeshi Topcon TRC-50DX corpus and
# RFMiD's three cameras it plainly *is* changed — there is covariate shift here as well. The
# estimator will therefore absorb some covariate shift into `π̂_t`. This is a first-order correction,
# not a proof, and three diagnostics are reported so the reader can judge it: the EM
# log-likelihood must increase monotonically, the estimated prior is plotted against the true one,
# and the internal test set — where `π_t ≈ π_s` by construction — is run as a **negative control**
# that the method must leave essentially unchanged.

# %%
# == Phase 12.0 - BCTS, SLD-EM and BBSE, with their correctness checks ========

def bcts_fit(p_val, y_val, max_iter=500):
    """Bias-corrected temperature scaling: q = softmax(log(p)/T + b), fit on validation NLL.

    Operates on log-probabilities, which are valid logits: softmax is invariant to the per-row
    constant that separates log p from the original logits. T is parameterised as exp(logT) so it
    stays positive, and b is mean-centred because softmax is shift-invariant (b is otherwise
    unidentifiable up to a constant).
    """
    z = torch.tensor(np.log(np.clip(p_val, 1e-12, None)), dtype=torch.float, device=DEVICE)
    y = torch.tensor(np.asarray(y_val), dtype=torch.long, device=DEVICE)
    logT = torch.zeros(1, device=DEVICE, requires_grad=True)
    b    = torch.zeros(z.shape[1], device=DEVICE, requires_grad=True)
    opt  = optim.LBFGS([logT, b], lr=0.1, max_iter=max_iter)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / torch.exp(logT).clamp(min=1e-2) + b, y)
        loss.backward(); return loss
    opt.step(closure)
    T  = float(torch.exp(logT).clamp(min=1e-2).item())
    bb = b.detach().cpu().numpy().astype(float); bb = bb - bb.mean()
    return T, bb

def bcts_apply(p, T, b):
    return softmax_np(np.log(np.clip(p, 1e-12, None)) / T + b)

def apply_prior(p, pi_s, pi_t):
    """p_t(y|x) proportional to p_s(y|x) * pi_t(y)/pi_s(y)."""
    w = np.clip(pi_t, 1e-12, None) / np.clip(pi_s, 1e-12, None)
    q = p * w
    return q / np.clip(q.sum(1, keepdims=True), 1e-300, None)

PA_EM_DAMPING = 0.0   # 0 = the plain maximum-likelihood SLD estimator; see the note below

def sld_em(p_tgt, pi_s, max_iter=2000, tol=1e-9, damping=None):
    """Saerens-Latinne-Decaestecker EM for the target prior, from UNLABELLED target posteriors.

    Maximises the target marginal log-likelihood  sum_i log sum_y r_i(y) pi_t(y)  with
    r_i(y) = p_s(y|x_i)/pi_s(y). The per-image evidence p(x_i) cancels in the E-step, so no
    density model is needed. The log-likelihood is returned so monotonicity can be asserted.

    `damping > 0` turns the M-step into MAP-EM under a Dirichlet prior centred on pi_s, i.e.
    pi <- (posterior mean + damping*pi_s)/(1 + damping). It is available as a guard against the
    degenerate solutions EM can reach on a MISCALIBRATED posterior (demonstrated in the unit test
    below), and defaults to OFF so that the estimator reported in the paper is the plain SLD one.
    With damping > 0 the returned series is still the data log-likelihood, which is then no longer
    the objective being maximised and need not be monotone.
    """
    damping = PA_EM_DAMPING if damping is None else damping
    pi_s = np.clip(np.asarray(pi_s, float), 1e-12, None); pi_s = pi_s / pi_s.sum()
    r    = np.clip(p_tgt, 1e-12, None) / pi_s
    pi_t, ll = pi_s.copy(), []
    for _ in range(max_iter):
        num  = r * pi_t
        den  = np.clip(num.sum(1, keepdims=True), 1e-300, None)
        ll.append(float(np.mean(np.log(den))))
        post = num / den
        new  = post.mean(0)
        if damping > 0:
            new = (new + damping * pi_s) / (1.0 + damping)
        new  = np.clip(new, 0.0, None); new = new / new.sum()
        shift = float(np.abs(new - pi_t).max()); pi_t = new
        if shift < tol:
            break
    return pi_t, np.asarray(ll)

def bbse(p_val, y_val, p_tgt, K):
    """Black-box shift estimation (Lipton et al., ICML 2018), hard-confusion-matrix variant.

    C[i,j] = p_source(yhat = i, y = j) estimated on the labelled source validation split;
    q[i] = p_target(yhat = i). Solving C w = q gives w = pi_t/pi_s. The condition number of C is
    returned because with thin classes it can be large, in which case the estimate is unreliable
    and should be read as such rather than trusted.
    """
    yv, yh = np.asarray(y_val), p_val.argmax(1)
    C = np.zeros((K, K))
    for i, j in zip(yh, yv):
        C[i, j] += 1.0
    C /= max(len(yv), 1)
    q = np.bincount(p_tgt.argmax(1), minlength=K).astype(float) / max(len(p_tgt), 1)
    w, *_ = np.linalg.lstsq(C, q, rcond=None)
    w = np.clip(w, 0.0, None)
    pi_s = np.bincount(yv, minlength=K).astype(float) / max(len(yv), 1)
    pi_t = w * pi_s
    tot  = pi_t.sum()
    pi_t = pi_t / tot if tot > 1e-12 else pi_s.copy()
    try:
        cond = float(np.linalg.cond(C))
    except Exception:
        cond = float("inf")
    return pi_t, w, cond

def prior_of(y, K):
    v = np.bincount(np.asarray(y), minlength=K).astype(float)
    return v / max(v.sum(), 1.0)

def tv_distance(a, b):
    return float(0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum())

# ---- source priors ----------------------------------------------------------
PI_TRAIN = prior_of(pool_labels[indices_dict["train"]], C_NUM)
PI_VAL   = prior_of(val_true, C_NUM)
PI_TEST  = prior_of(test_true, C_NUM)
# BCTS is fitted on validation, so the calibrated posteriors are calibrated to the VALIDATION
# prior; that is therefore the pi_s used everywhere below. The split is stratified, so it should
# be indistinguishable from the training prior - printed here so the reader can check.
PI_SRC = PI_VAL
print("Source priors (9-way):")
print(pd.DataFrame({"train": PI_TRAIN, "val (= pi_s)": PI_VAL, "test": PI_TEST},
                   index=SHORT).round(4).to_string())
print(f"  TV(train, val) = {tv_distance(PI_TRAIN, PI_VAL):.4f}   "
      f"TV(train, test) = {tv_distance(PI_TRAIN, PI_TEST):.4f}")

# ---- the method set, identical to the one Phase 10 evaluates ----------------
# Validation and internal-test posteriors for every solo expert and every combiner. The fitted
# combiners' (meta-stack, anatomy gate) validation posteriors are already OUT-OF-FOLD (Phase 4),
# so fitting BCTS on them does not calibrate against their own training data.
PA_VAL, PA_INT = {}, {}
for t in MODEL_TAGS:
    PA_VAL[f"{t} (solo, TTA)"] = val_probs[t]
    PA_INT[f"{t} (solo, TTA)"] = test_probs[t]
for n, cb in COMBINERS.items():
    PA_VAL[f"ENSEMBLE - {n}"] = cb["val_prob"]
    PA_INT[f"ENSEMBLE - {n}"] = cb["test_prob"]
print(f"\nMethods carried into Phase 12/13: {len(PA_VAL)}")

# ---- unit test 1: can the estimator recover a KNOWN prior? -----------------
# A well-specified synthetic problem with exact Bayes posteriors, so the answer is known in
# closed form and the test does not depend on anything the notebook trained.
def _em_unit_test(verbose=True):
    rs = np.random.RandomState(0); K, N = 5, 20000
    pi_a = np.array([0.05, 0.35, 0.30, 0.20, 0.10])       # source prior
    pi_b = np.array([0.60, 0.10, 0.10, 0.15, 0.05])       # target prior
    mu = (np.arange(K) - 2.0) * 1.5                       # unit-variance Gaussians, 1.5 apart
    y = rs.choice(K, N, p=pi_b); x = mu[y] + rs.randn(N)
    lik = np.exp(-0.5 * (x[:, None] - mu[None, :])**2)
    p_src = lik * pi_a; p_src = p_src / p_src.sum(1, keepdims=True)   # calibrated by construction
    est, _ = sld_em(p_src, pi_a, damping=0.0)
    acc0   = float((p_src.argmax(1) == y).mean())
    acc1   = float((apply_prior(p_src, pi_a, est).argmax(1) == y).mean())
    acc_or = float((apply_prior(p_src, pi_a, pi_b).argmax(1) == y).mean())
    tv0, tv1 = tv_distance(pi_a, pi_b), tv_distance(est, pi_b)
    # the same data through a deliberately UNDER-CONFIDENT posterior
    p_bad = p_src ** 0.25; p_bad = p_bad / p_bad.sum(1, keepdims=True)
    est_bad, _ = sld_em(p_bad, pi_a, damping=0.0)
    if verbose:
        print(f"  [unit test] calibrated posterior     : TV(EM, true) {tv1:.4f} vs "
              f"TV(source, true) {tv0:.4f}; accuracy {acc0:.4f} -> {acc1:.4f} "
              f"(oracle prior: {acc_or:.4f})")
        print(f"  [unit test] under-confident posterior : TV(EM, true) "
              f"{tv_distance(est_bad, pi_b):.4f}, largest single-class mass "
              f"{est_bad.max():.3f} -> the estimator degenerates when the posterior is not "
              "calibrated")
    assert tv1 < 0.25 * tv0, f"EM failed to recover a known prior (TV {tv1:.4f} vs {tv0:.4f})"
    assert acc1 >= acc0, "prior adaptation made a well-specified problem worse"
    assert acc_or - acc1 < 0.02, "EM did not reach the accuracy of the oracle prior"
    assert est_bad.max() > est.max(), "the miscalibration demonstration did not reproduce"
    return True

# ---- unit test 2: the estimator's internal consistency ---------------------
_pv = PA_VAL["ENSEMBLE - Equal soft vote"]; _pt = PA_INT["ENSEMBLE - Equal soft vote"]
_T0, _b0 = bcts_fit(_pv, val_true)
_pc = bcts_apply(_pt, _T0, _b0)                  # the pipeline's actual input to EM
_pi, _ll = sld_em(_pc, PI_SRC, damping=0.0)
assert np.all(np.diff(_ll) >= -1e-10), "EM log-likelihood decreased - implementation error"
assert abs(_pi.sum() - 1.0) < 1e-9
_lhs = apply_prior(_pc, PI_SRC, _pi)
_num = np.clip(_pc, 1e-12, None) / np.clip(PI_SRC, 1e-12, None) * _pi
assert np.allclose(_lhs, _num / _num.sum(1, keepdims=True), atol=1e-10)

print("\nCorrectness checks:")
_em_unit_test()
print(f"  EM log-likelihood monotone over {len(_ll)} iterations "
      f"({_ll[0]:.5f} -> {_ll[-1]:.5f}); apply_prior() matches the E-step to 1e-10")
print(f"  BCTS on the fused validation posterior: T = {_T0:.3f}, "
      f"bias range [{_b0.min():+.3f}, {_b0.max():+.3f}]")

# ---- negative control on the internal test set ------------------------------
# pi_test is approximately pi_val by construction (stratified split), so a correct estimator must
# leave the internal test set essentially untouched. This is the check that would catch a real bug.
_acc_before = float(accuracy_score(test_true, _pc.argmax(1)))
_acc_after  = float(accuracy_score(test_true, _lhs.argmax(1)))
_ctl_ok = abs(_acc_after - _acc_before) <= 0.01
print(f"  NEGATIVE CONTROL (internal test, equal soft vote): "
      f"accuracy {_acc_before:.4f} -> {_acc_after:.4f} ({_acc_after-_acc_before:+.4f}), "
      f"TV(EM prior, source prior) = {tv_distance(_pi, PI_SRC):.4f} "
      f"[true TV = {tv_distance(PI_TEST, PI_SRC):.4f}]")
print(f"  -> {'PASS' if _ctl_ok else 'FAIL'}: adaptation "
      + ("changes almost nothing where there is almost no prior shift, as it must."
         if _ctl_ok else
         "moved the internal test set by more than one point. Inspect the calibration of the "
         "fused posterior before trusting the external numbers."))
print("\n  Note. SLD-EM is a maximum-likelihood estimator that assumes p_s(y|x) is a CALIBRATED "
      "posterior.\n  Unit test 1 shows what happens when it is not: the likelihood is maximised by "
      "collapsing the\n  prior onto a rare class. That is the whole reason BCTS is fitted first "
      "everywhere below, and it\n  is the finding Alexandari et al. (ICML 2020) built their method "
      "on.")

# %%
# == Phase 12.1 - adapt every method on every corpus, both protocols ==========
PA_VARIANTS = ["none", "BCTS", "BCTS+EM", "BCTS+EM (split-half)", "BCTS+BBSE"]
PA_SPLITHALF_REPS = 5
PRIOR_ADAPTED = {}          # (corpus, protocol, method, variant) -> adapted posterior
PRIOR_ESTIMATES = {}        # (corpus, protocol, method, variant) -> estimated prior
# Source-side counterparts, kept for Phase 13: a rejection threshold has to be frozen on the
# SOURCE validation split under the same transformation the target posterior received.
PA_VALRAW = {}              # (corpus, protocol, method) -> uncalibrated validation posterior
PA_VALCAL = {}              # (corpus, protocol, method) -> BCTS-calibrated validation posterior
PA_VALY   = {}              # (corpus, protocol)         -> validation labels in that label space
PA_TGTY   = {}              # (corpus, protocol)         -> target labels in that label space
PA_DIAG   = []              # one row per (corpus, protocol, method): estimator health checks

_HEALTHY = SHORT.index("Healthy") if "Healthy" in SHORT else None
_GLAUCOMA = SHORT.index("Glaucoma") if "Glaucoma" in SHORT else None

def em_splithalf(p_tgt, pi_s, n_rep=PA_SPLITHALF_REPS, seed=None):
    """Inductive variant: every image is corrected by a prior estimated WITHOUT that image."""
    rs, N = np.random.RandomState(BASE_SEED if seed is None else seed), len(p_tgt)
    if N < 4:
        return p_tgt.copy(), pi_s.copy()
    acc, pis = np.zeros_like(p_tgt), []
    for _ in range(n_rep):
        perm = rs.permutation(N); A, Bh = perm[:N//2], perm[N//2:]
        piA, _ = sld_em(p_tgt[A],  pi_s)
        piB, _ = sld_em(p_tgt[Bh], pi_s)
        cur = np.empty_like(p_tgt)
        cur[Bh] = apply_prior(p_tgt[Bh], pi_s, piA)     # held-out half corrected by the other half
        cur[A]  = apply_prior(p_tgt[A],  pi_s, piB)
        acc += cur; pis.append(0.5*(piA + piB))
    return acc / n_rep, np.mean(pis, axis=0)

def _metrics(p, y, labels):
    pred = p.argmax(1)
    out = dict(
        n=int(len(y)),
        acc=float(accuracy_score(y, pred)),
        bal_acc=float(balanced_accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        ece=float(expected_calibration_error(p, y)),
        nll=float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)))),
    )
    if _HEALTHY is not None and (y == _HEALTHY).any():
        m = y == _HEALTHY
        out["healthy_recall"] = float((pred[m] == _HEALTHY).mean())
        if _GLAUCOMA is not None:
            out["healthy->glaucoma"] = float((pred[m] == _GLAUCOMA).mean())
    return out

def adapt_corpus(corpus, protocol, p_val_by_method, y_val_src, tgt_by_method, y_tgt, K):
    """Run every variant of prior adaptation for every method on one corpus/protocol."""
    pi_s   = prior_of(y_val_src, K)
    pi_true = prior_of(y_tgt, K)
    labels = sorted(np.unique(y_tgt).tolist())
    rows = []
    PA_VALY[(corpus, protocol)] = np.asarray(y_val_src)
    PA_TGTY[(corpus, protocol)] = np.asarray(y_tgt)
    for name, p_raw in tgt_by_method.items():
        pv = p_val_by_method[name]
        T, b = bcts_fit(pv, y_val_src)
        pv_c = bcts_apply(pv, T, b)
        pc   = bcts_apply(p_raw, T, b)
        PA_VALRAW[(corpus, protocol, name)] = pv
        PA_VALCAL[(corpus, protocol, name)] = pv_c

        pi_em, ll = sld_em(pc, pi_s)
        assert np.all(np.diff(ll) >= -1e-9), f"EM not monotone for {name}"
        p_em = apply_prior(pc, pi_s, pi_em)

        p_sh, pi_sh = em_splithalf(pc, pi_s)

        pi_bb, w_bb, cond = bbse(pv_c, y_val_src, pc, K)
        p_bb = apply_prior(pc, pi_s, pi_bb)

        # Degeneracy watch: EM can pile all its mass onto one class if the posterior feeding it is
        # not calibrated (see the unit test in Phase 12.0). BBSE is an independent estimator, so
        # wide disagreement between the two is the signal that one of them should not be trusted.
        # Driving a single class to zero is NOT suspicious here - it is the correct answer when the
        # corpus cannot contain that class - so `classes_collapsed` is reported but does not
        # itself raise the flag.
        _collapsed = int(((pi_s > 0.02) & (pi_em < 1e-3)).sum())
        _flag = (pi_em.max() > 0.90) or (tv_distance(pi_em, pi_bb) > 0.35)
        PA_DIAG.append(dict(corpus=corpus, protocol=protocol, method=name,
                            em_max_mass=round(float(pi_em.max()), 4),
                            classes_collapsed=_collapsed,
                            TV_em_source=round(tv_distance(pi_em, pi_s), 4),
                            TV_bbse_source=round(tv_distance(pi_bb, pi_s), 4),
                            TV_em_bbse=round(tv_distance(pi_em, pi_bb), 4),
                            TV_em_truth=round(tv_distance(pi_em, pi_true), 4),
                            TV_source_truth=round(tv_distance(pi_s, pi_true), 4),
                            bbse_cond=round(cond, 1), em_iters=int(len(ll)),
                            suspicious=bool(_flag)))

        for var, p_v, pi_v in [("none", p_raw, None), ("BCTS", pc, None),
                               ("BCTS+EM", p_em, pi_em),
                               ("BCTS+EM (split-half)", p_sh, pi_sh),
                               ("BCTS+BBSE", p_bb, pi_bb)]:
            m = _metrics(p_v, y_tgt, labels)
            m.update(corpus=corpus, protocol=protocol, method=name, variant=var,
                     bcts_T=round(T, 4),
                     prior_TV_to_truth=(round(tv_distance(pi_v, pi_true), 4)
                                        if pi_v is not None else round(tv_distance(pi_s, pi_true), 4)),
                     bbse_cond=(round(cond, 1) if var == "BCTS+BBSE" else np.nan))
            rows.append(m)
            PRIOR_ADAPTED[(corpus, protocol, name, var)] = p_v
            if pi_v is not None:
                PRIOR_ESTIMATES[(corpus, protocol, name, var)] = pi_v
    return pd.DataFrame(rows), pi_s, pi_true

PA_ROWS = []

# ---- negative control: the internal test set, where pi_t is approximately pi_s ----
print("\n" + "#"*90)
print("#  NEGATIVE CONTROL - internal test set (pi_t should be found to be ~ pi_s)")
print("#"*90)
_df, _pis, _pit = adapt_corpus("Internal test", "9-way", PA_VAL, val_true, PA_INT, test_true, C_NUM)
PA_ROWS.append(_df)
_ctl = _df[_df["method"] == "ENSEMBLE - Equal soft vote"].set_index("variant")
print(_ctl[["acc", "bal_acc", "macro_f1", "ece", "prior_TV_to_truth"]].round(4).to_string())
_d_ctl = float(_ctl.loc["BCTS+EM", "acc"] - _ctl.loc["none", "acc"])
print(f"  equal soft vote, internal accuracy change from adaptation: {_d_ctl:+.4f}")
print("  A large change here would mean the estimator is reacting to something other than a "
      "prior shift; a change of a few tenths of a point is the expected, harmless outcome.")

# ---- the external corpora ---------------------------------------------------
for ds, R in (EXT_RESULTS.items() if "EXT_RESULTS" in globals() else []):
    keep, y_glob, y_loc = R["keep"], R["y_glob"], R["y_loc"]
    tgt9 = {f"{t} (solo, TTA)": R["probs"][t] for t in EXT_TAGS}
    tgt9.update({f"ENSEMBLE - {n}": P for n, P in R["comb"].items()})
    common = [m for m in PA_VAL if m in tgt9]

    print("\n" + "#"*90)
    print(f"#  PRIOR ADAPTATION - {ds}   ({len(y_glob)} images, {len(keep)} shared classes)")
    print("#"*90)

    # (a) open-set, 9-way: out-of-scope predictions remain errors
    df_o, pis_o, pit_o = adapt_corpus(ds, "open-set 9-way", PA_VAL, val_true,
                                      {m: tgt9[m] for m in common}, y_glob, C_NUM)
    PA_ROWS.append(df_o)

    # (b) closed-set: mask to the shared classes first, on BOTH sides
    vsel   = np.isin(val_true, keep)
    g2l    = {g: i for i, g in enumerate(keep)}
    y_val_r = np.array([g2l[v] for v in val_true[vsel]])
    pv_r   = {m: restrict(PA_VAL[m][vsel], keep) for m in common}
    tg_r   = {m: restrict(tgt9[m], keep) for m in common}
    df_c, pis_c, pit_c = adapt_corpus(ds, "closed-set", pv_r, y_val_r, tg_r, y_loc, len(keep))
    PA_ROWS.append(df_c)

    # ---- headline for this corpus ------------------------------------------
    ek = "ENSEMBLE - Equal soft vote"
    for proto, dfx in [("open-set 9-way", df_o), ("closed-set", df_c)]:
        t = dfx[dfx["method"] == ek].set_index("variant")
        cols = [c for c in ["acc", "bal_acc", "macro_f1", "ece", "healthy_recall",
                            "healthy->glaucoma", "prior_TV_to_truth"] if c in t.columns]
        print(f"\n  {ds} | {ek} | {proto}")
        print(t[cols].round(4).to_string())

    # ---- estimated vs true prior, 9-way, for the equal soft vote -----------
    pi_em = PRIOR_ESTIMATES.get((ds, "open-set 9-way", ek, "BCTS+EM"))
    if pi_em is not None:
        cmp = pd.DataFrame({"source prior (val)": pis_o, "TRUE target prior": pit_o,
                            "EM estimate": pi_em,
                            "BBSE estimate": PRIOR_ESTIMATES.get(
                                (ds, "open-set 9-way", ek, "BCTS+BBSE"), np.full(C_NUM, np.nan))},
                           index=SHORT).round(4)
        print(f"\n  {ds} - 9-way class prior (labels used ONLY to print the TRUE column):")
        print(cmp.to_string())
        print(f"    TV(source, true) = {tv_distance(pis_o, pit_o):.4f}   "
              f"TV(EM, true) = {tv_distance(pi_em, pit_o):.4f}   "
              f"TV(BBSE, true) = {tv_distance(PRIOR_ESTIMATES.get((ds,'open-set 9-way',ek,'BCTS+BBSE'), pis_o), pit_o):.4f}")
        cmp.to_csv(f"{EXT_TAB}/{R['prefix']}_prior_estimates.csv")

        fig, ax = plt.subplots(figsize=(11, 4.2))
        x, w = np.arange(C_NUM), 0.27
        ax.bar(x - w, pis_o, w, label="source prior (training/val)", color="tab:gray")
        ax.bar(x,     pit_o, w, label="true target prior", color="tab:green")
        ax.bar(x + w, pi_em, w, label="EM estimate (labels never used)", color="tab:orange")
        ax.set_xticks(x); ax.set_xticklabels(SHORT, rotation=25, ha="right")
        ax.set_ylabel("P(class)")
        ax.set_title(f"{ds} - class prior: source vs true target vs unsupervised EM estimate",
                     fontweight="bold")
        ax.legend(fontsize=8); plt.tight_layout()
        fig.savefig(f"{EXT_FIG}/{R['prefix']}_51_prior_estimate.png", dpi=150, bbox_inches="tight")
        plt.show()

PA_TABLE = pd.concat(PA_ROWS, ignore_index=True) if PA_ROWS else pd.DataFrame()
PA_DIAG_TBL = pd.DataFrame(PA_DIAG)

# ---- estimator health, to be read BEFORE the results -----------------------
if len(PA_DIAG_TBL):
    PA_DIAG_TBL.to_csv(f"{EXT_TAB}/prior_adaptation_diagnostics.csv", index=False)
    print("")
    print("="*118)
    print("  PRIOR-ESTIMATOR DIAGNOSTICS (read these before the results)")
    print("="*118)
    print("  em_max_mass        largest single-class mass in the EM estimate (near 1.0 = collapsed)")
    print("  classes_collapsed  classes with source prior > 2% driven below 0.1% by EM. This is")
    print("                     EXPECTED, not a fault, when the corpus cannot contain that class")
    print("                     (RFMiD has no Glaucoma or RetDet here, JSIEC no MacScar or RetDet).")
    print("  TV_em_bbse         disagreement between the two independent estimators")
    print("  TV_em_truth vs TV_source_truth: did the estimate move TOWARDS the true prior?")
    print()
    _key = PA_DIAG_TBL[PA_DIAG_TBL["method"] == "ENSEMBLE - Equal soft vote"]
    print(_key.drop(columns=["method"]).to_string(index=False))
    _bad = PA_DIAG_TBL[PA_DIAG_TBL["suspicious"]]
    if len(_bad):
        print("")
        print(f"  !! {len(_bad)} of {len(PA_DIAG_TBL)} configurations tripped the degeneracy watch")
        print("     (>0.90 of the mass on a single class, or EM and BBSE disagreeing by "
              "TV > 0.35):")
        print(_bad[["corpus", "protocol", "method", "em_max_mass", "classes_collapsed",
                    "TV_em_bbse"]].to_string(index=False))
        print("     For those rows the EM column is not trustworthy: prefer BBSE, or set "
              "PA_EM_DAMPING > 0")
        print("     in Phase 12.0 and say so in the paper.")
    else:
        print("")
        print("  No configuration tripped the degeneracy watch.")
    _better = int((PA_DIAG_TBL["TV_em_truth"] < PA_DIAG_TBL["TV_source_truth"]).sum())
    print("")
    print(f"  EM moved the prior closer to the truth in {_better}/{len(PA_DIAG_TBL)} "
          "configurations.")
    print("  (Labels are used for this check only; the estimator never sees them.)")


if len(PA_TABLE):
    order = ["corpus", "protocol", "method", "variant", "n", "acc", "bal_acc", "macro_f1",
             "ece", "nll", "healthy_recall", "healthy->glaucoma", "prior_TV_to_truth",
             "bcts_T", "bbse_cond"]
    PA_TABLE = PA_TABLE[[c for c in order if c in PA_TABLE.columns]].round(4)
    PA_TABLE.to_csv(f"{EXT_TAB}/prior_adaptation_full.csv", index=False)

    for metric in ["acc", "bal_acc", "macro_f1"]:
        for proto in PA_TABLE["protocol"].unique():
            sub = PA_TABLE[PA_TABLE["protocol"] == proto]
            piv = sub.pivot_table(index=["corpus", "method"], columns="variant",
                                  values=metric).reindex(columns=PA_VARIANTS)
            piv["gain (EM - none)"] = (piv["BCTS+EM"] - piv["none"]).round(4)
            print(f"\n{'='*118}\n  PRIOR ADAPTATION - {metric.upper()} - protocol: {proto}\n{'='*118}")
            print(piv.round(4).to_string())
            piv.round(4).to_csv(f"{EXT_TAB}/prior_adaptation_{metric}_{_slug(proto)}.csv")

    # ---- the single figure that carries the argument ------------------------
    ext_only = PA_TABLE[(PA_TABLE["protocol"] == "open-set 9-way") &
                        (PA_TABLE["corpus"] != "Internal test")]
    if len(ext_only):
        corpora = list(ext_only["corpus"].unique())
        fig, axes = plt.subplots(1, len(corpora), figsize=(8.4*len(corpora), 5), squeeze=False)
        for ax, ds in zip(axes[0], corpora):
            s = ext_only[ext_only["corpus"] == ds]
            meth = list(dict.fromkeys(s["method"]))
            b = [float(s[(s["method"] == m) & (s["variant"] == "none")]["acc"].iloc[0]) for m in meth]
            a = [float(s[(s["method"] == m) & (s["variant"] == "BCTS+EM")]["acc"].iloc[0]) for m in meth]
            xs, w = np.arange(len(meth)), 0.4
            ax.bar(xs - w/2, b, w, label="frozen posterior", color="tab:blue")
            ax.bar(xs + w/2, a, w, label="+ unsupervised prior adaptation", color="tab:orange")
            for x, v0, v1 in zip(xs, b, a):
                ax.text(x + w/2, v1 + 0.008, f"{v1-v0:+.3f}", ha="center", fontsize=7)
            ax.set_xticks(xs)
            ax.set_xticklabels([m.replace("ENSEMBLE - ", "").replace(" (solo, TTA)", "")
                                for m in meth], rotation=35, ha="right", fontsize=8)
            ax.set_ylim(0, 1.0); ax.set_ylabel("open-set accuracy (out-of-scope = error)")
            ax.set_title(f"{ds} - effect of label-shift adaptation", fontweight="bold")
            ax.legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(f"{EXT_FIG}/52_prior_adaptation_openset.png", dpi=150, bbox_inches="tight")
        plt.show()
    print(f"\nFull grid -> {EXT_TAB}/prior_adaptation_full.csv  ({len(PA_TABLE)} rows)")
else:
    print("No corpora available - Phase 12.1 produced nothing.")
