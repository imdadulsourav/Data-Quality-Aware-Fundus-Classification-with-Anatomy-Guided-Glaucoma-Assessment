# %% [markdown]
# **v3/r14_report.py** - Phase 14: every result in one Markdown file.
#
# Extracted verbatim from notebook cell(s) v3[69], v3[70], v3[71], v3[72]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ---
#
# # Phase 14 — machine-readable results dump
#
# Everything the notebook computed, collected into a single self-describing Markdown file at
# `/kaggle/working/RESULTS_ALL.md` (mirrored into the save directory), plus a JSON twin for
# programmatic use.
#
# The file is written so it can be pasted whole into a language model, or handed to a co-author, and
# still be interpretable without the notebook: every table is preceded by a sentence saying what it
# is, which split it was computed on, and what was fitted where. A short **derived summary** at the
# end recomputes the two comparisons that carry the argument — worst-case performance across the two
# external corpora, and the in-domain versus out-of-domain value of fusion — so the reader does not
# have to reconstruct them by eye from the tables above.
#
# Cells that were not run leave their section marked as absent rather than silently missing, so the
# file always reports its own coverage honestly.

# %%
# == Phase 14 - every result in one Markdown file, with its figures ===========
OUT_DIR   = CONFIG["out_dir"]
MD_PATH   = f"{OUT_DIR}/RESULTS_ALL.md"
JSON_PATH = f"{OUT_DIR}/RESULTS_ALL.json"
MD, MISSING = [], []
FIG_TOKEN = "@@FIG@@"          # replaced per output location so image links resolve

def _md_table(df, floatfmt=4):
    if df is None or len(df) == 0:
        return "_(empty)_\n"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(floatfmt)
    try:
        return d.to_markdown() + "\n"
    except Exception:
        head_ = [str(d.index.name or "")] + [" ".join(map(str, c)) if isinstance(c, tuple) else str(c)
                                             for c in d.columns]
        out = ["| " + " | ".join(head_) + " |", "| " + " | ".join(["---"] * len(head_)) + " |"]
        for i, r in d.iterrows():
            out.append("| " + " | ".join([str(i)] + ["" if pd.isna(v) else str(v) for v in r.tolist()]) + " |")
        return "\n".join(out) + "\n"

def h(t, lvl=2): MD.append(f"\n{'#'*lvl} {t}\n")
def p(t):        MD.append(str(t) + "\n")
def code(t, lang=""): MD.append(f"```{lang}\n{t}\n```\n")
def have(name): return name in globals() and globals()[name] is not None

def table(t, df, note=None, floatfmt=4, reset=False):
    if df is None or (hasattr(df, "__len__") and len(df) == 0):
        MISSING.append(t); h(t, 3); p("_Not available in this run._"); return
    h(t, 3)
    if note: p(note)
    d = df.reset_index() if (reset and isinstance(df, pd.DataFrame)) else df
    MD.append(_md_table(d, floatfmt))

def fig(path, caption):
    """Embed a saved figure (path is made relative to wherever the .md is written)."""
    if path and os.path.exists(path):
        MD.append(f"![{caption}]({FIG_TOKEN}{os.path.abspath(path)})\n\n*{caption}*\n")
    else:
        MISSING.append(f"figure: {caption}")

def _ext_fig(name):
    return f"{EXT_FIG}/{name}" if have("EXT_FIG") else None

# ---------------------------------------------------------------- header ----
MD.append("# Fundus disease classification — complete numerical results (v3)\n")
p(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by *Anatomy-Aware Calibrated Ensemble (v3)*"
  + (" — **SMOKE / DRY RUN: tiny models, numbers are meaningless**" if SMOKE else "") + ".")
p("Self-contained: every table states which split it was computed on and what was fitted where. "
  "**Protocol invariant — every temperature, weight, gate, threshold and meta-learner is fitted on "
  "the internal VALIDATION split and frozen before the internal test set or either external corpus "
  "is touched.** Augmentation was applied on the fly to training images only, after duplicate "
  "removal. The only exception to the invariant is Phase 12, where the class prior is estimated "
  "from *unlabelled* target images, and that is stated there.")

if have("ANATOMY_CLAIM"):
    h("Headline verdicts", 2)
    p(f"* **Anatomy pipeline (pre-declared claim rule):** {ANATOMY_CLAIM['verdict']}. "
      f"Mean accuracy gain of the learned gate over the equal vote: "
      f"{ANATOMY_CLAIM['mean_gain_acc']:+.4f} vs a noise floor of {ANATOMY_CLAIM['noise_floor_acc']:.4f} "
      f"({ANATOMY_CLAIM['n_seeds']} seeds; positive in every seed: "
      f"{ANATOMY_CLAIM['gain_positive_every_seed']}).")
    p(f"* **Experts retired on validation:** {RETIRED or 'none'}; the vote uses {ENSEMBLE_TAGS}.")
    if have("PRIMARY"):
        p(f"* **Primary endpoint** (equal vote vs best single expert, external, pooled): gain "
          f"{PRIMARY['gain']:+.4f} {PRIMARY['gain_CI']}, McNemar p = {PRIMARY['p_McNemar']}.")

h("Environment and configuration")
code(f"device        : {DEVICE}\ntorch         : {torch.__version__}\n"
     f"timm          : {timm.__version__ if 'timm' in globals() else 'n/a'}\n"
     f"classes ({C_NUM}): {SHORT}\nglobal experts: {MODEL_TAGS}\nin the vote   : {ENSEMBLE_TAGS}\n"
     f"specialist    : {SPEC_TAG} on {TRI_SHORT}\nseeds         : {SEEDS_AVAILABLE}\n"
     f"best expert on internal validation: {BEST_EXPERT if have('BEST_EXPERT') else 'n/a'}")
code(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in CONFIG.items()},
                indent=2, default=str), "json")
table("Model specifications", pd.DataFrame(
    {t: {k: v for k, v in ALL_SPECS[t].items()
         if k in ("timm_name", "view", "img_size", "batch_size", "epochs", "freeze_epochs",
                  "lr_full", "lr_head", "drop_path")} for t in ALL_SPECS}).T, reset=True)
h("What v3 removed from v2, and why", 3)
p("cRT head retraining (rejected by its own validation gate for 4/5 v2 experts); the per-class "
  "threshold combiner (identical to the equal vote after CV rejection); grid-search, val-F1 and "
  "NLL-weighted votes (within noise of the equal vote, and they enlarge the multiple-testing "
  "family); Swin-S (+0.15 points leave-one-out at ~45 min training). The v2 brightness-localised "
  "disc expert was replaced by the learned segmenter + anatomy specialist + gate below.")

# ------------------------------------------------------- data and split ----
h("1. Data, deduplication and the frozen split")
p("Source corpus: Sharmin et al., *Data in Brief* 57:110979 (2024) — colour fundus photographs "
  "from two hospitals in Faridpur, Bangladesh. The 17 Pterygium images are anterior-segment "
  "photographs and are excluded. The ORIGINAL images are used, not the dataset's pre-augmented "
  "folder, so no augmented copy of an image can sit on both sides of a split.")
if have("pool") and have("indices_dict"):
    table("Split sizes", pd.DataFrame({"split": ["train", "val", "test"],
                                       "n": [len(indices_dict[k]) for k in ["train", "val", "test"]]}
                                      ).set_index("split"),
          f"Deduplicated pool: {len(pool)} images. Split mode `{CONFIG.get('split_mode')}`, seed "
          f"{BASE_SEED}. The split is frozen for the whole study.", reset=True)
    _cls = pd.DataFrame({s: {k: int((pool_labels[indices_dict[k]] == i).sum())
                             for k in ["train", "val", "test"]} for i, s in enumerate(SHORT)}).T
    _cls["total"] = _cls.sum(1)
    table("Class counts per split", _cls, reset=True)
_pth = f"{CONFIG['save_dir']}/dedup_summary.json"
if os.path.exists(_pth):
    h("Deduplication summary", 3); code(json.dumps(json.load(open(_pth)), indent=2, default=str), "json")
for _f, _t in [("conflict_pairs.csv", "Cross-label hash conflicts, most frequent pairs"),
               ("conflict_class_losses.csv", "Images lost per class to conflict removal")]:
    if os.path.exists(f"{TAB_DIR}/{_f}"):
        table(_t, pd.read_csv(f"{TAB_DIR}/{_f}"))
if have("nd_leak"):
    p(f"Near-duplicate audit: {int(nd_leak)} of {len(te_idx)} test images "
      f"({100*nd_leak/len(te_idx):.1f}%) share a near-duplicate cluster with a training image "
      f"(split mode `{CONFIG['split_mode']}`; `group` would make this 0 by construction).")
fig(f"{FIG_DIR}/00_class_distribution_raw.png", "Raw class distribution")
fig(f"{FIG_DIR}/02_near_duplicate_similarity.png", "Near-duplicate threshold check")

# ------------------------------------------------------- anatomy pipeline ----
h("2. Anatomy pipeline — segmenter, measurements, specialist, gate")
if SEG_META.get("available"):
    table("Optic disc / cup segmenter (held-out TEST part of the segmentation corpus)",
          pd.DataFrame([{k: SEG_META[k] for k in ["root", "n_pairs", "n_global", "n_roi",
                                                  "n_test_global", "n_test_roi",
                                                  "test_dice_disc_global", "test_dice_disc_roi",
                                                  "test_dice_cup_roi", "test_vcdr_mae",
                                                  "train_minutes"] if k in SEG_META}]).T.rename(
              columns={0: "value"}),
          "Split 70/15/15 by source image; checkpoint selected on the middle part, reported on "
          "the last. Trained on a different camera than the classification corpus.", reset=True)
else:
    p(f"**No segmenter in this run** ({SEG_META.get('reason', '')}). Every image used the v2 "
      "heuristic, CDR features are missing, and no anatomy claim can be made from this run.")
fig(f"{FIG_DIR}/03a_seg_gt_parsing.png", "Segmentation corpus: decoded ground truth")
fig(f"{FIG_DIR}/03b_seg_test_predictions.png", "Segmenter on held-out test images")
table("Disc localisation and segmentation on OUR corpus, by class", LOC_QC if have("LOC_QC") else None,
      "`learned_localisation` = fraction of images whose disc came from the learned stage-1 model "
      "and passed the area check (the rest used the v2 heuristic).", reset=True)
fig(f"{FIG_DIR}/01_ingest_qc.png", "Fundus crop, disc ROI with disc/cup, vessel map, composite")
table("Median anatomy measurements by class (segmented images)",
      ANAT_BY_CLASS if have("ANAT_BY_CLASS") else None, reset=True)
fig(f"{FIG_DIR}/02a_anatomy_features_by_class.png", "Measured disc anatomy by class")
table("Learned gate — weight on each evidence block", GATE_BLOCKS if have("GATE_BLOCKS") else None,
      "Mean absolute logistic coefficient per input block (inputs are log-probabilities and "
      "standardised features, i.e. roughly comparable scales).", reset=True)
table("Learned gate — weight on each anatomy feature", GATE_FEATS if have("GATE_FEATS") else None,
      reset=True)

# --------------------------------------------- calibration and retirement ----
h("3. Calibration, expert retirement and fusion (Phase 4, validation only)")
table("Per-expert temperature and validation performance",
      pd.DataFrame({"temperature": [temps[t] for t in MODEL_TAGS], "val acc": solo_val_acc,
                    "val macro-F1": solo_val_mf1, "in the vote": [t in ENSEMBLE_TAGS for t in MODEL_TAGS]},
                   index=MODEL_TAGS) if have("temps") else None, reset=True)
p(f"Specialist temperature (validation, triangle images): {SPEC_T:.4f}." if have("SPEC_T") else "")
table("Expert retirement — validation, every seed", PRUNE_TBL if have("PRUNE_TBL") else None,
      "`d_acc` is the change in VALIDATION accuracy of the equal vote when the expert is removed "
      "(positive = better without it). Rule: retire only if positive in every seed and mean "
      "macro-F1 change >= 0; at most "
      f"{CONFIG['prune_max_retire']} retired, at least {CONFIG['prune_min_keep']} kept.", reset=True)
table("Combiners", pd.DataFrame({"note": {n: c["note"] for n, c in COMBINERS.items()}}), reset=True)

# ------------------------------------------------------- internal results ----
h("4. Internal test set (Phases 5–8)")
table("Headline metrics — every solo expert and every combiner", head.round(4) if have("head") else None,
      "`val_acc` is the validation accuracy of the same method (out-of-fold for fitted combiners); "
      "every other column is test.", reset=True)
table("Per-class F1 ladder", ladder if have("ladder") else None, reset=True)
table("Glaucoma / Healthy / Myopia triangle (3-way, internal test)",
      TRIANGLE_TBL if have("TRIANGLE_TBL") else None,
      "Test images whose true class is in the triangle; 9-way methods restricted to the three "
      "columns. This is where the anatomy pipeline is supposed to act.", reset=True)
fig(f"{FIG_DIR}/25_triangle_confusions.png", "Triangle confusion matrices")
table("Significance vs the best single expert", stat_tbl if have("stat_tbl") else None,
      f"Paired bootstrap (B = {CONFIG.get('bootstrap_B')}) and exact McNemar against the expert "
      "with the highest VALIDATION accuracy.", reset=True)
if have("HOLM_TABLES") and "internal test" in HOLM_TABLES:
    table("After Holm–Bonferroni (internal family)",
          HOLM_TABLES["internal test"][["p_McNemar", "p_Holm", "signif (Holm 0.05)"]], reset=True)
if have("oracle_acc"):
    h("Ensemble diversity (diagnostic, test set)", 3)
    code(f"images at least one expert gets wrong : {int(any_wrong.sum())} / {len(test_true)}\n"
         f"images ALL experts get wrong          : {int(all_wrong.sum())}\n"
         f"shared-mistake rate                   : {shared_rate:.4f}\n"
         f"oracle accuracy (any expert correct)  : {oracle_acc:.4f}\n"
         f"realised equal-vote accuracy          : {ens_equal_acc:.4f}")
table("Pairwise disagreement between experts", dis_tbl if have("dis_tbl") else None, reset=True)
table("Leave-one-out on TEST (diagnostic only — retirement was decided on validation)",
      loo_tbl if have("loo_tbl") else None, reset=True)
for _f, _c in [(f"20_{_slug('ENSEMBLE - Equal soft vote')}_confusion.png", "Equal soft vote — confusion"),
               (f"20_{_slug('ENSEMBLE - ' + ANAT_GATED)}_confusion.png", "Anatomy gate — confusion"),
               ("23_per_class_f1_ladder.png", "Per-class F1, experts vs combiners"),
               ("24_bootstrap_intervals.png", "Test accuracy with bootstrap CIs"),
               ("30_diversity.png", "Diversity diagnostics"), ("31_gradcam.png", "Grad-CAM")]:
    fig(f"{FIG_DIR}/{_f}", _c)

# ------------------------------------------------------- external results ----
h("5. External validation (Phase 10 — frozen bundle, nothing refit)")
p("**Closed-set** masks the 9-way posterior to the classes the corpus shares with us; **open-set** "
  "takes the unmasked argmax and counts out-of-scope predictions as errors. External images go "
  "through the same `process_image()` (learned disc localisation, segmenter, composite) as training.")
table("Label-space mapping", MAP_TBL if have("MAP_TBL") else None, reset=True)
for _ds, _R in (EXT_RESULTS.items() if have("EXT_RESULTS") else []):
    h(f"5.{list(EXT_RESULTS).index(_ds)+1} {_ds}", 3)
    p(f"{len(_R['y_loc'])} images, {len(_R['keep'])} shared classes: {_R['names']}. Support: "
      + ", ".join(f"{SHORT[c]}={int((_R['y_glob']==c).sum())}" for c in _R["keep"]) + ".")
    _loc = _R["probs"].get("__loc__")
    if _loc is not None:
        p(f"Learned disc localisation on {_ds}: {100*np.mean(_loc == 'learned'):.1f}% of images.")
    table(f"{_ds} — headline metrics (closed-set)", _R["head"], reset=True)
    table(f"{_ds} — per-class F1 (closed-set)", _R["ladder"], reset=True)
    table(f"{_ds} — open-set vs closed-set", _R["open_tbl"], reset=True)
    table(f"{_ds} — significance vs {BEST_EXPERT}", _R.get("stat"), reset=True)
    if have("HOLM_TABLES") and f"external {_ds}" in HOLM_TABLES:
        table(f"{_ds} — after Holm–Bonferroni",
              HOLM_TABLES[f"external {_ds}"][["p_McNemar", "p_Holm", "signif (Holm 0.05)"]], reset=True)
    _cx = f"{EXT_TAB}/{_R['prefix']}_openset_crosstab.csv"
    if os.path.exists(_cx):
        table(f"{_ds} — unmasked 9-way predictions (equal soft vote)", pd.read_csv(_cx, index_col=0),
              reset=True)
    for _f, _c in [(f"{_R['prefix']}_26_all_methods.png", f"{_ds}: solo vs ensembles"),
                   (f"{_R['prefix']}_24_openset.png", f"{_ds}: open-set predictions"),
                   (f"{_R['prefix']}_47_qualitative.png", f"{_ds}: correct vs confidently wrong"),
                   (f"{_R['prefix']}_51_prior_estimate.png", f"{_ds}: class prior estimate")]:
        fig(_ext_fig(_f), _c)
table("Master table — every method on every external corpus", MASTER if have("MASTER") else None, reset=True)
table("Domain-shift summary (equal soft vote)", shift if have("shift") else None, reset=True)
table("Domain shift, all methods", full if have("full") else None)
for _f, _c in [("40_external_pools.png", "External pools"), ("45_domain_shift_per_class.png",
               "Per-class F1, internal vs external"), ("46_generalisation_gap.png", "Generalisation gap"),
               ("49_master_acc.png", "External accuracy, all methods"),
               ("49_master_macro_f1.png", "External macro-F1, all methods")]:
    fig(_ext_fig(_f), _c)

# --------------------------------------------------------- Phase 11 ---------
h("6. Seed variance, the anatomy claim rule, multiplicity (Phase 11)")
if have("SEED_SUMMARY"):
    p(f"Seeds: {SEEDS_AVAILABLE}. Split, deduplication and specs identical across seeds; "
      "temperatures, meta-stack and gate refit inside each seed.")
    table("Internal test across seeds — mean, sd, min, max", SEED_SUMMARY, reset=True)
    table("Per-seed internal test accuracy", SEED_ACC, reset=True)
    table("Per-seed triangle macro-F1", SEED_TRI, reset=True)
    table("Paired within seed", SEED_PAIRED, reset=True)
else:
    MISSING.append("Phase 11 seed variance")
if have("ANATOMY_CLAIM"):
    h("Anatomy claim rule — verdict", 3)
    code(json.dumps(ANATOMY_CLAIM, indent=2, default=str), "json")
fig(f"{FIG_DIR}/50_seed_variance.png", "Internal test accuracy across seeds")
fig(f"{FIG_DIR}/51_anatomy_claim_rule.png", "Anatomy claim rule, per seed")
for _nm, _d in [("Pre-specified primary endpoint", "PRIMARY"),
                ("Secondary (exploratory): anatomy gate vs equal vote, external pooled", "SECONDARY_ANAT")]:
    if have(_d):
        h(_nm, 3); code(json.dumps(globals()[_d], indent=2, default=str), "json")

# --------------------------------------------------------- Phase 12 ---------
h("7. Label-shift (prior) adaptation (Phase 12)")
p("`p_t(y|x) ∝ p_s(y|x)·π_t(y)/π_s(y)`; BCTS fitted on internal validation only; EM/SLD and BBSE "
  "estimate `π_t` from target images **without labels**. Label shift assumes `p(x|y)` is "
  "unchanged, which camera differences violate, so `π̂_t` absorbs some covariate shift.")
if have("PI_TRAIN"):
    table("Source priors", pd.DataFrame({"train": PI_TRAIN, "validation (= π_s)": PI_VAL,
                                         "internal test": PI_TEST}, index=SHORT), reset=True)
for _ds, _R in (EXT_RESULTS.items() if have("EXT_RESULTS") else []):
    _pf = f"{EXT_TAB}/{_R['prefix']}_prior_estimates.csv"
    if os.path.exists(_pf):
        table(f"{_ds} — class prior: source, true, estimates", pd.read_csv(_pf, index_col=0), reset=True)
if have("PA_TABLE"):
    for _m in ["acc", "bal_acc", "macro_f1"]:
        for _proto in PA_TABLE["protocol"].unique():
            _s = PA_TABLE[PA_TABLE["protocol"] == _proto]
            _pv = _s.pivot_table(index=["corpus", "method"], columns="variant", values=_m).reindex(columns=PA_VARIANTS)
            _pv["gain (EM − none)"] = (_pv["BCTS+EM"] - _pv["none"]).round(4)
            table(f"Prior adaptation — {_m} — `{_proto}`", _pv, reset=True)
    table("Prior-estimator diagnostics", PA_DIAG_TBL if have("PA_DIAG_TBL") else None, reset=True)
    table("Prior adaptation — full grid", PA_TABLE)
else:
    MISSING.append("Phase 12 prior adaptation")
fig(_ext_fig("52_prior_adaptation_openset.png"), "Effect of label-shift adaptation (open-set)")

# --------------------------------------------------------- Phase 13 ---------
h("8. Selective prediction (Phase 13)")
p("E-AURC = AURC minus the optimum at the same error rate (lower is better); thresholds are frozen "
  "on internal validation and never re-tuned.")
if have("SEL_TABLE"):
    _pr = SEL_TABLE[(SEL_TABLE["score"] == "MSP") & (SEL_TABLE["variant"] == "none")]
    for _proto in _pr["protocol"].unique():
        table(f"Selective prediction — MSP — `{_proto}`",
              _pr[_pr["protocol"] == _proto].pivot_table(
                  index="method", columns="corpus",
                  values=["accuracy", "E-AURC x1000", "conf-AUROC", "acc@80%", "cov@acc>=95%"]),
              reset=True)
    table("Selective prediction — full grid", SEL_TABLE)
else:
    MISSING.append("Phase 13 selective prediction")
table("Frozen operating points", SEL_OPERATING if have("SEL_OPERATING") else None)
fig(_ext_fig("53_risk_coverage.png"), "Risk-coverage curves")
fig(_ext_fig("54_frozen_operating_point.png"), "Frozen operating point")

# ------------------------------------------------------ derived summary ----
h("9. Derived summary")
if have("EXT_RESULTS") and len(EXT_RESULTS) >= 1:
    mcols = ["acc", "macro_f1", "balanced_acc", "auc"]
    per = {}
    for _ds, _R in EXT_RESULTS.items():
        h2 = _R["head"].copy(); h2.index = [i.split("| ")[-1] for i in h2.index]
        per[_ds] = h2[mcols + ["ece"]].astype(float)
    common_m = [m for m in per[list(per)[0]].index if all(m in d.index for d in per.values())]
    wc = pd.DataFrame(index=common_m)
    for c in mcols:
        wc[f"worst-case {c}"] = [min(per[d].loc[m, c] for d in per) for m in common_m]
    wc["worst-case ece"] = [max(per[d].loc[m, "ece"] for d in per) for m in common_m]
    table("Worst-case performance across the external corpora", wc,
          "Minimum across corpora for accuracy/F1/AUC, maximum for ECE.", reset=True)

# ------------------------------------------------------- figure gallery ----
h("10. Figure gallery (every figure this run saved)")
_listed = {l.split(FIG_TOKEN)[1].split(")")[0] for l in MD if FIG_TOKEN in l}
for _d in [FIG_DIR] + ([EXT_FIG] if have("EXT_FIG") else []):
    for _f in sorted(glob.glob(f"{_d}/*.png")):
        if os.path.abspath(_f) not in _listed:
            fig(_f, Path(_f).stem.replace("_", " "))

h("11. Coverage of this file")
p(f"Sections written: {len(MD)} blocks. " + (f"**Absent ({len(MISSING)}):** " + "; ".join(MISSING)
                                            if MISSING else "All sections present."))

# ------------------------------------------------------------ write out ----
def _write_md(dst):
    base = os.path.dirname(os.path.abspath(dst))
    txt = "\n".join(MD)
    import re as _re
    txt = _re.sub(_re.escape(FIG_TOKEN) + r"([^)]+)",
                  lambda m: os.path.relpath(m.group(1), base).replace(os.sep, "/"), txt)
    open(dst, "w", encoding="utf-8").write(txt)

_write_md(MD_PATH)
_write_md(f"{CONFIG['save_dir']}/RESULTS_ALL.md")

def _jsonable(o):
    if isinstance(o, pd.DataFrame): return json.loads(o.reset_index().to_json(orient="records"))
    if isinstance(o, pd.Series):    return json.loads(o.to_json())
    if isinstance(o, np.ndarray):   return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
_dump = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": SMOKE, "classes": SHORT,
         "experts": MODEL_TAGS, "ensemble": ENSEMBLE_TAGS, "retired": RETIRED,
         "config": {k: _jsonable(v) for k, v in CONFIG.items()}, "segmenter": SEG_META}
for _k, _v in [("internal_headline", "head"), ("internal_significance", "stat_tbl"),
               ("triangle", "TRIANGLE_TBL"), ("expert_retirement", "PRUNE_TBL"),
               ("gate_blocks", "GATE_BLOCKS"), ("anatomy_qc", "LOC_QC"),
               ("seed_summary", "SEED_SUMMARY"), ("seed_paired", "SEED_PAIRED"),
               ("anatomy_claim", "ANATOMY_CLAIM"), ("primary_endpoint", "PRIMARY"),
               ("secondary_anatomy_external", "SECONDARY_ANAT"), ("prior_adaptation", "PA_TABLE"),
               ("selective_prediction", "SEL_TABLE"), ("selective_operating_points", "SEL_OPERATING"),
               ("external_master", "MASTER"), ("domain_shift", "shift")]:
    if have(_v):
        _dump[_k] = _jsonable(globals()[_v])
json.dump(_dump, open(JSON_PATH, "w"), indent=1, default=str)

# one archive with the results file, every figure and every table (weights excluded)
_zip_root = f"{OUT_DIR}/results_v3_package"
if os.path.isdir(_zip_root):
    shutil.rmtree(_zip_root)
os.makedirs(_zip_root)
shutil.copytree(FIG_DIR, f"{_zip_root}/figures"); shutil.copytree(TAB_DIR, f"{_zip_root}/tables")
if have("EXT_FIG") and os.path.isdir(EXT_FIG):
    shutil.copytree(EXT_FIG, f"{_zip_root}/external/figures")
    shutil.copytree(EXT_TAB, f"{_zip_root}/external/tables")
_write_md(f"{_zip_root}/RESULTS_ALL.md")
txt = open(f"{_zip_root}/RESULTS_ALL.md", encoding="utf-8").read()
for src, dst in [(os.path.relpath(FIG_DIR, _zip_root), "figures"),
                 ((os.path.relpath(EXT_FIG, _zip_root) if have("EXT_FIG") else None), "external/figures")]:
    if src:
        txt = txt.replace(src.replace(os.sep, "/") + "/", dst + "/")
open(f"{_zip_root}/RESULTS_ALL.md", "w", encoding="utf-8").write(txt)
shutil.copyfile(JSON_PATH, f"{_zip_root}/RESULTS_ALL.json")
ZIP_PATH = shutil.make_archive(f"{OUT_DIR}/results_v3", "zip", _zip_root)

print(f"Markdown -> {MD_PATH}  ({os.path.getsize(MD_PATH)/1024:.1f} KB; figures embedded by relative link)")
print(f"JSON     -> {JSON_PATH}")
print(f"Package  -> {ZIP_PATH}  (RESULTS_ALL.md + figures/ + tables/, weights excluded)")
print(("Sections not available in this run: " + "; ".join(MISSING)) if MISSING else "Every section populated.")


# %% [markdown]
# ## How to report the external results
#
# **The headline external number is the equal soft vote, closed-set, per corpus.** Report it with its
# bootstrap interval and the per-class F1 table, alongside the internal test number *re-scored on the
# same class subset* (`external/tables/domain_shift_summary.csv`). Putting a 9-class internal number
# next to a 7-class external number inflates the apparent drop, and a reviewer will catch it.
#
# **Report the open-set number in the same table.** It is the pessimistic bound, and quoting only the
# closed-set figure invites the objection that the label space was narrowed until the model looked
# good. The out-of-scope rate is itself a finding: it says how often the frozen model reaches for a
# class the external corpus cannot contain.
#
# **State the mapping and the exclusions in the paper, not in a footnote.** ODC->Glaucoma and
# RT->Retinal Detachment were available on RFMiD and were deliberately not used; saying so, with the
# reason, is worth more than the two extra classes would have been. `external/tables/label_mapping.csv`
# is that table. Note also that the two corpora cover *different* 7-class subsets - Glaucoma is
# evaluable on JSIEC only, Macular Scar on RFMiD only - so the two external results are complementary,
# not replicates.
#
# **Expect a drop, and name the mechanism.** Three are in play and they should be separated:
# (i) *acquisition shift* - different cameras, fields of view, illumination and JPEG pipelines;
# (ii) *label-protocol shift* - RFMiD's `MYA` and our `Myopia` are the same word applied by different
# graders to different severity bands, and JSIEC's `Possible glaucoma` is explicitly hedged;
# (iii) *prevalence shift* - the external class priors are nothing like ours, which moves every
# threshold-sensitive metric even when the decision boundary has not changed. Balanced accuracy and
# macro-F1 are the prior-robust quantities; quote those when comparing corpora.
#
# **Known limitations of this phase.**
#
# * The strict single-label filter discards every RFMiD image with co-occurring pathology. That is the
#   right choice for a single-label head, but it makes the RFMiD pool *easier* than RFMiD as a whole -
#   the retained images are the clean, unambiguous ones. Report the retention count from
#   `rfmid_retention.csv` next to the accuracy.
# * Some mapped classes land with very few images (`min_class_n` flags them). A per-class F1 computed
#   on eight images is a number, not an estimate; quote the bootstrap interval, not the point value.
# * JSIEC's `Possible glaucoma` is a hedged label by construction. A miss there is not necessarily a
#   model error, and the Glaucoma row deserves that caveat wherever it appears.
# * Merging DR1/DR2/DR3 into one DR class matches our ungraded DR folder but means mild NPDR (DR1) is
#   scored against a model that never saw a severity grading. Expect DR recall to be dragged down by
#   DR1 specifically; the per-image CSV lets you split it out if a reviewer asks.
# * No test-time adaptation, no re-calibration, no threshold re-tuning was performed on either corpus,
#   deliberately. If you later fit a temperature on a labelled slice of an external corpus, that stops
#   being a generalisation measurement and becomes a transfer result - report it as a separate row,
#   never as an improvement to this one.

# %% [markdown]
# ## What to write up, and what not to claim
#
# **Headline.** Internal test accuracy and macro-F1 of the equal soft vote, with the bootstrap
# interval, the McNemar result against the best single expert *chosen on validation*, and the
# across-seed mean ± sd from Phase 11. Equal voting has zero fitted parameters, so it cannot
# overfit 655 validation images.
#
# **The anatomy pipeline — say exactly what the claim rule says.**
# * If the verdict is **SUPPORTED**: report the gain with its per-seed values, the noise floor, the
#   fixed-50/50 ablation (does the *learned* weighting matter?) and the triangle-subset table.
# * If it is **NOT SUPPORTED**: do not describe the specialist or the gate as improving accuracy.
#   The segmenter's held-out Dice, the share of images whose disc was found by the learned model,
#   the CDR distributions by class and the gate's evidence weights are still reportable — as
#   measurement and interpretability, which is what they are.
# * The segmenter was trained on a different camera and corpus. Report its Dice **on its own
#   held-out test part**, and the localisation QC pass rate **on this corpus**, separately; do not
#   present the first as if it were measured on Bangladeshi Topcon images.
# * The vessel map is a classical morphological filter, not a learned vessel segmentation. Call it
#   a vessel-enhancement map.
#
# **Do not nominate the best-on-test combiner.** Several land within a point of each other. Picking
# the top one on test *is* selecting on test.
#
# **The dataset-integrity result stands on its own.** Byte-identical images filed under two
# mutually exclusive diagnoses are a fact about the corpus, concentrated in the Glaucoma / Healthy /
# Myopia triangle. State the count, the affected classes and the resulting pool size, and that the
# ORIGINAL images were used (not the pre-augmented folder) with augmentation applied on the fly to
# training images only, after removal.
#
# **Be explicit about comparability.** Because conflicting images are removed, the test set is not
# the one other papers report on; part of any margin over prior work is a cleaner test set.
#
# **Known limitations of this run.**
# * One split. Seeds capture training variance only, not split variance; the bootstrap captures
#   test-sampling variance only.
# * Near-duplicate leakage is measured but, in `split_mode='paper'`, not removed. Re-run with
#   `split_mode='group'` and report both.
# * Validation does several jobs: early stopping, temperature scaling, expert retirement, the gate
#   and the meta-stack. The gate and the meta-stack are scored out-of-fold to blunt this; the
#   retirement rule is not.
# * Conflicting groups are discarded rather than adjudicated; an ophthalmologist re-reading a sample
#   would show how many are genuine co-morbidity (Glaucoma + Myopia) rather than labelling error.
# * The disc/cup segmenter's errors propagate silently into the CDR features of images that pass
#   the area check; the QC panel and the per-class CDR plots are the check on that.
#
