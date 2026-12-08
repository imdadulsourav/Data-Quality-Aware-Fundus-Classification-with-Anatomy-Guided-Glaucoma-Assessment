# %% [markdown]
# **headline_C/c16_prereg_readonly.py** - The pre-registered protocol, read only (hash checked, never changed).
#
# Extracted verbatim from notebook cell(s) C[59], C[60]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 17 — headline model: de-duplicated re-analysis, PAPILA, operating points, limitation
#
# **17.0** load the pre-registered protocol (read only) → **17.1** corpora: labels as in B, PAPILA fixed,
# folder inventory, the B image set, near-duplicate removal, **audit** → **17.2** inference and every analysis
# → **17.3** figures and `HEADLINE_RESULTS.md`.
#

# %%
# == Phase 16.0 - the pre-registered protocol. Fixed BEFORE any confirmatory image is read ==
# Nothing below this cell may change what is tested, how, or what counts as success. The
# protocol is hashed; the hash must equal the one in PREREGISTRATION_confirmatory.md, which you
# timestamp (commit / OSF / e-mail) before the first run. Paths are NOT part of the protocol, so
# pointing the notebook at your copies of the datasets does not change the hash.
PREREG = {
    "title": "Confirmatory external test of the v3 anatomy mix: Glaucoma vs Normal",
    "protocol_version": 1,
    "hypothesis": ("On colour fundus photographs from centres and cameras never used for training, "
                   "calibration, segmenter training or model selection, the v3 'Equal vote + anatomy "
                   "mix (fixed 50/50)' separates Glaucoma from Normal with higher balanced accuracy "
                   "than the v3 'Equal soft vote'."),
    "models": ("the frozen v3 inference bundle (base seed 42): experts, temperatures, anatomy "
               "specialist, segmenter and preprocessing exactly as saved; nothing is refit, tuned or "
               "selected on any confirmatory image"),
    "contender": "ENSEMBLE - Equal vote + anatomy mix (fixed 50/50)",
    "baseline": "ENSEMBLE - Equal soft vote",
    "label_space": "binary; Glaucoma = our class Glaucoma, Normal = our class Healthy",
    "decision_rule": ("predict Glaucoma iff P(Glaucoma) > P(Healthy) in the method's 9-way posterior "
                      "(closed-set over the two shared classes; no threshold is chosen)"),
    "primary_corpus": "REFUGE",
    "primary_corpus_definition": ("every REFUGE (2018 challenge) image with a released glaucoma "
                                  "label - training, validation and test parts; expected 1200 "
                                  "images, 120 glaucoma; exact duplicates (file MD5) counted once"),
    "secondary_corpora": ["G1020", "ORIGA", "PAPILA"],
    "secondary_definitions": {"G1020": "binaryLabels (1 = glaucoma)",
                              "ORIGA": "Glaucoma column (1 = glaucoma)",
                              "PAPILA": "Diagnosis 0 = normal, 1 = glaucoma; 2 (suspect) excluded"},
    "excluded_corpora": {"ACRIMA": "disc-centred crops, not full fundus photographs",
                         "Drishti-GS": "used to train the v3 disc/cup segmenter",
                         "RFMiD, JSIEC": "already seen in v3 (exploratory external sets)"},
    "image_exclusions": ("unreadable files; images whose file MD5 matches an image of our training "
                         "corpus or the segmenter corpus; images without a released label"),
    "primary_metric": "balanced accuracy = (sensitivity + specificity) / 2",
    "primary_test": ("paired bootstrap of the difference in balanced accuracy (contender - baseline), "
                     "resampling images within each class, B = 10000, numpy seed 2026, percentile "
                     "95% interval"),
    "success_criterion": ("CONFIRMED if and only if the lower end of that 95% interval is > 0 on the "
                          "primary corpus; otherwise NOT CONFIRMED. If the primary corpus cannot be "
                          "loaded the verdict is NOT EVALUABLE and nothing else is promoted to "
                          "primary. No secondary result can change the verdict."),
    "secondary_endpoints": [
        "S1 ROC-AUC of P(G)/(P(G)+P(H)), contender vs baseline, bootstrap interval of the difference",
        "S2 sensitivity and specificity separately",
        "S3 learned anatomy gate vs equal vote (balanced accuracy)",
        "S4 specialist alone (its Glaucoma vs Healthy posterior) vs equal vote",
        "S5 open-set: 9-way argmax correct (Glaucoma for glaucoma, Healthy for normal); share of "
        "normal images predicted Glaucoma",
        "S6 the primary contrast for each of the other two training seeds (temperatures fitted on "
        "internal validation): sign in every seed",
        "S7 the primary analysis on each secondary corpus, Holm-adjusted across secondary corpora",
        "S8 (exploratory) fixed 50/50 mix with each ablation specialist variant, if trained",
        "S9 the primary contrast by REFUGE part (train / validation / test camera)",
    ],
    "multiplicity": "one primary test, no adjustment; secondaries descriptive, Holm where stated",
    "data_handling_allowed_after_lock": ("fixing paths or the label parser so the released labels are "
                                         "read correctly, BEFORE any prediction is computed; the "
                                         "label audit printed by Phase 16.1 is the check"),
}
PREREG_SHA256_DECLARED = "96c235010e5fbb58df52a5f61c77bce32b0f00f90a315f9831c153c2e32a2bf5"     # the hash recorded in PREREGISTRATION_confirmatory.md

def prereg_hash(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=True).encode()).hexdigest()

PREREG_SHA256 = prereg_hash(PREREG)
HL_OUT = f"{CONFIG['out_dir']}/headline_v3"
CONF_OUT, CONF_FIG, CONF_TAB = HL_OUT, f"{HL_OUT}/figures", f"{HL_OUT}/tables"   # names the data cell uses
for d in [CONF_OUT, CONF_FIG, CONF_TAB]:
    os.makedirs(d, exist_ok=True)
print("Protocol SHA-256:", PREREG_SHA256)
if PREREG_SHA256 != PREREG_SHA256_DECLARED:
    raise RuntimeError("The protocol in this cell differs from the pre-registered one (hash mismatch). It is "
                       "only read here, never changed - restore the original cell.")
print("Pre-registered protocol loaded unchanged. This notebook adds post-hoc analyses only; the "
      "confirmatory verdict is notebook B's.")
