# %% [markdown]
# **common/s18_external_data.py** - Phase 10.0-10.3: external corpora RFMiD and JSIEC, label mapping (Table 4), frozen inference.
#
# Extracted verbatim from notebook cell(s) v3[49], v3[50], v3[51], v3[52], v3[53]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ---
#
# # Phase 10 - External validation on two unseen corpora
#
# Everything up to here was measured on one corpus and one frozen split. This phase asks the only
# question a reviewer really cares about: **does the frozen ensemble survive on images it has never
# seen, acquired on different cameras, in different clinics, under different labelling protocols?**
#
# Two public corpora are used, and **nothing is refit on either of them**. The weights, the
# temperatures, the combiner weights, the per-class bias and the class ordering all come out of
# `inference_bundle/` exactly as Phase 9 wrote them. Any drop is therefore a *domain-shift
# measurement*, not a tuning artefact.
#
# | Corpus | Source | Images | Camera / protocol |
# |---|---|---|---|
# | **RFMiD v1** | Pachade *et al.*, *Data* 6(2):14, 2021 | 3,200 (train+val+test pooled) | three cameras (TOPCON 3D OCT-2000, Kowa VX-10a, TOPCON TRC-NW300), 45 multi-label conditions |
# | **JSIEC-1000** | `linchundan/fundusimage1000` (Joint Shantou International Eye Centre) | 1,000 | single centre, 39 single-label categories |
#
# ## Label-space alignment
#
# Our model has a **9-class** head. Neither external corpus covers all nine, and both contain
# conditions our label space has no word for. We therefore evaluate under a **restricted (closed-set)
# protocol**: an external image is scored only against the classes that corpus actually shares with
# us, by masking the 9-way posterior to those columns and renormalising. This is the standard way to
# report cross-dataset transfer onto a partially overlapping label space, and it is stated explicitly
# rather than hidden inside an argmax.
#
# An **open-set** number is reported alongside it: the unmasked 9-way argmax, where any prediction
# that falls outside the shared label space is counted as an **error**. That is the pessimistic bound,
# and the difference between the two numbers tells you how much of the model's mass is leaking into
# classes the external corpus cannot contain.
#
# ### RFMiD - the 7 exact matches only
#
# Only labels whose clinical definition matches ours **exactly** are used: `DR`, `MS`, `ODE`, `CSR`,
# `RP`, `MYA`, and Healthy via `Disease_Risk == 0`. Two tempting mappings are deliberately
# **excluded**:
#
# * **ODC (optic disc cupping) -> Glaucoma.** The RFMiD paper itself notes that pathological ODC is
#   generally referred to as glaucoma but that several non-glaucomatous diseases also produce ODC.
#   ODC is a sign, not a diagnosis; scoring our Glaucoma head against it would be measuring agreement
#   with a proxy and reporting it as a diagnosis.
# * **RT (retinal traction) -> Retinal Detachment.** RT covers tractional detachment only, not
#   rhegmatogenous or exudative. A partial-coverage label produces a recall figure that cannot be
#   interpreted.
#
# RFMiD is multi-label, so a **strict purity filter** is applied: an image is kept only if it is
# disease-free (-> Healthy) or exactly **one** of the 45 disease columns is positive and that column
# is one of the six mapped diseases. An image carrying two pathologies is dropped, because a
# single-label head can be marked wrong on it for a reason that is not the model's fault.
#
# ### JSIEC - the 7 classes with a usable match
#
# JSIEC has an explicit `Possible glaucoma` category, so **Glaucoma is evaluable here** - which makes
# the two external corpora complementary rather than redundant. `DR1/DR2/DR3` are merged into one DR
# class to match our ungraded DR folder, and only `0.0.Normal` counts as Healthy (`0.1 Tessellated
# fundus` and `0.2 Large optic cup` are their own categories, and folding the latter into Healthy
# would corrupt exactly the Glaucoma/Healthy boundary we are trying to measure). JSIEC has no
# macular-scar category - `6.Maculopathy` is a general umbrella and is **not** mapped - so Macular
# Scar is dropped there.
#
# The two external label sets are therefore different 7-class subsets. Each is compared against the
# internal test set **re-scored on that same subset**, so the domain-shift number is like-for-like.
#
# ## What this phase reports
#
# For **each** external corpus, every one of the frozen experts is scored on its own *and* every
# frozen combiner is scored, under the same report block the internal test set gets: classification
# report, confusion matrices, per-class F1, ROC/PR curves, reliability diagram, closed-set and
# open-set accuracy. Phase 10.10 then collapses all of it into one master table - rows are methods
# (solo experts first, then ensembles), column blocks are corpora - so the solo-vs-ensemble question
# is answered on RFMiD and JSIEC side by side.
#
# Phase 10 reads `inference_bundle/bundle.json` and the `*_best.pt` checkpoints and nothing else from
# the earlier phases, so it runs correctly on a fresh kernel with the bundle attached. Backbones are
# instantiated with `pretrained=False` (the checkpoint supplies every weight), which is what lets it
# run with Kaggle's internet switched off.
#

# %%
# == Phase 10.0 - external configuration, corpus discovery, label mapping =====
# Rewritten so this phase is driven ENTIRELY by the frozen bundle on disk (bundle.json plus the
# *_best.pt checkpoints). It no longer depends on any in-memory object from Phases 3-5, so it
# survives a kernel restart, and it never half-runs: each stage below either produces a fully
# populated table or prints exactly why it could not.

EXT_DIR   = f"{CONFIG['save_dir']}/external"
EXT_FIG   = f"{EXT_DIR}/figures"
EXT_TAB   = f"{EXT_DIR}/tables"
EXT_CACHE = f"{CONFIG['cache_dir']}/external_cache"
for d in [EXT_DIR, EXT_FIG, EXT_TAB, EXT_CACHE]:
    os.makedirs(d, exist_ok=True)

EXT_CONFIG = {
    # candidate roots, tried in order; if none matches, /kaggle/input is searched by sentinel
    "rfmid_roots": [r for r in [os.environ.get("FUNDUS_RFMID_ROOT")] if r] + [
        "/kaggle/input/datasets/saadrafi81/rfmid-retinal-colour-fundus/A. RFMiD_All_Classes_Dataset",
        "/kaggle/input/rfmid-retinal-colour-fundus/A. RFMiD_All_Classes_Dataset",
        "/kaggle/input/retinal-fundus-multi-disease-image-dataset",
    ],
    "jsiec_roots": [r for r in [os.environ.get("FUNDUS_JSIEC_ROOT")] if r] + [
        "/kaggle/input/datasets/linchundan/fundusimage1000/1000images",
        "/kaggle/input/datasets/linchundan/fundusimage1000",
        "/kaggle/input/fundusimage1000/1000images",
        "/kaggle/input/fundusimage1000",
    ],

    "rfmid_splits" : ["train", "val", "test"],   # all three are external to us
    "rfmid_strict" : True,     # keep an image only if EXACTLY one of the 45 disease columns is on
    "jsiec_dr_grades": ["0.3.DR1", "1.0.DR2", "1.1.DR3"],   # merged into one DR class
    "jsiec_healthy"  : ["0.0.Normal"],                      # 0.1 / 0.2 are their own categories

    "batch_size"  : 16,
    "bootstrap_B" : 10000,
    "min_class_n" : 5,         # a mapped class thinner than this is reported but flagged
}

SHORT2IDX = {s: i for i, s in enumerate(SHORT)}
EXT_SEED  = int(CONFIG.get("seed", 42))

# ---- the frozen bundle is the single source of truth for this whole phase ----
BUNDLE_JSON = f"{BUNDLE_DIR}/bundle.json"
if not os.path.exists(BUNDLE_JSON):
    raise FileNotFoundError(
        f"{BUNDLE_JSON} not found. Phase 10 evaluates the FROZEN bundle: run Phase 9 first, or "
        "attach the exported inference_bundle folder and point BUNDLE_DIR at it.")

EXT_BUNDLE = json.load(open(BUNDLE_JSON))
EXT_PP     = EXT_BUNDLE["preprocessing"]
EXT_TAGS   = list(EXT_BUNDLE["experts"].keys())     # expert order == the Phase 4 stacking order
EXT_C      = len(EXT_BUNDLE["classes"])

EXT_MISSING_CKPT = [t for t, m in EXT_BUNDLE["experts"].items()
                    if not os.path.exists(f"{BUNDLE_DIR}/{m['weights_file']}")]

# best single expert, chosen on INTERNAL validation - never on external data
if "BEST_EXPERT" not in globals() or BEST_EXPERT not in EXT_TAGS:
    BEST_EXPERT = max(EXT_TAGS, key=lambda t: EXT_BUNDLE["experts"][t].get("val_acc", 0.0))

print(f"Frozen bundle : {BUNDLE_DIR}")
print(f"  classes     : {EXT_C} -> {EXT_BUNDLE['class_short']}")
print(f"  experts     : {EXT_TAGS}")
print(f"  preprocess  : {EXT_PP.get('preprocess_mode', 'none')} | "
      f"cache {EXT_PP['cache_size']}px, disc {EXT_PP['disc_cache_size']}px "
      f"@ frac {EXT_PP['disc_roi_frac']}")
print(f"  TTA         : scales {EXT_PP.get('tta_scales', [1.0])}, "
      f"hflip {EXT_PP.get('tta_hflip', True)}")
print(f"  best expert on internal val: {BEST_EXPERT}")
if EXT_MISSING_CKPT:
    print(f"  !! checkpoints MISSING for {EXT_MISSING_CKPT} - external inference cannot run "
          "until those .pt files sit next to bundle.json.")

# ---- root discovery ---------------------------------------------------------
def _dir_names(p):
    try:
        return {d.name for d in Path(p).iterdir() if d.is_dir()}
    except Exception:
        return set()

def _has_sentinels(p, sentinels):
    names = _dir_names(p)
    return bool(names) and all(any(s.lower() in n.lower() for n in names) for s in sentinels)

def _resolve_ext_root(candidates, sentinels, what, max_depth=4):
    """First candidate satisfying `sentinels`, else a bounded breadth-first hunt in /kaggle/input.

    The old version demanded one hard-coded path and then globbed every directory on the disk;
    when the attached dataset nested the class folders one level deeper it silently returned
    None, the pool came back empty, and the first `df["label"]` blew up with KeyError.
    """
    for c in candidates:
        if _has_sentinels(c, sentinels):
            print(f"  {what} root: {c}")
            return Path(c)
        if Path(c).is_dir():                       # class folders may sit one level below
            for sub in sorted(p for p in Path(c).iterdir() if p.is_dir()):
                if _has_sentinels(sub, sentinels):
                    print(f"  {what} root (one level below the candidate): {sub}")
                    return sub
    base = Path("/kaggle/input")
    if base.is_dir():
        queue = [(base, 0)]
        while queue:
            cur, d = queue.pop(0)
            if _has_sentinels(cur, sentinels):
                print(f"  auto-discovered {what} root: {cur}")
                return cur
            if d < max_depth:
                try:
                    queue.extend((s, d + 1) for s in sorted(cur.iterdir()) if s.is_dir())
                except Exception:
                    pass
    print(f"  {what} root NOT FOUND (no directory whose sub-folders match {sentinels}).")
    return None

# -- RFMiD: the 6 EXACT disease matches plus Healthy. The rest is dropped, with the reason. --
RFMID_TO_SHORT = {          # RFMiD column  ->  our class
    "DR" : "DR",            # diabetic retinopathy        - exact
    "MS" : "MacScar",       # macular scar                - exact
    "ODE": "DiscEdema",     # optic disc oedema           - exact
    "CSR": "CSC",           # central serous retinopathy  - exact (CSR == CSCR)
    "RP" : "RP",            # retinitis pigmentosa        - exact
    "MYA": "Myopia",        # myopia                      - exact
}                           # Healthy comes from Disease_Risk == 0

RFMID_EXCLUDED = [
    ("Glaucoma", "ODC (optic disc cupping)",
     "sign, not a diagnosis; RFMiD notes non-glaucomatous causes of ODC - PROXY, excluded"),
    ("Retinal Detachment", "RT (retinal traction)",
     "tractional RD only, not rhegmatogenous or exudative - PARTIAL, excluded"),
]

# -- JSIEC: the categories with a usable match --------------------------------
JSIEC_TO_SHORT = {
    "0.0.Normal"                    : "Healthy",
    "0.3.DR1"                       : "DR",
    "1.0.DR2"                       : "DR",
    "1.1.DR3"                       : "DR",
    "10.0.Possible glaucoma"        : "Glaucoma",
    "12.Disc swelling and elevation": "DiscEdema",
    "5.0.CSCR"                      : "CSC",
    "15.0.Retinitis pigmentosa"     : "RP",
    "9.Pathological myopia"         : "Myopia",
}
JSIEC_EXCLUDED = [
    ("Macular Scar", "6.Maculopathy",
     "general umbrella category, not a macular-scar diagnosis - NO MATCH, excluded"),
    ("Retinal Detachment", "4.Rhegmatogenous RD",
     "rhegmatogenous subtype only - PARTIAL, excluded"),
]

map_rows = []
for col, sh in RFMID_TO_SHORT.items():
    map_rows.append(dict(corpus="RFMiD", their_label=col, our_class=sh, quality="exact", used=True))
map_rows.append(dict(corpus="RFMiD", their_label="Disease_Risk == 0", our_class="Healthy",
                     quality="exact", used=True))
for ours, theirs, why in RFMID_EXCLUDED:
    map_rows.append(dict(corpus="RFMiD", their_label=theirs, our_class=ours, quality=why, used=False))
for folder, sh in JSIEC_TO_SHORT.items():
    map_rows.append(dict(corpus="JSIEC", their_label=folder, our_class=sh,
                         quality="exact / merged into DR" if sh == "DR" else "exact", used=True))
for ours, theirs, why in JSIEC_EXCLUDED:
    map_rows.append(dict(corpus="JSIEC", their_label=theirs, our_class=ours, quality=why, used=False))
MAP_TBL = pd.DataFrame(map_rows)
MAP_TBL.to_csv(f"{EXT_TAB}/label_mapping.csv", index=False)
print("\nLabel mapping (this table belongs in the paper's supplementary material):")
print(MAP_TBL.to_string(index=False))

print("\nResolving corpus roots ...")
RFMID_ROOT = _resolve_ext_root(EXT_CONFIG["rfmid_roots"],
                               ["Original Images", "Groundtruth"], "RFMiD")
JSIEC_ROOT = _resolve_ext_root(EXT_CONFIG["jsiec_roots"],
                               ["0.0.Normal", "5.0.CSCR"], "JSIEC")
print(f"\nRFMiD root: {RFMID_ROOT}")
print(f"JSIEC root: {JSIEC_ROOT}")

# %%
# == Phase 10.1 - build the RFMiD external pool (strict single-label purity) ==
EXT_POOL_COLS = ["path", "label", "split", "image_id", "src_folder"]

def _empty_pool():
    """An empty frame that still has the columns the rest of Phase 10 indexes into.

    `pd.DataFrame([])` has no columns at all, so every downstream `df["label"]` raised
    KeyError instead of the intended "pool is empty - skipped" message.
    """
    return pd.DataFrame({c: pd.Series(dtype="object" if c != "label" else "int64")
                         for c in EXT_POOL_COLS})

def build_rfmid_frame(root, splits, strict=True):
    """One row per usable image: path, our class index, source split.

    Strict purity rule - an image is kept only if
      * Disease_Risk == 0 and no disease column is set                    -> Healthy, or
      * EXACTLY ONE of the 45 disease columns is set and that column is one of the six
        exactly-mapped diseases                                           -> that disease.
    Anything else (co-occurring pathology, or a single label we do not model) is dropped.
    """
    root = Path(root)
    img_root = root / "1. Original Images"
    gt_root  = root / "2. Groundtruths"
    if not img_root.is_dir():
        c = [p for p in root.rglob("*") if p.is_dir() and "original images" in p.name.lower()]
        img_root = c[0] if c else root
    if not gt_root.is_dir():
        c = [p for p in root.rglob("*") if p.is_dir() and "groundtruth" in p.name.lower()]
        gt_root = c[0] if c else root

    want = {"train": "Training", "val": "Validation", "test": "Testing"}
    rows, stats = [], []
    for sp in splits:
        kw = want[sp]
        csvs = [p for p in gt_root.rglob("*.csv") if kw.lower() in p.name.lower()]
        dirs = [p for p in img_root.rglob("*") if p.is_dir() and kw.lower() in p.name.lower()]
        if not csvs or not dirs:
            print(f"  [{sp}] labels or image folder not found - skipped.")
            continue
        df, idir = pd.read_csv(csvs[0]), dirs[0]
        id_col   = "ID" if "ID" in df.columns else df.columns[0]
        dis_cols = [c for c in df.columns if c not in (id_col, "Disease_Risk")]
        tgt_cols = [c for c in RFMID_TO_SHORT if c in dis_cols]
        missing  = [c for c in RFMID_TO_SHORT if c not in dis_cols]
        if missing:
            print(f"  [{sp}] WARNING: mapped columns absent from the CSV: {missing}")

        npos = df[dis_cols].fillna(0).astype(int).sum(1).to_numpy()
        risk = (df["Disease_Risk"].fillna(0).astype(int).to_numpy()
                if "Disease_Risk" in df.columns else (npos > 0).astype(int))

        healthy = (risk == 0) & (npos == 0)
        kept = np.zeros(len(df), bool); cls = np.full(len(df), -1, int)
        cls[healthy] = SHORT2IDX["Healthy"]; kept |= healthy
        for c in tgt_cols:
            v   = df[c].fillna(0).astype(int).to_numpy() == 1
            sel = v & ((npos == 1) if strict else np.ones(len(df), bool)) & ~kept
            cls[sel] = SHORT2IDX[RFMID_TO_SHORT[c]]; kept |= sel

        n_multi, n_missing = int((npos > 1).sum()), 0
        for rid, k, c in zip(df[id_col], kept, cls):
            if not k:
                continue
            hits = sorted(idir.glob(f"{rid}.*"))
            if not hits:
                n_missing += 1; continue
            rows.append(dict(path=str(hits[0]), label=int(c), split=sp,
                             image_id=int(rid), src_folder=idir.name))
        stats.append(dict(split=sp, rows=len(df), kept=int(kept.sum()),
                          dropped_multilabel=n_multi,
                          dropped_unmapped=max(0, int((~kept).sum()) - n_multi),
                          file_missing=n_missing))
    out = pd.DataFrame(rows) if rows else _empty_pool()
    return out, pd.DataFrame(stats)

RFMID_OK = RFMID_ROOT is not None
rfmid_df = _empty_pool()
if not RFMID_OK:
    print("RFMiD root not found - attach the dataset and re-run Phase 10.0. Skipping RFMiD.")
else:
    rfmid_df, rfmid_stats = build_rfmid_frame(RFMID_ROOT, EXT_CONFIG["rfmid_splits"],
                                              EXT_CONFIG["rfmid_strict"])
    if len(rfmid_stats):
        print("\nRFMiD retention per split (strict single-label purity):")
        print(rfmid_stats.to_string(index=False))
        rfmid_stats.to_csv(f"{EXT_TAB}/rfmid_retention.csv", index=False)

if len(rfmid_df) == 0:
    RFMID_OK = False
    print("RFMiD usable pool is EMPTY - nothing to evaluate on this corpus.")
else:
    cnt = rfmid_df["label"].value_counts().sort_index()
    tbl = pd.DataFrame({"class": [SHORT[i] for i in cnt.index], "images": cnt.values})
    print(f"\nRFMiD usable pool: {len(rfmid_df)} images across {len(cnt)} of our classes")
    print(tbl.to_string(index=False))
    tbl.to_csv(f"{EXT_TAB}/rfmid_class_counts.csv", index=False)
    thin = tbl[tbl["images"] < EXT_CONFIG["min_class_n"]]
    if len(thin):
        print(f"  NOTE: {thin['class'].tolist()} have < {EXT_CONFIG['min_class_n']} images - "
              "their per-class F1 is reported but is not a stable estimate.")
    absent = [s for s in SHORT if SHORT2IDX[s] not in set(rfmid_df['label'])]
    print(f"  classes of ours this corpus cannot supply: {absent}")
    rfmid_df.to_csv(f"{EXT_TAB}/rfmid_pool.csv", index=False)

# %%
# == Phase 10.2 - build the JSIEC-1000 external pool ==========================
def _norm_folder(n):
    return "".join(ch for ch in n.lower() if ch.isalnum())

def build_jsiec_frame(root):
    root = Path(root)
    lut  = {_norm_folder(k): v for k, v in JSIEC_TO_SHORT.items()}
    rows, seen, unmapped = [], {}, []
    for d in sorted([p for p in root.iterdir() if p.is_dir()]):
        key = _norm_folder(d.name)
        if key not in lut:
            unmapped.append(d.name); continue
        sh, imgs = lut[key], []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG", "*.tif", "*.tiff"]:
            imgs.extend(d.glob(ext))
        imgs = [Path(p) for p in sorted(dict.fromkeys(str(p) for p in imgs))]
        seen[d.name] = (sh, len(imgs))
        for p in imgs:
            rows.append(dict(path=str(p), label=SHORT2IDX[sh], split="all",
                             image_id=-1, src_folder=d.name))
    out = pd.DataFrame(rows) if rows else _empty_pool()
    return out, seen, unmapped

JSIEC_OK  = JSIEC_ROOT is not None
jsiec_df  = _empty_pool()
if not JSIEC_OK:
    print("JSIEC root not found - attach the dataset and re-run Phase 10.0. Skipping JSIEC.")
else:
    jsiec_df, jsiec_seen, jsiec_unmapped = build_jsiec_frame(JSIEC_ROOT)
    print("JSIEC folders used:")
    for f, (sh, n) in sorted(jsiec_seen.items()):
        print(f"  {f:34s} -> {sh:10s} ({n} images)")
    print(f"\nJSIEC folders NOT mapped (dropped): {len(jsiec_unmapped)} categories")
    if jsiec_unmapped:
        print("  " + ", ".join(jsiec_unmapped))

if len(jsiec_df) == 0:
    JSIEC_OK = False
    print("JSIEC usable pool is EMPTY - the root resolved but none of the mapped folders were "
          "found under it. Check JSIEC_ROOT in Phase 10.0.")
else:
    cnt = jsiec_df["label"].value_counts().sort_index()
    tbl = pd.DataFrame({"class": [SHORT[i] for i in cnt.index], "images": cnt.values})
    print(f"\nJSIEC usable pool: {len(jsiec_df)} images across {len(cnt)} of our classes")
    print(tbl.to_string(index=False))
    tbl.to_csv(f"{EXT_TAB}/jsiec_class_counts.csv", index=False)
    thin = tbl[tbl["images"] < EXT_CONFIG["min_class_n"]]
    if len(thin):
        print(f"  NOTE: {thin['class'].tolist()} have < {EXT_CONFIG['min_class_n']} images - "
              "their per-class F1 is reported but is not a stable estimate.")
    absent = [s for s in SHORT if SHORT2IDX[s] not in set(jsiec_df['label'])]
    print(f"  classes of ours this corpus cannot supply: {absent}")
    jsiec_df.to_csv(f"{EXT_TAB}/jsiec_pool.csv", index=False)

# -- side-by-side pool figure ------------------------------------------------
have = [(n, d) for n, d in [("RFMiD", rfmid_df), ("JSIEC", jsiec_df)] if len(d)]
if have:
    fig, axes = plt.subplots(1, len(have), figsize=(6.6*len(have), 4.0), squeeze=False)
    for ax, (nm, d) in zip(axes[0], have):
        c = d["label"].value_counts().sort_index()
        bars = ax.bar([SHORT[i] for i in c.index], c.values,
                      color=plt.cm.viridis(np.linspace(0.15, 0.85, len(c))), edgecolor="white")
        for b, v in zip(bars, c.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(c.values)*0.012, str(v),
                    ha="center", fontsize=9, fontweight="bold")
        ax.set_title(f"{nm} - mapped external pool ({len(d)} images)", fontweight="bold")
        ax.set_ylabel("images"); ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(f"{EXT_FIG}/40_external_pools.png", dpi=150, bbox_inches="tight"); plt.show()
else:
    print("\nNeither external corpus is available - Phases 10.3-10.10 will report nothing.")

# %%
# == Phase 10.3 - frozen inference on external images ========================
# Every external image goes through the SAME process_image() as Phase 0 - fundus crop, learned
# disc localisation, full-resolution ROI, disc/cup segmentation, vessel map, anatomy composite,
# enhancement - driven by the bundle's own preprocessing record and the bundle's segmenter.
# Per-expert probabilities are cached to .npy so re-running the report cells costs nothing.
EXT_SEG = load_frozen_segmenter(EXT_BUNDLE, BUNDLE_DIR)
print("External preprocessing uses the bundle segmenter:", EXT_SEG is not None)

def ext_preprocess(paths, ds_tag, pp):
    pmode = pp.get("preprocess_mode", "none")
    root = f"{EXT_CACHE}/{ds_tag}_{pmode}_v3"
    gdir, cdir = f"{root}/global", f"{root}/anat"
    os.makedirs(gdir, exist_ok=True); os.makedirs(cdir, exist_ok=True)
    fpath = f"{root}/anatomy_features.csv"
    feats_cached = pd.read_csv(fpath) if os.path.exists(fpath) else None
    if feats_cached is not None and len(feats_cached) != len(paths):
        feats_cached = None
    gp, cp, rows, t0 = [], [], [], time.time()
    for i, p in enumerate(paths):
        stem = f"{i:06d}_{Path(p).stem}"
        g_out, c_out = f"{gdir}/{stem}.jpg", f"{cdir}/{stem}.png"
        if not (os.path.exists(g_out) and os.path.exists(c_out) and feats_cached is not None):
            o = process_image(np.array(Image.open(p).convert("RGB")), pp, EXT_SEG)
            Image.fromarray(o["g512"]).save(g_out, quality=95)
            Image.fromarray(o["comp"]).save(c_out)
            rows.append(dict(o["feats"], loc_method=o["loc_method"]))
        else:
            rows.append(feats_cached.iloc[i].to_dict())
        gp.append(g_out); cp.append(c_out)
        if (i+1) % 500 == 0:
            el = time.time()-t0
            print(f"    preprocessed {i+1}/{len(paths)} ({el:.0f}s, eta {el/(i+1)*(len(paths)-i-1):.0f}s)")
    fdf = pd.DataFrame(rows); fdf.to_csv(fpath, index=False)
    print(f"    preprocessing done: {len(paths)} images in {time.time()-t0:.0f}s | learned disc "
          f"localisation {100*(fdf['loc_method']=='learned').mean():.1f}% | disc segmented "
          f"{100*fdf['seg_ok'].mean():.1f}%")
    return gp, cp, fdf

@torch.no_grad()
def ext_expert_probs(paths, ds_tag, bundle_dir=None, batch_size=None):
    """Temperature-scaled probabilities for every expert ([N, 9]) and the specialist ([N, 3]).

    Returned dict: {tag: [N, 9]} plus '__spec__' (specialist, [N, 3]) and '__Z__' (standardised
    anatomy features, [N, n_feats]) and '__loc__' (localisation method per image).
    """
    bd = bundle_dir or BUNDLE_DIR
    b  = json.load(open(f"{bd}/bundle.json")); pp = b["preprocessing"]
    bs = batch_size or EXT_CONFIG["batch_size"]
    missing = [t for t, m in b["experts"].items() if not os.path.exists(f"{bd}/{m['weights_file']}")]
    if missing or not os.path.exists(f"{bd}/{b['specialist']['weights_file']}"):
        raise FileNotFoundError(f"Checkpoints missing for {missing or 'the specialist'}. "
                                "Attach the bundle folder or re-run Phase 3.")
    print(f"  preprocessing {len(paths)} images ...")
    gp, cp, fdf = ext_preprocess(paths, ds_tag, pp)
    sp = b["specialist"]
    Z = std_feats(fdf[ANAT_FEATS].to_numpy(float), sp["feat_mean"], sp["feat_std"])
    scales, hflip = pp.get("tta_scales", [1.0]), bool(pp.get("tta_hflip", True))
    probs, ptag = {}, pp.get("preprocess_mode", "none")
    for tag, meta in list(b["experts"].items()) + [(SPEC_TAG, None)]:
        cpath = f"{EXT_DIR}/{ds_tag}_{ptag}_v3_{tag}_probs.npy"
        K = 3 if tag == SPEC_TAG else len(b["classes"])
        if os.path.exists(cpath) and np.load(cpath).shape == (len(paths), K):
            probs[tag] = np.load(cpath); print(f"  [{tag}] cached probabilities reused."); continue
        t0 = time.time(); out = []
        if tag == SPEC_TAG:
            m = load_frozen_specialist(b, bd); tf = make_tf(sp["img_size"], False)
            for i in range(0, len(cp), bs):
                x = torch.stack([tf(image=np.array(Image.open(q).convert("RGB")))["image"]
                                 for q in cp[i:i+bs]]).to(DEVICE)
                f = torch.from_numpy(Z[i:i+bs]).to(DEVICE)
                out.append((tta_logits(m, x, [1.0], hflip, False, f) / sp["temperature"]).cpu().numpy())
        else:
            m = load_frozen_expert(tag, b, bd); tf = make_tf(meta["img_size"], False)
            for i in range(0, len(gp), bs):
                x = torch.stack([tf(image=np.array(Image.open(q).convert("RGB")))["image"]
                                 for q in gp[i:i+bs]]).to(DEVICE)
                out.append((tta_logits(m, x, scales, hflip, False) / meta["temperature"]).cpu().numpy())
        probs[tag] = softmax_np(np.concatenate(out)); np.save(cpath, probs[tag])
        del m; torch.cuda.empty_cache()
        print(f"  [{tag}] {len(paths)} images in {time.time()-t0:.0f}s")
    spec3 = probs.pop(SPEC_TAG)
    probs["__spec__"], probs["__Z__"], probs["__loc__"] = spec3, Z, fdf["loc_method"].to_numpy()
    return probs

def ext_combiners(probs):
    """Every combiner exactly as Phase 4 froze it, rebuilt from bundle.json."""
    return bundle_combiners(EXT_BUNDLE, {t: probs[t] for t in EXT_BUNDLE["ensemble_tags"]},
                            probs["__spec__"], probs["__Z__"])

def smoke_sub(df, per_class=12):
    """In a SMOKE dry run, evaluate only a few images per class of each external corpus."""
    return df.groupby("label", group_keys=False).head(per_class).reset_index(drop=True) if SMOKE else df

print("External inference helpers ready.")
print(f"  experts (solo-reported): {EXT_TAGS} | in the vote: {EXT_BUNDLE['ensemble_tags']}")
print(f"  combiners: {EXT_BUNDLE['combiners']['names']}")
