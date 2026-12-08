# %% [markdown]
# **confirmatory_B/b16_confirmatory.py** - Phase 16.1-16.3: confirmatory corpora, label audit, pre-registered analysis and report.
#
# Extracted verbatim from notebook cell(s) B[62], B[63], B[64]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Phase 16.1 - confirmatory corpora: discovery, labels, exclusions, audit ============
# Labels only - no model output is computed in this cell. Check the audit printed at the end
# (counts against the published ones, the sample grid) before running the next cell.
import re

_KG = "/kaggle/input/datasets"
CONF_DEFAULT_ROOTS = {      # your attached copies; an environment variable FUNDUS_<CORPUS>_ROOT wins
    "REFUGE": f"{_KG}/arnavjain1/glaucoma-datasets/REFUGE",
    "G1020":  f"{_KG}/arnavjain1/glaucoma-datasets/G1020",
    "ORIGA":  f"{_KG}/arnavjain1/glaucoma-datasets/ORIGA",
    # PAPILA: the folder that holds BOTH FundusImages and ClinicalData (the labels live in
    # ClinicalData). Giving the FundusImages folder also works - its parent is used.
    "PAPILA": f"{_KG}/orvile/papila-retinal-fundus-images/"
              "PapilaDB-PAPILA-17f8fa7746adb20275b5b6a0d99dc9dfe3007e9f/FundusImages",
}
CONF_CFG = {
    # explicit roots first; if one does not exist, the corpus is searched for under /kaggle/input
    "roots": {c: [r for r in [os.environ.get(f"FUNDUS_{c}_ROOT", ""), CONF_DEFAULT_ROOTS[c]] if r]
              for c in ["REFUGE", "G1020", "ORIGA", "PAPILA"]},
    # escape hatch if the parser cannot read a corpus's labels: a CSV with columns path,label
    # (label 1 = glaucoma, 0 = normal), set via FUNDUS_<CORPUS>_LABELS
    "label_csv": {c: os.environ.get(f"FUNDUS_{c}_LABELS", "") for c in ["REFUGE", "G1020", "ORIGA", "PAPILA"]},
    "bootstrap_B": 10000,
}
CORPORA = [PREREG["primary_corpus"]] + list(PREREG["secondary_corpora"])
EXPECTED = {"REFUGE": (1200, 120), "G1020": (1020, 296), "ORIGA": (650, 168), "PAPILA": (420, 87)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
EXCL_TOKENS = ("eyefixations", "expertssegmentations", "mask", "groundtruth", "annot", "segment", "seg", "crop", "nerve", "softmap",
               "vessel", "disc", "cup", "contour", "overlay", "heatmap", "roi")

def _tokens(s):
    return [t for t in re.split(r"[^a-z0-9]+", s.lower()) if t]

def _is_excluded(rel):
    toks = _tokens(rel)
    return "gt" in toks or any(t.startswith(k) for t in toks for k in EXCL_TOKENS)

def _corpus_sentinel(name, p):
    try:
        files = {f.name.lower() for f in p.iterdir()}
    except Exception:
        return False
    if name == "G1020":
        return "g1020.csv" in files
    if name == "ORIGA":
        return "origalist.csv" in files
    if name == "PAPILA":
        return "clinicaldata" in files or any(f.startswith("patient_data_o") for f in files)
    if name == "REFUGE":
        return "refuge" in p.name.lower()
    return False

def find_corpus_root(name, max_depth=6):
    for c in CONF_CFG["roots"].get(name, []):
        if Path(c).is_dir():
            c = Path(c)
            if name == "PAPILA" and c.name.lower() == "fundusimages":
                c = c.parent                  # ClinicalData sits next to FundusImages
            return c
    base = Path("/kaggle/input")
    if not base.is_dir():
        return None
    queue = [(base, 0)]
    while queue:
        cur, d = queue.pop(0)
        if _corpus_sentinel(name, cur):
            return cur
        if d < max_depth:
            try:
                queue.extend((k, d + 1) for k in sorted(cur.iterdir()) if k.is_dir())
            except Exception:
                pass
    return None

def _read_tables(path):
    """Every DataFrame a label file can yield (csv / xlsx sheets with a few header guesses / json)."""
    out, suf = [], path.suffix.lower()
    try:
        if suf == ".csv":
            out.append(pd.read_csv(path))
        elif suf in (".xlsx", ".xls"):
            for hdr in (0, 1, 2):
                for sh, df in pd.read_excel(path, sheet_name=None, header=hdr).items():
                    out.append(df)
        elif suf == ".json":
            js = json.load(open(path))
            if isinstance(js, list) and js and isinstance(js[0], dict):
                out.append(pd.DataFrame(js))
            elif isinstance(js, dict):
                vals = list(js.values())
                if vals and all(isinstance(v, dict) for v in vals):
                    out.append(pd.DataFrame.from_dict(js, orient="index").reset_index())
                for v in vals:
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        out.append(pd.DataFrame(v))
    except Exception as e:
        print(f"    (could not read {path.name}: {e})")
    return out

def _binary(series, colname, corpus):
    """Map a label column to 1 / 0 / None (excluded). None for the whole column if unreadable."""
    s = series.dropna()
    if len(s) == 0:
        return None
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.95:
        u = set(num.dropna().astype(int).unique().tolist())
        if u <= {0, 1}:
            return series.map(lambda v: None if pd.isna(v) else int(float(v)))
        if u <= {0, 1, 2} and corpus == "PAPILA" and "diag" in colname.lower():
            return series.map(lambda v: None if pd.isna(v) or int(float(v)) == 2 else int(float(v)))
        return None
    def m(v):
        t = str(v).lower()
        if any(k in t for k in ("suspect", "suspicious")):
            return None
        if any(k in t for k in ("non", "normal", "healthy", "negative")):
            return 0
        if "glaucoma" in t or t in ("positive", "pos", "g"):
            return 1
        return None
    mapped = series.map(m)
    return mapped if mapped.notna().mean() > 0.8 else None

LABEL_COL_PRIORITY = ("glaucoma", "binary", "label", "diagnos", "class")

def labels_from_tables(root, stems, corpus):
    found, used = {}, []
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".csv", ".xlsx", ".xls", ".json")
             and p.stat().st_size < 30e6]
    for f in files:
        for df in _read_tables(f):
            if df is None or df.empty:
                continue
            df.columns = [str(c) for c in df.columns]
            best_id, best_hit = None, 0
            for c in df.columns:
                vals = df[c].dropna().astype(str).map(lambda v: Path(v).stem.lower().strip())
                hit = vals.isin(stems).sum()
                if hit > best_hit:
                    best_id, best_hit = c, hit
            if best_id is None or best_hit < 10:
                continue
            cands = sorted([c for c in df.columns if c != best_id and
                            any(k in c.lower() for k in LABEL_COL_PRIORITY)],
                           key=lambda c: min(i for i, k in enumerate(LABEL_COL_PRIORITY) if k in c.lower()))
            for c in cands:
                b = _binary(df[c], c, corpus)
                if b is None:
                    continue
                ids = df[best_id].astype(str).map(lambda v: Path(v).stem.lower().strip())
                n0 = len(found)
                for i_, lab in zip(ids, b):
                    if i_ in stems and lab is not None and not pd.isna(lab):
                        if i_ in found and found[i_] != int(lab):
                            found[i_] = "conflict"
                        elif i_ not in found:
                            found[i_] = int(lab)
                used.append(f"{f.relative_to(root)} [{best_id} -> {c}] (+{len(found) - n0})")
                break
    return found, used

def labels_papila(root, stems):
    """PAPILA: ClinicalData/patient_data_od.xlsx and _os.xlsx; image RET<id>OD.jpg / RET<id>OS.jpg."""
    found, used = {}, []
    for f in root.rglob("patient_data_o*.xls*"):
        eye = "od" if "_od" in f.name.lower() else "os"
        raw = pd.read_excel(f, header=None)
        hdr = next((i for i in range(min(6, len(raw)))
                    if any(str(v).strip().lower() == "id" for v in raw.iloc[i].tolist())), None)
        if hdr is None:
            continue
        df = raw.iloc[hdr + 1:].copy(); df.columns = [str(v).strip() for v in raw.iloc[hdr].tolist()]
        dcol = next((c for c in df.columns if "diagnos" in c.lower()), None)
        if dcol is None:
            continue
        n0 = len(found)
        for pid, dg in zip(df["ID"] if "ID" in df.columns else df.iloc[:, 0], df[dcol]):
            digits = re.sub(r"\D", "", str(pid)); dgn = pd.to_numeric(dg, errors="coerce")
            if not digits or pd.isna(dgn) or int(dgn) == 2:
                continue
            stem = f"ret{int(digits):03d}{eye}"
            if stem in stems:
                found[stem] = int(dgn)
        used.append(f"{f.relative_to(root)} [{dcol}] (+{len(found) - n0})")
    return found, used

def labels_from_folders(paths, root):
    out = {}
    for p in paths:
        lab = None
        for part in reversed(Path(p).relative_to(root).parts[:-1]):
            n = "".join(ch for ch in part.lower() if ch.isalnum())
            if ("non" in n and "glaucoma" in n) or n in ("normal", "healthy", "negative", "nonglaucoma"):
                lab = 0; break
            if "glaucoma" in n or n == "positive":
                lab = 1; break
        if lab is not None:
            out[str(p)] = lab
    return out

def _part(rel):
    t = _tokens(rel)
    for k, nm in (("train", "train"), ("training400", "train"), ("val", "validation"),
                  ("validation", "validation"), ("validation400", "validation"), ("test", "test"),
                  ("test400", "test")):
        if any(x == k or x.startswith(k) for x in t):
            return nm
    return "all"

def build_corpus(name):
    root = find_corpus_root(name)
    if root is None:
        print(f"[{name}] NOT FOUND under /kaggle/input."); return None, None
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
    imgs = [p for p in files if not _is_excluded(str(p.relative_to(root)))]
    stem_of = {str(p): p.stem.lower() for p in imgs}
    stems = set(stem_of.values())
    print(f"[{name}] root {root}: {len(files)} image files, {len(imgs)} candidate fundus images")
    src, lab = {}, {}
    if CONF_CFG["label_csv"].get(name):
        t = pd.read_csv(CONF_CFG["label_csv"][name])
        ext = {str(Path(p)): int(l) for p, l in zip(t["path"], t["label"])}
        lab = {p: ext[p] for p in stem_of if p in ext}; src = {p: "explicit csv" for p in lab}
    else:
        tab, used = labels_papila(root, stems) if name == "PAPILA" else labels_from_tables(root, stems, name)
        fold = labels_from_folders(list(stem_of), root)
        for p, st in stem_of.items():
            t_, f_ = tab.get(st), fold.get(p)
            pre = None
            if name == "REFUGE":
                if re.fullmatch(r"g\d{4}", st): pre = 1
                elif re.fullmatch(r"n\d{4}", st): pre = 0
            votes = {k: v for k, v in (("table", t_), ("folder", f_), ("filename", pre)) if v is not None}
            vals = set(votes.values())
            if "conflict" in vals or len(vals) > 1:
                src[p] = "CONFLICT"; continue
            if votes:
                lab[p] = vals.pop(); src[p] = "+".join(votes)
        for u in used:
            print(f"    label table used: {u}")
    rows = [dict(corpus=name, path=p, y=int(l), label_source=src[p],
                 part=_part(str(Path(p).relative_to(root)))) for p, l in lab.items()]
    df = pd.DataFrame(rows)
    stats = dict(corpus=name, root=str(root), candidates=len(imgs), labelled=len(df),
                 conflicts=int(sum(v == "CONFLICT" for v in src.values())),
                 unlabelled=len(imgs) - len(df) - int(sum(v == "CONFLICT" for v in src.values())))
    return df, stats

CONF_DFS, CONF_STATS = {}, []
for c in CORPORA:
    df, st = build_corpus(c)
    if df is not None and len(df):
        CONF_DFS[c] = df
    if st:
        CONF_STATS.append(st)

# ---- exclusions: exact duplicates, overlap with our training corpus / the segmenter corpus ----
print("\nHashing images (exact-duplicate and overlap checks) ...")
_pool_md5 = set(manifest["md5_file"].astype(str))
_seg_md5 = set()
if SEG_META.get("root") and Path(SEG_META["root"]).is_dir():
    _seg_md5 = {md5_bytes(p.read_bytes()) for p in Path(SEG_META["root"]).rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXT}
_seen = {}
for c, df in CONF_DFS.items():
    md5s = [md5_bytes(Path(p).read_bytes()) for p in df["path"]]
    df["md5"] = md5s
    reason = []
    for i, m in enumerate(md5s):
        if m in _pool_md5: reason.append("in our training corpus")
        elif m in _seg_md5: reason.append("in the segmenter corpus")
        elif m in _seen: reason.append(f"duplicate of {_seen[m]}")
        else:
            reason.append(""); _seen[m] = f"{c}:{Path(df['path'].iloc[i]).name}"
    df["excluded"] = reason
    n_ex = int((df["excluded"] != "").sum())
    CONF_DFS[c] = df[df["excluded"] == ""].reset_index(drop=True)
    for st in CONF_STATS:
        if st["corpus"] == c:
            st["excluded_duplicates_or_overlap"] = n_ex
            st["final_n"] = len(CONF_DFS[c]); st["final_glaucoma"] = int(CONF_DFS[c]["y"].sum())
            st["expected_n"], st["expected_glaucoma"] = EXPECTED.get(c, (None, None))
            if n_ex:
                print(f"  [{c}] excluded {n_ex}: {df.loc[df.excluded != '', 'excluded'].value_counts().to_dict()}")

AUDIT = pd.DataFrame(CONF_STATS).set_index("corpus") if CONF_STATS else pd.DataFrame()
AUDIT.to_csv(f"{CONF_TAB}/label_audit.csv")
print("\n=== LABEL AUDIT (check against the published counts before running the next cell) ===")
print(AUDIT.to_string() if len(AUDIT) else "no corpus found")
for c, df in CONF_DFS.items():
    print(f"\n[{c}] by part and label source:")
    print(pd.crosstab([df["part"], df["label_source"]], df["y"].map({0: "normal", 1: "glaucoma"})).to_string())
    e = EXPECTED.get(c)
    if e and (abs(len(df) - e[0]) > 0.05 * e[0] or abs(int(df["y"].sum()) - e[1]) > 0.1 * e[1]):
        print(f"  !! {c}: found {len(df)} images / {int(df['y'].sum())} glaucoma, published "
              f"{e[0]} / {e[1]}. Check the parser (or supply FUNDUS_{c}_LABELS) before going on.")

# ---- sample grid: does every corpus look like full fundus photographs, labelled sensibly? ----
if CONF_DFS:
    fig, axes = plt.subplots(len(CONF_DFS), 8, figsize=(17, 2.3 * len(CONF_DFS)), squeeze=False)
    for r, (c, df) in enumerate(CONF_DFS.items()):
        pick = pd.concat([df[df.y == 1].sample(min(4, int((df.y == 1).sum())), random_state=0),
                          df[df.y == 0].sample(min(4, int((df.y == 0).sum())), random_state=0)])
        for k, ax in enumerate(axes[r]):
            ax.axis("off")
            if k < len(pick):
                im = Image.open(pick["path"].iloc[k]).convert("RGB"); im.thumbnail((256, 256))
                ax.imshow(im); ax.set_title(f"{c} | {'glaucoma' if pick['y'].iloc[k] else 'normal'}", fontsize=8)
    plt.tight_layout(); fig.savefig(f"{CONF_FIG}/70_sample_grid.png", dpi=120, bbox_inches="tight"); plt.show()

PRIMARY_OK = PREREG["primary_corpus"] in CONF_DFS
print("\nPrimary corpus available:", PRIMARY_OK)


# %%
# == Phase 16.2 - inference and the pre-registered analysis ============================
# Base seed = the frozen bundle exactly (bundle temperatures, bundle gate, bundle combiners).
# The other seeds (S6) use temperatures fitted on internal validation, as in v3 Phase 11.
from scipy.stats import rankdata

CONF_V, CONF_Y, CONF_PART = {}, {}, {}
for c, df in CONF_DFS.items():
    print(f"\nPreprocessing {c} ({len(df)} images) with the bundle segmenter ...")
    V = ext_views(df, f"conf_{c.lower()}")
    CONF_V[c], CONF_Y[c], CONF_PART[c] = V, df["y"].to_numpy()[V["ok"]], df["part"].to_numpy()[V["ok"]]

CONF_SEEDS = [BASE_SEED] + [s for s in SEEDS_AVAILABLE if s != BASE_SEED]
EXTRA_VARIANTS = [v for v in SPEC_VARIANTS if v != "full" and all(
    has_variant(v, s) and os.path.exists(f"{seed_dir(s)}/{var_tag(v)}_best.pt") for s in CONF_SEEDS)]
CONF_VARIANTS = ["full"] + EXTRA_VARIANTS
print("\nSeeds:", CONF_SEEDS, "| specialist variants available for S8:", EXTRA_VARIANTS or "none")

BUNDLE_TEMPS = {t: EXT_BUNDLE["experts"][t]["temperature"] for t in MODEL_TAGS}
BUNDLE_TEMPS["spec::full"] = EXT_BUNDLE["specialist"]["temperature"]
CONTENDER, BASELINE = PREREG["contender"], PREREG["baseline"]
GATED = f"ENSEMBLE - {ANAT_GATED}"

def gscore(P9):
    return P9[:, G_IDX] / np.clip(P9[:, G_IDX] + P9[:, H_IDX], 1e-12, None)

def gscore3(S3):
    return S3[:, TRI_G] / np.clip(S3[:, TRI_G] + S3[:, TRI_H], 1e-12, None)

POST = {}        # (seed, corpus) -> {method: 9-way posterior}; plus '__spec__' -> 3-way
for s in CONF_SEEDS:
    R = seed_posteriors(s, CONF_VARIANTS, ext=CONF_V,
                        temps_override=BUNDLE_TEMPS if s == BASE_SEED else None)
    gates = None if s == BASE_SEED else fit_gates(R, ["full"])
    for c in CONF_V:
        eq = R["eq"][c]; b = tri_split(eq); Z = R["Z"][c]
        if s == BASE_SEED:
            comb = bundle_combiners(EXT_BUNDLE, {t: R["solo"][c][t] for t in EXT_BUNDLE["ensemble_tags"]},
                                    R["s3"]["full"][c], Z)
            M = {f"ENSEMBLE - {k}": v for k, v in comb.items()}
            assert np.allclose(M[BASELINE], eq, atol=1e-6), "bundle equal vote != recomputed equal vote"
        else:
            g = gates[("ens+spec+CDR", "full")]
            M = {BASELINE: eq,
                 CONTENDER: apply_triangle(eq, 0.5 * b + 0.5 * R["s3"]["full"][c]),
                 GATED: apply_triangle(eq, _gate_q(g, _gate_X("ens+spec+CDR", b, R["s3"]["full"][c], Z)))}
        for t in MODEL_TAGS:
            M[f"{t} (solo, TTA)"] = R["solo"][c][t]
        for v in EXTRA_VARIANTS:
            M[f"[S8] mix 0.50 | {v}"] = apply_triangle(eq, 0.5 * b + 0.5 * R["s3"][v][c])
        M["__spec__"] = R["s3"]["full"][c]
        POST[(s, c)] = M
    del R

# ---- metrics ------------------------------------------------------------------------
def _auc(y, s):
    r = rankdata(s); n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))

def bin_stats(y, s, P9=None):
    pred = s > 0.5
    sens, spec = float(pred[y == 1].mean()), float((~pred[y == 0]).mean())
    out = dict(n=len(y), n_glaucoma=int(y.sum()), sensitivity=sens, specificity=spec,
               balanced_acc=(sens + spec) / 2, auc=_auc(y, s))
    if P9 is not None:
        am = P9.argmax(1)
        out["open_set_acc"] = float(np.mean(np.where(y == 1, am == G_IDX, am == H_IDX)))
        out["normal_called_glaucoma"] = float(np.mean(am[y == 0] == G_IDX))
        out["normal_called_other_class"] = float(np.mean((am[y == 0] != G_IDX) & (am[y == 0] != H_IDX)))
    return out

def boot_contrast(y, s_a, s_b, B=None, seed=2026):
    """Paired, class-stratified bootstrap of (a - b) in balanced accuracy and AUC."""
    B = B or CONF_CFG["bootstrap_B"]; rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    pa, pb = s_a > 0.5, s_b > 0.5
    def bal(p, ip, ineg): return (p[ip].mean() + (~p[ineg]).mean()) / 2
    d_bal = bal(pa, pos, neg) - bal(pb, pos, neg); d_auc = _auc(y, s_a) - _auc(y, s_b)
    bb, ba = np.empty(B), np.empty(B)
    for i in range(B):
        ip, ineg = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        bb[i] = bal(pa, ip, ineg) - bal(pb, ip, ineg)
        idx = np.concatenate([ip, ineg]); yy = y[idx]
        ba[i] = _auc(yy, s_a[idx]) - _auc(yy, s_b[idx])
    p_two = lambda v: float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
    return dict(d_bal=float(d_bal), bal_lo=float(np.percentile(bb, 2.5)), bal_hi=float(np.percentile(bb, 97.5)),
                p_bal=p_two(bb), d_auc=float(d_auc), auc_lo=float(np.percentile(ba, 2.5)),
                auc_hi=float(np.percentile(ba, 97.5)), p_auc=p_two(ba))

def score_of(M, name):
    return gscore3(M["__spec__"]) if name == "Specialist alone" else gscore(M[name])

# ---- primary endpoint ----------------------------------------------------------------
PRIMARY = PREREG["primary_corpus"]
if PRIMARY_OK:
    Mb, yb = POST[(BASE_SEED, PRIMARY)], CONF_Y[PRIMARY]
    PRIM = boot_contrast(yb, gscore(Mb[CONTENDER]), gscore(Mb[BASELINE]))
    CONFIRMED = PRIM["bal_lo"] > 0
    VERDICT = "CONFIRMED" if CONFIRMED else "NOT CONFIRMED"
else:
    PRIM, CONFIRMED, VERDICT = None, False, "NOT EVALUABLE (primary corpus not loaded)"
print("\n" + "=" * 92)
print(f"  PRE-REGISTERED PRIMARY ENDPOINT - {PRIMARY}, frozen bundle (seed {BASE_SEED})")
print("=" * 92)
if PRIM:
    print(f"  balanced accuracy, {CONTENDER} minus {BASELINE}: {PRIM['d_bal']:+.4f} "
          f"[95% CI {PRIM['bal_lo']:+.4f}, {PRIM['bal_hi']:+.4f}]  (n = {len(yb)}, "
          f"{int(yb.sum())} glaucoma)")
print(f"  VERDICT: {VERDICT}   (protocol sha256 {PREREG_SHA256[:16]}...)")

# ---- secondary endpoints -------------------------------------------------------------
METHOD_ORDER = ([BASELINE, CONTENDER, GATED, "Specialist alone"]
                + [f"ENSEMBLE - {k}" for k in ("Logit mean", "Meta-stack (logistic)")]
                + [f"{t} (solo, TTA)" for t in MODEL_TAGS])
MAIN_ROWS, CONTRAST_ROWS, SEED_ROWS, PART_ROWS, VAR_ROWS = [], [], [], [], []
for c in CONF_V:
    y = CONF_Y[c]; Mb = POST[(BASE_SEED, c)]
    for nm in METHOD_ORDER:
        if nm == "Specialist alone" or nm in Mb:
            MAIN_ROWS.append(dict(corpus=c, method=nm, **bin_stats(
                y, score_of(Mb, nm), None if nm == "Specialist alone" else Mb[nm])))
    for lab, a in [("S1/S2 contender (fixed mix) vs equal vote", CONTENDER),
                   ("S3 learned gate vs equal vote", GATED),
                   ("S4 specialist alone vs equal vote", "Specialist alone")]:
        r = boot_contrast(y, score_of(Mb, a), gscore(Mb[BASELINE]))
        CONTRAST_ROWS.append(dict(corpus=c, contrast=lab, **r))
    for s in CONF_SEEDS:
        M = POST[(s, c)]
        SEED_ROWS.append(dict(corpus=c, seed=s,
                              d_bal=bin_stats(y, gscore(M[CONTENDER]))["balanced_acc"]
                              - bin_stats(y, gscore(M[BASELINE]))["balanced_acc"],
                              d_auc=_auc(y, gscore(M[CONTENDER])) - _auc(y, gscore(M[BASELINE]))))
        for v in EXTRA_VARIANTS:
            k = f"[S8] mix 0.50 | {v}"
            VAR_ROWS.append(dict(corpus=c, seed=s, variant=v,
                                 d_bal=bin_stats(y, gscore(M[k]))["balanced_acc"]
                                 - bin_stats(y, gscore(M[BASELINE]))["balanced_acc"]))
    if c == PRIMARY:
        for part in sorted(set(CONF_PART[c])):
            m_ = CONF_PART[c] == part
            if m_.sum() >= 20 and 0 < y[m_].sum() < m_.sum():
                r = boot_contrast(y[m_], gscore(Mb[CONTENDER])[m_], gscore(Mb[BASELINE])[m_], B=2000)
                PART_ROWS.append(dict(part=part, n=int(m_.sum()), n_glaucoma=int(y[m_].sum()), **r))

MAIN_TBL = pd.DataFrame(MAIN_ROWS).set_index(["corpus", "method"]).round(4)
CONTRAST_TBL = pd.DataFrame(CONTRAST_ROWS)
# S7: Holm over the secondary corpora, primary contrast only
sec = CONTRAST_TBL[(CONTRAST_TBL.contrast.str.startswith("S1")) & (CONTRAST_TBL.corpus != PRIMARY)].copy()
if len(sec):
    order = sec["p_bal"].sort_values().index; m = len(order); run = 0.0; adj = {}
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * sec.loc[i, "p_bal"])); adj[i] = run
    CONTRAST_TBL.loc[list(adj), "p_bal_Holm_secondary"] = pd.Series(adj)
CONTRAST_TBL = CONTRAST_TBL.set_index(["corpus", "contrast"]).round(4)
SEED_TBL = pd.DataFrame(SEED_ROWS).pivot_table(index="corpus", columns="seed", values="d_bal").round(4)
if len(SEED_TBL):
    SEED_TBL["same sign as base seed in every seed"] = (np.sign(SEED_TBL[CONF_SEEDS]).nunique(axis=1) == 1)
PART_TBL = pd.DataFrame(PART_ROWS).set_index("part").round(4) if PART_ROWS else None
VAR_TBL = (pd.DataFrame(VAR_ROWS).pivot_table(index="variant", columns="corpus", values="d_bal",
                                             aggfunc="mean").round(4) if VAR_ROWS else None)
for nm, t in [("main", MAIN_TBL), ("contrasts", CONTRAST_TBL), ("seeds", SEED_TBL),
              ("refuge_parts", PART_TBL), ("s8_variants", VAR_TBL)]:
    if t is not None:
        t.to_csv(f"{CONF_TAB}/{nm}.csv")
pd.set_option("display.width", 250)
print("\n=== Per method (frozen bundle) ==="); print(MAIN_TBL.to_string())
print("\n=== Contrasts (paired, class-stratified bootstrap) ==="); print(CONTRAST_TBL.to_string())
print("\n=== S6: gain in balanced accuracy of the fixed mix, per seed ==="); print(SEED_TBL.to_string())
if PART_TBL is not None:
    print("\n=== S9: primary contrast by REFUGE part ==="); print(PART_TBL.to_string())
if VAR_TBL is not None:
    print("\n=== S8 (exploratory): fixed mix with each ablation variant, mean over seeds ==="); print(VAR_TBL.to_string())


# %%
# == Phase 16.3 - figures and CONFIRMATORY_RESULTS.md ===================================
from sklearn.metrics import roc_curve as _roc
CFIG = {}
if CONF_V:
    fig, axes = plt.subplots(1, len(CONF_V), figsize=(5.0 * len(CONF_V), 4.6), squeeze=False)
    for ax, c in zip(axes[0], CONF_V):
        y, Mb = CONF_Y[c], POST[(BASE_SEED, c)]
        for nm, lab, st in [(BASELINE, "equal vote", "-"), (CONTENDER, "fixed 50/50 mix", "-"),
                            (GATED, "learned gate", "--"), ("Specialist alone", "specialist alone", ":")]:
            sc = score_of(Mb, nm); fpr, tpr, _ = _roc(y, sc)
            ax.plot(fpr, tpr, st, lw=1.6, label=f"{lab} (AUC {_auc(y, sc):.3f})")
            pr = sc > 0.5
            ax.plot(1 - (~pr[y == 0]).mean(), pr[y == 1].mean(), "o", ms=6, color=ax.lines[-1].get_color())
        ax.plot([0, 1], [0, 1], "k:", lw=0.7)
        ax.set_title(f"{c} (n={len(y)}, {int(y.sum())} glaucoma)" + ("  PRIMARY" if c == PRIMARY else ""),
                     fontweight="bold")
        ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity"); ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Glaucoma vs Normal, frozen v3 bundle (dots = the pre-registered decision rule)", fontweight="bold")
    plt.tight_layout(); CFIG["roc"] = f"{CONF_FIG}/71_roc.png"
    fig.savefig(CFIG["roc"], dpi=150, bbox_inches="tight"); plt.show()

    ct = CONTRAST_TBL.reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(ct) + 1.5))
    for k, r in ct.iterrows():
        col = "tab:red" if (r["corpus"] == PRIMARY and r["contrast"].startswith("S1")) else "tab:blue"
        ax.errorbar(r["d_bal"], k, xerr=[[r["d_bal"] - r["bal_lo"]], [r["bal_hi"] - r["d_bal"]]],
                    fmt="o", color=col, capsize=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(ct))); ax.set_yticklabels([f"{a} | {b}" for a, b in zip(ct.corpus, ct.contrast)], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("difference in balanced accuracy (95% bootstrap CI)")
    ax.set_title("Red = the pre-registered primary contrast", fontweight="bold")
    plt.tight_layout(); CFIG["contrasts"] = f"{CONF_FIG}/72_contrasts.png"
    fig.savefig(CFIG["contrasts"], dpi=150, bbox_inches="tight"); plt.show()

MDC = []
def _ch(t, l=2): MDC.append(f"\n{'#'*l} {t}\n")
def _cp(t): MDC.append(str(t) + "\n")
def _cf(k, cap):
    if k in CFIG and os.path.exists(CFIG[k]):
        MDC.append(f"![{cap}]({os.path.relpath(CFIG[k], CONF_OUT)})\n\n*{cap}*\n")

_ch("Confirmatory external test - Glaucoma vs Normal (pre-registered)", 1)
_cp(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}. Protocol SHA-256 `{PREREG_SHA256}` "
    f"(locked {json.load(open(_lock))['locked_at']}).")
_ch("Verdict")
if PRIM:
    _cp(f"**{VERDICT}.** On {PRIMARY} (n = {len(CONF_Y[PRIMARY])}, {int(CONF_Y[PRIMARY].sum())} glaucoma), "
        f"balanced accuracy of the fixed 50/50 anatomy mix minus the equal soft vote = "
        f"**{PRIM['d_bal']:+.4f}** (95% CI {PRIM['bal_lo']:+.4f} to {PRIM['bal_hi']:+.4f}). "
        f"The pre-registered criterion is a lower CI bound above 0.")
else:
    _cp(f"**{VERDICT}.**")
_cp("Only this result is confirmatory. Everything below is secondary (pre-declared but descriptive) "
    "or, where marked S8, exploratory.")
_ch("Protocol")
MDC.append("```json\n" + json.dumps(PREREG, indent=2) + "\n```\n")
_ch("Label audit")
_cp("Published counts: REFUGE 1200 / 120 glaucoma; G1020 1020 / 296; ORIGA 650 / 168; PAPILA about "
    "420 / 87 after excluding suspects.")
MDC.append(md_table(AUDIT))
if os.path.exists(f"{CONF_FIG}/70_sample_grid.png"):
    MDC.append(f"![Sample images](figures/70_sample_grid.png)\n\n*Sample images per corpus and label*\n")
_ch("Per method (frozen bundle, base seed)")
_cp("Decision rule: Glaucoma iff P(Glaucoma) > P(Healthy). `normal_called_other_class` = a normal image "
    "whose 9-way argmax is neither Healthy nor Glaucoma (it only counts against open-set accuracy).")
MDC.append(md_table(MAIN_TBL))
_cf("roc", "ROC curves; dots mark the pre-registered decision rule")
_ch("Contrasts")
_cp("Paired, class-stratified bootstrap (B = 10000). `p_*` are two-sided bootstrap p-values; "
    "`p_bal_Holm_secondary` adjusts the primary contrast across the secondary corpora (S7).")
MDC.append(md_table(CONTRAST_TBL))
_cf("contrasts", "Differences in balanced accuracy")
_ch("S6 - per seed")
_cp(f"Gain in balanced accuracy of the fixed mix over the equal vote, each seed's own models "
    f"(seed {BASE_SEED} = the frozen bundle).")
MDC.append(md_table(SEED_TBL))
if PART_TBL is not None:
    _ch("S9 - primary contrast by REFUGE part")
    _cp("REFUGE's training part was taken with a different camera from its validation and test parts.")
    MDC.append(md_table(PART_TBL))
if VAR_TBL is not None:
    _ch("S8 - exploratory: fixed mix with each ablation variant")
    MDC.append(md_table(VAR_TBL))

CONF_MD = f"{CONF_OUT}/CONFIRMATORY_RESULTS.md"
open(CONF_MD, "w", encoding="utf-8").write("\n".join(MDC))
json.dump({"verdict": VERDICT, "primary": PRIM, "protocol_sha256": PREREG_SHA256,
           "audit": AUDIT.reset_index().to_dict(orient="records") if len(AUDIT) else []},
          open(f"{CONF_OUT}/CONFIRMATORY_RESULTS.json", "w"), indent=2, default=str)
shutil.make_archive(f"{CONFIG['out_dir']}/confirmatory_v3_results", "zip", CONF_OUT)
print(f"Report -> {CONF_MD}\nZip    -> {CONFIG['out_dir']}/confirmatory_v3_results.zip")
