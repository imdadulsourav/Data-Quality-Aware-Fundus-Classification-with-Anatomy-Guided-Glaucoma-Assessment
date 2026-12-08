# %% [markdown]
# **headline_C/c17_headline.py** - Phase 17: headline model - de-duplicated re-analysis (copies removed, Supplementary S1.5), PAPILA by patient, operating points (paper Tables 5-6, Figures 4 and 7).
#
# Extracted verbatim from notebook cell(s) C[62], C[63], C[64]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Phase 17.1 - corpora: labels (as in B; PAPILA fixed), the B image set, near-duplicates ==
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
    # ground-truth maps (gts/*.bmp) and overlay copies (illustrations) are not fundus photographs
    return bool({"gt", "gts", "illustrations", "illustration"} & set(toks)) or \
        any(t.startswith(k) for t in toks for k in EXCL_TOKENS)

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

def _papila_label_files(root):
    """PAPILA's labels: ClinicalData/patient_data_od.xlsx and patient_data_os.xlsx (Kovalyk et al.,
    Sci Data 9:291, 2022). Looked for under the PAPILA folder first, then anywhere under
    /kaggle/input (in case the clinical data is attached as a separate dataset)."""
    pat = re.compile(r"patient.?data.?(od|os)|(od|os).?patient", re.I)
    hits = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".xlsx", ".xls", ".csv")
            and pat.search(p.name)]
    if not hits and Path("/kaggle/input").is_dir():
        hits = [p for p in Path("/kaggle/input").rglob("*patient*data*")
                if p.is_file() and p.suffix.lower() in (".xlsx", ".xls", ".csv") and pat.search(p.name)]
    return sorted(set(hits))

def _papila_eye(name):
    t = _tokens(name)
    if "od" in t or "right" in t: return "od"
    if "os" in t or "left" in t: return "os"
    m = re.search(r"(od|os)", name.lower())
    return m.group(1) if m else None

_ID_RE = re.compile(r"^\s*#?\s*(\d{1,4})(\.0)?\s*$")

def _papila_parse_sheet(raw):
    """Header-agnostic: find the cell that says 'diagnosis'; the patient-ID column is the
    column below it whose values look like '#002' / 2 and are (almost) all unique."""
    hit = None
    for r in range(min(10, len(raw))):
        for c in range(raw.shape[1]):
            if "diagnos" in str(raw.iat[r, c]).lower():
                hit = (r, c); break
        if hit: break
    if hit is None:
        return None, "no 'Diagnosis' cell"
    r0, dcol = hit
    body = raw.iloc[r0 + 1:]
    best, best_score = None, -1.0
    for c in range(raw.shape[1]):
        if c == dcol:
            continue
        vals = body.iloc[:, c].dropna().astype(str)
        ok = vals[vals.map(lambda v: bool(_ID_RE.match(v)))]
        if len(ok) < 20:
            continue
        uniq = ok.nunique() / len(ok)
        if uniq < 0.95:
            continue
        hdr = " ".join(str(raw.iat[r, c]).lower() for r in range(r0 + 1))
        score = len(ok) * uniq + (1000 if ok.str.contains("#").any() else 0) \
            + (500 if re.search(r"\bid\b", hdr) else 0) - c          # prefer '#'-IDs, 'ID' headers, leftmost
        if score > best_score:
            best, best_score = c, score
    if best is None:
        return None, "no patient-ID column"
    out = []
    for pid, dg in zip(body.iloc[:, best], body.iloc[:, dcol]):
        m = _ID_RE.match(str(pid)) if not pd.isna(pid) else None
        dgn = pd.to_numeric(dg, errors="coerce")
        if m and not pd.isna(dgn):
            out.append((int(m.group(1)), int(dgn)))
    return out, f"ID col {best}, diagnosis col {dcol} (header row {r0})"

def labels_papila(root, stems):
    """Diagnosis 0 = healthy, 1 = glaucoma, 2 = suspect (excluded, as pre-registered)."""
    found, used = {}, []
    files = _papila_label_files(root)
    if not files:
        print("    !! PAPILA: no patient_data_od / patient_data_os spreadsheet found under the PAPILA "
              "folder or /kaggle/input. They are in the ClinicalData folder of the official release "
              "(figshare, Kovalyk et al. 2022). Attach that folder as a Kaggle dataset, or give a "
              "CSV path,label through FUNDUS_PAPILA_LABELS.")
    for f in files:
        eye = _papila_eye(f.name)
        try:
            sheets = (pd.read_excel(f, header=None, sheet_name=None) if f.suffix.lower() != ".csv"
                      else {"csv": pd.read_csv(f, header=None)})
        except Exception as e:
            print(f"    (could not read {f.name}: {e})"); continue
        for sh, raw in sheets.items():
            e_ = eye or _papila_eye(str(sh))
            rows, how = _papila_parse_sheet(raw)
            if rows is None or e_ is None:
                print(f"    PAPILA {f.name}[{sh}]: skipped ({how if rows is None else 'eye (OD/OS) unknown'})")
                continue
            n0, n_susp = len(found), 0
            for pid, dg in rows:
                stem = f"ret{pid:03d}{e_}"
                if dg == 2:
                    n_susp += 1; continue
                if dg in (0, 1) and stem in stems:
                    found[stem] = dg
            used.append(f"{f.name}[{sh}] eye={e_.upper()} {how}: +{len(found) - n0} labelled, "
                        f"{n_susp} suspect excluded")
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

# ---- near-duplicate detection --------------------------------------------------------------
# A file MD5 does NOT catch a copy of a photograph that was resized, padded to a square, re-saved
# or brightened. Two tiers:
#   1. same file name (stem) inside one corpus, e.g. Images/x.jpg and Images_Square/x.jpg - merged
#      when the fingerprints agree at least loosely (STEM_SIM), so two different photographs
#      that merely share a name are never merged;
#   2. renamed copies - merged only when the fingerprints agree strictly (DUP_SIM).
# Fingerprint: crop to the fundus, green channel, 96 x 96, the rim (outer 12%) removed so the
# circular edge and the camera's notch marker do not dominate, high-pass (vessel / disc pattern),
# zero mean, unit length; horizontal flips are checked as well. Checked on 601 real fundus
# photographs: different photographs reached at most 0.89; re-saved, resized, brightened and
# cropped copies of the same photograph scored a median of 0.95-0.97.
FP_SIZE, FP_SIGMA, FP_RIM = 96, 1.5, 0.12
DUP_SIM, STEM_SIM = 0.92, 0.50

def fundus_fp(path, size=FP_SIZE, sigma=FP_SIGMA, rim=FP_RIM):
    im = Image.open(path)
    try:
        if (im.format or "").upper() == "JPEG":
            im.draft("RGB", (size * 4, size * 4))          # fast reduced-size JPEG decode
    except Exception:
        pass
    im = im.convert("RGB")
    im.thumbnail((size * 4, size * 4), Image.BILINEAR)
    a = np.asarray(im, np.float32)
    mx = a.max(2)
    m = mx > max(10.0, 0.06 * float(mx.max()))
    rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
    if len(rows) > 10 and len(cols) > 10:
        a = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]; m = m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    x = cv2.resize(np.ascontiguousarray(a[..., 1]), (size, size), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    k = max(1, int(round(rim * size)))
    mk = cv2.erode(mk, np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    fill = x.copy()
    fill[~mk] = x[mk].mean() if mk.any() else 0.0
    hp = fill - cv2.GaussianBlur(fill, (0, 0), sigma)
    hp[~mk] = 0.0
    return hp

def _unit_rows(M):
    M = M.reshape(len(M), -1).astype(np.float32)
    M = M - M.mean(1, keepdims=True)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-6)

def fp_matrix(paths, label=""):
    """(E, E_flipped) unit fingerprints; rows of unreadable files are zero (never match)."""
    from concurrent.futures import ThreadPoolExecutor
    def one(p):
        try:
            return fundus_fp(p)
        except Exception as e:
            print(f"    fingerprint failed, ignored: {p} ({e})")
            return np.zeros((FP_SIZE, FP_SIZE), np.float32)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 2))) as ex:
        H = list(ex.map(one, list(paths)))
    if len(paths) >= 500:
        print(f"    {label}: fingerprinted {len(paths)} images in {time.time()-t0:.0f}s")
    H = np.stack(H) if H else np.zeros((0, FP_SIZE, FP_SIZE), np.float32)
    return _unit_rows(H), _unit_rows(H[:, :, ::-1])

def fp_sim(A, B, chunk=1024):
    """Max(plain, flipped) cosine between every row of A=(E,Ef) and every row of B=(E,Ef)."""
    EA, _ = A; EB, EBf = B
    out = np.empty((len(EA), len(EB)), np.float32)
    for i in range(0, len(EA), chunk):
        out[i:i + chunk] = np.maximum(EA[i:i + chunk] @ EB.T, EA[i:i + chunk] @ EBf.T)
    return out

# ======================================================================================
# Phase 17.1 (cont.) - the image set exactly as notebook B used it, then near-duplicate removal
# ======================================================================================
if "DSU" not in globals():
    class DSU:
        def __init__(self, n): self.p = list(range(n))
        def find(self, a):
            while self.p[a] != a:
                self.p[a] = self.p[self.p[a]]; a = self.p[a]
            return a
        def union(self, a, b):
            ra, rb = self.find(a), self.find(b)
            if ra != rb: self.p[rb] = ra

CONF_DFS, CONF_STATS, INV_ROWS = {}, [], []
for c in CORPORA:
    df, st = build_corpus(c)
    if df is not None and len(df):
        CONF_DFS[c] = df
    if st:
        CONF_STATS.append(st)

# ---- folder inventory: where the images of each corpus sit (explains any doubled counts) ----
for st in CONF_STATS:
    c, root = st["corpus"], Path(st["root"])
    lab = dict(zip(CONF_DFS[c]["path"], CONF_DFS[c]["y"])) if c in CONF_DFS else {}
    rows = {}
    for p in root.rglob("*"):
        if not (p.is_file() and p.suffix.lower() in IMG_EXT):
            continue
        rel = p.relative_to(root); key = "/".join(rel.parts[:-1][:3]) or "."
        r = rows.setdefault(key, dict(corpus=c, folder=key, images=0, skipped_by_name=0, labelled=0,
                                      glaucoma=0, example=p.name))
        r["images"] += 1
        r["skipped_by_name"] += int(_is_excluded(str(rel)))
        if str(p) in lab:
            r["labelled"] += 1; r["glaucoma"] += int(lab[str(p)])
    INV_ROWS += list(rows.values())
INVENTORY = pd.DataFrame(INV_ROWS)
if len(INVENTORY):
    INVENTORY.to_csv(f"{CONF_TAB}/folder_inventory.csv", index=False)
    print("\n=== Folder inventory (images per folder; 'skipped_by_name' = masks, crops, overlays) ===")
    print(INVENTORY.to_string(index=False))

# ---- patient / cluster IDs (images of the same patient are not independent) ----
def _cluster_ids(c, df, root):
    stems = df["path"].map(lambda p: Path(p).stem.lower())
    if c == "PAPILA":
        return stems.map(lambda s: (re.match(r"ret\d+", s) or [s])[0]), "patient (RET###: both eyes)"
    for f in [p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in (".csv", ".xlsx", ".xls")
              and p.stat().st_size < 30e6]:
        for t in _read_tables(f):
            if t is None or t.empty:
                continue
            t.columns = [str(x) for x in t.columns]
            pc = [x for x in t.columns if re.search(r"patient|subject|\bpid\b", x.lower())]
            if not pc:
                continue
            for idc in t.columns:
                ids = t[idc].dropna().astype(str).map(lambda v: Path(v).stem.lower().strip())
                if ids.isin(set(stems)).sum() >= 10:
                    m = dict(zip(ids, t.loc[ids.index, pc[0]].astype(str)))
                    cl = stems.map(lambda s: m.get(s))
                    if cl.notna().mean() > 0.9:
                        return cl.fillna(stems), f"patient ({f.name}: {pc[0]})"
    return stems, "image (no patient ID released)"

CLUSTER_UNIT = {}
for c, df in CONF_DFS.items():
    root = next(Path(s["root"]) for s in CONF_STATS if s["corpus"] == c)
    df["cluster"], CLUSTER_UNIT[c] = _cluster_ids(c, df, root)
    df["cluster"] = c + ":" + df["cluster"].astype(str)

# ---- exclusions exactly as pre-registered and as run in B: file-MD5 matches ----
print("\nHashing images (exact-duplicate and overlap checks, as in B) ...")
_pool_md5 = set(manifest["md5_file"].astype(str))
_seg_files = []
if SEG_META.get("root") and Path(SEG_META["root"]).is_dir():
    _seg_files = [p for p in Path(SEG_META["root"]).rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
_seg_md5 = {md5_bytes(p.read_bytes()) for p in _seg_files}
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
    if n_ex:
        kinds = df.loc[df.excluded != "", "excluded"].map(lambda r: r.split(" of ")[0]).value_counts().to_dict()
        print(f"  [{c}] file-MD5 exclusions (as in B): {n_ex} {kinds}")
    CONF_DFS[c] = df[df["excluded"] == ""].reset_index(drop=True)
    for st in CONF_STATS:
        if st["corpus"] == c:
            st["B_md5_excluded"] = n_ex
            st["B_set_n"], st["B_set_glaucoma"] = len(CONF_DFS[c]), int(CONF_DFS[c]["y"].sum())

# ---- NEW: near-duplicate removal (post hoc; the pre-registered result is kept as run) ----
print(f"\nNear-duplicate fingerprints (threshold cosine > {DUP_SIM}) ...")
FP = {c: fp_matrix(df["path"].tolist(), c) for c, df in CONF_DFS.items()}
_pool_src = []
if "src" in manifest.columns:
    _pool_src = [p for p in manifest["src"].astype(str).unique() if os.path.exists(p)]
if len(_pool_src) < 0.5 * manifest["md5_file"].nunique():
    print(f"  !! only {len(_pool_src)} original training images found on disk (attach the Sharmin dataset "
          f"as in v3); using the cached preprocessed views for the training-overlap check instead, which "
          f"catches fewer copies.")
    _pool_src = [p for p in manifest["gpath"].astype(str).unique() if os.path.exists(p)]
FP_POOL = fp_matrix(_pool_src, "training corpus")
FP_SEG = fp_matrix([str(p) for p in _seg_files], "segmenter corpus")

DUP_EXAMPLES, SIM_HIST = {}, []
_kept_fp = []                     # (corpus, E, Ef) of already de-duplicated corpora (priority order)
for c in [k for k in CORPORA if k in CONF_DFS]:
    df = CONF_DFS[c]; n = len(df); root = next(Path(s["root"]) for s in CONF_STATS if s["corpus"] == c)
    E = FP[c]
    S = fp_sim(E, E) if n else np.zeros((0, 0), np.float32)
    if n:
        np.fill_diagonal(S, -1.0)
    maxsim = S.max(1) if n > 1 else np.full(n, -1.0)
    dsu = DSU(n)
    n_fp_pairs = 0
    for i, j in np.argwhere(np.triu(S, 1) > DUP_SIM):           # tier 2: renamed copies
        dsu.union(int(i), int(j)); n_fp_pairs += 1
    stems_ = df["path"].map(lambda p: Path(p).stem.lower()).to_numpy()
    n_stem_pairs, n_stem_unconfirmed = 0, 0
    for st_, idx in pd.Series(np.arange(n)).groupby(stems_).groups.items():    # tier 1: same name
        idx = list(idx)
        for a_ in idx[1:]:
            if S[idx[0], a_] > STEM_SIM:
                dsu.union(int(idx[0]), int(a_)); n_stem_pairs += 1
            else:
                n_stem_unconfirmed += 1
    if n_stem_unconfirmed:
        print(f"  [{c}] {n_stem_unconfirmed} same-name pairs look like different photographs "
              f"(fingerprint <= {STEM_SIM}) and were kept apart")
    grp = np.array([dsu.find(i) for i in range(n)])
    reason = np.array([""] * n, dtype=object)
    leak = (fp_sim(E, FP_POOL).max(1) > DUP_SIM) if len(FP_POOL[0]) and n else np.zeros(n, bool)
    segl = (fp_sim(E, FP_SEG).max(1) > DUP_SIM) if len(FP_SEG[0]) and n else np.zeros(n, bool)
    cross = np.zeros(n, bool)
    for c2, E2, E2f in _kept_fp:
        if len(E2) and n:
            cross |= fp_sim(E, (E2, E2f)).max(1) > DUP_SIM
    reason[leak] = "near-duplicate of a training image"
    reason[(reason == "") & segl] = "near-duplicate of a segmenter-corpus image"
    reason[(reason == "") & cross] = "near-duplicate of an image in an earlier corpus"

    def _pref(i):
        rel = str(Path(df["path"].iloc[i]).relative_to(root)).lower()
        bad = sum(k in rel for k in ("square", "resiz", "small", "thumb", "preproc", "process", "aug",
                                      "enhanc", "clahe", "copy", "dup"))
        try:
            w, h = Image.open(df["path"].iloc[i]).size
        except Exception:
            w = h = 0
        return (bad, -(w * h), len(rel), rel)
    n_dup = n_conf = 0
    for g in np.unique(grp):
        mem = np.where(grp == g)[0]
        if len(mem) < 2:
            continue
        if df["y"].iloc[mem].nunique() > 1:
            for i in mem:
                if reason[i] == "": reason[i] = "near-duplicates with conflicting labels"; n_conf += 1
            continue
        keep = min(mem, key=_pref)
        for i in mem:
            if i != keep and reason[i] == "":
                reason[i] = f"near-duplicate of {Path(df['path'].iloc[keep]).name}"; n_dup += 1
    df["dup_group"], df["max_sim"], df["dedup_reason"] = grp, maxsim, reason
    df["keep"] = df["dedup_reason"] == ""
    CONF_DFS[c] = df
    keep_m = df["keep"].to_numpy()
    _kept_fp.append((c, E[0][keep_m], E[1][keep_m]))
    bins = [-1, 0.5, 0.7, 0.8, 0.9, DUP_SIM, 0.95, 1.01]
    h = np.histogram(maxsim, bins)[0]
    SIM_HIST.append(dict(corpus=c, **{f"max-sim {a:.2f}-{b:.2f}" if a > -1 else "max-sim < 0.50": int(k)
                                     for a, b, k in zip(bins[:-1], bins[1:], h)}))
    # borderline pairs for the eyeball check: just above and just below the threshold
    iu = np.argwhere(np.triu(np.ones_like(S, bool), 1)) if 1 < n <= 3500 else None
    if iu is not None and len(iu):
        sv = S[iu[:, 0], iu[:, 1]]; same = grp[iu[:, 0]] == grp[iu[:, 1]]
        above = iu[same][np.argsort(sv[same])][:3]           # least similar pairs merged as copies
        below = iu[~same][np.argsort(-sv[~same])][:3]        # most similar pairs kept apart
        DUP_EXAMPLES[c] = [(int(i), int(j), float(S[i, j]), "dup") for i, j in above] + \
                          [(int(i), int(j), float(S[i, j]), "kept") for i, j in below]
    for st in CONF_STATS:
        if st["corpus"] == c:
            d = df[df.keep]
            st.update(same_name_copy_pairs=n_stem_pairs, renamed_copy_pairs=n_fp_pairs,
                      near_dup_removed=n_dup, conflicting_dup_removed=n_conf,
                      cross_corpus_removed=int((reason == "near-duplicate of an image in an earlier corpus").sum()),
                      training_overlap_removed=int(leak.sum()), segmenter_overlap_removed=int(segl.sum()),
                      dedup_n=len(d), dedup_glaucoma=int(d["y"].sum()),
                      published_n=EXPECTED.get(c, (None, None))[0], published_glaucoma=EXPECTED.get(c, (None, None))[1],
                      unit=CLUSTER_UNIT[c], n_units=int(d["cluster"].nunique()))
    print(f"  [{c}] {n} -> {int(keep_m.sum())} after near-duplicate removal "
          f"({n_dup} copies, {n_conf} conflicting, {int(leak.sum())} training overlap, "
          f"{int(segl.sum())} segmenter overlap, {int(cross.sum())} cross-corpus)")

SIM_HIST = pd.DataFrame(SIM_HIST).set_index("corpus") if SIM_HIST else pd.DataFrame()
if len(SIM_HIST):
    print("\nEach image's highest similarity to any other image of its corpus (a clean gap between the "
          "low bins and the > 0.95 bin means the threshold separates copies from different eyes):")
    print(SIM_HIST.to_string()); SIM_HIST.to_csv(f"{CONF_TAB}/near_duplicate_similarity.csv")

if DUP_EXAMPLES:
    rows_ = [(c, e) for c, ex in DUP_EXAMPLES.items() for e in ex]
    fig, axes = plt.subplots(len(DUP_EXAMPLES), 12, figsize=(22, 2.1 * len(DUP_EXAMPLES)), squeeze=False)
    for r, (c, ex) in enumerate(DUP_EXAMPLES.items()):
        df = CONF_DFS[c]
        for k in range(6):
            for q in range(2):
                ax = axes[r][2 * k + q]; ax.axis("off")
                if k < len(ex):
                    i, j, sv, kind = ex[k]
                    im = Image.open(df["path"].iloc[(i, j)[q]]).convert("RGB"); im.thumbnail((200, 200))
                    ax.imshow(im)
                    if q == 0:
                        ax.set_title(f"{c} {'REMOVED' if kind == 'dup' else 'kept'} sim {sv:.3f}", fontsize=7,
                                     color="tab:red" if kind == "dup" else "tab:green", loc="left")
    fig.suptitle(f"Borderline pairs: the 3 least similar pairs merged as copies (red) and the 3 most similar pairs "
                 f"kept as different photographs (green). Same-name threshold {STEM_SIM}, renamed-copy threshold {DUP_SIM}",
                 fontweight="bold")
    plt.tight_layout(); fig.savefig(f"{CONF_FIG}/79_near_duplicate_pairs.png", dpi=110, bbox_inches="tight"); plt.show()

AUDIT = pd.DataFrame(CONF_STATS).set_index("corpus") if CONF_STATS else pd.DataFrame()
AUDIT.to_csv(f"{CONF_TAB}/data_audit.csv")
print("\n=== DATA AUDIT ===")
print(AUDIT.drop(columns=["root"], errors="ignore").to_string() if len(AUDIT) else "no corpus found")
for c, df in CONF_DFS.items():
    d = df[df.keep]; e = EXPECTED.get(c)
    if e and (abs(len(d) - e[0]) > 0.05 * e[0] or abs(int(d["y"].sum()) - e[1]) > 0.1 * e[1]):
        print(f"  !! {c}: {len(d)} images / {int(d['y'].sum())} glaucoma after de-duplication, published "
              f"{e[0]} / {e[1]}. Look at the folder inventory above before trusting this corpus.")
    _cat = lambda r: r if (r.startswith("near-duplicate of a") or r.startswith("near-duplicate of an")
                           or "conflicting" in r) else "copy of another image of this corpus"
    print(f"  [{c}] removed: {df.loc[~df.keep, 'dedup_reason'].map(_cat).value_counts().to_dict()}")

# ---- sample grid of the images that are analysed (does every corpus look like fundus photographs?) ----
if CONF_DFS:
    fig, axes = plt.subplots(len(CONF_DFS), 8, figsize=(17, 2.3 * len(CONF_DFS)), squeeze=False)
    for r, (c, df) in enumerate(CONF_DFS.items()):
        d = df[df.keep]
        pick = pd.concat([d[d.y == 1].sample(min(4, int((d.y == 1).sum())), random_state=0),
                          d[d.y == 0].sample(min(4, int((d.y == 0).sum())), random_state=0)])
        for k, ax in enumerate(axes[r]):
            ax.axis("off")
            if k < len(pick):
                im = Image.open(pick["path"].iloc[k]).convert("RGB"); im.thumbnail((256, 256))
                ax.imshow(im); ax.set_title(f"{c} | {'glaucoma' if pick['y'].iloc[k] else 'normal'}", fontsize=8)
    plt.tight_layout(); fig.savefig(f"{CONF_FIG}/70_sample_grid.png", dpi=120, bbox_inches="tight"); plt.show()

ASRUN_DFS = CONF_DFS                      # the B image set; column `keep` marks the de-duplicated subset
PRIMARY_OK = PREREG["primary_corpus"] in CONF_DFS
print("\nPrimary corpus available:", PRIMARY_OK)


# %%
# == Phase 17.2 - inference and every analysis of the headline model ======================
# Base seed = the frozen bundle exactly (bundle temperatures and combiners), as in B. Other seeds
# use temperatures fitted on internal validation. Every threshold is set on internal validation
# or read off a ROC curve and labelled as such; nothing is tuned on an external image, except in
# the clearly marked site-recalibration analysis (17.2h), which uses a few target normals.
from scipy.stats import rankdata

# ---- the functions of the pre-registered analysis, verbatim from notebook B ----
def gscore(P9):
    return P9[:, G_IDX] / np.clip(P9[:, G_IDX] + P9[:, H_IDX], 1e-12, None)

def gscore3(S3):
    return S3[:, TRI_G] / np.clip(S3[:, TRI_G] + S3[:, TRI_H], 1e-12, None)

def _auc(y, s):
    r = rankdata(s); n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))

def bin_stats(y, s, P9=None, thr=0.5):
    pred = s > thr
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

# ---- resampling that respects patients (PAPILA: both eyes of a patient move together) ----
def _has_clusters(cl):
    return cl is not None and len(set(cl)) < len(cl)

def resample_idx(y, cl, B, seed):
    rng = np.random.default_rng(seed)
    if not _has_clusters(cl):
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        for _ in range(B):
            yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        return
    codes = pd.factorize(np.asarray(cl))[0]
    groups = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    gpos = np.array([y[g].any() for g in groups]); A, N = np.where(gpos)[0], np.where(~gpos)[0]
    for _ in range(B):
        pick = np.concatenate([rng.choice(A, len(A)), rng.choice(N, len(N))])
        yield np.concatenate([groups[k] for k in pick])

def contrast(y, s_a, s_b, cl=None, B=None, seed=2026):
    """Paired bootstrap of (a - b) in balanced accuracy and AUC; B's exact function when every
    image is its own patient, a patient-level bootstrap otherwise."""
    if not _has_clusters(cl):
        return dict(boot_contrast(y, s_a, s_b, B=B, seed=seed), unit="image")
    B = B or CONF_CFG["bootstrap_B"]
    def bal(s, idx):
        yy, p = y[idx], s[idx] > 0.5
        return (p[yy == 1].mean() + (~p[yy == 0]).mean()) / 2
    full = np.arange(len(y))
    d_bal = bal(s_a, full) - bal(s_b, full); d_auc = _auc(y, s_a) - _auc(y, s_b)
    bb, ba = [], []
    for idx in resample_idx(y, cl, B, seed):
        bb.append(bal(s_a, idx) - bal(s_b, idx)); ba.append(_auc(y[idx], s_a[idx]) - _auc(y[idx], s_b[idx]))
    bb, ba = np.array(bb), np.array(ba)
    p_two = lambda v: float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
    return dict(d_bal=float(d_bal), bal_lo=float(np.percentile(bb, 2.5)), bal_hi=float(np.percentile(bb, 97.5)),
                p_bal=p_two(bb), d_auc=float(d_auc), auc_lo=float(np.percentile(ba, 2.5)),
                auc_hi=float(np.percentile(ba, 97.5)), p_auc=p_two(ba), unit="patient")

def holm(pvals):
    """Holm step-down adjusted p-values for a dict {key: p}."""
    keys = sorted(pvals, key=lambda k: pvals[k]); m = len(keys); run, out = 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k])); out[k] = run
    return out

# ---- 17.2a  inference -----------------------------------------------------------------
HL_V, HL_Y, HL_KEEP, HL_CL, HL_PATH, HL_PART = {}, {}, {}, {}, {}, {}
for c, df in ASRUN_DFS.items():
    print(f"\nPreprocessing {c} ({len(df)} images, the B set) with the bundle segmenter ...")
    V = ext_views(df, f"hl_{c.lower()}")
    ok = V["ok"]
    HL_V[c] = V
    HL_Y[c] = df["y"].to_numpy()[ok]; HL_KEEP[c] = df["keep"].to_numpy()[ok].astype(bool)
    HL_CL[c] = df["cluster"].astype(str).to_numpy()[ok]; HL_PATH[c] = df["path"].to_numpy()[ok]
    HL_PART[c] = df["part"].to_numpy()[ok]

HL_SEEDS = [BASE_SEED] + [s for s in SEEDS_AVAILABLE if s != BASE_SEED]
VARS_AVAIL = [v for v in SPEC_VARIANTS if v != "full" and all(
    has_variant(v, s) and os.path.exists(f"{seed_dir(s)}/{var_tag(v)}_best.pt") for s in HL_SEEDS)]
HL_VARIANTS = ["full"] + VARS_AVAIL
print("\nSeeds:", HL_SEEDS, "| specialist variants (mechanism analysis):", VARS_AVAIL or "none")

BUNDLE_TEMPS = {t: EXT_BUNDLE["experts"][t]["temperature"] for t in MODEL_TAGS}
BUNDLE_TEMPS["spec::full"] = EXT_BUNDLE["specialist"]["temperature"]
BASELINE, HEADLINE = PREREG["baseline"], PREREG["contender"]
GATED = f"ENSEMBLE - {ANAT_GATED}"
SPEC = "Disc specialist alone"
LOGIT, STACK = "ENSEMBLE - Logit mean", "ENSEMBLE - Meta-stack (logistic)"
NOCDR = "mix | no_cdr_feats"
NICE = {BASELINE: "Equal vote (baseline)", HEADLINE: "Headline: ensemble + disc specialist (50/50)",
        SPEC: "Disc specialist alone", GATED: "Learned anatomy gate", LOGIT: "Logit mean",
        STACK: "Meta-stack", NOCDR: "Headline without the CDR-feature input"}

POST, S3, INT = {}, {}, {}
for s in HL_SEEDS:
    R = seed_posteriors(s, HL_VARIANTS, ext=HL_V, temps_override=BUNDLE_TEMPS if s == BASE_SEED else None)
    gates = None if s == BASE_SEED else fit_gates(R, ["full"])
    for sp in ("val", "test"):
        eq = R["eq"][sp]; b = tri_split(eq); s3 = R["s3"]["full"][sp]
        INT[(s, sp)] = {BASELINE: eq, HEADLINE: apply_triangle(eq, 0.5 * b + 0.5 * s3), "__spec__": s3}
    for c in HL_V:
        eq = R["eq"][c]; b = tri_split(eq); Z = R["Z"][c]
        M = {BASELINE: eq, HEADLINE: apply_triangle(eq, 0.5 * b + 0.5 * R["s3"]["full"][c])}
        if s == BASE_SEED:
            comb = bundle_combiners(EXT_BUNDLE, {t: R["solo"][c][t] for t in EXT_BUNDLE["ensemble_tags"]},
                                    R["s3"]["full"][c], Z)
            comb = {f"ENSEMBLE - {k}": v for k, v in comb.items()}
            assert np.allclose(comb[BASELINE], eq, atol=1e-6), "bundle equal vote != recomputed equal vote"
            if not np.allclose(comb[HEADLINE], M[HEADLINE], atol=1e-5):
                print(f"  note [{c}]: bundle fixed mix differs from the recomputed one by "
                      f"{np.abs(comb[HEADLINE] - M[HEADLINE]).max():.2e}; the bundle's is used (as in B)")
            M.update(comb)
        else:
            g = gates[("ens+spec+CDR", "full")]
            M[GATED] = apply_triangle(eq, _gate_q(g, _gate_X("ens+spec+CDR", b, R["s3"]["full"][c], Z)))
        for t in MODEL_TAGS:
            M[f"{t} (solo, TTA)"] = R["solo"][c][t]
        for v in VARS_AVAIL:
            M[f"mix | {v}"] = apply_triangle(eq, 0.5 * b + 0.5 * R["s3"][v][c])
        POST[(s, c)] = M
        S3[(s, c)] = {v: R["s3"][v][c] for v in HL_VARIANTS}
    del R

def score(s, c, name):
    if name == SPEC:
        return gscore3(S3[(s, c)]["full"])
    if name.startswith("spec alone | "):
        return gscore3(S3[(s, c)][name.split(" | ", 1)[1]])
    return gscore(POST[(s, c)][name])

def ysel(c, dedup=True):
    return HL_KEEP[c] if dedup else np.ones(len(HL_Y[c]), bool)

CORP = [c for c in CORPORA if c in HL_V]
PRIMARY = PREREG["primary_corpus"]
SECONDARY = [c for c in CORP if c != PRIMARY]

# ---- 17.2b  the pre-registered primary contrast: as run in B, and after de-duplication ----
B_REPORTED = dict(d_bal=0.0392, bal_lo=0.0292, bal_hi=0.0483)    # notebook B's CONFIRMATORY_RESULTS.md
PRIM_ROWS = []
if PRIMARY_OK:
    for lab, dd in [("pre-registered exclusions only (file MD5)", False), ("after near-duplicate removal (post hoc)", True)]:
        m = ysel(PRIMARY, dd); y = HL_Y[PRIMARY][m]
        r = boot_contrast(y, score(BASE_SEED, PRIMARY, HEADLINE)[m], score(BASE_SEED, PRIMARY, BASELINE)[m])
        PRIM_ROWS.append(dict(analysis=lab, n=len(y), n_glaucoma=int(y.sum()), **r,
                              verdict_rule="lower CI bound > 0", passes=bool(r["bal_lo"] > 0)))
PRIM_TBL = pd.DataFrame(PRIM_ROWS).set_index("analysis") if PRIM_ROWS else pd.DataFrame()
if len(PRIM_TBL):
    print("\n=== Pre-registered primary contrast (REFUGE, frozen bundle) ===")
    print(PRIM_TBL.round(4).to_string())
    a = PRIM_TBL.iloc[0]
    print(f"  reproduction check vs notebook B: this run {a['d_bal']:+.4f} [{a['bal_lo']:+.4f}, {a['bal_hi']:+.4f}]"
          f" | B reported {B_REPORTED['d_bal']:+.4f} [{B_REPORTED['bal_lo']:+.4f}, {B_REPORTED['bal_hi']:+.4f}]")

# ---- 17.2c  main table and contrasts on the de-duplicated corpora (base seed) ----
MAIN_METHODS = [BASELINE, HEADLINE, SPEC]
SUPP_METHODS = [GATED, LOGIT, STACK] + ([NOCDR] if "no_cdr_feats" in VARS_AVAIL else []) + \
               [f"{t} (solo, TTA)" for t in MODEL_TAGS]
MAIN_ROWS = []
for c in CORP:
    m = ysel(c); y = HL_Y[c][m]
    for nm in MAIN_METHODS + SUPP_METHODS:
        if nm != SPEC and nm not in POST[(BASE_SEED, c)]:
            continue
        P9 = None if nm == SPEC else POST[(BASE_SEED, c)][nm][m]
        MAIN_ROWS.append(dict(corpus=c, method=NICE.get(nm, nm), main=nm in MAIN_METHODS,
                              **bin_stats(y, score(BASE_SEED, c, nm)[m], P9)))
MAIN_TBL = pd.DataFrame(MAIN_ROWS).set_index(["corpus", "method"])

CONTRASTS = [("Headline vs equal vote", HEADLINE, BASELINE, True),
             ("Disc specialist alone vs equal vote", SPEC, BASELINE, True),
             ("Disc specialist alone vs headline", SPEC, HEADLINE, True),
             ("Learned gate vs equal vote", GATED, BASELINE, False),
             ("Logit mean vs equal vote", LOGIT, BASELINE, False),
             ("Meta-stack vs equal vote", STACK, BASELINE, False)] + \
            ([("Headline without CDR input vs equal vote", NOCDR, BASELINE, False)] if "no_cdr_feats" in VARS_AVAIL else [])
CON_ROWS = []
for c in CORP:
    m = ysel(c); y = HL_Y[c][m]; cl = HL_CL[c][m]
    for lab, a, b_, main in CONTRASTS:
        if (a != SPEC and a not in POST[(BASE_SEED, c)]) or (b_ != SPEC and b_ not in POST[(BASE_SEED, c)]):
            continue
        r = contrast(y, score(BASE_SEED, c, a)[m], score(BASE_SEED, c, b_)[m], cl,
                     B=CONF_CFG["bootstrap_B"] if main else 2000)
        CON_ROWS.append(dict(corpus=c, contrast=lab, main=main, **r))
CON_TBL = pd.DataFrame(CON_ROWS)
if len(CON_TBL):
    sec = CON_TBL[(CON_TBL.contrast == "Headline vs equal vote") & (CON_TBL.corpus != PRIMARY)]
    if len(sec):
        adj = holm({i: sec.loc[i, "p_bal"] for i in sec.index})
        CON_TBL.loc[list(adj), "p_bal_Holm_secondary"] = pd.Series(adj)
    CON_TBL = CON_TBL.set_index(["corpus", "contrast"])

# ---- 17.2d  every training seed (de-duplicated) ----
SEED_ROWS = []
for c in CORP:
    m = ysel(c); y = HL_Y[c][m]
    for s in HL_SEEDS:
        for lab, a in [("headline", HEADLINE), ("disc specialist alone", SPEC)]:
            sa, sb = score(s, c, a)[m], score(s, c, BASELINE)[m]
            SEED_ROWS.append(dict(corpus=c, seed=s, method=lab,
                                  d_bal=bin_stats(y, sa)["balanced_acc"] - bin_stats(y, sb)["balanced_acc"],
                                  d_auc=_auc(y, sa) - _auc(y, sb)))
SEED_LONG = pd.DataFrame(SEED_ROWS)
SEED_TBL = SEED_LONG.pivot_table(index=["method", "corpus"], columns="seed", values="d_bal").round(4)
SEED_TBL["mean"] = SEED_TBL[HL_SEEDS].mean(1).round(4)
SEED_TBL["> 0 in every seed"] = (SEED_TBL[HL_SEEDS] > 0).all(1)

# ---- 17.2e  mechanism on the glaucoma corpora (fixed 50/50 mix with each specialist variant) ----
MECH_ROWS = []
for c in CORP:
    m = ysel(c); y = HL_Y[c][m]
    for s in HL_SEEDS:
        sb = score(s, c, BASELINE)[m]
        for v in HL_VARIANTS:
            sa = score(s, c, HEADLINE if v == "full" else f"mix | {v}")[m]
            MECH_ROWS.append(dict(corpus=c, seed=s, variant=v,
                                  d_bal=bin_stats(y, sa)["balanced_acc"] - bin_stats(y, sb)["balanced_acc"],
                                  d_auc=_auc(y, sa) - _auc(y, sb)))
MECH_LONG = pd.DataFrame(MECH_ROWS)
MECH_TBL = None
if len(VARS_AVAIL):
    g = MECH_LONG.groupby(["variant", "corpus"])
    MECH_TBL = pd.concat([g["d_bal"].mean().unstack("corpus").add_prefix("bal-acc gain | "),
                          g["d_auc"].mean().unstack("corpus").add_prefix("AUC gain | ")], axis=1)
    MECH_TBL["bal-acc gain | mean over corpora"] = g["d_bal"].mean().unstack("corpus")[CORP].mean(1)
    MECH_TBL["> 0 in every seed and corpus"] = MECH_LONG.groupby("variant")["d_bal"].apply(lambda v: bool((v > 0).all()))
    MECH_TBL.insert(0, "input", [SPEC_VARIANTS[v]["what"] for v in MECH_TBL.index])
    MECH_TBL = MECH_TBL.reindex([v for v in SPEC_VARIANTS if v in MECH_TBL.index])

# ---- 17.2f  operating points ----------------------------------------------------------
# (i) the pre-registered rule P(G) > P(H); (ii) a threshold set on INTERNAL validation for 90%
# specificity there, applied unchanged to every external corpus (a deployable threshold);
# (iii) sensitivity at a fixed specificity read off each corpus's own ROC curve (descriptive,
# the way glaucoma screening results are usually compared; not a deployable threshold).
OP_METHODS = [BASELINE, HEADLINE, SPEC]
SPEC_TARGETS, SENS_TARGET, VAL_SPEC = [0.85, 0.90, 0.95], 0.90, 0.90
yv, yt = val_true, test_true
def _int_score(s, sp, name):
    d = INT[(s, sp)]
    return gscore3(d["__spec__"]) if name == SPEC else gscore(d[name])
VAL_THR = {}
for nm in OP_METHODS:
    sv = _int_score(BASE_SEED, "val", nm)
    VAL_THR[nm] = float(np.quantile(sv[yv == H_IDX], VAL_SPEC))

def sens_at_spec(y, s, t):
    thr = np.quantile(s[y == 0], t); return float((s[y == 1] > thr).mean())

def spec_at_sens(y, s, t):
    thr = np.quantile(s[y == 1], 1 - t); return float((s[y == 0] <= thr).mean())

OP_ROWS, ROCREAD_ROWS = [], []
gh = np.isin(yt, [G_IDX, H_IDX]); y_int = (yt[gh] == G_IDX).astype(int)
for nm in OP_METHODS:                                   # internal test reference
    s_int = _int_score(BASE_SEED, "test", nm)[gh]
    for rule, thr in [("pre-registered P(G) > P(H)", 0.5), (f"internal-validation threshold ({VAL_SPEC:.0%} spec)", VAL_THR[nm])]:
        OP_ROWS.append(dict(corpus="Internal test", method=NICE[nm], rule=rule, threshold=thr,
                            **{k: v for k, v in bin_stats(y_int, s_int, thr=thr).items() if k != "auc"}))
for c in CORP:
    m = ysel(c); y = HL_Y[c][m]; cl = HL_CL[c][m]
    for nm in OP_METHODS:
        sc = score(BASE_SEED, c, nm)[m]
        for rule, thr in [("pre-registered P(G) > P(H)", 0.5), (f"internal-validation threshold ({VAL_SPEC:.0%} spec)", VAL_THR[nm])]:
            OP_ROWS.append(dict(corpus=c, method=NICE[nm], rule=rule, threshold=thr,
                                **{k: v for k, v in bin_stats(y, sc, thr=thr).items() if k != "auc"}))
    # ROC-read points with bootstrap CIs, and the paired difference to the equal vote
    S_ = {nm: score(BASE_SEED, c, nm)[m] for nm in OP_METHODS}
    pt = {(nm, k): [] for nm in OP_METHODS for k in [f"sens@spec{t:.2f}" for t in SPEC_TARGETS] + [f"spec@sens{SENS_TARGET:.2f}"]}
    for idx in resample_idx(y, cl, 2000, 7):
        yy = y[idx]
        for nm in OP_METHODS:
            ss = S_[nm][idx]
            for t in SPEC_TARGETS:
                pt[(nm, f"sens@spec{t:.2f}")].append(sens_at_spec(yy, ss, t))
            pt[(nm, f"spec@sens{SENS_TARGET:.2f}")].append(spec_at_sens(yy, ss, SENS_TARGET))
    for nm in OP_METHODS:
        for k in [f"sens@spec{t:.2f}" for t in SPEC_TARGETS] + [f"spec@sens{SENS_TARGET:.2f}"]:
            t = float(k[-4:]); f = sens_at_spec if k.startswith("sens") else spec_at_sens
            est = f(y, S_[nm], t); bs = np.array(pt[(nm, k)])
            row = dict(corpus=c, method=NICE[nm], point=k, value=est,
                       lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
            if nm != BASELINE:
                d = bs - np.array(pt[(BASELINE, k)])
                row.update(diff_vs_equal_vote=est - f(y, S_[BASELINE], t),
                           diff_lo=float(np.percentile(d, 2.5)), diff_hi=float(np.percentile(d, 97.5)))
            ROCREAD_ROWS.append(row)
OP_TBL = pd.DataFrame(OP_ROWS).set_index(["corpus", "method", "rule"])
ROCREAD_TBL = pd.DataFrame(ROCREAD_ROWS)

# ---- 17.2g  calibration and the over-calling of glaucoma --------------------------------
def ece(y, s, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        k = (s >= a) & ((s < b) if b < 1 else (s <= b))
        if k.any():
            e += k.mean() * abs(y[k].mean() - s[k].mean())
    return float(e)

CAL_ROWS = []
for c in ["Internal test"] + CORP:
    for nm in OP_METHODS:
        if c == "Internal test":
            y, s_ = y_int, _int_score(BASE_SEED, "test", nm)[gh]
        else:
            m = ysel(c); y, s_ = HL_Y[c][m], score(BASE_SEED, c, nm)[m]
        CAL_ROWS.append(dict(corpus=c, method=NICE[nm], prevalence=float(y.mean()), mean_score=float(s_.mean()),
                             mean_score_normals=float(s_[y == 0].mean()), mean_score_glaucoma=float(s_[y == 1].mean()),
                             ECE=ece(y, s_), Brier=float(np.mean((s_ - y) ** 2)), auc=_auc(y, s_)))
CAL_TBL = pd.DataFrame(CAL_ROWS).set_index(["corpus", "method"])

# ---- 17.2h  EXPLORATORY: how many normal images from a new site fix the threshold? ---------
# The threshold is set at the 90th percentile of k randomly drawn NORMAL images of the target
# corpus and the remaining images are scored; 500 draws. No glaucoma image is needed.
RECAL_KS, RECAL_DRAWS, RECAL_SPEC = [10, 25, 50, 100], 500, 0.90
RECAL_ROWS = []
rng_ = np.random.default_rng(11)
for c in CORP:
    m = ysel(c); y = HL_Y[c][m]; neg = np.where(y == 0)[0]
    for nm in OP_METHODS:
        sc = score(BASE_SEED, c, nm)[m]
        for k in RECAL_KS:
            if len(neg) < k + 30:
                continue
            se, sp_ = [], []
            for _ in range(RECAL_DRAWS):
                cal = rng_.choice(neg, k, replace=False); rest = np.setdiff1d(np.arange(len(y)), cal)
                thr = np.quantile(sc[cal], RECAL_SPEC); p = sc[rest] > thr; yr = y[rest]
                se.append(p[yr == 1].mean()); sp_.append((~p[yr == 0]).mean())
            se, sp_ = np.array(se), np.array(sp_)
            RECAL_ROWS.append(dict(corpus=c, method=NICE[nm], k_normals=k,
                                   sensitivity=se.mean(), sens_lo=np.percentile(se, 2.5), sens_hi=np.percentile(se, 97.5),
                                   specificity=sp_.mean(), spec_lo=np.percentile(sp_, 2.5), spec_hi=np.percentile(sp_, 97.5),
                                   balanced_acc=((se + sp_) / 2).mean()))
RECAL_TBL = pd.DataFrame(RECAL_ROWS).set_index(["corpus", "method", "k_normals"]) if RECAL_ROWS else None

# ---- 17.2i  internal test: the headline costs nothing on the source data (every seed) ----
INT_ROWS = []
tri_m = np.isin(yt, TRI); y3t = np.array([TRI_MAP[int(v)] for v in yt[tri_m]])
for s in HL_SEEDS:
    d = INT[(s, "test")]
    for nm in [BASELINE, HEADLINE]:
        P = d[nm]
        INT_ROWS.append(dict(seed=s, method=NICE[nm], acc_9way=accuracy_score(yt, P.argmax(1)),
                             macro_f1_9way=f1_score(yt, P.argmax(1), average="macro", zero_division=0),
                             triangle_acc=accuracy_score(y3t, P[tri_m][:, TRI].argmax(1)),
                             glaucoma_vs_healthy_auc=_auc(y_int, gscore(P)[gh])))
    INT_ROWS.append(dict(seed=s, method=NICE[SPEC], acc_9way=np.nan, macro_f1_9way=np.nan,
                         triangle_acc=accuracy_score(y3t, d["__spec__"][tri_m].argmax(1)),
                         glaucoma_vs_healthy_auc=_auc(y_int, gscore3(d["__spec__"])[gh])))
INT_LONG = pd.DataFrame(INT_ROWS)
INT_TBL = INT_LONG.groupby("method").agg(["mean", "std"]).drop(columns="seed", level=0).round(4)

# ---- save ----------------------------------------------------------------------------------
for nm, t in [("primary_contrast", PRIM_TBL), ("main_dedup", MAIN_TBL), ("contrasts_dedup", CON_TBL),
              ("seeds_dedup", SEED_TBL), ("mechanism_dedup", MECH_TBL), ("operating_points", OP_TBL),
              ("roc_read_points", ROCREAD_TBL), ("calibration", CAL_TBL), ("site_recalibration", RECAL_TBL),
              ("internal_test", INT_TBL)]:
    if t is not None and len(t):
        t.to_csv(f"{CONF_TAB}/{nm}.csv")
per_img = []
for c in CORP:
    d = pd.DataFrame(dict(corpus=c, path=HL_PATH[c], y=HL_Y[c], part=HL_PART[c], patient=HL_CL[c],
                          kept_after_dedup=HL_KEEP[c]))
    for s in HL_SEEDS:
        for nm in [BASELINE, HEADLINE, SPEC]:
            d[f"score_s{s} | {NICE[nm]}"] = score(s, c, nm)
    per_img.append(d)
if per_img:
    pd.concat(per_img).to_csv(f"{CONF_TAB}/per_image_scores.csv", index=False)

pd.set_option("display.width", 250)
print("\n=== Main table, de-duplicated corpora (frozen bundle) ==="); print(MAIN_TBL.round(4).to_string())
print("\n=== Contrasts, de-duplicated ==="); print(CON_TBL.round(4).to_string())
print("\n=== Every seed (gain in balanced accuracy over the equal vote) ==="); print(SEED_TBL.to_string())
if MECH_TBL is not None:
    print("\n=== Mechanism (fixed 50/50 mix with each specialist variant; mean over seeds) ===")
    print(MECH_TBL.drop(columns="input").round(4).to_string())
print("\n=== Operating points ==="); print(OP_TBL.round(4).to_string())
print("\n=== Calibration ==="); print(CAL_TBL.round(4).to_string())
if RECAL_TBL is not None:
    print("\n=== EXPLORATORY site recalibration ==="); print(RECAL_TBL.round(4).to_string())
print("\n=== Internal test (mean, sd over seeds) ==="); print(INT_TBL.to_string())


# %%
# == Phase 17.3 - figures and HEADLINE_RESULTS.md ======================================
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve as _roc
HFIG = {}
COL = {BASELINE: "#7f7f7f", HEADLINE: "#1f5fa8", SPEC: "#d1792b"}
def _save(key, fname, fig):
    HFIG[key] = f"{CONF_FIG}/{fname}"; fig.savefig(HFIG[key], dpi=170, bbox_inches="tight"); plt.show()

# ---- 80 the headline architecture --------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 5.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")
def _box(x, y, w, h, txt, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec="#333", lw=1.1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.6, wrap=True)
def _arr(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3, color="#333"))
_spec_name = SPECIALIST_SPEC["timm_name"][0] if isinstance(SPECIALIST_SPEC["timm_name"], (list, tuple)) else SPECIALIST_SPEC["timm_name"]
_box(0.1, 2.1, 1.7, 1.0, "Colour fundus\nphotograph", "#eeeeee")
_box(2.2, 2.1, 1.9, 1.0, "Fundus crop +\nenhancement\n(same as training)", "#eeeeee")
_box(4.6, 3.45, 3.3, 1.35, "Three calibrated CNN experts\n" + ", ".join(MODEL_TAGS) +
     "\n(temperature-scaled) -> equal soft vote\n9-class posterior", "#dce8f6")
_box(4.6, 0.25, 1.6, 1.45, "Disc/cup\nsegmenter\n(trained on\nDrishti-GS)", "#fbe5d0")
_box(6.45, 0.25, 1.9, 1.45, "Disc-centred view\nluminance + vessel map\n+ disc/cup map\n(+ CDR features)", "#fbe5d0")
_box(8.6, 0.25, 1.6, 1.45, f"Disc specialist\n{_spec_name}\nGlaucoma / Healthy\n/ Myopia", "#fbe5d0")
_box(8.6, 2.35, 2.3, 1.2, "Triangle re-division\nG/H/M mass kept; split =\n50% ensemble + 50% specialist", "#e3f1e0")
_box(11.2, 2.35, 1.7, 1.2, "Final 9-class\nposterior\n(other classes\nunchanged)", "#e3f1e0")
_arr(1.8, 2.6, 2.2, 2.6); _arr(4.1, 2.8, 4.6, 4.0); _arr(4.1, 2.4, 4.6, 1.0)
_arr(6.2, 1.0, 6.45, 1.0); _arr(8.35, 1.0, 8.6, 1.0); _arr(9.4, 1.7, 9.6, 2.35)
_arr(7.9, 4.1, 9.3, 3.55); _arr(10.9, 2.95, 11.2, 2.95)
ax.text(0.1, 5.0, "Headline model: calibrated multi-disease ensemble + segmentation-guided disc specialist (fixed 50/50)",
        fontsize=11, fontweight="bold")
ax.text(4.6, 1.85, "anatomy branch (acts only inside the Glaucoma / Healthy / Myopia triangle)", fontsize=7.5, style="italic")
_save("arch", "80_headline_architecture.png", fig)

# ---- 81 forest: pre-registered contrast and replications ----------------------------------
fr = []
for lab, r in PRIM_TBL.iterrows():
    fr.append((f"REFUGE - {lab}", r.d_bal, r.bal_lo, r.bal_hi, "#b22222" if "pre-registered" in lab else "#1f5fa8"))
if len(CON_TBL):
    for (c, con), r in CON_TBL.iterrows():
        if c != PRIMARY and con == "Headline vs equal vote":
            fr.append((f"{c} - headline vs equal vote", r.d_bal, r.bal_lo, r.bal_hi, "#1f5fa8"))
    for (c, con), r in CON_TBL.iterrows():
        if con == "Disc specialist alone vs equal vote":
            fr.append((f"{c} - disc specialist alone vs equal vote", r.d_bal, r.bal_lo, r.bal_hi, "#d1792b"))
if fr:
    fig, ax = plt.subplots(figsize=(9, 0.48 * len(fr) + 1.4))
    for k, (lab, d, lo, hi, col) in enumerate(fr):
        ax.errorbar(d, k, xerr=[[d - lo], [hi - d]], fmt="o", color=col, capsize=3, ms=6)
    ax.axvline(0, color="black", lw=0.8); ax.set_yticks(range(len(fr))); ax.set_yticklabels([f[0] for f in fr], fontsize=8.5)
    ax.invert_yaxis(); ax.set_xlabel("difference in balanced accuracy vs the equal vote (95% bootstrap CI)")
    ax.set_title("Red: the pre-registered test as run. Blue: headline model, de-duplicated corpora. Orange: specialist alone",
                 fontsize=9, fontweight="bold")
    plt.tight_layout(); _save("forest", "81_forest.png", fig)

# ---- 82 ROC with operating points (de-duplicated) ---------------------------------------
if CORP:
    fig, axes = plt.subplots(1, len(CORP), figsize=(4.6 * len(CORP), 4.4), squeeze=False)
    for ax, c in zip(axes[0], CORP):
        m = ysel(c); y = HL_Y[c][m]
        for nm in OP_METHODS:
            sc = score(BASE_SEED, c, nm)[m]; fpr, tpr, _ = _roc(y, sc)
            ax.plot(fpr, tpr, lw=1.7, color=COL[nm], label=f"{NICE[nm].split(':')[0]} (AUC {_auc(y, sc):.3f})")
            for thr, mk in [(0.5, "o"), (VAL_THR[nm], "s")]:
                p = sc > thr
                ax.plot(1 - (~p[y == 0]).mean(), p[y == 1].mean(), mk, ms=7, color=COL[nm], mec="black", mew=0.6)
        ax.plot([0, 1], [0, 1], "k:", lw=0.7)
        ax.set_title(f"{c} (n={len(y)}, {int(y.sum())} glaucoma)", fontweight="bold")
        ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity"); ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Glaucoma vs normal on unseen cameras (circle = pre-registered rule, square = threshold set on internal "
                 "validation for 90% specificity)", fontsize=10, fontweight="bold")
    plt.tight_layout(); _save("roc", "82_roc_operating_points.png", fig)

# ---- 83 why glaucoma is over-called: the normal images' scores shift upwards ---------------
panels = [("Internal test", y_int, _int_score(BASE_SEED, "test", HEADLINE)[gh])] + \
         [(c, HL_Y[c][ysel(c)], score(BASE_SEED, c, HEADLINE)[ysel(c)]) for c in CORP]
fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.3), squeeze=False, sharey=False)
for ax, (c, y, sc) in zip(axes[0], panels):
    bins_ = np.linspace(0, 1, 26)
    ax.hist(sc[y == 0], bins_, density=True, alpha=0.6, color="#2ca02c", label="normal")
    ax.hist(sc[y == 1], bins_, density=True, alpha=0.6, color="#d62728", label="glaucoma")
    ax.axvline(0.5, color="black", lw=0.9, ls="--"); ax.axvline(VAL_THR[HEADLINE], color="black", lw=0.9, ls=":")
    ax.set_title(f"{c}\nnormals called glaucoma: {np.mean(sc[y == 0] > 0.5):.0%}", fontsize=9, fontweight="bold")
    ax.set_xlabel("P(glaucoma) / (P(glaucoma) + P(healthy))"); ax.set_yticks([])
axes[0][0].legend(fontsize=7)
fig.suptitle("Headline model: glaucoma scores of normal and glaucoma eyes, internal test vs new cameras (dashed = "
             "pre-registered rule, dotted = internal-validation threshold)", fontsize=10, fontweight="bold")
plt.tight_layout(); _save("shift", "83_score_shift.png", fig)

# ---- 84 reliability diagrams ---------------------------------------------------------------
fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4), squeeze=False)
for ax, (c, _, _) in zip(axes[0], panels):
    for nm in [BASELINE, HEADLINE]:
        if c == "Internal test":
            y, sc = y_int, _int_score(BASE_SEED, "test", nm)[gh]
        else:
            y, sc = HL_Y[c][ysel(c)], score(BASE_SEED, c, nm)[ysel(c)]
        e = np.linspace(0, 1, 11); mids, obs = [], []
        for a, b in zip(e[:-1], e[1:]):
            k = (sc >= a) & ((sc < b) if b < 1 else (sc <= b))
            if k.sum() >= 5:
                mids.append(sc[k].mean()); obs.append(y[k].mean())
        ax.plot(mids, obs, "-o", ms=3.5, color=COL[nm], label=f"{NICE[nm].split(':')[0]} (ECE {ece(y, sc):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8); ax.set_title(c, fontsize=9, fontweight="bold")
    ax.set_xlabel("predicted glaucoma score"); ax.set_ylabel("observed glaucoma fraction"); ax.legend(fontsize=6.5)
fig.suptitle("Calibration of the glaucoma-vs-normal score", fontsize=10, fontweight="bold")
plt.tight_layout(); _save("calib", "84_reliability.png", fig)

# ---- 85 exploratory site recalibration ---------------------------------------------------
if RECAL_TBL is not None:
    rc = RECAL_TBL.reset_index(); cs = [c for c in CORP if c in set(rc.corpus)]
    fig, axes = plt.subplots(1, len(cs), figsize=(4.2 * len(cs), 3.5), squeeze=False)
    for ax, c in zip(axes[0], cs):
        for nm in OP_METHODS:
            d = rc[(rc.corpus == c) & (rc.method == NICE[nm])]
            ax.plot(d.k_normals, d.specificity, "-o", color=COL[nm], ms=4, label=f"{NICE[nm].split(':')[0]} spec")
            ax.plot(d.k_normals, d.sensitivity, "--s", color=COL[nm], ms=4, label=f"{NICE[nm].split(':')[0]} sens")
        ax.set_xscale("log"); ax.set_xticks(RECAL_KS); ax.set_xticklabels(RECAL_KS); ax.set_ylim(0, 1.02)
        ax.set_title(c, fontweight="bold"); ax.set_xlabel("normal images from the new site used to set the threshold")
    axes[0][0].legend(fontsize=6.5)
    fig.suptitle("EXPLORATORY: threshold set from k normal images of the new site (90th percentile), scored on the rest",
                 fontsize=10, fontweight="bold")
    plt.tight_layout(); _save("recal", "85_site_recalibration.png", fig)

# ---- 86 mechanism ---------------------------------------------------------------------
if MECH_TBL is not None:
    mt = MECH_LONG.groupby(["variant", "corpus"])["d_bal"].mean().unstack("corpus").reindex(MECH_TBL.index)
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(mt) + 1.6))
    ax.barh(range(len(mt)), mt[CORP].mean(1), color=["#1f5fa8" if v == "full" else "#9bb7d4" for v in mt.index])
    for j, c in enumerate(CORP):
        ax.scatter(mt[c], range(len(mt)), s=18, zorder=3, label=c, marker="osd^v"[j % 5], color="black")
    ax.axvline(0, color="black", lw=0.8); ax.set_yticks(range(len(mt)))
    ax.set_yticklabels([("headline (" + v + ")") if v == "full" else v for v in mt.index], fontsize=8.5)
    ax.invert_yaxis(); ax.legend(fontsize=7, loc="lower right")
    ax.set_xlabel("gain in balanced accuracy over the equal vote (bar = mean over corpora; markers = corpora; 3-seed mean)")
    ax.set_title("What the disc specialist needs: remove one input at a time", fontweight="bold")
    plt.tight_layout(); _save("mech", "86_mechanism.png", fig)

# ======================================================================================
# the report
# ======================================================================================
MD = []
def h(t, l=2): MD.append(f"\n{'#' * l} {t}\n")
def p(t): MD.append(str(t) + "\n")
def fig_(k, cap):
    if k in HFIG and os.path.exists(HFIG[k]):
        MD.append(f"![{cap}]({os.path.relpath(HFIG[k], CONF_OUT)})\n\n*{cap}*\n")
def g(x, d=3): return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{d}f}"
def pc(x): return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"
def ci(r): return f"{g(r['d_bal'])} (95% CI {g(r['bal_lo'])} to {g(r['bal_hi'])})"
def con(c, lab):
    try: return CON_TBL.loc[(c, lab)]
    except Exception: return None
def mrow(c, nm):
    try: return MAIN_TBL.loc[(c, NICE[nm])]
    except Exception: return None
def oprow(c, nm, rule_start):
    try:
        d = OP_TBL.loc[(c, NICE[nm])]; return d[d.index.str.startswith(rule_start)].iloc[0]
    except Exception: return None
def rr(c, nm, point):
    d = ROCREAD_TBL[(ROCREAD_TBL.corpus == c) & (ROCREAD_TBL.method == NICE[nm]) & (ROCREAD_TBL.point == point)]
    return d.iloc[0] if len(d) else None
mech_mean = (MECH_LONG.groupby("variant")["d_bal"].mean() if len(MECH_LONG) else pd.Series(dtype=float))
def mm(v): return float(mech_mean.get(v, np.nan))

h("Headline results - disc-specialist ensemble for glaucoma on unseen cameras", 1)
p(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}. Protocol SHA-256 `{PREREG_SHA256}` (unchanged). "
  f"Seeds {HL_SEEDS} (seed {BASE_SEED} = the frozen bundle).")
p("**Status labels used below.** **CONFIRMATORY** = the pre-registered primary test, as run in notebook B. "
  "**PRE-DECLARED SECONDARY** = listed in the protocol, descriptive. **POST HOC** = decided after seeing the B "
  "results (near-duplicate removal, operating points, calibration); report them as such. **EXPLORATORY** = "
  "hypothesis-generating only.")

# ---- 1. architecture ----
h("1. The headline model")
fig_("arch", "Headline architecture")
p(f"**Kept.** (i) The calibrated multi-disease ensemble ({', '.join(MODEL_TAGS)}, temperature scaling, equal soft "
  f"vote): it carries the nine-class diagnosis and, on the internal test set, reaches 9-way accuracy "
  f"{INT_TBL.loc[NICE[BASELINE], ('acc_9way', 'mean')]:.3f} (mean over seeds). (ii) The learned disc/cup segmenter, "
  f"which places the disc crop and draws the disc/cup map. (iii) The disc specialist on the disc-centred composite. "
  f"(iv) The fixed 50/50 re-division of the Glaucoma/Healthy/Myopia mass - the exact rule that was pre-registered "
  f"as the contender in notebook B.")
drop_rows = []
for lab, nm in [("Learned anatomy gate", "Learned gate vs equal vote"), ("Logit-mean fusion", "Logit mean vs equal vote"),
                ("Meta-stack fusion", "Meta-stack vs equal vote")]:
    r = {"component": lab}
    for c in CORP:
        a, b_ = con(c, nm), con(c, "Headline vs equal vote")
        r[f"{c}: its gain"] = None if a is None else round(float(a["d_bal"]), 4)
        r[f"{c}: headline gain"] = None if b_ is None else round(float(b_["d_bal"]), 4)
    worse = [r[f"{c}: its gain"] < r[f"{c}: headline gain"] for c in CORP
             if r.get(f"{c}: its gain") is not None and r.get(f"{c}: headline gain") is not None]
    r["decision"] = ("dropped: below the fixed 50/50 mix on every corpus" if worse and all(worse)
                     else "dropped: no consistent gain over the fixed 50/50 mix")
    drop_rows.append(r)
input_rows = []
if len(mech_mean):
    for v, lab in [("no_cdr_feats", "CDR-feature input of the specialist"), ("no_vessel", "Vessel-map channel"),
                   ("no_discmask", "Disc/cup-map channel"), ("disc_rgb_only", "Segmentation-derived inputs as a whole"),
                   ("global_control", "Disc-centred view (vs whole-fundus view)")]:
        if v not in mech_mean:
            continue
        loss = mm("full") - mm(v)
        if v == "no_cdr_feats":
            dec = ("no loss without it (gain {:+.3f} vs {:+.3f}); kept in the headline only because the confirmed "
                   "model includes it - describe it as dispensable".format(mm(v), mm("full")) if loss <= 0.005 else
                   "removing it lowers the gain from {:+.3f} to {:+.3f}: kept".format(mm("full"), mm(v)))
        else:
            dec = ("kept: removing it lowers the gain from {:+.3f} to {:+.3f}".format(mm("full"), mm(v)) if loss > 0.005
                   else "no measurable contribution here (gain {:+.3f} without it vs {:+.3f})".format(mm(v), mm("full")))
        input_rows.append({"component": lab, "gain without it (3-seed mean over corpora)": round(mm(v), 4),
                           "full specialist": round(mm("full"), 4), "decision": dec})
p("**Fusion rules examined** (gain = balanced accuracy over the equal vote, de-duplicated corpora, frozen bundle):")
MD.append(md_table(pd.DataFrame(drop_rows).set_index("component")))
if input_rows:
    p("**Specialist inputs examined** (fixed 50/50 mix with each specialist variant; 3-seed mean over the "
      "de-duplicated glaucoma corpora; section 5 has the detail):")
    MD.append(md_table(pd.DataFrame(input_rows).set_index("component")))

# ---- 2. the confirmatory result ----
h("2. Main result - the pre-registered test (CONFIRMATORY)")
if len(PRIM_TBL):
    a, b_ = PRIM_TBL.iloc[0], PRIM_TBL.iloc[-1]
    p(f"On REFUGE as pre-registered (n = {int(a.n)}, {int(a.n_glaucoma)} glaucoma), the headline model "
      f"{'improved' if a.bal_lo > 0 else 'changed'} balanced accuracy over the equal vote by **{ci(a)}** - verdict **{'CONFIRMED' if a.passes else 'NOT CONFIRMED'}** "
      + (f"(this run reproduces notebook B, which reported {B_REPORTED['d_bal']:+.4f} "
         f"[{B_REPORTED['bal_lo']:+.4f}, {B_REPORTED['bal_hi']:+.4f}])." if abs(a.d_bal - B_REPORTED["d_bal"]) < 0.002 else
         f"(notebook B reported {B_REPORTED['d_bal']:+.4f} on 2000 REFUGE files, 800 of which were ground-truth "
         f"segmentation maps that its file filter let through; this version excludes them, so the numbers differ)."))
    p(f"**Sensitivity analysis (POST HOC).** The Kaggle copies of the corpora contain extra copies of the same photographs. "
      f"After removing them (n = {int(b_.n)}, {int(b_.n_glaucoma)} glaucoma; section 9), the difference is "
      f"**{ci(b_)}**, " + ("and its interval stays above zero." if b_.passes else "and its interval includes zero - "
      "report this prominently next to the confirmatory result.") +
      " The confirmatory verdict is the as-run result; the de-duplicated one is reported alongside it.")
    MD.append(md_table(PRIM_TBL.drop(columns=["verdict_rule"], errors="ignore")))
else:
    p("REFUGE could not be loaded - no primary result.")
fig_("forest", "Pre-registered contrast and its replications")

# ---- 3. replication ----
h("3. Replication on the other corpora and across seeds (PRE-DECLARED SECONDARY; de-duplicated)")
lines = []
for c in SECONDARY:
    r = con(c, "Headline vs equal vote")
    if r is not None:
        lines.append(f"- **{c}** (n = {int(mrow(c, HEADLINE)['n'])}, {int(mrow(c, HEADLINE)['n_glaucoma'])} glaucoma; "
                     f"bootstrap unit: {r['unit']}): {ci(r)}, AUC difference {g(r['d_auc'])}"
                     + (f", Holm-adjusted p = {r['p_bal_Holm_secondary']:.4f}" if np.isfinite(r.get('p_bal_Holm_secondary', np.nan)) else ""))
p("\n".join(lines) if lines else "_No secondary corpus loaded._")
hs = SEED_TBL.loc["headline"] if "headline" in SEED_TBL.index.get_level_values(0) else None
if hs is not None:
    p(f"Across the three training seeds the headline gain is positive in every seed on "
      f"{int(hs['> 0 in every seed'].sum())} of {len(hs)} corpora.")
MD.append(md_table(SEED_TBL))
p("Per-method results on every corpus (pre-registered rule P(G) > P(H)):")
MD.append(md_table(MAIN_TBL[MAIN_TBL["main"]].drop(columns="main")))
p("Contrasts (paired bootstrap; PAPILA resamples patients, because both eyes of a patient are in it):")
MD.append(md_table(CON_TBL[CON_TBL["main"]].drop(columns="main") if len(CON_TBL) else CON_TBL))

# ---- 4. specialist alone ----
h("4. The disc specialist on its own (PRE-DECLARED SECONDARY, S4)")
sl = []
for c in CORP:
    r = con(c, "Disc specialist alone vs equal vote"); r2 = con(c, "Disc specialist alone vs headline")
    if r is not None:
        sl.append(f"- **{c}**: vs equal vote {ci(r)}, AUC {g(r['d_auc'])}"
                  + (f"; vs headline {ci(r2)}" if r2 is not None else ""))
p("\n".join(sl))
p(f"It cannot replace the ensemble: it sees only Glaucoma/Healthy/Myopia, and on the internal test set its 3-way "
  f"accuracy is {INT_TBL.loc[NICE[SPEC], ('triangle_acc', 'mean')]:.3f} against "
  f"{INT_TBL.loc[NICE[HEADLINE], ('triangle_acc', 'mean')]:.3f} for the headline model.")

# ---- 5. mechanism ----
if MECH_TBL is not None:
    h("5. Why it works - the disc-centred, segmentation-guided view (EXPLORATORY ablation)")
    p(f"Mean gain over the equal vote across the glaucoma corpora (3 seeds): full specialist {mm('full'):+.3f}; "
      f"without the CDR-feature input {mm('no_cdr_feats'):+.3f}; without the vessel map {mm('no_vessel'):+.3f}; "
      f"plain disc crop {mm('disc_rgb_only'):+.3f}; without the disc/cup map {mm('no_discmask'):+.3f}; same network "
      f"on the whole fundus {mm('global_control'):+.3f}.")
    MD.append(md_table(MECH_TBL))
    fig_("mech", "Mechanism")

# ---- 6. operating points ----
h("6. Operating points (POST HOC, descriptive)")
p(f"Thresholds: the pre-registered rule (0.5); a threshold set on the INTERNAL validation set for "
  f"{VAL_SPEC:.0%} specificity there and applied unchanged (headline: {VAL_THR[HEADLINE]:.3f}); and points read off "
  f"each corpus's own ROC curve (descriptive, not deployable).")
MD.append(md_table(OP_TBL))
p("Read off each ROC curve (95% bootstrap CI; difference to the equal vote, paired):")
MD.append(md_table(ROCREAD_TBL.set_index(["corpus", "method", "point"])))
fig_("roc", "ROC curves and operating points")

# ---- 7. limitation ----
h("7. Documented limitation - glaucoma is over-called on new cameras")
lim = []
if PRIMARY in CORP:
    r0, ri = mrow(PRIMARY, HEADLINE), oprow("Internal test", HEADLINE, "pre-registered")
    rv = oprow(PRIMARY, HEADLINE, "internal-validation"); rv_int = oprow("Internal test", HEADLINE, "internal-validation")
    sa = rr(PRIMARY, HEADLINE, "sens@spec0.90")
    if r0 is not None and ri is not None:
        lim.append(f"At the pre-registered rule the headline model calls {pc(1 - r0['specificity'])} of normal REFUGE "
                   f"images glaucoma (specificity {r0['specificity']:.3f}; sensitivity {r0['sensitivity']:.3f}); on the "
                   f"internal test set the same rule gives specificity {ri['specificity']:.3f}.")
    if rv is not None and rv_int is not None:
        lim.append(f"With the threshold set on internal validation for 90% specificity, internal test specificity is "
                   f"{rv_int['specificity']:.3f} and REFUGE specificity is {rv['specificity']:.3f} "
                   f"(sensitivity {rv['sensitivity']:.3f})"
                   + (": the error is a shift of the scores on the new camera, not a badly chosen rule."
                      if rv_int['specificity'] - rv['specificity'] > 0.15 else "."))
    if sa is not None:
        lim.append(f"At 90% specificity read off the REFUGE ROC curve, sensitivity is {sa['value']:.3f} "
                   f"(95% CI {sa['lo']:.3f}-{sa['hi']:.3f}).")
    cal = CAL_TBL.loc[(PRIMARY, NICE[HEADLINE])] if (PRIMARY, NICE[HEADLINE]) in CAL_TBL.index else None
    if cal is not None:
        lim.append(f"Mean score of normal eyes: {cal['mean_score_normals']:.3f} on REFUGE vs "
                   f"{CAL_TBL.loc[('Internal test', NICE[HEADLINE]), 'mean_score_normals']:.3f} internally "
                   f"(ECE {cal['ECE']:.3f}; glaucoma prevalence {cal['prevalence']:.0%} vs "
                   f"{CAL_TBL.loc[('Internal test', NICE[HEADLINE]), 'prevalence']:.0%} internally).")
    if RECAL_TBL is not None and (PRIMARY, NICE[HEADLINE], 25) in RECAL_TBL.index:
        q = RECAL_TBL.loc[(PRIMARY, NICE[HEADLINE], 25)]
        lim.append(f"EXPLORATORY: a threshold set from 25 normal images of the new site gives specificity "
                   f"{q['specificity']:.3f} and sensitivity {q['sensitivity']:.3f} on the remaining REFUGE images "
                   f"(500 random draws).")
p(" ".join(lim) if lim else "_Primary corpus not available._")
g10 = mrow("G1020", HEADLINE) if "G1020" in CORP else None
if g10 is not None and g10["auc"] < 0.6:
    p(f"On G1020 no method separates glaucoma from normal (headline AUC {g10['auc']:.3f}); its balanced-accuracy gain "
      f"comes from a shifted operating point, not better ranking. Report G1020 as a failure case.")
MD.append(md_table(CAL_TBL))
fig_("shift", "Score shift of normal eyes")
fig_("calib", "Calibration")
if RECAL_TBL is not None:
    MD.append(md_table(RECAL_TBL))
    fig_("recal", "Exploratory site recalibration")

# ---- 8. internal ----
h("8. No cost on the source data (internal test set, mean and sd over seeds)")
MD.append(md_table(INT_TBL))

# ---- 9. data audit ----
h("9. Data audit and de-duplication")
p(f"Images matched by file MD5 were excluded exactly as pre-registered (the B image set). Copies of the same "
  f"photograph that MD5 does not catch were then removed (POST HOC): same file name within a corpus with matching "
  f"fingerprints (> {STEM_SIM}), or renamed copies with fingerprint similarity > {DUP_SIM}. Images that matched our "
  f"training corpus, the segmenter corpus or an earlier corpus were removed too. When a group of copies disagreed "
  f"on the label, all were removed. Published sizes: REFUGE 1200 / 120, G1020 1020 / 296, ORIGA 650 / 168, "
  f"PAPILA about 420 / 87 after excluding suspects.")
MD.append(md_table(AUDIT.drop(columns=["root"], errors="ignore")))
if len(SIM_HIST):
    MD.append(md_table(SIM_HIST))
if os.path.exists(f"{CONF_FIG}/79_near_duplicate_pairs.png"):
    MD.append("![Borderline pairs](figures/79_near_duplicate_pairs.png)\n\n*Borderline pairs around the threshold*\n")
if os.path.exists(f"{CONF_FIG}/70_sample_grid.png"):
    MD.append("![Sample images](figures/70_sample_grid.png)\n\n*Sample analysed images*\n")
if len(INVENTORY):
    MD.append("<details><summary>Folder inventory</summary>\n\n" + md_table(INVENTORY.set_index(["corpus", "folder"])) + "\n</details>\n")

# ---- 10. deviation log ----
h("10. What was pre-registered and what was not (put this in the paper)")
p("1. The primary test (REFUGE, fixed 50/50 mix vs equal vote, balanced accuracy, B = 10000) ran exactly as "
  "pre-registered in notebook B; its verdict is unchanged.\n"
  "2. POST HOC: near-duplicate removal beyond file MD5 (the protocol counted only exact duplicates once). Reported as "
  "a sensitivity analysis next to the as-run result.\n"
  "3. PAPILA's label parser was fixed (the protocol allows parser fixes before predictions); no PAPILA prediction "
  "existed before the fix. Its bootstrap resamples patients.\n"
  "4. POST HOC and descriptive: operating points, calibration, the score-shift analysis. EXPLORATORY: site recalibration "
  "and the specialist-variant mechanism analysis.\n"
  "5. No model was retrained, refit or re-tuned; the headline model is the pre-registered contender. The learned gate, "
  "logit mean and meta-stack were removed from the headline presentation (still reported here and in B).")

# ---- 11. draft text ----
h("11. Draft sentences for the paper (check every number against the tables above)")
if len(PRIM_TBL):
    a, b_ = PRIM_TBL.iloc[0], PRIM_TBL.iloc[-1]
    rep = [f"> In a pre-registered external test on REFUGE, adding the segmentation-guided disc specialist to the "
           f"calibrated ensemble {'improved' if a.bal_lo > 0 else 'changed'} glaucoma-versus-normal balanced accuracy by "
           f"{g(a.d_bal)} (95% CI {g(a.bal_lo)} to {g(a.bal_hi)}); after removing duplicate copies the difference was "
           f"{g(b_.d_bal)} ({g(b_.bal_lo)} to {g(b_.bal_hi)})."]
    sec_ok = [c for c in SECONDARY if con(c, "Headline vs equal vote") is not None and con(c, "Headline vs equal vote")["bal_lo"] > 0]
    sec_all = [c for c in SECONDARY if con(c, "Headline vs equal vote") is not None]
    if sec_all:
        rep.append(f"> The improvement was replicated on {len(sec_ok)} of {len(sec_all)} further corpora "
                   f"({', '.join(sec_ok) if sec_ok else 'none'})"
                   + (f" and was positive in every training seed on {int(hs['> 0 in every seed'].sum())} of {len(hs)} corpora." if hs is not None else "."))
    if len(mech_mean) and "global_control" in mech_mean and mm("full") - mm("global_control") > 0.005:
        rep.append(f"> Ablations indicated that the benefit depends on the disc-centred view: the same network on the "
                   f"whole fundus gained {mm('global_control'):+.3f}, against {mm('full'):+.3f} for the full specialist.")
    p("\n>\n".join(rep))
    if lim:
        p("> **Limitation.** " + " ".join(lim[:3]))

HL_MD = f"{CONF_OUT}/HEADLINE_RESULTS.md"
open(HL_MD, "w", encoding="utf-8").write("\n".join(MD))
json.dump({"primary": PRIM_TBL.reset_index().to_dict(orient="records") if len(PRIM_TBL) else [],
           "protocol_sha256": PREREG_SHA256, "val_thresholds": VAL_THR,
           "audit": AUDIT.reset_index().to_dict(orient="records") if len(AUDIT) else []},
          open(f"{CONF_OUT}/HEADLINE_RESULTS.json", "w"), indent=2, default=str)
shutil.make_archive(f"{CONFIG['out_dir']}/headline_results", "zip", CONF_OUT)
print(f"Report -> {HL_MD}\nZip    -> {CONFIG['out_dir']}/headline_results.zip")
