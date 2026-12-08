# %% [markdown]
# **retfound_D/d18_retfound.py** - Phase 18: RETFound (ViT-L/16) fine-tuned on the same split; REFUGE = the 800 labelled photographs (paper Section 4.5; Supplementary S9 / Table S7).
#
# Extracted verbatim from notebook cell(s) D[60], D[61], D[62], D[63], D[64], D[65], D[66], D[67], D[68]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Phase 18.0 - preflight: does this session hold everything Phase 18 needs? ====================
import os, json
_NEED = {   # name -> the earlier cell that defines it
    "CONFIG": "the v3 configuration cell (top of the notebook)",
    "DEVICE": "the v3 imports cell", "C_NUM": "the v3 class-list cell", "SHORT": "the v3 class-list cell",
    "pool_labels": "Phase 0 (ingest)", "pool_paths_g": "Phase 0 (ingest)", "manifest": "Phase 1",
    "md5_bytes": "the v3 helper cell (Phase 0 ingest helpers)",
    "indices_dict": "Phase 2 (split)", "val_true": "Phase 2 (split)", "test_true": "Phase 2 (split)",
    "FundusDataset": "the dataset / loader factory cell", "make_tf": "the augmentation cell",
    "set_seed": "the v3 imports cell", "infer_eval": "Phase 3 (training helpers)",
    "infer_logits": "Phase 3 (training helpers)", "fit_temperature": "Phase 4",
    "softmax_np": "Phase 4", "apply_triangle": "Phase 4", "MODEL_TAGS": "the v3 configuration cell",
    "BASE_SEED": "Phase 3", "EXT_BUNDLE": "Phase 10 (external validation, bundle load)",
    "ext_views": "Phase 15.0 machinery", "seed_posteriors": "Phase 15.0 machinery",
    "_run_logits": "Phase 15.0 machinery", "tri_split": "Phase 15.0 machinery",
    "eval_internal": "Phase 15.0 machinery", "eval_external": "Phase 15.0 machinery",
    "G_IDX": "Phase 15.0 machinery", "H_IDX": "Phase 15.0 machinery",
    "TRI_G": "Phase 15.0 machinery", "TRI_H": "Phase 15.0 machinery", "ABL_STATE": "Phase 15.0 machinery",
    "var_tag": "Phase 15.0 machinery", "TTA_HFLIP": "Phase 15.0 machinery",
    "load_seed_logits": "Phase 4", "equal_vote": "Phase 4", "ENSEMBLE_TAGS": "Phase 4",
    "Z_VAL": "Phase 4", "Z_TEST": "Phase 4", "tta_logits": "Phase 3 (training helpers)",
}
_missing = {k: v for k, v in _NEED.items() if k not in globals()}

# Phase 10 objects that ext_views() uses; rebuild them from the frozen bundle if that cell was skipped.
if "EXT_BUNDLE" in _missing:
    _bj = f"{CONFIG['save_dir']}/inference_bundle/bundle.json" if "CONFIG" in globals() else ""
    if _bj and os.path.exists(_bj):
        EXT_BUNDLE = json.load(open(_bj)); _missing.pop("EXT_BUNDLE")
        print("EXT_BUNDLE loaded from", _bj)
if "EXT_BUNDLE" not in _missing:
    if "EXT_PP" not in globals():
        EXT_PP = EXT_BUNDLE["preprocessing"]; print("EXT_PP rebuilt from the bundle.")
    if "EXT_SEG" not in globals():
        if "load_frozen_segmenter" in globals():
            BUNDLE_DIR = globals().get("BUNDLE_DIR", f"{CONFIG['save_dir']}/inference_bundle")
            EXT_SEG = load_frozen_segmenter(EXT_BUNDLE, BUNDLE_DIR); print("EXT_SEG rebuilt from the bundle.")
        else:
            _missing["EXT_SEG"] = "Phase 10 (the cell that loads the frozen segmenter)"

if _missing:
    print("MISSING - run (or restore) these earlier cells first, then re-run this cell:")
    for k, v in _missing.items():
        print(f"  {k:<16} <- {v}")
    raise RuntimeError(f"{len(_missing)} required name(s) missing; see the list above.")

HAVE_RFMID = bool(globals().get("RFMID_OK", False)) and "rfmid_df" in globals() and len(rfmid_df) > 0
HAVE_JSIEC = bool(globals().get("JSIEC_OK", False)) and "jsiec_df" in globals() and len(jsiec_df) > 0
print("Preflight OK. RFMiD attached:", HAVE_RFMID, "| JSIEC attached:", HAVE_JSIEC)
if not (HAVE_RFMID and HAVE_JSIEC):
    print("  Note: without RFMiD / JSIEC their table columns will show n/a. Attach both datasets as in notebook A.")


# %%
# == Phase 18.0b - REFUGE: discovery, labels, exclusions (the paper's 800 photographs) ==============
# The analysis set is pinned to the official REFUGE file names, not to folder names, so that any copy
# of the release gives the same 800 images as notebook C:
#     training    g0001-g0040 (glaucoma) and n0001-n0360 (healthy)   -> 400 images,  40 glaucoma
#     validation  V0001-V0400 (labels from the release's GT table)   -> 400 images,  40 glaucoma
#     test        T0001-T0400 / Test*  -> excluded (see REFUGE_INCLUDE_TEST below)
# Cropped copies, ground-truth maps and the overlay illustrations are excluded by name, as in notebook C.
import os, re, json
import numpy as np, pandas as pd
from pathlib import Path

# The paper's REFUGE corpus is the 800 training + validation photographs. Setting this to True analyses
# the full 1,200 of the pre-registered protocol instead - the RETFound rows would then NOT be comparable
# with the other rows of Table 1 until notebooks B and C are re-run on the same 1,200.
REFUGE_INCLUDE_TEST = False
_EXPECT = (1200, 120) if REFUGE_INCLUDE_TEST else (800, 80)

_R_IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
_R_EXCL = ("eyefixations", "expertssegmentations", "mask", "groundtruth", "annot", "segment", "seg",
           "crop", "nerve", "softmap", "vessel", "disc", "cup", "contour", "overlay", "heatmap", "roi")

def _r_tokens(s):
    return [t for t in re.split(r"[^a-z0-9]+", s.lower()) if t]

def _r_is_excluded(rel):
    toks = set(_r_tokens(rel))
    # ground-truth maps (gts/*.bmp) and overlay copies (illustrations) are not fundus photographs
    return bool({"gt", "gts", "illustration", "illustrations"} & toks) or \
        any(t.startswith(k) for t in toks for k in _R_EXCL)

# -- which stems belong to the release, and to which part ------------------------------------------
def _r_part_of_stem(stem):
    s = stem.lower()
    if re.fullmatch(r"g\d{3,4}", s) or re.fullmatch(r"n\d{3,4}", s):
        return "train"
    if re.fullmatch(r"v\d{3,4}", s):
        return "validation"
    if re.fullmatch(r"t\d{3,4}", s) or re.fullmatch(r"test\d{3,4}", s):
        return "test"
    return None

# -- find the REFUGE root; prefer a copy that holds the squared images used by notebook C ----------
def _r_candidate_roots(max_depth=6):
    out, env = [], os.environ.get("FUNDUS_REFUGE_ROOT", "")
    if env and Path(env).is_dir():
        out.append(Path(env))
    base = Path("/kaggle/input")
    if base.is_dir():
        queue = [(base, 0)]
        while queue:
            cur, d = queue.pop(0)
            if "refuge" in cur.name.lower():
                out.append(cur); continue
            if d < max_depth:
                try:
                    queue.extend((k, d + 1) for k in sorted(cur.iterdir()) if k.is_dir())
                except Exception:
                    pass
    seen, uniq = set(), []
    for p in out:
        if str(p) not in seen:
            seen.add(str(p)); uniq.append(p)
    return uniq

def _r_score_root(root):
    """How many of the 800 wanted stems this copy holds, and whether it has Images_Square."""
    try:
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _R_IMG_EXT
                 and not _r_is_excluded(str(p.relative_to(root)))]
    except Exception:
        return 0, 0, 0
    want = sum(1 for p in files if _r_part_of_stem(p.stem) in ("train", "validation"))
    sq = any("images_square" in str(p.parent).lower() for p in files)
    return want, int(sq), len(files)

_roots = _r_candidate_roots()
if not _roots:
    raise RuntimeError("No REFUGE folder found under /kaggle/input. Attach a REFUGE dataset, or set "
                       "os.environ['FUNDUS_REFUGE_ROOT'] to its folder.")
_scored = []
for _r in _roots:
    _want, _sq, _tot = _r_score_root(_r)
    _scored.append((_want, _sq, -_tot, str(_r)))
    print(f"[REFUGE] candidate {_r}: {_tot} photographs, {_want} with training/validation names, "
          f"Images_Square {'yes' if _sq else 'no'}")
_scored.sort(reverse=True)
_root = Path(_scored[0][3])
print(f"[REFUGE] using {_root}")

_files = [p for p in _root.rglob("*") if p.is_file() and p.suffix.lower() in _R_IMG_EXT]
_imgs = [p for p in _files if not _r_is_excluded(str(p.relative_to(_root)))]
print(f"  {len(_files)} image files, {len(_imgs)} candidate fundus photographs")

# -- one file per stem: prefer Images_Square (what notebook C read), then the shortest path ---------
def _r_pref(p):
    sq = 0 if "images_square" in str(p.parent).lower() else 1
    return (sq, len(str(p)), str(p))

_by_stem = {}
for p in _imgs:
    st = p.stem.lower()
    if _r_part_of_stem(st) is None:
        continue
    if st not in _by_stem or _r_pref(p) < _r_pref(_by_stem[st]):
        _by_stem[st] = p
_dropped_copies = sum(1 for p in _imgs if _r_part_of_stem(p.stem) is not None) - len(_by_stem)
_unnamed = sum(1 for p in _imgs if _r_part_of_stem(p.stem) is None)
print(f"  {len(_by_stem)} distinct release stems ({_dropped_copies} further copies of the same stems "
      f"ignored, {_unnamed} files whose names are not REFUGE image names ignored)")

_wanted_parts = ("train", "validation", "test") if REFUGE_INCLUDE_TEST else ("train", "validation")
_sel = {st: p for st, p in _by_stem.items() if _r_part_of_stem(st) in _wanted_parts}
print("  by part:", pd.Series([_r_part_of_stem(s) for s in _by_stem]).value_counts().to_dict(),
      "-> analysing", _wanted_parts)

# -- labels: the release's own GT tables, the folder names, and the official file naming ------------
def _r_read_tables(path):
    out, suf = [], path.suffix.lower()
    try:
        if suf == ".csv":
            out.append(pd.read_csv(path))
        elif suf in (".xlsx", ".xls"):
            for hdr in (0, 1, 2):
                for _, df in pd.read_excel(path, sheet_name=None, header=hdr).items():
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

def _r_binary(series):
    s = series.dropna()
    if len(s) == 0:
        return None
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.95:
        u = set(num.dropna().astype(int).unique().tolist())
        if u <= {0, 1}:
            return series.map(lambda v: None if pd.isna(v) else int(float(v)))
        return None
    def m(v):
        t = str(v).lower()
        if any(k in t for k in ("suspect", "suspicious")): return None
        if any(k in t for k in ("non", "normal", "healthy", "negative")): return 0
        if "glaucoma" in t or t in ("positive", "pos", "g"): return 1
        return None
    mapped = series.map(m)
    return mapped if mapped.notna().mean() > 0.8 else None

_R_PRIORITY = ("glaucoma", "binary", "label", "diagnos", "class")

def _r_labels_from_tables(root, stems):
    found, used = {}, []
    files = [p for p in root.rglob("*") if p.is_file()
             and p.suffix.lower() in (".csv", ".xlsx", ".xls", ".json") and p.stat().st_size < 30e6]
    for f in files:
        for df in _r_read_tables(f):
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
            cands = sorted([c for c in df.columns if c != best_id
                            and any(k in c.lower() for k in _R_PRIORITY)],
                           key=lambda c: min(i for i, k in enumerate(_R_PRIORITY) if k in c.lower()))
            for c in cands:
                b = _r_binary(df[c])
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

def _r_labels_from_folders(paths, root):
    out = {}
    for st, p in paths.items():
        lab = None
        for part in reversed(Path(p).relative_to(root).parts[:-1]):
            n = "".join(ch for ch in part.lower() if ch.isalnum())
            if ("non" in n and "glaucoma" in n) or n in ("normal", "healthy", "negative", "nonglaucoma"):
                lab = 0; break
            if "glaucoma" in n or n == "positive":
                lab = 1; break
        if lab is not None:
            out[st] = lab
    return out

_tab, _used = _r_labels_from_tables(_root, set(_sel))
_fold = _r_labels_from_folders(_sel, _root)
for u in _used:
    print("    label table used:", u)

_lab, _src = {}, {}
for st in _sel:
    pre = 1 if re.fullmatch(r"g\d{3,4}", st) else (0 if re.fullmatch(r"n\d{3,4}", st) else None)
    votes = {k: v for k, v in (("table", _tab.get(st)), ("folder", _fold.get(st)),
                               ("filename", pre)) if v is not None}
    vals = set(votes.values())
    if "conflict" in vals or len(vals) > 1:
        _src[st] = "CONFLICT"; continue
    if votes:
        _lab[st] = vals.pop(); _src[st] = "+".join(votes)

REFUGE_DF = pd.DataFrame([dict(corpus="REFUGE", path=str(_sel[st]), stem=st, y=int(l),
                               label_source=_src[st], part=_r_part_of_stem(st))
                          for st, l in _lab.items()]).sort_values("stem").reset_index(drop=True)
_n_conf = sum(v == "CONFLICT" for v in _src.values())
_n_nolab = len(_sel) - len(_lab) - _n_conf
print(f"  labelled {len(REFUGE_DF)} | label conflicts {_n_conf} | no released label {_n_nolab}")

_AUD = dict(root=str(_root), image_files=len(_files), candidate_photographs=len(_imgs),
            release_stems=len(_by_stem), further_copies_ignored=_dropped_copies,
            other_names_ignored=_unnamed, parts_analysed="+".join(_wanted_parts),
            selected=len(_sel), labelled=len(REFUGE_DF), label_conflicts=_n_conf,
            no_released_label=_n_nolab)

# -- exclusions, as in notebooks B and C: in our training corpus, in the segmenter corpus, duplicates
print("  hashing images for the exclusion checks ...")
_pool_md5 = set(manifest["md5_file"].astype(str))
_seg_md5 = set()
_seg_meta = globals().get("SEG_META", {}) or {}
if _seg_meta.get("root") and Path(_seg_meta["root"]).is_dir():
    _seg_md5 = {md5_bytes(p.read_bytes()) for p in Path(_seg_meta["root"]).rglob("*")
                if p.is_file() and p.suffix.lower() in _R_IMG_EXT}
_seen, _reason, _md5s = {}, [], []
for p in REFUGE_DF["path"]:
    m = md5_bytes(Path(p).read_bytes()); _md5s.append(m)
    if m in _pool_md5: _reason.append("in our training corpus")
    elif m in _seg_md5: _reason.append("in the segmenter corpus")
    elif m in _seen: _reason.append("duplicate")
    else: _reason.append(""); _seen[m] = p
REFUGE_DF["md5"], REFUGE_DF["excluded"] = _md5s, _reason
_AUD["excluded_total"] = int((REFUGE_DF["excluded"] != "").sum())
for _k, _v in REFUGE_DF.loc[REFUGE_DF.excluded != "", "excluded"].value_counts().items():
    _AUD["excluded: " + _k] = int(_v)
REFUGE_DF = REFUGE_DF[REFUGE_DF["excluded"] == ""].drop(columns=["excluded"]).reset_index(drop=True)
_AUD["final_images"], _AUD["final_glaucoma"] = len(REFUGE_DF), int(REFUGE_DF["y"].sum())
print("  audit:", {k: v for k, v in _AUD.items() if k != "root"})

os.makedirs(f"{CONFIG['out_dir']}/retfound_v3", exist_ok=True)
pd.Series(_AUD, name="value").to_csv(f"{CONFIG['out_dir']}/retfound_v3/refuge_label_audit.csv", header=True)
REFUGE_DF.to_csv(f"{CONFIG['out_dir']}/retfound_v3/refuge_analysis_set.csv", index=False)

_n, _g = len(REFUGE_DF), int(REFUGE_DF["y"].sum())
_bp = REFUGE_DF.groupby("part")["y"].agg(["size", "sum"]).to_dict("index")
print(f"REFUGE analysis set: {_n} images, {_g} glaucoma | by part {_bp} (expected {_EXPECT[0]} / {_EXPECT[1]})")
if (_n, _g) != _EXPECT:
    raise RuntimeError(
        f"REFUGE set is {_n} images / {_g} glaucoma, not {_EXPECT[0]} / {_EXPECT[1]}.\n"
        f"  root used: {_root}\n  by part: {_bp}\n"
        "Expected: training 400 (40 glaucoma, files g0001-g0040 and n0001-n0360) and validation 400 "
        "(40 glaucoma, files V0001-V0400). If a part is short, that copy of REFUGE is missing those "
        "photographs or their GT table - attach arnavjain1/glaucoma-datasets, the copy notebook C read.")


# %%
# == Phase 18.1 - RETFound: settings and weights ==============================================
import os, json, math, time, copy, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from scipy.stats import rankdata

RETF = dict(
    hf_repo="YukunZhou/RETFound_mae_natureCFP",    # Nature 2023 colour-fundus weights (gated repo)
    hf_file="RETFound_mae_natureCFP.pth",
    seeds=[42],              # the table uses seed 42 (the frozen bundle). Add 1337, 2025 only for a seed check.
    img_size=224, epochs=25, warmup_epochs=2, patience=6,
    batch_size=16, grad_accum=2,                    # effective batch 32
    blr=5e-3, layer_decay=0.65, weight_decay=0.05,  # RETFound's published fine-tuning recipe
    drop_path=0.2, label_smoothing=0.1, clip_norm=1.0,
    grad_ckpt=True,          # gradient checkpointing: slower by ~30 %, but ViT-L fits a 16 GB GPU
)
RETF_DIR = f"{CONFIG['save_dir']}/retfound"
RETF_OUT = f"{CONFIG['out_dir']}/retfound_v3"
WEIGHT_DIR = "/kaggle/working/retfound_weights"
for d in (RETF_DIR, RETF_OUT, WEIGHT_DIR):
    os.makedirs(d, exist_ok=True)

def get_retfound_weights():
    """Order: (1) a .pth attached as a Kaggle dataset, (2) Hugging Face with your token."""
    for pat in ("/kaggle/input/*/*.pth", "/kaggle/input/*/*/*.pth"):
        for h in sorted(glob.glob(pat)):
            if "retfound" in os.path.basename(h).lower():
                print("Using attached weights:", h); return h
    local = f"{WEIGHT_DIR}/{RETF['hf_file']}"
    if os.path.exists(local) and os.path.getsize(local) > 1e9:
        print("Using weights already downloaded:", local); return local
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as e:
            print("No Kaggle secret named HF_TOKEN found:", e)
    if not token:
        raise RuntimeError("No Hugging Face token. In the notebook: Add-ons > Secrets > add a secret named "
                           "HF_TOKEN with your token, and tick it for this notebook. See the guide, step 4.")
    from huggingface_hub import hf_hub_download
    try:
        p = hf_hub_download(repo_id=RETF["hf_repo"], filename=RETF["hf_file"], token=token,
                            local_dir=WEIGHT_DIR)
    except Exception as e:
        raise RuntimeError(
            f"Download failed: {type(e).__name__}: {e}\n"
            "Usual causes: (a) you have not yet been granted access - open "
            f"https://huggingface.co/{RETF['hf_repo']} while logged in, accept the conditions and wait "
            "for approval; (b) the token is a 'fine-grained' token without read access to gated repos - "
            "create a 'Read' token; (c) Internet is switched off in the notebook settings.") from e
    print("Downloaded:", p, f"({os.path.getsize(p)/1e9:.2f} GB)")
    return p

print("Settings:", json.dumps({k: v for k, v in RETF.items() if k != 'seeds'}), "| seeds", RETF["seeds"])


# %%
# == Phase 18.2 - RETFound model and fine-tuning code ===========================================
import timm
from torch.utils.data import DataLoader
from torch import optim

def _resize_pos_embed(pe, n_tokens_new):
    cls, grid = pe[:, :1], pe[:, 1:]
    n_old, n_new = int(round(grid.shape[1] ** 0.5)), int(round((n_tokens_new - 1) ** 0.5))
    grid = grid.reshape(1, n_old, n_old, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(n_new, n_new), mode="bicubic", align_corners=False)
    return torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(1, n_new * n_new, -1)], 1)

class RetFoundNet(nn.Module):
    """ViT-L/16 with average pooling over patch tokens + LayerNorm (the RETFound classifier)."""
    def __init__(self, ckpt=None, n_classes=None, drop_path=0.2):
        super().__init__()
        self.net = timm.create_model("vit_large_patch16_224", pretrained=False,
                                     num_classes=n_classes or C_NUM, global_pool="avg",
                                     drop_path_rate=drop_path, img_size=RETF["img_size"])
        if ckpt:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)   # trusted file from the authors
            sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            sd = {k.replace("backbone.", "", 1): v for k, v in sd.items()}
            for k in ("head.weight", "head.bias"):
                sd.pop(k, None)
            if "pos_embed" in sd and sd["pos_embed"].shape != self.net.pos_embed.shape:
                sd["pos_embed"] = _resize_pos_embed(sd["pos_embed"], self.net.pos_embed.shape[1])
            msg = self.net.load_state_dict(sd, strict=False)
            bad = [k for k in msg.missing_keys if not k.startswith(("head.", "fc_norm."))]
            if bad:
                raise RuntimeError(f"RETFound weights did not load: {len(bad)} encoder weights missing, "
                                   f"e.g. {bad[:4]}. Check the file and the timm version.")
            print(f"  RETFound encoder loaded. Not in the checkpoint (expected: new head/fc_norm): "
                  f"{msg.missing_keys}. Unused checkpoint keys: {len(msg.unexpected_keys)}.")
            nn.init.trunc_normal_(self.net.head.weight, std=2e-5); nn.init.zeros_(self.net.head.bias)
    def forward(self, x):
        return self.net(x)

def llrd_groups(net, lr_top, wd, decay, n_layers=24):
    """Layer-wise learning-rate decay: the head gets lr_top, block i gets lr_top * decay^(24-i+1) ..."""
    buckets = {}
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n in ("cls_token", "pos_embed") or n.startswith("patch_embed"):
            lid = 0
        elif n.startswith("blocks."):
            lid = int(n.split(".")[1]) + 1
        else:
            lid = n_layers + 1
        nodecay = p.ndim == 1 or n in ("cls_token", "pos_embed")
        sc = decay ** (n_layers + 1 - lid)
        g = buckets.setdefault((lid, nodecay), dict(params=[], weight_decay=0.0 if nodecay else wd,
                                                     lr_scale=sc, lr=lr_top * sc))
        g["params"].append(p)
    return list(buckets.values())

def lr_mult(step, total, warm):
    if step < warm:
        return (step + 1) / max(1, warm)
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return max(0.01, 0.5 * (1 + math.cos(math.pi * prog)))

def load_retfound(seed):
    m = RetFoundNet(None, C_NUM, 0.0)
    sd = torch.load(f"{RETF_DIR}/seed_{seed}/best.pt", map_location="cpu")
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    return m.to(DEVICE).eval()

def train_retfound(seed):
    d = f"{RETF_DIR}/seed_{seed}"; os.makedirs(d, exist_ok=True)
    if os.path.exists(f"{d}/best.pt") and all(os.path.exists(f"{d}/retfound_{sp}_logits.npy") for sp in ("val", "test")):
        print(f"RETFound seed {seed}: already trained - skipped."); return
    set_seed(seed)
    sz, bs, acc = RETF["img_size"], RETF["batch_size"], RETF["grad_accum"]
    print(f"\n{'='*74}\nFINE-TUNING RETFound (ViT-L/16) seed {seed}  img={sz}  bs={bs}x{acc}\n{'='*74}")
    model = RetFoundNet(get_retfound_weights(), C_NUM, RETF["drop_path"]).to(DEVICE)
    if RETF["grad_ckpt"]:
        model.net.set_grad_checkpointing(True)
    print(f"  parameters: {sum(p.numel() for p in model.parameters())/1e6:.0f} M")
    nw = CONFIG["num_workers"]
    tr = FundusDataset(indices_dict["train"], "global", make_tf(sz, True, photometric=True))
    va = FundusDataset(indices_dict["val"], "global", make_tf(sz, False))
    te = FundusDataset(indices_dict["test"], "global", make_tf(sz, False))
    tr_ld = DataLoader(tr, bs, shuffle=True, num_workers=nw, drop_last=True, pin_memory=True)
    va_ld = DataLoader(va, bs * 2, shuffle=False, num_workers=nw, pin_memory=True)
    te_ld = DataLoader(te, bs * 2, shuffle=False, num_workers=nw, pin_memory=True)
    lr_top = RETF["blr"] * (bs * acc) / 256
    opt = optim.AdamW(llrd_groups(model.net, lr_top, RETF["weight_decay"], RETF["layer_decay"]),
                      betas=(0.9, 0.999))
    spe = max(1, len(tr_ld) // acc); total, warm = RETF["epochs"] * spe, RETF["warmup_epochs"] * spe
    ce = nn.CrossEntropyLoss(label_smoothing=RETF["label_smoothing"])
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG["use_amp"])
    hist = {k: [] for k in ["tr_loss", "tr_acc", "val_loss", "val_acc", "val_mf1"]}
    best, best_state, wait, step, t0 = -1.0, None, 0, 0, time.time()
    for epoch in range(1, RETF["epochs"] + 1):
        model.train(); run = tot = cor = 0; opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(tr_ld):
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
                lg = model(x).float()
            loss = ce(lg, y)
            scaler.scale(loss / acc).backward()
            if (i + 1) % acc == 0:
                m = lr_mult(step, total, warm)
                for g in opt.param_groups:
                    g["lr"] = lr_top * g["lr_scale"] * m
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), RETF["clip_norm"])
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
            run += loss.item() * y.size(0); tot += y.size(0); cor += (lg.argmax(1) == y).sum().item()
        vp, vl, vacc = infer_eval(model, va_ld)
        vmf = f1_score(val_true, vp, average="macro", zero_division=0)
        for k, v in [("tr_loss", run / tot), ("tr_acc", cor / tot), ("val_loss", vl), ("val_acc", vacc), ("val_mf1", vmf)]:
            hist[k].append(v)
        print(f"  E{epoch:02d}/{RETF['epochs']} | tr {run/tot:.3f}/{cor/tot:.3f} | val {vl:.3f}/{vacc:.3f} "
              f"mF1 {vmf:.4f} | {(time.time()-t0)/60:.1f} min")
        if vmf > best:
            best, wait = vmf, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= RETF["patience"]:
                print("  early stop"); break
    model.load_state_dict(best_state)
    spec_inf = {"view": "global"}
    np.save(f"{d}/retfound_val_logits.npy", infer_logits(model, va_ld, spec_inf))
    np.save(f"{d}/retfound_test_logits.npy", infer_logits(model, te_ld, spec_inf))
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()}, f"{d}/best.pt")
    hist.update(best_val_mf1=float(best), seed=int(seed), minutes=round((time.time() - t0) / 60, 1), config=RETF)
    json.dump(hist, open(f"{d}/history.json", "w"), indent=1, default=str)
    print(f"  seed {seed}: best validation macro-F1 {best:.4f} in {(time.time()-t0)/60:.1f} min")
    del model, best_state, opt; torch.cuda.empty_cache()

print("RETFound code ready.")


# %%
# == Phase 18.3 - fine-tune RETFound (resumable; a finished seed is skipped) ===================
assert torch.cuda.is_available(), "Switch the notebook accelerator to a GPU (T4 / P100)."
for s in RETF["seeds"]:
    train_retfound(s)


# %%
# == Phase 18.4 - external images, frozen v3 outputs, RETFound outputs, calibration ============
import os, json, numpy as np, pandas as pd
from scipy.stats import rankdata
# Same images, same preprocessing and same bundle temperatures as notebooks A/B: the three-expert
# and specialist rows are recomputed here only so that every row of the table comes from one place.
EXTV, EXTY = {}, {}
if HAVE_RFMID:
    EXTV["RFMiD"] = ext_views(rfmid_df, "abl_rfmid")
    EXTY["RFMiD"] = rfmid_df["label"].to_numpy()[EXTV["RFMiD"]["ok"]]
if HAVE_JSIEC:
    EXTV["JSIEC"] = ext_views(jsiec_df, "abl_jsiec")
    EXTY["JSIEC"] = jsiec_df["label"].to_numpy()[EXTV["JSIEC"]["ok"]]
# REFUGE caches are keyed on the exact image list: if the set changed (different copy of the release,
# or the corrected selection), the views and logits cached by an earlier run are deleted first.
import glob as _glob, shutil as _sh, hashlib as _hl
_REF_SIG = _hl.md5("|".join(REFUGE_DF["path"]).encode()).hexdigest()[:10]
_SIG_PATH = f"{ABL_STATE}/refuge_set_signature.txt"
_old_sig = open(_SIG_PATH).read().strip() if os.path.exists(_SIG_PATH) else ""
if _old_sig != _REF_SIG:
    for _f in _glob.glob(f"{ABL_STATE}/ext_logits/REFUGE_*.npy") + _glob.glob(f"{RETF_DIR}/seed_*/ext_REFUGE*_logits.npy"):
        os.remove(_f); print("  removed stale cache:", _f)
    for _tag in ("conf_refuge", "conf_refuge_clean800"):
        if os.path.isdir(f"{VIEW_CACHE}/{_tag}"):
            _sh.rmtree(f"{VIEW_CACHE}/{_tag}"); print("  removed stale view cache:", _tag)
    os.makedirs(ABL_STATE, exist_ok=True); open(_SIG_PATH, "w").write(_REF_SIG)
    print(f"  REFUGE image set signature {_REF_SIG} (was {_old_sig or 'none'}): caches cleared.")
else:
    print(f"  REFUGE image set unchanged (signature {_REF_SIG}): cached views and logits reused.")
EXTV["REFUGE"] = ext_views(REFUGE_DF, "conf_refuge_clean800")
EXTY["REFUGE"] = REFUGE_DF["y"].to_numpy()[EXTV["REFUGE"]["ok"]]
print({k: int(v["n"]) for k, v in EXTV.items()})
assert int(EXTV["REFUGE"]["n"]) == 800 and int(EXTY["REFUGE"].sum()) == 80, "REFUGE views must be 800 images / 80 glaucoma"

BUNDLE_TEMPS = {t: EXT_BUNDLE["experts"][t]["temperature"] for t in MODEL_TAGS}
BUNDLE_TEMPS["spec::full"] = EXT_BUNDLE["specialist"]["temperature"]
R = seed_posteriors(BASE_SEED, ["full"], ext=EXTV, temps_override=BUNDLE_TEMPS)

# --- RETFound logits: internal val/test were written by the training cell; external are computed now
assert BASE_SEED in RETF["seeds"], "The table needs RETFound trained with the base seed."
def retfound_ext_logits(seed, V, ds):
    cp = f"{RETF_DIR}/seed_{seed}/ext_{ds}{'800' if ds == 'REFUGE' else ''}_logits.npy"
    if os.path.exists(cp):
        L = np.load(cp)
        if L.shape == (V["n"], C_NUM):
            return L
    m = load_retfound(seed)
    L = _run_logits(m, V["global_"], RETF["img_size"], None, [1.0])
    np.save(cp, L); del m; torch.cuda.empty_cache()
    return L

LR = {sp: np.load(f"{RETF_DIR}/seed_{BASE_SEED}/retfound_{sp}_logits.npy") for sp in ("val", "test")}
for ds, V in EXTV.items():
    LR[ds] = retfound_ext_logits(BASE_SEED, V, ds)
T_RET = fit_temperature(LR["val"], val_true)        # temperature fitted on internal validation only
P_RET = {sp: softmax_np(L / T_RET) for sp, L in LR.items()}
print(f"RETFound temperature (validation): {T_RET:.3f}")
SPLITS = ["test"] + list(EXTV)


# %%
# == Phase 18.5 - the comparison table ============================================================
import os, json, numpy as np, pandas as pd
from scipy.stats import rankdata
def gsc(P9):  return P9[:, G_IDX] / np.clip(P9[:, G_IDX] + P9[:, H_IDX], 1e-12, None)
def gsc3(S3): return S3[:, TRI_G] / np.clip(S3[:, TRI_G] + S3[:, TRI_H], 1e-12, None)
def auc_(y, s):
    r = rankdata(s); n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
def ref_stats(y, s):                   # the pre-registered rule: Glaucoma iff P(G) > P(H)
    pred = s > 0.5
    sens, spec = float(pred[y == 1].mean()), float((~pred[y == 0]).mean())
    return dict(bal=(sens + spec) / 2, auc=auc_(y, s), sens=sens, spec=spec)

S3 = R["s3"]["full"]
def mix(P9, s3):
    return apply_triangle(P9, 0.5 * tri_split(P9) + 0.5 * s3)
def stack(fn):
    return {sp: fn(sp) for sp in SPLITS}

POSTS = {
 "ConvNeXt-S (solo)":                  stack(lambda sp: R["solo"][sp]["ConvNeXt_S"]),
 "Equal soft vote (ours)":             stack(lambda sp: R["eq"][sp]),
 "Vote + fixed 50/50 mix (ours)":      stack(lambda sp: mix(R["eq"][sp], S3[sp])),
 "RETFound fine-tuned":                stack(lambda sp: P_RET[sp]),
 "RETFound as 4th expert in vote":     stack(lambda sp: (3 * R["eq"][sp] + P_RET[sp]) / 4),
 "RETFound + fixed 50/50 mix":         stack(lambda sp: mix(P_RET[sp], S3[sp])),
 "[extra] 4-expert vote + fixed mix":  stack(lambda sp: mix((3 * R["eq"][sp] + P_RET[sp]) / 4, S3[sp])),
}

def metrics_row(P):
    o = {}
    it = eval_internal(P["test"], test_true); o["int_acc"], o["int_f1"] = it["acc"], it["mf1"]
    for ds in ("RFMiD", "JSIEC"):
        if ds in EXTV:
            e = eval_external(P[ds], EXTY[ds]); o[f"{ds}_closed"], o[f"{ds}_open"] = e["acc"], e["open_acc"]
    rs = ref_stats(EXTY["REFUGE"], gsc(P["REFUGE"])); o["ref_bal"], o["ref_auc"] = rs["bal"], rs["auc"]
    o["ref_sens"], o["ref_spec"] = rs["sens"], rs["spec"]
    return o

rows = {k: metrics_row(P) for k, P in POSTS.items()}
sp_alone = ref_stats(EXTY["REFUGE"], gsc3(S3["REFUGE"]))       # disc specialist alone (3-way posterior)
SPEC_ROW = dict(ref_bal=sp_alone["bal"], ref_auc=sp_alone["auc"], ref_sens=sp_alone["sens"], ref_spec=sp_alone["spec"])
ORDER = list(rows)
ORDER.insert(3, "Disc specialist alone")
rows["Disc specialist alone"] = SPEC_ROW

def cell(r, a, b=None, na="n/a"):
    if a not in r: return na
    return f"{r[a]:.3f}" if b is None else f"{r[a]:.3f} / {r[b]:.3f}"
TAB = pd.DataFrame([{
    "Method": m,
    "Internal acc.": cell(rows[m], "int_acc"), "Internal macro-F1": cell(rows[m], "int_f1"),
    "RFMiD closed / open acc.": cell(rows[m], "RFMiD_closed", "RFMiD_open"),
    "JSIEC closed / open acc.": cell(rows[m], "JSIEC_closed", "JSIEC_open"),
    "REFUGE bal. acc.": cell(rows[m], "ref_bal"), "REFUGE AUC": cell(rows[m], "ref_auc"),
    "REFUGE sens. / spec.": cell(rows[m], "ref_sens", "ref_spec")} for m in ORDER])
print(TAB.to_string(index=False))
TAB.to_csv(f"{RETF_OUT}/retfound_table.csv", index=False)

# --- check: do the recomputed non-RETFound rows reproduce the numbers already in your table? ----
EXPECT = {
 "ConvNeXt-S (solo)":              dict(int_acc=.910, int_f1=.917, RFMiD_closed=.684, RFMiD_open=.579, JSIEC_closed=.769, JSIEC_open=.715, ref_bal=.590, ref_auc=.747),
 "Equal soft vote (ours)":         dict(int_acc=.909, int_f1=.909, RFMiD_closed=.683, RFMiD_open=.575, JSIEC_closed=.815, JSIEC_open=.773, ref_bal=.606, ref_auc=.807),
 "Vote + fixed 50/50 mix (ours)":  dict(int_acc=.910, int_f1=.911, RFMiD_closed=.809, RFMiD_open=.638, JSIEC_closed=.839, JSIEC_open=.800, ref_bal=.681, ref_auc=.885),
 "Disc specialist alone":          dict(ref_bal=.755, ref_auc=.892),
}
print("\nReproduction check (tolerance 0.002):")
n_bad = 0
for m, exp in EXPECT.items():
    for k, v in exp.items():
        if k not in rows[m]:
            continue                      # column not computed (dataset not attached)
        got = rows[m][k]; ok = abs(got - v) <= 0.002; n_bad += (not ok)
        if not ok: print(f"  MISMATCH {m} | {k}: table {v:.3f} vs recomputed {got:.3f}")
print("  all existing rows reproduced." if n_bad == 0 else
      f"  {n_bad} value(s) differ: read the note in the guide (section 'If the check fails') BEFORE using the RETFound rows.")


# %%
# == Phase 18.6 - paired bootstrap intervals for the contrasts that matter =========================
import os, json, numpy as np, pandas as pd
from scipy.stats import rankdata
BOOT_B = 10000   # as in the paper (B = 10,000, seed 2026)
def paired_boot(c_a, c_b, B=BOOT_B, seed=2026):
    d = np.asarray(c_a, float) - np.asarray(c_b, float); rng = np.random.default_rng(seed); n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def strat_boot_bal(y, s_a, s_b, B=BOOT_B, seed=2026):
    rng = np.random.default_rng(seed); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    pa, pb = s_a > 0.5, s_b > 0.5
    bal = lambda p, ip, ineg: (p[ip].mean() + (~p[ineg]).mean()) / 2
    d0 = bal(pa, pos, neg) - bal(pb, pos, neg); out = np.empty(B)
    for i in range(B):
        ip, ineg = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        out[i] = bal(pa, ip, ineg) - bal(pb, ip, ineg)
    return float(d0), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

CONTRASTS = [
 ("4-expert vote  minus  3-expert vote",         "RETFound as 4th expert in vote", "Equal soft vote (ours)"),
 ("RETFound  minus  3-expert vote",              "RETFound fine-tuned",            "Equal soft vote (ours)"),
 ("RETFound + mix  minus  RETFound",             "RETFound + fixed 50/50 mix",     "RETFound fine-tuned"),
 ("4-expert vote + mix  minus  3-expert vote + mix", "[extra] 4-expert vote + fixed mix", "Vote + fixed 50/50 mix (ours)"),
]
out = []
for label, a, b in CONTRASTS:
    r = {"contrast": label}
    ia = eval_internal(POSTS[a]["test"], test_true)["_correct"]; ib = eval_internal(POSTS[b]["test"], test_true)["_correct"]
    m_, lo, hi = paired_boot(ia, ib); r["Internal acc."] = f"{m_:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    for ds in ("RFMiD", "JSIEC"):
        if ds in EXTV:
            ca = eval_external(POSTS[a][ds], EXTY[ds])["_correct"]; cb = eval_external(POSTS[b][ds], EXTY[ds])["_correct"]
            m_, lo, hi = paired_boot(ca, cb); r[f"{ds} closed acc."] = f"{m_:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    m_, lo, hi = strat_boot_bal(EXTY["REFUGE"], gsc(POSTS[a]["REFUGE"]), gsc(POSTS[b]["REFUGE"]))
    r["REFUGE bal. acc."] = f"{m_:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    out.append(r)
CONTR = pd.DataFrame(out); print(CONTR.to_string(index=False))
CONTR.to_csv(f"{RETF_OUT}/retfound_contrasts.csv", index=False)

# --- files for the paper: markdown, LaTeX rows, and the raw probabilities ------------------------
try:
    _md = TAB.to_markdown(index=False) + "\n\n" + CONTR.to_markdown(index=False) + "\n"
except Exception:                      # 'tabulate' not installed
    _md = TAB.to_string(index=False) + "\n\n" + CONTR.to_string(index=False) + "\n"
open(f"{RETF_OUT}/retfound_table.md", "w").write(_md)
def _tex(s): return s.replace("%", r"\%").replace("&", r"\&")
with open(f"{RETF_OUT}/retfound_table_rows.tex", "w") as f:
    f.write("% paste between \\midrule and \\bottomrule; columns follow the table in the paper\n")
    for _, r in TAB.iterrows():
        f.write(" & ".join(_tex(str(v)) for v in r.values[:7]) + r" \\" + "\n")
np.savez_compressed(f"{RETF_OUT}/retfound_posteriors.npz", T_RET=T_RET,
                    **{f"ret_{sp}": P for sp, P in P_RET.items()})
json.dump(dict(retfound_config=RETF, temperature=T_RET, seed=BASE_SEED,
               n={k: int(v["n"]) for k, v in EXTV.items()}), open(f"{RETF_OUT}/retfound_run.json", "w"), indent=1, default=str)
print("\nSaved to", RETF_OUT, "->", sorted(os.listdir(RETF_OUT)))


# %%
# == Phase 18.7 - per-image REFUGE scores and internal Glaucoma/Healthy scores for the paper =======
import os, json, hashlib, shutil, numpy as np, pandas as pd
okm = EXTV["REFUGE"]["ok"]
RD = REFUGE_DF.loc[okm].reset_index(drop=True)
assert len(RD) == 800 and int(RD["y"].sum()) == 80

# the pre-registered score: P(Glaucoma) / (P(Glaucoma) + P(Healthy)); "Disc specialist alone" uses its 3-way posterior
SC = {m: gsc(POSTS[m]["REFUGE"]) for m in POSTS}
SC["Disc specialist alone"] = gsc3(S3["REFUGE"])
ref = RD[["path", "stem", "md5", "y", "part"]].copy()
for m, s in SC.items():
    ref[f"score | {m}"] = s
ref.to_csv(f"{RETF_OUT}/refuge_per_image_scores.csv", index=False)

# internal validation / test: Glaucoma vs Healthy images only (for the 90%-specificity operating point)
def _posts_for(sp):
    eq, p_ret, s3 = R["eq"][sp], P_RET[sp], S3[sp]
    return {
     "ConvNeXt-S (solo)":                  R["solo"][sp]["ConvNeXt_S"],
     "Equal soft vote (ours)":             eq,
     "Vote + fixed 50/50 mix (ours)":      mix(eq, s3),
     "RETFound fine-tuned":                p_ret,
     "RETFound as 4th expert in vote":     (3 * eq + p_ret) / 4,
     "RETFound + fixed 50/50 mix":         mix(p_ret, s3),
     "[extra] 4-expert vote + fixed mix":  mix((3 * eq + p_ret) / 4, s3),
    }
rows = []
for sp, yt in (("val", val_true), ("test", test_true)):
    sel = np.isin(yt, [G_IDX, H_IDX])
    d = pd.DataFrame({"split": sp, "y": (yt[sel] == G_IDX).astype(int)})
    for m, P in _posts_for(sp).items():
        d[f"score | {m}"] = gsc(P)[sel]
    d["score | Disc specialist alone"] = gsc3(S3[sp])[sel]
    rows.append(d)
pd.concat(rows, ignore_index=True).to_csv(f"{RETF_OUT}/internal_gh_scores.csv", index=False)
# the 'test' rows must reproduce the POSTS used in 18.5
assert np.allclose(gsc(_posts_for("test")["RETFound fine-tuned"]), gsc(POSTS["RETFound fine-tuned"]["test"]))

# quick self-check against the table printed in 18.5
for m in ("Equal soft vote (ours)", "Vote + fixed 50/50 mix (ours)", "RETFound fine-tuned", "Disc specialist alone"):
    s = ref_stats(ref["y"].to_numpy(), ref[f"score | {m}"].to_numpy())
    print(f"{m:<34} bal {s['bal']:.3f}  AUC {s['auc']:.3f}  sens {s['sens']:.3f}  spec {s['spec']:.3f}")

# one zip with everything the paper needs
shutil.make_archive("/kaggle/working/retfound_v3_outputs", "zip", RETF_OUT)
print("\nFiles in", RETF_OUT, ":", sorted(os.listdir(RETF_OUT)))
print("Download: /kaggle/working/retfound_v3_outputs.zip  (or the folder retfound_v3)")
