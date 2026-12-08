# %% [markdown]
# **common/s06_ingest.py** - Phase 0: one-pass ingest - fundus crop, learned disc ROI, disc/cup masks, anatomy composite, cache.
#
# Extracted verbatim from notebook cell(s) v3[12], v3[13], v3[14]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 0 — one-pass ingest: fundus crop, hashes, learned disc ROI, anatomy composite, cache
#
# Every source image is opened **once**, by the single function `process_image()` — the same
# function `predict_paths()` and the external evaluation (Phase 10) call, so training, deployment
# and external testing see byte-identical preprocessing. In that pass we
#
# 1. crop away the black surround to the fundus bounding box,
# 2. resize to a 512 px cache (all later epochs read this, not the 2004×1690 original),
# 3. compute the file-byte MD5, the cropped-pixel MD5 and a perceptual hash (Phase 1–2),
# 4. **localise the optic disc with the learned stage-1 segmenter** (largest component that passes
#    an area check), falling back to the v2 heuristic only when it fails — recorded per image,
# 5. cut the disc ROI from the **full-resolution** crop (v2 cut it from the 512 px cache and
#    up-sampled it, which blurred exactly the cup margin we care about),
# 6. **segment disc and cup** on that ROI with the stage-2 segmenter and measure the cup-to-disc
#    features (`ANAT_FEATS`),
# 7. compute the vessel-enhancement map of the ROI,
# 8. write an **anatomy composite** for the specialist: R = enhanced ROI luminance, G = vessel map,
#    B = disc/cup map (0 background, ~128 rim, 255 cup),
# 9. apply the configured contrast enhancement to the cached fundus crop and ROI, *after* every
#    geometric decision has been made on the raw pixels.
#
# The cache is stamped with the preprocessing settings **and a hash of the segmenter weights**: a
# cache built under different settings, or with a different segmenter, is rebuilt rather than
# silently reused.
#

# %%
GLOB_DIR = f"{CONFIG['cache_dir']}/global"; DISC_DIR = f"{CONFIG['cache_dir']}/disc"
COMP_DIR = f"{CONFIG['cache_dir']}/anat";   MASK_DIR = f"{CONFIG['cache_dir']}/discmask"
MANIFEST_PATH = f"{CONFIG['save_dir']}/manifest.csv"

def _file_md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "none"

def process_image(img, pp=None, seg=None):
    """One raw RGB fundus image -> everything every expert needs. Pure function of its inputs.

    Used identically by Phase 0, predict_paths() and Phase 10. `pp` is a preprocessing dict
    (CONFIG or bundle['preprocessing']), `seg` the {'global', 'roi'} segmenter or None.
    """
    pp = CONFIG if pp is None else pp
    seg = SEG if seg is None and "SEG" in globals() else seg
    (r0, r1, c0, c1), _full_mask = crop_fundus_bbox(img)
    crop = img[r0:r1, c0:c1]; cmask = _full_mask[r0:r1, c0:c1]
    g_raw = resize_long(crop, pp["cache_size"])
    m_small = cv2.resize(cmask.astype(np.uint8), (g_raw.shape[1], g_raw.shape[0]),
                         interpolation=cv2.INTER_NEAREST).astype(bool)

    # ---- 1. disc localisation: learned first, heuristic fallback -----------------------
    loc, cx, cy, disc_area = "heuristic", None, None, np.nan
    if seg is not None:
        pd_ = seg_predict(seg["global"], g_raw, pp["seg_global_size"])[..., 0]
        comp = largest_cc((pd_ > 0.5) & m_small)
        disc_area = comp.sum() / max(m_small.sum(), 1)
        if pp["disc_qc_min_area"] <= disc_area <= pp["disc_qc_max_area"]:
            ys, xs = np.where(comp); cy, cx = ys.mean(), xs.mean(); loc = "learned"
    if loc == "heuristic":
        cx, cy, _ = locate_disc(g_raw, m_small)

    # ---- 2. full-resolution disc ROI -------------------------------------------------
    sx, sy = crop.shape[1] / g_raw.shape[1], crop.shape[0] / g_raw.shape[0]
    side = int(round(pp["disc_roi_frac"] * min(crop.shape[:2])))
    roi_full, _ = square_crop(crop, int(round(cx * sx)), int(round(cy * sy)), side)
    roi_mask_full, _ = square_crop(cmask.astype(np.uint8), int(round(cx * sx)),
                                   int(round(cy * sy)), side)
    D = pp["disc_cache_size"]
    d_raw = cv2.resize(roi_full, (D, D), interpolation=cv2.INTER_AREA)
    d_msk = cv2.resize(roi_mask_full, (D, D), interpolation=cv2.INTER_NEAREST).astype(bool)

    # ---- 3. disc + cup on the ROI, vessel map, measurements --------------------------
    disc = cup = None
    disc_p = cup_p = np.zeros((D, D), np.float32)
    if seg is not None:
        pr = seg_predict(seg["roi"], d_raw, pp["seg_roi_size"])
        disc_p, cup_p = pr[..., 0].astype(np.float32), pr[..., 1].astype(np.float32)
        disc = largest_cc(disc_p > 0.5)
        cup = largest_cc((cup_p > 0.5) & disc) if disc.sum() else None
        if disc.sum() == 0:
            disc = None
    vmap = vessel_map(d_raw, d_msk, tuple(pp.get("vessel_kernel_fracs", (0.03, 0.06))))
    feats = anatomy_features(disc, cup, vmap)

    # ---- 4. enhancement + anatomy composite ------------------------------------------
    g512 = enhance_cfg(g_raw, pp)
    d384 = enhance_cfg(d_raw, pp)
    lum = cv2.cvtColor(d384, cv2.COLOR_RGB2GRAY)
    dc = np.clip(0.5 * disc_p + 0.5 * (cup_p * (disc_p > 0.5)), 0, 1)
    comp_img = np.stack([lum, (vmap * 255).astype(np.uint8), (dc * 255).astype(np.uint8)], -1)
    mask_img = np.zeros((D, D), np.uint8)
    if disc is not None:
        mask_img[disc] = 128
        if cup is not None:
            mask_img[cup] = 255
    return dict(g512=g512, d384=d384, comp=comp_img, mask=mask_img, feats=feats,
                loc_method=loc, disc_area_global=float(disc_area),
                disc_ok=bool(loc == "learned" or seg is None))

def _find_prebuilt_manifest():
    for m in sorted(glob.glob("/kaggle/input/**/manifest.csv", recursive=True)):
        root = Path(m).parent
        if (root/"cache_v3"/"global").is_dir():
            return m, str(root/"cache_v3")
    return None, None

_pre_manifest, _pre_cache = _find_prebuilt_manifest()

PRE_KEY = {k: (list(CONFIG[k]) if isinstance(CONFIG[k], tuple) else CONFIG[k])
           for k in ["preprocess_mode", "clahe_clip_limit", "clahe_tile_grid",
                     "graham_sigma_frac", "graham_alpha", "graham_beta", "cache_size",
                     "disc_cache_size", "disc_roi_frac", "vessel_kernel_fracs",
                     "disc_qc_min_area", "disc_qc_max_area"]}
PRE_KEY["cache_version"] = "v3-anatomy"
PRE_KEY["segmenter"] = (_file_md5(f"{BUNDLE_DIR}/seg_roi.pt") + _file_md5(f"{BUNDLE_DIR}/seg_global.pt")
                        if SEG is not None else "none")
CACHE_META = f"{CONFIG['cache_dir']}/cache_meta.json"

def _cache_key_matches(meta_path):
    try:
        return json.load(open(meta_path)) == PRE_KEY
    except Exception:
        return False

_local_ok = os.path.exists(MANIFEST_PATH) and _cache_key_matches(CACHE_META)
if os.path.exists(MANIFEST_PATH) and not _local_ok:
    print("Local manifest exists but its cache was built under different settings or a different "
          "segmenter - rebuilding from source.")
_pre_ok = bool(_pre_manifest) and _cache_key_matches(f"{_pre_cache}/cache_meta.json")

if _local_ok:
    manifest = pd.read_csv(MANIFEST_PATH)
    print(f"Loaded local manifest ({len(manifest)} rows) - ingest skipped.")
elif _pre_ok:
    manifest = pd.read_csv(_pre_manifest)
    for col, sub in [("gpath", "global"), ("dpath", "disc"), ("cpath", "anat"), ("mpath", "discmask")]:
        manifest[col] = manifest[col].str.replace(rf"^.*/cache_v3/{sub}/",
                                                  f"{_pre_cache}/{sub}/", regex=True)
    GLOB_DIR, DISC_DIR = f"{_pre_cache}/global", f"{_pre_cache}/disc"
    COMP_DIR, MASK_DIR = f"{_pre_cache}/anat", f"{_pre_cache}/discmask"
    manifest.to_csv(MANIFEST_PATH, index=False)
    json.dump(PRE_KEY, open(CACHE_META, "w"), indent=2)
    print(f"Loaded prebuilt manifest from {_pre_manifest} ({len(manifest)} rows) - ingest skipped.")
else:
    for cls in classes:
        for d in (GLOB_DIR, DISC_DIR, COMP_DIR, MASK_DIR):
            os.makedirs(f"{d}/{cls}", exist_ok=True)
    rows, t0, n_bad = [], time.time(), 0
    for i, (p, y) in enumerate(zip(raw_paths, raw_labels)):
        try:
            fb = Path(p).read_bytes()
            img = np.array(Image.open(io.BytesIO(fb)).convert("RGB"))
        except Exception as e:
            n_bad += 1; print(f"  unreadable, skipped: {p} ({e})"); continue
        out = process_image(img)
        cls = classes[y]; stem = Path(p).stem
        gpath, dpath = f"{GLOB_DIR}/{cls}/{stem}.jpg", f"{DISC_DIR}/{cls}/{stem}.jpg"
        cpath, mpath = f"{COMP_DIR}/{cls}/{stem}.png", f"{MASK_DIR}/{cls}/{stem}.png"
        Image.fromarray(out["g512"]).save(gpath, quality=95)
        Image.fromarray(out["d384"]).save(dpath, quality=95)
        Image.fromarray(out["comp"]).save(cpath)               # lossless: it carries masks
        Image.fromarray(out["mask"]).save(mpath)
        g512 = out["g512"]
        rows.append(dict(key=img_key(p), src=str(p), cls=cls, label=int(y),
                         gpath=gpath, dpath=dpath, cpath=cpath, mpath=mpath,
                         md5_file=md5_bytes(fb),
                         md5_pix=md5_bytes(np.ascontiguousarray(g512).tobytes()
                                           + str(g512.shape).encode()),
                         phash=phash64(g512), disc_ok=out["disc_ok"],
                         loc_method=out["loc_method"], disc_area_global=out["disc_area_global"],
                         h=int(img.shape[0]), w=int(img.shape[1]), **out["feats"]))
        if (i+1) % 500 == 0:
            el = time.time()-t0
            print(f"  ingested {i+1}/{len(raw_paths)}  ({el:.0f}s, eta {el/(i+1)*(len(raw_paths)-i-1):.0f}s)")
    manifest = pd.DataFrame(rows)
    manifest.to_csv(MANIFEST_PATH, index=False)
    json.dump(PRE_KEY, open(CACHE_META, "w"), indent=2)
    print(f"Ingest done: {len(manifest)} images cached in {time.time()-t0:.0f}s "
          f"({n_bad} unreadable). Manifest -> {MANIFEST_PATH}")

manifest = manifest.reset_index(drop=True)
manifest["phash"] = manifest["phash"].astype(np.uint64)

THUMB_PATH = f"{CONFIG['save_dir']}/thumbs.npy"
if os.path.exists(THUMB_PATH) and len(np.load(THUMB_PATH, mmap_mode="r")) == len(manifest):
    THUMBS = np.load(THUMB_PATH)
    print("Loaded cached thumbnails.")
else:
    print(f"Building {THUMB_PX}x{THUMB_PX} thumbnails for the near-duplicate audit ...")
    THUMBS = np.stack([thumb_gray(np.array(Image.open(p).convert("RGB"))) for p in manifest["gpath"]])
    np.save(THUMB_PATH, THUMBS)

# ---- localisation / segmentation quality control on OUR corpus ------------------------
LOC_QC = manifest.groupby("cls").agg(
    n=("label", "size"),
    learned_localisation=("loc_method", lambda s: float((s == "learned").mean())),
    disc_segmented=("seg_ok", "mean"),
    median_vcdr=("vcdr", "median"), median_disc_area=("disc_area_frac", "median")).round(4)
LOC_QC.loc["ALL"] = [len(manifest), float((manifest["loc_method"] == "learned").mean()),
                     float(manifest["seg_ok"].mean()), float(manifest["vcdr"].median()),
                     float(manifest["disc_area_frac"].median())]
LOC_QC.to_csv(f"{TAB_DIR}/anatomy_qc_by_class.csv")
print(f"Learned disc localisation passed QC on "
      f"{100*(manifest['loc_method']=='learned').mean():.1f}% of images "
      f"(the rest used the v2 heuristic); disc segmented on {100*manifest['seg_ok'].mean():.1f}%.")
print(LOC_QC.to_string())
manifest.head(3)


# %%
# ── QC: fundus crop, disc ROI with the learned disc/cup contours, vessel map, composite ──
show = [manifest[manifest["cls"] == c].iloc[0] for c in classes if (manifest["cls"] == c).any()]
fig, axes = plt.subplots(4, len(show), figsize=(2.0*len(show), 8.4), squeeze=False)
for j, r in enumerate(show):
    roi = np.array(Image.open(r["dpath"]).convert("RGB")).copy()
    msk = np.array(Image.open(r["mpath"]))
    for lvl, col in [(128, (0, 255, 0)), (255, (255, 0, 0))]:
        cn, _ = cv2.findContours((msk >= lvl).astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(roi, cn, -1, col, 2)
    comp = np.array(Image.open(r["cpath"]))
    for i, (im, cm) in enumerate([(np.array(Image.open(r["gpath"])), None), (roi, None),
                                  (comp[..., 1], "gray"), (comp, None)]):
        axes[i, j].imshow(im, cmap=cm); axes[i, j].axis("off")
    axes[0, j].set_title(f"{CLASS_SHORT.get(r['cls'], r['cls'][:10])}\n({r['loc_method']})", fontsize=8)
for i, lbl in enumerate(["fundus crop", "disc ROI + disc/cup", "vessel map", "anatomy composite"]):
    axes[i, 0].text(-0.08, 0.5, lbl, transform=axes[i, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=8)
fig.suptitle("Phase 0 QC - learned disc localisation, disc (green) / cup (red), vessel map and "
             "the specialist's composite input", fontweight="bold", fontsize=11)
plt.tight_layout(); fig.savefig(f"{FIG_DIR}/01_ingest_qc.png", dpi=150, bbox_inches="tight"); plt.show()

# ── do the measured features carry the signal they should? (descriptive, all images) ──
_tri = [c for c in classes if CLASS_SHORT.get(c, c) in CONFIG["triangle"]]
_df = manifest[manifest["seg_ok"] == 1].copy()
_df["class"] = [CLASS_SHORT.get(c, c) for c in _df["cls"]]
if len(_df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, f, ttl in zip(axes, ["vcdr", "disc_area_frac", "disc_ecc"],
                          ["vertical cup-to-disc ratio", "disc area / ROI area", "disc eccentricity"]):
        order = [s for s in SHORT if s in set(_df["class"])]
        sns.boxplot(data=_df, x="class", y=f, order=order, ax=ax, fliersize=1.5,
                    palette=["tab:red" if s in CONFIG["triangle"] else "tab:gray" for s in order])
        ax.set_title(ttl, fontweight="bold"); ax.tick_params(axis="x", rotation=40); ax.set_xlabel("")
    fig.suptitle("Measured disc anatomy by class (red: the Glaucoma/Healthy/Myopia triangle)",
                 fontweight="bold")
    plt.tight_layout(); fig.savefig(f"{FIG_DIR}/02a_anatomy_features_by_class.png", dpi=150,
                                    bbox_inches="tight"); plt.show()
    ANAT_BY_CLASS = _df.groupby("class")[[f for f in ANAT_FEATS if f != "seg_ok"]].median().round(4)
    ANAT_BY_CLASS.to_csv(f"{TAB_DIR}/anatomy_features_median_by_class.csv")
    print(ANAT_BY_CLASS.to_string())
else:
    ANAT_BY_CLASS = None
    print("No segmented discs - anatomy feature plots skipped.")
