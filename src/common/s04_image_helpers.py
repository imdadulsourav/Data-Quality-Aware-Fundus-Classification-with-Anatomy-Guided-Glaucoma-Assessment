# %% [markdown]
# **common/s04_image_helpers.py** - Fundus crop, disc fallback localiser, hashing, Graham-lite/CLAHE enhancement, vessel map, cup-to-disc measurements (Supplementary S1.2-S1.3).
#
# Extracted verbatim from notebook cell(s) v3[9], v3[10]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 0a — a learned optic disc + cup segmenter (replaces v2's brightness heuristic)
#
# v2 located the optic disc by blurring the image and taking the brightest point. That is cheap,
# but it fails silently on bright lesions, peripapillary atrophy and illumination artefacts, and it
# measures nothing about the disc. Three of the nine classes (Glaucoma, Myopia, Disc Edema) are
# decided largely at the disc, so v3 learns it.
#
# **Two stages, one architecture.** A small U-Net (a `timm` encoder, ImageNet-initialised, with a
# light decoder) is trained twice on a public disc/cup dataset:
#
# 1. **Stage 1 — localisation**, on the whole fundus crop (letterboxed to `seg_global_size`): the
#    largest disc component gives the disc centre.
# 2. **Stage 2 — disc + cup**, on a disc-centred ROI cut from the **full-resolution** image
#    (`disc_roi_frac` of the fundus short side, the same field of view the anatomy specialist
#    sees), with random centre jitter during training so it tolerates stage-1 error.
#
# **Datasets.** Attach any one of REFUGE, Drishti-GS, ORIGA, RIM-ONE or PAPILA (or a Kaggle mirror)
# and add its path to `CONFIG["seg_roots"]` or `FUNDUS_SEG_ROOT`. Image/mask pairs are matched by
# file name, and the mask convention is detected automatically: a single mask with three levels
# (REFUGE: 0 cup / 128 rim / 255 background, or index masks 0/1/2), or separate disc and cup masks
# (Drishti/ORIGA style, soft maps thresholded at half range). Datasets that ship disc-centred crops
# rather than whole fundus images are recognised (disc area > 15% of the image) and used for
# stage 2 only. A sample of decoded masks is plotted so the parsing can be checked by eye.
#
# **Honest reporting.** The segmentation corpus is split 70/15/15; the middle part selects the
# checkpoint and only the last part is used for the Dice and vertical-CDR error reported in the
# results file. The segmenter never sees an image from the classification corpus, and it was
# trained on a different camera, so Phase 0 also reports how often its output passes quality
# control on our images; when it does not, that image falls back to the v2 heuristic and is
# flagged (`loc_method = 'heuristic'`).
#
# If no segmentation dataset is found, the notebook still runs: every image uses the heuristic,
# cup-to-disc features are missing, and the results file states that **no anatomy claim can be
# made**.
#

# %%
from scipy.fft import dct

# ── fundus geometry ────────────────────────────────────────────────────────────
def fundus_mask(img, tol=12):
    """Boolean mask of the illuminated retinal disc, robust to a few hot pixels."""
    g = img.mean(axis=2)
    m = g > tol
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                         np.ones((7, 7), np.uint8)).astype(bool)
    return m if m.sum() > 0.05 * m.size else (g > tol)

def crop_fundus_bbox(img, frac=0.01):
    """(r0, r1, c0, c1) of the tight box around the retinal disc, plus the full-image mask."""
    m = fundus_mask(img)
    h, w = img.shape[:2]
    if m.sum() == 0:
        return (0, h, 0, w), np.ones((h, w), bool)
    cols = np.where(m.sum(0) > m.shape[0]*frac)[0]
    rows = np.where(m.sum(1) > m.shape[1]*frac)[0]
    if len(cols) == 0 or len(rows) == 0:
        return (0, h, 0, w), m
    return (int(rows.min()), int(rows.max())+1, int(cols.min()), int(cols.max())+1), m

def crop_fundus(img, frac=0.01):
    """Tight bounding box around the retinal disc; returns the crop and the mask crop."""
    (r0, r1, c0, c1), m = crop_fundus_bbox(img, frac)
    return img[r0:r1, c0:c1], m[r0:r1, c0:c1]

def resize_long(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    return cv2.resize(img, (max(1, int(round(w*s))), max(1, int(round(h*s)))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)

def letterbox(img, size, interp=cv2.INTER_AREA):
    """Pad to a square (black) and resize to size x size. Returns (img, (scale, top, left))."""
    h, w = img.shape[:2]; s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    if img.ndim == 3:
        canvas = np.zeros((s, s, img.shape[2]), img.dtype)
    else:
        canvas = np.zeros((s, s), img.dtype)
    canvas[top:top+h, left:left+w] = img
    out = cv2.resize(canvas, (size, size), interpolation=interp)
    return out, (size / s, top, left)

def unletterbox(arr, params, h, w):
    """Inverse of letterbox for a [S, S, ...] prediction map -> [h, w, ...]."""
    scale, top, left = params
    s = max(h, w)
    big = cv2.resize(arr, (s, s), interpolation=cv2.INTER_LINEAR)
    return big[top:top+h, left:left+w]

# ── classical optic-disc localisation (v2) — now only the per-image FALLBACK ─────
def locate_disc(img, mask):
    """Brightest large structure in the red+green response (v2's localiser).

    v3 uses the learned segmenter first; this runs only when the segmenter is unavailable or
    its output fails quality control, and every such image is flagged in the manifest.
    """
    h, w = img.shape[:2]
    v = 0.5*img[..., 0].astype(np.float32) + 0.5*img[..., 1].astype(np.float32)
    k = max(3, int(0.07*min(h, w)) | 1)
    blur = cv2.GaussianBlur(v, (0, 0), sigmaX=max(1.0, k/3.0))
    er = cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8))
    if er.sum() < 0.05*mask.sum():
        er = mask.astype(np.uint8)
    if er.sum() == 0:
        return w//2, h//2, False
    blur = np.where(er > 0, blur, -1.0)
    y, x = np.unravel_index(int(np.argmax(blur)), blur.shape)
    return int(x), int(y), True

def square_crop(img, cx, cy, side):
    """Square crop of `side` px centred on (cx, cy), shifted to stay inside the image."""
    h, w = img.shape[:2]
    side = int(max(16, min(side, min(h, w))))
    x0 = int(np.clip(cx - side//2, 0, w - side)); y0 = int(np.clip(cy - side//2, 0, h - side))
    return img[y0:y0+side, x0:x0+side], (x0, y0, side)

def largest_cc(binary):
    """Largest 8-connected component of a boolean mask (empty mask if there is none)."""
    b = binary.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1:
        return np.zeros_like(binary, bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k

# ── hashing ────────────────────────────────────────────────────────────────────
def md5_bytes(b):
    return hashlib.md5(b).hexdigest()

def phash64(img_rgb):
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    v = d.flatten()[1:]
    bits = (v > np.median(v)).astype(np.uint8)
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h

THUMB_PX = 64

def thumb_gray(img_rgb, size=THUMB_PX):
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)

def img_key(p):
    p = Path(p); return f"{p.parent.name}/{p.name}"

# ── contrast / illumination enhancement (applied once, at cache-build time) ────
def apply_clahe_lab(img_rgb, clip_limit=2.5, tile_grid_size=(8, 8)):
    """CLAHE on the LAB L-channel only: local contrast up, hue/chroma untouched."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2RGB)

def apply_graham_lite(img_rgb, sigma_frac=1/30, alpha=1.0, beta=-0.5, gamma_offset=128):
    """De-tuned, scale-adaptive Ben Graham preprocessing (alpha*I + beta*blur(I) + offset)."""
    h, w = img_rgb.shape[:2]
    sigma = max(3.0, sigma_frac * min(h, w))
    blurred = cv2.GaussianBlur(img_rgb, (0, 0), sigma)
    return cv2.addWeighted(img_rgb, alpha, blurred, beta, gamma_offset)

def enhance_fundus(img_rgb, mode="clahe", clahe_clip=2.5, clahe_tile=(8, 8),
                   graham_sigma_frac=1/30, graham_alpha=1.0, graham_beta=-0.5):
    """Single dispatch point, used identically at ingest, in predict_paths() and Phase 10."""
    if mode == "none":
        return img_rgb
    if mode == "clahe":
        return apply_clahe_lab(img_rgb, clahe_clip, clahe_tile)
    if mode == "graham_lite":
        return apply_graham_lite(img_rgb, graham_sigma_frac, graham_alpha, graham_beta)
    if mode == "graham_lite+clahe":
        g = apply_graham_lite(img_rgb, graham_sigma_frac, graham_alpha, graham_beta)
        return apply_clahe_lab(g, clahe_clip, clahe_tile)
    raise ValueError(f"unknown preprocess_mode: {mode}")

def enhance_cfg(img_rgb, pp):
    """enhance_fundus() driven by a CONFIG / bundle['preprocessing'] dict."""
    return enhance_fundus(img_rgb, pp.get("preprocess_mode", "none"),
                          pp.get("clahe_clip_limit", 2.5),
                          tuple(pp.get("clahe_tile_grid", (8, 8))),
                          pp.get("graham_sigma_frac", 1/30), pp.get("graham_alpha", 1.0),
                          pp.get("graham_beta", -0.5))

# ── vessel-enhancement map (classical; NOT a learned vessel segmenter) ──────────
def vessel_map(img_rgb, mask=None, kernel_fracs=(0.03, 0.06)):
    """Multi-scale morphological black-top-hat on the CLAHE'd green channel, in [0, 1].

    Vessels are thin dark structures on the green channel; a black top-hat (closing minus
    image) with a structuring element wider than a vessel keeps them and suppresses the slowly
    varying background, including the bright disc itself. Kernel sizes scale with the ROI side.
    """
    g = img_rgb[..., 1]
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    side = min(g.shape[:2]); out = np.zeros(g.shape, np.float32)
    for f in kernel_fracs:
        k = max(3, int(round(f * side)) | 1)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        out = np.maximum(out, cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se).astype(np.float32))
    if mask is not None:
        out = out * mask.astype(np.float32)
    pos = out[out > 0]
    hi = float(np.percentile(pos, 99.5)) if pos.size else 1.0
    return np.clip(out / max(hi, 1e-6), 0.0, 1.0)

# ── anatomical measurements from the disc / cup masks ──────────────────────────
ANAT_FEATS = ["vcdr", "hcdr", "acdr", "disc_area_frac", "disc_ecc", "rim_min_ratio",
              "cup_offset", "vessel_density_disc", "seg_ok"]

def anatomy_features(disc, cup, vmap):
    """Cup-to-disc and disc-shape measurements on the ROI. NaN where they are undefined.

    vcdr / hcdr   vertical / horizontal cup-to-disc diameter ratio (the glaucoma workhorse)
    acdr          cup-to-disc area ratio
    disc_area_frac disc area / ROI area (the ROI is a fixed fraction of the fundus, so this is a
                   disc-size proxy; myopic discs are often large and tilted)
    disc_ecc      1 - minor/major axis of the fitted ellipse (tilted, oval myopic discs)
    rim_min_ratio thinnest of the four rim widths (top, bottom, left, right) / disc height
    cup_offset    cup-centre to disc-centre distance / disc height
    vessel_density_disc mean vessel-map response inside the disc
    seg_ok        1 if a plausible disc was segmented, else 0 (and the rest are NaN)
    """
    out = {k: np.nan for k in ANAT_FEATS}; out["seg_ok"] = 0.0
    if disc is None or disc.sum() < 20:
        return out
    disc = largest_cc(disc)
    cup = (largest_cc(cup & disc) if cup is not None else np.zeros_like(disc))
    ys, xs = np.where(disc)
    dh, dw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    cy, cx = ys.mean(), xs.mean()
    if cup.sum() > 0:
        cys, cxs = np.where(cup)
        ch, cw = cys.max() - cys.min() + 1, cxs.max() - cxs.min() + 1
        out.update(vcdr=ch / dh, hcdr=cw / dw, acdr=cup.sum() / disc.sum(),
                   cup_offset=float(np.hypot(cys.mean() - cy, cxs.mean() - cx) / dh))
        col, row = int(round(cx)), int(round(cy))
        col = int(np.clip(col, 0, disc.shape[1]-1)); row = int(np.clip(row, 0, disc.shape[0]-1))
        dcol, ccol = np.where(disc[:, col])[0], np.where(cup[:, col])[0]
        drow, crow = np.where(disc[row, :])[0], np.where(cup[row, :])[0]
        rims = []
        if len(dcol) and len(ccol):
            rims += [ccol.min() - dcol.min(), dcol.max() - ccol.max()]
        if len(drow) and len(crow):
            rims += [crow.min() - drow.min(), drow.max() - crow.max()]
        out["rim_min_ratio"] = (max(0.0, float(min(rims))) / dh) if rims else np.nan
    else:
        out.update(vcdr=0.0, hcdr=0.0, acdr=0.0, cup_offset=0.0, rim_min_ratio=0.5)
    out["disc_area_frac"] = float(disc.sum() / disc.size)
    cnts, _ = cv2.findContours(disc.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts and len(max(cnts, key=len)) >= 5:
        (_, _), (a1, a2), _ = cv2.fitEllipse(max(cnts, key=len))
        out["disc_ecc"] = float(1.0 - min(a1, a2) / max(max(a1, a2), 1e-6))
    out["vessel_density_disc"] = float(vmap[disc].mean()) if vmap is not None else np.nan
    out["seg_ok"] = 1.0
    return out

print("Ingest helpers ready.")
