# %% [markdown]
# **common/s09_data.py** - Augmentation (training images only), standardised anatomy features, Dataset / loaders.
#
# Extracted verbatim from notebook cell(s) v3[21], v3[22]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Datasets and augmentation
#
# All three views (`global` fundus crop, `disc` ROI, `anat` anatomy composite) are served by the same
# `Dataset` class; a model declares which one it wants in its spec. Images come from the 512px / 384px cache, so an epoch
# is I/O-cheap and higher input resolutions become affordable.
#
# Augmentation is deliberately conservative — horizontal flip, small rotation, mild affine jitter and
# mild brightness/contrast. Colour is diagnostic on this corpus (macular scar, retinitis pigmentosa),
# so hue is left alone. Augmentation is applied **on the fly to training images only**, after
# duplicate removal and after the split; the anatomy composite gets geometric augmentation only.

# %%
def make_tf(img_size, train=False, photometric=True):
    """Conservative augmentation, TRAINING images only (applied on the fly, after dedup)."""
    aug = [A.Resize(img_size, img_size)]
    if train:
        aug.append(A.HorizontalFlip(p=0.5))
        try:
            aug.append(A.Affine(scale=(0.92, 1.08), translate_percent=(-0.04, 0.04),
                                rotate=(-15, 15), p=0.7))
        except Exception:
            aug.append(A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5))
        if photometric:                 # never on the anatomy composite: its channels are maps
            aug.append(A.RandomBrightnessContrast(0.12, 0.12, p=0.5))
    aug += [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    return A.Compose(aug)

# ── standardised anatomy features (statistics from TRAIN only) ─────────────────────
_ftr = pool_feats_raw[indices_dict["train"]] if "indices_dict" in globals() else pool_feats_raw
FEAT_MEAN = np.nanmean(np.where(np.isfinite(_ftr), _ftr, np.nan), 0)
FEAT_STD  = np.nanstd(np.where(np.isfinite(_ftr), _ftr, np.nan), 0)
FEAT_MEAN = np.where(np.isfinite(FEAT_MEAN), FEAT_MEAN, 0.0)
FEAT_STD  = np.where(np.isfinite(FEAT_STD) & (FEAT_STD > 1e-6), FEAT_STD, 1.0)
SEG_OK_COL = ANAT_FEATS.index("seg_ok")

def std_feats(Fr, mean=None, std=None):
    """Standardise; missing values -> 0 (the mean); seg_ok is kept as a raw 0/1 indicator."""
    mean = FEAT_MEAN if mean is None else np.asarray(mean)
    std = FEAT_STD if std is None else np.asarray(std)
    Z = (np.asarray(Fr, float) - mean) / std
    Z = np.where(np.isfinite(Z), Z, 0.0)
    Z[:, SEG_OK_COL] = np.nan_to_num(np.asarray(Fr, float)[:, SEG_OK_COL])
    return Z.astype(np.float32)

POOL_FEATS = std_feats(pool_feats_raw)

class FundusDataset(Dataset):
    """view='global' -> fundus crop, 'disc' -> enhanced disc ROI, 'anat' -> anatomy composite.

    `label_map` (optional) remaps the 9-way labels (the specialist trains on 3 classes);
    `with_feats` adds the standardised anatomy features to every item.
    """
    def __init__(self, indices, view="global", transform=None, return_index=False,
                 with_feats=False, label_map=None):
        self.indices = np.asarray(indices)
        src = {"global": pool_paths_g, "disc": pool_paths_d, "anat": pool_paths_c}[view]
        self.paths = [src[i] for i in self.indices]
        lab = pool_labels[self.indices]
        self.labels = np.array([label_map.get(int(l), -1) for l in lab]) if label_map else lab
        self.transform, self.return_index, self.with_feats = transform, return_index, with_feats
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = np.array(Image.open(self.paths[i]).convert("RGB"))
        if self.transform: img = self.transform(image=img)["image"]
        y = int(self.labels[i]); gi = int(self.indices[i])
        if self.with_feats:
            f = torch.from_numpy(POOL_FEATS[gi])
            return (img, f, y, gi) if self.return_index else (img, f, y)
        return (img, y, gi) if self.return_index else (img, y)

def make_loaders(spec, train_index=False):
    v, sz, bs, nw = spec["view"], spec["img_size"], spec["batch_size"], CONFIG["num_workers"]
    tr = FundusDataset(indices_dict["train"], v, make_tf(sz, True), return_index=train_index)
    vl = FundusDataset(indices_dict["val"],   v, make_tf(sz, False))
    te = FundusDataset(indices_dict["test"],  v, make_tf(sz, False))
    return (DataLoader(tr, bs, shuffle=True,  num_workers=nw, drop_last=len(tr) > bs, pin_memory=True),
            DataLoader(vl, bs, shuffle=False, num_workers=nw, pin_memory=True),
            DataLoader(te, bs, shuffle=False, num_workers=nw, pin_memory=True))

print("Dataset / loader factory ready. Augmentation: training split only, on the fly.")
