# %% [markdown]
# **common/s03_dataset.py** - Dataset scan (nine classes, Pterygium excluded) and class-distribution plot.
#
# Extracted verbatim from notebook cell(s) v3[6], v3[7], v3[8]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Dataset scan & EDA
#
# Nine colour-fundus classes. `Pterygium` (17 anterior-segment images) is excluded: it is not a
# fundus photograph and does not belong in the same label space.

# %%
CLASS_SHORT = {
    "Central Serous Chorioretinopathy": "CSC", "Diabetic Retinopathy": "DR",
    "Disc Edema": "DiscEdema", "Glaucoma": "Glaucoma", "Healthy": "Healthy",
    "Macular Scar": "MacScar", "Myopia": "Myopia", "Retinal Detachment": "RetDet",
    "Retinitis Pigmentosa": "RP",
}
CLASS_SHORT.update({f"{k}_Color_Fundus": v for k, v in list(CLASS_SHORT.items())})

def resolve_data_dir(cfg):
    p = Path(cfg["data_dir"])
    if p.is_dir():
        return p
    # fall back to searching the mounted Kaggle inputs for a folder holding the class directories
    for cand in sorted(glob.glob("/kaggle/input/**/", recursive=True)):
        cp = Path(cand)
        names = {d.name for d in cp.iterdir() if d.is_dir()} if cp.is_dir() else set()
        if {"Glaucoma", "Healthy", "Myopia"} <= names or \
           {"Glaucoma_Color_Fundus", "Healthy_Color_Fundus"} <= names:
            print("Auto-discovered dataset root:", cp)
            return cp
    raise FileNotFoundError(f"Could not find the dataset. Set CONFIG['data_dir'] (tried {p}).")

data_dir = resolve_data_dir(CONFIG)
class_folders = sorted([d for d in data_dir.iterdir()
                        if d.is_dir() and "Pterygium" not in d.name])
classes      = [d.name for d in class_folders]
class_to_idx = {c: i for i, c in enumerate(classes)}
SHORT        = [CLASS_SHORT.get(c, c[:12]) for c in classes]
C_NUM        = len(classes)

# healthy vs any-disease grouping used by the domain-aware group loss
HEALTHY_IDX = [i for i, s in enumerate(SHORT) if s == "Healthy"]
assert len(HEALTHY_IDX) == 1, f"expected exactly one Healthy class, found {HEALTHY_IDX}"
HEALTHY_IDX = HEALTHY_IDX[0]

raw_paths, raw_labels, class_counts = [], [], {}
for folder in class_folders:
    # NB: glob is case-insensitive on Windows/macOS, so '*.jpg' and '*.JPG' return the same
    # files there. Deduplicate by resolved path or every image is counted twice.
    imgs = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        imgs.extend(folder.glob(ext))
    imgs = sorted(dict.fromkeys(str(p) for p in imgs))
    imgs = [Path(p) for p in imgs]
    class_counts[folder.name] = len(imgs)
    raw_paths.extend(imgs); raw_labels.extend([class_to_idx[folder.name]] * len(imgs))

if SMOKE:   # dry run: a small class-stratified subset, so the whole notebook runs in minutes
    _keep = [i for k in range(len(class_folders)) for i in [j for j, l in enumerate(raw_labels) if l == k][:40]]
    raw_paths = [raw_paths[i] for i in _keep]; raw_labels = [raw_labels[i] for i in _keep]
    print(f"SMOKE: using {len(raw_paths)} images")
print(f"Raw images: {len(raw_paths)} | classes: {C_NUM}")
for c in sorted(class_counts, key=lambda x: -class_counts[x]):
    print(f"  {CLASS_SHORT.get(c, c):10s}: {class_counts[c]:5d}")
print(f"Imbalance ratio (max/min): {max(class_counts.values())/min(class_counts.values()):.1f}x")

# %%
pairs = sorted(zip(SHORT, [class_counts[c] for c in classes]), key=lambda x: -x[1])
s_, c_ = zip(*pairs)
fig, ax = plt.subplots(figsize=(12, 4.2))
bars = ax.bar(s_, c_, color=plt.cm.viridis(np.linspace(0.15, 0.85, C_NUM)), edgecolor="white")
for b, v in zip(bars, c_):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+8, str(v), ha="center", fontsize=9, fontweight="bold")
ax.set_title("Class distribution — raw corpus (Pterygium excluded)", fontsize=13, fontweight="bold")
ax.set_ylabel("images"); plt.xticks(rotation=30, ha="right"); plt.tight_layout()
fig.savefig(f"{FIG_DIR}/00_class_distribution_raw.png", dpi=150, bbox_inches="tight"); plt.show()
