# %% [markdown]
# **common/s01_config.py** - The single CONFIG dict, the expert specs (ConvNeXt-S, EfficientNetV2-S, DenseNet-169) and the anatomy-specialist spec. Every path can be overridden with an environment variable.
#
# Extracted verbatim from notebook cell(s) v3[2], v3[3]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Configuration
#
# One dict drives the whole pipeline. The blocks that matter most are **Phase 0a** (which disc/cup
# dataset trains the segmenter), **Phase 1** (label-conflict removal), **Phase 2** (split mode),
# `MODEL_SPECS` (the global experts), `SPECIALIST_SPEC` (the anatomy specialist) and `seeds`
# (every model is trained once per seed; the expert-retirement rule and the anatomy claim rule both
# need more than one seed). Every path can be overridden with an environment variable
# (`FUNDUS_DATA_DIR`, `FUNDUS_SEG_ROOT`, `FUNDUS_RFMID_ROOT`, `FUNDUS_JSIEC_ROOT`, `FUNDUS_SAVE_DIR`,
# `FUNDUS_OUT_DIR`), so the notebook also runs outside Kaggle.
#

# %%
def _env(name, default):
    """Environment override for a path, so the notebook also runs outside Kaggle."""
    return os.environ.get(name, default)

CONFIG = {
    # ── paths ───────────────────────────────────────────────────────────────
    "data_dir"  : _env("FUNDUS_DATA_DIR", "/kaggle/input/datasets/saadrafi81/eye-disease/Original Dataset"),
    "save_dir"  : _env("FUNDUS_SAVE_DIR", "/kaggle/working/fundus_v3"),
    "cache_dir" : _env("FUNDUS_CACHE_DIR", "/kaggle/working/cache_v3"),
    "out_dir"   : _env("FUNDUS_OUT_DIR", "/kaggle/working"),   # RESULTS_ALL.md / .json / zip land here
    "seed"      : 42,
    "seeds"     : [42, 1337, 2025],   # every expert and the specialist are trained once per seed
    "pretrained": True,               # ImageNet weights from timm (needs Kaggle internet ON)

    # ── Phase 0a: learned optic disc + cup segmenter ────────────────────────
    # Any public disc/cup dataset attached on Kaggle. Candidates are tried in order, then
    # /kaggle/input is searched. Layout is auto-detected (see Phase 0a); set seg_layout to force it.
    "seg_roots" : [r for r in [_env("FUNDUS_SEG_ROOT", "")] if r] + [
        "/kaggle/input/refuge", "/kaggle/input/refuge2", "/kaggle/input/refuge-dataset",
        "/kaggle/input/drishti-gs", "/kaggle/input/drishtigs", "/kaggle/input/origa",
        "/kaggle/input/rim-one", "/kaggle/input/papila"],
    "seg_layout"        : "auto",     # 'auto' | 'refuge' (one mask: 0 cup / 128 rim / 255 bg)
                                      # | 'index' (one mask: 0 bg / 1 disc / 2 cup) | 'two_masks'
    "seg_encoder"       : "resnet34",
    "seg_global_size"   : 512,        # stage 1: disc localisation on the whole fundus crop
    "seg_roi_size"      : 256,        # stage 2: disc + cup segmentation on the disc ROI
    "seg_epochs"        : 40,
    "seg_batch"         : 8,
    "seg_lr"            : 3e-4,
    "seg_val_frac"      : 0.15,       # held-out part of the seg dataset, used ONLY to report Dice
    "seg_max_images"    : 2000,       # cap, for very large seg corpora
    "disc_qc_min_area"  : 0.002,      # plausible disc area as a fraction of the fundus crop
    "disc_qc_max_area"  : 0.06,

    # ── Phase 0: ingest / caching ───────────────────────────────────────────
    "cache_size"      : 512,     # long side of the cached fundus crop
    "disc_cache_size" : 384,     # side of the cached optic-disc ROI (cut from FULL resolution)
    "disc_roi_frac"   : 0.34,    # ROI side as a fraction of the fundus crop's short side
    "vessel_kernel_fracs": [0.03, 0.06],   # black-top-hat kernel sizes, fraction of ROI side

    # contrast/illumination enhancement, applied once at cache-build time
    "preprocess_mode"   : "graham_lite",   # 'none' | 'clahe' | 'graham_lite' | 'graham_lite+clahe'
    "clahe_clip_limit"  : 2.5,
    "clahe_tile_grid"   : (8, 8),
    "graham_sigma_frac" : 1/30,
    "graham_alpha"      : 1.0,
    "graham_beta"       : -0.5,

    # ── Phase 1: label-conflict removal ─────────────────────────────────────
    "apply_dedup"        : True,
    "hash_mode"          : "union",
    "drop_conflict_groups": True,

    # ── Phase 2: near-duplicate audit + split ───────────────────────────────
    "near_dup_cos"    : 0.97,
    "split_mode"      : "paper",   # 'paper' (stratified 70/15/15) | 'group' (leak-free)
    "train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15,

    # ── Phase 3: shared training recipe ─────────────────────────────────────
    "label_smoothing" : 0.1,
    "weight_decay"    : 0.05,
    "patience"        : 7,
    "use_amp"         : torch.cuda.is_available(),
    "num_workers"     : 2,
    "warmup_frac"     : 0.05,
    "head_lr_mult"    : 10.0,
    "ema_decay"       : 0.999,
    "use_group_loss"  : True,  "lambda_group" : 0.5,
    "use_anchor"      : True,  "lambda_anchor": 0.4, "anchor_gamma": 0.5,
    "use_margin"      : True,  "lambda_margin": 0.1, "margin_target_cos": 0.25,
    "center_momentum" : 0.9,   "n_confusable_pairs": 4,
    # (v2's cRT stage is removed: its own validation gate rejected it for 4 of 5 experts)

    # ── Phase 3c: expert retirement, decided on VALIDATION across seeds ─────
    "prune_enabled"   : True,
    "prune_max_retire": 1,       # retire at most this many experts
    "prune_min_keep"  : 2,       # never fewer than this many global experts in the vote

    # ── anatomy specialist + learned triangle gate ──────────────────────────
    "triangle"        : ["Glaucoma", "Healthy", "Myopia"],
    "gate_C"          : 0.5,     # inverse L2 strength of the logistic gate
    "gate_cv_folds"   : 5,

    # ── Phase 4: inference / TTA ────────────────────────────────────────────
    "use_tta"     : True,
    "tta_hflip"   : True,
    "tta_scales"  : [1.0, 1.10],
    "tta_vflip"   : False,

    # ── Phase 5/6: statistics ───────────────────────────────────────────────
    "bootstrap_B" : 10000,
}

# ── Expert pool (global view only) ─────────────────────────────────────────────
# v2's Swin-S and the brightness-localised DiscROI expert are gone (see the change table).
MODEL_SPECS = {
    "ConvNeXt_S": dict(view="global", timm_name=["convnext_small"], img_size=288,
                       batch_size=16, grad_accum=2, epochs=25, freeze_epochs=3,
                       lr_head=1e-3, lr_full=1e-4, drop_path=0.2),
    "EffNetV2_S": dict(view="global", timm_name=["tf_efficientnetv2_s", "efficientnetv2_rw_s",
                                                 "efficientnet_b3"], img_size=300,
                       batch_size=16, grad_accum=2, epochs=25, freeze_epochs=3,
                       lr_head=1e-3, lr_full=1e-4, drop_path=0.2),
    "DenseNet169": dict(view="global", timm_name=["densenet169", "densenet121"], img_size=224,
                        batch_size=24, grad_accum=1, epochs=25, freeze_epochs=3,
                        lr_head=1e-3, lr_full=1e-4, drop_path=0.1),
}

# ── Anatomy specialist: Glaucoma / Healthy / Myopia only, anatomy composite + CDR features ──
SPEC_TAG = "AnatomySpecialist"
SPECIALIST_SPEC = dict(view="anat", timm_name=["convnext_tiny"], img_size=288,
                       batch_size=24, grad_accum=1, epochs=25, freeze_epochs=3,
                       lr_head=1e-3, lr_full=1e-4, drop_path=0.1, feat_hidden=32)

if SMOKE:   # tiny everything, for a dry run of the whole pipeline
    for _s in MODEL_SPECS.values():
        _s.update(timm_name=["resnet18"], img_size=64, batch_size=8, grad_accum=1,
                  epochs=2, freeze_epochs=1)
    SPECIALIST_SPEC.update(timm_name=["resnet18"], img_size=64, batch_size=8, epochs=2,
                           freeze_epochs=1)
    CONFIG.update(seeds=[42, 7], seg_epochs=2, seg_global_size=128, seg_roi_size=64,
                  seg_encoder="resnet18", cache_size=192, disc_cache_size=96,
                  bootstrap_B=300, num_workers=0, patience=2, seg_max_images=60,
                  tta_scales=[1.0])
    if os.environ.get("FUNDUS_SMOKE_PRETRAINED", "1") == "0":
        CONFIG["pretrained"] = False

CONFIG["seed"] = CONFIG["seeds"][0]
MODEL_TAGS = list(MODEL_SPECS)
ALL_SPECS = dict(MODEL_SPECS, **{SPEC_TAG: SPECIALIST_SPEC})

for d in [CONFIG["save_dir"], CONFIG["cache_dir"], CONFIG["out_dir"]]:
    os.makedirs(d, exist_ok=True)
FIG_DIR = f"{CONFIG['save_dir']}/figures"; TAB_DIR = f"{CONFIG['save_dir']}/tables"
BUNDLE_DIR = f"{CONFIG['save_dir']}/inference_bundle"
SEED_ROOT  = f"{CONFIG['save_dir']}/seeds"
for d in [FIG_DIR, TAB_DIR, BUNDLE_DIR, SEED_ROOT]:
    os.makedirs(d, exist_ok=True)

IMAGENET_MEAN = (0.485, 0.456, 0.406); IMAGENET_STD = (0.229, 0.224, 0.225)
print("Global experts:", MODEL_TAGS, "| specialist:", SPEC_TAG, "| seeds:", CONFIG["seeds"])
print("Split mode:", CONFIG["split_mode"], "| conflict groups dropped:", CONFIG["drop_conflict_groups"])
