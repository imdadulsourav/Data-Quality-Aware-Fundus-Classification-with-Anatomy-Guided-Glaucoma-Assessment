# %% [markdown]
# **common/s17_bundle.py** - Phase 9: the frozen inference bundle and predict_paths().
#
# Extracted verbatim from notebook cell(s) v3[45], v3[46], v3[47], v3[48]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 9 — frozen inference bundle
#
# Everything a cross-dataset evaluation needs, in one folder: the global experts' weights and
# temperatures, which experts are in the vote (and which were retired on validation), the
# specialist's weights, temperature and feature standardisation, the learned gate's coefficients,
# the meta-stack, **the two segmenter checkpoints**, the preprocessing parameters, the class
# ordering, and the split and dedup decisions. `predict_paths()` reproduces the full v3 inference
# path — fundus crop, learned disc localisation, full-resolution ROI, disc/cup segmentation, vessel
# map, anatomy composite, per-expert TTA, temperature scaling, equal vote, anatomy gate — for an
# arbitrary list of image files.
#
# **Nothing in the bundle is refit on a new dataset.** Any drop on an external corpus is a
# domain-shift measurement, not a tuning artefact.
#

# %%
PP_KEYS = ["cache_size", "disc_cache_size", "disc_roi_frac", "preprocess_mode", "clahe_clip_limit",
           "clahe_tile_grid", "graham_sigma_frac", "graham_alpha", "graham_beta",
           "vessel_kernel_fracs", "seg_global_size", "seg_roi_size", "disc_qc_min_area",
           "disc_qc_max_area", "seg_encoder"]
bundle = {
    "created": time.strftime("%Y-%m-%d %H:%M:%S"), "version": "v3",
    "classes": classes, "class_short": SHORT, "healthy_index": int(HEALTHY_IDX),
    "experts": {t: {"resolved_backbone": RESOLVED_NAME.get(t, MODEL_SPECS[t]["timm_name"][0]),
                    "view": MODEL_SPECS[t]["view"], "img_size": MODEL_SPECS[t]["img_size"],
                    "temperature": temps[t], "weights_file": f"{t}_best.pt",
                    "val_acc": float(solo_val_acc[MODEL_TAGS.index(t)]),
                    "val_macro_f1": float(solo_val_mf1[MODEL_TAGS.index(t)]),
                    "in_ensemble": t in ENSEMBLE_TAGS} for t in MODEL_TAGS},
    "ensemble_tags": ENSEMBLE_TAGS, "retired": RETIRED,
    "specialist": {"tag": SPEC_TAG, "resolved_backbone": RESOLVED_NAME.get(SPEC_TAG,
                                                                           SPECIALIST_SPEC["timm_name"][0]),
                   "img_size": SPECIALIST_SPEC["img_size"], "feat_hidden": SPECIALIST_SPEC["feat_hidden"],
                   "temperature": float(SPEC_T), "weights_file": f"{SPEC_TAG}_best.pt",
                   "triangle": TRI_SHORT, "triangle_index": TRI, "feat_names": ANAT_FEATS,
                   "feat_mean": FEAT_MEAN.tolist(), "feat_std": FEAT_STD.tolist()},
    "gate": {"coef": GATE.coef_.tolist(), "intercept": GATE.intercept_.tolist(),
             "classes": GATE.classes_.tolist(), "C": CONFIG["gate_C"]},
    "segmenter": {k: v for k, v in SEG_META.items() if k != "cfg"} |
                 {"global_weights": "seg_global.pt", "roi_weights": "seg_roi.pt"},
    "combiners": {"equal": w_equal.tolist(), "names": COMBINER_NAMES},
    "meta_stack": {"coef": stack.coef_.tolist(), "intercept": stack.intercept_.tolist(),
                   "classes": stack.classes_.tolist()},
    "preprocessing": {k: (list(CONFIG[k]) if isinstance(CONFIG[k], tuple) else CONFIG[k]) for k in PP_KEYS}
                     | {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
                        "tta_scales": CONFIG["tta_scales"], "tta_hflip": CONFIG["tta_hflip"]},
    "data": {"hash_mode": CONFIG["hash_mode"], "conflict_groups_dropped": CONFIG["drop_conflict_groups"],
             "split_mode": CONFIG["split_mode"], "n_pool": int(len(pool)),
             "n_train": len(tr_idx), "n_val": len(vl_idx), "n_test": len(te_idx),
             "near_dup_test_leak": int(nd_leak), "seeds": SEEDS_AVAILABLE, "base_seed": BASE_SEED},
    "headline_test": head.round(4).to_dict(orient="index"),
}
json.dump(bundle, open(f"{BUNDLE_DIR}/bundle.json", "w"), indent=2, default=float)
for f in ["split_indices.json", "dedup_summary.json", "manifest.csv"]:
    src = f"{CONFIG['save_dir']}/{f}"
    if os.path.exists(src):
        shutil.copyfile(src, f"{BUNDLE_DIR}/{f}")
print("Bundle written to", BUNDLE_DIR)
print(json.dumps({k: bundle[k] for k in ("data", "ensemble_tags", "retired")}, indent=2, default=float))


# %%
# ── frozen-bundle loaders and the deployment entry point ──────────────────────────
# Everything here builds backbones with pretrained=False: the checkpoints supply every weight,
# so it runs with Kaggle internet OFF (Phase 10 relies on that).
def _create_frozen_backbone(name, num_classes):
    last = None
    for kw in (dict(drop_path_rate=0.0), dict(drop_rate=0.0), dict()):
        try:
            return timm.create_model(name, pretrained=False, num_classes=num_classes, **kw)
        except Exception as e:
            last = e
    raise RuntimeError(f"Could not instantiate '{name}' offline: {last}")

class FrozenExpert(nn.Module):
    """Mirrors TimmClassifier's parameter names ('net.*') so the saved state_dict loads as-is."""
    def __init__(self, name, num_classes):
        super().__init__()
        self.net = _create_frozen_backbone(name, num_classes)
    def forward(self, x):
        return self.net(x)

def _load_sd(path):
    sd = torch.load(path, map_location=DEVICE)
    return sd.get("state_dict", sd) if isinstance(sd, dict) else sd

def load_frozen_expert(tag, bundle=None, bundle_dir=None):
    b = bundle or json.load(open(f"{bundle_dir or BUNDLE_DIR}/bundle.json"))
    bd = bundle_dir or BUNDLE_DIR
    meta = b["experts"][tag]
    m = FrozenExpert(meta["resolved_backbone"], len(b["classes"])).to(DEVICE)
    missing, unexpected = m.load_state_dict(_load_sd(f"{bd}/{meta['weights_file']}"), strict=False)
    if missing or unexpected:
        print(f"    [{tag}] state_dict: {len(missing)} missing / {len(unexpected)} unexpected keys")
    return m.eval()

def load_frozen_specialist(bundle, bundle_dir=None):
    bd = bundle_dir or BUNDLE_DIR; sp = bundle["specialist"]
    m = AnatomySpecialist([sp["resolved_backbone"]], len(sp["feat_names"]), 3, 0.0,
                          sp["feat_hidden"], pretrained=False).to(DEVICE)
    m.load_state_dict(_load_sd(f"{bd}/{sp['weights_file']}"))
    return m.eval()

def load_frozen_segmenter(bundle, bundle_dir=None):
    bd = bundle_dir or BUNDLE_DIR; sg = bundle.get("segmenter", {})
    if not sg.get("available"):
        return None
    out = {}
    for k, f in [("global", sg["global_weights"]), ("roi", sg["roi_weights"])]:
        m = TimmUNet(bundle["preprocessing"]["seg_encoder"], 2, pretrained=False).to(DEVICE)
        m.load_state_dict(_load_sd(f"{bd}/{f}")); out[k] = m.eval()
    return out

def bundle_gate_proba(bundle, G):
    g = bundle["gate"]
    q = np.zeros((len(G), 3))
    q[:, g["classes"]] = softmax_np(G @ np.asarray(g["coef"]).T + np.asarray(g["intercept"]))
    return q

def bundle_stack_proba(bundle, X):
    ms = bundle["meta_stack"]
    P = np.zeros((len(X), len(bundle["classes"])))
    P[:, ms["classes"]] = softmax_np(X @ np.asarray(ms["coef"]).T + np.asarray(ms["intercept"]))
    return P

def bundle_combiners(bundle, probs, spec3, Z):
    """Every combiner, rebuilt from the frozen bundle. probs: {tag: calibrated 9-way}."""
    tags = bundle["ensemble_tags"]
    St = np.stack([probs[t] for t in tags]); eq = St.mean(0)
    out = {"Equal soft vote": eq}
    gm = np.exp(np.mean([np.log(probs[t] + 1e-12) for t in tags], axis=0))
    out["Logit mean"] = gm / gm.sum(1, keepdims=True)     # = mean in temperature-scaled logit space
    out["Meta-stack (logistic)"] = bundle_stack_proba(bundle, np.concatenate([probs[t] for t in tags], 1))
    tri = bundle["specialist"]["triangle_index"]
    m = np.clip(eq[:, tri].sum(1, keepdims=True), 1e-9, None); b = eq[:, tri] / m
    G = np.hstack([np.log(b + 1e-6), np.log(np.clip(spec3, 1e-6, None)), Z])
    for nm, q in [(ANAT_GATED, bundle_gate_proba(bundle, G)), (ANAT_FIXED, 0.5 * b + 0.5 * spec3)]:
        o = eq.copy(); o[:, tri] = eq[:, tri].sum(1, keepdims=True) * q; out[nm] = o
    return out

@torch.no_grad()
def predict_paths(paths, bundle_dir=BUNDLE_DIR, batch_size=16, combiner=ANAT_GATED):
    """Run the frozen v3 pipeline on arbitrary fundus images. Returns (probs [N, 9], pred [N])."""
    b = json.load(open(f"{bundle_dir}/bundle.json")); pp = b["preprocessing"]
    seg = load_frozen_segmenter(b, bundle_dir)
    G_imgs, C_imgs, Fr = [], [], []
    for p in paths:
        o = process_image(np.array(Image.open(p).convert("RGB")), pp, seg)
        G_imgs.append(o["g512"]); C_imgs.append(o["comp"]); Fr.append([o["feats"][k] for k in ANAT_FEATS])
    sp = b["specialist"]
    Z = std_feats(np.array(Fr, float), sp["feat_mean"], sp["feat_std"])
    probs = {}
    for tag, meta in b["experts"].items():
        m = load_frozen_expert(tag, b, bundle_dir); tf = make_tf(meta["img_size"], False); out = []
        for i in range(0, len(G_imgs), batch_size):
            x = torch.stack([tf(image=im)["image"] for im in G_imgs[i:i+batch_size]]).to(DEVICE)
            out.append((tta_logits(m, x, pp["tta_scales"], pp["tta_hflip"], False) / meta["temperature"]).cpu().numpy())
        probs[tag] = softmax_np(np.concatenate(out)); del m
    sm = load_frozen_specialist(b, bundle_dir); tf = make_tf(sp["img_size"], False); out = []
    for i in range(0, len(C_imgs), batch_size):
        x = torch.stack([tf(image=im)["image"] for im in C_imgs[i:i+batch_size]]).to(DEVICE)
        f = torch.from_numpy(Z[i:i+batch_size]).to(DEVICE)
        out.append((tta_logits(sm, x, [1.0], pp["tta_hflip"], False, f) / sp["temperature"]).cpu().numpy())
    spec3 = softmax_np(np.concatenate(out))
    comb = bundle_combiners(b, probs, spec3, Z)
    P = comb.get(combiner, comb["Equal soft vote"])
    return P, P.argmax(1)

print("predict_paths() is defined (default combiner: the learned anatomy gate). Example:")
print("    P, yhat = predict_paths(sorted(glob.glob('/kaggle/input/other-fundus-corpus/**/*.jpg')))")


# %%
# ── run summary (internal) ────────────────────────────────────────────────────────
best_row = head["acc"].idxmax()
n_conf_img = int(manifest["group"].isin(conflict_groups).sum())
equal_key, gated_key = "ENSEMBLE - Equal soft vote", f"ENSEMBLE - {ANAT_GATED}"
print("="*78); print("  RUN SUMMARY (internal)"); print("="*78)
print(f"  pool {len(pool)} images  |  train {len(tr_idx)} / val {len(vl_idx)} / test {len(te_idx)}")
print(f"  conflict groups dropped : {len(conflict_groups)} ({n_conf_img} images, "
      f"{100*n_conf_img/len(manifest):.1f}% of the corpus)")
print(f"  near-duplicate test leak: {nd_leak} images ({100*nd_leak/len(te_idx):.1f}%)")
print(f"  segmenter               : {'trained, test disc Dice %.3f / cup Dice %.3f' % (SEG_META.get('test_dice_disc_roi', float('nan')), SEG_META.get('test_dice_cup_roi', float('nan'))) if SEG_META.get('available') else 'NOT AVAILABLE - ' + SEG_META.get('reason', '')}")
print(f"  learned disc localisation on our images: {100*(manifest['loc_method']=='learned').mean():.1f}%")
print(f"  experts trained: {MODEL_TAGS} | retired on validation: {RETIRED or 'none'} | in vote: {ENSEMBLE_TAGS}")
print(f"  best single expert on val : {BEST_EXPERT}  -> test acc {accuracy_score(test_true, base_pred):.4f}")
print(f"  equal soft vote           : acc {head.loc[equal_key, 'acc']:.4f}, macro-F1 {head.loc[equal_key, 'macro_f1']:.4f}")
print(f"  + learned anatomy gate    : acc {head.loc[gated_key, 'acc']:.4f}, macro-F1 {head.loc[gated_key, 'macro_f1']:.4f}")
print(f"  best method on test       : {best_row} (reported, NOT nominated - choosing on test is selection)")
print("  Whether the anatomy gain may be CLAIMED is decided in Phase 11 against the seed-noise floor.")
print(f"\n  figures -> {FIG_DIR}\n  tables  -> {TAB_DIR}\n  bundle  -> {BUNDLE_DIR}")
