# %% [markdown]
# **followup/f15_machinery.py** - Phase 15.0: shared follow-up machinery - specialist variants, per-seed inference, fusion, metrics.
#
# Extracted verbatim from notebook cell(s) A[58]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Phase 15.0 - shared machinery: specialist variants, per-seed inference, fusion, metrics ==
# Used by the mechanism ablation (Phase 15) and the confirmatory test (Phase 16). Nothing in
# here is fitted on anything but the internal VALIDATION split.
ABL_STATE = f"{CONFIG['save_dir']}/ablation_state"          # logit caches (packed with the state)
VIEW_CACHE = f"{CONFIG['cache_dir']}/followup_views"         # external images, all three views
for d in [ABL_STATE, f"{ABL_STATE}/ext_logits", VIEW_CACHE]:
    os.makedirs(d, exist_ok=True)

TTA_HFLIP = bool(CONFIG["use_tta"] and CONFIG["tta_hflip"])
EXPERT_SCALES = list(CONFIG["tta_scales"]) if CONFIG["use_tta"] else [1.0]
G_IDX, H_IDX, M_IDX = SHORT.index("Glaucoma"), SHORT.index("Healthy"), SHORT.index("Myopia")
TRI_G, TRI_H = TRI_SHORT.index("Glaucoma"), TRI_SHORT.index("Healthy")

# ---- the specialist variants --------------------------------------------------------
# Composite channels: 0 = enhanced disc luminance, 1 = vessel-enhancement map, 2 = disc/cup map.
# Every variant uses the SAME backbone, image size, recipe, epochs and seeds as the v3 specialist;
# only its input changes. 'full' is the v3 specialist itself (already trained, reused as is).
SPEC_VARIANTS = {
    "full":           dict(view="anat",   zero_chan=None, use_feats=True,  photometric=False,
                           what="v3 specialist: composite (disc luminance + vessel map + disc/cup map) + CDR features"),
    "no_vessel":      dict(view="anat",   zero_chan=1,    use_feats=True,  photometric=False,
                           what="composite with the vessel channel blanked, + CDR features"),
    "no_discmask":    dict(view="anat",   zero_chan=2,    use_feats=True,  photometric=False,
                           what="composite with the disc/cup channel blanked, + CDR features"),
    "no_cdr_feats":   dict(view="anat",   zero_chan=None, use_feats=False, photometric=False,
                           what="full composite, CDR feature input zeroed"),
    "disc_rgb_only":  dict(view="disc",   zero_chan=None, use_feats=False, photometric=True,
                           what="plain enhanced RGB disc crop only (no vessel map, no masks, no CDR features)"),
    "global_control": dict(view="global", zero_chan=None, use_feats=False, photometric=True,
                           what="CONTROL: same network on the plain whole-fundus crop, no anatomy at all"),
}
MIX_WEIGHTS = [0.25, 0.5, 0.75, 1.0]     # weight on the specialist inside the triangle (0 = equal vote)

def var_tag(v):
    return SPEC_TAG if v == "full" else f"SPECVAR_{v}"

def has_variant(v, s):
    d = seed_dir(s)
    return all(os.path.exists(f"{d}/{var_tag(v)}_{sp}_logits.npy") for sp in ("val", "test"))

def _pool_view(view):
    return {"global": pool_paths_g, "disc": pool_paths_d, "anat": pool_paths_c}[view]

class VariantDataset(Dataset):
    """(image, features, 3-way label or -1). `zero_chan` blanks one composite channel."""
    def __init__(self, paths, labels, feats, transform, zero_chan=None):
        self.paths, self.labels = list(paths), np.asarray(labels)
        self.feats = np.asarray(feats, np.float32)
        self.transform, self.zero_chan = transform, zero_chan
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = np.array(Image.open(self.paths[i]).convert("RGB"))
        if self.zero_chan is not None:
            img[..., self.zero_chan] = 0
        img = self.transform(image=img)["image"]
        return img, torch.from_numpy(self.feats[i]), int(self.labels[i])

def _variant_items(idx, v):
    cfg = SPEC_VARIANTS[v]; idx = np.asarray(idx)
    src = _pool_view(cfg["view"])
    paths = [src[i] for i in idx]
    labels = np.array([TRI_MAP.get(int(pool_labels[i]), -1) for i in idx])
    feats = POOL_FEATS[idx] if cfg["use_feats"] else np.zeros((len(idx), N_FEATS), np.float32)
    return paths, labels, feats

def variant_loaders(v):
    cfg, spec = SPEC_VARIANTS[v], SPECIALIST_SPEC
    sz, bs, nw = spec["img_size"], spec["batch_size"], CONFIG["num_workers"]
    tr_idx = [i for i in indices_dict["train"] if int(pool_labels[i]) in TRI_MAP]
    tr = VariantDataset(*_variant_items(tr_idx, v), make_tf(sz, True, photometric=cfg["photometric"]),
                        cfg["zero_chan"])
    mk = lambda idx: VariantDataset(*_variant_items(idx, v), make_tf(sz, False), cfg["zero_chan"])
    return (DataLoader(tr, bs, shuffle=True, num_workers=nw, drop_last=len(tr) > bs, pin_memory=True),
            DataLoader(mk(indices_dict["val"]), bs, shuffle=False, num_workers=nw, pin_memory=True),
            DataLoader(mk(indices_dict["test"]), bs, shuffle=False, num_workers=nw, pin_memory=True))

def train_spec_variant(v, seed):
    """The v3 specialist recipe (train_specialist), with the variant's input. Resumable."""
    assert v != "full", "the full specialist is the v3 one - it is never retrained here"
    spec, tag, out_dir = SPECIALIST_SPEC, var_tag(v), seed_dir(seed)
    set_seed(seed)
    print(f"\n{'='*74}\nTRAINING variant '{v}' (seed {seed}): {SPEC_VARIANTS[v]['what']}\n{'='*74}")
    model = AnatomySpecialist(spec["timm_name"], N_FEATS, 3, spec["drop_path"],
                              spec["feat_hidden"]).to(DEVICE)
    tr_ld, va_ld, te_ld = variant_loaders(v)
    yv3 = np.array([TRI_MAP[int(y)] for y in val_true if int(y) in TRI_MAP])
    ce = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG["use_amp"])
    hist = {k: [] for k in ["tr_loss", "tr_acc", "val_loss", "val_acc", "val_mf1", "ema_mf1"]}
    best, best_state, best_src, wait, ema = -1.0, None, "raw", 0, None
    model.freeze_encoder()
    base = [spec["lr_head"]]
    opt = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=spec["lr_head"],
                      weight_decay=CONFIG["weight_decay"])
    ft_epochs = max(1, spec["epochs"] - spec["freeze_epochs"]); t0 = time.time()
    for epoch in range(1, spec["epochs"] + 1):
        if epoch == spec["freeze_epochs"] + 1:
            model.unfreeze_all()
            hid = {id(p) for p in list(model.head.parameters()) + list(model.fmlp.parameters())}
            enc = [p for p in model.parameters() if id(p) not in hid]
            hd = [p for p in model.parameters() if id(p) in hid]
            base = [spec["lr_full"], spec["lr_full"] * CONFIG["head_lr_mult"]]
            opt = optim.AdamW([{"params": enc, "lr": base[0]}, {"params": hd, "lr": base[1]}],
                              weight_decay=CONFIG["weight_decay"])
            if CONFIG["ema_decay"] > 0:
                ema = ModelEMA(model, CONFIG["ema_decay"])
        frac0 = max(0, epoch - spec["freeze_epochs"] - 1) / ft_epochs
        model.train(); tot = cor = 0; run = 0.0; nst = max(1, len(tr_ld))
        for step, (x, f, y) in enumerate(tr_ld):
            if epoch > spec["freeze_epochs"]:
                set_lr(opt, base, frac0 + (step / nst) / ft_epochs, CONFIG["warmup_frac"])
            x, f, y = x.to(DEVICE), f.to(DEVICE), y.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
                lg = model(x, f).float()
            loss = ce(lg, y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if ema is not None: ema.update(model)
            run += loss.item() * y.size(0); tot += y.size(0); cor += (lg.argmax(1) == y).sum().item()
        vp, vl, va = infer_eval(model, va_ld, with_feats=True)
        vmf = f1_score(yv3, vp, average="macro") if len(vp) else 0.0
        emf = -1.0
        if ema is not None:
            ep_, _, _ = infer_eval(ema.ema, va_ld, with_feats=True)
            emf = f1_score(yv3, ep_, average="macro") if len(ep_) else 0.0
        for k, val_ in [("tr_loss", run / max(tot, 1)), ("tr_acc", cor / max(tot, 1)), ("val_loss", vl),
                        ("val_acc", va), ("val_mf1", vmf), ("ema_mf1", emf)]:
            hist[k].append(val_)
        print(f"  E{epoch:02d}/{spec['epochs']} | tr {run/max(tot,1):.3f}/{cor/max(tot,1):.3f} | "
              f"val(triangle) {vl:.3f}/{va:.3f} mF1 {vmf:.4f}"
              + (f" | EMA mF1 {emf:.4f}" if ema is not None else ""))
        cand = [(vmf, "raw", model)] + ([(emf, "ema", ema.ema)] if ema is not None else [])
        cf1, csrc, cm = max(cand, key=lambda t: t[0])
        if cf1 > best:
            best, best_state, best_src, wait = cf1, copy.deepcopy(cm.state_dict()), csrc, 0
        else:
            wait += 1
            if wait >= CONFIG["patience"]:
                print("  early stop"); break
    model.load_state_dict(best_state)
    spec_inf = {"view": "anat"}                 # specialists: flip TTA only, like v3
    np.save(f"{out_dir}/{tag}_val_logits.npy", infer_logits(model, va_ld, spec_inf, with_feats=True))
    np.save(f"{out_dir}/{tag}_test_logits.npy", infer_logits(model, te_ld, spec_inf, with_feats=True))
    hist.update(best_val_mf1=float(best), weights_from=best_src, resolved_backbone=model.resolved,
                seed=int(seed), variant=v, minutes=round((time.time() - t0) / 60, 1))
    json.dump(hist, open(f"{out_dir}/{tag}_history.json", "w"))
    torch.save(best_state, f"{out_dir}/{tag}_best.pt")
    print(f"  variant '{v}' seed {seed}: best val macro-F1 (triangle) {best:.4f} "
          f"in {(time.time()-t0)/60:.1f} min")
    del model; torch.cuda.empty_cache()

# ---- loading per-seed checkpoints -----------------------------------------------------
def _hist(s, tag):
    p = f"{seed_dir(s)}/{tag}_history.json"
    return json.load(open(p)) if os.path.exists(p) else {}

def load_seed_expert(tag, s):
    name = (_hist(s, tag).get("resolved_backbone") or RESOLVED_NAME.get(tag)
            or MODEL_SPECS[tag]["timm_name"][0])
    m = FrozenExpert(name, C_NUM).to(DEVICE)
    missing, unexpected = m.load_state_dict(_load_sd(f"{seed_dir(s)}/{tag}_best.pt"), strict=False)
    if missing:
        raise RuntimeError(f"{tag} seed {s}: {len(missing)} weights missing from the checkpoint "
                           f"(e.g. {missing[:3]}) - refusing to run a half-loaded model.")
    return m.eval()

def load_seed_specialist(v, s):
    tag = var_tag(v)
    name = _hist(s, tag).get("resolved_backbone") or SPECIALIST_SPEC["timm_name"][0]
    m = AnatomySpecialist([name], N_FEATS, 3, 0.0, SPECIALIST_SPEC["feat_hidden"],
                          pretrained=False).to(DEVICE)
    m.load_state_dict(_load_sd(f"{seed_dir(s)}/{tag}_best.pt"))
    return m.eval()

# ---- external images: all three views + measurements, cached ------------------------
def ext_views(df, ds_tag):
    """Run every external image through the SAME process_image() as training (bundle settings,
    bundle segmenter). Returns the rows that could be read and their cached views."""
    root = f"{VIEW_CACHE}/{ds_tag}"
    for sub in ("global", "disc", "anat"):
        os.makedirs(f"{root}/{sub}", exist_ok=True)
    paths = df["path"].tolist()
    fpath = f"{root}/features.csv"
    cached = pd.read_csv(fpath) if os.path.exists(fpath) else None
    if cached is not None and cached["src"].tolist() != paths:
        cached = None
    rows, t0 = [], time.time()
    for i, p in enumerate(paths):
        stem = f"{i:06d}_{Path(p).stem}"
        g, d_, c = f"{root}/global/{stem}.jpg", f"{root}/disc/{stem}.jpg", f"{root}/anat/{stem}.png"
        if cached is not None and bool(cached.iloc[i]["ok"]) and all(os.path.exists(q) for q in (g, d_, c)):
            rows.append(cached.iloc[i].to_dict()); continue
        try:
            o = process_image(np.array(Image.open(p).convert("RGB")), EXT_PP, EXT_SEG)
            Image.fromarray(o["g512"]).save(g, quality=95)
            Image.fromarray(o["d384"]).save(d_, quality=95)
            Image.fromarray(o["comp"]).save(c)
            rows.append(dict(src=p, ok=True, gpath=g, dpath=d_, cpath=c, loc_method=o["loc_method"],
                             **o["feats"]))
        except Exception as e:
            print(f"    unreadable / failed, dropped: {p} ({e})")
            rows.append(dict(src=p, ok=False, gpath="", dpath="", cpath="", loc_method="failed",
                             **{k: np.nan for k in ANAT_FEATS}))
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"    {ds_tag}: {i+1}/{len(paths)} images ({el:.0f}s, eta {el/(i+1)*(len(paths)-i-1):.0f}s)")
    fdf = pd.DataFrame(rows); fdf.to_csv(fpath, index=False)
    ok = fdf["ok"].astype(bool).to_numpy()
    F = fdf.loc[ok, ANAT_FEATS].to_numpy(float)
    V = dict(ok=ok, global_=fdf.loc[ok, "gpath"].tolist(), disc=fdf.loc[ok, "dpath"].tolist(),
             anat=fdf.loc[ok, "cpath"].tolist(), Z=std_feats(F), loc=fdf.loc[ok, "loc_method"].to_numpy(),
             n=int(ok.sum()))
    print(f"  {ds_tag}: {V['n']}/{len(paths)} images usable | learned disc localisation "
          f"{100*np.mean(V['loc'] == 'learned'):.1f}%")
    return V

def _view_paths(V, view):
    return V["global_"] if view == "global" else V[view]

@torch.no_grad()
def _run_logits(model, paths, size, feats=None, scales=(1.0,), zero_chan=None, bs=32):
    tf = make_tf(size, False); out = []
    for i in range(0, len(paths), bs):
        ims = []
        for q in paths[i:i + bs]:
            im = np.array(Image.open(q).convert("RGB"))
            if zero_chan is not None:
                im[..., zero_chan] = 0
            ims.append(tf(image=im)["image"])
        x = torch.stack(ims).to(DEVICE)
        f = None if feats is None else torch.from_numpy(np.asarray(feats[i:i + bs], np.float32)).to(DEVICE)
        out.append(tta_logits(model, x, list(scales), TTA_HFLIP, False, f).cpu().numpy())
    return np.concatenate(out)

def ext_seed_logits(V, ds_tag, s, tag, variant=None):
    """Raw (uncalibrated) logits of one per-seed model on one external corpus, cached."""
    cpath = f"{ABL_STATE}/ext_logits/{ds_tag}_s{s}_{tag}.npy"
    K = 3 if variant is not None else C_NUM
    if os.path.exists(cpath):
        L = np.load(cpath)
        if L.shape == (V["n"], K):
            return L
    t0 = time.time()
    if variant is None:
        m = load_seed_expert(tag, s)
        L = _run_logits(m, V["global_"], MODEL_SPECS[tag]["img_size"], None, EXPERT_SCALES)
    else:
        cfg = SPEC_VARIANTS[variant]; m = load_seed_specialist(variant, s)
        feats = V["Z"] if cfg["use_feats"] else np.zeros((V["n"], N_FEATS), np.float32)
        L = _run_logits(m, _view_paths(V, cfg["view"]), SPECIALIST_SPEC["img_size"], feats, [1.0],
                        cfg["zero_chan"])
    np.save(cpath, L); del m; torch.cuda.empty_cache()
    print(f"    [{ds_tag} | seed {s} | {tag}] {V['n']} images in {time.time()-t0:.0f}s")
    return L

# ---- calibration + fusion, per seed --------------------------------------------------
def tri_split(P9):
    return P9[:, TRI] / np.clip(P9[:, TRI].sum(1, keepdims=True), 1e-9, None)

def seed_posteriors(s, variants, ext=None, temps_override=None):
    """Calibrated posteriors of one seed on internal val/test and any external corpora.

    Temperatures are fitted on internal validation (or taken from `temps_override`, which the
    confirmatory notebook uses to reproduce the frozen bundle exactly for the base seed)."""
    vlog = {t: load_seed_logits(s, t, "val") for t in MODEL_TAGS}
    tlog = {t: load_seed_logits(s, t, "test") for t in MODEL_TAGS}
    to = temps_override or {}
    temps = {t: float(to.get(t, fit_temperature(vlog[t], val_true))) for t in MODEL_TAGS}
    sel = np.isin(val_true, TRI); y3v = np.array([TRI_MAP[int(y)] for y in val_true[sel]])
    R = dict(seed=s, temps=temps, spec_T={}, solo={}, eq={}, s3={v: {} for v in variants},
             Z={"val": Z_VAL, "test": Z_TEST})
    for sp, lg in (("val", vlog), ("test", tlog)):
        R["solo"][sp] = {t: softmax_np(lg[t] / temps[t]) for t in MODEL_TAGS}
        R["eq"][sp] = equal_vote(R["solo"][sp], ENSEMBLE_TAGS)
    for v in variants:
        sv, st = load_seed_logits(s, var_tag(v), "val"), load_seed_logits(s, var_tag(v), "test")
        key = f"spec::{v}"
        T = float(to[key]) if key in to else fit_temperature(sv[sel], y3v)
        R["spec_T"][v] = T
        R["s3"][v]["val"], R["s3"][v]["test"] = softmax_np(sv / T), softmax_np(st / T)
    for ds, V in (ext or {}).items():
        R["solo"][ds] = {t: softmax_np(ext_seed_logits(V, ds, s, t) / temps[t]) for t in MODEL_TAGS}
        R["eq"][ds] = equal_vote(R["solo"][ds], ENSEMBLE_TAGS)
        R["Z"][ds] = V["Z"]
        for v in variants:
            R["s3"][v][ds] = softmax_np(ext_seed_logits(V, ds, s, var_tag(v), v) / R["spec_T"][v])
    return R

GATE_DESIGNS = {      # name -> (uses the specialist?, uses the CDR features?, uses the ensemble split?)
    "ens+spec+CDR": (True, True, True),     # = the v3 learned gate (with the full specialist)
    "ens+spec":     (True, False, True),
    "ens+CDR":      (False, True, True),
    "CDR only":     (False, True, False),
    "ens only":     (False, False, True),   # learned re-division of the ensemble's own split
}

def _gate_X(design, b, s3, Z):
    use_s, use_z, use_b = GATE_DESIGNS[design]
    parts = ([np.log(b + 1e-6)] if use_b else []) + \
            ([np.log(np.clip(s3, 1e-6, None))] if use_s else []) + ([Z] if use_z else [])
    return np.hstack(parts)

def fit_gates(R, variants):
    """Logistic gates on VALIDATION triangle images, one per (design, specialist variant)."""
    sel = np.isin(val_true, TRI); y3 = np.array([TRI_MAP[int(y)] for y in val_true[sel]])
    b = tri_split(R["eq"]["val"]); G = {}
    for design, (use_s, _, _) in GATE_DESIGNS.items():
        for v in (variants if use_s else [None]):
            if use_s and design == "ens+spec" and v != "full":
                continue
            s3 = R["s3"][v]["val"] if use_s else None
            X = _gate_X(design, b[sel], None if s3 is None else s3[sel], R["Z"]["val"][sel])
            G[(design, v)] = LogisticRegression(max_iter=5000, C=CONFIG["gate_C"]).fit(X, y3)
    return G

def _gate_q(g, X):
    q = np.zeros((len(X), 3)); q[:, g.classes_] = g.predict_proba(X); return q

def build_methods(R, split, variants, gates):
    """Every compared method's 9-way posterior on one split / corpus."""
    eq = R["eq"][split]; b = tri_split(eq); Z = R["Z"][split]
    M = {"Equal vote": eq}
    for v in variants:
        s3 = R["s3"][v][split]
        for w in MIX_WEIGHTS:
            M[f"mix w={w:.2f} | {v}"] = apply_triangle(eq, (1 - w) * b + w * s3)
    for (design, v), g in gates.items():
        s3 = R["s3"][v][split] if v is not None else None
        nm = f"gate {design}" + (f" | {v}" if v is not None else "")
        M[nm] = apply_triangle(eq, _gate_q(g, _gate_X(design, b, s3, Z)))
    return M

# ---- metrics ----------------------------------------------------------------------
def eval_internal(P, y):
    pred = P.argmax(1); sel = np.isin(y, TRI)
    y3 = np.array([TRI_MAP[int(v)] for v in y[sel]]); p3 = P[sel][:, TRI].argmax(1)
    return dict(acc=accuracy_score(y, pred), mf1=f1_score(y, pred, average="macro", zero_division=0),
                tri_acc=accuracy_score(y3, p3), tri_mf1=f1_score(y3, p3, average="macro", zero_division=0),
                _correct=(pred == y))

def eval_external(P, y):
    keep = sorted(np.unique(y).tolist()); g2l = {g: i for i, g in enumerate(keep)}
    yl = np.array([g2l[v] for v in y]); pl = P[:, keep].argmax(1)
    open_pred = P.argmax(1); hmask = y == H_IDX
    sel = np.isin(y, TRI)
    out = dict(acc=accuracy_score(yl, pl),
               mf1=f1_score(yl, pl, labels=list(range(len(keep))), average="macro", zero_division=0),
               bal_acc=balanced_accuracy_score(yl, pl), open_acc=float(np.mean(open_pred == y)),
               healthy_called_glaucoma=float(np.mean(open_pred[hmask] == G_IDX)) if hmask.any() else np.nan,
               healthy_recall_closed=float(np.mean(pl[hmask] == g2l[H_IDX])) if hmask.any() else np.nan,
               _correct=(pl == yl))
    if sel.any():
        y3 = np.array([TRI_MAP[int(v)] for v in y[sel]]); p3 = P[sel][:, TRI].argmax(1)
        out.update(tri_acc=accuracy_score(y3, p3),
                   tri_mf1=f1_score(y3, p3, labels=sorted(set(y3.tolist())), average="macro", zero_division=0))
    return out

def seed_avg_delta_ci(corr_m, corr_b, B=2000, seed=0):
    """corr_*: [n_seeds, n_images] 0/1. CI of the image-bootstrap of the seed-averaged gain."""
    d = (np.asarray(corr_m, float) - np.asarray(corr_b, float)).mean(0)
    rng = np.random.default_rng(seed); n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def md_table(df, floatfmt=4):
    if df is None or len(df) == 0:
        return "_(empty)_\n"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(floatfmt)
    try:
        return d.to_markdown() + "\n"
    except Exception:
        return "```\n" + d.to_string() + "\n```\n"

def pack_state(out_name="v3_state.tar", clean=False):
    """One tar of fundus_v3 + cache_v3, so the next notebook can restore it in one step."""
    work = Path(CONFIG["save_dir"]).parent; target = work / out_name; t0 = time.time()
    with tarfile.open(target, "w") as tf:
        for d in (CONFIG["save_dir"], CONFIG["cache_dir"]):
            if os.path.isdir(d):
                tf.add(d, arcname=Path(d).name)
    with tarfile.open(target) as tf:
        n = len(tf.getmembers())
    print(f"State packed: {target} ({os.path.getsize(target)/1e9:.2f} GB, {n} entries, "
          f"{time.time()-t0:.0f}s)")
    if clean and n > 100:
        for d in (CONFIG["save_dir"], CONFIG["cache_dir"]):
            shutil.rmtree(d, ignore_errors=True)
        print("Unpacked state folders removed (everything is inside the tar).")
    return str(target)

print("Follow-up machinery ready. Specialist variants:", list(SPEC_VARIANTS))
