# %% [markdown]
# **common/s11_training.py** - Phase 3: training of the three global experts and the anatomy specialist, once per seed (42, 1337, 2025).
#
# Extracted verbatim from notebook cell(s) v3[26], v3[27], v3[28], v3[29], v3[30]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 3 — train the global experts and the anatomy specialist, once per seed
#
# Per global expert (ConvNeXt-S, EfficientNetV2-S, DenseNet-169):
#
# 1. **Warm-up** — encoder frozen, head only, `lr_head`, `freeze_epochs` epochs.
# 2. **Fine-tune** — everything unfrozen under warmup-then-cosine, encoder at `lr_full`, head at
#    `head_lr_mult × lr_full`, label-smoothed CE + healthy-vs-disease group loss + anchor + margin.
#    A weight **EMA** shadows the run; raw and EMA weights are both scored on validation each epoch
#    and the better is checkpointed.
# 3. **Inference** — horizontal-flip and multi-scale TTA; val and test logits are written to disk.
#
# v2's third stage (class-balanced head retraining, cRT) is **gone**: its own validation gate
# rejected it for four of the five v2 experts.
#
# **The anatomy specialist** is trained on the training images of Glaucoma, Healthy and Myopia
# only. It sees the anatomy composite (enhanced disc ROI luminance / vessel map / disc-cup map) and
# the standardised cup-to-disc features through a small MLP, concatenated with the CNN's pooled
# features before a 3-way head. Geometric augmentation only — brightness jitter would corrupt the
# map channels. It is checkpointed on validation macro-F1 over the triangle, and its 3-way logits
# are written for **every** validation and test image, because the fusion gate needs them for any
# image whose probability mass falls in the triangle.
#
# **Seeds.** Every model is trained for every seed in `CONFIG["seeds"]`. Each run writes into its
# own `seeds/seed_<s>/` folder; the first seed is then promoted into `inference_bundle/` and is the
# frozen model every later phase evaluates. Runs are resumable: a seed/model pair that already has
# cached logits is skipped.
#

# %%
_FIXED_INPUT_NOTED = set()

def seed_dir(s):
    d = f"{SEED_ROOT}/seed_{s}"; os.makedirs(d, exist_ok=True); return d

def fixed_input_size(model):
    """(H, W) if this backbone accepts exactly one input size (ViT/Swin-style), else None."""
    net = getattr(model, "net", model)
    pe  = getattr(net, "patch_embed", None)
    sz  = getattr(pe, "img_size", None) if pe is not None else None
    if sz is not None and getattr(pe, "strict_img_size", True):
        if isinstance(sz, int):
            return (sz, sz)
        if len(sz) == 2:
            return (int(sz[0]), int(sz[1]))
    cfg = getattr(net, "pretrained_cfg", None) or getattr(net, "default_cfg", None) or {}
    if isinstance(cfg, dict) and cfg.get("fixed_input_size") and cfg.get("input_size"):
        s = cfg["input_size"]
        return (int(s[1]), int(s[2]))
    return None

def tta_logits(model, images, scales, hflip, vflip, feats=None):
    """Average logits over flips / scales. `feats` is passed through for the specialist."""
    fixed = fixed_input_size(model)
    if fixed is not None:
        if tuple(images.shape[-2:]) != fixed:
            images = F.interpolate(images, size=fixed, mode="bilinear", align_corners=False)
        if list(scales) != [1.0]:
            key = type(getattr(model, "net", model)).__name__
            if key not in _FIXED_INPUT_NOTED:
                _FIXED_INPUT_NOTED.add(key)
                print(f"    note: {key} requires a fixed {fixed[0]}x{fixed[1]} input -- "
                      f"multi-scale TTA skipped; flip TTA still applies.")
            scales = [1.0]
    outs = []
    for s in scales:
        x = images if s == 1.0 else F.interpolate(images, scale_factor=s, mode="bilinear",
                                                  align_corners=False)
        views = [x]
        if hflip: views.append(torch.flip(x, dims=[3]))
        if vflip: views.append(torch.flip(x, dims=[2]))
        for v in views:
            with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
                outs.append((model(v) if feats is None else model(v, feats)).float())
    return torch.stack(outs).mean(0)

@torch.no_grad()
def infer_logits(model, loader, spec, with_feats=False):
    model.eval()
    scales = ([1.0] if (not CONFIG["use_tta"] or fixed_input_size(model) is not None
                        or spec.get("view") == "anat") else CONFIG["tta_scales"])
    hf = CONFIG["use_tta"] and CONFIG["tta_hflip"]; vf = CONFIG["use_tta"] and CONFIG["tta_vflip"]
    L = []
    for batch in loader:
        if with_feats:
            images, f = batch[0].to(DEVICE), batch[1].to(DEVICE)
        else:
            images, f = batch[0].to(DEVICE), None
        L.append(tta_logits(model, images, scales, hf, vf, f).cpu().numpy())
    return np.concatenate(L)

@torch.no_grad()
def infer_eval(model, loader, with_feats=False):
    model.eval(); P = []; loss_sum, n, cor = 0.0, 0, 0
    for batch in loader:
        if with_feats:
            images, f, labels = batch[0].to(DEVICE), batch[1].to(DEVICE), batch[2].to(DEVICE)
        else:
            images, f, labels = batch[0].to(DEVICE), None, batch[1].to(DEVICE)
        keep = labels >= 0
        if keep.sum() == 0:
            continue
        with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
            out = (model(images) if f is None else model(images, f)).float()
        out, labels = out[keep], labels[keep]
        loss_sum += F.cross_entropy(out, labels).item() * labels.size(0)
        p = out.argmax(1); cor += (p == labels).sum().item(); n += labels.size(0)
        P.append(p.cpu().numpy())
    return (np.concatenate(P) if P else np.zeros(0, int)), loss_sum/max(n, 1), cor/max(n, 1)


def train_expert(tag, seed):
    """Train one global expert for one seed. Writes logits, history and weights to seed_dir(seed)."""
    spec = MODEL_SPECS[tag]; accum = spec["grad_accum"]; out_dir = seed_dir(seed)
    set_seed(seed)
    print(f"\n{'='*74}\nTRAINING {tag} (seed {seed})  view={spec['view']}  img={spec['img_size']}  "
          f"bs={spec['batch_size']}x{accum}\n{'='*74}")
    model = build_model(tag, C_NUM)
    print(f"  backbone resolved to '{model.resolved}' "
          f"({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")
    train_loader, val_loader, test_loader = make_loaders(spec, train_index=True)
    ce = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG["use_amp"])

    use_reg = CONFIG["use_anchor"] or CONFIG["use_margin"]
    frozen_bank = centers = confuser_mask = anchor_w = None
    if use_reg:
        tl0 = pool_labels[indices_dict["train"]]
        cnt = np.array([(tl0 == c).sum() for c in range(C_NUM)], float).clip(min=1)
        aw = (cnt.max()/cnt) ** CONFIG["anchor_gamma"]
        anchor_w = torch.tensor(aw/aw.mean(), dtype=torch.float, device=DEVICE)
        print("  building frozen feature bank for the anchor term ...")
        frozen_bank = build_frozen_bank(tag, spec)
        centers = torch.zeros(C_NUM, frozen_bank.shape[1], device=DEVICE)
        tg_t = torch.tensor(indices_dict["train"], device=DEVICE)
        tl_t = torch.tensor(tl0, device=DEVICE)

    history = {k: [] for k in ["tr_loss", "tr_acc", "val_loss", "val_acc", "val_mf1",
                               "ema_mf1", "anchor", "margin", "group"]}
    last_val_cm = None
    best_f1, best_state, best_src, wait = -1.0, None, "raw", 0
    ema = None

    model.freeze_encoder()
    base_lrs = [spec["lr_head"], spec["lr_head"]]
    opt = optim.AdamW(param_groups(model, spec["lr_head"], spec["lr_head"], CONFIG["weight_decay"]))
    ft_epochs = max(1, spec["epochs"] - spec["freeze_epochs"])

    for epoch in range(1, spec["epochs"] + 1):
        if epoch == spec["freeze_epochs"] + 1:
            model.unfreeze_all()
            base_lrs = [spec["lr_full"], spec["lr_full"]*CONFIG["head_lr_mult"]]
            opt = optim.AdamW(param_groups(model, base_lrs[0], base_lrs[1], CONFIG["weight_decay"]))
            if CONFIG["ema_decay"] > 0:
                ema = ModelEMA(model, CONFIG["ema_decay"])
            print(f"  -- epoch {epoch}: unfreeze | enc lr {base_lrs[0]:.1e}, head lr {base_lrs[1]:.1e}"
                  + (" | EMA on" if ema else ""))
            if use_reg:
                for c in range(C_NUM):
                    sel = tg_t[tl_t == c]
                    if len(sel): centers[c] = frozen_bank[sel].mean(0)
                if CONFIG["use_margin"] and last_val_cm is not None:
                    print("  confusion-aware margin pairs (from val confusion):")
                    confuser_mask = build_confuser_mask(last_val_cm, CONFIG["n_confusable_pairs"])

        reg_on = use_reg and epoch > spec["freeze_epochs"]
        ft_frac0 = max(0, epoch - spec["freeze_epochs"] - 1) / ft_epochs
        model.train(); opt.zero_grad()
        tot = cor = 0; run_loss = a_run = m_run = g_run = 0.0
        nsteps = max(1, len(train_loader)); step = -1
        for step, (images, labels, gidx) in enumerate(train_loader):
            if epoch > spec["freeze_epochs"]:
                set_lr(opt, base_lrs, ft_frac0 + (step/nsteps)/ft_epochs, CONFIG["warmup_frac"])
            images, labels, gidx = images.to(DEVICE), labels.to(DEVICE), gidx.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
                logits, feats = model.forward_with_features(images)
                logits = logits.float()
                loss = ce(logits, labels)
            if CONFIG["use_group_loss"]:
                g = group_loss_fn(logits, labels)
                loss = loss + CONFIG["lambda_group"]*g; g_run += g.item()*images.size(0)
            feats = feats.float()
            if reg_on and CONFIG["use_anchor"]:
                a = anchor_loss_fn(feats, labels, gidx, frozen_bank, anchor_w)
                loss = loss + CONFIG["lambda_anchor"]*a; a_run += a.item()*images.size(0)
            if reg_on and CONFIG["use_margin"] and confuser_mask is not None:
                update_centers(feats.detach(), labels, centers, CONFIG["center_momentum"])
                m = margin_loss_fn(feats, labels, centers, confuser_mask)
                loss = loss + CONFIG["lambda_margin"]*m; m_run += m.item()*images.size(0)
            scaler.scale(loss/accum).backward()
            if (step + 1) % accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
                if ema is not None: ema.update(model)
            run_loss += loss.item()*images.size(0)
            tot += labels.size(0); cor += (logits.argmax(1) == labels).sum().item()
        if tot and (step + 1) % accum != 0:
            scaler.step(opt); scaler.update(); opt.zero_grad()
            if ema is not None: ema.update(model)

        vp, vloss, vacc = infer_eval(model, val_loader)
        vmf = f1_score(val_true, vp, average="macro")
        last_val_cm = confusion_matrix(val_true, vp, labels=list(range(C_NUM)))
        emf = -1.0
        if ema is not None:
            ep_, _, _ = infer_eval(ema.ema, val_loader)
            emf = f1_score(val_true, ep_, average="macro")
        for k, v in [("tr_loss", run_loss/max(tot,1)), ("tr_acc", cor/max(tot,1)),
                     ("val_loss", vloss), ("val_acc", vacc), ("val_mf1", vmf), ("ema_mf1", emf),
                     ("anchor", a_run/max(tot,1)), ("margin", m_run/max(tot,1)),
                     ("group", g_run/max(tot,1))]:
            history[k].append(v)
        print(f"  E{epoch:02d}/{spec['epochs']} | tr {run_loss/max(tot,1):.3f}/{cor/max(tot,1):.3f} | "
              f"val {vloss:.3f}/{vacc:.3f} mF1 {vmf:.4f}"
              + (f" | EMA mF1 {emf:.4f}" if ema is not None else ""))

        cand = [(vmf, "raw", model)] + ([(emf, "ema", ema.ema)] if ema is not None else [])
        cf1, csrc, cmodel = max(cand, key=lambda t: t[0])
        if cf1 > best_f1:
            best_f1, best_state, best_src, wait = cf1, copy.deepcopy(cmodel.state_dict()), csrc, 0
        else:
            wait += 1
            if wait >= CONFIG["patience"]:
                print("  early stop"); break
    print(f"  best val macro-F1 {best_f1:.4f} (from {best_src} weights)")

    model.load_state_dict(best_state)
    val_logits  = infer_logits(model, val_loader, spec)
    test_logits = infer_logits(model, test_loader, spec)
    np.save(f"{out_dir}/{tag}_val_logits.npy", val_logits)
    np.save(f"{out_dir}/{tag}_test_logits.npy", test_logits)
    history.update(best_val_mf1=float(best_f1), weights_from=best_src,
                   resolved_backbone=model.resolved, seed=int(seed))
    json.dump(history, open(f"{out_dir}/{tag}_history.json", "w"))
    torch.save(best_state, f"{out_dir}/{tag}_best.pt")
    print(f"  saved logits + weights -> {out_dir}")
    del model
    if frozen_bank is not None: del frozen_bank
    torch.cuda.empty_cache()
    return val_logits, test_logits

print("Global-expert training loop ready (no cRT stage).")


# %%
# == the Glaucoma / Healthy / Myopia anatomy specialist =========================
TRI_SHORT = list(CONFIG["triangle"])
TRI = [SHORT.index(s) for s in TRI_SHORT]                  # 9-way indices of the triangle
TRI_MAP = {g: i for i, g in enumerate(TRI)}                 # 9-way -> 3-way
N_FEATS = len(ANAT_FEATS)

class AnatomySpecialist(nn.Module):
    """CNN on the anatomy composite + MLP on the CDR features -> 3-way logits."""
    def __init__(self, names, n_feats, n_cls=3, drop_path=0.1, hidden=32, pretrained=None):
        super().__init__()
        pre = CONFIG.get("pretrained", True) if pretrained is None else pretrained
        last = None
        for n in (names if isinstance(names, (list, tuple)) else [names]):
            for kw in (dict(drop_path_rate=drop_path), dict(drop_rate=drop_path), dict()):
                try:
                    self.net = timm.create_model(n, pretrained=pre, num_classes=0, **kw)
                    self.resolved = n; break
                except Exception as e:
                    last = e
            if hasattr(self, "net"):
                break
        if not hasattr(self, "net"):
            raise RuntimeError(f"None of {names} could be created: {last}")
        d = self.net.num_features
        self.fmlp = nn.Sequential(nn.Linear(n_feats, hidden), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.head = nn.Linear(d + hidden, n_cls)
    def forward(self, x, f):
        return self.head(torch.cat([self.net(x), self.fmlp(f)], 1))
    def freeze_encoder(self):
        for p in self.net.parameters(): p.requires_grad = False
    def unfreeze_all(self):
        for p in self.parameters(): p.requires_grad = True

def _spec_loaders(spec):
    sz, bs, nw = spec["img_size"], spec["batch_size"], CONFIG["num_workers"]
    tr_idx = [i for i in indices_dict["train"] if pool_labels[i] in TRI]
    tr = FundusDataset(tr_idx, "anat", make_tf(sz, True, photometric=False),
                       with_feats=True, label_map=TRI_MAP)
    mk = lambda idx: FundusDataset(idx, "anat", make_tf(sz, False), with_feats=True, label_map=TRI_MAP)
    return (DataLoader(tr, bs, shuffle=True, num_workers=nw, drop_last=len(tr) > bs, pin_memory=True),
            DataLoader(mk(indices_dict["val"]), bs, shuffle=False, num_workers=nw, pin_memory=True),
            DataLoader(mk(indices_dict["test"]), bs, shuffle=False, num_workers=nw, pin_memory=True))

def train_specialist(seed):
    spec = SPECIALIST_SPEC; out_dir = seed_dir(seed); set_seed(seed)
    print(f"\n{'='*74}\nTRAINING {SPEC_TAG} (seed {seed})  classes={TRI_SHORT}  "
          f"img={spec['img_size']}  features={N_FEATS}\n{'='*74}")
    model = AnatomySpecialist(spec["timm_name"], N_FEATS, 3, spec["drop_path"],
                              spec["feat_hidden"]).to(DEVICE)
    RESOLVED_NAME[SPEC_TAG] = model.resolved
    tr_ld, va_ld, te_ld = _spec_loaders(spec)
    yv3 = np.array([TRI_MAP[int(v)] for v in val_true if int(v) in TRI_MAP])
    ce = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG["use_amp"])
    hist = {k: [] for k in ["tr_loss", "tr_acc", "val_loss", "val_acc", "val_mf1", "ema_mf1"]}
    best, best_state, best_src, wait, ema = -1.0, None, "raw", 0, None
    model.freeze_encoder()
    base = [spec["lr_head"]]
    opt = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=spec["lr_head"],
                      weight_decay=CONFIG["weight_decay"])
    ft_epochs = max(1, spec["epochs"] - spec["freeze_epochs"])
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
        for k, v in [("tr_loss", run / max(tot, 1)), ("tr_acc", cor / max(tot, 1)), ("val_loss", vl),
                     ("val_acc", va), ("val_mf1", vmf), ("ema_mf1", emf)]:
            hist[k].append(v)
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
    vlog = infer_logits(model, va_ld, spec, with_feats=True)       # every val image, 3-way
    tlog = infer_logits(model, te_ld, spec, with_feats=True)
    np.save(f"{out_dir}/{SPEC_TAG}_val_logits.npy", vlog)
    np.save(f"{out_dir}/{SPEC_TAG}_test_logits.npy", tlog)
    hist.update(best_val_mf1=float(best), weights_from=best_src, resolved_backbone=model.resolved,
                seed=int(seed))
    json.dump(hist, open(f"{out_dir}/{SPEC_TAG}_history.json", "w"))
    torch.save(best_state, f"{out_dir}/{SPEC_TAG}_best.pt")
    print(f"  specialist best val macro-F1 (triangle) {best:.4f} -> {out_dir}")
    del model; torch.cuda.empty_cache()
    return vlog, tlog

print(f"Anatomy specialist ready: triangle {TRI_SHORT} -> indices {TRI}")


# %%
# == Phase 3 driver: every model x every seed, resumable =======================
RUN_MULTISEED = True        # False -> only the first seed is trained (no variance estimates later)
SEEDS = list(CONFIG["seeds"]) if RUN_MULTISEED else [CONFIG["seeds"][0]]
BASE_SEED = int(CONFIG["seeds"][0])
TRAIN_TAGS = MODEL_TAGS + [SPEC_TAG]

def has_logits(tag, s):
    d = seed_dir(s)
    return os.path.exists(f"{d}/{tag}_val_logits.npy") and os.path.exists(f"{d}/{tag}_test_logits.npy")

t_all = time.time()
todo = [(s, t) for s in SEEDS for t in TRAIN_TAGS if not has_logits(t, s)]
print(f"{len(todo)} model-runs to train ({len(SEEDS)} seed(s) x {len(TRAIN_TAGS)} models; "
      f"cached runs are skipped): {todo}")
for s, tag in todo:
    CONFIG["seed"] = int(s)
    try:
        if tag == SPEC_TAG:
            train_specialist(s)
        else:
            train_expert(tag, s)
    finally:
        CONFIG["seed"] = BASE_SEED

# ---- promote the base seed to the frozen bundle --------------------------------
for tag in TRAIN_TAGS:
    d = seed_dir(BASE_SEED)
    for f in [f"{tag}_val_logits.npy", f"{tag}_test_logits.npy", f"{tag}_history.json"]:
        if os.path.exists(f"{d}/{f}"):
            shutil.copyfile(f"{d}/{f}", f"{CONFIG['save_dir']}/{f}")
    if os.path.exists(f"{d}/{tag}_best.pt"):
        shutil.copyfile(f"{d}/{tag}_best.pt", f"{BUNDLE_DIR}/{tag}_best.pt")
    h = json.load(open(f"{d}/{tag}_history.json")) if os.path.exists(f"{d}/{tag}_history.json") else {}
    if h.get("resolved_backbone"):
        RESOLVED_NAME[tag] = h["resolved_backbone"]

RESULTS = {t: (np.load(f"{CONFIG['save_dir']}/{t}_val_logits.npy"),
               np.load(f"{CONFIG['save_dir']}/{t}_test_logits.npy")) for t in MODEL_TAGS}
SPEC_RESULTS = (np.load(f"{CONFIG['save_dir']}/{SPEC_TAG}_val_logits.npy"),
                np.load(f"{CONFIG['save_dir']}/{SPEC_TAG}_test_logits.npy"))
SEEDS_AVAILABLE = [s for s in SEEDS if all(has_logits(t, s) for t in TRAIN_TAGS)]
print(f"\nAll training done in {(time.time()-t_all)/60:.1f} min. Seeds with a complete set of "
      f"models: {SEEDS_AVAILABLE}. Base seed {BASE_SEED} promoted to {BUNDLE_DIR}.")


# %%
for tag in TRAIN_TAGS:
    hp = f"{CONFIG['save_dir']}/{tag}_history.json"
    if not os.path.exists(hp): print(f"No history for {tag}."); continue
    h = json.load(open(hp)); e1 = range(1, len(h["tr_loss"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
    fig.suptitle(f"{tag} - training diagnostics, seed {h.get('seed', BASE_SEED)} "
                 f"(backbone {h.get('resolved_backbone','?')}, best weights: {h.get('weights_from','?')})",
                 fontweight="bold", fontsize=12)
    ax[0].plot(e1, h["tr_loss"], "-o", ms=3, label="train"); ax[0].plot(e1, h["val_loss"], "-s", ms=3, label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(e1, h["tr_acc"], "-o", ms=3, label="train"); ax[1].plot(e1, h["val_acc"], "-s", ms=3, label="val")
    ax[1].set_title("Accuracy" + (" (triangle)" if tag == SPEC_TAG else "")); ax[1].set_xlabel("epoch")
    ax[1].set_ylim(0, 1.02); ax[1].legend()
    ax[2].plot(e1, h["val_mf1"], "-o", ms=3, color="tab:green", label="val macro-F1 (raw)")
    if any(v > 0 for v in h.get("ema_mf1", [])):
        ax[2].plot(e1, [v if v > 0 else np.nan for v in h["ema_mf1"]], "-^", ms=3,
                   color="tab:red", label="val macro-F1 (EMA)")
    ax[2].set_title("Validation macro-F1"); ax[2].set_xlabel("epoch"); ax[2].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(f"{FIG_DIR}/10_{tag}_training_curves.png", dpi=150, bbox_inches="tight"); plt.show()
