# %% [markdown]
# **common/s10_models_losses.py** - timm model builders, weight EMA, and the auxiliary losses: group, anchor, confusion-aware margin (Supplementary S1.4).
#
# Extracted verbatim from notebook cell(s) v3[23], v3[24], v3[25]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Model builders, weight EMA, and the loss terms
#
# `TimmClassifier` wraps any timm backbone behind one interface so a single training loop drives
# CNNs and transformers alike. `timm_name` is a *list* of candidates: the first one whose pretrained
# weights instantiate wins, so the notebook still runs if a specific checkpoint is unavailable.
#
# Three loss terms sit on top of label-smoothed cross-entropy:
#
# * **Domain-aware group loss** (reference paper, Eq. 1). The nine-way posterior is pooled into
#   {Healthy, any-disease} and penalised at group level. A Glaucoma image predicted as Myopia is not
#   penalised by this term; a Glaucoma image predicted as Healthy is. It targets exactly the error a
#   screening system must not make.
# * **Frequency-adaptive anchor** (carried over from v1): keeps fine-tuned features from drifting away
#   from the pretrained manifold, weighted towards rarer classes.
# * **Confusion-aware margin** (carried over from v1): pushes apart the class centres of the pairs the
#   model actually confuses on validation.

# %%
RESOLVED_NAME = {}

def create_timm(names, num_classes, drop_path):
    last = None
    for n in (names if isinstance(names, (list, tuple)) else [names]):
        for kw in (dict(drop_path_rate=drop_path), dict(drop_rate=drop_path), dict()):
            try:
                m = timm.create_model(n, pretrained=CONFIG.get("pretrained", True),
                                      num_classes=num_classes, **kw)
                return m, n
            except Exception as e:
                last = e
    raise RuntimeError(f"None of {names} could be created: {last}")

class TimmClassifier(nn.Module):
    def __init__(self, names, num_classes, drop_path=0.1):
        super().__init__()
        self.net, self.resolved = create_timm(names, num_classes, drop_path)
    def forward(self, x): return self.net(x)
    def feature_map(self, x): return self.net.forward_features(x)
    def forward_with_features(self, x):
        f = self.net.forward_features(x)
        if hasattr(self.net, "forward_head"):
            pooled = self.net.forward_head(f, pre_logits=True)
        elif f.ndim == 4:
            pooled = F.adaptive_avg_pool2d(f, 1).flatten(1)
        else:
            pooled = f.mean(1)
        return self.net.get_classifier()(pooled), pooled
    @property
    def head(self): return self.net.get_classifier()
    def reset_head(self, num_classes):
        self.net.reset_classifier(num_classes); self.net.to(DEVICE)
    def freeze_encoder(self):
        for p in self.net.parameters(): p.requires_grad = False
        for p in self.net.get_classifier().parameters(): p.requires_grad = True
    def unfreeze_all(self):
        for p in self.net.parameters(): p.requires_grad = True

def build_model(tag, num_classes):
    spec = MODEL_SPECS[tag]
    m = TimmClassifier(spec["timm_name"], num_classes, spec["drop_path"]).to(DEVICE)
    RESOLVED_NAME[tag] = m.resolved
    return m

def build_feature_extractor(tag):
    spec = MODEL_SPECS[tag]
    name = RESOLVED_NAME.get(tag, spec["timm_name"])
    m, _ = create_timm(name, 0, 0.0)
    return m.to(DEVICE).eval()

class ModelEMA:
    """Exponential moving average of weights, with the usual warmup on the decay factor."""
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters(): p.requires_grad_(False)
        self.decay, self.step = decay, 0
    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point: v.mul_(d).add_(msd[k].detach().to(v.dtype), alpha=1-d)
            else:                          v.copy_(msd[k])

def param_groups(model, lr_enc, lr_head, wd):
    hid = {id(p) for p in model.head.parameters()}
    enc = [p for p in model.parameters() if id(p) not in hid and p.requires_grad]
    hd  = [p for p in model.head.parameters() if p.requires_grad]
    return [{"params": enc, "lr": lr_enc, "weight_decay": wd},
            {"params": hd,  "lr": lr_head, "weight_decay": wd}]

def set_lr(opt, base_lrs, frac, warmup=0.05):
    s = frac/warmup if frac < warmup else 0.5*(1 + math.cos(math.pi*(frac-warmup)/max(1e-8, 1-warmup)))
    for g, b in zip(opt.param_groups, base_lrs): g["lr"] = b*s

print("Model builders + EMA ready.")

# %%
# ── domain-aware group loss (ref. paper, Eq. 1): healthy vs any-disease ───────
GROUP_MAT = torch.zeros(C_NUM, 2, device=DEVICE)
GROUP_MAT[:, 1] = 1.0; GROUP_MAT[HEALTHY_IDX, 1] = 0.0; GROUP_MAT[HEALTHY_IDX, 0] = 1.0
GROUP_OF = torch.ones(C_NUM, dtype=torch.long, device=DEVICE); GROUP_OF[HEALTHY_IDX] = 0
print("Group loss grouping — group 0:", SHORT[HEALTHY_IDX],
      "| group 1:", [s for i, s in enumerate(SHORT) if i != HEALTHY_IDX])

def group_loss_fn(logits, labels):
    pg = logits.softmax(1) @ GROUP_MAT                 # [N, 2]
    return F.nll_loss(torch.log(pg.clamp_min(1e-8)), GROUP_OF[labels])

# ── v1 feature regularisers ───────────────────────────────────────────────────
def anchor_loss_fn(feats, labels, gidx, frozen_bank, anchor_w):
    cos = (F.normalize(feats, dim=1) * frozen_bank[gidx]).sum(1)
    w = anchor_w[labels]
    return (w * (1.0 - cos)).sum() / w.sum().clamp(min=1e-6)

def margin_loss_fn(feats, labels, centers, confuser_mask):
    sims = F.normalize(feats, dim=1) @ F.normalize(centers, dim=1).t()
    pen = F.relu(sims - CONFIG["margin_target_cos"]) * confuser_mask[labels]
    return pen.sum() / confuser_mask[labels].sum().clamp(min=1.0)

@torch.no_grad()
def update_centers(feats, labels, centers, momentum):
    for c in labels.unique():
        m = feats[labels == c].mean(0)
        centers[c] = m if centers[c].abs().sum() == 0 else centers[c].mul(momentum).add(m, alpha=1-momentum)

def build_confuser_mask(cm, k):
    rec = cm.astype(float) / cm.astype(float).sum(1, keepdims=True).clip(min=1)
    mask = torch.zeros(C_NUM, C_NUM, device=DEVICE)
    score = {(i, j): rec[i, j] + rec[j, i] for i in range(C_NUM) for j in range(C_NUM) if i < j}
    for (i, j), s in sorted(score.items(), key=lambda kv: -kv[1])[:k]:
        mask[i, j] = mask[j, i] = 1.0
        print(f"      confusable: {SHORT[i]:<9} <-> {SHORT[j]:<9} (score {s:.2f})")
    return mask

def build_frozen_bank(tag, spec):
    fmodel = build_feature_extractor(tag)
    ds = FundusDataset(indices_dict["train"], spec["view"], make_tf(spec["img_size"]), return_index=True)
    ld = DataLoader(ds, spec["batch_size"], shuffle=False, num_workers=CONFIG["num_workers"])
    bank = None
    with torch.no_grad():
        for images, _lab, gidx in ld:
            with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
                f = fmodel(images.to(DEVICE))
            f = F.normalize(f.float(), dim=1)
            if bank is None: bank = torch.zeros(len(pool), f.shape[1], device=DEVICE)
            bank[gidx.to(DEVICE)] = f
    del fmodel; torch.cuda.empty_cache()
    return bank

print("Loss terms ready.")
