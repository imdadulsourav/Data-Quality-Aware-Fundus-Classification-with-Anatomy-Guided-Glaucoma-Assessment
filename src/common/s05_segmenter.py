# %% [markdown]
# **common/s05_segmenter.py** - Phase 0a: two-stage U-Net optic disc / cup segmenter (Drishti-GS), with held-out Dice.
#
# Extracted verbatim from notebook cell(s) v3[11]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Phase 0a - optic disc / cup segmenter: data discovery, model, training, evaluation ==
IMG_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_HINT = ("mask", "gt", "groundtruth", "ground_truth", "ground truth", "label", "annot",
             "softmap", "segmentation", "disc_cup", "odoc", "od_oc")
SEG_DIR   = f"{CONFIG['save_dir']}/segmenter"
os.makedirs(SEG_DIR, exist_ok=True)

def _mask_role(rel):
    """'cup', 'disc' or 'combined', from the mask's path relative to the dataset root."""
    s = rel.lower().replace("\\", "/")
    name = s.split("/")[-1]
    if "cup" in name or "_oc" in name or "-oc" in name:
        return "cup"
    if "disc" in name or "_od" in name or "-od" in name:
        if "cup" not in name:
            return "disc"
    folder = "/".join(s.split("/")[:-1])
    if "cup" in folder and "disc" not in folder:
        return "cup"
    if "disc" in folder and "cup" not in folder:
        return "disc"
    return "combined"

def _looks_like_mask(rel):
    s = rel.lower().replace("\\", "/")
    return any(h in s for h in MASK_HINT) or _mask_role(rel) != "combined" and (
        "cup" in s.split("/")[-1] or "disc" in s.split("/")[-1])

def discover_seg_pairs(roots, max_depth=6):
    """[(image_path, [(mask_path, role), ...]), ...] from the first root that yields pairs."""
    cand = [Path(r) for r in roots if r and Path(r).is_dir()]
    if not cand and Path("/kaggle/input").is_dir():   # bounded hunt for any disc/cup corpus
        for p in sorted(Path("/kaggle/input").glob("*")):
            n = p.name.lower()
            if any(k in n for k in ("refuge", "drishti", "origa", "rim-one", "rimone", "papila",
                                    "optic-disc", "optic_disc", "disc-cup", "odoc")):
                cand.append(p)
    for root in cand:
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
        masks = [p for p in files if _looks_like_mask(str(p.relative_to(root)))]
        mset  = set(masks)
        imgs  = [p for p in files if p not in mset]
        by_stem = defaultdict(list)
        for m in masks:
            by_stem[m.stem.lower()].append(m)
        mstems = sorted(by_stem)
        pairs = []
        for im in imgs:
            st = im.stem.lower()
            hits = []
            for ms in mstems:          # mask stem == image stem, or image stem + separator + suffix
                if ms == st or (ms.startswith(st) and ms[len(st)] in "_-. "):
                    hits += [(m, _mask_role(str(m.relative_to(root)))) for m in by_stem[ms]]
            if hits:
                pairs.append((im, hits))
        if len(pairs) >= 10:
            print(f"  segmentation corpus: {root}  ({len(pairs)} image/mask pairs, "
                  f"{len(imgs)} images, {len(masks)} mask files)")
            return root, pairs
        print(f"  {root}: only {len(pairs)} image/mask pairs found - skipped")
    return None, []

def _read_gray(p):
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        m = np.array(Image.open(p))
    if m.ndim == 3:
        m = m[..., :3].max(axis=2)
    return m

def decode_masks(hits, layout="auto"):
    """(disc_bool, cup_bool_or_None) at the mask's own resolution."""
    disc = cup = None
    for path, role in hits:
        m = _read_gray(path)
        vals, counts = np.unique(m, return_counts=True)
        if layout == "refuge":
            d, c = m < 200, m < 64
        elif layout == "index":
            d, c = m >= 1, m >= 2
        elif len(vals) > 3:                                    # soft map -> threshold
            fg = m > (float(m.max()) / 2.0)
            d, c = (fg, None) if role != "cup" else (None, fg)
        elif len(vals) == 3:                                   # one mask, three levels
            bg = vals[int(np.argmax(counts))]
            far = vals[int(np.argmax(np.abs(vals.astype(float) - float(bg))))]
            d, c = (m != bg), (m == far)
        elif len(vals) == 2:
            bg = vals[int(np.argmax(counts))]
            fg = m != bg
            d, c = (fg, None) if role != "cup" else (None, fg)
        else:
            d, c = None, None
        if role == "cup" and d is not None and c is None:
            d, c = None, d
        if d is not None:
            disc = d if disc is None else (disc | d)
        if c is not None:
            cup = c if cup is None else (cup | c)
    if disc is not None and cup is not None and cup.shape != disc.shape:
        cup = cv2.resize(cup.astype(np.uint8), (disc.shape[1], disc.shape[0]),
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    if disc is not None and cup is not None:
        disc = disc | cup                        # the cup lies inside the disc by definition
    return disc, cup

def build_seg_samples(pairs, cfg, layout="auto"):
    """Pre-resized training samples for both stages. Returns (global_samples, roi_samples)."""
    Sg, Sr, frac = cfg["seg_global_size"], cfg["seg_roi_size"], cfg["disc_roi_frac"]
    G, R, n_bad = [], [], 0
    rs = np.random.RandomState(0)
    order = rs.permutation(len(pairs))[:cfg["seg_max_images"]]
    for k in order:
        im_p, hits = pairs[k]
        try:
            img = np.array(Image.open(im_p).convert("RGB"))
            disc, cup = decode_masks(hits, layout)
        except Exception:
            n_bad += 1; continue
        if disc is None or disc.sum() == 0:
            n_bad += 1; continue
        if disc.shape != img.shape[:2]:
            disc = cv2.resize(disc.astype(np.uint8), (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
            if cup is not None:
                cup = cv2.resize(cup.astype(np.uint8), (img.shape[1], img.shape[0]),
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
        if disc.mean() > 0.5:                    # inverted polarity
            disc = ~disc
        has_cup = cup is not None and cup.sum() > 0
        cup = cup if has_cup else np.zeros_like(disc)
        mk = np.stack([disc, cup], -1).astype(np.uint8)
        (r0, r1, c0, c1), _ = crop_fundus_bbox(img)
        img_c, mk_c = img[r0:r1, c0:c1], mk[r0:r1, c0:c1]
        frac_disc = mk_c[..., 0].mean()
        ys, xs = np.where(mk_c[..., 0] > 0)
        if len(ys) == 0:
            n_bad += 1; continue
        cy, cx = int(ys.mean()), int(xs.mean())
        if frac_disc <= 0.15:                    # a whole-fundus image: usable for both stages
            gi, _ = letterbox(img_c, Sg)
            gm, _ = letterbox(mk_c, Sg, interp=cv2.INTER_NEAREST)
            G.append(dict(img=gi, mask=gm, has_cup=has_cup, src=str(im_p)))
            side = int(round(frac * min(img_c.shape[:2])))
        else:                                    # already a disc-centred crop: stage 2 only
            side = int(min(img_c.shape[:2]) / 1.4)
        big = int(round(side * 1.4))
        ri, _ = square_crop(img_c, cx, cy, big)
        rm, _ = square_crop(mk_c, cx, cy, big)
        bs = int(round(Sr * 1.4))
        R.append(dict(img=cv2.resize(ri, (bs, bs), interpolation=cv2.INTER_AREA),
                      mask=cv2.resize(rm, (bs, bs), interpolation=cv2.INTER_NEAREST),
                      has_cup=has_cup, src=str(im_p)))
    print(f"  seg samples: {len(G)} whole-fundus (stage 1+2), {len(R)} ROI (stage 2), "
          f"{n_bad} unreadable/empty; with cup annotation: {sum(r['has_cup'] for r in R)}")
    return G, R

def _seg_aug(train):
    t = [A.HorizontalFlip(p=0.5)] if train else []
    if train:
        try:
            t.append(A.Affine(scale=(0.9, 1.1), translate_percent=(-0.04, 0.04),
                              rotate=(-15, 15), p=0.7))
        except Exception:
            t.append(A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5))
        t += [A.RandomBrightnessContrast(0.25, 0.25, p=0.7),
              A.HueSaturationValue(8, 15, 10, p=0.5)]   # camera-colour robustness
    t += [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2(transpose_mask=True)]
    return A.Compose(t)

class SegDS(Dataset):
    def __init__(self, samples, stage, size, train):
        self.s, self.stage, self.size, self.train = samples, stage, size, train
        self.tf = _seg_aug(train)
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        r = self.s[i]; img, mk = r["img"], r["mask"]
        if self.stage == "roi":                   # random (train) or centred (eval) S x S window
            big = img.shape[0]; S = self.size; slack = big - S
            if self.train:
                y0 = int(np.random.randint(0, slack + 1)); x0 = int(np.random.randint(0, slack + 1))
            else:
                y0 = x0 = slack // 2
            img, mk = img[y0:y0+S, x0:x0+S], mk[y0:y0+S, x0:x0+S]
        o = self.tf(image=img, mask=mk)
        return o["image"], o["mask"].float(), float(r["has_cup"])

class TimmUNet(nn.Module):
    """U-Net decoder over a timm `features_only` encoder; 2 sigmoid outputs (disc, cup)."""
    def __init__(self, encoder="resnet34", n_out=2, pretrained=True, dec=(256, 128, 64, 32)):
        super().__init__()
        try:
            self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        except Exception as e:
            print(f"    encoder '{encoder}' pretrained={pretrained} failed ({e}); random init")
            self.enc = timm.create_model(encoder, features_only=True, pretrained=False)
        chs = self.enc.feature_info.channels()
        self.blocks = nn.ModuleList()
        c_in = chs[-1]
        for j, skip in enumerate(reversed(chs[:-1])):
            c_out = dec[min(j, len(dec)-1)]
            self.blocks.append(nn.Sequential(
                nn.Conv2d(c_in + skip, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True)))
            c_in = c_out
        self.head = nn.Conv2d(c_in, n_out, 1)
    def forward(self, x):
        feats = self.enc(x)
        y = feats[-1]
        for blk, skip in zip(self.blocks, reversed(feats[:-1])):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = blk(torch.cat([y, skip], 1))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(y)

def _dice_loss(logits, target, w_cup):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((2, 3)); den = p.sum((2, 3)) + target.sum((2, 3))
    d = 1 - (2 * inter + 1) / (den + 1)                     # [B, 2]
    w = torch.stack([torch.ones_like(w_cup), w_cup], 1)     # no cup annotation -> no cup loss
    return (d * w).sum() / w.sum().clamp(min=1)

def _np_dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s

def _vcdr(disc, cup):
    if disc.sum() == 0:
        return np.nan
    dy = np.where(disc.any(1))[0]; cy = np.where(cup.any(1))[0]
    return 0.0 if len(cy) == 0 else (cy.max() - cy.min() + 1) / (dy.max() - dy.min() + 1)

@torch.no_grad()
def seg_eval(model, samples, stage, size):
    model.eval()
    ds = SegDS(samples, stage, size, train=False)
    rows = []
    for i in range(len(ds)):
        x, m, hc = ds[i]
        with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
            pr = torch.sigmoid(model(x[None].to(DEVICE)).float())[0].cpu().numpy()
        d_p = largest_cc(pr[0] > 0.5); c_p = largest_cc((pr[1] > 0.5) & d_p)
        d_t, c_t = m[0].numpy() > 0.5, m[1].numpy() > 0.5
        r = dict(dice_disc=_np_dice(d_p, d_t))
        if hc > 0:
            r.update(dice_cup=_np_dice(c_p, c_t),
                     vcdr_abs_err=abs(_vcdr(d_p, c_p) - _vcdr(d_t, c_t)))
        rows.append(r)
    return pd.DataFrame(rows)

def train_segmenter(samples_tr, samples_va, stage, size, tag):
    set_seed(0)
    model = TimmUNet(CONFIG["seg_encoder"], 2, CONFIG["pretrained"]).to(DEVICE)
    ld = DataLoader(SegDS(samples_tr, stage, size, True), CONFIG["seg_batch"], shuffle=True,
                    num_workers=CONFIG["num_workers"], drop_last=len(samples_tr) > CONFIG["seg_batch"])
    opt = optim.AdamW(model.parameters(), lr=CONFIG["seg_lr"], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG["use_amp"])
    E = CONFIG["seg_epochs"]; best, best_state, hist = -1.0, None, []
    for ep in range(1, E + 1):
        for g in opt.param_groups:
            g["lr"] = CONFIG["seg_lr"] * 0.5 * (1 + math.cos(math.pi * (ep - 1) / E))
        model.train(); tot = 0.0; n = 0
        for x, m, hc in ld:
            x, m, hc = x.to(DEVICE), m.to(DEVICE), hc.to(DEVICE).float()
            with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
                lg = model(x).float()
            bce = F.binary_cross_entropy_with_logits(lg, m, reduction="none").mean((2, 3))
            w = torch.stack([torch.ones_like(hc), hc], 1)
            loss = (bce * w).sum() / w.sum() + _dice_loss(lg, m, hc)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0); n += x.size(0)
        ev = seg_eval(model, samples_va, stage, size)
        score = ev["dice_disc"].mean() if stage == "global" else \
            np.nanmean([ev["dice_disc"].mean(), ev.get("dice_cup", ev["dice_disc"]).mean()])
        hist.append(dict(epoch=ep, train_loss=tot / max(n, 1), val_score=score))
        print(f"    [{tag}] E{ep:02d}/{E} loss {tot/max(n,1):.4f} | val "
              f"{'disc Dice' if stage=='global' else 'mean disc/cup Dice'} {score:.4f}")
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); model.eval()
    return model, pd.DataFrame(hist)

@torch.no_grad()
def seg_predict(model, img_rgb, size):
    """[h, w, 2] sigmoid probabilities (disc, cup) at the input image's own resolution."""
    h, w = img_rgb.shape[:2]
    x, params = letterbox(img_rgb, size)
    t = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])(image=x)["image"]
    with torch.cuda.amp.autocast(enabled=CONFIG["use_amp"]):
        pr = torch.sigmoid(model(t[None].to(DEVICE)).float())[0].cpu().numpy()
    return unletterbox(np.ascontiguousarray(pr.transpose(1, 2, 0)), params, h, w)

def _seg_cfg_key():
    return {k: CONFIG[k] for k in ["seg_encoder", "seg_global_size", "seg_roi_size",
                                   "seg_epochs", "disc_roi_frac", "seg_layout"]}

# ---- train or load -----------------------------------------------------------
SEG, SEG_META = None, {"available": False, "reason": "not attempted"}
_meta_p = f"{BUNDLE_DIR}/seg_meta.json"
_wg, _wr = f"{BUNDLE_DIR}/seg_global.pt", f"{BUNDLE_DIR}/seg_roi.pt"
if os.path.exists(_meta_p) and os.path.exists(_wg) and os.path.exists(_wr) and \
        json.load(open(_meta_p)).get("cfg") == _seg_cfg_key():
    SEG_META = json.load(open(_meta_p))
    SEG = {}
    for k, wp in [("global", _wg), ("roi", _wr)]:
        m = TimmUNet(CONFIG["seg_encoder"], 2, False).to(DEVICE)
        m.load_state_dict(torch.load(wp, map_location=DEVICE)); m.eval(); SEG[k] = m
    print("Loaded trained segmenter from the bundle:",
          {k: SEG_META.get(k) for k in ["n_pairs", "test_dice_disc_roi", "test_dice_cup_roi"]})
else:
    print("Searching for an optic disc / cup segmentation corpus ...")
    SEG_ROOT, SEG_PAIRS = discover_seg_pairs(CONFIG["seg_roots"])
    if not SEG_PAIRS:
        SEG_META = {"available": False,
                    "reason": "no disc/cup segmentation dataset found under CONFIG['seg_roots'] "
                              "or /kaggle/input"}
        print("  !! NO segmentation corpus found. Every image will use the v2 brightness "
              "heuristic, cup-to-disc features will be missing, and the results file will state "
              "that no anatomy claim can be made. Attach REFUGE / Drishti-GS / ORIGA / RIM-ONE / "
              "PAPILA and set FUNDUS_SEG_ROOT to fix this.")
    else:
        G_all, R_all = build_seg_samples(SEG_PAIRS, CONFIG, CONFIG["seg_layout"])

        def _split3(lst, seed=0):
            rs = np.random.RandomState(seed); idx = rs.permutation(len(lst))
            nv = max(1, int(round(CONFIG["seg_val_frac"] * len(lst))))
            te, va, tr = idx[:nv], idx[nv:2*nv], idx[2*nv:]
            return [lst[i] for i in tr], [lst[i] for i in va], [lst[i] for i in te]

        # split by SOURCE image so a fundus image's global and ROI samples share a partition
        srcs = sorted({s["src"] for s in R_all})
        s_tr, s_va, s_te = (set(x) for x in _split3(srcs))
        part = lambda L, S: [s for s in L if s["src"] in S]
        Gtr, Gva, Gte = part(G_all, s_tr), part(G_all, s_va), part(G_all, s_te)
        Rtr, Rva, Rte = part(R_all, s_tr), part(R_all, s_va), part(R_all, s_te)
        print(f"  partition (by source image) train/val/test: "
              f"global {len(Gtr)}/{len(Gva)}/{len(Gte)} | ROI {len(Rtr)}/{len(Rva)}/{len(Rte)}")
        if len(Gtr) < 5 or len(Rtr) < 5 or not Gva or not Rva:
            SEG_META = {"available": False,
                        "reason": f"segmentation corpus too small after parsing "
                                  f"(global {len(G_all)}, ROI {len(R_all)})"}
            print("  !!", SEG_META["reason"])
        else:
            # visual check of the mask parsing BEFORE any training time is spent
            show = R_all[:min(6, len(R_all))]
            fig, axes = plt.subplots(1, len(show), figsize=(2.6*len(show), 2.8), squeeze=False)
            for ax, s in zip(axes[0], show):
                ov = s["img"].copy()
                for ch, col in [(0, (0, 255, 0)), (1, (255, 0, 0))]:
                    cn, _ = cv2.findContours(s["mask"][..., ch].astype(np.uint8),
                                             cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(ov, cn, -1, col, 2)
                ax.imshow(ov); ax.axis("off")
            fig.suptitle("Segmentation corpus - decoded ground truth (green disc, red cup). "
                         "Check this before trusting anything downstream.",
                         fontweight="bold", fontsize=10)
            plt.tight_layout(); fig.savefig(f"{FIG_DIR}/03a_seg_gt_parsing.png", dpi=130,
                                            bbox_inches="tight"); plt.show()

            t0 = time.time()
            print("  -- stage 1: disc localisation on the whole fundus --")
            seg_g, hist_g = train_segmenter(Gtr, Gva, "global", CONFIG["seg_global_size"], "global")
            print("  -- stage 2: disc + cup on the full-resolution disc ROI --")
            seg_r, hist_r = train_segmenter(Rtr, Rva, "roi", CONFIG["seg_roi_size"], "roi")
            ev_g = seg_eval(seg_g, Gte, "global", CONFIG["seg_global_size"]) if Gte else pd.DataFrame()
            ev_r = seg_eval(seg_r, Rte, "roi", CONFIG["seg_roi_size"]) if Rte else pd.DataFrame()
            torch.save(seg_g.state_dict(), _wg); torch.save(seg_r.state_dict(), _wr)
            hist_g.to_csv(f"{TAB_DIR}/seg_history_global.csv", index=False)
            hist_r.to_csv(f"{TAB_DIR}/seg_history_roi.csv", index=False)
            ev_r.to_csv(f"{TAB_DIR}/seg_test_per_image_roi.csv", index=False)
            _m = lambda df, c: (float(np.nanmean(df[c])) if (len(df) and c in df) else float("nan"))
            SEG_META = {"available": True, "cfg": _seg_cfg_key(), "root": str(SEG_ROOT),
                        "n_pairs": len(SEG_PAIRS), "n_global": len(G_all), "n_roi": len(R_all),
                        "n_test_global": len(Gte), "n_test_roi": len(Rte),
                        "test_dice_disc_global": _m(ev_g, "dice_disc"),
                        "test_dice_disc_roi": _m(ev_r, "dice_disc"),
                        "test_dice_cup_roi": _m(ev_r, "dice_cup"),
                        "test_vcdr_mae": _m(ev_r, "vcdr_abs_err"),
                        "train_minutes": round((time.time() - t0) / 60, 1)}
            json.dump(SEG_META, open(_meta_p, "w"), indent=2, default=float)
            SEG = {"global": seg_g, "roi": seg_r}
            print(f"  segmenter held-out TEST: disc Dice (whole fundus) "
                  f"{SEG_META['test_dice_disc_global']:.4f} | disc Dice (ROI) "
                  f"{SEG_META['test_dice_disc_roi']:.4f} | cup Dice (ROI) "
                  f"{SEG_META['test_dice_cup_roi']:.4f} | vCDR MAE {SEG_META['test_vcdr_mae']:.4f}")

            # qualitative test-set panel: ground truth vs prediction
            show = Rte[:min(6, len(Rte))]
            if show:
                fig, axes = plt.subplots(1, len(show), figsize=(2.6*len(show), 2.9), squeeze=False)
                for j, ax in enumerate(axes[0]):
                    S = CONFIG["seg_roi_size"]; big = show[j]["img"].shape[0]; o = (big - S) // 2
                    im = show[j]["img"][o:o+S, o:o+S].copy()
                    gm = show[j]["mask"][o:o+S, o:o+S]
                    pr = seg_predict(seg_r, im, S)
                    for msk, col in [(gm[..., 0] > 0, (0, 255, 0)),
                                     (gm[..., 1] > 0, (0, 160, 0)),
                                     (pr[..., 0] > 0.5, (255, 0, 0)),
                                     ((pr[..., 1] > 0.5) & (pr[..., 0] > 0.5), (255, 140, 0))]:
                        cn, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL,
                                                 cv2.CHAIN_APPROX_NONE)
                        cv2.drawContours(im, cn, -1, col, 1)
                    ax.imshow(im); ax.axis("off")
                fig.suptitle("Segmenter on held-out TEST images - green: ground truth, "
                             "red/orange: prediction (disc/cup)", fontweight="bold", fontsize=10)
                plt.tight_layout(); fig.savefig(f"{FIG_DIR}/03b_seg_test_predictions.png", dpi=130,
                                                bbox_inches="tight"); plt.show()
        del G_all, R_all

pd.DataFrame([SEG_META]).T.rename(columns={0: "value"}).to_csv(f"{TAB_DIR}/segmenter_summary.csv")
print("Segmenter available:", SEG is not None)
