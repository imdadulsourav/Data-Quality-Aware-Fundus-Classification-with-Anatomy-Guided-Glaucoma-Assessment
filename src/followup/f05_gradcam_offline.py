# %% [markdown]
# **followup/f05_gradcam_offline.py** - Phase 8 Grad-CAM as run in notebooks A-D (builds the model offline; otherwise identical).
#
# Extracted verbatim from notebook cell(s) A[46], A[47]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 8 — Grad-CAM
#
# Where does the strongest global expert look? Sampled from the classes that carry the residual
# confusion, so the figure speaks to the actual failure mode rather than to easy cases.

# %%
def gradcam(model, x, cls):
    """Grad-CAM on the backbone's last feature map. Handles NCHW (CNNs) and NHWC (Swin)."""
    model.eval()
    f = model.net.forward_features(x)
    f.retain_grad()
    nchw = not (f.ndim == 4 and f.shape[3] > f.shape[1])
    logits = model.net.forward_head(f) if hasattr(model.net, "forward_head") else None
    if logits is None:
        pooled = F.adaptive_avg_pool2d(f, 1).flatten(1) if nchw else f.mean((1, 2))
        logits = model.net.get_classifier()(pooled)
    model.zero_grad(set_to_none=True)
    logits[0, cls].backward()
    g = f.grad
    if nchw:
        cam = F.relu((g.mean((2, 3), keepdim=True) * f).sum(1))[0]
    else:
        cam = F.relu((g.mean((1, 2), keepdim=True) * f).sum(-1))[0]
    cam = cam.detach().float().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

CAM_TAG = max([t for t in MODEL_TAGS if MODEL_SPECS[t]["view"] == "global"],
              key=lambda t: solo_val_acc[MODEL_TAGS.index(t)])
ckpt = f"{BUNDLE_DIR}/{CAM_TAG}_best.pt"
if not os.path.exists(ckpt):
    print(f"No checkpoint for {CAM_TAG} (logits were loaded from cache) — skipping Grad-CAM.")
else:
    spec = MODEL_SPECS[CAM_TAG]
    # the checkpoint supplies every weight: build WITHOUT downloading ImageNet weights, so this cell
    # needs neither internet nor the huggingface hub
    _pre = CONFIG.get('pretrained', True); CONFIG['pretrained'] = False
    try:
        cam_model = build_model(CAM_TAG, C_NUM)
    finally:
        CONFIG['pretrained'] = _pre
    cam_model.load_state_dict(torch.load(ckpt, map_location=DEVICE)); cam_model.eval()
    tf = make_tf(spec["img_size"], False)
    focus = [i for i, s in enumerate(SHORT) if s in ("Glaucoma", "Healthy", "Myopia", "MacScar", "DR")]
    focus = focus or list(range(C_NUM))
    picks = []
    for c in focus:
        cand = [i for i in indices_dict["test"] if pool_labels[i] == c]
        if cand: picks.append((c, cand[0]))
    fig, axes = plt.subplots(2, len(picks), figsize=(2.6*len(picks), 5.6))
    axes = np.atleast_2d(axes)
    for j, (c, gi) in enumerate(picks):
        img = np.array(Image.open(pool_paths_g[gi]).convert("RGB"))
        x = tf(image=img)["image"].unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = int(cam_model(x).argmax(1).item())
        cam = gradcam(cam_model, x, pred)
        cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
        axes[0, j].imshow(img); axes[0, j].axis("off")
        axes[0, j].set_title(f"true {SHORT[c]}\npred {SHORT[pred]}", fontsize=8,
                             color=("green" if pred == c else "crimson"))
        axes[1, j].imshow(img); axes[1, j].imshow(cam, cmap="jet", alpha=0.42); axes[1, j].axis("off")
    fig.suptitle(f"Grad-CAM — {CAM_TAG}", fontweight="bold", fontsize=13)
    plt.tight_layout(); fig.savefig(f"{FIG_DIR}/31_gradcam.png", dpi=150, bbox_inches="tight"); plt.show()
    del cam_model; torch.cuda.empty_cache()
