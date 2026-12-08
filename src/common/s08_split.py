# %% [markdown]
# **common/s08_split.py** - Phase 2: near-duplicate audit and the frozen stratified 70/15/15 split.
#
# Extracted verbatim from notebook cell(s) v3[18], v3[19], v3[20]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 2 — near-duplicate audit and the frozen split
#
# Exact hashing cannot see a duplicate that was re-saved at a different size or with a different JPEG
# quality. We therefore cluster the pool by **correlation of high-pass 64x64 thumbnails** — each
# thumbnail has a heavily blurred copy of itself subtracted, then is mean-centred and L2-normalised,
# so the score measures shared *texture*, not shared *layout* — and report, for the split we actually
# use, how many test images have a near-duplicate sitting in train. That residual leak is a *measured*
# quantity here rather than an acknowledged unknown.
#
# *Why not a perceptual hash, and why high-pass?* Both were tried and both failed the same way. Every
# colour fundus photograph is a bright disc on black, so a 64-bit pHash puts most of the corpus inside
# one Hamming ball, and raw thumbnails of two completely unrelated eyes already correlate at ~0.95 —
# in either case the "near-duplicate" count becomes meaningless. Removing the low frequencies leaves
# the vessel and lesion texture, which is what actually identifies an individual photograph. The
# nearest-neighbour similarity histogram below shows where the threshold sits relative to the bulk of
# the distribution, so it can be checked rather than taken on faith.
#
# The default threshold, 0.97, was calibrated rather than guessed: re-encoding an image at JPEG
# quality 55 and round-tripping it through a different resolution leaves the score at 0.999+, while
# the nearest *unrelated* image tops out below 0.97. Duplicate recall is total and the false-pair
# rate is a few percent. Raise it if the histogram shows a fat tail against the line.
#
# Two split modes are available:
#
# * **`paper`** (default) — plain stratified 70/15/15. This is the protocol every published result on
#   this corpus uses, so the headline number stays comparable. The near-duplicate leak is reported.
# * **`group`** — near-duplicate clusters are kept whole and assigned to a single split, so no image
#   content of any kind crosses the boundary. Use this for the generalisation study; expect the test
#   number to be a little lower and a lot more honest.
#
# In both modes we assert that no exact hash group is shared across splits.

# %%
POOL_THUMBS = THUMBS[pool_src_pos]

def _unit_thumbs(thumbs, sigma=4.0):
    """High-pass, mean-centre and L2-normalise each thumbnail.

    The high-pass matters. Every fundus crop is a bright disc on black, so raw thumbnails of two
    completely different eyes already correlate at ~0.95 and the audit degenerates. Subtracting a
    heavily blurred copy removes that shared geometry and leaves the vessel/lesion texture, which
    is what actually identifies an individual photograph.
    """
    T = thumbs.astype(np.float32)
    X = np.stack([t - cv2.GaussianBlur(t, (0, 0), sigma) for t in T]).reshape(len(T), -1)
    X = X - X.mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

def near_dup_clusters(thumbs, thr, block=512):
    """Union-find over image pairs whose thumbnail correlation is >= thr.

    Blocked so memory stays flat. Also returns each image's best off-diagonal similarity,
    which is what the histogram below plots.
    """
    X = _unit_thumbs(thumbs); n = len(X)
    dsu = DSU(n); nn = np.zeros(n, np.float32)
    for i0 in range(0, n, block):
        S = X[i0:i0+block] @ X.T
        for r in range(S.shape[0]):
            S[r, i0+r] = -1.0
        nn[i0:i0+S.shape[0]] = S.max(1)
        rows, cols = np.where(S >= thr)
        for r, c in zip(rows, cols):
            if i0+r < c:
                dsu.union(int(i0+r), int(c))
    return np.array([dsu.find(i) for i in range(n)]), nn

nd_cluster, nn_sim = near_dup_clusters(POOL_THUMBS, CONFIG["near_dup_cos"])
pool["nd_cluster"] = nd_cluster
nd_sizes = pd.Series(nd_cluster).value_counts()
print(f"Near-duplicate clusters (high-pass thumbnail correlation >= {CONFIG['near_dup_cos']}): "
      f"{len(nd_sizes)} clusters, {int((nd_sizes>1).sum())} of them multi-image, "
      f"covering {int(nd_sizes[nd_sizes>1].sum())} images "
      f"({100*nd_sizes[nd_sizes>1].sum()/len(pool):.1f}% of the pool).")
nd_conf = pool.groupby("nd_cluster")["label"].nunique()
print(f"Near-duplicate clusters spanning >1 label: {int((nd_conf>1).sum())} "
      "(kept — thumbnail correlation is a similarity heuristic, not evidence of identity).")

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(nn_sim, bins=80, color="tab:blue", alpha=0.85)
ax.axvline(CONFIG["near_dup_cos"], color="crimson", ls="--",
           label=f"threshold {CONFIG['near_dup_cos']}")
ax.set_yscale("log")
ax.set_xlabel("highest high-pass thumbnail correlation with any other pool image")
ax.set_ylabel("images (log)")
ax.set_title("Near-duplicate threshold check — the tail to the right of the line is what gets clustered",
             fontweight="bold", fontsize=11)
ax.legend(); plt.tight_layout()
fig.savefig(f"{FIG_DIR}/02_near_duplicate_similarity.png", dpi=150, bbox_inches="tight"); plt.show()

# %%
def stratified_group_split(labels, groups, ratios, seed=42):
    """Greedy stratified assignment of whole groups to train/val/test.

    Groups are placed largest-first into whichever split is furthest below its per-class quota,
    so a near-duplicate cluster can never straddle a boundary while class balance stays close
    to the requested ratios.
    """
    n_cls = int(labels.max()) + 1
    tgt = np.array(ratios)[:, None] * np.bincount(labels, minlength=n_cls)[None, :]
    cur = np.zeros_like(tgt, dtype=float)
    assign, rs = {}, np.random.RandomState(seed)
    order = sorted(pd.Series(groups).groupby(groups).indices.items(),
                   key=lambda kv: (-len(kv[1]), int(kv[0])))
    out = np.full(len(labels), -1, int)
    for g, idx in order:
        cnt = np.bincount(labels[idx], minlength=n_cls).astype(float)
        deficit = ((tgt - cur) * cnt[None, :]).sum(1) / max(cnt.sum(), 1)
        s = int(np.argmax(deficit + rs.rand(3)*1e-6))
        cur[s] += cnt; out[idx] = s; assign[g] = s
    return np.where(out == 0)[0], np.where(out == 1)[0], np.where(out == 2)[0]

SPLIT_PATH = f"{CONFIG['save_dir']}/split_indices.json"
key2pos = {k: i for i, k in enumerate(pool_keys)}

_shared = sorted(glob.glob("/kaggle/input/**/split_indices.json", recursive=True))
_src = SPLIT_PATH if os.path.exists(SPLIT_PATH) else (_shared[0] if _shared else None)
if _src:
    d = json.load(open(_src))
    if d.get("split_mode") == CONFIG["split_mode"] and d.get("n_pool") == len(pool):
        tr_idx = [key2pos[k] for k in d["train"] if k in key2pos]
        vl_idx = [key2pos[k] for k in d["val"]   if k in key2pos]
        te_idx = [key2pos[k] for k in d["test"]  if k in key2pos]
        print("Loaded frozen split from", _src)
    else:
        _src = None
if not _src:
    if CONFIG["split_mode"] == "group":
        tr_idx, vl_idx, te_idx = stratified_group_split(
            pool_labels, pool["nd_cluster"].to_numpy(),
            [CONFIG["train_ratio"], CONFIG["val_ratio"], CONFIG["test_ratio"]], CONFIG["seed"])
        tr_idx, vl_idx, te_idx = tr_idx.tolist(), vl_idx.tolist(), te_idx.tolist()
    else:
        idx = np.arange(len(pool))
        vt = CONFIG["val_ratio"] + CONFIG["test_ratio"]
        tr_idx, tmp = train_test_split(idx, test_size=vt, stratify=pool_labels,
                                       random_state=CONFIG["seed"])
        vl_idx, te_idx = train_test_split(tmp, test_size=0.5, stratify=pool_labels[tmp],
                                          random_state=CONFIG["seed"])
        tr_idx, vl_idx, te_idx = tr_idx.tolist(), vl_idx.tolist(), te_idx.tolist()
    json.dump({"split_mode": CONFIG["split_mode"], "n_pool": len(pool),
               "train": [pool_keys[i] for i in tr_idx],
               "val":   [pool_keys[i] for i in vl_idx],
               "test":  [pool_keys[i] for i in te_idx]}, open(SPLIT_PATH, "w"))
    print("Generated new split ->", SPLIT_PATH)

indices_dict = {"train": tr_idx, "val": vl_idx, "test": te_idx}
val_true  = pool_labels[vl_idx]
test_true = pool_labels[te_idx]
print(f"Split: train {len(tr_idx)} | val {len(vl_idx)} | test {len(te_idx)}")

# ── leak assertions and near-duplicate audit ──────────────────────────────────
gtr = set(pool["group"].to_numpy()[tr_idx])
gvl = set(pool["group"].to_numpy()[vl_idx])
gte = set(pool["group"].to_numpy()[te_idx])
assert not (gtr & gte) and not (gtr & gvl) and not (gvl & gte), "exact-hash group leaks across splits"
print("PASS: no exact-hash group is shared between train / val / test.")

ctr = set(pool["nd_cluster"].to_numpy()[tr_idx])
nd_leak = int(np.isin(pool["nd_cluster"].to_numpy()[te_idx], list(ctr)).sum())
print(f"Near-duplicate audit: {nd_leak}/{len(te_idx)} test images "
      f"({100*nd_leak/len(te_idx):.1f}%) share a near-duplicate cluster with a training image."
      + ("  -> 0 by construction (split_mode='group')." if CONFIG["split_mode"] == "group"
         else "  Set CONFIG['split_mode']='group' for a leak-free split."))

dist = pd.DataFrame({k: [int((pool_labels[indices_dict[k]] == i).sum()) for i in range(C_NUM)]
                     for k in ["train", "val", "test"]}, index=SHORT)
dist.loc["TOTAL"] = dist.sum()
print("\nPer-class split counts:"); print(dist.to_string())
dist.to_csv(f"{TAB_DIR}/split_counts.csv")
