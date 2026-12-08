# %% [markdown]
# **common/s07_dedup.py** - Phase 1: exact-duplicate grouping (file MD5 + pixel MD5) and removal of groups with conflicting labels (paper Section 4.1, Table 1).
#
# Extracted verbatim from notebook cell(s) v3[15], v3[16], v3[17]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 1 — exact-duplicate grouping and **label-conflict removal**
#
# This is the change that matters most.
#
# A group of byte-identical images that appears under **two different disease folders** cannot have
# two correct labels. The previous pipeline collapsed such a group to its first-seen copy, which
# silently kept one image with an essentially arbitrary label — and roughly 15% of those survivors
# landed in the test set, where they are unanswerable by construction and cap the ceiling.
#
# Here:
#
# * groups are formed by **union of file-byte MD5 and cropped-pixel MD5** (pixel hashing additionally
#   catches re-encoded and re-cropped copies that file hashing misses),
# * a group whose members carry **more than one label** is dropped **in full** — we do not adjudicate,
# * a group with a single label is collapsed to **one** representative.
#
# The conflict structure is printed in the same form as Table I of the reference paper so the two are
# directly comparable.

# %%
class DSU:
    def __init__(self, n): self.p = list(range(n))
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[rb] = ra

def build_hash_groups(df, mode="union"):
    dsu = DSU(len(df))
    cols = {"pixel": ["md5_pix"], "file": ["md5_file"], "union": ["md5_pix", "md5_file"]}[mode]
    for col in cols:
        for _, idx in df.groupby(col).indices.items():
            for j in idx[1:]:
                dsu.union(int(idx[0]), int(j))
    return np.array([dsu.find(i) for i in range(len(df))])

manifest = manifest.reset_index(drop=True)
manifest["group"] = build_hash_groups(manifest, CONFIG["hash_mode"])

gsz  = manifest.groupby("group")["label"].size()
gnlb = manifest.groupby("group")["label"].nunique()
multi_groups    = set(gsz[gsz > 1].index)
conflict_groups = set(gnlb[gnlb > 1].index)
benign_groups   = multi_groups - conflict_groups

print(f"Images                              : {len(manifest)}")
print(f"Distinct exact-duplicate groups     : {manifest['group'].nunique()}")
print(f"Groups with >1 image                : {len(multi_groups)}")
print(f"  ... carrying CONFLICTING labels   : {len(conflict_groups)}"
      f"  ({int(manifest['group'].isin(conflict_groups).sum())} images)")
print(f"  ... benign within-class duplicates: {len(benign_groups)}")

# ── paper-style conflict structure table ──────────────────────────────────────
pair_counter, loss_counter = Counter(), Counter()
for g in conflict_groups:
    sub = manifest[manifest["group"] == g]
    labs = sorted(set(sub["label"]))
    for a in range(len(labs)):
        for b in range(a+1, len(labs)):
            pair_counter[(SHORT[labs[a]], SHORT[labs[b]])] += 1
    for l in sub["label"]:
        loss_counter[SHORT[l]] += 1

raw_per_class = Counter(SHORT[l] for l in manifest["label"])
conf_tbl = pd.DataFrame(
    [dict(conflicting_pair=f"{a} – {b}", groups=n) for (a, b), n in pair_counter.most_common(10)])
loss_tbl = pd.DataFrame(
    [dict(**{"class": c}, lost=n, total=raw_per_class[c], pct=round(100*n/raw_per_class[c], 1))
     for c, n in loss_counter.most_common()])
print("\nCross-class hash conflicts, most frequent pairs:"); print(conf_tbl.to_string(index=False))
print("\nImages lost per class:"); print(loss_tbl.to_string(index=False))
conf_tbl.to_csv(f"{TAB_DIR}/conflict_pairs.csv", index=False)
loss_tbl.to_csv(f"{TAB_DIR}/conflict_class_losses.csv", index=False)

# %%
if CONFIG["apply_dedup"]:
    if CONFIG["drop_conflict_groups"]:
        keep_mask = ~manifest["group"].isin(conflict_groups)
    else:
        print("WARNING: drop_conflict_groups=False reproduces the v1 behaviour and keeps one "
              "arbitrarily-labelled copy of every contradictory pair. Not recommended.")
        keep_mask = np.ones(len(manifest), bool)
    pool = manifest[keep_mask].copy()
    # collapse each surviving group to a single representative
    pool = pool.sort_values("key").drop_duplicates(subset="group", keep="first")
else:
    pool = manifest.copy()

pool_src_pos = pool.index.to_numpy()      # positions into manifest / THUMBS, before reindexing
pool = pool.reset_index(drop=True)
before = Counter(SHORT[l] for l in manifest["label"])
after  = Counter(SHORT[l] for l in pool["label"])
print("\nPer-class pool after conflict removal + collapse:")
for s in SHORT:
    print(f"  {s:10s}: {before[s]:5d} -> {after[s]:5d}")
print(f"\nUsable pool: {len(pool)} images "
      f"({len(manifest)-len(pool)} removed, {100*(len(manifest)-len(pool))/len(manifest):.1f}%)")

json.dump({"n_raw": int(len(manifest)), "n_pool": int(len(pool)),
           "n_conflict_groups": int(len(conflict_groups)),
           "n_conflict_images": int(manifest["group"].isin(conflict_groups).sum()),
           "hash_mode": CONFIG["hash_mode"]},
          open(f"{CONFIG['save_dir']}/dedup_summary.json", "w"), indent=2)

pool_paths_g = pool["gpath"].tolist()
pool_paths_d = pool["dpath"].tolist()
pool_paths_c = pool["cpath"].tolist()   # anatomy composite
pool_feats_raw = pool[ANAT_FEATS].to_numpy(float)   # raw cup-to-disc measurements
pool_labels  = pool["label"].to_numpy()
pool_keys    = pool["key"].tolist()
