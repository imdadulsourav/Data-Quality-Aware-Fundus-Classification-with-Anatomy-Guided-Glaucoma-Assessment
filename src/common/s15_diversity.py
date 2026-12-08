# %% [markdown]
# **common/s15_diversity.py** - Phase 7: ensemble diversity, oracle accuracy, leave-one-out (diagnostic).
#
# Extracted verbatim from notebook cell(s) v3[41], v3[42]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Phase 7 — ensemble diversity: can another expert still help?
#
# An ensemble can only repair an error that at least one member gets right. Three diagnostics:
#
# * **Shared-mistake rate** — among test images at least one expert gets wrong, the fraction *all*
#   experts get wrong. This is the part averaging can never fix.
# * **Oracle accuracy** — the ceiling a perfect combiner would reach on these exact experts. The gap
#   between the oracle and the realised ensemble is the headroom left in fusion; the gap between the
#   oracle and 1.0 is the headroom that needs a *new* expert.
# * **Leave-one-out** (diagnostic only; the actual retirement decision was made on validation in
#   Phase 3c) — retire each expert from the equal soft vote and see what the ensemble loses.
#   An expert whose removal costs nothing is not paying for its inference time, whatever its solo score.

# %%
expert_pred = {t: test_probs[t].argmax(1) for t in MODEL_TAGS}
correct = {t: (expert_pred[t] == test_true) for t in MODEL_TAGS}
Cmat = np.stack([correct[t] for t in MODEL_TAGS])           # [M, N] bool

any_wrong    = ~Cmat.all(0)
all_wrong    = ~Cmat.any(0)
shared_rate  = all_wrong.sum() / max(any_wrong.sum(), 1)
oracle_acc   = Cmat.any(0).mean()
ens_equal_acc = accuracy_score(test_true, COMBINERS["Equal soft vote"]["test_pred"])
# leave-one-out below is over ALL trained experts (diagnostic; retirement was decided on
# validation in Phase 3c), so its reference is the equal vote of all trained experts
ens_all_acc = accuracy_score(test_true, np.mean([test_probs[u] for u in MODEL_TAGS], 0).argmax(1))

print(f"Images at least one expert gets wrong : {int(any_wrong.sum())} / {len(test_true)}")
print(f"Images ALL experts get wrong          : {int(all_wrong.sum())}")
print(f"Shared-mistake rate                   : {shared_rate:.3f}"
      "   (lower = more recoverable error, i.e. more diversity)")
print(f"Oracle accuracy (any expert correct)  : {oracle_acc:.4f}")
print(f"Realised equal-vote accuracy          : {ens_equal_acc:.4f}")
print(f"  -> fusion headroom {oracle_acc-ens_equal_acc:+.4f}; "
      f"headroom needing a NEW expert {1-oracle_acc:+.4f}")

_ME = len(MODEL_TAGS)
D = np.zeros((_ME, _ME))
for i in range(_ME):
    for j in range(_ME):
        D[i, j] = (expert_pred[MODEL_TAGS[i]] != expert_pred[MODEL_TAGS[j]]).mean()
dis_tbl = pd.DataFrame(D, index=MODEL_TAGS, columns=MODEL_TAGS).round(3)
print("\nPairwise disagreement rate (fraction of test images where the two experts differ):")
print(dis_tbl.to_string())
dis_tbl.to_csv(f"{TAB_DIR}/pairwise_disagreement.csv")

loo = []
for t in MODEL_TAGS:
    rest = [u for u in MODEL_TAGS if u != t]
    if not rest: continue
    p = np.mean([test_probs[u] for u in rest], axis=0)
    loo.append(dict(retired=t,
                    solo_test_acc=round(accuracy_score(test_true, expert_pred[t]), 4),
                    ens_without=round(accuracy_score(test_true, p.argmax(1)), 4),
                    delta=round(accuracy_score(test_true, p.argmax(1)) - ens_all_acc, 4)))
loo_tbl = pd.DataFrame(loo).set_index("retired")
print("\nLeave-one-out (equal soft vote; 'delta' is what the ensemble loses/gains without that expert):")
print(loo_tbl.to_string())
loo_tbl.to_csv(f"{TAB_DIR}/leave_one_out.csv")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
sns.heatmap(D, annot=True, fmt=".3f", cmap="magma_r", xticklabels=MODEL_TAGS,
            yticklabels=MODEL_TAGS, ax=ax[0], cbar=False)
ax[0].set_title("Pairwise disagreement", fontweight="bold"); ax[0].tick_params(axis="x", rotation=25)
bars = ax[1].bar(loo_tbl.index, loo_tbl["delta"],
                 color=["tab:red" if d < 0 else "tab:green" for d in loo_tbl["delta"]])
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set_title("Accuracy change when an expert is retired", fontweight="bold")
ax[1].set_ylabel("delta accuracy"); ax[1].tick_params(axis="x", rotation=25)
plt.tight_layout(); fig.savefig(f"{FIG_DIR}/30_diversity.png", dpi=150, bbox_inches="tight"); plt.show()
