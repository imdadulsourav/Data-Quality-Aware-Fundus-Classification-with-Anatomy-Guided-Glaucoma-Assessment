# %% [markdown]
# **ablation_A/a99_pack_state.py** - Pack the state for the next notebook.
#
# Extracted verbatim from notebook cell(s) A[62]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Pack the state for the next notebook ==============================================
# One tar of fundus_v3 + cache_v3 (every checkpoint, logit file and cache, now including this
# notebook's additions). Attach it to the next notebook as an input and its restore cell finds it.
# CLEAN_AFTER_PACK removes the unpacked folders afterwards, so the saved output holds one copy.
PACK_STATE, CLEAN_AFTER_PACK = True, True
if PACK_STATE:
    pack_state("v3_state.tar", clean=CLEAN_AFTER_PACK)
