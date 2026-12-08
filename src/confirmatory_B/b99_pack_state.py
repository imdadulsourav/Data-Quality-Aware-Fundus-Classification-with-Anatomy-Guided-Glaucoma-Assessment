# %% [markdown]
# **confirmatory_B/b99_pack_state.py** - Pack-state cell (disabled: B is the last notebook of its chain).
#
# Extracted verbatim from notebook cell(s) B[65]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Pack the state for the next notebook ==============================================
# One tar of fundus_v3 + cache_v3 (every checkpoint, logit file and cache, now including this
# notebook's additions). Attach it to the next notebook as an input and its restore cell finds it.
# CLEAN_AFTER_PACK removes the unpacked folders afterwards, so the saved output holds one copy.
PACK_STATE, CLEAN_AFTER_PACK = False, False   # B is the last notebook in the chain
if PACK_STATE:
    pack_state("v3_state.tar", clean=CLEAN_AFTER_PACK)
