# %% [markdown]
# **v3/env_v3.py** - Environment pin as run in the v3 notebook (pip line kept as a comment; see requirements.txt).
#
# Extracted verbatim from notebook cell(s) v3[4], v3[5]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Environment
#
# `timm` supplies every backbone from public ImageNet weights — no token, no gated repo.
# Everything else (hashing, pHash, disc localisation) is stdlib + numpy + OpenCV.

# %%
# [notebook shell] !pip -q install "timm==0.9.2" "huggingface-hub==0.23.4"
import timm
print("timm", timm.__version__, "ready.")
print("If a later cell raises an import error, Run -> Restart & Run All ONCE.")
