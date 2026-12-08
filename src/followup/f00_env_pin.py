# %% [markdown]
# **followup/f00_env_pin.py** - Environment pin as run in notebooks A-D (pip line kept as a comment; see requirements.txt).
#
# Extracted verbatim from notebook cell(s) A[1]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Environment pins - this MUST be the first code cell, before anything is imported =========
# timm 0.9.2 needs huggingface-hub 0.23.4. If any library has already imported a newer
# huggingface_hub (torch/albumentations can), installing the pin afterwards leaves a half-old,
# half-new package in memory and model creation fails hours later with
# "No module named 'huggingface_hub.utils._xet_progress_reporting'". So: install first.
# [notebook shell] !pip -q install "timm==0.9.2" "huggingface-hub==0.23.4"
