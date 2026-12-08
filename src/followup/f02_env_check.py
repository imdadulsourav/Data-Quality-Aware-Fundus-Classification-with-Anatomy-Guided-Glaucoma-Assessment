# %% [markdown]
# **followup/f02_env_check.py** - Check that the pinned timm / huggingface-hub versions are the ones loaded.
#
# Extracted verbatim from notebook cell(s) A[7], A[8]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %% [markdown]
# ## Environment
#
# `timm` supplies every backbone from public ImageNet weights — no token, no gated repo.
# Everything else (hashing, pHash, disc localisation) is stdlib + numpy + OpenCV.

# %%
import importlib.metadata as _md
import huggingface_hub as _hub
import timm
_disk = _md.version("huggingface-hub")
if _disk != "0.23.4" or _hub.__version__ != _disk:
    raise RuntimeError(
        f"huggingface-hub mismatch: installed on disk {_disk}, loaded in memory {_hub.__version__}, "
        "required 0.23.4. Do Run -> Restart session (or Factory reset), then run the notebook once "
        "from the top; the install in the first code cell must run before anything is imported.")
print("timm", timm.__version__, "| huggingface-hub", _hub.__version__, "- environment OK.")
