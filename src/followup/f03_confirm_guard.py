# %% [markdown]
# **followup/f03_confirm_guard.py** - Guard: the confirmatory corpora never reach the segmenter; refuse to run without the v3 state.
#
# Extracted verbatim from notebook cell(s) B[7]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Confirmatory guard: the confirmatory corpora must never reach the segmenter ===========
_CONF_KEYS = ("refuge", "g1020", "origa", "papila", "acrima")
CONFIG["seg_roots"] = [r for r in CONFIG["seg_roots"] if not any(k in r.lower() for k in _CONF_KEYS)]
if V3_STATE_SOURCE is None:
    raise RuntimeError("No v3 state was restored. The confirmatory test must evaluate the v3 models "
                       "you already reported, not freshly retrained ones: attach the output of the "
                       "committed v3 run (or v3_state.tar from notebook A) and re-run.")
print("Segmenter search roots (confirmatory corpora removed):", CONFIG["seg_roots"])
