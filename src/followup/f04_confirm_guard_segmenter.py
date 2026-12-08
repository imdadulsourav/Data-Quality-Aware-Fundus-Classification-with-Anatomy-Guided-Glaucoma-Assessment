# %% [markdown]
# **followup/f04_confirm_guard_segmenter.py** - Guard: the segmenter in use was trained on none of the confirmatory corpora.
#
# Extracted verbatim from notebook cell(s) B[16]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Confirmatory guard 2: the segmenter in use was trained on none of the confirmatory corpora ==
_sr = str(SEG_META.get("root", "")).lower()
if any(k in _sr for k in _CONF_KEYS):
    raise RuntimeError(f"The segmenter was trained on {SEG_META.get('root')}, a confirmatory corpus. "
                       "Restore the v3 segmenter (it was trained on Drishti-GS) and re-run.")
print("Segmenter corpus:", SEG_META.get("root"), "- not a confirmatory corpus. OK.")
