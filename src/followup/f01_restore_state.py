# %% [markdown]
# **followup/f01_restore_state.py** - Restore the finished v3 run (checkpoints, logits, bundle, cache) so nothing is retrained.
#
# Extracted verbatim from notebook cell(s) A[6]. Run through `run.py`; do not import directly (the cells share one namespace, as in the notebook).

# %%
# == Restore a finished v3 run, so nothing that already exists is retrained ==============
# The follow-up phases need the v3 state: the segmenter, every per-seed checkpoint and logit
# file, the frozen bundle and the image cache. Three ways to supply it (first match wins):
#   1. this session already holds it (/kaggle/working/fundus_v3/inference_bundle/bundle.json);
#   2. a tar archive of it, e.g. the `v3_state.tar` the last cell of these notebooks writes,
#      attached as a Kaggle input (or sitting in /kaggle/working);
#   3. the unpacked output of a committed v3 run attached as an input (folders `fundus_v3`
#      and, ideally, `cache_v3`).
# Set FUNDUS_V3_STATE to a path to skip the search. Without any of these the notebook still
# runs, but retrains everything v3 trained (about 6 h on a T4) before the new phases start.
import tarfile

def _have_local_state():
    return (os.path.exists(f"{CONFIG['save_dir']}/inference_bundle/bundle.json")
            and os.path.isdir(f"{CONFIG['save_dir']}/seeds"))

def _find_state_sources():
    explicit = os.environ.get("FUNDUS_V3_STATE", "")
    tars, dirs = [], []
    roots = ([Path(explicit)] if explicit else []) + [Path("/kaggle/working"), Path("/kaggle/input")]
    for r in roots:
        if not r.exists():
            continue
        if r.is_file() and r.suffix == ".tar":
            tars.append(r); continue
        depth_limit = 0 if str(r) == "/kaggle/working" else 6
        queue = [(r, 0)]
        while queue:
            cur, d = queue.pop(0)
            try:
                kids = list(cur.iterdir())
            except Exception:
                continue
            for k in kids:
                if k.is_file() and k.suffix == ".tar" and "state" in k.name.lower():
                    tars.append(k)
                elif k.is_dir():
                    if k.name == "fundus_v3" and (k / "inference_bundle" / "bundle.json").exists():
                        dirs.append(k)
                    elif d < depth_limit and str(k) != CONFIG["save_dir"] and str(k) != CONFIG["cache_dir"]:
                        queue.append((k, d + 1))
    return tars, dirs

def restore_v3_state():
    if _have_local_state():
        print("v3 state already present in this session - nothing to restore.")
        return "local"
    tars, dirs = _find_state_sources()
    work = Path(CONFIG["save_dir"]).parent
    if tars:
        t = tars[0]; t0 = time.time()
        print(f"Restoring v3 state from archive {t} -> {work} ...")
        with tarfile.open(t) as tf:
            tf.extractall(work)
        print(f"  extracted in {time.time()-t0:.0f}s")
        return str(t)
    if dirs:
        # several candidates (e.g. the v3 output AND a notebook-A output): take the one holding the
        # most trained checkpoints, so variants already trained by an earlier run are not retrained
        score = {d: len(list((d / "seeds").glob("seed_*/*_best.pt"))) for d in dirs}
        for d in dirs:
            print(f"  candidate state {d}: {score[d]} per-seed checkpoints")
        src = max(dirs, key=lambda d: score[d]); t0 = time.time()
        print(f"Restoring v3 state from {src} -> {CONFIG['save_dir']} ...")
        shutil.copytree(src, CONFIG["save_dir"], dirs_exist_ok=True)
        csrc = src.parent / "cache_v3"
        if csrc.is_dir():
            print(f"  copying the image cache {csrc} -> {CONFIG['cache_dir']} ...")
            shutil.copytree(csrc, CONFIG["cache_dir"], dirs_exist_ok=True)
        else:
            print("  no cache_v3 next to it: the image cache will be rebuilt (about 15-30 min); "
                  "training is still skipped.")
        print(f"  restored in {time.time()-t0:.0f}s")
        return str(src)
    print("!! No v3 state found. Everything v3 trained will be retrained first (about 6 h).\n"
          "   To avoid that, attach the output of your committed v3 run (or v3_state.tar).")
    return None

V3_STATE_SOURCE = restore_v3_state()
_n_ck = len(glob.glob(f"{CONFIG['save_dir']}/seeds/seed_*/*_best.pt"))
print(f"Per-seed checkpoints available: {_n_ck}")
