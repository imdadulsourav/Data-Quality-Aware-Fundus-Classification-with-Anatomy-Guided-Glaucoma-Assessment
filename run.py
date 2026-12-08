#!/usr/bin/env python3
"""Run one of the paper's pipelines outside a notebook.

Each pipeline is an ordered list of step files under src/ (see src/pipelines.json). The code
blocks of those files are the notebook cells, copied verbatim, and they are executed in order in
ONE shared namespace - exactly as Jupyter executes the original notebook. Nothing is re-implemented,
so a run of `python run.py v3` executes the same code as notebooks/01_v3_main_pipeline.ipynb.

    python run.py --list                      # pipelines and their steps
    python run.py v3                          # main pipeline (Phases 0-14)
    python run.py A                           # mechanism ablation   (needs the v3 state)
    python run.py B                           # pre-registered confirmatory test (needs the v3 state)
    python run.py C                           # headline / de-duplicated re-analysis (needs the v3 state)
    python run.py D                           # RETFound baseline   (needs the v3 state + HF_TOKEN)
    python run.py v3 --until common/s12_calibration_fusion.py
    FUNDUS_SMOKE=1 python run.py v3           # tiny dry run to check every path resolves

Paths are set with environment variables (FUNDUS_DATA_DIR, FUNDUS_SEG_ROOT, FUNDUS_RFMID_ROOT,
FUNDUS_JSIEC_ROOT, FUNDUS_REFUGE_ROOT, FUNDUS_SAVE_DIR, FUNDUS_CACHE_DIR, FUNDUS_OUT_DIR, FUNDUS_V3_STATE);
see README.md.
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
PIPELINES = json.loads((SRC / "pipelines.json").read_text())
NAMES = {"v3": "01_v3_main_pipeline", "A": "02_A_mechanism_ablation", "B": "03_B_confirmatory_preregistered",
         "C": "04_C_headline_reanalysis", "D": "05_D_retfound_baseline"}


def blocks(path):
    """Split a percent-format step file into ('code'|'markdown', text) blocks."""
    out, kind, buf = [], None, []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if line == "# %%" or line.startswith("# %% "):
            if kind is not None:
                out.append((kind, "\n".join(buf)))
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    if kind is not None:
        out.append((kind, "\n".join(buf)))
    return [(k, t.rstrip("\n")) for k, t in out]


def code_cells(path):
    return [t for k, t in blocks(path) if k == "code"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pipeline", nargs="?", choices=sorted(PIPELINES))
    ap.add_argument("--list", action="store_true", help="print the pipelines and their steps")
    ap.add_argument("--from", dest="start", help="first step file to run (earlier steps are skipped)")
    ap.add_argument("--until", help="last step file to run")
    ap.add_argument("--dry-run", action="store_true", help="show what would run")
    a = ap.parse_args()
    if a.list or not a.pipeline:
        for k, steps in PIPELINES.items():
            print(f"{k}  ({NAMES[k]}.ipynb)")
            for s in steps:
                print(f"    {s}  [{len(code_cells(SRC / s))} cell(s)]")
        return
    steps = PIPELINES[a.pipeline]
    if a.start:
        steps = steps[steps.index(a.start):]
    if a.until:
        steps = steps[:steps.index(a.until) + 1]
    os.environ.setdefault("MPLBACKEND", "Agg")
    ns = {"__name__": "__main__"}
    for s in steps:
        for j, code in enumerate(code_cells(SRC / s), 1):
            tag = f"{s} [cell {j}]"
            print(f"\n>>> {tag}", flush=True)
            if a.dry_run:
                continue
            t0 = time.time()
            exec(compile(code, str(SRC / s), "exec"), ns)
            print(f"<<< {tag} done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
