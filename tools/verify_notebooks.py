#!/usr/bin/env python3
"""Provenance check: the code in src/ is the code of the notebooks, cell for cell.

For each pipeline, the code blocks of its step files (src/pipelines.json) are concatenated in
order and compared with the code cells of the corresponding notebook in notebooks/. The only
transformation is that notebook shell lines (`!pip ...`) are stored as comments in src/; they are
restored before the comparison. Exit status 0 means every pipeline matches exactly.

    python tools/verify_notebooks.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import PIPELINES, NAMES, SRC, code_cells  # noqa: E402

SHELL = "# [notebook shell] "


def restore(code):
    return "\n".join(l[len(SHELL):] if l.startswith(SHELL) else l for l in code.split("\n"))


def main():
    ok_all = True
    for key, steps in PIPELINES.items():
        nb = json.loads((ROOT / "notebooks" / f"{NAMES[key]}.ipynb").read_text(encoding="utf-8"))
        want = ["".join(c["source"]).rstrip("\n") for c in nb["cells"] if c["cell_type"] == "code"]
        got = [restore(c) for s in steps for c in code_cells(SRC / s)]
        same = len(want) == len(got) and all(a == b for a, b in zip(want, got))
        ok_all &= same
        print(f"{key:3s} {NAMES[key]}.ipynb: {len(want)} notebook code cells, {len(got)} from src/ -> "
              + ("IDENTICAL" if same else "DIFFERENT"))
        if not same:
            for i, (a, b) in enumerate(zip(want, got)):
                if a != b:
                    print(f"    first difference at code cell {i}")
                    break
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
