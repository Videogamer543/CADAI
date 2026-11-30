"""Write the four textbook parts as STEP files into data/samples/.

ADDED 2026-11-29. The geometry lives in app/textbook.py (one definition per
case, shared with the app and the validation). This only turns it into files,
once, so the app never has to build geometry while someone waits.

    python tools/make_textbook_parts.py

Run it again only if a case's geometry in app/textbook.py changes, then run
tools/validate3d.py to refresh the answers the Textbook tab shows.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import textbook                                      # noqa: E402


def main():
    import gmsh
    os.makedirs(textbook.SAMPLES_DIR, exist_ok=True)
    for case in textbook.CASES:
        path = os.path.join(textbook.SAMPLES_DIR, case["file"])
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add(case["key"])
            case["build"](gmsh.model.occ)
            gmsh.model.occ.synchronize()
            gmsh.write(path)
        finally:
            gmsh.finalize()
        print(f"wrote {os.path.relpath(path, ROOT)}  ({os.path.getsize(path):,} bytes)")


if __name__ == "__main__":
    main()
