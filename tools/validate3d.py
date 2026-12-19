"""Does the SOLID (3D) path agree with the textbook? STEP in, stress out.

ADDED 2026-11-28; CHANGED 2026-11-29 to cover all four textbook cases and to
take them from app/textbook.py, the same definitions the app's examples and
"Textbook answers" tab use. It solves each one through analysis3d.run with the
supports and loads written exactly as the 3D viewer sends them, compares the
readings with the closed-form answers, prints a table, and writes
data/samples/textbook_results.json for the Textbook tab.

  Plate with a hole   Kirsch / Heywood Kt at the rim of the hole
  Cantilever          sigma = M c / I at three stations
  Curved beam         Winkler-Bach, inner and outer fibre, 90 deg round
  Thick pipe          Lame, bore and outside wall (no support: three pins)

    python tools/make_textbook_parts.py     # once, writes the STEP files
    python tools/validate3d.py
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import textbook                                      # noqa: E402


# ADDED 2026-12-19: record where the results were made. The same code and STEP
# files gave a slightly different tet mesh in another environment (mean 0.58%
# vs 0.59%); gmsh 4.13-5.0 all mesh identically, so the cause is elsewhere in
# the environment. Two result files can only be compared if each says what
# produced it. Version lookups never stop the validation.
_PACKAGES = ("gmsh", "numpy", "scipy", "scikit-fem", "pyamg", "pypardiso")


def environment():
    from importlib import metadata
    env = {"os": platform.platform(), "machine": platform.machine(),
           "python": platform.python_version(), "packages": {}}
    for name in _PACKAGES:
        try:
            env["packages"][name] = metadata.version(name)
        except Exception:
            env["packages"][name] = None          # not installed
    return env


def main():
    missing = [c["file"] for c in textbook.CASES
               if not os.path.exists(os.path.join(textbook.SAMPLES_DIR,
                                                  c["file"]))]
    if missing:
        sys.exit("missing " + ", ".join(missing)
                 + " -- run python tools/make_textbook_parts.py first")

    out = {"generated": _dt.date.today().isoformat(),
           "environment": environment(), "cases": {}}
    errs = []
    print("%-36s %10s %10s %8s" % ("reading", "CADAI MPa", "textbook",
                                   "error"))
    for case in textbook.CASES:
        summary, _res = textbook.solve(case)
        out["cases"][case["key"]] = summary
        print(f"-- {case['title']}  ({summary['elapsed_s']} s, "
              f"{summary['n_elems']:,} tets, {summary['solver']})")
        if summary.get("support_note"):
            print("   " + summary["support_note"])
        for r in summary["rows"]:
            errs.append(abs(r["error_pct"]))
            print("   %-33s %10.3f %10.3f %+7.2f%%" % (
                r["name"], r["cadai_mpa"], r["textbook_mpa"], r["error_pct"]))
    out["mean_abs_error_pct"] = round(float(np.mean(errs)), 2)
    out["worst_abs_error_pct"] = round(float(np.max(errs)), 2)
    with open(textbook.RESULTS_PATH, "w", encoding="utf8") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nmean |error| {out['mean_abs_error_pct']:.2f}%, "
          f"worst {out['worst_abs_error_pct']:.2f}%")
    env = out["environment"]
    print(f"environment: {env['os']}, Python {env['python']}, " + ", ".join(
        f"{k} {v}" for k, v in env["packages"].items() if v))
    print(f"wrote {os.path.relpath(textbook.RESULTS_PATH, ROOT)}")


if __name__ == "__main__":
    main()
