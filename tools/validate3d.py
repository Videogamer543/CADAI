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
    errs, errs1 = [], []
    print("%-36s %10s %10s %8s %11s" % ("reading", "CADAI MPa", "textbook",
                                        "error", "first mesh"))
    for case in textbook.CASES:
        # Twice: first mesh only, then with the mesh check (what the
        # Textbook tab publishes). Both are explicit, so the result does
        # not depend on whether this machine was fast enough for "auto".
        first, _r = textbook.solve(case, refine=False)
        summary, _res = textbook.solve(case, refine=True)
        summary["rows_first_mesh"] = first["rows"]
        summary["first_mesh_elems"] = first["n_elems"]
        summary["first_mesh_elapsed_s"] = first["elapsed_s"]
        out["cases"][case["key"]] = summary
        chk = (f", mesh check {first['n_elems']:,} -> "
               f"{summary['n_elems']:,} tets, peak "
               f"{summary['refine_change_pct']:+.2f}%"
               if summary.get("refine_pass") else ", mesh check skipped")
        print(f"-- {case['title']}  ({first['elapsed_s']} s + "
              f"{round(summary['elapsed_s'] - first['elapsed_s'], 2)} s"
              f"{chk}, {summary['solver']})")
        if summary.get("support_note"):
            print("   " + summary["support_note"])
        for r, r1 in zip(summary["rows"], first["rows"]):
            errs.append(abs(r["error_pct"]))
            errs1.append(abs(r1["error_pct"]))
            print("   %-33s %10.3f %10.3f %+7.2f%% %+10.2f%%" % (
                r["name"], r["cadai_mpa"], r["textbook_mpa"], r["error_pct"],
                r1["error_pct"]))
    out["mean_abs_error_pct"] = round(float(np.mean(errs)), 2)
    out["worst_abs_error_pct"] = round(float(np.max(errs)), 2)
    out["first_mesh_mean_abs_error_pct"] = round(float(np.mean(errs1)), 2)
    out["first_mesh_worst_abs_error_pct"] = round(float(np.max(errs1)), 2)
    with open(textbook.RESULTS_PATH, "w", encoding="utf8") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwith the mesh check: mean |error| "
          f"{out['mean_abs_error_pct']:.2f}%, worst "
          f"{out['worst_abs_error_pct']:.2f}%")
    print(f"first mesh only:     mean |error| "
          f"{out['first_mesh_mean_abs_error_pct']:.2f}%, worst "
          f"{out['first_mesh_worst_abs_error_pct']:.2f}%")
    env = out["environment"]
    print(f"environment: {env['os']}, Python {env['python']}, " + ", ".join(
        f"{k} {v}" for k, v in env["packages"].items() if v))
    print(f"wrote {os.path.relpath(textbook.RESULTS_PATH, ROOT)}")


if __name__ == "__main__":
    main()
