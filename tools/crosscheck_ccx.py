"""Does CalculiX -- the solver FreeCAD's FEM workbench uses -- agree with CADAI?

ADDED 2026-12-31. Runs app/crosscheck.py -- the code behind the "Compare with
CalculiX" button -- on the four textbook cases, and shows both solvers against
the closed-form answers. Only that last table is error against a known answer.

    apt-get install calculix-ccx
    python tools/crosscheck_ccx.py                  # all four, in parallel
    python tools/crosscheck_ccx.py kirsch           # one case
    python tools/crosscheck_ccx.py --break-setup    # prove bad transfers
                                                    # are caught
    add --keep DIR to save the CalculiX input files
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # one core, like Cloud Run

import numpy as np                                            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import analysis3d, crosscheck, materials, textbook   # noqa: E402

def solve_and_capture(case):
    """Solve through the call the Analyze button makes, keeping the system."""
    with open(os.path.join(textbook.SAMPLES_DIR, case["file"]), "rb") as fh:
        data = fh.read()
    system, t0 = {}, time.time()
    res = analysis3d.run(data, filename=case["file"],
                         material=materials.DEFAULT, load=case["load_N"],
                         picks=textbook.post_picks(case), refine=True,
                         system=system)
    if not system:
        raise RuntimeError("the solved system was not captured")
    return res, system, time.time() - t0


# ------------------------------------------------------------------ driver --

def broken(model):
    """Copies of the setup, each with one deliberate transfer mistake."""
    loaded = np.where(np.abs(model["force"]).max(axis=1) > 0)[0]
    free = np.where(~model["held"].any(axis=1)
                    & (np.abs(model["force"]).max(axis=1) == 0))[0]
    a = dict(model, force=model["force"].copy())
    # same total force, wrong nodes
    a["force"][free[:len(loaded)]] = model["force"][loaded][:len(free)]
    a["force"][loaded] = 0
    b = dict(model, held=model["held"].copy())
    b["held"][np.where(b["held"].any(axis=1))[0][0]] = False
    c = dict(model, elems=model["elems"].copy())
    c["elems"][:, [8, 9]] = c["elems"][:, [9, 8]]
    d = dict(model, force=model["force"] * 1.01)
    return [("load on the wrong nodes, same total", a),
            ("one held node released", b),
            ("two mid-edge nodes swapped", c),
            ("load 1% too big", d)]


def one_case(key, keep=None, break_setup=False):
    case = textbook.BY_KEY[key]
    res, system, secs = solve_and_capture(case)
    print(f"== {case['title']}: {res['n_elems']:,} tets, "
          f"{res['n_dofs']:,} unknowns")
    good = True
    if break_setup:
        for name, bad in broken(system):
            try:
                fails = [c["name"] for c in crosscheck.setup_checks(
                    system, crosscheck.solve(bad)) if not c["ok"]]
            except crosscheck.CrosscheckError as ex:
                fails = [str(ex)]
            good &= bool(fails)
            print(f"   {'caught' if fails else 'MISSED'}: {name}"
                  + (f"  <- {fails[0]}" if fails else ""))
        return good
    out = crosscheck.run(system, res)
    if keep:
        os.makedirs(keep, exist_ok=True)
        with open(os.path.join(keep, f"{key}.inp"), "wb") as fh:
            fh.write(out["inp"])
    print(f"   time: CADAI {secs:.1f} s in total, CalculiX "
          f"{out['seconds']:.1f} s more")
    for c in out["checks"]:
        print(f"   setup {'ok ' if c['ok'] else 'BAD'}  {c['name']:<30} "
              f"off by {c['off']:.1e}")
    if not out["ok"]:
        print("   setup mismatch: no percentages shown")
        return False
    print(f"   {'':<52}{'CADAI':>10}{'CalculiX':>10}{'% error':>9}")
    for r in out["rows"]:
        print(f"   {r['name'] + ', ' + r['unit']:<52}{r['cadai']:>10.5g}"
              f"{r['calculix']:>10.5g}{r['error_pct']:>+8.3f}%")
    print(f"   worst difference anywhere: displacement "
          f"{out['worst_disp_pct']:.4f}% of max, stress inside elements "
          f"{out['worst_inside_pct']:.4f}% of peak,\n   surface stress "
          f"{out['worst_surface_pct']:.2f}% of peak")
    # CalculiX's surface stress through the very same textbook reading.
    vm = out["surface_vm_mpa"]
    read_x = case["read"]({"verts": res["verts"], "vpct": vm / vm.max(),
                           "peak_vm": vm.max() * 1e6})
    print(f"   {'against the textbook, MPa':<34}{'exact':>10}{'CADAI':>10}"
          f"{'err':>8}{'CalculiX':>10}{'err':>8}")
    for (n, ref), a, x in zip(case["readings"], case["read"](res), read_x):
        print(f"   {n:<34}{ref:>10.3f}{a:>10.3f}"
              f"{crosscheck.pct(a, ref):>+7.2f}%{x:>10.3f}"
              f"{crosscheck.pct(x, ref):>+7.2f}%")
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*", help=", ".join(textbook.BY_KEY))
    ap.add_argument("--keep")
    ap.add_argument("--break-setup", action="store_true")
    a = ap.parse_args()
    unknown = [k for k in a.cases if k not in textbook.BY_KEY]
    if unknown:
        ap.error("unknown case: " + ", ".join(unknown))
    if not crosscheck.available():
        sys.exit("CalculiX (ccx) is not installed: "
                 "apt-get install calculix-ccx")
    keys = a.cases or list(textbook.BY_KEY)
    if len(keys) == 1:
        sys.exit(0 if one_case(keys[0], a.keep, a.break_setup) else 1)
    extra = (["--keep", os.path.abspath(a.keep)] if a.keep else []) \
        + (["--break-setup"] if a.break_setup else [])
    # One process per case, never more at once than there are cores.
    code, width = 0, max(1, min(len(keys), os.cpu_count() or 1))
    for i in range(0, len(keys), width):
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), k]
                               + extra, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
              for k in keys[i:i + width]]
        for p in ps:
            print(p.communicate()[0], flush=True)
            code |= p.returncode
    sys.exit(1 if code else 0)


if __name__ == "__main__":
    main()
