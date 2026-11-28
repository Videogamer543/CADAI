"""Does the SOLID (3D) path agree with the textbook? STEP in, stress out.

ADDED 2026-11-28, alongside the change that sends every STEP file through the
3D solid path. tools/validate.py checks the 2D plane-stress solver; this checks
what a user now actually gets from a STEP file: gmsh meshes the real solid from
the file (graded mesh, app/vol_worker.py), app/fem3d.py solves it, and the
reported numbers are read off the same payload the browser paints.

Each case builds its own STEP with gmsh's OpenCASCADE kernel, so nothing here
depends on files outside the repo.

  Kirsch      plate with a hole in tension; peak at the bore rim against
              Heywood's net-section factor  Kt = 2 + (1 - d/W)^3.
  Cantilever  sigma = M c / I at three stations along a tip-loaded bar, away
              from the clamp (the clamp itself is singular and is excluded
              from the reported peak by design).

    python tools/validate3d.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import analysis3d                                   # noqa: E402


def _step(build) -> bytes:
    """Build a solid with gmsh/OCC, write it as STEP, return the bytes."""
    import gmsh
    td = tempfile.mkdtemp(prefix="cadai_val3d_")
    path = os.path.join(td, "part.step")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(path)
    finally:
        gmsh.finalize()
    with open(path, "rb") as fh:
        return fh.read()


def _vertex_vm(res):
    """True von Mises (Pa) at each surface vertex of the payload.

    `vpct` is von Mises divided by the hottest non-collar value, clipped to
    [0, 1], and that hottest value is the reported peak before any mode
    factor -- so vpct * peak recovers the field, except inside the clamp and
    load collars where it saturates at 1 (those are never read here).
    """
    return np.asarray(res["vpct"], float) * float(res["peak_vm"])


def case_kirsch():
    W, L, T, D = 50.0, 200.0, 6.35, 10.0
    F = 1000.0

    def build(o):
        b = o.addBox(0, 0, 0, L, W, T)
        c = o.addCylinder(L / 2, W / 2, -1, 0, 0, T + 2, D / 2)
        o.cut([(3, b)], [(3, c)])

    picks = [{"role": "fixed", "x": 0, "y": W / 2, "z": T / 2, "r": 40},
             {"role": "load", "x": L, "y": W / 2, "z": T / 2, "r": 40,
              "fx": F, "fy": 0, "fz": 0}]
    t0 = time.time()
    res = analysis3d.run(_step(build), filename="kirsch.step", load=F,
                         picks=picks)
    dt = time.time() - t0
    ref = F / ((W - D) * T) * (2 + (1 - D / W) ** 3)        # MPa
    got = res["peak_vm"] / 1e6
    return [("Kirsch peak at bore", got, ref, dt, res)]


def case_cantilever():
    L, H, T = 200.0, 20.0, 10.0          # bending depth H along y
    F = 100.0
    I = T * H ** 3 / 12.0                 # mm^4

    def build(o):
        o.addBox(0, 0, 0, L, H, T)

    # Whole-face picks (shape "plane"), as the viewer sends when a face is
    # clicked. A disc pick at the tip also grabs a strip of the side faces,
    # which moves the load's centroid inboard and shows up as an error that
    # grows toward the tip.
    picks = [{"role": "fixed", "shape": "plane", "x": 0, "y": H / 2,
              "z": T / 2, "r": 12, "nx": -1, "ny": 0, "nz": 0, "tol": 0.6},
             {"role": "load", "shape": "plane", "x": L, "y": H / 2,
              "z": T / 2, "r": 12, "nx": 1, "ny": 0, "nz": 0, "tol": 0.6,
              "fx": 0, "fy": -F, "fz": 0}]
    t0 = time.time()
    res = analysis3d.run(_step(build), filename="cantilever.step", load=F,
                         picks=picks)
    dt = time.time() - t0
    V = np.asarray(res["verts"], float)
    vm = _vertex_vm(res) / 1e6
    rows = []
    for xs in (60.0, 100.0, 140.0):
        band = np.abs(V[:, 0] - xs) < 2.0
        got = float(vm[band].max()) if band.any() else float("nan")
        ref = F * (L - xs) * (H / 2) / I
        rows.append(("Mc/I at x = %g mm" % xs, got, ref, dt, res))
    return rows


def main():
    rows = case_kirsch() + case_cantilever()
    print("%-26s %10s %10s %8s %8s  %s" % ("case", "CADAI MPa", "ref MPa",
                                           "error", "time", "mesh"))
    errs = []
    for name, got, ref, dt, res in rows:
        err = 100.0 * (got / ref - 1.0)
        errs.append(abs(err))
        print("%-26s %10.3f %10.3f %+7.1f%% %7.1fs  %d tets, %s, %s"
              % (name, got, ref, err, dt, res["n_elems"], res["element"],
                 res["linear_solver"]))
    print("\nmean |error| %.2f%%, worst %.2f%%" % (np.mean(errs),
                                                    np.max(errs)))


if __name__ == "__main__":
    main()
