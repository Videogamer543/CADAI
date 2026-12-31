"""Does CalculiX -- the solver FreeCAD's FEM workbench uses -- agree with CADAI?

ADDED 2026-12-31. Feasibility test for the planned "Compare with CalculiX"
button; the app does not use this file. Each textbook case is solved by CADAI
the normal way (mesh check included). The FINISHED setup is then handed to
CalculiX: same nodes, same tets, same E and nu, same held dofs, same force at
every node. Picks are never re-interpreted, so CalculiX cannot select a
slightly different face.

What agreement means: the solve and the stress recovery check out. It does NOT
check the mesh, the picks or how CADAI spread a load over a face, because
CalculiX is given those. Only the textbook column is error against a known
answer. Nothing here may be used to adjust a CADAI result.

    apt-get install calculix-ccx
    python tools/crosscheck_ccx.py                  # all four, in parallel
    python tools/crosscheck_ccx.py kirsch           # one case
    python tools/crosscheck_ccx.py --break-setup    # prove bad transfers
                                                    # are caught
    add --keep DIR to save the CalculiX files (.inp opens in FreeCAD)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # one core, like Cloud Run

import numpy as np                                            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import fem3d, materials, textbook                    # noqa: E402

TIMEOUT_S = 300
# Mid-edge nodes 5..10 of a CalculiX C3D10, as pairs of its corner nodes.
C3D10_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
# Its four integration points: point k is the one nearest corner k.
GP_NEAR, GP_FAR = 0.5854101966249685, 0.1381966011250105


# ------------------------------------------------------------ CADAI's side --

def solve_and_capture(case):
    """Solve with CADAI and keep the system it actually solved."""
    got = {}
    original = fem3d._linsolve

    def spy(K, f, D, basis=None):
        u, name = original(K, f, D, basis=basis)
        got.update(K=K, f=np.asarray(f, float).copy(),
                   D=np.unique(np.asarray(D, np.int64)), u=u, basis=basis)
        return u, name

    fem3d._linsolve = spy
    try:
        summary, res = textbook.solve(case, refine=True)
    finally:
        fem3d._linsolve = original
    # The last solve must be the one that was reported (a failed refinement
    # would leave a system behind that is not the published answer).
    if got["basis"].mesh.t.shape[1] != res["n_elems"]:
        raise RuntimeError("captured system is not the reported one")
    return summary, res, got


def vm_of(s):
    """von Mises from (..., 6) stress: xx yy zz xy yz zx in any fixed order
    of the three shears."""
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    return np.sqrt(0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2)
                   + 3.0 * (s[..., 3:] ** 2).sum(axis=-1))


def build_model(cap, E, nu):
    """The solved system in CalculiX's numbering, in mm / N / MPa."""
    basis = cap["basis"]
    m = basis.mesh
    if basis.edge_dofs.size == 0:
        raise RuntimeError("linear-element fallback is not covered here")
    # Node list: corners first, then one node per mesh edge.
    dofs = np.hstack([basis.nodal_dofs, basis.edge_dofs])      # (3, nnodes)
    nv = m.p.shape[1]
    xyz = basis.doflocs[:, dofs[0]].T * 1e3
    # CalculiX needs corners in right-handed order; swap two where they are not.
    t = m.t.T.copy()
    a, b, c, d = (m.p[:, t[:, k]].T for k in range(4))
    left = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    t[left] = t[left][:, [0, 2, 1, 3]]
    edge = {tuple(sorted(e)): nv + k for k, e in enumerate(m.edges.T.tolist())}
    mids = np.array([[edge[tuple(sorted((int(r[i]), int(r[j]))))]
                      for i, j in C3D10_EDGES] for r in t])
    return {"xyz": xyz, "elems": np.hstack([t, mids]), "dofs": dofs,
            "force": cap["f"][dofs].T.copy(),
            "held": np.isin(dofs, cap["D"]).T, "E": E / 1e6, "nu": nu}


def cadai_stress_at_ccx_points(cap, model):
    """CADAI's own stress at CalculiX's integration points, (nelem, 4, 6) MPa.
    Computed straight from the displacements, before any smoothing."""
    X, el = model["xyz"], model["elems"]
    U = cap["u"][model["dofs"]].T * 1e3
    lam = model["E"] * model["nu"] / ((1 + model["nu"]) * (1 - 2 * model["nu"]))
    mu = model["E"] / (2 * (1 + model["nu"]))
    J = np.stack([X[el[:, k]] - X[el[:, 0]] for k in (1, 2, 3)], axis=1)
    g = np.linalg.inv(J)                                  # dL_k/dx, k = 1..3
    gL = np.concatenate([-g.sum(axis=2, keepdims=True), g], axis=2)  # (n,3,4)
    out = np.empty((len(el), 4, 6))
    for q in range(4):
        L = np.full(4, GP_FAR)
        L[q] = GP_NEAR
        dN = [gL[:, :, k] * (4 * L[k] - 1) for k in range(4)]
        dN += [4 * (gL[:, :, i] * L[j] + gL[:, :, j] * L[i])
               for i, j in C3D10_EDGES]
        G = np.einsum("nki,nkj->nij", U[el], np.stack(dN, axis=1))
        e = 0.5 * (G + G.transpose(0, 2, 1))
        s = 2 * mu * e + lam * np.trace(e, axis1=1, axis2=2)[:, None, None] \
            * np.eye(3)
        out[:, q] = np.stack([s[:, 0, 0], s[:, 1, 1], s[:, 2, 2],
                              s[:, 0, 1], s[:, 0, 2], s[:, 1, 2]], axis=1)
    return out


# --------------------------------------------------------- CalculiX's side --

def write_inp(path, model):
    n, el = model["xyz"], model["elems"]
    with open(path, "w") as fh:
        w = fh.write
        w("** CADAI setup for CalculiX. Units: mm, N, MPa\n*NODE, NSET=NALL\n")
        for i, r in enumerate(n, 1):
            w("%d,%.12e,%.12e,%.12e\n" % (i, *r))
        w("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for i, r in enumerate(el + 1, 1):
            w("%d,%s\n" % (i, ",".join(map(str, r))))
        w("*MATERIAL, NAME=MAT\n*ELASTIC\n%.12e,%.12e\n"
          % (model["E"], model["nu"]))
        w("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n")
        w("*STEP\n*STATIC\n*BOUNDARY\n")
        for i, k in np.argwhere(model["held"]):
            w("%d,%d,%d\n" % (i + 1, k + 1, k + 1))
        w("*CLOAD\n")
        for i, k in np.argwhere(model["force"] != 0):
            w("%d,%d,%.12e\n" % (i + 1, k + 1, model["force"][i, k]))
        w("*NODE PRINT, NSET=NALL\nU,RF\n*EL PRINT, ELSET=EALL\nS,EVOL\n"
          "*EL FILE\nS\n*END STEP\n")


def run_ccx(folder, model):
    write_inp(os.path.join(folder, "case.inp"), model)
    t0 = time.time()
    p = subprocess.run(["ccx", "case"], cwd=folder, capture_output=True,
                       text=True, errors="replace", timeout=TIMEOUT_S)
    secs = time.time() - t0
    if p.returncode or "Job finished" not in p.stdout:
        why = [x.strip() for x in p.stdout.splitlines() if "*ERROR" in x]
        raise RuntimeError("CalculiX stopped: " + (why or ["no message"])[0])
    out = read_dat(os.path.join(folder, "case.dat"))
    out["S_node"] = read_frd_stress(os.path.join(folder, "case.frd"),
                                    len(model["xyz"]))
    out.update(seconds=secs)
    return out


def read_dat(path):
    blocks, cur = {}, None
    heads = {"displacements": "U", "forces": "RF", "stresses": "S",
             "volume": "EVOL"}
    with open(path) as fh:
        for line in fh:
            s = line.split()
            if not s:
                continue
            if s[0][0].isalpha():
                # Table headings all say "... for set NAME ..."; the step and
                # increment titles do not.
                if "for set" in line:
                    cur = blocks.setdefault(heads[s[0]], [])
            else:
                cur.append([float(v) for v in s])
    d = {k: np.array(v) for k, v in blocks.items()}
    S = d["S"][np.lexsort((d["S"][:, 1], d["S"][:, 0]))]
    return {"U": d["U"][np.argsort(d["U"][:, 0]), 1:],
            "RF": d["RF"][np.argsort(d["RF"][:, 0]), 1:],
            "S": S[:, 2:].reshape(-1, 4, 6),
            "EVOL": d["EVOL"][np.argsort(d["EVOL"][:, 0]), 1]}


def read_frd_stress(path, n):
    """Nodal stress as CalculiX writes it for viewing -- what FreeCAD shows."""
    out, on = np.full((n, 6), np.nan), False
    with open(path) as fh:
        for line in fh:
            if line.startswith(" -4"):
                on = line.split()[1] == "STRESS"
            elif on and line.startswith(" -1"):
                out[int(line[3:13]) - 1] = [float(line[13 + 12 * k:25 + 12 * k])
                                            for k in range(6)]
            elif line.startswith(" -3"):
                on = False
    return out


# -------------------------------------------------------------- comparison --

def setup_checks(cap, model, cc):
    """Is what CalculiX SOLVED the setup CADAI solved? Read from its output,
    not from the file we wrote. Returns [(name, relative mismatch, ok)]."""
    f = cap["f"][model["dofs"]].T
    held = np.isin(model["dofs"], cap["D"]).T
    Ku = (cap["K"] @ cap["u"])[model["dofs"]].T
    X, el = model["xyz"], model["elems"][:, :4]
    J = np.stack([X[el[:, k]] - X[el[:, 0]] for k in (1, 2, 3)], axis=1)
    vol = np.abs(np.linalg.det(J)) / 6
    fmax, umax = np.abs(f).max(), np.abs(cc["U"]).max()
    if cc["U"].shape != X.shape or len(cc["EVOL"]) != len(el):
        return [("node and element counts", 1.0, False)]
    rows = [
        ("node and element counts", 0.0),
        ("volume of every element", np.abs(cc["EVOL"] / vol - 1).max()),
        ("held nodes stay put", np.abs(cc["U"][held]).max() / umax),
        ("force at every free node",
         np.abs(cc["RF"] - f)[~held].max() / fmax),
        ("reaction at every held node",
         np.abs(cc["RF"] - Ku)[held].max() / max(np.abs(Ku).max(), fmax)),
        ("forces and reactions balance",
         np.abs(cc["RF"].sum(axis=0)).max() / np.abs(f).sum()),
    ]
    return [(n, float(v), bool(v < 1e-3)) for n, v in rows]


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def compare(case, summary, res, cap, model, cc):
    # The same surface nodes CADAI reports its peak over.
    t = cap["basis"].mesh.t.T
    sv = np.unique(fem3d.boundary_faces(t))
    ok = np.asarray(res["vexcl"]) == 0
    if len(sv) != len(ok):
        raise RuntimeError("surface nodes do not line up")
    vm_c = np.asarray(res["vvm"], float) / 1e6
    vm_x = vm_of(cc["S_node"])[sv]
    peak_c, peak_x = vm_c[ok].max(), vm_x[ok].max()
    U = cap["u"][model["dofs"]].T * 1e3
    u_c = np.linalg.norm(U, axis=1).max()
    u_x = np.linalg.norm(cc["U"], axis=1).max()
    s_c, s_x = cadai_stress_at_ccx_points(cap, model), cc["S"]
    # CalculiX's nodal stress through the very same textbook reading.
    as_res = {"verts": res["verts"], "vpct": vm_x / peak_x,
              "peak_vm": peak_x * 1e6}
    read_x = case["read"](as_res)
    return {
        "peak": (peak_c, peak_x), "disp": (u_c, u_x),
        "u_field": 100 * np.linalg.norm(U - cc["U"], axis=1).max() / u_x,
        "s_field": 100 * np.abs(s_c - s_x).max() / vm_of(s_x).max(),
        "nodal_field": 100 * np.abs(vm_c - vm_x)[ok].max() / peak_x,
        "rows": [(r["name"], r["textbook_mpa"], r["cadai_mpa"], x)
                 for r, x in zip(summary["rows"], read_x)]}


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
    summary, res, cap = solve_and_capture(case)
    mat = materials.get(materials.DEFAULT)
    model = build_model(cap, mat["E"], mat["nu"])
    tmp = tempfile.mkdtemp(prefix="ccx_")
    good = True
    try:
        print(f"== {case['title']}: {res['n_elems']:,} tets, "
              f"{cap['basis'].N:,} unknowns")
        if break_setup:
            for name, bad in broken(model):
                try:
                    fails = [n for n, _v, ok in setup_checks(
                        cap, model, run_ccx(tmp, bad)) if not ok]
                except RuntimeError as ex:
                    fails = [str(ex)]
                good &= bool(fails)
                print(f"   {'caught' if fails else 'MISSED'}: {name}"
                      + (f"  <- {fails[0]}" if fails else ""))
            return good
        cc = run_ccx(tmp, model)
        if keep:
            os.makedirs(keep, exist_ok=True)
            for ext in ("inp", "frd", "dat"):
                shutil.copy(os.path.join(tmp, "case." + ext),
                            os.path.join(keep, f"{key}.{ext}"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"   time: CADAI {summary['elapsed_s']} s in total, CalculiX "
          f"{cc['seconds']:.1f} s more")
    for n, v, ok in setup_checks(cap, model, cc):
        good &= ok
        print(f"   setup {'ok ' if ok else 'BAD'}  {n:<30} off by {v:.1e}")
    if not good:
        print("   setup mismatch: no percentages shown")
        return False
    r = compare(case, summary, res, cap, model, cc)
    print(f"   {'':<34}{'CADAI':>10}{'CalculiX':>10}{'% error':>9}")
    for n, k in (("Max displacement, mm", "disp"),
                 ("Peak von Mises, MPa", "peak")):
        print(f"   {n:<34}{r[k][0]:>10.5g}{r[k][1]:>10.5g}"
              f"{pct(*r[k]):>+8.3f}%")
    print(f"   worst displacement difference at any node: "
          f"{r['u_field']:.4f}% of max")
    print(f"   worst stress difference inside any element: "
          f"{r['s_field']:.4f}% of peak")
    print(f"   worst surface stress difference at any node: "
          f"{r['nodal_field']:.2f}% of peak")
    print(f"   {'against the textbook, MPa':<34}{'exact':>10}{'CADAI':>10}"
          f"{'err':>8}{'CalculiX':>10}{'err':>8}")
    for n, ref, a, x in r["rows"]:
        print(f"   {n:<34}{ref:>10.3f}{a:>10.3f}{pct(a, ref):>+7.2f}%"
              f"{x:>10.3f}{pct(x, ref):>+7.2f}%")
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
    if not shutil.which("ccx"):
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
