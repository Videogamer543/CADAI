"""Second opinion from CalculiX, the solver FreeCAD's FEM workbench uses.

ADDED 2026-12-31. Takes the system CADAI has just SOLVED -- same nodes, same
tets, same E and nu, same held dofs, same force at every node -- and has
CalculiX solve it too. Picks are never re-interpreted, so CalculiX cannot
select a slightly different face.

Agreement checks the solve and the stress recovery. It does NOT check the
mesh, the picks or how a load was spread over a face, because CalculiX is
given those. Nothing here may be used to adjust a CADAI result.

Linear static, STEP solids. The app offers it as a button under Results;
tools/crosscheck_ccx.py runs it on the textbook cases.

    system = {}
    res = analysis3d.run(..., system=system)
    out = run(system, res)          # raises CrosscheckError with a reason
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

from . import ccx_fetch

# Both limits protect the web server: CalculiX factorises the matrix directly,
# so a chunky part needs far more memory than CADAI's own iterative solve.
# Measured 2026-12-31, one core: 53k unknowns 3 s / 235 MB, 139k 17 s / 790 MB.
TIMEOUT_S = float(os.environ.get("CADAI_CCX_TIMEOUT_S", "60"))
MEMORY_MB = int(os.environ.get("CADAI_CCX_MEMORY_MB", "1200"))
CHECK_TOL = 1e-3            # setup checks: relative mismatch allowed

# Mid-edge nodes 5..10 of a CalculiX C3D10, as pairs of its corners. This is
# also the order of skfem's Mesh.t2e rows.
EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
# C3D10's four integration points: point k is the one nearest corner k.
GP_NEAR, GP_FAR = 0.5854101966249685, 0.1381966011250105


class CrosscheckError(RuntimeError):
    """The comparison could not be made; the message says why."""


def available():
    """CalculiX is here, or can be fetched on first use."""
    return ccx_fetch.find() is not None or ccx_fetch.can_download()


def needs_download():
    return ccx_fetch.find() is None and ccx_fetch.can_download()


# ------------------------------------------------------------ CADAI's side --

def freeze(raw, E, nu):
    """The solved system in CalculiX's numbering, in mm / N / MPa, as plain
    arrays small enough to keep in a browser session."""
    basis, u = raw["basis"], np.asarray(raw["u"], float)
    m = basis.mesh
    quadratic = basis.edge_dofs.size > 0
    # Corners first, then (quadratic only) one node per mesh edge.
    dofs = np.hstack([basis.nodal_dofs, basis.edge_dofs]) if quadratic \
        else basis.nodal_dofs                                  # (3, nnodes)
    t = m.t.T
    el = np.hstack([t, m.p.shape[1] + m.t2e.T]) if quadratic else t.copy()
    # CalculiX needs corners in right-handed order: swap corners 2 and 3 where
    # they are not, and the mid-edge nodes with them.
    a, b, c, d = (m.p[:, t[:, k]].T for k in range(4))
    left = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    order = [0, 2, 1, 3] + ([6, 5, 4, 7, 9, 8] if quadratic else [])
    el[left] = el[left][:, order]
    held = np.zeros(basis.N, bool)
    held[np.asarray(raw["D"], np.int64)] = True
    f = np.asarray(raw["f"], float)
    return {"xyz": basis.doflocs[:, dofs[0]].T * 1e3, "elems": el,
            "force": f[dofs].T, "held": held[dofs].T,
            "u": u[dofs].T * 1e3, "Ku": (raw["K"] @ u)[dofs].T,
            "E": float(E) / 1e6, "nu": float(nu)}


def vm_of(s):
    """von Mises from (..., 6): three normal stresses, then three shears."""
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    return np.sqrt(0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2)
                   + 3.0 * (s[..., 3:] ** 2).sum(axis=-1))


def stress_inside(model):
    """CADAI's own stress at CalculiX's integration points, (nelem, npoint, 6)
    MPa, straight from the displacements before any smoothing."""
    X, el = model["xyz"], model["elems"]
    E, nu, U = model["E"], model["nu"], model["u"][el]
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    J = np.stack([X[el[:, k]] - X[el[:, 0]] for k in (1, 2, 3)], axis=1)
    g = np.linalg.inv(J)
    gL = np.concatenate([-g.sum(axis=2, keepdims=True), g], axis=2)
    out = []
    for q in range(4 if el.shape[1] == 10 else 1):
        if el.shape[1] == 10:
            L = np.full(4, GP_FAR)
            L[q] = GP_NEAR
            dN = [gL[:, :, k] * (4 * L[k] - 1) for k in range(4)]
            dN += [4 * (gL[:, :, i] * L[j] + gL[:, :, j] * L[i])
                   for i, j in EDGES]
        else:
            dN = [gL[:, :, k] for k in range(4)]
        G = np.einsum("nki,nkj->nij", U, np.stack(dN, axis=1))
        e = 0.5 * (G + G.transpose(0, 2, 1))
        s = 2 * mu * e + lam * np.trace(e, axis1=1, axis2=2)[:, None, None] \
            * np.eye(3)
        out.append(np.stack([s[:, 0, 0], s[:, 1, 1], s[:, 2, 2],
                             s[:, 0, 1], s[:, 0, 2], s[:, 1, 2]], axis=1))
    return np.stack(out, axis=1)


# --------------------------------------------------------- CalculiX's side --

def inp_text(model):
    """The CalculiX input file."""
    kind = "C3D10" if model["elems"].shape[1] == 10 else "C3D4"
    out = ["** CADAI setup for CalculiX. Units: mm, N, MPa",
           "*NODE, NSET=NALL"]
    out += ["%d,%.12e,%.12e,%.12e" % (i, *r)
            for i, r in enumerate(model["xyz"].tolist(), 1)]
    out.append(f"*ELEMENT, TYPE={kind}, ELSET=EALL")
    out += ["%d,%s" % (i, ",".join(map(str, r)))
            for i, r in enumerate((model["elems"] + 1).tolist(), 1)]
    out += ["*MATERIAL, NAME=MAT", "*ELASTIC",
            "%.12e,%.12e" % (model["E"], model["nu"]),
            "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT",
            "*STEP", "*STATIC", "*BOUNDARY"]
    out += ["%d,%d,%d" % (i + 1, k + 1, k + 1)
            for i, k in np.argwhere(model["held"]).tolist()]
    out.append("*CLOAD")
    F = model["force"]
    out += ["%d,%d,%.12e" % (i + 1, k + 1, F[i, k])
            for i, k in np.argwhere(F != 0).tolist()]
    out += ["*NODE PRINT, NSET=NALL", "U,RF", "*EL PRINT, ELSET=EALL",
            "S,EVOL", "*EL FILE", "S", "*END STEP", ""]
    return "\n".join(out)


def solve(model, text=None):
    """Run CalculiX on the model and read back what it solved."""
    try:
        ccx = ccx_fetch.ensure()
    except OSError as ex:
        raise CrosscheckError(str(ex)) from ex
    folder = tempfile.mkdtemp(prefix="cadai_ccx_")
    try:
        with open(os.path.join(folder, "case.inp"), "w") as fh:
            fh.write(text or inp_text(model))
        # A bare environment: the solver has no business seeing the app's keys.
        env = {"PATH": os.environ.get("PATH", ""), "HOME": folder,
               "OMP_NUM_THREADS": "1"}
        t0 = time.time()
        try:
            p = subprocess.run(
                ["sh", "-c", f'ulimit -v {MEMORY_MB * 1024}; exec "$0" case', ccx],
                cwd=folder, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace",
                timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise CrosscheckError(
                f"CalculiX needed more than {TIMEOUT_S:.0f} s on this part, "
                "so it was stopped.") from None
        secs = time.time() - t0
        if p.returncode or "Job finished" not in p.stdout:
            raise CrosscheckError(_why_stopped(p.stdout, model))
        try:
            out = _read_dat(os.path.join(folder, "case.dat"))
            out["S_node"] = _read_frd(os.path.join(folder, "case.frd"),
                                      len(model["xyz"]))
        except (OSError, KeyError, ValueError, IndexError) as ex:
            raise CrosscheckError(
                f"CalculiX's result file could not be read ({ex}).") from ex
        out["seconds"] = secs
        return out
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _why_stopped(log, model):
    low = log.lower()
    if "allocat" in low or "malloc" in low or "memory" in low:
        return (f"This part needs more than the {MEMORY_MB:,} MB CalculiX is "
                f"allowed on this server ({3 * len(model['xyz']):,} "
                "unknowns).")
    why = [x.strip() for x in log.splitlines() if "*ERROR" in x]
    return "CalculiX stopped: " + (why[0] if why else "it gave no reason.")


def _read_dat(path):
    heads = {"displacements": "U", "forces": "RF", "stresses": "S",
             "volume": "EVOL"}
    blocks, cur = {}, None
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
            "S": S[:, 2:].reshape(len(d["EVOL"]), -1, 6),
            "EVOL": d["EVOL"][np.argsort(d["EVOL"][:, 0]), 1]}


def _read_frd(path, n):
    """Nodal stress as CalculiX writes it for viewing."""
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
    if np.isnan(out).any():
        raise ValueError("some nodes have no stress")
    return out


# -------------------------------------------------------------- comparison --

def setup_checks(model, cc):
    """Is what CalculiX SOLVED the setup CADAI solved? Read from its output,
    not from the file written for it. [{name, off, ok}]; off is relative."""
    X, el, f, held = (model[k] for k in ("xyz", "elems", "force", "held"))
    if cc["U"].shape != X.shape or len(cc["EVOL"]) != len(el):
        return [{"name": "Node and element counts", "off": 1.0, "ok": False}]
    J = np.stack([X[el[:, k]] - X[el[:, 0]] for k in (1, 2, 3)], axis=1)
    vol = np.abs(np.linalg.det(J)) / 6
    Ku, RF, U = model["Ku"], cc["RF"], cc["U"]
    fmax = max(np.abs(f).max(), 1e-300)
    rows = [
        ("Node and element counts", 0.0),
        ("Volume of every element", np.abs(cc["EVOL"] / vol - 1).max()),
        ("Held nodes stay put",
         np.abs(U[held]).max() / max(np.abs(U).max(), 1e-300)),
        ("Force at every free node", np.abs(RF - f)[~held].max() / fmax),
        ("Reaction at every held node",
         np.abs(RF - Ku)[held].max() / max(np.abs(Ku).max(), fmax)),
        ("Forces and reactions balance",
         np.abs(RF.sum(axis=0)).max() / max(np.abs(f).sum(), 1e-300)),
    ]
    return [{"name": n, "off": float(v), "ok": bool(v < CHECK_TOL)}
            for n, v in rows]


def pct(cadai, ccx):
    """Percent error of CADAI with CalculiX as the reference."""
    return 100.0 * (cadai / ccx - 1.0) if ccx else float("nan")


def compare(model, res, cc):
    """CADAI against CalculiX. Stresses are CADAI's before its stress-
    concentration multiplier, which CalculiX does not apply, and the peak is
    taken over the same surface nodes CADAI reports its own peak over."""
    from .fem3d import boundary_faces
    sv = np.unique(boundary_faces(model["elems"][:, :4]))
    vm_c = np.asarray(res["vvm"], float) / 1e6
    vm_x = vm_of(cc["S_node"])[sv]
    if len(vm_c) != len(vm_x):
        raise CrosscheckError("The two surfaces do not line up.")
    use = np.asarray(res["vexcl"]) == 0
    if not use.any():
        use[:] = True
    s_c, s_x = stress_inside(model), cc["S"]
    if s_c.shape != s_x.shape:
        raise CrosscheckError("The two solvers sampled stress differently.")
    peak_x, in_x = vm_x[use].max(), vm_of(s_x).max()
    U, Ux = (np.linalg.norm(a, axis=1).max() for a in (model["u"], cc["U"]))

    def row(name, unit, a, b):
        return {"name": name, "unit": unit, "cadai": float(a),
                "calculix": float(b), "error_pct": float(pct(a, b))}
    return {
        "rows": [row("Peak von Mises", "MPa", vm_c[use].max(), peak_x),
                 row("Highest inside any element, supports included", "MPa",
                     vm_of(s_c).max(), in_x),
                 row("Max displacement", "mm", U, Ux)],
        # Worst difference anywhere, scaled by the peak: dividing by a local
        # near-zero stress would make huge percentages out of nothing.
        "worst_surface_pct": float(100 * np.abs(vm_c - vm_x)[use].max()
                                   / peak_x),
        "worst_inside_pct": float(100 * np.abs(s_c - s_x).max() / in_x),
        "worst_disp_pct": float(100 * np.linalg.norm(
            model["u"] - cc["U"], axis=1).max() / Ux),
        "surface_vm_mpa": vm_x}


def surface_map(res, cmp_):
    """CalculiX's surface stress in the fields of a CADAI result, so the same
    code paints both. ADDED 2027-01-02. Display only.

    Same surface, same excluded zones and the SAME colour scale as CADAI's
    map (scale_ref_vm and disp_gamma are CADAI's), so one colour is one stress
    on both. Hot spots come from CalculiX's own field by CADAI's rules."""
    from .fem3d import _callouts
    vm = np.asarray(cmp_["surface_vm_mpa"], float) * 1e6
    use = np.asarray(res["vexcl"]) == 0
    if not use.any():
        use = np.ones(len(vm), bool)
    peak = float(vm[use].max()) or 1.0
    norm = np.clip(vm / (float(res["scale_ref_vm"]) or 1.0), 0.0, 1.0) \
        ** float(res["disp_gamma"])
    spots = _callouts(np.asarray(res["verts"], float),
                      np.clip(vm / peak, 0.0, 1.0), norm, use,
                      np.ones(len(vm), bool), vm_pa=vm)
    return {"vvm": vm.tolist(), "vnorm": np.round(norm, 4).tolist(),
            "callouts": spots, "peak_vm_pa": peak}


def surface_diff(res, cmp_):
    """(CADAI - CalculiX) at each surface vertex, in % of CalculiX's peak.
    Not % of the local stress: near zero stress that explodes."""
    a = np.asarray(res["vvm"], float) / 1e6
    b = np.asarray(cmp_["surface_vm_mpa"], float)
    use = np.asarray(res["vexcl"]) == 0
    peak = b[use].max() if use.any() else b.max()
    return 100.0 * (a - b) / (peak or 1.0)


def run(system, res):
    """The whole comparison. No percentages unless every setup check passes."""
    text = inp_text(system)
    cc = solve(system, text)
    checks = setup_checks(system, cc)
    out = {"checks": checks, "ok": all(c["ok"] for c in checks),
           "linear": system["elems"].shape[1] == 4,
           "seconds": cc["seconds"], "inp": text.encode()}
    if out["ok"]:
        out.update(compare(system, res, cc))
    return out
