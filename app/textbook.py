"""
The four textbook parts: examples a user can load, and the answers they check.

ADDED 2026-11-29.

Each case is ONE definition used in three places, so they can never disagree:

  * streamlit_app.py  -- "Textbook: ..." entries in the sample list, which load
                         the part with its supports and loads already placed,
                         and the "Textbook answers" tab
  * tools/make_textbook_parts.py -- writes the STEP files in data/samples/
  * tools/validate3d.py          -- solves all four and writes
                                    data/samples/textbook_results.json

The supports and loads are written in the 3D viewer's own pick format
(components/viewer3d.js), and post_pick() below converts them exactly the way
the viewer's postPick() does. So the validation runs through the same path a
user's clicks take -- force size from the "Total load" box, direction from the
pick -- rather than a side door only the tests use.

Every reading compares VON MISES, because that is the number CADAI paints.
Where the textbook gives a single normal stress (the rim of the hole, the
fibres of the beams) von Mises equals its magnitude. For the thick pipe, the
bore carries hoop AND radial stress, so the textbook value is turned into
von Mises first, and the tab shows that step.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_DIR = os.path.join(ROOT, "data", "samples")
RESULTS_PATH = os.path.join(SAMPLES_DIR, "textbook_results.json")


# ----------------------------------------------------------------- helpers --

def _plane_pick(role, x, y, z, n, half_diag, label, dir3=None):
    """A whole flat face, as the viewer's Face button records it."""
    p = {"role": role, "shape": "plane", "x": x, "y": y, "z": z,
         "r": half_diag * 1.02, "nx": n[0], "ny": n[1], "nz": n[2],
         "tol": 0.4, "label": label, "pressure": 0}
    if role == "load":
        d = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0],
             "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}[dir3]
        p.update(dir3=dir3, dir_in=d)
    return p


def _bore_patch(role, ri, t, label, pressure_pa=0.0, n_theta=48, n_z=3):
    """The whole wall of a bore on the z axis, as the viewer's Face button
    records a curved face: sample points with the material's outward normal
    (which on a bore points into the hole, towards the axis)."""
    pts = []
    for k in range(n_z):
        z = t * (k + 0.5) / n_z
        for i in range(n_theta):
            a = 2 * math.pi * i / n_theta
            pts.append([ri * math.cos(a), ri * math.sin(a), z,
                        -math.cos(a), -math.sin(a), 0.0])
    area = 2 * math.pi * ri * t
    rs = 1.8 * math.sqrt(area / (math.pi * len(pts)))
    return {"role": role, "shape": "patch", "x": 0.0, "y": 0.0, "z": t / 2,
            "r": rs, "nx": 0, "ny": 0, "nz": 0, "pts": pts, "label": label,
            "pressure": float(pressure_pa)}


def post_pick(p):
    """Mirror of postPick() in components/viewer3d.js: what the viewer sends
    to the solver for one stored pick. Keep the two in step."""
    q = {"role": p["role"], "x": round(p["x"], 4), "y": round(p["y"], 4),
         "z": round(p["z"], 4), "r": round(float(p["r"]), 4),
         "fx": 0, "fy": 0, "fz": 0, "torque": 0,
         "pressure": p.get("pressure") or 0}
    if p["role"] == "load" and not p.get("pressure") and p.get("dir_in"):
        q["dir_in"] = [round(v, 5) for v in p["dir_in"]]
    if p.get("shape") == "plane":
        q.update(shape="plane", nx=p["nx"], ny=p["ny"], nz=p["nz"],
                 tol=p.get("tol") or 0.6)
    elif p.get("shape") == "region" and len(p.get("poly") or []) >= 3:
        q.update(shape="region", nx=p["nx"], ny=p["ny"], nz=p["nz"],
                 poly=p["poly"], tol=p.get("tol") or 0.6)
        if p.get("polys"):
            q["polys"] = p["polys"]
    elif p.get("shape") == "patch" and p.get("pts"):
        q.update(shape="patch", pts=[[round(v, 4) for v in a]
                                     for a in p["pts"]])
    return q


def _fit_at(x, vm, x0):
    """von Mises at exactly x0, from a straight-line fit through (x, vm).

    ADDED 2026-12-21. The cantilever and curved-beam readings used to take the
    HIGHEST value in a band around the station. Bending stress rises towards
    the support, so the max sat at the band's support-side edge, and a finer
    mesh -- which puts a node nearer that edge -- read 1-3 % high while the
    solver itself was converging (mesh study 2026-12-19: the cantilever at
    x = 60 mm read +1.43 %, exactly sigma(58 mm)). Bending stress is linear in
    x on these faces, so a line through the band, read at the station, has no
    such bias. Falls back to the nearest node when the band is too thin."""
    x, vm = np.asarray(x, float), np.asarray(vm, float)
    if x.size >= 3 and np.ptp(x) > 1e-6:
        a, b = np.polyfit(x, vm, 1)
        return float(a * x0 + b)
    if x.size:
        return float(vm[np.argmin(np.abs(x - x0))])
    return float("nan")


def _vm_mpa(res):
    """(verts mm, von Mises MPa) on the solved surface. vpct is von Mises
    over the hottest value outside the clamp/load collars, so vpct * peak
    recovers it everywhere except inside those collars, which are never read."""
    V = np.asarray(res["verts"], float)
    vm = np.asarray(res["vpct"], float) * float(res["peak_vm"]) / 1e6
    return V, vm


# ------------------------------------------------------------------ cases --

def _kirsch():
    L, W, T, D, F = 200.0, 50.0, 6.35, 10.0, 1000.0
    net = F / ((W - D) * T)
    kt = 2 + (1 - D / W) ** 3
    hd = math.hypot(W / 2, T / 2)

    def build(o):
        b = o.addBox(0, 0, 0, L, W, T)
        c = o.addCylinder(L / 2, W / 2, -1, 0, 0, T + 2, D / 2)
        o.cut([(3, b)], [(3, c)])

    def read(res):
        V, vm = _vm_mpa(res)
        rim = np.hypot(V[:, 0] - L / 2, V[:, 1] - W / 2) <= D / 2 + 0.3
        return [float(vm[rim].max()) if rim.any() else float("nan")]

    return {
        "key": "kirsch",
        "title": "Plate with a hole in tension",
        "who": "Kirsch (1898); finite-width factor from Heywood",
        "file": "textbook_plate_hole.step",
        "blurb": ("A 200 × 50 × 6.35 mm plate with a 10 mm hole in the middle, "
                  "held at one end and pulled with 1000 N at the other. The "
                  "hole makes the stress at its edge about 2.5× the average "
                  "across the narrowest section — the classic stress "
                  "concentration."),
        "formula": [r"\sigma_{net} = \dfrac{F}{(W-d)\,t}",
                    r"K_t = 2 + \left(1 - \dfrac{d}{W}\right)^3",
                    r"\sigma_{max} = K_t\,\sigma_{net}"],
        "inputs": {"F": "1000 N", "W": "50 mm", "d": "10 mm", "t": "6.35 mm"},
        "working": [f"σ_net = 1000 / ((50 − 10) × 6.35) = {net:.3f} MPa",
                    f"K_t = 2 + (1 − 10/50)³ = {kt:.3f}",
                    f"σ_max = {kt:.3f} × {net:.3f} = {kt * net:.2f} MPa"],
        "load_N": F,
        "picks": [
            _plane_pick("fixed", 0.0, W / 2, T / 2, (-1, 0, 0), hd,
                        "left end (held)"),
            _plane_pick("load", L, W / 2, T / 2, (1, 0, 0), hd,
                        "right end (pulled)", "+x")],
        "readings": [("Peak at the edge of the hole", kt * net)],
        "where": "highest von Mises on the hole's wall",
        "build": build, "read": read,
    }


def _cantilever():
    L, H, T, F = 200.0, 20.0, 10.0, 100.0
    I = T * H ** 3 / 12.0
    hd = math.hypot(H / 2, T / 2)
    xs = (60.0, 100.0, 140.0)

    def build(o):
        o.addBox(0, 0, 0, L, H, T)

    def read(res):
        V, vm = _vm_mpa(res)
        out = []
        for x in xs:
            band = np.abs(V[:, 0] - x) < 4.0
            # top and bottom faces only: that is where M c / I is the stress
            faces = [band & (np.abs(V[:, 1] - y) < 0.05) for y in (0.0, H)]
            vals = [_fit_at(V[f, 0], vm[f], x) for f in faces if f.any()]
            out.append(max(vals) if vals else float("nan"))
        return out

    return {
        "key": "cantilever",
        "title": "Cantilever beam (bending)",
        "who": "Euler–Bernoulli beam theory, σ = Mc/I",
        "file": "textbook_cantilever.step",
        "blurb": ("A 200 × 20 × 10 mm bar, clamped at one end with 100 N "
                  "pushing down on the other. The bending stress grows "
                  "linearly towards the clamp. It is read at three points away "
                  "from the clamp, where the textbook formula holds."),
        "formula": [r"M(x) = F\,(L - x)", r"I = \dfrac{t\,h^3}{12}",
                    r"\sigma(x) = \dfrac{M(x)\,c}{I},\quad c = h/2"],
        "inputs": {"F": "100 N", "L": "200 mm", "h": "20 mm (bending depth)",
                   "t": "10 mm"},
        "working": [f"I = 10 × 20³ / 12 = {I:.1f} mm⁴, c = 10 mm"]
        + [f"x = {x:g} mm: σ = 100 × {L - x:g} × 10 / {I:.1f} = "
           f"{F * (L - x) * (H / 2) / I:.2f} MPa" for x in xs],
        "load_N": F,
        "picks": [
            _plane_pick("fixed", 0.0, H / 2, T / 2, (-1, 0, 0), hd,
                        "left end (clamped)"),
            _plane_pick("load", L, H / 2, T / 2, (1, 0, 0), hd,
                        "tip (pushed down)", "-y")],
        "readings": [(f"Top/bottom surface at x = {x:g} mm",
                      F * (L - x) * (H / 2) / I) for x in xs],
        "where": "von Mises on the top and bottom faces at each station "
                 "(a straight-line fit through 4 mm either side, read at "
                 "the station)",
        "build": build, "read": read,
    }


def _curved():
    ri, ro, T, P = 40.0, 60.0, 10.0, 1000.0
    h, A = ro - ri, (ro - ri) * T
    Rc = (ri + ro) / 2
    Rn = h / math.log(ro / ri)
    e = Rc - Rn
    M = P * Rc
    s_in = M * (Rn - ri) / (A * e * ri)
    s_out = M * (ro - Rn) / (A * e * ro)
    mc_i = M * (h / 2) / (T * h ** 3 / 12)
    hd = math.hypot(h / 2, T / 2)

    def build(o):
        a = o.addCylinder(0, 0, 0, 0, 0, T, ro)
        b = o.addCylinder(0, 0, -1, 0, 0, T + 2, ri)
        ring, _ = o.cut([(3, a)], [(3, b)])
        box = o.addBox(-ro - 5, 0, -5, 2 * ro + 10, ro + 5, T + 10)
        o.intersect(ring, [(3, box)])

    def read(res):
        V, vm = _vm_mpa(res)
        r = np.hypot(V[:, 0], V[:, 1])
        sec = (np.abs(V[:, 0]) < 4.0) & (V[:, 1] > 0)
        inn = sec & (r < ri + 0.4)
        out = sec & (r > ro - 0.4)
        return [_fit_at(V[inn, 0], vm[inn], 0.0),
                _fit_at(V[out, 0], vm[out], 0.0)]

    return {
        "key": "curved",
        "title": "Curved beam (half ring)",
        "who": "Winkler–Bach curved-beam theory",
        "file": "textbook_curved_beam.step",
        "blurb": ("A half ring (inner radius 40 mm, outer 60 mm, 10 mm thick), "
                  "held at one end and pulled with 1000 N at the other. Halfway "
                  "round, the section carries a bending moment M = P·Rc. "
                  "Because the beam is curved, the inner edge runs about 16% "
                  "hotter than the straight-beam formula Mc/I says — the "
                  "reason hooks and C-clamps crack on the inside."),
        "formula": [r"R_n = \dfrac{h}{\ln(r_o/r_i)},\quad e = R_c - R_n",
                    r"M = P\,R_c",
                    r"\sigma_{in} = \dfrac{M\,(R_n - r_i)}{A\,e\,r_i},\quad"
                    r"\sigma_{out} = \dfrac{M\,(r_o - R_n)}{A\,e\,r_o}"],
        "inputs": {"P": "1000 N", "r_i": "40 mm", "r_o": "60 mm",
                   "h": "20 mm", "t": "10 mm"},
        "working": [f"R_c = 50 mm, R_n = 20 / ln(1.5) = {Rn:.3f} mm, "
                    f"e = {e:.4f} mm",
                    f"A = 200 mm², M = 1000 × 50 = {M:,.0f} N·mm",
                    f"σ_in = {s_in:.2f} MPa, σ_out = {s_out:.2f} MPa",
                    f"(straight-beam Mc/I would say {mc_i:.2f} MPa for both)"],
        "load_N": P,
        "picks": [
            _plane_pick("fixed", -Rc, 0.0, T / 2, (0, -1, 0), hd,
                        "left end (held)"),
            _plane_pick("load", Rc, 0.0, T / 2, (0, -1, 0), hd,
                        "right end (pulled)", "-y")],
        "readings": [("Inner edge, halfway round", s_in),
                     ("Outer edge, halfway round", s_out)],
        "where": "von Mises on the inner and outer walls at the top "
                 "of the arch (90° from both ends; a straight-line fit "
                 "through 4 mm either side, read at the top)",
        "build": build, "read": read,
    }


def _lame():
    ri, ro, T, p = 25.0, 50.0, 10.0, 40.0                 # MPa
    k = p * ri ** 2 / (ro ** 2 - ri ** 2)
    st_i, sr_i = k * (1 + ro ** 2 / ri ** 2), -p
    st_o = k * 2
    vm_i = math.sqrt(st_i ** 2 + sr_i ** 2 - st_i * sr_i)

    def build(o):
        a = o.addCylinder(0, 0, 0, 0, 0, T, ro)
        b = o.addCylinder(0, 0, -1, 0, 0, T + 2, ri)
        o.cut([(3, a)], [(3, b)])

    def read(res):
        V, vm = _vm_mpa(res)
        r = np.hypot(V[:, 0], V[:, 1])
        inn = r < ri + 0.3
        out = r > ro - 0.3
        return [float(np.median(vm[inn])) if inn.any() else float("nan"),
                float(np.median(vm[out])) if out.any() else float("nan")]

    return {
        "key": "lame",
        "title": "Thick pipe under internal pressure",
        "who": "Lamé thick-walled cylinder",
        "file": "textbook_thick_pipe.step",
        "blurb": ("A ring (bore 50 mm, outside 100 mm, 10 mm long) with "
                  "40 MPa pressure inside and no support at all: the pressure "
                  "pushes out equally all round, so the forces cancel. CADAI "
                  "holds it with three pins that only stop it floating. The "
                  "stress is highest at the bore and falls by more than half "
                  "across the wall."),
        "formula": [r"k = \dfrac{p\,r_i^2}{r_o^2 - r_i^2}",
                    r"\sigma_\theta(r) = k\left(1 + \dfrac{r_o^2}{r^2}\right),"
                    r"\quad \sigma_r(r) = k\left(1 - \dfrac{r_o^2}{r^2}\right)",
                    r"\sigma_{vm} = \sqrt{\sigma_\theta^2 + \sigma_r^2"
                    r" - \sigma_\theta\sigma_r}"],
        "inputs": {"p": "40 MPa", "r_i": "25 mm", "r_o": "50 mm"},
        "working": [f"k = 40 × 25² / (50² − 25²) = {k:.3f} MPa",
                    f"bore: σθ = {st_i:.2f}, σr = {sr_i:.0f} → "
                    f"von Mises {vm_i:.2f} MPa",
                    f"outside: σθ = {st_o:.2f}, σr = 0 → von Mises "
                    f"{st_o:.2f} MPa"],
        "load_N": 500.0,                        # unused: the load is pressure
        "picks": [_bore_patch("load", ri, T, "bore (40 MPa inside)",
                              pressure_pa=p * 1e6)],
        "readings": [("Bore wall (von Mises)", vm_i),
                     ("Outside wall (von Mises)", st_o)],
        "where": "median von Mises round the bore wall and the outside wall",
        "build": build, "read": read,
    }


CASES = [_kirsch(), _cantilever(), _curved(), _lame()]
BY_KEY = {c["key"]: c for c in CASES}
BY_FILE = {c["file"]: c for c in CASES}


def sample_label(case):
    return f"Textbook: {case['title']} (STEP)"


def post_picks(case):
    return [post_pick(p) for p in case["picks"]]


def solve(case, step_bytes=None, material=None, refine=True):
    """Solve one case through the same call the Analyze button makes.

    refine=True (the default here) always runs the mesh check, so the
    published answer does not depend on how fast the machine was; the
    Analyze button uses "auto". tools/validate3d.py also runs refine=False
    to record the first-mesh answer beside it."""
    from . import analysis3d, materials
    if step_bytes is None:
        with open(os.path.join(SAMPLES_DIR, case["file"]), "rb") as fh:
            step_bytes = fh.read()
    import time
    t0 = time.time()
    res = analysis3d.run(step_bytes, filename=case["file"],
                         material=material or materials.DEFAULT,
                         load=case["load_N"], picks=post_picks(case),
                         refine=refine)
    got = case["read"](res)
    rows = []
    for (name, ref), val in zip(case["readings"], got):
        rows.append({"name": name, "textbook_mpa": round(ref, 4),
                     "cadai_mpa": round(val, 4),
                     "error_pct": round(100.0 * (val / ref - 1.0), 2)})
    return {"rows": rows, "elapsed_s": round(time.time() - t0, 2),
            "n_elems": int(res.get("n_elems", 0)),
            "element": res.get("element"),
            "solver": res.get("linear_solver"),
            "support_note": res.get("support_note"),
            "refine_pass": bool(res.get("refine_pass")),
            "refine_mesh1_tets": res.get("refine_mesh1_tets"),
            "refine_change_pct": res.get("refine_change_pct")}, res


def load_results():
    try:
        with open(RESULTS_PATH, encoding="utf8") as fh:
            return json.load(fh)
    except Exception:
        return {}
