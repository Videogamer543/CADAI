"""Does CADAI agree with the textbook? Four closed-form cases, measured.

Written in response to a PE's review, which asked for exactly this and was
right to. Every number a solver prints is believable; the only way to know
whether it is correct is to put it next to a problem whose answer was known
before the solver existed.

The four cases are the standard ones, and each is chosen because it breaks a
different way:

  Kirsch      a hole in a plate under tension. Tests whether the mesh resolves
              a stress concentration. A coarse mesh does not fail here -- it
              quietly reports a lower peak, which is the dangerous direction.
  Cantilever  sigma = Mc/I. Tests the bending field itself, at several
              stations, so a right answer at one point cannot hide a wrong
              distribution.
  Curved beam Winkler-Bach. Tests whether curvature is handled: the neutral
              axis shifts toward the centre and the inner fibre runs ~15%
              over what a straight-beam formula predicts. A solver that got
              this wrong would be conservative on the outside and unsafe on
              the inside.
  Lame        a thick cylinder under internal pressure. Tests a load with no
              reaction and a stress gradient through a wall -- and it is the
              only one of the four where the part is held by nothing at all.

Each runs at four mesh densities, so the report shows not just the error but
which way it is moving. An answer that is 6% off and converging is a different
statement from one that is 6% off and flat.

A fifth study, the L-bracket, has no closed form on purpose: a sharp
reentrant corner is singular, and the same corner with a 1 mm and a 2 mm
fillet shows what a real (finite) answer looks like next to it. It is refined
six times on a mesh graded towards the corner.

    python tools/validate.py              everything, with plots
    python tools/validate.py --no-plots   numbers only, no matplotlib
    python tools/validate.py --case kirsch

Writes, next to the repo root:
  validation_report.md      the readable report
  validation_results.csv    every refinement level of every case: element
                            size, the stress read, the reference, % error
                            (ADDED 2026-11-30)
  validation_summary.pdf    one-page 2x2 summary figure (ADDED 2026-11-30)
  validation_*.png          one convergence plot per case
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.mesh import build_mesh                              # noqa: E402
from app.fem import solve_plane_stress                       # noqa: E402

E, NU = 69e9, 0.33
THK_MM = 6.35
THK = THK_MM / 1000.0
PPM = 4.0                       # pixels per mm in the solver's image frame
M_PER_PX = 1.0 / (PPM * 1000.0)

# Mesh densities to sweep. Not the app's presets: these are raw triangle
# targets, because a convergence study wants the element size as a continuous
# knob rather than four named rungs.
LEVELS = (4000, 9000, 18000, 34000)


def ring(cx, cy, r, n=256):
    return [(cx + r * math.cos(t), cy + r * math.sin(t))
            for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def mean_edge_mm(verts, tris):
    """Typical element edge, in millimetres -- the x axis of a convergence plot."""
    p = verts[tris]
    a = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) -
                     (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    return math.sqrt(float(a.mean()) * 4.0 / math.sqrt(3.0)) / PPM


def vm_near(res, x_px, y_px, rad_px):
    """Highest von Mises within a disc.

    The right reading for an extreme-fibre or peak-concentration check, where
    the question is "how hot does it get here". It is the WRONG reading inside
    a steep gradient -- see vm_at_radius.
    """
    p = np.asarray(res["nodes"])
    vm = np.asarray(res["von_mises"])
    d = np.hypot(p[:, 0] - x_px, p[:, 1] - y_px)
    sel = d <= rad_px
    return float(vm[sel].max()) if sel.any() else float("nan")


def vm_at_radius(res, cx_px, cy_px, r_mm, band_mm=0.35):
    """Mean von Mises on a thin ring -- a reading AT a radius, not near one.

    Written because the first Lame run came out 14% high and dead flat across
    four mesh densities, which is the signature of a measurement error rather
    than a solver one: a converging solver that is wrong gets less wrong.

    The cause was vm_near. Hoop stress through a thick wall falls by half from
    bore to outside, and a disc of radius 3 mm centred at r = 26 mm reaches
    the bore itself at r = 25, where the true value is 93 MPa against the
    86 MPa being compared against. Taking the maximum over that disc does not
    report the stress at 26 mm; it reports the stress at the hottest point the
    disc happened to touch, which was always the bore.

    Averaging a thin annulus asks the question that was meant.
    """
    p = np.asarray(res["nodes"])
    vm = np.asarray(res["von_mises"])
    d = np.hypot(p[:, 0] - cx_px, p[:, 1] - cy_px) / PPM
    sel = np.abs(d - r_mm) <= band_mm
    return float(vm[sel].mean()) if sel.any() else float("nan")


def solve(ext, holes, tgt, **kw):
    verts, tris = build_mesh(ext, holes, target_tris=tgt)
    res = solve_plane_stress(verts, tris, E=E, nu=NU, thickness=THK,
                             m_per_px=M_PER_PX, **kw)
    res["_h_mm"] = mean_edge_mm(verts, tris)
    res["_n"] = tris.shape[0]
    return res


# ===========================================================================
# 1. Kirsch - circular hole in a plate under uniaxial tension
# ===========================================================================
def case_kirsch():
    """Kt at the hole edge. Infinite-plate answer is exactly 3.

    The plate here is finite, so the honest comparison is Peterson's
    finite-width fit, which is a curve through Howland's exact solution:

        Kt_net = 3.000 - 3.140(d/w) + 3.667(d/w)^2 - 1.527(d/w)^3

    It is quoted on NET section stress, and the test of whether it has been
    transcribed correctly is its own endpoints: it gives exactly 3 as d/w goes
    to zero and exactly 2 at d/w = 1, which are the two values theory requires.
    Both forms are reported, because the "3" everyone remembers is the gross
    one and the one that is actually right here is the net one.
    """
    w_mm, L_mm, d_mm = 120.0, 360.0, 16.0
    w, L, a = w_mm * PPM, L_mm * PPM, (d_mm / 2) * PPM
    ext = [(0, 0), (L, 0), (L, w), (0, w)]
    holes = [ring(L / 2, w / 2, a)]

    dw = d_mm / w_mm
    kt_net = 3.000 - 3.140 * dw + 3.667 * dw ** 2 - 1.527 * dw ** 3
    P = 20000.0                                   # N, total pull
    s_gross = P / (w_mm * THK_MM * 1e-6)          # Pa
    s_net = P / ((w_mm - d_mm) * THK_MM * 1e-6)
    want = kt_net * s_net

    rows = []
    for tgt in LEVELS:
        r = solve(ext, holes, tgt, load_case="axial", orientation="horizontal",
                  load=P)
        # Read the rim, not the whole part: the grips at the ends carry their
        # own concentration and it is not the one being measured.
        got = vm_near(r, L / 2, w / 2, a * 1.35)
        rows.append({"h": r["_h_mm"], "n": r["_n"], "got": got,
                     "kt_gross": got / s_gross, "kt_net": got / s_net,
                     "peak_rep": r["peak_vm"],
                     "readings": [("peak at hole rim", got, want)]})
    return {
        "name": "Kirsch - hole in a plate, uniaxial tension",
        "want": want, "want_label": "Kt_net = %.3f (Peterson, d/w = %.3f)"
                                    % (kt_net, dw),
        "extra": "infinite-plate Kt = 3.000 on gross stress; "
                 "gross stress %.2f MPa, net %.2f MPa"
                 % (s_gross / 1e6, s_net / 1e6),
        "rows": rows, "unit": "MPa", "key": "got",
        "report": [("Kt on net section", "kt_net", kt_net),
                   ("Kt on gross section", "kt_gross", 3.0)],
    }


# ===========================================================================
# 2. Cantilever - sigma = Mc/I
# ===========================================================================
def case_cantilever():
    """Bending stress at four stations, not one.

    One station proves nothing: a solver with the wrong span, the wrong
    section or the wrong load can still be right somewhere by accident. Mc/I
    varies linearly along a tip-loaded cantilever, so checking the whole line
    checks the distribution.

    The root is deliberately excluded. A perfectly clamped corner is a
    singularity in elasticity -- the stress there is unbounded and refining the
    mesh makes it grow without limit, which is a property of the model, not of
    the part. See the reentrant-corner study below.
    """
    L_mm, b_mm = 300.0, 50.0
    L, b = L_mm * PPM, b_mm * PPM
    ext = [(0, 0), (L, 0), (L, b), (0, b)]
    P = 800.0
    I = THK_MM * b_mm ** 3 / 12.0 * 1e-12         # m^4
    c = (b_mm / 2) * 1e-3

    stations = (0.3, 0.45, 0.6, 0.75)
    rows = []
    for tgt in LEVELS:
        r = solve(ext, holes=[], tgt=tgt, load_case="cantilever",
                  orientation="horizontal", load=P)
        errs, got0, readings = [], None, []
        for fr in stations:
            x_m = (L_mm - fr * L_mm) * 1e-3       # distance from the free end
            want = P * x_m * c / I
            got = vm_near(r, fr * L, b, 0.03 * L)
            errs.append(100.0 * (got - want) / want)
            readings.append(("extreme fibre at %.0f%% of span" % (100 * fr),
                             got, want))
            if fr == 0.45:
                got0, want0 = got, want
        rows.append({"h": r["_h_mm"], "n": r["_n"], "got": got0,
                     "want": want0, "errs": errs, "peak_rep": r["peak_vm"],
                     "readings": readings})
    return {
        "name": "Cantilever - sigma = Mc/I",
        "want": rows[-1]["want"],
        "want_label": "Mc/I at 45%% of span = %.2f MPa" % (rows[-1]["want"]/1e6),
        "extra": "stations at %s of span; the clamped root is excluded as a "
                 "singularity" % ", ".join("%.0f%%" % (100*s) for s in stations),
        "rows": rows, "unit": "MPa", "key": "got",
        "stations": stations,
    }


# ===========================================================================
# 3. Curved beam - Winkler-Bach
# ===========================================================================
def case_curved():
    """A curved bar in pure bending. The inner fibre runs hot.

    R_n = h / ln(ro/ri) is the neutral-axis radius, which sits INSIDE the
    centroid. That offset e = R_c - R_n is what a straight-beam formula misses,
    and it is small -- 0.67 mm on a 20 mm deep section -- while its effect is
    not: it lifts the inner fibre about 15% above Mc/I and drops the outer one
    about 12% below. A solver that quietly used Mc/I would be unsafe on the
    inside of every hook and link it ever saw, by exactly that margin, and
    nothing on the screen would say so.

    The couple is applied at one end and the other is held. The section read is
    90 degrees from both, which is several section depths away -- far enough
    that how the couple was distributed over the end face stops mattering
    (Saint-Venant), which is what makes this a test of the curvature and not of
    the end condition.
    """
    ri_mm, ro_mm = 40.0, 60.0
    h_mm = ro_mm - ri_mm
    Rn = h_mm / math.log(ro_mm / ri_mm)
    Rc = 0.5 * (ri_mm + ro_mm)
    e = Rc - Rn
    A = h_mm * THK_MM
    M = 50.0                                      # N*m
    M_nmm = M * 1000.0
    want_i = M_nmm * (Rn - ri_mm) / (A * e * ri_mm) * 1e6      # Pa
    want_o = abs(M_nmm * (Rn - ro_mm) / (A * e * ro_mm)) * 1e6
    straight = M_nmm * (h_mm / 2) / (THK_MM * h_mm ** 3 / 12.0) * 1e6

    # Half annulus, with a straight leg on each end.
    #
    # The legs are not decoration. Without them the end faces sit directly
    # against the curved edges, and the disc that selects an end face to load
    # also catches a slice of the inner and outer curves -- so the "couple"
    # arrives partly as traction on a curved surface, which is not a couple at
    # all. The first run of this benchmark did exactly that and read 67% high
    # and FALLING with refinement, which is the signature of a rig that is
    # wrong rather than a solver that is imprecise: a converging solver walks
    # towards an answer, it does not walk away from one.
    #
    # A leg of 1.5 section depths puts the loaded face that far from anything
    # curved, so the disc catches the face and nothing else, and it is also
    # the Saint-Venant distance that makes the crown indifferent to how the
    # couple was distributed.
    leg = 1.5 * h_mm * PPM
    cx, cy = ro_mm * PPM + 10, leg + 10.0
    ang = np.linspace(0, math.pi, 200)
    outer = [(cx + ro_mm * PPM * math.cos(t), cy + ro_mm * PPM * math.sin(t))
             for t in ang]
    inner = [(cx + ri_mm * PPM * math.cos(t), cy + ri_mm * PPM * math.sin(t))
             for t in ang[::-1]]
    ext = ([(cx + ro_mm * PPM, cy - leg)] + outer
           + [(cx - ro_mm * PPM, cy - leg), (cx - ri_mm * PPM, cy - leg)]
           + inner + [(cx + ri_mm * PPM, cy - leg)])

    end_r = (cx + Rc * PPM, cy - leg)
    end_l = (cx - Rc * PPM, cy - leg)
    cap = (h_mm * PPM) * 0.60

    rows = []
    for tgt in LEVELS:
        picks = [{"role": "fixed", "x": end_l[0], "y": end_l[1], "r": cap},
                 {"role": "load", "x": end_r[0], "y": end_r[1], "r": cap,
                  "torque": M}]
        r = solve(ext, holes=[], tgt=tgt, load_case="cantilever",
                  orientation="horizontal", load=0.0, picks=picks)
        # Crown of the arch, 90 degrees from both ends.
        gi = vm_near(r, cx, cy + ri_mm * PPM, 0.10 * h_mm * PPM)
        go = vm_near(r, cx, cy + ro_mm * PPM, 0.10 * h_mm * PPM)
        rows.append({"h": r["_h_mm"], "n": r["_n"], "got": gi, "outer": go,
                     "peak_rep": r["peak_vm"],
                     "readings": [("inner fibre at crown", gi, want_i),
                                  ("outer fibre at crown", go, want_o)]})
    return {
        "name": "Curved beam - Winkler-Bach",
        "want": want_i,
        "want_label": "inner fibre %.2f MPa (outer %.2f); straight-beam Mc/I "
                      "would say %.2f" % (want_i/1e6, want_o/1e6, straight/1e6),
        "extra": "ri %.0f, ro %.0f mm; neutral axis at %.3f mm, centroid at "
                 "%.1f, offset e = %.3f mm" % (ri_mm, ro_mm, Rn, Rc, e),
        "rows": rows, "unit": "MPa", "key": "got",
        "second": ("outer fibre", "outer", want_o),
    }


# ===========================================================================
# 4. Lame - thick cylinder under internal pressure
# ===========================================================================
def case_lame():
    """A ring with pressure inside and nothing holding it.

    sigma_theta(r) = p ri^2/(ro^2-ri^2) (1 + ro^2/r^2)
    sigma_r(r)     = p ri^2/(ro^2-ri^2) (1 - ro^2/r^2)

    Two things are being tested at once. The first is the gradient: hoop stress
    falls by nearly half across the wall, and a solver that reported a single
    "ring stress" would be wrong everywhere except one radius.

    The second is subtler. This load is self-equilibrated -- the pressure
    pushes outward all the way round and the forces cancel exactly -- so there
    is no reaction anywhere and the stiffness matrix is singular by three rigid
    body modes. The part is held by three PINS, each constraining one
    displacement component at one node, placed where that component is not the
    direction the ring wants to grow. If the pins were taking any load, the
    numbers below would not match the closed form; that they do is the proof
    that they are not.
    """
    ri_mm, ro_mm = 25.0, 50.0
    p = 40e6                                      # Pa, internal
    k = p * ri_mm ** 2 / (ro_mm ** 2 - ri_mm ** 2)

    def hoop(r):
        return k * (1 + ro_mm ** 2 / r ** 2)

    def rad(r):
        return k * (1 - ro_mm ** 2 / r ** 2)

    def vm(r):
        a, b = hoop(r), rad(r)
        return math.sqrt(a * a - a * b + b * b)

    cx = cy = ro_mm * PPM + 10
    ext = ring(cx, cy, ro_mm * PPM, 220)
    holes = [ring(cx, cy, ri_mm * PPM, 180)]

    # Three pins: y at the two ends of a horizontal diameter kills drift in y
    # and the spin; x at the top kills drift in x. None of the three resists
    # the radial growth that pressure causes, which is the whole point.
    pins = [{"role": "pin", "x": cx + ro_mm * PPM, "y": cy, "r": 1, "dofs": "y"},
            {"role": "pin", "x": cx - ro_mm * PPM, "y": cy, "r": 1, "dofs": "y"},
            {"role": "pin", "x": cx, "y": cy + ro_mm * PPM, "r": 1, "dofs": "x"}]
    load = [{"role": "load", "x": cx, "y": cy, "r": ri_mm * PPM * 1.08,
             "pressure": p}]

    radii = (ri_mm * 1.04, 0.5 * (ri_mm + ro_mm), ro_mm * 0.96)
    rows = []
    for tgt in LEVELS:
        r = solve(ext, holes, tgt, load_case="cantilever",
                  orientation="horizontal", load=0.0, picks=pins + load)
        # Read on a thin ring at each radius, not in a disc around a point:
        # the hoop stress halves across this wall and a disc samples the
        # gradient instead of the station. See vm_at_radius.
        prof = [vm_at_radius(r, cx, cy, rr) for rr in radii]
        rows.append({"h": r["_h_mm"], "n": r["_n"], "got": prof[0],
                     "prof": prof, "peak_rep": r["peak_vm"],
                     "readings": [("von Mises at r = %.1f mm" % rr, g, vm(rr))
                                  for rr, g in zip(radii, prof)]})
    return {
        "name": "Lame - thick cylinder, internal pressure",
        "want": vm(radii[0]),
        "want_label": "von Mises at r = %.1f mm is %.2f MPa"
                      % (radii[0], vm(radii[0]) / 1e6),
        "extra": "ri %.0f, ro %.0f mm, p = %.0f MPa; hoop runs %.1f MPa at the "
                 "bore to %.1f at the outside"
                 % (ri_mm, ro_mm, p / 1e6, hoop(ri_mm) / 1e6, hoop(ro_mm) / 1e6),
        "rows": rows, "unit": "MPa", "key": "got",
        "profile": [(rr, vm(rr)) for rr in radii],
    }


# ===========================================================================
# 5. L-bracket - sharp reentrant corner vs 1 mm and 2 mm fillets
# ===========================================================================
#
# CHANGED 2026-11-30: replaces the earlier four-level sharp-corner check.
#
# A sharp inside corner has no right answer, and that is the point. Linear
# elasticity there gives stress ~ r^(lambda - 1) with lambda ~ 0.544 for a
# 270-degree wedge, unbounded at the corner itself, so every refinement finds
# a bigger number and the node value is a property of the mesh, not the part.
# Two honest readings sit beside it:
#   * the stress at a FIXED distance (1 mm) from the corner, which converges,
#     because at any finite distance the field is finite;
#   * the same corner with a real fillet (1 mm, 2 mm), whose peak is finite
#     and does converge -- the number a designer should actually use.
#
# Uniform refinement cannot do this study: resolving a 1 mm fillet needs
# elements of a few hundredths of a millimetre at the corner, which over a
# 120 mm bracket would be millions of triangles. The mesh is GRADED instead:
# element size h_c at the corner, growing linearly with distance (BRACKET_GROW
# per mm) up to BRACKET_H_FAR. The x axis for this study is therefore the
# element size MEASURED at the corner, the size that governs the answer.

BRACKET_A_MM = 120.0          # arm length (outside)
BRACKET_T_MM = 36.0           # arm width
BRACKET_P = 600.0             # N, transverse load on the free arm's end
BRACKET_FILLETS = (0.0, 1.0, 2.0)
# Corner element sizes, halving: six levels (the request was at least five).
BRACKET_H = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
BRACKET_GROW = 0.20           # mm of element size per mm of distance
BRACKET_H_FAR = 3.0           # mm, cap in open stock
PROBE_MM = 1.0                # the fixed-distance reading on the sharp corner
# Williams (1952): at a 270-degree reentrant corner the stress grows as
# r^(lambda - 1), lambda = 0.5445 for the symmetric mode. So on a log-log plot
# of corner peak against element size the slope should approach -(1 - lambda).
WILLIAMS_SLOPE = -(1.0 - 0.5445)


def singular_slope(rows):
    """Log-log slope of corner peak vs element size over the finest three
    levels, for comparison with WILLIAMS_SLOPE."""
    h = np.log([r["h"] for r in rows[-3:]])
    g = np.log([r["got"] for r in rows[-3:]])
    return float(np.polyfit(h, g, 1)[0])


def _l_outline(r_fillet, h_c):
    """L outline in solver pixels. Inside corner at (t, t); material is
    x < t or y < t. A fillet replaces the corner by a quarter arc of radius r
    centred at (t + r, t + r). The arc is cut into segments about h_c long
    (at least 2), so geometry and mesh refine together, as they do in any
    straight-sided finite-element model."""
    a, t = BRACKET_A_MM * PPM, BRACKET_T_MM * PPM
    if r_fillet <= 0:
        return ([(0, 0), (a, 0), (a, t), (t, t), (t, a), (0, a)],
                np.array([[t, t]]))
    r = r_fillet * PPM
    n = max(2, int(math.ceil((0.5 * math.pi * r_fillet) / h_c)))
    cx = cy = t + r
    arc = [(cx + r * math.cos(th), cy + r * math.sin(th))
           for th in np.linspace(1.5 * math.pi, math.pi, n + 1)]
    focus = np.array([(cx + r * math.cos(th), cy + r * math.sin(th))
                      for th in np.linspace(1.5 * math.pi, math.pi, 64)])
    return ([(0, 0), (a, 0), (a, t)] + arc + [(t, a), (0, a)]), focus


def _graded_mesh(ext, focus_px, h_c_mm):
    """Triangle mesh with edge ~ h_c at `focus_px` (the corner, or the
    fillet arc), growing linearly away from it. Same Triangle library and
    30-degree quality bound as app/mesh.py; refined by per-triangle area caps
    until every triangle meets its local target."""
    import triangle as tr
    n = len(ext)
    A = {"vertices": np.asarray(ext, np.float64),
         "segments": np.array([[i, (i + 1) % n] for i in range(n)], np.int32)}
    k = math.sqrt(3.0) / 4.0
    h_far = BRACKET_H_FAR * PPM
    B = tr.triangulate(A, "pq30a%gD" % (k * h_far ** 2))
    v, tt = np.asarray(B["vertices"]), np.asarray(B["triangles"])
    for _ in range(30):
        p = v[tt]
        c = p.mean(axis=1)
        d = np.full(len(c), np.inf)
        for f in focus_px:
            d = np.minimum(d, np.hypot(c[:, 0] - f[0], c[:, 1] - f[1]))
        h = np.minimum(h_far, (h_c_mm + BRACKET_GROW * d / PPM) * PPM)
        area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
        cap = k * h ** 2
        over = area > 1.05 * cap
        if not over.any():
            break
        caps = np.where(over, cap, -1.0)
        B = tr.triangulate({"vertices": v, "triangles": tt,
                            "segments": np.asarray(B.get("segments", A["segments"])),
                            "triangle_max_area": caps.reshape(-1, 1)},
                           "prq30aD")
        v, tt = np.asarray(B["vertices"]), np.asarray(B["triangles"])
    return v, tt


def _edge_near_mm(v, tt, focus_px, within_px):
    """Mean edge length (mm) of the triangles whose centroid lies within
    `within_px` of the focus -- the element size AT the corner."""
    c = v[tt].mean(axis=1)
    d = np.full(len(c), np.inf)
    for f in focus_px:
        d = np.minimum(d, np.hypot(c[:, 0] - f[0], c[:, 1] - f[1]))
    sel = tt[d <= within_px]
    if not len(sel):
        sel = tt[np.argsort(d)[:20]]
    e = np.concatenate([np.hypot(*(v[sel[:, i]] - v[sel[:, j]]).T)
                        for i, j in ((0, 1), (1, 2), (2, 0))])
    return float(e.mean()) / PPM


def _interp_at(v, tt, field, x, y):
    """Linear interpolation of a nodal field at one point (barycentric)."""
    p = v[tt]
    x0, y0 = p[:, 0, 0], p[:, 0, 1]
    d1 = p[:, 1] - p[:, 0]
    d2 = p[:, 2] - p[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        l1 = ((x - x0) * d2[:, 1] - (y - y0) * d2[:, 0]) / det
        l2 = ((y - y0) * d1[:, 0] - (x - x0) * d1[:, 1]) / det
    l0 = 1.0 - l1 - l2
    tol = -1e-9
    hit = np.where((l0 >= tol) & (l1 >= tol) & (l2 >= tol))[0]
    if not len(hit):
        return float("nan")
    i = hit[0]
    f = np.asarray(field)[tt[i]]
    return float(l0[i] * f[0] + l1[i] * f[1] + l2[i] * f[2])


def case_lbracket():
    a, t = BRACKET_A_MM * PPM, BRACKET_T_MM * PPM
    corner = (t, t)
    # Probe on the bisector INTO the material. The material of the L occupies
    # 270 degrees round the corner, centred on the (-1, -1) direction.
    probe = (t - PROBE_MM * PPM / math.sqrt(2.0),
             t - PROBE_MM * PPM / math.sqrt(2.0))
    picks = [{"role": "fixed", "x": t / 2, "y": a, "r": 0.55 * t},
             {"role": "load", "x": a, "y": t / 2, "r": 0.55 * t,
              "fx": 0.0, "fy": BRACKET_P}]
    variants = []
    for rf in BRACKET_FILLETS:
        rows = []
        for hc in BRACKET_H:
            ext, focus = _l_outline(rf, hc)
            v, tt = _graded_mesh(ext, focus, hc)
            res = solve_plane_stress(v, tt, E=E, nu=NU, thickness=THK,
                                     m_per_px=M_PER_PX, load_case="cantilever",
                                     orientation="horizontal", load=0.0,
                                     picks=[dict(q) for q in picks])
            vm = np.asarray(res["von_mises"], float)
            if vm.size != len(v):
                raise RuntimeError("solver returned %d nodal values for %d "
                                   "mesh nodes" % (vm.size, len(v)))
            # Peak in the corner region: within 5 mm of the corner point.
            # Far from the grips, so their own concentrations never enter.
            near = np.hypot(v[:, 0] - corner[0], v[:, 1] - corner[1]) \
                <= (5.0 + rf) * PPM
            row = {"h": _edge_near_mm(v, tt, focus, max(2.0 * hc, 0.05) * PPM),
                   "h_target": hc, "n": int(tt.shape[0]),
                   "got": float(vm[near].max()), "peak_rep": res["peak_vm"]}
            if rf == 0:
                row["at_probe"] = _interp_at(v, tt, vm, *probe)
            rows.append(row)
        variants.append({"r": rf, "rows": rows,
                         "label": "sharp corner" if rf == 0
                         else "%g mm fillet" % rf})
    return {"name": "L-bracket - sharp reentrant corner vs fillets",
            "variants": variants, "singular": True,
            "rows": variants[0]["rows"]}


# ===========================================================================
CASES = {"kirsch": case_kirsch, "cantilever": case_cantilever,
         "curved": case_curved, "lame": case_lame, "lbracket": case_lbracket}
ALIASES = {"corner": "lbracket"}          # the study's old name
BENCHMARKS = ("kirsch", "cantilever", "curved", "lame")


def plot(case, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if case.get("variants"):
        fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=140)
        for var, col in zip(case["variants"], ("#dc2626", "#2563eb", "#059669")):
            ax.plot([r["h"] for r in var["rows"]],
                    [r["got"] / 1e6 for r in var["rows"]], "o-", color=col,
                    label=var["label"] + " (peak)")
        sharp = case["variants"][0]["rows"]
        ax.plot([r["h"] for r in sharp], [r["at_probe"] / 1e6 for r in sharp],
                "s--", color="#6b7280", label="sharp, %g mm from corner" % PROBE_MM)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("element size at the corner (mm)")
        ax.set_ylabel("von Mises (MPa)")
        ax.set_title(case["name"], fontsize=9)
        ax.grid(alpha=.25, which="both")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return
    rows = case["rows"]
    h = [r["h"] for r in rows]
    g = [r["got"] / 1e6 for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=140)
    ax.plot(h, g, "o-", color="#d97706", label="CADAI", zorder=3)
    if not case.get("singular"):
        ax.axhline(case["want"] / 1e6, color="#2563eb", ls="--",
                   label="closed form")
    ax.set_xlabel("mean element edge (mm)")
    ax.set_ylabel("stress (MPa)")
    ax.set_title(case["name"], fontsize=9)
    ax.invert_xaxis()
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ===========================================================================
# CSV and one-page summary -- ADDED 2026-11-30
# ===========================================================================
CSV_FIELDS = ["case", "variant", "level", "elements", "element_size_mm",
              "element_size_measure", "quantity", "cadai_mpa", "reference_mpa",
              "error_pct"]


def csv_rows(key, case):
    """Every refinement level of one case, one row per reading.

    Benchmarks: element size is the mean edge of the whole (uniform) mesh;
    one row per closed-form reading, plus the solver's own whole-part reported
    peak, which has no reference. L-bracket: element size is the mean edge AT
    the corner (graded mesh); the peak near the corner for each variant, and
    the stress 1 mm from the sharp corner. No closed form exists for the
    bracket, so its reference and error columns are empty.
    """
    out = []

    def row(variant, lvl, r, measure, qty, val, ref=None):
        err = "" if ref is None else round(100.0 * (val - ref) / ref, 4)
        out.append({"case": key, "variant": variant, "level": lvl,
                    "elements": r["n"], "element_size_mm": round(r["h"], 5),
                    "element_size_measure": measure, "quantity": qty,
                    "cadai_mpa": round(val / 1e6, 5),
                    "reference_mpa": "" if ref is None else round(ref / 1e6, 5),
                    "error_pct": err})

    if case.get("variants"):
        for var in case["variants"]:
            for lvl, r in enumerate(var["rows"], 1):
                m = "mean edge at the corner"
                row(var["label"], lvl, r, m, "peak von Mises near the corner",
                    r["got"])
                if "at_probe" in r:
                    row(var["label"], lvl, r, m,
                        "von Mises %g mm from the corner" % PROBE_MM,
                        r["at_probe"])
        return out
    for lvl, r in enumerate(case["rows"], 1):
        m = "mean edge, whole mesh"
        for qty, val, ref in r.get("readings", []):
            row("", lvl, r, m, qty, val, ref)
        if "peak_rep" in r:
            row("", lvl, r, m, "reported peak von Mises (whole part)",
                r["peak_rep"])
    return out


def write_csv(results, path):
    rows = []
    for key, case in results.items():
        rows += csv_rows(key, case)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def summary_figure(results, path):
    """One page, 2 x 2:
      A  |error| vs element size, the four benchmarks, log-log
      B  sharp-corner peak vs element size
      C  filleted peaks vs element size
      D  stress 1 mm from the sharp corner vs element size
      E  (strip below) the website's 3D results for the four textbook parts
    Panels whose case was not run say so rather than vanishing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # CHANGED 2026-11-30: a third, short row under the 2 x 2 holds the
    # website's own results for the four textbook parts (3D solid path), so
    # the page shows both the 2D solver study and what a user of the app gets.
    fig = plt.figure(figsize=(8.5, 11.0), dpi=150)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.66],
                          hspace=0.42, wspace=0.30)
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    axT = fig.add_subplot(gs[2, :])
    axs = np.array([[axA, axB], [axC, axD]])
    fig.suptitle("CADAI: convergence and validation", fontsize=13, y=0.985)

    # A -- benchmark error, log-log. The primary reading of each case.
    labels = {"kirsch": "Kirsch: peak at hole rim",
              "cantilever": "Cantilever: Mc/I at 45% of span",
              "curved": "Curved beam: inner fibre",
              "lame": "Lamé: bore (r = 26 mm)"}
    marks = {"kirsch": "o", "cantilever": "s", "curved": "^", "lame": "D"}
    hs_all = []
    for key in BENCHMARKS:
        case = results.get(key)
        if not case:
            continue
        h = np.array([r["h"] for r in case["rows"]])
        e = np.array([abs(100.0 * (r["got"] - r.get("want", case["want"]))
                          / r.get("want", case["want"])) for r in case["rows"]])
        # An exact hit (|error| < 0.01%) is drawn on the 0.01% floor so it
        # stays on a log axis; the floor is labelled on the plot.
        e = np.maximum(e, 0.01)
        axA.loglog(h, e, marker=marks[key], label=labels[key])
        hs_all += list(h)
    if hs_all:
        # No slope guide: every benchmark is already within about 1% at the
        # coarsest mesh, so these curves show the floor of the reading, not
        # an asymptotic rate -- a guide line would invite the wrong reading.
        axA.set_ylim(0.007, 20)
        axA.axhline(0.01, color="#9ca3af", lw=0.8, ls=":")
        axA.text(0.98, 0.012, "<= 0.01%", transform=axA.get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=7, color="#6b7280")
        axA.invert_xaxis()
        axA.legend(fontsize=7, loc="upper right")
    else:
        axA.text(0.5, 0.5, "benchmarks not run", ha="center",
                 transform=axA.transAxes)
    axA.set_xlabel("element size, mean edge (mm)")
    axA.set_ylabel("|error| vs closed form (%)")
    axA.set_title("A  Benchmark error vs element size", fontsize=10,
                  loc="left")
    axA.grid(alpha=.3, which="both")

    br = results.get("lbracket")
    for ax, title in ((axB, "B  Sharp corner: peak stress"),
                      (axC, "C  Filleted corner: peak stress"),
                      (axD, "D  Sharp corner: stress %g mm away" % PROBE_MM)):
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xscale("log")
        ax.set_xlabel("element size at the corner (mm)")
        ax.set_ylabel("von Mises (MPa)")
        ax.grid(alpha=.3, which="both")
        if not br:
            ax.text(0.5, 0.5, "L-bracket not run", ha="center",
                    transform=ax.transAxes)
    if br:
        sharp = br["variants"][0]["rows"]
        h = [r["h"] for r in sharp]
        pk = [r["got"] / 1e6 for r in sharp]
        axB.plot(h, pk, "o-", color="#dc2626")
        axB.annotate("+%.0f%% from coarsest to finest: no limit.\n"
                     "log-log slope %.2f (finest 3 levels);\n"
                     "Williams singularity theory: %.3f"
                     % (100 * (pk[-1] / pk[0] - 1), singular_slope(sharp),
                        WILLIAMS_SLOPE),
                     xy=(h[-1], pk[-1]), xytext=(0.04, 0.74),
                     textcoords="axes fraction", fontsize=8)
        for var, col in zip(br["variants"][1:], ("#2563eb", "#059669")):
            hv = [r["h"] for r in var["rows"]]
            pv = [r["got"] / 1e6 for r in var["rows"]]
            ch = 100.0 * (pv[-1] / pv[-2] - 1.0)
            axC.plot(hv, pv, "o-", color=col,
                     label="%s: %.1f MPa (last step %+.2f%%)"
                     % (var["label"], pv[-1], ch))
        axC.legend(fontsize=7, loc="center right")
        d = [r["at_probe"] / 1e6 for r in sharp]
        axD.plot(h, d, "s-", color="#6b7280")
        axD.annotate("finest %.1f MPa, last step %+.2f%%"
                     % (d[-1], 100.0 * (d[-1] / d[-2] - 1.0)),
                     xy=(h[-1], d[-1]), xytext=(0.04, 0.85),
                     textcoords="axes fraction", fontsize=8)
        for ax in (axB, axC, axD):
            ax.invert_xaxis()
    # Plain numbers on the log axes rather than powers of ten.
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    for ax in axs.ravel():
        lo, hi = sorted(ax.get_xlim())
        ticks = [t for t in (0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5)
                 if lo <= t <= hi]
        if ticks:
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
    axA.yaxis.set_major_formatter(ScalarFormatter())

    _website_table(axT)

    fig.text(0.5, 0.012,
             "2D plane stress, quadratic (P2) triangles, E = %.0f GPa, nu = %.2f, "
             "t = %.2f mm. Benchmarks: uniform meshes, x = mean edge.\n"
             "L-bracket (%g mm arms, %g mm wide, %g N on the free arm): meshes "
             "graded towards the corner, x = element size measured at the corner."
             % (E / 1e9, NU, THK_MM, BRACKET_A_MM, BRACKET_T_MM, BRACKET_P),
             ha="center", fontsize=7, color="#374151")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.06)
    fig.savefig(path)
    plt.close(fig)


def _website_table(ax):
    """E -- the four textbook parts as the website solves them (3D solid,
    STEP in), from data/samples/textbook_results.json, which
    tools/validate3d.py writes and the app's Textbook answers tab shows.
    Verified on the live site 2026-11-30: every value reproduced exactly."""
    ax.axis("off")
    ax.set_title("E  Website (3D solid, STEP in): the four textbook parts",
                 fontsize=10, loc="left")
    try:
        from app import textbook
        saved = textbook.load_results()
    except Exception:
        saved = {}
    cases = saved.get("cases") or {}
    if not cases:
        ax.text(0.5, 0.5, "no saved 3D results -- run tools/validate3d.py",
                ha="center", va="center", transform=ax.transAxes)
        return
    titles = {c["key"]: c["title"] for c in textbook.CASES}
    rows = []
    for key in ("kirsch", "cantilever", "curved", "lame"):
        summ = cases.get(key)
        if not summ:
            continue
        for i, r in enumerate(summ["rows"]):
            rows.append([titles.get(key, key) if i == 0 else "", r["name"],
                         "%.2f" % r["textbook_mpa"], "%.2f" % r["cadai_mpa"],
                         "%+.2f%%" % r["error_pct"]])
    tb = ax.table(cellText=rows,
                  colLabels=["Part", "Reading", "Textbook (MPa)",
                             "CADAI 3D (MPa)", "Difference"],
                  colWidths=[0.27, 0.36, 0.12, 0.13, 0.12],
                  cellLoc="left", colLoc="left", loc="upper center",
                  bbox=[0.0, 0.22, 1.0, 0.76])
    tb.auto_set_font_size(False)
    tb.set_fontsize(7)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor("#f3f4f6")
            cell.set_text_props(weight="bold")
        if c >= 2:
            cell.set_text_props(ha="right")
            cell._loc = "right"
    ax.text(0.0, 0.0,
            "Mean |difference| %.2f%%, worst %.2f%% (solved %s). These are the "
            "parts in the app's sample list and its Textbook answers tab; "
            "sizes differ from the 2D study above, so the numbers are not "
            "meant to be equal." % (saved.get("mean_abs_error_pct", 0),
                                    saved.get("worst_abs_error_pct", 0),
                                    saved.get("generated", "?")),
            transform=ax.transAxes, fontsize=7, color="#374151", va="bottom",
            wrap=True)


def main():
    ap = argparse.ArgumentParser(prog="validate")
    ap.add_argument("--case", default="all")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--csv", default=os.path.join(ROOT, "validation_results.csv"))
    ap.add_argument("--pdf", default=os.path.join(ROOT, "validation_summary.pdf"))
    args = ap.parse_args()

    names = list(CASES) if args.case == "all" else \
        [ALIASES.get(args.case, args.case)]
    results = {}
    out = ["# CADAI verification against closed-form solutions", "",
           "Material E = %.0f GPa, nu = %.2f, plate thickness %.2f mm. Each "
           "case is run at four mesh densities so the trend is visible, not "
           "just the error." % (E / 1e9, NU, THK_MM), ""]
    print()
    worst = []
    for n in names:
        case = CASES[n]()
        results[n] = case
        print("=" * 74)
        print(case["name"])
        out.append("## " + case["name"])
        out.append("")
        if case.get("extra"):
            print("  " + case["extra"])
            out.append(case["extra"] + "")
            out.append("")
        if case.get("variants"):
            for var in case["variants"]:
                sharp = var["r"] == 0
                print("  %s" % var["label"])
                out.append("**%s**" % var["label"])
                out.append("")
                hdr = "  %-11s %8s %14s" % ("corner h mm", "elems", "peak MPa")
                md = "| element size at corner (mm) | elements | peak near corner (MPa) |"
                sep = "|---|---|---|"
                if sharp:
                    hdr += " %16s" % ("%g mm away MPa" % PROBE_MM)
                    md += " %g mm from corner (MPa) |" % PROBE_MM
                    sep += "---|"
                print(hdr)
                out += [md, sep]
                for r in var["rows"]:
                    line = "  %-11.4f %8d %14.2f" % (r["h"], r["n"], r["got"] / 1e6)
                    mdl = "| %.4f | %d | %.2f |" % (r["h"], r["n"], r["got"] / 1e6)
                    if sharp:
                        line += " %16.2f" % (r["at_probe"] / 1e6)
                        mdl += " %.2f |" % (r["at_probe"] / 1e6)
                    print(line)
                    out.append(mdl)
                rr = var["rows"]
                grow = 100.0 * (rr[-1]["got"] / rr[0]["got"] - 1.0)
                last = 100.0 * (rr[-1]["got"] / rr[-2]["got"] - 1.0)
                if sharp:
                    pl = 100.0 * (rr[-1]["at_probe"] / rr[-2]["at_probe"] - 1.0)
                    msg = ("corner peak rose %+.0f%% over the refinement and "
                           "keeps rising (last step %+.1f%%; log-log slope "
                           "%.2f against Williams' %.3f): a singularity. "
                           "The reading %g mm away moved %+.2f%% on the last "
                           "step: that one is a number."
                           % (grow, last, singular_slope(rr), WILLIAMS_SLOPE,
                              PROBE_MM, pl))
                else:
                    msg = ("peak moved %+.2f%% on the last step: converged, "
                           "a real finite answer." % last)
                print("  " + msg + "\n")
                out += ["", msg, ""]
            if not args.no_plots:
                png = os.path.join(ROOT, "validation_%s.png" % n)
                try:
                    plot(case, png)
                    out.append("![convergence](%s)" % os.path.basename(png))
                    out.append("")
                except Exception as ex:
                    print("  (no plot: %s)" % ex)
            continue

        print("  closed form: " + case["want_label"])
        out.append("**Closed form:** " + case["want_label"])
        out.append("")
        print()
        print("  %-9s %8s %12s %12s %9s" %
              ("edge mm", "elems", "CADAI", "closed form", "error"))
        out.append("| edge (mm) | elements | CADAI | closed form | error |")
        out.append("|---|---|---|---|---|")
        for r in case["rows"]:
            want = r.get("want", case["want"])
            err = 100.0 * (r["got"] - want) / want
            print("  %-9.3f %8d %9.2f %s %9.2f %s %+8.1f%%"
                  % (r["h"], r["n"], r["got"] / 1e6, case["unit"],
                     want / 1e6, case["unit"], err))
            out.append("| %.3f | %d | %.2f %s | %.2f %s | %+.1f%% |"
                       % (r["h"], r["n"], r["got"] / 1e6, case["unit"],
                          want / 1e6, case["unit"], err))
        fin = case["rows"][-1]
        want = fin.get("want", case["want"])
        err = 100.0 * (fin["got"] - want) / want
        worst.append((case["name"], err))
        out.append("")

        if case.get("report"):
            print()
            for label, key, target in case["report"]:
                v = fin[key]
                print("  %-22s %7.3f   (theory %.3f, %+.1f%%)"
                      % (label, v, target, 100.0 * (v - target) / target))
                out.append("- %s: **%.3f** against %.3f (%+.1f%%)"
                           % (label, v, target, 100.0 * (v - target) / target))
            out.append("")
        if case.get("second"):
            label, key, target = case["second"]
            v = fin[key]
            print("  %-22s %7.2f MPa (theory %.2f, %+.1f%%)"
                  % (label, v / 1e6, target / 1e6,
                     100.0 * (v - target) / target))
            out.append("- %s: **%.2f MPa** against %.2f (%+.1f%%)"
                       % (label, v / 1e6, target / 1e6,
                          100.0 * (v - target) / target))
            out.append("")
        if case.get("profile"):
            print()
            print("  through the wall, finest mesh:")
            out.append("Through the wall, finest mesh:")
            out.append("")
            out.append("| radius (mm) | CADAI | Lame |")
            out.append("|---|---|---|")
            for (rr, wv), gv in zip(case["profile"], fin["prof"]):
                print("    r = %5.1f mm   CADAI %7.2f   Lame %7.2f  (%+.1f%%)"
                      % (rr, gv / 1e6, wv / 1e6, 100.0 * (gv - wv) / wv))
                out.append("| %.1f | %.2f MPa | %.2f MPa |"
                           % (rr, gv / 1e6, wv / 1e6))
            out.append("")
        if case.get("stations"):
            print()
            print("  along the span, finest mesh: %s"
                  % ", ".join("%+.1f%%" % e for e in fin["errs"]))
            out.append("Error at %s of span: %s"
                       % (", ".join("%.0f%%" % (100 * s)
                                    for s in case["stations"]),
                          ", ".join("%+.1f%%" % e for e in fin["errs"])))
            out.append("")

        if not args.no_plots:
            png = os.path.join(ROOT, "validation_%s.png" % n)
            try:
                plot(case, png)
                out.append("![convergence](%s)" % os.path.basename(png))
                out.append("")
            except Exception as ex:
                print("  (no plot: %s)" % ex)
        print()

    if worst:
        print("=" * 74)
        print("  SUMMARY, finest mesh")
        out.append("## Summary, finest mesh")
        out.append("")
        for name, err in worst:
            print("  %-46.46s %+7.1f%%" % (name, err))
            out.append("- %s: **%+.1f%%**" % (name, err))
        out.append("")

    dest = os.path.join(ROOT, "validation_report.md")
    with open(dest, "w") as fh:
        fh.write("\n".join(out))
    print("\n  wrote %s" % os.path.relpath(dest, ROOT))
    nrows = write_csv(results, args.csv)
    print("  wrote %s (%d rows)" % (os.path.relpath(args.csv, ROOT), nrows))
    if not args.no_plots:
        try:
            summary_figure(results, args.pdf)
            print("  wrote %s" % os.path.relpath(args.pdf, ROOT))
        except Exception as ex:
            print("  (no summary figure: %s)" % ex)
    return 0


if __name__ == "__main__":
    sys.exit(main())
