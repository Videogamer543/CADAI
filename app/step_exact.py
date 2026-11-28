"""
Exact plate outline straight from a STEP file -- no tessellation, no raster.

ADDED 2026-11-28. Replaces app/step3d.silhouette_png for STEP files.

What it replaced, and why
-------------------------
Pocketing works on a flat outline of a plate. For a STEP file that outline
used to be made by tessellating the solid into ~150k display triangles,
projecting them, rasterising the result at 16 px/mm and tracing contours back
out of the picture. Two problems, both measured:

  * Accuracy. Every circle came back as a traced polygon, and the app-level
    validation error (2.31% mean, 5.25% worst) was loosest on exactly the
    curved cases -- the fingerprint of curve recovery, not physics.
  * Time. On a 300 x 100 plate with 28 holes, the tessellation that fed the
    silhouette took 14.2 s of a 19.4 s analysis.

What this does instead
----------------------
Opens the STEP with OpenCASCADE (through gmsh), finds the plate's two big
parallel faces, and CUTS THE SOLID at mid-thickness with a plane. The cut is a
B-rep face whose edges are the CAD's own curves: a bore comes back as a
`Circle` with its true radius (tested: 5.000000000 mm at every sample) in
about 20 ms. Those curves are then sampled to a stated chord tolerance, so the
only geometric error left is one this module chooses and reports.

Runs as a subprocess for the same reason every other gmsh caller here does:
gmsh is not thread-safe and keeps global state.

    python -m app.step_exact <step_path>      -> JSON on stdout
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

# Chord tolerance for turning an arc into straight segments: the largest gap
# allowed between the true curve and the polygon, in mm. 0.1% of the radius,
# capped at 5 microns. On a #10 clearance hole (r = 2.4 mm) that is 2.4 um and
# about 75 segments; on a 28 mm lightening hole, 5 um and about 110.
CHORD_REL = 1e-3
CHORD_MAX_MM = 0.005

# A part is a "plate" when its thickness is under this fraction of its
# in-plane size. Same threshold app/step3d.measure_thickness uses.
PLATE_RATIO = 0.18

# Prismatic check: cut again at these fractions of the thickness and compare
# areas with the mid cut. A difference over PRISM_TOL means chamfers,
# counterbores or blind pockets -- the 2D outline is then approximate.
PRISM_LEVELS = (0.2, 0.8)
PRISM_TOL = 0.01


# ---------------------------------------------------------------- worker ---

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _plane_faces(gmsh):
    """[(tag, normal, area, centroid)] for every planar face."""
    out = []
    for _, tag in gmsh.model.getEntities(2):
        if gmsh.model.getType(2, tag) != "Plane":
            continue
        lo, hi = gmsh.model.getParametrizationBounds(2, tag)
        uv = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0]
        n = _unit(gmsh.model.getNormal(tag, uv))
        area = float(gmsh.model.occ.getMass(2, tag))
        c = np.asarray(gmsh.model.occ.getCenterOfMass(2, tag), float)
        out.append((tag, n, area, c))
    return out


def _section(gmsh, vols, origin, n, U, V, half):
    """Cut the solid with the plane through `origin` normal to `n`.
    Returns [(surface_tag, area)] of the cut faces (largest first)."""
    occ = gmsh.model.occ
    pts = [origin + half * (su * U + sv * V)
           for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    p = [occ.addPoint(*q) for q in pts]
    lines = [occ.addLine(p[i], p[(i + 1) % 4]) for i in range(4)]
    loop = occ.addCurveLoop(lines)
    rect = occ.addPlaneSurface([loop])
    out, _ = occ.intersect(vols, [(2, rect)], removeObject=False,
                           removeTool=True)
    occ.synchronize()
    faces = [(t, float(occ.getMass(2, t))) for d, t in out if d == 2]
    faces.sort(key=lambda x: -x[1])
    return faces


def _sample_curve(gmsh, ctag):
    """Points along one B-rep curve, chord error <= tolerance. Returns
    (points (k,3), type, radius or None). Lines give their two ends."""
    typ = gmsh.model.getType(1, abs(ctag))
    lo, hi = gmsh.model.getParametrizationBounds(1, abs(ctag))
    lo, hi = float(lo[0]), float(hi[0])
    if typ == "Line":
        P = np.asarray(gmsh.model.getValue(1, abs(ctag), [lo, hi]),
                       float).reshape(-1, 3)
        return P, typ, None
    # Probe curvature and length, then pick a segment count that keeps the
    # sagitta (chord error) under tolerance: s = L_seg^2 * k / 8.
    ts = np.linspace(lo, hi, 65)
    P = np.asarray(gmsh.model.getValue(1, abs(ctag), list(ts)),
                   float).reshape(-1, 3)
    length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    try:
        k = np.abs(np.asarray(gmsh.model.getCurvature(1, abs(ctag),
                                                      list(ts)), float))
        kmax = float(k.max())
    except Exception:
        kmax = 0.0
    if kmax <= 1e-12:
        return P[[0, -1]], typ, None
    r = 1.0 / kmax
    tol = min(CHORD_MAX_MM, CHORD_REL * r)
    seg = math.sqrt(8.0 * tol / kmax)
    nseg = int(np.clip(math.ceil(length / seg), 8, 4000))
    ts = np.linspace(lo, hi, nseg + 1)
    P = np.asarray(gmsh.model.getValue(1, abs(ctag), list(ts)),
                   float).reshape(-1, 3)
    return P, typ, r


def _loop_points(gmsh, curve_tags):
    """Chain the curves of one loop into a closed point ring (k,3)."""
    pieces = [_sample_curve(gmsh, c) for c in curve_tags]
    ring = []
    for P, _, _ in pieces:
        P = P.copy()
        if ring:
            end = ring[-1]
            # orient each piece so it starts where the last one ended
            if np.linalg.norm(P[-1] - end) < np.linalg.norm(P[0] - end):
                P = P[::-1]
            if np.linalg.norm(P[0] - end) < 1e-6:
                P = P[1:]
        elif len(pieces) > 1:
            nxt = pieces[1][0]
            dmin = lambda q: min(np.linalg.norm(q - nxt[0]),
                                 np.linalg.norm(q - nxt[-1]))
            if dmin(P[0]) < dmin(P[-1]):
                P = P[::-1]
        ring.extend(list(P))
    ring = np.asarray(ring, float)
    if len(ring) > 2 and np.linalg.norm(ring[0] - ring[-1]) < 1e-6:
        ring = ring[:-1]
    stats = {}
    for _, typ, r in pieces:
        stats[typ] = stats.get(typ, 0) + 1
    return ring, stats


def _loops_of(gmsh, stag):
    """[[curve tags]] per boundary loop of a surface."""
    try:
        _loop_tags, curves = gmsh.model.occ.getCurveLoops(stag)
        loops = [list(map(int, c)) for c in curves]
        if loops:
            return loops
    except Exception:
        pass
    # Fallback: chain boundary curves by shared end points.
    bnd = [abs(t) for _, t in gmsh.model.getBoundary([(2, stag)],
                                                     oriented=False)]
    ends = {}
    for c in bnd:
        pts = gmsh.model.getBoundary([(1, c)], oriented=False)
        ends[c] = tuple(sorted(abs(t) for _, t in pts))
    loops, left = [], set(bnd)
    while left:
        c = left.pop()
        loop = [c]
        grow = True
        while grow:
            grow = False
            tail = set(ends[loop[-1]])
            for d in list(left):
                if tail & set(ends[d]):
                    loop.append(d)
                    left.discard(d)
                    grow = True
                    break
        loops.append(loop)
    return loops


def extract(path):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(path)
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        if not vols:
            raise ValueError("the STEP file contains no solid body")
        planes = _plane_faces(gmsh)
        if not planes:
            raise ValueError("no flat faces -- this is not a plate")

        # Plate normal: the direction carrying the most flat-face area,
        # counting both faces of a pair (n and -n) together.
        groups = []
        for tag, n, area, c in planes:
            for g in groups:
                if abs(float(np.dot(g["n"], n))) > 0.9999:
                    g["area"] += area
                    g["faces"].append((tag, n, area, c))
                    break
            else:
                groups.append({"n": n, "area": area,
                               "faces": [(tag, n, area, c)]})
        g = max(groups, key=lambda x: x["area"])
        n = _unit(g["n"])

        # Exact thickness: extent of the whole solid along n (bounding box of
        # the B-rep projected on n, from the vertices of every face).
        xa, ya, za, xb, yb, zb = gmsh.model.getBoundingBox(-1, -1)
        corners = np.array([[x, y, z] for x in (xa, xb) for y in (ya, yb)
                            for z in (za, zb)])
        d_faces = [float(np.dot(c, n)) for _, _, _, c in g["faces"]]
        lo_d, hi_d = min(d_faces), max(d_faces)
        thickness = hi_d - lo_d
        if thickness <= 1e-6:
            raise ValueError("found only one flat side -- not a plate")

        # In-plane basis (refined later by area moments on the host side).
        ref = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        U = _unit(np.cross(n, ref))
        V = np.cross(n, U)
        ctr = corners.mean(axis=0)
        half = float(np.linalg.norm(corners.max(0) - corners.min(0))) * 2.0

        def plane_at(frac):
            dd = lo_d + frac * thickness
            return ctr + (dd - float(np.dot(ctr, n))) * n

        mid = plane_at(0.5)
        cut = _section(gmsh, vols, mid, n, U, V, half)
        if not cut:
            raise ValueError("the mid-thickness cut found no material")
        stag, area_mid = cut[0]
        n_bodies = len(cut)

        loops = []
        curve_stats = {}
        for curves in _loops_of(gmsh, stag):
            ring, st = _loop_points(gmsh, curves)
            for k, v in st.items():
                curve_stats[k] = curve_stats.get(k, 0) + v
            rel = ring - mid
            uv = np.stack([rel @ U, rel @ V], axis=1)
            loops.append(uv.tolist())

        areas = {}
        for frac in PRISM_LEVELS:
            c2 = _section(gmsh, vols, plane_at(frac), n, U, V, half)
            areas[str(frac)] = c2[0][1] if c2 else 0.0

        span = float(np.ptp(np.vstack([np.asarray(l) for l in loops]),
                            axis=0).max())
        return {
            "ok": True,
            "thickness_mm": float(thickness),
            "is_plate": bool(thickness < PLATE_RATIO * span),
            "normal": n.tolist(), "U": U.tolist(), "V": V.tolist(),
            "origin": mid.tolist(),
            "loops": loops,
            "area_mid": float(area_mid),
            "area_levels": areas,
            "n_bodies_in_cut": int(n_bodies),
            "curve_types": curve_stats,
            "chord_tol_mm": CHORD_MAX_MM,
        }
    finally:
        gmsh.finalize()


def main():
    try:
        out = extract(sys.argv[1])
    except Exception as e:
        out = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
    print(json.dumps(out))


# ------------------------------------------------------------------ host ---

def read_plate(step_bytes: bytes, timeout: float = 60.0) -> dict:
    """Run the worker on STEP bytes. Raises ValueError with the reason when
    the file is not a plate or cannot be cut."""
    td = tempfile.mkdtemp(prefix="cadai_exact_")
    try:
        sp = os.path.join(td, "part.step")
        with open(sp, "wb") as fh:
            fh.write(step_bytes)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        r = subprocess.run([sys.executable, "-m", "app.step_exact", sp],
                           cwd=root, env=env, capture_output=True,
                           timeout=timeout)
        line = (r.stdout or b"").decode("utf8", "replace").strip()
        line = line.splitlines()[-1] if line else ""
        try:
            info = json.loads(line)
        except Exception:
            err = (r.stderr or b"").decode("utf8", "replace").strip()
            raise ValueError("exact STEP reader failed: "
                             + (err.splitlines()[-1] if err else "no output"))
        if not info.get("ok"):
            raise ValueError(info.get("error") or "exact STEP reader failed")
        return info
    finally:
        import shutil
        shutil.rmtree(td, ignore_errors=True)


def _ring_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _second_moments(rings):
    """Area and second moments (Ixx, Iyy, Ixy about the origin) of a polygon
    with holes. Ring 0 is the outer boundary; it is oriented counter-
    clockwise and the holes clockwise, so the standard shoelace formulas add
    the outer and subtract the holes without any sign bookkeeping."""
    A = Ixx = Iyy = Ixy = 0.0
    for i, p in enumerate(rings):
        a = _ring_area(p)
        if (i == 0 and a < 0) or (i > 0 and a > 0):
            p = p[::-1]
        x, y = p[:, 0], p[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        A += float(np.sum(cr)) / 2.0
        Ixx += float(np.sum((y * y + y * y1 + y1 * y1) * cr)) / 12.0
        Iyy += float(np.sum((x * x + x * x1 + x1 * x1) * cr)) / 12.0
        Ixy += float(np.sum((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y)
                            * cr)) / 24.0
    return A, Ixx, Iyy, Ixy


def to_pixels(info: dict, target_ppm: float = 5.0):
    """Exact loops (mm, plate plane) -> the pixel frame the 2D pipeline uses.

    Same conventions as app/step3d.silhouette_png, so everything downstream
    (width map, adaptive mesh, pocketing raster, outlines) is unchanged:
    major principal axis horizontal, 24 px of padding, the same px/mm rule
    (target_ppm, at least 520 px on the long side, at most 8 megapixels).
    Principal axes come from the AREA moments of the exact outline rather than
    a PCA of tessellation vertices, which depended on where the tessellator
    happened to put its points.

    Returns (exterior, holes, (W, H), px_per_mm, frame) where frame carries
    what map_picks() needs to send a 3D point into this picture.
    """
    rings = [np.asarray(l, float) for l in info["loops"]]
    # outer = the ring with the largest absolute area
    order = sorted(range(len(rings)), key=lambda i: -abs(_ring_area(rings[i])))
    rings = [rings[i] for i in order]
    allp = np.vstack(rings)
    c = allp.mean(axis=0)
    # principal axes from the outer ring's area moments about its centroid
    outer = rings[0] - c
    _, Ixx, Iyy, Ixy = _second_moments([outer] + [r - c for r in rings[1:]])
    # Inertia about an axis d is d^T J d with J below (Ixx = integral of y^2,
    # the moment about the x axis). The long direction is the axis the shape
    # is easiest to spin about: the eigenvector of the SMALLER eigenvalue.
    J = np.array([[Ixx, -Ixy], [-Ixy, Iyy]])
    w, vec = np.linalg.eigh(J)
    ax_u = vec[:, 0]
    if ax_u[0] < 0:
        ax_u = -ax_u
    ax_v = np.array([-ax_u[1], ax_u[0]])
    R = np.stack([ax_u, ax_v], axis=1)
    rings = [(r - c) @ R for r in rings]
    flat = np.vstack(rings)
    mn = flat.min(axis=0)
    span = flat.max(axis=0) - mn
    span[span == 0] = 1.0

    pad = 24
    MIN_OUT_PX, MAX_MPX = 520, 8.0
    ppm = float(target_ppm)
    ppm = min(ppm, math.sqrt(MAX_MPX * 1e6 / float(span[0] * span[1] or 1.0)))
    out_px = int(np.clip(span.max() * ppm + 2 * pad, MIN_OUT_PX,
                         max(1500, span.max() * ppm + 2 * pad)))
    scale = (out_px - 2 * pad) / span.max()
    W = int(span[0] * scale) + 2 * pad
    H = int(span[1] * scale) + 2 * pad
    px = [((r - mn) * scale + pad) for r in rings]
    exterior = [tuple(p) for p in px[0]]
    holes = [[tuple(p) for p in h] for h in px[1:]]

    U = np.asarray(info["U"], float)
    V = np.asarray(info["V"], float)
    # 3D unit vectors of the picture's x and y axes
    ex3 = ax_u[0] * U + ax_u[1] * V
    ey3 = ax_v[0] * U + ax_v[1] * V
    origin3 = np.asarray(info["origin"], float) + c[0] * U + c[1] * V
    frame = {"origin": origin3, "ex": ex3, "ey": ey3,
             "n": np.asarray(info["normal"], float),
             "mn": mn, "scale": float(scale), "pad": pad,
             "thickness_mm": float(info["thickness_mm"])}
    return exterior, holes, (W, H), float(scale), frame


def _to_px(frame, p3):
    rel = np.asarray(p3, float) - frame["origin"]
    return np.array([(rel @ frame["ex"] - frame["mn"][0]) * frame["scale"]
                     + frame["pad"],
                     (rel @ frame["ey"] - frame["mn"][1]) * frame["scale"]
                     + frame["pad"]])


def map_picks(picks3d, frame, exterior, holes):
    """3D viewer picks (mm, model space) -> 2D picks (px, plate picture).

    The solid is now what the user clicks on, so the plate model has to learn
    its supports and loads from those clicks. Each kind maps to the 2D
    primitive that selects the same piece of boundary:

      point / patch / region  ->  disc at the projected centre, radius
                                  covering the projected points
      plane (a clicked face)  ->  a side face is a straight edge in 2D, so a
                                  'span' along the outline points lying on
                                  that plane; a top or bottom face has no 2D
                                  edge and is dropped, with a note
    Forces are projected onto the plate plane. Returns (picks2d, notes).
    """
    notes = []
    out = []
    s = frame["scale"]
    n = frame["n"]
    outline = np.vstack([np.asarray(exterior, float)]
                        + [np.asarray(h, float) for h in holes])
    for q in picks3d or []:
        p = np.array([q.get("x", 0.0), q.get("y", 0.0), q.get("z", 0.0)],
                     float)
        F = np.array([q.get("fx", 0.0), q.get("fy", 0.0), q.get("fz", 0.0)],
                     float)
        base = {"role": q.get("role"),
                "fx": float(F @ frame["ex"]), "fy": float(F @ frame["ey"]),
                "torque": float(q.get("torque", 0.0) or 0.0),
                "pressure": float(q.get("pressure", 0.0) or 0.0)}
        if F.any() and abs(float(F @ n)) > 0.5 * float(np.linalg.norm(F)):
            notes.append("a load mostly through the plate's thickness was "
                         "projected onto its plane for the pocketing model "
                         "(the 3D stress map uses it in full)")
        shape = str(q.get("shape") or "")
        if shape == "plane":
            fn = _unit([q.get("nx", 0.0), q.get("ny", 0.0), q.get("nz", 0.0)])
            if abs(float(fn @ n)) > 0.7:
                notes.append("a pick on the plate's top or bottom face has no "
                             "edge in the 2D pocketing model and was left out "
                             "of it (the 3D stress map uses it)")
                continue
            # the face is a line in 2D: outline points within tol of it
            tol = float(q.get("tol", 0.6) or 0.6)
            n2 = np.array([fn @ frame["ex"], fn @ frame["ey"]])
            n2 = n2 / (np.linalg.norm(n2) or 1.0)
            p2 = _to_px(frame, p)
            dist = np.abs((outline - p2) @ n2) / s
            on = outline[dist <= tol]
            if len(on) >= 2:
                t2 = np.array([-n2[1], n2[0]])
                tt = (on - p2) @ t2
                a = p2 + tt.min() * t2
                b = p2 + tt.max() * t2
                out.append(dict(base, shape="span", x=float(p2[0]),
                                y=float(p2[1]), x0=float(a[0]),
                                y0=float(a[1]), x1=float(b[0]),
                                y1=float(b[1]), r=max(2.0, tol * s)))
                continue
            out.append(dict(base, x=float(p2[0]), y=float(p2[1]),
                            r=max(3.0, float(q.get("r", 2.0)) * s)))
            continue
        pts = None
        if shape == "region" and q.get("poly"):
            pts = np.asarray(q["poly"], float)
        elif shape == "patch" and q.get("pts"):
            pts = np.asarray(q["pts"], float)
        if pts is not None and pts.ndim == 2 and pts.shape[1] == 3:
            p2s = np.array([_to_px(frame, x) for x in pts])
            c2 = p2s.mean(axis=0)
            r2 = float(np.linalg.norm(p2s - c2, axis=1).max()) + 1.0 * s
            out.append(dict(base, x=float(c2[0]), y=float(c2[1]),
                            r=max(3.0, r2)))
            continue
        p2 = _to_px(frame, p)
        out.append(dict(base, x=float(p2[0]), y=float(p2[1]),
                        r=max(3.0, float(q.get("r", 2.0) or 2.0) * s)))
    return out, sorted(set(notes))


if __name__ == "__main__":
    main()
