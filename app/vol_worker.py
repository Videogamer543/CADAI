"""
Subprocess worker: STEP file -> tetrahedral VOLUME mesh, written as an .npz.

Same reasoning as app/step_worker.py -- gmsh is not thread-safe, keeps global
state and installs signal handlers, so it only ever runs as the main thread of
a throwaway interpreter. A crash in the CAD kernel takes down this process and
nothing else.

Why .npz instead of the JSON that step_worker prints: a surface tessellation is
tens of thousands of numbers, but a volume mesh at solver density is millions.
Encoding that as JSON text costs more time than the mesh generation itself and
several hundred megabytes of transient string. The worker writes a binary array
file and prints only its path.

Why there is a ladder of strategies
-----------------------------------
Volume meshing fails on real CAD in ways that have nothing to do with how the
mesh was asked for. The one that brought this path down was:

    Invalid boundary mesh (overlapping facets) on surface 233

That is gmsh's 3D Delaunay boundary-recovery step reporting that the SURFACE
mesh it was handed intersects itself -- two facets of the same face crossing.
It is provoked by tight curvature on small features (gear teeth, a bolt circle
of small bores) meeting a size field that is coarse elsewhere, and it is a
property of one particular solid: the same settings mesh a hundred other parts
without complaint. So there is nothing to "fix" in the settings, and a single
attempt is the wrong shape of code.

What works is trying again differently. HXT is a separate 3D implementation
with its own boundary recovery and frequently succeeds where Delaunay fails.
AngleToleranceFacetOverlap is the threshold the failing test uses, and relaxing
it stops gmsh rejecting facets that are merely thin. Turning curvature
refinement down removes the slivers at source. Each of those is a rung, they
run coarsest-last, and the rung that succeeded is recorded so a degraded mesh
can never pass itself off as a clean one.

OCC healing (OCCFixSmallEdges / OCCFixSmallFaces / OCCSewFaces) is deliberately
NOT in the ladder. Measured on a 40-tooth pulley it took 104 seconds and
produced zero tetrahedra -- it removes the small faces the part is made of.

Usage:  python -m app.vol_worker <step_path> <out_npz> [target_tets]
                                [strategy] [max_accept_tets] [zones_json]

zones_json (ADDED 2026-12-21) is the hot-spot refinement pass: a JSON file
holding a list of {"c": [x, y, z], "r": radius, "h": size}. The graded rung
adds one Ball size field per zone to the Min field it already builds, and the
rest of the part is sized exactly as on the first pass. Other rungs refuse it
(see build), so a refined mesh is never a silently unrefined one.
"""
import sys
import numpy as np


# (label, curvature segments, Algorithm3D, min-size factor, facet-overlap tol)
#
# Algorithm3D: 1 = Delaunay (fast, the default), 10 = HXT (different boundary
# recovery). Facet tolerance default is 0.1; smaller means gmsh is slower to
# declare two facets overlapping.
STRATEGIES = (
    # ADDED 2026-11-28: the graded rung, tried first. Seventh field = graded.
    # Fine elements on every curved face (bores, fillets), sized from that
    # face's own radius, growing to coarse in open stock. See _graded_fields.
    # The uniform rungs below are unchanged and still catch anything this one
    # cannot mesh.
    ("graded",                  0,  1, 0.22, 0.1, False, True),
    ("standard",               12,  1, 0.22, 0.1),
    ("HXT boundary recovery",  12, 10, 0.22, 0.1),
    ("relaxed overlap test",   12, 10, 0.35, 0.02),
    ("reduced curvature",       6, 10, 0.35, 0.02),
    ("curvature off",           0, 10, 0.50, 0.02),
    ("curvature off, coarse",   0,  1, 0.60, 0.02),
    # Last resort, and only here. OCC healing removes small faces, which on a
    # pulley is most of the part -- measured once at 104 seconds for zero
    # tetrahedra. But by this rung every other setting has already produced
    # zero, so a slow long shot costs nothing that is not already lost, and a
    # genuinely self-intersecting STEP is exactly what it exists to repair.
    ("geometry healing",        0,  1, 0.60, 0.02, True),
)


class BudgetExceeded(RuntimeError):
    """The coarsest mesh this solid accepts is more than the solver can carry.

    NOT "the mesh overshot the target". It used to mean that, and that was the
    bug: the target is what we would LIKE, and a part made of several hundred
    small faces has a minimum element count fixed by its own edges -- 149 gear
    teeth floor at about 13,000 tetrahedra however coarsely you ask. Raising
    this on a 13,651-element mesh because 5,600 were wanted threw away a
    perfectly solvable mesh, and did it on every rung, so the user was told
    "volume meshing failed at every setting" about a part that meshes fine.

    Now an overshoot travels upward in the rung's label and the orchestrator
    decides; this is raised only when the floor is above what the server can
    actually factorise, which is a true refusal and deserves its own words.
    """


def _count_tets(gmsh):
    ets, _, ens = gmsh.model.mesh.getElements(3)
    for et, en in zip(ets, ens):
        if et == 4:
            return len(en) // 4
    return 0


def _harvest(gmsh):
    """Pull (coords, tets, surf) out of gmsh's CURRENT mesh.

    Lifted out of _attempt so the size loop can take a copy of a mesh the
    moment it sees one, instead of relying on gmsh's state still holding the
    one it wants. It does not: every `generate(3)` overwrites it, and the loop
    used to pick its best count and then return whatever the LAST attempt had
    left behind -- see the `best` snapshot in _attempt.
    """
    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = np.asarray(coords, float).reshape(-1, 3)
    idx = np.full(int(tags.max()) + 2, -1, np.int64)
    idx[np.asarray(tags, np.int64)] = np.arange(len(tags))

    def conn(dim, etype, k):
        ets, _, ens = gmsh.model.mesh.getElements(dim)
        for et, en in zip(ets, ens):
            if et == etype:
                return idx[np.asarray(en, np.int64).reshape(-1, k)]
        return np.zeros((0, k), np.int64)

    return coords, conn(3, 4, 4), conn(2, 2, 3)   # tets: 4-node, surf: 3-node


# ---- graded sizing (ADDED 2026-11-28) -------------------------------------
#
# Why: a uniform mesh spends its element budget evenly, so a 10 mm bore in a
# 200 mm plate gets a handful of elements around it and the peak at its rim
# reads low. Measured on a 200 x 50 x 6.35 plate with a 10 mm hole in tension,
# P2 tets, against the Heywood reference of 9.89 MPa:
#
#     uniform,  4,240 tets   -17.1%   (after the true-peak fix in fem3d.py)
#     graded,   4,903 tets    -4.8%   h at the bore = r/5
#     graded,   8,101 tets    -1.8%   h at the bore = r/10
#     graded,  20,070 tets    -1.2%   h at the bore = r/20
#
# and graded meshing took 0.2-1.0 s, not the seconds a uniform ladder spends.
# Stress concentrations live on curved faces, so that is where the elements go.

# Element size on a curved face, as a fraction of that face's radius. r/10 is
# the measured knee: below it the peak stops moving much, above it the error
# grows quickly. The budget loop in _attempt scales this when a part with
# many small features would blow the element budget.
GRADED_K = 0.10
# How far the fine zone reaches from the face, in radii, before it has grown
# back to the far-field size. A concentration decays over about one radius.
GRADED_REACH = 3.0
# Tets per h^3 of volume under a background size field, measured: predicted
# against actual counts on two plates at three sizings each gave ratios of
# 3.47-3.74 to the 1.5 that _attempt uses for gmsh's default sizing, so
# 1.5 * 3.6. With this the predictor lands the first pass within ~15%.
TETS_PER_H3 = 5.4


def _curved_faces(gmsh):
    """[(face_tag, radius_mm, area_mm2)] for every non-planar face, radius
    from its largest principal curvature sampled on a small grid of the face."""
    out = []
    for _, tag in gmsh.model.getEntities(2):
        try:
            if gmsh.model.getType(2, tag) == "Plane":
                continue
            lo, hi = gmsh.model.getParametrizationBounds(2, tag)
            us = np.linspace(lo[0], hi[0], 5)[1:-1]
            vs = np.linspace(lo[1], hi[1], 5)[1:-1]
            uv = [c for u in us for v in vs for c in (u, v)]
            kmax = 0.0
            try:
                cmax, cmin, _, _ = gmsh.model.getPrincipalCurvatures(tag, uv)
                kmax = float(np.max(np.abs(np.concatenate([cmax, cmin]))))
            except Exception:
                kmax = float(np.max(np.abs(gmsh.model.getCurvature(2, tag, uv))))
            if kmax > 1e-9:
                try:
                    area = float(gmsh.model.occ.getMass(2, tag))
                except Exception:
                    area = 0.0
                out.append((tag, 1.0 / kmax, area))
        except Exception:
            continue                      # one odd face must not sink the mesh
    return out


def _zone_tets(zones):
    """Predicted EXTRA elements the refinement zones add. Each zone is
    counted as a whole ball at its own size, including the part of the ball
    outside the solid, so this errs high."""
    n = 0.0
    for z in zones or ():
        r, h = float(z["r"]), float(z["h"])
        if r > 0 and h > 0:
            n += TETS_PER_H3 * (4.0 / 3.0) * np.pi * r ** 3 / h ** 3
    return n


def _graded_fields(gmsh, curved, h_far, k, h_floor, zones=None):
    """Background size field: Min over one Distance+Threshold per size bucket.

    Faces are bucketed by target size (ratio 1.3 between buckets) so a part
    with a hundred holes builds a dozen fields, not a hundred.
    """
    f = gmsh.model.mesh.field
    for old in list(f.list()):            # fields from a previous budget pass
        f.remove(old)
    buckets = {}
    for tag, r, _a in curved:
        h = float(np.clip(k * r, h_floor, h_far))
        if h >= 0.98 * h_far:
            continue                      # big gentle curves need nothing extra
        key = int(np.floor(np.log(h) / np.log(1.3)))
        b = buckets.setdefault(key, {"tags": [], "h": h, "r": r})
        b["tags"].append(tag)
        b["h"] = min(b["h"], h)
        b["r"] = max(b["r"], r)
    ths = []
    for b in buckets.values():
        d = f.add("Distance")
        f.setNumbers(d, "SurfacesList", b["tags"])
        f.setNumber(d, "Sampling", 30)
        th = f.add("Threshold")
        f.setNumber(th, "InField", d)
        f.setNumber(th, "SizeMin", b["h"])
        f.setNumber(th, "SizeMax", h_far)
        f.setNumber(th, "DistMin", 0.0)
        f.setNumber(th, "DistMax", GRADED_REACH * b["r"] + 5.0 * b["h"])
        ths.append(th)
    for z in zones or ():
        # Hot-spot zone: size h inside radius r, blending to h_far over one
        # more radius. Min takes the smaller size everywhere, so a zone can
        # only make the mesh finer than the graded field already asks for.
        b = f.add("Ball")
        f.setNumber(b, "XCenter", float(z["c"][0]))
        f.setNumber(b, "YCenter", float(z["c"][1]))
        f.setNumber(b, "ZCenter", float(z["c"][2]))
        f.setNumber(b, "Radius", float(z["r"]))
        f.setNumber(b, "Thickness", float(z["r"]))
        f.setNumber(b, "VIn", float(max(z["h"], h_floor)))
        f.setNumber(b, "VOut", float(h_far))
        ths.append(b)
    if not ths:
        return None
    mn = f.add("Min")
    f.setNumbers(mn, "FieldsList", ths)
    f.setAsBackgroundMesh(mn)
    return mn


def _estimate_tets(curved, vol, h_far, k, h_floor):
    """Predicted element count for a graded mesh, BEFORE meshing it.

    Why: on a 300 x 100 plate with 24 small bores, guessing and correcting
    took four passes -- 490,972 -> 77,475 -> 17,989 -> 10,756 tets -- and 50 s,
    because a pass at half a million elements is slow in itself. Predicting
    lets the first pass land near the budget.

    Model: far field at 1.5 * V / h_far^3 (the same empirical constant
    _attempt uses), plus, for each curved face, the extra elements in the zone
    where the size ramps linearly from h to h_far. The zone around a face of
    area A at distance d has volume about A * (1 + d/r) dd -- the annulus
    around a bore. Overlapping zones are double counted, which errs coarse.
    """
    n = TETS_PER_H3 * vol / h_far ** 3
    for _t, r, area in curved:
        h = float(np.clip(k * r, h_floor, h_far))
        if h >= 0.98 * h_far or area <= 0:
            continue
        reach = GRADED_REACH * r + 5.0 * h
        d = np.linspace(0.0, reach, 40)
        hd = h + (h_far - h) * d / reach
        dv = area * (1.0 + d / r)
        extra = TETS_PER_H3 * dv * (1.0 / hd ** 3 - 1.0 / h_far ** 3)
        n += float(np.trapezoid(extra, d) if hasattr(np, "trapezoid")
                   else np.trapz(extra, d))
    return n


def _attempt_graded(gmsh, path, target_tets, alg3d, facet_tol, max_accept=0,
                    zones=None):
    """The graded rung. Same contract as _attempt.

    With zones, the far field and k are still chosen against target_tets, so
    everything outside the zones is sized as on the first pass, and the
    zones' predicted count is added to the budget the size loop checks, so it
    does not coarsen the rest of the part to pay for them."""
    gmsh.open(path)
    gmsh.model.occ.synchronize()
    xa, ya, za, xb, yb, zb = gmsh.model.getBoundingBox(-1, -1)
    spans = sorted([xb - xa, yb - ya, zb - za])
    try:
        vol = sum(max(0.0, gmsh.model.occ.getMass(3, t))
                  for _, t in gmsh.model.getEntities(3))
    except Exception:
        vol = 0.0
    vol = vol or max(1e-9, spans[0] * spans[1] * spans[2])
    target = max(1000, int(target_tets))

    # Far-field size: about 40% of the budget goes to open stock, the rest to
    # the graded zones. Never coarser than 3/4 of the thin direction. Quadratic
    # tets carry a linear stress through their depth, which is what bending
    # through a plate is, so they do not need the three layers linear tets do;
    # a tighter clamp (t/2) put a 200 x 50 x 6.35 plate at 10,000 elements of
    # open stock alone, over the whole budget before a single bore was refined.
    h_far = (TETS_PER_H3 * vol / (0.4 * target)) ** (1.0 / 3.0)
    h_far = min(h_far, max(0.75 * spans[0], 1e-6))
    curved = _curved_faces(gmsh)

    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", alg3d)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.AngleToleranceFacetOverlap", facet_tol)
    # The background field is the only size authority on this rung.
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

    z_extra = _zone_tets(zones)
    want = target + z_extra
    cap = int(max(target * 1.6, target + 2000) + z_extra)
    ceiling = int(max(0, max_accept))
    k = GRADED_K
    # Pick k from the prediction first: the finest sizing (smallest k, never
    # finer than GRADED_K) whose predicted count fits the budget. Bisection on
    # a log scale -- the count falls monotonically as k grows.
    def pick_k(goal, hf):
        if _estimate_tets(curved, vol, hf, GRADED_K, hf / 25.0) <= goal:
            return GRADED_K
        lo, hi = np.log(GRADED_K), np.log(1.0)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if _estimate_tets(curved, vol, hf, np.exp(mid), hf / 25.0) > goal:
                lo = mid
            else:
                hi = mid
        return float(np.exp(hi))

    k = pick_k(target, h_far)
    best = best_n = None
    for _ in range(4):
        h_floor = h_far / 25.0
        gmsh.model.mesh.clear()
        _graded_fields(gmsh, curved, h_far, k, h_floor, zones)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_far)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_floor)
        gmsh.model.mesh.generate(3)
        n = _count_tets(gmsh)
        if not n:
            raise RuntimeError("no tetrahedra produced")
        if best_n is None or abs(n - want) < abs(best_n - want) \
                or (best_n > cap and n < best_n):
            best_n, best = n, _harvest(gmsh)
        if n <= cap:
            break
        # Over budget. The prediction was off for this part by n / est, so
        # re-pick k against a goal corrected by that same factor -- the graded
        # zones keep their shape and the bores stay the finest thing in the
        # mesh. Only when k has nothing left to give does the far field grow.
        est = _estimate_tets(curved, vol, h_far, k, h_far / 25.0)
        n_base = max(n - z_extra, 0.5 * n)       # the zones are not k's to fix
        goal = target * est / max(n_base, 1)
        k_new = pick_k(goal, h_far)
        if k_new >= 0.999 or k_new <= k * 1.01:
            h_far *= float(np.clip((n_base / float(target)) ** (1.0 / 3.0),
                                   1.1, 2.2))
        k = max(k_new, k * 1.1)
    coords, tets, surf = best
    n_tets = int(tets.shape[0])
    if ceiling and n_tets > ceiling:
        raise BudgetExceeded(
            "the coarsest mesh this solid accepts is %d tetrahedra; this "
            "server can factorise %d" % (n_tets, ceiling))
    return coords, tets, surf, n_tets, cap


def _attempt(gmsh, path, target_tets, curv, alg3d, minf, facet_tol, heal=False,
             max_accept=0):
    """One rung. Opens the model fresh, meshes to budget, returns the arrays.

    Re-opening rather than re-meshing the loaded model is deliberate: a failed
    boundary recovery leaves gmsh's internal state partly built, and reusing it
    makes the next rung fail for reasons belonging to the previous one.

    `max_accept` is the only number that can refuse a mesh outright: the most
    elements the SOLVER can factorise, decided by the caller. `target_tets`
    stays what it always was -- what we would like -- and overshooting it is
    now reported, not fatal. See BudgetExceeded for why that changed.
    """
    if heal:
        gmsh.option.setNumber("Geometry.OCCFixDegenerated", 1)
        gmsh.option.setNumber("Geometry.OCCFixSmallEdges", 1)
        gmsh.option.setNumber("Geometry.OCCFixSmallFaces", 1)
        gmsh.option.setNumber("Geometry.OCCSewFaces", 1)
    gmsh.open(path)
    gmsh.model.occ.synchronize()

    try:
        xa, ya, za, xb, yb, zb = gmsh.model.getBoundingBox(-1, -1)
        spans = sorted([xb - xa, yb - ya, zb - za])
        vol = max(1e-9, spans[0] * spans[1] * spans[2])
    except Exception:
        spans, vol = [1.0, 1.0, 1.0], 1.0
    try:
        vol = sum(max(0.0, gmsh.model.occ.getMass(3, t))
                  for _, t in gmsh.model.getEntities(3)) or vol
    except Exception:
        pass

    # 1.5 rather than the textbook 6: a Delaunay tet is nothing like a regular
    # one, and measured against gmsh's own output the mean element comes out
    # about four times h^3/6. The textbook figure asked for 42k and got 9k.
    target = max(1000, int(target_tets))
    h = (1.5 * vol / target) ** (1.0 / 3.0)
    # Never coarser than a third of the thin direction: a plate meshed with one
    # tet through its thickness cannot bend, and would report a part as several
    # times stiffer than it is.
    #
    # BUT only when the result is affordable. On a 149-tooth gear 4.762 mm
    # thick this clamp pulled the starting size DOWN from 3.24 mm to 1.59 mm
    # and the first mesh came back at 461,286 elements against a budget of
    # 5,600 -- 17.9 seconds spent building a mesh that was certain to be
    # discarded on the next line, on every plate-like part, every time. Three
    # tets through the thickness is worth having; it is not worth an order of
    # magnitude over budget before the loop has even started. So the clamp
    # applies, and then backs off if what it asks for cannot be carried.
    h_thin = max(spans[0] / 3.0, 1e-6)
    if h_thin < h and 1.5 * vol / (h_thin ** 3) <= 3.0 * target:
        h = h_thin

    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", alg3d)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curv)
    gmsh.option.setNumber("Mesh.AngleToleranceFacetOverlap", facet_tol)

    # The target is a BUDGET, not a wish. A 3D elasticity matrix factorised by
    # SuperLU costs memory far faster than linearly in the element count, so a
    # mesh that overshoots does not merely run slow -- the kernel kills the
    # process mid-factorisation, which surfaces as a 503 with an empty body and
    # no traceback anywhere. Nothing downstream can catch that.
    cap = int(max(target * 1.6, target + 2000))
    # The most elements the caller says its solver can factorise. Zero means
    # "no opinion", in which case nothing is refused on size -- the old
    # behaviour of this module when called by hand.
    ceiling = int(max(0, max_accept))
    best_n, best = None, None
    for _ in range(4):
        gmsh.option.setNumber("Mesh.MeshSizeMin", h * minf)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h * 1.6)
        gmsh.model.mesh.clear()
        gmsh.model.mesh.generate(3)
        n_tets = _count_tets(gmsh)
        if not n_tets:
            raise RuntimeError("no tetrahedra produced")
        prev_best = best_n
        if best_n is None or n_tets < best_n:
            best_n = n_tets
            # Take the mesh NOW. gmsh keeps one mesh, and the next generate(3)
            # replaces it, so a loop that records only the best COUNT and then
            # reads gmsh at the end hands back the last mesh it happened to
            # build -- which on an oscillating walk is the worse one.
            best = _harvest(gmsh)
        if n_tets <= cap and n_tets >= 0.35 * target:
            break
        # Stop at the floor.
        #
        # Every CAD edge forces a node at each of its ends, so a part made of
        # several hundred small faces has a minimum element count that belongs
        # to the geometry and not to the size field. Measured on a 149-tooth
        # gear: growing h from 1.59 mm to 16.9 mm took the count 461,286 ->
        # 201,781 -> 151,884 -> 151,884. The last two are the same mesh, and
        # the fourth generate cost 5.8 s to learn nothing. Once a coarser size
        # buys less than 3% there is nothing left to buy.
        if prev_best is not None and n_tets > 0.97 * prev_best:
            break
        h *= float(np.clip((n_tets / float(target)) ** (1.0 / 3.0), 0.45, 2.2))

    # Refuse only what cannot be SOLVED -- not what merely overshot the wish.
    #
    # This used to read `if n_tets > cap * 2: raise BudgetExceeded`, and that
    # was wrong in a way that cost real users real analyses. A 149-tooth gear
    # floors at about 13,000 elements; the budget on a machine without PARDISO
    # is 3,500, so cap*2 is 11,200, so a perfectly solvable 13,651-element mesh
    # was thrown away -- and then every other rung threw away its own, and the
    # user was told "volume meshing failed at every setting" about a part that
    # meshes fine. The overshoot is now reported upwards and the caller decides.
    coords, tets, surf = best if best is not None else _harvest(gmsh)
    n_tets = int(tets.shape[0])
    if n_tets == 0:
        raise RuntimeError("gmsh produced no tetrahedra")
    if ceiling and n_tets > ceiling:
        raise BudgetExceeded(
            "the coarsest mesh this solid accepts is %d tetrahedra; this "
            "server can factorise %d" % (n_tets, ceiling))
    return coords, tets, surf, n_tets, cap


def build(path, target_tets=16000, strategy=0, max_accept=0, zones=None):
    """Run ONE strategy, in this process, and return its mesh.

    The ladder deliberately does NOT live in here any more. It used to: one
    gmsh.initialize() with gmsh.clear() between rungs. That looked tidy and was
    wrong, and the failure it produced was unmistakable once a real part hit it:

        standard: Invalid boundary mesh (overlapping facets) on surface 233
        HXT boundary recovery: no tetrahedra produced
        relaxed overlap test:  no tetrahedra produced
        reduced curvature:     no tetrahedra produced
        curvature off:         no tetrahedra produced
        curvature off, coarse: no tetrahedra produced

    The first message is about the part. The next five are identical and are
    about gmsh. A 3D boundary recovery that fails leaves the model half-built,
    and gmsh.clear() plus a re-open does not undo it -- so rungs two through six
    were not testing the geometry at all, they were testing a poisoned session.

    One strategy per interpreter is the only reliable reset. app/analysis3d.py
    walks the ladder by invoking this module once per rung, which costs a
    process start per attempt and buys an attempt that actually means
    something. It is the same reasoning that put gmsh in a subprocess to begin
    with, applied one level further down.
    """
    import gmsh
    spec = STRATEGIES[max(0, min(int(strategy), len(STRATEGIES) - 1))]
    label, curv, alg3d, minf, tol = spec[:5]
    heal = bool(spec[5]) if len(spec) > 5 else False
    graded = bool(spec[6]) if len(spec) > 6 else False     # ADDED 2026-11-28
    if zones and not graded:
        raise RuntimeError("refinement zones need the graded rung")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        if graded:
            coords, tets, surf, n_tets, cap = _attempt_graded(
                gmsh, path, target_tets, alg3d, tol, max_accept, zones)
        else:
            coords, tets, surf, n_tets, cap = _attempt(
                gmsh, path, target_tets, curv, alg3d, minf, tol, heal,
                max_accept)
    finally:
        gmsh.finalize()

    # The rung's label now carries the overshoot when there is one, because the
    # orchestrator turns this string into the sentence the user reads and it is
    # the only place that knows the number. A mesh that came in under budget
    # says nothing extra.
    if n_tets > cap:
        label = ("%s, %d elements (%d asked for)"
                 % (label or "standard", n_tets, cap))

    # Drop vertices no tet references (gmsh emits nodes for 0D and 1D entities
    # too) and renumber, so the solver never sees a zero row in its matrix.
    used = np.zeros(coords.shape[0], bool)
    used[tets.ravel()] = True
    ren = np.full(coords.shape[0], -1, np.int64)
    ren[used] = np.arange(int(used.sum()))
    surf = surf[(ren[surf] >= 0).all(axis=1)] if surf.size else surf
    return coords[used], ren[tets], (ren[surf] if surf.size else surf), label


def main():
    path, out = sys.argv[1], sys.argv[2]
    target = int(sys.argv[3]) if len(sys.argv) > 3 else 16000
    strategy = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    # argv[5] -- the solver's ceiling. Optional, and absent means "refuse
    # nothing on size", so running this module by hand still works.
    max_accept = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    zones = None
    if len(sys.argv) > 6:
        import json
        with open(sys.argv[6]) as fh:
            zones = json.load(fh)
    nodes, tets, surf, note = build(path, target, strategy, max_accept, zones)
    np.savez_compressed(out, nodes=nodes.astype(np.float64),
                        tets=tets.astype(np.int32),
                        surf=surf.astype(np.int32),
                        note=np.array(note))
    print(out)


if __name__ == "__main__":
    main()
