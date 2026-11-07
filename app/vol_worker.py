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
                                [strategy] [max_accept_tets]
"""
import sys
import numpy as np


# (label, curvature segments, Algorithm3D, min-size factor, facet-overlap tol)
#
# Algorithm3D: 1 = Delaunay (fast, the default), 10 = HXT (different boundary
# recovery). Facet tolerance default is 0.1; smaller means gmsh is slower to
# declare two facets overlapping.
STRATEGIES = (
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


def build(path, target_tets=16000, strategy=0, max_accept=0):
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
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        coords, tets, surf, n_tets, cap = _attempt(
            gmsh, path, target_tets, curv, alg3d, minf, tol, heal, max_accept)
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
    nodes, tets, surf, note = build(path, target, strategy, max_accept)
    np.savez_compressed(out, nodes=nodes.astype(np.float64),
                        tets=tets.astype(np.int32),
                        surf=surf.astype(np.int32),
                        note=np.array(note))
    print(out)


if __name__ == "__main__":
    main()
