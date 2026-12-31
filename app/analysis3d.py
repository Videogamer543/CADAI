"""
Orchestration for the SOLID (3D) stress map — the path taken when the part is
not being treated as a 2D plate.

Two ways in, one way out:

  STEP file   → gmsh meshes the real solid into tetrahedra (app/vol_worker.py,
                in a subprocess, because gmsh is not thread-safe).
  image file  → the same silhouette + triangulation the flat solver uses, then
                extruded through the stated thickness into tets.

Both then go through app/fem3d.solve_solid, so a photographed bracket and a
CAD bracket are judged by exactly the same physics. The difference is only in
how honest the geometry is: an extruded silhouette is a true prism, so it has
no chamfers, no bosses and no varying thickness, and the payload says so via
`geometry_source` rather than letting the picture imply more than it knows.
"""
from __future__ import annotations
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from . import materials
from .analysis import MODE_KT

# A stress picture, not a certification run. 16k tets at P2 is mesh-converged
# for peak von Mises to a couple of percent on the parts this tool sees (12k
# and 36k agreed to 0.07% on tip deflection), and it solves in seconds instead
# of minutes.
TARGET_TETS = 16000

# What a machine WITHOUT PARDISO can actually carry. Measured on this solver,
# factorising with SuperLU, on a 36-tooth pulley:
#
#     tets    P2 dofs   solve    peak RSS
#     8,607    45,942    25 s     1,091 MiB
#     9,070    47,859    31 s     1,209 MiB
#    13,815    71,190    66 s     1,879 MiB
#
# So roughly 26 KiB of resident memory per quadratic degree of freedom, growing
# faster than linearly. On a 2 GiB container carrying the app as well, 1.9 GiB
# for the factorisation alone is not a slow request -- it is a SIGKILL partway
# through, which FastAPI never sees, so nothing is logged and Cloud Run returns
# 503 with an empty body. The old value here was 9,000 tets, which lands in
# exactly that hole, and no amount of raising the container's memory fixes it
# because the mesher was overshooting the target eightfold on top (see
# app/vol_worker.py).
#
# 3,500 tets keeps the factorisation near 1.1 GiB and the solve near 25 s.
TARGET_TETS_SLOW = int(os.environ.get("CADAI_3D_TARGET_TETS", "3500"))

# Hard ceiling on quadratic degrees of freedom. Past this the solve is dropped
# to linear tetrahedra, which is a real loss of accuracy -- P1 tets are stiff
# in bending -- but it is a stated loss rather than a dead container.
MAX_P2_DOFS = int(os.environ.get("CADAI_3D_MAX_DOFS", "52000"))

# Measured ratio of P2 degrees of freedom to mesh nodes on tetrahedra: 19.1,
# 19.3 and 19.8 across the three meshes above. 20 is the number to plan with,
# and it is worth having because it can be computed BEFORE building the basis,
# which is the last cheap moment to change your mind about element order.
P2_DOFS_PER_NODE = 20.0


MESH_CACHE = os.path.join(tempfile.gettempdir(), "cadai_meshcache")
MESH_CACHE_KEEP = 16
# How long the whole mesh ladder may spend before it stops trying to be
# clever. Not a guarantee of a fast answer -- gmsh does not take instructions
# -- but a promise that the app stops ADDING to the wait once this is gone.
MESH_DEADLINE_S = float(os.environ.get("CADAI_MESH_DEADLINE", "8"))

# The least wall time one rung is allowed, whatever the deadline says.
#
# The deadline's job is to stop the ladder STARTING new attempts, not to kill
# an attempt that is working. The last version computed the subprocess timeout
# from the time left -- `timeout=budget + 20`, so 28 s on an 8 s deadline --
# and a 149-tooth gear needs about 40 s for its first rung. That rung was
# killed at 28 s on every part of that weight, and because the timeout was
# never caught (see the try/except in the ladder) the exception took the whole
# request with it.
MESH_RUNG_MIN_S = float(os.environ.get("CADAI_MESH_RUNG_MIN", "100"))

# The most elements this server will attempt to solve AT ALL.
#
# Derived from the dof ceiling already measured for this solver rather than
# invented: a linear tetrahedron mesh carries 3 unknowns per node and about
# 3.5 tetrahedra per node, so MAX_P2_DOFS / 3 * 3.5 is the element count at
# which even dropping to linear elements runs out of room. A mesh that is over
# the wished-for budget but under this is solved, coarsely, and said so. A mesh
# over this is refused with the reason -- a different thing from, and far more
# useful than, "volume meshing failed at every setting".
MAX_ACCEPT_TETS = int(MAX_P2_DOFS / 3.0 * 3.5)

# ADDED 2026-11-28 -- budgets when the AMG solver (fem3d._amg_solve) is
# available but PARDISO is not, which is the Cloud Run image. CG + AMG does not
# build a factor, so its memory stays near the size of the matrix and the
# SuperLU ceilings above no longer apply. Measured on this solver with the
# graded mesh, plate with a 10 mm hole:
#
#     tets     solve (assembly + CG)   peak error
#     4,903      3.1 s                   -4.8%
#     8,101      5.8 s                   -1.8%
#    12,437     11.5 s                   -1.7%
#
# 8,000 is the budget that lands the click-to-map time in 5-10 s with the peak
# within about 2%. The dof ceiling is where even AMG stops being a web request.
TARGET_TETS_AMG = int(os.environ.get("CADAI_3D_TARGET_TETS_AMG", "8000"))
MAX_P2_DOFS_AMG = int(os.environ.get("CADAI_3D_MAX_DOFS_AMG", "160000"))


def _budget(target_tets=TARGET_TETS):
    """(target_tets, max_p2_dofs, max_accept_tets, superlu_only) for this
    machine. ADDED 2026-11-28: one function, so /api/premesh and the real
    analysis ask for the same budget and therefore hit the same cache key."""
    from .fem3d import _mkl_spsolve
    if _mkl_spsolve()[0] is not None:
        return target_tets, MAX_P2_DOFS, MAX_ACCEPT_TETS, False
    if _have_amg():
        return (min(target_tets, TARGET_TETS_AMG), MAX_P2_DOFS_AMG,
                int(MAX_P2_DOFS_AMG / 3.0 * 3.5), False)
    return (min(target_tets, TARGET_TETS_SLOW), MAX_P2_DOFS,
            MAX_ACCEPT_TETS, True)


def premesh(data: bytes) -> int:
    """Mesh a STEP solid into the cache ahead of the analysis. Returns the
    element count. ADDED 2026-11-28, called by /api/premesh."""
    target, _p2, accept, _slow = _budget(TARGET_TETS)
    _nodes, tets, _note = _mesh_step(data, target, accept)
    return int(np.asarray(tets).shape[0])


def _have_amg():
    try:
        import pyamg  # noqa: F401
        return True
    except Exception:
        return False


_INFLIGHT = {}
_INFLIGHT_LOCK = threading.Lock()


def _cache_key(data: bytes, target_tets: int):
    import hashlib
    h = hashlib.sha256()
    h.update(data)
    h.update(b"|%d" % int(target_tets))
    # ADDED 2026-11-28: mesher version, so a mesh cached by the old uniform
    # ladder is never handed back as if the graded mesher had built it.
    h.update(b"|graded-v1")
    return h.hexdigest()[:32]


def _cache_get(key):
    p = os.path.join(MESH_CACHE, key + ".npz")
    if not os.path.exists(p):
        return None
    try:
        with np.load(p, allow_pickle=False) as d:
            nodes = np.array(d["nodes"], dtype=np.float64)
            tets = np.array(d["tets"]).astype(np.int64)
            note = str(d["note"]) if "note" in d.files else ""
        os.utime(p, None)              # most-recently-used, for the trim below
        return nodes, tets, note
    except Exception:
        try:
            os.unlink(p)
        except Exception:
            pass
        return None


def _cache_put(key, nodes, tets, note):
    try:
        os.makedirs(MESH_CACHE, exist_ok=True)
        tmp = os.path.join(MESH_CACHE, key + ".tmp%d.npz" % os.getpid())
        np.savez_compressed(tmp, nodes=nodes, tets=tets, note=note or "")
        os.replace(tmp, os.path.join(MESH_CACHE, key + ".npz"))
        # Keep the newest few. Cloud Run's /tmp is RAM, so an unbounded cache
        # would be spent out of the same budget the solve needs.
        files = sorted((os.path.getmtime(os.path.join(MESH_CACHE, f)),
                        os.path.join(MESH_CACHE, f))
                       for f in os.listdir(MESH_CACHE) if f.endswith(".npz"))
        for _t, f in files[:-MESH_CACHE_KEEP]:
            try:
                os.unlink(f)
            except Exception:
                pass
    except Exception:
        pass                            # a cache that fails must not fail a solve


def _mesh_step(data: bytes, target_tets: int = TARGET_TETS,
               max_accept: int = MAX_ACCEPT_TETS):
    """STEP bytes → (nodes_mm, tets). Runs gmsh out of process.

    The scratch directory is created and removed by hand rather than with
    `tempfile.TemporaryDirectory()`, and the .npz is read inside a `with`. Both
    are Windows fixes, and they are worth a note because the failure they cause
    is remote from its cause:

        [WinError 32] The process cannot access the file because it is being
        used by another process: 'C:\\Users\\...\\AppData\\Local\\Temp\\tmp...'

    `np.load` on an .npz does NOT read the archive. It returns a lazy NpzFile
    holding the zip open, and each `d["nodes"]` decompresses a member on
    demand. So `return d["nodes"], d["tets"]` hands back two arrays with the
    file still open behind them, and TemporaryDirectory's cleanup then tries to
    delete a file the same process has a live handle on. POSIX allows that --
    unlink drops the directory entry and the open handle keeps working -- so
    this ran clean on Linux for as long as it existed and only ever failed for
    someone on Windows, where a delete of an open file is refused outright.

    Two independent guards, because one is a correctness fix and the other is
    insurance: reading inside `with np.load(...)` closes the handle before
    cleanup runs, and `shutil.rmtree(ignore_errors=True)` means that if some
    other holder ever appears (an antivirus scanner mid-scan is the usual
    Windows culprit) the user gets their stress map and the OS reaps a few
    kilobytes of Temp later, instead of the whole analysis dying at the finish
    line with the answer already computed.
    """
    # Cached on the hash of the file and the element budget. The expensive
    # part of a 3D analysis on an awkward solid is gmsh, not the solve, and
    # the way anyone uses this tool is to analyse one part several times while
    # moving the supports and loads around. Only the first of those runs has
    # any meshing to do.
    key = _cache_key(data, target_tets)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    # ADDED 2026-11-28: one mesher per part. /api/premesh starts meshing on
    # upload; if Analyze is pressed before it finishes, wait for that mesh
    # instead of building the same one twice on the same CPU.
    with _INFLIGHT_LOCK:
        ev = _INFLIGHT.get(key)
        owner = ev is None
        if owner:
            ev = _INFLIGHT[key] = threading.Event()
    if not owner:
        ev.wait(timeout=300)
        hit = _cache_get(key)
        if hit is not None:
            return hit
        # the other attempt failed; fall through and try ourselves
    try:
        return _mesh_step_uncached(data, target_tets, max_accept, key)
    finally:
        if owner:
            with _INFLIGHT_LOCK:
                _INFLIGHT.pop(key, None)
            ev.set()


def _mesh_step_uncached(data, target_tets, max_accept, key):

    td = tempfile.mkdtemp(prefix="stressviz_vol_")
    try:
        sp = os.path.join(td, "part.step")
        out = os.path.join(td, "vol.npz")
        with open(sp, "wb") as fh:
            fh.write(data)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        # Walk the strategy ladder, ONE SUBPROCESS PER RUNG. gmsh cannot be
        # reset in-process after a failed 3D boundary recovery -- a previous
        # version tried, and every rung after the first then failed with the
        # same "no tetrahedra produced" regardless of its settings, which is
        # the signature of a poisoned session rather than of the geometry. A
        # fresh interpreter is the only reliable reset, and it costs one
        # process start per attempt.
        from .vol_worker import STRATEGIES
        errs, note = [], ""
        nodes = tets = None
        skip = set()
        spent = []
        t_ladder = time.time()
        capped = False
        # An explicit queue rather than `for i in range(...)`: when the
        # deadline bites, the ladder jumps to the coarse rung and must then
        # STOP. Reassigning a Python loop variable does not do that -- the
        # next iteration overwrites it and the walk carries on from where it
        # was, re-running rungs that had already been passed.
        queue = list(range(len(STRATEGIES)))
        while queue:
            i = queue.pop(0)
            if i in skip:
                continue
            # Stop ADDING to the wait once the budget is gone.
            #
            # Each rung is a fresh interpreter that loads gmsh and tries the
            # whole solid again, and on a part with a few hundred surfaces a
            # failed rung costs the best part of a minute. Walking all seven
            # is how a single analysis reached five minutes. Past the
            # deadline the ladder makes ONE more attempt, at the coarsest
            # setting with a reduced element budget, and reports that it did
            # -- a coarse answer that arrives is worth more than an exact one
            # that is still meshing, as long as nobody is told it was exact.
            left = MESH_DEADLINE_S - (time.time() - t_ladder)
            if left <= 0 and not capped and i < len(STRATEGIES) - 2:
                capped = True
                i = len(STRATEGIES) - 2        # "curvature off, coarse"
                queue = []                     # this attempt is the last one
                if i in skip:
                    break
            # FIX 1 -- the timeout must not be able to kill a rung that is
            # merely heavy. `budget + 20` off an 8 s deadline is 28 s, and the
            # first rung of a 149-tooth gear needs about 40. Floor it.
            budget = int(max(MESH_RUNG_MIN_S, min(300, left if left > 0 else 0)))
            # FIX 2 -- do NOT cut the element budget on the capped attempt.
            #
            # This line used to read `tgt = int(target_tets * (0.45 if capped
            # else 1.0))`, and the cut defeated itself: the worker's refusal
            # threshold is derived from the target, so asking for fewer
            # elements TIGHTENED the test the attempt had to pass. Measured on
            # the part that reported this: the capped rung produced 9,192
            # tetrahedra -- under the first rung's own threshold of 11,200 --
            # and was rejected because it was being judged against 3,575. The
            # deadline turned a slow success into a fast total failure. The
            # coarse rung is coarse because of its SETTINGS; the budget it is
            # measured against stays the same one.
            tgt = int(target_tets)
            t0 = time.time()
            try:
                # FIX 3 -- a timed-out rung is a failed rung, not a failed
                # request. subprocess.run raises TimeoutExpired, nothing caught
                # it, and with the old `timeout=300` it could never fire so the
                # gap never showed. Shortening the timeout made it reachable,
                # and the raw exception then escaped _mesh_step, run() and the
                # endpoint -- no ladder, no fallback, no readable message.
                r = subprocess.run(
                    [sys.executable, "-m", "app.vol_worker", sp, out,
                     str(tgt), str(i), str(int(max_accept))],
                    cwd=root, env=env, capture_output=True, timeout=budget)
            except subprocess.TimeoutExpired:
                spent.append((STRATEGIES[i][0], time.time() - t0))
                errs.append("%s: still meshing after %d s, abandoned"
                            % (STRATEGIES[i][0], budget))
                continue
            spent.append((STRATEGIES[i][0], time.time() - t0))
            if r.returncode == 0 and os.path.exists(out):
                with np.load(out) as d:
                    nodes = np.array(d["nodes"], dtype=np.float64)
                    tets = np.array(d["tets"]).astype(np.int64)
                    label = str(d["note"]) if "note" in d.files else ""
                if i:
                    # Say where the wait went. A part that takes four minutes
                    # to mesh looks, from the outside, exactly like one that
                    # has hung; the difference is that several settings were
                    # tried and the early ones failed slowly. Printing the
                    # attempts and their seconds turns an opaque wait into
                    # something the reader can act on.
                    tried = ", ".join("%s %.0f s" % (n, t) for n, t in spent)
                    cap = ("  The finest settings were skipped because "
                           "meshing passed its %.0f s limit -- treat small "
                           "features as approximate. " % MESH_DEADLINE_S
                           ) if capped else ""
                    note = (cap + "meshed with the '%s' fallback: the standard "
                            "settings could not mesh this solid (%s). "
                            "%d settings were tried, %.0f s in all (%s) -- "
                            "that is where the wait went. The stress field is "
                            "real; treat fine detail near small features with "
                            "a little caution."
                            % (label or STRATEGIES[i][0], errs[0],
                               len(spent), time.time() - t_ladder, tried))
                elif capped:
                    note = ("Meshing passed its %.0f s limit, so the finer "
                            "settings were not tried -- treat small features "
                            "as approximate." % MESH_DEADLINE_S)
                elif "elements (" in label:
                    # The worker appends the overshoot to its own label when a
                    # mesh came in over the wished-for budget. Say so plainly:
                    # it is a real loss of resolution and the reason is the
                    # part, not the settings.
                    note = ("This solid would not mesh as finely as asked "
                            "(%s) -- its small faces force a minimum element "
                            "count. The stress field is real; treat the peak "
                            "at small features as approximate." % label)
                break
            err = (r.stderr or b"").decode("utf8", "replace").strip()
            last = err.splitlines()[-1] if err else "no message"
            errs.append("%s: %s" % (STRATEGIES[i][0], last[:110]))

            # Do not spend a minute on a setting that cannot fix THIS failure.
            #
            # "Invalid boundary mesh (overlapping facets)" is decided by one
            # gmsh option, Mesh.AngleToleranceFacetOverlap, which is the last
            # number in every row of the ladder. A later rung that leaves it
            # unchanged fails in exactly the same way, and on a solid with a
            # few hundred surfaces finding that out costs the best part of a
            # minute. The standard rung and the HXT rung carry the same
            # tolerance, so on this error the second one was pure waiting.
            if "overlap" in last.lower():
                def knobs(s):
                    """The settings that can change a SURFACE mesh.

                    Curvature segments, the minimum-size factor, the facet
                    overlap tolerance, and whether OCC healing runs. Not
                    Algorithm3D: that chooses how tetrahedra are recovered
                    from a surface mesh gmsh has already validated, so it
                    cannot change whether the validation passed.
                    """
                    return (s[1], s[3], s[4], bool(s[5]) if len(s) > 5
                            else False)

                for j in range(i + 1, len(STRATEGIES)):
                    if j not in skip and knobs(STRATEGIES[j]) == \
                            knobs(STRATEGIES[i]):
                        skip.add(j)
                        errs.append("%s: skipped, it changes only the 3D "
                                    "algorithm, which runs after the check "
                                    "that just failed" % STRATEGIES[j][0])

            # Same economy for the element-count floor. When a rung meshes
            # successfully but its coarsest mesh is still past what the solver
            # can carry, the only thing that lowers that floor is less
            # curvature refinement -- measured on a 149-tooth gear, 151,884
            # elements at 12 curvature segments against 83,802 with curvature
            # off. A rung carrying the SAME curvature setting will floor in the
            # same place, so trying it is 30 s spent to be told the same thing.
            if "coarsest mesh" in last:
                for j in range(i + 1, len(STRATEGIES)):
                    if j not in skip and STRATEGIES[j][1] >= STRATEGIES[i][1]:
                        skip.add(j)
                        errs.append("%s: skipped, it refines on curvature as "
                                    "much as the setting that just hit the "
                                    "element ceiling" % STRATEGIES[j][0])
            try:
                os.unlink(out)
            except Exception:
                pass
        if nodes is None:
            # Name the real obstacle. A solid whose coarsest possible mesh is
            # still too big for the solver has not "failed to mesh" -- it
            # meshed, and the answer was too large to factorise. Telling the
            # user their file failed, when what it needs is to be simplified
            # or analysed as a plate, sends them looking in the wrong place.
            floors = [e for e in errs if "coarsest mesh" in e]
            if floors and len(floors) == len([e for e in errs
                                              if "skipped" not in e]):
                # Each entry reads "<rung>: BudgetExceeded: <sentence>". Drop
                # both prefixes: the rung name is noise here (every rung said
                # the same thing) and the exception's class name is an
                # implementation detail the reader cannot act on.
                why = floors[-1].split("BudgetExceeded: ")[-1].rstrip(". ")
                raise RuntimeError(
                    "this solid is too finely featured for this server to "
                    "solve — " + why
                    + ". Simplify the small features (suppress fillets, gear "
                      "teeth or a bolt circle), or analyse it as a plate "
                      "instead of a solid.")
            raise RuntimeError(
                "volume meshing failed at every setting. Attempts -- "
                + " | ".join(errs))
        _cache_put(key, nodes, tets, note)
        return nodes, tets, note
    finally:
        shutil.rmtree(td, ignore_errors=True)


def plate_thickness_of(nodes_mm, plate_ratio=0.18):
    """Measured thickness of a meshed solid, or None if it isn't plate-like.

    Same PCA trick as the 2D path (see step3d.plate_frame): the thin direction
    is the smallest principal axis, and the thickness is the spread along it.
    Fitting the part's own axes rather than reading the bounding box matters
    for exactly one common case -- a plate exported at an angle, where every
    global bbox span is large and none of them is the thickness.

    Returns None rather than a number for a genuine 3D body. A bellcrank with a
    boss on it has no single thickness, and reporting the narrowest thing about
    it as "the thickness" would be worse than admitting there isn't one.
    """
    from .step3d import plate_aspect
    v = np.asarray(nodes_mm, dtype=np.float64)
    if v.ndim != 2 or v.shape[0] < 4:
        return None
    try:
        thin, diameter = plate_aspect(v)
    except Exception:
        return None
    if thin <= 0 or diameter <= 0 or (thin / diameter) > plate_ratio:
        return None
    return float(thin)


def _mesh_image(data: bytes, thickness_mm: float, px_per_mm=None,
                layers: int = 3, target_tets: int = TARGET_TETS):
    """Image bytes → (nodes_mm, tets) by extruding the flat triangulation."""
    from .geometry import extract_polygons
    from .mesh import build_mesh
    from .fem3d import extrude

    exterior, holes, (W, H) = extract_polygons(data)

    # The flat solver's default triangulation is ~5000 elements, which is right
    # for a plane problem and catastrophic here: extrusion multiplies it by
    # layers x 3, so 5000 triangles becomes 60000 tets and a 76-second solve.
    # Aim the 2D pass at a budget that lands the extruded count near TARGET_TETS
    # instead. Accuracy through the thickness comes from the elements being
    # quadratic, not from stacking more of them.
    budget = max(400, int(target_tets / max(1, 3 * layers)))
    bb = ((max(p[0] for p in exterior) - min(p[0] for p in exterior)) *
          (max(p[1] for p in exterior) - min(p[1] for p in exterior)))
    pts, tris = build_mesh(exterior, holes,
                           max_area=max(1.0, bb / float(budget)))[:2]
    if px_per_mm is None:
        px_per_mm = max(W, H) / 150.0

    # extrude() works in metres, so hand it metres and scale the result back to
    # the millimetres solve_solid expects. Keeping one unit convention at the
    # boundary is cheaper than tracking two through the solver.
    m_per_px = 1.0 / (px_per_mm * 1000.0)
    t_m = max(0.0005, thickness_mm / 1000.0)
    nodes_m, tets = extrude(np.asarray(pts, float), np.asarray(tris, np.int64),
                            t_m, m_per_px, layers=layers)
    return nodes_m * 1000.0, tets, (W, H), len(holes), px_per_mm


# ---------------------------------------------------------------------------
# Mesh check: refine at the hot spots and solve again (ADDED 2026-12-21)
#
# The first mesh is sized from the GEOMETRY (curved faces get fine elements),
# which knows nothing about where the stress actually peaks. The 2D path has
# re-meshed from its first answer for a long time (analysis.refine_by_field);
# the solid path had no such pass, and the 2026-12-19 mesh study showed what
# that costs: the plate-with-hole peak read -1.86 % at the app's 8.5k elements
# and +0.46 % at 49k. This pass halves the element size in a few balls round
# the hottest surface points, solves again, and REPORTS how far the peak
# moved -- a two-mesh check, the honest kind, not a claim of convergence.
#
# Nothing here is learned or remembered between parts: the zones come from
# this part's own first solve, and the same part always gets the same zones.
# ---------------------------------------------------------------------------
REFINE_HOT = 0.70          # surface points at >= 70 % of the reported peak
REFINE_MAX_ZONES = 4
REFINE_RADIUS = 2.0        # zone radius, in local element sizes
REFINE_SHRINK = 0.6        # element size inside a zone, vs the first mesh
# Whole-analysis budget for deciding whether the check runs by itself. Past
# it the first answer is returned and the app offers the check as a button.
REFINE_BUDGET_S = float(os.environ.get("CADAI_REFINE_BUDGET_S", "10"))


def _local_size(nodes_mm, tets):
    """Mean length of the edges meeting at each node (mm)."""
    t = np.asarray(tets)[:, :4]
    P = np.asarray(nodes_mm, float)
    n = P.shape[0]
    acc, cnt = np.zeros(n), np.zeros(n)
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        L = np.linalg.norm(P[t[:, a]] - P[t[:, b]], axis=1)
        for c in (a, b):
            np.add.at(acc, t[:, c], L)
            np.add.at(cnt, t[:, c], 1)
    return acc / np.maximum(cnt, 1)


def hot_zones(res, nodes_mm, tets, *, hot=None, max_zones=None):
    """Balls round the hottest surface points of a solved part.

    Only points the reported peak is taken from get a vote: the clamp and load
    collars are excluded (vexcl), because the stress there is singular and
    grows without limit as the mesh refines -- refining it would chase a
    number that means nothing. Greedy: the hottest point seeds a zone, every
    hot point inside it is covered, repeat."""
    from scipy.spatial import cKDTree
    hot = REFINE_HOT if hot is None else hot
    max_zones = REFINE_MAX_ZONES if max_zones is None else max_zones
    V = np.asarray(res.get("verts") or [], float).reshape(-1, 3)
    pct = np.asarray(res.get("vpct") or [], float)
    if V.shape[0] == 0 or pct.shape[0] != V.shape[0]:
        return []
    ex = np.asarray(res.get("vexcl") or np.zeros(len(pct)), int).astype(bool)
    cand = np.where((pct >= hot) & ~ex)[0]
    if cand.size == 0:
        return []
    cand = cand[np.argsort(-pct[cand], kind="stable")]
    h_node = _local_size(nodes_mm, tets)
    _d, near = cKDTree(np.asarray(nodes_mm, float)).query(V[cand])
    zones = []
    covered = np.zeros(cand.size, bool)
    for i in range(cand.size):
        if covered[i]:
            continue
        h = float(h_node[near[i]])
        r = REFINE_RADIUS * h
        c = V[cand[i]]
        zones.append({"c": [round(float(x), 4) for x in c],
                      "r": round(r, 4), "h": round(REFINE_SHRINK * h, 4)})
        covered |= np.linalg.norm(V[cand] - c, axis=1) <= r
        if len(zones) >= max_zones:
            break
    return zones


def _mesh_step_zones(data, target_tets, max_accept, zones):
    """The refined mesh: the graded rung only, with the zones added.

    No ladder. The first pass already found out which rung meshes this solid;
    the caller only gets here when that was the graded one, and if adding the
    zones breaks it the check is simply skipped -- the first answer stands."""
    import json
    import hashlib
    zj = json.dumps(zones, sort_keys=True)
    key = _cache_key(data, target_tets) + hashlib.sha256(
        zj.encode()).hexdigest()[:12]
    hit = _cache_get(key)
    if hit is not None:
        return hit[0], hit[1]
    td = tempfile.mkdtemp(prefix="stressviz_ref_")
    try:
        sp = os.path.join(td, "part.step")
        out = os.path.join(td, "vol.npz")
        zp = os.path.join(td, "zones.json")
        with open(sp, "wb") as fh:
            fh.write(data)
        with open(zp, "w") as fh:
            fh.write(zj)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        r = subprocess.run(
            [sys.executable, "-m", "app.vol_worker", sp, out,
             str(int(target_tets)), "0", str(int(max_accept)), zp],
            cwd=root, env=env, capture_output=True,
            timeout=int(max(30, MESH_RUNG_MIN_S)))
        if r.returncode != 0 or not os.path.exists(out):
            err = (r.stderr or b"").decode("utf8", "replace").strip()
            raise RuntimeError(err.splitlines()[-1] if err else "no message")
        with np.load(out) as d:
            nodes = np.array(d["nodes"], dtype=np.float64)
            tets = np.array(d["tets"]).astype(np.int64)
        _cache_put(key, nodes, tets, "")
        return nodes, tets
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _verdict(change_pct):
    """One plain sentence on what a peak change between two meshes means."""
    a = abs(change_pct)
    if a < 2.0:
        return "settled"
    if a <= 5.0:
        return "still moving"
    return "unsettled"


def run(data: bytes, *, filename="part", material="Aluminum 6061-T6",
        mode="structural", load_case="cantilever", orientation="horizontal",
        load=500.0, thickness_mm=6.35, px_per_mm=None,
        target_tets=TARGET_TETS, picks=None, refine="auto", system=None):
    """Solid stress map. Returns the payload the 3D viewer paints.

    refine: "auto" runs the mesh check (STEP files only) when the estimate
    says it fits REFINE_BUDGET_S, otherwise returns the first answer with
    refine_offered set; True always runs it; False never does.

    system: optional dict, filled with the solved system behind the returned
    answer (the refined one when the mesh check ran) for app/crosscheck.py."""
    t_run = time.time()
    from .fem3d import solve_solid

    from .fem3d import _mkl_spsolve

    mat = materials.get(material)
    name = (filename or "").lower()
    extra = {}

    # Direct factorisation cost grows much faster than the element count, so a
    # machine without PARDISO gets a coarser mesh rather than a four-minute
    # wait. 9k tets still resolves the bores and the neutral plane; it just
    # reports peak stress a couple of percent differently.
    target_tets, max_p2, max_accept, slow = _budget(target_tets)
    if slow:
        extra["solver_note"] = (
            "No PARDISO on this machine, so the mesher is ASKED for about "
            f"{target_tets:,} elements — SuperLU's memory grows faster than "
            "the element count, and a bigger mesh is not a slow answer, it is "
            "no answer at all. A part whose small faces force more than that "
            "gets what it forces, and is solved with linear elements instead; "
            "the mesh note below says when that happened.")

    is_step = name.endswith(".step") or name.endswith(".stp")
    _mesh_note = ""
    if is_step:
        nodes_mm, tets, _mesh_note = _mesh_step(data, target_tets, max_accept)
        if _mesh_note:
            extra["mesh_note"] = _mesh_note
        extra["geometry_source"] = "STEP solid (true 3D geometry)"
        # The typed thickness has no effect on this path -- the solver is
        # chewing the real solid, so the number is a readout, not an input. It
        # still gets measured and returned, because leaving the box showing the
        # 6.35 mm default next to a solve of a 1/8" plate reads as "the tool
        # ignored my file", and that is the one impression a stress tool cannot
        # afford to give.
        _meas = plate_thickness_of(nodes_mm)
        if _meas is not None:
            thickness_mm = round(_meas, 3)
            extra["thickness_source"] = "measured from the STEP solid"
        else:
            thickness_mm = None
            extra["thickness_source"] = (
                "not applicable — this is a solid, not a constant-thickness plate")
    else:
        nodes_mm, tets, size, nholes, px_per_mm = _mesh_image(
            data, thickness_mm, px_per_mm, target_tets=target_tets)
        extra["geometry_source"] = (
            f"silhouette extruded {thickness_mm:g} mm "
            f"(constant thickness assumed)")
        extra["thickness_source"] = "as entered — a photo carries no thickness"
        extra["image_size"] = list(size)
        extra["holes"] = nholes

    # Last gate before the expensive part. The mesher aims at a budget but the
    # geometry gets a vote, so what actually came back is what has to be
    # judged -- and it has to be judged HERE, because the failure downstream is
    # the process being killed mid-factorisation, which no try/except can
    # catch and nothing writes to the log.
    n_nodes = int(np.asarray(nodes_mm).shape[0])
    est_dofs = int(P2_DOFS_PER_NODE * n_nodes)
    quadratic = est_dofs <= max_p2
    extra["mesh_tets"] = int(np.asarray(tets).shape[0])
    extra["est_p2_dofs"] = est_dofs
    if not quadratic:
        extra["element_note"] = (
            f"This mesh came back at {n_nodes:,} nodes, about {est_dofs:,} "
            f"quadratic unknowns, past the {max_p2:,} this server can "
            "factorise. Solved with linear tetrahedra instead. Linear tets are "
            "stiff in bending, so treat the peak stress as an underestimate "
            "and the deflection as optimistic — the shape of the field is "
            "still right, the magnitude is the part to distrust.")

    t_mesh1 = time.time() - t_run
    t0 = time.time()
    solved = None if system is None else {}
    res = solve_solid(nodes_mm, tets, E=mat["E"], nu=mat["nu"],
                      load_case=load_case, orientation=orientation,
                      load=float(load), quadratic=quadratic,
                      picks=picks, system=solved)
    t_solve1 = time.time() - t0

    # ---- mesh check -------------------------------------------------------
    # Only on a STEP solid meshed by the graded rung with quadratic elements:
    # a fallback rung's mesh cannot take the zones, and a linear mesh's peak
    # is a known underestimate, so a "change" between two of them would be a
    # number with no meaning.
    extra["refine_pass"] = False
    if is_step and refine and quadratic and not _mesh_note:
        why_not = None
        zones = hot_zones(res, nodes_mm, tets)
        n1 = int(np.asarray(tets).shape[0])
        if not zones:
            why_not = "no hot spot away from the supports and loads"
        else:
            # Keep the refined mesh inside what this server can solve with
            # quadratic elements: drop the coolest zones until it fits.
            from .vol_worker import _zone_tets
            dofs_per_tet = est_dofs / max(n1, 1)
            while zones and dofs_per_tet * (n1 + 0.5 * _zone_tets(zones)) \
                    > max_p2:
                zones = zones[:-1]
            if not zones:
                why_not = "a finer mesh would not fit this server's solver"
        est_n2 = n1 + 0.5 * _zone_tets(zones) if zones else n1
        # Time estimate from THIS run's own timings: the solve scales a little
        # faster than the element count, the remesh costs what the first
        # one did (or a couple of seconds when that came from the cache).
        est_t2 = (max(t_mesh1, 2.0)
                  + t_solve1 * (est_n2 / max(n1, 1)) ** 1.2)
        extra["refine_estimate_s"] = round(est_t2, 1)
        if why_not is None and refine == "auto" and \
                (time.time() - t_run) + est_t2 > REFINE_BUDGET_S:
            why_not = "budget"
        if why_not is None:
            try:
                t0 = time.time()
                nodes2, tets2 = _mesh_step_zones(data, target_tets,
                                                 max_accept, zones)
                n2 = int(np.asarray(nodes2).shape[0])
                if P2_DOFS_PER_NODE * n2 > max_p2:
                    raise RuntimeError("refined mesh past the quadratic limit")
                solved2 = None if system is None else {}
                res2 = solve_solid(nodes2, tets2, E=mat["E"], nu=mat["nu"],
                                   load_case=load_case,
                                   orientation=orientation, load=float(load),
                                   quadratic=True, picks=picks,
                                   system=solved2)
                p1, p2 = float(res["peak_vm"]), float(res2["peak_vm"])
                change = 100.0 * (p2 / p1 - 1.0) if p1 > 0 else 0.0
                extra["refine_pass"] = True
                extra["refine_zones"] = len(zones)
                extra["refine_mesh1_tets"] = n1
                extra["refine_peak1_vm"] = p1 * MODE_KT.get(mode, 1.0)
                extra["refine_change_pct"] = round(change, 2)
                extra["refine_verdict"] = _verdict(change)
                extra["refine_seconds"] = round(time.time() - t0, 1)
                extra["mesh_tets"] = int(np.asarray(tets2).shape[0])
                extra["est_p2_dofs"] = int(P2_DOFS_PER_NODE * n2)
                extra.pop("refine_estimate_s", None)
                res, solved = res2, solved2
            except Exception as ex:          # the first answer still stands
                extra["refine_error"] = str(ex)[:200]
        elif why_not == "budget":
            extra["refine_offered"] = True
        else:
            extra["refine_skipped"] = why_not

    if system is not None:
        try:
            from . import crosscheck
            system.update(crosscheck.freeze(solved, mat["E"], mat["nu"]))
        except Exception:       # an extra must never cost the user the answer
            system.clear()

    # Same stress-concentration multiplier the flat path applies, so a part
    # analysed both ways reports one safety factor, not two.
    kt = MODE_KT.get(mode, 1.0)
    peak = res["peak_vm"] * kt
    allow, allow_note = materials.allowable(mat)
    res.update(extra)
    res["material"] = material
    res["material_info"] = materials.info(material)
    res["mode"] = mode
    res["peak_vm"] = peak
    res["allowable_pa"] = allow
    res["allowable_note"] = allow_note
    res["safety_factor"] = (allow / peak) if (allow > 0 and peak > 0) else None
    res["thickness_mm"] = thickness_mm
    res["px_per_mm"] = px_per_mm
    res["is_3d"] = True
    return res
