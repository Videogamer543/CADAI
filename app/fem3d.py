"""
3D tetrahedral linear-elastic FEM — the solver behind the solid stress map.

This is a real volume solve, not the flat one painted onto a 3D shape. Every
node has three displacement degrees of freedom, the stress tensor has all six
components, and the von Mises field is recovered from the full tensor. That
matters most for exactly the parts you'd uncheck "2D plate" for: a bracket with
a bent flange, a gearbox plate with a boss, a welded tube. Plane stress assumes
the geometry is a constant-thickness slice loaded in its own plane, and none of
those are.

Conventions are deliberately shared with the 2D solver in fem.py so the two
pictures mean the same thing:

* the colour scale is referenced to a high percentile of the field with a
  Saint-Venant collar around the supports removed, because clamp stress in
  linear elasticity is singular and does not converge;
* percentiles are weighted by each node's share of the VOLUME, so refining the
  mesh near a fillet does not slide the colour scale;
* the same gamma stretch puts the volume-median at mid-scale, so a part is not
  one flat green with a red speck;
* the same four bands (critical / high / caution / low) label the callouts.

P2 (10-node) tetrahedra are used for the same reason the 2D solver uses P2
triangles: a 4-node tet has constant strain, is severely over-stiff in bending,
and reports a stress field that is piecewise-flat. In 3D that costs about seven
times the degrees of freedom of P1 on the same mesh, so the mesh is sized to
keep the total solvable rather than the element count impressive.
"""
from __future__ import annotations
import os
import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import (
    MeshTet, Basis, FacetBasis, ElementTetP1, ElementTetP2, ElementVector,
    BilinearForm, LinearForm, Functional, asm, condense, solve,
)
from skfem.helpers import ddot, sym_grad, trace

from .fem import REF_PCTL, PEAK_PCTL, BANDS, _band, _wpercentile


def _lame3(E: float, nu: float):
    """True 3D Lamé constants.

    Not the plane-stress pair fem.py uses. lambda = E*nu/((1+nu)(1-2nu)) is the
    one that belongs in a volume solve; feeding the plane-stress value to a
    tetrahedral model makes the part measurably too soft in hydrostatic
    compression, which is precisely where a thick section differs from a plate.
    """
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def boundary_faces(tets):
    """The triangles that bound a tet mesh: every face used by exactly one tet.

    Generic on purpose. Both mesh sources -- gmsh's own surface elements and the
    extruded 2D triangulation -- go through this, so the surface can never
    disagree with the volume it is supposed to wrap. Extracting it from the tets
    themselves also means no bookkeeping about which way a prism was split.
    """
    t = np.asarray(tets, np.int64)
    f = np.vstack([t[:, [0, 1, 2]], t[:, [0, 1, 3]],
                   t[:, [0, 2, 3]], t[:, [1, 2, 3]]])
    key = np.sort(f, axis=1)
    _, first, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    return f[first[cnt == 1]]


def extrude(pts2d, tris2d, thickness_m, m_per_px, layers=4):
    """A flat triangulation -> a tet mesh of the real plate.

    Used when the upload is an image rather than a STEP file: there is no solid
    to mesh, but there is an outline and a thickness, and those define one. The
    prism over each triangle is split into three tets by SORTED GLOBAL INDEX,
    which is what makes the split consistent -- two neighbouring prisms share a
    quad face, and if they disagree about which way its diagonal runs the mesh
    is torn along that face and the solve is meaningless.

    Four layers, not one. The whole reason to run this in 3D is to let the
    section bend, and bending needs at least a couple of elements through the
    thickness to represent the linear strain that does the work.
    """
    p = np.asarray(pts2d, float) * float(m_per_px)
    t = np.asarray(tris2d, np.int64)
    n = p.shape[0]
    L = max(2, int(layers))
    z = np.linspace(-0.5 * thickness_m, 0.5 * thickness_m, L + 1)
    nodes = np.concatenate(
        [np.column_stack([p, np.full(n, zk)]) for zk in z], axis=0)

    s = np.sort(t, axis=1)                  # a<b<c, globally consistent
    a, b, c = s[:, 0], s[:, 1], s[:, 2]
    tets = []
    for k in range(L):
        lo, hi = k * n, (k + 1) * n
        a0, b0, c0 = a + lo, b + lo, c + lo
        a1, b1, c1 = a + hi, b + hi, c + hi
        tets.append(np.column_stack([a0, b0, c0, c1]))
        tets.append(np.column_stack([a0, b0, c1, b1]))
        tets.append(np.column_stack([a0, b1, c1, a1]))
    return nodes, np.vstack(tets)


def _fix_orientation(nodes, tets):
    """Make every tet positively oriented. A negative Jacobian is a mesh with a
    hole punched in its stiffness matrix, and skfem will not warn about it."""
    p = np.asarray(nodes, float)
    t = np.asarray(tets, np.int64).copy()
    d = p[t[:, 1:]] - p[t[:, [0]]]
    bad = np.linalg.det(d) < 0
    if bad.any():
        t[bad] = t[bad][:, [0, 2, 1, 3]]
    return t


def _pca_frame(p):
    """The part's own axes: longest, mid, thinnest.

    Taken from the node cloud rather than the world bounding box, because a
    STEP file is exported in whatever frame the modeller happened to use. A rail
    drawn on the diagonal has a near-cubic world bbox and no obvious span
    direction; its own principal axes have one.
    """
    c = p.mean(axis=0)
    _, sv, vt = np.linalg.svd(p - c, full_matrices=False)
    order = np.argsort(-sv)
    ax = vt[order]
    # Extent along each axis, which is what the load case actually cares about
    # -- a singular value is a spread, not a length.
    ext = np.array([np.ptp((p - c) @ ax[i]) for i in range(3)])
    order2 = np.argsort(-ext)
    return c, ax[order2], ext[order2]


def _callouts(xyz, vm_pct, vm_norm, keep, on_surface, vm_pa=None,
              hot_cut=0.32, n_hot=14, n_cool=8):
    """Named weak and strong points, picked on the SURFACE only.

    A callout buried in the middle of a solid labels something nobody can see,
    and on a thick part most of the volume is interior. Suppression is by true
    3D distance so two badges never land on opposite faces of the same thin wall
    and read as two separate findings.
    """
    idx = np.where(keep & on_surface)[0]
    if idx.size == 0:
        return []
    span = float(np.ptp(xyz, axis=0).max()) or 1.0
    gap = span * 0.10

    def pick(cand, rank, limit):
        out = []
        for i in cand[np.argsort(-rank[cand])]:
            if len(out) >= limit:
                break
            if all(np.linalg.norm(xyz[i] - xyz[j]) > gap for j in out):
                out.append(int(i))
        return out

    def mpa(i):
        # The real stress at the node, so a hover can quote a number instead of
        # only a colour. Absent for a caller that has no field to hand.
        return None if vm_pa is None else float(vm_pa[i])

    hot = idx[vm_pct[idx] >= hot_cut]
    cool = idx[vm_norm[idx] <= 0.38]
    res = []
    for i in pick(hot, vm_pct, n_hot):
        res.append({"x": float(xyz[i, 0]), "y": float(xyz[i, 1]),
                    "z": float(xyz[i, 2]), "kind": "hot",
                    "pct": float(vm_pct[i]), "vm": mpa(i),
                    "band": _band(float(vm_norm[i]))})
    for i in pick(cool, -vm_norm, n_cool):
        res.append({"x": float(xyz[i, 0]), "y": float(xyz[i, 1]),
                    "z": float(xyz[i, 2]), "kind": "safe",
                    "pct": float(vm_pct[i]), "vm": mpa(i), "band": "low"})
    return res


def _mkl_spsolve():
    """scipy's spsolve (SuperLU) or Intel PARDISO if it can be reached.

    SuperLU factorises a 3D elasticity matrix by brute force: on the 180k-dof
    test part it took 237 s, which is not a web request. PARDISO does the same
    job on the same matrix in a few seconds because it is multithreaded and
    knows the matrix is symmetric. It is an optional dependency, so everything
    here degrades quietly -- a missing pypardiso, or an MKL runtime pip did not
    put where the loader looks, just means the slower path.
    """
    import os
    import ctypes.util
    if not os.environ.get("PYPARDISO_MKL_RT") and \
            not ctypes.util.find_library("mkl_rt"):
        for cand in ("/usr/local/lib/libmkl_rt.so.3",
                     "/usr/lib/x86_64-linux-gnu/libmkl_rt.so.3"):
            if os.path.exists(cand):
                os.environ["PYPARDISO_MKL_RT"] = cand
                break
    try:
        from pypardiso import spsolve as _ps
        return _ps, "PARDISO (MKL)"
    except Exception:
        return None, None


def _rigid_modes(basis):
    """Six rigid-body modes (3 translations, 3 rotations) at every dof.

    ADDED 2026-11-28 for the AMG solver below. Smoothed-aggregation multigrid
    needs to be told what the "free" motions of an elastic body are -- the
    near-nullspace -- or it converges like plain Jacobi. Built from the dof
    locations and from which displacement component each dof carries. The
    component comes from scikit-fem's own dof tables (nodal_dofs, edge_dofs:
    one row per component for an ElementVector), not from an assumed ordering.
    """
    X = np.asarray(basis.doflocs, float)               # (3, ndofs)
    comp = np.full(X.shape[1], -1, int)
    for table in ("nodal_dofs", "edge_dofs", "facet_dofs", "interior_dofs"):
        tab = np.asarray(getattr(basis, table, np.empty((0, 0))))
        if tab.size and tab.shape[0] == 3:
            for c in range(3):
                comp[tab[c]] = c
    if (comp < 0).any():
        return None
    x = X - X.mean(axis=1, keepdims=True)
    B = np.zeros((X.shape[1], 6))
    for c in range(3):
        B[comp == c, c] = 1.0                           # translations
    # rotations: about z (-y, x, 0), about x (0, -z, y), about y (z, 0, -x)
    m0, m1, m2 = comp == 0, comp == 1, comp == 2
    B[m0, 3] = -x[1, m0]; B[m1, 3] = x[0, m1]          # about z
    B[m1, 4] = -x[2, m1]; B[m2, 4] = x[1, m2]          # about x
    B[m2, 5] = -x[0, m2]; B[m0, 5] = x[2, m0]          # about y
    return B


def _amg_solve(sysm, basis):
    """Conjugate gradients preconditioned by smoothed-aggregation AMG.

    ADDED 2026-11-28. SuperLU factorises the whole matrix, and its memory and
    time grow much faster than the mesh -- 8,100 P2 tets took 11 s and that is
    what kept the 3D path off a 5-10 s target. CG + AMG never forms a factor:
    memory stays near the size of the matrix and time grows close to linearly.
    Optional like PARDISO: no pyamg, or no convergence, falls through to
    SuperLU, so a bad wheel can never make the answer wrong, only slower.
    """
    try:
        import pyamg
        from scipy.sparse.linalg import cg
    except Exception:
        return None
    A, b, I = sysm[0].tocsr(), np.asarray(sysm[1], float), sysm[3]
    B = _rigid_modes(basis)
    if B is None:
        return None
    B = B[I]
    # coarse_solver="splu": pyamg's default forms a DENSE pseudo-inverse of
    # the coarsest level, which was 4 of the 10.7 s on a 70k-dof plate. A
    # sparse LU there gives the same answer (rel. diff 4e-10) in 5.8 s.
    ml = pyamg.smoothed_aggregation_solver(A, B=B, max_coarse=500,
                                           coarse_solver="splu")
    M = ml.aspreconditioner(cycle="V")
    # rtol 1e-7: measured against a 1e-11 reference on the same plate, the
    # displacement error was 1.3e-9 of the largest displacement -- six orders
    # of magnitude below anything the stress map can show -- and it saves a
    # further ~1 s over 1e-9.
    try:
        x, info = cg(A, b, rtol=1e-7, maxiter=800, M=M)
    except TypeError:                                   # scipy < 1.12
        x, info = cg(A, b, tol=1e-7, maxiter=800, M=M)
    if info != 0 or not np.all(np.isfinite(x)):
        return None
    return x


def _balanced_pins(basis, p, f, tol=1e-3):
    """Dofs of a 3-2-1 pin set if the load vector f is self-balanced, else
    None. ADDED 2026-11-29 (see the call in solve_solid).

    Balanced = the resultant force and the resultant moment are both tiny
    next to the loads themselves (tol, relative). Then three far-apart corner
    nodes A, B, C are pinned: A in x, y and z; B in the two global directions
    most across AB; C in the global direction most normal to plane ABC. That
    pattern stops all six rigid motions and nothing else -- it is checked, not
    assumed: the six rigid-body modes restricted to the pinned dofs must have
    full rank, and a degenerate choice is retried with other corners.
    """
    B = _rigid_modes(basis)
    if B is None:
        return None
    mag = float(np.abs(f).sum())
    if mag <= 0:
        return None
    X = np.asarray(basis.doflocs, float)               # (3, ndofs), metres
    L = float(np.ptp(X, axis=1).max()) or 1.0
    # B's columns are unit translations and rotations about the centroid, so
    # B^T f is (Fx, Fy, Fz, Mz, Mx, My); scale the moments by the part size.
    r = B.T @ f
    if np.abs(r[:3]).max() > tol * mag or np.abs(r[3:]).max() > tol * mag * L:
        return None
    nd = basis.nodal_dofs
    P = np.asarray(p, float)
    c = P.mean(axis=0)
    ctr, ax, _ = _pca_frame(P)
    sa = (P - ctr) @ ax[0]
    sb = (P - ctr) @ ax[1]
    cand = [(int(np.argmax(sa)), int(np.argmin(sa)), int(np.argmax(sb))),
            (int(np.argmax(sa)), int(np.argmin(sa)), int(np.argmin(sb))),
            (int(np.argmax(sb)), int(np.argmin(sb)), int(np.argmax(sa)))]
    for a, b, cc in cand:
        if len({a, b, cc}) < 3:
            continue
        ab = P[b] - P[a]
        ab = ab / (np.linalg.norm(ab) or 1.0)
        nrm = np.cross(P[b] - P[a], P[cc] - P[a])
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm = nrm / np.linalg.norm(nrm)
        across = list(np.argsort(np.abs(ab)))[:2]       # most across AB
        normal = int(np.argmax(np.abs(nrm)))
        dofs = [int(nd[i][a]) for i in range(3)] \
            + [int(nd[i][b]) for i in across] + [int(nd[normal][cc])]
        if np.linalg.matrix_rank(B[dofs, :], tol=1e-9 * L) == 6:
            return np.asarray(dofs, np.int64)
    return None


def _linsolve(K, f, D, basis=None):
    """Solve K u = f with the essential dofs in D held at zero.

    Ordered fastest-first with a fallback at every step, because the machine
    this ships to is a Windows laptop with whatever wheels happened to install.
    CHANGED 2026-11-28: AMG-preconditioned CG is tried after PARDISO and
    before SuperLU (see _amg_solve).
    """
    sysm = condense(K, f, D=D)
    ps, name = _mkl_spsolve()
    if ps is not None:
        try:
            A = sysm[0].tocsr()
            u = np.zeros(K.shape[0])
            u[sysm[3]] = ps(A, np.asarray(sysm[1], float))
            if np.all(np.isfinite(u)):
                return u, name
        except Exception:
            pass
    if basis is not None:
        try:
            x = _amg_solve(sysm, basis)
            if x is not None:
                u = np.zeros(K.shape[0])
                u[sysm[3]] = x
                return u, "CG + AMG (pyamg)"
        except Exception:
            pass
    return solve(*sysm), "SuperLU (scipy)"


def _outward_facet_normals(m, boundary, pts, mids):
    """Unit OUTWARD normal per boundary facet, and whether the sign is real.

    The sign matters and the mesh does not supply it. skfem orders a facet's
    vertices however the mesher left them, so the cross product points into
    the part as often as out of it. Without a sign an alignment test has to be
    taken in absolute value, and then the far face of a plate -- whose normal
    is exactly anti-parallel -- passes it, so selecting the top of a thin
    sheet also selects the bottom.

    Each boundary facet belongs to exactly one tetrahedron, so the direction
    from that tetrahedron's centroid towards the facet is outward by
    construction. Returns (normals, True) when that worked and (normals,
    False) when there was no element map to orient against, so the caller can
    fall back to the unsigned test rather than trusting a sign it does not
    have.
    """
    fn = np.cross(pts[:, 1, :] - pts[:, 0, :], pts[:, 2, :] - pts[:, 0, :],
                  axis=0)
    fl = np.sqrt((fn ** 2).sum(axis=0))
    fl[fl <= 0.0] = 1.0
    fn = fn / fl
    try:
        host = np.asarray(m.f2t)[0, boundary]
        tc = np.asarray(m.p)[:, np.asarray(m.t)[:, host]].mean(axis=1)
        out = np.sign(((mids - tc) * fn).sum(axis=0))
        out[out == 0] = 1.0
        return fn * out, True
    except Exception:
        return fn, False


def _plane_basis(n):
    """Two orthonormal in-plane axes from a normal, chosen deterministically.

    Both the polygon and the facets have to land in the SAME 2D frame or the
    point-in-polygon test is comparing two different drawings. Deriving the
    frame here, from the normal alone, means the browser never has to send it
    and the two can never disagree.
    """
    n = np.asarray(n, float)
    n = n / (np.linalg.norm(n) or 1.0)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 \
        else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u = u / (np.linalg.norm(u) or 1.0)
    v = np.cross(n, u)
    return u, v


def _inside_polygon(px, py, poly):
    """Ray casting, vectorised over all the facets at once.

    poly is (k, 2). Returns a boolean array over the points. The usual
    crossing-number rule: count the edges a ray to +x passes through.
    """
    inside = np.zeros(px.shape, bool)
    k = poly.shape[0]
    for i in range(k):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % k]
        if y1 == y2:
            continue
        straddles = (y1 > py) != (y2 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xx = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        inside ^= straddles & (px < xx)
    return inside


def _region_facets(m, boundary, pts, mids, pick):
    """Part of a face: the facets inside a boundary drawn on it.

    A whole face is often more than is wanted -- a bearing presses on an arc
    of a bore, a bolt head bears on a washer-sized patch of a flat one. This
    is the same plane test a face selection does, with one more condition:
    projected into the plane, the facet's midpoint has to fall inside the
    polygon the user drew.

    The polygon arrives as points in space, on the face. Projecting it here
    with the same basis as the facets keeps the two in one frame.
    """
    # CHANGED 2026-11-29: a region can also arrive as "polys", a LIST of
    # polygons, and a facet must fall inside every one of them. The 3D viewer's
    # line tool sends one polygon per line drawn across the face: the line,
    # extended past the face's edges, closed by a wide loop round the side the
    # user clicked. Inside all of them = on the clicked side of every line, and
    # the face's own edges bound the rest because only facets lying on this
    # face's plane are considered at all. The old single "poly" (a closed
    # outline) still works exactly as before.
    all_polys = []
    if len(pick.get("poly") or []) >= 3:
        all_polys.append(pick["poly"])
    all_polys += [q for q in (pick.get("polys") or []) if len(q or []) >= 3]
    if not all_polys:
        return None
    raw = all_polys[0]
    n = np.array([float(pick.get("nx", 0.0)), float(pick.get("ny", 0.0)),
                  float(pick.get("nz", 0.0))])
    if float(np.linalg.norm(n)) <= 0.0:
        return None
    u, v = _plane_basis(n)
    n = n / float(np.linalg.norm(n))
    c = np.array([float(pick.get("x", 0.0)), float(pick.get("y", 0.0)),
                  float(pick.get("z", 0.0))]) * 1e-3
    P = np.asarray(raw, float) * 1e-3                      # (k, 3) in metres
    rel = P - c
    poly = np.stack([rel @ u, rel @ v], axis=1)

    fn, signed = _outward_facet_normals(m, boundary, pts, mids)
    rel_f = mids - c[:, None]
    fx = (rel_f * u[:, None]).sum(axis=0)
    fy = (rel_f * v[:, None]).sum(axis=0)
    flat = np.abs((rel_f * n[:, None]).sum(axis=0))
    tol = max(float(pick.get("tol", 0.0)), 0.05) * 1e-3

    inside = _inside_polygon(fx, fy, poly)
    for extra in all_polys[1:]:                 # inside EVERY polygon
        Q = np.asarray(extra, float) * 1e-3 - c
        inside &= _inside_polygon(fx, fy, np.stack([Q @ u, Q @ v], axis=1))

    align = (fn * n[:, None]).sum(axis=0)
    if signed:
        # Same one-off sign decision as a face pick: the tessellation's winding
        # is arbitrary, so only the relative direction is trusted, and it is
        # settled on one reference facet near the middle of the drawn region.
        # CHANGED 2026-11-29: that reference is chosen among facets that are
        # ON the plane and INSIDE the region. The middle of a strip or a ring
        # can sit over a hole, and the nearest facet was then on the hole's
        # wall, whose normal is square to the face -- one sign wobble there
        # rejected the entire region (found testing the line tool: a strip
        # between two lines across a plate with a central hole).
        # ...and FACING along the plane normal (either way -- the sign is what
        # is being decided): wall facets touching the face's edge sit within
        # the plane tolerance too.
        cand = np.where((flat <= tol) & inside & (np.abs(align) >= 0.86))[0]
        pool = cand if cand.size else np.arange(flat.size)
        near = int(pool[np.argmin(flat[pool] + np.hypot(fx[pool], fy[pool]))])
        if float(align[near]) < 0.0:
            align = -align
    else:
        align = np.abs(align)
    keep = (flat <= tol) & (align >= 0.86) & inside
    if keep.any():
        return boundary[keep]
    # Nothing inside the outline. Returning an empty set would drop the
    # condition silently, so fall back to the single facet closest to the
    # middle of what was drawn -- wrong in extent, right in kind, and visible
    # as a point rather than a region.
    inring = np.where(flat <= 3.0 * tol)[0]
    if inring.size:
        j = inring[int(np.argmin(np.hypot(fx[inring], fy[inring])))]
        return boundary[[int(j)]]
    return boundary[[int(np.argmin(flat))]]


def _patch_facets(m, boundary, pts, mids, d, pick):
    """A selected face of ANY shape, carried as sampled points with normals.

    A plane cannot describe the wall of a bore or the inside of a domed
    pocket, and those are faces a person expects to be able to select -- in
    any CAD package, clicking a cylindrical face selects the whole cylinder.
    The first version of this refused them and quietly placed a point instead,
    which is the behaviour that prompted the rewrite.

    So the viewer sends the face as a cloud: a few hundred points spread over
    it, each with the surface normal there, plus one radius. A boundary facet
    joins the selection when its midpoint is near SOME sample and it faces the
    same way as that sample. Nothing in that depends on the face being flat,
    or on the two meshes agreeing about anything beyond position in space --
    which is the same principle the single-point pick already rests on, with
    one point turned into many.

    The normal test is doing real work, not tidying up. The samples are spaced
    across the face, so the radius has to be wide enough to cover the gaps
    between them -- wide enough, on a thin wall, to reach the far side. The
    far side's outward normal is reversed, so it fails the test and is left
    alone.
    """
    smp = pick.get("pts") or []
    if not smp:
        return boundary[d <= max(float(pick.get("r", 0.0)), 1e-6) * 1e-3]
    s = np.asarray(smp, float)
    sp = s[:, 0:3].T * 1e-3                     # (3, n) sample positions
    sn = s[:, 3:6].T                            # (3, n) sample normals
    nl = np.sqrt((sn ** 2).sum(axis=0))
    nl[nl <= 0.0] = 1.0
    sn = sn / nl
    r = max(float(pick.get("r", 0.0)), 1e-6) * 1e-3

    fn, signed = _outward_facet_normals(m, boundary, pts, mids)

    # Nearest sample to each facet, and how far. A KD-tree because the facet
    # count runs to tens of thousands and the sample count to a few hundred,
    # and the all-pairs matrix is the kind of thing that works on the test
    # part and runs the server out of memory on a real one.
    try:
        from scipy.spatial import cKDTree
        near_i = cKDTree(sp.T).query(mids.T)[1]
        dist = np.sqrt(((mids - sp[:, near_i]) ** 2).sum(axis=0))
    except Exception:
        dd = np.sqrt(((mids[:, :, None] - sp[:, None, :]) ** 2).sum(axis=0))
        near_i = np.argmin(dd, axis=1)
        dist = dd[np.arange(dd.shape[0]), near_i]

    ref = sn[:, near_i]
    # One global sign decision, not one per facet.
    #
    # Which means absolute orientation is deliberately NOT used: a tessellator
    # may wind a face either way and the viewer cannot tell which, so a test
    # that trusted the sign would reject half of all correct selections. What
    # survives the flip is the RELATIVE orientation inside the patch, and that
    # is what the test needs -- the far side of a thin wall faces the opposite
    # way to the samples near it however the whole set is signed, so it is
    # still refused.
    align = (fn * ref).sum(axis=0)
    if signed:
        closest = int(np.argmin(dist))
        if float(align[closest]) < 0.0:
            align = -align
    else:
        align = np.abs(align)

    keep = (dist <= r) & (align >= 0.5)
    if keep.any():
        return boundary[keep]
    keep = (dist <= 2.0 * r) & (align >= 0.0)
    if keep.any():
        return boundary[keep]
    return boundary[[int(np.argmin(dist))]]


def _pick_facets3d(m, pick, boundary=None):
    """Boundary facets of a tet mesh inside a clicked sphere.

    The three-dimensional twin of _pick_facets in app/fem.py, and deliberately
    the same shape: a centre, a radius, and whatever boundary falls inside.
    The viewer ray-picks a point on the visible surface and sends it in
    millimetres -- the units the STEP file and this function's `nodes_mm`
    argument both use -- so nothing has to agree about scale beyond that.

    A sphere, rather than a face index, because the tessellation the viewer
    draws and the tetrahedral surface the solver holds are two different
    meshes of the same solid. A facet number from one is meaningless in the
    other; a point in space means the same thing in both.

    The same reasoning carries a selected FACE across, as shape="plane": the
    viewer grows a patch of its own triangles out from the click while the
    normal holds, and sends the plane that patch lies in -- a point, a normal,
    and a radius covering it. Here that becomes three tests on the solver's own
    boundary: near the plane, aimed the same way, and inside the radius. The
    alignment test is the one that does the real work, because a plane through
    a part also passes through whatever is on the far side of it, and without
    checking which way a facet faces, selecting the top of a 6 mm plate also
    selects the bottom of it.
    """
    if boundary is None:
        boundary = m.boundary_facets()
    boundary = np.asarray(boundary, np.int64)
    if boundary.size == 0:
        return boundary
    fv = np.asarray(m.facets)[:, boundary]               # (3, k) vertex ids
    pts = np.asarray(m.p)[:, fv]                         # (3, 3, k)
    mids = pts.mean(axis=1)
    c = np.array([float(pick.get("x", 0.0)), float(pick.get("y", 0.0)),
                  float(pick.get("z", 0.0))]) * 1e-3
    r = max(float(pick.get("r", 0.0)), 1e-6) * 1e-3
    d = np.sqrt(((mids - c[:, None]) ** 2).sum(axis=0))
    shape = str(pick.get("shape") or "")
    if shape == "region":
        got = _region_facets(m, boundary, pts, mids, pick)
        if got is not None:
            return got
    if shape == "patch":
        return _patch_facets(m, boundary, pts, mids, d, pick)
    if shape != "plane":
        return boundary[d <= r]

    n = np.array([float(pick.get("nx", 0.0)), float(pick.get("ny", 0.0)),
                  float(pick.get("nz", 0.0))])
    ln = float(np.linalg.norm(n))
    if ln <= 0.0:
        return boundary[d <= r]
    n = n / ln
    # Band half-thickness. Generous enough that a tetrahedral surface's own
    # facet midpoints -- which sit a fraction of an element inside the
    # tessellated skin the viewer drew -- still read as on the plane.
    tol = max(float(pick.get("tol", 0.0)), 0.05) * 1e-3

    # OUTWARD facet normals, resolved rather than assumed.
    #
    # The sign matters and neither source can supply it. skfem orders a
    # facet's vertices however the mesher left them, so the cross product
    # points into the part as often as out of it, and the viewer's own winding
    # is no more trustworthy. Without a sign the alignment test has to be
    # taken in absolute value, and then the far face of a plate -- whose normal
    # is exactly anti-parallel -- passes it, so selecting the top of a 1 mm
    # sheet also selects the bottom.
    #
    # Each boundary facet belongs to exactly one tetrahedron, so the direction
    # from that tetrahedron's centroid towards the facet is outward by
    # construction. That settles the solver's side of it; the pick's normal is
    # then signed to agree with the facet nearest the click, which is the one
    # piece of geometry both the viewer and the solver certainly agree about.
    fn, signed = _outward_facet_normals(m, boundary, pts, mids)
    if signed:
        near = int(np.argmin(d))
        if float((fn[:, near] * n).sum()) < 0.0:
            n = -n
    align = (fn * n[:, None]).sum(axis=0)
    if not signed:
        align = np.abs(align)
    flat = np.abs(((mids - c[:, None]) * n[:, None]).sum(axis=0))
    keep = (d <= r) & (flat <= tol) & (align >= 0.86)
    if keep.any():
        return boundary[keep]
    # Never hand back an empty face: a plane that matched nothing would
    # silently drop the condition, and a dropped support is a free-floating
    # part. Relax once, then fall back to the single nearest facet -- the same
    # thing a point pick would have selected. Not the whole sphere of radius r:
    # r spans the FACE, and a sphere that wide reaches round the edges of the
    # part and clamps three sides instead of one.
    keep = (d <= r) & (flat <= 3.0 * tol) & (align >= 0.5)
    if keep.any():
        return boundary[keep]
    return boundary[[int(np.argmin(d))]]


def solve_solid(nodes_mm, tets, *, E=69e9, nu=0.33, load_case="cantilever",
                orientation="horizontal", load=500.0, quadratic=True,
                picks=None, system=None):
    """
    system   : optional dict, filled with the system that was solved so
               app/crosscheck.py can hand it to CalculiX. Read-only extra:
               it changes nothing in the solve.
    nodes_mm : (N,3) node coordinates in MILLIMETRES (STEP's native unit)
    tets     : (M,4) tetrahedra
    load     : total applied force, newtons

    Returns a payload shaped for the 3D viewer: surface geometry, a normalised
    von Mises value per surface vertex, banded callouts, and the same scale
    metadata the 2D map reports.
    """
    p_mm = np.asarray(nodes_mm, float)
    p = p_mm * 1e-3                                   # solve in SI
    t = _fix_orientation(p, tets)
    m = MeshTet(p.T.copy(), t.T.copy())

    e = ElementVector(ElementTetP2() if quadratic else ElementTetP1())
    basis = Basis(m, e, intorder=2)
    sbasis = Basis(m, ElementTetP1(), intorder=2)
    N = p.shape[0]

    lam, mu = _lame3(E, nu)

    @BilinearForm
    def stiffness(u, v, w):
        return (2.0 * mu * ddot(sym_grad(u), sym_grad(v)) +
                lam * trace(sym_grad(u)) * trace(sym_grad(v)))

    K = asm(stiffness, basis)

    # ---- load case, in the part's own frame -----------------------------
    ctr, ax, ext = _pca_frame(p)
    span_ax = ax[0]
    # "Horizontal" loads the part edgewise (along its wider cross-section
    # direction); "vertical" loads it flatwise, across the thin direction. On a
    # plate that is the difference between a beam on edge and a beam laid flat,
    # which is most of the answer, so it is reported back rather than assumed
    # silently.
    load_ax = ax[1] if orientation == "horizontal" else ax[2]
    s = (p - ctr) @ span_ax
    s0, s1 = float(s.min()), float(s.max())
    span = max(s1 - s0, 1e-12)
    band, fband = span * 0.06, span * 0.02
    two_ends = load_case in ("ss_center", "ss_dist", "fixed_fixed")

    def coord_of(x):
        return (np.asarray(x).T - ctr) @ span_ax

    def facets_where(fn):
        try:
            return np.asarray(m.facets_satisfying(fn), np.int64)
        except Exception:
            return np.array([], np.int64)

    fix_lo = facets_where(lambda x: coord_of(x) <= s0 + fband)
    if fix_lo.size == 0:
        fband = span * 0.05
        fix_lo = facets_where(lambda x: coord_of(x) <= s0 + fband)
    fix_hi = facets_where(lambda x: coord_of(x) >= s1 - fband) if two_ends \
        else np.array([], np.int64)
    fixed_facets = np.unique(np.concatenate([fix_lo, fix_hi])) \
        if fix_hi.size else fix_lo

    # ---- clicked features win over the banded guess ---------------------
    # Same rule as the 2D path: what was pointed at replaces what was guessed,
    # and nothing is merged. See app/fem.py for why adding to the preset's
    # supports instead of replacing them makes the part stiffer than it is.
    picks = [q for q in (picks or []) if isinstance(q, dict)]
    sup_picks = [q for q in picks if q.get("role") in ("fixed", "support")]
    load_picks = [q for q in picks if q.get("role") == "load"]
    bnd3 = np.asarray(m.boundary_facets(), np.int64)
    picked_support = False
    if sup_picks:
        got = [_pick_facets3d(m, q, bnd3) for q in sup_picks]
        got = [g for g in got if g.size]
        if got:
            fixed_facets = np.unique(np.concatenate(got))
            picked_support = True

    fixed_nodes = (s <= s0 + fband)
    if two_ends:
        fixed_nodes |= (s >= s1 - fband)
    if picked_support and fixed_facets.size:
        fixed_nodes = np.zeros(N, bool)
        vids = np.unique(np.asarray(m.facets)[:, fixed_facets])
        fixed_nodes[vids[(vids >= 0) & (vids < N)]] = True
    if fixed_facets.size:
        D = np.asarray(basis.get_dofs(fixed_facets).flatten(), np.int64)
    else:
        nd = basis.nodal_dofs
        D = np.concatenate([nd[i][fixed_nodes] for i in range(3)])

    # ---- Neumann traction -----------------------------------------------
    f = np.zeros(basis.N)
    applied = "traction"
    load_nodes = np.zeros(N, bool)

    def facet_area(fac):
        if fac is None or np.asarray(fac).size == 0:
            return 0.0

        @Functional
        def one(w):
            return 1.0 + 0.0 * w.x[0]
        try:
            return float(asm(one, FacetBasis(m, ElementTetP1(),
                                             facets=fac, intorder=2)))
        except Exception:
            return 0.0

    if load_picks:
        # Clicked load points. A point with no direction of its own takes the
        # load case's direction and its share of the total -- the same rule as
        # the 2D solver, for the same reason: pointing at the spot is the whole
        # instruction, and demanding a vector as well turns it into a form.
        bare = [q for q in load_picks
                if not (q.get("fx") or q.get("fy") or q.get("fz")
                        or q.get("pressure"))]
        share = (float(load) / len(bare)) if bare else 0.0
        parts, used = [], []
        for q in load_picks:
            sel = _pick_facets3d(m, q, bnd3)
            if sel.size == 0:
                continue
            A = facet_area(sel)
            if A <= 0:
                continue
            # Pressure: a traction along the surface normal, the one load an
            # arrow cannot express, and the natural thing to put on a bore now
            # that a bore can be selected in one click. The 2D solver has had
            # this since the Lame check; without it here, selecting a bore and
            # typing a pressure fell through to the "no direction given" branch
            # with a zero total and returned a part under no stress at all --
            # a silent zero, which is the worst answer a stress tool can give.
            #
            # The traction on a surface under pressure p is -p*n with n the
            # material's OUTWARD normal, so on the wall of a bore -- where the
            # outward normal points into the hole -- it pushes the material
            # away from the axis, which is what internal pressure does.
            pr = float(q.get("pressure") or 0.0)
            if pr:
                @LinearForm
                def pressload(v, w, pr=pr):
                    dd = np.zeros_like(v[0])
                    for i in range(3):
                        dd = dd + w.n[i] * v[i]
                    return -pr * dd

                parts.append(asm(pressload, FacetBasis(m, e, facets=sel,
                                                       intorder=2)))
                # CHANGED 2026-11-29: a pressure-only face is NOT added to the
                # load collar that is left out of the reported peak. That
                # collar exists for forces on small areas, whose local stress
                # is an artefact of where the force was put. Pressure is a
                # smooth load spread over the whole face with no singularity,
                # and the face it acts on is usually the hottest place in the
                # part -- the bore of a pipe. Excluding it reported a 40 MPa
                # pipe's bore 18% low (76.4 vs Lame's 93.3 MPa von Mises).
                if not (q.get("fx") or q.get("fy") or q.get("fz")):
                    continue
                used.append(sel)
            din = q.get("dir_in")
            if q.get("fx") or q.get("fy") or q.get("fz"):
                vec = np.array([float(q.get("fx") or 0.0),
                                float(q.get("fy") or 0.0),
                                float(q.get("fz") or 0.0)])
            elif din is not None and np.linalg.norm(np.asarray(din, float)) > 1e-9:
                # ADDED 2026-11-29: a direction chosen on the part (the
                # Streamlit 3D viewer's "into the face" or a model axis).
                # Same share of the total as a bare pick; only where it points
                # changes. Without this, "into the face" was drawn into the
                # face but solved along the load-case axis.
                dv = np.asarray(din, float)
                vec = share * dv / np.linalg.norm(dv)
            else:
                vec = -share * np.asarray(load_ax, float)
            trac = vec / A                                # N/m^2, per axis

            @LinearForm
            def pickload(v, w, trac=trac):
                d = np.zeros_like(v[0])
                for i in range(3):
                    d = d + trac[i] * v[i]
                return d

            parts.append(asm(pickload, FacetBasis(m, e, facets=sel,
                                                  intorder=2)))
            used.append(sel)
        if parts:
            for vec in parts:
                f = f + vec
            if used:                    # empty when every load is pressure
                lf_all = np.unique(np.concatenate(used))
                try:
                    vids = np.unique(np.asarray(m.facets)[:, lf_all])
                    load_nodes[vids[(vids >= 0) & (vids < N)]] = True
                except Exception:
                    pass
            applied = "picked features"
        else:
            applied = "picked features matched no surface"
    elif load_case == "ss_dist":
        @Functional
        def volume(w):
            return 1.0 + 0.0 * w.x[0]
        V = float(asm(volume, sbasis)) or 1.0
        body = load / V                                   # N/m^3

        @LinearForm
        def bodyload(v, w):
            d = np.zeros_like(v[0])
            for i in range(3):
                d = d + load_ax[i] * v[i]
            return -body * d
        f = asm(bodyload, basis)
        applied = "body force"
    else:
        if load_case in ("ss_center", "fixed_fixed"):
            mid = 0.5 * (s0 + s1)
            lf = facets_where(lambda x: np.abs(coord_of(x) - mid) <= band)
        else:
            lf = facets_where(lambda x: coord_of(x) >= s1 - band)
        A = facet_area(lf)
        if lf.size and A > 0:
            trac = load / A                               # N/m^2

            @LinearForm
            def edgeload(v, w):
                d = np.zeros_like(v[0])
                for i in range(3):
                    d = d + load_ax[i] * v[i]
                return -trac * d
            f = asm(edgeload, FacetBasis(m, e, facets=lf, intorder=2))
            try:
                vids = np.unique(np.asarray(m.facets)[:, lf])
                load_nodes[vids[(vids >= 0) & (vids < N)]] = True
            except Exception:
                pass
        else:
            sel = (s >= s1 - band) & (~fixed_nodes)
            idx = np.where(sel)[0]
            if idx.size:
                for i in range(3):
                    f[basis.nodal_dofs[i][idx]] += -load * load_ax[i] / idx.size
                load_nodes[idx] = True
            applied = "lumped nodal (no facets found)"

    # ---- self-balanced loads with no support: three pins --------------
    # ADDED 2026-11-29. A pipe under internal pressure, or a part pulled by
    # equal and opposite forces, needs no support: the loads cancel. But with
    # nothing held the stiffness matrix is singular (the part could float or
    # spin), and before this the load-case guess clamped one end instead,
    # which is a different problem with a different answer. When the user
    # placed loads, placed NO support, and those loads balance, the part is
    # held by three pins -- 6 single-component constraints in a 3-2-1 pattern,
    # exactly enough to stop it floating and no more. A statically determinate
    # set like that carries no reaction under a balanced load, so it changes
    # nothing in the stress; the Lame check in tools/validate3d.py is the
    # proof (the answer matches the closed form only if the pins are idle).
    support_note = None
    if load_picks and not sup_picks and applied == "picked features":
        pins = _balanced_pins(basis, p, f)
        if pins is not None:
            D = pins
            fixed_nodes = np.zeros(N, bool)       # no clamp collar to exclude
            support_note = (
                "No support was marked and the loads balance, so the part is "
                "held by three pins that only stop it floating; they carry "
                "no load.")
        else:
            support_note = (
                "No support was marked, so one end was held by the load-case "
                "guess. Mark a support -- or, if the loads should balance on "
                "their own (pressure, equal and opposite forces), check them.")

    u, solver_name = _linsolve(K, f, D, basis=basis)
    if system is not None:
        system.update(K=K, f=f, D=D, u=u, basis=basis)

    nd = basis.nodal_dofs
    disp = np.sqrt(sum(u[nd[i]] ** 2 for i in range(3)))

    # ---- full 3D stress tensor at the quadrature points ------------------
    g = basis.interpolate(u).grad                  # (3,3,nelem,nqp)
    eps = [[0.5 * (g[i, j] + g[j, i]) for j in range(3)] for i in range(3)]
    tr = eps[0][0] + eps[1][1] + eps[2][2]
    sig = [[2.0 * mu * eps[i][j] + (lam * tr if i == j else 0.0)
            for j in range(3)] for i in range(3)]
    sxx, syy, szz = sig[0][0], sig[1][1], sig[2][2]
    sxy, syz, szx = sig[0][1], sig[1][2], sig[2][0]
    vmq = np.sqrt(np.maximum(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) +
        3.0 * (sxy ** 2 + syz ** 2 + szx ** 2), 0.0))

    @BilinearForm
    def mass(a, b, w):
        return a * b

    @LinearForm
    def rhs(v, w):
        return w["vm"] * v

    @LinearForm
    def unit(v, w):
        return v + 0.0 * w.x[0]

    M = asm(mass, sbasis)
    vm_node = None
    if quadratic and os.environ.get("CADAI_STRESS_P2", "1") != "0":
        # CHANGED 2026-11-28: recover nodal stress from a QUADRATIC projection
        # of the six stress components, then take von Mises at the vertices.
        # The old path projected von Mises itself onto LINEAR nodal values. A
        # P2 displacement gives a stress that varies linearly inside each
        # element, and a linear continuous fit of that smooths the rim of a
        # bore downward -- the peak is exactly where the fit is worst. Fitting
        # the components (von Mises is not linear in them, so projecting it
        # directly is a second error) on P2 keeps the gradient at the rim.
        try:
            from scipy.sparse.linalg import splu
            # intorder 4: a P2 mass matrix integrates degree-4 products, and at
            # order 2 it is badly under-integrated (tested on a smooth field:
            # max error 22 on values of order 3). The stress is re-evaluated
            # at the same order-4 points so the right-hand side matches.
            q2 = Basis(m, ElementTetP2(), intorder=4)
            g4 = Basis(m, e, intorder=4).interpolate(u).grad
            e4 = [[0.5 * (g4[i, j] + g4[j, i]) for j in range(3)]
                  for i in range(3)]
            tr4 = e4[0][0] + e4[1][1] + e4[2][2]

            def s4(i, j):
                return 2.0 * mu * e4[i][j] + (lam * tr4 if i == j else 0.0)
            lu = splu(asm(mass, q2).tocsc())
            vid = np.asarray(q2.nodal_dofs[0])
            comp = {}
            for key, (i, j) in (("xx", (0, 0)), ("yy", (1, 1)),
                                ("zz", (2, 2)), ("xy", (0, 1)),
                                ("yz", (1, 2)), ("zx", (2, 0))):
                comp[key] = lu.solve(
                    np.asarray(asm(rhs, q2, vm=s4(i, j))))[vid]
            v = np.sqrt(np.maximum(
                0.5 * ((comp["xx"] - comp["yy"]) ** 2
                       + (comp["yy"] - comp["zz"]) ** 2
                       + (comp["zz"] - comp["xx"]) ** 2)
                + 3.0 * (comp["xy"] ** 2 + comp["yz"] ** 2
                         + comp["zx"] ** 2), 0.0))
            vm_node = np.zeros(N)
            vm_node[:min(N, v.size)] = v[:N]
        except Exception:
            vm_node = None
    cap_vm = float(vmq.max()) if vmq.size else 0.0
    if vm_node is None:
        vm_node = spsolve(M.tocsr(), asm(rhs, sbasis, vm=vmq))
    else:
        # CHANGED 2026-11-28: the ceiling on the recovered field was the
        # largest von Mises at any QUADRATURE point. Quadrature points sit
        # inside elements, never on the surface, so at a bore -- where stress
        # climbs steeply toward the rim -- that ceiling sits below the rim
        # value and silently clipped the very peak this tool reports. The
        # quadratic recovery is allowed to reach the rim; the ceiling stays
        # only as a guard against a runaway fit (1.6x the interior maximum).
        cap_vm = 1.6 * cap_vm
    vm_node = np.clip(np.nan_to_num(vm_node), 0.0, cap_vm)
    vm_node = np.asarray(vm_node, float).ravel()[:N]
    if vm_node.size < N:
        vm_node = np.pad(vm_node, (0, N - vm_node.size))
    # Each node's share of the volume: the 3D analogue of the nodal areas the
    # plane solver weights its percentiles by, and it comes straight out of the
    # basis rather than from a hand-rolled sum over elements.
    wts_all = np.abs(np.asarray(asm(unit, sbasis), float).ravel()[:N])

    # ---- Saint-Venant collar --------------------------------------------
    collar = np.zeros(N, bool)

    def ball(seed, radius):
        if not seed.any() or radius <= 0:
            return np.zeros(N, bool)
        try:
            from scipy.spatial import cKDTree
            return cKDTree(p[seed]).query(p)[0] <= radius
        except Exception:
            lo, hi = s[seed].min() - radius, s[seed].max() + radius
            return (s >= lo) & (s <= hi)

    if fixed_nodes.any() and (~fixed_nodes).any():
        w_bc = float(max(ext[1], 1e-9)) if fixed_nodes.sum() > 1 else 0.0
        collar = ball(fixed_nodes,
                      float(np.clip(max(w_bc, 0.06 * span),
                                    0.05 * span, 0.20 * span)))
    if load_nodes.any() and (~load_nodes).any():
        collar |= ball(load_nodes, float(np.clip(0.03 * span,
                                                 0.02 * span, 0.08 * span)))

    keep = ~collar
    if int(keep.sum()) < max(12, int(0.05 * N)):
        keep, singular = np.ones(N, bool), 0
    else:
        singular = int(collar.sum())

    # The colour scale is fitted to the SURFACE, not to the whole volume, and
    # this is the one place where the 3D map has to depart from the flat one.
    # A plate in bending is near zero stress along its neutral plane, and in a
    # solid mesh most nodes are interior -- so a volume-wide median sits far
    # below anything you can actually see. Fitting the gamma stretch to that
    # median lifts the whole visible skin into orange and the map reports a part
    # as hot everywhere. Only the surface is ever painted, so only the surface
    # gets a vote on the scale.
    surf = boundary_faces(t)
    sv = np.unique(surf)
    on_surface = np.zeros(N, bool)
    on_surface[sv] = True

    scale_set = keep & on_surface
    if int(scale_set.sum()) < max(12, int(0.02 * N)):
        scale_set = keep
    clean, wts = vm_node[scale_set], wts_all[scale_set]
    ref = _wpercentile(clean, wts, REF_PCTL)
    peak_true = float(vm_node.max()) if vm_node.size else 0.0
    # CHANGED (2026-11-28): the reported peak is the MAXIMUM of the field
    # outside the clamp/load collars, not its 99.5th area percentile. This is
    # the same fix app/fem.py got in "report true peak stress"; the solid path
    # was missed. A hole's concentration is a tiny patch of surface, so any
    # area percentile reports the plate around the rim instead of the rim.
    # Measured on a 200 x 50 x 6.35 plate with a 10 mm hole in tension:
    # percentile read 6.85 MPa against a reference of 9.89 MPa (-31%).
    peak_clean = float(clean.max()) if clean.size else 0.0
    ref = ref if ref > 0 else (peak_true if peak_true > 0 else 1.0)

    vm_lin = np.clip(vm_node / ref, 0.0, 1.0)
    gamma = 1.0
    med = _wpercentile(clean, wts, 50.0) / ref
    if 1e-6 < med < 0.35:
        gamma = float(np.clip(np.log(0.35) / np.log(med), 0.40, 1.0))
    vm_norm = np.power(vm_lin, gamma)
    ramp = [float(ref * (x ** (1.0 / gamma))) for x in (0, .25, .5, .75, 1.)]

    hot_ref = float(clean.max()) if clean.size else peak_true
    vm_pct = np.clip(vm_node / (hot_ref if hot_ref > 0 else ref), 0.0, 1.0)

    # ---- surface payload -------------------------------------------------
    remap = np.full(N, -1, np.int64)
    remap[sv] = np.arange(sv.size)

    callouts = _callouts(p_mm, vm_pct, vm_norm, keep, on_surface, vm_pa=vm_node)

    mn, mx = p_mm.min(axis=0), p_mm.max(axis=0)
    return {
        "verts": np.round(p_mm[sv], 3).tolist(),
        "tris": remap[surf].astype(int).tolist(),
        "vnorm": np.round(vm_norm[sv], 4).tolist(),
        "vpct": np.round(vm_pct[sv], 4).tolist(),
        # ADDED 2026-11-29 for the von Mises panel: the stress itself (Pa) at
        # each surface vertex, and whether that vertex sits in a clamp/load
        # collar (excluded from the reported peak, as above).
        "vvm": np.round(vm_node[sv], 0).tolist(),
        "vexcl": (~keep[sv]).astype(int).tolist(),
        "callouts": callouts,
        "bands": {name: cut for cut, name in BANDS},
        "bbox": {"min": mn.tolist(), "max": mx.tolist(),
                 "spans": (mx - mn).tolist()},
        "axes": {"span": span_ax.tolist(), "load": load_ax.tolist(),
                 "extents_mm": (ext * 1e3).tolist(),
                 # Whether "the long axis" is a real feature of the part or an
                 # artefact of the mesh. On a round part the two large extents
                 # are equal to within meshing noise, so the PCA that picks the
                 # span axis is choosing between directions that differ by a
                 # fraction of a percent -- and it lands differently on every
                 # remesh. Measured on a 36-tooth pulley: the span axis flipped
                 # between -X and -Y across three mesh densities and the peak
                 # stress moved 8.5 / 22.8 / 1.6 MPa with it. That is not
                 # convergence, it is a coin toss, and a stress tool that hides
                 # it is worse than one that admits it.
                 "span_ambiguous": bool(ext[1] > 0.85 * ext[0]),
                 "span_margin": (float(ext[0] / ext[1])
                                 if ext[1] > 0 else 0.0)},
        "load_dir_name": ("edgewise (in the wide direction)"
                          if orientation == "horizontal"
                          else "flatwise (across the thin direction)"),
        "peak_vm": peak_clean if peak_clean > 0 else peak_true,
        "peak_vm_raw": peak_true,
        "scale_ref_vm": ref,
        "ramp_vm": ramp,
        "disp_gamma": gamma,
        "max_disp_m": float(disp.max()) if disp.size else 0.0,
        "singular_nodes_excluded": singular,
        "element": "P2 tet (quadratic)" if quadratic else "P1 tet (linear)",
        "load_applied_as": applied,
        "support_note": support_note,                     # ADDED 2026-11-29
        # Echoed so the viewer can show whether a ray-picked point actually
        # landed on the solver's surface. The tessellation on screen and the
        # tetrahedral surface underneath are different meshes, so a click that
        # looks fine can still fall outside every facet -- and silence would
        # make that look like a solve that simply ignored it.
        "picked": bool(picked_support or load_picks),
        "picked_features": int(len(picks)),
        "picked_support_pts": [[float(v) for v in q]
                               for q in (np.asarray(m.p)[:, np.asarray(
                                   m.facets)[:, fixed_facets]].mean(axis=1).T
                                   * 1e3)[:400]] if picked_support else [],
        "n_nodes": int(N),
        "n_dofs": int(basis.N),
        "n_elems": int(t.shape[0]),
        "n_surf_tris": int(surf.shape[0]),
        "load_case": load_case,
        "solver": "3D tetrahedral",
        "linear_solver": solver_name,
    }
