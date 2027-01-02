/* CADAI 3D viewer -- a Streamlit custom component (st.components.v2).

   Ported from the 3D tab of the old static/index.html: the same software
   renderer (painter's algorithm on a 2D canvas, back-face culling on an
   orientation worked out once per part), the same orbit / pan / zoom, the
   same Supported / Bears load x Point / Face / Region picking, the same
   marker handling (click to select, drag to move, Backspace to delete, click
   a selected load again to turn it), and the same stress painting with
   callouts. Added: a von Mises panel and a click-to-probe readout.

   Everything that moves the camera stays in the browser. Python hears from
   this component only when the list of picks changes (state "picks"), so
   orbiting the part never reruns the app.

   Data in (from streamlit_app.py):
     fid      id of the file on screen (state resets when it changes)
     tess     {v: flat xyz, t: flat triangle indices} -- step3d.tessellate
     res      null, or the solved surface: {rid, v, t, vn, vvm, vexcl,
              callouts, ramp, peak, allow, sf, kt, stats, info}
     saved    picks to restore (after a page reload)
     height   px
     viewOnly true for the CalculiX viewer (ADDED 2027-01-02): orbit, zoom and
              read stress, no placing. res then holds one surface and several
              paints of it: {rid, v, t, vexcl, maps: {calculix, cadai,
              difference}}; the switch between them stays in the browser.
   State out:
     picks    {full: [...], post: [...]}  -- post is what the solver reads
*/

const STATES = new Map();

const COL = {fixed: '#7dd3fc', load: '#ffd166'};
const BAND3D = {critical: '#ff2b2b', high: '#f97316', caution: '#eab308', low: '#22c55e'};
const BAND_WORD = {critical: 'CRITICAL', high: 'HIGH', caution: 'CAUTION', low: 'LOW'};
const DRAG_PIXEL_SCALE = 0.5;

// Directions a FORCE on the solid can point. "Into the face" needs a face
// normal; a curved face has none, so it starts on a model axis instead.
const DIR3 = [
  {k: 'face', v: null, lbl: 'into the face'},
  {k: '-z', v: [0, 0, -1], lbl: 'along −Z'},
  {k: '+z', v: [0, 0, 1], lbl: 'along +Z'},
  {k: '-y', v: [0, -1, 0], lbl: 'along −Y'},
  {k: '+y', v: [0, 1, 0], lbl: 'along +Y'},
  {k: '-x', v: [-1, 0, 0], lbl: 'along −X'},
  {k: '+x', v: [1, 0, 0], lbl: 'along +X'},
];

function stressColor(v){
  const s = [[0, [0, 200, 70]], [.25, [120, 210, 0]], [.5, [234, 179, 8]],
             [.75, [249, 115, 22]], [1, [255, 0, 0]]];
  if(!(v > 0)) return s[0][1];
  for(let i = 1; i < s.length; i++) if(v <= s[i][0]){
    const [a, ca] = s[i - 1], [b, cb] = s[i], t = (v - a) / (b - a || 1);
    return ca.map((c, j) => Math.round(c + (cb[j] - c) * t));
  }
  return [255, 0, 0];
}
// Difference map (CADAI - CalculiX): 0 = CADAI lower, 0.5 = same, 1 = higher.
// Not green-to-red: those colours mean stress. Stops match .cv3-ramp.diff.
function diffColor(v){
  const lo = [20, 184, 166], mid = [148, 155, 168], hi = [192, 90, 240];
  const t = Math.min(1, Math.abs(v - 0.5) * 2), c = v < 0.5 ? lo : hi;
  return mid.map((m, j) => Math.round(m + (c[j] - m) * t));
}
const paintOf = R => R && R.diff ? diffColor : stressColor;
const signed = (x, d = 2) => (x > 0 ? '+' : '') + fmt(x, d);
const MAP_NAME = {calculix: 'CalculiX', cadai: 'CADAI', difference: 'Difference'};
const rgb = c => 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
const fmt = (x, d = 1) => (x == null || !isFinite(x)) ? '—' : (+x).toFixed(d);
const esc = t => String(t == null ? '' : t).replace(/&/g, '&amp;').replace(/</g, '&lt;');

/* ---------------------------------------------------------------- geometry */

function unflatten(flat, k){
  const out = new Array(flat.length / k);
  for(let i = 0, j = 0; j < flat.length; i++, j += k){
    out[i] = k === 3 ? [flat[j], flat[j + 1], flat[j + 2]] : flat.slice(j, j + k);
  }
  return out;
}

function makeSrc(v, t){
  const verts = unflatten(v, 3), tris = unflatten(t, 3);
  let mn = [1e30, 1e30, 1e30], mx = [-1e30, -1e30, -1e30];
  for(const p of verts) for(let i = 0; i < 3; i++){
    if(p[i] < mn[i]) mn[i] = p[i];
    if(p[i] > mx[i]) mx[i] = p[i];
  }
  const ctr = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
  const span = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) || 1;
  return {verts, tris, ctr, span, mn, mx};
}

/* A consistent outward sign for every facet (old facetSign3d): walk shared
   edges flipping each facet to agree with its neighbour, then settle each
   component's sign with the divergence theorem. */
function facetSign(src){
  if(src._fsign !== undefined) return src._fsign;
  const tris = src.tris, verts = src.verts, n = tris.length, NV = verts.length;
  const edge = new Map(), sign = new Int8Array(n);
  const key = (a, b) => (a < b ? a : b) * NV + (a < b ? b : a);
  for(let i = 0; i < n; i++){
    const t = tris[i];
    for(let e = 0; e < 3; e++){
      const k = key(t[e], t[(e + 1) % 3]);
      const prev = edge.get(k);
      if(prev === undefined) edge.set(k, i);
      else if(Array.isArray(prev)) prev.push(i);
      else edge.set(k, [prev, i]);
    }
  }
  const fwd = (ti, a, b) => {
    const t = tris[ti];
    for(let e = 0; e < 3; e++) if(t[e] === a && t[(e + 1) % 3] === b) return true;
    return false;
  };
  const stack = [];
  for(let seed = 0; seed < n; seed++){
    if(sign[seed] !== 0) continue;
    sign[seed] = 1; stack.length = 0; stack.push(seed);
    const comp = [seed];
    while(stack.length){
      const i = stack.pop(), t = tris[i];
      for(let e = 0; e < 3; e++){
        const a = t[e], b = t[(e + 1) % 3], hit = edge.get(key(a, b));
        if(hit === undefined) continue;
        for(const j of (Array.isArray(hit) ? hit : [hit])){
          if(j === i || sign[j] !== 0) continue;
          sign[j] = (fwd(i, a, b) === fwd(j, a, b)) ? -sign[i] : sign[i];
          comp.push(j); stack.push(j);
        }
      }
    }
    let vol = 0;
    for(const i of comp){
      const t = tris[i], A = verts[t[0]], B = verts[t[1]], C = verts[t[2]];
      vol += sign[i] * (A[0] * (B[1] * C[2] - B[2] * C[1])
                      - A[1] * (B[0] * C[2] - B[2] * C[0])
                      + A[2] * (B[0] * C[1] - B[1] * C[0]));
    }
    if(vol < 0) for(const i of comp) sign[i] = -sign[i];
  }
  src._fsign = sign;
  return sign;
}

/* Triangles that share an edge, keyed on rounded coordinates (old tri3dAdj). */
function triAdj(src){
  if(src._adj) return src._adj;
  const {verts, tris} = src;
  const key = p => Math.round(p[0] * 1e4) + ',' + Math.round(p[1] * 1e4) + ',' + Math.round(p[2] * 1e4);
  const vk = verts.map(key);
  const edge = new Map(), adj = tris.map(() => []);
  for(let i = 0; i < tris.length; i++){
    const t = tris[i];
    for(let e = 0; e < 3; e++){
      const a = vk[t[e]], b = vk[t[(e + 1) % 3]];
      const kk = a < b ? a + '|' + b : b + '|' + a;
      const prev = edge.get(kk);
      if(prev === undefined) edge.set(kk, i);
      else {adj[i].push(prev); adj[prev].push(i)}
    }
  }
  src._adj = adj;
  return adj;
}

function triGeom(src, i){
  const t = src.tris[i], P = [src.verts[t[0]], src.verts[t[1]], src.verts[t[2]]];
  const ux = P[1][0] - P[0][0], uy = P[1][1] - P[0][1], uz = P[1][2] - P[0][2];
  const vx = P[2][0] - P[0][0], vy = P[2][1] - P[0][1], vz = P[2][2] - P[0][2];
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
  const L = Math.hypot(nx, ny, nz) || 1;
  return {P, n: [nx / L, ny / L, nz / L], a: L / 2,
          c: [(P[0][0] + P[1][0] + P[2][0]) / 3, (P[0][1] + P[1][1] + P[2][1]) / 3,
              (P[0][2] + P[1][2] + P[2][2]) / 3]};
}

function outwardNormal(src, ti){
  const g = triGeom(src, ti), s = facetSign(src);
  const k = s ? s[ti] : 1;
  return [g.n[0] * k, g.n[1] * k, g.n[2] * k];
}

/* The whole face under the cursor (old faceAt3d): flood across shared edges
   while the surface turns gently (40 degree crease), carrying orientation
   along. Flat -> a plane pick; curved -> a patch of samples with normals.
   Normals here are OUTWARD (the old code's were relative to the clicked
   facet), which is what lets a force point "into the face". */
function faceAt(src, ti){
  const adj = triAdj(src);
  const o = (facetSign(src) || [])[ti] || 1;
  const COS_STEP = Math.cos(40 * Math.PI / 180);
  const seen = new Set([ti]), queue = [ti], patch = [], faceTris = [];
  const sign = new Map([[ti, 1]]);
  while(queue.length){
    const i = queue.pop(), gi = triGeom(src, i), si = sign.get(i) || 1;
    const ni = [gi.n[0] * si, gi.n[1] * si, gi.n[2] * si];
    patch.push({c: gi.c, n: [ni[0] * o, ni[1] * o, ni[2] * o], a: gi.a, P: gi.P});
    faceTris.push(i);
    for(const j of adj[i]){
      if(seen.has(j)) continue;
      const h = triGeom(src, j);
      const d = h.n[0] * ni[0] + h.n[1] * ni[1] + h.n[2] * ni[2];
      if(Math.abs(d) < COS_STEP) continue;
      sign.set(j, d < 0 ? -1 : 1);
      seen.add(j); queue.push(j);
    }
  }
  if(patch.length < 2) return null;
  let A = 0, cx = 0, cy = 0, cz = 0, nx = 0, ny = 0, nz = 0;
  for(const g of patch){
    A += g.a; cx += g.c[0] * g.a; cy += g.c[1] * g.a; cz += g.c[2] * g.a;
    nx += g.n[0] * g.a; ny += g.n[1] * g.a; nz += g.n[2] * g.a;
  }
  if(!(A > 0)) return null;
  cx /= A; cy /= A; cz /= A;
  const nmag = Math.hypot(nx, ny, nz) / A;      // 1 on a flat face, ~0 round a bore
  const nl = Math.hypot(nx, ny, nz) || 1;
  nx /= nl; ny /= nl; nz /= nl;
  let r = 0, flat = 0;
  for(const g of patch) for(const v of g.P){
    r = Math.max(r, Math.hypot(v[0] - cx, v[1] - cy, v[2] - cz));
    flat = Math.max(flat, Math.abs((v[0] - cx) * nx + (v[1] - cy) * ny + (v[2] - cz) * nz));
  }
  if(r <= 0) return null;
  const MAXS = 240, sstep = Math.max(1, Math.ceil(patch.length / MAXS)), samples = [];
  for(let i = 0; i < patch.length; i += sstep){
    const g = patch[i];
    samples.push([g.c[0], g.c[1], g.c[2], g.n[0], g.n[1], g.n[2]]);
  }
  if(flat <= Math.max(src.span * 0.004, 0.05)){
    return {shape: 'plane', x: cx, y: cy, z: cz, r: r * 1.02, nx, ny, nz,
            tri: faceTris, pts: samples,
            tol: Math.min(Math.max(src.span * 0.002, 0.15), 0.8),
            label: 'face ' + A.toFixed(0) + ' mm²'};
  }
  const rs = Math.min(1.8 * Math.sqrt(A / (Math.PI * samples.length)),
                      Math.max(src.span * 0.05, 1.0));
  return {shape: 'patch', x: cx, y: cy, z: cz, r: rs, nx, ny, nz, nmag,
          pts: samples, tri: faceTris,
          label: 'curved face ' + A.toFixed(0) + ' mm²'};
}

/* Must match _plane_basis in app/fem3d.py. */
function planeBasis(n){
  const l = Math.hypot(n[0], n[1], n[2]) || 1;
  const u0 = [n[0] / l, n[1] / l, n[2] / l];
  const ref = Math.abs(u0[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  let u = [u0[1] * ref[2] - u0[2] * ref[1], u0[2] * ref[0] - u0[0] * ref[2], u0[0] * ref[1] - u0[1] * ref[0]];
  const lu = Math.hypot(u[0], u[1], u[2]) || 1;
  u = [u[0] / lu, u[1] / lu, u[2] / lu];
  const v = [u0[1] * u[2] - u0[2] * u[1], u0[2] * u[0] - u0[0] * u[2], u0[0] * u[1] - u0[1] * u[0]];
  return {n: u0, u, v};
}
const projTo2 = (b, c, p) => {
  const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
  return [d[0] * b.u[0] + d[1] * b.u[1] + d[2] * b.u[2], d[0] * b.v[0] + d[1] * b.v[1] + d[2] * b.v[2]];
};
const onPlane = (b, c, p) => {
  const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
  const k = d[0] * b.n[0] + d[1] * b.n[1] + d[2] * b.n[2];
  return [p[0] - k * b.n[0], p[1] - k * b.n[1], p[2] - k * b.n[2]];
};
function inPoly2(x, y, poly){
  let inside = false;
  for(let i = 0, j = poly.length - 1; i < poly.length; j = i++){
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/* A curved face (a bore) has no "into": start its force on the model axis
   most nearly square to the bore's own axis -- the smallest-spread direction
   of its normals. The arrows show it, and a click turns it. */
function axisForCurved(p){
  const pts = p.pts || [];
  let C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for(const s of pts) for(let i = 0; i < 3; i++) for(let j = 0; j < 3; j++) C[i][j] += s[3 + i] * s[3 + j];
  // smallest eigenvector by inverse-ish power iteration on (tr*I - C)
  const tr = C[0][0] + C[1][1] + C[2][2];
  const M = C.map((r, i) => r.map((v, j) => (i === j ? tr : 0) - v));
  let x = [0.3, 0.5, 0.8];
  for(let it = 0; it < 40; it++){
    const y = [0, 1, 2].map(i => M[i][0] * x[0] + M[i][1] * x[1] + M[i][2] * x[2]);
    const l = Math.hypot(y[0], y[1], y[2]) || 1;
    x = [y[0] / l, y[1] / l, y[2] / l];
  }
  let best = '-z', bd = 2;
  for(const k of ['-z', '-y', '-x']){
    const d = DIR3.find(q => q.k === k).v;
    const dot = Math.abs(d[0] * x[0] + d[1] * x[1] + d[2] * x[2]);
    if(dot < bd - 1e-6){bd = dot; best = k}
  }
  return best;
}

/* ---------------------------------------------------------------- state */

function newState(fid){
  return {fid, tess: null, res: null, resRid: null,
          v: {rx: -0.5, ry: 0.6, zoom: 1, panX: 0, panY: 0, drag: false, mode: 'rot'},
          pickMode: 'off', pickShape: 'point', loadKind: 'force', pressure: 1.0,
          picks: [], SEL: null, PDRAG: null, SKETCH: null, suppressClick: false,
          viewOnly: false, maps: null, map: 'calculix',
          show: 'stress', probe: null, vmOpen: false, hint: '', hintSticky: false,
          screenPicks: [], projCallouts: [], dom: null, setState: null, colCache: new Map()};
}

function postPick(p){
  const q = {role: p.role, x: +p.x.toFixed(4), y: +p.y.toFixed(4), z: +p.z.toFixed(4),
             r: +(+p.r).toFixed(4), fx: 0, fy: 0, fz: 0, torque: 0, pressure: p.pressure || 0};
  if(p.role === 'load' && !p.pressure && p.dir_in) q.dir_in = p.dir_in.map(v => +v.toFixed(5));
  if(p.shape === 'plane')
    Object.assign(q, {shape: 'plane', nx: p.nx, ny: p.ny, nz: p.nz, tol: p.tol || 0.6});
  else if(p.shape === 'region' && p.poly && p.poly.length >= 3){
    Object.assign(q, {shape: 'region', nx: p.nx, ny: p.ny, nz: p.nz, poly: p.poly, tol: p.tol || 0.6});
    if(p.polys && p.polys.length) q.polys = p.polys;     // ADDED 2026-11-29: line regions
  }
  else if(p.shape === 'patch' && p.pts && p.pts.length)
    Object.assign(q, {shape: 'patch', pts: p.pts.map(a => a.map(v => +v.toFixed(4)))});
  return q;
}

function sendPicks(S){
  if(!S.setState || S.viewOnly) return;
  try{
    S.setState('picks', {full: S.picks, post: S.picks.map(postPick)});
  }catch(e){ /* not mounted */ }
}

function dirLabel(p){
  if(p.role !== 'load') return '';
  if(p.pressure) return (p.pressure / 1e6).toFixed(2) + ' MPa pressure';
  const d = DIR3.find(q => q.k === p.dir3);
  return d ? d.lbl : 'load-case direction';
}

function setDir(p, k){
  const d = DIR3.find(q => q.k === k);
  p.dir3 = k;
  if(k === 'face'){
    const n = [p.nx || 0, p.ny || 0, p.nz || 0];
    p.dir_in = [-n[0], -n[1], -n[2]];
  } else p.dir_in = d.v.slice();
}

function cycleDir(p){
  const canFace = p.shape !== 'patch' && Math.hypot(p.nx || 0, p.ny || 0, p.nz || 0) > 0.5;
  const list = DIR3.filter(d => d.k !== 'face' || canFace);
  const at = list.findIndex(d => d.k === p.dir3);
  setDir(p, list[(at + 1) % list.length].k);
  return dirLabel(p);
}

function applyLoadSpec(S, q){
  if(q.role !== 'load') return q;
  if(S.loadKind === 'pressure'){
    q.pressure = Math.abs(S.pressure) * 1e6; q.dir3 = null; q.dir_in = null;
  } else {
    q.pressure = 0;
    if(q.shape === 'patch') setDir(q, axisForCurved(q));
    else setDir(q, 'face');
  }
  return q;
}

/* ---------------------------------------------------------------- projection */

function makeProj(S, W, H, src){
  const v = S.v, ctr = S.tess.ctr, span = S.tess.span;   // one frame for both meshes
  const crx = Math.cos(v.rx), srx = Math.sin(v.rx), cry = Math.cos(v.ry), sry = Math.sin(v.ry);
  const rot = p => {
    const dx = (p[0] - ctr[0]) / span, dy = (p[1] - ctr[1]) / span, dz = (p[2] - ctr[2]) / span;
    const x1 = dx * cry + dz * sry, z1 = -dx * sry + dz * cry;
    return [x1, dy * crx - z1 * srx, dy * srx + z1 * crx];
  };
  const sc = Math.min(W, H) * 0.7 * v.zoom, ox = W / 2 + v.panX, oy = H / 2 + v.panY;
  const S2 = q => [q[0] * sc + ox, -q[1] * sc + oy];
  return {rot, S: S2, sc, ox, oy, W, H};
}

/* Which triangle of `src` is under the cursor: nearest to the camera of all
   that contain the point on screen. Orthographic, so the screen-space
   barycentric weights are the 3D ones and the hit point is exact. */
function pickAt(S, src, mx, my){
  const st = S.dom.stage, W = st.clientWidth, H = st.clientHeight;
  const P = makeProj(S, W, H, src);
  const verts = src.verts, tris = src.tris, n = verts.length;
  const X = new Float64Array(n), Y = new Float64Array(n), Z = new Float64Array(n);
  for(let i = 0; i < n; i++){
    const r = P.rot(verts[i]);
    X[i] = r[0] * P.sc + P.ox; Y[i] = -r[1] * P.sc + P.oy; Z[i] = r[2];
  }
  let best = null, bz = -1e9;
  for(let ti = 0; ti < tris.length; ti++){
    const t = tris[ti], a = t[0], b = t[1], c = t[2];
    const x0 = X[a], y0 = Y[a], x1 = X[b], y1 = Y[b], x2 = X[c], y2 = Y[c];
    const den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    if(Math.abs(den) < 1e-12) continue;
    const w0 = ((y1 - y2) * (mx - x2) + (x2 - x1) * (my - y2)) / den;
    const w1 = ((y2 - y0) * (mx - x2) + (x0 - x2) * (my - y2)) / den;
    const w2 = 1 - w0 - w1;
    if(w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
    const z = w0 * Z[a] + w1 * Z[b] + w2 * Z[c];
    if(z > bz){
      bz = z;
      const A = verts[a], B = verts[b], C = verts[c];
      best = {ti, w: [w0, w1, w2],
              p: [w0 * A[0] + w1 * B[0] + w2 * C[0], w0 * A[1] + w1 * B[1] + w2 * C[1],
                  w0 * A[2] + w1 * B[2] + w2 * C[2]]};
    }
  }
  return best;
}

/* ---------------------------------------------------------------- render */

function render(S){
  const D = S.dom; if(!D || !S.tess) return;
  const cv = D.cv, ctx = cv.getContext('2d');
  const W = D.stage.clientWidth, H = D.stage.clientHeight;
  if(!W || !H) return;
  const dpr = window.devicePixelRatio || 1;
  const k = S.v.drag ? Math.max(0.5, dpr * DRAG_PIXEL_SCALE) : dpr;
  cv.width = Math.round(W * k); cv.height = Math.round(H * k);
  ctx.setTransform(k, 0, 0, k, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const showRes = !!(S.res && S.show === 'stress');
  const src = showRes ? S.res : S.tess;
  const P = makeProj(S, W, H, src);
  const verts = src.verts, tris = src.tris, vn = showRes ? S.res.vn : null;
  const m = verts.length;
  const RX = new Float64Array(m), RY = new Float64Array(m), RZ = new Float64Array(m);
  for(let i = 0; i < m; i++){
    const r = P.rot(verts[i]); RX[i] = r[0]; RY[i] = r[1]; RZ[i] = r[2];
  }
  const sign = facetSign(src);
  const n = tris.length;
  const zs = new Float64Array(n), shade = new Float64Array(n), sval = new Float64Array(n);
  const keep = new Int32Array(n);
  let m2 = 0;
  for(let i = 0; i < n; i++){
    const t = tris[i], i0 = t[0], i1 = t[1], i2 = t[2];
    const ux = RX[i1] - RX[i0], uy = RY[i1] - RY[i0], uz = RZ[i1] - RZ[i0];
    const vx = RX[i2] - RX[i0], vy = RY[i2] - RY[i0], vz = RZ[i2] - RZ[i0];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    if(sign && sign[i] * nz <= 0) continue;
    keep[m2] = i;
    zs[m2] = (RZ[i0] + RZ[i1] + RZ[i2]) / 3;
    shade[m2] = 0.35 + 0.65 * Math.abs(nz / nl * 0.85);
    sval[m2] = vn ? (vn[i0] + vn[i1] + vn[i2]) / 3 : -1;
    m2++;
  }
  const paint = paintOf(S.res);
  const order = Array.from({length: m2}, (_, q) => q);
  order.sort((a, b) => zs[a] - zs[b]);
  const stroke = !S.v.drag, cc = S.colCache;
  for(const q of order){
    const i = keep[q], t = tris[i], sh = shade[q], sv = sval[q];
    let r, g, b;
    if(sv >= 0){
      const c = paint(sv), lit = 0.45 + 0.55 * sh;
      r = c[0] * lit | 0; g = c[1] * lit | 0; b = c[2] * lit | 0;
    } else {r = 150 * sh + 30 | 0; g = 157 * sh + 30 | 0; b = 174 * sh + 30 | 0}
    const i0 = t[0], i1 = t[1], i2 = t[2];
    ctx.beginPath();
    ctx.moveTo(RX[i0] * P.sc + P.ox, -RY[i0] * P.sc + P.oy);
    ctx.lineTo(RX[i1] * P.sc + P.ox, -RY[i1] * P.sc + P.oy);
    ctx.lineTo(RX[i2] * P.sc + P.ox, -RY[i2] * P.sc + P.oy);
    ctx.closePath();
    const ck = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2);
    let col = cc.get(ck);
    if(col === undefined){col = 'rgb(' + (r & ~3) + ',' + (g & ~3) + ',' + (b & ~3) + ')'; cc.set(ck, col)}
    ctx.fillStyle = col; ctx.fill();
    if(stroke){ctx.strokeStyle = col; ctx.lineWidth = 0.6; ctx.stroke()}
  }

  drawPicks(S, ctx, P);

  S.projCallouts = [];
  if(showRes && S.res.callouts){
    const cs = S.res.callouts.map(c => {const qq = P.S(P.rot([c.x, c.y, c.z]));
      return {c, sx: qq[0], sy: qq[1], z: P.rot([c.x, c.y, c.z])[2]}}).sort((a, b) => a.z - b.z);
    for(const mk of cs){
      const col = BAND3D[mk.c.band] || '#a3a3a3', hot = mk.c.kind === 'hot', far = mk.z < 0;
      ctx.globalAlpha = far ? 0.4 : 1;
      ctx.beginPath(); ctx.arc(mk.sx, mk.sy, hot ? 6 : 4.5, 0, 6.2832);
      ctx.fillStyle = col; ctx.fill();
      ctx.lineWidth = 1.6; ctx.strokeStyle = 'rgba(5,8,14,.9)'; ctx.stroke();
      if(hot && !far){ctx.globalAlpha = .3; ctx.beginPath(); ctx.arc(mk.sx, mk.sy, 12, 0, 6.2832);
        ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke()}
      ctx.globalAlpha = 1;
      mk.r = hot ? 11 : 9; S.projCallouts.push(mk);
    }
  }
  if(showRes && S.probe) drawProbe(S, ctx, P);

  D.title.textContent = !showRes ? '3D SOLID (STEP)' : !S.maps ? 'SOLID STRESS MAP — 3D FEA'
    : S.map === 'difference' ? 'DIFFERENCE — CADAI MINUS CALCULIX' : MAP_NAME[S.map].toUpperCase() + ' STRESS MAP';
  D.title.className = 'cv3-title' + (showRes ? ' res' : '');
  D.sub.textContent = showRes
    ? (S.res.info.n_elems || 0).toLocaleString() + ' tets · ' + (S.res.info.element || '') +
      (S.res.diff ? ' · largest ' + fmt(S.res.peak, 2) + '% of peak, away from supports and loads' : ' · peak ' + fmt(S.res.peak) + ' MPa')
    : S.tess.tris.length.toLocaleString() + ' triangles · ' +
      fmt(S.tess.mx[0] - S.tess.mn[0]) + ' × ' + fmt(S.tess.mx[1] - S.tess.mn[1]) + ' × ' +
      fmt(S.tess.mx[2] - S.tess.mn[2]) + ' mm';
}

function arrow(ctx, P, sm, v, L, col){
  const tail = P.S(P.rot([sm[0] - v[0] * L, sm[1] - v[1] * L, sm[2] - v[2] * L]));
  const head = P.S(P.rot([sm[0], sm[1], sm[2]]));
  const dx = head[0] - tail[0], dy = head[1] - tail[1], ln = Math.hypot(dx, dy);
  if(ln < 5){
    // Pointing at or away from the camera: dot-in-circle toward, cross away.
    const toward = P.rot([sm[0], sm[1], sm[2]])[2] > P.rot([sm[0] - v[0] * L, sm[1] - v[1] * L, sm[2] - v[2] * L])[2];
    const R0 = 4.2;
    ctx.beginPath(); ctx.arc(head[0], head[1], R0, 0, 6.2832); ctx.stroke();
    ctx.beginPath();
    if(toward){ctx.arc(head[0], head[1], 1.5, 0, 6.2832); ctx.fill()}
    else {const d0 = R0 * 0.7;
      ctx.moveTo(head[0] - d0, head[1] - d0); ctx.lineTo(head[0] + d0, head[1] + d0);
      ctx.moveTo(head[0] - d0, head[1] + d0); ctx.lineTo(head[0] + d0, head[1] - d0); ctx.stroke()}
    return;
  }
  const ux = dx / ln, uy = dy / ln, h = Math.min(7, ln * 0.45);
  ctx.beginPath(); ctx.moveTo(tail[0], tail[1]); ctx.lineTo(head[0], head[1]); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(head[0], head[1]);
  ctx.lineTo(head[0] - ux * h - uy * h * 0.55, head[1] - uy * h + ux * h * 0.55);
  ctx.lineTo(head[0] - ux * h + uy * h * 0.55, head[1] - uy * h - ux * h * 0.55);
  ctx.closePath(); ctx.fill();
}

function drawPicks(S, ctx, P){
  S.screenPicks = [];
  const T = S.tess, span = T.span;
  for(let i = 0; i < S.picks.length; i++){
    const p = S.picks[i], on = !!(S.SEL === i), col = COL[p.role];
    const q = P.S(P.rot([p.x, p.y, p.z]));
    S.screenPicks.push({i, sx: q[0], sy: q[1]});
    // The selected face, shaded with the viewer's own triangles.
    if(p.tri && p.tri.length){
      ctx.save(); ctx.globalAlpha = on ? 0.58 : 0.38; ctx.fillStyle = col;
      for(const ti of p.tri){
        const t = T.tris[ti]; if(!t) continue;
        const a = P.S(P.rot(T.verts[t[0]])), b = P.S(P.rot(T.verts[t[1]])), c = P.S(P.rot(T.verts[t[2]]));
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(c[0], c[1]);
        ctx.closePath(); ctx.fill();
      }
      ctx.restore();
    }
    // Arrows along the face, the way the load points.
    if(p.role === 'load'){
      const pts = (p.pts && p.pts.length) ? p.pts : [[p.x, p.y, p.z, p.nx || 0, p.ny || 0, p.nz || 0]];
      const L = span * 0.06, step = Math.max(1, Math.ceil(pts.length / 26));
      ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col;
      ctx.lineWidth = on ? 2.2 : 1.6; ctx.globalAlpha = on ? 1 : 0.85;
      for(let k = 0; k < pts.length; k += step){
        const sm = pts[k];
        const v = (!p.pressure && p.dir_in) ? p.dir_in : [-sm[3], -sm[4], -sm[5]];
        if(Math.hypot(v[0], v[1], v[2]) < 1e-9) continue;
        arrow(ctx, P, sm, v, L, col);
      }
      ctx.restore();
    }
    ctx.save(); ctx.lineWidth = 2; ctx.strokeStyle = col;
    if(on){ctx.save(); ctx.strokeStyle = '#fff'; ctx.globalAlpha = .7;
      ctx.beginPath(); ctx.arc(q[0], q[1], 13, 0, 6.2832); ctx.stroke(); ctx.restore()}
    ctx.fillStyle = 'rgba(0,0,0,.5)';
    ctx.beginPath(); ctx.arc(q[0], q[1], 9, 0, 6.2832); ctx.fill(); ctx.stroke();
    ctx.beginPath();
    if(p.role === 'fixed'){
      ctx.moveTo(q[0] - 6, q[1] + 6); ctx.lineTo(q[0] + 6, q[1] + 6);
      ctx.moveTo(q[0] - 4, q[1] + 6); ctx.lineTo(q[0] - 7, q[1] + 10);
      ctx.moveTo(q[0], q[1] + 6); ctx.lineTo(q[0] - 3, q[1] + 10);
      ctx.moveTo(q[0] + 4, q[1] + 6); ctx.lineTo(q[0] + 1, q[1] + 10);
    } else {
      ctx.moveTo(q[0], q[1] - 7); ctx.lineTo(q[0], q[1] + 5);
      ctx.moveTo(q[0] - 4, q[1]); ctx.lineTo(q[0], q[1] + 5); ctx.lineTo(q[0] + 4, q[1]);
    }
    ctx.stroke(); ctx.restore();
    if(p.shape === 'region' && p.cuts && p.cuts.length){
      // line regions: draw the lines (their polygons reach far off the part)
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = on ? 2.4 : 1.8;
      for(const ln of p.cuts){
        ctx.beginPath();
        ln.forEach((w, k) => {const z = P.S(P.rot(w)); if(k) ctx.lineTo(z[0], z[1]); else ctx.moveTo(z[0], z[1])});
        ctx.stroke();
      }
      ctx.restore();
    } else if(p.shape === 'region' && p.poly && p.poly.length >= 3){
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = on ? 2.4 : 1.8; ctx.beginPath();
      p.poly.forEach((w, k) => {const z = P.S(P.rot(w)); if(k) ctx.lineTo(z[0], z[1]); else ctx.moveTo(z[0], z[1])});
      ctx.closePath(); ctx.stroke(); ctx.restore();
    }
  }
  const SK = S.SKETCH;
  if(SK){
    const col = COL[SK.role], T3 = q => P.S(P.rot(to3(SK, q)));
    ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col;
    // preview: the facets the region will use
    if(SK.sel && SK.sel.length){
      ctx.globalAlpha = 0.42;
      for(const ti of SK.sel){
        const t = T.tris[ti]; if(!t) continue;
        const a = P.S(P.rot(T.verts[t[0]])), b = P.S(P.rot(T.verts[t[1]])), c = P.S(P.rot(T.verts[t[2]]));
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(c[0], c[1]); ctx.closePath(); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    // finished lines: solid where clicked, dashed where extended to the edges
    ctx.lineWidth = 2.2;
    for(const ln of SK.lines){
      const sh = ln.shown, m = sh.length;
      ctx.setLineDash([5, 4]); ctx.beginPath();
      let z = T3(sh[0]); ctx.moveTo(z[0], z[1]); z = T3(sh[1]); ctx.lineTo(z[0], z[1]);
      z = T3(sh[m - 2]); ctx.moveTo(z[0], z[1]); z = T3(sh[m - 1]); ctx.lineTo(z[0], z[1]); ctx.stroke();
      ctx.setLineDash([]); ctx.beginPath();
      ln.pts.forEach((q, k) => {const w = T3(q); if(k) ctx.lineTo(w[0], w[1]); else ctx.moveTo(w[0], w[1])});
      ctx.stroke();
    }
    // the line being drawn
    if(SK.cur.length){
      ctx.beginPath();
      SK.cur.forEach((q, k) => {const w = T3(q); if(k) ctx.lineTo(w[0], w[1]); else ctx.moveTo(w[0], w[1])});
      ctx.stroke();
      SK.cur.forEach((q, k) => {const w = T3(q);
        ctx.beginPath(); ctx.arc(w[0], w[1], k ? 3.2 : 5, 0, 6.2832);
        if(k) ctx.fill(); else {ctx.lineWidth = 2; ctx.stroke()}});
    }
    if(SK.seed){
      const w = T3(SK.seed);
      ctx.beginPath(); ctx.arc(w[0], w[1], 4.5, 0, 6.2832); ctx.fillStyle = '#fff'; ctx.fill();
      ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.restore();
  }
}

function drawProbe(S, ctx, P){
  const pr = S.probe, q = P.S(P.rot(pr.p)), far = P.rot(pr.p)[2] < -0.02 && false;
  ctx.save();
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(q[0], q[1], 7, 0, 6.2832); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(q[0] - 11, q[1]); ctx.lineTo(q[0] - 4, q[1]);
  ctx.moveTo(q[0] + 4, q[1]); ctx.lineTo(q[0] + 11, q[1]);
  ctx.moveTo(q[0], q[1] - 11); ctx.lineTo(q[0], q[1] - 4);
  ctx.moveTo(q[0], q[1] + 4); ctx.lineTo(q[0], q[1] + 11); ctx.stroke();
  const txt = (S.res.diff ? signed(pr.vm) + '% of peak' : 'σvm ' + fmt(pr.vm) + ' MPa') + (pr.excl ? ' *' : '');
  ctx.font = 'bold 12px sans-serif';
  const w = ctx.measureText(txt).width + 14, bx = Math.min(q[0] + 14, P.W - w - 4), by = Math.max(q[1] - 30, 4);
  ctx.fillStyle = 'rgba(10,12,18,.92)'; ctx.strokeStyle = '#9ca3af'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.rect(bx, by, w, 22); ctx.fill(); ctx.stroke();
  ctx.fillStyle = rgb(paintOf(S.res)(pr.vn)); ctx.fillRect(bx, by, 4, 22);
  ctx.fillStyle = '#fff'; ctx.fillText(txt, bx + 9, by + 15);
  ctx.restore();
}

/* ---------------------------------------------------------------- picking */

function hint(S, msg, sticky){
  S.hint = msg || ''; S.hintSticky = !!sticky;
  if(S.dom) S.dom.hint.textContent = S.hint || defaultHint(S);
}
function defaultHint(S){
  if(S.SKETCH){
    const SK = S.SKETCH;
    if(SK.phase === 'side')
      return SK.seed
        ? 'Region: tinted area is what will be used · Enter places it · click elsewhere to switch side · L draws another line · Backspace removes the last line · Esc cancels.'
        : 'Region: click inside the face on the side you want · L draws another line · Backspace removes the last line · Esc cancels.';
    return SK.cur.length
      ? 'Line: keep clicking points · double-click or Enter ends the line (it extends to the face edges)' +
        (SK.lines.length ? '' : ' · or click the first point to close an outline') + ' · Backspace undoes a point · Esc cancels.'
      : 'Line: click points across the face · double-click or Enter ends it · Esc cancels.';
  }
  if(S.viewOnly)
    return 'Drag to rotate · right-drag or Shift-drag to pan · scroll to zoom · click the part to compare both programs at that spot.';
  if(S.pickMode === 'off')
    return S.res && S.show === 'stress'
      ? 'Click the part to read the von Mises stress at that spot. Choose Supported or Bears load above to place conditions.'
      : 'Choose Supported or Bears load above, then click the part. Drag to rotate · right-drag or Shift-drag to pan · scroll to zoom.';
  const what = S.pickMode === 'fixed' ? 'support' : 'load';
  if(S.pickShape === 'region') return 'Region: click a flat face to start drawing a line across it — the ' + what + ' area is bounded by your lines and the face edges.';
  return 'Click the part to place a ' + what + (S.pickShape === 'face' ? ' on the whole face under the cursor.' : ' at that spot.') +
         ' Click a marker to select it, drag it to move it, Backspace to delete.';
}

function hitMarker(S, mx, my){
  let best = -1, bd = 1e9;
  for(const m of S.screenPicks){
    const d = Math.hypot(mx - m.sx, my - m.sy);
    if(d < 12 && d < bd){bd = d; best = m.i}
  }
  return best;
}

function makePick(S, mx, my){
  const T = S.tess, hit = pickAt(S, T, mx, my);
  if(!hit) return null;
  if(S.pickShape === 'face'){
    const f = faceAt(T, hit.ti);
    if(f) return f;
  }
  const n = outwardNormal(T, hit.ti);
  return {shape: 'point', x: hit.p[0], y: hit.p[1], z: hit.p[2], r: T.span * 0.06,
          nx: n[0], ny: n[1], nz: n[2], label: 'point'};
}

function afterChange(S, send = true){
  renderList(S); render(S); if(send) sendPicks(S);
}

/* ---- Region: lines across a face (CHANGED 2026-11-29) -------------------
   The region used to be only a closed outline clicked round on a face. Now
   it can be cut out with LINES: each line drawn across the face (extended
   straight to the face's edges if it stops short) splits the face, and the
   user clicks the piece they want. The piece is bounded by the lines and by
   the face's own edges, which is how a region on a real part is usually
   described ("the strip between these two lines", "everything right of here").

   How the solver gets it: each line becomes one polygon covering the chosen
   side -- the line, extended far past the face, closed by a wide arc round
   that side. A facet belongs to the region when it is inside EVERY polygon
   (app/fem3d.py _region_facets, "polys"). The face's edges need no polygon:
   the solver only considers facets lying on this face's plane. The tinted
   preview runs the same inside-all test on the viewer's own triangles, so
   what is tinted is what gets held or loaded.

   Closing a line back on its first point (before any line is finished) still
   makes an outline, exactly as before. */

function sketchTris(S){
  const SK = S.SKETCH;
  if(SK.tri2) return SK.tri2;
  const T = S.tess, b = SK.basis, c = SK.c;
  SK.tri2 = (SK.face.tri || []).map(ti => {
    const t = T.tris[ti];
    return {ti, P: [projTo2(b, c, T.verts[t[0]]), projTo2(b, c, T.verts[t[1]]), projTo2(b, c, T.verts[t[2]])],
            g: projTo2(b, c, triGeom(T, ti).c)};
  });
  return SK.tri2;
}
function inTri2(p, a, b, c){
  const d = (x, y, z) => (x[0] - z[0]) * (y[1] - z[1]) - (y[0] - z[0]) * (x[1] - z[1]);
  const d1 = d(p, a, b), d2 = d(p, b, c), d3 = d(p, c, a);
  return !(((d1 < 0) || (d2 < 0) || (d3 < 0)) && ((d1 > 0) || (d2 > 0) || (d3 > 0)));
}
function onFace2(S, p){
  for(const t of sketchTris(S)) if(inTri2(p, t.P[0], t.P[1], t.P[2])) return true;
  return false;
}
/* Walk from p along dir until the next step would leave the face. */
function toEdge2(S, p, dir){
  const h = S.tess.span / 500, l = Math.hypot(dir[0], dir[1]) || 1, d = [dir[0] / l, dir[1] / l];
  if(!onFace2(S, p)) return p;
  let q = p;
  for(let k = 0; k < 1500; k++){
    const nx = [q[0] + d[0] * h, q[1] + d[1] * h];
    if(!onFace2(S, nx)) break;
    q = nx;
  }
  return q;
}
/* The line as drawn on screen: the clicked points plus the straight
   extensions to the face's edges. */
function shownLine(S, pts){
  const n = pts.length;
  const d0 = [pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]];
  const d1 = [pts[n - 1][0] - pts[n - 2][0], pts[n - 1][1] - pts[n - 2][1]];
  return [toEdge2(S, pts[0], d0)].concat(pts, [toEdge2(S, pts[n - 1], d1)]);
}
/* Polygon covering the side of one line that holds `seed`. Both ends run 8
   part-lengths past the face; a 16-part-length arc closes it round one side
   or the other, and the side containing the seed is kept. */
function sidePoly2(line, seed, span){
  const n = line.length, E = 8 * span, R = 16 * span;
  const d0 = [line[0][0] - line[1][0], line[0][1] - line[1][1]], l0 = Math.hypot(d0[0], d0[1]) || 1;
  const d1 = [line[n - 1][0] - line[n - 2][0], line[n - 1][1] - line[n - 2][1]], l1 = Math.hypot(d1[0], d1[1]) || 1;
  const A = [line[0][0] + d0[0] / l0 * E, line[0][1] + d0[1] / l0 * E];
  const B = [line[n - 1][0] + d1[0] / l1 * E, line[n - 1][1] + d1[1] / l1 * E];
  const path = [A].concat(line, [B]);
  const aB = Math.atan2(B[1], B[0]), aA = Math.atan2(A[1], A[0]);
  for(const sgn of [1, -1]){
    let da = aA - aB;
    if(sgn > 0){while(da <= 0) da += 2 * Math.PI} else {while(da >= 0) da -= 2 * Math.PI}
    const arc = [];
    for(let i = 0; i <= 48; i++){const a = aB + da * i / 48; arc.push([R * Math.cos(a), R * Math.sin(a)])}
    const poly = path.concat(arc);
    if(inPoly2(seed[0], seed[1], poly)) return poly;
  }
  return null;
}
function updateSketchSel(S){
  const SK = S.SKETCH;
  SK.polys = null; SK.sel = [];
  if(!SK.seed || !SK.lines.length) return;
  const polys = SK.lines.map(l => sidePoly2(l.pts, SK.seed, S.tess.span));
  if(polys.some(q => !q)) return;
  SK.polys = polys;
  SK.sel = sketchTris(S).filter(t => polys.every(q => inPoly2(t.g[0], t.g[1], q))).map(t => t.ti);
}
function to3(SK, q){
  const b = SK.basis, c = SK.c;
  return [0, 1, 2].map(i => c[i] + q[0] * b.u[i] + q[1] * b.v[i]);
}
/* Shared tail of both region kinds: samples, marker position, the pick. */
function placeRegionPick(S, extra, triIds, label){
  const SK = S.SKETCH, f = SK.face, T = S.tess;
  const stepR = Math.max(1, Math.ceil(triIds.length / 60)), pts = [];
  let cx = 0, cy = 0, cz = 0;
  for(let i = 0; i < triIds.length; i++){
    const g = triGeom(T, triIds[i]);
    cx += g.c[0]; cy += g.c[1]; cz += g.c[2];
    if(i % stepR === 0) pts.push([g.c[0], g.c[1], g.c[2], f.nx, f.ny, f.nz]);
  }
  const k = Math.max(triIds.length, 1);
  const q = applyLoadSpec(S, Object.assign({role: SK.role, shape: 'region', x: cx / k, y: cy / k, z: cz / k,
    nx: f.nx, ny: f.ny, nz: f.nz, pts, tri: triIds, r: f.r,
    tol: Math.min(Math.max(T.span * 0.002, 0.15), 0.8), label}, extra));
  S.picks.push(q); S.SEL = S.picks.length - 1; S.SKETCH = null;
  hint(S, 'Region placed — ' + triIds.length + ' facets inside it.');
  afterChange(S);
  return true;
}
/* A line closed back on its first point: the inside of that outline (the
   original region behaviour). */
function finishLoop(S){
  const SK = S.SKETCH;
  if(SK.cur.length < 3){hint(S, 'An outline needs at least three points.'); return false}
  const poly2 = SK.cur;
  const inside = sketchTris(S).filter(t => inPoly2(t.g[0], t.g[1], poly2)).map(t => t.ti);
  return placeRegionPick(S, {poly: poly2.map(q => to3(SK, q).map(v => +v.toFixed(4)))}, inside,
                         'region (outline, ' + poly2.length + ' points)');
}
/* Lines plus a chosen side. */
function finishRegion(S){
  const SK = S.SKETCH;
  if(!SK) return false;
  if(SK.phase === 'draw' && SK.cur.length >= 2){endLine(S); return false}
  if(!SK.lines.length){hint(S, 'Draw a line across the face first (click points, double-click to end it).'); return false}
  if(!SK.seed){hint(S, 'Click inside the face on the side you want first.', true); return false}
  if(!SK.sel.length){hint(S, 'That side has no part of the face in it — click another spot.', true); return false}
  const polys3 = SK.polys.map(P => P.map(q => to3(SK, q).map(v => +v.toFixed(3))));
  const n = SK.lines.length;
  return placeRegionPick(S, {poly: polys3[0], polys: polys3,
    cuts: SK.lines.map(l => l.shown.map(q => to3(SK, q)))}, SK.sel,
    'region (' + n + ' line' + (n > 1 ? 's' : '') + ')');
}
function endLine(S){
  const SK = S.SKETCH;
  if(!SK || SK.phase !== 'draw') return;
  const cur = SK.cur, eps = S.tess.span * 0.004;
  // a double-click also delivered two clicks: drop the repeated end points
  while(cur.length >= 2){
    const a = cur[cur.length - 1], b = cur[cur.length - 2];
    if(Math.hypot(a[0] - b[0], a[1] - b[1]) < eps) cur.pop(); else break;
  }
  if(cur.length < 2){hint(S, 'A line needs at least two points.', true); return}
  SK.lines.push({pts: cur.slice(), shown: shownLine(S, cur)});
  SK.cur = []; SK.phase = 'side';
  updateSketchSel(S);
  hint(S, '', true); render(S);
}
function regionClick(S, mx, my){
  const T = S.tess, hit = pickAt(S, T, mx, my);
  if(!hit){hint(S, 'Click on the solid itself.'); return}
  if(!S.SKETCH){
    const f = faceAt(T, hit.ti);
    if(!f || f.shape !== 'plane'){
      hint(S, 'Start a region on a flat face — a curved one has no single plane to draw on.');
      return;
    }
    S.SKETCH = {role: S.pickMode, face: f, basis: planeBasis([f.nx, f.ny, f.nz]), c: [f.x, f.y, f.z],
                lines: [], cur: [], seed: null, polys: null, sel: [], phase: 'draw'};
  }
  const SK = S.SKETCH, p2 = projTo2(SK.basis, SK.c, hit.p);
  if(SK.phase === 'side'){
    if(!onFace2(S, p2)){hint(S, 'Click inside the face, on the side you want.', true); return}
    SK.seed = p2; updateSketchSel(S); hint(S, '', true); render(S);
    return;
  }
  if(SK.cur.length >= 3 && !SK.lines.length){
    const a = SK.cur[0];
    if(Math.hypot(p2[0] - a[0], p2[1] - a[1]) < T.span * 0.03){finishLoop(S); return}
  }
  SK.cur.push(p2);
  hint(S, '', true); render(S);
}

function solidClick(S, mx, my){
  if(S.dom) S.dom.tip.style.display = 'none';
  if(S.suppressClick){S.suppressClick = false; return}
  if(S.v.dragged) return;
  if(S.pickMode === 'off'){
    if(S.res && S.show === 'stress') probeAt(S, mx, my);
    return;
  }
  if(S.pickShape === 'region'){regionClick(S, mx, my); return}
  const hitI = hitMarker(S, mx, my);
  if(hitI >= 0){
    const p = S.picks[hitI];
    if(S.SEL === hitI && p.role === 'load' && !p.pressure){
      hint(S, 'Load now points ' + cycleDir(p) + '. Click again to turn it.');
      afterChange(S); return;
    }
    S.SEL = hitI;
    hint(S, p.role === 'load' && !p.pressure
      ? 'Selected. Click again to turn it, drag to move, Backspace to delete.'
      : 'Selected. Drag to move it, Backspace to delete it.');
    afterChange(S, false); return;
  }
  const f = makePick(S, mx, my);
  if(!f){hint(S, 'Click on the solid itself.'); return}
  const q = applyLoadSpec(S, Object.assign({role: S.pickMode}, f));
  S.picks.push(q); S.SEL = S.picks.length - 1;
  hint(S, (q.role === 'fixed' ? 'Support' : 'Load') + ' placed on ' + q.label +
       (q.role === 'load' ? ' — ' + dirLabel(q) + (q.pressure ? '' : '. Click the marker to turn it.') : '.'));
  afterChange(S);
}

function probeAt(S, mx, my){
  const R = S.res, hit = pickAt(S, R, mx, my);
  if(!hit){S.probe = null; render(S); return}
  if(S.maps){S.probe = {p: hit.p, t: R.tris[hit.ti], w: hit.w}; probeMaps(S); render(S); return}
  const t = R.tris[hit.ti], w = hit.w;
  const vm = w[0] * R.vvm[t[0]] + w[1] * R.vvm[t[1]] + w[2] * R.vvm[t[2]];
  const vn = w[0] * R.vn[t[0]] + w[1] * R.vn[t[1]] + w[2] * R.vn[t[2]];
  const excl = R.vexcl && (R.vexcl[t[0]] || R.vexcl[t[1]] || R.vexcl[t[2]]);
  S.probe = {p: hit.p, vm, vn, excl};
  const pct = R.peak > 0 ? vm / R.peak * 100 : 0, sfl = vm > 0 && R.allow ? R.allow / vm : null;
  hint(S, 'σvm ≈ ' + fmt(vm) + ' MPa at (' + fmt(hit.p[0]) + ', ' + fmt(hit.p[1]) + ', ' + fmt(hit.p[2]) +
       ') mm · ' + fmt(pct, 0) + '% of peak' + (sfl ? ' · local safety factor ' + fmt(sfl, 2) : '') +
       (excl ? ' · * next to a support/load, not counted in the peak' : ''));
  render(S);
}

// The marked spot read from every map, so it stays put when the map changes.
function probeMaps(S){
  const pr = S.probe; if(!pr) return;
  const at = (M, f) => pr.w[0] * M[f][pr.t[0]] + pr.w[1] * M[f][pr.t[1]] + pr.w[2] * M[f][pr.t[2]];
  const X = S.res.vexcl, M = S.maps;
  pr.vm = at(M[S.map], 'vvm'); pr.vn = at(M[S.map], 'vn');
  pr.excl = X && (X[pr.t[0]] || X[pr.t[1]] || X[pr.t[2]]);
  hint(S, 'At (' + pr.p.map(x => fmt(x)).join(', ') + ') mm: CADAI ' + fmt(at(M.cadai, 'vvm'), 2) + ' MPa · CalculiX ' +
       fmt(at(M.calculix, 'vvm'), 2) + ' MPa · difference ' + signed(at(M.difference, 'vvm')) + '% of peak' +
       (pr.excl ? ' · * next to a support/load, not counted in the peak' : ''));
}

// Show another paint of the same surface. The camera is not touched.
function showMap(S, k){
  const old = S.maps[S.map];
  S.map = k;
  for(const f of Object.keys(old)) delete S.res[f];
  Object.assign(S.res, S.maps[k]);
  S.show = 'stress';
  if(S.probe) probeMaps(S);
}

/* ---------------------------------------------------------------- UI */

const HTML = `
<div class="cv3-bar">
  <div class="cv3-row" data-row="map">
    <div class="cv3-grp"><span class="cv3-lbl">Show</span>
      <button class="cv3-btn" data-map="calculix">CalculiX</button>
      <button class="cv3-btn" data-map="cadai">CADAI</button>
      <button class="cv3-btn" data-map="difference" title="CADAI minus CalculiX, as a share of the peak stress">Difference</button></div>
  </div>
  <div class="cv3-row" data-row="place">
    <div class="cv3-grp"><span class="cv3-lbl">Click the part to place</span>
      <button class="cv3-btn on" data-m="off">Off</button>
      <button class="cv3-btn" data-m="fixed">Supported</button>
      <button class="cv3-btn" data-m="load">Bears load</button></div>
    <div class="cv3-grp" data-row="shape"><span class="cv3-lbl">Apply to</span>
      <button class="cv3-btn on" data-s="point" title="A spot on the surface">Point</button>
      <button class="cv3-btn" data-s="face" title="The whole face under the cursor, flat or curved, out to its edges">Face</button>
      <button class="cv3-btn" data-s="region" title="Draw an outline on a flat face and use only that part">Region</button></div>
  </div>
  <div class="cv3-row">
    <div class="cv3-grp" data-row="load"><span class="cv3-lbl">Load type</span>
      <button class="cv3-btn on" data-k="force" title="A share of the Total load box, into the face (click a placed load to turn it)">Force</button>
      <button class="cv3-btn" data-k="pressure" title="Pressure along the surface normal">Pressure</button>
      <input class="cv3-num" type="number" step="0.1" min="0" value="1" data-in="pressure" title="MPa"><span class="cv3-lbl" data-row="mpa">MPa</span></div>
    <div class="cv3-sp"></div>
    <div class="cv3-grp">
      <button class="cv3-btn" data-a="shape" title="Switch between the stress map and the plain part">Show part</button>
      <button class="cv3-btn vm" data-a="vm" title="Von Mises numbers and distribution">σ Von Mises</button>
      <button class="cv3-btn" data-a="reset" title="Reset the view">⟲ View</button></div>
  </div>
</div>
<div class="cv3-stage">
  <canvas tabindex="0"></canvas>
  <div class="cv3-title">3D SOLID (STEP)</div><div class="cv3-sub"></div>
  <div class="cv3-help">drag: rotate · right-drag: pan · scroll: zoom</div>
  <div class="cv3-hint"></div>
  <div class="cv3-tip"></div>
  <div class="cv3-vm"></div>
</div>
<div class="cv3-legend"><span data-unit>von Mises (MPa)</span>
  <div style="flex:1;display:flex;flex-direction:column;gap:3px"><div class="cv3-ramp"></div><div class="cv3-ticks"></div></div></div>
<div class="cv3-list"></div>`;

function build(S, host, height){
  const root = document.createElement('div');
  root.className = 'cv3-root';
  root.innerHTML = HTML;
  host.appendChild(root);
  const $ = q => root.querySelector(q);
  const D = S.dom = {root, cv: $('canvas'), stage: $('.cv3-stage'), title: $('.cv3-title'), sub: $('.cv3-sub'),
    hint: $('.cv3-hint'), tip: $('.cv3-tip'), vm: $('.cv3-vm'), legend: $('.cv3-legend'),
    ticks: $('.cv3-ticks'), list: $('.cv3-list'), bar: $('.cv3-bar')};
  root.style.height = height + 'px';
  root.classList.toggle('view', S.viewOnly);
  root.querySelectorAll('[data-map]').forEach(b => b.onclick = () => {
    if(!S.maps) return;
    showMap(S, b.dataset.map); syncBar(S); renderVM(S); render(S)});
  root.querySelectorAll('[data-m]').forEach(b => b.onclick = () => {
    S.pickMode = b.dataset.m; S.SEL = null; S.SKETCH = null; hint(S, ''); syncBar(S); render(S); renderList(S)});
  root.querySelectorAll('[data-s]').forEach(b => b.onclick = () => {
    S.pickShape = b.dataset.s; S.SKETCH = null; hint(S, ''); syncBar(S); render(S)});
  root.querySelectorAll('[data-k]').forEach(b => b.onclick = () => {S.loadKind = b.dataset.k; syncBar(S)});
  const pin = $('[data-in="pressure"]');
  pin.oninput = () => {S.pressure = Math.max(0, parseFloat(pin.value) || 0)};
  pin.onkeydown = e => e.stopPropagation();
  $('[data-a="reset"]').onclick = () => {Object.assign(S.v, {rx: -0.5, ry: 0.6, zoom: 1, panX: 0, panY: 0}); render(S)};
  $('[data-a="shape"]').onclick = () => {S.show = S.show === 'stress' ? 'shape' : 'stress'; syncBar(S); render(S); hint(S, '')};
  $('[data-a="vm"]').onclick = () => {S.vmOpen = !S.vmOpen; syncBar(S); renderVM(S)};

  const cv = D.cv;
  const xy = e => {const b = cv.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]};
  cv.addEventListener('mousedown', e => {
    cv.focus();
    const [mx, my] = xy(e);
    if(S.pickMode !== 'off' && e.button !== 2 && !e.shiftKey){
      const i = hitMarker(S, mx, my);
      if(i >= 0){
        S.PDRAG = {i, x0: e.clientX, y0: e.clientY, moved: false};
        S.v.drag = false; S.v.dragged = false; cv.style.cursor = 'move'; return;
      }
    }
    Object.assign(S.v, {drag: true, dragged: false, mode: (e.button === 2 || e.shiftKey) ? 'pan' : 'rot',
                        lx: e.clientX, ly: e.clientY, dx0: e.clientX, dy0: e.clientY});
    cv.style.cursor = S.v.mode === 'pan' ? 'move' : 'grabbing';
  });
  cv.addEventListener('contextmenu', e => e.preventDefault());
  cv.addEventListener('click', e => {const [mx, my] = xy(e); solidClick(S, mx, my)});
  // ADDED 2026-11-29: double-click ends the line being drawn in a region.
  cv.addEventListener('dblclick', e => {
    if(S.SKETCH && S.SKETCH.phase === 'draw'){e.preventDefault(); endLine(S)}
  });
  cv.addEventListener('wheel', e => {
    e.preventDefault();
    S.v.zoom = Math.max(0.3, Math.min(6, S.v.zoom * (e.deltaY < 0 ? 1.1 : 0.9))); render(S);
  }, {passive: false});
  cv.addEventListener('mousemove', e => hover(S, ...xy(e)));
  cv.addEventListener('mouseleave', () => {D.tip.style.display = 'none'});
  cv.addEventListener('keydown', e => key(S, e));

  // Window-level move/up so a drag that leaves the canvas keeps going.
  // Bound once per state; they look up S.dom at call time.
  if(!S._winBound){
    S._winBound = true;
    window.addEventListener('mousemove', e => {
      if(S.PDRAG) return dragMarker(S, e);
      if(!S.v.drag) return;
      const dx = e.clientX - S.v.lx, dy = e.clientY - S.v.ly;
      if(S.v.mode === 'pan'){S.v.panX += dx; S.v.panY += dy} else {S.v.ry += dx * 0.01; S.v.rx += dy * 0.01}
      S.v.lx = e.clientX; S.v.ly = e.clientY; render(S);
    });
    window.addEventListener('mouseup', e => {
      if(S.PDRAG){
        if(S.PDRAG.moved){S.suppressClick = true; sendPicks(S)}
        S.PDRAG = null;
      }
      const was = S.v.drag; S.v.drag = false;
      S.v.dragged = was && (Math.abs(e.clientX - (S.v.dx0 || 0)) > 4 || Math.abs(e.clientY - (S.v.dy0 || 0)) > 4);
      if(S.dom) S.dom.cv.style.cursor = S.pickMode !== 'off' ? 'crosshair' : 'grab';
      if(was) render(S);
    });
  }
  if(typeof ResizeObserver !== 'undefined'){
    S._ro = new ResizeObserver(() => render(S)); S._ro.observe(D.stage);
  }
  syncBar(S); renderList(S); hint(S, '');
}

function dragMarker(S, e){
  const pd = S.PDRAG, p = S.picks[pd.i];
  if(!p){S.PDRAG = null; return}
  if(p.shape === 'region'){S.PDRAG = null; return}   // an outline is redrawn, not slid
  if(Math.abs(e.clientX - pd.x0) > 3 || Math.abs(e.clientY - pd.y0) > 3) pd.moved = true;
  if(!pd.moved) return;
  const b = S.dom.cv.getBoundingClientRect();
  const keepShape = S.pickShape;
  S.pickShape = (p.shape === 'plane' || p.shape === 'patch') ? 'face' : 'point';
  const f = makePick(S, e.clientX - b.left, e.clientY - b.top);
  S.pickShape = keepShape;
  if(!f) return;
  const role = p.role, pressure = p.pressure, dir3 = p.dir3;
  for(const k of Object.keys(p)) delete p[k];
  Object.assign(p, {role}, f);
  if(role === 'load'){
    if(pressure){p.pressure = pressure} else if(dir3 === 'face' && p.shape !== 'patch') setDir(p, 'face');
    else if(dir3 && dir3 !== 'face') setDir(p, dir3);
    else setDir(p, axisForCurved(p));
  }
  renderList(S); render(S);
}

function key(S, e){
  if(S.viewOnly) return;
  if(S.SKETCH){
    const SK = S.SKETCH;
    if(e.key === 'Enter'){e.preventDefault(); finishRegion(S); return}
    if(e.key === 'Escape'){e.preventDefault(); S.SKETCH = null; hint(S, 'Region cancelled.'); render(S); return}
    if((e.key === 'l' || e.key === 'L') && SK.phase === 'side'){
      e.preventDefault(); SK.phase = 'draw'; hint(S, '', true); render(S); return;
    }
    if(e.key === 'Backspace' || e.key === 'Delete'){
      e.preventDefault();
      if(SK.phase === 'draw' && SK.cur.length) SK.cur.pop();
      else if(SK.lines.length){
        SK.lines.pop(); SK.phase = SK.lines.length ? 'side' : 'draw'; updateSketchSel(S);
      }
      hint(S, '', true); render(S); return;
    }
    return;
  }
  if(e.key !== 'Backspace' && e.key !== 'Delete') return;
  if(S.SEL == null || S.SEL < 0 || S.SEL >= S.picks.length){S.SEL = null; return}
  e.preventDefault();
  S.picks.splice(S.SEL, 1); S.SEL = null; hint(S, 'Deleted.');
  afterChange(S);
}

function hover(S, mx, my){
  const D = S.dom;
  if(S.v.drag || S.PDRAG){D.tip.style.display = 'none'; return}
  let best = null, bd = 1e9;
  for(const m of S.projCallouts){
    const d = Math.hypot(mx - m.sx, my - m.sy) - (m.z < 0 ? 3 : 0);
    if(d < m.r && d < bd){bd = d; best = m}
  }
  if(best){
    const c = best.c;
    D.tip.innerHTML = '<b style="color:' + (BAND3D[c.band] || '#a3a3a3') + '">' + (BAND_WORD[c.band] || esc(c.band)) +
      (c.kind === 'hot' ? ' — hot spot' : '') + '</b><br>σvm ≈ ' + fmt(c.vm) + ' MPa<br>' +
      '<span style="color:#9ca3af">at (' + fmt(c.x) + ', ' + fmt(c.y) + ', ' + fmt(c.z) + ') mm' +
      (best.z < 0 ? ' — on the far side' : '') + '</span>';
    D.tip.style.display = 'block'; D.tip.style.left = (mx + 16) + 'px'; D.tip.style.top = (my - 8) + 'px';
    return;
  }
  const i = hitMarker(S, mx, my);
  if(i >= 0){
    const p = S.picks[i];
    D.tip.innerHTML = '<b style="color:' + COL[p.role] + '">' + (p.role === 'fixed' ? 'Support' : 'Load') + '</b> · ' +
      esc(p.label || p.shape) + (p.role === 'load' ? '<br>' + esc(dirLabel(p)) : '');
    D.tip.style.display = 'block'; D.tip.style.left = (mx + 16) + 'px'; D.tip.style.top = (my - 8) + 'px';
    return;
  }
  D.tip.style.display = 'none';
  D.cv.style.cursor = S.pickMode !== 'off' ? 'crosshair' : (S.res && S.show === 'stress' ? 'crosshair' : 'grab');
}

function syncBar(S){
  const r = S.dom.root;
  r.querySelectorAll('[data-m]').forEach(b => {
    const on = b.dataset.m === S.pickMode;
    b.classList.toggle('on', on); b.classList.toggle('fixed', on && b.dataset.m === 'fixed');
    b.classList.toggle('load', on && b.dataset.m === 'load');
  });
  r.querySelectorAll('[data-s]').forEach(b => b.classList.toggle('on', b.dataset.s === S.pickShape));
  r.querySelectorAll('[data-k]').forEach(b => b.classList.toggle('on', b.dataset.k === S.loadKind));
  r.querySelector('[data-row="shape"]').style.visibility = S.pickMode === 'off' ? 'hidden' : 'visible';
  r.querySelector('[data-row="load"]').style.visibility = S.pickMode === 'load' ? 'visible' : 'hidden';
  const pv = (S.pickMode === 'load' && S.loadKind === 'pressure') ? 'visible' : 'hidden';
  r.querySelector('[data-in="pressure"]').style.visibility = pv;
  r.querySelector('[data-row="mpa"]').style.visibility = pv;
  const vmb = r.querySelector('[data-a="vm"]'), shb = r.querySelector('[data-a="shape"]');
  r.querySelectorAll('[data-map]').forEach(b => b.classList.toggle('on', b.dataset.map === S.map));
  vmb.disabled = !S.res || !!S.res.diff; vmb.classList.toggle('on', !!(S.res && S.vmOpen));
  shb.style.display = S.res ? '' : 'none';
  shb.textContent = S.show === 'stress' ? 'Show part' : 'Show stress';
  S.dom.cv.style.cursor = S.pickMode !== 'off' ? 'crosshair' : 'grab';
  // legend
  const L = S.dom.legend;
  if(S.res && S.show === 'stress' && S.res.ramp && S.res.ramp.length === 5){
    L.style.display = 'flex';
    const rp = S.res.ramp, df = !!S.res.diff;
    L.querySelector('[data-unit]').textContent = df ? 'CADAI − CalculiX (% of peak)' : 'von Mises (MPa)';
    L.querySelector('.cv3-ramp').classList.toggle('diff', df);
    if(df) S.dom.ticks.innerHTML = rp.map(x => '<span>' + signed(x, Math.abs(x) % 1 ? 1 : 0) + '</span>').join('');
    else    S.dom.ticks.innerHTML = rp.map((x, i) => '<span>' + fmt(x, x < 10 ? 1 : 0) + (i === 4 ? '+' : '') + '</span>').join('');
  } else L.style.display = 'none';
}

function renderList(S){
  const L = S.dom.list;
  if(S.viewOnly) return;
  if(!S.picks.length){
    L.innerHTML = '<span class="cv3-empty">Nothing placed — the load case decides where it is held and loaded. ' +
                  'Place at least one support and one load to set them yourself.</span>';
    return;
  }
  L.innerHTML = '';
  S.picks.forEach((p, i) => {
    const c = document.createElement('span');
    c.className = 'cv3-chip ' + p.role + (S.SEL === i ? ' sel' : '');
    c.innerHTML = (p.role === 'fixed' ? '⊥ Support' : '↓ Load') + ' · ' + esc(p.label || p.shape) +
      (p.role === 'load' ? ' · ' + esc(dirLabel(p)) : '') + '<span class="cv3-x" title="Delete">✕</span>';
    c.onclick = ev => {
      if(ev.target.classList.contains('cv3-x')){S.picks.splice(i, 1); S.SEL = null; afterChange(S); return}
      S.SEL = i; afterChange(S, false);
    };
    L.appendChild(c);
  });
  const nf = S.picks.filter(p => p.role === 'fixed').length, nl = S.picks.length - nf;
  const clr = document.createElement('button');
  clr.className = 'cv3-btn'; clr.textContent = 'Clear all';
  clr.onclick = () => {S.picks = []; S.SEL = null; S.SKETCH = null; afterChange(S)};
  L.appendChild(clr);
  if(!nf || !nl){
    const w = document.createElement('span'); w.className = 'cv3-empty';
    w.textContent = !nf ? 'No support yet — the load case\'s default support is used.' : 'No load yet — the load case\'s default load is used.';
    L.appendChild(w);
  }
}

/* ---------------------------------------------------------------- von Mises */

function renderVM(S){
  const D = S.dom, R = S.res;
  if(!R || R.diff || !S.vmOpen){D.vm.style.display = 'none'; return}
  D.vm.style.display = 'block';
  const st = R.stats || {};
  const sf = R.sf, sfc = sf == null ? '' : sf >= 2 ? 'cv3-ok' : sf >= 1 ? 'cv3-warn' : 'cv3-bad';
  const rows = [['Peak (max outside support/load zones)', R.peak], ['99th percentile of surface', st.p99],
                ['95th percentile', st.p95], ['90th percentile', st.p90], ['Median (50th)', st.p50],
                ['Area-weighted mean', st.mean], ['Allowable (' + esc(R.info.material || '') + ')', R.allow]];
  const hots = (R.callouts || []).filter(c => c.vm != null).slice().sort((a, b) => b.vm - a.vm).slice(0, 8);
  D.vm.innerHTML =
    '<h3>Von Mises stress <span class="cv3-x" data-close title="Close">✕</span></h3>' +
    '<div class="cv3-kpis"><div class="cv3-kpi"><b>' + fmt(R.peak) + '</b><span>peak MPa</span></div>' +
    '<div class="cv3-kpi"><b>' + fmt(R.allow, 0) + '</b><span>allowable MPa</span></div>' +
    '<div class="cv3-kpi"><b class="' + sfc + '">' + fmt(sf, 2) + '</b><span>safety factor</span></div></div>' +
    '<h4>Distribution over the surface</h4><canvas data-hist width="300" height="150" style="width:100%;height:150px"></canvas>' +
    '<div class="cv3-note">Share of the part\'s surface area at each stress level. Dashed red: allowable · white: peak.</div>' +
    '<h4>Numbers (MPa)</h4><table class="cv3-tbl">' +
      rows.map(r => '<tr><td>' + r[0] + '</td><td>' + fmt(r[1]) + '</td></tr>').join('') +
      '<tr><td>Surface above allowable</td><td>' + fmt((st.frac_over_allow || 0) * 100, 2) + '%</td></tr>' +
      '<tr><td>Surface above half the allowable</td><td>' + fmt((st.frac_over_half || 0) * 100, 2) + '%</td></tr>' +
      (R.kt && R.kt !== 1 ? '<tr><td>Stress-concentration factor applied</td><td>×' + fmt(R.kt, 2) + '</td></tr>' : '') +
    '</table>' +
    '<h4>Hot spots — click to show on the part</h4>' +
    (hots.length ? hots.map((c, i) => '<div class="cv3-hot" data-hot="' + i + '"><span class="cv3-dot" style="background:' +
        (BAND3D[c.band] || '#a3a3a3') + '"></span><span><b>' + fmt(c.vm) + ' MPa</b> · ' + (BAND_WORD[c.band] || '') +
        '<br><span style="color:#9ca3af">(' + fmt(c.x) + ', ' + fmt(c.y) + ', ' + fmt(c.z) + ') mm</span></span></div>').join('')
      : '<div class="cv3-note">No hot spots reported.</div>') +
    '<div class="cv3-note">Click anywhere on the part (with placing set to Off) to read the stress at that spot. ' +
    'The peak leaves out the small zones right at supports and point loads, where an idealised clamp makes the ' +
    'stress spike without limit; ' + fmt((st.frac_excluded || 0) * 100, 1) + '% of the surface is in those zones.</div>';
  D.vm.querySelector('[data-close]').onclick = () => {S.vmOpen = false; syncBar(S); renderVM(S)};
  D.vm.querySelectorAll('[data-hot]').forEach(el => el.onclick = () => {
    const c = hots[+el.dataset.hot];
    S.probe = {p: [c.x, c.y, c.z], vm: c.vm, vn: Math.min(1, c.vm / ((R.ramp && R.ramp[4]) || R.peak || 1)), excl: false};
    if(S.show !== 'stress'){S.show = 'stress'; syncBar(S)}
    hint(S, 'Hot spot: σvm ≈ ' + fmt(c.vm) + ' MPa at (' + fmt(c.x) + ', ' + fmt(c.y) + ', ' + fmt(c.z) + ') mm');
    render(S);
  });
  drawHist(S, D.vm.querySelector('[data-hist]'));
}

function drawHist(S, cv){
  const R = S.res, h = (R.stats || {}).hist;
  if(!cv || !h || !h.w || !h.w.length) return;
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth || 300, H = 150;
  cv.width = W * dpr; cv.height = H * dpr;
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const padL = 34, padB = 22, padT = 6, padR = 6, pw = W - padL - padR, ph = H - padB - padT;
  const e = h.edges, w = h.w, xmax = e[e.length - 1] || 1, ymax = Math.max(...w) || 1;
  const X = v => padL + v / xmax * pw, Y = v => padT + ph - v / ymax * ph;
  ctx.fillStyle = '#0b0f17'; ctx.fillRect(0, 0, W, H);
  const top = (R.ramp && R.ramp[4]) || R.peak || 1;
  for(let i = 0; i < w.length; i++){
    const mid = (e[i] + e[i + 1]) / 2;
    ctx.fillStyle = rgb(stressColor(Math.pow(Math.min(1, mid / top), R.gamma || 1)));
    const x0 = X(e[i]), x1 = X(e[i + 1]);
    ctx.fillRect(x0 + 0.5, Y(w[i]), Math.max(1, x1 - x0 - 1), padT + ph - Y(w[i]));
  }
  ctx.strokeStyle = '#4b5563'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + ph); ctx.lineTo(padL + pw, padT + ph); ctx.stroke();
  ctx.fillStyle = '#9ca3af'; ctx.font = '10px sans-serif';
  for(let k = 0; k < 4; k++){
    const v = xmax * k / 4, x = X(v);
    ctx.fillText(fmt(v, v < 10 ? 1 : 0), Math.min(x - 6, W - 24), H - 8);
  }
  ctx.save(); ctx.translate(10, padT + ph / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText('% area', -16, 0); ctx.restore();
  ctx.fillText(fmt(ymax * 100, 0) + '%', 2, padT + 8);
  ctx.fillText('MPa', W - 28, H - 8 + 0);
  if(R.allow && R.allow <= xmax){
    ctx.strokeStyle = '#ef4444'; ctx.setLineDash([4, 3]); ctx.beginPath();
    ctx.moveTo(X(R.allow), padT); ctx.lineTo(X(R.allow), padT + ph); ctx.stroke(); ctx.setLineDash([]);
  }
  if(R.peak){
    ctx.strokeStyle = '#fff'; ctx.beginPath();
    ctx.moveTo(X(Math.min(R.peak, xmax)), padT); ctx.lineTo(X(Math.min(R.peak, xmax)), padT + ph); ctx.stroke();
  }
}

/* ---------------------------------------------------------------- entry */

function update(S, data){
  if(data.tess && !S.tess){
    S.tess = makeSrc(data.tess.v, data.tess.t);
    if(data.saved && Array.isArray(data.saved) && !S.picks.length) S.picks = data.saved;
  }
  const r = data.res;
  S.viewOnly = !!data.viewOnly;
  if(r && r.maps){
    if(r.rid === S.resRid) return;
    S.res = Object.assign(makeSrc(r.v, r.t), {vexcl: r.vexcl});
    S.tess = S.res;                       // it frames itself; no second mesh
    S.maps = r.maps; S.resRid = r.rid; S.probe = null;
    Object.assign(S.res, S.maps[S.map]);
    S.show = 'stress'; hint(S, '');
    return;
  }
  if(r && r.rid !== S.resRid){
    const src = makeSrc(r.v, r.t);
    S.res = Object.assign(src, {vn: r.vn, vvm: r.vvm, vexcl: r.vexcl, callouts: r.callouts || [],
      ramp: r.ramp, peak: r.peak, allow: r.allow, sf: r.sf, kt: r.kt, gamma: r.gamma,
      stats: r.stats || {}, info: r.info || {}});
    S.resRid = r.rid; S.show = 'stress'; S.probe = null;
    hint(S, '');
  } else if(!r && S.res){
    S.res = null; S.resRid = null; S.probe = null; S.vmOpen = false;
  }
}

export default function(component){
  const {data, parentElement, setStateValue} = component;
  if(!data || !data.fid) return;
  let S = STATES.get(data.fid);
  if(!S){S = newState(data.fid); STATES.set(data.fid, S)}
  S.setState = setStateValue;
  update(S, data);
  let root = parentElement.querySelector('.cv3-root');
  if(!root || root !== (S.dom && S.dom.root)){
    if(root) root.remove();
    build(S, parentElement, data.height || 600);
  }
  S.dom.root.style.height = (data.height || 600) + 'px';
  syncBar(S); renderList(S); renderVM(S); hint(S, S.hint);
  requestAnimationFrame(() => render(S));
}
