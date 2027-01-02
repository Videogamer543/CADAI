"""
CADAI — Streamlit front end.

    streamlit run streamlit_app.py

This replaces static/index.html (and the Lovable wrapper) as the thing people
use. It calls the same Python engine in app/ directly -- no FastAPI in
between -- so every number on screen comes from exactly the solver the old
site used: app/analysis.py (2D plane stress + pocketing) and app/analysis3d.py
(3D tetrahedral solid from the STEP file's real geometry).

Secrets (GROQ_API_KEY, TAVILY_API_KEY, TBA_API_KEY, STRESSVIZ_PASSWORD) come
from Streamlit secrets, Cloud Run environment variables, or a local .env --
whichever exists. They are never shown on screen.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import tempfile
import time

import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
_PLACEHOLDER_KEYS = ("GROQ_API_KEY", "TAVILY_API_KEY", "TBA_API_KEY")


# ---------------------------------------------------------------------------
# Environment: must run BEFORE anything in app/ is imported, because
# app/limits.py and app/chat.py read os.environ at import time.
# ---------------------------------------------------------------------------
def _load_environment():
    # 1. Streamlit secrets (Community Cloud, or .streamlit/secrets.toml locally)
    try:
        for k, v in st.secrets.items():
            if isinstance(v, (str, int, float, bool)) and k.isupper():
                os.environ.setdefault(k, str(v))
    except Exception:
        pass  # no secrets file -- fine
    # 2. A local .env (laptop runs)
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except Exception:
        pass
    # Placeholders from .env.example must not count as real keys.
    for k in _PLACEHOLDER_KEYS:
        v = (os.environ.get(k) or "").strip()
        if not v or v.startswith("your_") or v.endswith("_here"):
            os.environ.pop(k, None)
    # Saved PNGs/JSON go somewhere writable on every host.
    os.environ.setdefault("OUTPUT_DIR",
                          os.path.join(tempfile.gettempdir(), "cadai_outputs"))


_load_environment()

from app import analysis, analysis3d, limits, loadctx, materials  # noqa: E402
from app import textbook  # noqa: E402  ADDED 2026-11-29

# ADDED 2026-12-22: Streamlit Cloud pulls new code into the RUNNING process.
# This script is re-read on every rerun, but modules it imported stay cached
# in sys.modules, so new page code met the old engine and failed with
# "run() got an unexpected keyword argument 'refine'". Reload the engine
# modules when they are older than the page that calls them.
import importlib as _il  # noqa: E402
import inspect as _insp  # noqa: E402
if "system" not in _insp.signature(analysis3d.run).parameters or \
        "refine" not in _insp.signature(textbook.solve).parameters:
    from app import vol_worker as _vw  # noqa: E402
    from app import fem3d as _f3  # noqa: E402
    _il.reload(_vw)
    _il.reload(_f3)
    analysis3d = _il.reload(analysis3d)
    textbook = _il.reload(textbook)
from app import crosscheck  # noqa: E402  ADDED 2026-12-31
if not hasattr(crosscheck, "surface_map"):       # same stale-module trap
    crosscheck = _il.reload(crosscheck)
from app.geometry import extract_polygons  # noqa: E402

st.set_page_config(page_title="CADAI — free stress analysis", page_icon=None,
                   layout="wide", initial_sidebar_state="collapsed")

# The 3D viewer: the old site's JavaScript renderer and picker, ported into a
# Streamlit custom component (components/viewer3d.js). Orbiting happens in the
# browser; Python only hears about it when the list of picks changes.
def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


VIEWER3D = st.components.v2.component(
    "cadai_viewer3d", css=_read("components/viewer3d.css"),
    js=_read("components/viewer3d.js"))
VIEWER_H = 620

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LOAD_CASES = {
    "cantilever": "Cantilever",
    "ss_center": "Simply supported — center load",
    "ss_dist": "Simply supported — distributed",
    "fixed_fixed": "Fixed–fixed",
    "axial": "Axial — straight pull or push",
    "bending": "Pure bending — end moment",
    "torque": "Torque — twisted through the hub",
}
MODES = {"structural": "Structural", "fatigue": "Fatigue (Kt 1.35)",
         "manufacturing": "Manufacturing (Kt 1.15)"}
MESH = {"draft": "Draft — fastest", "standard": "Standard",
        "fine": "Fine — sharper at fillets and bores", "ultra": "Very fine — slowest"}
POCKET_DENSITY = {"normal": "Normal", "aggressive": "Aggressive",
                  "conservative": "Conservative"}
# Same ramp as the old site and app/save.py: green → yellow → orange → red.
RAMP = [(0.0, (0, 200, 70)), (0.25, (120, 210, 0)), (0.5, (234, 179, 8)),
        (0.75, (249, 115, 22)), (1.0, (255, 0, 0))]
PLOTLY_SCALE = [[t, f"rgb{c}"] for t, c in RAMP]
# CHANGED 2026-12-19: the same pair as the 3D viewer (COL in viewer3d.js),
# so a support is light blue and a load amber everywhere; red is stress only.
ROLE_COLOR = {"fixed": "#7dd3fc", "load": "#ffd166"}
ROLE_NAME = {"fixed": "Fixed support", "load": "Load"}
SAMPLES = {
    "Plate with a hole (image)": "plate_with_hole.png",
    "Plate with a hole (STEP)": "plate_with_hole.step",
}
# ADDED 2026-11-29: the four textbook parts (app/textbook.py). Choosing one
# loads the part with its supports and loads already placed and the total
# load set, so Analyze is the only click left; the result is then compared
# with the textbook answer under the stress map.
for _c in textbook.CASES:
    SAMPLES[textbook.sample_label(_c)] = _c["file"]

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1400px;}
  /* CHANGED 2026-12-19: heading size and font come from the theme
     (.streamlit/config.toml); the lede keeps a readable line length. */
  .cadai-hero h1 {margin-bottom: 0; padding-bottom: .1rem;}
  .cadai-hero p {color: #9ca3af; margin-top: .2rem; font-size: 1.05rem;
                 max-width: 68ch; line-height: 1.5;}
  div[data-testid="stMetricValue"] {font-size: 1.55rem;}
  /* ADDED 2026-12-19: the theme's accent is light ink, and Streamlit keeps
     primary-button text white whatever the accent -- unreadable without this. */
  button[data-testid="stBaseButton-primary"],
  button[data-testid="stBaseButton-primary"] p {color: #0b0f17 !important; font-weight: 600;}
  .pill {display:inline-block; padding:2px 10px; border-radius:999px;
         font-size:.82rem; font-weight:600; margin-right:6px;}
  .pill-fixed {background:rgba(125,211,252,.12); color:#7dd3fc;}
  .pill-load {background:rgba(255,209,102,.12); color:#ffd166;}
  .verdict-ok {color:#4ade80; font-weight:700;}
  .verdict-warn {color:#fbbf24; font-weight:700;}
  .verdict-bad {color:#f87171; font-weight:700;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Optional password gate (same variable the FastAPI app used)
# ---------------------------------------------------------------------------
def _password_gate():
    pw = (os.environ.get("STRESSVIZ_PASSWORD") or "").strip()
    if not pw or st.session_state.get("authed"):
        return
    st.title("CADAI")
    entered = st.text_input("This CADAI needs a password.", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), pw.encode()):
            st.session_state.authed = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


_password_gate()


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------
def _hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


@st.cache_data(show_spinner=False, max_entries=32)
def _outline(data: bytes):
    exterior, holes, size = extract_polygons(data)
    return exterior, holes, size


@st.cache_data(show_spinner=False, max_entries=16)
def _tessellate(data: bytes):
    from app.step3d import tessellate, measure_thickness
    t = tessellate(data, 1.0)
    try:
        t["thickness_mm"] = measure_thickness(t)
    except Exception:
        t["thickness_mm"] = None
    return t


@st.cache_data(show_spinner=False, max_entries=16)
def _tess_payload(data: bytes):
    t = _tessellate(data)
    v = np.round(np.asarray(t["verts"], float), 3)
    f = np.asarray(t["tris"], int)
    return {"v": v.ravel().tolist(), "t": f.ravel().tolist()}


def _surface_stats(v, f, vm, excl, allow):
    """Area-weighted von Mises statistics over the solved surface (MPa).

    Each vertex stands for a third of the area of every triangle it touches.
    Vertices in the clamp/load collars are left out, the same way the solver
    leaves them out of the reported peak.
    """
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]],
                                      v[f[:, 2]] - v[f[:, 0]]), axis=1)
    va = np.zeros(len(v))
    for k in range(3):
        np.add.at(va, f[:, k], a / 3.0)
    keep = ~excl
    if keep.sum() < 12:
        keep = np.ones(len(v), bool)
    x, w = vm[keep], va[keep]
    W = w.sum() or 1.0
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / W

    def pct(q):
        return float(x[o][min(np.searchsorted(cw, q / 100.0), len(o) - 1)])

    top = float(x.max()) if x.size else 1.0
    edges = np.linspace(0.0, top * 1.0001 or 1.0, 31)
    hist, _ = np.histogram(x, bins=edges, weights=w / W)
    return {"p50": pct(50), "p90": pct(90), "p95": pct(95), "p99": pct(99),
            "mean": float((x * w).sum() / W),
            "frac_over_allow": float(w[x > allow].sum() / W) if allow else 0.0,
            "frac_over_half": float(w[x > 0.5 * allow].sum() / W) if allow else 0.0,
            "frac_excluded": float(va[excl].sum() / (va.sum() or 1.0)),
            "hist": {"edges": np.round(edges, 4).tolist(),
                     "w": np.round(hist, 6).tolist()}}



# ADDED 2026-12-19 (reviewer feedback): colour scale locked to the allowable.
# The solver normalises each result to a percentile of its OWN field and then
# stretches contrast, so red only ever meant "the hottest part of this
# result" -- a 1 N load painted the part as red as a 1000 N one. Locked, the
# scale runs 0 MPa (green) to the material's allowable (red), the same for
# every run, so the colour changes with the load and red means "at or past
# the allowable". Display only: res["vnorm"] / res["von_mises_norm"] are left
# alone because the pocketing engine ranks material by them.
SCALE_ALLOW = "Locked to allowable"
SCALE_AUTO = "Auto (this result)"
# ADDED 2026-12-19: the radio sits next to the map it changes -- above the 3D
# viewer for a STEP result, above the map in Results otherwise. One per run:
# two widgets with the same key would raise.
_SCALE_SHOWN = [False]


def _scale_radio():
    _SCALE_SHOWN[0] = True
    st.radio(
        "Colour scale", [SCALE_ALLOW, SCALE_AUTO], key="color_scale",
        horizontal=True,
        help="Locked: green is 0 MPa and red is the material's "
             "allowable, the same scale every run, so a light load "
             "stays green and red means at or past the allowable. "
             "Auto: red is the hottest part of this result, "
             "whatever the load - useful for seeing where the "
             "stress goes, not how much of it there is.")


def _scale_locked(res):
    """True when the map is painted on the locked 0-to-allowable scale."""
    vm = res.get("vvm") if res.get("is_3d") else res.get("von_mises")
    return (st.session_state.get("color_scale", SCALE_ALLOW) == SCALE_ALLOW
            and float(res.get("allowable_pa") or 0) > 0 and bool(vm))


# ADDED 2026-12-19: hot-spot marker colours on the locked scale. The callouts'
# own "band" comes from fem._band() on the solver's normalised field, i.e.
# relative to this result's peak, so on a part at 4% of its allowable the
# hottest spot still came out "critical" -- a red marker on an all-green part.
# On the locked scale a marker takes the band of the last legend stop its
# stress has reached, so it agrees with the paint and the legend (red = at or
# past the allowable). Display only: res["callouts"] keeps the solver's band.
LOCKED_BANDS = ((1.0, "critical"), (0.75, "high"), (0.5, "caution"))


def _locked_band(frac):
    for cut, name in LOCKED_BANDS:
        if frac >= cut:
            return name
    return "low"


def _display_scale(res):
    """(colour value 0-1 per vertex/node, legend ramp in Pa as shown, gamma)."""
    kt = analysis.MODE_KT.get(res.get("mode"), 1.0)
    auto_vn = res.get("vnorm") if res.get("is_3d") else res.get("von_mises_norm")
    auto_kt = kt if res.get("is_3d") else 1.0       # as the maps did before
    auto = (auto_vn, [x * auto_kt for x in (res.get("ramp_vm") or [])],
            res.get("disp_gamma", 1.0))
    if not _scale_locked(res):
        return auto
    allow = float(res["allowable_pa"])
    vm = res.get("vvm") if res.get("is_3d") else res.get("von_mises")
    vn = np.clip(np.asarray(vm, float) * kt / allow, 0.0, 1.0)
    return (np.round(vn, 4).tolist(),
            [allow * x for x in (0, .25, .5, .75, 1.)], 1.0)

def _res_payload(res):
    """The solved surface, in the shape components/viewer3d.js paints."""
    kt = analysis3d.MODE_KT.get(res.get("mode"), 1.0) if hasattr(analysis3d, "MODE_KT") else 1.0
    v = np.asarray(res["verts"], float)
    f = np.asarray(res["tris"], int)
    vvm = np.asarray(res.get("vvm") or [0.0] * len(v), float) * kt / 1e6
    excl = np.asarray(res.get("vexcl") or [0] * len(v), int).astype(bool)
    allow = (res.get("allowable_pa") or 0) / 1e6
    vn_disp, ramp_disp, gamma_disp = _display_scale(res)
    callouts = []
    locked = _scale_locked(res)
    for c in res.get("callouts") or []:
        c = dict(c)
        if c.get("vm") is not None:
            c["vm"] = float(c["vm"]) * kt / 1e6
            if locked:
                c["band"] = _locked_band(c["vm"] / allow)
        callouts.append(c)
    return {
        # CHANGED 2026-12-19: the scale is part of the id. The viewer reloads a
        # result only when rid changes, so without it switching Locked/Auto
        # left the old paint, legend and markers on screen until re-analysis.
        "rid": f"{res.get('_rid')}|{'locked' if _scale_locked(res) else 'auto'}",
        "v": np.round(v, 3).ravel().tolist(), "t": f.ravel().tolist(),
        "vn": vn_disp, "vvm": np.round(vvm, 3).tolist(),
        "vexcl": excl.astype(int).tolist(), "callouts": callouts,
        "ramp": [x / 1e6 for x in ramp_disp],
        "peak": (res.get("peak_vm") or 0) / 1e6, "allow": allow,
        "sf": res.get("safety_factor"), "kt": kt, "gamma": gamma_disp,
        "stats": _surface_stats(v, f, vvm, excl, allow),
        "info": {"n_elems": res.get("n_elems"), "element": res.get("element"),
                 "material": res.get("material")},
    }


def _orient_faces(f):
    """Make triangle winding consistent across the surface.

    The tessellation arrives with mixed winding, and a viewer that averages
    normals at shared vertices then shades the flipped triangles nearly black.
    A breadth-first walk over shared edges flips each neighbour to agree with
    the face it was reached from (a shared edge must run a->b in one triangle
    and b->a in the other); then the whole shell is flipped if its signed
    volume says it faces inward. Display only -- the solver never sees this.
    """
    f = np.array(f, int, copy=True)
    from collections import defaultdict, deque
    edge_faces = defaultdict(list)
    for i, (a, b, c) in enumerate(f):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces[(min(u, v), max(u, v))].append(i)
    seen = np.zeros(len(f), bool)
    for start in range(len(f)):
        if seen[start]:
            continue
        seen[start] = True
        dq = deque([start])
        while dq:
            i = dq.popleft()
            a, b, c = f[i]
            for u, v in ((a, b), (b, c), (c, a)):
                for j in edge_faces[(min(u, v), max(u, v))]:
                    if seen[j]:
                        continue
                    x, y, z = f[j]
                    # Consistent if j traverses the edge as v->u.
                    if (u, v) in ((x, y), (y, z), (z, x)):
                        f[j] = f[j][::-1]
                    seen[j] = True
                    dq.append(j)
    return f


def _outward(v, f):
    vol = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
    return f[:, ::-1] if vol < 0 else f


def _densify(poly, step):
    """Points every `step` px along a closed polygon -- selectable markers."""
    p = np.asarray(poly, float)
    out = []
    for i in range(len(p)):
        q0, q1 = p[i], p[(i + 1) % len(p)]
        k = max(1, int(np.ceil(np.linalg.norm(q1 - q0) / step)))
        for j in range(k):
            out.append(q0 + (q1 - q0) * j / k)
    return np.asarray(out)


def _sample_bytes(fname):
    with open(os.path.join(ROOT, "data", "samples", fname), "rb") as fh:
        return fh.read()


def _fmt_mpa(pa):
    return "—" if pa is None else f"{pa / 1e6:,.1f} MPa"


def _matplotlib_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "cadai", [(t, tuple(x / 255 for x in c)) for t, c in RAMP])


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="cadai-hero"><h1>CADAI</h1>'
    "<p>Free finite-element stress analysis in your browser. Upload a STEP "
    "file or a picture of a flat part, mark where it's held and where it's "
    "loaded, and see where it's weakest.</p></div>",
    unsafe_allow_html=True)

tab_fea, tab_book, tab_chat, tab_about = st.tabs(
    ["Stress analysis", "Textbook answers", "CADAIGPT assistant",
     "How it works"])


# ===========================================================================
# CADAIGPT
# ===========================================================================
with tab_chat:
    st.subheader("CADAIGPT")
    st.caption("Engineering and FRC questions, answered from a cited "
               "knowledge base (plus the web and The Blue Alliance when "
               "configured).")
    if not os.environ.get("GROQ_API_KEY"):
        # CHANGED 2026-12-19: a visitor is told what works; the set-up detail
        # is for whoever runs the site, so it is the smaller line.
        st.info("The assistant is switched off on this site. The stress "
                "analysis and textbook answers work as normal.")
        st.caption("To switch it on, add `GROQ_API_KEY` to the app's secrets "
                   "(free at console.groq.com/keys). `TAVILY_API_KEY` is "
                   "optional and adds live web sources.")
    history = st.session_state.setdefault("chat", [])
    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander(f"Sources ({len(m['sources'])})"):
                    for s in m["sources"]:
                        t = s.get("title") or s.get("url") or "source"
                        st.markdown(f"- [{t}]({s['url']})" if s.get("url") else f"- {t}")

    q = st.chat_input("Ask about stress, materials, mechanisms, FRC teams…",
                      disabled=not os.environ.get("GROQ_API_KEY"))
    if q:
        history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            from app import chat as chatmod
            final = {}
            status = st.status("Thinking…", expanded=False)

            def _deltas():
                for ev in chatmod.ask_stream(q):
                    t = ev.get("type")
                    if t == "stage":
                        status.update(label={"analyse": "Reading the question…",
                                             "search": "Searching sources…",
                                             "answer": "Writing the answer…"}
                                      .get(ev.get("stage"), "Working…"))
                    elif t == "delta":
                        yield ev.get("text", "")
                    elif t == "done":
                        final.update(ev.get("result") or {})
                    elif t == "error":
                        yield f"\n\n_Assistant error: {ev.get('error') or ev}_"
            try:
                streamed = st.write_stream(_deltas())
            except Exception as e:
                streamed = f"Assistant error: {e}"
                st.error(streamed)
            status.update(label="Done", state="complete")
            answer = final.get("answer") or streamed or "(no answer)"
            sources = [s for s in (final.get("sources") or []) if isinstance(s, dict)]
            if sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for s in sources:
                        t = s.get("title") or s.get("url") or "source"
                        st.markdown(f"- [{t}]({s['url']})" if s.get("url") else f"- {t}")
        history.append({"role": "assistant", "content": answer, "sources": sources})


# ===========================================================================
# TEXTBOOK ANSWERS -- ADDED 2026-11-29
# ===========================================================================
# The four parts with closed-form answers, worked by hand, next to what CADAI
# computes for the same part. The CADAI numbers come from
# data/samples/textbook_results.json, written by tools/validate3d.py, so the
# tab opens instantly; "Re-run" solves one case live through the same call the
# Analyze button makes.
with tab_book:
    st.subheader("Textbook answers")
    st.caption("Four parts whose stress engineers can work out by hand. Each "
               "shows the formula, the hand calculation, and CADAI's answer "
               "for the same STEP part. Load any of them yourself from "
               "\"…or try a sample\" on the Stress analysis tab.")
    saved_res = textbook.load_results()
    live = st.session_state.setdefault("tb_live", {})
    if saved_res:
        st.markdown(
            f"**All readings:** mean difference "
            f"**{saved_res.get('mean_abs_error_pct', 0):.2f}%**, worst "
            f"**{saved_res.get('worst_abs_error_pct', 0):.2f}%** "
            f"(solved {saved_res.get('generated', '?')}"
            + (", with the mesh check; first mesh alone: mean "
               f"{saved_res['first_mesh_mean_abs_error_pct']:.2f}%, worst "
               f"{saved_res['first_mesh_worst_abs_error_pct']:.2f}%"
               if "first_mesh_mean_abs_error_pct" in saved_res else "")
            + ").")
    for case in textbook.CASES:
        with st.container(border=True):
            st.markdown(f"#### {case['title']}")
            st.caption(case["who"])
            st.write(case["blurb"])
            cf, cw = st.columns([0.5, 0.5], gap="medium")
            with cf:
                st.markdown("**Formula**")
                for f in case["formula"]:
                    st.latex(f)
                st.markdown("**Inputs:** " + " · ".join(
                    f"{k} = {v}" for k, v in case["inputs"].items()))
            with cw:
                st.markdown("**Worked by hand**")
                for w in case["working"]:
                    st.markdown(f"- {w}")
            summ = live.get(case["key"]) or \
                (saved_res.get("cases") or {}).get(case["key"])
            if summ:
                st.dataframe(
                    [{"Reading": r["name"],
                      "Textbook (MPa)": round(r["textbook_mpa"], 2),
                      "CADAI (MPa)": round(r["cadai_mpa"], 2),
                      "Difference": round(r["error_pct"], 2)}
                     for r in summ["rows"]],
                    column_config={
                        "Textbook (MPa)": st.column_config.NumberColumn(format="%.2f"),
                        "CADAI (MPa)": st.column_config.NumberColumn(format="%.2f"),
                        "Difference": st.column_config.NumberColumn(format="%+.2f%%")},
                    hide_index=True, width="stretch")
                st.caption(
                    f"Read as: {case['where']}. "
                    f"{summ.get('n_elems', 0):,} quadratic tets"
                    + (f" after the mesh check (from "
                       f"{summ['refine_mesh1_tets']:,}; peak moved "
                       f"{summ['refine_change_pct']:+.1f}%)"
                       if summ.get("refine_pass") else "")
                    + f", {summ.get('elapsed_s', 0)} s"
                    + (" · solved just now" if case["key"] in live else "")
                    + (f" · {summ['support_note']}"
                       if summ.get("support_note") else ""))
            else:
                st.info("No CADAI result saved for this case yet — press "
                        "Re-run.")
            if st.button("Re-run this case", key=f"tb_run_{case['key']}"):
                slots = limits.SOLVE_CONCURRENT > 0
                if slots and not limits.take_slot():
                    st.error("CADAI is already running its maximum number of "
                             "analyses. Try again in a few seconds.")
                else:
                    t0 = time.monotonic()
                    try:
                        with st.spinner(f"Solving {case['title'].lower()}…"):
                            live[case["key"]], _ = textbook.solve(case)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Couldn't solve this case: {e}")
                    finally:
                        if slots:
                            limits.free_slot()
                            limits.record_solve_seconds(time.monotonic() - t0)


# ===========================================================================
# ABOUT
# ===========================================================================
with tab_about:
    st.markdown("""
### What CADAI does
Upload a STEP file or a picture of a flat part, choose a material and a load,
and CADAI computes the stress across the whole part with the **finite element
method**, then colours it so the weak spots are obvious.

* **STEP files** are meshed as the real 3D solid (gmsh / OpenCASCADE) and solved
  with ten-node quadratic tetrahedra. The part appears as a 3D model you can
  turn with the mouse; click it to place supports and loads on a point, a whole
  face, or a region you outline. After solving, the stress is painted on the
  same model — click any spot to read its von Mises stress, or open
  **σ Von Mises** for the distribution, percentiles and hot spots.
* **Images** of flat parts are traced, meshed with six-node quadratic triangles
  and solved in 2D plane stress, with an adaptive second pass that puts more
  elements where the stress changes fastest. Images can also get an automatic
  **pocket plan** (where material can come out safely).

### Not a trained model
The stress numbers come from a physics solver, not machine learning. Stress
problems have exact textbook answers, and a solver can be checked against them;
a trained model would be harder to trust. Only the CADAIGPT assistant uses an
LLM, and it answers from cited sources.

### Accuracy
The four textbook parts — Kirsch plate with a hole, Mc/I beam bending,
Winkler-Bach curved beam, Lamé thick pipe — are on the **Textbook answers**
tab with the hand calculation next to CADAI's answer for the same STEP part,
solved as a 3D solid. Every reading is within about 2%. They can also be
loaded from the sample list. The 2D solver with a converged mesh matches the
same four cases to within 1%. Run `python tools/validate3d.py` and
`python tools/validate.py` to reproduce.

### Second opinion
After a STEP part is solved, **Compare with CalculiX** gives the same mesh,
supports, loads and material to CalculiX, the solver FreeCAD uses, and shows the
percent error. It checks CADAI's solver. It cannot catch a load or support
placed in the wrong spot, because both programs get the same one.

### Limits
Linear static analysis only — no contact, plasticity, large deflection,
vibration or heat. Always sanity-check a result that matters.

Built with Python, scikit-fem, SciPy, gmsh, Triangle and Streamlit.
""")


def _setup_key(*inputs):
    """Fingerprint of everything that decides the solved system, to tell
    whether a stored result still belongs to what is on screen."""
    return json.dumps(inputs, sort_keys=True, default=str)


def _map_payload(res, cmp_):
    """The three maps of the CalculiX viewer: one surface, three paints."""
    locked = _scale_locked(res)
    memo = cmp_.setdefault("_maps", {})
    if locked in memo:
        return memo[locked]
    kt = analysis3d.MODE_KT.get(res.get("mode"), 1.0)
    cx = crosscheck.surface_map(res, cmp_)
    peak = cx.pop("peak_vm_pa") * kt
    allow = float(res.get("allowable_pa") or 0)
    # _res_payload paints CalculiX's numbers exactly as it paints CADAI's.
    maps = {"calculix": _res_payload(dict(
                res, **cx, peak_vm=peak,
                safety_factor=allow / peak if allow and peak else None)),
            "cadai": _res_payload(res)}
    d = crosscheck.surface_diff(res, cmp_)
    worst = float(np.abs(d[np.asarray(res["vexcl"]) == 0]).max(initial=0.0))
    # Never finer than +-1 %, so a trivial difference stays grey.
    top = next((x for x in (1, 2, 5, 10, 20, 50) if worst <= x), 100)
    base = maps["calculix"]
    out = {"rid": base["rid"] + "|ccx", "v": base["v"], "t": base["t"],
           "vexcl": base["vexcl"], "maps": {
               k: {f: v for f, v in m.items()
                   if f not in ("v", "t", "vexcl", "rid")}
               for k, m in maps.items()}}
    out["maps"]["difference"] = {
        "vn": np.round(np.clip(0.5 + d / (2 * top), 0, 1), 4).tolist(),
        "vvm": np.round(d, 4).tolist(), "callouts": [], "diff": True,
        "ramp": [-top, -top / 2, 0, top / 2, top], "peak": worst,
        "allow": None, "info": base["info"]}
    memo[locked] = out
    return out


def _calculix_map(res, cmp_):
    """ADDED 2027-01-02: CalculiX's stress on the part, turned with the mouse
    like CADAI's. A view only: it cannot place supports or loads."""
    try:
        payload = _map_payload(res, cmp_)
    except Exception as e:
        st.info(f"The CalculiX stress map could not be drawn ({e}).")
        return
    st.markdown("**CalculiX stress map**")
    # Its own id: viewers are tracked by id, so sharing the part's would make
    # the two share a camera and the placed supports and loads.
    VIEWER3D(key=f"ccx3_{res.get('_fid')}",
             data={"fid": f"ccx:{res.get('_fid')}", "viewOnly": True,
                   "height": VIEWER_H, "res": payload},
             height=VIEWER_H + 2)
    st.caption("Same colour scale as the CADAI map above. Switch between "
               "**CalculiX**, **CADAI** and **Difference** without losing the "
               "angle, and click the part to read both programs at that spot. "
               "Difference is a share of the peak stress.")


def _calculix_section(res, setup_now):
    """ADDED 2026-12-31: the "Compare with CalculiX" button and its table."""
    system = res.get("_system")
    if not system:
        return
    if res.get("_setup") != setup_now:
        st.caption("**CalculiX comparison:** the supports, loads or settings "
                   "have changed since this result. Analyze again to compare.")
        return
    cmp_ = res.get("_ccx")
    if cmp_ is None:
        cc1, cc2 = st.columns([0.7, 0.3], vertical_alignment="center")
        if not crosscheck.available():
            cc1.caption("**CalculiX comparison:** CalculiX is not installed on "
                        "this server.")
            return
        cc1.caption("**Second opinion:** solve the same mesh, supports, loads "
                    "and material again with CalculiX, the solver FreeCAD "
                    "uses, and show the percent error."
                    + (" The first use downloads CalculiX (about "
                       f"{crosscheck.ccx_fetch.DOWNLOAD_MB} MB)."
                       if crosscheck.needs_download() else ""))
        if not cc2.button("Compare with CalculiX", width="stretch"):
            return
        slots = limits.SOLVE_CONCURRENT > 0
        if slots and not limits.take_slot():
            st.error("CADAI is already running its maximum number of "
                     "analyses. Try again in a few seconds.")
            return
        t0 = time.monotonic()
        try:
            with st.spinner("Solving the same setup in CalculiX…"):
                cmp_ = crosscheck.run(system, res)
        except crosscheck.CrosscheckError as e:
            cmp_ = {"error": str(e)}
        except Exception as e:
            cmp_ = {"error": f"The comparison failed: {e}"}
        finally:
            if slots:
                limits.free_slot()
                limits.record_solve_seconds(time.monotonic() - t0)
        res["_ccx"] = cmp_
        st.rerun()

    st.markdown("**CADAI compared with CalculiX** (the solver FreeCAD uses)")
    if cmp_.get("error"):
        st.warning(cmp_["error"] + " The CADAI result above is unaffected.")
        if st.button("Try the comparison again"):
            res["_ccx"] = None
            st.rerun()
        return
    if not cmp_["ok"]:
        bad = ", ".join(c["name"].lower() for c in cmp_["checks"]
                        if not c["ok"])
        st.error("Setup mismatch, so no percent error is shown. CalculiX did "
                 f"not solve the same problem (failed: {bad}).")
    else:
        st.dataframe(
            [{"Result": f"{r['name']} ({r['unit']})",
              "CADAI": f"{r['cadai']:.5g}", "CalculiX": f"{r['calculix']:.5g}",
              # + 0.0 turns a rounded "-0.000" into "0.000"
              "% error": f"{round(r['error_pct'], 3) + 0.0:.3f}%"}
             for r in cmp_["rows"]],
            hide_index=True, width="stretch")
        kt = analysis3d.MODE_KT.get(res.get("mode"), 1.0)
        st.caption(
            "% error = (CADAI − CalculiX) ÷ CalculiX. The largest surface "
            "stress difference at any one node is "
            f"{cmp_['worst_surface_pct']:.2f}% of the peak. "
            + ("This part was solved with simple 4-node elements, where "
               "stress is constant inside each one. The two programs smooth "
               "that very differently at the surface, so go by the “inside "
               "any element” row and distrust the peak from either. "
               if cmp_.get("linear") else
               "The two programs work out surface stress differently, so a "
               "small difference there is normal. ")
            + (f"These are the stresses before the ×{kt:g} factor that this "
               "“Check for” setting adds to the peak above. "
               if kt != 1.0 else "")
            + "**This shows the two solvers agree, not that the setup is "
            "right:** both used the same mesh, supports and loads.")
        _calculix_map(res, cmp_)
    with st.expander("How the setups were matched"):
        st.dataframe(
            [{"Check (read from CalculiX's own output)": c["name"],
              "Off by": ("under 0.001%" if c["off"] < 1e-5
                         else f"{100 * c['off']:.3f}%"),
              "Result": "match" if c["ok"] else "MISMATCH"}
             for c in cmp_["checks"]], hide_index=True, width="stretch")
        st.caption(f"CalculiX took {cmp_['seconds']:.1f} s.")
        st.download_button("Download the CalculiX input file (.inp)",
                           cmp_["inp"], file_name="cadai_calculix.inp",
                           mime="text/plain")


# The FEA tab is filled LAST on purpose: it calls st.stop() when there is
# nothing to show yet, and st.stop() ends the whole script run -- the chat
# and About tabs must already be drawn by then.
# ===========================================================================
# STRESS ANALYSIS
# ===========================================================================
def _picks_key(file_id):
    return f"picks_{file_id}"


with tab_fea:
    col_in, col_out = st.columns([0.36, 0.64], gap="large")

    # ---------------- inputs ----------------
    with col_in:
        st.subheader("1 · Part")
        up = st.file_uploader(
            "Upload a STEP file or a picture of a flat part",
            type=["step", "stp", "png", "jpg", "jpeg"],
            help="Images: dark part on a light background. STEP files are "
                 "solved as the real 3D solid.")
        sample = st.selectbox("…or try a sample", list(SAMPLES), index=None,
                              placeholder="Choose a sample part")

        data = name = None
        if up is not None:
            data, name = up.getvalue(), up.name
        elif sample is not None:
            name = SAMPLES[sample]
            data = _sample_bytes(name)

        if data and len(data) > limits.max_upload_bytes():
            st.error(f"That file is larger than the {limits.MAX_UPLOAD_MB:g} MB limit.")
            data = None

        is_step = bool(name) and name.lower().endswith((".step", ".stp"))
        file_id = _hash(data) if data else None
        tb_case = textbook.BY_FILE.get(name) if (name and up is None) else None
        if file_id and st.session_state.get("file_id") != file_id:
            st.session_state.file_id = file_id
            st.session_state.result = None
            st.session_state.pick_nonce = 0
            if tb_case is not None:
                # ADDED 2026-11-29: a textbook part arrives with its supports
                # and loads placed (in the viewer's own format, so they show
                # as markers and can be moved or deleted) and the total load
                # it was worked out for.
                st.session_state[f"picks_{file_id}"] = textbook.post_picks(tb_case)
                st.session_state[f"picks_{file_id}_full"] = [
                    {k: v for k, v in p.items()} for p in tb_case["picks"]]
                st.session_state["total_load"] = float(tb_case["load_N"])

        st.subheader("2 · Material & load")
        cat = {m: g["label"] for g in materials.catalog() for m in g["items"]}
        mat_names = [m for g in materials.catalog() for m in g["items"]]
        material = st.selectbox(
            "Material", mat_names,
            index=mat_names.index(materials.DEFAULT) if materials.DEFAULT in mat_names else 0,
            format_func=lambda m: f"{m}   ·   {cat.get(m, '')}")
        mi = materials.info(material)
        st.caption(f"E {mi['E_GPa']} GPa · yield {mi['sy_MPa']} MPa · "
                   f"allowable {mi['allowable_MPa']} MPa"
                   + (f" — {mi['allowable_note']}" if mi.get("allowable_note") else ""))

        c1, c2 = st.columns(2)
        load_case = c1.selectbox("Load case", list(LOAD_CASES),
                                 format_func=LOAD_CASES.get)
        st.session_state.setdefault("total_load", 500.0)
        load = c2.number_input("Total load (N)", min_value=0.1, max_value=5e6,
                               step=50.0, key="total_load")
        c3, c4 = st.columns(2)
        orientation = c3.selectbox(
            "Long direction", ["horizontal", "vertical"],
            format_func=lambda o: "Horizontal ↔" if o == "horizontal" else "Vertical ↕",
            help="The part's LONG direction — not the direction the force points.")
        mode = c4.selectbox("Check for", list(MODES), format_func=MODES.get)

        load_text = st.text_area(
            "Describe the loading in plain English (optional)",
            placeholder="e.g. 1/4 in 6061 arm, cantilevered, 300 N at the tip",
            height=70,
            help="Anything this states (force, case, material, thickness) "
                 "overrides the boxes above.")

        # CHANGED 2026-12-19: these only apply to a picture, so they appear once
        # one is loaded -- on first open the form is just part, material, load.
        if name and not is_step:
            c5, c6 = st.columns(2)
            thickness = c5.number_input("Thickness (mm)", min_value=0.1,
                                        max_value=500.0, value=6.35, step=0.5)
            mesh_density = c6.selectbox("Mesh", list(MESH), index=1,
                                        format_func=MESH.get)
            solve_3d_image = st.toggle(
                "Solve as 3D (extrude the outline)", value=False,
                help="Off: fast 2D plane-stress solve, with pocketing available. "
                     "On: the outline is extruded through the thickness and "
                     "solved with 3D tetrahedra.")
            pocketing = st.toggle("Generate a pocket plan", value=False,
                                  disabled=solve_3d_image)
            if pocketing and not solve_3d_image:
                p1, p2 = st.columns(2)
                rib_mm = p1.number_input("Rib width (mm)", 1.0, 20.0, 3.0, 0.5)
                density = p2.selectbox("Pocket density", list(POCKET_DENSITY),
                                       format_func=POCKET_DENSITY.get)
            else:
                rib_mm, density = 3.0, "normal"
        else:
            thickness, mesh_density, solve_3d_image = 6.35, "standard", True
            pocketing, rib_mm, density = False, 3.0, "normal"
            if is_step:
                st.caption("STEP files are always solved as the exact 3D solid "
                           "read from the file. Thickness is measured, not typed.")

    # ---------------- picks + view ----------------
    with col_out:
        if not data:
            # CHANGED 2026-12-19: the empty half of the first screen shows a real
            # result instead of a prompt. The picture is CADAI's own output for
            # the textbook curved beam (data/samples/textbook_curved_beam.step,
            # its own supports, 1.6 kN, 6061-T6, Locked scale) and the caption
            # quotes that run's numbers. Re-render
            # it if the viewer's look or the solver's answer changes.
            img = os.path.join(ROOT, "data", "samples", "landing_stress_map.png")
            if os.path.exists(img):
                st.image(img, width="stretch")
                st.caption("Example result: a half ring held at one end and "
                           "pulled with 1.6 kN, solved by CADAI as a 3D solid. The inside of the "
                           "curve near the support reaches 254 MPa: 92% of "
                           "6061-T6's allowable, safety factor 1.09.")
            st.markdown("**To start,** choose a sample part under 1 · Part. The "
                        "textbook samples come with their supports and loads "
                        "already placed, so Analyze is the only click left.")
            acc = textbook.load_results()
            if acc.get("mean_abs_error_pct") is not None:
                st.caption(
                    f"Checked against four textbook answers: mean difference "
                    f"{acc['mean_abs_error_pct']:.2f}%, worst "
                    f"{acc['worst_abs_error_pct']:.2f}% (3D solver"
                    + (", with the mesh check"
                       if "first_mesh_mean_abs_error_pct" in acc else "")
                    + "). The hand calculations are on the Textbook answers "
                    "tab.")
            st.stop()

        pk = _picks_key(file_id)
        picks = st.session_state.setdefault(pk, [])
        nonce = st.session_state.get("pick_nonce", 0)

        st.subheader("3 · Supports and loads")
        if not is_step:
            st.caption("Optional. With nothing marked, the load case decides "
                       "(e.g. cantilever = one end fixed, load at the other). "
                       "Drag a box or lasso over part of the edge, then add it.")

        import plotly.graph_objects as go

        selected = []
        if not is_step:
            # ---------- 2D picking on the outline ----------
            try:
                exterior, holes, (W, H) = _outline(data)
            except Exception as e:
                st.error(f"Couldn't find a part in that image: {e}")
                st.stop()
            step = max(W, H) / 220.0
            rings = [exterior] + list(holes)
            bpts = np.vstack([_densify(r, step) for r in rings])
            fig = go.Figure()
            for r in rings:
                rr = np.vstack([r, r[:1]])
                fig.add_trace(go.Scatter(x=rr[:, 0], y=rr[:, 1], mode="lines",
                                         line=dict(color="#e5e7eb", width=2),
                                         hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(
                x=bpts[:, 0], y=bpts[:, 1], mode="markers",
                marker=dict(size=6, color="#6b7280"),
                hovertemplate="x %{x:.0f}px, y %{y:.0f}px<extra></extra>",
                showlegend=False))
            for p in picks:
                fig.add_shape(type="circle", x0=p["x"] - p["r"], x1=p["x"] + p["r"],
                              y0=p["y"] - p["r"], y1=p["y"] + p["r"],
                              line=dict(color=ROLE_COLOR[p["role"]], width=3),
                              fillcolor=ROLE_COLOR[p["role"]], opacity=0.18)
            fig.update_yaxes(autorange="reversed", scaleanchor="x",
                             visible=False)
            fig.update_xaxes(visible=False)
            fig.update_layout(height=int(min(560, max(260, 820 * H / max(W, 1) + 40))),
                              margin=dict(l=0, r=0, t=10, b=0),
                              dragmode="select", plot_bgcolor="#0b0f17",
                              paper_bgcolor="rgba(0,0,0,0)")
            ev = st.plotly_chart(fig, width="stretch", on_select="rerun",
                                 selection_mode=("box", "lasso"),
                                 key=f"sel2d_{file_id}_{nonce}")
            try:
                for q in ev.selection.points:
                    if q.get("curve_number") == len(rings):
                        selected.append((q["x"], q["y"]))
            except Exception:
                pass
        else:
            # ---------- 3D: the old site's viewer, as a JS component ----------
            try:
                with st.spinner("Reading the STEP solid…"):
                    tess = _tessellate(data)
                    tess_pl = _tess_payload(data)
            except Exception as e:
                st.error(f"Couldn't read that STEP file: {e}")
                st.stop()
            spans = np.asarray(tess["bbox"]["spans"], float)
            st.caption(f"Size {spans[0]:.1f} × {spans[1]:.1f} × {spans[2]:.1f} mm"
                       + (f" · measured thickness {tess['thickness_mm']:.2f} mm"
                          if tess.get("thickness_mm") else "")
                       + " · picks are optional: with none, the load case decides.")
            res_now = st.session_state.get("result")
            show_res = bool(res_now and res_now.get("is_3d")
                            and res_now.get("_fid") == file_id and res_now.get("verts"))
            saved = st.session_state.get(pk + "_full") or []
            if show_res and res_now.get("allowable_pa"):
                _scale_radio()
            out = VIEWER3D(
                key=f"v3_{file_id}",
                data={"fid": file_id, "tess": tess_pl, "saved": saved,
                      "height": VIEWER_H,
                      "res": _res_payload(res_now) if show_res else None},
                default={"picks": {"full": saved, "post": picks}},
                height=VIEWER_H + 2,
                on_picks_change=lambda: None)
            state = getattr(out, "picks", None) or {}
            if isinstance(state, dict) and "post" in state:
                st.session_state[pk] = picks = list(state.get("post") or [])
                st.session_state[pk + "_full"] = list(state.get("full") or [])

        # ---------- add / clear picks (images; STEP picks live in the viewer) ----------
        if is_step:
            add_fixed = add_load = False
            n_sel = 0
        else:
            b1, b2, b3 = st.columns([1, 1, 1])
            n_sel = len(selected)
            can_add = n_sel > 0
            add_fixed = b1.button("Add fixed support", disabled=not can_add,
                                  width="stretch")
            add_load = b2.button("Add load", disabled=not can_add,
                                 width="stretch")
            if b3.button("Clear marks", disabled=not picks, width="stretch"):
                st.session_state[pk] = []
                st.session_state.pick_nonce = nonce + 1
                st.rerun()
        if add_fixed or add_load:
            role = "fixed" if add_fixed else "load"
            P = np.asarray(selected, float)
            cx, cy = P.mean(axis=0)
            r = float(np.max(np.linalg.norm(P - [cx, cy], axis=1))) + step
            new = {"role": role, "x": float(cx), "y": float(cy), "r": r}
            if role == "load":
                new.update(fx=0.0, fy=0.0, fz=0.0, torque=0.0, pressure=0.0)
            st.session_state[pk] = picks + [new]
            st.session_state.pick_nonce = nonce + 1
            st.rerun()

        if picks and not is_step:
            st.markdown(" ".join(
                f'<span class="pill pill-{p["role"]}">{ROLE_NAME[p["role"]]}'
                f'{" · " + p["label"] if p.get("label") else ""}</span>'
                for p in picks), unsafe_allow_html=True)
            if not any(p["role"] == "fixed" for p in picks):
                st.warning("You've marked a load but nothing holding the part — "
                           "the load case's default support will be used.")
        elif n_sel:
            st.caption(f"{n_sel} points selected — add them as a support or a load.")

        # ---------- run ----------
        st.subheader("4 · Analyze")
        go_btn = st.button("Analyze", type="primary", width="stretch")
        # Set by the "Check the mesh" button under Results: the same analysis
        # again, with the hot-spot refinement forced on.
        check_mesh = bool(st.session_state.pop("_check_mesh", False))
        setup_now = _setup_key(file_id, picks, material, load_case,
                               orientation, load, load_text)

        if go_btn or check_mesh:
            # A plain-English description overrides the boxes for anything it states.
            ctx = {}
            lc, ori, ld, md, mat, th = load_case, orientation, load, mode, material, thickness
            if load_text.strip():
                try:
                    rx, why = loadctx.parse_regex(load_text)
                    ctx = {"applied": rx, "detail": why}
                    lc = rx.get("load_case", lc)
                    ori = rx.get("orientation", ori)
                    ld = float(rx.get("load", ld))
                    md = rx.get("mode", md)
                    mat = rx.get("material", mat)
                    th = float(rx.get("thickness_mm", th))
                except Exception as e:
                    ctx = {"error": str(e)}

            slots = limits.SOLVE_CONCURRENT > 0
            if slots and not limits.take_slot():
                st.error("CADAI is already running its maximum number of "
                         "analyses. Try again in a few seconds.")
                st.stop()
            t0 = time.monotonic()
            try:
                with st.spinner("Checking the mesh at the hot spots…"
                                if check_mesh else "Meshing and solving…"):
                    if solve_3d_image or is_step:
                        # Kept with a STEP result for "Compare with CalculiX".
                        system = {} if is_step else None
                        res = analysis3d.run(
                            data, filename=name, material=mat, mode=md,
                            load_case=lc, orientation=ori, load=ld,
                            thickness_mm=th, picks=[dict(p) for p in picks],
                            refine=True if check_mesh else "auto",
                            system=system)
                        res["_system"] = system
                        res["_setup"] = setup_now
                    else:
                        res = analysis.run(
                            data, material=mat, mode=md, load_case=lc,
                            orientation=ori, load=ld, do_pocketing=pocketing,
                            rib_mm=rib_mm, density=density,
                            mesh_density=mesh_density, thickness_mm=th,
                            picks=[dict(p) for p in picks])
                        layers = res.pop("_pocket_layers", None)
                        try:
                            from app.save import save_outputs
                            res["saved"] = save_outputs(
                                res, res["image_size"], base_name=name or "part",
                                pocket_layers=layers)
                        except Exception as e:
                            res["saved"] = {"error": str(e)}
                        # Keep the images in the session and delete the files:
                        # Cloud Run's disk is RAM, so files left behind by
                        # every run would slowly eat the instance's memory.
                        files = {}
                        for k in ("png", "pocket_png", "pocket_png_labeled", "json"):
                            pth = (res.get("saved") or {}).get(k)
                            if pth and os.path.exists(pth):
                                with open(pth, "rb") as fh:
                                    files[k] = fh.read()
                                try:
                                    os.remove(pth)
                                except OSError:
                                    pass
                        res["files"] = files
                res["elapsed_s"] = time.monotonic() - t0
                res["load_context"] = ctx
                res["_name"] = name
                res["_fid"] = file_id
                res["_rid"] = f"{file_id}-{time.time():.3f}"
                st.session_state.result = res
            except Exception as e:
                st.session_state.result = None
                st.error(f"Analysis failed: {e}")
            finally:
                if slots:
                    limits.free_slot()
                    limits.record_solve_seconds(time.monotonic() - t0)
            # The viewer above was drawn before the solve; draw it again so it
            # shows the stress map.
            if is_step and st.session_state.get("result"):
                st.rerun()

        # ---------- results ----------
        res = st.session_state.get("result")
        if res:
            st.divider()
            st.subheader("Results")
            sf = res.get("safety_factor")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Peak von Mises", _fmt_mpa(res.get("peak_vm")))
            m2.metric("Safety factor", "—" if sf is None else f"{sf:.2f}")
            m3.metric("Allowable", _fmt_mpa(res.get("allowable_pa")))
            m4.metric("Max deflection", f"{res.get('max_disp_m', 0) * 1000:.3f} mm")
            if sf is not None:
                if sf >= 2:
                    st.markdown('<span class="verdict-ok">Comfortable margin.</span>',
                                unsafe_allow_html=True)
                elif sf >= 1:
                    st.markdown('<span class="verdict-warn">Holds, but the margin '
                                'is thin (below 2).</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="verdict-bad">Predicted to yield — '
                                'peak stress is above the allowable.</span>',
                                unsafe_allow_html=True)

            # ADDED 2026-12-21: the two-mesh check (app/analysis3d.py).
            if res.get("refine_pass"):
                chg = float(res.get("refine_change_pct") or 0.0)
                n1, n2 = res.get("refine_mesh1_tets"), res.get("mesh_tets")
                verdict_txt = {
                    "settled": "The peak has settled.",
                    "still moving": ("The peak is still moving: treat it as "
                                     f"±{abs(chg):.1f}%."),
                    "unsettled": ("The peak moved a lot between the two "
                                  "meshes, so treat it with caution."),
                }.get(res.get("refine_verdict"), "")
                st.caption(
                    f"**Mesh check:** the peak changed {chg:+.1f}% when the "
                    f"mesh was refined at the {res.get('refine_zones')} "
                    f"hottest spots ({n1:,} → {n2:,} elements). "
                    + verdict_txt + " The numbers above are from the refined "
                    "mesh.")
            elif res.get("refine_offered") and res.get("_fid") == file_id:
                cc1, cc2 = st.columns([0.7, 0.3], vertical_alignment="center")
                cc1.caption(
                    "**Mesh check not run:** refining the hot spots and "
                    "solving again would take about "
                    f"{res.get('refine_estimate_s', 0):.0f} s more on this "
                    "server. It shows how much the peak moves on a finer "
                    "mesh.")
                if cc2.button("Check the mesh", width="stretch"):
                    st.session_state["_check_mesh"] = True
                    st.rerun()

            # ADDED 2026-11-29
            if res.get("support_note"):
                st.info(res["support_note"])
            tb_res = textbook.BY_FILE.get(res.get("_name") or "")
            if tb_res is not None and res.get("is_3d"):
                try:
                    got = tb_res["read"](res)
                    st.markdown(f"**Textbook check: {tb_res['title']}** "
                                f"({tb_res['who']})")
                    st.dataframe(
                        [{"Reading": n, "Textbook (MPa)": round(ref, 2),
                          "CADAI (MPa)": round(v, 2),
                          "Difference": round(100 * (v / ref - 1), 2)}
                         for (n, ref), v in zip(tb_res["readings"], got)],
                        column_config={
                            "Textbook (MPa)": st.column_config.NumberColumn(format="%.2f"),
                            "CADAI (MPa)": st.column_config.NumberColumn(format="%.2f"),
                            "Difference": st.column_config.NumberColumn(format="%+.2f%%")},
                        hide_index=True, width="stretch")
                    st.caption("Matches the textbook only with the supports "
                               "and loads it came with and the "
                               f"{tb_res['load_N']:g} N total. The hand "
                               "calculation is on the Textbook answers tab.")
                except Exception:
                    pass

            _calculix_section(res, setup_now)

            if res.get("allowable_pa") and not _SCALE_SHOWN[0]:
                _scale_radio()
            vn_disp, ramp, _g = _display_scale(res)
            if res.get("is_3d") and is_step:
                st.caption("The stress map is painted on the model above — drag "
                           "to rotate, click the part to read the stress at a "
                           "spot, and open **σ Von Mises** for the distribution, "
                           "percentiles and hot spots.")
                try:
                    pl = _res_payload(res)
                    vv = np.asarray(res["verts"], float)
                    rows = ["x_mm,y_mm,z_mm,von_mises_MPa,near_support_or_load"]
                    rows += [f"{a:.3f},{b:.3f},{c:.3f},{m:.3f},{e}" for (a, b, c), m, e
                             in zip(vv, pl["vvm"], pl["vexcl"])]
                    st.download_button("Download surface von Mises (CSV)", "\n".join(rows),
                                       file_name="cadai_von_mises.csv",
                                       mime="text/csv")
                except Exception:
                    pass
            elif res.get("is_3d"):
                v = np.asarray(res["verts"], float)
                f = np.asarray(res["tris"], int)
                try:
                    f = _outward(v, _orient_faces(f))
                except Exception:
                    pass
                vn = np.asarray(vn_disp, float)
                tickvals = [0, .25, .5, .75, 1] if len(ramp) == 5 else None
                ticktext = ([f"{x / 1e6:.0f}" for x in ramp[:-1]] + [f"{ramp[-1] / 1e6:.0f}+"]) if tickvals else None
                fig3 = go.Figure(go.Mesh3d(
                    x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                    intensity=vn, cmin=0, cmax=1, colorscale=PLOTLY_SCALE,
                    flatshading=False,
                    # Soft light: enough shading to read the shape, not so much
                    # that shadow is mistaken for low stress.
                    lighting=dict(ambient=0.7, diffuse=0.4, specular=0.05),
                    colorbar=dict(title="MPa", tickvals=tickvals, ticktext=ticktext),
                    hoverinfo="skip"))
                for co in (res.get("callouts") or [])[:3]:
                    fig3.add_trace(go.Scatter3d(
                        x=[co["x"]], y=[co["y"]], z=[co["z"]], mode="markers+text",
                        marker=dict(size=5, color="white"),
                        text=[f"{co.get('vm', 0) / 1e6:.0f} MPa" if co.get("vm") else "peak"],
                        textposition="top center", showlegend=False))
                fig3.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0),
                                   scene=dict(aspectmode="data",
                                              camera=dict(eye=dict(x=1.4, y=-2.3, z=1.8)),
                                              xaxis_title="X mm", yaxis_title="Y mm",
                                              zaxis_title="Z mm"))
                st.plotly_chart(fig3, width="stretch")
                st.caption("Drag to rotate · scroll to zoom. Colour = von Mises stress.")
            else:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                import matplotlib.tri as mtri
                nodes = np.asarray(res["nodes"], float)
                tris = np.asarray(res["tris"], int)
                vn = np.asarray(vn_disp, float)
                W, H = res["image_size"]
                figm, ax = plt.subplots(figsize=(10, 10 * H / max(W, 1) + 0.6), dpi=130)
                # CHANGED 2026-11-29: dark figure to match the app
                figm.patch.set_facecolor("#0b0f17")
                ax.set_facecolor("#0b0f17")
                tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tris)
                pc = ax.tripcolor(tri, vn, cmap=_matplotlib_cmap(), vmin=0, vmax=1,
                                  shading="gouraud")
                for ring in res.get("pocket_outlines") or []:
                    rr = np.asarray(ring, float)
                    if len(rr) > 2:
                        rr = np.vstack([rr, rr[:1]])
                        ax.plot(rr[:, 0], rr[:, 1], color="white", lw=1.0, ls="--")
                bc = res.get("bc") if isinstance(res.get("bc"), dict) else {}
                for key, col in (("support_pts", ROLE_COLOR["fixed"]),
                                 ("load_pts", ROLE_COLOR["load"])):
                    P = np.asarray(bc.get(key) or [], float)
                    if P.ndim == 2 and P.shape[1] >= 2:
                        ax.scatter(P[:, 0], P[:, 1], s=6, color=col, zorder=3)
                for co in (res.get("callouts") or [])[:3]:
                    ax.plot(co["x"], co["y"], "o", ms=9, mfc="none", mec="white", mew=2)
                ax.set_aspect("equal")
                ax.invert_yaxis()
                ax.axis("off")
                cb = figm.colorbar(pc, ax=ax, orientation="horizontal",
                                   fraction=0.05, pad=0.02)
                if len(ramp) == 5:
                    cb.set_ticks([0, .25, .5, .75, 1])
                    cb.set_ticklabels([f"{x / 1e6:.0f}" for x in ramp[:-1]] + [f"{ramp[-1] / 1e6:.0f}+"])
                cb.set_label("von Mises stress (MPa)", color="#e5e7eb")
                cb.ax.tick_params(colors="#e5e7eb")
                cb.outline.set_edgecolor("#374151")
                st.pyplot(figm, width="stretch")
                plt.close(figm)
                st.caption("Blue dots: supports used · amber dots: loads used · "
                           "white rings: highest-stress spots"
                           + (" · dashed: pockets to cut" if res.get("pocket_outlines") else ""))

            # ---- detail ----
            drivers = res.get("drivers") or []
            if drivers:
                st.markdown("**Why it's stressed there:** " + " · ".join(drivers))
            for k in ("solver_note", "mesh_note", "element_note"):
                if res.get(k):
                    st.info(res[k])
            mesh = res.get("mesh") or {}
            if mesh.get("note"):
                verdict = mesh.get("verdict")
                (st.success if verdict == "good" else st.warning)(
                    f"Mesh: {mesh['note']}")

            pk_stats = res.get("pocketing")
            files = res.get("files") or {}
            if pk_stats:
                st.markdown("#### Pocket plan")
                img = files.get("pocket_png_labeled") or files.get("pocket_png")
                if img:
                    st.image(img, width="stretch")
                st.json(pk_stats, expanded=False)

            with st.expander("Run details"):
                lcx = res.get("load_context") or {}
                if lcx.get("detail"):
                    st.markdown("**From your description:** " +
                                "; ".join(str(d) for d in lcx["detail"]))
                st.write({
                    "file": res.get("_name"),
                    "solver": res.get("solver") or "2D plane stress",
                    "element": res.get("element"),
                    "elements": res.get("n_elems"),
                    "unknowns (DOFs)": res.get("n_dofs"),
                    "linear solver": res.get("linear_solver"),
                    "load applied as": res.get("load_applied_as"),
                    "geometry": res.get("geometry_source"),
                    "thickness (mm)": res.get("thickness_mm"),
                    "thickness source": res.get("thickness_source"),
                    "material": res.get("material"),
                    "mode": res.get("mode"),
                    "time (s)": round(res.get("elapsed_s", 0), 2),
                    "mesh check": (
                        f"refined at {res.get('refine_zones')} hot spots, "
                        f"{res.get('refine_mesh1_tets'):,} → "
                        f"{res.get('mesh_tets'):,} elements, first-mesh peak "
                        f"{(res.get('refine_peak1_vm') or 0) / 1e6:.2f} MPa, "
                        f"change {res.get('refine_change_pct'):+.2f}%, "
                        f"{res.get('refine_seconds')} s"
                        if res.get("refine_pass") else
                        res.get("refine_skipped") or res.get("refine_error")
                        or ("offered, not run (time budget)"
                            if res.get("refine_offered") else None)),
                })

            # ---- downloads ----
            d1, d2, d3 = st.columns(3)
            summary = {k: res.get(k) for k in (
                "_name", "material", "mode", "load_case", "peak_vm", "allowable_pa",
                "safety_factor", "max_disp_m", "thickness_mm", "n_elems", "n_dofs",
                "element", "drivers", "callouts", "pocketing", "elapsed_s",
                "refine_pass", "refine_mesh1_tets", "refine_peak1_vm",
                "refine_change_pct")}
            d1.download_button("Download summary (JSON)", json.dumps(summary, indent=2, default=str),
                               file_name="cadai_result.json", mime="application/json",
                               width="stretch")
            if files.get("png"):
                d2.download_button("Download stress map (PNG)", files["png"],
                                   file_name="cadai_stress.png", mime="image/png",
                                   width="stretch")
            if files.get("pocket_png"):
                d3.download_button("Download pocket plan (PNG)", files["pocket_png"],
                                   file_name="cadai_pockets.png", mime="image/png",
                                   width="stretch")
