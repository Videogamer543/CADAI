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
from app.geometry import extract_polygons  # noqa: E402

st.set_page_config(page_title="CADAI — free stress analysis", page_icon="🛠️",
                   layout="wide", initial_sidebar_state="collapsed")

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
ROLE_COLOR = {"fixed": "#2563eb", "load": "#dc2626"}
ROLE_NAME = {"fixed": "Fixed support", "load": "Load"}
SAMPLES = {
    "Plate with a hole (image)": "plate_with_hole.png",
    "Plate with a hole (STEP)": "plate_with_hole.step",
}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1400px;}
  .cadai-hero h1 {font-size: 2.1rem; margin-bottom: 0;}
  .cadai-hero p {color: #6b7280; margin-top: .2rem; font-size: 1.02rem;}
  div[data-testid="stMetricValue"] {font-size: 1.55rem;}
  .pill {display:inline-block; padding:2px 10px; border-radius:999px;
         font-size:.82rem; font-weight:600; margin-right:6px;}
  .pill-fixed {background:#dbeafe; color:#1e40af;}
  .pill-load {background:#fee2e2; color:#991b1b;}
  .verdict-ok {color:#15803d; font-weight:700;}
  .verdict-warn {color:#b45309; font-weight:700;}
  .verdict-bad {color:#b91c1c; font-weight:700;}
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
def _surface_samples(data: bytes, n: int = 6000):
    """Points spread evenly over the STEP surface, each with its normal.

    These are what you box-select in the projection view; the selection is
    sent to the solver as a 'patch' pick (points + normals), which the 3D
    solver already understands -- it is how the old 3D viewer sent a face.
    """
    t = _tessellate(data)
    v = np.asarray(t["verts"], float)
    f = np.asarray(t["tris"], int)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    keep = area > 1e-12
    a, b, c, cr, area = a[keep], b[keep], c[keep], cr[keep], area[keep]
    nrm = cr / (2.0 * area[:, None])
    rng = np.random.default_rng(0)
    idx = rng.choice(len(area), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = ((1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx]
           + (s * r2)[:, None] * c[idx])
    spacing = float(np.sqrt(area.sum() / n))
    return pts, nrm[idx], spacing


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
    '<div class="cadai-hero"><h1>🛠️ CADAI</h1>'
    "<p>Free finite-element stress analysis in your browser. Upload a STEP "
    "file or a picture of a flat part, mark where it's held and where it's "
    "pushed, and see where it's weakest.</p></div>",
    unsafe_allow_html=True)

tab_fea, tab_chat, tab_about = st.tabs(
    ["📐 Stress analysis", "💬 CADAIGPT assistant", "ℹ️ How it works"])


# ===========================================================================
# CADAIGPT
# ===========================================================================
with tab_chat:
    st.subheader("CADAIGPT — engineering & FRC assistant")
    st.caption("Answers from a cited engineering knowledge base (plus the web "
               "and The Blue Alliance when configured).")
    if not os.environ.get("GROQ_API_KEY"):
        st.warning("The assistant isn't configured: add `GROQ_API_KEY` to this "
                   "app's secrets (free at console.groq.com/keys). "
                   "`TAVILY_API_KEY` is optional and adds live web sources.")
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
# ABOUT
# ===========================================================================
with tab_about:
    st.markdown("""
### What CADAI does
Upload a STEP file or a picture of a flat part, choose a material and a load,
and CADAI computes the stress across the whole part with the **finite element
method**, then colours it so the weak spots are obvious.

* **STEP files** are meshed as the real 3D solid (gmsh / OpenCASCADE) and solved
  with ten-node quadratic tetrahedra.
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
The 2D solver with a converged mesh matches the textbook cases (Kirsch plate
with a hole, Mc/I beam bending, Winkler-Bach curved beam, Lamé thick pipe) to
within 1%. Run `python tools/validate.py` to reproduce.

### Limits
Linear static analysis only — no contact, plasticity, large deflection,
vibration or heat. Always sanity-check a result that matters.

Built with Python, scikit-fem, SciPy, gmsh, Triangle and Streamlit.
""")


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
            "STEP file (.step/.stp) or image of a flat part (.png/.jpg)",
            type=["step", "stp", "png", "jpg", "jpeg"],
            help="Images: dark part on a light background. STEP files are "
                 "solved as the real 3D solid.")
        sample = st.selectbox("…or try a sample", ["—"] + list(SAMPLES))

        data = name = None
        if up is not None:
            data, name = up.getvalue(), up.name
        elif sample != "—":
            name = SAMPLES[sample]
            data = _sample_bytes(name)

        if data and len(data) > limits.max_upload_bytes():
            st.error(f"That file is larger than the {limits.MAX_UPLOAD_MB:g} MB limit.")
            data = None

        is_step = bool(name) and name.lower().endswith((".step", ".stp"))
        file_id = _hash(data) if data else None
        if file_id and st.session_state.get("file_id") != file_id:
            st.session_state.file_id = file_id
            st.session_state.result = None
            st.session_state.pick_nonce = 0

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
        load = c2.number_input("Total load (N)", min_value=0.1, max_value=5e6,
                               value=500.0, step=50.0)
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

        if not is_step:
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
            st.caption("STEP files are always solved as the exact 3D solid "
                       "read from the file. Thickness is measured, not typed.")

    # ---------------- picks + view ----------------
    with col_out:
        if not data:
            st.info("Upload a part or pick a sample on the left to get started.")
            st.stop()

        pk = _picks_key(file_id)
        picks = st.session_state.setdefault(pk, [])
        nonce = st.session_state.get("pick_nonce", 0)

        st.subheader("3 · Where is it held, and where is it pushed?")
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
                                         line=dict(color="#111827", width=2),
                                         hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(
                x=bpts[:, 0], y=bpts[:, 1], mode="markers",
                marker=dict(size=6, color="#9ca3af"),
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
                              dragmode="select", plot_bgcolor="white")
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
            # ---------- 3D: faces of the bounding box, or select on a view ----------
            try:
                with st.spinner("Reading the STEP solid…"):
                    tess = _tessellate(data)
            except Exception as e:
                st.error(f"Couldn't read that STEP file: {e}")
                st.stop()
            pts, nrm, spacing = _surface_samples(data)
            V = np.asarray(tess["verts"], float)
            F = np.asarray(tess["tris"], int)
            bb_min = np.asarray(tess["bbox"]["min"], float)
            bb_max = np.asarray(tess["bbox"]["max"], float)
            spans = bb_max - bb_min
            st.caption(f"Size {spans[0]:.1f} × {spans[1]:.1f} × {spans[2]:.1f} mm"
                       + (f" · measured thickness {tess['thickness_mm']:.2f} mm"
                          if tess.get("thickness_mm") else ""))

            views = {
                "Top (looking down −Z)": (0, 1, np.array([0, 0, 1.0])),
                "Bottom (looking up +Z)": (0, 1, np.array([0, 0, -1.0])),
                "Front (from −Y)": (0, 2, np.array([0, -1.0, 0])),
                "Back (from +Y)": (0, 2, np.array([0, 1.0, 0])),
                "Right (from +X)": (1, 2, np.array([1.0, 0, 0])),
                "Left (from −X)": (1, 2, np.array([-1.0, 0, 0])),
            }
            vcol, mcol = st.columns([0.5, 0.5])
            view = vcol.selectbox("Select faces on this view", list(views))
            ax_u, ax_v, toward = views[view]
            facing = (nrm @ toward) > 0.35
            vis = np.where(facing)[0]
            depth = pts[vis] @ toward

            names = "XYZ"
            fig = go.Figure(go.Scatter(
                x=pts[vis, ax_u], y=pts[vis, ax_v], mode="markers",
                marker=dict(size=3, opacity=0.8, color=depth, colorscale="Greys",
                            reversescale=True, showscale=False),
                customdata=vis,
                hovertemplate=f"{names[ax_u]} %{{x:.1f}}, {names[ax_v]} %{{y:.1f}} mm<extra></extra>",
                showlegend=False))
            for p in picks:
                P = np.asarray([q[:3] for q in p.get("pts", [])]) if p.get("pts") \
                    else np.asarray([[p["x"], p["y"], p.get("z", 0)]])
                fig.add_trace(go.Scatter(x=P[:, ax_u], y=P[:, ax_v], mode="markers",
                                         marker=dict(size=5, color=ROLE_COLOR[p["role"]]),
                                         hoverinfo="skip", showlegend=False))
            fig.update_yaxes(scaleanchor="x", title=f"{names[ax_v]} (mm)")
            fig.update_xaxes(title=f"{names[ax_u]} (mm)")
            fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                              dragmode="select", plot_bgcolor="white")
            ev = st.plotly_chart(fig, width="stretch", on_select="rerun",
                                 selection_mode=("box", "lasso"),
                                 key=f"sel3d_{file_id}_{view}_{nonce}")
            try:
                for q in ev.selection.points:
                    if q.get("curve_number") == 0:
                        selected.append(int(q["customdata"] if not isinstance(
                            q["customdata"], list) else q["customdata"][0]))
            except Exception:
                pass

            with mcol:
                faces = {
                    "−X end": (0, -1), "+X end": (0, 1), "−Y side": (1, -1),
                    "+Y side": (1, 1), "−Z face": (2, -1), "+Z face": (2, 1)}
                face = st.selectbox("…or a whole outer face", ["—"] + list(faces))

        # ---------- add / clear picks ----------
        b1, b2, b3 = st.columns([1, 1, 1])
        n_sel = len(selected)
        can_add = n_sel > 0 or (is_step and face != "—")
        add_fixed = b1.button("➕ Fixed support", disabled=not can_add,
                              width="stretch")
        add_load = b2.button("➕ Load", disabled=not can_add,
                             width="stretch")
        if b3.button("Clear marks", disabled=not picks, width="stretch"):
            st.session_state[pk] = []
            st.session_state.pick_nonce = nonce + 1
            st.rerun()
        if add_fixed or add_load:
            role = "fixed" if add_fixed else "load"
            if not is_step:
                P = np.asarray(selected, float)
                cx, cy = P.mean(axis=0)
                r = float(np.max(np.linalg.norm(P - [cx, cy], axis=1))) + step
                new = {"role": role, "x": float(cx), "y": float(cy), "r": r}
            elif n_sel > 0:
                idx = np.asarray(selected)
                if len(idx) > 400:   # the solver's per-pick sample limit
                    idx = idx[np.linspace(0, len(idx) - 1, 400).astype(int)]
                c = pts[idx].mean(axis=0)
                new = {"role": role, "shape": "patch",
                       "x": float(c[0]), "y": float(c[1]), "z": float(c[2]),
                       "r": 2.0 * spacing,
                       "pts": np.round(np.hstack([pts[idx], nrm[idx]]), 4).tolist()}
            else:
                ax, sgn = faces[face]
                c = (bb_min + bb_max) / 2.0
                c[ax] = bb_max[ax] if sgn > 0 else bb_min[ax]
                n = np.zeros(3)
                n[ax] = sgn
                new = {"role": role, "shape": "plane",
                       "x": float(c[0]), "y": float(c[1]), "z": float(c[2]),
                       "r": float(np.linalg.norm(spans)), "tol": 0.5,
                       "nx": float(n[0]), "ny": float(n[1]), "nz": float(n[2]),
                       "label": face}
            if role == "load":
                new.update(fx=0.0, fy=0.0, fz=0.0, torque=0.0, pressure=0.0)
            st.session_state[pk] = picks + [new]
            st.session_state.pick_nonce = nonce + 1
            st.rerun()

        if picks:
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
        go_btn = st.button("▶ Analyze", type="primary", width="stretch")

        if go_btn:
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
                with st.spinner("Meshing and solving…"):
                    if solve_3d_image or is_step:
                        res = analysis3d.run(
                            data, filename=name, material=mat, mode=md,
                            load_case=lc, orientation=ori, load=ld,
                            thickness_mm=th, picks=[dict(p) for p in picks])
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
                st.session_state.result = res
            except Exception as e:
                st.session_state.result = None
                st.error(f"Analysis failed: {e}")
            finally:
                if slots:
                    limits.free_slot()
                    limits.record_solve_seconds(time.monotonic() - t0)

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
                    st.markdown('<span class="verdict-ok">✔ Comfortable margin.</span>',
                                unsafe_allow_html=True)
                elif sf >= 1:
                    st.markdown('<span class="verdict-warn">⚠ Holds, but the margin '
                                'is thin (below 2).</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="verdict-bad">✖ Predicted to yield — '
                                'peak stress is above the allowable.</span>',
                                unsafe_allow_html=True)

            ramp = res.get("ramp_vm") or []
            if res.get("is_3d"):
                v = np.asarray(res["verts"], float)
                f = np.asarray(res["tris"], int)
                try:
                    f = _outward(v, _orient_faces(f))
                except Exception:
                    pass
                vn = np.asarray(res["vnorm"], float)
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
                        marker=dict(size=5, color="black"),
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
                vn = np.asarray(res["von_mises_norm"], float)
                W, H = res["image_size"]
                figm, ax = plt.subplots(figsize=(10, 10 * H / max(W, 1) + 0.6), dpi=130)
                tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tris)
                pc = ax.tripcolor(tri, vn, cmap=_matplotlib_cmap(), vmin=0, vmax=1,
                                  shading="gouraud")
                for ring in res.get("pocket_outlines") or []:
                    rr = np.asarray(ring, float)
                    if len(rr) > 2:
                        rr = np.vstack([rr, rr[:1]])
                        ax.plot(rr[:, 0], rr[:, 1], color="black", lw=1.0, ls="--")
                bc = res.get("bc") if isinstance(res.get("bc"), dict) else {}
                for key, col in (("support_pts", ROLE_COLOR["fixed"]),
                                 ("load_pts", ROLE_COLOR["load"])):
                    P = np.asarray(bc.get(key) or [], float)
                    if P.ndim == 2 and P.shape[1] >= 2:
                        ax.scatter(P[:, 0], P[:, 1], s=6, color=col, zorder=3)
                for co in (res.get("callouts") or [])[:3]:
                    ax.plot(co["x"], co["y"], "o", ms=9, mfc="none", mec="black", mew=2)
                ax.set_aspect("equal")
                ax.invert_yaxis()
                ax.axis("off")
                cb = figm.colorbar(pc, ax=ax, orientation="horizontal",
                                   fraction=0.05, pad=0.02)
                if len(ramp) == 5:
                    cb.set_ticks([0, .25, .5, .75, 1])
                    cb.set_ticklabels([f"{x / 1e6:.0f}" for x in ramp[:-1]] + [f"{ramp[-1] / 1e6:.0f}+"])
                cb.set_label("von Mises stress (MPa)")
                st.pyplot(figm, width="stretch")
                plt.close(figm)
                st.caption("Blue dots: supports used · red dots: loads used · "
                           "black rings: highest-stress spots"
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
                })

            # ---- downloads ----
            d1, d2, d3 = st.columns(3)
            summary = {k: res.get(k) for k in (
                "_name", "material", "mode", "load_case", "peak_vm", "allowable_pa",
                "safety_factor", "max_disp_m", "thickness_mm", "n_elems", "n_dofs",
                "element", "drivers", "callouts", "pocketing", "elapsed_s")}
            d1.download_button("⬇ Summary (JSON)", json.dumps(summary, indent=2, default=str),
                               file_name="cadai_result.json", mime="application/json",
                               width="stretch")
            if files.get("png"):
                d2.download_button("⬇ Stress map (PNG)", files["png"],
                                   file_name="cadai_stress.png", mime="image/png",
                                   width="stretch")
            if files.get("pocket_png"):
                d3.download_button("⬇ Pocket plan (PNG)", files["pocket_png"],
                                   file_name="cadai_pockets.png", mime="image/png",
                                   width="stretch")
