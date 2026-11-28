"""
StressViz FastAPI backend — full Python engine.

Endpoints:
  GET  /                 → frontend
  GET  /api/materials    → material library (names)
  POST /api/analyze      → image → FEM stress (+ optional pocketing), saved to disk
  POST /api/parse_load   → plain-English loading description → solver settings
  POST /api/chat         → engineering/FRC assistant (Groq + search + TBA)
  GET  /api/health

Run:  uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations
import os
import time

# Load .env BEFORE anything reads os.environ. Without this the keys sitting in
# .env were never visible to the process, so every chat call died with
# "GROQ_API_KEY not set" and the UI silently showed "(no answer)".
try:
    from dotenv import load_dotenv
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _ENV = os.path.join(_ROOT, ".env")
    if not os.path.exists(_ENV) and os.path.exists(_ENV + ".example"):
        import shutil
        shutil.copyfile(_ENV + ".example", _ENV)   # so there's a file to fill in
    load_dotenv(_ENV)
    load_dotenv()  # also honour a .env in the current working directory
    # Placeholder values from .env.example must not count as real keys.
    for _k in ("GROQ_API_KEY", "TAVILY_API_KEY", "TBA_API_KEY"):
        _v = (os.environ.get(_k) or "").strip()
        if not _v or _v.startswith("your_") or _v.endswith("_here"):
            os.environ.pop(_k, None)
except Exception:
    pass

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import (JSONResponse, FileResponse, StreamingResponse,
                               RedirectResponse, HTMLResponse)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import analysis, materials, loadctx, limits
from . import onshape as onshape_api
from . import onshape_oauth
from . import chat as chatmod
from .save import save_outputs

app = FastAPI(title="CADAI", version="2.0")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")


@app.middleware("http")
async def guard(request, call_next):
    """Everything that has to happen before a request is allowed to cost money.

    One middleware rather than a decorator on each endpoint, because the checks
    that matter most -- the password, and the size of the body -- have to happen
    BEFORE the endpoint's signature is satisfied. By the time an `UploadFile`
    parameter has been filled in, the multipart parser has already written the
    whole upload to a temporary file, which is precisely the thing a size limit
    exists to prevent.

    On a laptop with nothing configured every branch below is skipped, and this
    costs one string comparison per request. See app/limits.py.
    """
    path = request.url.path

    # Health stays open even behind the password, so a host's uptime check does
    # not need credentials and a locked-out owner can still see the server is up.
    # It reports configuration, never secrets.
    if path != "/api/health" and not limits.password_ok(request):
        return JSONResponse(
            {"error": "Not authorised.",
             "answer": "This CADAI needs a password.",
             "detail": "This CADAI needs a password."},
            status_code=401,
            # Without this the browser has no idea it should ask for one, and
            # the visitor just sees a blank 401.
            headers={"WWW-Authenticate": 'Basic realm="CADAI"'},
        )

    kind = limits.kind_of(path)
    if kind is None:
        return await call_next(request)

    if kind == "solve" and limits.declared_too_big(request):
        return JSONResponse(
            {"error": "file too large",
             "detail": "That file is larger than the %g MB limit."
                       % limits.MAX_UPLOAD_MB},
            status_code=413)

    denied = limits.check_rate(kind, limits.client_ip(request))
    if denied:
        status, msg = denied
        # `answer` as well as `detail`, because a refused chat request is
        # rendered in the answer bubble and a bubble reading "(no answer)" tells
        # the reader nothing about why.
        return JSONResponse({"error": msg, "detail": msg, "answer": msg,
                             "sources": []}, status_code=status)

    if kind == "solve":
        if not limits.take_slot():
            return JSONResponse(
                {"error": "busy",
                 "detail": "CADAI is already running its maximum of %d "
                           "analyses. They take under a minute -- try again "
                           "shortly." % limits.SOLVE_CONCURRENT},
                status_code=503)
        t0 = time.monotonic()
        try:
            return await call_next(request)
        finally:
            # try/finally, not a plain call: an endpoint that raises must still
            # give the slot back, or a handful of failed solves permanently
            # closes the server for everyone. The same argument applies to the
            # machine-time budget -- a solve that crashed after eighty seconds
            # cost eighty seconds, and not charging for failures would make a
            # crash loop the cheapest way to burn the host's allowance.
            limits.record_solve_seconds(time.monotonic() - t0)
            limits.free_slot()

    return await call_next(request)


MAX_PICKS = 64
# Samples per selected curved face. Enough to cover a bore wall without the
# radius having to be wide, few enough that sixty-four picks cannot turn one
# request into megabytes of coordinates.
MAX_PATCH_PTS = 400


def _parse_picks(raw, dims=2):
    """Clicked features, validated into something the solver can trust.

    Everything in here arrives from a browser, so nothing is believed: the
    role has to be one of two words, the numbers have to be finite, and the
    list has a length limit. A malformed pick is dropped rather than raising,
    because losing one click is a smaller failure than refusing to analyse the
    part -- and a pick that was dropped is visible on the result, since the
    supports and arrows are drawn from what the solve actually used.
    """
    if not raw:
        return []
    import json
    import math
    try:
        items = json.loads(raw)
    except Exception:
        return []
    if not isinstance(items, list):
        return []
    out = []
    for it in items[:MAX_PICKS]:
        if not isinstance(it, dict):
            continue
        role = str(it.get("role") or "").lower()
        if role not in ("fixed", "support", "load", "pin"):
            continue

        def num(key, default=0.0):
            try:
                v = float(it.get(key, default))
            except (TypeError, ValueError):
                return default
            return v if math.isfinite(v) else default

        shape = str(it.get("shape") or "").lower()
        r = num("r")
        # A radius is how a POINT says how much of the boundary it means, so a
        # point without one is meaningless and is dropped. A shape that
        # carries its own extent -- a drawn outline, a cloud of samples -- does
        # not need one, and refusing it for a missing radius throws away a
        # perfectly well specified selection. That is not hypothetical: it is
        # what made the first end-to-end region solve come back at 0.00 MPa,
        # with the pick silently gone and the load case quietly used instead.
        if r <= 0 and shape not in ("region", "patch"):
            continue
        rec = {"role": ("fixed" if role in ("fixed", "support") else role),
               "x": num("x"), "y": num("y"), "r": r}
        # A face selection. The extra numbers are validated the same way as
        # everything else and the shape word is only honoured when the geometry
        # that goes with it is actually present, so a pick claiming to be a
        # span but carrying no endpoints degrades to the point it already is
        # rather than reaching the solver half-formed.
        if shape == "span" and dims == 2:
            x0, y0 = num("x0", rec["x"]), num("y0", rec["y"])
            x1, y1 = num("x1", rec["x"]), num("y1", rec["y"])
            if math.hypot(x1 - x0, y1 - y0) > 0.0:
                rec.update(shape="span", x0=x0, y0=y0, x1=x1, y1=y1)
        elif shape == "plane" and dims == 3:
            nx, ny, nz = num("nx"), num("ny"), num("nz")
            if math.sqrt(nx * nx + ny * ny + nz * nz) > 0.0:
                rec.update(shape="plane", nx=nx, ny=ny, nz=nz,
                           tol=max(num("tol", 0.5), 0.05))
        elif shape == "region" and dims == 3:
            # A boundary drawn on a face: the face's plane, plus the outline.
            # Three points is the fewest that enclose anything; anything less
            # is a stray click and is dropped rather than guessed at.
            nx, ny, nz = num("nx"), num("ny"), num("nz")
            raw_poly = it.get("poly")
            poly = []
            if isinstance(raw_poly, list):
                for q in raw_poly[:MAX_PATCH_PTS]:
                    if not isinstance(q, (list, tuple)) or len(q) < 3:
                        continue
                    try:
                        w = [float(a) for a in q[:3]]
                    except (TypeError, ValueError):
                        continue
                    if all(math.isfinite(a) for a in w):
                        poly.append(w)
            if len(poly) >= 3 and math.sqrt(nx * nx + ny * ny + nz * nz) > 0.0:
                rec.update(shape="region", nx=nx, ny=ny, nz=nz, poly=poly,
                           tol=max(num("tol", 0.5), 0.05))
        elif shape == "patch" and dims == 3:
            # A curved face: points with normals, spread over the surface.
            # Every sample is checked rather than the list being trusted by
            # its length -- one NaN in a coordinate would otherwise put a
            # support somewhere the part is not, and a bad sample is cheaper
            # to drop than a bad clamp is to notice.
            raw_pts = it.get("pts")
            good = []
            if isinstance(raw_pts, list):
                for q in raw_pts[:MAX_PATCH_PTS]:
                    if not isinstance(q, (list, tuple)) or len(q) < 6:
                        continue
                    try:
                        v = [float(a) for a in q[:6]]
                    except (TypeError, ValueError):
                        continue
                    if not all(math.isfinite(a) for a in v):
                        continue
                    if math.sqrt(v[3] ** 2 + v[4] ** 2 + v[5] ** 2) <= 0.0:
                        continue
                    good.append(v)
            if good:
                rec.update(shape="patch", pts=good)
        if rec["role"] == "pin":
            dofs = str(it.get("dofs") or "xy").lower()
            rec["dofs"] = "".join(c for c in dofs if c in "xy") or "xy"
        if dims == 3:
            rec["z"] = num("z")
        if rec["role"] == "load":
            # A load point with no vector is legal and is the normal case: the
            # solver gives it the load case's own direction and its share of
            # the total. Rejecting it here, which an earlier version did, made
            # "click where the load goes" impossible without also choosing a
            # compass direction first.
            rec["fx"], rec["fy"] = num("fx"), num("fy")
            if dims == 3:
                rec["fz"] = num("fz")
            rec["torque"] = num("torque")
            rec["pressure"] = num("pressure")
        lab = it.get("label")
        if isinstance(lab, str):
            rec["label"] = lab[:40]
        out.append(rec)
    return out


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "chat_ready": bool(os.environ.get("GROQ_API_KEY")),
        "search_ready": bool(os.environ.get("TAVILY_API_KEY")),
        "limits": limits.status(),
        # Reports whether OAuth is wired up and which redirect this server will
        # send, because "it does not match what you registered" is the failure
        # every OAuth setup hits first and the hardest one to see from outside.
        "onshape": {
            "oauth_configured": onshape_oauth.configured(),
            "redirect_uri": onshape_oauth.redirect_uri(),
            "api_key_fallback": bool(os.environ.get("ONSHAPE_ACCESS_KEY")),
        },
    }


@app.get("/api/materials")
def material_list():
    """The library, flat and grouped.

    `materials` stays a flat sorted list so nothing that already reads this
    endpoint breaks. `groups` is what the dropdown actually renders, because a
    flat alphabetical list of 145 materials puts "Zirconia" and "Zinc" next to
    the aluminium a team uses every day. `info` rides along so the UI can show
    a material's real numbers without a second request per selection.
    """
    return {
        "materials": materials.names(),
        "default": materials.DEFAULT,
        "groups": materials.catalog(),
        "info": {n: materials.info(n) for n in materials.names()},
    }


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    material: str = Form("Aluminum 6061-T6"),
    mode: str = Form("structural"),
    load_case: str = Form("cantilever"),
    orientation: str = Form("horizontal"),
    load: float = Form(500.0),
    pocketing: bool = Form(False),
    rib_mm: float = Form(3.0),
    density: str = Form("normal"),
    load_context: str = Form(""),
    thickness_mm_in: float = Form(0.0),
    # How finely the part is cut into triangles for the solve. Unrelated to
    # `density`, which is how much material the POCKETING takes off -- the two
    # both wanted the word "density" and neither would give it up.
    mesh_density: str = Form("standard"),
    # Features the user clicked: a JSON list of
    #   {"role":"fixed"|"load", "x":px, "y":px, "r":px,
    #    "fx":N, "fy":N, "torque":N*m, "label":"..."}
    # Sent as a string because this endpoint is multipart/form-data, which has
    # no nested types -- the alternative was a parallel JSON endpoint, and one
    # upload path that everything uses is worth a json.loads.
    picks: str = Form(""),
    # ADDED 2026-11-28: for a STEP file the supports and loads are placed on
    # the 3D solid, so they arrive in millimetres in model space (the same
    # format /api/analyze3d takes) and are mapped onto the plate here.
    picks3d: str = Form(""),
):
    data = await limits.read_capped(file)
    name = (file.filename or "").lower()
    px_per_mm = None
    polygons = None               # exact outline, set for STEP files below
    _geo = None                   # notes about that outline, for the payload
    _t_start = __import__("time").time()
    thickness_mm = thickness_mm_in if thickness_mm_in > 0 else 6.35
    # Where the number the solver actually used came from. Returned on every
    # payload, including the boring case, because "6.35" on screen means two
    # very different things depending on whether the file said so.
    thickness_source = ("as entered" if thickness_mm_in > 0
                        else "default — 1/4 in, nothing said otherwise")

    # A typed loading description overrides the dropdowns for anything it
    # actually states. Only the deterministic pass runs here — the LLM pass is
    # the UI's job (via /api/parse_load) so a slow model can never stall a
    # solve, and a hallucinated number can never sneak in behind your back.
    ctx = {}
    if (load_context or "").strip():
        try:
            rx, why = loadctx.parse_regex(load_context)
            ctx = {"text": load_context.strip()[:1000], "applied": rx,
                   "detail": why}
            load_case = rx.get("load_case", load_case)
            orientation = rx.get("orientation", orientation)
            load = float(rx.get("load", load))
            mode = rx.get("mode", mode)
            material = rx.get("material", material)
            thickness_mm = float(rx.get("thickness_mm", thickness_mm))
            if rx.get("thickness_mm") is not None:
                thickness_source = "read from your loading description"
        except Exception as e:
            ctx = {"text": load_context.strip()[:1000], "error": str(e)}

    # STEP files -- CHANGED 2026-11-28.
    #
    # Old: tessellate the solid into ~150k display triangles, rasterise a
    # silhouette at 16 px/mm, trace contours back out of the picture. Circles
    # arrived as traced polygons (the app's curved-case error), and on a
    # 28-hole plate the tessellation alone was 14.2 s of a 19.4 s analysis.
    #
    # New: app/step_exact.py cuts the solid at mid-thickness with
    # OpenCASCADE and returns the CAD's own curves, sampled to a 5 micron
    # chord tolerance -- about 0.3 s. No tessellation and no raster: the
    # outline comes from the file itself. The stress map the user sees for a
    # STEP file is the 3D solid solve (/api/analyze3d); this endpoint now
    # only runs for STEP when pocketing is on, because a pocket plan is a
    # plate operation that needs a flat outline.
    if name.endswith(".step") or name.endswith(".stp"):
        from starlette.concurrency import run_in_threadpool
        from . import step_exact
        try:
            info = await run_in_threadpool(step_exact.read_plate, data)
        except Exception as e:
            raise HTTPException(400,
                f"Could not read this STEP as a flat plate: {e}. Pocketing "
                f"needs a plate (two large parallel faces). The 3D stress map "
                f"still works -- uncheck 'Pocketing (2D plates)'.")
        if not info.get("is_plate"):
            raise HTTPException(400,
                f"This STEP is {info['thickness_mm']:.2f} mm thick, too thick "
                f"for its size to be treated as a plate, so there is no pocket "
                f"plan to make. The 3D stress map still works -- uncheck "
                f"'Pocketing (2D plates)'.")
        _typed_t = thickness_mm
        exterior, holes, size, px_per_mm, frame = step_exact.to_pixels(
            info, target_ppm=5.0)
        polygons = (exterior, holes, size)
        thickness_mm = round(float(info["thickness_mm"]), 4)
        thickness_source = "measured from the STEP solid (exact)"
        if ctx.get("applied", {}).pop("thickness_mm", None) is not None:
            ctx.setdefault("detail", []).append(
                f"thickness {thickness_mm:g} mm measured from the STEP solid "
                f"(overrides the {_typed_t:g} mm you wrote)")
        geo = {"source": "exact mid-thickness cut of the STEP solid",
               "curve_types": info.get("curve_types", {}),
               "chord_tol_mm": info.get("chord_tol_mm")}
        a_mid = float(info.get("area_mid") or 0.0)
        worst = max((abs(v - a_mid) / a_mid for v in
                     info.get("area_levels", {}).values()), default=0.0) \
            if a_mid > 0 else 0.0
        if worst > step_exact.PRISM_TOL:
            geo["warning"] = (
                f"the cross-section changes through the thickness (up to "
                f"{100 * worst:.0f}% in area -- chamfers, counterbores or "
                f"blind pockets), so this 2D pocket plan uses the mid-"
                f"thickness outline and is approximate; trust the 3D map")
        if int(info.get("n_bodies_in_cut", 1)) > 1:
            geo["warning_bodies"] = (
                "the mid-thickness cut found more than one separate piece; "
                "only the largest is used")
        p3 = _parse_picks(picks3d, dims=3)
        if p3:
            mapped, pnotes = step_exact.map_picks(p3, frame, exterior, holes)
            picks = __import__("json").dumps(mapped)
            if pnotes:
                geo["pick_notes"] = pnotes
        _geo = geo
    try:
        res = analysis.run(
            data, material=material, mode=mode, load_case=load_case,
            orientation=orientation, load=load, do_pocketing=pocketing,
            rib_mm=rib_mm, density=density, mesh_density=mesh_density,
            px_per_mm=px_per_mm, thickness_mm=thickness_mm,
            picks=_parse_picks(picks), polygons=polygons,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(400, f"analysis failed: {e}")

    if ctx:
        res["load_context"] = ctx
    res["orientation"] = orientation
    res["thickness_source"] = thickness_source
    # Top level, not buried in load_context: a run that fell down the
    # tessellation ladder is a DEGRADED run, and on a small part the coarse
    # silhouette can take removal to near zero. Silently returning that reads
    # as "this part cannot be pocketed" when the truth is "the mesh this plan
    # was drawn from is too coarse to trust". The UI shows it in amber.
    if name.endswith(".step") or name.endswith(".stp"):
        # The tessellation ladder is gone (see above), so there is never a
        # degraded-tessellation note any more; the key stays for the UI.
        res["tessellation_note"] = None
        res["geometry"] = _geo
    res["elapsed_s"] = round(__import__("time").time() - _t_start, 2)
    layers = res.pop("_pocket_layers", None)
    try:
        res["saved"] = save_outputs(res, res["image_size"],
                                    base_name=file.filename or "part",
                                    pocket_layers=layers)
        # embed the pocketing PNG so the frontend can display it inline
        if res["saved"].get("pocket_png"):
            import base64
            with open(res["saved"]["pocket_png"], "rb") as fh:
                res["pocket_png_data"] = "data:image/png;base64," + \
                    base64.b64encode(fh.read()).decode()
    except Exception as e:
        res["saved"] = {"error": str(e)}
    return JSONResponse(res)


@app.post("/api/analyze3d")
async def analyze3d(
    file: UploadFile = File(...),
    material: str = Form("Aluminum 6061-T6"),
    mode: str = Form("structural"),
    load_case: str = Form("cantilever"),
    orientation: str = Form("horizontal"),
    load: float = Form(500.0),
    load_context: str = Form(""),
    thickness_mm_in: float = Form(0.0),
    # Points ray-picked off the 3D view, in MILLIMETRES -- the units the STEP
    # solid is meshed in, so no scale has to be agreed anywhere else:
    #   {"role":"fixed"|"load", "x":mm, "y":mm, "z":mm, "r":mm, "fx":N, ...}
    picks: str = Form(""),
):
    """Solid stress map — a real tetrahedral FEA of the part as a 3D body.

    This is what runs when 'Pocketing (2D plates)' is unchecked. A STEP file is
    meshed as the actual solid; anything else is the silhouette extruded through
    the stated thickness. Pocketing deliberately has no counterpart here: a
    pocket pattern is a decision about a plate, and there is no defensible way
    to project one onto an arbitrary 3D body.
    """
    data = await limits.read_capped(file)
    _t3d = __import__("time").time()          # ADDED 2026-11-28: timing line
    thickness_mm = thickness_mm_in if thickness_mm_in > 0 else 6.35

    ctx = {}
    if (load_context or "").strip():
        try:
            rx, why = loadctx.parse_regex(load_context)
            ctx = {"text": load_context.strip()[:1000], "applied": rx,
                   "detail": why}
            load_case = rx.get("load_case", load_case)
            orientation = rx.get("orientation", orientation)
            load = float(rx.get("load", load))
            mode = rx.get("mode", mode)
            material = rx.get("material", material)
            thickness_mm = float(rx.get("thickness_mm", thickness_mm))
        except Exception as e:
            ctx = {"text": load_context.strip()[:1000], "error": str(e)}

    # A volume solve is tens of seconds of pure CPU. Off the event loop, or it
    # blocks every other request on the server for its whole duration.
    from starlette.concurrency import run_in_threadpool
    from . import analysis3d
    try:
        res = await run_in_threadpool(
            analysis3d.run, data,
            filename=file.filename or "part", material=material, mode=mode,
            load_case=load_case, orientation=orientation, load=load,
            thickness_mm=thickness_mm, picks=_parse_picks(picks, dims=3))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(400, f"3D analysis failed: {e}")

    if ctx:
        res["load_context"] = ctx
    res["orientation"] = orientation
    res["elapsed_s"] = round(__import__("time").time() - _t3d, 2)  # ADDED
    return JSONResponse(res)


@app.post("/api/premesh")
async def premesh(file: UploadFile = File(...)):
    """ADDED 2026-11-28: build and cache the solid's volume mesh in advance.

    The page calls this as soon as a STEP file is loaded, while the user is
    still placing supports and loads, so that pressing Analyze only has the
    solve left to do. It is a separate request rather than a background
    thread because Cloud Run only guarantees CPU to an instance while a
    request is in flight. The cache is keyed on the file's hash and the
    element budget, so the real analysis picks the mesh up without asking.
    """
    data = await limits.read_capped(file)
    name = (file.filename or "").lower()
    if not (name.endswith(".step") or name.endswith(".stp")):
        return JSONResponse({"ok": False, "reason": "not a STEP file"})
    from starlette.concurrency import run_in_threadpool
    from . import analysis3d
    import time as _time
    t0 = _time.time()
    try:
        n = await run_in_threadpool(analysis3d.premesh, data)
    except Exception as e:
        return JSONResponse({"ok": False, "reason": str(e)[:300]})
    return JSONResponse({"ok": True, "tets": n,
                         "seconds": round(_time.time() - t0, 2)})


@app.post("/api/tessellate")
async def tessellate(file: UploadFile = File(...), size_factor: float = Form(1.0)):
    """STEP file → real 3D solid mesh (gmsh/OpenCASCADE) for the 3D viewer."""
    name = (file.filename or "").lower()
    if not (name.endswith(".step") or name.endswith(".stp")):
        raise HTTPException(400, "tessellation needs a STEP (.step/.stp) file")
    data = await limits.read_capped(file)
    try:
        from .step3d import tessellate as tess
        from starlette.concurrency import run_in_threadpool
        result = await run_in_threadpool(tess, data, size_factor)
    except Exception as e:
        raise HTTPException(500, f"STEP tessellation failed: {e}")
    # plate vs 3D from bbox thinness ratio
    spans = sorted(result["bbox"]["spans"])
    ratio = spans[0] / (spans[2] or 1)
    result["is_plate"] = ratio < 0.18
    result["thickness_ratio"] = ratio
    # Measure the stock here, on file load, so the Thickness box is right
    # BEFORE the solve rather than after it. The whole tessellation is already
    # in hand at this point, so this costs one SVD and nothing else.
    try:
        from .step3d import measure_thickness
        result["thickness_mm"] = measure_thickness(result)
    except Exception:
        result["thickness_mm"] = None
    return JSONResponse(result)


class LoadCtxReq(BaseModel):
    text: str
    use_llm: bool = True
    model: str | None = None


@app.post("/api/parse_load")
def parse_load(req: LoadCtxReq):
    """Plain-English loading description → solver settings + a readback.

    Always 200. The deterministic pass needs no key and no network, so this
    still works with the assistant unconfigured; `source` tells you which
    layers actually ran."""
    try:
        return loadctx.parse(req.text, model=req.model,
                             use_llm=req.use_llm and
                             bool(os.environ.get("GROQ_API_KEY")))
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"ok": False, "settings": dict(loadctx.DEFAULTS),
                "from_text": [], "assumed": list(loadctx.DEFAULTS),
                "understood": "", "detail": [], "source": "error",
                "error": str(e)}


class ChatReq(BaseModel):
    question: str
    model: str | None = None


def _no_key_answer():
    """Said the same way on both chat endpoints, so a misconfigured install
    cannot get a helpful message on one and a blank panel on the other."""
    return {
        "answer": (
            "The assistant isn't configured yet. Create a file named `.env` "
            "next to START_APP.bat containing:\n\n"
            "GROQ_API_KEY=gsk_your_key_here\n"
            "TAVILY_API_KEY=tvly_your_key_here\n\n"
            "A Groq key is free at console.groq.com/keys (required). Tavily "
            "(tavily.com) is optional and adds live web sources. "
            "Restart the server after saving the file."
        ),
        "sources": [],
        "error": "GROQ_API_KEY not set",
    }


@app.post("/api/chat")
def chat(req: ChatReq):
    # Always answer with 200 + a readable message. A 502 here produced a body
    # with no "answer" field, which the UI rendered as the useless "(no answer)".
    if not os.environ.get("GROQ_API_KEY"):
        return _no_key_answer()
    try:
        return chatmod.ask(req.question, model=req.model)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"answer": f"Assistant error: {e}", "sources": [], "error": str(e)}


@app.post("/api/chat/stream")
def chat_stream(req: ChatReq):
    """The same answer as /api/chat, sent as it is produced.

    Newline-delimited JSON, one event per line, rather than server-sent events:
    the client is fetch() in our own page, not an EventSource, and NDJSON is one
    split on "\\n" instead of a frame parser. The last line is always either a
    "done" event carrying the identical payload /api/chat returns, or an "error"
    event -- so a client can ignore everything else and be exactly where it was
    before this endpoint existed.

    Defined as a normal `def`, not `async def`, on purpose: everything below it
    makes blocking HTTP calls, and FastAPI runs a sync generator in a worker
    thread. As `async def` those calls would block the event loop and stall the
    stress solve running in the next tab.
    """
    import json

    def events():
        if not os.environ.get("GROQ_API_KEY"):
            yield json.dumps({"type": "done", "result": _no_key_answer()}) + "\n"
            return
        try:
            for ev in chatmod.ask_stream(req.question, model=req.model):
                yield json.dumps(ev) + "\n"
        except Exception as e:
            import traceback
            traceback.print_exc()
            # An error is delivered as a normal event, not as an HTTP status:
            # by the time it happens the response is already 200 and part of
            # the answer may be on screen. The client shows it in place.
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        # Without this a reverse proxy will happily buffer the whole stream and
        # deliver it in one piece at the end, which is the exact behaviour this
        # endpoint exists to stop. Harmless when nothing is proxying.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/kb")
def kb_status():
    """What is in the local knowledge base, if anything.

    The UI asks once on load so it can say "12 documents indexed" rather than
    leaving the reader to guess whether the corpus they built is being consulted
    at all. An empty or missing knowledge base is a normal state and not an
    error -- the assistant works without one -- so this never fails, it only
    reports `ready: false` alongside the command that fixes it.
    """
    try:
        from . import kb as kbmod
        st = kbmod.stats()
    except Exception as e:
        return {"ready": False, "docs": 0, "chunks": 0, "by_source": {},
                "note": f"could not read the knowledge base: {e}"}
    docs = int(st.get("docs") or 0)
    return {
        "ready": docs > 0,
        "docs": docs,
        "chunks": int(st.get("chunks") or 0),
        "by_source": st.get("by_source") or {},
        "note": ("" if docs else
                 "No local documents yet. Run  python tools/kb_ingest.py seed  "
                 "to index a starter set, or  kb_ingest.py file <path>  to add "
                 "your own notes."),
    }


# ---------------------------------------------------------------------------
# Onshape, per visitor
#
# Every route here is about one thing: nobody's Onshape documents are read with
# anybody else's credentials. The cookie is an opaque random string that means
# nothing outside this process -- it is a key into a dict of tokens, not a token
# -- so an intercepted cookie is useless once the server restarts, and it is
# never readable from JavaScript.
# ---------------------------------------------------------------------------

def _set_session(response, sid):
    response.set_cookie(
        onshape_oauth.COOKIE, sid,
        max_age=onshape_oauth.SESSION_TTL,
        httponly=True,
        # Lax, not Strict: the browser arrives back here as a top-level
        # navigation from oauth.onshape.com, and Strict would withhold the
        # cookie on exactly that request -- the one that has to have it.
        samesite="lax",
        secure=onshape_oauth.secure_cookie(),
        path="/",
    )
    return response


@app.get("/api/onshape/status")
def onshape_status(request: Request):
    return onshape_oauth.status(request.cookies.get(onshape_oauth.COOKIE))


@app.get("/api/onshape/connect")
def onshape_connect(request: Request):
    try:
        url, sid = onshape_oauth.begin(request.cookies.get(onshape_oauth.COOKIE))
    except onshape_oauth.OAuthError as e:
        raise HTTPException(503, str(e))
    # 307 rather than the default 302 so the cookie and the redirect are one
    # response and there is no window in which the browser has been sent to
    # Onshape without knowing which session the reply belongs to.
    return _set_session(RedirectResponse(url, status_code=307), sid)


@app.get("/api/onshape/callback")
def onshape_callback(request: Request):
    """Where Onshape sends the browser back. Registered as a Redirect URL."""
    q = request.query_params
    if q.get("error"):
        return _oauth_page(
            "Onshape did not grant access",
            q.get("error_description") or q.get("error"))
    try:
        onshape_oauth.complete(request.cookies.get(onshape_oauth.COOKIE),
                               q.get("code"), q.get("state"))
    except onshape_oauth.OAuthError as e:
        return _oauth_page("Could not finish connecting to Onshape", str(e))
    return RedirectResponse("/?onshape=connected", status_code=303)


def _oauth_page(title, detail):
    """A readable failure.

    A raw JSON error at the end of a redirect chain is the worst place to put
    one -- the visitor did not type this URL and has no way back except the
    browser button. This is a page, in the app's colours, with a link.
    """
    import html
    return HTMLResponse(
        "<!doctype html><meta charset=utf-8>"
        "<title>CADAI — Onshape</title>"
        "<body style='background:#0a0a0a;color:#e6e6e6;font:14px/1.6 system-ui,"
        "sans-serif;margin:0;display:grid;place-items:center;height:100vh'>"
        "<div style='max-width:34rem;padding:1.5rem'>"
        "<h1 style='font-size:1.1rem;color:#fafafa;margin:0 0 .6rem;"
        "letter-spacing:.02em'>%s</h1>"
        "<p style='color:#a3a3a3;margin:0 0 1.2rem'>%s</p>"
        "<a href='/' style='color:#fafafa'>Back to CADAI</a>"
        "</div></body>" % (html.escape(title), html.escape(detail)),
        status_code=400)


@app.post("/api/onshape/disconnect")
def onshape_disconnect(request: Request):
    onshape_oauth.disconnect(request.cookies.get(onshape_oauth.COOKIE))
    r = JSONResponse({"connected": False})
    r.delete_cookie(onshape_oauth.COOKIE, path="/")
    return r


class OnshapeDocReq(BaseModel):
    url: str


@app.post("/api/onshape/massprops")
def onshape_massprops(req: OnshapeDocReq, request: Request):
    """Mass, volume and centroid for the part in a pasted Onshape link.

    This exists as much to prove the chain as to be useful: if it returns real
    numbers then the application, the redirect, the token exchange and the
    read-documents permission are all correct, and anything else read-only can
    be built on top with confidence.
    """
    ids = onshape_api.parse_document_url(req.url)
    if not ids or not ids["did"]:
        raise HTTPException(400, "That does not look like an Onshape document "
                                 "link. Copy the URL from the address bar with "
                                 "the Part Studio tab open.")
    if not ids["wid"] or not ids["eid"]:
        raise HTTPException(400, "That link is missing the workspace or the "
                                 "tab. Open the Part Studio itself, then copy "
                                 "the address bar.")

    token = onshape_oauth.token_for(request.cookies.get(onshape_oauth.COOKIE))
    # The personal key pair is a development convenience and never a fallback in
    # public. Left unguarded, a visitor who simply declines to connect would be
    # served from the owner's credentials -- reading the owner's documents under
    # the owner's name -- which is the precise failure OAuth was added to
    # remove. Enforced here rather than left as a warning in the deployment
    # guide, because a warning only protects the person who reads it.
    key_ok = bool(os.environ.get("ONSHAPE_ACCESS_KEY")) and not limits.PUBLIC
    if not token and not key_ok:
        if os.environ.get("ONSHAPE_ACCESS_KEY") and limits.PUBLIC:
            raise HTTPException(401, "Connect your own Onshape account to read "
                                     "a document. This server will not read "
                                     "Onshape with its owner's credentials.")
        raise HTTPException(401, "Connect your Onshape account first.")
    try:
        data = onshape_api.get_mass_properties(
            ids["did"], ids["wid"], ids["eid"], wvm=ids["wvm"], token=token)
    except Exception as e:
        code = getattr(getattr(e, "response", None), "status_code", 0)
        if code in (401, 403):
            raise HTTPException(403, "Onshape refused that document. Either the "
                                     "connection expired or the account you "
                                     "authorised cannot open it.")
        if code == 404:
            raise HTTPException(404, "Onshape has no such document, workspace "
                                     "or tab.")
        raise HTTPException(502, "Onshape request failed: %s" % e)
    return {"ids": ids, "massProperties": data,
            "via": "oauth" if token else "api-key"}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
