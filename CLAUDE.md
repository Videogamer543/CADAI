# CADAI — notes for Claude Code

Structural analysis (FEA) + automated pocketing web tool, plus CADAIGPT, a
retrieval chatbot (BM25 knowledge base, with citations). The FEA is classical
numerics, not AI. The repo is the source of truth; verify anything below
before relying on it.

## Layout

- `app/` — Python engine used by every front end
  - `fem.py` — 2D plane-stress plate path (P2 triangles, Triangle mesher)
  - `fem3d.py` — 3D solid path (10-node tets, gmsh/OCC from STEP; PARDISO →
    CG+AMG (pyamg) → SuperLU)
  - `analysis.py`, `analysis3d.py` — called directly by the Streamlit app
  - `step_exact.py` — exact mid-thickness OCC cut of a STEP (pocketing)
  - `textbook.py` — the four textbook cases, one definition each
  - `crosscheck.py` — "Compare with CalculiX" button: gives the solved system
    (`system=` dict from `analysis3d.run`) to CalculiX (`ccx`) and compares.
    STEP only. Checks the solver, not the mesh or the picks. Never use it to
    adjust a CADAI result. Limits: `CADAI_CCX_TIMEOUT_S`, `CADAI_CCX_MEMORY_MB`
- `streamlit_app.py` + `components/viewer3d.js/.css` — THE front end going
  forward. Tabs: Stress analysis, Textbook answers, CADAIGPT, How it works.
  The FEA tab is filled LAST because it calls `st.stop()`.
  The CalculiX map is the same viewer with `viewOnly` and its own `fid`
  (`ccx:…`); it must never send picks. Both maps use CADAI's colour scale.
- `app/main.py` + `static/index.html` — older FastAPI site (still runs locally).
- `src/`, `supabase/`, `vite.config.ts` — abandoned Lovable front end
  (removal list in DEPLOY_STREAMLIT.md). Don't build on it.
- `tools/validate.py` (2D) and `tools/validate3d.py` (3D, writes
  `data/samples/textbook_results.json`) — accuracy checks against
  closed-form answers.
- `tools/crosscheck_ccx.py` — CADAI vs CalculiX vs textbook on the same four
  parts; `--break-setup` proves a wrong transfer is caught.

## Hard requirements

- A STEP file is ALWAYS analysed as the real 3D solid from the file — no
  silhouette step. Images use the silhouette path (they have to).
- Stress map should appear ~5–10 s after clicking Analyze. Measure timing,
  don't reason about it.
- Keep the rotatable shaded 3D STEP viewer and Point / Face / Region picking
  for supports and loads.
- `post_pick()` in `app/textbook.py` mirrors `postPick()` in
  `components/viewer3d.js` — change both together.
- The colour scale is display-only; never change solver norms
  (pocketing uses them).
- **The FEA must not learn.** If a wrong prediction would produce a wrong
  stress number, it must not be learned. Speed/ugliness heuristics may be.
- Linear static only. Don't claim contact, plasticity, modal or thermal.

## Before calling a change done

- Run `python tools/validate3d.py` after touching `fem3d.py`, meshing or
  stress recovery. Last baseline (2026-11-29): mean 0.58%, worst 1.86%.
  Report which path and which cases — never an unqualified "±1%".
  The mesh (and so the last digit) can differ between environments: a Linux
  container on 2026-12-19 got mean 0.59%, worst 1.86% with the same code.
  The results file records OS, Python and package versions under
  `environment`; compare like with like, and don't commit results from an
  environment other than the one the baseline came from.
  Since 2026-12-21 validate3d runs every case twice: first mesh only, and
  with the mesh check (hot-spot refinement in `analysis3d.run`, `refine=`).
  Linux container, 2026-12-21: first mesh mean 0.58%, worst 1.86% (plate);
  with the check mean 0.37%, worst 1.33% (curved beam inner edge). The
  committed results file predates this and needs regenerating in the
  baseline environment.
- The mesh check runs by itself only when its time estimate fits
  `CADAI_REFINE_BUDGET_S` (10 s); otherwise Results offers a "Check the mesh"
  button. Measured on one core (like the old Cloud Run site): plate first answer ~6 s and
  check offered (~7.5 s more); the other three refine within 4–7 s total.
- Run `python tools/crosscheck_ccx.py` (and `--break-setup`) after touching
  `crosscheck.py` or how `fem3d.py` builds supports or loads. Linux container,
  2026-12-31, CalculiX 2.21: peak von Mises within 0.22% with
  the mesh check (plate on its first mesh: 1.15%), displacement and
  in-element stress identical to 4 decimals of a percent.
- Run `python tools/validate.py` after touching `fem.py`.
- Streamlit: test headless with `streamlit.testing.v1.AppTest` where possible;
  viewer mouse interaction needs a real browser.
- Keep `pyamg` in requirements.txt (it was dropped once by accident).

## Running and deploying

- Streamlit Community Cloud needs Python 3.12 (`triangle` has no 3.14 wheel).
- Streamlit Community Cloud is the ONLY live site. Push to `main` → it
  redeploys itself. There is no build log or status on GitHub: check the site.
- The Google Cloud project was deleted (found 2027-01-02), so the Cloud Run
  service and its Cloud Build trigger are gone and the old `run.app` address
  returns 404. The Dockerfile and DEPLOY_CLOUDRUN.md are kept in case it is
  wanted again. A Cloud Build check left "queued" on GitHub is from that.
- The Dockerfile pins Debian 12 (`bookworm`): Debian 13 has no `calculix-ccx`
  package. Never add `calculix-ccx` to `packages.txt`: Streamlit Cloud's Debian
  version is not ours to choose, and a missing package fails the install.
  There, `app/ccx_fetch.py` downloads a pinned, checksummed conda-forge build on
  the first click instead. Test it with `ccx` absent from PATH.
- Dockerfile copies folders one by one — a new top-level folder must be added.
- Ask before pushing to `main` (it deploys live).

## Secrets

Never print, read or commit `.env`, `.streamlit/secrets.toml` or
`~/envvars.yaml`. Placeholders only in committed example files. Onshape must
use read-documents scope and OAuth for any public deployment.

## About the author

The project owner writes the spec and does the testing, validation and
operation; the code is AI-written. Describe the project accurately in that
respect. If a proposed approach works against the goal, say so.
