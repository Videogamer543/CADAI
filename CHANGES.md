# 3D viewer for the Streamlit app (2026-11-29)

STEP files are shown as a real 3D model again (the old site's renderer), with the
old site's picking and results, plus a von Mises panel.

## Files
- `components/viewer3d.js`, `components/viewer3d.css` — NEW. A Streamlit custom
  component (st.components.v2) ported from the 3D tab of `static/index.html`:
  - Shaded solid, drag to rotate, right-drag / Shift-drag to pan, scroll to zoom.
    All in the browser — orbiting never reruns the app.
  - Supported / Bears load × Point / Face / Region. Face selects the whole face
    under the cursor (flat → plane pick, curved/bore → patch pick). Region: click
    round an area on a flat face, close on the first point or Enter, Esc cancels.
  - Markers: click to select, drag to move, Backspace/Delete to delete, click a
    selected load to turn it (into the face, ±X, ±Y, ±Z). Load type Force (share
    of the Total load box) or Pressure (MPa). Chip list with ✕ and Clear all.
  - Results painted on the same model with the colour ramp, hot-spot callouts
    (hover for numbers), "Show part" toggle.
  - **σ Von Mises** panel: peak / allowable / safety factor, area-weighted
    histogram of surface stress, percentiles (50/90/95/99), mean, % of surface
    above the allowable and above half of it, clickable hot-spot list.
  - Click the part (placing = Off) to read σvm at that spot, % of peak and local
    safety factor.
- `streamlit_app.py` — STEP picking uses the component (the dot-cloud picker and
  the Plotly 3D result are gone for STEP; images are unchanged). Adds a
  "Surface von Mises (CSV)" download. Reruns once after Analyze so the viewer
  shows the stress map.
- `app/fem3d.py` — additive only:
  - payload gains `vvm` (von Mises in Pa per surface vertex) and `vexcl`
    (vertex is in a clamp/load collar, excluded from the peak).
  - a load pick may carry `dir_in` (unit vector). It gets the same share of the
    total as a bare pick; only the direction changes. Before this, "into the
    face" was drawn into the face but solved along the load-case axis.
- `Dockerfile` — copies `components/` (Cloud Run would otherwise miss it).

## Checked
- Same face selected as before: end-face support + end-face load through the
  old bbox-face picks and the viewer's face picks, with no direction, with
  `dir_in`, and with an explicit fx/fy/fz — all four 31.949 MPa / 0.33081 mm.
- Headless Chrome on the sample STEP: face (300 mm² end face, 9801 mm² top),
  curved face (301 mm² bore), region, point, pressure, turn, drag, delete,
  analyze, von Mises panel, probe. Image path still analyses (AppTest).
