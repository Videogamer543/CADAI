# Colour scale locked to the allowable (2026-12-19)

Reviewer feedback (Neal Adler): the stress map looked the same at every load --
even 1 N painted the part red -- because the colours were scaled to each
result's own stress field (like an IR camera auto-scaling its red).

Changed: `streamlit_app.py` only.

- New "Colour scale" choice under Results, default **Locked to allowable**:
  green = 0 MPa, red = the material's allowable (yield with the usual
  knock-downs), the same for every run. Stress at or above the allowable is
  red; the legend's top tick shows the allowable with a "+".
- **Auto (this result)** keeps the old behaviour, for seeing where the stress
  goes on a lightly loaded part.
- Applies to the 3D STEP viewer (map, histogram colours, probe swatch), the
  extruded-image 3D plot and the 2D image map.
- Display only. The solver's `vnorm` / `von_mises_norm` are unchanged because
  the pocketing engine ranks material by them; numbers, peak and safety factor
  are unchanged.
- Locked mode includes Kt (fatigue / manufacturing modes), the same way the
  safety factor does.

Checked: plate with a hole, STEP, tension, 6061-T6 (allowable 276 MPa):
500 N peak 29.9 MPa → top of map at 17% of the scale, no red; 20 kN → 66% of
vertices red. Image path at 1 N: max 0.07% of the scale. Streamlit AppTest:
sample + Analyze + switching the scale, no exceptions.
