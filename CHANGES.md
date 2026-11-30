# CADAI — textbook examples, answers tab, region by lines (2026-11-29)

Every change is commented in the code, marked `ADDED 2026-11-29` or
`CHANGED 2026-11-29`.

## What changed for the user

- **Four textbook parts in the sample list** ("Textbook: …"): plate with a
  hole, cantilever, curved beam (half ring), thick pipe. Choosing one loads
  the STEP part with its supports and loads already placed and the Total load
  box set, so Analyze is the only click left. Under the result, a table
  compares CADAI with the textbook answer.
- **New 📚 Textbook answers tab**: each case's formula, the hand calculation
  worked through, CADAI's answer for the same part, and the % difference.
  Numbers come from a saved results file, so the tab opens instantly; ↻
  Re-run solves a case live.
- **Region by drawing lines**: Region → click a flat face → click points
  across it → double-click (or Enter) ends the line, which extends straight
  to the face edges (shown dashed) → click inside the piece you want (it is
  tinted) → Enter places it. Press **L** to draw another line (two lines make
  a strip), **Backspace** removes the last line, **Esc** cancels. Clicking
  back on a line's first point before finishing any line still makes a
  closed outline, as before.
- **Parts with no support**: if you place loads that balance (pressure in a
  bore, equal and opposite forces) and no support, the part is held by three
  pins that only stop it floating. A note under the result says so.

## Accuracy (`python tools/validate3d.py`)

| Case | Reading | Textbook | CADAI | Diff |
|---|---|---|---|---|
| Plate with a hole | edge of the hole | 9.89 MPa | 9.71 | −1.86% |
| Cantilever | x = 60 / 100 / 140 mm | 21.0 / 15.0 / 9.0 | 21.01 / 15.01 / 9.01 | +0.05 / +0.08 / +0.13% |
| Curved beam | inner / outer edge | 86.49 / 65.99 | 85.62 / 66.32 | −1.01 / +0.49% |
| Thick pipe | bore / outside (von Mises) | 93.33 / 26.67 | 92.82 / 26.54 | −0.55 / −0.46% |

Mean 0.58%, worst 1.86%. The thick pipe matching Lamé on both walls is the
proof the automatic pins carry no load.

## Bugs found and fixed along the way (`app/fem3d.py`)

- A face under **pressure** was left out of the reported peak, as if it were
  a point-load singularity. A pipe's bore is where its stress is highest, so
  the bore read 18% low (76.4 vs 93.3 MPa). Pressure faces now count.
- A **region** could be rejected entirely when its middle sat over a hole:
  the solver judged which way the face points from the facet nearest the
  middle, which could be on the hole's wall. It now picks that facet from
  inside the region and facing along the face.

## Files

New
- `app/textbook.py` — the four cases (geometry, presets, formulas, hand
  working, where each answer is read). Used by the app, the STEP writer and
  the validation, so they can't disagree.
- `tools/make_textbook_parts.py` — writes the four STEP files.
- `data/samples/textbook_*.step` (4) and `data/samples/textbook_results.json`.

Changed
- `streamlit_app.py` — samples with presets, Total load box keyed so a sample
  can set it, textbook check under results, support note, new tab, About text.
- `components/viewer3d.js` — line-drawing region tool, preview tint,
  double-click, keys; sends `polys`.
- `app/fem3d.py` — `polys` (inside every polygon), automatic pins for balanced
  loads, the two fixes above, `support_note` in the result.
- `tools/validate3d.py` — all four cases, writes the results file.

## Tested

- Region tool against the solver on a real mesh: one line (326/326 facets),
  two lines → strip (973/973), old closed outline (63/63), a bent line.
- Streamlit app run headless (AppTest): all four tabs load; choosing the
  thick pipe or cantilever sample places its loads, sets the load box, and
  Analyze reproduces the table above; Re-run works.
- The viewer's mouse interaction itself can't be clicked through headlessly
  — try the line tool once in the browser after deploying.
