# Live CTG Monitor (dashboard)

Replays recorded CTU-UHB labours through the locked URM (P6 → TAM + parity), as in the Final Review
(slide 30) and report §4.9. It is a rebuild: the original files were lost, so the layout follows the
slide screenshot and the numbers come from the repo's frozen artifacts.

- `index.html`: the page (no dependencies, no build step).
- `build_data.py`: runs the model and writes `data/<id>.json` + `data/index.json` (gitignored, ~21 MB for all 547 records).
- `ctg_dashboard_demo.html`: one self-contained file with 14 selected records (open directly from disk).

```bash
python dashboard/build_data.py                 # all 547 records -> dashboard/data/
cd dashboard && python -m http.server 8000     # then open http://localhost:8000/?record=1002
python dashboard/build_data.py --inline dashboard/ctg_dashboard_demo.html --ids 1002 1419   # single file
```

What it shows: FHR/UC on CTG-paper axes with the normal band and latest 20-min window, TAM attention per
window, running URM index with the 0.2101 threshold and the 5-state research label, risk status, key drivers
(clinical-descriptor z-scores; "worse" only on deceleration counts, per report §5.6), events, and horizon-wise
scores (delivery, 10/20/30 min before) with the outcome revealed only at delivery. Replay is causal: only windows
that have ended by the clock time are shown.

Caveats: CTU-UHB scores here are in-sample (final-fit artifacts); the single-record values differ slightly from the
slide (e.g. record 1002 ends at 0.349, slide 0.359) because the slide used a different artifact set. A real monitor
would need a streaming adapter that appends samples and passes complete windows to the scorer
(`src/multisensor/streaming.py` and `acquisition.py` are the starting point).
