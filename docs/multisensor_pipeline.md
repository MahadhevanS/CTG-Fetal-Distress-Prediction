# Multi-sensor fetal monitoring pipeline (initial version)

Branch: `claude/multisensor-fhr-pipeline`. Code: `src/multisensor/`. Tests: `tests/multisensor/`.
Demo: `python scripts/run_multisensor_demo.py`.

This is a separate track from the locked Phase 12.1 model. Nothing here changes
`src/preprocessing`, `src/models` or `src/figo_state`; the frozen FIGO rule
engine is reused unchanged.

## Flow

```
sensors ─► 1 maternal-reference ─► 2 channel selection ─► 3 FIGO features ─► 4 uncertainty-gated
 (piezo,     separation             by quality score        + model prediction    alert + explanation
 electrode,  (separation.py)        (quality.py)            (figo_report.py,      (uncertainty.py)
 maternal                                                   pipeline.py)
 ECG/PPG)
```

| # | Feature | Module | What it does |
|---|---------|--------|--------------|
| 1 | Maternal reference channel | `separation.py` | Detects maternal beats from the ECG/PPG, estimates the reference→channel delay, subtracts a per-beat-scaled maternal template from each abdominal channel, detects fetal beats in the residual. **Check**: flags any fetal beat landing on a maternal beat, and any stretch where FHR ≈ maternal HR (±5 bpm). Flagged samples are blanked downstream, never passed as a normal FHR. |
| 2 | Quality-driven channel selection | `quality.py` | Per channel, per 20 s window: coverage, beat-interval regularity, local SNR, maternal-match, leakage → weighted geometric mean in 0–1. Best channel re-chosen every 5 s with hysteresis (margin 0.10, min dwell 2 hops). Runs right after separation. |
| 3 | Uncertainty-aware output | `uncertainty.py` | `NORMAL / DISTRESS / INDETERMINATE`; INDETERMINATE carries a reason (`signal_quality` = "signal too poor to judge", or `model_uncertainty`). Quality hard-gates below 0.5 and otherwise inflates the model σ. |
| 4 | Explainable FIGO layer | `figo_report.py` | Runs the frozen FIGO engine on the selected FHR/UC; per 10-min epoch reports state, features, the criteria that fired and why, **and** the signal status of that same epoch (quality, % measured, channel used, % blanked as maternal-lookalike) with a RELIABLE / CAUTION / UNRELIABLE verdict. |

Hardware contract: `hardware.py` (`SensorFrame`, `SensorSource`, `validate_frame`). The
pipeline only consumes a `SensorFrame`, so firmware/acquisition can be written against
that. `SimulatedSource` stands in until the array exists.

## What is and is not established

Verified (14 tests, synthetic data with known ground truth): maternal beats and PPG delay
recovered; FHR error ≈1.3–1.8 bpm; dead and motion-corrupted channels are scored low and
avoided; a fetal rate equal to the maternal rate is flagged and blanked; total signal loss
yields UNRELIABLE epochs and an INDETERMINATE(signal) alert rather than "normal".

**Not** established — everything below is a placeholder until real recordings exist:

* The simulator is a toy generative model. The accuracy figures above say the stages are
  wired correctly, **not** how they perform on real abdominal signals.
* Quality weights, SNR mapping, maternal tolerance (5 bpm), switch margin, `q_min`,
  `z`, `k_q` are heuristics. They need calibrating against clinician-rated signal quality
  and an abstention-vs-error curve.
* `PlaceholderFigoPredictor` is **not** a trained model. The locked P6 classifier expects
  its own 20-min preprocessing path (see `docs/external_validation_handoff.md` §3) and has
  not been wired to this input yet.
* Separation is offline (whole-recording). Streaming needs a causal template + beat tracker;
  the selection stage is already hop-based with a one-hop (5 s) delay.
* Template subtraction cannot recover fetal beats that coincide with maternal beats
  (they are lost; a single hidden beat is repaired by interval interpolation).
* FIGO epochs are the engine's 10-min blocks, so nothing is reported before 10 minutes.
* No ICA/adaptive-filter alternative to template subtraction yet.

## Suggested next steps

1. Fix the sensor-array spec against the hardware contract above (sample rate, channel
   count/placement, which maternal reference).
2. Collect/obtain real abdominal + maternal-reference recordings (e.g. PhysioNet NI-FECG
   datasets for the separation stage) and re-fit the stage 1–2 constants.
3. Wire the frozen P6 model (with an uncertainty estimate — ensemble or bootstrap) in place
   of the placeholder predictor.
4. Streaming/causal version of stage 1.
