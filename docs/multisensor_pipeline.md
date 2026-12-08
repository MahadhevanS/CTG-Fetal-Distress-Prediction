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
| 3 | Uncertainty-aware output | `uncertainty.py` | `NORMAL / DISTRESS / INDETERMINATE`; INDETERMINATE carries a reason (`signal_quality` = "signal too poor to judge", `model_uncertainty`, or `missing_input`). Quality hard-gates below 0.5 and otherwise inflates the model σ. The gate looks at the worse of the last 10 min and last 2 min of quality. |
| 4 | Explainable FIGO layer | `figo_report.py` | Runs the frozen FIGO engine on the selected FHR/UC; per 10-min epoch reports state, features, the criteria that fired and why, **and** the signal status of that same epoch (quality, % measured, channel used, % blanked as maternal-lookalike) with a RELIABLE / CAUTION / UNRELIABLE verdict. |

Hardware contract: `hardware.py` (`SensorFrame`, `SensorSource`, `validate_frame`). The
pipeline only consumes a `SensorFrame`, so firmware/acquisition can be written against
that. `SimulatedSource` stands in until the array exists.

## The model: URM (`urm.py`, `p6.py`)

`URM(t) = 0.35 x p_TAM(t) + 0.65 x p_MCM`, all frozen, fitted once on the 547 CTU-UHB patients.

* **PRS / P6** (`p6.py`): streaming port of the locked feature chain; checked against the stored Phase 8 Huber predictions and, column for column, against the original phase9b/9c scripts.
* **TAM**: the frozen Model-3 attention pooler over P6's window scores (causal).
* **MCM**: the frozen parity model. **Parity is an input from the admission record** (`run(frame, parity=...)`); without it the model is not run and the alert abstains (`missing_input`).
* **Operating point 0.2101**: Phase 26's 80%-sensitivity threshold from canonical CV (sensitivity 0.86, specificity 0.38, PPV 0.26, 0.49 false alerts per patient). The final-fit artifacts reproduce it: in-sample threshold 0.2108, ever-alerted sensitivity 0.873 / false-alert rate 0.588 (CV 0.864 / 0.616), in-sample delivery AUROC 0.776 (CV 0.7335). Reproduce with `RUN_SLOW=1 pytest tests/multisensor/test_urm.py -k cohort`.
* **Uncertainty**: spread over the 5 frozen Huber fold models (tiny) plus a calibration margin of 0.05, taken from Phase 26's ECE (0.038 CV, 0.063 test). ECE is a mean absolute error, so this is a proxy for a standard deviation.

**The margin is a policy choice, and it is expensive.** URM scores are compressed (SD 0.057 around the 0.21 threshold; calibration slope about 2). On the 547 records at delivery (in-sample):

| margin | abstain | DISTRESS: n (PPV) | NORMAL: n (NPV) | share of acidemic cases called DISTRESS |
|---|---|---|---|---|
| 0 | 2% | 280 (0.31) | 258 (0.92) | 0.80 |
| 0.02 | 35% | 183 (0.41) | 170 (0.94) | 0.68 |
| 0.05 | 61% | 98 (0.50) | 115 (0.95) | 0.45 |

Parity carries 65% of the score and is the main reason: a parity-0 patient starts at about 0.15 before any CTG evidence. The demo has a selector for both parity and the margin.

## What is and is not established

Verified for the sensor stages (tests in `tests/multisensor/`, synthetic data with known ground truth): maternal beats and PPG delay
recovered; FHR error ≈1.3–1.8 bpm; dead and motion-corrupted channels are scored low and
avoided; a fetal rate equal to the maternal rate is flagged and blanked; total signal loss
yields UNRELIABLE epochs and an INDETERMINATE(signal) alert rather than "normal".

**Not** established:

* The simulator is a toy generative model. The accuracy figures above say the stages are
  wired correctly, **not** how they perform on real abdominal signals.
* Quality weights, SNR mapping, maternal tolerance (5 bpm), switch margin, `q_min`,
  `z`, `k_q` are heuristics. They need calibrating against clinician-rated signal quality
  and an abstention-vs-error curve.
* URM has never been validated on this sensor set or any external cohort; its probabilities are poorly calibrated (Phase 26).
* `PlaceholderFigoPredictor` remains only as a fallback when the model artifacts are missing.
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
3. Choose the uncertainty margin and `q_min` from an abstention-vs-error curve on held-out data.
4. ~~Streaming/causal version of stage 1~~ done: see "Streaming separation" below.


## Streaming separation (`streaming.py`)

`StreamingSeparator` runs the unchanged offline separator on short overlapping contexts and
commits only the settled span (overlap-and-commit): a context is
`[ctx_start, c_end + hop + guard)`, only `[c_end, c_end + hop)` is kept, and committed output is never
revised. Defaults: hop 5 s, guard 8 s, left margin 8 s, so **latency is 13 s**. `ctx_start` is on the
10 s block grid so the adaptive thresholds align with the offline run. The reference-to-channel lag is
a running median. `flush()` commits the tail with a one-sided context. `pipeline.run(..., streaming=True)`
and `separate_streaming(frame)` are drop-in replacements for the offline path.

Checked in `tests/multisensor/test_streaming.py`: on clean simulated recordings it reproduces the
offline output (same beat counts, FHR mean difference below 0.5 bpm in the test, 0.0-0.06 bpm observed);
under motion/dropout faults and decelerations it tracks truth and sees a dead channel as dead;
output is invariant to chunk size; and output committed so far is unchanged when the future samples
are removed (causality). Speed on this machine: about 1.8 s for 300 s of 5 channels at 250 Hz.

Limits: simulated data only (as for the offline stage); a fault is visible only after its context is
processed (the latency); the guard is sized for fetal and maternal rates in the usual range, so very slow
maternal rhythms (< 40 bpm, outside the accepted range anyway) would need a longer guard.
