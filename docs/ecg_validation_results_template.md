# ECG channel validation - bench run record

Copy this file per run to `results/ecg_validation/hardware/<run_id>_record.md`. **Simulated self-test output
must not be recorded here**; it is stamped SIMULATED by the script and kept in the `simulated` folder.

## 1. Run identity
| Field | Value |
|---|---|
| run_id | |
| date / operator | |
| Provenance (must be `hardware`) | hardware |
| Board id / rev / serial | |
| Firmware version / git hash | |
| ADC part, resolution, Vref, full scale (V) | |
| Nominal gain / gain resistor (measured, ohm) | |
| Analog filter corners | |
| Sample rate (Hz), channels under test | |
| Power source (battery / isolator) | |
| Mains frequency | |
| Script commit hash, criteria file hash | |
| Manifest + CSV location | |

## 2. Instruments and stimulus (with accuracy)
| Item | Model / id | Accuracy or calibration date | Note |
|---|---|---|---|
| Signal generator | | frequency accuracy ___ ppm | |
| Attenuator ratio (DMM-measured) | | | |
| Phantom / ECG simulator | | | |
| DMM / scope | | | |
| Electrodes (type, gel, lot) if used | | | |

## 3. Results (paste the table from the script's .md report)
Verdict: PASS / FAIL / INCOMPLETE    Counts: PASS __ FAIL __ INFO __ NOT_RUN __ INCONCLUSIVE __

| Criterion | Measured | Limit | Status | Basis (spec / datasheet / proposed) | Note |
|---|---|---|---|---|---|
| | | | | | |

## 4. Deviations and observations
Setup deviations from the plan, captures repeated and why, anything odd on the scope, environment (nearby
equipment, fluorescent lighting, cable routing).

## 5. Follow-up
| Failed / incomplete criterion | Suspected cause | Action | Owner | Re-run id |
|---|---|---|---|---|
| | | | | |

## 6. Sign-off
Limits marked `proposed` accepted as written / changed to: ______   Reviewer: ______   Date: ______
