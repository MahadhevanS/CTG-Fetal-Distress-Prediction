# JNU-CTG side check of the frozen URM: results

Run once per `docs/jnu_ctg_protocol.md` (script commit recorded in `results/jnu_ctg_probe/results.json`).
Full tables: `results/jnu_ctg_probe/results.md`. Exploratory; not external validation.

**Deviations (mechanics only, before any outcome was analysed):** the first analysis attempt crashed on
stray strings in the Apgar columns and produced no output. Outcome columns were then coerced to numeric
(stray strings treated as missing) and the analysis stage rerun on the cached scores. Parity blank in 10 recordings
(excluded). No model, threshold or analysis choice changed.

## Primary (neonatal asphyxia, pregnancy-max, 12,461 pregnancies, 91 positive)

| score | AUROC (95% clustered CI) |
|---|---|
| URM | 0.568 (0.510–0.621) |
| parity-only | 0.579 (0.529–0.622) |
| TAM only | 0.499 (0.433–0.561) |
| JNU `figo_label` | 0.528 (0.480–0.575) |
| **ΔURM − parity-only** | **−0.012 (−0.050 to +0.022)** |

**Category B (parity-driven only).** URM is above 0.5 but its advantage over parity alone is absent
(slightly negative point estimate); the TAM component alone is at chance (0.499). Sensitivities S1–S3 and the
pooled-recordings view agree (Δ from −0.025 to +0.010, every CI includes 0).
Power note (protocol §9): the minimum detectable Δ was about 0.07, so this is weak evidence of
absence of a small effect, and fairly strong evidence against a large one.

Secondary: Apgar5<7 has only 31 positives; URM AUROC 0.32 (Δ vs parity −0.074, CI excludes 0 on the negative side),
which is uninformative at that sample size and not interpreted. Apgar1<7: 0.522, Δ −0.001.

## Operating point at 0.2101 (primary endpoint)

Sensitivity 0.48 (0.38–0.59), specificity 0.58, PPV 0.008, NPV 0.994, alerting 42% of pregnancies.
The score is not calibrated for this population (mean predicted 0.195 vs prevalence 0.0073, ECE 0.187): the model
was built for intrapartum pH endpoints and these are mostly antepartum 30-min recordings with a rare clinical outcome.

## Gap / dropout statistics (no outcomes; processed FHR, not raw sensor signals)

- 76% of recordings have at least one zero (missing) sample; mean missing fraction 5.8%; median 0.7%; 95th percentile 31%; 99th 55%.
- 2.5% of 20-min windows (2,558 of 103,845) fail the 50% missing rule; 1.0% of recordings have no usable window.
- Gap runs: 214k total; median 2.25 s, 90th percentile 13 s, 99th percentile 165 s; 9,383 gaps of 30 s or more.
- Use: a `q_min = 0.5` coverage gate would rarely trigger on this kind of data (about 1-2% of windows), so gating
  is dominated by gaps of tens of seconds and not by brief dropouts. Short-gap handling (1–5 s, most common) is
  what coverage and interpolation quality need to get right. No weights or thresholds were changed.

## Interpretation

On this cohort the frozen URM shows no signal beyond maternal parity for neonatal asphyxia. This does not
contradict the CTU-UHB results (different endpoint, mostly antepartum, no time-to-delivery) and changes
neither the CTU-UHB claims nor the deployed threshold. Intrapartum pH validation still depends on SPaM'17.
