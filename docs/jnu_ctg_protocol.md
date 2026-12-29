# JNU-CTG side check of the frozen URM — protocol

Status: **FROZEN ON COMMIT.** This file must be committed before any URM score is
computed on JNU-CTG data. Any later change is an amendment, listed at the bottom
with its date and the reason, and reported alongside the results.

## 1. Purpose and status of the result

Two questions, both secondary to the main external-validation plan
(`docs/external_validation_master_protocol.md`):

- **Q1 (exploratory transportability probe).** Does the frozen URM carry any
  signal for neonatal asphyxia on a large, differently collected cohort?
- **Q2 (descriptive).** What do real-world gap and dropout patterns look like,
  so the signal-quality thresholds in `src/multisensor` can be sanity-checked?

This is **not external validation** and is never reported as such. Reasons:
JNU-CTG outcome is neonatal asphyxia / Apgar, not cord pH; recording time to
delivery is unknown; the data are antepartum/intrapartum mixed (to be confirmed
from the data card); the recordings are already-processed FHR, not raw sensor
signals. The SPaM'17 access request (`docs/spam_access_request_draft.md`)
remains the path to a true intrapartum pH validation.

## 2. Governance (all binding)

1. URM, P6, TAM, parity MCM, α = 0.35 and threshold 0.2101 are used exactly as
   frozen. **No retuning, recalibration, refitting or threshold change** on JNU.
2. JNU data are never mixed into any training, selection or tuning set.
3. Every analysis in §6–§8 is run once; all results are reported whatever they
   show, including nulls.
4. Analyses not listed here are labelled post-hoc in any write-up.
5. The data (CC BY 4.0, Zenodo DOI 10.5281/zenodo.21800730) are not committed to
   the repository. Only aggregate outputs are committed. Archives are read with
   `python -I`.

## 3. Unit of analysis and data handling

- **Unit = pregnancy (`patient_id`, 12,606).** Each has 1–10 recordings; labels
  and parity are constant within a pregnancy. All inference clusters on
  pregnancy.
- Recording order and time to delivery are **not recoverable** (no date/time
  field; constant timestamp token in filenames). No analysis may assume
  recordings are ordered or close to delivery.
- FHR value 0 = missing. Resample/window to the frozen model's inputs:
  20-min windows with 2.5-min step (5 windows per recording as in the model
  contract); a window is usable if ≤ 50 % of samples are missing, otherwise it
  is dropped. A recording with no usable windows is excluded and counted.
- Parity comes from metadata. Pregnancies with missing parity are excluded from
  the URM and parity-only comparisons and counted.
- Exclusions are counted in a flow table before any outcome is looked at.

## 4. Recording-to-pregnancy score

Primary rule: **score every usable recording; the pregnancy-level URM is the
maximum running URM across its recordings** ("ever alerted" analogue). The
pooled recording-level analysis with a pregnancy-clustered bootstrap is run as
the co-primary robustness view. Sensitivities (each declared here, none
chosen after seeing results):

- S1: single recording per pregnancy, the one with highest leading record number.
- S2: restrict to GA ≥ 37 weeks.
- S3: pregnancies with exactly one recording.

## 5. Endpoints

- **Primary:** `neonatal_asphyxia` (91 pregnancies positive).
- Secondary: Apgar5 < 7; Apgar1 < 7.

## 6. Primary comparison

Because parity carries about 65 % of the URM weight, a positive AUROC alone is
uninformative. The pre-declared primary contrast is

**ΔAUROC = AUROC(URM) − AUROC(parity-only MCM)** on the primary endpoint,
with a paired, pregnancy-clustered bootstrap (2,000 resamples, 95 % percentile
CI). Also reported: AUROC of URM, TAM-only, parity-only, and JNU's own
`figo_label` as a comparator, each with the same bootstrap CI.

## 7. Operating-point reporting

At the frozen threshold 0.2101 only: sensitivity, specificity, PPV, NPV, alert
fraction per pregnancy, with clustered CIs. No threshold is searched. The
calibration slope/ECE are reported descriptively with the caveat that the URM
was known poorly calibrated on CTU-UHB.

## 8. Pre-declared outcome categories (primary endpoint, S0)

- **A — signal beyond parity:** ΔAUROC CI excludes 0 and is positive.
- **B — parity-driven only:** URM AUROC > 0.5 but ΔAUROC CI includes 0.
- **C — no transport:** URM AUROC CI includes 0.5, or ΔAUROC CI is entirely
  negative.

Interpretation of any category is limited to "frozen URM does/does not show
signal for asphyxia on this cohort"; it does not change the CTU-UHB claims or
the deployed threshold.

## 9. Power (rough; assumptions flagged)

Binormal simulation, 91 positives / 12,515 negatives, correlation 0.7 between
URM and parity-only scores (assumed, not measured):

| true AUROC URM vs parity-only | SE(AUROC) | SE(Δ) | power for Δ at 95 % |
|---|---|---|---|
| 0.60 vs 0.55 | 0.029 | 0.024 | ≈ 0.52 |
| 0.65 vs 0.55 | 0.029 | 0.024 | ≈ 0.99 |
| 0.55 vs 0.55 | 0.030 | 0.024 | 0.03 (type I) |

Minimum detectable Δ at 80 % power is about 0.07. A modest true effect will
likely land in category B; that outcome is therefore weak evidence of absence.

## 10. Descriptive gap/dropout statistics (Q2)

No outcome labels used. Per recording and pooled: fraction of zero (missing)
samples; gap-length distribution (≥ 1 s, ≥ 5 s, ≥ 30 s); fraction of windows
failing the 50 % rule; dropout run-length percentiles. Use: compare against the
coverage component and `q_min = 0.5` gate in `src/multisensor/quality.py` and
note whether the gate would have abstained at plausible rates. Limits: the data
are already processed FHR from monitors, so they do not reflect raw
piezo/electrode noise, maternal-signal contamination or channel switching.
Nothing from this section tunes weights or thresholds without a separate
documented amendment.

## 11. Freeze rule and run order

1. Commit this file. 2. Commit the scoring script `scripts/jnu_ctg_probe.py`
(not run). 3. Run once, store aggregate outputs only. 4. Write results to
`docs/jnu_ctg_results.md` with the category from §8, and list any deviations.

## Amendments

(none)
