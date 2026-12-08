# JNU-CTG probe results

Protocol: docs/jnu_ctg_protocol.md. Frozen URM, threshold 0.2101. Cluster bootstrap n=2000.

## Flow
- recordings_scored: 20769
- score_errors: 0
- recordings_with_usable_windows: 20561
- pregnancies_with_usable_windows: 12502
- records_missing_parity: 10
- recordings_in_analysis: 20551
- pregnancies_in_analysis: 12497

## AUROC (95% pregnancy-clustered bootstrap CI)

| analysis | endpoint | units | pos | URM | TAM | parity-only | FIGO label | ΔURM−parity |
|---|---|---|---|---|---|---|---|---|
| S0 pregnancy-max (primary) | neonatal_asphyxia | 12461 | 91 | 0.568 (0.510–0.621) | 0.499 (0.433–0.561) | 0.579 (0.529–0.622) | 0.528 (0.480–0.575) | -0.012 (-0.050–0.022) |
| co-primary pooled recordings | neonatal_asphyxia | 20495 | 154 | 0.563 (0.505–0.611) | 0.474 (0.424–0.524) | 0.587 (0.536–0.630) | 0.498 (0.459–0.541) | -0.024 (-0.053–0.005) |
| S1 highest-record-number single recording | neonatal_asphyxia | 12461 | 91 | 0.555 (0.498–0.611) | 0.473 (0.410–0.537) | 0.579 (0.531–0.625) | 0.520 (0.470–0.570) | -0.025 (-0.061–0.011) |
| S2 GA>=37 | neonatal_asphyxia | 11957 | 85 | 0.590 (0.536–0.643) | 0.503 (0.436–0.568) | 0.602 (0.558–0.642) | 0.543 (0.493–0.586) | -0.012 (-0.049–0.027) |
| S3 single-recording pregnancies | neonatal_asphyxia | 7407 | 54 | 0.595 (0.518–0.670) | 0.525 (0.432–0.614) | 0.585 (0.526–0.642) | 0.542 (0.477–0.607) | 0.010 (-0.041–0.060) |
| S0 pregnancy-max | apgar5_lt7 | 12492 | 31 | 0.322 (0.233–0.413) | 0.350 (0.247–0.452) | 0.396 (0.297–0.493) | 0.477 (0.391–0.557) | -0.074 (-0.122–-0.026) |
| S0 pregnancy-max | apgar1_lt7 | 12492 | 122 | 0.522 (0.468–0.575) | 0.507 (0.449–0.563) | 0.523 (0.477–0.568) | 0.532 (0.491–0.572) | -0.001 (-0.033–0.029) |

**Category (section 8): B** 

## Operating point at the frozen threshold (primary endpoint, S0)

- sens: 0.484 (0.379–0.586)
- spec: 0.582 (0.574–0.591)
- ppv: 0.008 (0.006–0.011)
- npv: 0.994 (0.992–0.995)
- alert_frac: 0.418 (0.409–0.427)

## Calibration (descriptive)
- slope 1.00, ECE 0.187, mean predicted 0.195 vs prevalence 0.0073

## Gap / dropout statistics (no outcomes)
```
{
 "n_recordings": 20769,
 "frac_zero_mean": 0.05825668330471158,
 "frac_zero_pctl": {
  "50": 0.0070833333333333,
  "75": 0.0554166666666666,
  "90": 0.19447222222222227,
  "95": 0.3097222222222222,
  "99": 0.5488388888888888
 },
 "recordings_with_any_zero": 0.7625788434686311,
 "windows_total": 103845,
 "windows_failed": 2558,
 "windows_failed_frac": 0.024632866291106937,
 "recordings_all_windows_failed": 0.01001492609177139,
 "gap_counts": {
  "gaps_ge_1s": 172223,
  "gaps_ge_5s": 60689,
  "gaps_ge_30s": 9383
 },
 "gap_length_sec_pctl": {
  "50": 2.25,
  "90": 13.25,
  "99": 165.0
 },
 "gap_runs_total": 213884
}
```
