# Sensor-array hardware spec (draft v0) and acquisition contract

Status: **draft for the hardware owner to confirm.** Requirements below are derived from what
`src/multisensor` assumes; items marked **OPEN** are decisions I cannot make from the code.
The software side is in `src/multisensor/acquisition.py` (packet model, stream assembly, health
checks, session files) and `scripts/bench_check.py`. This is a research-prototype spec, not a
medical-device design; nothing here makes a safety or clinical-performance claim.

## 1. Signal chain

```
abdominal piezo/electrode channels ─┐
maternal reference (ECG or PPG) ────┼─ shared ADC clock ─ packets ─ PacketStreamSource ─ SensorFrame
uterine contraction (toco/other) ───┘                                  │
                                                  separation → quality/selection → FIGO + URM → alert
```

## 2. Requirements (traceable to the pipeline)

| # | Requirement | Why (where it comes from) | Verified by |
|---|---|---|---|
| R1 | One shared ADC clock / one sample counter for all abdominal + reference channels | Separation estimates only a small physiological lag, not clock skew (`hardware.py`) | bench: channels in one packet, `sample_index` monotone |
| R2 | fs ≥ 250 Hz on biopotential channels (500 Hz preferred if budget allows) | Fetal QRS timing to a few ms; heart-rate resolution at 4 Hz output | `validate_frame`, header |
| R3 | ≥ 1 maternal reference, ECG preferred, PPG accepted | Template subtraction + maternal-match check; ECG gives sharper beat times | `validate_frame` |
| R4 | ≥ 2 abdominal channels, ≥ 4 preferred, mixing piezo and electrode | Channel selection needs alternatives to switch between; faults hit one channel at a time | header |
| R5 | Raw, unfiltered samples, no on-device HR computation | Filtering/separation constants must stay tunable in software | firmware review |
| R6 | Sample loss visible, never hidden: counter gaps, not interpolated on device | Quality stage and clinician must see dropouts; short gaps (≤ 0.1 s) are repaired host-side, longer ones become 0 = missing | `StreamHealth.missing_*` |
| R7 | Contraction (UC) trace at ≥ 4 Hz on the same session | FIGO decel classification needs UC; may come from a separate toco at its own rate | header `uc_fs` |
| R8 | ADC full-scale range reported in the header | Clipping detection | `adc_full_scale` |
| R9 | Mains frequency reported (50/60 Hz) | Mains pickup check | `mains_hz` |
| R10 | Sample clock error ≤ 200 ppm vs host | Drift beyond this would misalign channels and desync the 5 s hop | `measured_fs_ppm_error` |

Data-rate sanity check (arithmetic, not a design): 5 channels × 250 Hz × 4 B = 5 kB/s ≈ 40 kbit/s
before protocol overhead, so BLE, USB-CDC or UART are all feasible; 8 channels × 500 Hz × 4 B ≈ 128 kbit/s.

## 3. Wire model (transport-agnostic)

`SessionHeader` once at start (JSON): `fs, channel_names, channel_kinds, uc_fs, mains_hz, device_id,
fw_version, adc_full_scale`. Then packets: `seq` (uint32, +1 each), `sample_index` (int64, device
counter of first sample), `data[n_channels, n_samples]` float32. Samples are placed by
`sample_index`, never by arrival time, so reordering, retransmission and lost packets are handled
by construction (tested in `tests/multisensor/test_acquisition.py`). The firmware owner should
implement exactly this and nothing smarter.

## 4. Bench acceptance (run `scripts/bench_check.py session.npz`)

Defaults live in `acquisition.py` and are bench thresholds, not clinical values; revise after the
first real recordings.

| Test | Pass |
|---|---|
| Lost samples | ≤ 1 % of samples over a 30 min run; longest gap reported |
| Clock vs host | \|error\| ≤ 200 ppm |
| Flatline (lead off) | ≤ 5 % of time per channel; deliberately lifting a lead must raise the warning |
| Clipping | ≤ 0.5 % of samples at the rails during normal handling |
| Mains | ≤ 50 % of 1–100 Hz power at mains ±1 Hz per channel |
| Maternal reference | pipeline reports a plausible maternal HR on a volunteer at rest |
| Fault drill | unplug/lift each abdominal channel in turn: the selected channel switches and the alert does not silently continue on the dead one |

## 5. OPEN decisions (owner: you)

1. **Sensor mix and count** (piezo vs electrode, 2–8 channels) and placement. The simulator is a
   toy generative model; it cannot tell you what abdominal piezo or electrode signals will look like.
2. **Maternal reference: ECG or PPG.** ECG is better for beat timing; PPG is easier to wear but
   lags (the code estimates the lag, so both are supported).
3. **fs: 250 vs 500 Hz** and ADC resolution/front-end noise floor.
4. **UC source:** dedicated toco, derived from abdominal piezo, or external. FIGO classification
   depends on it.
5. **Transport:** BLE vs USB vs wired.
6. **Regulatory/ethics path** for any recording on pregnant volunteers (not addressed here).

## 6. Known gaps (software)

- Stages 1–2 constants (`quality.py` weights, detection thresholds) were set on simulated data.
  First real step: obtain real abdominal + maternal-reference recordings (e.g. open
  non-invasive fetal ECG datasets) and re-fit them; then compare against a scalp/Doppler FHR
  reference if available.
- Separation is a batch template-subtraction method run on windows; a causal streaming version is
  still to do.
- JNU-CTG gap statistics (`docs/jnu_ctg_results.md`) are for processed FHR from monitors, not raw
  sensor dropouts; they suggest tens-of-seconds gaps matter more than brief ones, but sensor-level
  dropout statistics have to come from bench logs.
