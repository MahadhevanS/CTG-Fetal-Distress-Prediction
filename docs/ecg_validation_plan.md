# Phase II - ECG (biopotential) channel validation plan

Status: **draft for the hardware owner.** Scope is the biopotential channel only (lateral abdominal
electrodes -> instrumentation amplifier -> ADC -> firmware packets), before the validity engine or URM
integration is built on top. Research-prototype validation; nothing here is a clinical-performance or
medical-device claim.

Code: `src/multisensor/ecg_validation.py` (analysis), `ecg_validation_sim.py` (simulated captures),
`scripts/ecg_validate.py` (CLI), `configs/ecg_validation_criteria.json` (limits),
`tests/multisensor/test_ecg_validation.py`. Results go in the template `docs/ecg_validation_results_template.md`.

## 1. Rules for the data

1. **Real and simulated never mix.** Every manifest declares `provenance: hardware | simulated`. The
   script refuses a run containing both, refuses a `hardware` manifest whose device fields
   (`device_id, fw_version, board_rev, adc_part, bench_date, operator`) are missing or look like
   placeholders, stamps simulated reports `SIMULATED_*` and writes them to `results/ecg_validation/simulated/`.
2. **No assumed values.** If gain, ADC LSB, full scale or datasheet noise is not in the manifest, the
   criteria that need it report `NOT_RUN`; the verdict is then `INCOMPLETE`, never `PASS`.
3. **Limits are labelled by basis.** `spec` = from `docs/hardware_spec.md`; `datasheet` = from the part;
   `proposed` = my starting value, **not yet confirmed**. A run that passes only proposed limits is a pass
   against proposals. Please confirm or change each `proposed` row in the criteria file before the first
   formal run.

## 2. Requirement mapping

`docs/hardware_spec.md` numbers: R1 shared clock / monotone counter, **R2 fs >= 250 Hz (500 preferred)**,
**R3 maternal reference (ECG preferred)**, R4 >= 2 abdominal channels, R5 raw samples, R6 sample loss
visible, R8 full-scale in header, R9 mains frequency, R10 clock error <= 200 ppm. (Your brief grouped
"R1-R4" slightly differently; I used the spec's own numbering. R4 is a channel count, checked by the header
and by running the tests on every abdominal channel, not by a separate script.)

Fetal QRS timing "to a few ms" (R2 rationale) is the only physiological number in the spec. The amplitude
and noise limits below are engineering proposals: abdominal fetal ECG is commonly described as tens of
microvolts or less against a much larger maternal signal; **please check that figure against the literature
you trust before accepting the 2 uV noise proposal.**

## 3. Tests, criteria, bench setup

All tests are run on **each** biopotential channel, powered the way it will be worn (battery, no mains-powered
USB attached while any electrode is on a person - see section 7). Stimulus is injected differentially through
a precision attenuator (e.g. 1000:1 or 10000:1 resistor divider) so a signal generator's volts become
microvolts; **measure the attenuator ratio with a DMM and enter the real `vpp_in`.**

| ID | What | Setup | Criteria (key in config) | Basis |
|---|---|---|---|---|
| G | Gain and linearity | 10 Hz sine, 5 levels 50-800 uV pp at the input, 20 s each | `G.gain_error` vs nominal, `G.nonlinearity`, `G.fs_range_in` (reported) | proposed |
| F | Frequency response + aliasing | sine at 0.1, 0.3, 0.5, 1, 2, 5, 10, 20, 30, 70, 100, 120 Hz and one tone above fs/2 | `F.passband` (+-3 dB, 1-100 Hz), `F.hp_corner` <= 0.5 Hz, `F.alias_rejection` >= 40 dB | proposed |
| N | Input-referred noise | both inputs shorted through matched resistors (1 kohm), board in its enclosure, 120 s+ | `N.irn_rms` <= 2 uV (0.5-100 Hz), `N.vs_datasheet` <= 2x, `N.lsb_in` <= 1 uV; pp and density reported | proposed / datasheet |
| C | CMRR at mains | both inputs tied together, driven by the generator at mains frequency, 2 Vpp; repeat with 10 kohm in one leg only | `C.cmrr_balanced` >= 80 dB, `C.cmrr_imbalanced` >= 60 dB | proposed (compare datasheet) |
| M | Mains in situ | electrodes on the phantom / volunteer, normal cabling, 60 s | `M.mains_ratio` <= 50 % | spec section 4 |
| T | Clock, loss, wander | 40 Hz tone from a generator with known accuracy, 10 min (30 min for the spec's loss test), host timestamps logged per packet | `R2.fs_declared` >= 250, `R1.index_monotone`, `R6.lost_frac` <= 1 %, `R2.fs_effective`, `R10.clock_host_ppm` <= 200, `T.clock_gen_ppm`, `T.phase_wander` <= 0.5 ms | spec R1/R2/R6/R10; wander proposed |
| K | Inter-channel skew | the same 40 Hz tone on all channels | `R1.channel_skew` <= 0.5 ms | proposed |
| D | Missing-sample behaviour | induce a known dropout (e.g. hold the radio link / pause the USB reader for 2 s) | `R6.gap_visible` (counter shows the gap), `R6.no_device_fill` (no interpolated or held run) | spec R5/R6 |
| S | Saturation and recovery | 10 Hz tone at normal level, 5 s overdrive well past full scale, then normal level for >= 15 s | `S.reaches_rail`, `S.recovery` <= 1 s, `S.clip_normal` <= 0.5 % | spec section 4 / proposed |
| Z | Electrode impedance | same tone through 1, 10, 100, 500 kohm in each leg (R + 47 nF in parallel to mimic skin), plus open input | `Z.gain_vs_z` <= 1 dB and `Z.noise_vs_z` <= 4 uV at 100 kohm, `Z.open_detected` | proposed / spec section 4 |
| A | Motion artefact | volunteer or conductive phantom: 30 s rest, then annotated cable tap, deep breath, torso flex, walking | `A.motion_detectable` >= 90 % of epochs; ratio and baseline excursion are **characterisation only** | proposed |
| E | Reference-ECG fidelity (R3) | ECG simulator or arbitrary-waveform generator playing a recorded ECG at ~1 mV, with true beat times logged (sync pulse on a spare channel or generator marker) | `E.hr_error` <= 1 bpm, `E.beat_sensitivity` >= 99 %, `E.beat_time_error` <= 10 ms | proposed |

Equipment: signal generator (two-channel, with a known frequency accuracy - note it in the report; the clock
test is only as good as the generator), precision attenuator, DMM, scope for cross-checking amplitudes, 1 %
resistors and film capacitors for the impedance network, an ECG simulator/phantom or AWG, a battery supply
or USB isolator, a shielded enclosure or at least a quiet bench, and for motion: a conductive phantom
(saline-wet pad) or volunteer. Fetal-like test content for E: AWG playing a maternal+fetal mixture at ~1 mV
maternal / 20-50 uV fetal is recommended as a *later* end-to-end step with `separation.py`; it is not
required to close this validation.

## 4. Run order (stop on a failure)

1. **N** (is the floor acceptable at all?) and **G** (need the true gain; it feeds every input-referred value).
2. **F**, **S**, **C**.
3. **T**, **K**, **D** (needs firmware that logs `sample_index`, and ideally host time per packet).
4. **Z**, **M**, then **E**.
5. **A** last, after human-subject approval (section 7).

## 5. What the scripts do NOT cover (be careful not to over-read a PASS)

- `T.phase_wander` is 1 s-window phase wander of the sample clock against the tone, not sample-to-sample
  aperture jitter. Per-sample jitter can be bounded by comparing the residual of a high-frequency tone with a
  low-frequency one at the same amplitude; not automated yet.
- Skin-electrode half-cell offset/drift, DC-offset handling and any driven-right-leg/bias circuit are not
  characterised (needs wet electrodes on a phantom or person).
- Patient leakage current, ESD and RF immunity are safety/EMC tests for a lab, not these scripts.
- Motion artefact has no pass limit on size, only on detectability, because no requirement exists yet; the
  numbers feed the validity-engine design.
- The beat picker in E is the repo's maternal-reference envelope detector, so E tests it together with the
  front end; a constant offset to the stimulus marker is included in `E.beat_time_error`.
- Simulation checks only that the code computes what it claims and fails when it should
  (17 injected faults, each tested). It says nothing about whether the INA333 board meets the limits.

## 6. Capture format and manifest

CSV per capture, header row, one row per sample: `sample_index` (required, the device counter as logged,
gaps and duplicates kept), `host_time_s` (optional, host arrival time of the packet), then one column per
channel in ADC counts (or volts at the ADC with `adc.units: "volts"`). **Do not resample, filter, de-duplicate
or fill before saving.**

`manifest.json` next to the CSVs:

```json
{
  "run_id": "bench_001", "provenance": "hardware",
  "device": {"device_id": "...", "fw_version": "...", "board_rev": "...", "adc_part": "...",
             "bench_date": "YYYY-MM-DD", "operator": "..."},
  "adc": {"fs_nominal": 500, "lsb_v": null, "full_scale_v": null, "units": "counts", "offset_counts": 0},
  "nominal_gain": null, "datasheet_density_nv": null, "mains_hz": 50,
  "captures": [
    {"id": "G1", "test": "gain", "file": "G1.csv", "channels": ["abd1"],
     "applied": {"freq_hz": 10, "vpp_in": 0.0001}}
  ]
}
```

`applied` per test: gain/freq_response/impedance `freq_hz, vpp_in` (+ `z_source_ohm`); cmrr `freq_hz,
vcm_vpp, imbalance_ohm`; timing/skew `freq_hz`; gaps `induced_gap_s`; saturation `freq_hz, overdrive_s:[a,b]`
(seconds from capture start); motion `rest_s:[a,b], epochs:[[s,e,"label"],...]`; ecg_fidelity
`true_beat_times_s:[...]`. Test names: `gain, freq_response, noise, cmrr, mains, timing, skew, gaps,
saturation, impedance, open_input, motion, ecg_fidelity`. `scripts/ecg_validate.py --simulate --via-csv` writes
an example (simulated) set through the same loader.

Run: `python scripts/ecg_validate.py --manifest bench/bench_001/manifest.json` (exit 0 pass, 1 fail, 2 incomplete).
Self-test: `python scripts/ecg_validate.py --simulate [--inject noise,clock]`; `--list-faults` for the rest;
`pytest tests/multisensor/test_ecg_validation.py`.

## 7. Safety and ethics gate

- Power the board from a battery (or through a medical-grade/galvanic USB isolator) whenever electrodes are on
  a person; never attach a mains-powered laptop's USB directly. Check leakage with the lab's safety procedure.
- Tests G-E use phantoms and resistor networks only. **A (motion) and any on-skin test need your institution's
  approval path for human volunteers before they are run** (spec section 5, open item 6). I have not assumed one.
  Pregnant volunteers are out of scope for this phase.

## 8. What I need from you before real data can be analysed

1. ADC part and resolution, reference voltage/full scale, whether the ESP32-S3 internal ADC is used (a 12-bit
   3.3 V SAR is ~0.8 mV/LSB; at a gain of 200 that is ~4 uV input-referred per LSB, which would fail
   `N.lsb_in` - so I will not guess), nominal gain and the gain-setting resistor, analog filter corners,
   sample rate used (250 or 500 Hz), electrode/leg-drive circuit.
2. The INA333 datasheet noise density and CMRR you want as the reference (`datasheet_density_nv`, CMRR target).
3. Firmware log format: does it emit `sample_index` and host timestamps per packet? What packet size?
4. Confirmation or edits of every `proposed` limit in `configs/ecg_validation_criteria.json`.
5. The signal generator / attenuator / phantom you have, with accuracy figures, so they can be entered as
   instruments in the results template.
6. Captures, when available (CSV + manifest as above).
