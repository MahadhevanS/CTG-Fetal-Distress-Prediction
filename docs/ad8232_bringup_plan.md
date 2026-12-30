# AD8232 module bring-up and validation (dry-electrode ECG, self as subject)

Status: draft. Extends `docs/ecg_validation_plan.md` for the AD8232 heart-monitor module and the 3-lead
cable you have. Nothing here has run on a board yet. Firmware in `firmware/ad8232_capture/` is **uncompiled
and untested**. Facts about the AD8232 below come from my memory of the datasheet and common breakout
boards; **check each against the datasheet and your module's schematic before trusting it** (clones differ).

## 1. What the AD8232 module is, and what that means for the spec

| Property (common module, CONFIRM) | Consequence for validation |
|---|---|
| Fixed analog chain: instrumentation amp x100, then an op-amp stage x11 with a ~0.5 Hz high-pass and ~40 Hz low-pass; total ~1100 | Passband is ~0.5-40 Hz by design. It **cannot** show the 1-100 Hz response asked for in the default profile, and fetal QRS content above 40 Hz is removed before the ADC. Use `configs/ecg_validation_criteria_ad8232.json` (band limited to 40 Hz). A pass on this profile is **not** a pass for fetal use. |
| Output biased near mid-supply (~1.5 V at 3.3 V), swing ~+-1.5 V, so input range ~+-1.4 mV at gain 1100 | Fine for maternal ECG; dry-electrode offsets, motion and contact transients may clip. |
| Right-leg drive pin and LO+/LO- lead-off outputs; SDN shutdown pin | LO pins tested against real lifts (`lead_off` test). Dry electrodes can trigger false lead-off; that is measured, not assumed. |
| One lead per module, no isolation | R4 (>= 2 abdominal channels) needs two modules or another part. Isolation/safety: section 5. |
| Analog output only | Your ADC sets LSB and noise. ESP32-S3 internal ADC: 12 bit, ~3.1 V usable, ~0.76 mV/LSB, i.e. ~0.7 uV input-referred at gain 1100 (arithmetic from the numbers above; the real ADC is also nonlinear and noisy, so measure). |

Open design question for you: is the AD8232 a bench stand-in while the INA333 front end is built, or does it
replace it? The hardware spec names the INA333; the AD8232's fixed 40 Hz band suits maternal reference ECG
(R3) more than abdominal fetal channels.

## 2. Stage 0 - wire it and log it (no electrodes on a body)

Power from a battery. Wire per the header of `firmware/ad8232_capture/ad8232_capture.ino` (OUT->GPIO1, LO+->GPIO4,
LO-->GPIO5, 3V3, GND, SDN->3V3), flash it with the Arduino-ESP32 core, then:

```
python scripts/ecg_serial_capture.py --selftest
python scripts/ecg_serial_capture.py --port <port> --seconds 120 --run-dir bench/ad8232_001 --id N1 --test noise \
   --lsb-v <measured> --full-scale-v <measured> --device-id ... --fw-version ... --board-rev ... --adc-part ... --operator ...
```
Calibrate the ADC first: with the module disconnected, feed 3-5 DC levels from a pot to the ADC pin, read each with a
DMM, and fit volts vs counts. Pass the slope as `--lsb-v` and report the worst-case nonlinearity in the record.
If the pin is nonlinear by more than a few LSB, tell me; an external ADC (ADS1115 or similar) is the fix.

## 3. Stage 1 - bench checks that need no generator

| Test | Setup | Scripted criteria |
|---|---|---|
| `noise` | RA, LA and RL leads clipped together with a jumper (inputs shorted), battery power, 120 s | `N.irn_rms` (needs gain), `N.lsb_in`, noise pp and density (reported) |
| `timing` / `gaps` | any 10-30 min log; no tone, so only counter checks | `R1.index_monotone`, `R6.lost_frac`, longest gap, `R10.clock_host_ppm`. `T.*` need a tone and report NOT_RUN |
| `gain` (manual) | battery cell through ~1 Mohm + 100 ohm divider (about 10000:1, ~0.15 mV) switched across RA/LA; step response peak / step size | **not automated.** Without it, input-referred values use `--nominal-gain` from the schematic (only if you are sure) else report NOT_RUN |

Not possible without a signal generator: CMRR, frequency response, linearity, clock-vs-tone, skew. They are
left NOT_RUN rather than approximated. An ESP32/DAC or filtered-PWM tone through a divider could cover some
later; tell me if you want that built.

## 4. Stage 2 - on-body, self as subject, battery-isolated (section 5 first)

Order: gel disposable electrodes first (the reference), then the dry electrodes, same placement, resting
seated, 120 s each; one extra capture per item below. Run each with `--test onbody|lead_off|mains|motion`:

- `onbody` (`B.*`): HR error vs an independent reference (pulse oximeter, chest strap or a counted pulse; pass it as
  `--applied '{"ref_hr_bpm": 68}'` - the script cannot invent it), `B.coverage` of usable 10 s windows, QRS-to-noise
  ratio and RR variability reported so gel and dry can be compared.
- `lead_off` (`LO.*`): lift an electrode 10 s, reattach, twice; `--applied '{"detach_s": [[20,30],[40,50]]}'`
  with the real times written down. Pins must go high for the lifts and stay low otherwise.
- `mains` (`M.mains_ratio`): normal posture, cable routing as worn.
- `motion` (`A.*`): rest first, then annotated cable tap, deep breath, arm raise, walking. Characterisation, not a pass limit.

Record electrode type, material, skin prep and placement in the results template; the script does not know them.

## 5. Safety and approval (read before Stage 2)

- Battery-powered ESP32 and module. When USB is connected to a computer while electrodes are on you, run the
  computer on its battery with the charger unplugged, or use a USB isolator. Never connect to a mains-powered
  supply with electrodes on skin.
- Short sessions, stop on any discomfort or skin irritation, keep leads away from mains wiring. Healthy adult,
  not pregnant. This is not a medical device and the results are not medical information.
- This is a research project: confirm with your institution whether self-testing needs approval (open item 6 in
  `docs/hardware_spec.md`). I have not assumed an answer.

## 6. What a first set of results can and cannot tell you

Can: whether the module + your ADC gives a clean, loss-free resting ECG, how dry compares to gel, how often the
lead-off pin is right, how noisy the chain is with inputs shorted.
Cannot: anything about fetal signals, abdominal amplitudes, or the 40-100 Hz band; gain accuracy, CMRR and
linearity (no generator); safety or EMC.

## 7. What I need from you
1. Your module (brand/silkscreen) and the schematic or datasheet values for its filters and gain.
2. How the ESP32-S3 board is powered during tests, and whether the internal ADC is the intended final choice.
3. Electrode type: what are the dry electrodes (material, size, how they are held on)?
4. Which independent HR reference you have.
5. Whether the AD8232 replaces or only precedes the INA333 front end.
