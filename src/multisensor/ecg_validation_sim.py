"""
SIMULATED bench captures for the ECG-channel validation scripts.

Purpose: exercise `ecg_validation.py` without hardware, and prove each check can FAIL (via
injectable faults). Every number below marked ASSUMED is a made-up front-end, chosen only so the
default run is self-consistent. It is NOT a model of the INA333 or of the real board, and results
from it are never hardware results; captures carry provenance="simulated" and reports are stamped.
"""
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt

from .ecg_validation import Capture
from .simulator import simulate

# ASSUMED, simulation only ------------------------------------------------------------------
P = dict(fs=500.0, gain=200.0, fs_v=1.65, bits=16, hp_hz=0.2, lp_hz=150.0, lp_order=8,
         en_nv=40.0, cmrr_bal_db=100.0, cmrr_imb_db=75.0, mains_hz=50.0, os=8)
LSB = 2 * P["fs_v"] / 2 ** P["bits"]

FAULTS = {
    "noise": "input noise x10",
    "gain_low": "gain 15 % below nominal",
    "compress": "soft compression at higher input levels",
    "hp_corner": "high-pass corner at 2 Hz",
    "no_antialias": "no anti-alias filtering",
    "cmrr_bad": "CMRR 30 dB worse",
    "mains": "large mains pickup on electrodes",
    "clock": "sample clock +400 ppm",
    "wander": "sample-time wander (2 ms rms)",
    "lossy": "5 % of packets lost",
    "device_fill": "firmware interpolates over gaps and hides them",
    "skew": "2 ms inter-channel skew",
    "slow_recovery": "4 s overload recovery",
    "high_z": "gain loss / noise with electrode impedance",
    "open_undetected": "open input looks like normal noise",
    "quiet_motion": "motion produces almost no signal change",
    "bad_ecg": "reference ECG with missed beats",
    "lo_dead": "lead-off pin never fires",
    "dry_noisy": "on-body dry-electrode signal buried in noise and wander",
}


def _chain(vin_fn, n: int, rng, faults, settle: float = 10.0, gain: Optional[float] = None,
           z_leg: float = 0.0) -> np.ndarray:
    """Differential input (volts, vs time fn) -> analog filters -> ADC sampling -> volts at ADC."""
    fs, os_ = P["fs"], P["os"]
    fo = fs * os_
    t = np.arange(int((n / fs + settle) * fo)) / fo - settle
    v = vin_fn(t)
    hp = 2.0 if "hp_corner" in faults else P["hp_hz"]
    sos = [butter(1, hp, "high", fs=fo, output="sos")]
    if "no_antialias" not in faults:
        sos.append(butter(P["lp_order"], P["lp_hz"], "low", fs=fo, output="sos"))
    else:
        sos.append(butter(2, 1500.0, "low", fs=fo, output="sos"))
    y = sosfilt(np.vstack(sos), v)
    g = (gain or P["gain"]) * (0.85 if "gain_low" in faults else 1.0)
    y = g * y[int(settle * fo)::os_][:n]
    return y


def _adc(y: np.ndarray, rng, faults, extra_noise_v_in: float = 0.0, gain: Optional[float] = None) -> np.ndarray:
    g = (gain or P["gain"]) * (0.85 if "gain_low" in faults else 1.0)
    en = P["en_nv"] * 1e-9 * (10.0 if "noise" in faults else 1.0)
    sig_in = np.hypot(en * np.sqrt(P["fs"] / 2), extra_noise_v_in)
    y = y + g * sig_in * rng.standard_normal(len(y))
    return np.clip(np.round(y / LSB) * LSB, -P["fs_v"], P["fs_v"])


def _cap(cid, test, y, applied, faults, sidx=None, host=None, extra_channels=None):
    ch = ["abd1"] + (list(extra_channels) if extra_channels else [])
    data = np.atleast_2d(y)
    n = data.shape[1]
    return Capture(cid, test, P["fs"], ch, data, np.arange(n, dtype=np.int64) if sidx is None else sidx,
                   applied, host, "simulated")


def make_run(faults: Iterable[str] = (), seed: int = 0) -> Tuple[dict, List[Capture]]:
    faults = set(faults)
    bad = faults - set(FAULTS)
    if bad:
        raise ValueError(f"unknown fault(s) {sorted(bad)}; choose from {sorted(FAULTS)}")
    rng = np.random.default_rng(seed)
    fs = P["fs"]
    caps: List[Capture] = []
    G = P["gain"]

    # gain / linearity: 10 Hz, 50..800 uV pp
    for k, vpp in enumerate([50e-6, 100e-6, 200e-6, 400e-6, 800e-6]):
        y = _chain(lambda t, a=vpp / 2: a * np.sin(2 * np.pi * 10 * t), int(20 * fs), rng, faults)
        if "compress" in faults:
            y = 0.1 * np.tanh(y / 0.1)
        caps.append(_cap(f"G{k + 1}", "gain", _adc(y, rng, faults), dict(freq_hz=10.0, vpp_in=vpp), faults))

    # frequency response + alias tone
    for k, f in enumerate([0.1, 0.3, 0.5, 1, 2, 5, 10, 20, 30, 70, 100, 120, 400]):
        vpp = 400e-6
        y = _chain(lambda t, f=f: vpp / 2 * np.sin(2 * np.pi * f * t), int(30 * fs), rng, faults)
        caps.append(_cap(f"F{k + 1}", "freq_response", _adc(y, rng, faults), dict(freq_hz=float(f), vpp_in=vpp), faults))

    # input-referred noise, inputs shorted through matched resistors
    caps.append(_cap("N1", "noise", _adc(np.zeros(int(120 * fs)), rng, faults), dict(source_ohm=1000), faults))

    # CMRR at mains: balanced and 10 kohm imbalance, 2 Vpp common mode
    for k, imb in enumerate([0.0, 10e3]):
        cm_db = (P["cmrr_imb_db"] if imb else P["cmrr_bal_db"]) - (30 if "cmrr_bad" in faults else 0)
        vcm = 2.0
        y = G * (vcm / 2) * 10 ** (-cm_db / 20) * np.sin(2 * np.pi * P["mains_hz"] * np.arange(int(30 * fs)) / fs + 0.3)
        caps.append(_cap(f"C{k + 1}", "cmrr", _adc(y, rng, faults),
                         dict(freq_hz=P["mains_hz"], vcm_vpp=vcm, imbalance_ohm=imb), faults))

    # timing: 40 Hz tone, 10 min, 250-sample packets, host timestamps
    n = int(600 * fs)
    ppm = 400e-6 if "clock" in faults else 5e-6               # ASSUMED crystal error
    idx = np.arange(n, dtype=np.int64)
    t_true = idx / fs * (1 + ppm)
    if "wander" in faults:
        t_true = t_true + np.convolve(rng.standard_normal(n), np.ones(1500) / 1500, "same") * 2e-3 / 0.0258
    y = G * 0.5e-3 * np.sin(2 * np.pi * 40.0 * t_true)
    y = _adc(y, rng, faults)
    host = t_true + 0.002 * np.abs(rng.standard_normal(n)) + 5.0
    keep = np.ones(n, bool)
    npk = n // 250
    drop_p = 0.05 if "lossy" in faults else 0.003
    for k in np.flatnonzero(rng.random(npk) < drop_p):
        keep[k * 250:(k + 1) * 250] = False
    caps.append(_cap("T1", "timing", y[keep][None, :], dict(freq_hz=40.0), faults, idx[keep], host[keep]))

    # skew: same 40 Hz tone on 2 channels, channel 2 sampled later by a multiplexer
    n = int(30 * fs)
    sk = 2e-3 if "skew" in faults else 50e-6                  # ASSUMED mux delay
    t = np.arange(n) / fs
    a = _adc(G * 0.5e-3 * np.sin(2 * np.pi * 40 * t), rng, faults)
    b = _adc(G * 0.5e-3 * np.sin(2 * np.pi * 40 * (t - sk)), rng, faults)
    caps.append(Capture("K1", "skew", fs, ["abd1", "abd2"], np.stack([a, b]), np.arange(n, dtype=np.int64),
                        dict(freq_hz=40.0), None, "simulated"))

    # gaps: 2 s induced dropout; "device_fill" firmware hides it by interpolating
    n = int(60 * fs)
    t = np.arange(n) / fs
    y = _adc(G * 0.5e-3 * np.sin(2 * np.pi * 10 * t), rng, faults)
    g0, g1 = int(30 * fs), int(32 * fs)
    sidx = np.arange(n, dtype=np.int64)
    if "device_fill" in faults:
        y[g0:g1] = np.round(np.linspace(y[g0 - 1], y[g1], g1 - g0) / LSB) * LSB
        caps.append(_cap("D1", "gaps", y[None, :], dict(induced_gap_s=2.0), faults, sidx))
    else:
        m = np.ones(n, bool)
        m[g0:g1] = False
        caps.append(_cap("D1", "gaps", y[m][None, :], dict(induced_gap_s=2.0), faults, sidx[m]))

    # saturation: 10 Hz tone, 5 s overdrive at t=10..15 s, then recovery
    tau = 4.0 if "slow_recovery" in faults else 0.15
    n = int(30 * fs)

    def vin(t):
        a = np.where((t >= 10) & (t < 15), 20e-3, 0.5e-3)
        return a * np.sin(2 * np.pi * 10 * t)

    y = _chain(vin, n, rng, faults, gain=G)
    tt = np.arange(n) / fs
    rec = np.where(tt >= 15, 1 - 0.9 * np.exp(-(tt - 15) / tau), 1.0)
    y = _adc(np.clip(y * rec, -P["fs_v"], P["fs_v"]), rng, faults)
    caps.append(_cap("S1", "saturation", y, dict(freq_hz=10.0, overdrive_s=[10.0, 15.0]), faults))

    # impedance: same 10 Hz tone through 1 / 10 / 100 / 500 kohm per leg
    kT4 = 4 * 1.38e-23 * 300
    for k, z in enumerate([1e3, 10e3, 100e3, 500e3]):
        e_th = np.sqrt(kT4 * 2 * z) * np.sqrt(fs / 2)          # both legs, white to Nyquist
        loss = 1.0 / (1 + 2 * z / (2e5 if "high_z" in faults else 1e9))   # ASSUMED input impedance
        y = _chain(lambda t: 200e-6 * np.sin(2 * np.pi * 10 * t) * loss, int(30 * fs), rng, faults)
        caps.append(_cap(f"Z{k + 1}", "impedance", _adc(y, rng, faults, e_th), dict(
            freq_hz=10.0, vpp_in=400e-6, z_source_ohm=z), faults))

    # open input
    n = int(30 * fs)
    if "open_undetected" in faults:
        y = _adc(np.zeros(n), rng, faults, 5e-6)
    else:
        y = np.full(n, P["fs_v"]) - rng.random(n) * 1e-6
    caps.append(_cap("O1", "open_input", np.clip(y, -P["fs_v"], P["fs_v"]), dict(), faults))

    # phantom ECG source: maternal-like ECG scaled to 1 mV, used for mains-in-situ, motion and R3 checks
    fr, truth = simulate(90.0, fs=fs, seed=seed + 1)
    ecg = fr.channels[0].data / np.abs(fr.channels[0].data).max()
    tt = np.arange(len(ecg)) / fs
    mains_pk = 1.0 if "mains" in faults else 0.002             # ASSUMED body-coupled common mode (V pk)
    mains_out = mains_pk * 10 ** (-P["cmrr_imb_db"] / 20) * np.sin(2 * np.pi * P["mains_hz"] * tt)
    y = _chain(lambda t: np.interp(t, tt, 200e-6 * ecg, left=0, right=0), len(ecg), rng, faults)
    y_m = _adc(y + G * mains_out, rng, faults)
    caps.append(_cap("M1", "mains", y_m, dict(setup="simulated 200 uV phantom QRS"), faults))

    # R3: reference ECG source at 1 mV with known beat times
    beats = truth.maternal_beats_s
    if "bad_ecg" in faults:
        keep_b = np.ones(len(beats), bool)
        keep_b[::3] = False
        ecg2 = np.zeros_like(ecg)
        from .simulator import _pulse_train
        ecg2 = _pulse_train(beats[keep_b], len(ecg), fs, "qrs")
    else:
        ecg2 = ecg
    y = _chain(lambda t: np.interp(t, tt, 1e-3 * ecg2, left=0, right=0), len(ecg), rng, faults)
    caps.append(_cap("E1", "ecg_fidelity", _adc(y, rng, faults), dict(true_beat_times_s=beats.tolist()), faults))

    # lead-off pins: electrode lifted at 20-30 s and 40-50 s
    n = int(60 * fs)
    tt = np.arange(n) / fs
    det = [[20.0, 30.0], [40.0, 50.0]]
    off = np.zeros(n, bool)
    for a, b in det:
        off |= (tt >= a + 0.2) & (tt < b)
    y = _adc(np.zeros(n), rng, faults, 20e-6)
    y[off] = P["fs_v"]
    flag = np.zeros(n) if "lo_dead" in faults else off.astype(float)
    c = _cap("L1", "lead_off", y, dict(detach_s=det), faults)
    c.aux = dict(lo_plus=flag, lo_minus=flag)
    caps.append(c)

    # on-body resting ECG (simulated stand-in for a person), 1 mV QRS, independent reference HR supplied
    fr2, tr2 = simulate(120.0, fs=fs, seed=seed + 7)
    e2 = fr2.channels[0].data / np.abs(fr2.channels[0].data).max()
    tb = np.arange(len(e2)) / fs
    noise_v = np.zeros(len(e2))
    if "dry_noisy" in faults:
        noise_v = 1.5e-3 * rng.standard_normal(len(e2)) + 3e-3 * np.sin(2 * np.pi * 0.3 * tb)
    y = _chain(lambda t: np.interp(t, tb, 1e-3 * e2 + noise_v, left=0, right=0), len(e2), rng, faults)
    ref_hr = round(60.0 / float(np.median(np.diff(tr2.maternal_beats_s))), 1)
    caps.append(_cap("B1", "onbody", _adc(y, rng, faults), dict(ref_hr_bpm=ref_hr), faults))

    # motion: rest 0-30 s, then four annotated movement epochs; ECG phantom 200 uV underneath
    n = int(120 * fs)
    tt = np.arange(n) / fs
    amp = 0.02 if "quiet_motion" in faults else 1.0
    art = np.zeros(n)
    for s, e, kind in [(40, 45, "tap"), (60, 70, "breath"), (80, 90, "torso"), (100, 115, "walk")]:
        m = (tt >= s) & (tt < e)
        if kind == "tap":
            art[m] += amp * 3e-3 * rng.standard_normal(m.sum()) * (rng.random(m.sum()) < 0.1)
        elif kind == "breath":
            art[m] += amp * 300e-6 * np.sin(2 * np.pi * 0.25 * tt[m])
        elif kind == "torso":
            art[m] += amp * 1.2e-3 * np.sin(2 * np.pi * 0.7 * tt[m]) + amp * 400e-6 * rng.standard_normal(m.sum())
        else:
            art[m] += amp * 800e-6 * np.sin(2 * np.pi * 1.8 * tt[m]) + amp * 500e-6 * rng.standard_normal(m.sum())
    ecg3 = np.interp(tt, np.arange(len(ecg)) / fs, ecg)
    y = _chain(lambda t: np.interp(t, tt, 200e-6 * ecg3 + art, left=0, right=0), n, rng, faults)
    caps.append(_cap("A1", "motion", _adc(y, rng, faults), dict(
        rest_s=[5, 30], epochs=[[40, 45, "cable tap"], [60, 70, "deep breath"], [80, 90, "torso flex"], [100, 115, "walking"]]),
        faults))

    meta = dict(
        run_id="selftest" + ("_" + "+".join(sorted(faults)) if faults else ""),
        provenance="simulated",
        note="ASSUMED front-end parameters for software self-test only; not the INA333 and not the board.",
        device=dict(device_id="sim", fw_version="sim", board_rev="sim", adc_part="sim", bench_date="n/a", operator="n/a"),
        adc=dict(fs_nominal=fs, lsb_v=LSB, full_scale_v=P["fs_v"], bits=P["bits"], units="counts", offset_counts=32768),
        nominal_gain=G, mains_hz=P["mains_hz"], datasheet_density_nv=P["en_nv"], injected_faults=sorted(faults))
    return meta, caps


def write_csv_run(outdir: str, meta: dict, caps: List[Capture]) -> str:
    """Write captures as counts CSVs + manifest.json, to test the real loader path."""
    import json
    import os
    os.makedirs(outdir, exist_ok=True)
    m = json.loads(json.dumps(meta))
    m["captures"] = []
    for c in caps:
        cols = ["sample_index"] + (["host_time_s"] if c.host_time_s is not None else []) + c.channels + list(c.aux)
        mat = [c.sample_index] + ([c.host_time_s] if c.host_time_s is not None else []) \
            + [np.round(c.data[i] / LSB) + 32768 for i in range(len(c.channels))] + [c.aux[k] for k in c.aux]
        fn = f"{c.cid}.csv"
        np.savetxt(os.path.join(outdir, fn), np.column_stack(mat), delimiter=",", header=",".join(cols), comments="",
                   fmt=["%d"] + (["%.6f"] if c.host_time_s is not None else []) + ["%d"] * len(c.channels) + ["%d"] * len(c.aux))
        m["captures"].append(dict(id=c.cid, test=c.test, file=fn, channels=c.channels, applied=c.applied,
                                  aux=list(c.aux)))
    p = os.path.join(outdir, "manifest.json")
    with open(p, "w") as f:
        json.dump(m, f, indent=1)
    return p
