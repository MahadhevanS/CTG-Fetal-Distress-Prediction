"""
Bench validation of the biopotential (ECG) channel.

Each analysis takes `Capture` objects (one logged run of the board under a known stimulus)
and returns `Result` rows: measured value, limit, PASS / FAIL / INFO / INCONCLUSIVE / NOT_RUN.
Limits come from `configs/ecg_validation_criteria.json`, each tagged with its basis (spec,
datasheet, or proposed-and-unconfirmed). Nothing here knows whether data are real: provenance is
carried on the run ("hardware" or "simulated") and every report is stamped with it. A run may
not mix the two.

Units: capture data are volts at the ADC input (counts * lsb_v). Input-referred values divide
by the MEASURED gain when a gain test is part of the run, else by `nominal_gain`; if neither is
known the input-referred criteria report NOT_RUN rather than assuming a gain.

Reuses `acquisition.channel_health` (flatline / clipping / mains) and
`separation.detect_maternal_reference` (beat picker) so the bench numbers and the pipeline agree.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import welch

from .acquisition import channel_health
from .separation import detect_maternal_reference
from .types import Channel, SensorFrame, SensorKind

PASS, FAIL, INFO, NOT_RUN, INCONCLUSIVE = "PASS", "FAIL", "INFO", "NOT_RUN", "INCONCLUSIVE"
DEFAULT_CRITERIA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "configs", "ecg_validation_criteria.json")


# ----------------------------------------------------------------------------- data model
@dataclass
class Capture:
    cid: str
    test: str
    fs: float
    channels: List[str]
    data: np.ndarray                       # (n_channels, n_samples), volts at the ADC input
    sample_index: np.ndarray               # int64 device counter, as logged (may have gaps/dups)
    applied: dict = field(default_factory=dict)
    host_time_s: Optional[np.ndarray] = None
    provenance: str = "hardware"
    aux: dict = field(default_factory=dict)   # extra per-sample columns (e.g. lo_plus, lo_minus), same length

    def ch(self, name: Optional[str] = None) -> int:
        name = name or self.applied.get("channel") or self.channels[0]
        return self.channels.index(name)

    def clean(self):
        """(t_s, data) sorted by sample_index, duplicates dropped; t is device time from sample_index."""
        idx, first = np.unique(self.sample_index, return_index=True)
        return (idx - idx[0]) / self.fs, self.data[:, first]

    def clean_aux(self, name: str) -> np.ndarray:
        _, first = np.unique(self.sample_index, return_index=True)
        return np.asarray(self.aux[name])[first]


@dataclass
class Result:
    cid: str
    test: str
    desc: str
    value: Optional[float]
    unit: str
    op: str
    limit: Optional[float]
    status: str
    basis: str
    note: str = ""
    capture: str = ""

    def row(self) -> dict:
        d = dict(self.__dict__)
        d["value"] = None if self.value is None or not np.isfinite(self.value) else float(self.value)
        return d


class Criteria:
    def __init__(self, path: str = DEFAULT_CRITERIA, overrides: Optional[dict] = None):
        with open(path) as f:
            j = json.load(f)
        self.params = j["params"]
        self.c = j["criteria"]
        for k, v in (overrides or {}).items():
            self.c[k]["limit"] = v

    def judge(self, key: str, test: str, value: Optional[float], note: str = "", capture: str = "",
              status: Optional[str] = None) -> Result:
        c = self.c[key]
        op, lim = c["op"], c["limit"]
        if status is None:
            if value is None or not np.isfinite(value):
                status, note = NOT_RUN, note or "no value could be computed"
            elif op == "info":
                status = INFO
            elif lim is None:
                status, note = NOT_RUN, "limit not set; owner to supply (configs/ecg_validation_criteria.json)"
            elif op == "<=":
                status = PASS if value <= lim else FAIL
            elif op == ">=":
                status = PASS if value >= lim else FAIL
            elif op == "abs<=":
                status = PASS if abs(value) <= lim else FAIL
            else:
                raise ValueError(op)
        return Result(key, test, c["desc"], value, c["unit"], op, lim, status, c["basis"], note, capture)


# ----------------------------------------------------------------------------- primitives
def sine_fit(t: np.ndarray, x: np.ndarray, f: float):
    """Least-squares x ~ A cos(2 pi f t - phi) + c. Returns (A, phi, c, residual_rms)."""
    w = 2 * np.pi * f * t
    M = np.stack([np.cos(w), np.sin(w), np.ones_like(w)], axis=1)
    (a, b, c), *_ = np.linalg.lstsq(M, x, rcond=None)
    res = x - M @ np.array([a, b, c])
    return float(np.hypot(a, b)), float(np.arctan2(b, a)), float(c), float(np.sqrt(np.mean(res ** 2)))


def _amp_sigma(resid_rms: float, n: int) -> float:
    """1-sigma uncertainty of a fitted sine amplitude in white noise."""
    return resid_rms * math.sqrt(2.0 / max(n, 1))


def _band_rms(x: np.ndarray, fs: float, lo: float, hi: float, skip_hz: Optional[float] = None):
    nper = int(min(len(x), max(4 * fs, 1024)))
    f, p = welch(x - x.mean(), fs=fs, nperseg=nper)
    m = (f >= lo) & (f <= min(hi, 0.45 * fs))
    if skip_hz is not None:
        m &= np.abs(f - skip_hz) > 1.0
    return float(np.sqrt(np.sum(p[m]) * (f[1] - f[0]))), f, p


def input_gain(caps: Sequence[Capture], measured: Optional[float], nominal: Optional[float]):
    g = measured if measured else nominal
    src = "measured" if measured else ("nominal" if nominal else None)
    return g, src


# ----------------------------------------------------------------------------- gain / linearity
def analyse_gain(caps: List[Capture], cr: Criteria, nominal_gain: Optional[float], full_scale_v: float):
    out, gains = [], []
    for c in caps:
        t, d = c.clean()
        i = c.ch()
        f, vpp = c.applied["freq_hz"], c.applied["vpp_in"]
        A, _, _, _ = sine_fit(t, d[i], f)
        gains.append(2 * A / vpp)
    if len(gains) < 3:
        return out, None
    g = float(np.median(gains))
    nl = max(abs(x / g - 1) for x in gains) * 100
    out.append(cr.judge("G.nonlinearity", "gain", nl, f"{len(gains)} levels, gain {g:.2f} V/V"))
    if nominal_gain:
        out.append(cr.judge("G.gain_error", "gain", (g / nominal_gain - 1) * 100,
                            f"measured {g:.2f}, nominal {nominal_gain:g}"))
    else:
        out.append(cr.judge("G.gain_error", "gain", None, "nominal_gain not given in manifest"))
    if full_scale_v:
        out.append(cr.judge("G.fs_range_in", "gain", 1e3 * full_scale_v / g, "ADC full scale / measured gain"))
    return out, g


def analyse_freq_response(caps: List[Capture], cr: Criteria):
    out, pts = [], []
    for c in caps:
        t, d = c.clean()
        f = c.applied["freq_hz"]
        fa = abs(f - c.fs * round(f / c.fs))                   # alias frequency if f > fs/2
        A, _, _, _ = sine_fit(t, d[c.ch()], fa)
        pts.append((f, fa, 2 * A / c.applied["vpp_in"], f > c.fs / 2))
    inb = [p for p in pts if not p[3]]
    if len(inb) < 4:
        return out
    inb.sort()
    f = np.array([p[0] for p in inb])
    g = np.array([p[2] for p in inb])
    ref = np.median(g[(f >= 10) & (f <= 30)]) if np.any((f >= 10) & (f <= 30)) else g.max()
    db = 20 * np.log10(g / ref)
    lo, hi = cr.params["passband_lo_hz"], cr.params["passband_hi_hz"]
    m = (f >= lo) & (f <= min(hi, 0.4 * caps[0].fs))
    out.append(cr.judge("F.passband", "freq_response", float(np.max(np.abs(db[m]))) if m.any() else None,
                        f"{m.sum()} tones in {lo:g}-{hi:g} Hz, reference = median gain 10-30 Hz"))
    below = np.flatnonzero(db < -3)
    hp = None
    if len(below):
        k = below[below < np.argmax(db >= -3)] if np.any(db >= -3) else below
        if len(k):
            j = k.max()
            hp = float(np.interp(-3, [db[j], db[j + 1]], [f[j], f[j + 1]])) if j + 1 < len(f) else None
    elif f[0] <= 0.5:
        hp = float(f[0])                                       # flat down to lowest tone tested
    note = "" if hp is not None else f"lowest tone {f[0]:g} Hz is already below -3 dB or no tone below corner"
    out.append(cr.judge("F.hp_corner", "freq_response", hp, note))
    for p in pts:
        if p[3]:
            rej = -20 * np.log10(max(p[2], 1e-9) / ref)
            out.append(cr.judge("F.alias_rejection", "freq_response", float(rej),
                                f"tone {p[0]:g} Hz aliases to {p[1]:g} Hz"))
    return out


# ----------------------------------------------------------------------------- noise floor
def analyse_noise(c: Capture, cr: Criteria, gain: Optional[float], gsrc: Optional[str],
                  lsb_v: Optional[float], datasheet_nv: Optional[float], mains_hz: float):
    out = []
    t, d = c.clean()
    x = d[c.ch()]
    if not gain:
        for k in ("N.irn_rms", "N.irn_pp", "N.floor_density", "N.lsb_in"):
            out.append(cr.judge(k, "noise", None, "no measured or nominal gain: not assuming one", c.cid))
        return out
    p = cr.params
    rms, f, psd = _band_rms(x, c.fs, p["band_lo_hz"], p["band_hi_hz"])
    irn = rms / gain
    out.append(cr.judge("N.irn_rms", "noise", irn * 1e6, f"gain {gsrc} {gain:.1f}; {len(x) / c.fs:.0f} s", c.cid))
    out.append(cr.judge("N.irn_pp", "noise", 6.6 * irn * 1e6, "6.6 sigma, Gaussian assumption", c.cid))
    m = (f >= 20) & (f <= min(100, 0.45 * c.fs)) & (np.abs(f - mains_hz) > 2)
    dens = float(np.sqrt(np.median(psd[m]))) / gain * 1e9 if m.any() else None
    out.append(cr.judge("N.floor_density", "noise", dens, "median PSD 20-100 Hz excluding mains", c.cid))
    if datasheet_nv and dens:
        out.append(cr.judge("N.vs_datasheet", "noise", dens / datasheet_nv,
                            "whole chain incl. ADC vs part datasheet; source resistance adds thermal noise", c.cid))
    else:
        out.append(cr.judge("N.vs_datasheet", "noise", None, "datasheet_density_nv not given", c.cid))
    out.append(cr.judge("N.lsb_in", "noise", (lsb_v / gain) * 1e6 if lsb_v else None,
                        "ADC lsb_v not given" if not lsb_v else "", c.cid))
    return out


# ----------------------------------------------------------------------------- CMRR / mains
def analyse_cmrr(caps: List[Capture], cr: Criteria, gain: Optional[float]):
    out = []
    for c in caps:
        t, d = c.clean()
        x = d[c.ch()]
        f, vcm = c.applied["freq_hz"], c.applied["vcm_vpp"]
        imb = float(c.applied.get("imbalance_ohm", 0.0))
        key = "C.cmrr_imbalanced" if imb > 0 else "C.cmrr_balanced"
        if not gain:
            out.append(cr.judge(key, "cmrr", None, "no gain: CMRR = Gd/Gcm needs Gd", c.cid))
            continue
        A, _, _, rr = sine_fit(t, x, f)
        gcm = 2 * A / vcm
        sig = _amp_sigma(rr, len(x))
        gcm_hi = 2 * (A + 3 * sig) / vcm
        cmrr = 20 * np.log10(gain / gcm)
        floor_lb = 20 * np.log10(gain / gcm_hi)
        res = cr.judge(key, "cmrr", float(cmrr), f"imbalance {imb:g} ohm, f {f:g} Hz, Vcm {vcm:g} Vpp", c.cid)
        if A < 3 * sig:                                        # output not distinguishable from noise
            res = cr.judge(key, "cmrr", float(floor_lb),
                           f"LOWER BOUND: output at {f:g} Hz is within 3 sigma of the noise floor", c.cid,
                           status=PASS if floor_lb >= (cr.c[key]["limit"] or 0) else INCONCLUSIVE)
        out.append(res)
    return out


def analyse_mains_in_situ(c: Capture, cr: Criteria, gain: Optional[float], mains_hz: float,
                          full_scale_v: float):
    t, d = c.clean()
    x = d[c.ch()]
    h = channel_health(c.channels[c.ch()], x, c.fs, mains_hz, full_scale_v)
    out = [cr.judge("M.mains_ratio", "mains", h.mains_ratio, c.applied.get("setup", ""), c.cid)]
    A, *_ = sine_fit(t, x, mains_hz)
    out.append(cr.judge("M.mains_amp", "mains", A / gain * 1e6 if gain else None,
                        "" if gain else "no gain", c.cid))
    return out


# ----------------------------------------------------------------------------- timing
def _gap_stats(sidx: np.ndarray, fs: float):
    d = np.diff(sidx)
    viol = int(np.sum(d <= 0))
    expected = int(sidx.max() - sidx.min() + 1)
    got = len(np.unique(sidx))
    lost = expected - got
    gaps = d[d > 1] - 1
    return viol, lost / expected, (gaps.max() / fs if len(gaps) else 0.0), lost, expected


def analyse_timing(c: Capture, cr: Criteria, declared_fs: float):
    out = []
    viol, lost_frac, longest, lost, expected = _gap_stats(c.sample_index, c.fs)
    out.append(cr.judge("R2.fs_declared", "timing", declared_fs, "from header/manifest", c.cid))
    out.append(cr.judge("R1.index_monotone", "timing", viol, "", c.cid))
    out.append(cr.judge("R6.lost_frac", "timing", lost_frac,
                        f"{lost} of {expected} samples over {expected / c.fs:.0f} s", c.cid))
    out.append(cr.judge("R6.longest_gap", "timing", longest, "", c.cid))
    if c.host_time_s is not None and len(c.host_time_s) > 20:
        u, first = np.unique(c.sample_index, return_index=True)
        ht = c.host_time_s[first]
        if ht[-1] - ht[0] >= 60.0:
            slope = np.polyfit(u - u[0], ht - ht[0], 1)[0]     # s per sample
            rate = 1.0 / slope
            out.append(cr.judge("R2.fs_effective", "timing", float(rate), "slope of host time vs sample_index", c.cid))
            out.append(cr.judge("R10.clock_host_ppm", "timing", float((rate / declared_fs - 1) * 1e6),
                                "host arrival times are bursty; needs a long run (>=5 min recommended)", c.cid))
        else:
            out.append(cr.judge("R10.clock_host_ppm", "timing", None, "host-time span < 60 s", c.cid))
    else:
        out.append(cr.judge("R10.clock_host_ppm", "timing", None, "no host_time_s column", c.cid))
    f0 = c.applied.get("freq_hz")
    if f0:
        t, d = c.clean()
        x = d[c.ch()]
        win = int(1.0 * c.fs)
        ph, tc, noise = [], [], []
        for a in range(0, len(x) - win, win):
            A, phi, _, rr = sine_fit(t[a:a + win], x[a:a + win], f0)
            ph.append(phi)
            tc.append(t[a:a + win].mean())
            noise.append(rr / (A * math.sqrt(win / 2)))
        if len(ph) >= 10:
            ph = np.unwrap(ph)
            k, b = np.polyfit(tc, ph, 1)
            f_meas = f0 + k / (2 * np.pi)
            ppm = (f_meas / f0 - 1) * 1e6                      # device-time tone frequency vs nominal
            out.append(cr.judge("T.clock_gen_ppm", "timing", float(ppm),
                                f"only meaningful to ~{cr.params['generator_ppm']:g} ppm generator accuracy", c.cid))
            wander = np.sqrt(np.mean((ph - (k * np.array(tc) + b)) ** 2)) / (2 * np.pi * f0) * 1e3
            floor = np.sqrt(np.mean(np.square(noise))) / (2 * np.pi * f0) * 1e3
            out.append(cr.judge("T.phase_wander", "timing", float(wander),
                                f"1 s windows; additive-noise floor of this estimate {floor:.4f} ms. "
                                "Does NOT measure sample-to-sample aperture jitter", c.cid))
        else:
            out.append(cr.judge("T.phase_wander", "timing", None, "< 10 s of tone", c.cid))
    return out


def analyse_skew(c: Capture, cr: Criteria):
    t, d = c.clean()
    f = c.applied["freq_hz"]
    ph = [sine_fit(t, d[i], f)[1] for i in range(len(c.channels))]
    rel = [(((p - ph[0]) + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi * f) * 1e3 for p in ph]
    worst = max(rel, key=abs)
    return [cr.judge("R1.channel_skew", "skew", float(worst),
                     "ch lag vs first channel (ms): " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(c.channels, rel)),
                     c.cid)]


# ----------------------------------------------------------------------------- gaps / fill
def _fill_runs(x: np.ndarray, rail: float, tol: float, min_len: int = 10) -> int:
    """Count runs of >= min_len samples whose 2nd difference is within `tol` (one ADC LSB):
    a linear ramp or a held value, i.e. device-side fill. Rail-stuck samples are excluded.
    Use a stimulus with several LSB of noise or a tone, else a quiet flat input looks like a hold."""
    d2 = np.abs(np.diff(x, 2))
    flat = (d2 <= tol) & ~(np.abs(x[1:-1]) >= 0.98 * rail if rail else False)
    runs, n = 0, 0
    for v in flat:
        n = n + 1 if v else 0
        if n == min_len:
            runs += 1
    return runs


def analyse_gaps(c: Capture, cr: Criteria, full_scale_v: float, lsb_v: Optional[float]):
    out = []
    ig = c.applied.get("induced_gap_s")
    _, lost_frac, longest, lost, expected = _gap_stats(c.sample_index, c.fs)
    if ig:
        out.append(cr.judge("R6.gap_visible", "gaps", min(lost / (ig * c.fs), 1.0) if ig else None,
                            f"induced {ig:g} s, counter shows {lost / c.fs:.2f} s lost", c.cid))
    t, d = c.clean()
    out.append(cr.judge("R6.no_device_fill", "gaps", _fill_runs(d[c.ch()], full_scale_v, 1.01 * (lsb_v or 1e-9)),
                        "runs of >=10 samples with |2nd difference| <= 1 LSB, outside the rails", c.cid))
    return out


# ----------------------------------------------------------------------------- saturation
def analyse_saturation(c: Capture, cr: Criteria, gain: Optional[float], full_scale_v: float):
    out = []
    a, b = c.applied["overdrive_s"]
    f = c.applied["freq_hz"]
    t, d = c.clean()
    x = d[c.ch()]
    if not full_scale_v:
        return [cr.judge("S.reaches_rail", "saturation", None, "adc.full_scale_v not given", c.cid)]
    m = (t >= a) & (t < b)
    at_rail = float(np.mean(np.abs(x[m]) >= 0.98 * full_scale_v)) if m.any() else None
    out.append(cr.judge("S.reaches_rail", "saturation", at_rail,
                        "fraction of overdrive-window samples within 2 % of full scale", c.cid))
    pre = (t >= max(0, a - 3)) & (t < a - 0.2)
    if pre.sum() > 50:
        A0, *_ = sine_fit(t[pre], x[pre], f)
        win = int(0.2 * c.fs)
        rec = None
        i0 = int(np.searchsorted(t, b))
        ok_since = None
        for s in range(i0, len(x) - win, max(1, win // 4)):
            A, *_ = sine_fit(t[s:s + win], x[s:s + win], f)
            good = abs(A / A0 - 1) <= 0.10
            if good and ok_since is None:
                ok_since = t[s] - b
            if not good:
                ok_since = None
        rec = ok_since
        out.append(cr.judge("S.recovery", "saturation", rec,
                            "never settled within the capture" if rec is None else "0.2 s window amplitude vs pre-event", c.cid))
    n_end = (t < a - 0.2) | (t >= b + 5.0)
    out.append(cr.judge("S.clip_normal", "saturation", float(np.mean(np.abs(x[n_end]) >= 0.999 * full_scale_v)),
                        "outside overdrive window", c.cid))
    return out


# ----------------------------------------------------------------------------- electrode impedance
def analyse_impedance(caps: List[Capture], cr: Criteria, gain: Optional[float], mains_hz: float,
                      full_scale_v: float):
    """Same tone through series source impedance Z in each leg (and optional imbalance)."""
    out, rows = [], []
    for c in caps:
        t, d = c.clean()
        x = d[c.ch()]
        f = c.applied["freq_hz"]
        A, phi, off, rr = sine_fit(t, x, f)
        res = x - (A * np.cos(2 * np.pi * f * t - phi) + off)
        nb, *_ = _band_rms(res, c.fs, cr.params["band_lo_hz"], cr.params["band_hi_hz"])
        rows.append((float(c.applied.get("z_source_ohm", 0.0)), c, 2 * A / c.applied["vpp_in"], nb))
    rows.sort(key=lambda r: r[0])
    base, zs = rows[0], cr.params["z_source_spec_ohm"]
    spec = [r for r in rows if abs(r[0] - zs) < 1e-6]
    tbl = "; ".join(f"{r[0] / 1e3:g}k: gain {20 * np.log10(r[2] / base[2]):+.2f} dB"
                    + (f", noise {r[3] / gain * 1e6:.2f} uV" if gain else "") for r in rows)
    if spec:
        r = spec[0]
        out.append(cr.judge("Z.gain_vs_z", "impedance", float(20 * np.log10(r[2] / base[2])),
                            f"{zs / 1e3:g} kohm per leg vs {base[0] / 1e3:g} kohm | all: {tbl}", r[1].cid))
        out.append(cr.judge("Z.noise_vs_z", "impedance", float(r[3] / gain * 1e6) if gain else None,
                            "tone removed, 0.5-100 Hz, input-referred" if gain else "no gain", r[1].cid))
    else:
        out.append(cr.judge("Z.gain_vs_z", "impedance", None, f"no capture at z_source_ohm={zs:g}"))
        out.append(cr.judge("Z.noise_vs_z", "impedance", None, f"no capture at z_source_ohm={zs:g}"))
    return out


def analyse_open_input(c: Capture, cr: Criteria, mains_hz: float, full_scale_v: float):
    t, d = c.clean()
    h = channel_health(c.channels[c.ch()], d[c.ch()], c.fs, mains_hz, full_scale_v)
    return [cr.judge("Z.open_detected", "impedance", 1.0 if h.warnings else 0.0,
                     "; ".join(h.warnings) or "health check raised nothing for an open input", c.cid)]


# ----------------------------------------------------------------------------- lead-off flag
def analyse_lead_off(c: Capture, cr: Criteria):
    """Board's lead-off pins (AD8232 LO+/LO-) against known electrode-detach epochs.
    applied.detach_s = [[start_s, end_s], ...] (seconds from capture start, electrode physically lifted)."""
    t, _ = c.clean()
    flag = np.zeros(len(t), bool)
    for k in ("lo_plus", "lo_minus"):
        if k in c.aux:
            flag |= c.clean_aux(k) > 0.5
    ep = c.applied["detach_s"]
    hit = [float(flag[(t >= a + 1.0) & (t < b)].mean()) >= 0.9 for a, b in ep]
    att = np.ones(len(t), bool)
    for a, b in ep:
        att &= ~((t >= a - 1.0) & (t < b + 1.0))
    return [cr.judge("LO.flag_hit", "lead_off", float(np.mean(hit)),
                     f"{len(ep)} detach epochs; flag high >= 90 % of the time from 1 s after lift", c.cid),
            cr.judge("LO.false_alarm", "lead_off", float(flag[att].mean()) if att.any() else None,
                     "flag high while electrodes attached", c.cid)]


# ----------------------------------------------------------------------------- on-body ECG quality
def analyse_onbody(c: Capture, cr: Criteria, gain: Optional[float]):
    """Resting on-body ECG: does the channel give usable beats? Reference HR (applied.ref_hr_bpm) comes from an
    independent source (pulse oximeter / chest strap / counted pulse); the script cannot supply it."""
    from .separation import _bandpass
    t, d = c.clean()
    x = d[c.ch()]
    fr = SensorFrame(fs=c.fs, channels=[Channel("ref", SensorKind.MATERNAL_ECG, x)])
    beats = detect_maternal_reference(fr).beat_times_s
    out = []
    rr = np.diff(beats)
    hr = 60.0 / np.median(rr) if len(rr) > 3 else None
    ref = c.applied.get("ref_hr_bpm")
    out.append(cr.judge("B.hr_error", "onbody", float(hr - ref) if (hr and ref) else None,
                        f"detected {hr:.1f} bpm, reference {ref}" if (hr and ref) else
                        "no ref_hr_bpm (independent reference) supplied" if not ref else "too few beats", c.cid))
    dur = t[-1]
    nwin, good = int(dur // 10), 0
    for w in range(nwin):
        b = beats[(beats >= 10 * w) & (beats < 10 * (w + 1))]
        r = np.diff(b)
        good += int(len(b) >= 5 and np.all((r > 0.4) & (r < 1.5)))
    out.append(cr.judge("B.coverage", "onbody", good / nwin if nwin else None,
                        f"{good} of {nwin} 10 s windows with >=5 beats and every RR in 0.4-1.5 s", c.cid))
    if len(beats) > 5:
        f = _bandpass(x, c.fs, 5.0, min(40.0, 0.4 * c.fs))
        amp = [np.ptp(f[max(0, int((b - 0.05) * c.fs)):int((b + 0.05) * c.fs) + 1]) for b in beats]
        away = np.ones(len(f), bool)
        for b in beats:
            away[max(0, int((b - 0.15) * c.fs)):int((b + 0.15) * c.fs)] = False
        sig = float(np.std(f[away])) if away.any() else np.nan
        snr = 20 * np.log10(np.median(amp) / (6.6 * sig)) if sig > 0 else None
        out.append(cr.judge("B.qrs_snr", "onbody", float(snr) if snr is not None else None,
                            f"median QRS pp / noise pp (6.6 sigma, 5-40 Hz, away from beats); QRS pp "
                            f"{np.median(amp) / gain * 1e6:.0f} uV input-referred" if gain else
                            "median QRS pp / noise pp (6.6 sigma, 5-40 Hz, away from beats)", c.cid))
        out.append(cr.judge("B.rr_cv", "onbody", float(np.std(rr) / np.mean(rr)),
                            "RR variability incl. real HRV and missed/extra beats", c.cid))
    return out


# ----------------------------------------------------------------------------- motion
def analyse_motion(c: Capture, cr: Criteria, gain: Optional[float]):
    t, d = c.clean()
    x = d[c.ch()]
    ra, rb = c.applied["rest_s"]
    sec = int(c.fs)
    n = len(x) // sec
    rms = np.sqrt(np.mean(x[:n * sec].reshape(n, sec) ** 2, axis=1))
    rest = rms[int(ra):int(rb)]
    r0 = float(np.median(rest))
    hit, worst, exc = [], [], []
    from scipy.signal import butter, sosfiltfilt
    base = sosfiltfilt(butter(2, 1.0, btype="low", fs=c.fs, output="sos"), x)
    base0 = np.median(base[int(ra * c.fs):int(rb * c.fs)])
    for s, e, lab in c.applied["epochs"]:
        seg = rms[int(s):int(e)]
        peak = float(seg.max())
        hit.append(peak >= 5 * r0)
        worst.append(peak / r0)
        exc.append(np.max(np.abs(base[int(s * c.fs):int(e * c.fs)] - base0)))
    inref = (1e6 / gain) if gain else None
    return [cr.judge("A.motion_detectable", "motion", float(np.mean(hit)), f"{len(hit)} epochs", c.cid),
            cr.judge("A.motion_ratio", "motion", float(max(worst)),
                     "; ".join(f"{e[2]} x{w:.1f}" for e, w in zip(c.applied["epochs"], worst)), c.cid),
            cr.judge("A.baseline_excursion", "motion", float(max(exc) * inref) if inref else None,
                     "input-referred, <1 Hz component" if inref else "no gain", c.cid)]


# ----------------------------------------------------------------------------- ECG fidelity (R3)
def analyse_ecg_fidelity(c: Capture, cr: Criteria):
    t, d = c.clean()
    x = d[c.ch()]
    fr = SensorFrame(fs=c.fs, channels=[Channel("ref", SensorKind.MATERNAL_ECG, x)])
    det = detect_maternal_reference(fr).beat_times_s
    truth = np.asarray(c.applied["true_beat_times_s"], float) if "true_beat_times_s" in c.applied else None
    out = []
    if truth is not None and len(truth) > 3:
        hr_true = 60.0 / np.median(np.diff(truth))
        hr_det = 60.0 / np.median(np.diff(det)) if len(det) > 3 else np.nan
        tol = 0.05
        err = np.array([np.min(np.abs(det - b)) if len(det) else np.inf for b in truth])
        found = err < tol
        out.append(cr.judge("E.hr_error", "ecg_fidelity", float(hr_det - hr_true),
                            f"true {hr_true:.1f} bpm (median RR), detected {hr_det:.1f}", c.cid))
        out.append(cr.judge("E.beat_sensitivity", "ecg_fidelity", float(found.mean()),
                            f"{found.sum()} of {len(truth)} true beats within 50 ms", c.cid))
        out.append(cr.judge("E.beat_time_error", "ecg_fidelity",
                            float(np.median(err[found]) * 1e3) if found.any() else None,
                            "includes constant offset between the stimulus marker and the detector's peak definition; "
                            "report the offset separately if it matters", c.cid))
    else:
        for k in ("E.hr_error", "E.beat_sensitivity", "E.beat_time_error"):
            out.append(cr.judge(k, "ecg_fidelity", None, "true_beat_times_s not supplied for this capture", c.cid))
    return out


# ----------------------------------------------------------------------------- orchestration
@dataclass
class RunReport:
    run_id: str
    provenance: str
    meta: dict
    results: List[Result]
    gain_used: Optional[float] = None
    gain_source: Optional[str] = None

    def summary(self) -> Dict[str, int]:
        s: Dict[str, int] = {}
        for r in self.results:
            s[r.status] = s.get(r.status, 0) + 1
        return s

    @property
    def verdict(self) -> str:
        s = self.summary()
        if s.get(FAIL):
            return "FAIL"
        if s.get(NOT_RUN) or s.get(INCONCLUSIVE):
            return "INCOMPLETE"
        return "PASS"


REQUIRED_HW_META = ("device_id", "fw_version", "board_rev", "adc_part", "bench_date", "operator")


def check_provenance(meta: dict, caps: Sequence[Capture]) -> str:
    prov = meta.get("provenance")
    if prov not in ("hardware", "simulated"):
        raise ValueError("manifest provenance must be 'hardware' or 'simulated'")
    if any(c.provenance != prov for c in caps):
        raise ValueError("captures with different provenance in one run: simulated and hardware data "
                         "must never be mixed in a report")
    if prov == "hardware":
        dev = meta.get("device", {})
        miss = [k for k in REQUIRED_HW_META if not str(dev.get(k, "")).strip()]
        sim_like = [k for k in REQUIRED_HW_META if str(dev.get(k, "")).lower().startswith("sim")]
        if miss or sim_like:
            raise ValueError(f"hardware run needs real device fields; missing/placeholder: {miss + sim_like}. "
                             "Ask the bench owner; do not fill these in.")
    return prov


def run_validation(meta: dict, caps: List[Capture], cr: Optional[Criteria] = None) -> RunReport:
    cr = cr or Criteria()
    prov = check_provenance(meta, caps)
    adc = meta.get("adc", {})
    fs_dec = float(adc.get("fs_nominal") or caps[0].fs)
    fsv = float(adc.get("full_scale_v") or 0.0)
    lsb = adc.get("lsb_v")
    mains = float(meta.get("mains_hz", 50.0))
    nominal = meta.get("nominal_gain")
    by: Dict[str, List[Capture]] = {}
    for c in caps:
        by.setdefault(c.test, []).append(c)
    res: List[Result] = []
    gain = None
    if "gain" in by:
        r, gain = analyse_gain(by["gain"], cr, nominal, fsv)
        res += r
    g, gsrc = input_gain(caps, gain, nominal)
    if "freq_response" in by:
        res += analyse_freq_response(by["freq_response"], cr)
    for c in by.get("noise", []):
        res += analyse_noise(c, cr, g, gsrc, lsb, meta.get("datasheet_density_nv"), mains)
    if "cmrr" in by:
        res += analyse_cmrr(by["cmrr"], cr, g)
    for c in by.get("mains", []):
        res += analyse_mains_in_situ(c, cr, g, mains, fsv)
    for c in by.get("timing", []):
        res += analyse_timing(c, cr, fs_dec)
    for c in by.get("skew", []):
        res += analyse_skew(c, cr)
    for c in by.get("gaps", []):
        res += analyse_gaps(c, cr, fsv, lsb)
    for c in by.get("saturation", []):
        res += analyse_saturation(c, cr, g, fsv)
    if "impedance" in by:
        res += analyse_impedance(by["impedance"], cr, g, mains, fsv)
    for c in by.get("open_input", []):
        res += analyse_open_input(c, cr, mains, fsv)
    for c in by.get("motion", []):
        res += analyse_motion(c, cr, g)
    for c in by.get("ecg_fidelity", []):
        res += analyse_ecg_fidelity(c, cr)
    for c in by.get("lead_off", []):
        res += analyse_lead_off(c, cr)
    for c in by.get("onbody", []):
        res += analyse_onbody(c, cr, g)
    return RunReport(meta.get("run_id", "run"), prov, meta, res, g, gsrc)


# ----------------------------------------------------------------------------- reporting
def render_markdown(rep: RunReport) -> str:
    banner = ("**SIMULATED DATA - these are software self-test numbers, NOT hardware results. "
              "They say nothing about the board.**" if rep.provenance == "simulated" else
              "Hardware run. Limits marked 'proposed' have not been confirmed by the hardware owner.")
    L = [f"# ECG channel validation - {rep.run_id}  [{rep.provenance.upper()}]", "", banner, "",
         f"Verdict: **{rep.verdict}**   counts: {rep.summary()}",
         f"Gain used for input-referred values: {rep.gain_used and round(rep.gain_used, 2)} ({rep.gain_source})", ""]
    if rep.provenance == "hardware":
        L += ["Device: " + ", ".join(f"{k}={v}" for k, v in rep.meta.get("device", {}).items()), ""]
    L += ["| Criterion | Test | Measured | Limit | Status | Basis | Note |", "|---|---|---|---|---|---|---|"]
    for r in rep.results:
        v = "-" if r.value is None or not np.isfinite(r.value) else f"{r.value:.4g} {r.unit}"
        lim = "-" if r.limit is None or r.op == "info" else f"{r.op} {r.limit:g}"
        L.append(f"| {r.cid} | {r.test} | {v} | {lim} | **{r.status}** | {r.basis} | {r.note} |")
    return "\n".join(L) + "\n"


def write_report(rep: RunReport, outdir: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    tag = "SIMULATED_" if rep.provenance == "simulated" else ""
    base = os.path.join(outdir, f"{tag}{rep.run_id}")
    with open(base + ".md", "w") as f:
        f.write(render_markdown(rep))
    with open(base + ".json", "w") as f:
        json.dump(dict(run_id=rep.run_id, provenance=rep.provenance, verdict=rep.verdict,
                       summary=rep.summary(), meta=rep.meta, gain_used=rep.gain_used,
                       results=[r.row() for r in rep.results]), f, indent=1)
    return base


# ----------------------------------------------------------------------------- CSV / manifest loading
def load_capture_csv(path: str, spec: dict, adc: dict, fs: float, provenance: str) -> Capture:
    """CSV with header. Needs `sample_index` and one column per channel; optional `host_time_s`.
    Values are ADC counts unless adc.units == 'volts'; counts -> volts uses adc.lsb_v and adc.offset_counts."""
    arr = np.genfromtxt(path, delimiter=",", names=True)
    names = list(arr.dtype.names)
    if "sample_index" not in names:
        raise ValueError(f"{path}: no sample_index column (the firmware contract needs the device counter)")
    chans = spec.get("channels") or [n for n in names if n not in ("sample_index", "host_time_s", "seq", "lo_plus", "lo_minus")]
    data = np.stack([np.asarray(arr[n], float) for n in chans])
    if adc.get("units", "counts") == "counts":
        if not adc.get("lsb_v"):
            raise ValueError("adc.lsb_v required to convert counts to volts")
        data = (data - float(adc.get("offset_counts", 0))) * float(adc["lsb_v"])
    ht = np.asarray(arr["host_time_s"], float) if "host_time_s" in names else None
    aux = {k: np.asarray(arr[k], float) for k in spec.get("aux", [])}
    return Capture(spec["id"], spec["test"], fs, chans, data, np.asarray(arr["sample_index"], np.int64),
                   spec.get("applied", {}), ht, provenance, aux)


def load_manifest(path: str):
    with open(path) as f:
        meta = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    fs = float(meta["adc"]["fs_nominal"])
    caps = [load_capture_csv(os.path.join(base, s["file"]), s, meta["adc"], fs, meta["provenance"])
            for s in meta["captures"]]
    return meta, caps
