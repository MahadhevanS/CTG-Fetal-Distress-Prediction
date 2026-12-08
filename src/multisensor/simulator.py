"""
Synthetic multi-sensor recordings, for developing the pipeline BEFORE the
hardware exists (and for tests with known ground truth).

This is a deliberately simple generative model -- beat trains with a
Gaussian QRS-like or pulse-like shape, mixed into several abdominal channels
at different gains, plus noise, baseline wander and injectable faults. It is
NOT a physiological simulator and must not be used to estimate real-world
accuracy. Its purpose is to check that each stage does what it claims:
the maternal reference removes maternal interference, bad channels are
dropped, and so on.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .types import Channel, SensorFrame, SensorKind

OUT_FS = 4.0


@dataclass
class SimTruth:
    fhr_4hz: np.ndarray
    mhr_4hz: np.ndarray
    fetal_beats_s: np.ndarray
    maternal_beats_s: np.ndarray


@dataclass
class Fault:
    channel: str
    start_s: float
    end_s: float
    kind: str = "dropout"            # dropout | motion | saturate


def _beats_from_hr(hr_fn_bpm: np.ndarray, grid_fs: float, rng, jitter: float = 0.0):
    """Integrate an HR trace (bpm on a grid) into beat times (s)."""
    t, beats = 0.0, []
    n = len(hr_fn_bpm)
    dur = n / grid_fs
    while t < dur:
        hr = hr_fn_bpm[min(int(t * grid_fs), n - 1)]
        t += 60.0 / max(hr, 30.0) * (1.0 + jitter * rng.standard_normal())
        beats.append(t)
    return np.array([b for b in beats if b < dur])


def _pulse_train(beats: np.ndarray, n: int, fs: float, shape: str,
                 delay_s: float = 0.0) -> np.ndarray:
    x = np.zeros(n)
    if shape == "qrs":               # narrow biphasic-ish spike (~25 ms)
        sig, tw = 0.008, 0.06
    else:                            # piezo pulse: slower damped bump (~60 ms)
        sig, tw = 0.025, 0.2
    idx = (np.arange(int(-tw * fs), int(tw * fs) + 1) / fs)
    if shape == "qrs":
        k = -idx / sig**2 * np.exp(-idx**2 / (2 * sig**2))   # derivative-of-Gaussian
        k /= np.abs(k).max()
    else:
        k = np.exp(-idx**2 / (2 * sig**2)) * np.cos(2 * np.pi * 12 * idx)
        k /= np.abs(k).max()
    for b in beats + delay_s:
        c = int(round(b * fs))
        lo, hi = c + int(-tw * fs), c + int(tw * fs) + 1
        if lo < 0 or hi > n:
            continue
        x[lo:hi] += k
    return x


def make_fetal_hr(duration_s: float, rng, baseline: float = 140.0,
                  contraction_period_s: float = 180.0,
                  decel_depth: float = 0.0,
                  brady: Optional[Tuple[float, float, float]] = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (fhr_4hz, uc_4hz). decel_depth>0 adds late decels after each contraction."""
    n = int(duration_s * OUT_FS)
    t = np.arange(n) / OUT_FS
    slow = np.convolve(rng.standard_normal(n), np.ones(40) / 40, mode="same")
    fhr = baseline + 6.0 * slow / max(slow.std(), 1e-6) + 2.0 * rng.standard_normal(n) * 0.3
    uc = np.zeros(n)
    c = contraction_period_s * 0.5
    while c < duration_s - 30:
        shape = np.exp(-0.5 * ((t - c) / 25.0) ** 2)
        uc += 60.0 * shape
        if decel_depth > 0:
            late = np.exp(-0.5 * ((t - (c + 25.0)) / 18.0) ** 2)
            fhr -= decel_depth * late
        c += contraction_period_s
    uc += 3.0 * rng.standard_normal(n) * 0.3
    if brady is not None:                      # sustained bradycardia, 30 s ramps
        a, b, bpm = brady
        w = np.clip(np.minimum(t - a, b - t) / 30.0, 0.0, 1.0)
        fhr = (1 - w) * fhr + w * (bpm + 1.5 * rng.standard_normal(n))
    return np.clip(fhr, 60, 210), uc


def simulate(duration_s: float = 600.0, fs: float = 250.0, seed: int = 0,
             baseline: float = 140.0, maternal_hr: float = 82.0,
             decel_depth: float = 0.0, n_piezo: int = 2, n_electrode: int = 2,
             faults: Optional[List[Fault]] = None,
             reference: str = "ecg",
             fetal_snr: float = 1.0,
             brady: Optional[Tuple[float, float, float]] = None) -> Tuple[SensorFrame, SimTruth]:
    """
    Build a SensorFrame with known ground truth.

    fetal_snr scales the fetal contribution (1.0 = fetal beat amplitude is a
    fifth of the maternal one, 0.5 = harder).
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    fhr, uc = make_fetal_hr(duration_s, rng, baseline, decel_depth=decel_depth, brady=brady)
    nm = int(duration_s * OUT_FS)
    mhr = maternal_hr + 4.0 * np.convolve(rng.standard_normal(nm), np.ones(80) / 80, "same") * 5
    mhr = np.clip(mhr, 55, 120)

    f_beats = _beats_from_hr(fhr, OUT_FS, rng, jitter=0.004)
    m_beats = _beats_from_hr(mhr, OUT_FS, rng, jitter=0.01)

    ecg_m = {k: _pulse_train(m_beats, n, fs, "qrs") for k in ("a",)}
    channels: List[Channel] = []

    # ---- maternal reference -------------------------------------------------
    if reference == "ecg":
        ref = _pulse_train(m_beats, n, fs, "qrs") + 0.02 * rng.standard_normal(n)
        channels.append(Channel("maternal_ecg", SensorKind.MATERNAL_ECG, ref))
    else:
        ppg = _pulse_train(m_beats, n, fs, "piezo", delay_s=0.18)
        ppg = np.convolve(ppg, np.hanning(int(0.15 * fs)) / np.hanning(int(0.15 * fs)).sum(), "same")
        channels.append(Channel("maternal_ppg", SensorKind.MATERNAL_PPG,
                                ppg + 0.01 * rng.standard_normal(n)))

    # ---- abdominal channels --------------------------------------------------
    tt = np.arange(n) / fs
    specs = ([(f"electrode{i+1}", SensorKind.ELECTRODE, "qrs") for i in range(n_electrode)]
             + [(f"piezo{i+1}", SensorKind.PIEZO, "pulse") for i in range(n_piezo)])
    for i, (name, kind, shape) in enumerate(specs):
        g_m = rng.uniform(0.8, 1.2) * (1.0 if kind == SensorKind.ELECTRODE else 0.8)
        g_f = rng.uniform(0.15, 0.3) * fetal_snr
        m_delay = rng.uniform(0.0, 0.01)
        sig = (g_m * _pulse_train(m_beats, n, fs, shape, delay_s=m_delay)
               + g_f * _pulse_train(f_beats, n, fs, shape))
        sig += 0.03 * rng.standard_normal(n)
        sig += 0.3 * np.sin(2 * np.pi * (0.2 + 0.05 * i) * tt)          # baseline wander
        channels.append(Channel(name, kind, sig))

    for f in faults or []:
        for ch in channels:
            if ch.name != f.channel:
                continue
            a, b = int(f.start_s * fs), min(int(f.end_s * fs), n)
            if f.kind == "dropout":
                ch.data[a:b] = 0.001 * rng.standard_normal(b - a)
            elif f.kind == "motion":
                ch.data[a:b] += 1.5 * rng.standard_normal(b - a)
            elif f.kind == "saturate":
                ch.data[a:b] = np.clip(ch.data[a:b] * 50, -1, 1)

    frame = SensorFrame(fs=fs, channels=channels, uc=uc, uc_fs=OUT_FS)
    truth = SimTruth(fhr_4hz=fhr, mhr_4hz=mhr, fetal_beats_s=f_beats, maternal_beats_s=m_beats)
    return frame, truth
