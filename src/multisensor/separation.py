"""
Stage 1 -- maternal-reference separation.

A maternal ECG/PPG lead gives an independent record of every maternal beat.
That reference is used twice:

  1. SUBTRACTION. For each abdominal channel the maternal contribution is
     estimated as a per-beat-scaled average-beat template locked to the
     reference beat times, and subtracted. Fetal beats are detected in the
     residual.
  2. CHECK. The fetal rate is compared with the maternal rate. Any stretch
     where the "fetal" HR sits on the maternal HR, and any fetal beat that
     lands on a maternal beat, is flagged -- maternal-HR-recorded-as-fetal is
     the classic false-reassurance failure of external CTG.

Output convention matches the rest of the repo: FHR in bpm on a 4 Hz grid,
0.0 meaning "no estimate".

Limitations (initial version, offline):
  * Template subtraction handles a stable maternal waveform. It does not
    model respiration-driven amplitude change beyond the per-beat scale.
  * Fetal beats exactly coincident with a maternal beat are lost, not
    recovered; the gap is repaired only if the neighbours are regular.
  * Tuned on synthetic data only. Constants need re-fitting on real
    recordings once the hardware exists.
"""
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .types import ChannelResult, MaternalReference, SensorFrame, SensorKind

OUT_FS = 4.0
FETAL_HR_RANGE = (60.0, 230.0)
MATERNAL_HR_RANGE = (40.0, 150.0)
MATERNAL_MATCH_TOL_BPM = 5.0
MATERNAL_COINCIDENT_S = 0.03
MAX_GAP_HOLD_S = 1.5


def _bandpass(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    sos = butter(3, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    n = max(int(n), 1)
    return np.convolve(x, np.ones(n) / n, mode="same")


def _parabolic(y: np.ndarray, i: int) -> float:
    """Sub-sample peak offset around index i."""
    if i <= 0 or i >= len(y) - 1:
        return 0.0
    a, b, c = y[i - 1], y[i], y[i + 1]
    d = a - 2 * b + c
    return 0.0 if d == 0 else 0.5 * (a - c) / d


def _hr_on_grid(beats_s: np.ndarray, duration_s: float, lo: float, hi: float
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Beat times -> HR (bpm) on the 4 Hz grid, 0.0 where no estimate.

    Returns (hr_grid, valid_beats_mask_over_intervals). Intervals that are
    implausible, or wildly different from their neighbours, are dropped
    rather than interpolated across.
    """
    n = int(duration_s * OUT_FS)
    grid = np.arange(n) / OUT_FS
    out = np.zeros(n)
    if len(beats_s) < 3:
        return out, np.zeros(0, bool)
    dt = np.diff(beats_s)
    hr = 60.0 / dt
    ok = (hr >= lo) & (hr <= hi)
    # local consistency: compare each interval with the median of its neighbours
    med = np.array([np.median(dt[max(0, i - 5): i + 6]) for i in range(len(dt))])
    ok &= (dt > 0.75 * med) & (dt < 1.35 * med)
    mids = 0.5 * (beats_s[1:] + beats_s[:-1])
    if ok.sum() < 2:
        return out, ok
    m, h = mids[ok], hr[ok]
    interp = np.interp(grid, m, h)
    near = np.abs(grid[:, None] - m[None, :]).min(axis=1) <= MAX_GAP_HOLD_S if len(m) < 5000 \
        else np.ones(n, bool)
    out = np.where(near, interp, 0.0)
    return out, ok


# --------------------------------------------------------------------------
# reference
# --------------------------------------------------------------------------
def detect_maternal_reference(frame: SensorFrame) -> MaternalReference:
    ref = frame.reference
    if ref is None:
        raise ValueError(
            "No maternal reference channel (MATERNAL_ECG / MATERNAL_PPG) in the frame. "
            "The separation stage requires one.")
    fs = frame.fs
    x = np.asarray(ref.data, float)
    if ref.kind == SensorKind.MATERNAL_ECG:
        f = _bandpass(x, fs, 5.0, 40.0)
        env = _smooth(f ** 2, 0.04 * fs)
        thr = 0.3 * np.percentile(env, 99.5)
        pk, _ = find_peaks(env, height=thr, distance=int(0.3 * fs))
        y = env
    else:
        f = _bandpass(x, fs, 0.7, 5.0)
        pk, _ = find_peaks(f, prominence=0.4 * np.std(f), distance=int(0.3 * fs))
        y = f
    beats = np.array([(p + _parabolic(y, p)) / fs for p in pk])
    dur = len(x) / fs
    hr_grid, ok = _hr_on_grid(beats, dur, *MATERNAL_HR_RANGE)
    q = float(ok.mean()) if len(ok) else 0.0
    return MaternalReference(beat_times_s=beats, hr_bpm_4hz=hr_grid, quality=q)


# --------------------------------------------------------------------------
# per-channel separation
# --------------------------------------------------------------------------
def _estimate_lag(env: np.ndarray, beats_s: np.ndarray, fs: float, max_lag_s: float = 0.4) -> float:
    lags = np.arange(int(-max_lag_s * fs), int(max_lag_s * fs) + 1)
    idx0 = np.round(beats_s * fs).astype(int)
    score = np.zeros(len(lags))
    for j, l in enumerate(lags):
        idx = idx0 + l
        idx = idx[(idx >= 0) & (idx < len(env))]
        score[j] = env[idx].mean() if len(idx) else 0.0
    return lags[int(np.argmax(score))] / fs


def subtract_maternal(x: np.ndarray, beats_s: np.ndarray, fs: float,
                      half_s: float = 0.2, n_tmpl: int = 15, max_shift: int = 3) -> np.ndarray:
    """Per-beat scaled, locally averaged maternal template subtraction."""
    r = x.copy()
    h = int(half_s * fs)
    idx = np.round(beats_s * fs).astype(int)
    idx = idx[(idx - h - max_shift >= 0) & (idx + h + max_shift < len(x))]
    if len(idx) < 4:
        return r
    segs = np.stack([x[i - h - max_shift: i + h + max_shift + 1] for i in idx])
    L = 2 * h + 1
    for k, i in enumerate(idx):
        lo, hi = max(0, k - n_tmpl // 2), min(len(idx), k + n_tmpl // 2 + 1)
        core = segs[lo:hi, max_shift: max_shift + L]
        tmpl = np.median(core, axis=0)
        tt = float(tmpl @ tmpl)
        if tt <= 0:
            continue
        best = (-np.inf, 0, 1.0)
        for s in range(-max_shift, max_shift + 1):
            seg = segs[k, max_shift + s: max_shift + s + L]
            a = float(seg @ tmpl) / tt
            c = a * float(seg @ tmpl)           # explained energy
            if c > best[0]:
                best = (c, s, a)
        _, s, a = best
        a = float(np.clip(a, 0.0, 3.0))
        r[i + s - h: i + s + h + 1] -= a * tmpl
    return r


def _repair_missed_beats(beats: np.ndarray) -> np.ndarray:
    """Insert a beat where an interval is ~2x its neighbours (one beat hidden)."""
    if len(beats) < 6:
        return beats
    out = [beats[0]]
    dt = np.diff(beats)
    for i, d in enumerate(dt):
        nb = np.concatenate([dt[max(0, i - 4): i], dt[i + 1: i + 5]])
        m = np.median(nb) if len(nb) else d
        if 1.7 < d / m < 2.3:
            out.append(beats[i] + d / 2)
        out.append(beats[i + 1])
    return np.array(out)


def estimate_channel_lag(x: np.ndarray, kind: SensorKind, fs: float, mref: MaternalReference) -> float:
    """Reference -> channel delay (s), the same estimate `separate_channel` uses."""
    band = (8.0, 45.0) if kind == SensorKind.ELECTRODE else (4.0, 30.0)
    xf = _bandpass(np.asarray(x, float), fs, *band)
    return _estimate_lag(_smooth(xf ** 2, 0.03 * fs), mref.beat_times_s, fs)


def separate_channel(x: np.ndarray, name: str, kind: SensorKind, fs: float,
                     mref: MaternalReference, lag_s: Optional[float] = None) -> ChannelResult:
    """`lag_s` overrides the lag estimate (the streaming separator holds a running median)."""
    dur = len(x) / fs
    n_out = int(dur * OUT_FS)
    band = (8.0, 45.0) if kind == SensorKind.ELECTRODE else (4.0, 30.0)
    xf = _bandpass(np.asarray(x, float), fs, *band)

    env0 = _smooth(xf ** 2, 0.03 * fs)
    lag = _estimate_lag(env0, mref.beat_times_s, fs) if lag_s is None else float(lag_s)
    mbeats = mref.beat_times_s + lag

    r = subtract_maternal(xf, mbeats, fs)
    env = _smooth(r ** 2, 0.03 * fs)
    noise = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-12

    # local noise, one value per second (robust MAD over a 5 s span) -- the
    # global figure would hide a motion burst inside a long recording.
    n_s = int(dur)
    per_s = np.array([1.4826 * np.median(np.abs(r[i * int(fs):(i + 1) * int(fs)]
                                                - np.median(r[i * int(fs):(i + 1) * int(fs)])))
                      for i in range(n_s)]) + 1e-12
    noise_s = np.array([np.mean(per_s[max(0, i - 2): i + 3]) for i in range(n_s)])


    # block-adaptive threshold; the noise floor is LOCAL so a burst of motion
    # artefact does not raise the floor for the clean stretches around it
    blk = int(10 * fs)
    thr = np.empty_like(env)
    for a in range(0, len(env), blk):
        seg = env[a:a + blk]
        loc = float(np.median(noise_s[a // int(fs): (a + blk) // int(fs) + 1])) if len(noise_s) else noise
        thr[a:a + blk] = max((5 * loc) ** 2, 0.3 * np.percentile(seg, 99))
    pk, _ = find_peaks(env, height=thr, distance=int(0.27 * fs))

    peak_t = np.array([(p + _parabolic(env, p)) / fs for p in pk]) if len(pk) else np.zeros(0)
    peak_amp = np.sqrt(env[pk]) if len(pk) else np.zeros(0)

    # maternal coincidence check
    if len(peak_t) and len(mbeats):
        d = np.abs(peak_t[:, None] - mbeats[None, :]).min(axis=1)
        coincident = d < MATERNAL_COINCIDENT_S
    else:
        coincident = np.zeros(len(peak_t), bool)
    leak = float(coincident.mean()) if len(peak_t) else 0.0
    keep = ~coincident
    beats, amp = peak_t[keep], peak_amp[keep]
    beats = _repair_missed_beats(beats)
    if len(amp) != len(beats):                      # amplitudes only used for SNR
        amp = np.resize(amp, len(beats)) if len(amp) else np.zeros(len(beats))

    fhr, _ = _hr_on_grid(beats, dur, *FETAL_HR_RANGE)
    mhr = mref.hr_bpm_4hz
    m = min(len(mhr), n_out)
    match = np.zeros(n_out, bool)
    match[:m] = (fhr[:m] > 0) & (mhr[:m] > 0) & (np.abs(fhr[:m] - mhr[:m]) < MATERNAL_MATCH_TOL_BPM)

    return ChannelResult(name=name, kind=kind, fhr_4hz=fhr, beat_times_s=beats,
                         beat_amp=amp, noise_level=noise, maternal_match=match,
                         maternal_leak_frac=leak, lag_s=float(lag), noise_per_s=noise_s)


def separate(frame: SensorFrame) -> Tuple[MaternalReference, List[ChannelResult]]:
    mref = detect_maternal_reference(frame)
    results = [separate_channel(c.data, c.name, c.kind, frame.fs, mref)
               for c in frame.abdominal]
    return mref, results
