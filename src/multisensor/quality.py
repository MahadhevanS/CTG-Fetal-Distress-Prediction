"""
Stage 2 -- per-channel signal-quality score and continuous channel selection.

Each abdominal channel gets a 0-1 score per window from five components:

  coverage     fraction of the window with a fetal HR estimate
  regularity   fraction of sample-to-sample steps that are physiologically smooth
  snr          median fetal-beat amplitude over residual noise
  maternal     1 - fraction of the window where FHR sits on the maternal HR
  leakage      penalty when fetal "beats" keep landing on maternal beats

Combined by a weighted geometric mean, so one failed component (e.g. no
coverage) pulls the score down hard instead of being averaged away.

The weights and the SNR mapping are heuristics chosen on synthetic data.
They are NOT validated against clinician-rated signal quality; that is the
first thing to calibrate once real recordings exist.

Selection is causal apart from a fixed one-hop delay: the channel used for
hop k is chosen from the window that ENDS at the end of hop k, with
hysteresis (margin + minimum dwell) so the output does not flap between
near-equal channels.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .types import ChannelResult, SelectionResult

OUT_FS = 4.0
W = dict(coverage=0.25, regularity=0.20, snr=0.30, maternal=0.15, leakage=0.10)


@dataclass
class QualityConfig:
    window_s: float = 20.0
    hop_s: float = 5.0
    switch_margin: float = 0.10
    min_dwell_hops: int = 2
    snr_db_lo: float = 6.0           # score 0 at/below this
    snr_db_hi: float = 20.0          # score 1 at/above this
    leak_ok: float = 0.15            # chance coincidence is ~7%; allow double
    leak_bad: float = 0.50
    mask_below: float = 0.25         # selected-channel quality below this -> FHR blanked


def _geo(components: Dict[str, float]) -> float:
    s = sum(W[k] * np.log(max(v, 1e-3)) for k, v in components.items())
    return float(np.exp(s))


def window_components(res: ChannelResult, t0: float, t1: float, cfg: QualityConfig
                      ) -> Dict[str, float]:
    a, b = int(t0 * OUT_FS), int(t1 * OUT_FS)
    f = res.fhr_4hz[a:b]
    if len(f) < 4:
        return dict(coverage=0, regularity=0, snr=0, maternal=0, leakage=0)
    valid = f > 0
    coverage = float(valid.mean())

    # regularity is judged on beat intervals, NOT on the 4 Hz trace: interpolation
    # makes a trace of random noise peaks look smooth.
    bt = res.beat_times_s[(res.beat_times_s >= t0) & (res.beat_times_s < t1)]
    if len(bt) >= 5:
        dt = np.diff(bt)
        med = np.median(dt)
        regularity = float((np.abs(dt - med) < 0.2 * med).mean())
    else:
        regularity = 0.0

    inwin = (res.beat_times_s >= t0) & (res.beat_times_s < t1)
    if inwin.sum() >= 3 and res.noise_per_s is not None and len(res.beat_amp) == len(res.beat_times_s):
        amp = np.median(res.beat_amp[inwin])
        noise = float(np.mean(res.noise_per_s[int(t0):max(int(np.ceil(t1)), int(t0) + 1)]))
        db = 20 * np.log10(max(amp, 1e-12) / max(noise, 1e-12))
        snr = float(np.clip((db - cfg.snr_db_lo) / (cfg.snr_db_hi - cfg.snr_db_lo), 0, 1))
    else:
        snr = 0.0

    m = res.maternal_match[a:b]
    maternal = 1.0 - float(m[valid].mean()) if valid.any() else 0.0
    leakage = 1.0 - float(np.clip((res.maternal_leak_frac - cfg.leak_ok)
                                  / (cfg.leak_bad - cfg.leak_ok), 0, 1))
    return dict(coverage=coverage, regularity=regularity, snr=snr,
                maternal=maternal, leakage=leakage)


def score_channels(results: List[ChannelResult], duration_s: float,
                   cfg: QualityConfig = QualityConfig()) -> np.ndarray:
    """(n_channels, n_hops) score matrix; hop k's score uses the window ending at its end."""
    n_hops = int(np.ceil(duration_s / cfg.hop_s))
    S = np.zeros((len(results), n_hops))
    for i, r in enumerate(results):
        for k in range(n_hops):
            t1 = min((k + 1) * cfg.hop_s, duration_s)
            t0 = max(0.0, t1 - cfg.window_s)
            S[i, k] = _geo(window_components(r, t0, t1, cfg))
    return S


def select_channels(results: List[ChannelResult], uc: Optional[np.ndarray], uc_fs: float,
                    duration_s: float, cfg: QualityConfig = QualityConfig()) -> SelectionResult:
    n_out = int(duration_s * OUT_FS)
    S = score_channels(results, duration_s, cfg)
    n_ch, n_hops = S.shape

    sel = np.zeros(n_hops, int)
    cur, dwell, switches = int(np.argmax(S[:, 0])), 0, 0
    for k in range(n_hops):
        best = int(np.argmax(S[:, k]))
        if k > 0 and best != cur and dwell >= cfg.min_dwell_hops \
                and S[best, k] > S[cur, k] + cfg.switch_margin:
            cur, dwell, switches = best, 0, switches + 1
        sel[k] = cur
        dwell += 1

    fhr = np.zeros(n_out)
    qual = np.zeros(n_out)
    chan = np.full(n_out, -1, int)
    mblank = np.zeros(n_out)
    hop_n = int(cfg.hop_s * OUT_FS)
    for k in range(n_hops):
        a, b = k * hop_n, min((k + 1) * hop_n, n_out)
        c = sel[k]
        q = S[c, k]
        seg = results[c].fhr_4hz[a:b].copy()
        mm = results[c].maternal_match[a:b]
        seg[mm] = 0.0                                      # never pass maternal-lookalike HR
        mblank[a:b] = mm
        if q < cfg.mask_below:
            seg[:] = 0.0
        fhr[a:b], qual[a:b], chan[a:b] = seg, q, c

    uc4 = np.zeros(n_out)
    if uc is not None and len(uc):
        src_t = np.arange(len(uc)) / uc_fs
        uc4 = np.interp(np.arange(n_out) / OUT_FS, src_t, uc)

    return SelectionResult(fhr_4hz=fhr, uc_4hz=uc4, quality_4hz=qual, selected=chan,
                           channel_names=[r.name for r in results], hop_s=cfg.hop_s,
                           window_scores=S, n_switches=switches, maternal_blank_4hz=mblank)
