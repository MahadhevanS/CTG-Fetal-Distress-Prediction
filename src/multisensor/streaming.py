"""
Causal, bounded-latency streaming version of the separation stage.

Method: overlap-and-commit. The offline separator (`separation.py`) is zero-phase and looks a few
seconds either way (filtfilt, a +-7-beat template median, a +-5-interval consistency check). To run
it on a live stream without changing a line of that logic, each step processes a short context

    [ctx_start, c_end + hop + guard)      ctx_start = last multiple of 10 s <= c_end - left

and COMMITS only the settled span [c_end, c_end + hop). The guard on the right absorbs the
look-ahead of the zero-phase steps; the margin on the left gives the templates a two-sided
neighbourhood. Committed output is never revised, so downstream stages (channel selection,
FIGO, URM) see a stream that only grows. Properties:

  * causal: output at time t uses samples up to t + guard_s only;
  * latency: guard_s + hop_s at most (13 s by default; the pipeline's own hop is 5 s);
  * deterministic and chunk-size invariant: the context end is tied to the commit boundary, not to
    how the samples happened to arrive;
  * ctx_start is a multiple of 10 s so the 10 s adaptive-threshold blocks line up exactly with
    the offline run;
  * the reference->channel lag is a running median of per-context estimates (offline uses one
    estimate for the whole recording).

`flush()` commits the tail with a one-sided context, as the offline run does at the recording end.
`separate_streaming(frame)` is a drop-in for `separation.separate`.

Not covered: sensor faults inside the guard window are seen only once their context is processed
(by design, that is the latency); the maternal-reference channel must be present from the start.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .separation import (OUT_FS, detect_maternal_reference, estimate_channel_lag, separate_channel)
from .types import Channel, ChannelResult, MaternalReference, SensorFrame, SensorKind

BLOCK_S = 10          # the offline threshold block length; contexts start on this grid


@dataclass
class StreamUpdate:
    t0_s: float
    t1_s: float
    fhr_4hz: Dict[str, np.ndarray]     # committed FHR slice per channel (bpm, 0 = none)
    maternal_hr_4hz: np.ndarray


class _Acc:
    """Accumulates committed slices for one channel."""

    def __init__(self, name, kind):
        self.name, self.kind = name, kind
        self.fhr, self.match, self.noise_s = [], [], []
        self.beats, self.amp = [], []
        self.noise_w, self.leak_w, self.w = 0.0, 0.0, 0.0
        self.lags: List[float] = []

    def result(self) -> ChannelResult:
        cat = lambda a, d=np.float64: np.concatenate(a) if a else np.zeros(0, d)
        w = max(self.w, 1e-12)
        return ChannelResult(
            name=self.name, kind=self.kind, fhr_4hz=cat(self.fhr),
            beat_times_s=cat(self.beats), beat_amp=cat(self.amp),
            noise_level=self.noise_w / w, maternal_match=cat(self.match, bool),
            maternal_leak_frac=self.leak_w / w,
            lag_s=float(np.median(self.lags[-9:])) if self.lags else 0.0,
            noise_per_s=cat(self.noise_s))


class StreamingSeparator:
    def __init__(self, fs: float, channels: List[Tuple[str, SensorKind]],
                 hop_s: float = 5.0, guard_s: float = 8.0, left_s: float = 8.0):
        kinds = [k for _, k in channels]
        if not any(k in (SensorKind.MATERNAL_ECG, SensorKind.MATERNAL_PPG) for k in kinds):
            raise ValueError("a maternal reference channel is required")
        if hop_s % 1.0 or hop_s <= 0:
            raise ValueError("hop_s must be a whole number of seconds")
        self.fs, self.channels = float(fs), list(channels)
        self.hop_s, self.guard_s, self.left_s = float(hop_s), float(guard_s), float(left_s)
        self._buf: Dict[str, np.ndarray] = {n: np.zeros(0) for n, _ in channels}
        self._buf_start = 0                       # global sample index of _buf[...][0]
        self._c_end = 0.0                         # committed up to here (s)
        self._acc = {n: _Acc(n, k) for n, k in channels if k in (SensorKind.PIEZO, SensorKind.ELECTRODE)}
        self._mbeats, self._mhr, self._mq = [], [], []
        self._lag_hist: Dict[str, List[float]] = {n: [] for n in self._acc}

    # ---- public ---------------------------------------------------------
    @property
    def latency_s(self) -> float:
        return self.guard_s + self.hop_s

    @property
    def committed_s(self) -> float:
        return self._c_end

    def push(self, samples: Dict[str, np.ndarray]) -> List[StreamUpdate]:
        lens = {len(v) for v in samples.values()}
        if set(samples) != set(self._buf) or len(lens) != 1:
            raise ValueError("push() needs every channel, with equal lengths")
        for n, v in samples.items():
            self._buf[n] = np.concatenate([self._buf[n], np.asarray(v, float)])
        out = []
        while self._available_s() - self.guard_s >= self._c_end + self.hop_s:
            out.append(self._commit(self._c_end + self.hop_s, final=False))
        return out

    def flush(self) -> Optional[StreamUpdate]:
        end = self._available_s()
        end = np.floor(end * OUT_FS) / OUT_FS
        if end <= self._c_end + 1e-9:
            return None
        return self._commit(end, final=True)

    def result(self) -> Tuple[MaternalReference, List[ChannelResult]]:
        cat = lambda a: np.concatenate(a) if a else np.zeros(0)
        w = np.array([len(h) for h in self._mhr], float)
        q = float(np.average(self._mq, weights=w)) if len(w) and w.sum() else 0.0
        mref = MaternalReference(beat_times_s=cat(self._mbeats), hr_bpm_4hz=cat(self._mhr), quality=q)
        return mref, [a.result() for a in self._acc.values()]

    # ---- internals ------------------------------------------------------
    def _available_s(self) -> float:
        return (self._buf_start + len(next(iter(self._buf.values())))) / self.fs

    def _commit(self, c1: float, final: bool) -> StreamUpdate:
        c0 = self._c_end
        ctx0 = max(0.0, np.floor((c0 - self.left_s) / BLOCK_S) * BLOCK_S)
        ctx1 = c1 if final else c1 + self.guard_s
        a = int(round(ctx0 * self.fs)) - self._buf_start
        b = int(round(ctx1 * self.fs)) - self._buf_start
        ctx = {n: v[a:b] for n, v in self._buf.items()}
        frame = SensorFrame(fs=self.fs, channels=[Channel(n, k, ctx[n]) for n, k in self.channels])
        mref = detect_maternal_reference(frame)
        g0, g1 = int(round((c0 - ctx0) * OUT_FS)), int(round((c1 - ctx0) * OUT_FS))
        span_s = c1 - c0

        sel = (mref.beat_times_s >= c0 - ctx0) & (mref.beat_times_s < c1 - ctx0)
        self._mbeats.append(mref.beat_times_s[sel] + ctx0)
        self._mhr.append(mref.hr_bpm_4hz[g0:g1])
        self._mq.append(mref.quality)

        fhr = {}
        for ch in frame.abdominal:
            acc = self._acc[ch.name]
            h = self._lag_hist[ch.name]
            h.append(estimate_channel_lag(ch.data, ch.kind, self.fs, mref))
            lag = float(np.median(h[-9:]))
            r = separate_channel(ch.data, ch.name, ch.kind, self.fs, mref, lag_s=lag)
            acc.lags.append(lag)
            fhr[ch.name] = r.fhr_4hz[g0:g1]
            acc.fhr.append(r.fhr_4hz[g0:g1])
            acc.match.append(r.maternal_match[g0:g1])
            bm = (r.beat_times_s >= c0 - ctx0) & (r.beat_times_s < c1 - ctx0)
            acc.beats.append(r.beat_times_s[bm] + ctx0)
            acc.amp.append(r.beat_amp[bm] if len(r.beat_amp) == len(r.beat_times_s)
                           else np.zeros(int(bm.sum())))
            if r.noise_per_s is not None:
                s0, s1 = int(round(c0 - ctx0)), int(round(c1 - ctx0))
                acc.noise_s.append(r.noise_per_s[s0:s1])
            acc.noise_w += r.noise_level * span_s
            acc.leak_w += r.maternal_leak_frac * span_s
            acc.w += span_s

        self._c_end = c1
        keep = int(round(max(0.0, np.floor((c1 - self.left_s) / BLOCK_S) * BLOCK_S) * self.fs))
        drop = keep - self._buf_start
        if drop > 0:
            for n in self._buf:
                self._buf[n] = self._buf[n][drop:]
            self._buf_start = keep
        return StreamUpdate(c0, c1, fhr, mref.hr_bpm_4hz[g0:g1])


def separate_streaming(frame: SensorFrame, chunk_s: float = 1.0, **kw
                       ) -> Tuple[MaternalReference, List[ChannelResult]]:
    """Feed a finished frame through the streaming separator (drop-in for `separate`)."""
    chans = [(c.name, c.kind) for c in frame.channels]
    sep = StreamingSeparator(frame.fs, chans, **kw)
    n, step = len(frame.channels[0].data), max(1, int(chunk_s * frame.fs))
    for a in range(0, n, step):
        sep.push({c.name: c.data[a:a + step] for c in frame.channels})
    sep.flush()
    return sep.result()
