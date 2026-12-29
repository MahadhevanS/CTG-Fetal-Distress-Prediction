"""
Acquisition layer: what firmware sends, how it becomes a SensorFrame, how to check it.

Firmware-facing wire model (transport-agnostic: BLE, USB-CDC, UART, TCP all carry the same
logical packet):

    Packet(seq, sample_index, data[n_channels, n_samples])

  seq           uint32, +1 per packet (detects loss, not order of samples)
  sample_index  int64, device sample counter of the FIRST sample in the packet; the counter
                runs on the single shared ADC clock, so gaps in it are exactly the lost samples
  data          float32 raw samples in ADC counts or volts (the pipeline is scale-free per channel)

The channel layout (names, kinds, fs, uc_fs, mains frequency) is a `SessionHeader`, sent once
at start and stored with every recording. The separation stage assumes one shared clock; this
layer enforces it by placing samples by `sample_index`, never by arrival time.

Lost samples: gaps up to `max_fill_s` are linearly interpolated; longer gaps are filled with 0
(the same "missing" convention as the CTG data) and reported in the `StreamHealth`, so the
quality stage and the clinician see a dropout rather than invented signal.

`check_health` is the bench bring-up tool: clock drift, dropped packets, flatline, saturation,
mains pickup and electrode-off style amplitude collapse, per channel.
"""
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .hardware import SensorSource, validate_frame
from .types import Channel, SensorFrame, SensorKind


# --------------------------------------------------------------------------- header / packet
@dataclass
class SessionHeader:
    fs: float                              # shared ADC rate, Hz
    channel_names: List[str]
    channel_kinds: List[str]               # SensorKind values, same order as data rows
    uc_fs: float = 4.0
    mains_hz: float = 50.0
    device_id: str = ""
    fw_version: str = ""
    adc_full_scale: float = 0.0            # 0 = unknown; else |max| of ADC range, for clipping checks

    def validate(self) -> List[str]:
        p = []
        if len(self.channel_names) != len(self.channel_kinds):
            p.append("channel_names and channel_kinds differ in length")
        if len(set(self.channel_names)) != len(self.channel_names):
            p.append("duplicate channel names")
        for k in self.channel_kinds:
            try:
                SensorKind(k)
            except ValueError:
                p.append(f"unknown sensor kind {k!r}")
        if self.fs <= 0:
            p.append("fs must be positive")
        return p

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "SessionHeader":
        return SessionHeader(**json.loads(s))


@dataclass
class Packet:
    seq: int
    sample_index: int
    data: np.ndarray                       # (n_channels, n_samples)


# --------------------------------------------------------------------------- health
@dataclass
class ChannelHealth:
    name: str
    flatline_frac: float                   # fraction of time with (near) zero local variation
    clip_frac: float                       # fraction of samples at the rails
    mains_ratio: float                     # power in +-1 Hz of mains / total power in 1-100 Hz
    rms: float
    warnings: List[str] = field(default_factory=list)


@dataclass
class StreamHealth:
    n_packets: int = 0
    dropped_packets: int = 0
    missing_samples: int = 0
    missing_frac: float = 0.0
    longest_gap_s: float = 0.0
    measured_fs_ppm_error: Optional[float] = None   # from host arrival times, if given
    channels: List[ChannelHealth] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings and not any(c.warnings for c in self.channels)


# thresholds are bench defaults, not clinical values
MAX_MISSING_FRAC = 0.01
MAX_DRIFT_PPM = 200.0
FLATLINE_WARN = 0.05
CLIP_WARN = 0.005
MAINS_WARN = 0.5


def channel_health(name: str, x: np.ndarray, fs: float, mains_hz: float, full_scale: float = 0.0
                   ) -> ChannelHealth:
    x = np.asarray(x, float)
    w = max(4, int(0.25 * fs))
    n = (len(x) // w) * w
    blk = x[:n].reshape(-1, w)
    scale = max(np.median(np.abs(x - np.median(x))) * 1.4826, 1e-12)
    flat = float(np.mean(blk.std(axis=1) < 1e-3 * max(np.abs(x).max(), 1e-12))) if n else 0.0
    if full_scale > 0:
        clip = float(np.mean(np.abs(x) >= 0.999 * full_scale))
    else:                                           # unknown rails: samples stuck at the extreme value
        lo, hi = x.min(), x.max()
        clip = float(max(np.mean(x == lo), np.mean(x == hi))) if hi > lo else 1.0
    if len(x) >= int(2 * fs):
        from scipy.signal import welch
        f, p = welch(x - x.mean(), fs=fs, nperseg=min(len(x), int(4 * fs)))
        band = (f >= 1) & (f <= min(100.0, fs / 2 - 1))
        m = band & (np.abs(f - mains_hz) <= 1.0)
        total = p[band].sum()
        mains = float(p[m].sum() / total) if total > 0 and mains_hz < fs / 2 else 0.0
    else:
        mains = 0.0
    h = ChannelHealth(name, flat, clip, mains, float(np.sqrt(np.mean(x ** 2))))
    if flat > FLATLINE_WARN:
        h.warnings.append(f"flatline {flat:.0%} of time (lead off / dead channel?)")
    if clip > CLIP_WARN:
        h.warnings.append(f"clipping/saturation {clip:.1%} of samples (gain too high?)")
    if mains > MAINS_WARN:
        h.warnings.append(f"mains pickup {mains:.0%} of 1-100 Hz power (shielding / contact?)")
    del scale
    return h


def check_health(frame: SensorFrame, header: Optional[SessionHeader] = None,
                 mains_hz: float = 50.0, full_scale: float = 0.0) -> StreamHealth:
    if header is not None:
        mains_hz, full_scale = header.mains_hz, header.adc_full_scale
    h = StreamHealth()
    for msg in validate_frame(frame):
        h.warnings.append(f"frame contract: {msg}")
    for c in frame.channels:
        h.channels.append(channel_health(c.name, c.data, frame.fs, mains_hz, full_scale))
    return h


# --------------------------------------------------------------------------- stream source
class PacketStreamSource(SensorSource):
    """Assembles packets into synchronised frames, placing samples by device sample counter."""

    def __init__(self, header: SessionHeader, max_fill_s: float = 0.1):
        bad = header.validate()
        if bad:
            raise ValueError("; ".join(bad))
        self.header, self.max_fill_s = header, max_fill_s
        self._chunks: List[Packet] = []
        self._expected_seq: Optional[int] = None
        self._arrivals: List[tuple] = []            # (sample_index_end, host_time_s)
        self.health = StreamHealth()

    def feed(self, pkt: Packet, host_time_s: Optional[float] = None) -> None:
        d = np.asarray(pkt.data)
        if d.ndim != 2 or d.shape[0] != len(self.header.channel_names):
            raise ValueError(f"packet data shape {d.shape} does not match "
                             f"{len(self.header.channel_names)} channels")
        h = self.health
        if self._expected_seq is not None and pkt.seq != self._expected_seq:
            h.dropped_packets += (pkt.seq - self._expected_seq) % (1 << 32)
        self._expected_seq = (pkt.seq + 1) % (1 << 32)
        h.n_packets += 1
        self._chunks.append(pkt)
        if host_time_s is not None:
            self._arrivals.append((pkt.sample_index + d.shape[1], float(host_time_s)))

    def channel_map(self) -> dict:
        return {n: SensorKind(k) for n, k in zip(self.header.channel_names, self.header.channel_kinds)}

    def _drift_ppm(self) -> Optional[float]:
        if len(self._arrivals) < 10:
            return None
        s, t = np.array(self._arrivals, float).T
        if t[-1] - t[0] < 5.0:
            return None
        rate = (s[-1] - s[0]) / (t[-1] - t[0])
        return float((rate / self.header.fs - 1.0) * 1e6)

    def read(self, duration_s: Optional[float] = None, uc: Optional[np.ndarray] = None) -> SensorFrame:
        """Frame from everything fed so far (or the first `duration_s` of it). `uc` is the
        separately-supplied contraction trace at header.uc_fs, if the toco is not on the ADC."""
        if not self._chunks:
            raise RuntimeError("no packets received")
        fs = self.header.fs
        pk = sorted(self._chunks, key=lambda p: p.sample_index)
        s0 = pk[0].sample_index
        end = max(p.sample_index + p.data.shape[1] for p in pk)
        n = end - s0
        if duration_s is not None:
            n = min(n, int(round(duration_s * fs)))
        buf = np.full((len(self.header.channel_names), n), np.nan)
        for p in pk:
            a = p.sample_index - s0
            if a >= n:
                continue
            m = min(p.data.shape[1], n - a)
            buf[:, a:a + m] = p.data[:, :m]
        missing = np.isnan(buf[0])
        h = self.health
        h.missing_samples = int(missing.sum())
        h.missing_frac = float(missing.mean())
        runs = _runs(missing)
        h.longest_gap_s = float(max((r for r in runs), default=0) / fs)
        max_fill = int(self.max_fill_s * fs)
        for i in range(buf.shape[0]):
            buf[i] = _fill(buf[i], max_fill)
        h.measured_fs_ppm_error = self._drift_ppm()
        h.warnings = []
        if h.missing_frac > MAX_MISSING_FRAC:
            h.warnings.append(f"{h.missing_frac:.1%} of samples lost ({h.dropped_packets} packets)")
        if h.measured_fs_ppm_error is not None and abs(h.measured_fs_ppm_error) > MAX_DRIFT_PPM:
            h.warnings.append(f"sample clock off by {h.measured_fs_ppm_error:.0f} ppm vs host")
        chans = [Channel(nm, SensorKind(k), buf[i].astype(float))
                 for i, (nm, k) in enumerate(zip(self.header.channel_names, self.header.channel_kinds))]
        frame = SensorFrame(fs=fs, channels=chans, uc=uc, uc_fs=self.header.uc_fs)
        ch = check_health(frame, self.header)
        h.channels = ch.channels
        h.warnings += ch.warnings
        return frame


def _runs(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros(0, int)
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _fill(x: np.ndarray, max_fill: int) -> np.ndarray:
    """Interpolate NaN gaps up to max_fill samples; longer gaps become 0 (= missing)."""
    bad = np.isnan(x)
    if not bad.any():
        return x
    y = x.copy()
    idx = np.arange(len(x))
    good = ~bad
    if good.any():
        y[bad] = np.interp(idx[bad], idx[good], x[good])
    d = np.diff(np.r_[0, bad.astype(np.int8), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a > max_fill:
            y[a:b] = 0.0
    return y


# --------------------------------------------------------------------------- session files
def save_session(path: str, frame: SensorFrame, header: SessionHeader) -> None:
    """One .npz per recording: header JSON + raw channels (+ uc). Replayable on any machine."""
    arrs = {f"ch_{i}": c.data.astype(np.float32) for i, c in enumerate(frame.channels)}
    if frame.uc is not None:
        arrs["uc"] = np.asarray(frame.uc, np.float32)
    np.savez_compressed(path, header=np.array(header.to_json()), **arrs)


def load_session(path: str):
    z = np.load(path, allow_pickle=False)
    header = SessionHeader.from_json(str(z["header"]))
    chans = [Channel(n, SensorKind(k), z[f"ch_{i}"].astype(float))
             for i, (n, k) in enumerate(zip(header.channel_names, header.channel_kinds))]
    uc = z["uc"].astype(float) if "uc" in z.files else None
    return SensorFrame(fs=header.fs, channels=chans, uc=uc, uc_fs=header.uc_fs), header


def frame_to_packets(frame: SensorFrame, samples_per_packet: int = 250, start_index: int = 0):
    """Test/bench helper: cut a frame into firmware-style packets."""
    data = np.stack([c.data for c in frame.channels]).astype(np.float32)
    for k, a in enumerate(range(0, data.shape[1], samples_per_packet)):
        yield Packet(seq=k, sample_index=start_index + a, data=data[:, a:a + samples_per_packet])


def header_for(frame: SensorFrame, mains_hz: float = 50.0, device_id: str = "sim") -> SessionHeader:
    return SessionHeader(fs=frame.fs, channel_names=[c.name for c in frame.channels],
                         channel_kinds=[c.kind.value for c in frame.channels],
                         uc_fs=frame.uc_fs, mains_hz=mains_hz, device_id=device_id)
