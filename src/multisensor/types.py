"""Shared data containers for the multi-sensor fetal monitoring pipeline."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np


class SensorKind(str, Enum):
    PIEZO = "piezo"                  # abdominal piezo / pressure-pulse channel
    ELECTRODE = "electrode"          # abdominal biopotential channel
    MATERNAL_ECG = "maternal_ecg"    # maternal reference (chest/limb lead)
    MATERNAL_PPG = "maternal_ppg"    # maternal reference (finger/ear PPG)


@dataclass
class Channel:
    name: str
    kind: SensorKind
    data: np.ndarray                 # raw samples, 1-D float


@dataclass
class SensorFrame:
    """One synchronised recording (or buffer) from the whole sensor array.

    All channels share `fs` (Hz) and a common start time. `uc` is the
    uterine-contraction trace, already at `uc_fs` (toco/IUP sample rates are
    low, so it is not forced onto the raw rate).
    """
    fs: float
    channels: List[Channel]
    uc: Optional[np.ndarray] = None
    uc_fs: float = 4.0

    def of_kind(self, *kinds: SensorKind) -> List[Channel]:
        return [c for c in self.channels if c.kind in kinds]

    @property
    def abdominal(self) -> List[Channel]:
        return self.of_kind(SensorKind.PIEZO, SensorKind.ELECTRODE)

    @property
    def reference(self) -> Optional[Channel]:
        refs = self.of_kind(SensorKind.MATERNAL_ECG, SensorKind.MATERNAL_PPG)
        # ECG is the better reference when both exist
        refs.sort(key=lambda c: c.kind != SensorKind.MATERNAL_ECG)
        return refs[0] if refs else None

    @property
    def duration_s(self) -> float:
        return len(self.channels[0].data) / self.fs


@dataclass
class MaternalReference:
    beat_times_s: np.ndarray         # maternal beat times, seconds
    hr_bpm_4hz: np.ndarray           # maternal HR on the output grid (0 = unknown)
    quality: float                   # 0-1, regularity/plausibility of the reference


@dataclass
class ChannelResult:
    """Output of the separation stage for ONE abdominal channel."""
    name: str
    kind: SensorKind
    fhr_4hz: np.ndarray              # bpm, 0.0 = no fetal estimate (CTU-UHB convention)
    beat_times_s: np.ndarray         # accepted fetal beat times
    beat_amp: np.ndarray             # fetal beat amplitude (same units as noise_level)
    noise_level: float               # robust noise std of the residual
    maternal_match: np.ndarray       # bool per 4 Hz sample: FHR ~ maternal HR (ambiguous)
    maternal_leak_frac: float        # fraction of fetal beats coincident with maternal beats
    lag_s: float = 0.0               # estimated reference->channel delay
    noise_per_s: Optional[np.ndarray] = None   # local residual noise, one value per second


@dataclass
class SelectionResult:
    """Output of the signal-quality-driven channel selection."""
    fhr_4hz: np.ndarray              # fused FHR (bpm, 0 = missing)
    uc_4hz: np.ndarray
    quality_4hz: np.ndarray          # 0-1 quality of the selected channel, per sample
    selected: np.ndarray             # index into channel list per sample (-1 = none)
    channel_names: List[str]
    hop_s: float
    window_scores: np.ndarray        # (n_channels, n_hops) quality score matrix
    n_switches: int = 0
    maternal_blank_4hz: Optional[np.ndarray] = None   # 1.0 where FHR was blanked as maternal-lookalike


def truncate_selection(sel: "SelectionResult", n: int) -> "SelectionResult":
    """The selection as it stood after the first n 4 Hz samples (for as-if-live replay)."""
    from dataclasses import replace
    return replace(sel, fhr_4hz=sel.fhr_4hz[:n], uc_4hz=sel.uc_4hz[:n],
                   quality_4hz=sel.quality_4hz[:n], selected=sel.selected[:n],
                   maternal_blank_4hz=None if sel.maternal_blank_4hz is None else sel.maternal_blank_4hz[:n])
