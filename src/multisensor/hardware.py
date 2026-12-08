"""
Hardware-facing interface.

The pipeline only ever sees a `SensorFrame`. This module defines the one
thing the hardware has to provide to produce it, so the acquisition code can
be written against a fixed contract while the sensor design is still open.

Contract (to be confirmed against the actual front-end design):
  * all channels sampled on one shared clock, same `fs`, same start time
    (the separation stage assumes a common time base; it estimates only a
    small per-channel physiological lag, not clock skew);
  * `fs` >= 250 Hz for biopotential channels so fetal QRS timing resolves to
    a few ms; piezo/PPG can be decimated but are kept on the shared rate;
  * at least one maternal reference channel (ECG preferred, PPG accepted);
  * uterine-contraction trace may run at its own, lower `uc_fs`;
  * raw, unfiltered samples -- filtering is part of the pipeline, so it can be
    tuned without touching firmware.
"""
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from .simulator import Fault, simulate
from .types import Channel, SensorFrame


class SensorSource(ABC):
    @abstractmethod
    def read(self, duration_s: float) -> SensorFrame:
        """Block until `duration_s` of synchronised samples are available."""

    @abstractmethod
    def channel_map(self) -> dict:
        """name -> SensorKind, for validating the wiring/config."""


class SimulatedSource(SensorSource):
    """Software stand-in for the sensor array."""

    def __init__(self, seed: int = 0, faults: Optional[List[Fault]] = None, **sim_kwargs):
        self.seed, self.faults, self.kw = seed, faults, sim_kwargs

    def read(self, duration_s: float) -> SensorFrame:
        frame, _ = simulate(duration_s, seed=self.seed, faults=self.faults, **self.kw)
        return frame

    def channel_map(self) -> dict:
        frame, _ = simulate(10.0, seed=self.seed, **self.kw)
        return {c.name: c.kind for c in frame.channels}


def validate_frame(frame: SensorFrame) -> List[str]:
    """Return a list of problems that would make the frame unusable (empty = OK)."""
    problems = []
    if frame.reference is None:
        problems.append("no maternal reference channel")
    if not frame.abdominal:
        problems.append("no abdominal channels")
    lens = {len(c.data) for c in frame.channels}
    if len(lens) > 1:
        problems.append(f"channels differ in length: {sorted(lens)}")
    if frame.fs < 100:
        problems.append(f"fs={frame.fs} Hz is too low to time fetal beats")
    for c in frame.channels:
        if not np.all(np.isfinite(c.data)):
            problems.append(f"{c.name}: contains NaN/inf")
    return problems
