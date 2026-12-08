"""
End-to-end orchestration:

  sensors -> maternal-reference separation -> channel selection w/ quality
          -> FIGO features + model prediction -> uncertainty-gated alert + explanation
"""
from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple

import numpy as np

from src.figo_state.epochs import EPOCH_SAMPLES

from .figo_report import FigoReport, build_report
from .quality import QualityConfig, select_channels
from .separation import separate
from .types import ChannelResult, MaternalReference, SelectionResult, SensorFrame
from .uncertainty import Alert, UncertaintyConfig, decide


class Predictor(Protocol):
    def predict(self, sel: SelectionResult, report: FigoReport) -> Tuple[float, float]:
        """Return (probability of distress, model standard deviation)."""


class PlaceholderFigoPredictor:
    """STAND-IN until the locked P6 model is wired to this input path.

    Maps the latest readable FIGO state to a fixed risk. Not a trained or
    validated model; it exists so the uncertainty gate and the explanation
    layer can be exercised end to end.
    """
    RISK = {"Normal": (0.08, 0.06), "Suspicious": (0.40, 0.20), "Pathological": (0.80, 0.10)}

    def predict(self, sel, report):
        for e in reversed(report.epochs):
            if e.readable and e.figo_state in self.RISK:
                return self.RISK[e.figo_state]
        return 0.5, 0.5


@dataclass
class PipelineOutput:
    maternal: MaternalReference
    channels: List[ChannelResult]
    selection: SelectionResult
    report: FigoReport
    alert: Alert

    def summary(self) -> str:
        lines = [self.alert.message, "", "FIGO findings and signal status per epoch:", self.report.to_text()]
        return "\n".join(lines)


def run(frame: SensorFrame, predictor: Optional[Predictor] = None,
        quality_cfg: QualityConfig = QualityConfig(),
        unc_cfg: UncertaintyConfig = UncertaintyConfig()) -> PipelineOutput:
    predictor = predictor or PlaceholderFigoPredictor()
    mref, results = separate(frame)
    sel = select_channels(results, frame.uc, frame.uc_fs, frame.duration_s, quality_cfg)
    report = build_report(sel)

    p, sigma = predictor.predict(sel, report)
    # alert quality = quality over the same trailing epoch the finding comes from
    tail = sel.quality_4hz[-EPOCH_SAMPLES:]
    q = float(tail.mean()) if len(tail) else 0.0
    alert = decide(p, sigma, q, unc_cfg)
    return PipelineOutput(mref, results, sel, report, alert)
