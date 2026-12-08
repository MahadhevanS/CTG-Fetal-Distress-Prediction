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
from .uncertainty import AbstainReason, Alert, UncertaintyConfig, decide, missing_input_alert


class Predictor(Protocol):
    def predict(self, sel: SelectionResult, report: FigoReport) -> Tuple[float, float]:
        """Return (probability of distress, model standard deviation)."""


class P6Predictor:
    """The locked P6 model on the selected FHR/UC (see p6.py for the exact chain).

    sigma = sqrt(sigma_huber^2 + sigma_floor^2). sigma_huber is the real
    disagreement between the 5 frozen Huber fold models (tiny: median ~0.007
    on CTU-UHB). sigma_floor is a PLACEHOLDER for everything that spread does
    not capture (logistic-regression parameter uncertainty, calibration,
    domain shift to a new sensor set). It was not estimated from data; without
    it the model-uncertainty branch of the gate would almost never fire.
    """

    def __init__(self, sigma_floor: float = 0.05, model=None):
        from .p6 import P6Model
        self.model = model or P6Model()
        self.sigma_floor = sigma_floor
        self.last = None

    def predict(self, sel, report):
        self.last = self.model.predict_stream(sel.fhr_4hz, sel.uc_4hz)
        if self.last is None:                     # < 20 min of usable signal
            return 0.5, 1.0
        return self.last.probability, float(np.hypot(self.last.sigma, self.sigma_floor))


class URMPredictor:
    """The Unified Risk Model: P6 window scores -> TAM -> fused with parity (urm.py).

    parity is an admission-record input, not a sensor measurement. Without it
    the model is not run and the alert abstains (MISSING_INPUT).
    sigma = sqrt(sigma_huber^2 + sigma_cal^2): sigma_huber is the spread over
    the 5 frozen Huber fold models (tiny), sigma_cal the Phase 26 calibration
    error of the URM (ECE ~0.04-0.06; see urm.py).
    """

    def __init__(self, parity: Optional[float] = None, sigma_cal: float = None, model=None):
        from .urm import URM_CAL_SIGMA, URMModel
        self.model = model or URMModel()
        self.parity = parity
        self.sigma_cal = URM_CAL_SIGMA if sigma_cal is None else sigma_cal
        self.last = None
        self.missing_input = "parity" if parity is None or not np.isfinite(float(parity)) else None

    def predict(self, sel, report):
        if self.missing_input:
            return 0.5, 1.0
        self.last = self.model.predict_stream(sel.fhr_4hz, sel.uc_4hz, self.parity)
        if self.last is None:                     # < 20 min of usable signal
            return 0.5, 1.0
        return self.last.probability, float(np.hypot(self.last.sigma, self.sigma_cal))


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
    risk: object = None              # URMResult (or P6Result) when a model produced the score

    def summary(self) -> str:
        lines = [self.alert.message]
        r = self.risk
        if r is not None and hasattr(r, "p_tam"):
            lines.append(f"URM {r.probability:.3f} = 0.35 x TAM {r.p_tam:.3f} + 0.65 x parity model {r.p_parity:.3f}; "
                         f"top P6 drivers: " + ", ".join(f"{n} ({c:+.2f})" for n, _, c in r.drivers[:3]))
        lines += ["", "FIGO findings and signal status per epoch:", self.report.to_text()]
        return "\n".join(lines)


def default_predictor(parity: Optional[float] = None) -> Predictor:
    """URM when its frozen artifacts are present, otherwise the FIGO stand-in."""
    try:
        return URMPredictor(parity)
    except Exception:                         # artifacts missing / unreadable
        return PlaceholderFigoPredictor()


def alert_quality(sel: SelectionResult) -> float:
    """Quality the alert gate sees: the worse of the last 10 min and the last 2 min.

    A 10-minute mean alone would still say "fine" five minutes into a total
    dropout; the 2-minute term catches a recent loss.
    """
    q = sel.quality_4hz
    if not len(q):
        return 0.0
    return float(min(q[-EPOCH_SAMPLES:].mean(), q[-480:].mean()))


def run(frame: SensorFrame, predictor: Optional[Predictor] = None, parity: Optional[float] = None,
        quality_cfg: QualityConfig = QualityConfig(),
        unc_cfg: UncertaintyConfig = UncertaintyConfig(), streaming: bool = False) -> PipelineOutput:
    """`streaming=True` runs stage 1 through the causal overlap-and-commit separator."""
    predictor = predictor or default_predictor(parity)
    if streaming:
        from .streaming import separate_streaming
        mref, results = separate_streaming(frame)
    else:
        mref, results = separate(frame)
    sel = select_channels(results, frame.uc, frame.uc_fs, frame.duration_s, quality_cfg)
    report = build_report(sel)

    p, sigma = predictor.predict(sel, report)
    # alert quality = quality over the same trailing epoch the finding comes from
    q = alert_quality(sel)
    missing = getattr(predictor, "missing_input", None)
    alert = decide(p, sigma, q, unc_cfg)
    if missing and alert.reason != AbstainReason.SIGNAL_QUALITY:
        alert = missing_input_alert(missing, q)
    return PipelineOutput(mref, results, sel, report, alert, getattr(predictor, 'last', None))
