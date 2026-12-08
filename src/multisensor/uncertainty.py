"""
Stage 4a -- uncertainty-aware output.

Three outputs, never a forced binary:

    NORMAL         model confident the risk is below the alert threshold
    DISTRESS       model confident the risk is above it
    INDETERMINATE  cannot judge -- and the reason is always stated:
                     SIGNAL_QUALITY     signal too poor to judge
                     MODEL_UNCERTAINTY  signal fine, model not decisive

How the signal-quality score (stage 2) and the model's own uncertainty
combine:

  1. Hard gate: quality < q_min  ->  INDETERMINATE (signal). The model's
     number is not shown as a finding, because it was computed on a signal
     that mostly is not there.
  2. Soft effect: between q_min and 1, poorer signal widens the effective
     uncertainty,
         sigma_eff = sqrt(sigma_model^2 + (k_q * (1 - quality))^2)
     so a borderline score on a mediocre signal is not called as confidently
     as the same score on a clean one.
  3. Decision on the interval p +/- z * sigma_eff against the threshold:
         lower bound >= threshold -> DISTRESS
         upper bound <  threshold -> NORMAL
         otherwise                -> INDETERMINATE (model uncertainty)

The 0.35 threshold is a placeholder chosen from P6's IN-SAMPLE score
distribution on CTU-UHB (flags ~22% of patients; in-sample sensitivity 0.50,
specificity 0.85, PPV 0.45). P6 has no locked operating point, and in-sample
figures are optimistic. All thresholds below are placeholders. They have NOT been tuned or
validated; the right values come from a calibration study that trades the
abstention rate against error rate on real recordings.
"""
from dataclasses import dataclass
from enum import Enum

import numpy as np


class AlertState(str, Enum):
    NORMAL = "normal"
    DISTRESS = "distress"
    INDETERMINATE = "indeterminate"


class AbstainReason(str, Enum):
    NONE = "none"
    SIGNAL_QUALITY = "signal_quality"
    MODEL_UNCERTAINTY = "model_uncertainty"


@dataclass
class UncertaintyConfig:
    q_min: float = 0.5               # below this the signal is too poor to judge
    threshold: float = 0.35          # P6 risk threshold for DISTRESS (PLACEHOLDER, see below)
    z: float = 1.0                   # interval half-width in sigma_eff
    k_q: float = 0.3                 # how strongly poor signal inflates uncertainty


@dataclass
class Alert:
    state: AlertState
    reason: AbstainReason
    probability: float
    sigma_model: float
    sigma_effective: float
    quality: float
    message: str


def decide(probability: float, sigma_model: float, quality: float,
           cfg: UncertaintyConfig = UncertaintyConfig()) -> Alert:
    q = float(np.clip(quality, 0.0, 1.0))
    p = float(np.clip(probability, 0.0, 1.0))
    s_eff = float(np.hypot(sigma_model, cfg.k_q * (1.0 - q)))

    if q < cfg.q_min:
        return Alert(AlertState.INDETERMINATE, AbstainReason.SIGNAL_QUALITY, p,
                     sigma_model, s_eff, q,
                     f"Signal too poor to judge (quality {q:.2f} < {cfg.q_min:.2f}). "
                     "No risk estimate is reported.")
    lo, hi = p - cfg.z * s_eff, p + cfg.z * s_eff
    if lo >= cfg.threshold:
        return Alert(AlertState.DISTRESS, AbstainReason.NONE, p, sigma_model, s_eff, q,
                     f"Distress alert: risk {p:.2f} (lower bound {lo:.2f} >= {cfg.threshold:.2f}), "
                     f"signal quality {q:.2f}.")
    if hi < cfg.threshold:
        return Alert(AlertState.NORMAL, AbstainReason.NONE, p, sigma_model, s_eff, q,
                     f"No alert: risk {p:.2f} (upper bound {hi:.2f} < {cfg.threshold:.2f}), "
                     f"signal quality {q:.2f}.")
    return Alert(AlertState.INDETERMINATE, AbstainReason.MODEL_UNCERTAINTY, p, sigma_model, s_eff, q,
                 f"Cannot decide: risk {p:.2f}, interval [{lo:.2f}, {hi:.2f}] straddles the "
                 f"{cfg.threshold:.2f} threshold. Signal itself is adequate (quality {q:.2f}); "
                 "review the FIGO findings.")
