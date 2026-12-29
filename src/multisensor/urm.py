"""
The Unified Risk Model (URM), applied to the multi-sensor pipeline's output.

    PRS (P6) -> TAM -> MCM (parity) -> URM,   URM(t) = alpha * p_TAM(t) + (1 - alpha) * p_MCM

(docs/phase18_deployable_fusion_protocol.md, docs/external_validation_master_protocol.md)

  PRS  p6.P6Model: the frozen P6 window score r_t, one per 20-min window.
  TAM  the frozen Model-3 attention pooler (model3_final_scorer.pt): a softmax-
       weighted average of the r_t seen so far, weights from (r_t, elapsed_t).
       Causal: p_TAM(t) uses only windows up to t.
  MCM  the frozen parity model (StandardScaler + LogisticRegression C=1.0 on
       raw parity). Constant for a patient. PARITY IS AN INPUT, NOT A
       MEASUREMENT: it comes from the admission record, not from the sensors.
  alpha = 0.35, frozen (Phase 18). Parity therefore carries ~65% of the score.

Nothing here is retrained. Artifacts are the "final" ones fitted once on all
547 CTU-UHB patients (models/external_validation_handoff/), so CTU-UHB scores
from them are in-sample.

Operating point: URM_THRESHOLD = 0.2101, the mean over the 5 canonical folds of
the threshold chosen at 80% target sensitivity (Phase 26,
results/phase26_clinical_evaluation/operating_point_80pct.json). In canonical
CV that point gave sensitivity 0.86, specificity 0.38, PPV 0.26 and 0.49
false alerts per patient. It is a high-sensitivity, high-false-alert setting,
and it is a CV threshold: it was not re-derived for the final-fit artifacts.

Uncertainty: sigma_model is the spread of the URM score when P6's Huber risk
feature comes from each of the 5 frozen fold models in turn (small). The alert
adds a calibration term, URM_CAL_SIGMA, taken from Phase 26: URM's mean
absolute calibration error (ECE) at delivery is 0.038 in CV and 0.063 on the
held-out test split; 0.05 is used. ECE is a mean absolute error, so this is a
proxy for a standard deviation, not an exact one.
"""
import os
import warnings
from dataclasses import dataclass
from typing import List, Optional

import joblib
import numpy as np
import torch

from src.models.phase16_causal_attention import (AttentionScorer, pooled_prediction_from_logits,
                                                 score_full_sequence)

from .p6 import FS, P6_DIR, P6Model, STRIDE, stream_windows

ALPHA = 0.35
URM_THRESHOLD = 0.2101
URM_CAL_SIGMA = 0.05


def elapsed_minutes(starts: List[int]) -> np.ndarray:
    """Minutes since the first retained window, as in the frozen training code."""
    s = np.asarray(starts, dtype=np.float64) / (FS * 60.0)
    return (s - s[0]).astype(np.float32)


@dataclass
class URMResult:
    probability: float               # URM at the latest window
    sigma: float                     # spread over the 5 Huber fold variants
    p_tam: float
    p_parity: float
    running: np.ndarray              # URM after each usable window
    window_starts_min: np.ndarray    # window start times (min since stream start)
    p6_window_scores: np.ndarray
    drivers: list                    # P6 drivers of the latest window score
    n_windows: int


class URMModel:
    def __init__(self, p6: Optional[P6Model] = None, p6_dir: str = P6_DIR, alpha: float = ALPHA):
        self.p6 = p6 or P6Model()
        self.alpha = alpha
        self.tam = AttentionScorer(in_dim=2, hidden=8)
        self.tam.load_state_dict(torch.load(os.path.join(p6_dir, "model3_final_scorer.pt"),
                                            map_location="cpu", weights_only=True))
        self.tam.eval()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.par_scaler = joblib.load(os.path.join(p6_dir, "parity_final_scaler.joblib"))
            self.par_clf = joblib.load(os.path.join(p6_dir, "parity_final_model.joblib"))

    # -- MCM ---------------------------------------------------------------
    def p_parity(self, parity: float) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(self.par_clf.predict_proba(self.par_scaler.transform([[float(parity)]]))[0, 1])

    # -- TAM ---------------------------------------------------------------
    def tam_running(self, r_seq: np.ndarray, elapsed: np.ndarray) -> np.ndarray:
        """p_TAM after each window k = 1..T (causal prefixes)."""
        r = torch.tensor(r_seq, dtype=torch.float32)
        e = torch.tensor(elapsed, dtype=torch.float32)
        with torch.no_grad():
            logits = score_full_sequence(self.tam, r, e, use_elapsed=True)
            return np.array([float(pooled_prediction_from_logits(logits, r, k)[0])
                             for k in range(1, len(r) + 1)])

    def fuse(self, p_tam, p_par):
        return self.alpha * np.asarray(p_tam) + (1.0 - self.alpha) * p_par

    # -- stream ------------------------------------------------------------
    def prepare(self, fhr_4hz: np.ndarray, uc_4hz: np.ndarray):
        """The parity-independent, expensive part: window features and P6 scores."""
        raw19, starts = stream_windows(fhr_4hz, uc_4hz)
        if len(raw19) == 0:
            return None
        s_ens, s_fold, X40 = self.p6.score_recording(raw19)
        return dict(starts=starts, s_ens=s_ens, s_fold=s_fold, X40=X40, el=elapsed_minutes(starts),
                    tam=self.tam_running(s_ens, elapsed_minutes(starts)))

    def finish(self, prep, parity: float) -> URMResult:
        """Fuse a prepared stream with a parity value."""
        from .p6 import FEATURE_NAMES
        pp = self.p_parity(parity)
        running = self.fuse(prep["tam"], pp)
        fold_last = [float(self.fuse(self.tam_running(prep["s_fold"][:, k], prep["el"]), pp)[-1])
                     for k in range(5)]
        z = self.p6.scaler.transform(prep["X40"][-1:])[0]
        contrib = z * self.p6.clf.coef_[0]
        top = np.argsort(-np.abs(contrib))[:5]
        return URMResult(probability=float(running[-1]), sigma=float(np.std(fold_last)),
                         p_tam=float(prep["tam"][-1]), p_parity=pp, running=running,
                         window_starts_min=np.array(prep["starts"]) / FS / 60.0,
                         p6_window_scores=prep["s_ens"],
                         drivers=[(FEATURE_NAMES[j], float(z[j]), float(contrib[j])) for j in top],
                         n_windows=len(prep["starts"]))

    def predict_stream(self, fhr_4hz: np.ndarray, uc_4hz: np.ndarray, parity: float
                       ) -> Optional[URMResult]:
        prep = self.prepare(fhr_4hz, uc_4hz)
        return None if prep is None else self.finish(prep, parity)
