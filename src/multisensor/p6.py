"""
The locked Phase 12.1 "P6" model, applied to the multi-sensor pipeline's output.

P6 is NOT retrained or modified. This module only re-implements, in streaming
form, the feature chain that produced its inputs, and loads the frozen
artifacts from models/external_validation_handoff/:

  selected FHR/UC (4 Hz, 0 = missing)
    -> 20-min window, 2.5-min stride          (pipeline_clinical.py constants)
    -> 8 clinical + 11 extended descriptors   (= the 19 "raw" features)
    -> frozen Huber pH models -> risk feature (mean of the 5 fold models)
    -> 6 domain severities, 5-state research state, trajectory operators,
       occupancy proportions, EWMA risk       (phase9b / phase9c logic)
    -> 40-D vector -> p6_final_scaler -> p6_final_classifier -> risk in [0,1]

Faithfulness is checked in tests/multisensor/test_p6.py against the repo's own
phase9b/9c scripts (feature-for-feature) and against the stored Phase 8 Huber
predictions on a real CTU-UHB recording.

What this is and is not: the window score is the model's acidemia-risk output,
exactly as used in Phases 8-16. Its measured discrimination is modest (locked
CV AUROC 0.69, held-out 0.65) and it has never been validated on this sensor
set or on any external cohort. It is not a diagnostic.

Model uncertainty: the only frozen source of model disagreement is the 5
fold-wise Huber models. sigma_model is the std of P6's score when the Huber
risk feature (and its EWMA) is taken from each fold model in turn. It reflects
that one component only; it is not a full predictive interval.
"""
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

_PRE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preprocessing")
if os.path.abspath(_PRE) not in sys.path:
    sys.path.insert(0, os.path.abspath(_PRE))

from filtering import apply_lowpass_filter, interpolate_missing, remove_spikes  # noqa: E402
from baseline import calculate_iterative_baseline  # noqa: E402
from features import calculate_variability, detect_accelerations, detect_decelerations  # noqa: E402

from src.knowledge.extended_features import (EXTENDED_FEATURE_NAMES,  # noqa: E402
                                             extract_extended_features)

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
P6_DIR = os.path.join(REPO, "models", "external_validation_handoff")
HUBER_DIR = os.path.join(REPO, "models", "continuous_clinical_huber")

FS = 4.0
WINDOW = 4800            # 20 min
STRIDE = 600             # 2.5 min
WINDOW_MAX_MISSING = 0.5
FHR_MIN_BPM, FHR_MAX_BPM = 50.0, 240.0

RAW_NAMES = (["baseline", "stv", "ltv", "accels", "decel_early", "decel_late",
              "decel_variable", "decel_prolonged"] + EXTENDED_FEATURE_NAMES)
DOMAINS = ["baseline", "variability", "acceleration", "deceleration", "uterine", "coupling"]
FEATURE_NAMES = ([f"raw:{n}" for n in RAW_NAMES] + [f"severity:{d}" for d in DOMAINS] +
                 ["current_state", "vel_1step", "vel_4step", "accel_step", "state_persist",
                  "reversal", "multidomain_n", "multidomain_c",
                  "occupancy_p0", "occupancy_p1", "occupancy_p2", "occupancy_p3", "occupancy_p4",
                  "huber_risk", "ewma_risk"])
STATE_NAMES = ["Stable", "Emerging abnormality", "Persistent abnormality",
               "Progressive deterioration", "Severe multidomain deterioration"]


# --------------------------------------------------------------------------
# 1. window -> 19 raw features (same operations, same order as pipeline_clinical.py)
# --------------------------------------------------------------------------
def window_features(raw_fhr: np.ndarray, raw_uc: np.ndarray, fs: float = FS) -> Optional[np.ndarray]:
    """19 raw features for one 20-min window, or None if too much is missing."""
    if float(np.mean(raw_fhr == 0.0)) > WINDOW_MAX_MISSING:
        return None
    f = remove_spikes(raw_fhr.astype(np.float64).copy(), fs=fs)
    f = interpolate_missing(f, clip_min=FHR_MIN_BPM, clip_max=FHR_MAX_BPM)
    f = apply_lowpass_filter(f, fs=fs)
    u = apply_lowpass_filter(raw_uc.astype(np.float64).copy(), fs=fs)
    baseline = calculate_iterative_baseline(f)
    stv, ltv = calculate_variability(f, fs=fs, baseline=baseline)
    accels = detect_accelerations(f, baseline, fs=fs)
    decels = detect_decelerations(f, baseline, u, fs=fs)
    base_val = float(np.mean(baseline))
    core = np.array([base_val, stv, ltv, float(accels), float(decels["early"]),
                     float(decels["late"]), float(decels["variable"]),
                     float(decels["prolonged"])], dtype=np.float32)
    ext = extract_extended_features((f - baseline).astype(np.float32),
                                    u.astype(np.float32), base_val, fs=fs)
    return np.concatenate([core, np.asarray(ext, dtype=np.float32)])


def stream_windows(fhr: np.ndarray, uc: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Raw-19 features for every usable window; returns (n,19) and the start samples."""
    feats, starts = [], []
    for s in range(0, len(fhr) - WINDOW + 1, STRIDE):
        x = window_features(fhr[s:s + WINDOW], uc[s:s + WINDOW])
        if x is not None:
            feats.append(x)
            starts.append(s)
    return (np.array(feats, dtype=np.float32) if feats else np.zeros((0, 19), np.float32)), starts


# --------------------------------------------------------------------------
# 2. raw-19 + Huber risk sequence -> 40-D (phase9b + phase9c logic, causal)
# --------------------------------------------------------------------------


def domain_severities(X: np.ndarray) -> np.ndarray:
    s_base = np.maximum(0, X[:, 0] - 160) / 20.0 + np.maximum(0, 110 - X[:, 0]) / 20.0
    s_var = np.maximum(0, 3.5 - X[:, 1]) / 2.0 + np.maximum(0, 20.0 - X[:, 2]) / 10.0
    s_acc = np.maximum(0, 2.0 - X[:, 3]) / 2.0
    s_dec = (X[:, 5] * 2.0 + X[:, 7] * 3.0 + X[:, 8] / 30.0 + X[:, 10] / 5.0) / 4.0
    s_uc = (np.maximum(0, X[:, 14] - 5.0) + X[:, 15] * 2.0) / 2.0
    s_coup = (np.maximum(0, X[:, 17] - 20.0) / 20.0 + X[:, 18]) / 2.0
    return np.column_stack([s_base, s_var, s_acc, s_dec, s_uc, s_coup])


def build_state_trajectory(raw19: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """40-D P6 input for every window of ONE recording, in time order.

    Direct port of scripts/phase9b_deterioration_features.py (research state)
    and scripts/phase9c_state_trajectory.py (trajectory + 40-D assembly),
    restricted to the columns P6 uses. Each row depends only on windows up to
    and including itself.
    """
    n = len(raw19)
    X = raw19.astype(np.float32)
    sev = domain_severities(X)
    t_steps = np.array([0.0, 2.5, 5.0, 7.5])
    t_bar = t_steps.mean()
    t_den = np.sum((t_steps - t_bar) ** 2)
    abn = (sev > 0.3).astype(np.float32)

    state = np.zeros(n, np.int32)
    md_n_9b = np.zeros(n, np.float32)
    md_p_9b = np.zeros(n, np.float32)
    for i in range(n):
        d_dom = sev[i] - sev[i - 1] if i > 0 else np.zeros(6, np.float32)
        k0 = max(0, i - 3)
        hist = sev[k0:i + 1]
        if len(hist) < 4:
            hist = np.vstack([np.repeat(hist[:1], 4 - len(hist), axis=0), hist])
        sl = np.sum((t_steps[:, None] - t_bar) * (hist - hist.mean(axis=0)), axis=0) / t_den
        persist = np.sum(abn[k0:i + 1], axis=0)
        conc = np.sum((sev[i] > 0.3) & (sl >= -0.01))
        md_n_9b[i] = conc
        if i >= 1:
            prev = md_n_9b[i - 1]
            md_p_9b[i] = (min(4.0, md_p_9b[i - 1] + 1.0) if (conc >= 2 and prev >= 2)
                          else 1.0 if conc >= 2 else 0.0)
        else:
            md_p_9b[i] = 1.0 if conc >= 2 else 0.0
        max_sev, max_pers = np.max(sev[i]), np.max(persist)
        if max_sev > 1.0 and conc >= 2 and md_p_9b[i] >= 2:
            state[i] = 4
        elif conc >= 2 and (np.max(sl) > 0.05 or md_p_9b[i] >= 2):
            state[i] = 3
        elif max_pers >= 2:
            state[i] = 2
        elif max_sev > 0.3 or np.max(d_dom) > 0.1:
            state[i] = 1
        else:
            state[i] = 0

    v1 = np.zeros(n, np.float32); v4 = np.zeros(n, np.float32); ac = np.zeros(n, np.float32)
    per = np.zeros(n, np.float32); rev = np.zeros(n, np.float32)
    mdn = np.zeros(n, np.float32); mdc = np.zeros(n, np.float32)
    occ = np.zeros((n, 5), np.float32)
    cur = 1.0
    for i in range(n):
        if i > 0:
            v1[i] = float(state[i] - state[i - 1])
            rev[i] = 1.0 if state[i] < state[i - 1] else 0.0
        v4[i] = (float(state[i] - state[i - 3]) / 3.0 if i >= 3
                 else float(state[i] - state[0]) / float(i) if i > 0 else 0.0)
        if i > 1:
            ac[i] = v1[i] - float(state[i - 1] - state[i - 2])
        cur = cur + 1.0 if (i > 0 and state[i] == state[i - 1]) else 1.0
        per[i] = cur
        nd = float(np.sum(sev[i] > 0.3))
        mdn[i] = nd
        if i > 0:
            mdc[i] = (min(4.0, mdc[i - 1] + 1.0) if (nd >= 2 and mdn[i - 1] >= 2)
                      else 1.0 if nd >= 2 else 0.0)
        else:
            mdc[i] = 1.0 if nd >= 2 else 0.0
        hist = state[:i + 1]
        for k in range(5):
            occ[i, k] = float(np.sum(hist == k)) / float(i + 1)

    ewma = np.zeros(n, np.float32)
    if n:
        c = risk[0]
        for i, r in enumerate(risk):
            c = 0.3 * r + 0.7 * c
            ewma[i] = c
    return np.column_stack([X, sev, state[:, None], v1[:, None], v4[:, None], ac[:, None],
                            per[:, None], rev[:, None], mdn[:, None], mdc[:, None], occ,
                            risk[:, None], ewma[:, None]])


# --------------------------------------------------------------------------
# 3. the model
# --------------------------------------------------------------------------
def risk_from_ph(pred_ph):
    return 1.0 / (1.0 + np.exp(15.0 * (np.asarray(pred_ph) - 7.15)))


@dataclass
class P6Result:
    probability: float
    sigma: float
    n_windows: int
    window_scores: np.ndarray            # P6 score per usable window (ensemble Huber)
    window_starts_min: np.ndarray
    fold_scores: np.ndarray              # latest-window score per Huber fold model
    research_state: int
    drivers: List[Tuple[str, float, float]]   # (feature, scaled value, contribution to logit)
    features: np.ndarray


class P6Model:
    def __init__(self, p6_dir: str = P6_DIR, huber_dir: str = HUBER_DIR):
        with warnings.catch_warnings():       # artifacts were pickled under scikit-learn 1.7.2
            warnings.simplefilter("ignore")
            self.scaler = joblib.load(os.path.join(p6_dir, "p6_final_scaler.joblib"))
            self.clf = joblib.load(os.path.join(p6_dir, "p6_final_classifier.joblib"))
            self.hub = [joblib.load(os.path.join(huber_dir, f"huber_fold_{i}.joblib")) for i in range(5)]
            self.hub_sc = [joblib.load(os.path.join(huber_dir, f"scaler_fold_{i}.joblib")) for i in range(5)]

    def huber_ph(self, raw19: np.ndarray) -> np.ndarray:
        """(n, 5) predicted pH, one column per frozen fold model."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.column_stack([m.predict(s.transform(raw19)) for m, s in zip(self.hub, self.hub_sc)])

    def _score(self, X40: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.clf.predict_proba(self.scaler.transform(X40))[:, 1]

    def score_recording(self, raw19: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (ensemble window scores, per-fold window scores (n,5), 40-D features)."""
        ph = self.huber_ph(raw19)
        risk_ens = risk_from_ph(ph.mean(axis=1))
        X40 = build_state_trajectory(raw19, risk_ens)
        s_ens = self._score(X40)
        s_fold = np.column_stack([self._score(build_state_trajectory(raw19, risk_from_ph(ph[:, k])))
                                  for k in range(5)])
        return s_ens, s_fold, X40

    def predict_stream(self, fhr_4hz: np.ndarray, uc_4hz: np.ndarray) -> Optional[P6Result]:
        raw19, starts = stream_windows(fhr_4hz, uc_4hz)
        if len(raw19) == 0:
            return None
        s_ens, s_fold, X40 = self.score_recording(raw19)
        last = X40[-1:]
        z = self.scaler.transform(last)[0]
        contrib = z * self.clf.coef_[0]
        top = np.argsort(-np.abs(contrib))[:5]
        drivers = [(FEATURE_NAMES[j], float(z[j]), float(contrib[j])) for j in top]
        return P6Result(probability=float(s_ens[-1]), sigma=float(np.std(s_fold[-1])),
                        n_windows=len(raw19), window_scores=s_ens,
                        window_starts_min=np.array(starts) / FS / 60.0,
                        fold_scores=s_fold[-1], research_state=int(X40[-1, 25]),
                        drivers=drivers, features=X40[-1])
