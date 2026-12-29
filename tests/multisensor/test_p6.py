"""Faithfulness of the streaming P6 port. Needs the CTU-UHB raw records and frozen artifacts."""
import importlib
import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest

from src.multisensor.p6 import (P6Model, build_state_trajectory, risk_from_ph, stream_windows)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(REPO, "data", "raw", "ctu-chb-intrapartum")
ROLL = os.path.join(REPO, "results", "phase8_rolling", "rolling_predictions.csv")
PIDS = ["1001", "1002", "1010", "1020", "1030", "1040"]

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(RAW, "1001.dat")),
                                reason="CTU-UHB raw data not present")
warnings.filterwarnings("ignore")


def _load(pid):
    from ingestion import load_ctu_chb_record
    fhr, uc, _ = load_ctu_chb_record(os.path.join(RAW, pid))
    return fhr[-14400:], uc[-14400:]


@pytest.fixture(scope="module")
def model():
    return P6Model()


def test_window_features_and_huber_match_stored_phase8(model):
    df = pd.read_csv(ROLL)
    df["patient_id"] = df.patient_id.astype(str)
    for pid in PIDS[:3]:
        fhr, uc = _load(pid)
        raw, starts = stream_windows(fhr, uc)
        d = df[df.patient_id == pid]
        fold = int(d.fold.iloc[0])
        ours = pd.Series(model.huber_ph(raw)[:, fold], index=starts)
        ref = d.set_index("start_sample").predicted_ph_huber
        assert set(ours.index) == set(ref.index)
        assert np.abs(ours[ref.index] - ref).max() < 1e-3        # stored values are rounded to 4 dp


def test_state_trajectory_matches_original_phase9b_9c_scripts(tmp_path, monkeypatch, model):
    """Run the repo's original scripts on the same inputs and compare all 40 columns."""
    df = pd.read_csv(ROLL)
    df["patient_id"] = df.patient_id.astype(str)
    raws, risks, rows = [], [], []
    for pid in PIDS:
        fhr, uc = _load(pid)
        raw, starts = stream_windows(fhr, uc)
        raws.append(raw)
        risks.append(risk_from_ph(model.huber_ph(raw).mean(axis=1)))
        rows += [(pid, s) for s in starts]
    X_raw = np.vstack(raws).astype(np.float32)
    risk = np.concatenate(risks)
    roll = pd.DataFrame({"patient_id": [r[0] for r in rows], "risk_prob_proxy": risk,
                         "time_before_delivery_min": np.zeros(len(rows))})

    os.makedirs(tmp_path / "in", exist_ok=True)
    roll.to_csv(tmp_path / "in" / "roll.csv", index=False)
    json.dump({"assignment": {p: [0, "train"] for p in PIDS}}, open(tmp_path / "in" / "folds.json", "w"))
    np.savez(tmp_path / "in" / "p9a.npz", X_temporal=X_raw)

    monkeypatch.chdir(tmp_path)               # the scripts create results/ dirs at import time
    p9b = importlib.import_module("scripts.phase9b_deterioration_features")
    p9c = importlib.import_module("scripts.phase9c_state_trajectory")
    for mod, upd in ((p9b, dict(FOLDS_PATH="in/folds.json", ROLLING_PATH="in/roll.csv",
                                FEATURES_P9A="in/p9a.npz", OUT_DIR=str(tmp_path / "o9b"))),
                     (p9c, dict(FOLDS_PATH="in/folds.json", ROLLING_PATH="in/roll.csv",
                                FEATURES_P9B=str(tmp_path / "o9b" / "deterioration_features.npz"),
                                OUT_DIR=str(tmp_path / "o9c")))):
        for k, v in upd.items():
            monkeypatch.setattr(mod, k, v)
    os.makedirs(tmp_path / "o9b", exist_ok=True)
    os.makedirs(tmp_path / "o9c", exist_ok=True)
    p9b.extract_deterioration_features()
    p9c.extract_state_trajectories()
    ref = np.load(tmp_path / "o9c" / "state_trajectory_features.npz")["X_state_trajectory"]

    ours = np.vstack([build_state_trajectory(r, k) for r, k in zip(raws, risks)])
    assert ours.shape == ref.shape == (len(rows), 40)
    np.testing.assert_allclose(ours, ref, rtol=1e-4, atol=1e-5)
    assert len(np.unique(ref[:, 25])) > 1                      # states actually vary: not a trivial match


def test_trajectory_is_causal(model):
    fhr, uc = _load("1010")
    raw, _ = stream_windows(fhr, uc)
    risk = risk_from_ph(model.huber_ph(raw).mean(axis=1))
    full = build_state_trajectory(raw, risk)
    for k in range(3, len(raw)):
        part = build_state_trajectory(raw[:k], risk[:k])
        np.testing.assert_allclose(part[-1], full[k - 1], rtol=1e-5, atol=1e-6)


def test_predict_stream_outputs(model):
    fhr, uc = _load("1001")
    r = model.predict_stream(fhr, uc)
    assert 0 <= r.probability <= 1 and r.sigma >= 0 and r.n_windows == 17
    assert len(r.drivers) == 5 and len(r.fold_scores) == 5


def test_too_short_stream_gives_none(model):
    assert model.predict_stream(np.full(1000, 140.0), np.zeros(1000)) is None
