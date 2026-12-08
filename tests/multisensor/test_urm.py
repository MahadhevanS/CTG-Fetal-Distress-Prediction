"""URM = alpha * TAM + (1 - alpha) * parity: faithfulness and behaviour."""
import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.phase16_causal_attention import predict_all_prefixes
from src.multisensor.pipeline import URMPredictor, run
from src.multisensor.simulator import simulate
from src.multisensor.uncertainty import AbstainReason, AlertState
from src.multisensor.urm import ALPHA, URM_THRESHOLD, URMModel, elapsed_minutes

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(REPO, "data", "raw", "ctu-chb-intrapartum")
META = os.path.join(RAW, "clinical_metadata.csv")
warnings.filterwarnings("ignore")
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(RAW, "1001.dat")),
                                reason="CTU-UHB raw data not present")


@pytest.fixture(scope="module")
def urm():
    return URMModel()


def test_tam_streaming_equals_original_prefix_function(urm):
    rng = np.random.default_rng(0)
    r = rng.uniform(0.05, 0.7, 14).astype(np.float32)
    starts = list(range(0, 14 * 600, 600))
    el = elapsed_minutes(starts)
    ref = predict_all_prefixes(urm.tam, torch.tensor(r), torch.tensor(el), True, len(r))
    np.testing.assert_allclose(urm.tam_running(r, el), ref, rtol=1e-6)


def test_tam_is_causal(urm):
    rng = np.random.default_rng(1)
    r = rng.uniform(0.05, 0.7, 12).astype(np.float32)
    el = elapsed_minutes(list(range(0, 12 * 600, 600)))
    full = urm.tam_running(r, el)
    for k in range(2, 12):
        np.testing.assert_allclose(urm.tam_running(r[:k], el[:k])[-1], full[k - 1], rtol=1e-6)


def test_fusion_equation_and_parity_direction(urm):
    assert ALPHA == 0.35
    assert urm.fuse(0.4, 0.2) == pytest.approx(0.35 * 0.4 + 0.65 * 0.2)
    pp = [urm.p_parity(k) for k in range(5)]
    assert all(a > b for a, b in zip(pp, pp[1:]))            # more births -> lower predicted risk


@needs_data
def test_real_record_url_components_add_up(urm):
    from ingestion import load_ctu_chb_record
    fhr, uc, _ = load_ctu_chb_record(os.path.join(RAW, "1495"))
    par = pd.read_csv(META).set_index("record_id").loc[1495, "parity"]
    r = urm.predict_stream(fhr[-14400:], uc[-14400:], par)
    assert r.probability == pytest.approx(ALPHA * r.p_tam + (1 - ALPHA) * r.p_parity)
    assert r.n_windows == 17 and 0 <= r.probability <= 1
    lo = urm.predict_stream(fhr[-14400:], uc[-14400:], 4).probability
    assert lo < r.probability if par < 4 else True           # higher parity lowers the score


def test_pipeline_without_parity_abstains_with_reason():
    fr, _ = simulate(1200, seed=3)
    out = run(fr)                                            # no parity
    assert out.alert.state == AlertState.INDETERMINATE
    assert out.alert.reason == AbstainReason.MISSING_INPUT
    assert "parity" in out.alert.message


def test_pipeline_with_parity_runs_urm():
    fr, _ = simulate(1200, seed=3)
    out = run(fr, parity=0)
    assert out.risk is not None and out.risk.p_parity == pytest.approx(0.237, abs=0.01)
    assert "URM" in out.summary()
    assert out.alert.reason != AbstainReason.MISSING_INPUT


def test_signal_loss_outranks_missing_parity():
    from src.multisensor.simulator import Fault
    fr, _ = simulate(1200, seed=3, faults=[Fault(n, 300, 1200, "dropout")
                                           for n in ("electrode1", "electrode2", "piezo1", "piezo2")])
    out = run(fr)                                            # parity also missing
    assert out.alert.reason == AbstainReason.SIGNAL_QUALITY


@needs_data
@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="set RUN_SLOW=1 (about 40 s)")
def test_cohort_matches_phase26_operating_point(urm):
    """All 547 records through the final-fit chain, against Phase 26's published figures."""
    from ingestion import load_ctu_chb_record
    from sklearn.metrics import roc_auc_score
    md = pd.read_csv(META).set_index("record_id")
    pids = sorted(json.load(open(os.path.join(REPO, "data/processed_clinical/folds.json")))["assignment"])
    y, last, ever = [], [], []
    for pid in pids:
        fhr, uc, _ = load_ctu_chb_record(os.path.join(RAW, pid))
        if len(fhr) == 0:
            continue
        r = urm.predict_stream(fhr[-14400:], uc[-14400:], md.loc[int(pid), "parity"])
        if r is None:
            continue
        y.append(int(md.loc[int(pid), "ph"] <= 7.15)); last.append(r.running[-1])
        ever.append(bool((r.running >= URM_THRESHOLD).any()))
    y, last, ever = np.array(y), np.array(last), np.array(ever)
    assert len(y) == 547
    assert roc_auc_score(y, last) > 0.7335                   # final-fit, in-sample: at least the CV headline
    assert abs(np.percentile(last[y == 1], 20) - URM_THRESHOLD) < 0.01
    assert abs(ever[y == 1].mean() - 0.864) < 0.05 and abs(ever[y == 0].mean() - 0.616) < 0.06
