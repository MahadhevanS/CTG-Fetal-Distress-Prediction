import numpy as np
import pytest

from src.multisensor.hardware import validate_frame
from src.multisensor.pipeline import run
from src.multisensor.quality import QualityConfig, score_channels, select_channels
from src.multisensor.separation import detect_maternal_reference, separate
from src.multisensor.simulator import Fault, simulate
from src.multisensor.types import SensorFrame, SensorKind
from src.multisensor.uncertainty import AbstainReason, AlertState, UncertaintyConfig, decide

CFG = UncertaintyConfig(threshold=0.5)


def _mae(est, truth):
    n = min(len(est), len(truth))
    ok = est[:n] > 0
    return float(np.abs(est[:n] - truth[:n])[ok].mean()), float(ok.mean())


# ---------------- stage 1: separation ----------------------------------------
@pytest.mark.parametrize("ref", ["ecg", "ppg"])
def test_separation_recovers_fetal_hr_and_maternal_beats(ref):
    fr, tr = simulate(240, seed=1, reference=ref)
    mref, res = separate(fr)
    assert abs(len(mref.beat_times_s) - len(tr.maternal_beats_s)) <= 2
    for r in res:
        mae, cov = _mae(r.fhr_4hz, tr.fhr_4hz)
        assert mae < 3.0 and cov > 0.95, (r.name, mae, cov)
        assert not r.maternal_match.any()


def test_ppg_delay_is_estimated():
    fr, _ = simulate(120, seed=1, reference="ppg")
    _, res = separate(fr)
    assert all(abs(r.lag_s + 0.18) < 0.03 for r in res)


def test_separation_requires_reference():
    fr, _ = simulate(60, seed=0)
    fr2 = SensorFrame(fs=fr.fs, channels=fr.abdominal, uc=fr.uc)
    with pytest.raises(ValueError, match="maternal reference"):
        detect_maternal_reference(fr2)


def test_fetal_hr_on_top_of_maternal_hr_is_flagged_and_blanked():
    # fetal and maternal rates coincide: the classic false-reassurance case
    fr, _ = simulate(300, seed=4, baseline=82.0, maternal_hr=82.0)
    _, res = separate(fr)
    assert max(r.maternal_match.mean() for r in res) > 0.2
    sel = select_channels(res, fr.uc, fr.uc_fs, fr.duration_s)
    blanked = sel.maternal_blank_4hz > 0
    assert blanked.any()
    assert np.all(sel.fhr_4hz[blanked] == 0.0)


# ---------------- stage 2: quality + selection -------------------------------
def test_dead_channel_scores_zero_and_motion_scores_low():
    faults = [Fault("piezo1", 0, 240, "dropout"), Fault("electrode1", 60, 180, "motion")]
    fr, _ = simulate(240, seed=2, faults=faults)
    _, res = separate(fr)
    S = score_channels(res, fr.duration_s)
    names = [r.name for r in res]
    assert S[names.index("piezo1")].max() < 0.05
    e1 = S[names.index("electrode1")]
    assert e1[16:34].max() < 0.5 < e1[:8].min()          # burst is penalised, clean parts are not
    assert S[names.index("electrode2")].min() > 0.8


def test_selection_leaves_failed_channel_and_does_not_flap():
    faults = [Fault("electrode2", 80, 200, "dropout"), Fault("piezo1", 0, 300, "dropout")]
    fr, tr = simulate(300, seed=2, faults=faults)
    _, res = separate(fr)
    sel = select_channels(res, fr.uc, fr.uc_fs, fr.duration_s)
    names = sel.channel_names
    chosen_mid = {names[c] for c in sel.selected[int(120 * 4):int(190 * 4)]}
    assert chosen_mid.isdisjoint({"electrode2", "piezo1"})
    assert sel.n_switches <= 3
    mae, cov = _mae(sel.fhr_4hz, tr.fhr_4hz)
    assert mae < 3.0 and cov > 0.95


def test_all_channels_dead_gives_no_fhr_and_low_quality():
    faults = [Fault(n, 100, 200, "dropout") for n in ("electrode1", "electrode2", "piezo1", "piezo2")]
    fr, _ = simulate(300, seed=2, faults=faults)
    _, res = separate(fr)
    sel = select_channels(res, fr.uc, fr.uc_fs, fr.duration_s)
    seg = slice(120 * 4, 190 * 4)
    assert sel.quality_4hz[seg].max() < 0.25
    assert np.all(sel.fhr_4hz[seg] == 0.0)


# ---------------- stage 4a: uncertainty gate ---------------------------------
def test_uncertainty_gate():
    a = decide(0.9, 0.05, quality=0.95, cfg=CFG)
    assert a.state == AlertState.DISTRESS
    a = decide(0.05, 0.05, quality=0.95, cfg=CFG)
    assert a.state == AlertState.NORMAL
    a = decide(0.5, 0.2, quality=0.95, cfg=CFG)
    assert (a.state, a.reason) == (AlertState.INDETERMINATE, AbstainReason.MODEL_UNCERTAINTY)
    a = decide(0.95, 0.01, quality=0.2, cfg=CFG)                  # confident model, bad signal
    assert (a.state, a.reason) == (AlertState.INDETERMINATE, AbstainReason.SIGNAL_QUALITY)


def test_poor_signal_widens_uncertainty():
    clean = decide(0.6, 0.05, quality=1.0, cfg=CFG)
    mediocre = decide(0.6, 0.05, quality=0.55, cfg=CFG)
    assert mediocre.sigma_effective > clean.sigma_effective
    assert clean.state == AlertState.DISTRESS and mediocre.state == AlertState.INDETERMINATE


# ---------------- stage 3b + end to end --------------------------------------
def test_end_to_end_clean_recording_is_reliable_and_explained():
    fr, _ = simulate(1200, seed=3, decel_depth=40)
    out = run(fr, parity=0)
    assert len(out.report.epochs) == 2
    for e in out.report.epochs:
        assert e.reliability == "RELIABLE" and e.quality_status == "GOOD"
        assert e.readable and e.reasons                      # a finding comes with its reason
    text = out.summary()
    assert "signal GOOD" in text and "why:" in text


def test_end_to_end_signal_loss_is_called_unreliable_not_normal():
    # second epoch has every channel dead
    faults = [Fault(n, 600, 1200, "dropout") for n in ("electrode1", "electrode2", "piezo1", "piezo2")]
    fr, _ = simulate(1200, seed=3, faults=faults)
    out = run(fr, parity=0)
    assert out.report.epochs[0].reliability == "RELIABLE"
    assert out.report.epochs[1].reliability == "UNRELIABLE"
    assert out.alert.state == AlertState.INDETERMINATE
    assert out.alert.reason == AbstainReason.SIGNAL_QUALITY


def test_short_recording_reports_no_epoch():
    fr, _ = simulate(120, seed=0)
    out = run(fr, parity=0)
    assert out.report.epochs == []
    assert "No complete" in out.report.to_text()


def test_validate_frame():
    fr, _ = simulate(30, seed=0)
    assert validate_frame(fr) == []
    bad = SensorFrame(fs=50.0, channels=fr.abdominal)
    problems = validate_frame(bad)
    assert any("reference" in p for p in problems) and any("too low" in p for p in problems)
