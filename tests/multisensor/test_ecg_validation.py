"""Self-tests for the ECG-channel validation scripts. All data here are SIMULATED: these tests show the
checks can pass and can fail, nothing about any real board."""
import copy

import numpy as np
import pytest

from src.multisensor.ecg_validation import (FAIL, INCONCLUSIVE, NOT_RUN, PASS, Criteria, Capture, load_manifest,
                                            run_validation, sine_fit, write_report)
from src.multisensor.ecg_validation_sim import FAULTS, make_run, write_csv_run

# fault -> criteria that must FAIL for it
EXPECT = {
    "noise": {"N.irn_rms"}, "gain_low": {"G.gain_error"}, "compress": {"G.nonlinearity"},
    "hp_corner": {"F.hp_corner"}, "no_antialias": {"F.alias_rejection"},
    "cmrr_bad": {"C.cmrr_balanced", "C.cmrr_imbalanced"}, "mains": {"M.mains_ratio"},
    "clock": {"R10.clock_host_ppm", "T.clock_gen_ppm"}, "wander": {"T.phase_wander"},
    "lossy": {"R6.lost_frac"}, "device_fill": {"R6.gap_visible", "R6.no_device_fill"},
    "skew": {"R1.channel_skew"}, "slow_recovery": {"S.recovery"}, "high_z": {"Z.gain_vs_z"},
    "open_undetected": {"Z.open_detected"}, "quiet_motion": {"A.motion_detectable"},
    "bad_ecg": {"E.hr_error", "E.beat_sensitivity"},
    "lo_dead": {"LO.flag_hit"}, "dry_noisy": {"B.coverage", "B.hr_error"},
}


def _failed(rep):
    return {r.cid for r in rep.results if r.status == FAIL}


def test_clean_simulated_run_passes_and_is_labelled_simulated():
    meta, caps = make_run()
    rep = run_validation(meta, caps)
    assert rep.provenance == "simulated" and rep.verdict == "PASS", [r for r in rep.results if r.status != PASS][:3]


def test_every_fault_is_listed_and_expected():
    assert set(EXPECT) == set(FAULTS)


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_each_injected_fault_fails_its_criterion(fault):
    rep = run_validation(*make_run([fault]))
    assert EXPECT[fault] <= _failed(rep), (fault, _failed(rep))
    assert rep.verdict == "FAIL"


def test_csv_roundtrip_matches_in_memory(tmp_path):
    meta, caps = make_run(["gain_low"])
    a = run_validation(meta, caps)
    b = run_validation(*load_manifest(write_csv_run(str(tmp_path), meta, caps)))
    ga = {r.cid: r.value for r in a.results if r.cid == "G.gain_error"}
    gb = {r.cid: r.value for r in b.results if r.cid == "G.gain_error"}
    assert abs(ga["G.gain_error"] - gb["G.gain_error"]) < 0.05


def test_hardware_run_requires_real_device_fields():
    meta, caps = make_run()
    for c in caps:
        c.provenance = "hardware"
    meta = dict(meta, provenance="hardware")           # still has 'sim' placeholder device fields
    with pytest.raises(ValueError, match="device fields"):
        run_validation(meta, caps)


def test_mixed_provenance_refused():
    meta, caps = make_run()
    caps[0].provenance = "hardware"
    with pytest.raises(ValueError, match="never be mixed"):
        run_validation(meta, caps)


def test_no_gain_means_not_run_not_assumed():
    meta, caps = make_run()
    meta = dict(meta, nominal_gain=None)
    caps = [c for c in caps if c.test != "gain"]
    rep = run_validation(meta, caps)
    st = {r.cid: r.status for r in rep.results}
    assert st["N.irn_rms"] == NOT_RUN and rep.verdict == "INCOMPLETE"


def test_missing_limit_is_not_run_not_pass():
    cr = Criteria(overrides={"N.irn_rms": None})
    rep = run_validation(*make_run(), cr=cr)
    assert {r.cid: r.status for r in rep.results}["N.irn_rms"] == NOT_RUN


def test_cmrr_below_noise_floor_is_reported_as_lower_bound():
    meta, caps = make_run()
    for c in caps:
        if c.test == "cmrr":
            c.data = c.data * 0 + np.random.default_rng(0).standard_normal(c.data.shape) * 1e-4
    rep = run_validation(meta, caps)
    r = [r for r in rep.results if r.cid == "C.cmrr_balanced"][0]
    assert "LOWER BOUND" in r.note


def test_sine_fit_recovers_amplitude_and_phase():
    t = np.arange(5000) / 500.0
    A, ph, c, rr = sine_fit(t, 0.3 * np.cos(2 * np.pi * 7 * t - 0.4) + 0.1, 7.0)
    assert abs(A - 0.3) < 1e-9 and abs(ph - 0.4) < 1e-9 and abs(c - 0.1) < 1e-9


def test_report_files_are_stamped_simulated(tmp_path):
    rep = run_validation(*make_run())
    base = write_report(rep, str(tmp_path))
    assert "SIMULATED_" in base
    assert "NOT hardware results" in open(base + ".md").read()


def test_ad8232_profile_loads_and_runs():
    import os
    from src.multisensor.ecg_validation import DEFAULT_CRITERIA
    prof = os.path.join(os.path.dirname(DEFAULT_CRITERIA), "ecg_validation_criteria_ad8232.json")
    cr = Criteria(prof)
    assert cr.params["band_hi_hz"] == 40.0
    meta, caps = make_run()
    assert run_validation(meta, [c for c in caps if c.test in ("noise", "gain", "onbody", "lead_off")], cr).verdict in ("PASS", "INCOMPLETE")


def test_lead_off_flags_come_through_csv_loader(tmp_path):
    meta, caps = make_run(["lo_dead"])
    rep = run_validation(*load_manifest(write_csv_run(str(tmp_path), meta, caps)))
    assert "LO.flag_hit" in _failed(rep)


def test_serial_line_parser_rejects_garbage():
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "cap", os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "ecg_serial_capture.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.parse_line("5,2000,0,1") == (5, 2000, 0, 1)
    assert m.parse_line("#fw") is None and m.parse_line("5,20") is None and m.parse_line("a,b,c,d") is None
