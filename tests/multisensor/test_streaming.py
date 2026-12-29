import numpy as np
import pytest

from src.multisensor.separation import separate
from src.multisensor.simulator import Fault, simulate
from src.multisensor.streaming import StreamingSeparator, separate_streaming


def _agree(a, b):
    n = min(len(a), len(b))
    both = (a[:n] > 0) & (b[:n] > 0)
    return float(np.abs(a[:n] - b[:n])[both].mean()) if both.any() else 0.0, \
        float(abs((a[:n] > 0).mean() - (b[:n] > 0).mean()))


@pytest.mark.parametrize("ref,seed", [("ecg", 1), ("ppg", 2)])
def test_streaming_matches_offline_on_clean_data(ref, seed):
    fr, _ = simulate(240, seed=seed, reference=ref)
    m0, r0 = separate(fr)
    m1, r1 = separate_streaming(fr)
    assert len(m0.beat_times_s) == len(m1.beat_times_s)
    for a, b in zip(r0, r1):
        assert len(a.fhr_4hz) == len(b.fhr_4hz)
        mad, dcov = _agree(a.fhr_4hz, b.fhr_4hz)
        assert mad < 0.5 and dcov < 0.02
        assert abs(a.lag_s - b.lag_s) < 0.02


def test_streaming_tracks_truth_with_faults_and_decel():
    faults = [Fault("electrode1", 60, 180, "motion"), Fault("piezo1", 100, 200, "dropout")]
    fr, tr = simulate(300, seed=4, faults=faults, decel_depth=40)
    _, res = separate_streaming(fr)
    clean = next(r for r in res if r.name == "piezo2")
    n = min(len(clean.fhr_4hz), len(tr.fhr_4hz))
    ok = clean.fhr_4hz[:n] > 0
    assert ok.mean() > 0.9
    assert np.abs(clean.fhr_4hz[:n] - tr.fhr_4hz[:n])[ok].mean() < 3.0
    dead = next(r for r in res if r.name == "piezo1")
    assert (dead.fhr_4hz[int(110 * 4):int(190 * 4)] > 0).mean() < 0.2     # dropout seen as dropout


def test_chunk_size_invariance():
    fr, _ = simulate(120, seed=5)
    _, a = separate_streaming(fr, chunk_s=0.5)
    _, b = separate_streaming(fr, chunk_s=7.3)
    for x, y in zip(a, b):
        assert np.array_equal(x.fhr_4hz, y.fhr_4hz)


def test_causality_and_never_revised():
    """Output committed so far must not depend on samples beyond commit + guard."""
    fr, _ = simulate(120, seed=6)
    chans = [(c.name, c.kind) for c in fr.channels]
    full = StreamingSeparator(fr.fs, chans)
    cut = StreamingSeparator(fr.fs, chans)
    n = int(70 * fr.fs)
    for sep, hi in ((full, len(fr.channels[0].data)), (cut, n)):
        for a in range(0, hi, 250):
            sep.push({c.name: c.data[a:min(a + 250, hi)] for c in fr.channels})
    k = int(cut.committed_s * 4)
    assert cut.committed_s <= 70 - cut.guard_s + 1e-9 and cut.committed_s >= 50
    for x, y in zip(cut.result()[1], full.result()[1]):
        assert np.array_equal(x.fhr_4hz[:k], y.fhr_4hz[:k])


def test_latency_and_requirements():
    fr, _ = simulate(30, seed=0)
    sep = StreamingSeparator(fr.fs, [(c.name, c.kind) for c in fr.channels])
    assert sep.latency_s == 13.0
    with pytest.raises(ValueError):
        StreamingSeparator(250, [("p", fr.abdominal[0].kind)])
