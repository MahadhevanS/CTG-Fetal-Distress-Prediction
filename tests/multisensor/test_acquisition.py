import numpy as np

from src.multisensor.acquisition import (PacketStreamSource, SessionHeader, check_health,
                                         frame_to_packets, header_for, load_session, save_session)
from src.multisensor.hardware import validate_frame
from src.multisensor.pipeline import run
from src.multisensor.simulator import simulate


def _stream(frame, drop=(), shuffle=False, **kw):
    src = PacketStreamSource(header_for(frame), **kw)
    pk = list(frame_to_packets(frame))
    if shuffle:
        pk[3], pk[4] = pk[4], pk[3]
    for i, p in enumerate(pk):
        if i not in drop:
            src.feed(p)
    return src


def test_clean_stream_roundtrips_exactly():
    fr, _ = simulate(60, seed=2)
    out = _stream(fr).read()
    assert validate_frame(out) == []
    assert np.allclose(out.channels[0].data, fr.channels[0].data.astype(np.float32), atol=1e-4)
    assert out.reference is not None


def test_out_of_order_packets_are_placed_by_sample_index():
    fr, _ = simulate(60, seed=2)
    out = _stream(fr, shuffle=True).read()
    assert np.allclose(out.channels[1].data, fr.channels[1].data.astype(np.float32), atol=1e-4)


def test_dropped_packets_counted_and_long_gap_becomes_zero():
    fr, _ = simulate(60, seed=2)                    # 250 Hz, 250-sample packets = 1 s each
    src = _stream(fr, drop={10, 11, 12})
    out = src.read()
    h = src.health
    assert h.dropped_packets == 3 and h.missing_samples == 750
    assert abs(h.longest_gap_s - 3.0) < 1e-6
    assert np.all(out.channels[0].data[10 * 250:13 * 250] == 0.0)
    assert any("lost" in w for w in h.warnings)
    assert np.all(np.isfinite(out.channels[0].data))


def test_short_gap_is_interpolated_not_zeroed():
    fr, _ = simulate(30, seed=2)
    src = PacketStreamSource(header_for(fr), max_fill_s=0.1)
    for i, p in enumerate(frame_to_packets(fr, samples_per_packet=20)):
        if i != 5:                                  # 20 samples = 80 ms
            src.feed(p)
    out = src.read()
    assert np.all(out.channels[0].data[100:120] != 0.0)


def test_health_flags_flatline_clipping_and_mains():
    fr, _ = simulate(30, seed=2)
    fr.channels[0].data[:] = 0.0                                   # dead lead
    t = np.arange(len(fr.channels[1].data)) / fr.fs
    fr.channels[2].data = 50.0 * np.sin(2 * np.pi * 50 * t)        # all mains
    fr.channels[3].data = np.clip(fr.channels[3].data * 1e3, -1, 1)  # saturated
    h = check_health(fr, mains_hz=50.0)
    w = {c.name: " ".join(c.warnings) for c in h.channels}
    assert "flatline" in w[fr.channels[0].name]
    assert "mains" in w[fr.channels[2].name]
    assert "clipping" in w[fr.channels[3].name]
    assert not h.ok


def test_clock_drift_detected_from_host_times():
    fr, _ = simulate(30, seed=2)
    hd = header_for(fr)
    src = PacketStreamSource(hd)
    for p in frame_to_packets(fr):                  # host sees 1.1% faster arrival
        src.feed(p, host_time_s=(p.sample_index + p.data.shape[1]) / hd.fs / 1.011)
    src.read()
    assert abs(src.health.measured_fs_ppm_error - 11000) < 500
    assert any("clock" in w for w in src.health.warnings)


def test_session_file_roundtrip_and_pipeline_runs_on_it(tmp_path):
    fr, _ = simulate(120, seed=3)
    p = tmp_path / "s.npz"
    save_session(str(p), fr, header_for(fr, device_id="bench-1"))
    fr2, hd = load_session(str(p))
    assert hd.device_id == "bench-1" and fr2.fs == fr.fs
    assert [c.name for c in fr2.channels] == [c.name for c in fr.channels]
    out = run(fr2, parity=0)
    assert out.summary()


def test_header_validation():
    bad = SessionHeader(fs=250, channel_names=["a", "a"], channel_kinds=["piezo", "nope"])
    assert len(bad.validate()) == 2
