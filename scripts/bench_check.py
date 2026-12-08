#!/usr/bin/env python
"""Bench bring-up check for a recorded session (.npz from acquisition.save_session).

Prints the acquisition health report (dropouts, flatline, clipping, mains pickup) and, if
--parity is given, runs the full pipeline and prints the alert summary.

  python scripts/bench_check.py session.npz [--parity 0]
  python scripts/bench_check.py --simulate     # self-test of the same path with the simulator
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.multisensor.acquisition import check_health, header_for, load_session, save_session
from src.multisensor.hardware import validate_frame
from src.multisensor.pipeline import run
from src.multisensor.simulator import simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?")
    ap.add_argument("--parity", type=float, default=None)
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    if a.simulate:
        frame, _ = simulate(120, seed=0)
        header = header_for(frame)
    elif a.session:
        frame, header = load_session(a.session)
    else:
        ap.error("give a session file or --simulate")
    print(f"device {header.device_id or '?'} fw {header.fw_version or '?'}  fs {header.fs:g} Hz  "
          f"{frame.duration_s:.0f} s  {len(frame.channels)} channels")
    for p in validate_frame(frame):
        print("CONTRACT:", p)
    h = check_health(frame, header)
    print(f"{'channel':<14}{'flat':>7}{'clip':>8}{'mains':>8}{'rms':>10}  warnings")
    for c in h.channels:
        print(f"{c.name:<14}{c.flatline_frac:>7.1%}{c.clip_frac:>8.2%}{c.mains_ratio:>8.0%}{c.rms:>10.3g}  "
              f"{'; '.join(c.warnings)}")
    print("HEALTH:", "OK" if h.ok else "ATTENTION")
    if a.parity is not None:
        out = run(frame, parity=a.parity)
        print(out.summary())


if __name__ == "__main__":
    main()
