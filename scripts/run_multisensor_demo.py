"""Run the multi-sensor pipeline on a simulated recording with injected sensor faults.

    python scripts/run_multisensor_demo.py [--minutes 30] [--no-faults]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.multisensor.hardware import SimulatedSource, validate_frame  # noqa: E402
from src.multisensor.pipeline import run  # noqa: E402
from src.multisensor.simulator import Fault  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--no-faults", action="store_true")
    ap.add_argument("--parity", type=int, default=0, help="admission-record parity, an input to the URM")
    ap.add_argument("--reference", choices=["ecg", "ppg"], default="ecg")
    a = ap.parse_args()

    dur = a.minutes * 60
    faults = None if a.no_faults else [
        Fault("electrode1", 0.2 * dur, 0.5 * dur, "motion"),
        Fault("piezo1", 0.0, 0.4 * dur, "dropout"),
        Fault("electrode2", 0.45 * dur, 0.7 * dur, "dropout"),
    ]
    src = SimulatedSource(seed=3, faults=faults, decel_depth=40, reference=a.reference)
    frame = src.read(dur)
    problems = validate_frame(frame)
    if problems:
        sys.exit("frame invalid: " + "; ".join(problems))

    out = run(frame, parity=a.parity)
    sel = out.selection
    print(f"maternal reference: {len(out.maternal.beat_times_s)} beats, quality {out.maternal.quality:.2f}")
    print(f"channel switches: {sel.n_switches}")
    for r in out.channels:
        print(f"  {r.name:<11s} lag {r.lag_s * 1000:+5.0f} ms  maternal-leak {r.maternal_leak_frac:.2f}")
    print()
    print(out.summary())


if __name__ == "__main__":
    main()
