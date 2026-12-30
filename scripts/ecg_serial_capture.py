#!/usr/bin/env python
"""Log the AD8232 capture sketch's serial stream to a validation-ready CSV and add it to a run manifest.

  python scripts/ecg_serial_capture.py --port /dev/ttyACM0 --seconds 120 --run-dir bench/ad8232_001 \
      --id B1 --test onbody --applied '{"ref_hr_bpm": 68}' --lsb-v 0.0008 --full-scale-v 3.1 \
      --device-id ... --fw-version ... --board-rev ... --adc-part ... --operator ...
  python scripts/ecg_serial_capture.py --selftest        # parser check on synthetic lines, no serial port

Records exactly what the board sent: no resampling, de-duplication or filling. Lines starting '#' are
kept as comments in the manifest. Device fields and ADC scale are NOT defaulted: pass what is true or
the analysis will refuse the run.
"""
import argparse
import json
import os
import sys
import time
from typing import Optional, Tuple

COLS = ["sample_index", "host_time_s", "ecg", "lo_plus", "lo_minus"]


def parse_line(line: str) -> Optional[Tuple[int, int, int, int]]:
    """'idx,adc,lo+,lo-' -> ints, or None for comments / partial / corrupt lines (counted by the caller)."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    p = line.split(",")
    if len(p) != 4:
        return None
    try:
        return tuple(int(x) for x in p)  # type: ignore[return-value]
    except ValueError:
        return None


def write_rows(path: str, rows) -> None:
    with open(path, "w") as f:
        f.write(",".join(COLS) + "\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.6f},{r[2]},{r[3]},{r[4]}\n")


def update_manifest(run_dir: str, args, entry: dict, comments) -> str:
    mp = os.path.join(run_dir, "manifest.json")
    if os.path.exists(mp):
        m = json.load(open(mp))
    else:
        m = dict(run_id=os.path.basename(os.path.abspath(run_dir)), provenance="hardware",
                 device=dict(device_id=args.device_id, fw_version=args.fw_version, board_rev=args.board_rev,
                             adc_part=args.adc_part, bench_date=time.strftime("%Y-%m-%d"), operator=args.operator),
                 adc=dict(fs_nominal=args.fs, lsb_v=args.lsb_v, full_scale_v=args.full_scale_v, units="counts",
                          offset_counts=0),
                 nominal_gain=args.nominal_gain, mains_hz=args.mains_hz, captures=[])
    entry["comments"] = comments
    m["captures"] = [c for c in m["captures"] if c["id"] != entry["id"]] + [entry]
    json.dump(m, open(mp, "w"), indent=1)
    return mp


def capture(port: str, baud: int, seconds: float):
    import serial  # pyserial, imported late so --selftest needs nothing installed
    rows, comments, bad = [], [], 0
    t_end = None
    with serial.Serial(port, baud, timeout=1) as s:
        s.reset_input_buffer()
        while True:
            raw = s.readline()
            now = time.monotonic()
            if t_end is None:
                t_end = now + seconds
            if now > t_end:
                break
            txt = raw.decode("ascii", "replace").strip()
            if txt.startswith("#"):
                comments.append(txt)
                continue
            r = parse_line(txt)
            if r is None:
                bad += txt != ""
                continue
            rows.append((r[0], now, r[1], r[2], r[3]))
    return rows, comments, bad


def selftest() -> int:
    good = ["12,2048,0,0", "13,2050,1,1", "#fw=x", "14,20", "15,abc,0,0", ""]
    out = [parse_line(g) for g in good]
    assert out == [(12, 2048, 0, 0), (13, 2050, 1, 1), None, None, None, None], out
    print("parser ok (comments, short and non-numeric lines are rejected, not guessed)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--run-dir")
    ap.add_argument("--id")
    ap.add_argument("--test")
    ap.add_argument("--applied", default="{}", help="JSON, e.g. '{\"ref_hr_bpm\": 68}'")
    ap.add_argument("--fs", type=float, default=250.0)
    ap.add_argument("--lsb-v", type=float, default=None, help="ADC volts per count at the ADC pin (measure it)")
    ap.add_argument("--full-scale-v", type=float, default=None)
    ap.add_argument("--nominal-gain", type=float, default=None, help="only if confirmed from your module's schematic")
    ap.add_argument("--mains-hz", type=float, default=50.0)
    for k in ("device-id", "fw-version", "board-rev", "adc-part", "operator"):
        ap.add_argument("--" + k, default="")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    for k in ("port", "run_dir", "id", "test"):
        if not getattr(a, k):
            ap.error(f"--{k.replace('_', '-')} is required")
    os.makedirs(a.run_dir, exist_ok=True)
    rows, comments, bad = capture(a.port, a.baud, a.seconds)
    if not rows:
        print("no samples received", file=sys.stderr)
        return 2
    fn = f"{a.id}.csv"
    write_rows(os.path.join(a.run_dir, fn), rows)
    entry = dict(id=a.id, test=a.test, file=fn, channels=["ecg"], aux=["lo_plus", "lo_minus"],
                 applied=json.loads(a.applied))
    mp = update_manifest(a.run_dir, a, entry, comments)
    idx = [r[0] for r in rows]
    lost = (idx[-1] - idx[0] + 1) - len(set(idx))
    print(f"{len(rows)} samples, {lost} lost per counter, {bad} unparseable lines; wrote {fn}, updated {mp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
