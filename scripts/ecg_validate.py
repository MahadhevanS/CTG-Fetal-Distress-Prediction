#!/usr/bin/env python
"""ECG (biopotential) channel validation: pass/fail per criterion from logged bench captures.

  python scripts/ecg_validate.py --manifest bench/run_001/manifest.json        # real board data
  python scripts/ecg_validate.py --simulate [--inject noise,clock] [--via-csv] # software self-test
  python scripts/ecg_validate.py --list-faults

Real runs need a manifest (see docs/ecg_validation_plan.md section 6) that names the device, firmware,
ADC and each capture's stimulus; the script refuses a 'hardware' manifest with missing or placeholder
device fields. Simulated runs are stamped SIMULATED in every output file and go to a separate folder.
Limits live in configs/ecg_validation_criteria.json; 'proposed' ones are not yet confirmed.
Exit code: 0 all pass, 1 any FAIL, 2 incomplete (NOT_RUN / INCONCLUSIVE) or bad input.
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.multisensor.ecg_validation import (DEFAULT_CRITERIA, Criteria, load_manifest, render_markdown,
                                            run_validation, write_report)
from src.multisensor.ecg_validation_sim import FAULTS, make_run, write_csv_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest")
    ap.add_argument("--simulate", action="store_true", help="synthetic captures; NOT hardware results")
    ap.add_argument("--inject", default="", help="comma-separated simulated faults (see --list-faults)")
    ap.add_argument("--via-csv", action="store_true", help="with --simulate: write CSVs and reload them (tests the loader)")
    ap.add_argument("--list-faults", action="store_true")
    ap.add_argument("--criteria", default=DEFAULT_CRITERIA)
    ap.add_argument("--out", default=None, help="default results/ecg_validation/<hardware|simulated>")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.list_faults:
        for k, v in FAULTS.items():
            print(f"{k:16}{v}")
        return 0
    try:
        cr = Criteria(a.criteria)
        if a.simulate:
            meta, caps = make_run([f for f in a.inject.split(",") if f], a.seed)
            if a.via_csv:
                with tempfile.TemporaryDirectory() as d:
                    meta, caps = load_manifest(write_csv_run(d, meta, caps))
        elif a.manifest:
            meta, caps = load_manifest(a.manifest)
        else:
            ap.error("give --manifest or --simulate")
        rep = run_validation(meta, caps, cr)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print("ERROR:", e, file=sys.stderr)
        return 2
    out = a.out or os.path.join("results", "ecg_validation", rep.provenance)
    base = write_report(rep, out)
    print(render_markdown(rep))
    print(f"written: {base}.md / .json")
    return {"PASS": 0, "FAIL": 1}.get(rep.verdict, 2)


if __name__ == "__main__":
    sys.exit(main())
