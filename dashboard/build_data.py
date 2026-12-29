#!/usr/bin/env python
"""Build the data files for the Live CTG Monitor dashboard (dashboard/index.html).

For each CTU-UHB record this runs the real, frozen URM (P6 -> TAM + parity) on the last 60 minutes
before delivery and stores, per 2.5-min window: running URM, TAM and parity parts, FIGO-style
research state, TAM attention logits and the clinical-descriptor drivers. The page replays these
causally: at clock time t it only shows windows that end at or before t, and the outcome stays
hidden until delivery.

    python dashboard/build_data.py --out dashboard/data                 # all cleaned records
    python dashboard/build_data.py --out dashboard/data --ids 1002 1419  # a few
    python dashboard/build_data.py --inline dashboard/ctg_dashboard_demo.html --ids ...   # one file

Scores for CTU-UHB come from the final-fit artifacts (fitted on all 547 patients), so they are
in-sample; this is a replay tool, not an evaluation.
"""
import argparse
import json
import os
import re
import sys
import warnings
from multiprocessing import Pool

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
warnings.filterwarnings("ignore")

RAW = os.path.join(REPO, "data", "raw", "ctu-chb-intrapartum")
FS = 4.0
WIN_MIN = 20.0
MAX_MIN = 60
CORE = [("baseline", "Baseline FHR"), ("stv", "STV"), ("ltv", "LTV"), ("accels", "Accelerations"),
        ("decel_early", "Early decelerations"), ("decel_late", "Late decelerations"),
        ("decel_variable", "Variable decelerations"), ("decel_prolonged", "Prolonged decelerations")]
DECEL = {"decel_early", "decel_late", "decel_variable", "decel_prolonged"}
STATES = ["S0 Stable", "S1 Emerging abnormality", "S2 Persistent abnormality",
          "S3 Progressive deterioration", "S4 Severely abnormal"]
_M = None


def hea_meta(pid):
    txt = open(os.path.join(RAW, f"{pid}.hea")).read()

    def g(key, cast=float):
        m = re.search(rf"#{re.escape(key)}\s+(-?[\d.]+)", txt)
        return cast(m.group(1)) if m else None
    return dict(ph=g("pH"), bde=g("BDecf"), apgar1=g("Apgar1", int), apgar5=g("Apgar5", int),
                parity=g("Parity", int), gest=g("Gest. weeks", int), deliv=g("Deliv. type", int),
                weight=g("Weight(g)", int))


def _init():
    global _M
    import torch
    torch.set_num_threads(1)
    from src.multisensor.urm import URMModel
    _M = URMModel()


def build_one(pid):
    from preprocessing.ingestion import load_ctu_chb_record
    from src.multisensor.p6 import FEATURE_NAMES
    from src.multisensor.urm import ALPHA, URM_THRESHOLD
    import torch
    from src.models.phase16_causal_attention import score_full_sequence
    m = _M
    meta = hea_meta(pid)
    fhr, uc, _ = load_ctu_chb_record(os.path.join(RAW, pid))
    n = int(MAX_MIN * 60 * FS)
    fhr, uc = fhr[-n:].astype(float), uc[-n:].astype(float)
    if meta["ph"] is None or len(fhr) < WIN_MIN * 60 * FS:
        return None
    parity = meta["parity"] if meta["parity"] is not None else 0
    prep = m.prepare(fhr, uc)
    if prep is None:
        return None
    res = m.finish(prep, parity)
    el = prep["el"]
    with torch.no_grad():
        logits = score_full_sequence(m.tam, torch.tensor(prep["s_ens"], dtype=torch.float32),
                                     torch.tensor(el, dtype=torch.float32), use_elapsed=True).numpy()
    Z = m.p6.scaler.transform(prep["X40"])
    contrib = Z * m.p6.clf.coef_[0]
    idx = {nme: FEATURE_NAMES.index(f"raw:{nme}") for nme, _ in CORE}
    st_i = FEATURE_NAMES.index("current_state")
    ends = (np.array(prep["starts"]) / FS / 60.0 + WIN_MIN)
    dur = len(fhr) / FS / 60.0
    run = np.asarray(res.running)
    ptam = np.asarray(prep["tam"])
    wins = []
    for k in range(len(ends)):
        wins.append(dict(
            t=round(float(ends[k]), 3), urm=round(float(run[k]), 4), p_tam=round(float(ptam[k]), 4),
            r=round(float(prep["s_ens"][k]), 4), logit=round(float(logits[k]), 4),
            state=int(np.clip(round(float(prep["X40"][k, st_i])), 0, 4)),
            d={nme: [round(float(prep["X40"][k, idx[nme]]), 2), round(float(Z[k, idx[nme]]), 2),
                     round(float(contrib[k, idx[nme]]), 3)] for nme, _ in CORE}))
    hit = np.where(run >= URM_THRESHOLD)[0]
    first = float(ends[hit[0]]) if len(hit) else None
    y = int(meta["ph"] <= 7.15)
    return dict(
        id=pid, meta=meta, y=y, dur_min=round(dur, 3), threshold=URM_THRESHOLD, alpha=ALPHA,
        p_par=round(float(res.p_parity), 4), windows=wins, first_alert_min=first,
        fhr=[None if v <= 0 else int(round(v)) for v in fhr[::4]],
        uc=[None if v < 0 else round(float(v), 1) for v in uc[::4]])


def summary(rec):
    w = rec["windows"]
    return dict(id=rec["id"], ph=rec["meta"]["ph"], y=rec["y"], dur=rec["dur_min"],
                final=w[-1]["urm"], alerted=rec["first_alert_min"] is not None,
                lead=None if rec["first_alert_min"] is None else round(rec["dur_min"] - rec["first_alert_min"], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "dashboard", "data"))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--inline", help="write ONE self-contained html with only --ids embedded")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    if a.ids:
        ids = a.ids
    else:
        folds = json.load(open(os.path.join(REPO, "data", "processed_clinical", "folds.json")))["assignment"]
        ids = sorted(folds)
    print(f"building {len(ids)} records", flush=True)
    with Pool(a.workers, initializer=_init) as pool:
        recs = [r for r in pool.imap(build_one, ids, chunksize=4) if r is not None]
    if a.inline:
        tpl = open(os.path.join(REPO, "dashboard", "index.html")).read()
        blob = json.dumps(dict(index=[summary(r) for r in recs], records={r["id"]: r for r in recs}),
                          separators=(",", ":"))
        assert "/*__INLINE_DATA__*/null" in tpl
        open(a.inline, "w").write(tpl.replace("/*__INLINE_DATA__*/null", blob))
        print("wrote", a.inline, f"({os.path.getsize(a.inline) / 1e6:.2f} MB)")
        return
    os.makedirs(a.out, exist_ok=True)
    for r in recs:
        json.dump(r, open(os.path.join(a.out, f"{r['id']}.json"), "w"), separators=(",", ":"))
    json.dump([summary(r) for r in recs], open(os.path.join(a.out, "index.json"), "w"), separators=(",", ":"))
    print("wrote", len(recs), "records to", a.out)


if __name__ == "__main__":
    main()
