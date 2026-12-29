"""
Build the replay demo for the multi-sensor pipeline.

    python scripts/multisensor_demo/build_demo.py OUT_DIR [--inline]

Runs each scenario through the real pipeline (separation -> selection -> FIGO
layer -> URM = P6/TAM + parity -> uncertainty gate), replays the alert every 2.5 minutes, and
writes OUT_DIR/index.html plus one JSON file per scenario. With --inline the
data is embedded in index.html so it opens straight from disk (file://).

Scenarios 1-4 use SIMULATED sensor signals with known ground truth. Scenarios
5-6 replay REAL CTU-UHB recordings (FHR/UC only), so they exercise the FIGO
layer, P6 and the alert but bypass the sensor stages.
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore")

from src.multisensor.figo_report import build_report  # noqa: E402
from src.multisensor.p6 import FEATURE_NAMES  # noqa: E402
from src.multisensor.pipeline import alert_quality  # noqa: E402
from src.multisensor.quality import QualityConfig, select_channels  # noqa: E402
from src.multisensor.separation import separate  # noqa: E402
from src.multisensor.simulator import Fault, simulate  # noqa: E402
from src.multisensor.types import SelectionResult, truncate_selection  # noqa: E402
from src.multisensor.uncertainty import UncertaintyConfig, decide  # noqa: E402
from src.multisensor.urm import ALPHA, URM_CAL_SIGMA, URMModel  # noqa: E402

OUT_FS = 4.0
UNC = UncertaintyConfig()
ALL = ("electrode1", "electrode2", "piezo1", "piezo2")
PARITIES = [0, 1, 2, 3, 4]
MARGINS = [0.0, 0.02, URM_CAL_SIGMA]       # calibration margin added to the model spread


def r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def series1hz(a, scale=1.0):
    return [None if v == 0 else round(float(v) * scale, 1) for v in a[::4]]


def replay(sel: SelectionResult, urm: URMModel, dur_s: float):
    """Alert every 2.5 min for each parity and uncertainty margin (both are inputs the page can change)."""
    out = {f"{p}_{m}": [] for p in PARITIES for m in range(len(MARGINS))}
    drivers = []
    for t_min in np.arange(20.0, dur_s / 60.0 + 1e-9, 2.5):
        n = int(t_min * 60 * OUT_FS)
        sub = truncate_selection(sel, n)
        q = alert_quality(sub)
        prep = urm.prepare(sub.fhr_4hz, sub.uc_4hz)
        drivers.append([] if prep is None else
                       [dict(name=nm, z=r(z, 2), c=r(c, 3)) for nm, z, c in urm.finish(prep, 0).drivers])
        for par in PARITIES:
            res = None if prep is None else urm.finish(prep, par)
            first = None
            if res is not None:                      # Phase 26 rule: first time the running score crosses
                hit = np.where(res.running >= UNC.threshold)[0]
                if len(hit):
                    first = float(res.window_starts_min[hit[0]] + 20.0)
            for mi, m in enumerate(MARGINS):
                p, sigma = (0.5, 1.0) if res is None else (res.probability, float(np.hypot(res.sigma, m)))
                a = decide(p, sigma, q, UNC)
                out[f"{par}_{mi}"].append(dict(
                    t_min=float(t_min), state=a.state.value, reason=a.reason.value, p=r(a.probability, 3),
                    sigma_model=r(a.sigma_model, 3), sigma_eff=r(a.sigma_effective, 3), quality=r(q, 3),
                    message=a.message, p_tam=None if res is None else r(res.p_tam, 3),
                    p_parity=None if res is None else r(res.p_parity, 3), first_cross_min=first))
    return out, drivers


def figo_epochs(rep):
    return [dict(index=e.index, t0=r(e.t_start_min, 1), t1=r(e.t_end_min, 1), state=e.figo_state,
                 readable=e.readable, features={k: r(v, 1) for k, v in e.features.items()},
                 reasons=e.reasons, quality=r(e.quality_mean), status=e.quality_status,
                 measured=r(e.pct_measured), maternal_blanked=r(e.pct_maternal_blanked),
                 channels=e.channels_used, reliability=e.reliability, note=e.reliability_note)
            for e in rep.epochs]


def sim_scenario(sid, title, blurb, dur_s, predictor, **kw):
    kw.setdefault('parity_default', 0)
    parity_default = kw.pop('parity_default')
    print("scenario", sid, flush=True)
    frame, truth = simulate(dur_s, **kw)
    mref, res = separate(frame)
    sel = select_channels(res, frame.uc, frame.uc_fs, frame.duration_s, QualityConfig())
    rep = build_report(sel)
    replay_drivers = replay(sel, predictor, dur_s)
    fs = frame.fs
    # short raw excerpts every 2 minutes (6 s at 100 Hz) for the sensor view
    ex = []
    step = int(fs // 100)
    for t0 in range(0, int(dur_s) - 6, 120):
        a = int(t0 * fs)
        ex.append(dict(t=t0, ch={c.name: [round(float(v), 3) for v in c.data[a:a + int(6 * fs):step]]
                                 for c in frame.channels}))
    mb = mref.beat_times_s
    return dict(
        id=sid, title=title, blurb=blurb, kind="simulated", dur_s=dur_s,
        channels=[dict(name=c.name, kind=c.kind.value) for c in frame.channels],
        abdominal=sel.channel_names,
        truth_fhr=series1hz(truth.fhr_4hz), maternal_hr=series1hz(mref.hr_bpm_4hz),
        channel_fhr={r_.name: series1hz(r_.fhr_4hz) for r_ in res},
        fused_fhr=series1hz(sel.fhr_4hz), uc=[round(float(v), 1) for v in sel.uc_4hz[::4]],
        quality=[round(float(v), 3) for v in sel.quality_4hz[::4]],
        maternal_blank=[int(v > 0) for v in sel.maternal_blank_4hz[::4]],
        selected=[int(v) for v in sel.selected[::4]],
        hop_s=sel.hop_s, hop_scores=[[round(float(v), 3) for v in row] for row in sel.window_scores],
        n_switches=sel.n_switches, raw=ex, maternal_beats=[round(float(b), 2) for b in mb],
        epochs=figo_epochs(rep), snaps=replay_drivers[0], drivers=replay_drivers[1], parity_default=parity_default)


def real_scenario(sid, title, blurb, pid, ph, minutes, predictor, parity):
    from ingestion import load_ctu_chb_record
    print("scenario", sid, flush=True)
    fhr, uc, _ = load_ctu_chb_record(os.path.join(REPO, "data", "raw", "ctu-chb-intrapartum", pid))
    n = int(minutes * 60 * OUT_FS)
    fhr, uc = fhr[-n:].astype(float), uc[-n:].astype(float)
    # quality for a single recorded channel: measured fraction over a 20 s window
    meas = (fhr > 0).astype(float)
    k = int(20 * OUT_FS)
    q = np.convolve(meas, np.ones(k) / k, mode="same")
    sel = SelectionResult(fhr_4hz=fhr, uc_4hz=uc, quality_4hz=q, selected=np.zeros(len(fhr), int),
                          channel_names=["recorded FHR"], hop_s=5.0, window_scores=np.zeros((1, 1)),
                          maternal_blank_4hz=np.zeros(len(fhr)))
    rep = build_report(sel)
    rp = replay(sel, predictor, len(fhr) / OUT_FS)
    return dict(
        id=sid, title=title, blurb=blurb, kind="real", dur_s=len(fhr) / OUT_FS, record=pid, ph=ph,
        channels=[], abdominal=["recorded FHR"], truth_fhr=None, maternal_hr=None, channel_fhr={},
        fused_fhr=series1hz(fhr), uc=[round(float(v), 1) for v in uc[::4]],
        quality=[round(float(v), 3) for v in q[::4]], maternal_blank=[0] * (len(fhr) // 4),
        selected=[0] * (len(fhr) // 4), hop_s=5.0, hop_scores=[], n_switches=0, raw=[], maternal_beats=[],
        epochs=figo_epochs(rep), snaps=rp[0], drivers=rp[1], parity_default=int(parity))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--inline", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    predictor = URMModel()
    import pandas as pd
    meta_csv = pd.read_csv(os.path.join(REPO, 'data', 'raw', 'ctu-chb-intrapartum', 'clinical_metadata.csv')).set_index('record_id')
    D = 2400.0
    sc = [
        sim_scenario("clean", "Clean array", "All four abdominal channels are healthy. The maternal ECG reference is clean.",
                     D, predictor, seed=11),
        sim_scenario("faults", "Sensor faults", "The channel in use at the start (electrode 1) picks up a motion burst from 8 to 17 min, "
                     "the channel it hands over to (piezo 2) drops out from 17 to 25 min, and piezo 1 is dead until 15 min. "
                     "Watch the selector move to a healthy channel each time.",
                     D, predictor, seed=12,
                     faults=[Fault("piezo1", 0, 900, "dropout"), Fault("electrode1", 480, 1020, "motion"),
                             Fault("piezo2", 1020, 1500, "dropout"), Fault("electrode2", 1500, 1800, "motion")]),
        sim_scenario("maternal", "Fetal HR on the maternal rate",
                     "From 17 to 28 min the simulated fetal heart rate falls to about 84 bpm, the same as the maternal "
                     "pulse. The system cannot tell them apart, so it blanks those minutes rather than report them.",
                     D, predictor, seed=13, maternal_hr=82.0, brady=(1000, 1700, 84.0)),
        sim_scenario("lost", "Signal lost", "Every abdominal channel drops out from 25 min on. The alert must say it cannot judge.",
                     D, predictor, seed=14, faults=[Fault(n, 1500, D, "dropout") for n in ALL]),
    ]
    # two real recordings chosen from P6's own in-sample scores: a clear positive and a clear negative
    import csv
    rows = list(csv.DictReader(open(os.path.join(REPO, "scripts", "multisensor_demo", "real_picks.csv"))))
    for i, row in enumerate(rows):
        sc.append(real_scenario(f"real{i + 1}", row["title"], row["blurb"], row["pid"], float(row["ph"]), 40, predictor,
                                 meta_csv.loc[int(row["pid"]), "parity"]))

    meta = dict(alpha=ALPHA, parities=PARITIES, margins=MARGINS, threshold=UNC.threshold, q_min=UNC.q_min, z=UNC.z, k_q=UNC.k_q, features=FEATURE_NAMES)
    manifest = []
    for s in sc:
        s["meta"] = meta
        manifest.append(dict(id=s["id"], title=s["title"], kind=s["kind"]))
        if not a.inline:
            json.dump(s, open(os.path.join(a.out, f"{s['id']}.json"), "w"), separators=(",", ":"))
    tpl = open(os.path.join(os.path.dirname(__file__), "template.html")).read()
    if a.inline:
        tpl = tpl.replace("/*__INLINE__*/null", json.dumps(sc, separators=(",", ":")))
    else:
        tpl = tpl.replace("/*__INLINE__*/null", "null")
    tpl = tpl.replace("/*__MANIFEST__*/[]", json.dumps(manifest))
    open(os.path.join(a.out, "index.html"), "w").write(tpl)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
