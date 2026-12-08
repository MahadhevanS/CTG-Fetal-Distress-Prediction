#!/usr/bin/env python
"""JNU-CTG side check of the frozen URM, exactly as pre-declared in docs/jnu_ctg_protocol.md.

Two stages:

  score    Reads every waveform from the zip, computes the parity-independent URM parts
           (TAM running score over the usable 20-min windows) and the gap/dropout stats.
           Outcome labels are NOT read in this stage.
  analyze  Joins the cached scores with metadata (parity from metadata) and runs the
           protocol's analyses once: primary / co-primary / sensitivities, operating point
           at the frozen threshold, descriptive calibration, outcome category.

Guards
  * Refuses to run for real unless docs/jnu_ctg_protocol.md and this script are committed
    and unmodified (so the protocol is frozen before scoring). Records the commit ids.
  * Refuses to overwrite an existing results.json (run once) unless --force.
  * --smoke runs on a subset and, in the analyze stage, replaces the real outcomes with
    random labels. It only tests the mechanics and never touches real outcomes.

Nothing is retuned: URM, alpha=0.35 and threshold 0.2101 come from src/multisensor/urm.py.

Usage
  python scripts/jnu_ctg_probe.py score   --zip JNU-CTG.zip --out results/jnu_ctg_probe
  python scripts/jnu_ctg_probe.py analyze --zip JNU-CTG.zip --out results/jnu_ctg_probe
  python scripts/jnu_ctg_probe.py all --zip JNU-CTG.zip --smoke 300 --out /tmp/jnu_smoke
"""
import argparse
import io
import json
import os
import subprocess
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

PROTOCOL = "docs/jnu_ctg_protocol.md"
SCRIPT = "scripts/jnu_ctg_probe.py"
PREFIX = "JNU-CTG/"
WAVE = PREFIX + "waveforms/csv_raw_7200/"
FS = 4.0
GAP_SEC = (1, 5, 30)             # gap thresholds, protocol section 10
N_BOOT = 2000
SEED = 20260101


# ---------------------------------------------------------------- guards
def _git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout.strip()


def freeze_check(allow_dirty):
    """Protocol and script must be committed and unmodified. Returns their commit ids."""
    dirty = _git("status", "--porcelain", "--", PROTOCOL, SCRIPT)
    ids = {p: _git("log", "-1", "--format=%H", "--", p) for p in (PROTOCOL, SCRIPT)}
    if not allow_dirty and (dirty or not all(ids.values())):
        sys.exit("REFUSED: commit docs/jnu_ctg_protocol.md and scripts/jnu_ctg_probe.py unmodified "
                 "before a real run (protocol freeze rule, section 11).")
    return ids


# ---------------------------------------------------------------- stage 1
_MODEL = None


def _init():
    global _MODEL
    import torch
    torch.set_num_threads(1)
    from src.multisensor.urm import URMModel
    _MODEL = URMModel()


def _gap_runs(zero):
    """Lengths (samples) of runs of consecutive True."""
    if not zero.any():
        return np.zeros(0, int)
    d = np.diff(np.r_[0, zero.astype(np.int8), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _score_one(args):
    zpath, rid = args
    from src.multisensor.p6 import WINDOW, STRIDE, WINDOW_MAX_MISSING
    global _ZF
    try:
        _ZF
    except NameError:
        _ZF = zipfile.ZipFile(zpath)
    raw = _ZF.read(f"{WAVE}{rid}.csv").decode("utf-8-sig")
    a = np.loadtxt(io.StringIO(raw), delimiter=",", skiprows=1, ndmin=2)
    fhr, uc = a[:, 0], a[:, 1]
    zero = fhr == 0
    runs = _gap_runs(zero)
    n_win = n_fail = 0
    for s in range(0, len(fhr) - WINDOW + 1, STRIDE):
        n_win += 1
        n_fail += int(zero[s:s + WINDOW].mean() > WINDOW_MAX_MISSING)
    row = dict(record_id=rid, n_samples=len(fhr), frac_zero=float(zero.mean()),
               n_windows=n_win, n_windows_failed=n_fail, tam_running=None, error="")
    try:
        prep = _MODEL.prepare(fhr, uc)
        if prep is not None:
            row["tam_running"] = [float(x) for x in prep["tam"]]
    except Exception as e:                          # recorded, never silently dropped
        row["error"] = repr(e)
    return row, runs


def stage_score(zpath, out, smoke, workers):
    z = zipfile.ZipFile(zpath)
    ids = sorted(n[len(WAVE):-4] for n in z.namelist() if n.startswith(WAVE) and n.endswith(".csv"))
    if smoke:
        ids = ids[::max(1, len(ids) // smoke)][:smoke]
    print(f"scoring {len(ids)} recordings with {workers} workers", flush=True)
    rows, gaps = [], []
    with Pool(workers, initializer=_init) as pool:
        for i, (r, g) in enumerate(pool.imap(_score_one, [(zpath, r) for r in ids], chunksize=16)):
            rows.append(r)
            gaps.append(g)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(ids)}", flush=True)
    df = pd.DataFrame(rows)
    df["tam_running"] = df["tam_running"].map(lambda v: json.dumps(v) if v is not None else "")
    df.to_csv(os.path.join(out, "record_scores.csv"), index=False)
    allg = np.concatenate(gaps) if gaps else np.zeros(0, int)
    np.save(os.path.join(out, "gap_runs_samples.npy"), allg)
    print("score stage done:", len(df), "records,", int((df.error != "").sum()), "errors")


# ---------------------------------------------------------------- stats helpers
def auc(s, y):
    from scipy.stats import rankdata
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


class ClusterBoot:
    """Resamples clusters (pregnancies) with replacement; keeps all their rows."""

    def __init__(self, cluster, n_boot, seed):
        codes, self.uniq = pd.factorize(cluster)
        order = np.argsort(codes, kind="stable")
        self.order = order
        counts = np.bincount(codes)
        self.starts = np.r_[0, np.cumsum(counts)[:-1]]
        self.counts = counts
        self.n_boot, self.rng = n_boot, np.random.default_rng(seed)

    def draws(self):
        for _ in range(self.n_boot):
            c = self.rng.integers(0, len(self.counts), len(self.counts))
            lens = self.counts[c]
            idx = np.repeat(self.starts[c] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
            yield self.order[idx]


def boot_metrics(y, scores, cluster, fns, n_boot=N_BOOT, seed=SEED):
    """fns: {name: f(y, scores_dict)->float}. Returns {name: (point, lo, hi)}."""
    pt = {k: f(y, scores) for k, f in fns.items()}
    vals = {k: [] for k in fns}
    for idx in ClusterBoot(cluster, n_boot, seed).draws():
        yb = y[idx]
        if yb.sum() == 0:
            continue
        sb = {k: v[idx] for k, v in scores.items()}
        for k, f in fns.items():
            vals[k].append(f(yb, sb))
    out = {}
    for k in fns:
        v = np.array(vals[k], float)
        v = v[~np.isnan(v)]
        out[k] = dict(point=float(pt[k]), lo=float(np.percentile(v, 2.5)) if len(v) else np.nan,
                      hi=float(np.percentile(v, 97.5)) if len(v) else np.nan, n_boot=int(len(v)))
    return out


def op_point(y, s, thr):
    a = s >= thr
    tp, fp = int((a & (y == 1)).sum()), int((a & (y == 0)).sum())
    fn, tn = int((~a & (y == 1)).sum()), int((~a & (y == 0)).sum())
    d = lambda n, m: n / m if m else np.nan
    return dict(sens=d(tp, tp + fn), spec=d(tn, tn + fp), ppv=d(tp, tp + fp), npv=d(tn, tn + fn),
                alert_frac=float(a.mean()))


def calibration(y, p):
    from sklearn.linear_model import LogisticRegression
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lg = np.log(p / (1 - p)).reshape(-1, 1)
    slope = float(LogisticRegression(C=1e6).fit(lg, y).coef_[0, 0]) if y.sum() > 1 else np.nan
    bins = np.quantile(p, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
    ece = float(sum((b == k).mean() * abs(y[b == k].mean() - p[b == k].mean())
                    for k in range(10) if (b == k).any()))
    return dict(slope=slope, ece=ece, mean_pred=float(p.mean()), prevalence=float(y.mean()))


def parse_ga(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    try:
        if "+" in s:
            w, d = s.split("+")
            return float(w) + float(d) / 7
        return float(s)
    except ValueError:
        return np.nan


# ---------------------------------------------------------------- stage 2
def analyze_set(df, endpoint, thr, label, n_boot):
    """df: one row per unit with columns y, cluster, urm, tam, parity_only, figo."""
    y = df["y"].to_numpy(int)
    sc = {k: df[k].to_numpy(float) for k in ("urm", "tam", "parity_only", "figo")}
    fns = {f"auc_{k}": (lambda yy, S, k=k: auc(S[k], yy)) for k in sc}
    fns["delta_urm_minus_parity"] = lambda yy, S: auc(S["urm"], yy) - auc(S["parity_only"], yy)
    r = dict(label=label, endpoint=endpoint, n_units=int(len(df)), n_pos=int(y.sum()),
             n_clusters=int(df["cluster"].nunique()))
    if y.sum() < 5:
        r["note"] = "too few positives"
        return r
    r["auroc"] = boot_metrics(y, sc, df["cluster"].to_numpy(), fns, n_boot)
    return r


def stage_analyze(zpath, out, smoke, thr, n_boot):
    meta = pd.read_csv(io.BytesIO(zipfile.ZipFile(zpath).read(PREFIX + "metadata.csv")), encoding="utf-8-sig")
    rec = pd.read_csv(os.path.join(out, "record_scores.csv"))
    rec["tam_running"] = rec["tam_running"].map(lambda s: json.loads(s) if isinstance(s, str) and s else None)
    d = rec.merge(meta[["record_id", "patient_id", "parity", "gestational_age", "neonatal_asphyxia",
                        "apgar_1min", "apgar_5min", "figo_label"]], on="record_id", how="left")
    for c in ("parity", "neonatal_asphyxia", "apgar_1min", "apgar_5min", "figo_label"):
        d[c] = pd.to_numeric(d[c], errors="coerce")             # stray strings -> NaN (excluded)
    d["ga"] = d["gestational_age"].map(parse_ga)
    d["rec_no"] = d["record_id"].str.split("_").str[0].astype(int)

    # --- flow table, before any outcome is looked at
    flow = dict(recordings_scored=int(len(d)), score_errors=int((d.error.fillna("") != "").sum()))
    d = d[d["tam_running"].notna()].copy()
    flow["recordings_with_usable_windows"] = int(len(d))
    flow["pregnancies_with_usable_windows"] = int(d.patient_id.nunique())
    flow["records_missing_parity"] = int(d.parity.isna().sum())
    d = d[d.parity.notna()].copy()
    flow["recordings_in_analysis"] = int(len(d))
    flow["pregnancies_in_analysis"] = int(d.patient_id.nunique())

    # --- scores (parity from metadata; the MCM is the frozen parity model)
    from src.multisensor.urm import URMModel, ALPHA
    m = URMModel()
    pp = {p: m.p_parity(p) for p in d.parity.unique()}
    d["parity_only"] = d.parity.map(pp)
    d["tam"] = d.tam_running.map(max)
    d["urm"] = d.apply(lambda r: float(ALPHA * max(r.tam_running) + (1 - ALPHA) * r.parity_only), axis=1)
    d["figo"] = d["figo_label"].astype(float)

    # --- outcomes
    if smoke:                                         # mechanics only: random labels
        rng = np.random.default_rng(1)
        pat = pd.Series(rng.random(d.patient_id.nunique()) < 0.1, index=d.patient_id.unique())
        d["neonatal_asphyxia"] = d.patient_id.map(pat).astype(float)
        d["apgar_5min"] = d["neonatal_asphyxia"].map({1.0: 5, 0.0: 9})
        d["apgar_1min"] = d["apgar_5min"]
    ends = {"neonatal_asphyxia": d["neonatal_asphyxia"],
            "apgar5_lt7": (d["apgar_5min"] < 7).where(d["apgar_5min"].notna()).astype(float),
            "apgar1_lt7": (d["apgar_1min"] < 7).where(d["apgar_1min"].notna()).astype(float)}

    def preg_level(x):
        g = x.groupby("patient_id")
        return pd.DataFrame(dict(cluster=g.patient_id.first(), urm=g.urm.max(), tam=g.tam.max(),
                                 parity_only=g.parity_only.first(), figo=g.figo.max(),
                                 y=g.y.first(), ga=g.ga.first(), n_rec=g.size()))

    res = dict(flow=flow, threshold=thr, n_boot=n_boot, smoke=bool(smoke), analyses=[])
    primary_preg = None
    for ep, yv in ends.items():
        x = d.assign(y=yv).dropna(subset=["y"])
        # S0 main: pregnancy = max over recordings
        P = preg_level(x)
        res["analyses"].append(analyze_set(P, ep, thr, "S0 pregnancy-max (primary)" if ep == "neonatal_asphyxia" else "S0 pregnancy-max", n_boot))
        if ep == "neonatal_asphyxia":
            primary_preg = P
            # co-primary: pooled recording level, clustered on pregnancy
            R = x.assign(cluster=x.patient_id)
            res["analyses"].append(analyze_set(R, ep, thr, "co-primary pooled recordings", n_boot))
            # sensitivities
            S1 = x.sort_values("rec_no").groupby("patient_id").tail(1).assign(cluster=lambda t: t.patient_id)
            res["analyses"].append(analyze_set(S1, ep, thr, "S1 highest-record-number single recording", n_boot))
            res["analyses"].append(analyze_set(P[P.ga >= 37], ep, thr, "S2 GA>=37", n_boot))
            res["analyses"].append(analyze_set(P[P.n_rec == 1], ep, thr, "S3 single-recording pregnancies", n_boot))

    # --- operating point + calibration (primary endpoint, S0 only; threshold NOT searched)
    P = primary_preg
    yv = P["y"].to_numpy(int)
    sc = {"urm": P.urm.to_numpy(float)}
    fns = {k: (lambda yy, S, k=k: op_point(yy, S["urm"], thr)[k]) for k in ("sens", "spec", "ppv", "npv", "alert_frac")}
    res["operating_point"] = boot_metrics(yv, sc, P.cluster.to_numpy(), fns, n_boot)
    res["calibration_descriptive"] = calibration(yv, P.urm.to_numpy(float))

    # --- outcome category (protocol section 8), primary endpoint S0
    a = res["analyses"][0]
    if "auroc" in a:
        u, dl = a["auroc"]["auc_urm"], a["auroc"]["delta_urm_minus_parity"]
        if dl["lo"] > 0:
            cat = "A"
        elif u["lo"] <= 0.5 or dl["hi"] < 0:
            cat = "C"
        else:
            cat = "B"
        res["category"] = cat
        res["category_note"] = ("A also had URM AUROC CI including 0.5" if cat == "A" and u["lo"] <= 0.5 else "")

    # --- descriptive gap/dropout stats (section 10); no outcomes
    g = np.load(os.path.join(out, "gap_runs_samples.npy"))
    rec_all = pd.read_csv(os.path.join(out, "record_scores.csv"))
    gs = {f"gaps_ge_{s}s": int((g >= s * FS).sum()) for s in GAP_SEC}
    res["descriptive"] = dict(
        n_recordings=int(len(rec_all)),
        frac_zero_mean=float(rec_all.frac_zero.mean()),
        frac_zero_pctl={q: float(np.percentile(rec_all.frac_zero, q)) for q in (50, 75, 90, 95, 99)},
        recordings_with_any_zero=float((rec_all.frac_zero > 0).mean()),
        windows_total=int(rec_all.n_windows.sum()), windows_failed=int(rec_all.n_windows_failed.sum()),
        windows_failed_frac=float(rec_all.n_windows_failed.sum() / max(1, rec_all.n_windows.sum())),
        recordings_all_windows_failed=float((rec_all.n_windows_failed == rec_all.n_windows).mean()),
        gap_counts=gs, gap_length_sec_pctl={q: float(np.percentile(g, q) / FS) for q in (50, 90, 99)} if len(g) else {},
        gap_runs_total=int(len(g)))
    return res


def to_md(res):
    L = [f"# JNU-CTG probe results{' (SMOKE: random labels, mechanics only)' if res['smoke'] else ''}", "",
         "Protocol: docs/jnu_ctg_protocol.md. Frozen URM, threshold %.4f. Cluster bootstrap n=%d." %
         (res["threshold"], res["n_boot"]), ""]
    L += ["## Flow", *[f"- {k}: {v}" for k, v in res["flow"].items()], ""]
    L += ["## AUROC (95% pregnancy-clustered bootstrap CI)", "",
          "| analysis | endpoint | units | pos | URM | TAM | parity-only | FIGO label | ΔURM−parity |",
          "|---|---|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['point']:.3f} ({d['lo']:.3f}–{d['hi']:.3f})"
    for a in res["analyses"]:
        if "auroc" not in a:
            L.append(f"| {a['label']} | {a['endpoint']} | {a['n_units']} | {a['n_pos']} | too few positives |||||")
            continue
        r = a["auroc"]
        L.append(f"| {a['label']} | {a['endpoint']} | {a['n_units']} | {a['n_pos']} | {f(r['auc_urm'])} | "
                 f"{f(r['auc_tam'])} | {f(r['auc_parity_only'])} | {f(r['auc_figo'])} | {f(r['delta_urm_minus_parity'])} |")
    L += ["", f"**Category (section 8): {res.get('category', 'n/a')}** {res.get('category_note', '')}", "",
          "## Operating point at the frozen threshold (primary endpoint, S0)", ""]
    L += [f"- {k}: {f(v)}" for k, v in res["operating_point"].items()]
    c = res["calibration_descriptive"]
    L += ["", "## Calibration (descriptive)", f"- slope {c['slope']:.2f}, ECE {c['ece']:.3f}, "
          f"mean predicted {c['mean_pred']:.3f} vs prevalence {c['prevalence']:.4f}", "",
          "## Gap / dropout statistics (no outcomes)", "```", json.dumps(res["descriptive"], indent=1), "```", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "analyze", "all"])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "jnu_ctg_probe"))
    ap.add_argument("--smoke", type=int, default=0, help="N recordings; random labels, no freeze check")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ids = freeze_check(allow_dirty=bool(a.smoke))
    from src.multisensor.urm import URM_THRESHOLD
    rpath = os.path.join(a.out, "results.json")
    if a.stage in ("analyze", "all") and os.path.exists(rpath) and not a.force:
        sys.exit(f"REFUSED: {rpath} exists; the protocol is run once. Use --force only for a documented rerun.")
    if a.stage in ("score", "all"):
        stage_score(a.zip, a.out, a.smoke, a.workers)
    if a.stage in ("analyze", "all"):
        res = stage_analyze(a.zip, a.out, a.smoke, URM_THRESHOLD, a.n_boot)
        res["commits"] = ids
        json.dump(res, open(rpath, "w"), indent=1, default=float)
        open(os.path.join(a.out, "results.md"), "w").write(to_md(res))
        print(to_md(res))


if __name__ == "__main__":
    main()
