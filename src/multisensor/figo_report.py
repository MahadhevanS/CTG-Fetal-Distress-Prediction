"""
Stage 3b -- explainable FIGO layer.

Takes the SELECTED, cleaned FHR and UC (stage 2 output) and reports, per
10-minute epoch:

  * the FIGO 2015 state from the frozen rule engine (src/figo_state/rules.py),
  * the features behind it (baseline, variability, accelerations,
    decelerations by type, contractions),
  * which criteria fired and why (the engine's own reason strings),
  * the SIGNAL-QUALITY STATUS of that same epoch -- mean quality, % measured,
    which channel supplied it, how much was blanked as maternal-lookalike --
    and a reliability verdict, so a clinician can tell a real finding from
    a bad signal.

The FIGO engine is not modified; this module only feeds it and annotates the
result. Epochs are the engine's own non-overlapping 10-minute blocks; a
trailing partial epoch is not reported (engine behaviour).
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from src.figo_state.epochs import EPOCH_MINUTES, EPOCH_SAMPLES, describe_recording
from src.figo_state.rules import NORMAL, PATHOLOGICAL, SUSPICIOUS, UNREADABLE, STATE_NAMES

from .types import SelectionResult

OUT_FS = 4.0
GOOD, DEGRADED, POOR = 0.7, 0.4, 0.0

STATE_LABEL = {**STATE_NAMES, UNREADABLE: "Unreadable"}


def quality_status(q: float) -> str:
    return "GOOD" if q >= GOOD else "DEGRADED" if q >= DEGRADED else "POOR"


@dataclass
class EpochReport:
    index: int
    t_start_min: float
    t_end_min: float
    figo_state: str
    readable: bool
    features: Dict[str, float]
    criteria: Dict[str, bool]
    reasons: List[str]
    # signal-quality status of the SAME epoch
    quality_mean: float
    quality_status: str
    pct_measured: float              # fraction of the epoch with an FHR estimate
    pct_maternal_blanked: float
    channels_used: Dict[str, float]  # channel -> fraction of epoch
    reliability: str                 # RELIABLE | CAUTION | UNRELIABLE
    reliability_note: str

    def to_text(self) -> str:
        head = (f"[{self.t_start_min:4.0f}-{self.t_end_min:4.0f} min] FIGO: {self.figo_state:<12s} "
                f"signal {self.quality_status} (q={self.quality_mean:.2f}, "
                f"{100 * self.pct_measured:.0f}% measured)  -> {self.reliability}")
        lines = [head]
        if self.readable:
            f = self.features
            lines.append(f"    baseline {f['baseline_bpm']:.0f} bpm | variability {f['variability_bpm']:.1f} bpm | "
                         f"accels {f['n_accels']:.0f} | decels {f['n_decels']:.0f} "
                         f"(early {f['n_decel_early']:.0f}/late {f['n_decel_late']:.0f}/"
                         f"var {f['n_decel_variable']:.0f}/prolonged {f['n_decel_prolonged']:.0f}) | "
                         f"contractions {f['n_contractions']:.0f}")
        for r in self.reasons:
            lines.append(f"    why: {r}")
        if self.reliability_note:
            lines.append(f"    note: {self.reliability_note}")
        return "\n".join(lines)


@dataclass
class FigoReport:
    epochs: List[EpochReport] = field(default_factory=list)

    @property
    def latest(self):
        return self.epochs[-1] if self.epochs else None

    def to_text(self) -> str:
        if not self.epochs:
            return (f"No complete {EPOCH_MINUTES:.0f}-minute epoch yet; "
                    "FIGO classification needs at least one.")
        return "\n".join(e.to_text() for e in self.epochs)


def _reliability(state: int, readable: bool, q: float, measured: float, maternal: float):
    if not readable or q < DEGRADED or measured < 0.5:
        return "UNRELIABLE", "Signal too poor; no FIGO finding should be drawn from this epoch."
    notes = []
    if maternal > 0.10:
        notes.append(f"{100 * maternal:.0f}% of the epoch resembled the maternal HR and was blanked")
    if q < GOOD:
        notes.append("signal degraded")
    if state in (SUSPICIOUS, PATHOLOGICAL) and q < GOOD:
        notes.append("abnormal finding on a degraded signal: check for artefact before acting")
    if notes:
        return "CAUTION", "; ".join(notes)
    return "RELIABLE", ""


def build_report(sel: SelectionResult) -> FigoReport:
    n = (len(sel.fhr_4hz) // EPOCH_SAMPLES) * EPOCH_SAMPLES
    if n == 0:
        return FigoReport()
    epochs, descs, decisions = describe_recording(sel.fhr_4hz[:n], sel.uc_4hz[:n], OUT_FS)

    out = []
    for ep, d, dec in zip(epochs, descs, decisions):
        a, b = ep["start"], ep["end"]
        q = float(sel.quality_4hz[a:b].mean())
        chans = sel.selected[a:b]
        used = {sel.channel_names[c]: float((chans == c).mean())
                for c in np.unique(chans) if c >= 0}
        measured = float((sel.fhr_4hz[a:b] > 0).mean())
        # blanked-as-maternal is recoverable from quality only indirectly, so the
        # selection stage records it in maternal_blank_4hz when available
        mat = float(getattr(sel, "maternal_blank_4hz", np.zeros(len(sel.fhr_4hz)))[a:b].mean())
        rel, note = _reliability(dec.state, dec.readable, q, measured, mat)
        feats = {k: float(getattr(d, k)) for k in
                 ("baseline_bpm", "variability_bpm", "stv_bpm", "n_accels", "n_contractions",
                  "n_decels", "n_decel_early", "n_decel_late", "n_decel_variable",
                  "n_decel_prolonged", "longest_decel_s", "deepest_decel_bpm", "usable")}
        crit = {k: bool(getattr(dec, k)) for k in
                ("baseline_normal", "variability_normal", "no_repetitive_decels",
                 "path_bradycardia", "path_reduced_variability_sustained",
                 "path_increased_variability_sustained", "path_repetitive_decels_sustained",
                 "path_single_prolonged_decel")}
        out.append(EpochReport(
            index=ep["index"], t_start_min=a / OUT_FS / 60, t_end_min=b / OUT_FS / 60,
            figo_state=STATE_LABEL.get(dec.state, str(dec.state)), readable=dec.readable,
            features=feats, criteria=crit, reasons=list(dec.reasons),
            quality_mean=q, quality_status=quality_status(q), pct_measured=measured,
            pct_maternal_blanked=mat, channels_used=used,
            reliability=rel, reliability_note=note))
    return FigoReport(out)
