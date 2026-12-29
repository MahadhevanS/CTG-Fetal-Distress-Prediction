"""
Rebuild the Phase 2 signal networks whose weights were lost (the original script reported metrics but never saved
checkpoints). Uses the ORIGINAL training code and protocol from scripts/phase2_representation_eval.py unchanged
(same folds, seed SEED+fold, 25 epochs, AdamW lr 1e-3, pos_weight) and only adds: save every fold's weights, save the
out-of-fold window probabilities, and compare the patient-level AUROC with the value reported in
results/phase2_representation/phase2_results.json.

Nothing existing is overwritten: weights -> models/rebuilt_signal_nets/, metrics -> results/rebuild_signal_nets/.

Usage: python scripts/rebuild_signal_nets.py --exp Exp2.1_Raw_FHR_1D
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "scripts"))
os.chdir(BASE)

import scripts.phase2_representation_eval as p2  # noqa: E402

REPORTED = json.load(open("results/phase2_representation/phase2_results.json"))["results"]
MODEL_DIR = "models/rebuilt_signal_nets"
OUT_DIR = "results/rebuild_signal_nets"

EXPERIMENTS = {
    "Exp2.1_Raw_FHR_1D": dict(builder=lambda: p2.Model1D(in_channels=1, latent_dim=128), channels=[0], cont=[0]),
    "Exp2.2_MultiChannel_1D": dict(builder=lambda: p2.Model1D(in_channels=3, latent_dim=128), channels=[0, 1, 2], cont=[0, 1]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = EXPERIMENTS[args.exp]

    # wrap the original per-fold trainer so each fitted model is saved
    orig_train = p2.train_and_eval_fold
    counter = {"fold": 0}

    def train_and_save(model, *a, **k):
        counter["fold"] += 1
        preds = orig_train(model, *a, **k)
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"{args.exp}_fold{counter['fold']}.pt"))
        return preds

    p2.train_and_eval_fold = train_and_save

    d = torch.load(os.path.join(p2.DATA_DIR, "p2_dataset.pt"), weights_only=False)
    X = d["X"].numpy()[:, cfg["channels"], :]
    y, pid = d["y"].numpy(), d["pid"]
    rep = p2.run_experiment(args.exp, cfg["builder"], X, y, pid, cont_channel_indices=cfg["cont"])

    target = REPORTED[args.exp]["auroc"]
    out = {k: rep[k] for k in ("auroc", "auprc", "ci", "param_count", "window_auroc", "fold_aurocs") if k in rep}
    out.update(experiment=args.exp, reported_auroc=target, delta_vs_reported=round(out["auroc"] - target, 4),
               meets_reported=bool(out["auroc"] >= target - 5e-5))
    json.dump(out, open(os.path.join(OUT_DIR, f"{args.exp}.json"), "w"), indent=2)
    np.save(os.path.join(OUT_DIR, f"{args.exp}_oof_window_probs.npy"), rep["oof_window_probs"])
    print("\nRESULT", json.dumps({k: out[k] for k in ("experiment", "auroc", "reported_auroc", "delta_vs_reported", "meets_reported")}))


if __name__ == "__main__":
    main()
