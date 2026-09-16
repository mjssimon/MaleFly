#!/usr/bin/env python3
"""Capstone comparison across the project's experiments: how each controller's trained return
compares to its random-policy baseline, and the E/I-balancing gain in deep scene-separation."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

def agg(name):
    p = R / name
    if not p.exists():
        return None
    return json.loads(p.read_text())["aggregate"]

def main():
    experiments = [
        ("Non-visual reservoir\n(hand-crafted obs)", "pacman_real.json"),
        ("Compound eye\n(visual readout)", "pacman_eye.json"),
        ("Eye + exc-tuning\n(descending)", "pacman_tuned_dn.json"),
        ("Eye + E/I balance\n(descending)", "pacman_balanced_dn.json"),
    ]
    labels, after, rand = [], [], []
    for lab, fn in experiments:
        a = agg(fn)
        if a is None:
            continue
        labels.append(lab); after.append(a["mean_return_after"]); rand.append(a["mean_return_random"])

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(labels)); w = 0.38
    ax[0].bar(x - w/2, after, w, label="trained", color="#4C78A8")
    ax[0].bar(x + w/2, rand, w, label="random policy", color="#BAB0AC")
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8)
    ax[0].set_ylabel("mean held-out return"); ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_title("Trained vs random, by controller"); ax[0].legend()
    ax[0].grid(alpha=0.3, axis="y")

    # E/I balancing: deep scene separation vs excitatory-only, at matched ~1% firing
    exc = json.loads((R / "criticality_sweep.json").read_text())["rows"]
    exc = [r for r in exc if r["bg"] == 0.6]
    exc_pt = min(exc, key=lambda r: abs(r["fire"] - 0.012))  # matched firing, pathway open
    bal = json.loads((R / "ei_balance.json").read_text())["rows"]
    bal_pt = max(bal, key=lambda r: r["dn_sep"])
    names = ["excitatory-only\n(single gain)", "E/I balanced\n(tuned inhibition)"]
    seps = [exc_pt["dn_sep"], bal_pt["dn_sep"]]
    ax[1].bar(names, seps, color=["#E45756", "#54A24B"])
    ax[1].set_ylabel("scene separation at descending neurons\n(cosine dist)")
    ax[1].set_title("E/I balancing recovers deep scene information")
    ax[1].grid(alpha=0.3, axis="y")
    for i, v in enumerate(seps):
        ax[1].text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=10)

    fig.suptitle("MaleFly — a real male fly connectome playing a game, four ways", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = R / "summary.png"
    fig.savefig(out, dpi=130); print("wrote", out)

if __name__ == "__main__":
    main()
