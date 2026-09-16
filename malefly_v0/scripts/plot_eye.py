#!/usr/bin/env python3
"""Plot learning curves + baseline comparison for the real-connectome Pac-Man run."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results" / "pacman_eye.json"

def smooth(x, k=25):
    x = np.asarray(x, float)
    if len(x) < k: return x
    return np.convolve(x, np.ones(k)/k, mode="valid")

def main():
    d = json.loads(RES.read_text())
    per = d["per_seed"]; agg = d["aggregate"]; net = d["network"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))

    for r in per:
        ax[0].plot(smooth(r["curve"]["returns"]), label=f"seed {r['seed']}", alpha=0.9)
    ax[0].set_title("Training return (25-episode moving avg)")
    ax[0].set_xlabel("episode"); ax[0].set_ylabel("episode return"); ax[0].legend(); ax[0].grid(alpha=0.3)

    labels = ["untrained\nreadout", "trained\nreadout", "random\npolicy"]
    ret = [agg["mean_return_before"], agg["mean_return_after"], agg["mean_return_random"]]
    food = [agg["mean_foods_before"], agg["mean_foods_after"], agg["mean_foods_random"]]
    x = np.arange(3); w = 0.38
    ax2 = ax[1]; ax3 = ax2.twinx()
    b1 = ax2.bar(x - w/2, ret, w, color="#4C78A8", label="mean return")
    b2 = ax3.bar(x + w/2, food, w, color="#F58518", label="mean foods/ep")
    ax2.set_xticks(x); ax2.set_xticklabels(labels)
    ax2.set_ylabel("mean held-out return"); ax3.set_ylabel("mean foods / episode")
    ax2.set_title("Held-out evaluation (3 seeds x 60 episodes)")
    ax2.axhline(0, color="k", lw=0.6)
    ax2.legend(handles=[b1, b2], loc="lower right")

    fig.suptitle(f"MaleFly through a REAL compound eye (MaleCNS v1.0) "
                 f"({net['neurons']:,} neurons, {net['edges']:,} edges; frozen reservoir, TD readout)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = RES.parent / "pacman_eye_learning.png"
    fig.savefig(out, dpi=130)
    print("wrote", out)

if __name__ == "__main__":
    main()
