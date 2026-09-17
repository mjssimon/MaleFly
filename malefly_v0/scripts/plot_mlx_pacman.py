#!/usr/bin/env python3
"""Plot the embodied plastic fly result: recurrent-plasticity learning curve, and greedy-eval
comparison of the learned fly vs its untrained/frozen self vs random."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "pacman_mlx.json"

def smooth(x, k=15):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(k) / k, mode="valid") if len(x) >= k else x

def main():
    d = json.loads(RES.read_text()); per = d["per_seed"]; sm = d["summary"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

    m = min(len(r["curve_returns"]) for r in per)
    curve = np.mean([r["curve_returns"][:m] for r in per], axis=0)
    foods = np.mean([r["curve_foods"][:m] for r in per], axis=0)
    ax[0].plot(smooth(curve), color="#54A24B", lw=2, label="episode return (train)")
    ax[0].axhline(sm["return_random"], color="#BAB0AC", ls=":", lw=1.5, label=f"random ({sm['return_random']:.2f})")
    ax[0].set_xlabel("training episode"); ax[0].set_ylabel("episode return (15-ep moving avg)")
    ax[0].set_title("Recurrent plasticity learns to play\n(the connectome rewires; no trained readout)")
    ax[0].legend(fontsize=8, loc="lower right"); ax[0].grid(alpha=0.3)
    axf = ax[0].twinx(); axf.plot(smooth(foods), color="#F58518", lw=1.3, alpha=0.8)
    axf.set_ylabel("foods / episode", color="#F58518")

    labels = ["untrained\n(plastic)", "learned\n(plastic)", "frozen\n(lr=0)", "random"]
    vals = [sm["return_before"], sm["return_after"], sm["return_frozen"], sm["return_random"]]
    colors = ["#9ecae1", "#4C78A8", "#B279A2", "#BAB0AC"]
    ax[1].bar(labels, vals, color=colors)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_ylabel("mean held-out return (greedy)")
    ax[1].set_title("Learned fly vs baselines")
    ax[1].grid(alpha=0.3, axis="y")
    for i, v in enumerate(vals):
        ax[1].text(i, v - 0.06, f"{v:.2f}", ha="center", va="top", fontsize=9)

    fig.suptitle("Embodied plastic fly on Pac-Man — real eye, real connectome, learning in the recurrent weights (MLX/Metal)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = ROOT / "results" / "pacman_mlx_learning.png"
    fig.savefig(out, dpi=130); print("wrote", out)

if __name__ == "__main__":
    main()
