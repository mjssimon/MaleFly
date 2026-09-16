#!/usr/bin/env python3
"""Plot the plasticity result: the identical reward-trained learner learns fast on the true
observation (control) but not from the frozen connectome reservoir (linear or feature-building)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"

def smooth(x, k=30):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(k) / k, mode="valid") if len(x) >= k else x

def main():
    plastic = json.loads((R / "pacman_plastic.json").read_text())
    ctrl = json.loads((R / "pg_control.json").read_text())
    per = plastic["per_run"]

    def mean_curve(hidden):
        cs = [r["curve_returns"] for r in per if r["hidden"] == hidden]
        m = min(len(c) for c in cs)
        return np.mean([c[:m] for c in cs], axis=0)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(smooth(ctrl["returns"]), color="#54A24B", lw=2,
            label="control: same learner on TRUE observation (no connectome)")
    ax.plot(smooth(mean_curve(128)), color="#4C78A8", lw=2,
            label="plastic feature head (hidden=128) on connectome reservoir")
    ax.plot(smooth(mean_curve(0)), color="#72B7B2", lw=2, ls="--",
            label="plastic linear head (hidden=0) on connectome reservoir")
    rr = plastic["summary"]["hidden_128"]["mean_random"]
    ax.axhline(rr, color="#BAB0AC", lw=1.5, ls=":", label=f"random policy ({rr:.2f})")

    ax.set_xlabel("training episode"); ax.set_ylabel("episode return (30-ep moving avg)")
    ax.set_title("Can plasticity build the missing features?\n"
                 "Reward-trained head learns from clean features, not from the frozen reservoir")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = R / "plastic_learning.png"
    fig.savefig(out, dpi=130); print("wrote", out)

if __name__ == "__main__":
    main()
