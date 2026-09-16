#!/usr/bin/env python3
"""Plot the MLX recurrent-plasticity learning demo: reward-modulated plasticity raises the rewarded
target's firing far above the no-plasticity baseline."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "mlx_plasticity_demo.json"

def smooth(x, k=15):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(k) / k, mode="valid") if len(x) >= k else x

def main():
    d = json.loads(RES.read_text())
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(smooth(d["target_plastic"]), color="#E45756", lw=2, label="target — reward-modulated plasticity")
    ax.plot(smooth(d["target_lr0"]), color="#E45756", lw=1.4, ls=":", label="target — no plasticity (lr=0)")
    ax.plot(smooth(d["control_plastic"]), color="#4C78A8", lw=2, label="control — plasticity (never rewarded)")
    ax.plot(smooth(d["control_lr0"]), color="#4C78A8", lw=1.4, ls=":", label="control — no plasticity")
    w = d["weights"]
    txt = (f"synaptic potentiation (mean incoming weight):\n"
           f"  into target : {w['w_target'][0]:.1f} → {w['w_target'][1]:.1f}\n"
           f"  into control: {w['w_control'][0]:.1f} → {w['w_control'][1]:.1f}")
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8.5,
            family="monospace", bbox=dict(boxstyle="round", fc="#f4f4f4", ec="#ccc"))
    ax.set_xlabel("trial"); ax.set_ylabel("firing fraction / step")
    ax.set_title("Reward-modulated recurrent plasticity on the real connectome (MLX / Metal)\n"
                 "dopamine-gated three-factor rule learns to raise the rewarded target's activity")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = ROOT / "results" / "mlx_plasticity_demo.png"
    fig.savefig(out, dpi=130); print("wrote", out)

if __name__ == "__main__":
    main()
