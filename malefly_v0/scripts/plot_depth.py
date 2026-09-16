#!/usr/bin/env python3
"""Plot the depth/decodability result: visual stimulus persistence vs synaptic depth, and the
absence of relational task features at any depth (linear or nonlinear)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "depth_decodability.json"

def main():
    d = json.loads(RES.read_text())
    net = d["rows"]
    depth_rows = [r for r in net if r["depth"] >= 0]
    xs = [r["depth"] for r in depth_rows]
    lin_img = [r["lin_img"] for r in depth_rows]
    nl_img = [r["nl_img"] for r in depth_rows]
    lin_obs = [max(-0.05, r["lin_obs"]) for r in depth_rows]
    nl_obs = [max(-0.05, r["nl_obs"]) for r in depth_rows]
    ncounts = [r["n_neurons"] for r in depth_rows]

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

    ax[0].plot(xs, lin_img, "o-", color="#4C78A8", label="linear decoder")
    ax[0].plot(xs, nl_img, "s--", color="#72B7B2", label="nonlinear (RBF) decoder")
    ax[0].axhline(1.0, color="k", lw=0.6, ls=":", alpha=0.6)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Visual stimulus survives, but fades with synaptic depth")
    ax[0].set_xlabel("synaptic depth from retina (shortest path)")
    ax[0].set_ylabel("stimulus reconstruction R²")
    for x, y, n in zip(xs, lin_img, ncounts):
        ax[0].annotate(f"{n//1000}k", (x, y), textcoords="offset points", xytext=(0, 7),
                       ha="center", fontsize=7, color="#555")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].axvspan(2.5, 3.5, color="#F58518", alpha=0.10)
    ax[0].annotate("descending\nneurons here", (3, 0.15), ha="center", fontsize=8, color="#B8600A")

    ax[1].plot(xs, lin_obs, "o-", color="#E45756", label="linear")
    ax[1].plot(xs, nl_obs, "s--", color="#B279A2", label="nonlinear (RBF)")
    ax[1].axhline(0.0, color="k", lw=0.6)
    ax[1].set_ylim(-0.06, 1.05)
    ax[1].set_title("Pac-Man task features are absent at every depth")
    ax[1].set_xlabel("synaptic depth from retina")
    ax[1].set_ylabel("relative food/ghost bearing  R²")
    ax[1].legend(); ax[1].grid(alpha=0.3)

    fig.suptitle("Where task information lives in the male fly connectome "
                 "(balanced network; equal readout width per depth)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = ROOT / "results" / "depth_decodability.png"
    fig.savefig(out, dpi=130); print("wrote", out)

if __name__ == "__main__":
    main()
