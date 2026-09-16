#!/usr/bin/env python3
"""Plot the criticality phase transition: how excitability E opens the deep motor pathway."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "criticality_sweep.json"

def main():
    d = json.loads(RES.read_text()); dn_total = d["dn_total"]
    rows = [r for r in d["rows"] if r["bg"] == 0.6] or d["rows"]
    rows = sorted(rows, key=lambda r: r["E"])
    E = [r["E"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))

    ax[0].plot(E, [100 * r["dn_active"] / dn_total for r in rows], "o-", color="#4C78A8")
    ax[0].set_title("Deep motor pathway opens"); ax[0].set_xlabel("excitability E")
    ax[0].set_ylabel("% of descending neurons active"); ax[0].grid(alpha=0.3)
    ax[0].axhline(0, color="k", lw=0.6)

    ax[1].plot(E, [r["fire"] * 100 for r in rows], "o-", color="#54A24B", label="pop. firing %")
    ax[1].axhline(0, color="k", lw=0.6)
    ax1b = ax[1].twinx()
    ax1b.plot(E, [r["sigma"] for r in rows], "s--", color="#E45756", label="branching σ")
    ax1b.axhline(1.0, color="#E45756", lw=0.8, ls=":", alpha=0.7)
    ax[1].set_title("Network activity & criticality"); ax[1].set_xlabel("excitability E")
    ax[1].set_ylabel("population firing (%)"); ax1b.set_ylabel("branching ratio σ (→1 critical)")
    ax[1].grid(alpha=0.3)

    ax[2].plot(E, [r["dn_sep"] for r in rows], "o-", color="#B279A2", label="descending")
    ax[2].plot(E, [r["vis_sep"] for r in rows], "s-", color="#F58518", label="visual (optic lobe)")
    ax[2].set_title("Scene information at deep neurons"); ax[2].set_xlabel("excitability E")
    ax[2].set_ylabel("per-scene separation (cosine dist)"); ax[2].legend(); ax[2].grid(alpha=0.3)

    fig.suptitle("Tuning the frozen MaleCNS connectome toward criticality "
                 "(homeostatic normalization; background 0.6)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = ROOT / "results" / "criticality_phase.png"
    fig.savefig(out, dpi=130); print("wrote", out)

if __name__ == "__main__":
    main()
