#!/usr/bin/env python3
"""Visualize 'what the fly sees': the game frame, the hexagonal ommatidial sampling on the real
right-eye lattice, and the ON (L1) / OFF (L2) lamina drive."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.eye import CompoundEye
from malefly.pacman import MicroPacman
from malefly.render import render_pacman

ROOT = Path(__file__).resolve().parents[1]

def main():
    c = load_npz(ROOT / "data" / "malecns_v1_graph.npz")
    eye = CompoundEye(ROOT / "data" / "io_map.npz", c.body_ids, eye="R", gain=40.0)
    env = MicroPacman(seed=2, ghost=True, max_steps=70); env.reset()
    img = render_pacman(env, 12)

    lum = eye.sample(img)
    base = lum.mean()
    on = np.clip(lum - base, 0, None); off = np.clip(base - lum, 0, None)
    # ommatidium centers in image space
    H, W = img.shape
    px, py = eye.sx * (W - 1), eye.sy * (H - 1)

    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    ax[0].imshow(img, cmap="gray", origin="upper"); ax[0].set_title("Game frame (rendered board)")
    ax[0].axis("off")
    for a, val, ttl, cm in ((ax[1], lum, f"Ommatidial luminance\n({eye.n_columns} real right-eye columns)", "gray"),
                            (ax[2], on, "L1 drive (ON / brighter-than-mean)", "Greens"),
                            (ax[3], off, "L2 drive (OFF / darker-than-mean)", "Purples")):
        sc = a.scatter(px, py, c=val, cmap=cm, s=14, marker="h", edgecolors="none")
        a.invert_yaxis(); a.set_aspect("equal"); a.set_title(ttl); a.axis("off")
        fig.colorbar(sc, ax=a, fraction=0.046, pad=0.04)
    fig.suptitle("MaleFly compound eye — real MaleCNS ommatidial lattice sampling the game", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = ROOT / "results" / "eye_view.png"
    fig.savefig(out, dpi=130); print("wrote", out)

if __name__ == "__main__":
    main()
