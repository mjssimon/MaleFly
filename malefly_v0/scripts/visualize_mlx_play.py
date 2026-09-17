#!/usr/bin/env python3
"""Render a trained MaleFly playing MicroPac-Man as an animated GIF: the game board, what the
compound eye sees, and the descending-neuron action decision, frame by frame.

Trains the plastic connectome (cached to data/mlx_trained_mag.npy), picks its best greedy episode,
and animates it.
"""
import sys, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.pacman import MicroPacman, ACTIONS
from malefly.render import render_pacman
from malefly.mlx_agent import MLXFlyController
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ACT_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]
ACT_ARROW = {0: (0, -0.35), 1: (0, 0.35), 2: (-0.35, 0), 3: (0.35, 0)}

def capture_episode(ctrl, seed):
    env = MicroPacman(seed=seed, ghost=True, max_steps=70); env.reset(); ctrl.reset_state()
    frames = []; done = False
    while not done:
        a, scores = ctrl.act(env, greedy=True)
        frames.append({"walls": env.walls.copy(), "pac": env.pac.copy(), "food": env.food.copy(),
                       "ghost": env.ghost.copy(), "size": env.size, "foods": env.foods,
                       "t": env.t, "scores": scores.copy(), "action": a})
        st = env.step(a); done = st.done
    frames.append({"walls": env.walls.copy(), "pac": env.pac.copy(), "food": env.food.copy(),
                   "ghost": env.ghost.copy(), "size": env.size, "foods": env.foods,
                   "t": env.t, "scores": frames[-1]["scores"], "action": None})
    return frames

def board_rgb(f):
    s = f["size"]; img = np.zeros((s, s, 3), np.float32)
    img[:] = np.array([0.10, 0.11, 0.20])           # corridor
    img[f["walls"]] = np.array([0.02, 0.03, 0.08])  # walls
    return img

def render_frame(f, eye):
    fig = plt.figure(figsize=(9.5, 4.8))
    gs = GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 0.7], figure=fig,
                  wspace=0.25, hspace=0.35)
    # --- board ---
    axb = fig.add_subplot(gs[:, 0]); axb.imshow(board_rgb(f), origin="upper", interpolation="nearest")
    fr, fc = f["food"]; axb.scatter([fc], [fr], s=90, c="#ffd23f", marker="*", edgecolors="none", zorder=3)
    if f["ghost"][0] >= 0:
        gr, gc = f["ghost"]; axb.scatter([gc], [gr], s=170, c="#ff4d4d", marker="o", edgecolors="white", lw=0.6, zorder=4)
    pr, pc = f["pac"]; axb.scatter([pc], [pr], s=210, c="#39c5ff", marker="o", edgecolors="white", lw=0.8, zorder=5)
    if f["action"] is not None:
        dx, dy = ACT_ARROW[f["action"]]
        axb.annotate("", xy=(pc + dx * 1.6, pr + dy * 1.6), xytext=(pc, pr),
                     arrowprops=dict(arrowstyle="-|>", color="white", lw=2), zorder=6)
    axb.set_xticks([]); axb.set_yticks([]); axb.set_xlim(-0.5, f["size"] - 0.5); axb.set_ylim(f["size"] - 0.5, -0.5)
    axb.set_title(f"MicroPac-Man   step {f['t']}   food eaten: {f['foods']}", fontsize=11)
    # --- compound eye ---
    axe = fig.add_subplot(gs[0, 1])
    s = f["size"]; base = np.where(f["walls"], 0.0, 0.12).astype(np.float32)
    base[tuple(f["food"])] = 0.55
    if f["ghost"][0] >= 0: base[tuple(f["ghost"])] = 0.80
    base[tuple(f["pac"])] = 1.0
    lum = eye.sample(np.kron(base, np.ones((7, 7), np.float32)))
    axe.scatter(eye.sx, eye.sy, c=lum, cmap="magma", s=10, marker="h", edgecolors="none", vmin=0, vmax=1)
    axe.invert_yaxis(); axe.set_aspect("equal"); axe.set_xticks([]); axe.set_yticks([])
    axe.set_title("what the fly sees\n(892 real ommatidia)", fontsize=9)
    # --- action pools ---
    axa = fig.add_subplot(gs[1, 1]); sc = np.asarray(f["scores"], float)
    colors = ["#8899aa"] * 4
    if f["action"] is not None: colors[f["action"]] = "#39c5ff"
    axa.bar(ACT_NAMES, sc, color=colors)
    axa.set_title("descending-neuron action pools", fontsize=9)
    axa.tick_params(labelsize=8); axa.set_yticks([])
    for i, v in enumerate(sc):
        axa.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    fig.patch.set_facecolor("#f7f7f9")
    fig.suptitle("MaleFly — a real male fly connectome playing Pac-Man (learned in its recurrent weights)",
                 fontsize=11, y=0.99)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return Image.fromarray(img)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=250)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--out", default="results/malefly_plays.gif")
    a = ap.parse_args()

    c = load_npz(ROOT / "data" / "malecns_v1_graph.npz")
    ctrl = MLXFlyController(c.W, c.body_ids, ROOT / "data" / "io_map.npz", seed=0, sim_steps=8, lr=a.lr,
                           pool_gain=1.2, deep_gain=0.3, weight_decay=0.004)
    cache = ROOT / "data" / "mlx_trained_mag.npy"
    import mlx.core as mx
    if cache.exists() and not a.retrain:
        ctrl.brain.mag = mx.array(np.load(cache)); print("loaded trained weights", flush=True)
    else:
        print(f"training {a.episodes} episodes (per-action credit + shaping + homeostasis) ...", flush=True)
        ctrl.train(MicroPacman(seed=0, ghost=True, max_steps=70), a.episodes, shaping=0.9)
        np.save(cache, np.array(ctrl.brain.mag)); print("saved trained weights", flush=True)

    # pick the greedy episode (over many seeds) that eats the most food
    best = None
    for seed in range(150, 220):
        fr = capture_episode(ctrl, seed)
        foods = fr[-1]["foods"]; length = len(fr)
        if best is None or (foods, length) > (best[1], best[2]):
            best = (fr, foods, length, seed)
    frames, foods, length, seed = best
    print(f"best episode: seed {seed}, {foods} food eaten, {length} steps", flush=True)

    imgs = [render_frame(f, ctrl.eye) for f in frames]
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    hold = [imgs[0]] * 3 + imgs + [imgs[-1]] * 6
    hold[0].save(out, save_all=True, append_images=hold[1:], duration=280, loop=0, optimize=True)
    print("wrote", out, f"({out.stat().st_size/1e6:.1f} MB, {len(hold)} frames)")

if __name__ == "__main__":
    main()
