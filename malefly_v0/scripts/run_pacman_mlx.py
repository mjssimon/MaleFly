#!/usr/bin/env python3
"""The full embodied experiment: a fly whose recurrent connectome learns to play Pac-Man via
reward-modulated plasticity on the Metal GPU. Compares plastic (lr>0) vs frozen (lr=0, same
action-pool readout) vs random policy.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.pacman import MicroPacman
from malefly.mlx_agent import MLXFlyController

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "malecns_v1_graph.npz"; IOMAP = ROOT / "data" / "io_map.npz"

def random_eval(seed, episodes):
    rng = np.random.default_rng(seed); rs = []; fs = []
    for _ in range(episodes):
        env = MicroPacman(seed=seed + 100, ghost=True, max_steps=70); env.reset(); done = False
        total = 0.; info = {"foods": 0}
        while not done:
            st = env.step(int(rng.integers(4))); done = st.done; total += st.reward; info = st.info
        rs.append(total); fs.append(info.get("foods", 0))
    return {"mean_return": float(np.mean(rs)), "mean_foods": float(np.mean(fs))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--eval-episodes", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--sim-steps", type=int, default=8)
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--pool-gain", type=float, default=1.2)
    ap.add_argument("--deep-gain", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=0.004)
    ap.add_argument("--shaping", type=float, default=0.9)
    ap.add_argument("--out", default="results/pacman_mlx.json")
    a = ap.parse_args()
    c = load_npz(GRAPH); W = c.W
    print(f"REAL connectome {W.shape[0]:,}n/{W.nnz:,}e | embodied plastic fly on Metal GPU", flush=True)

    per = []
    for s in a.seeds:
        make_eval = lambda: MicroPacman(seed=s + 100, ghost=True, max_steps=70)
        rnd = random_eval(s, a.eval_episodes)
        # plastic
        ctrl = MLXFlyController(W, c.body_ids, IOMAP, seed=s, sim_steps=a.sim_steps, lr=a.lr, noise=a.noise,
                               pool_gain=a.pool_gain, deep_gain=a.deep_gain, weight_decay=a.weight_decay)
        before = ctrl.evaluate(make_eval(), a.eval_episodes)
        t = time.perf_counter()
        stats = ctrl.train(MicroPacman(seed=s, ghost=True, max_steps=70), a.episodes, shaping=a.shaping)
        el = time.perf_counter() - t
        after = ctrl.evaluate(make_eval(), a.eval_episodes)
        # frozen control (no plasticity), same readout
        frozen = MLXFlyController(W, c.body_ids, IOMAP, seed=s, sim_steps=a.sim_steps, lr=0.0, noise=a.noise)
        fro = frozen.evaluate(make_eval(), a.eval_episodes)
        r = {"seed": s, "train_seconds": el, "random": rnd,
             "before": {k: before[k] for k in ("mean_return", "mean_foods")},
             "after": {k: after[k] for k in ("mean_return", "mean_foods")},
             "frozen": {k: fro[k] for k in ("mean_return", "mean_foods")},
             "curve_returns": stats.returns, "curve_foods": stats.foods}
        print(f"[seed {s}] before={r['before']['mean_return']:.3f} after={r['after']['mean_return']:.3f} "
              f"frozen={r['frozen']['mean_return']:.3f} random={rnd['mean_return']:.3f} | "
              f"foods after={r['after']['mean_foods']:.3f} random={rnd['mean_foods']:.3f} | {el:.0f}s", flush=True)
        per.append(r)

    m = lambda k1, k2: float(np.mean([r[k1][k2] for r in per]))
    summary = {"return_before": m("before", "mean_return"), "return_after": m("after", "mean_return"),
               "return_frozen": m("frozen", "mean_return"), "return_random": m("random", "mean_return"),
               "foods_after": m("after", "mean_foods"), "foods_random": m("random", "mean_foods")}
    result = {"network": {"neurons": int(W.shape[0]), "edges": int(W.nnz),
                          "note": "eye + balanced connectome + reward-modulated recurrent plasticity (MLX); "
                                  "descending-neuron action pools; only recurrent weights learn"},
              "config": vars(a), "summary": summary, "per_seed": per}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("\nSUMMARY:\n" + json.dumps(summary, indent=2)); print("wrote", a.out)

if __name__ == "__main__":
    main()
