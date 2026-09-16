#!/usr/bin/env python3
"""Play MicroPac-Man with a reservoir controller driven by the REAL MaleCNS v1.0 connectome.

Same protocol as scripts/run_pacman.py, but the recurrent graph is the official male fly
brain (data/malecns_v1_graph.npz) instead of a random proxy. The connectome is frozen; only
a linear TD readout learns. Reports untrained vs trained vs random-policy baselines and, for
multiple readout/game seeds, an aggregate.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.snn import EventSparseLIF
from malefly.pacman import MicroPacman
from malefly.learning import FlyReservoirController

GRAPH = Path(__file__).resolve().parents[1] / "data" / "malecns_v1_graph.npz"

def random_eval(make_env, episodes=60, seed=0):
    rng = np.random.default_rng(seed); rs = []; fs = []
    for _ in range(episodes):
        env = make_env(); env.reset(); done = False; total = 0.; info = {"foods": 0}
        while not done:
            st = env.step(int(rng.integers(4))); done = st.done; total += st.reward; info = st.info
        rs.append(total); fs.append(info.get("foods", 0))
    return {"mean_return": float(np.mean(rs)), "std_return": float(np.std(rs)), "mean_foods": float(np.mean(fs))}

def run_seed(W, seed, episodes, w_syn, sim_steps, input_fraction, readout_fraction, eval_episodes):
    make_train = lambda: MicroPacman(seed=seed, ghost=True, max_steps=70)
    make_eval = lambda: MicroPacman(seed=seed + 100, ghost=True, max_steps=70)
    ctrl = FlyReservoirController(W, obs_dim=12, seed=seed, sim_steps=sim_steps, dt_ms=2.0,
                                  w_syn_mv=w_syn, input_fraction=input_fraction,
                                  readout_fraction=readout_fraction, engine_cls=EventSparseLIF)
    rnd = random_eval(make_eval, episodes=eval_episodes, seed=seed + 999)
    before = ctrl.evaluate(make_eval(), episodes=eval_episodes)
    t = time.perf_counter()
    stats = ctrl.train(make_train(), episodes=episodes)
    elapsed = time.perf_counter() - t
    after = ctrl.evaluate(make_eval(), episodes=eval_episodes)
    return {
        "seed": seed,
        "train_seconds": elapsed,
        "eval_random": rnd,
        "eval_before": {k: v for k, v in before.items() if k not in ("returns", "foods")},
        "eval_after": {k: v for k, v in after.items() if k not in ("returns", "foods")},
        "first100_return": float(np.mean(stats.returns[:100])),
        "last100_return": float(np.mean(stats.returns[-100:])),
        "first100_foods": float(np.mean(stats.foods[:100])),
        "last100_foods": float(np.mean(stats.foods[-100:])),
        "curve": {"returns": stats.returns, "foods": stats.foods},
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--eval-episodes", type=int, default=60)
    ap.add_argument("--w-syn", type=float, default=0.05)
    ap.add_argument("--sim-steps", type=int, default=4)
    ap.add_argument("--input-fraction", type=float, default=0.05)
    ap.add_argument("--readout-fraction", type=float, default=0.15)
    ap.add_argument("--out", default="results/pacman_real.json")
    a = ap.parse_args()

    c = load_npz(GRAPH)
    W = c.W
    print(f"REAL connectome: {c.source}  neurons={W.shape[0]:,}  edges={W.nnz:,}", flush=True)

    per_seed = []
    for s in a.seeds:
        t0 = time.perf_counter()
        r = run_seed(W, s, a.episodes, a.w_syn, a.sim_steps, a.input_fraction, a.readout_fraction, a.eval_episodes)
        print(f"[seed {s}] before={r['eval_before']['mean_return']:.3f} "
              f"after={r['eval_after']['mean_return']:.3f} random={r['eval_random']['mean_return']:.3f} | "
              f"foods before={r['eval_before']['mean_foods']:.3f} after={r['eval_after']['mean_foods']:.3f} "
              f"random={r['eval_random']['mean_foods']:.3f} | {r['train_seconds']:.0f}s "
              f"(wall {time.perf_counter()-t0:.0f}s)", flush=True)
        per_seed.append(r)

    def mean(key_path):
        vals = []
        for r in per_seed:
            d = r
            for k in key_path:
                d = d[k]
            vals.append(d)
        return float(np.mean(vals))

    agg = {
        "mean_return_before": mean(["eval_before", "mean_return"]),
        "mean_return_after": mean(["eval_after", "mean_return"]),
        "mean_return_random": mean(["eval_random", "mean_return"]),
        "mean_foods_before": mean(["eval_before", "mean_foods"]),
        "mean_foods_after": mean(["eval_after", "mean_foods"]),
        "mean_foods_random": mean(["eval_random", "mean_foods"]),
    }
    result = {
        "network": {"neurons": int(W.shape[0]), "edges": int(W.nnz), "source": c.source,
                    "note": "REAL MaleCNS v1.0 connectome, frozen recurrent reservoir; only linear TD readout trained"},
        "config": {"episodes": a.episodes, "seeds": a.seeds, "eval_episodes": a.eval_episodes,
                   "w_syn": a.w_syn, "sim_steps": a.sim_steps,
                   "input_fraction": a.input_fraction, "readout_fraction": a.readout_fraction},
        "aggregate": agg,
        "per_seed": per_seed,
    }
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("\nAGGREGATE:\n" + json.dumps(agg, indent=2))
    print("wrote", a.out)

if __name__ == "__main__":
    main()
