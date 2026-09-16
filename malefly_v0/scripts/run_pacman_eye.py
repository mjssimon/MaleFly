#!/usr/bin/env python3
"""Embodied MaleFly: play MicroPac-Man through a real Drosophila compound eye.

Pipeline (all anatomy is real MaleCNS v1.0):
  game frame -> hexagonal ommatidia (CompoundEye) -> real L1/L2 lamina neurons
             -> frozen 166k-neuron connectome -> graded state of real optic-lobe neurons
             -> linear TD readout -> action.
Only the linear readout learns. Reports untrained vs trained vs random baselines per seed.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.pacman import MicroPacman
from malefly.embodied import EmbodiedFlyController

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "malecns_v1_graph.npz"
IOMAP = ROOT / "data" / "io_map.npz"

def random_eval(make_env, episodes, seed):
    rng = np.random.default_rng(seed); rs = []; fs = []
    for _ in range(episodes):
        env = make_env(); env.reset(); done = False; total = 0.; info = {"foods": 0}
        while not done:
            st = env.step(int(rng.integers(4))); done = st.done; total += st.reward; info = st.info
        rs.append(total); fs.append(info.get("foods", 0))
    return {"mean_return": float(np.mean(rs)), "mean_foods": float(np.mean(fs))}

def run_seed(W, body_ids, seed, episodes, eval_episodes, cfg):
    make_train = lambda: MicroPacman(seed=seed, ghost=True, max_steps=70)
    make_eval = lambda: MicroPacman(seed=seed + 100, ghost=True, max_steps=70)
    ctrl = EmbodiedFlyController(W, body_ids, IOMAP, seed=seed, **cfg)
    rnd = random_eval(make_eval, eval_episodes, seed + 999)
    before = ctrl.evaluate(make_eval(), episodes=eval_episodes)
    t = time.perf_counter(); stats = ctrl.train(make_train(), episodes=episodes)
    elapsed = time.perf_counter() - t
    after = ctrl.evaluate(make_eval(), episodes=eval_episodes)
    return {
        "seed": seed, "train_seconds": elapsed,
        "eye_columns": ctrl.eye.n_columns, "readout_neurons": int(len(ctrl.readout_idx)),
        "eval_random": rnd,
        "eval_before": {k: v for k, v in before.items() if k not in ("returns", "foods")},
        "eval_after": {k: v for k, v in after.items() if k not in ("returns", "foods")},
        "curve": {"returns": stats.returns, "foods": stats.foods},
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--eval-episodes", type=int, default=40)
    ap.add_argument("--sim-steps", type=int, default=20)
    ap.add_argument("--eye-gain", type=float, default=40.0)
    ap.add_argument("--w-syn", type=float, default=0.10)
    ap.add_argument("--readout", default="visual")
    ap.add_argument("--readout-subsample", type=int, default=8000)
    ap.add_argument("--homeostatic", action="store_true")
    ap.add_argument("--background", type=float, default=0.0)
    ap.add_argument("--balance-exc", type=float, default=0.0)
    ap.add_argument("--balance-inh", type=float, default=0.0)
    ap.add_argument("--out", default="results/pacman_eye.json")
    a = ap.parse_args()

    c = load_npz(GRAPH); W = c.W
    print(f"REAL connectome: {c.source}  neurons={W.shape[0]:,}  edges={W.nnz:,}", flush=True)
    cfg = dict(sim_steps=a.sim_steps, eye_gain=a.eye_gain, w_syn_mv=a.w_syn,
               readout=a.readout, readout_subsample=a.readout_subsample,
               homeostatic=a.homeostatic, background=a.background,
               balance_exc=a.balance_exc, balance_inh=a.balance_inh)

    per = []
    for s in a.seeds:
        t0 = time.perf_counter()
        r = run_seed(W, c.body_ids, s, a.episodes, a.eval_episodes, cfg)
        print(f"[seed {s}] before={r['eval_before']['mean_return']:.3f} "
              f"after={r['eval_after']['mean_return']:.3f} random={r['eval_random']['mean_return']:.3f} | "
              f"foods before={r['eval_before']['mean_foods']:.3f} after={r['eval_after']['mean_foods']:.3f} "
              f"random={r['eval_random']['mean_foods']:.3f} | {r['train_seconds']:.0f}s train "
              f"(wall {time.perf_counter()-t0:.0f}s)", flush=True)
        per.append(r)

    m = lambda kp: float(np.mean([r[kp[0]][kp[1]] for r in per]))
    agg = {
        "mean_return_before": m(("eval_before", "mean_return")),
        "mean_return_after": m(("eval_after", "mean_return")),
        "mean_return_random": m(("eval_random", "mean_return")),
        "mean_foods_before": m(("eval_before", "mean_foods")),
        "mean_foods_after": m(("eval_after", "mean_foods")),
        "mean_foods_random": m(("eval_random", "mean_foods")),
    }
    result = {
        "network": {"neurons": int(W.shape[0]), "edges": int(W.nnz), "source": c.source,
                    "note": "Embodied: real compound eye -> real L1/L2 -> frozen connectome -> "
                            "graded real optic-lobe readout -> action. Only the linear readout learns."},
        "config": {**cfg, "episodes": a.episodes, "seeds": a.seeds, "eval_episodes": a.eval_episodes},
        "aggregate": agg, "per_seed": per,
    }
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("\nAGGREGATE:\n" + json.dumps(agg, indent=2)); print("wrote", a.out)

if __name__ == "__main__":
    main()
