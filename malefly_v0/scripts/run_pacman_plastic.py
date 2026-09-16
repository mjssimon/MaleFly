#!/usr/bin/env python3
"""Can PLASTICITY build the task features the frozen connectome never computes?

The connectome (frozen, balanced) is the visual front end; a plastic layer on top is trained by
reward (policy gradient). To give feature-building its best chance, the plastic layer reads the
SHALLOW retinotopic population (depth <=1 from the retina), where the depth study showed ~95% of
the visual image is preserved -- so the raw scene is available for a learned nonlinear map to turn
into food/ghost-relative features.

Compares, per seed: feature-building head (hidden>0), linear head (hidden=0, reward-trained but no
feature building), and a random policy.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.pacman import MicroPacman
from malefly.plastic import PlasticFlyController
from malefly.eye import CompoundEye

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "malecns_v1_graph.npz"; IOMAP = ROOT / "data" / "io_map.npz"

def shallow_readout(W, body_ids, eye, max_depth=1, cap=3000, seed=0):
    A = W.copy(); A.data = np.ones_like(A.data, np.float32); A = A.tocsr()
    n = W.shape[0]; depth = np.full(n, -1, np.int32)
    seed_idx = np.concatenate([eye.l1_idx, eye.l2_idx])
    frontier = np.zeros(n, np.float32); frontier[seed_idx] = 1; depth[seed_idx] = 0
    d = 0
    while frontier.any() and d < max_depth:
        d += 1
        new = ((A @ frontier) > 0) & (depth < 0); depth[new] = d
        frontier = new.astype(np.float32)
    idx = np.where((depth >= 0) & (depth <= max_depth))[0]
    rng = np.random.default_rng(seed)
    if len(idx) > cap:
        idx = np.sort(rng.choice(idx, cap, replace=False))
    return idx

def random_eval(seed, episodes):
    rng = np.random.default_rng(seed); rs = []; fs = []
    for _ in range(episodes):
        env = MicroPacman(seed=seed + 100, ghost=True, max_steps=70); env.reset(); done = False
        total = 0.; info = {"foods": 0}
        while not done:
            st = env.step(int(rng.integers(4))); done = st.done; total += st.reward; info = st.info
        rs.append(total); fs.append(info.get("foods", 0))
    return {"mean_return": float(np.mean(rs)), "mean_foods": float(np.mean(fs))}

def run(W, body_ids, ro, seed, episodes, eval_ep, hidden):
    ctrl = PlasticFlyController(W, body_ids, IOMAP, seed=seed, hidden=hidden, lr=5e-3,
                               entropy=0.02, readout_override=ro)
    before = ctrl.evaluate(MicroPacman(seed=seed + 100, ghost=True, max_steps=70), eval_ep)
    t = time.perf_counter(); stats = ctrl.train(MicroPacman(seed=seed, ghost=True, max_steps=70), episodes)
    el = time.perf_counter() - t
    after = ctrl.evaluate(MicroPacman(seed=seed + 100, ghost=True, max_steps=70), eval_ep)
    return {"seed": seed, "hidden": hidden, "train_seconds": el,
            "before": {k: before[k] for k in ("mean_return", "mean_foods")},
            "after": {k: after[k] for k in ("mean_return", "mean_foods")},
            "curve_returns": stats.returns, "curve_foods": stats.foods}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--eval-episodes", type=int, default=40)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 0])
    ap.add_argument("--out", default="results/pacman_plastic.json")
    a = ap.parse_args()

    c = load_npz(GRAPH); W = c.W
    eye = CompoundEye(IOMAP, c.body_ids, eye="R", gain=40.0)
    ro = shallow_readout(W, c.body_ids, eye)
    print(f"REAL connectome {W.shape[0]:,}n/{W.nnz:,}e | shallow retinotopic readout={len(ro)} neurons", flush=True)

    per = []
    for h in a.hidden:
        for s in a.seeds:
            r = run(W, c.body_ids, ro, s, a.episodes, a.eval_episodes, h)
            rnd = random_eval(s, a.eval_episodes); r["random"] = rnd
            tag = f"hidden={h}"
            print(f"[{tag} seed {s}] before={r['before']['mean_return']:.3f} "
                  f"after={r['after']['mean_return']:.3f} random={rnd['mean_return']:.3f} | "
                  f"foods after={r['after']['mean_foods']:.3f} random={rnd['mean_foods']:.3f} | "
                  f"{r['train_seconds']:.0f}s", flush=True)
            per.append(r)

    def agg(hidden):
        rs = [r for r in per if r["hidden"] == hidden]
        return {"mean_after": float(np.mean([r["after"]["mean_return"] for r in rs])),
                "mean_before": float(np.mean([r["before"]["mean_return"] for r in rs])),
                "mean_random": float(np.mean([r["random"]["mean_return"] for r in rs])),
                "foods_after": float(np.mean([r["after"]["mean_foods"] for r in rs])),
                "foods_random": float(np.mean([r["random"]["mean_foods"] for r in rs]))}
    summary = {f"hidden_{h}": agg(h) for h in a.hidden}
    result = {"network": {"neurons": int(W.shape[0]), "edges": int(W.nnz),
                          "readout": "shallow retinotopic (depth<=1)", "readout_n": int(len(ro)),
                          "note": "frozen balanced connectome reservoir + plastic PG-trained head"},
              "config": {"episodes": a.episodes, "seeds": a.seeds, "hidden": a.hidden},
              "summary": summary, "per_run": per}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("\nSUMMARY:\n" + json.dumps(summary, indent=2)); print("wrote", a.out)

if __name__ == "__main__":
    main()
