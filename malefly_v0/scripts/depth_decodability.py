#!/usr/bin/env python3
"""Where does task-usable information live in the connectome, and where does LINEAR readout fail?

Assigns every neuron a synaptic depth from the retinal input (BFS on the real connectome), drives
the tuned network with many game frames, and at each depth fits a linear (ridge) and a nonlinear
(MLP) decoder from that layer's activity to the task variables (the 12-channel observation, and the
food-direction sub-channels). Equal readout width per depth for a fair comparison.
"""
import sys, json, time
from pathlib import Path
import numpy as np
from scipy import sparse
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.snn import EventSparseLIF, LIFParams
from malefly.eye import CompoundEye
from malefly.pacman import MicroPacman
from malefly.render import render_pacman
from malefly.tuning import balance_scale

from sklearn.linear_model import Ridge
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]

def idx_of(body_ids, bids):
    p = np.searchsorted(body_ids, bids); p = np.clip(p, 0, len(body_ids) - 1)
    return p[body_ids[p] == bids]

def synaptic_depth(W, seed_idx, max_depth=40):
    A = W.copy(); A.data = np.ones_like(A.data, dtype=np.float32); A = A.tocsr()
    n = W.shape[0]; depth = np.full(n, -1, np.int32)
    frontier = np.zeros(n, np.float32); frontier[seed_idx] = 1; depth[seed_idx] = 0
    d = 0
    while frontier.any() and d < max_depth:
        d += 1
        new = ((A @ frontier) > 0) & (depth < 0)
        depth[new] = d; frontier = new.astype(np.float32)
    return depth

def collect(W, eye, n_frames, sim_steps, bg, seed=0):
    """Return network features X (n_frames x n), the stimulus the eye saw (ommatidial luminance),
    the raw retinal drive (L1/L2 ON/OFF, the information ceiling), and the relational obs."""
    brain = EventSparseLIF(W, LIFParams(dt_ms=2.0, delay_ms=2.0, w_syn_mv=1.0))
    env = MicroPacman(seed=seed, ghost=True, max_steps=70); env.reset()
    n = W.shape[0]; nc = eye.n_columns
    X = np.zeros((n_frames, n), dtype=np.float32)
    Ylum = np.zeros((n_frames, nc), dtype=np.float32)   # what the eye saw (stimulus)
    Xeye = np.zeros((n_frames, 2 * nc), dtype=np.float32)  # raw L1/L2 ON+OFF drive
    Yobs = np.zeros((n_frames, 12), dtype=np.float32)
    vlo = brain.p.v_rest; vhi = brain.p.v_threshold
    for i in range(n_frames):
        env.pac = env._sample_free([env.food, env.ghost])
        env.food = env._sample_free([env.pac, env.ghost])
        env.ghost = env._sample_free([env.pac, env.food])
        Yobs[i] = env.observe()
        img = render_pacman(env, eye_cell)
        Ylum[i] = eye.sample(img)
        drive = eye.drive(img)
        Xeye[i] = np.concatenate([drive[eye.l1_idx], drive[eye.l2_idx]])
        ext = drive + np.float32(bg)
        brain.reset()
        counts = np.zeros(n, dtype=np.float32)
        for _ in range(sim_steps):
            counts += brain.step(ext)
        rate = counts / sim_steps
        vmem = np.clip((brain.v - vlo) / (vhi - vlo), -1, 2)
        X[i] = 0.5 * rate + 0.5 * vmem
    return X, Ylum, Xeye, Yobs

def _r2(Xd, Y, seed=0):
    """Test R^2 for a linear (ridge) and a stable nonlinear (PCA -> RBF random features -> ridge)
    decoder. The nonlinear stage lifts into an approximate RBF kernel space, so it can capture
    relational structure a linear map cannot, without the instability of an MLP on collinear inputs."""
    Xtr, Xte, Ytr, Yte = train_test_split(Xd, Y, test_size=0.3, random_state=seed)
    lin = make_pipeline(StandardScaler(with_mean=False), Ridge(alpha=10.0))
    lin.fit(Xtr, Ytr); Pl = lin.predict(Xte)
    ncomp = min(200, Xtr.shape[1], Xtr.shape[0] - 1)
    nl = make_pipeline(StandardScaler(), PCA(n_components=ncomp, random_state=seed),
                       RBFSampler(gamma=0.05, n_components=1500, random_state=seed),
                       Ridge(alpha=10.0))
    nl.fit(Xtr, Ytr); Pn = nl.predict(Xte)
    return float(r2_score(Yte, Pl)), float(r2_score(Yte, Pn))

def decode(Xd, Ylum, Yobs, seed=0):
    """Decodability at one layer: reconstruct the stimulus (ommatidial luminance) linearly and
    nonlinearly, and (secondary) the relational task observation."""
    lin_img, nl_img = _r2(Xd, Ylum, seed)
    lin_obs, nl_obs = _r2(Xd, Yobs, seed)
    return {"lin_img": lin_img, "nl_img": nl_img, "lin_obs": lin_obs, "nl_obs": nl_obs}

def main():
    global eye_cell
    eye_cell = 7
    c = load_npz(ROOT / "data" / "malecns_v1_graph.npz"); body_ids = c.body_ids
    eye = CompoundEye(ROOT / "data" / "io_map.npz", body_ids, eye="R", gain=40.0)
    print("balancing network (E=600, inh=8084) ...", flush=True)
    W = balance_scale(c.W, exc_in=600.0, inh_in=8084.0)

    seed_idx = np.concatenate([eye.l1_idx, eye.l2_idx])
    depth = synaptic_depth(c.W, seed_idx)  # depth on the real connectivity

    n_frames = 800; sim_steps = 20; bg = 0.6
    print(f"collecting {n_frames} frames ...", flush=True)
    t = time.perf_counter(); X, Ylum, Xeye, Yobs = collect(W, eye, n_frames, sim_steps, bg)
    print(f"  collected in {time.perf_counter()-t:.0f}s", flush=True)

    K = 1200; rng = np.random.default_rng(0)
    rows = []
    print(f"\n{'layer':>10} {'n':>7} {'lin_img':>8} {'nl_img':>8} {'lin_obs':>8} {'nl_obs':>8}")
    # ceiling: what is present in the raw retinal drive itself
    li, ni = _r2(Xeye, Ylum); lo, no = _r2(Xeye, Yobs)
    print(f"{'eye(L1/L2)':>10} {Xeye.shape[1]:>7} {li:>8.3f} {ni:>8.3f} {lo:>8.3f} {no:>8.3f}", flush=True)
    rows.append({"layer": "eye", "depth": -1, "n_neurons": int(Xeye.shape[1]),
                 "lin_img": li, "nl_img": ni, "lin_obs": lo, "nl_obs": no})
    for d in [0, 1, 2, 3, 4, 5]:
        idx = np.where(depth == d)[0]
        if len(idx) < 50:
            continue
        take = idx if len(idx) <= K else np.sort(rng.choice(idx, K, replace=False))
        r = decode(X[:, take], Ylum, Yobs)
        r.update(layer=f"depth{d}", depth=d, n_neurons=int(len(idx)), n_used=int(len(take)))
        rows.append(r)
        print(f"{('depth'+str(d)):>10} {len(idx):>7} {r['lin_img']:>8.3f} {r['nl_img']:>8.3f} "
              f"{r['lin_obs']:>8.3f} {r['nl_obs']:>8.3f}", flush=True)

    out = ROOT / "results" / "depth_decodability.json"
    out.write_text(json.dumps({"K": K, "n_frames": n_frames, "sim_steps": sim_steps,
                               "network": "balanced E=600 inh=8084 bg=0.6", "rows": rows}, indent=2))
    print("wrote", out)

if __name__ == "__main__":
    main()
