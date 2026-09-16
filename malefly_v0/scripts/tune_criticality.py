#!/usr/bin/env python3
"""Find a critical operating point for the frozen connectome so retinal input propagates deep.

Homeostatically normalizes per-neuron excitatory input, then sweeps a global weight gain and a
background drive. For each setting it reports, under real compound-eye drive: steady population
firing fraction, branching ratio (sigma~1 = critical), how many DEEP descending neurons activate
and whether they are scene-sensitive, and the same for the optic-lobe visual population.
"""
import sys, itertools, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.snn import EventSparseLIF, LIFParams
from malefly.eye import CompoundEye
from malefly.pacman import MicroPacman
from malefly.render import render_pacman
from malefly.tuning import homeostatic_scale, gain_scale, branching_ratio

ROOT = Path(__file__).resolve().parents[1]

def idx_of(body_ids, bids):
    p = np.searchsorted(body_ids, bids); p = np.clip(p, 0, len(body_ids) - 1)
    return p[body_ids[p] == bids]

def _sep(vectors):
    """Mean pairwise cosine distance among per-scene feature vectors (0=identical, 1=orthogonal).
    A high value means the deep population encodes *which* scene it is -> learnable."""
    import itertools as it
    V = np.array(vectors, dtype=np.float64)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    ds = [1 - float(V[i] @ V[j]) for i, j in it.combinations(range(len(V)), 2)]
    return float(np.mean(ds)) if ds else 0.0

def measure(Wt, body_ids, dn_idx, vis_idx, eye, imgs, w_syn, bg, steps=25):
    def run(img):
        brain = EventSparseLIF(Wt, LIFParams(dt_ms=2.0, delay_ms=2.0, w_syn_mv=w_syn))
        ext = eye.drive(img) + np.float32(bg)
        brain.reset()
        fr = []; dn = np.zeros(len(dn_idx)); vs = np.zeros(len(vis_idx))
        for _ in range(steps):
            sp = brain.step(ext); fr.append(float(sp.mean()))
            dn += sp[dn_idx]; vs += sp[vis_idx]
        return np.array(fr), dn, vs
    runs = [run(im) for im in imgs]
    fr0, dn0, vs0 = runs[0]
    return {
        "fire": float(np.mean(fr0[-8:])),
        "sigma": branching_ratio(fr0),
        "dn_active": int((dn0 > 0).sum()),
        "dn_sep": _sep([r[1] for r in runs]),
        "vis_sep": _sep([r[2] for r in runs]),
    }

def main():
    c = load_npz(ROOT / "data" / "malecns_v1_graph.npz"); W = c.W; body_ids = c.body_ids
    z = np.load(ROOT / "data" / "io_map.npz")
    dn_idx = idx_of(body_ids, z["dn_bodyid"])
    vis_idx = idx_of(body_ids, z["vis_bodyid"])
    eye = CompoundEye(ROOT / "data" / "io_map.npz", body_ids, eye="R", gain=40.0)

    env = MicroPacman(seed=2, ghost=True, max_steps=70); env.reset()
    imgs = []
    for _ in range(5):
        env.pac = env._sample_free([env.food, env.ghost]); imgs.append(render_pacman(env, 7))

    # Normalize each neuron's excitatory input to 1.0, then set excitability via w_syn = E:
    # a neuron reaches threshold (7 mV gap) when a fraction ~ 7/E of its excitatory inputs fire.
    # Sweeping E is the real criticality knob (higher E = fewer active inputs needed = livelier).
    print("homeostatic normalization (excitatory in-sum = 1.0) ...", flush=True)
    Wn = homeostatic_scale(W, target=1.0)

    print(f"{'E':>6} {'bg':>4} | {'fire':>7} {'sigma':>6} | {'DNact':>6} {'DNsep':>7} {'VISsep':>7}")
    rows = []
    for E, bg in itertools.product((60.0, 110.0, 160.0, 220.0, 300.0, 450.0, 600.0), (0.0, 0.6)):
        m = measure(Wn, body_ids, dn_idx, vis_idx, eye, imgs, E, bg)
        m.update(E=E, bg=bg); rows.append(m)
        good = m["fire"] > 0.002 and m["fire"] < 0.15 and m["dn_active"] > 20 and m["dn_sep"] > 0.05
        print(f"{E:>6} {bg:>4} | {m['fire']:>7.4f} {m['sigma']:>6.2f} | "
              f"{m['dn_active']:>6d} {m['dn_sep']:>7.3f} {m['vis_sep']:>7.3f}{'  <-' if good else ''}", flush=True)
    out = ROOT / "results" / "criticality_sweep.json"
    out.write_text(json.dumps({"dn_total": int(len(dn_idx)), "rows": rows}, indent=2))
    print("wrote", out)

if __name__ == "__main__":
    main()
