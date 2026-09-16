#!/usr/bin/env python3
"""E/I balancing: for each excitability level, raise per-neuron inhibition until the network sits
in a stable balanced regime, then check whether the deep (descending) pathway stays open AND
scene-separable — the combination a single global gain could not achieve.

Bisects the inhibitory in-target so steady population firing hits a target band; reports branching
ratio, descending-neuron activation, and per-scene separation at the balanced point.
"""
import sys, json, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.snn import EventSparseLIF, LIFParams
from malefly.eye import CompoundEye
from malefly.pacman import MicroPacman
from malefly.render import render_pacman
from malefly.tuning import balance_scale, branching_ratio

ROOT = Path(__file__).resolve().parents[1]

def idx_of(body_ids, bids):
    p = np.searchsorted(body_ids, bids); p = np.clip(p, 0, len(body_ids) - 1)
    return p[body_ids[p] == bids]

def _sep(vectors):
    V = np.array(vectors, dtype=np.float64)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    ds = [1 - float(V[i] @ V[j]) for i, j in itertools.combinations(range(len(V)), 2)]
    return float(np.mean(ds)) if ds else 0.0

def evaluate(W, dn_idx, vis_idx, eye, imgs, bg, steps=30):
    def run(img):
        brain = EventSparseLIF(W, LIFParams(dt_ms=2.0, delay_ms=2.0, w_syn_mv=1.0))
        ext = eye.drive(img) + np.float32(bg); brain.reset()
        fr = []; dn = np.zeros(len(dn_idx)); vs = np.zeros(len(vis_idx))
        for _ in range(steps):
            sp = brain.step(ext); fr.append(float(sp.mean()))
            dn += sp[dn_idx]; vs += sp[vis_idx]
        return np.array(fr), dn, vs
    runs = [run(im) for im in imgs]
    fr0 = runs[0][0]
    return {"fire": float(np.mean(fr0[-8:])), "sigma": branching_ratio(fr0),
            "dn_active": int((runs[0][1] > 0).sum()),
            "dn_sep": _sep([r[1] for r in runs]), "vis_sep": _sep([r[2] for r in runs])}

def main():
    c = load_npz(ROOT / "data" / "malecns_v1_graph.npz"); W = c.W; body_ids = c.body_ids
    z = np.load(ROOT / "data" / "io_map.npz")
    dn_idx = idx_of(body_ids, z["dn_bodyid"]); vis_idx = idx_of(body_ids, z["vis_bodyid"])
    eye = CompoundEye(ROOT / "data" / "io_map.npz", body_ids, eye="R", gain=40.0)
    env = MicroPacman(seed=2, ghost=True, max_steps=70); env.reset()
    imgs = []
    for _ in range(5):
        env.pac = env._sample_free([env.food, env.ghost]); imgs.append(render_pacman(env, 7))

    bg = 0.6
    target_fire = 0.010   # balanced moderate activity band
    rows = []
    print(f"{'E':>5} {'I*':>7} {'fire':>7} {'sigma':>6} {'DNact':>6} {'DNsep':>7} {'VISsep':>7}")
    for E in (250.0, 400.0, 600.0):
        # Bisive on inhibitory in-target I so steady firing ~ target_fire. Firing decreases with I.
        lo, hi = 0.0, 4.0 * E
        # ensure hi actually suppresses; expand if needed
        for _ in range(3):
            m_hi = evaluate(balance_scale(W, exc_in=E, inh_in=hi), dn_idx, vis_idx, eye, imgs, bg)
            if m_hi["fire"] < target_fire: break
            hi *= 1.5
        best = None
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            m = evaluate(balance_scale(W, exc_in=E, inh_in=mid), dn_idx, vis_idx, eye, imgs, bg)
            if m["fire"] > target_fire:
                lo = mid
            else:
                hi = mid
            best = (mid, m)
        I_star, m = best
        m.update(E=E, I=I_star); rows.append(m)
        print(f"{E:>5.0f} {I_star:>7.1f} {m['fire']:>7.4f} {m['sigma']:>6.2f} "
              f"{m['dn_active']:>6d} {m['dn_sep']:>7.3f} {m['vis_sep']:>7.3f}", flush=True)

    out = ROOT / "results" / "ei_balance.json"
    out.write_text(json.dumps({"dn_total": int(len(dn_idx)), "target_fire": target_fire,
                               "background": bg, "rows": rows}, indent=2))
    print("wrote", out)
    # recommend the balanced point that keeps the pathway open with the most scene info
    ok = [r for r in rows if r["dn_active"] > 50]
    rec = max(ok or rows, key=lambda r: r["dn_sep"])
    print(f"\nRECOMMEND: E={rec['E']:.0f} inh_in={rec['I']:.1f} "
          f"(DNact={rec['dn_active']}, DNsep={rec['dn_sep']:.3f}, sigma={rec['sigma']:.2f})")

if __name__ == "__main__":
    main()
