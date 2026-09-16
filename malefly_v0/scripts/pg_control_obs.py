#!/usr/bin/env python3
"""Control: the SAME policy-gradient learner trained directly on the true 12-channel observation
(no connectome). This validates that the RL core works and can beat random, so that a failure to
learn from the connectome reservoir reflects the representation, not the optimizer."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.pacman import MicroPacman
from malefly.plastic import _relu, _Adam

def main(blocks=8, per=100, H=64, lr=5e-3, gamma=0.97, ent=0.02, seed=0):
    rng = np.random.default_rng(seed)
    d, nA = 12, 4
    W1 = (rng.standard_normal((H, d)) / np.sqrt(d)).astype(np.float32); b1 = np.zeros(H, np.float32)
    Wp = np.zeros((nA, H), np.float32); bp = np.zeros(nA, np.float32)
    Wv = np.zeros((1, H), np.float32); bv = np.zeros(1, np.float32)
    W = dict(W1=W1, b1=b1, Wp=Wp, bp=bp, Wv=Wv, bv=bv)
    opt = {k: _Adam(v.shape, lr) for k, v in W.items()}

    def fwd(x):
        h = _relu(W["W1"] @ x + W["b1"]); lg = W["Wp"] @ h + W["bp"]
        v = float((W["Wv"] @ h + W["bv"])[0]); lg -= lg.max(); p = np.exp(lg); p /= p.sum()
        return h, p, v

    def rnd(ep):
        r = np.random.default_rng(7); t = []
        for _ in range(ep):
            e = MicroPacman(seed=100, ghost=True, max_steps=70); e.reset(); dn = False; s = 0.
            while not dn:
                st = e.step(int(r.integers(4))); dn = st.done; s += st.reward
            t.append(s)
        return float(np.mean(t))

    env = MicroPacman(seed=0, ghost=True, max_steps=70)
    rand_ret = rnd(60); print(f"random policy return: {rand_ret:.3f}")
    all_returns = []
    for blk in range(blocks):
        rets = []; foods = []
        for _ in range(per):
            obs = env.reset(); traj = []; done = False; tot = 0.; info = {"foods": 0}
            while not done:
                h, p, v = fwd(obs); a = int(rng.choice(nA, p=p)); st = env.step(a)
                traj.append((obs, h, a, p, v, st.reward)); obs = st.obs; done = st.done
                tot += st.reward; info = st.info
            R = 0.; G = []
            for t in reversed(traj):
                R = t[5] + gamma * R; G.append(R)
            G = np.array(G[::-1], np.float32)
            g = {k: np.zeros_like(v) for k, v in W.items()}
            for (x, h, a, p, v, _), Gt in zip(traj, G):
                adv = Gt - v
                dl = p.copy(); dl[a] -= 1.0; dl *= adv
                lp = np.log(p + 1e-8); dl += ent * (p * ((lp + 1) - np.sum(p * (lp + 1))))
                g["Wp"] += np.outer(dl, h); g["bp"] += dl
                dv = (v - Gt); g["Wv"] += (dv * h)[None, :]; g["bv"] += dv
                dh = (W["Wp"].T @ dl + W["Wv"].T[:, 0] * dv) * (h > 0)
                g["W1"] += np.outer(dh, x); g["b1"] += dh
            n = len(traj)
            for k in W:
                W[k] = opt[k].step(W[k], g[k] / n)
            rets.append(tot); foods.append(info["foods"]); all_returns.append(tot)
        print(f"block {blk} (ep {blk*per}-{(blk+1)*per}): return {np.mean(rets):.3f}  foods {np.mean(foods):.3f}")
    out = Path(__file__).resolve().parents[1] / "results" / "pg_control.json"
    out.write_text(json.dumps({"random_return": rand_ret, "returns": all_returns}, indent=2))
    print("wrote", out)

if __name__ == "__main__":
    main()
