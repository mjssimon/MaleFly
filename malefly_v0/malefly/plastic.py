from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy import sparse
from .embodied import EmbodiedFlyController
from .render import render_pacman
from .learning import TrainStats

def _relu(x): return np.maximum(0.0, x)

class _Adam:
    def __init__(self, shape, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps
        self.m = np.zeros(shape, np.float32); self.v = np.zeros(shape, np.float32); self.t = 0
    def step(self, w, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * (g * g)
        mh = self.m / (1 - self.b1 ** self.t); vh = self.v / (1 - self.b2 ** self.t)
        w -= self.lr * mh / (np.sqrt(vh) + self.eps)
        return w

class PlasticFlyController:
    """Frozen connectome reservoir + a PLASTIC nonlinear feature layer trained by reward.

    The male connectome (frozen, balanced) turns the compound-eye image into a high-dimensional
    reservoir representation. On top of it sits a trainable hidden layer (plastic synapses) and an
    actor-critic head, trained by policy gradient. This is the test of whether *learning* can build
    the relational task features (e.g. food bearing) that the frozen graph never computes — the
    depth study showed they are absent from the reservoir even to a nonlinear decoder.

    Set hidden=0 for a linear policy head (ablation: reward-trained but no feature building).
    """
    def __init__(self, W: sparse.spmatrix, body_ids: np.ndarray, io_map_path: str | Path,
                 n_actions: int = 4, *, seed: int = 0, hidden: int = 128, lr: float = 3e-3,
                 gamma: float = 0.97, entropy: float = 0.01, reservoir: dict | None = None,
                 readout_override: np.ndarray | None = None):
        self.rng = np.random.default_rng(seed)
        self.gamma = gamma; self.entropy = entropy; self.n_actions = n_actions
        res_kw = dict(readout="visual", readout_subsample=2500, sim_steps=15,
                      balance_exc=600.0, balance_inh=8084.0, background=0.6, eye_gain=40.0)
        if reservoir:
            res_kw.update(reservoir)
        self.res = EmbodiedFlyController(W, body_ids, io_map_path, seed=seed, **res_kw)
        if readout_override is not None:
            # Read a chosen neuron population (e.g. the shallow retinotopic layer where the image is
            # best preserved), so the plastic head has the raw visual scene to build features from.
            self.res.readout_idx = np.asarray(readout_override, dtype=np.int64)
        self.cell_px = self.res.cell_px
        d = len(self.res.readout_idx); self.hidden = hidden
        if hidden > 0:
            self.W1 = (self.rng.standard_normal((hidden, d)) / np.sqrt(d)).astype(np.float32)
            self.b1 = np.zeros(hidden, np.float32)
            self.Wp = np.zeros((n_actions, hidden), np.float32); self.bp = np.zeros(n_actions, np.float32)
            self.Wv = np.zeros((1, hidden), np.float32); self.bv = np.zeros(1, np.float32)
            self.opt = {k: _Adam(getattr(self, k).shape, lr) for k in ("W1", "b1", "Wp", "bp", "Wv", "bv")}
        else:
            self.Wp = np.zeros((n_actions, d), np.float32); self.bp = np.zeros(n_actions, np.float32)
            self.Wv = np.zeros((1, d), np.float32); self.bv = np.zeros(1, np.float32)
            self.opt = {k: _Adam(getattr(self, k).shape, lr) for k in ("Wp", "bp", "Wv", "bv")}

    def reset_state(self): self.res.reset_state()

    def _x(self, env): return self.res.features(render_pacman(env, self.cell_px))[:-1]

    def _forward(self, x):
        if self.hidden > 0:
            h = _relu(self.W1 @ x + self.b1)
        else:
            h = x
        logits = self.Wp @ h + self.bp
        v = float((self.Wv @ h + self.bv)[0])
        logits -= logits.max()
        p = np.exp(logits); p /= p.sum()
        return h, p, v

    def act(self, env, greedy=False):
        x = self._x(env); h, p, v = self._forward(x)
        a = int(np.argmax(p)) if greedy else int(self.rng.choice(self.n_actions, p=p))
        return a, x, h, p, v

    def _update(self, traj):
        # traj entries: (x, h, a, p, v, reward). Monte-Carlo returns and advantages.
        R = 0.0; returns = []
        for t in reversed(traj):
            R = t[5] + self.gamma * R; returns.append(R)
        returns = np.array(returns[::-1], np.float32)
        gW1 = np.zeros_like(self.W1) if self.hidden > 0 else None
        gb1 = np.zeros_like(self.b1) if self.hidden > 0 else None
        gWp = np.zeros_like(self.Wp); gbp = np.zeros_like(self.bp)
        gWv = np.zeros_like(self.Wv); gbv = np.zeros_like(self.bv)
        for (x, h, a, p, v, _r), G in zip(traj, returns):
            adv = G - v
            # Gradient for a DESCENDING optimizer that maximizes  adv * log pi(a).
            #   d(-log pi(a))/dlogits = p - onehot(a);  scale by adv.
            dlogits = p.copy(); dlogits[a] -= 1.0
            dlogits *= adv
            # Maximize entropy (exploration): descend  + entropy * sum(p log p).
            lp = np.log(p + 1e-8)
            g_ent = p * ((lp + 1.0) - np.sum(p * (lp + 1.0)))
            dlogits += self.entropy * g_ent
            gWp += np.outer(dlogits, h); gbp += dlogits
            dv = (v - G)                        # value MSE (descend 0.5*(v-G)^2)
            gWv += (dv * h)[None, :]; gbv += dv
            if self.hidden > 0:
                dh = self.Wp.T @ dlogits + self.Wv.T[:, 0] * dv
                dh *= (h > 0)
                gW1 += np.outer(dh, x); gb1 += dh
        n = max(1, len(traj))
        self.Wp = self.opt["Wp"].step(self.Wp, gWp / n); self.bp = self.opt["bp"].step(self.bp, gbp / n)
        self.Wv = self.opt["Wv"].step(self.Wv, gWv / n); self.bv = self.opt["bv"].step(self.bv, gbv / n)
        if self.hidden > 0:
            self.W1 = self.opt["W1"].step(self.W1, gW1 / n); self.b1 = self.opt["b1"].step(self.b1, gb1 / n)
        return float(returns.sum())

    def train(self, env, episodes: int = 300):
        returns = []; foods = []; losses = []
        for ep in range(episodes):
            env.reset(); self.reset_state(); traj = []; total = 0.0; info = {"foods": 0}
            done = False
            while not done:
                a, x, h, p, v = self.act(env)
                st = env.step(a); traj.append((x, h, a, p, v, st.reward))
                total += st.reward; info = st.info; done = st.done
            self._update(traj)
            returns.append(total); foods.append(info.get("foods", 0)); losses.append(0.0)
        return TrainStats(returns, foods, losses)

    def evaluate(self, env, episodes: int = 40):
        rs = []; fs = []
        for _ in range(episodes):
            env.reset(); self.reset_state(); done = False; total = 0.0; info = {"foods": 0}
            while not done:
                a, *_ = self.act(env, greedy=True); st = env.step(a)
                done = st.done; total += st.reward; info = st.info
            rs.append(total); fs.append(info.get("foods", 0))
        return {"mean_return": float(np.mean(rs)), "std_return": float(np.std(rs)),
                "mean_foods": float(np.mean(fs)), "returns": rs, "foods": fs}
