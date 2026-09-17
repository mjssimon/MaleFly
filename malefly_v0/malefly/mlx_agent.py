from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy import sparse
from .eye import CompoundEye
from .render import render_pacman
from .tuning import balance_scale
from .mlx_engine import MLXPlasticSNN, MLXLIFParams
from .learning import TrainStats

try:
    import mlx.core as mx
except Exception:  # pragma: no cover
    mx = None

class MLXFlyController:
    """Embodied fly whose RECURRENT CONNECTOME learns to play, via reward-modulated plasticity.

    Compound eye -> real L1/L2 lamina neurons -> balanced connectome (on the Metal GPU) -> four
    action pools drawn from the real descending (command) neurons. An action is sampled from the
    pools' activity (softmax); the *only* thing that learns is the connectome's synaptic magnitudes,
    through a dopamine-gated three-factor rule: after each move the reward-prediction-error gates
    potentiation of the synapses that were causally active. No trained readout — the policy lives in
    the weights of the fly's own brain.
    """
    def __init__(self, W: sparse.spmatrix, body_ids: np.ndarray, io_map_path: str | Path,
                 n_actions: int = 4, *, seed: int = 0, sim_steps: int = 8, eye_gain: float = 40.0,
                 background: float = 0.6, balance_exc: float = 600.0, balance_inh: float = 8084.0,
                 lr: float = 1.0, noise: float = 2.0, elig_decay: float = 0.85, temp: float = 1.0,
                 wmax_mult: float = 6.0, pool_gain: float = 1.0, deep_gain: float = 0.2,
                 weight_decay: float = 0.0):
        if mx is None:
            raise RuntimeError("MLX required (Apple Silicon).")
        self.rng = np.random.default_rng(seed)
        mx.random.seed(seed)
        Wb = balance_scale(W, exc_in=balance_exc, inh_in=balance_inh)
        self.brain = MLXPlasticSNN(Wb, MLXLIFParams(dt_ms=2.0, w_syn_mv=1.0), plastic=(lr > 0),
                                   lr=lr, elig_decay=elig_decay, wmax_mult=wmax_mult)
        self.brain.noise = noise
        self.brain.weight_decay = weight_decay
        self.eye = CompoundEye(io_map_path, body_ids, eye="R", gain=eye_gain)
        self.n = W.shape[0]; self.sim_steps = sim_steps; self.bg = background
        self.n_actions = n_actions; self.temp = temp; self.cell_px = 7
        self.pool_gain = pool_gain; self.deep_gain = deep_gain
        self._last_a = 0; self._last_p = np.ones(n_actions) / n_actions

        z = np.load(io_map_path)
        pos = np.searchsorted(body_ids, z["dn_bodyid"]); pos = np.clip(pos, 0, self.n - 1)
        dn = pos[body_ids[pos] == z["dn_bodyid"]]
        self.rng.shuffle(dn)
        self.pools = [mx.array(np.sort(p).astype(np.int32)) for p in np.array_split(dn, n_actions)]
        self.baseline = 0.0; self.rstd = 0.1

    def reset_state(self):
        self.brain.reset()

    def _drive(self, env):
        ext = self.eye.drive(render_pacman(env, self.cell_px)) + self.bg
        return mx.array(ext.astype(np.float32))

    def act(self, env, greedy=False):
        ext = self._drive(env)
        self.brain.elig = mx.zeros((self.brain.n_edges,), dtype=mx.float32)  # per-decision credit
        scores = [mx.zeros((), dtype=mx.float32) for _ in range(self.n_actions)]
        for _ in range(self.sim_steps):
            sp = self.brain.step(ext)
            for i, pool in enumerate(self.pools):
                scores[i] = scores[i] + mx.take(sp, pool).sum()
        self.brain.eval(*scores)
        s = np.array([float(x) / len(self.pools[i]) for i, x in enumerate(scores)], dtype=np.float64)
        z = (s - s.max()) / max(1e-6, self.temp * (s.std() + 1e-6))
        p = np.exp(z); p /= p.sum()
        a = int(np.argmax(s)) if greedy else int(self.rng.choice(self.n_actions, p=p))
        self._last_a = a; self._last_p = p
        return a, s

    def learn(self, reward):
        adv = reward - self.baseline
        signal = float(np.clip(adv / (self.rstd + 1e-6), -3.0, 3.0))
        # Per-action policy-gradient credit: reward the CHOSEN action's descending pathway
        # (∝ 1-π(a)) and depress the alternatives (∝ -π(k)); plus a small global deep term.
        a, p = self._last_a, self._last_p
        credit = mx.full((self.n,), signal * self.deep_gain, dtype=mx.float32)
        for k, pool in enumerate(self.pools):
            onehot = 1.0 if k == a else 0.0
            m_k = float(signal * (onehot - p[k]) * self.pool_gain)
            credit = credit.at[pool].add(m_k)
        self.brain.apply_reward_vec(credit)
        self.brain.eval()
        self.baseline = 0.9 * self.baseline + 0.1 * reward
        self.rstd = 0.99 * self.rstd + 0.01 * abs(adv)

    def _phi(self, env):
        # potential = negative normalized Manhattan distance to food (for reward shaping)
        return -float(np.abs(env.pac - env.food).sum()) / max(1, env.size)

    def train(self, env, episodes: int = 200, shaping: float = 0.0):
        returns = []; foods = []
        for ep in range(episodes):
            env.reset(); self.reset_state(); total = 0.0; info = {"foods": 0}; done = False
            while not done:
                a, _ = self.act(env)
                phi0 = self._phi(env)
                st = env.step(a)
                # potential-based shaping guides learning toward food without changing the optimum;
                # only the LEARNING signal is shaped — reported return is the true env reward.
                shaped = st.reward + shaping * (self._phi(env) - phi0) if not st.done else st.reward
                self.learn(shaped)
                total += st.reward; info = st.info; done = st.done
            returns.append(total); foods.append(info.get("foods", 0))
        return TrainStats(returns, foods, [0.0] * len(returns))

    def evaluate(self, env, episodes: int = 40):
        rs = []; fs = []
        for _ in range(episodes):
            env.reset(); self.reset_state(); done = False; total = 0.0; info = {"foods": 0}
            while not done:
                a, _ = self.act(env, greedy=True); st = env.step(a)
                done = st.done; total += st.reward; info = st.info
            rs.append(total); fs.append(info.get("foods", 0))
        return {"mean_return": float(np.mean(rs)), "std_return": float(np.std(rs)),
                "mean_foods": float(np.mean(fs)), "returns": rs, "foods": fs}
