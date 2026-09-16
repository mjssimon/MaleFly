from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy import sparse
from .snn import EventSparseLIF, LIFParams
from .eye import CompoundEye
from .render import render_pacman
from .learning import TrainStats
from .tuning import homeostatic_scale, balance_scale

class EmbodiedFlyController:
    """Fully embodied controller: real compound eye in, real descending neurons out.

    The recurrent MaleCNS connectome is frozen. Input is injected retinotopically into the real
    L1/L2 lamina neurons via a CompoundEye; the readout reads the real descending (command)
    neurons and a linear TD layer maps their activity to game actions. No random input/output
    projection — the only thing that learns is the linear DN->action readout.
    """
    def __init__(self, W: sparse.spmatrix, body_ids: np.ndarray, io_map_path: str | Path,
                 n_actions: int = 4, *, seed: int = 0, sim_steps: int = 20, dt_ms: float = 2.0,
                 w_syn_mv: float = 0.10, eye_gain: float = 40.0, eye: str = "R", cell_px: int = 7,
                 readout: str = "visual", readout_subsample: int = 8000,
                 homeostatic: bool = False, background: float = 0.0,
                 balance_exc: float = 0.0, balance_inh: float = 0.0):
        self.rng = np.random.default_rng(seed)
        self.n = W.shape[0]; self.n_actions = n_actions; self.sim_steps = sim_steps
        self.cell_px = cell_px; self.bg = np.float32(background)
        # Criticality tuning of the frozen connectome:
        #   balance_exc>0 -> E/I balancing: normalize each neuron's excitatory input to balance_exc
        #     and its inhibitory input to balance_inh (w_syn forced to 1.0). Balanced inhibition keeps
        #     the network critical while excitation still reaches deep neurons.
        #   homeostatic  -> excitatory-only normalization (in-sum=1); w_syn_mv (E) sets excitability.
        if balance_exc > 0:
            W = balance_scale(W, exc_in=balance_exc, inh_in=balance_inh)
            w_syn_mv = 1.0
        elif homeostatic:
            W = homeostatic_scale(W, target=1.0)
        p = LIFParams(dt_ms=dt_ms, delay_ms=2.0, w_syn_mv=w_syn_mv)
        self.brain = EventSparseLIF(W, p)
        self.eye = CompoundEye(io_map_path, body_ids, eye=eye, gain=eye_gain)

        z = np.load(io_map_path)
        # Which real neuron population the linear readout listens to.
        #   'visual'     -> optic-lobe neurons (graded membrane state; where the scene lives)
        #   'descending' -> real descending command neurons (needs homeostatic tuning to be alive)
        #   'both'       -> visual + descending
        keys = {"visual": ["vis_bodyid"], "descending": ["dn_bodyid"],
                "both": ["vis_bodyid", "dn_bodyid"]}[readout]
        idx = np.concatenate([np.searchsorted(body_ids, z[k]) for k in keys])
        idx = np.clip(idx, 0, len(body_ids) - 1)
        allb = np.concatenate([z[k] for k in keys])
        idx = np.unique(idx[body_ids[idx] == allb])
        if readout_subsample and len(idx) > readout_subsample:
            idx = np.sort(self.rng.choice(idx, size=readout_subsample, replace=False))
        self.readout_idx = idx
        self.readout = readout
        n_ro = len(self.readout_idx)
        self.theta = np.zeros((n_ro + 1, n_actions), dtype=np.float32)
        self.last_features = np.zeros(n_ro + 1, dtype=np.float32)

    def reset_state(self): self.brain.reset()

    def features(self, image: np.ndarray) -> np.ndarray:
        ext = self.eye.drive(image) + self.bg
        counts = np.zeros(len(self.readout_idx), dtype=np.float32)
        for _ in range(self.sim_steps):
            sp = self.brain.step(ext)
            counts += sp[self.readout_idx]
        # Combine spike-rate and graded membrane state. In the tuned/lively regime the scene
        # signal is carried by spike patterns; in the quiet regime by graded membrane depolarization.
        rate = counts / max(1, self.sim_steps)
        v = (self.brain.v[self.readout_idx] - self.brain.p.v_rest) / (self.brain.p.v_threshold - self.brain.p.v_rest)
        feat = 0.5 * rate + 0.5 * np.clip(v, -1, 2)
        feat = np.concatenate([feat.astype(np.float32), np.array([1.0], dtype=np.float32)])
        norm = np.linalg.norm(feat[:-1])
        if norm > 1e-6: feat[:-1] /= norm
        self.last_features = feat
        return feat

    def q(self, env):
        f = self.features(render_pacman(env, self.cell_px)); return f @ self.theta, f

    def act(self, env, epsilon: float):
        q, f = self.q(env)
        if self.rng.random() < epsilon: return int(self.rng.integers(self.n_actions)), q, f
        return int(np.argmax(q)), q, f

    def train(self, env, episodes: int = 400, alpha: float = 0.08, gamma: float = 0.96,
              eps0: float = 0.55, eps1: float = 0.05):
        returns = []; foods = []; losses = []
        for ep in range(episodes):
            env.reset(); self.reset_state(); total = 0.; ep_loss = []
            eps = eps1 + (eps0 - eps1) * np.exp(-4.0 * ep / max(1, episodes - 1))
            done = False; last_info = {"foods": 0}
            while not done:
                a, q, f = self.act(env, eps)
                st = env.step(a); total += st.reward; last_info = st.info
                if st.done:
                    target = st.reward
                else:
                    q2, _ = self.q(env); target = st.reward + gamma * float(np.max(q2))
                td = target - float(q[a])
                self.theta[:, a] += np.float32(alpha * td) * f
                ep_loss.append(td * td); done = st.done
            returns.append(total); foods.append(last_info.get("foods", 0))
            losses.append(float(np.mean(ep_loss) if ep_loss else 0))
        return TrainStats(returns, foods, losses)

    def evaluate(self, env, episodes: int = 50):
        rs = []; fs = []
        for _ in range(episodes):
            env.reset(); self.reset_state(); done = False; total = 0.; info = {"foods": 0}
            while not done:
                q, _ = self.q(env); a = int(np.argmax(q)); st = env.step(a)
                done = st.done; total += st.reward; info = st.info
            rs.append(total); fs.append(info.get("foods", 0))
        return {"mean_return": float(np.mean(rs)), "std_return": float(np.std(rs)),
                "mean_foods": float(np.mean(fs)), "returns": rs, "foods": fs}
