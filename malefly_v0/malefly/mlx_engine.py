from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse

try:
    import mlx.core as mx
    HAS_MLX = True
except Exception:  # pragma: no cover
    mx = None
    HAS_MLX = False

@dataclass(frozen=True)
class MLXLIFParams:
    v_rest: float = -52.0
    v_reset: float = -52.0
    v_threshold: float = -45.0
    tau_m_ms: float = 20.0
    tau_syn_ms: float = 5.0
    refractory_ms: float = 2.2
    w_syn_mv: float = 1.0
    dt_ms: float = 2.0

class MLXPlasticSNN:
    """Recurrent spiking network with reward-modulated three-factor plasticity, on Apple Metal (MLX).

    The connectome is held as a GPU edge list (pre, post, sign, magnitude). Each step is a scatter
    sparse matvec plus dense LIF dynamics. Every synapse carries an eligibility trace that
    accumulates causal pre->post coincidence; a global reward (dopamine) signal gates the actual
    weight change:  d|w| = lr * reward * eligibility.  Signs (Dale's law) are fixed; only synaptic
    magnitudes change, clipped to [0, wmax]. This is the biologically real learning the frozen-graph
    experiments lacked (see RESULTS_PLASTIC.md): it changes how the network *computes*, not just how
    it is read.

    Weight orientation follows the rest of the project: signal flows pre -> post.
    """
    def __init__(self, W: sparse.spmatrix, params: MLXLIFParams = MLXLIFParams(), *,
                 elig_decay: float = 0.9, lr: float = 0.0, wmax_mult: float = 4.0,
                 plastic: bool = True):
        if not HAS_MLX:
            raise RuntimeError("MLX not available (pip install mlx; requires Apple Silicon).")
        coo = W.tocoo()
        self.n = int(W.shape[0])
        self.p = params
        self.pre = mx.array(coo.col.astype(np.int32))      # presynaptic index per edge
        self.post = mx.array(coo.row.astype(np.int32))     # postsynaptic index per edge
        mag0 = np.abs(coo.data).astype(np.float32)
        self.sign = mx.array(np.sign(coo.data).astype(np.float32))
        self.mag0 = mx.array(mag0)
        self.mag = mx.array(mag0.copy())
        self.wmax = mx.array((mag0 * wmax_mult + 1e-3).astype(np.float32))
        self.n_edges = int(coo.nnz)
        # NOTE: scalars are kept as PYTHON floats, never numpy scalars. A numpy scalar on the left
        # of an op with an mx.array (e.g. np.float32(-52) + g) silently converts the array to numpy
        # and corrupts the result; python floats fall through to mx's reflected operators correctly.
        self.elig_decay = float(elig_decay)
        self.lr = float(lr)
        self.plastic = plastic
        self.noise = 0.0   # membrane noise (mV/step); provides the exploration reward learning needs
        self.weight_decay = 0.0  # homeostatic pull of magnitudes back toward mag0 (stabilizes learning)
        self._decay_syn = float(np.exp(-params.dt_ms / params.tau_syn_ms))
        self._decay_mem = float(np.exp(-params.dt_ms / params.tau_m_ms))
        self.reset()

    def reset(self):
        n = self.n
        self.v = mx.full((n,), self.p.v_rest, dtype=mx.float32)
        self.g = mx.zeros((n,), dtype=mx.float32)
        self.refr = mx.zeros((n,), dtype=mx.float32)
        self.spikes = mx.zeros((n,), dtype=mx.float32)
        self.delayed = mx.zeros((n,), dtype=mx.float32)   # 1-step synaptic delay
        self.elig = mx.zeros((self.n_edges,), dtype=mx.float32)

    def _weight(self):
        return self.sign * self.mag

    def step(self, external=None):
        p = self.p
        w = self._weight()
        syn = w * mx.take(self.delayed, self.pre)                    # per-edge current
        recurrent = mx.zeros((self.n,), dtype=mx.float32).at[self.post].add(syn) * p.w_syn_mv
        g = self.g * self._decay_syn + recurrent
        if external is not None:
            g = g + (external if isinstance(external, mx.array) else mx.array(np.asarray(external, np.float32)))
        if self.noise > 0.0:
            g = g + mx.random.normal((self.n,)) * self.noise
        active = self.refr <= 0
        target = g + p.v_rest                                        # mx array on the left (see NOTE)
        v_active = target + (self.v - target) * self._decay_mem
        v = mx.where(active, v_active, p.v_reset)
        refr = mx.maximum(self.refr - p.dt_ms, 0.0)
        fired = mx.logical_and(active, v >= p.v_threshold)
        spikes = fired.astype(mx.float32)
        v = mx.where(fired, p.v_reset, v)
        refr = mx.where(fired, p.refractory_ms, refr)

        # three-factor eligibility: causal coincidence of delayed-pre and current-post spikes
        if self.plastic:
            coincide = mx.take(self.delayed, self.pre) * mx.take(spikes, self.post)
            self.elig = self.elig * self.elig_decay + coincide

        self.g = g; self.v = v; self.refr = refr
        self.delayed = spikes; self.spikes = spikes
        return spikes

    def apply_reward(self, reward: float, consolidate: float = 0.0):
        """Dopamine-gated weight change: d|w| = lr * reward * eligibility, sign preserved & bounded."""
        if not self.plastic or self.lr == 0.0:
            return
        self.mag = mx.clip(self.mag + self.elig * (self.lr * reward), 0.0, self.wmax)
        if consolidate:
            self.elig = self.elig * float(consolidate)

    def apply_reward_vec(self, credit_per_neuron, consolidate: float = 0.0):
        """Per-synapse credit assignment: d|w|_ij = lr * credit[post_j] * eligibility_ij.

        Each synapse is modulated by its POSTsynaptic neuron's credit, so a policy-gradient signal
        can reward the chosen action's pathway and depress the alternatives (see MLXFlyController).
        """
        if not self.plastic or self.lr == 0.0:
            return
        cr = credit_per_neuron if isinstance(credit_per_neuron, mx.array) else mx.array(np.asarray(credit_per_neuron, np.float32))
        dw = self.elig * mx.take(cr, self.post) * self.lr
        if self.weight_decay > 0.0:
            dw = dw - (self.mag - self.mag0) * self.weight_decay
        self.mag = mx.clip(self.mag + dw, 0.0, self.wmax)
        if consolidate:
            self.elig = self.elig * float(consolidate)

    def eval(self, *extra):
        mx.eval(self.v, self.g, self.refr, self.spikes, self.delayed, self.mag, self.elig, *extra)
