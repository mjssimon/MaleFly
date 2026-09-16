from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import sparse

@dataclass(frozen=True)
class LIFParams:
    v_rest: float = -52.0
    v_reset: float = -52.0
    v_threshold: float = -45.0
    tau_m_ms: float = 20.0
    tau_syn_ms: float = 5.0
    refractory_ms: float = 2.2
    delay_ms: float = 1.8
    w_syn_mv: float = 0.275
    dt_ms: float = 1.0

class SparseLIF:
    """Sparse recurrent LIF network following Shiu et al. parameterization.

    W has orientation [post, pre] and contains signed synapse counts. External drive is in
    membrane-potential-equivalent mV, added to synaptic conductance state.
    """
    def __init__(self, W: sparse.spmatrix, params: LIFParams = LIFParams(), *, dtype=np.float32):
        self.W = W.tocsr().astype(dtype, copy=False)
        self.p = params
        self.n = self.W.shape[0]
        self.dtype = dtype
        self.v = np.full(self.n, self.p.v_rest, dtype=dtype)
        self.g = np.zeros(self.n, dtype=dtype)
        self.refractory = np.zeros(self.n, dtype=np.float32)
        self.spikes = np.zeros(self.n, dtype=dtype)
        self.delay_steps = max(1, int(round(self.p.delay_ms / self.p.dt_ms)))
        self._delay = np.zeros((self.delay_steps, self.n), dtype=dtype)
        self._delay_i = 0
        self._decay_syn = np.float32(np.exp(-self.p.dt_ms / self.p.tau_syn_ms))
        self._decay_mem = np.float32(np.exp(-self.p.dt_ms / self.p.tau_m_ms))

    def reset(self) -> None:
        self.v.fill(self.p.v_rest)
        self.g.fill(0)
        self.refractory.fill(0)
        self.spikes.fill(0)
        self._delay.fill(0)
        self._delay_i = 0

    def step(self, external: np.ndarray | None = None) -> np.ndarray:
        delayed = self._delay[self._delay_i]
        # Each released spike contributes synapse_count * W_syn to postsynaptic conductance.
        recurrent = self.W.dot(delayed) * np.float32(self.p.w_syn_mv)
        self.g *= self._decay_syn
        self.g += recurrent.astype(self.dtype, copy=False)
        if external is not None:
            self.g += np.asarray(external, dtype=self.dtype)

        active = self.refractory <= 0
        # Exact exponential solution for dv/dt = (g - (v-vrest))/tau_m with g held over dt.
        target = np.float32(self.p.v_rest) + self.g
        self.v[active] = target[active] + (self.v[active] - target[active]) * self._decay_mem
        self.v[~active] = self.p.v_reset
        self.refractory = np.maximum(0.0, self.refractory - self.p.dt_ms)

        fired = active & (self.v >= self.p.v_threshold)
        self.spikes.fill(0)
        self.spikes[fired] = 1.0
        self.v[fired] = self.p.v_reset
        self.refractory[fired] = self.p.refractory_ms

        # Ring buffer: write current spikes into slot just consumed; they emerge after delay_steps.
        self._delay[self._delay_i] = self.spikes
        self._delay_i = (self._delay_i + 1) % self.delay_steps
        return self.spikes

    def run(self, steps: int, external_fn=None, record_indices: np.ndarray | None = None):
        rec = None
        if record_indices is not None:
            rec = np.zeros((steps, len(record_indices)), dtype=np.float32)
        for t in range(steps):
            ext = None if external_fn is None else external_fn(t)
            sp = self.step(ext)
            if rec is not None:
                rec[t] = sp[record_indices]
        return rec

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

if njit is not None:
    @njit(cache=True)
    def _event_accumulate(indptr, indices, data, spikes, out, scale):
        for i in range(out.size):
            out[i] = 0.0
        for pre in range(spikes.size):
            if spikes[pre] != 0.0:
                for k in range(indptr[pre], indptr[pre + 1]):
                    out[indices[k]] += data[k] * scale
else:
    def _event_accumulate(indptr, indices, data, spikes, out, scale):
        out.fill(0.0)
        active = np.flatnonzero(spikes)
        for pre in active:
            a, b = indptr[pre], indptr[pre + 1]
            np.add.at(out, indices[a:b], data[a:b] * scale)

class EventSparseLIF(SparseLIF):
    """Event-driven variant optimized for sparse spike populations.

    Stores connectivity in CSC so each presynaptic spike visits only its actual outgoing
    synapses instead of multiplying through every edge every timestep.
    """
    def __init__(self, W: sparse.spmatrix, params: LIFParams = LIFParams(), *, dtype=np.float32):
        super().__init__(W, params, dtype=dtype)
        self.W_csc = W.tocsc().astype(dtype, copy=False)
        self._recurrent_buf = np.zeros(self.n, dtype=dtype)

    def step(self, external: np.ndarray | None = None) -> np.ndarray:
        delayed = self._delay[self._delay_i]
        _event_accumulate(self.W_csc.indptr, self.W_csc.indices, self.W_csc.data,
                          delayed, self._recurrent_buf, np.float32(self.p.w_syn_mv))
        self.g *= self._decay_syn
        self.g += self._recurrent_buf
        if external is not None:
            self.g += np.asarray(external, dtype=self.dtype)

        active = self.refractory <= 0
        target = np.float32(self.p.v_rest) + self.g
        self.v[active] = target[active] + (self.v[active] - target[active]) * self._decay_mem
        self.v[~active] = self.p.v_reset
        self.refractory = np.maximum(0.0, self.refractory - self.p.dt_ms)

        fired = active & (self.v >= self.p.v_threshold)
        self.spikes.fill(0)
        self.spikes[fired] = 1.0
        self.v[fired] = self.p.v_reset
        self.refractory[fired] = self.p.refractory_ms
        self._delay[self._delay_i] = self.spikes
        self._delay_i = (self._delay_i + 1) % self.delay_steps
        return self.spikes
