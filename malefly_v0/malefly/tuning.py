from __future__ import annotations
import numpy as np
from scipy import sparse

def excitatory_in_sum(W: sparse.spmatrix) -> np.ndarray:
    """Per-postsynaptic-neuron sum of positive (excitatory) incoming weights. W is [post, pre]."""
    Wp = W.tocsr(copy=True)
    Wp.data = np.clip(Wp.data, 0, None)
    return np.asarray(Wp.sum(axis=1)).ravel().astype(np.float64)

def homeostatic_scale(W: sparse.spmatrix, target: float = 20.0, eps: float = 1e-6) -> sparse.csr_matrix:
    """Synaptic scaling: rescale each neuron's incoming weights so its total excitatory input
    equals `target`, preserving that neuron's own E/I ratio.

    This fixes the connectome's enormous per-neuron input-drive spread (synapse counts 3-2591)
    that, under a single uniform threshold, leaves most neurons unexcitable and a few saturated.
    """
    e = excitatory_in_sum(W)
    f = np.where(e > eps, target / e, 1.0).astype(np.float32)
    D = sparse.diags(f.astype(np.float32))
    return (D @ W.tocsr()).tocsr()

def gain_scale(W: sparse.spmatrix, g: float) -> sparse.csr_matrix:
    """Uniformly scale all weights by g (used to sweep toward the critical branching point)."""
    Wg = W.tocsr(copy=True)
    Wg.data = (Wg.data * np.float32(g)).astype(np.float32)
    return Wg

def branching_ratio(spike_frac: np.ndarray, warmup: int = 3) -> float:
    """Estimate the branching ratio sigma from a spike-fraction time series: mean ratio of
    successive population spike counts. sigma ~ 1 is critical, <1 subcritical, >1 supercritical.
    """
    s = np.asarray(spike_frac, dtype=np.float64)[warmup:]
    num = s[1:]; den = s[:-1]
    ok = den > 0
    if not ok.any():
        return 0.0
    return float(np.mean(num[ok] / den[ok]))
