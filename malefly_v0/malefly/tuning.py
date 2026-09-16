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

def balance_scale(W: sparse.spmatrix, exc_in: float = 300.0, inh_in: float = 300.0,
                  eps: float = 1e-6) -> sparse.csr_matrix:
    """E/I balancing: independently normalize each neuron's excitatory and inhibitory input.

    For every postsynaptic neuron, rescale its positive incoming weights to sum to `exc_in` and
    its negative incoming weights to sum (in magnitude) to `inh_in`. This decouples excitability
    (exc_in) from inhibition (inh_in) per neuron, so inhibition can be raised to reach a balanced,
    critical regime (branching ratio ~ 1) while excitation still propagates to deep neurons — the
    thing a single global gain cannot do (see RESULTS_TUNED.md).
    """
    Wc = W.tocsr(copy=True)
    data = Wc.data
    rows = np.repeat(np.arange(Wc.shape[0], dtype=np.int64), np.diff(Wc.indptr))
    Wp = Wc.copy(); Wp.data = np.clip(data, 0, None)
    Wn = Wc.copy(); Wn.data = np.clip(-data, 0, None)
    pos_sum = np.asarray(Wp.sum(axis=1)).ravel()
    neg_sum = np.asarray(Wn.sum(axis=1)).ravel()
    fe = np.where(pos_sum > eps, np.float32(exc_in) / pos_sum, 0.0).astype(np.float32)
    fi = np.where(neg_sum > eps, np.float32(inh_in) / neg_sum, 0.0).astype(np.float32)
    newdata = np.where(data > 0, data * fe[rows], data * fi[rows]).astype(np.float32)
    out = sparse.csr_matrix((newdata, Wc.indices, Wc.indptr), shape=Wc.shape)
    out.eliminate_zeros()
    return out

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
