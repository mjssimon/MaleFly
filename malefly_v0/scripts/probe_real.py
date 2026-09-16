#!/usr/bin/env python3
"""Diagnostic probe of the real MaleCNS reservoir before training.

Reports graph stats, per-step wall time for the plain vs event-driven engine, and the
reservoir firing rate under a representative Pac-Man observation drive. This tells us whether
dynamics are sane (not saturated, not silent) and which engine to train with.
"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.snn import SparseLIF, EventSparseLIF, LIFParams
from malefly.pacman import MicroPacman
from malefly.learning import FlyReservoirController

GRAPH = Path(__file__).resolve().parents[1] / "data" / "malecns_v1_graph.npz"

def main():
    c = load_npz(GRAPH)
    W = c.W
    print(f"graph: {c.source}  neurons={W.shape[0]:,}  edges={W.nnz:,}")
    exc = int((c.nt_sign > 0).sum()); inh = int((c.nt_sign < 0).sum())
    print(f"E/I neurons: exc={exc:,} inh={inh:,} other={W.shape[0]-exc-inh:,}")
    print(f"weight magnitude: min={np.abs(W.data).min():.0f} max={np.abs(W.data).max():.0f} mean={np.abs(W.data).mean():.2f}")

    # Firing behaviour under a real observation, across a few w_syn scales.
    env = MicroPacman(seed=0, ghost=True, max_steps=70)
    obs = env.reset()
    for w_syn in (0.16, 0.05, 0.02):
        ctrl = FlyReservoirController(W, obs_dim=12, seed=0, sim_steps=6, dt_ms=2.0,
                                      w_syn_mv=w_syn, engine_cls=EventSparseLIF)
        ctrl.reset_state()
        drive = (obs.astype(np.float32) @ ctrl.encoder).astype(np.float32)
        ext = np.zeros(ctrl.n, dtype=np.float32)
        rates = []
        t0 = time.perf_counter()
        for _ in range(20):
            ext.fill(0); ext[ctrl.input_idx] = drive
            sp = ctrl.brain.step(ext)
            rates.append(float(sp.mean()))
        dt = (time.perf_counter() - t0) / 20
        print(f"w_syn={w_syn:>5}: mean firing frac/step={np.mean(rates):.4f} "
              f"(last={rates[-1]:.4f})  {dt*1000:.1f} ms/step  {1/dt:.0f} steps/s")

    # Plain-engine speed for reference on a warm reservoir.
    ctrl = FlyReservoirController(W, obs_dim=12, seed=0, sim_steps=6, dt_ms=2.0,
                                  w_syn_mv=0.05, engine_cls=SparseLIF)
    ext = np.zeros(ctrl.n, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(20):
        ctrl.brain.step(ext)
    dt = (time.perf_counter() - t0) / 20
    print(f"SparseLIF (CSR matvec): {dt*1000:.1f} ms/step  {1/dt:.0f} steps/s")

if __name__ == "__main__":
    main()
