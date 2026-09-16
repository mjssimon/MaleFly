#!/usr/bin/env python3
"""Does reward-modulated recurrent plasticity actually learn? A clean credit-assignment test.

A fixed input pattern is presented each trial. We reward the firing of a chosen TARGET pool of
real neurons (reward = firing - running baseline, i.e. a dopamine-like prediction error). The
three-factor rule potentiates the synapses that causally drove the target. If the engine learns,
the target's firing rate should climb over trials -- while a matched CONTROL pool (never rewarded)
should not, and a no-plasticity run (lr=0) should stay flat.

Runs the full 166,700-neuron / 10.2M-synapse MaleCNS connectome on the Metal GPU (MLX).
"""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_npz
from malefly.tuning import balance_scale
from malefly.mlx_engine import MLXPlasticSNN, MLXLIFParams
import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]

def run(W, target, control, ext, trials, K, lr, noise=2.0, seed=0):
    n = W.shape[0]
    m = MLXPlasticSNN(W, MLXLIFParams(dt_ms=2.0, w_syn_mv=1.0), plastic=(lr > 0), lr=lr,
                      elig_decay=0.9, wmax_mult=6.0)
    m.noise = noise
    mx.random.seed(seed)
    mext = mx.array(ext); mt = mx.array(target); mc = mx.array(control)
    # membership vectors to read mean incoming weight per edge's postsynaptic target
    tvec = np.zeros(n, np.float32); tvec[target] = 1.0; cvec = np.zeros(n, np.float32); cvec[control] = 1.0
    in_t = mx.take(mx.array(tvec), m.post); in_c = mx.take(mx.array(cvec), m.post)
    def mean_in(mask):
        return float((m.mag * mask).sum() / mask.sum())
    w_t0, w_c0 = mean_in(in_t), mean_in(in_c)

    baseline = None; std = 0.003; f_tgt = []; f_ctl = []
    for tr in range(trials):
        m.reset()
        tcount = mx.zeros((), dtype=mx.float32); ccount = mx.zeros((), dtype=mx.float32)
        for _ in range(K):
            sp = m.step(mext)
            tcount = tcount + mx.take(sp, mt).sum()
            ccount = ccount + mx.take(sp, mc).sum()
        m.eval(tcount, ccount)
        ft = float(tcount) / (K * len(target)); fc = float(ccount) / (K * len(control))
        if baseline is None:
            baseline = ft
        delta = ft - baseline
        reward = float(np.clip(delta / (std + 1e-6), -3.0, 3.0))   # normalized advantage (dopamine)
        if lr > 0:
            m.apply_reward(reward)         # gate potentiation of the causally-active pathway
            m.eval()
        baseline = 0.9 * baseline + 0.1 * ft
        std = 0.9 * std + 0.1 * abs(delta)
        f_tgt.append(ft); f_ctl.append(fc)
    w_t1, w_c1 = mean_in(w_t := in_t), mean_in(in_c)
    return f_tgt, f_ctl, {"w_target": (w_t0, w_t1), "w_control": (w_c0, w_c1)}

def main():
    c = load_npz(ROOT / "data" / "malecns_v1_graph.npz"); W = c.W
    print(f"balancing {W.shape[0]:,}n/{W.nnz:,}e ...", flush=True)
    Wb = balance_scale(W, exc_in=600.0, inh_in=8084.0)
    rng = np.random.default_rng(0); n = W.shape[0]
    perm = rng.permutation(n)
    inp = perm[:400]; target = perm[400:600]; control = perm[600:800]
    ext = np.zeros(n, np.float32); ext[inp] = 6.0
    trials, K = 300, 15

    t = time.perf_counter()
    print("running WITH plasticity (reward on target) ...", flush=True)
    ft_on, fc_on, w_on = run(Wb, target, control, ext, trials, K, lr=1.5)
    print("running control WITHOUT plasticity (lr=0) ...", flush=True)
    ft_off, fc_off, _ = run(Wb, target, control, ext, trials, K, lr=0.0)
    print(f"  ({time.perf_counter()-t:.0f}s total)")

    def band(x, a, b): return float(np.mean(x[a:b]))
    print("\n            target firing        control firing")
    print(f"  plastic:  {band(ft_on,0,20):.4f} -> {band(ft_on,-20,None):.4f}    "
          f"{band(fc_on,0,20):.4f} -> {band(fc_on,-20,None):.4f}")
    print(f"  lr=0:     {band(ft_off,0,20):.4f} -> {band(ft_off,-20,None):.4f}    "
          f"{band(fc_off,0,20):.4f} -> {band(fc_off,-20,None):.4f}")
    print(f"\n  target firing gain (plastic): x{band(ft_on,-20,None)/max(1e-9,band(ft_on,0,20)):.2f}"
          f"   (lr=0: x{band(ft_off,-20,None)/max(1e-9,band(ft_off,0,20)):.2f})")
    print(f"  mean weight INTO target : {w_on['w_target'][0]:.2f} -> {w_on['w_target'][1]:.2f}")
    print(f"  mean weight INTO control: {w_on['w_control'][0]:.2f} -> {w_on['w_control'][1]:.2f}")

    out = ROOT / "results" / "mlx_plasticity_demo.json"
    out.write_text(json.dumps({"trials": trials, "K": K, "weights": w_on,
                               "target_plastic": ft_on, "control_plastic": fc_on,
                               "target_lr0": ft_off, "control_lr0": fc_off}, indent=2))
    print("wrote", out)

if __name__ == "__main__":
    main()
