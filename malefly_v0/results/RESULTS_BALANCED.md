# E/I balancing — fixing the dynamics, and what it revealed

`RESULTS_TUNED.md` showed that excitatory-only normalization opens the deep motor pathway but
lands in a supercritical regime that decorrelates the signal. The fix: tune **inhibition per
neuron** so the network is balanced (stable, moderate activity) while excitation still reaches deep.

## Method (`malefly/tuning.py::balance_scale`)

For every neuron, independently normalize its **excitatory** incoming weights to sum to `exc_in`
and its **inhibitory** incoming weights to sum (in magnitude) to `inh_in`. Then, for a fixed
excitability, raise `inh_in` until steady population firing sits in a balanced band (~1%).
`scripts/balance_ei.py` bisects `inh_in` and measures the outcome.

## What balancing achieved (dynamics — a clear win)

At matched ~1% population firing, versus excitatory-only tuning, balancing roughly **triples the
per-scene separation at the descending neurons**:

| regime | descending-neuron scene separation (cosine dist) |
|---|---:|
| excitatory-only (single gain) | 0.067 |
| **E/I balanced (tuned inhibition)** | **0.185** |

Balanced operating points found (background 0.6, firing ≈ 1%):

| E | inh_in* | firing | descending active | DN sep | visual sep |
|--:|--:|--:|--:|--:|--:|
| 250 | 482 | 0.010 | 135 | 0.146 | 0.099 |
| 400 | 2048 | 0.010 | 171 | 0.161 | 0.081 |
| 600 | 8084 | 0.014 | 210 | **0.185** | 0.127 |

Inhibition tames the runaway excitation, so the network holds moderate activity **and** preserves
far more of the scene structure at the deep neurons. Mechanistically, this is what we wanted.

## Did it play better? (`results/pacman_balanced_dn.json`)

Balanced point E=600, inh_in=8084, background=0.6, readout = real descending neurons; 3 seeds ×
250 episodes.

| policy | mean return | mean foods / episode |
|---|---:|---:|
| untrained readout | −2.65 | 0.033 |
| trained readout (balanced, descending) | −2.68 | 0.067 |
| random policy | −1.66 | 0.092 |

**No** — and this is the interesting part. Despite tripling the deep scene separation, the balanced
descending readout did **not** improve game performance; it is essentially tied with its untrained
state and well below random.

## The real finding: readout depth, not network dynamics, is now the ceiling

![summary](summary.png)

Across every experiment, trained return vs random tracks **how deep the readout is**, not how well
the dynamics are tuned:

| controller | readout | trained vs random |
|---|---|---|
| non-visual reservoir | hand-crafted 12-ch obs | **beats** random (−1.47 vs −1.64) |
| compound eye | ~8k optic-lobe neurons | ties random (−1.76 vs −1.66) |
| eye + exc-tuning | descending (1,314) | below random (−2.42) |
| eye + E/I balance | descending (1,314) | below random (−2.68) |

So better dynamics raised the *information* at the descending neurons (0.067 → 0.185 separation),
but a **linear** readout of that deep, pooled 1,314-neuron command bottleneck still cannot turn it
into good actions. Shallower, higher-dimensional readouts decode better. The bottleneck moved: it is
no longer signal reach or criticality, it is **linear decodability of a deep representation**.

## Honest takeaway

- E/I balancing is a genuine, measured improvement to the frozen connectome's dynamics and is the
  correct fix for the supercritical decorrelation problem.
- It does not, by itself, make the fly play better, because the limiting factor on this task is now
  the readout: a linear decoder on real descending command neurons is too weak/entangled, regardless
  of how well the upstream network is tuned.

## Next levers (honest options)

1. **Nonlinear readout** (small MLP) on the descending neurons — tests whether the action-relevant
   structure is present but not linearly separable.
2. **Population/depth trade study** — read from progressively deeper populations (lamina → medulla →
   lobula → VPN → descending) with a fixed decoder to map exactly where linear decodability falls off.
3. Accept the reservoir ceiling on MicroPac-Man and move to a task where a fly's real circuits are
   the right tool (e.g. optomotor / looming-avoidance), where identified visual→descending pathways
   are known to drive behavior.

## Reproduce

```bash
python scripts/balance_ei.py                  # -> results/ei_balance.json (+ recommended E, inh_in)
python scripts/run_pacman_eye.py --balance-exc 600 --balance-inh 8084 --background 0.6 \
    --readout descending --readout-subsample 0 --episodes 250 --seeds 0 1 2 \
    --out results/pacman_balanced_dn.json
python scripts/plot_summary.py                # -> results/summary.png
```
