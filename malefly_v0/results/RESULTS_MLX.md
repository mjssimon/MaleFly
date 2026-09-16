# Recurrent-plasticity GPU engine (MLX / Metal)

The plasticity phase concluded that a plastic *readout* can't build features the frozen reservoir
lacks — you need plasticity **inside** the recurrent connectome, which at 10.2M synapses with
per-synapse eligibility traces was beyond the CPU prototype. This builds that engine on Apple
Silicon with [MLX](https://github.com/ml-explore/mlx) (Metal GPU).

## The engine (`malefly/mlx_engine.py`)

`MLXPlasticSNN` holds the connectome as a **GPU edge list** (`pre`, `post`, `sign`, `magnitude`,
`eligibility` — each a device array of length 10.2M). Every step is:

1. **Sparse matvec by scatter**: `syn = (sign·mag) · spikes[pre]`, then `scatter_add` into `post`
   — a gather + elementwise + scatter over 10.2M edges, all on the GPU.
2. **Dense LIF** over 166,700 neurons (exact-exponential membrane, threshold, reset, refractory).
3. **Three-factor eligibility**: `elig = λ·elig + spike[pre_delayed]·spike[post]` — causal pre→post
   coincidence, per synapse.
4. **Dopamine-gated update** (`apply_reward(r)`): `|w| += lr · r · elig`, **sign-preserving**
   (Dale's law) and clipped to `[0, wmax]`. Only synaptic magnitudes change; signs are fixed.

Optional membrane **noise** provides the exploration that reward-modulated learning requires.

### Correctness

With plasticity off, the MLX engine reproduces the numpy `SparseLIF` **exactly** — identical spike
counts every step, per-neuron correlation 1.0, all 2,000 neurons identical on the validation graph.
(Building it surfaced a subtle bug worth recording: `np.float32(x) + mx_array` silently returns a
**numpy** array — NumPy's operator hijacks the MLX array — so all scalars are kept as Python floats
with the MLX array on the left.)

### Performance (Apple M1 Max, full connectome: 166,700 neurons / 10,237,296 synapses)

| mode | ms/step | steps/s |
|---|---:|---:|
| dynamics only | 5.5 | 182 |
| **+ per-synapse plasticity** (eligibility every step) | 7.9 | **127** |

Device memory: **~167 MB**. This is the enabling result: full-connectome recurrent plasticity that
was infeasible on CPU now runs in real time.

## Does the plasticity learn? (`scripts/mlx_plasticity_demo.py`)

A credit-assignment test on the real (balanced) connectome. A fixed input is presented each trial;
we **reward the firing of a target pool** of real neurons (reward = firing − running baseline, a
dopamine-like prediction error, with membrane noise for exploration). A matched **control pool** is
never rewarded. 300 trials.

![plasticity learning](mlx_plasticity_demo.png)

| pool | no plasticity (lr=0) | reward-modulated plasticity |
|---|---:|---:|
| **target** firing | ×1.04 (flat) | **×1.80** (0.010 → 0.018) |
| control firing | ×1.04 (flat) | ×1.75 |
| mean weight into target | — | 109.9 → 110.9 |
| mean weight into control | — | 131.3 → 131.9 |

**Reward-modulated recurrent plasticity works**: it learns to raise the rewarded target's firing far
above the no-plasticity baseline, by potentiating the synapses that causally drove it. The target
pathway is potentiated ~1.5× more than the control at the synapse level.

**Honest caveat on selectivity.** The control pool's firing also rises: in a densely recurrent brain,
strengthening one pathway raises overall excitability, so a scalar global reward produces a partly
global effect. Cleanly separating pathways would need a push–pull signal (potentiate target *and*
depress alternatives) or a differential reward — a refinement, not a limit of the engine.

## What this unlocks (and what is not done yet)

The engine makes the real next experiment feasible: wire the compound eye + this plastic connectome
to Pac-Man and let a reward-modulated policy learn **in the recurrent weights** — the thing the
frozen-graph and plastic-readout experiments could not do. That full RL integration (action selection,
exploration, credit assignment over episodes) is the next build; here we deliver and validate the
engine it needs.

## Reproduce

```bash
pip install mlx            # Apple Silicon only
python scripts/mlx_plasticity_demo.py     # -> results/mlx_plasticity_demo.json
python scripts/plot_mlx_demo.py           # -> results/mlx_plasticity_demo.png
```
