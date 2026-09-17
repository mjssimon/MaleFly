# MaleFly

**Can the real male fruit-fly brain play a video game?**

MaleFly loads the **2026 Janelia FlyEM MaleCNS v1.0 connectome** — the reconstructed wiring diagram
of an entire male *Drosophila* central nervous system — as a spiking neural network, gives it a
**compound eye**, and asks it to play a small Pac-Man. It is an honest, end-to-end investigation:
every neuron and synapse is real anatomy, and every result (including the negative ones) is reported
straight.

The one-line finding: **the frozen male connectome is an excellent visual *sensor* — it faithfully
carries the retinal image several synapses deep — but it does not represent an arcade game's
relational task variables, so no readout (linear, nonlinear, or reward-plastic) beats random on
Pac-Man. Only when plasticity is allowed *inside* the recurrent connectome (phase 8, on a Metal-GPU
engine) does the fly begin to learn to play — improving over its untrained self and edging out random.**

The code lives in [`malefly_v0/`](malefly_v0/). Each phase below has its own results write-up and
figures under [`malefly_v0/results/`](malefly_v0/results/).

---

## The network

`malefly.connectome` streams the official Feather tables into a signed sparse graph:

- **166,700 neurons**, **10,237,296 synaptic edges** (min 3 synapses).
- E/I signs from consensus neurotransmitter predictions (acetylcholine → excitatory;
  GABA/glutamate/histamine → inhibitory; monoamines → modulatory/zero). **97.8%** of neurons carry
  a fast E/I sign (104k excitatory / 59k inhibitory).
- Dynamics: leaky integrate-and-fire with *Drosophila* constants (Shiu et al. 2024), a fast
  numba event-driven engine (`EventSparseLIF`, ~600 steps/s at this scale).

Raw MaleCNS data (~1.06 GB) is **not** redistributed here (CC BY — download instructions below).
The compact 20 KB visual/motor I/O map (`data/io_map.npz`) **is** included, so the eye works without
the full download.

---

## The six phases

### 1 · The connectome plays, on hand-crafted features — [RESULTS_REAL.md](malefly_v0/results/RESULTS_REAL.md)
The frozen connectome is used as a **reservoir**: a random projection injects a 12-channel
observation, and only a linear TD readout learns. Across 3 seeds it beats its untrained self and
modestly beats random (return **−1.47** vs untrained −2.59 vs random −1.64). The plumbing works — the
real fly brain's recurrent dynamics produce features a reward signal can exploit.

### 2 · Give it a real compound eye — [RESULTS_EYE.md](malefly_v0/results/RESULTS_EYE.md)
The game is no longer handed over as abstract features — it is **seen**. A `CompoundEye` samples the
rendered board through **892 real right-eye ommatidia** at their true optic-lobe hex coordinates and
drives the real **L1/L2 lamina neurons**; the readout reads the real optic-lobe (medulla) neurons.

![what the fly sees](malefly_v0/results/eye_view.png)

The embodied loop works end-to-end and beats its untrained self across all seeds, but only **ties
random** (−1.76 vs −1.66) — raw vision is far harder than a hand-crafted bearing.

### 3 · Tune toward criticality — [RESULTS_TUNED.md](malefly_v0/results/RESULTS_TUNED.md)
Run naively, the connectome is *sub-critical*: retinal signal dies before reaching the deep motor
neurons. Homeostatic input normalization + a global gain **opens the deep pathway** (descending-neuron
activation 0 → ~55%), but a single global gain overshoots into a **supercritical** regime that
decorrelates the signal — deep but washed out. A single knob can't be both critical and deep.

### 4 · Balance excitation and inhibition — [RESULTS_BALANCED.md](malefly_v0/results/RESULTS_BALANCED.md)
Tuning **inhibition per neuron** (`balance_scale`) reaches a stable regime that keeps the pathway open
**and** preserves signal: per-scene separation at the descending neurons **triples** (0.067 → 0.185).
Yet the game still doesn't improve (−2.68 vs random −1.66). Across every experiment, performance
tracks **readout depth, not tuning quality** — the bottleneck moved.

![capstone comparison](malefly_v0/results/summary.png)

### 5 · Where does the information live? — [RESULTS_DEPTH.md](malefly_v0/results/RESULTS_DEPTH.md)
A no-training probe: assign every neuron a **synaptic depth** from the retina (BFS on the real graph)
and decode, per layer, what's linearly and nonlinearly recoverable.

![depth decodability](malefly_v0/results/depth_decodability.png)

- The **visual stimulus** is decodable and decays smoothly with depth (linear R² 0.96 at input →
  0.46 at descending-neuron depth → 0.34 deepest); nonlinear does no better → no hidden structure.
- The **relational task features** (food/ghost bearing a policy needs) are **absent at every depth,
  linearly and nonlinearly** — the connectome encodes *where the bright things are*, never *where the
  food is relative to me*.

This explains everything upstream: the readouts couldn't beat random because the information a Pac-Man
policy needs simply isn't in the frozen representation.

### 6 · Can plasticity build the missing features? — [RESULTS_PLASTIC.md](malefly_v0/results/RESULTS_PLASTIC.md)
Add a **reward-trained plastic head** (policy gradient) over the frozen reservoir — nonlinear
feature-building (hidden=128) and a linear ablation (hidden=0) — reading the shallow retinotopic layer
where the image is best preserved.

![plasticity](malefly_v0/results/plastic_learning.png)

A **control** (the identical learner on the true observation) learns cleanly (−1.43 → −0.71, beats
random) — and first caught a policy-gradient sign bug. But over the frozen connectome, **neither
plastic head learns to beat random** (−2.8 vs −1.83). A plastic *readout* can't conjure features its
input doesn't contain. Building them needs plasticity **inside the recurrent connectome** — changing
how the network computes — which at 10.2M synapses needs a GPU/event-driven plasticity engine.

### 7 · The recurrent-plasticity GPU engine (MLX / Metal) — [RESULTS_MLX.md](malefly_v0/results/RESULTS_MLX.md)
Builds exactly that engine on Apple Silicon. `MLXPlasticSNN` holds the connectome as a GPU edge list
and runs the full **166,700-neuron / 10.2M-synapse** network with **per-synapse reward-modulated
plasticity** (dopamine-gated three-factor rule, sign-preserving) at **127 steps/s** in ~167 MB —
plasticity that was infeasible on CPU. With plasticity off it reproduces the numpy engine *exactly*.

![recurrent plasticity](malefly_v0/results/mlx_plasticity_demo.png)

A credit-assignment test confirms it **learns**: reward-modulated plasticity raises a rewarded target
pool's firing **×1.80** (vs ×1.04 with plasticity off) by potentiating the synapses that drove it.

### 8 · Embodied plastic fly plays Pac-Man — [RESULTS_MLX_PACMAN.md](malefly_v0/results/RESULTS_MLX_PACMAN.md)
The capstone: eye → plastic connectome (GPU) → action pools from real descending neurons, with **only
the recurrent synapses learning**, via reward-modulated plasticity. No trained readout — the policy
lives in the fly's own brain.

![MaleFly playing Pac-Man](malefly_v0/results/malefly_plays.gif)

*A trained MaleFly playing: the board (blue = the fly, arrow = its move), what its 892 ommatidia see,
and the real descending-neuron pools voting on each action — all learned in the connectome's synapses.*

![embodied plastic learning](malefly_v0/results/pacman_mlx_learning.png)

It is the **first embodied method here that actually learns**: the learned fly consistently improves
over its untrained/frozen self (greedy return **−1.78 vs −2.14**, both seeds) and, with per-action
credit assignment + homeostasis, **edges out random** (−1.78 vs −1.83; on seed 0 it eats 8× the food
of random). Changing how the network *computes* — not just how it's read — is what finally produces
learning, exactly as the depth study predicted.

---

## Results at a glance

| phase | controller | trained return | random | verdict |
|---|---|---:|---:|---|
| 1 | reservoir + hand-crafted obs | −1.47 | −1.64 | beats random |
| 2 | compound eye + visual readout | −1.76 | −1.66 | ties random |
| 3 | eye + excitatory tuning + descending | −2.42 | −1.66 | below random |
| 4 | eye + E/I balance + descending | −2.68 | −1.66 | below random |
| 6 | eye + plastic head (RL) | −2.83 | −1.83 | below random |
| 8 | **eye + plastic connectome (recurrent RL)** | **−1.78** | −1.83 | learns; beats untrained −2.14 and edges out random |
| — | control: RL on true observation | −0.71 | −1.89 | learns well |

Return is negative (small step costs); closer to 0 is better. Phase 5 is a decoding study (no game).

---

## Repository layout

```
malefly_v0/
  malefly/
    connectome.py   load official MaleCNS tables -> signed sparse CSR
    snn.py          SparseLIF + numba EventSparseLIF (Drosophila LIF)
    eye.py          CompoundEye: ommatidia -> real L1/L2 lamina neurons
    render.py       render MicroPacman to the luminance field the eye sees
    tuning.py       homeostatic_scale, balance_scale, branching_ratio
    embodied.py     EmbodiedFlyController (eye in, real neurons out)
    plastic.py      PlasticFlyController (reward-trained plastic head)
    mlx_engine.py   MLXPlasticSNN — GPU (Metal) recurrent plasticity, three-factor rule
    mlx_agent.py    MLXFlyController — embodied plastic fly (eye + connectome + Pac-Man)
    learning.py     FlyReservoirController (frozen reservoir + TD readout)
    pacman.py       MicroPacman task
  scripts/          build_official, build_io_map, run_*, tune_*, balance_ei,
                    depth_decodability, pg_control_obs, plot_*
  results/          RESULTS_*.md write-ups + figures + json
  data/io_map.npz   20 KB visual/motor I/O map (committed)
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r malefly_v0/requirements.txt scikit-learn
cd malefly_v0

# 1. official data (~1.06 GB) -> data/raw/  (CC BY; not redistributed here)
B=https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome
mkdir -p data/raw && cd data/raw
curl -LO -C - $B/body-annotations-male-cns-v1.0-minconf-0.5.feather
curl -LO -C - $B/body-neurotransmitters-male-cns-v1.0.feather
curl -LO -C - $B/connectome-weights-male-cns-v1.0-minconf-0.5.feather
cd ../..

# 2. build the signed graph and (optionally) the I/O map
python scripts/build_official.py data/raw --out data/malecns_v1_graph.npz --min-synapses 3
python scripts/build_io_map.py data/raw --out data/io_map.npz

# 3. run any phase, e.g. the embodied compound eye
PYTHONPATH=. python scripts/run_pacman_eye.py --episodes 300 --seeds 0 1 2
PYTHONPATH=. python scripts/plot_eye_view.py
```

Unit tests: `cd malefly_v0 && PYTHONPATH=. python -m pytest -q`.

## What would make a fly that plays *well*

1. **Recurrent plasticity** — the GPU engine now exists (phase 7): dopamine-gated three-factor
   learning across all 10.2M connectome synapses, sign-preserving, at 127 steps/s on Metal. The
   remaining step is the full RL integration (eye + plastic connectome + action selection over
   episodes) so the brain rewires to *compute* the task relation.
2. **A fly-appropriate task** — optomotor stabilization, looming escape, or small-target/bar tracking,
   where the needed features already exist in the connectome and the simple readout we validated
   suffices.

## Data attribution

MaleCNS v1.0 is released by the FlyEM / Janelia, Cambridge, MRC LMB and Google Research collaboration
under **CC BY**. This repository does not redistribute the raw connectome data. Dynamics use the
*Drosophila* LIF parameterization of Shiu et al. 2024. See [`malefly_v0/LICENSE`](malefly_v0/LICENSE).
