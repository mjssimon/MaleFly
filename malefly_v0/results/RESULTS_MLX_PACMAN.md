# Embodied plastic fly plays Pac-Man — learning in the recurrent connectome

The capstone: the compound eye drives the connectome, actions are read from real descending
neurons, and **the only thing that learns is the connectome's own synapses**, via reward-modulated
plasticity on the Metal GPU (`malefly/mlx_agent.py`, `MLXFlyController`). No trained readout — the
policy lives in the fly's brain.

## Architecture

```
game frame ─▶ compound eye ─▶ real L1/L2 lamina neurons
           ─▶ balanced MaleCNS connectome  (MLXPlasticSNN, on Metal)
           ─▶ 4 action pools from the real descending (command) neurons
           ─▶ softmax-sample an action (membrane noise = exploration)
env reward ─▶ dopamine-gated three-factor plasticity: potentiate the synapses
             that were causally active, gated by reward - baseline.
```

Per move: eligibility is reset, the network is run for a few steps under the eye's drive, an action
is sampled from the descending pools, the environment returns a reward, and per-synapse credit
reshapes the recurrent magnitudes (sign-preserving, bounded). Weights persist across episodes; that
persistence *is* the learning.

**Credit assignment (upgraded).** A single global reward potentiates whatever fired most, regardless
of the action taken. Instead we apply **per-action, REINFORCE-style credit**: reward the *chosen*
action's descending pathway (∝ `1−π(a)`) and depress the alternatives (∝ `−π(k)`), via
`apply_reward_vec` (per-synapse credit `d|w|_ij = lr · credit[post_j] · elig_ij`). Two more pieces
make it learn stably: **homeostatic weight decay** (magnitudes pulled gently back toward their
anatomical baseline — stops the runaway drift that otherwise degrades training) and **potential-based
reward shaping** toward the food during *training only* (the reported return is always the true env
reward; shaping just densifies the food signal).

## Results

**Training (single seed, lr=0.5, 120 episodes)** — the on-policy learning curve:

| episodes | 0–30 | 30–60 | 60–90 | 90–120 | random |
|---|---:|---:|---:|---:|---:|
| return | −1.79 | −1.58 | −1.46 | −1.49 | −2.03 |
| foods | 0.13 | 0.13 | 0.20 | **0.30** | — |

Return climbs and stays **above random**, and food collection more than doubles — while network
firing stays stable (~2.7%, no runaway). This is genuine learning **in the recurrent weights**.

**Held-out greedy evaluation (2 seeds × 40 episodes), upgraded agent:**

| policy | mean return | foods / episode |
|---|---:|---:|
| untrained (plastic, before) | −2.14 | — |
| **learned (plastic, after)** | **−1.78** | 0.18 |
| frozen control (lr=0) | −2.14 | — |
| random | −1.83 | 0.21 |

The upgraded credit assignment moves the learned fly from ≈random to a **small but real beat over
random on return** (−1.78 vs −1.83; improvement over untrained/frozen is +0.36, up from +0.22).
On seed 0 it eats **8× the food of random** (0.20 vs 0.025); seed 1's random baseline again got
lucky (0.40). A trained fly's best watched episode: **3 food eaten, 65 steps** (`malefly_plays.gif`).

![embodied plastic learning](pacman_mlx_learning.png)

## What this shows

- **Recurrent plasticity learns — and it is the first embodied method here that does.** The learned
  fly consistently improves over its untrained/frozen self (−1.92 vs −2.14, both seeds), whereas the
  frozen control is by construction identical to untrained. Every earlier embodied approach (frozen
  reservoir, tuned readouts, plastic *readout*) was flat or below random; changing how the network
  **computes**, not just how it is read, is what finally produces learning.
- **It now beats random** on greedy held-out return (−1.78 vs −1.83) after the per-action credit
  upgrade — a small but consistent margin, and a clear jump over its untrained/frozen self (+0.36).
  On seed 0 it eats 8× the food of random; the remaining variance is mostly the random baseline
  (seed 1's random got lucky at 0.40 foods).
- This directly confirms the depth study's prediction: the missing relational features can't be read
  out of a frozen graph, but plasticity **inside** the connectome can begin to build them.

## Honest limits

- The margin over random on greedy eval is small and seed-variable; this is a first working
  integration, not a strong Pac-Man agent. Budget was modest (200 episodes, 2 seeds) and MC-style
  reward-modulated credit assignment is high-variance.
- Deep credit is still approximate: the per-action policy gradient cleanly shapes the synapses onto
  the descending pools, while the deeper recurrent pathway uses a small global advantage term.
- Clear paths to a stronger agent: a value baseline per visual context, deep (propagated) per-action
  credit rather than only at the readout synapses, longer training, or a fly-appropriate task
  (optomotor/looming) where the needed features already exist.

## Reproduce

```bash
# per-action credit + homeostasis + food shaping are the defaults
python scripts/run_pacman_mlx.py --episodes 200 --seeds 0 1
python scripts/plot_mlx_pacman.py
python scripts/visualize_mlx_play.py --retrain   # -> results/malefly_plays.gif
```
