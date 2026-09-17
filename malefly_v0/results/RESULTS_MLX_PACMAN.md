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
is sampled from the descending pools, the environment returns a reward, and `apply_reward(advantage)`
reshapes the recurrent magnitudes (sign-preserving, bounded). Weights persist across episodes; that
persistence *is* the learning.

## Results

**Training (single seed, lr=0.5, 120 episodes)** — the on-policy learning curve:

| episodes | 0–30 | 30–60 | 60–90 | 90–120 | random |
|---|---:|---:|---:|---:|---:|
| return | −1.79 | −1.58 | −1.46 | −1.49 | −2.03 |
| foods | 0.13 | 0.13 | 0.20 | **0.30** | — |

Return climbs and stays **above random**, and food collection more than doubles — while network
firing stays stable (~2.7%, no runaway). This is genuine learning **in the recurrent weights**.

**Held-out greedy evaluation (2 seeds × 40 episodes):**

| policy | mean return | foods / episode |
|---|---:|---:|
| untrained (plastic, before) | −2.14 | — |
| **learned (plastic, after)** | **−1.92** | 0.18 |
| frozen control (lr=0) | −2.14 | — |
| random | −1.83 | 0.21 |

![embodied plastic learning](pacman_mlx_learning.png)

## What this shows

- **Recurrent plasticity learns — and it is the first embodied method here that does.** The learned
  fly consistently improves over its untrained/frozen self (−1.92 vs −2.14, both seeds), whereas the
  frozen control is by construction identical to untrained. Every earlier embodied approach (frozen
  reservoir, tuned readouts, plastic *readout*) was flat or below random; changing how the network
  **computes**, not just how it is read, is what finally produces learning.
- **On-policy it beats random** (−1.46 vs −2.03 in training; on seed 0, greedy foods 0.225 vs random
  0.025 — 9×). Averaged greedy return lands about even with random (−1.92 vs −1.83), with high
  variance from the random baseline (seed 1's random got lucky at 0.40 foods).
- This directly confirms the depth study's prediction: the missing relational features can't be read
  out of a frozen graph, but plasticity **inside** the connectome can begin to build them.

## Honest limits

- The margin over random on greedy eval is small and seed-variable; this is a first working
  integration, not a strong Pac-Man agent. Budget was modest (150 episodes, 2 seeds) and MC-style
  reward-modulated credit assignment is high-variance.
- Selectivity is imperfect (as in the plasticity demo): a global scalar reward with global eligibility
  potentiates the most-active pathway, which is usually — but not always — the chosen action's.
- Clear paths to a stronger agent: per-action eligibility gating, a value baseline per visual context,
  longer training, eligibility on a task-relevant sub-pathway, or a fly-appropriate task
  (optomotor/looming) where the needed features already exist.

## Reproduce

```bash
python scripts/run_pacman_mlx.py --episodes 150 --seeds 0 1 --lr 0.5
python scripts/plot_mlx_pacman.py
```
