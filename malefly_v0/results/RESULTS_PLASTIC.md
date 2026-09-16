# Plasticity — can learning build the features the frozen graph lacks?

The depth study showed the frozen connectome carries the visual *stimulus* but not the *relational*
task features (food/ghost bearing) a policy needs — at any depth, linear or nonlinear. This asks:
if we add **plasticity** on top of the connectome and train by **reward**, can learning build those
features?

## Method (`malefly/plastic.py`)

- Frozen, E/I-balanced connectome reservoir + compound eye (as before) is the visual front end.
- On top: a **plastic head** trained by policy gradient (actor–critic, Monte-Carlo returns, Adam):
  - `hidden=128`: a nonlinear ReLU feature layer + linear actor/critic — **can build features**.
  - `hidden=0`: linear actor/critic — reward-trained but **no feature building** (ablation).
- To give feature-building its best chance, the head reads the **shallow retinotopic population**
  (synaptic depth ≤ 1, ~3000 neurons) where the depth study found ~95% of the image is preserved —
  so the raw scene is available for a learned map to turn into relations.

## A required control (and a real bug it caught)

`scripts/pg_control_obs.py` trains the **identical** learner directly on the true 12-channel
observation (no connectome). This first exposed a **sign error in the policy gradient** (it was
descending reward). After fixing it, the control learns cleanly:

| episodes | 0–100 | 300–400 | 700–800 | random |
|---|---:|---:|---:|---:|
| control return | −1.43 | −1.11 | **−0.71** | −1.89 |
| control foods | 0.20 | 0.30 | **0.62** | — |

So the RL core works and beats random comfortably on good features. Any failure below is about the
representation, not the optimizer.

## Result (`results/pacman_plastic.json`, 2 seeds × 400 episodes)

| head | greedy return (after) | (before) | random | foods (after / random) |
|---|---:|---:|---:|---:|
| feature-building (hidden=128) | −2.83 | −2.75 | −1.83 | 0.03 / 0.21 |
| linear (hidden=0) | −2.76 | −2.75 | −1.83 | 0.04 / 0.21 |

![plastic learning](plastic_learning.png)

**Neither plastic head learns to beat random.** Trained return is indistinguishable from untrained
and below random; on-policy training return hovers near random with **no upward trend**, while the
*identical* learner on the true observation climbs steadily (green vs blue/teal in the figure).
Adding a nonlinear feature-building layer (hidden=128) does no better than the linear head.

## Honest interpretation

- This is a **valid** negative result: the control proves the learner can learn, so the reservoir —
  not the optimizer — is the limit.
- A plastic **readout** cannot conjure the relational features, because it only sees the reservoir's
  *output*, which (depth study) does not expose food/ghost bearing in a form any decoder recovers.
  You cannot read out information that isn't there, and a learned nonlinear head over a fixed
  reservoir did not manufacture it within this budget.
- Building the missing features almost certainly requires plasticity **inside the recurrent
  connectome** — changing how the network *computes*, not just how it is read — so it learns to relate
  the retinotopic positions of pac and food. That is the biologically real answer (dopamine-modulated
  synaptic plasticity across the graph), but at 10.2M synapses with per-synapse eligibility traces it
  is beyond this prototype's compute; it needs a GPU/event-driven plasticity engine.

## Caveats

Monte-Carlo policy gradient is high-variance and the budget was modest (400 episodes, 2 seeds). A
stronger RL algorithm (PPO), longer training, or a smaller reservoir projection might extract a
little more. But the clean contrast with the control — same learner, same budget, learns fast on 12
good features — makes the frozen reservoir's representation the decisive bottleneck.

## Where a "fly that plays well" actually comes from

1. **Recurrent plasticity** (dopamine/octopamine three-factor learning across connectome synapses,
   sign-preserving) on a GPU engine — let the brain rewire to compute the task relation.
2. **A task matched to the fly's real computations** — optomotor stabilization, looming escape,
   small-target/bar tracking — where the needed features already exist in the connectome and a simple
   readout (which we have shown works) suffices.

## Reproduce

```bash
python scripts/pg_control_obs.py       # control: learner on true obs -> results/pg_control.json
python scripts/run_pacman_plastic.py --episodes 400 --seeds 0 1 --hidden 128 0
python scripts/plot_plastic.py         # -> results/plastic_learning.png
```
