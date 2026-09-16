# MaleFly on the REAL MaleCNS v1.0 connectome

This is the milestone the v0.1 prototype could not reach: the recurrent graph here is the
**actual male fly brain**, not a random-topology proxy. This environment can reach the Janelia
public bucket, so the official Feather tables were downloaded and induced into a signed spiking
graph.

## The network (real anatomy)

- Source: Janelia FlyEM **MaleCNS v1.0** (`minconf-0.5`, `min-synapses=3`).
- **166,700 neurons**, **10,237,296 signed synaptic edges**.
- E/I sign from consensus neurotransmitter prediction: acetylcholine → excitatory (103,720),
  GABA/glutamate/histamine → inhibitory (59,262); monoamines/unclear left at zero fast current
  (3,718). 97.8% of retained neurons carry a fast E/I sign.
- Synapse-count weights range 3–2,591 (mean ≈ 10).
- Dynamics: Shiu et al. 2024 Drosophila LIF constants, event-driven engine (`EventSparseLIF`,
  numba). Under Pac-Man drive the reservoir fires at ~0.6% of neurons/step (~3–5 Hz) — sparse
  and stable, neither silent nor saturated — running at ~600 steps/s on this machine.

## The experiment

`scripts/run_pacman_real.py`: the connectome is **frozen** (no synaptic plasticity). A random
sensory projection injects the 12-channel Pac-Man observation into ~5% of neurons; spike/subthreshold
activity of ~15% of neurons is read out by a linear layer trained **only** by temporal-difference
reward. 500 training episodes and 60 held-out evaluation episodes per seed, seeds 0/1/2.

## Results (mean over 3 seeds, 60 held-out episodes each)

| policy | mean return | mean foods / episode |
|---|---:|---:|
| untrained readout (real reservoir) | −2.589 | 0.044 |
| **trained readout (real reservoir)** | **−1.470** | **0.183** |
| random policy | −1.635 | 0.111 |

Per seed (return before → after, vs random):

| seed | before | after | random | foods after | foods random |
|---|---:|---:|---:|---:|---:|
| 0 | −2.749 | −1.296 | −1.986 | 0.283 | 0.067 |
| 1 | −2.577 | −1.445 | −1.756 | 0.183 | 0.250 |
| 2 | −2.442 | −1.670 | −1.164 | 0.083 | 0.017 |

![learning curves](pacman_real_learning.png)

## Honest interpretation

- Training the linear readout on top of the **real, frozen fly-brain reservoir** reliably and
  substantially improves over its own untrained state (−1.47 vs −2.59 return; ~4× more food),
  across all three seeds. The connectome's recurrent dynamics produce features a reward signal
  can exploit.
- Against a random policy the advantage is **modest and seed-dependent** (−1.47 vs −1.64 return;
  0.18 vs 0.11 food). Seed 2's random baseline happened to do well. The sample is small and the
  task is tiny.
- **This is not a claim that the male fly connectome "knows how to play Pac-Man."** It is evidence
  that (a) the real connectome loads into a well-behaved spiking reservoir at full scale and speed,
  and (b) a reward-trained readout on that fixed substrate learns a better-than-untrained,
  marginally-better-than-random control policy on this task.

## Reproduce

```bash
# 1. get official data (~1.06 GB) into malefly_v0/data/raw/
B=https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome
curl -LO -C - $B/body-annotations-male-cns-v1.0-minconf-0.5.feather
curl -LO -C - $B/body-neurotransmitters-male-cns-v1.0.feather
curl -LO -C - $B/connectome-weights-male-cns-v1.0-minconf-0.5.feather
# 2. build the signed graph
python scripts/build_official.py data/raw --out data/malecns_v1_graph.npz --min-synapses 3
# 3. play
python scripts/run_pacman_real.py --episodes 500 --seeds 0 1 2 --out results/pacman_real.json
python scripts/plot_real.py
```
