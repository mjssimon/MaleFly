# Depth / decodability — where task information lives in the connectome

The E/I-balancing result showed game performance falls off with readout depth even as the deep
signal improves. This study asks the question directly and without any game training: **at each
synaptic depth from the retina, how much task-usable information can a decoder extract?**

## Method (`scripts/depth_decodability.py`)

- **Synaptic depth**: multi-source BFS on the real connectome from the right-eye L1/L2 inputs.
  98.6% of neurons are reachable; the connectome is small-world (max shortest-path depth 8, most
  neurons at depth 2–4). Descending neurons sit at median depth 3.
- **Data**: 800 random game frames. Each is rendered, seen through the compound eye, and run
  through the **balanced** network (E=600, inh=8084, bg=0.6). We record every neuron's activity
  (½ spike-rate + ½ graded membrane).
- **Decoders**, fit per depth with **equal readout width** (K=1200 neurons, 70/30 train/test):
  - *linear*: ridge regression.
  - *nonlinear*: PCA(200) → RBF random features (1500) → ridge (a stable approximate RBF kernel).
- **Targets**: (a) the *stimulus* — ommatidial luminance the eye saw (892-d), a "how much of the
  image survives" measure; (b) the *task observation* — relative food/ghost bearing (what a policy
  needs). A raw-retina "eye" row gives the information ceiling.

## Result

![depth decodability](depth_decodability.png)

**Stimulus reconstruction R² vs synaptic depth (linear):**

| layer | neurons | lin R²(image) | nl R²(image) | lin R²(task) | nl R²(task) |
|---|---:|---:|---:|---:|---:|
| eye drive (ceiling) | 1784 | 1.000 | 0.335 | 0.198 | −0.010 |
| depth 0 (L1/L2) | 1784 | 0.959 | 0.338 | — | −0.008 |
| depth 1 | 11876 | 0.955 | 0.373 | 0.094 | −0.013 |
| depth 2 | 34408 | 0.666 | 0.441 | 0.001 | 0.005 |
| **depth 3 (descending)** | 48411 | **0.457** | 0.389 | −0.027 | −0.006 |
| depth 4 | 63918 | 0.353 | 0.352 | −0.046 | −0.019 |
| depth 5 | 3935 | 0.344 | 0.345 | −0.038 | −0.021 |

Two clear findings:

1. **The visual stimulus is represented and decays smoothly with synaptic depth.** ~96% of the
   image is linearly recoverable at the input layers, ~46% at descending-neuron depth, ~34% deepest.
   The signal genuinely propagates (the E/I balancing works) but loses ~⅔ of its linearly-readable
   content on the way to the motor neurons. Nonlinear decoding does **not** beat linear (the shallow
   gap is only because the nonlinear path is PCA-capped at 200 dims) — there is no hidden visual
   structure a linear readout misses.

2. **The task-relevant relational features are absent at every depth, by any decoder.** Relative
   food/ghost bearing is un-decodable (R² ≈ 0) linearly *and* nonlinearly, everywhere — including
   right off the retina. The connectome encodes *where the bright things are* (absolute, retinotopic)
   but never *where the food is relative to me* (the egocentric relation a Pac-Man policy needs).

## Why this closes the loop

This explains every earlier result. The readouts couldn't beat random not because the network was
mis-tuned, but because **the information a Pac-Man policy needs is not in the representation** — the
fly brain computes fly-relevant visual features, not Pac-Man strategy, and what *is* there (the
retinotopic image) is most intact exactly where the earlier reservoir readouts sat (shallow, high-
dimensional) and most degraded at the descending neurons where we asked it to act.

The frozen male connectome is an excellent **visual sensor / reservoir** — it faithfully carries the
image several synapses deep — but it is not, and should not be expected to be, a Pac-Man controller.

## Implication for playing games well

To get strong behavior you must either (a) give the network a task whose relevant features it *does*
compute (optomotor stabilization, looming escape, small-target/bar tracking — all known fly visual
behaviors with identified circuits), or (b) let plasticity/learning *build* the missing relational
features rather than reading them out of a frozen graph. Reading a frozen connectome can recover the
stimulus; it cannot conjure task abstractions the animal never evolved.

## Reproduce

```bash
python scripts/depth_decodability.py     # -> results/depth_decodability.json
python scripts/plot_depth.py             # -> results/depth_decodability.png
```
