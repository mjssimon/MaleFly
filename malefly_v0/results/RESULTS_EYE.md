# Embodied MaleFly — playing through a real Drosophila compound eye

This adds a real sensory front end. The game is no longer handed to the network as abstract
"food bearing" channels; it is **rendered to an image and seen through a compound eye** whose
ommatidia map onto the real optic-lobe lattice of the MaleCNS connectome.

## Pipeline (every stage is real MaleCNS v1.0 anatomy)

```
game frame ─▶ 892 hexagonal ommatidia (right eye, true optic-lobe hex coords)
           ─▶ ON/OFF contrast ─▶ real L1 (glutamatergic) + L2 (cholinergic) lamina neurons
           ─▶ frozen 166,700-neuron / 10.2M-synapse connectome
           ─▶ graded membrane state of the real optic-lobe (medulla) neurons
           ─▶ linear TD readout ─▶ action
```

- **Eye** (`malefly/eye.py`): each of the 892 right-eye columns has one L1 (ON, luminance
  increment) and one L2 (OFF, decrement) neuron at its real hex coordinate. The rendered board
  is bilinearly sampled per ommatidium; ON/OFF contrast (relative to the scene mean) is injected
  as conductance into the matching real neurons — retinotopically, by body ID.
- **Readout**: the linear layer reads the **graded membrane potential** of the real optic-lobe
  neurons, not spikes. This is deliberate: fly lamina/medulla neurons are largely non-spiking,
  and that is where the scene-dependent signal lives (see below). Only this linear layer learns.
- See `results/eye_view.png` for what the eye sees.

## What we learned about the dynamics (the honest part)

Running a raw connectome as a naive spiking net is genuinely hard:

- Injecting the retina and reading **descending/motor neurons** does **not** work: in a silent,
  untuned frozen network the visual signal decays before it reaches neurons that deep. Descending
  neurons stayed dark regardless of the scene.
- The scene-dependent signal **is** strong and well-separated in the **medulla's graded membrane
  state**: ~10,000 optic-lobe neurons show scene-dependent depolarization, and different frames
  produce clearly separated feature vectors (pairwise L2 distance ≈ 9–19). So the fly reads its
  own visual representation exactly where a fly computes it.

## Results (3 seeds × 300 training episodes, 40 held-out eval episodes each)

| policy | mean return | mean foods / episode |
|---|---:|---:|
| untrained readout (real eye + reservoir) | −2.65 | 0.033 |
| **trained readout** | **−1.76** | 0.050 |
| random policy | −1.66 | 0.092 |

Per seed (return before → after, vs random):

| seed | before | after | random |
|---|---:|---:|---:|
| 0 | −2.79 | −2.08 | −2.03 |
| 1 | −2.71 | −1.78 | −1.78 |
| 2 | −2.44 | −1.43 | −1.18 |

![embodied learning](pacman_eye_learning.png)

## Honest interpretation

- **The embodied loop works mechanically.** A real image, sampled by a real compound eye, drives
  real lamina neurons, propagates through the real connectome, and a readout on the real medulla
  learns a control policy that is **much better than its untrained self** (−1.76 vs −2.65 return),
  consistently across all three seeds.
- **It does not yet beat a random policy** on this task (−1.76 vs −1.66 return; and random happens
  to eat slightly more food). Compare the earlier non-visual reservoir (`RESULTS_REAL.md`), which
  used a hand-crafted 12-channel food/ghost observation and modestly beat random. Vision is a far
  harder, more indirect representation, and a thin decaying signal through a frozen untuned network
  limits how much the readout can extract.
- **This is not a claim that the fly brain sees and plays Pac-Man.** It is an honest, end-to-end
  embodied demonstration: real optics → real neurons → learned control, with a clear, measured gap
  to close.

## The next lever

The bottleneck is network **excitability/criticality**, not the interface. Per-neuron gain/threshold
balancing (so activity neither dies nor saturates, and signal reaches deeper populations incl.
descending neurons), and/or a graded-unit optic lobe, are the paths to a stronger embodied result —
the same problem the recent whole-brain Drosophila simulations had to solve.

## Reproduce

```bash
python scripts/build_io_map.py data/raw --out data/io_map.npz          # 20 KB I/O map (once)
python scripts/run_pacman_eye.py --episodes 300 --seeds 0 1 2 --out results/pacman_eye.json
python scripts/plot_eye.py
python scripts/plot_eye_view.py                                        # 'what the fly sees'
```
