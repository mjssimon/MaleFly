# Tuning the frozen connectome toward criticality

Goal: the raw MaleCNS connectome, run as a naive uniform-threshold spiking net, is **sub-critical**
— retinal input dies within a few synapses and never reaches the deep neurons that would act. Can
we tune the frozen network so visual signal propagates to the real **descending motor neurons**?

## Method (`malefly/tuning.py`)

1. **Homeostatic input normalization** (`homeostatic_scale`): rescale each neuron's incoming
   weights so its total excitatory input = 1, preserving that neuron's own E/I ratio. This removes
   the connectome's huge per-neuron input-drive spread (synapse counts 3–2591) that leaves most
   neurons unexcitable under one shared threshold.
2. **Excitability `E`** (= `w_syn_mv` after normalization): a neuron reaches threshold when a
   fraction ≈ 7/E of its excitatory inputs fire. Sweeping `E` is the criticality knob.
3. Small uniform **background** drive so the network self-sustains.

`scripts/tune_criticality.py` sweeps `E` and background under real compound-eye input and measures:
population firing, **branching ratio σ** (σ→1 = critical), how many of the 1,314 descending neurons
activate, and **per-scene separation** (cosine distance of the deep population's response across 5
different game frames — high = the deep neurons encode *which* scene it is).

## What tuning achieved

![criticality phase transition](criticality_phase.png)

- **The deep motor pathway opens.** Untuned, **0** descending neurons respond to vision. With
  normalization + gain, descending-neuron activation rises smoothly from 0 → ~55% as `E` increases
  (left panel). Mechanistically, tuning did exactly what it was meant to.
- **But there is a hard propagation-vs-fidelity tradeoff** (right panel). The deep population carries
  strong scene information *only* when almost no descending neurons are active (degenerate). As soon
  as the pathway opens (E ≳ 220, hundreds of descending neurons active) the per-scene separation
  collapses to ~0.06.
- **σ never reaches 1 in the live regime.** With excitatory-only normalization the network is either
  near-silent (E<160) or **supercritical** (σ ≈ 1.4–1.9), which amplifies activity but decorrelates
  the retinotopic structure. There is no single global `E` that is both critical *and* deep.

## Did it play better? (`results/pacman_tuned_dn.json`)

Operating point E=250, background=0.6, readout = the real **descending neurons**; 3 seeds ×
250 episodes, 40 held-out eval episodes.

| policy | mean return | mean foods / episode |
|---|---:|---:|
| untrained readout | −2.65 | 0.033 |
| trained readout (descending) | −2.42 | 0.083 |
| random policy | −1.66 | 0.092 |

**No.** The trained descending readout beats its untrained self but is **worse than random** — and
worse than the shallower visual readout (`RESULTS_EYE.md`, −1.76). This is the direct consequence of
the phase diagram: the operating point that makes descending neurons respond is supercritical, so the
signal they carry is too decorrelated for a linear readout to turn into good play.

## Honest takeaway

- **The criticality tuning is a real, measured success at the mechanistic level**: it converts a
  connectome where vision dies at the retina into one where retinal input reaches the real motor
  command neurons. That was the stated goal and it works.
- **It does not yet yield better behavior.** A single global excitability cannot simultaneously open
  the deep pathway and keep the signal clean. The bottleneck is now clearly **E/I balance**, not
  reach.

## The next lever (specific)

Reach σ≈1 *with the pathway open* by tuning **inhibition per neuron** (balanced excitation/inhibition),
not just normalizing excitation — the asynchronous-irregular balanced regime is where a recurrent net
both propagates and preserves information. Concretely: scale each neuron's inhibitory in-weights to
match its excitatory drive (target σ≈1 by bisection on a global I-gain), then re-run the descending
read. This is essentially the per-neuron tuning the recent whole-brain *Drosophila* simulations used.

## Reproduce

```bash
python scripts/tune_criticality.py            # sweep -> results/criticality_sweep.json
python scripts/plot_criticality.py            # -> results/criticality_phase.png
python scripts/run_pacman_eye.py --homeostatic --background 0.6 --w-syn 250 \
    --readout descending --readout-subsample 0 --episodes 250 --seeds 0 1 2 \
    --out results/pacman_tuned_dn.json
```
