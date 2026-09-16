# MaleFly v0.1 — MaleCNS sparse SNN prototype

This is a first implementation of a connectome-driven spiking controller for the 2026 MaleCNS v1.0 release.

## What is anatomical vs experimental

**Anatomical path:** `malefly.connectome.load_official_streaming()` memory-maps the official edge Feather and reads the two smaller metadata tables and preserves released neuron body IDs, directed connectivity, synapse counts, and neuron-level neurotransmitter predictions. Fast synaptic signs are mapped as acetylcholine=excitatory; GABA/glutamate/histamine=inhibitory; common monoamines are left at zero fast-current rather than falsely forcing an E/I sign.

**Dynamics:** `SparseLIF` uses the Shiu et al. 2024 Drosophila LIF constants: Vrest/Vreset=-52 mV, Vthreshold=-45 mV, tau_m=20 ms, tau_syn=5 ms, refractory=2.2 ms, delay=1.8 ms, Wsyn=0.275 mV per released synapse (defaults; dt configurable).

**Game experiment:** Pac-Man learning currently uses a scale-reduced *proxy sparse graph* because this execution sandbox cannot reach `storage.googleapis.com`. The recurrent graph is frozen and only a task-specific linear readout learns by TD error. This result must not be described as a behavioral result of the real male connectome.

## Official data

Download from the public Janelia bucket into one directory:

```bash
B=https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome
curl -LO -C - $B/body-annotations-male-cns-v1.0-minconf-0.5.feather
curl -LO -C - $B/body-neurotransmitters-male-cns-v1.0.feather
curl -LO -C - $B/connectome-weights-male-cns-v1.0-minconf-0.5.feather
```

Then:

```bash
python -m pip install -r requirements.txt
python scripts/build_official.py /path/to/raw --out data/malecns_v1_graph.npz --min-synapses 3
```

The raw weights file includes many segmentation objects beyond curated neurons. By default this prototype retains all annotated neuronal entries with a superclass, excludes glia, induces the graph on that set, and drops zero-fast-sign modulatory edges. `--traced-only` is available as a stricter alternate policy. These policy choices are explicit and should be varied in serious neuroscience experiments.

## Tests and sandbox experiments

```bash
PYTHONPATH=. pytest -q
python scripts/run_pacman.py --episodes 600 --out results/pacman.json
python scripts/benchmark_fullscale.py --steps 8 --out results/fullscale_benchmark.json
```

The full-scale benchmark constructs a **non-anatomical** graph with 166,691 neurons and 25,582,938 sparse edges only to stress-test memory and sparse LIF throughput.

## Next scientific milestones

1. Run the same benchmark with the official MaleCNS graph on a machine that can download the Feather tables.
2. Validate known sensory→descending→VNC pathways before training anything.
3. Replace generic game sensory projection with identified visual/olfactory circuits; use graded units where fly physiology calls for them.
4. Add neuromodulator-aware reward plasticity (dopamine/octopamine) and compare fixed-connectome reservoir readout vs internal plasticity.
5. Couple to a Drosophila body simulator (e.g. NeuroMechFly) before making claims about embodied behavior.

## Data attribution

MaleCNS v1.0 is released by the FlyEM/Janelia, Cambridge, MRC LMB and Google Research collaboration under CC BY. This archive does not redistribute the MaleCNS raw data.
