# MaleFly v0.1 sandbox results

## Unit tests

`PYTHONPATH=. python3 -m pytest -q tests/test_core.py` -> **4 passed**.

Covered: official-table filtering/sign construction on synthetic frames, LIF firing, recurrent synaptic delay, and MicroPacman observation/step behavior.

## Full-scale sparse-engine stress test

The sandbox could not download the official Google Storage Feather binaries, so this benchmark used a graph with the **same target node count (166,691)** and **25,582,938 sparse directed edges**, but random topology. It is a throughput/memory test only, not an anatomical simulation.

- CSR sparse-matmul implementation: 36.85 ms mean step, 27.14 steps/s.
- Event-driven CSC/Numba implementation: 2.18 ms mean step, 458.73 steps/s.
- Event-driven speedup: 16.90x.
- Peak RSS while retaining both representations during comparison: 586 MB.

## MicroPacman learning test

The game experiment used a 4,096-neuron, ~81.7k-edge scale-reduced sparse proxy. The recurrent SNN was frozen. Only a linear action readout was trained with temporal-difference reward.

Across seeds 0, 1, and 2 (400 training episodes each; 60 held-out evaluation episodes each):

- Mean untrained return: -2.5892
- Mean trained return: -1.4265
- Mean random-policy return: -1.4596
- Mean untrained foods/episode: 0.0444
- Mean trained foods/episode: 0.2778
- Mean random-policy foods/episode: 0.1833

So the learned readout substantially beats its own untrained state and, on this small sample, collects more food than the random policy, while mean return is only slightly better than random. This is evidence that the SNN-control/learning plumbing works; it is **not** evidence that the biological MaleCNS connectome learns Pac-Man yet.

## What remains blocked here

The official MaleCNS files are public, but this sandbox cannot resolve `storage.googleapis.com`, and the binary-fetch helper rejected the Feather MIME type. The archive therefore includes a production streaming loader but does not bundle or claim to have executed the official graph.
