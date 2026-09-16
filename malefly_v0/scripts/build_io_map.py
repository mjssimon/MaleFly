#!/usr/bin/env python3
"""Extract a compact, redistributable visual/motor I/O map from the MaleCNS annotations.

Pulls the retinotopic lamina neurons (L1=ON, L2=OFF pathway) with their optic-lobe hex
coordinates and soma side, plus the descending-neuron body IDs (motor/command outputs). Saves
a small npz so the compound-eye pipeline runs without the 1 GB raw connectome data.

Only body IDs + hex indices + side are stored (integers derived from the CC-BY release); the
raw synaptic data is not redistributed.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ANN = "body-annotations-male-cns-v1.0-minconf-0.5.feather"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--out", default="data/io_map.npz")
    a = ap.parse_args()
    ann = pd.read_feather(Path(a.raw_dir) / ANN)

    def side_code(s):
        return s.map({"R": 1, "L": -1}).fillna(0).astype(np.int8)

    fields = {}
    ol = ann[ann[["assignedOlHex1", "assignedOlHex2"]].notna().all(axis=1)]
    for t in ("L1", "L2"):
        sub = ol[ol["type"] == t]
        fields[f"{t}_bodyid"] = sub["bodyId"].to_numpy(np.int64)
        fields[f"{t}_hex1"] = sub["assignedOlHex1"].to_numpy(np.int16)
        fields[f"{t}_hex2"] = sub["assignedOlHex2"].to_numpy(np.int16)
        fields[f"{t}_side"] = side_code(sub["somaSide"]).to_numpy()

    dn = ann[ann["superclass"] == "descending_neuron"]
    fields["dn_bodyid"] = dn["bodyId"].to_numpy(np.int64)
    fields["dn_side"] = side_code(dn["somaSide"]).to_numpy()

    # Visual readout population: the optic-lobe neurons that carry the scene representation.
    vis = ann[ann["superclass"].isin(["ol_intrinsic", "visual_projection"])]
    fields["vis_bodyid"] = vis["bodyId"].to_numpy(np.int64)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **fields)
    print(f"wrote {out}")
    for t in ("L1", "L2"):
        for code, name in ((1, "R"), (-1, "L")):
            n = int((fields[f"{t}_side"] == code).sum())
            print(f"  {t} {name}: {n} columns")
    print(f"  descending neurons: {len(fields['dn_bodyid'])}")
    print(f"  visual readout neurons: {len(fields['vis_bodyid'])}")

if __name__ == "__main__":
    main()
