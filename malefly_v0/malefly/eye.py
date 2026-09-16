from __future__ import annotations
from pathlib import Path
import numpy as np

SQRT3_2 = np.float32(np.sqrt(3) / 2)

def _axial_to_xy(h1: np.ndarray, h2: np.ndarray):
    """Hex axial coords -> cartesian, preserving the ommatidial lattice topology."""
    x = h1.astype(np.float32) + 0.5 * h2.astype(np.float32)
    y = h2.astype(np.float32) * SQRT3_2
    return x, y

class CompoundEye:
    """A Drosophila compound eye that samples an image through hexagonal ommatidia and drives
    the real lamina neurons of the MaleCNS connectome.

    Each ommatidial column has one L1 neuron (ON / luminance-increment pathway) and one L2
    neuron (OFF / luminance-decrement pathway), at a known optic-lobe hex coordinate. We sample
    per-column luminance from the rendered frame, split it into ON/OFF contrast relative to the
    scene mean, and inject a positive conductance pulse into the matching real neurons —
    retinotopically, at the body IDs the connectome assigns to those columns.
    """
    def __init__(self, io_map_path: str | Path, body_ids: np.ndarray, *, eye: str = "R",
                 gain: float = 9.0):
        z = np.load(io_map_path)
        side = 1 if eye.upper() == "R" else -1
        self.eye = eye.upper()
        self.gain = np.float32(gain)

        # Columns present as L1; pair each with its L2 at the same hex coordinate.
        l1_mask = z["L1_side"] == side
        h1 = z["L1_hex1"][l1_mask]; h2 = z["L1_hex2"][l1_mask]
        l1_body = z["L1_bodyid"][l1_mask]
        l2_lookup = {(a, b): bid for a, b, bid in
                     zip(z["L2_hex1"][z["L2_side"] == side],
                         z["L2_hex2"][z["L2_side"] == side],
                         z["L2_bodyid"][z["L2_side"] == side])}
        l2_body = np.array([l2_lookup.get((a, b), -1) for a, b in zip(h1, h2)], dtype=np.int64)
        keep = l2_body >= 0
        h1, h2, l1_body, l2_body = h1[keep], h2[keep], l1_body[keep], l2_body[keep]

        # Map body IDs -> connectome row indices (body_ids is sorted ascending).
        def to_idx(bids):
            pos = np.searchsorted(body_ids, bids)
            pos = np.clip(pos, 0, len(body_ids) - 1)
            ok = body_ids[pos] == bids
            return pos, ok
        l1_idx, ok1 = to_idx(l1_body)
        l2_idx, ok2 = to_idx(l2_body)
        ok = ok1 & ok2
        self.l1_idx = l1_idx[ok]; self.l2_idx = l2_idx[ok]
        h1, h2 = h1[ok], h2[ok]
        self.n_columns = int(ok.sum())

        # Ommatidial sample points, normalized into the image frame [0,1]^2.
        x, y = _axial_to_xy(h1, h2)
        self.sx = (x - x.min()) / max(1e-6, (x.max() - x.min()))
        self.sy = (y - y.min()) / max(1e-6, (y.max() - y.min()))
        self.n_neurons = len(body_ids)

    def sample(self, image: np.ndarray) -> np.ndarray:
        """Bilinear luminance at each ommatidium (image indexed [row=y, col=x])."""
        H, W = image.shape
        fx = self.sx * (W - 1); fy = self.sy * (H - 1)
        x0 = np.floor(fx).astype(np.int32); y0 = np.floor(fy).astype(np.int32)
        x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
        wx = fx - x0; wy = fy - y0
        Ia = image[y0, x0]; Ib = image[y0, x1]; Ic = image[y1, x0]; Id = image[y1, x1]
        top = Ia * (1 - wx) + Ib * wx
        bot = Ic * (1 - wx) + Id * wx
        return (top * (1 - wy) + bot * wy).astype(np.float32)

    def drive(self, image: np.ndarray) -> np.ndarray:
        """External conductance vector over the whole connectome from one frame.

        ON (L1) responds to columns brighter than the scene mean, OFF (L2) to darker.
        """
        lum = self.sample(image)
        base = np.float32(lum.mean())
        on = np.clip(lum - base, 0, None)
        off = np.clip(base - lum, 0, None)
        ext = np.zeros(self.n_neurons, dtype=np.float32)
        ext[self.l1_idx] = on * self.gain
        ext[self.l2_idx] = off * self.gain
        return ext
