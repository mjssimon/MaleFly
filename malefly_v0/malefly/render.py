from __future__ import annotations
import numpy as np

# Grayscale intensities for the allocentric board render (what the eye looks at).
WALL = 0.0
CORRIDOR = 0.12
FOOD = 0.55
GHOST = 0.80
PAC = 1.0

def render_pacman(env, cell_px: int = 7) -> np.ndarray:
    """Render a MicroPacman state to a small grayscale image in [0,1].

    Allocentric top-down view: walls dark, corridors dim, food/ghost/pac increasingly bright.
    This is the luminance field the compound eye samples.
    """
    s = env.size
    img = np.where(env.walls, WALL, CORRIDOR).astype(np.float32)
    fr, fc = env.food
    img[fr, fc] = FOOD
    if env.use_ghost and env.ghost[0] >= 0:
        gr, gc = env.ghost
        img[gr, gc] = GHOST
    pr, pc = env.pac
    img[pr, pc] = PAC
    # upscale to give the ommatidial lattice something continuous to sample
    return np.kron(img, np.ones((cell_px, cell_px), dtype=np.float32))
