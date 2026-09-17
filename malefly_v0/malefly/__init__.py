from .connectome import Connectome, load_official, load_official_streaming, load_npz, save_npz, make_scale_proxy
from .snn import SparseLIF, EventSparseLIF, LIFParams
from .pacman import MicroPacman
from .learning import FlyReservoirController
from .eye import CompoundEye
from .render import render_pacman
from .embodied import EmbodiedFlyController
from .plastic import PlasticFlyController
from .tuning import homeostatic_scale, balance_scale
from .mlx_engine import MLXPlasticSNN, MLXLIFParams, HAS_MLX  # GPU plasticity (Apple Silicon)
if HAS_MLX:
    from .mlx_agent import MLXFlyController  # embodied plastic fly (eye + connectome + Pac-Man)
__all__=["Connectome","load_official","load_official_streaming","load_npz","save_npz","make_scale_proxy","SparseLIF","EventSparseLIF","LIFParams","MicroPacman","FlyReservoirController","CompoundEye","render_pacman","EmbodiedFlyController","PlasticFlyController","homeostatic_scale","balance_scale","MLXPlasticSNN","MLXLIFParams","HAS_MLX"]
if HAS_MLX:
    __all__.append("MLXFlyController")
