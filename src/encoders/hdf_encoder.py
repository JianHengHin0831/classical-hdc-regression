import numpy as np
import pandas as pd
from typing import Union, Sequence
from sklearn.preprocessing import normalize as sk_normalize

# Optional module-level import check
try:
    from hyper_fingerprints import Encoder as BaseEncoder
except ImportError:
    BaseEncoder = None


class HDFEncoder:
    """
    Hyperdimensional Fingerprints (HDF) Encoder Wrapper.

    Parameters
    ----------
    dim : int, default=512
        Hypervector embedding dimension.
    depth : int, default=3
        Graph message passing depth / receptive field.
    seed : int, default=42
        Random seed for projection matrices.
    backend : str, default="auto"
        Computation backend ('auto', 'cpu', 'cuda', etc.).
    normalize : bool, default=True
        Whether to perform L2 normalization on final hypervectors.
    dtype : np.dtype, default=np.float32
        Output numpy array precision (np.float32 is recommended for HDC).
    """
    def __init__(
        self,
        dim: int = 512,
        depth: int = 3,
        seed: int = 42,
        backend: str = "auto",
        normalize: bool = True,
        dtype = np.float32
    ):
        if BaseEncoder is None:
            raise ImportError("Please install `hyper_fingerprints` before using HDFEncoder.")

        self.dim = int(dim)
        self.depth = int(depth)
        self.seed = int(seed)
        self.backend = str(backend)
        self.normalize = bool(normalize)
        self.dtype = dtype

        # Initialize the underlying graph hyperdimensional encoder instance
        self.encoder_instance = BaseEncoder(
            dimension=self.dim,
            depth=self.depth,
            seed=self.seed,
            backend=self.backend,
            normalize=self.normalize
        )

    def encode(self, smiles_list):
        data_HV = self.encoder_instance.encode(smiles_list)
        return np.asarray(data_HV, dtype=np.float64)  # 保持原始输出，不在此时做 sk_normalize

    def __call__(self, smiles_input: Union[str, Sequence[str]]) -> np.ndarray:
        """Allows direct functional invocation, e.g., enc(smiles)."""
        return self.encode(smiles_input)