import math
from typing import Dict, List, Sequence, Union

import numpy as np

try:
    from advanced_core import encode_batch_rs, prepare_batch_rs
    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False


def _l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(norm > eps, v / (norm + eps), v)


class AdvancedGraphEncoder:
    """
    Hardware-accelerated Hyper-Dimensional Fingerprint Encoder.
    Completely offloads SMILES parsing, graph construction, and message passing to native Rust.
    """

    DEFAULT_ATOM_TYPES: List[str] = ["Br", "C", "Cl", "F", "I", "N", "O", "P", "S"]
    FEATURES: List[str] = ["element", "degree", "charge", "hydrogens", "aromatic"]

    def __init__(
        self,
        dim: int = 512,
        depth: int = 2,
        sigma: float = 1.0,
        seed: int = 42,
        normalize: bool = True,
        use_global_attributes: bool = True,
        use_bond_types: bool = False,
        use_chirality: bool = False,
        fpe_step_scale: float | None = None,
        global_attr_weight: float = 2.0,
        bond_residual_weight: float = 0.2,
        atom_types: Sequence[str] | None = None,
        chirality_residual_weight: float = 0.25,
        dtype: np.dtype = np.float32,
    ):
        self.dim = int(dim)
        self.depth = int(depth)
        self.seed = int(seed)
        self.normalize = bool(normalize)
        self.use_global_attributes = bool(use_global_attributes)
        self.use_bond_types = bool(use_bond_types)
        self.use_chirality = bool(use_chirality)
        self.global_attr_weight = float(global_attr_weight)
        self.bond_residual_weight = float(bond_residual_weight)
        self.chirality_residual_weight = float(chirality_residual_weight)
        self.dtype = np.dtype(dtype)

        if fpe_step_scale is not None:
            self.sigma = float(fpe_step_scale)
        else:
            self.sigma = float(sigma)

        self.atom_types = list(atom_types) if atom_types is not None else list(self.DEFAULT_ATOM_TYPES)
        self.atom_to_idx: Dict[str, int] = {sym: idx for idx, sym in enumerate(self.atom_types)}

        self.feature_bins: List[int] = [len(self.atom_types), 6, 3, 4, 2]
        self.num_categories: int = math.prod(self.feature_bins)

        rng = np.random.default_rng(self.seed)
        raw_cb = rng.standard_normal((self.num_categories, self.dim))
        self.codebook = raw_cb / np.linalg.norm(raw_cb, axis=-1, keepdims=True)

        num_freqs = (self.dim // 2) + 1
        self.fpe_phases = []
        for _ in range(2):  # Size and Diameter
            phase = rng.uniform(-np.pi, np.pi, size=num_freqs)
            phase[0] = 0.0
            if self.dim % 2 == 0:
                phase[-1] = 0.0
            self.fpe_phases.append(phase)

    def _fractional_power_encoding(self, scalar_values: np.ndarray, base_phase: np.ndarray) -> np.ndarray:
        scaled_phase = (scalar_values / max(self.sigma, 1e-6)) * base_phase[np.newaxis, :]
        fourier_coeff = np.exp(1j * scaled_phase)
        fourier_coeff[:, 0] = fourier_coeff[:, 0].real + 0.0j
        if self.dim % 2 == 0:
            fourier_coeff[:, -1] = fourier_coeff[:, -1].real + 0.0j
        hv = np.fft.irfft(fourier_coeff, n=self.dim, axis=-1)
        return _l2_normalize(hv)

    def encode(self, molecules: Union[str, Sequence[str]]) -> np.ndarray:
        if isinstance(molecules, str):
            molecules = [molecules]

        smiles_list = list(molecules)
        num_mols = len(smiles_list)
        if num_mols == 0:
            return np.empty((0, self.dim), dtype=self.dtype) 

        if not _HAS_RUST:
            raise RuntimeError("Custom Rust extension 'advanced_core' not found. Run 'maturin develop --release'.")

        compute_diameter = self.use_global_attributes and self.sigma > 0.0

        # Stage 1: Ultra-fast Rust parsing + Graph/Feature Extraction (< 0.15s for 4,200 mols!)
        (
            feat_indices,
            edge_index,
            batch_indices,
            num_graphs,
            edge_weights,
            chiral_tags,
            global_attrs,
        ) = prepare_batch_rs(
            smiles_list,
            self.atom_to_idx,
            self.FEATURES,
            self.feature_bins,
            use_bond_types=self.use_bond_types,
            bond_residual_weight=self.bond_residual_weight,
            use_chirality=self.use_chirality,
            compute_diameter=compute_diameter,
        )

        # Stage 2: Parallel Rayon message passing in Rust (< 0.25s!)
        graph_embeddings, _ = encode_batch_rs(
            self.codebook,
            feat_indices,
            edge_index,
            batch_indices,
            num_graphs,
            self.depth,
            self.normalize,
            edge_weights,
            chiral_tags,
            self.chirality_residual_weight,
        )
        graph_embeddings = np.asarray(graph_embeddings, dtype=self.dtype)

        # Stage 3: Microsecond FPE injection in Python
        if compute_diameter:
            global_attrs_arr = np.asarray(global_attrs, dtype=np.float64)
            h_size = self._fractional_power_encoding(global_attrs_arr[:, 0:1], self.fpe_phases[0])
            h_diam = self._fractional_power_encoding(global_attrs_arr[:, 1:2], self.fpe_phases[1])
            g_attr = h_size + h_diam
            combined = graph_embeddings + self.global_attr_weight * _l2_normalize(g_attr)
            return combined.astype(self.dtype, copy=False)

        return graph_embeddings.astype(self.dtype, copy=False)

    def _encode_single_mol(self, smiles: str) -> np.ndarray:
        return self.encode([smiles])[0]

    def __call__(self, molecules: Union[str, Sequence[str]]) -> np.ndarray:
        return self.encode(molecules)


HDFEncoder = AdvancedGraphEncoder