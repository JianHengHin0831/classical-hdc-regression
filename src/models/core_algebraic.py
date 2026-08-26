import numpy as np


class CoreAlgebraicHDRegressor:
    """
    Core-Algebraic and Associative Memory-Based HDC Regression Paradigm (Baseline).
    
    Reference:
        "Hyperdimensional Computing Regression: Foundations, Algorithms, and Comparative Review"
        (Salahudeen et al., IEEE Access 2026, Section IV-A1 & Eq. 13-14)
        
    Pipeline:
        1. Target Quantization: y -> Level Hypervector L_k in {-1, +1}^D
        2. Training (Binding & Bundling): M = sign( sum_i (Z_i * L_{k(y_i)}) )
        3. Inference (Unbinding): v_hat = M * Z_query
        4. Readout (Clean-up Memory): k_hat = argmax_k CosSim(v_hat, L_k)
        5. Target Dequantization: k_hat -> continuous y_hat (bin midpoint)
    """
    
    def __init__(self, num_levels=100, binarize_memory=True, seed=42):
        """
        Args:
            num_levels (int): Number of discrete quantization bins (K). Default: 100.
            binarize_memory (bool): If True, applies sign projection to M (strict Core HDC).
                                   If False, keeps raw accumulated sum in M.
            seed (int): Random seed for reproducible level hypervector generation.
        """
        self.num_levels = int(num_levels)
        self.binarize_memory = binarize_memory
        self.seed = int(seed)
        self.memory_vector = None
        self.level_codebook = None
        self.y_min = None
        self.y_max = None
        self.dim = None
        
    def _generate_continuous_level_codebook(self, dim):
        """
        Generates K continuous level hypervectors with monotonic similarity decay.
        Flips disjoint slices of coordinates up to D/2 so that Level 0 and Level K-1 
        are approximately orthogonal (Cosine Sim ~ 0).
        """
        rng = np.random.RandomState(self.seed)
        
        # Base random bipolar hypervector for Level 0
        base_hv = rng.choice([-1.0, 1.0], size=dim)
        level_hvs = np.zeros((self.num_levels, dim), dtype=np.float64)
        level_hvs[0] = base_hv.copy()
        
        # Generate a random permutation of indices to flip non-overlapping coordinates
        permuted_indices = rng.permutation(dim)
        total_flip_bits = dim // 2  # Flip D/2 bits to reach orthogonality
        bits_per_step = max(1, total_flip_bits // (self.num_levels - 1))
        
        curr_hv = base_hv.copy()
        for k in range(1, self.num_levels):
            start_idx = (k - 1) * bits_per_step
            end_idx = min(k * bits_per_step, total_flip_bits)
            flip_slice = permuted_indices[start_idx:end_idx]
            
            curr_hv[flip_slice] *= -1.0
            level_hvs[k] = curr_hv.copy()
            
        return level_hvs
        
    def _value_to_level_indices(self, y):
        """
        Vectorized mapping of continuous target values y into discrete level indices [0, K-1].
        (Eq. 5 in paper: k(y) = clip( floor(K * (y - y_min)/(y_max - y_min)), 0, K-1 ))
        """
        if self.y_max == self.y_min:
            return np.zeros_like(y, dtype=int)
            
        normalized = (y - self.y_min) / (self.y_max - self.y_min + 1e-12)
        indices = np.floor(normalized * self.num_levels).astype(int)
        return np.clip(indices, 0, self.num_levels - 1)
        
    def _level_indices_to_values(self, k_indices):
        """
        Vectorized decoding of discrete level indices back to bin median scalars.
        """
        interval_width = (self.y_max - self.y_min) / self.num_levels
        return self.y_min + (k_indices + 0.5) * interval_width
        
    def fit(self, Z, y):
        """
        One-shot key-value binding and bundling into global associative memory M (Eq. 13).
        
        Args:
            Z (np.ndarray): Encoded hyperdimensional input matrix (N, D), typically bipolar in {-1, 1}.
            y (np.ndarray): Target continuous values (N,).
        """
        Z = np.asarray(Z, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).flatten()
        
        num_samples, dim = Z.shape
        self.dim = dim
        self.y_min = float(np.min(y))
        self.y_max = float(np.max(y))
        
        # 1. Generate continuous level codebook
        self.level_codebook = self._generate_continuous_level_codebook(dim)
        
        # 2. Discretize continuous targets into level indices
        target_indices = self._value_to_level_indices(y)
        target_hvs = self.level_codebook[target_indices]  # Shape: (N, D)
        
        # 3. Binding (element-wise product for bipolar hypervectors)
        bound_hvs = Z * target_hvs  # Shape: (N, D)
        
        # 4. Bundling (Superposition / Vector sum)
        accumulated_memory = np.sum(bound_hvs, axis=0)  # Shape: (D,)
        
        # 5. Optional majority / sign projection (as described in Section III-F & IV-A1)
        if self.binarize_memory:
            # Replace 0 with +1 to prevent zero coordinates
            signed_memory = np.sign(accumulated_memory)
            signed_memory[signed_memory == 0] = 1.0
            self.memory_vector = signed_memory
        else:
            self.memory_vector = accumulated_memory
            
        return self
        
    def predict(self, Z):
        """
        Vectorized inference via Unbinding and Cosine Clean-Up Memory matching (Eq. 14 & 6).
        
        Args:
            Z (np.ndarray): Query hyperdimensional matrix (M, D).
            
        Returns:
            np.ndarray: Predicted continuous values (M,).
        """
        if self.memory_vector is None:
            raise ValueError("The model has not been fitted yet. Please call 'fit' first.")
            
        Z = np.asarray(Z, dtype=np.float64)
        
        # 1. Unbinding: v_hat = M (*) query_hv (Shape: M, D)
        unbound_hvs = Z * self.memory_vector
        
        # 2. Normalize unbound vectors & level codebook for Cosine Similarity
        unbound_norms = np.linalg.norm(unbound_hvs, axis=1, keepdims=True) + 1e-12
        normed_unbound = unbound_hvs / unbound_norms  # Shape: (M, D)
        
        codebook_norms = np.linalg.norm(self.level_codebook, axis=1, keepdims=True) + 1e-12
        normed_codebook = self.level_codebook / codebook_norms  # Shape: (K, D)
        
        # 3. Clean-up memory search (Cosine similarity matrix: M x K)
        cosine_sims = np.dot(normed_unbound, normed_codebook.T)
        best_level_indices = np.argmax(cosine_sims, axis=1)  # Shape: (M,)
        
        # 4. Decode discrete level indices back to continuous targets
        y_preds = self._level_indices_to_values(best_level_indices)
        
        return y_preds