import numpy as np


class CoreAlgebraicHDRegressor:
    """
    Core-Algebraic and Associative Memory-Based HDC Regression Paradigm (Baseline).
    
    This architecture utilizes symbolic key-value binding and one-shot bundling 
    into a single global associative memory vector (M), followed by unbinding 
    and clean-up memory search during inference.
    
    Formulation:
        Training:  M = sum_{i=1}^N ( Z_i (*) L_{k(y_i)} )
        Inference: v_hat = M (*) Z_query
                   k_hat = argmax_k sim(v_hat, L_k)
                   y_hat = dequantize(k_hat)
    """
    
    def __init__(self, num_levels=100, seed=42):
        """
        Initializes the Core-Algebraic associative memory baseline.
        
        Args:
            num_levels (int): Number of discrete quantization intervals (K). Default is 100.
            seed (int): Random seed for reproducible level hypervector generation.
        """
        self.num_levels = int(num_levels)
        self.seed = int(seed)
        self.memory_vector = None
        self.level_codebook = None
        self.y_min = None
        self.y_max = None
        self.dim = None
        
    def _generate_continuous_level_codebook(self, dim):
        """
        Generates K level hypervectors with continuous similarity preservation.
        Adjacent levels share high cosine similarity, while distant levels approach quasi-orthogonality.
        """
        rng = np.random.RandomState(self.seed)
        
        # Base random bipolar hypervector for Level 0
        base_hv = rng.choice([-1.0, 1.0], size=dim)
        level_hvs = np.zeros((self.num_levels, dim), dtype=np.float64)
        level_hvs[0] = base_hv.copy()
        
        # Number of bits to flip per level transition
        bits_to_flip_per_step = int(dim / (2 * self.num_levels))
        curr_hv = base_hv.copy()
        
        for k in range(1, self.num_levels):
            flip_indices = rng.choice(dim, size=bits_to_flip_per_step, replace=False)
            curr_hv[flip_indices] *= -1.0
            level_hvs[k] = curr_hv.copy()
            
        return level_hvs
        
    def _value_to_level_index(self, y):
        """
        Quantizes continuous target value y into level index k in [0, K-1].
        """
        if self.y_max == self.y_min:
            return 0
        normalized = (y - self.y_min) / (self.y_max - self.y_min)
        k = int(np.clip(normalized * self.num_levels, 0, self.num_levels - 1))
        return k
        
    def _level_index_to_value(self, k):
        """
        Decodes discrete level index k back to continuous interval median scalar.
        """
        interval_width = (self.y_max - self.y_min) / self.num_levels
        return self.y_min + (k + 0.5) * interval_width
        
    def fit(self, Z, y):
        """
        Executes one-shot key-value binding and bundling into the global memory vector M.
        
        Args:
            Z (np.ndarray): Encoded hyperdimensional feature matrix of shape (N, D).
            y (np.ndarray): Continuous targets vector of shape (N,).
            
        Returns:
            self: Fitted estimator instance.
        """
        Z = np.asarray(Z, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).flatten()
        
        num_samples, dim = Z.shape
        self.dim = dim
        self.y_min = float(np.min(y))
        self.y_max = float(np.max(y))
        
        # Generate correlated continuous level codebook L
        self.level_codebook = self._generate_continuous_level_codebook(dim)
        
        # Initialize single global memory hypervector M
        self.memory_vector = np.zeros(dim, dtype=np.float64)
        
        # One-shot key-value binding and superposition
        for i in range(num_samples):
            level_idx = self._value_to_level_index(y[i])
            level_hv = self.level_codebook[level_idx]
            
            # Binding operation (Hadamard / element-wise product for bipolar vectors)
            bound_hv = Z[i] * level_hv
            
            # Bundling operation (vector addition)
            self.memory_vector += bound_hv
            
        return self
        
    def predict(self, Z):
        """
        Decodes continuous targets via unbinding and clean-up memory nearest neighbor matching.
        
        Args:
            Z (np.ndarray): Query hyperdimensional matrix of shape (M, D).
            
        Returns:
            np.ndarray: Predicted continuous values of shape (M,).
        """
        if self.memory_vector is None:
            raise ValueError("The model has not been fitted yet. Please call 'fit' first.")
            
        Z = np.asarray(Z, dtype=np.float64)
        num_queries = Z.shape[0]
        y_preds = np.zeros(num_queries, dtype=np.float64)
        
        # Pre-normalize level codebook for fast cosine similarity
        codebook_norms = np.linalg.norm(self.level_codebook, axis=1, keepdims=True) + 1e-8
        normed_codebook = self.level_codebook / codebook_norms
        
        for i in range(num_queries):
            query_hv = Z[i]
            
            # Unbinding operation from global memory: v_hat = M (*) query_hv
            unbound_hv = self.memory_vector * query_hv
            unbound_norm = np.linalg.norm(unbound_hv) + 1e-8
            normed_unbound = unbound_hv / unbound_norm
            
            # Clean-up memory search: compute cosine similarity against all levels in codebook
            similarities = np.dot(normed_codebook, normed_unbound)
            best_level_idx = int(np.argmax(similarities))
            
            # Decode level index to continuous scalar
            y_preds[i] = self._level_index_to_value(best_level_idx)
            
        return y_preds